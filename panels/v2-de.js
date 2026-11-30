// Video 2 D2, E1, E2 and E3, redone after the 3b1b harvest (2 Nov 2026). Group de.
// Each STEPVIS and UNLOCK entry here replaces the old one in visuals.py.

// one line of code-font text in several colours: parts = [[text, colour], ...]
function DE_spans(P, parts, x, y, fs, anchor, parent) {
  const t = P.text('', x, y, fs, '#FFFFFF', SP.MONO, anchor || 'start', parent);
  DE_set(t, parts);
  return t;
}
function DE_set(t, parts) {
  t.textContent = '';
  parts.forEach(([s, c]) => { const sp = sv('tspan', {fill: c}, t); sp.textContent = s; });
}
// a straight arrow from a to b, in Manim units
function DE_arrow(P, a, b, color, parent) {
  const g = P.el('g', {}, parent), dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1, ux = dx / L, uy = dy / L, h = 0.16;
  P.el('line', {x1: a[0], y1: -a[1], x2: b[0] - ux * h * 0.8, y2: -(b[1] - uy * h * 0.8), stroke: color, 'stroke-width': 0.035}, g);
  const pt = [[b[0], b[1]], [b[0] - ux * h - uy * h * 0.55, b[1] - uy * h + ux * h * 0.55], [b[0] - ux * h + uy * h * 0.55, b[1] - uy * h - ux * h * 0.55]];
  P.el('polygon', {points: pt.map(q => q[0] + ',' + -q[1]).join(' '), fill: color}, g);
  return g;
}
const DE_BLUE = '#58C4DD', DE_YEL = '#FFFF00', DE_RED = '#FC6255', DE_GREY = '#BBBBBB';

// Redo 5 Nov. A first play of a line that unlocks several beats plays them in order (as Video 3 b1)
const DE_from = (P, played, k) => { let f = k; for (;;) { const b = P.bar.querySelector('button[data-k="' + (f - 1) + '"]'); if (f - 1 <= played || !b || b.dataset.state === 'lock') return f; f--; } };
const DE_chain = (P, plan, rest, from, k) => { const list = []; for (let b = from; b <= k; b++) { list.push([1, () => P.press(b), 0], ...plan(b)); if (b < k) list.push([1, () => rest(b)]); } return list; };
// which rows of a list of 27 stay when it shortens. rank: place when sorted (letter order if none). named: the rows that stay, top to bottom. Dots go at the first gap.
const DE_plan = (rank, named) => { const gaps = named.map((v, j) => j && rank[v] !== rank[named[j - 1]] + 1 ? j : -1).filter(j => j > 0); return {rank, named, gaps, slot: j => j + gaps.filter(g => g <= j).length}; };
const DE_ID = [...Array(27).keys()];
const DE_sortRank = vals => { const order = vals.map((_, i) => i).sort((a, b) => vals[b] - vals[a]), rank = []; order.forEach((v, r) => { rank[v] = r; }); return {order, rank}; };
// a list of 27 rows: first all of them in letter order (letters staggered, to keep font size 19), then sorted, then shortened to a few rows and dots.
// o = {top, lx, zx, vx, bu, y0, pitch, parent, hit, axis, zero}. set(vals, plan, e1 sort, e2 shorten, grow, fmt, color(i, v)) paints it. A row left out cannot be clicked once it has gone.
function DE_list(P, o) {
  const F = SP.SERIF, g = P.el('g', {}, o.parent), PA = 0.172, G = '#BBBBBB';
  const zero = o.zero ? P.el('line', {stroke: '#888888', 'stroke-width': 0.018}, g) : null;
  const rows = DE_ID.map(i => {
    const R = P.el('g', {}, g); R.dataset.h = (o.hit || 'b') + i; R.style.cursor = 'pointer';
    return {R, hit: SP.rect(P, o.lx - 0.2, 0, (o.vx || o.zx + 2) + 0.5 - o.lx, PA, {fill: 'transparent'}, R), ax: o.axis ? P.el('line', {x1: o.zx, x2: o.zx + o.axis, stroke: '#888888', 'stroke-width': 0.018}, R) : null, bar: P.el('rect', {}, R), out: o.outline ? P.el('rect', {fill: 'none', stroke: G, 'stroke-width': 0.022}, R) : null, t: P.text(SAMPLING.itos[i], o.lx, 0, 19, G, F, 'middle', R), v: o.vx ? P.text('', o.vx, 0, 30, SP.WHITE, F, 'middle', R) : null};
  });
  const dots = [0, 1].map(() => { const d = P.el('g', {}, g); SP.vdots(P, o.lx, 0, d, G); if (o.vx) SP.vdots(P, o.vx, 0, d); d.style.pointerEvents = 'none'; return d; });
  const set = (vals, S, e1, e2, grow, fmt, color, outl) => {
    const y1 = v => { const j = S.named.indexOf(v); return j < 0 ? null : o.y0 - S.slot(j) * o.pitch; };
    rows.forEach((r, i) => {
      const a = o.top - i * PA, b = o.top - S.rank[i] * PA, s = y1(i), z = s === null ? b : s, y = SP.mix(SP.mix(a, b, e1), z, e2), h = SP.mix(0.13, 0.26, e2), v = vals[i] * o.bu * grow, gone = s === null;
      r.hit.setAttribute('y', -(y + (e2 > 0.5 ? o.pitch : PA) / 2)); r.hit.setAttribute('height', e2 > 0.5 ? o.pitch : PA);
      r.bar.setAttribute('x', v >= 0 ? o.zx : o.zx + v); r.bar.setAttribute('width', Math.abs(v)); r.bar.setAttribute('y', -(y + h / 2)); r.bar.setAttribute('height', h);
      r.bar.setAttribute('fill', color ? color(i, vals[i]) : vals[i] >= 0 ? DE_BLUE : DE_RED);
      if (r.ax) { r.ax.setAttribute('y1', -y); r.ax.setAttribute('y2', -y); }
      if (r.out) { const w = outl ? outl[i] * o.bu * grow : 0; r.out.setAttribute('x', o.zx); r.out.setAttribute('width', w); r.out.setAttribute('y', -(y + h / 2 + 0.02)); r.out.setAttribute('height', h + 0.04); }
      const st = SP.mix(i % 2, S.rank[i] % 2, e1) * (1 - e2);
      r.t.setAttribute('x', o.lx + st * 0.2); r.t.setAttribute('y', -y); r.t.setAttribute('font-size', SP.mix(19, 30, e2) * 0.0115);
      if (r.v) { r.v.setAttribute('y', -y); r.v.textContent = fmt ? fmt(vals[i], i) : ''; r.v.setAttribute('opacity', e2); }
      SP.fade(r.R, gone ? 1 - e2 : 1); r.R.style.pointerEvents = gone && e2 > 0.5 ? 'none' : 'auto';
    });
    if (zero) { zero.setAttribute('x1', o.zx); zero.setAttribute('x2', o.zx); zero.setAttribute('y1', -SP.mix(o.top + 0.15, o.y0 + 0.28, e2)); zero.setAttribute('y2', -SP.mix(o.top - 26 * PA - 0.15, o.y0 - S.named.length * o.pitch - 0.0, e2)); }
    dots.forEach((d, q) => { const j = S.gaps[q]; if (j === undefined) { SP.fade(d, 0); return; } SP.to(d, 0, o.y0 - (S.slot(j) - 1) * o.pitch); SP.fade(d, e2); });
  };
  return {g, rows, set, zero, y: i => o.top - i * PA};
}

// D2 · Karpathy: jq never occurs, so P = 0, log 0 = -inf, and the loss is infinite. Add a fake count to every cell;
// the more you add, the flatter (more uniform) each row. "we get infinite loss" (1:01:11).
// "the more you add here the more uniform model you're going to have" (1:02:12).
// Step 0: the counts as they are (N + 0): q after j is 0, so 'andrejq' is inf. Step 1: N + 1, the yellow fake counts.
// Moves: M12 (the fake count stacks on each bar), M29 (a ghost of the N + 0 row), M26 (N blue, the fake count yellow).
STEPVIS['2:d2'] = n => {
  const ITOS = SAMPLING.itos, IX = c => ITOS.indexOf(c), N = SAMPLING.N, J = IX('j'), Q = IX('q'), FAKE = [0, 1, 10, 1000];
  const PA = pairsOf(['andrejq']), S = N[J].reduce((a, b) => a + b, 0), JQ = PA.findIndex(([a, b]) => a + b === 'jq');
  const P = stepPanel(['P = (N+1).float()'], 'Point at a bar to read it.', k => go(k));
  P.zero = true;
  const F = SP.SERIF, WH = SP.WHITE;
  const W = 0.36, GAP = 0.08, X0 = -5.2, RB = 0.75, PS = 3.8, PX = -6.2, PW = 0.7, PG = 0.28, PB = -3.1, LS = 0.32, CAP = 2.6;
  const bx = i => X0 + i * (W + GAP) - W / 2, px = i => PX + i * (PW + PG);
  let f = 0, shown = null;
  const head = DE_spans(P, [], -6.66, 3.45, 34);
  P.text('P[j]', -6.66, 2.2, 34, WH, F);
  P.text('after j', -6.66, 1.75, 28, DE_GREY, F);
  // the flat row: every cell 1/27
  const uy = RB + PS / 27;
  P.el('line', {x1: bx(0) - 0.05, x2: bx(26) + W + 0.05, y1: -uy, y2: -uy, stroke: '#888888', 'stroke-width': 0.02, 'stroke-dasharray': '0.08 0.08'});
  P.text('1/27', bx(0) - 0.12, uy, 26, '#888888', F, 'end');
  const P0 = N[J].map(v => v / S);
  const ghost = P.group();
  P0.forEach((v, i) => P.el('rect', {x: bx(i), y: -(RB + v * PS), width: W, height: v * PS, fill: 'none', stroke: '#888888', 'stroke-width': 0.02}, ghost));
  ghost.style.pointerEvents = 'none';
  const rb = ITOS.map((c, i) => { const r = P.el('rect', {fill: DE_BLUE, 'fill-opacity': 0.85}); r.dataset.r = i; return r; });
  const ry = ITOS.map((c, i) => { const r = P.el('rect', {fill: DE_YEL, 'fill-opacity': 0.9}); r.dataset.r = i; return r; });
  ITOS.forEach((c, i) => P.text(c, bx(i) + W / 2, RB - 0.3, 30, c === 'q' ? DE_RED : WH, F, 'middle'));
  // -log P of each pair in 'andrejq'
  P.text("−log P, 'andrejq'", PX, -0.2, 30, DE_GREY, F);
  PA.forEach(([a, b], i) => P.text(a + b, px(i) + PW / 2, PB - 0.3, 30, i === JQ ? DE_RED : WH, F, 'middle'));
  const pb = PA.map((_, i) => { const r = P.el('rect', {'fill-opacity': 0.85}); r.dataset.p = i; return r; });
  // f = 0: the empty q cell points at the infinite bar
  const zeroG = P.group();
  P.text('0', bx(Q) + W / 2, RB + 0.2, 30, DE_RED, F, 'middle', zeroG);
  DE_arrow(P, [bx(Q) + W / 2 - 0.1, RB - 0.5], [px(JQ) + PW + 0.12, PB + CAP + 0.05], DE_RED, zeroG);
  P.text('log 0 = −inf', bx(Q) + 0.05, RB - 0.95, 30, DE_RED, F, 'start', zeroG);
  P.text('inf', px(JQ) + PW / 2, PB + CAP + 0.25, 34, DE_RED, F, 'middle', zeroG);
  zeroG.style.pointerEvents = 'none';
  // the loss, and P[j, q] as a fraction: the real count (blue) plus the fake count (yellow)
  const serif = (x, y, fs, a) => { const t = P.text('', x, y, fs, WH, F, a || 'start'); return t; };
  const lossT = serif(2.0, -1.0, 36);
  P.text('P[j, q] =', 2.0, -1.95, 34, WH, F);
  const num = serif(4.95, -1.65, 34, 'middle'), den = serif(4.95, -2.27, 34, 'middle');
  P.el('line', {x1: 3.75, x2: 6.15, y1: 1.95, y2: 1.95, stroke: WH, 'stroke-width': 0.025});
  const res = serif(3.75, -2.8, 34);
  const own = P.text('', 6.81, -3.72, 24, DE_GREY, F, 'end');
  // f > 0: the same link, now to a finite bar
  const linkG = P.group(), linkT = P.text('', bx(Q) + 0.05, RB - 0.95, 30, DE_YEL, F, 'start');
  linkG.style.pointerEvents = 'none'; linkT.style.pointerEvents = 'none';
  const pairLoss = g => PA.map(([a, b]) => { const r = N[IX(a)], s = r.reduce((x, y) => x + y, 0) + 27 * g; return -Math.log((r[IX(b)] + g) / s); });
  const geo = g => {
    const d = S + 27 * g, pl = pairLoss(g);
    return {
      b: N[J].map((v, i) => [bx(i), RB, W, v / d * PS]),
      y: N[J].map((v, i) => [bx(i), RB + v / d * PS, W, g ? Math.max(g / d * PS, 0.025) : 0]),
      p: pl.map((v, i) => [px(i), PB, PW, isFinite(v) ? Math.min(v * LS, CAP) : CAP]), pl,
    };
  };
  const lossOf = pl => pl.reduce((x, y) => x + y, 0) / pl.length;
  // one idea per move: the row changes, hold, the -log P bars and the loss change, hold, the link lands
  let A = null, B = null, fA = 0;
  function frame(mv, t) {
    const e0 = mv > 0 ? 1 : SP.smooth(t), e1 = mv > 1 ? 1 : mv < 1 ? 0 : SP.smooth(t), e2 = mv > 2 ? 1 : mv < 2 ? 0 : SP.smooth(t);
    A.b.forEach((g, i) => SP.put(rb[i], SP.mixG(g, B.b[i], e0))); A.y.forEach((g, i) => SP.put(ry[i], SP.mixG(g, B.y[i], e0)));
    A.p.forEach((g, i) => { SP.put(pb[i], SP.mixG(g, B.p[i], e1)); pb[i].setAttribute('fill', isFinite(e1 < 0.5 ? A.pl[i] : B.pl[i]) ? '#DDDDDD' : DE_RED); });
    const g0 = fA ? 1 : 0, g1 = f ? 1 : 0, z0 = 1 - g0, z1 = 1 - g1;
    SP.fade(ghost, SP.mix(g0, g1, e0));
    SP.fade(zeroG, z1 >= z0 ? (z1 > z0 ? e1 : z1) : 1 - e1);
    const L = lossOf(e1 >= 0.5 ? B.pl : A.pl);
    lossT.textContent = "loss('andrejq') = " + (isFinite(L) ? L.toFixed(4) : 'inf'); lossT.setAttribute('fill', isFinite(L) ? WH : DE_RED);
    SP.fade(linkG, e2); SP.fade(linkT, e2);
  }
  function draw(ms) {   // every bar goes to the fake count f, in separate moves
    const fc = f ? DE_YEL : DE_RED, first = !shown;
    A = shown || geo(f); fA = first ? f : fA; B = geo(f); shown = B;
    DE_set(head, [['P = (', '#FFFFFF'], ['N', DE_BLUE], [' + ', '#FFFFFF'], [String(f), fc], [').float()', '#FFFFFF']]);
    DE_set(num, [['0', DE_BLUE], [' + ', WH], [String(f), fc]]);
    DE_set(den, [[String(S), DE_BLUE], [' + ', WH], [String(27 * f), fc]]);
    const pq = f / (S + 27 * f);
    res.textContent = '= ' + (f ? pq.toPrecision(3) : '0'); res.setAttribute('fill', f ? WH : DE_RED);
    P.bar.querySelectorAll('[data-f]').forEach(x => x.setAttribute('aria-pressed', String(+x.dataset.f === f)));
    linkG.textContent = '';
    if (f) DE_arrow(P, [bx(Q) + W / 2 - 0.1, RB - 0.5], [px(JQ) + PW + 0.12, PB + B.p[JQ][3] + 0.05], DE_YEL, linkG);
    linkT.textContent = f ? '−log P = ' + B.pl[JQ].toFixed(2) : '';
    const done = () => { fA = f; };
    if (first) { frame(3, 1); done(); return; }
    SP.moves(P, [[ms, t => frame(0, t), 500], [ms, t => frame(1, t), 300], [400, t => frame(2, t)], [1, () => { frame(3, 1); done(); }]]);
  }
  function go(k) {
    f = k ? 1 : 0;
    P.bar.querySelectorAll('[data-f]').forEach(x => { if (k) delete x.dataset.state; else x.dataset.state = 'lock'; });
    draw(1000);
  }
  FAKE.forEach(v => {
    const b = el('button', null, 'N + ' + v); b.type = 'button'; b.dataset.f = v;
    b.addEventListener('click', () => { if (P.at === 0 && P.lockMsg) { P.say(P.lockMsg(1)); return; } f = v; draw(900); });
    P.bar.appendChild(b);
  });
  const read = e => {
    const d = e.target.dataset || {}, g = geo(f), dd = S + 27 * f;
    if (d.r !== undefined) { const i = +d.r; P.say('j then <em>' + ITOS[i] + '</em>: (' + N[J][i] + ' + ' + f + ') / ' + dd + ' = <em>' + ((N[J][i] + f) / dd).toFixed(5) + '</em>'); }
    else if (d.p !== undefined) P.say('<em>' + PA[+d.p].join('') + '</em>: −log P = <em>' + (isFinite(g.pl[+d.p]) ? g.pl[+d.p].toFixed(4) : 'inf') + '</em>');
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  function ownP() {   // P has 729 values: only its type comes back from the Mac
    const x = ownName(n, 'd2', 'P');
    own.textContent = x ? 'your P: ' + x[1] + ' · bars: reference N' : 'reference N from names.txt';
  }
  ownP(); P.press(0); go(0);
  LIVE_UPD.push(ownP);
  return P.box;
};
UNLOCK['2:d2'] = {beats: [[/\bP\s*=\s*(\(\s*N\s*\+\s*1\s*\)|\(\s*1\s*\+\s*N\s*\)|N\.float\(\)\s*\+\s*1\b|torch\.add\(\s*N\s*,\s*1\s*\))/]], show: ['P = (N+1).float()']};

// E1 · Karpathy: one word packs several examples. In emma there are 5. The first letter of each pair goes in,
// the second is the label, and the net should give that label a high probability.
// "the desired label is integer five" (1:07:23). "five separate input examples" (1:07:47).
// Step 5 is the goal: for each input, the bar of its label should be high (M30-style target bars, M37 emma).
STEPVIS['2:e1'] = n => {
  const ITOS = SAMPLING.itos, CH = ['.', 'e', 'm', 'm', 'a', '.'], IX = CH.map(c => ITOS.indexOf(c)), XS = IX.slice(0, 5), YS = IX.slice(1);
  const P = stepPanel(['chs', 'zip(chs, chs[1:])', 'xs.append(ix1)', 'ys.append(ix2)', 'goal'], 'Point at a number or a row to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, [['xs', 'data'], ['xenc', 'data'], ['W', 'learned'], ['exp, normalise', 'recipe'], ['ys', 'target']], 'xs', {plainRecipe: true});
  const F = SP.SERIF, WH = SP.WHITE, REST = 99, PR = DG.probs5;
  const CX = i => -3.75 + i * 1.5, CY = 2.4, SX = j => -2.5 + j * 1.25, XY = 0.05, YY = -1.0, S1 = 0.72, TX = -3.7, TY = 0.1;
  const heads = SP.heads(P, [["chs = ['.'] + list('emma') + ['.']", DE_BLUE], ['for ch1, ch2 in zip(chs, chs[1:]):', DE_BLUE],
    ['xs.append(ix1)   # the input', DE_BLUE], ['ys.append(ix2)   # the label', DE_YEL], ['# want: P(label) high', DE_YEL]]);
  // everything above the goal sits in one group, so that in beat 5 it shrinks aside and stays
  const top = P.group(), chips = P.el('g', {}, top);
  CH.forEach((c, i) => {
    SP.rect(P, CX(i) - 0.4, CY + 0.4, 0.8, 0.8, {fill: 'none', stroke: '#888888', 'stroke-width': 0.03}, chips);
    P.text(c, CX(i), CY, 48, WH, F, 'middle', chips);
    P.text(String(IX[i]), CX(i), CY - 0.7, 32, DE_GREY, F, 'middle', chips);
  });
  const pairs = [];
  for (let j = 0; j < 5; j++) {   // one bracket per pair, at two depths so the ends do not touch
    const y = CY - 1.1 - (j % 2) * 0.32, g = P.el('g', {}, top);
    P.el('path', {d: 'M ' + (CX(j) + 0.06) + ' ' + -(y + 0.15) + ' V ' + -y + ' H ' + (CX(j + 1) - 0.06) + ' V ' + -(y + 0.15), fill: 'none', stroke: DE_BLUE, 'stroke-width': 0.03}, g);
    P.text(CH[j] + CH[j + 1], (CX(j) + CX(j + 1)) / 2, y - 0.2, 28, DE_BLUE, F, 'middle', g);
    pairs.push(g);
  }
  const lx = P.text('xs = [', SX(0) - 0.45, XY, 38, DE_BLUE, F, 'end', top), ly = P.text('ys = [', SX(0) - 0.45, YY, 38, DE_YEL, F, 'end', top);
  const rx = P.text(']', SX(4) + 0.45, XY, 38, DE_BLUE, F, 'start', top), ry = P.text(']', SX(4) + 0.45, YY, 38, DE_YEL, F, 'start', top);
  const xn = XS.map((v, j) => { const t = P.text(String(v), 0, 0, 38, DE_BLUE, F, 'middle', top); t.dataset.x = j; t.style.cursor = 'pointer'; return t; });
  const yn = YS.map((v, j) => { const t = P.text(String(v), 0, 0, 38, DE_YEL, F, 'middle', top); t.dataset.y = j; t.style.cursor = 'pointer'; return t; });
  const arrows = XS.map((v, j) => { const g = DE_arrow(P, [SX(j), XY - 0.27], [SX(j), YY + 0.27], '#888888', top); g.style.pointerEvents = 'none'; return g; });
  const exBox = SP.box(P, [SX(0) - 0.42, XY + 0.34, 0.84, XY - YY + 0.68], top); exBox.style.pointerEvents = 'none';
  // the goal, for the first example: the net's 27 probabilities now (random W), then his target list beside it: 0 per row, a full bar and 1 on the label
  const LAB = YS[0], NAMED = [0, 1, 2, 3, 4, 5, 26], PLAN27 = DE_plan(DE_ID, NAMED), now = PR.slice(0, 27), want = DE_ID.map(i => +(i === LAB));
  const goal = P.group(), BU = 1.7, Y0L = 2.15, PL = 0.5;
  const mk = (x, hit) => DE_list(P, {top: 2.4, lx: x + 0.25, zx: x + 0.56, vx: x + 2.75, bu: BU, y0: Y0L, pitch: PL, parent: goal, hit, axis: 1.7});
  const LN = mk(-0.2, 'n'), LW = mk(3.2, 'g');
  const frames = [-0.2, 3.2].map((x, q) => SP.rect(P, x, Y0L + 0.3, 3.15, 7 * PL + 0.6, {fill: 'none', stroke: q ? DE_YEL : DE_BLUE, 'stroke-width': 0.022, rx: 0.05}, goal));
  frames.forEach(f => { f.style.pointerEvents = 'none'; });
  const nameN = P.text('P now', -0.2, Y0L + 0.62, 34, DE_BLUE, F, 'start', goal), nameW = P.text('want', 3.2, Y0L + 0.62, 34, DE_YEL, F, 'start', goal);
  const slotY = Y0L - PLAN27.slot(NAMED.indexOf(LAB)) * PL;
  const bN = SP.drawBox(P, [-0.14, slotY + PL / 2 - 0.02, 3.03, PL - 0.04], goal), bW = SP.drawBox(P, [3.26, slotY + PL / 2 - 0.02, 3.03, PL - 0.04], goal);
  [bN.el, bW.el, nameN, nameW].forEach(x => { x.style.pointerEvents = 'none'; });
  const fN = (v, i) => v.toFixed(2), fW = v => String(v);
  const cN = i => i === LAB ? DE_YEL : DE_BLUE, cW = () => DE_YEL;
  const brace = P.text("'.' goes in, 'e' is the label", -0.2, Y0L - 7 * PL - 0.72, 32, WH, F, 'start', goal);
  brace.style.pointerEvents = 'none';
  LN.rows[LAB].t.setAttribute('fill', DE_YEL); LW.rows[LAB].t.setAttribute('fill', DE_YEL);
  const fly = (t, from, to, e) => { t.setAttribute('x', SP.mix(from[0], to[0], e)); t.setAttribute('y', -SP.mix(from[1], to[1], e)); t.setAttribute('opacity', e > 0 ? 1 : 0); t.style.pointerEvents = e > 0.5 ? 'auto' : 'none'; };
  function frame(k, mv, t) {
    const at = SP.at(mv, t), A = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, k === i + 1 ? (mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    pairs.forEach((g, j) => SP.fade(g, A(2, 0, [j * 0.15, 0.4 + j * 0.15])));
    SP.fade(lx, A(3, 0)); SP.fade(rx, A(3, 0)); SP.fade(ly, A(4, 0)); SP.fade(ry, A(4, 0));
    xn.forEach((x, j) => fly(x, [CX(j), CY - 0.7], [SX(j), XY], A(3, 1, [j * 0.15, 0.4 + j * 0.15])));
    yn.forEach((x, j) => fly(x, [CX(j + 1), CY - 0.7], [SX(j), YY], A(4, 1, [j * 0.15, 0.4 + j * 0.15])));
    const arr = A(5, 0), sh = A(5, 1), ln = A(5, 2), lw = A(5, 3), e2 = A(5, 4), box = A(5, 5);
    arrows.forEach((g, j) => SP.fade(g, k === 5 && mv === 0 ? SP.part([j * 0.15, 0.4 + j * 0.15], t) : arr));
    // the source stays: smaller and dim, and the first example keeps its box
    SP.to(top, SP.mix(0, TX, sh), SP.mix(0, TY, sh), SP.mix(1, S1, sh));
    SP.dim(chips, sh, 0.3); pairs.forEach((g, j) => SP.fade(g, A(2, 0, [j * 0.15, 0.4 + j * 0.15]) * SP.mix(1, 0.3, sh)));
    SP.fade(exBox, box > 0 ? 1 : 0); exBox.setAttribute('stroke-dasharray', '1 1'); exBox.setAttribute('pathLength', 1); exBox.setAttribute('stroke-dashoffset', 1 - box);
    SP.fade(goal, ln > 0 ? 1 : 0); goal.style.pointerEvents = ln > 0.5 ? 'auto' : 'none';
    SP.fade(LN.g, ln); SP.fade(LW.g, lw);
    LN.set(now, PLAN27, 0, e2, ln, fN, cN); LW.set(want, PLAN27, 0, e2, lw, fW, cW);
    frames.forEach((f, q) => SP.fade(f, (q ? lw : ln) * e2));
    SP.fade(nameN, ln * e2); SP.fade(nameW, lw * e2);
    bN.set(box); bW.set(box); SP.fade(brace, box);
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[500, m(1, 0)]],
    2: [[1400, m(2, 0)]],
    3: [[300, m(3, 0), 200], [1400, m(3, 1)]],
    4: [[300, m(4, 0), 200], [1400, m(4, 1)]],
    5: [[900, m(5, 0), 400], [1000, m(5, 1), 400], [700, m(5, 2), 500], [700, m(5, 3), 900], [1000, m(5, 4), 400], [800, m(5, 5)]],
  })[k];
  let cur = 0, played = 0;
  function own() {   // a page run sends a list of 5 as 'list of 5: 0, 5, 13, ...'; only the lists on screen are named
    const nms = cur >= 4 ? ['xs', 'ys'] : cur === 3 ? ['xs'] : [], noteEl = strip.el.querySelector('.note');
    const got = nms.map(nm => { const x = ownLocal(n, 'e1', nm); return x ? SP.ints(String(x[1]).replace(/^list of \d+:/, '')) : null; });
    noteEl.style.color = '';
    if (!nms.length) { strip.note(''); return; }
    if (got.every(g => !g)) { strip.note('Run checks: your ' + nms.join(' and ') + ' show here.'); return; }
    const same = got.every((g, i) => g && g.length >= 3 && g.every((v, j) => v === [XS, YS][i][j]));
    strip.note(nms.map((nm, i) => 'your ' + nm + ': ' + ((got[i] || []).join(', ') || 'empty')).join(' · ') + (same ? ' · the same' : ' · not the same'));
    if (!same) noteEl.style.color = DE_RED;
  }
  function go(k) {
    cur = k; own();
    if (!k) { played = 0; clearTimeout(P.timer); frame(0, REST, 1); return; }
    const f = DE_from(P, played, k), list = f < k ? DE_chain(P, plan, b => frame(b, REST, 1), f, k) : plan(k);   // the ys line unlocks beats 4 and 5 together: the first play shows beat 4 first
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => frame(k, REST, 1)]], 450);
  }
  const read = e => {
    const d = e.target.dataset || {}, h = e.target.closest && e.target.closest('[data-h]'), hh = h ? h.dataset.h : '';
    if (d.x !== undefined) P.say('xs[' + d.x + '] = <em>' + XS[+d.x] + '</em>: the input "' + CH[+d.x] + '" of the pair ' + CH[+d.x] + CH[+d.x + 1]);
    else if (d.y !== undefined) { const j = +d.y; P.say(P.at >= 5 ? 'when <em>' + XS[j] + '</em> ("' + CH[j] + '") goes in, label <em>' + YS[j] + '</em> ("' + CH[j + 1] + '") has P = ' + PR[j * 27 + YS[j]].toFixed(4) + ' now. Want: near 1' : 'ys[' + j + '] = <em>' + YS[j] + '</em>: the label "' + CH[j + 1] + '" that comes after "' + CH[j] + '"'); }
    else if (hh && P.at >= 5) { const i = +hh.slice(1); P.say('"." then "' + esc(ITOS[i]) + '": P now <em>' + now[i].toFixed(4) + '</em>, want <em>' + want[i] + '</em>'); }
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(own);
  return P.box;
};
UNLOCK['2:e1'] = {beats: [[ANY], [ANY], [/\bxs\s*(\.append\(|\+=|\.extend\(|=\s*xs\s*\+)/], [/\bys\s*(\.append\(|\+=|\.extend\(|=\s*ys\s*\+)/], [/\bys\s*(\.append\(|\+=|\.extend\(|=\s*ys\s*\+)/]],
  show: ['chs', 'zip(chs, chs[1:])', 'xs.append(ix1)', 'ys.append(ix2)', 'ys.append(ix2)'], checks: [3, 4]};

// E2 · Karpathy: a net cannot take an index like 13. Turn it into 27 numbers: all 0 but a 1 at that index, as floats.
// "you can't just plug an integer index into a neural net" (1:10:15). "the appropriate bit is turned on as a one" (1:12:26).
// Moves: M22 (a neuron is a circle; its brightness is its number), M01 (row 1 lifts out into the net's 27 inputs, ghost stays).
STEPVIS['2:e2'] = n => {
  const ITOS = SAMPLING.itos, XS = [0, 5, 13, 13, 1], PAIRS = ['.e', 'em', 'mm', 'ma', 'a.'], FR = 1, REST = 99;
  const P = stepPanel(['xs', 'F.one_hot(xs, 27)', '.float()', 'xenc.shape'], 'Point at a circle to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, [['xs', 'data'], ['xenc', 'data'], ['W', 'learned'], ['exp, normalise', 'recipe'], ['ys', 'target']], 'xenc', {plainRecipe: true});
  const F = SP.SERIF, WH = SP.WHITE;
  const heads = SP.heads(P, [['xs = tensor([0, 5, 13, 13, 1])', DE_BLUE], ['F.one_hot(xs, num_classes=27)', DE_BLUE],
    ['xenc = F.one_hot(xs, num_classes=27).float()', DE_YEL], ['xenc.shape', DE_YEL]]);
  // the grid: first its true size, 5 x 27, then 135 digits shorten to the columns the rows use, dots between them
  const C = 0.37, GX = -5.5, Y0 = 1.95, RH = 0.5, R = 0.14, SX0 = -3.0, CS = 0.68, RS = 0.21, SLOT = [0, 1, 2, null, 5, null, 13, null, 26];
  const KX = 5.6, KT = 2.35, KS = 0.17, KR = 0.072;
  const sx = j => { let s = SLOT.indexOf(j); if (s < 0) s = j < 5 ? 3 : j < 13 ? 5 : 7; return SX0 + s * CS + CS / 2; }, shown = j => SLOT.includes(j);
  const cx = (j, e) => SP.mix(GX + j * C + C / 2, sx(j), e), ry = i => Y0 - i * RH, ky = j => KT - j * KS;
  const gridG = P.group(), heads2 = ITOS.map(c => P.text(c, 0, Y0 + 0.5, 22, DE_GREY, F, 'middle', gridG));
  const xsT = XS.map((v, i) => { const t = P.text(String(v), 0, ry(i), 34, DE_BLUE, F, 'end'); t.dataset.x = i; return t; });
  const circ = [], digs = [];
  for (let i = 0; i < 5; i++) for (let j = 0; j < 27; j++) {
    const c = P.el('circle', {cy: -ry(i), fill: WH, stroke: '#666666', 'stroke-width': 0.015}, gridG); c.dataset.c = i * 27 + j; circ.push(c);
    const d = P.text('', 0, ry(i), 30, '#BBBBBB', F, 'middle', gridG); d.style.pointerEvents = 'none'; digs.push(d);
  }
  const hd = [3, 5, 7].map(s => { const g = P.el('g', {}, gridG); for (let i = 0; i < 5; i++) SP.hdots(P, SX0 + s * CS + CS / 2, ry(i), g); return g; });
  hd.forEach(g => { g.style.pointerEvents = 'none'; });
  // each index flies to its column and switches that circle on
  const fl = XS.map(v => { const t = P.text(String(v), 0, 0, 34, DE_YEL, F, 'middle'); t.style.pointerEvents = 'none'; return t; });
  // the net's 27 inputs: a column of thin circles
  const kcol = P.group();
  P.text('27 inputs', KX, KT + 0.38, 30, DE_GREY, F, 'middle', kcol);
  const kc = ITOS.map((c, j) => { const e = P.el('circle', {cx: KX, cy: -ky(j), r: KR, fill: WH, stroke: '#888888', 'stroke-width': 0.014}, kcol); e.dataset.k = j; return e; });
  const klab = P.text('', KX + 0.2, ky(XS[FR]), 30, WH, F, 'start', kcol);
  // step 1: the bare index does not fit the 27 inputs
  const why = P.group();
  const whyN = P.text(String(XS[FR]), 0, 0, 38, DE_RED, F, 'middle', why);
  const whyX = P.text('×', KX - 0.5, ky(13), 48, DE_RED, F, 'middle', why);
  const whyT = P.text('27 inputs, not one number', KX - 0.5, ky(13) - 0.55, 30, DE_RED, F, 'end', why);
  why.style.pointerEvents = 'none';
  // step 2: row FR lifts out into the column; its ghost stays in the grid. Lifted row and column share a yellow box
  const fan = ITOS.map(() => P.el('circle', {fill: WH, stroke: DE_YEL, 'stroke-width': 0.02}));
  fan.forEach(c => { c.style.pointerEvents = 'none'; });
  const lbox = P.group();
  SP.box(P, [SX0 - 0.02, ry(FR) + RH / 2 - 0.02, 9 * CS + 0.04, RH - 0.04], lbox);
  SP.box(P, [KX - KR - 0.07, ky(0) + KR + 0.07, 2 * KR + 0.14, 26 * KS + 2 * KR + 0.14], lbox);
  lbox.style.pointerEvents = 'none';
  const dt = P.text('', SX0, ry(4) - 1.3, 34, DE_GREY, F);
  // step 4: curly braces on the shortened grid
  const pl = PAIRS.map((s, i) => P.text(s, SX0 - 0.72, ry(i), 28, DE_GREY, F, 'end'));
  const bb = SP.brace(P, SX0, ry(4) - 0.34, SX0 + 9 * CS, ry(4) - 0.34, '27 characters', {fs: 32, gap: 0.2, depth: 0.16});
  const bl = SP.brace(P, SX0 - 1.25, ry(0) + 0.25, SX0 - 1.25, ry(4) - 0.25, '5 examples', {fs: 32, gap: 0.16, depth: 0.16, anchor: 'end'});
  const sh = P.text('xenc.shape = (5, 27)', SX0, ry(4) - 1.95, 42, DE_YEL, F);
  [bb.g, bl.g, sh, dt, ...pl].forEach(x => { x.style.pointerEvents = 'none'; });
  function frame(k, mv, t) {
    const at = SP.at(mv, t), A = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, k === i + 1 ? (mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    const show = A(2, 0), e = A(2, 2), lift = A(2, 3), on = A(3, 0) > 0.5, tag = A(2, 4);
    SP.fade(gridG, show);
    gridG.style.pointerEvents = show > 0.5 ? 'auto' : 'none';
    xsT.forEach(x => x.setAttribute('x', SP.mix(GX - 0.15, SX0 - 0.18, e)));
    heads2.forEach((x, j) => { x.setAttribute('x', cx(j, e)); x.setAttribute('font-size', SP.mix(22, 30, e) * 0.0115); SP.fade(x, shown(j) ? 1 : 1 - e); });
    hd.forEach(g => SP.fade(g, e));
    for (let i = 0; i < 5; i++) for (let j = 0; j < 27; j++) {
      const c = circ[i * 27 + j], d = digs[i * 27 + j], one = XS[i] === j, lit = one ? A(2, 1, [0.25 + i * 0.13, 0.4 + i * 0.13]) : 0, x = cx(j, e), v = shown(j);
      c.setAttribute('cx', x); c.setAttribute('r', SP.mix(R, RS, e)); c.setAttribute('fill-opacity', lit); SP.fade(c, v ? 1 : 1 - e);
      c.style.pointerEvents = !v && e > 0.5 ? 'none' : 'auto';
      d.setAttribute('x', x); d.textContent = (one ? '1' : '0') + (on ? '.' : ''); d.setAttribute('fill', one ? '#000000' : '#BBBBBB'); SP.fade(d, v ? e : 0);
    }
    fl.forEach((x, i) => {
      const w = A(2, 1, [0.02 + i * 0.13, 0.27 + i * 0.13]);
      x.setAttribute('x', SP.mix(GX - 0.35, cx(XS[i], 0), w)); x.setAttribute('y', -(ry(i) + 0.3 * Math.sin(Math.PI * w)));
      SP.fade(x, w > 0 && w < 1 ? 1 : 0);
    });
    // the 27 inputs: empty until row FR lifts into them
    kc.forEach((c, j) => c.setAttribute('fill-opacity', j === XS[FR] && lift >= 1 ? 1 : 0));
    SP.fade(lbox, lift); klab.textContent = lift >= 1 ? ITOS[XS[FR]] + ' = ' + XS[FR] : '';
    fan.forEach((c, j) => {
      c.setAttribute('cx', SP.mix(sx(j), KX, lift)); c.setAttribute('cy', -SP.mix(ry(FR), ky(j), lift)); c.setAttribute('r', SP.mix(RS, KR, lift));
      c.setAttribute('fill-opacity', j === XS[FR] ? 1 : 0); SP.fade(c, lift > 0 && lift < 1 ? 1 : 0);
    });
    // beat 1: the bare index flies at the inputs and bounces off. The result stays until the next beat
    const w = k === 1 ? A(1, 0) : 0;
    whyN.setAttribute('x', SP.mix(GX + 0.4, KX - 0.5, w)); whyN.setAttribute('y', -SP.mix(ry(FR), ky(13) + 0.5, w));
    SP.fade(whyN, k === 1 && w > 0 ? 1 : 0); SP.fade(whyX, k === 1 ? A(1, 1) : 0); SP.fade(whyT, k === 1 ? A(1, 1) : 0);
    dt.textContent = 'dtype: ' + (on ? 'float32' : 'int64'); dt.setAttribute('fill', on ? DE_YEL : DE_GREY); SP.fade(dt, tag);
    SP.fade(bb.g, A(4, 0)); SP.fade(bl.g, A(4, 0)); pl.forEach(x => SP.fade(x, A(4, 0))); SP.fade(sh, A(4, 1));
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[800, m(1, 0), 250], [500, m(1, 1)]],
    2: [[500, m(2, 0), 200], [1700, m(2, 1), 900], [1000, m(2, 2), 500], [1200, m(2, 3), 300], [350, m(2, 4)]],
    3: [[700, m(3, 0)]],
    4: [[700, m(4, 0), 400], [500, m(4, 1)]],
  })[k];
  let cur = 0, played = 0;
  function own() {   // only what the step on screen shows: no xenc at step 1, no float32 before step 3
    const x = ownName(n, 'e2', 'xenc'), fl2 = x && /float32/.test(x[1]), noteEl = strip.el.querySelector('.note');
    noteEl.style.color = x && !fl2 && cur >= 2 ? DE_RED : '';
    if (cur < 2) { strip.note(''); return; }
    strip.note(!x ? 'Run checks: your xenc shows here.' : 'your xenc: ' + (cur === 2 && fl2 ? x[1].replace(/\s*float32/, '') : x[1]) + (fl2 ? '' : '. Add .float()'));
  }
  function go(k) {
    cur = k; own();
    if (!k) { played = 0; clearTimeout(P.timer); frame(0, REST, 1); return; }
    const f = DE_from(P, played, k), list = f < k ? DE_chain(P, plan, b => frame(b, REST, 1), f, k) : plan(k);   // the line with .float() unlocks beats 2, 3 and 4 together: the first play shows them in order
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => frame(k, REST, 1)]], 450);
  }
  const read = e => {
    const d = e.target.dataset || {}, fl2 = P.at >= 3;
    if (d.c !== undefined) { const i = Math.floor(d.c / 27), j = d.c % 27; P.say('row ' + i + ' (xs = ' + XS[i] + '), column ' + j + ' "' + ITOS[j] + '": <em>' + (P.at >= 2 ? (XS[i] === j ? '1' : '0') + (fl2 ? '.0' : '') : 'not made yet') + '</em>'); }
    else if (d.k !== undefined) P.say('net input ' + d.k + ' "' + ITOS[+d.k] + '": <em>' + (P.at >= 2 && +d.k === XS[FR] ? '1' : '0') + '</em>' + (P.at >= 2 ? ' (row ' + FR + ' of xenc)' : ''));
    else if (d.x !== undefined) P.say('xs[' + d.x + '] = <em>' + XS[+d.x] + '</em>');
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(own);
  return P.box;
};
UNLOCK['2:e2'] = {beats: [[ANY], [/one_hot\(/], [/one_hot\(.*\)\s*\.(float|to|type)\(|\bxenc\s*=\s*xenc\.(float|to|type)\(/], [/one_hot\(.*\)\s*\.(float|to|type)\(|\bxenc\s*=\s*xenc\.(float|to|type)\(/]],
  show: ['xs', 'xenc = F.one_hot(xs, num_classes=27)', 'xenc = F.one_hot(xs, num_classes=27).float()', 'xenc = F.one_hot(xs, num_classes=27).float()'], checks: [2, 2, 2]};

// E3 · Karpathy: the net is one layer. Because xenc is one-hot, xenc @ W plucks out one row of W: the logits,
// read as log counts. exp gives counts (W.exp() plays the role of the count table N), and the row divided by its sum gives probs.
// "really just plucks out the row of W corresponding to IX" (1:55:25). "these 27 numbers are giving us log counts" (1:20:42).
// "this is equivalent to the N matrix" (1:23:13).
// Redone 5 Nov to visuals/3b1b-panel-spec.md. Beats: 1 product (empty bracket, yellow boxes on linear time, the row fills it, a ghost stays),
// 2 exp (with the curve), 3 divide (the softmax box). The panel paints from (beat, move, time), as Video 3 b1.
STEPVIS['2:e3'] = n => {
  const ITOS = SAMPLING.itos, W = DG.W0, NC = SAMPLING.N, XS = [0, 5, 13, 13, 1];
  const P = stepPanel(['logits = xenc @ W', 'counts = logits.exp()', 'probs = counts / sum'], 'Click a row to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, [['xs', 'data'], ['xenc', 'data'], ['W', 'learned'], ['exp, normalise', 'recipe'], ['ys', 'target']], 'W', {plainRecipe: true});
  const F = SP.SERIF, WH = SP.WHITE, TEAL = '#52B6A4', REST = 9, FS = 30, PITCH = 0.52, Y0 = 1.95;
  const LX = -6.95, MX = -3.35, GC = 0.172, COLW = GC * 27 / 8, CX1 = 3.74, CX2 = -1.7, CX3 = 1.9, CY3 = 1.9, S3 = 1.15, MS = 0.55, MX2 = -6.65, MY2 = 2.3;
  const BX = 1.12, BARL = 2.0, BARL2 = 3;   // in the result column: where the bars start, and their full length in beat 1 and after
    const mixC = (a, b, e) => { const A = SP_HEX(a), B = SP_HEX(b); return 'rgb(' + A.map((c, j) => Math.round(SP.mix(c, B[j], e))).join(',') + ')'; };
  const live = (g, on) => { g.style.pointerEvents = on ? 'auto' : 'none'; };   // pieces at opacity 0 still catch clicks
  const clamp = v => Math.min(1, Math.max(0, v));
  const SLOTC = [0, 1, 2, 3, 4, 5, 6, 7].map(s => { const A = SP_HEX('#3A8EA8'), B = SP_HEX('#C4B600'); return '#' + A.map((c, j) => Math.round(SP.mix(c, B[j], s / 7)).toString(16).padStart(2, '0')).join(''); });   // bar colour by row, top to bottom
  let ex = 1, sel = null, list = [], hot = 0, M, L, vbox;
  const ix = () => XS[ex];
  const head = [
    [[['given: ', DE_GREY], ['xenc', WH], [', ', DE_GREY], ['W', DE_BLUE]]],
    [[['logits', TEAL], [' = ', WH], ['xenc', WH], [' @ ', WH], ['W', DE_BLUE]]],
    [[['counts', DE_BLUE], [' = logits.exp()', WH]]],
    [[['counts = logits.exp()', '#888888']], [['probs', DE_YEL], [' = counts / counts.sum(1, keepdims=True)', WH]]],
  ].map(lines => { const g = P.group(); lines.forEach((s, i) => DE_spans(P, s, -6.66, lines.length > 1 ? 3.7 - i * 0.42 : 3.45, 32, 'start', g)); live(g, false); return g; });
  const layL = P.group(), layM = P.group(), layN = P.group(), layI = P.group(), layS = P.group(), col = P.group(), det = P.group();
  [layL, layN, layI, layS].forEach(g => live(g, false));
  const opAt = P.text('@', -3.72, 0, 34, WH, F, 'middle', layL), opEq = P.text('=', 2.55, 0, 36, WH, F, 'middle', layL);
  const xName = P.text('', LX, Y0 + 0.62, 28, WH, F, 'start', layL);
  // the result column: first all 27 rows in letter order, then sorted, then 7 rows and the dots. Local x = 0 is its left bracket, local y = 0 is slot 0.
  const bTop = PITCH / 2 + 0.02, bBot = -7 * PITCH - PITCH / 2 - 0.02;
  const bracket = (parent, w) => [[0.1, 0, 0], [w - 0.1, w, w]].map(([a, b, c]) => P.el('path', {d: 'M' + a + ' ' + (-bTop) + 'H' + b + 'V' + (-bBot) + 'H' + a, fill: 'none', stroke: WH, 'stroke-width': 0.03}, parent));
  const colBr = P.el('g', {}, col), brk = bracket(colBr, 1), PA27 = 0.152, TOP27 = bTop - 0.13;
  const axis = P.el('line', {y1: -bTop, y2: -bBot, stroke: '#888888', 'stroke-width': 0.02}, col); live(axis, false);
  const rows = ITOS.map((c, j) => {
    const g = P.el('g', {}, col); g.dataset.h = 'r' + j; g.style.cursor = 'pointer';
    const hit = SP.rect(P, -0.5, PITCH / 2, BX + BARL2 + 0.55, PITCH, {fill: 'transparent'}, g);
    const bar = P.el('rect', {}, g);
    return {g, hit, bar, let: P.text(c, -0.28, 0, FS, '#BBBBBB', F, 'middle', g), num: P.text('', 0.5, 0, FS, WH, F, 'middle', g)};
  });
  const dotsG = P.el('g', {}, col); SP.vdots(P, -0.28, 0, dotsG, '#BBBBBB'); SP.vdots(P, 0.5, 0, dotsG); live(dotsG, false);
  const negs = [5, 6, 7].map(s => { const g = P.el('g', {}, col); SP.box(P, [0.05, -s * PITCH + 0.21, 0.9, 0.42], g, DE_RED); P.text('< 0', BX + BARL, -s * PITCH, FS, DE_RED, F, 'end', g); live(g, false); return g; });
  const sumT = P.text('', -0.45, -7 * PITCH - 0.66, 32, WH, F, 'start', col), notP = P.text('not probabilities', -0.45, -7 * PITCH - 1.14, 30, DE_RED, F, 'start', col);
  const nameL = P.text('', -0.45, 0.68, 32, TEAL, F, 'start', col), nameC = P.text('', -0.45, 0.68, 32, DE_BLUE, F, 'start', col), nameP = P.text('', -0.45, 0.68, 32, DE_YEL, F, 'start', col);
  const topBox = SP.drawBox(P, [0.04, PITCH / 2 - 0.03, 0.92, PITCH - 0.04], col);
  const colSel = SP.box(P, [-0.5, 0, BX + BARL + 0.55, PITCH - 0.02], col);
  [sumT, notP, nameL, nameC, nameP, topBox.el, colSel].forEach(g => live(g, false));
  // beat 2: the count table N, small, with the same row boxed
  const TC = 0.07, TX = -6.55, TT = -0.55, mN = Math.max(...NC.flat());
  for (let i = 0; i < 27; i++) for (let j = 0; j < 27; j++) P.el('rect', {x: TX + j * TC, y: -(TT - i * TC), width: TC - 0.006, height: TC - 0.006, fill: DE_BLUE, 'fill-opacity': Math.sqrt(NC[i][j] / mN) * 0.92 + (NC[i][j] ? 0.08 : 0)}, layN);
  const tbox = P.el('rect', {x: TX - 0.03, width: 27 * TC + 0.05, height: TC + 0.04, fill: 'none', stroke: DE_YEL, 'stroke-width': 0.025}, layN);
  P.text('N', TX + 27 * TC + 0.25, TT - 0.4, 36, DE_BLUE, F, 'start', layN);
  P.text('count table', TX + 27 * TC + 0.25, TT - 0.9, 28, DE_GREY, F, 'start', layN);
  // beat 2: the exp curve, as Karpathy sketches it (1:21:02): x < 0 lands below 1, x > 0 above 1
  const IX0 = 4.9, IY0 = -1.75, XS1 = 0.62, YS1 = 0.165, IXm = x => IX0 + x * XS1, IYm = y => IY0 + y * YS1;
  P.el('line', {x1: IXm(-3), x2: IXm(3), y1: -IY0, y2: -IY0, stroke: '#888888', 'stroke-width': 0.02}, layI);
  P.el('line', {x1: IX0, x2: IX0, y1: -IY0, y2: -IYm(20.5), stroke: '#888888', 'stroke-width': 0.02}, layI);
  P.el('line', {x1: IXm(-3), x2: IXm(3), y1: -IYm(1), y2: -IYm(1), stroke: '#888888', 'stroke-width': 0.015, 'stroke-dasharray': '0.06 0.05'}, layI);
  P.text('1', IXm(-3) - 0.08, IYm(1), 26, '#888888', F, 'end', layI);
  P.text('0', IX0, IY0 - 0.26, 26, '#888888', F, 'middle', layI);
  P.el('path', {d: 'M ' + [...Array(61)].map((_, i) => { const x = -3 + i * 0.1; return IXm(x) + ' ' + -IYm(Math.exp(x)); }).join(' L '), fill: 'none', stroke: WH, 'stroke-width': 0.025}, layI);
  const eName = P.text('e', IXm(2) - 0.5, IYm(17), 34, WH, F, 'start', layI);
  P.el('tspan', {dy: -0.14, 'font-size': 0.28}, eName).textContent = 'x';
  const dots = ITOS.map(() => P.el('circle', {r: 0.055}, layI));
  // beat 3: the input column, the arrow, the teal box, "=", as gpt 005639
  const inCol = P.el('g', {}, layS); bracket(inCol, 1);
  const inRows = [0, 1, 2, 3, 4, 5, 6, 7].map(s => s === 4 ? null : [P.text('', -0.28, -s * PITCH, FS, '#BBBBBB', F, 'middle', inCol), P.text('', 0.5, -s * PITCH, FS, WH, F, 'middle', inCol)]);
  SP.vdots(P, -0.28, -4 * PITCH, inCol, '#BBBBBB'); SP.vdots(P, 0.5, -4 * PITCH, inCol);
  const inName = P.text('', -0.45, 0.68, 32, TEAL, F, 'start', inCol);
  const YC = CY3 - 3.5 * PITCH * S3, IC = -6.1, arrow = DE_arrow(P, [IC + S3 + 0.15, YC], [-3.95, YC], WH, layS);
  const sBox = P.el('g', {}, layS), BL = -3.8, BW = 3.8;
  SP.rect(P, BL, YC + 1, BW, 2, {fill: '#083440', stroke: '#6AB6CE', 'stroke-width': 0.03}, sBox);
  const frac = (y, parts) => { const t = P.text('', BL + BW / 2, y, 44, WH, F, 'middle', sBox); parts.forEach(([s, sub]) => { const sp = P.el('tspan', sub ? {dy: 0.1, 'font-size': 0.34} : {dy: s.startsWith(')') ? -0.1 : 0}, t); sp.textContent = s; }); return t; };
  frac(YC + 0.42, [['exp(x'], ['i', 1], [')']]); frac(YC - 0.42, [['Σ exp(x'], ['n', 1], [')']]);
  P.el('line', {x1: BL + 0.5, x2: BL + BW - 0.5, y1: -YC, y2: -YC, stroke: WH, 'stroke-width': 0.03}, sBox);
  const sEq = P.text('=', 0.62, YC, 40, WH, F, 'middle', layS);
  const divT = P.text('', BL + BW / 2, YC - 1.42, 34, WH, F, 'middle', layS);
  // click to read: a thin yellow frame beside the row
  const detF = SP.rect(P, 0, 0, 1, 1, {fill: '#000', stroke: DE_YEL, 'stroke-width': 0.022}, det), det1 = P.text('', 0, 0, 30, DE_YEL, F, 'start', det), det2 = P.text('', 0, 0, 30, WH, F, 'start', det);
  live(det, false);
  const CAPS = "Impact, 'Arial Black', Arial, sans-serif", meme = (lines, x, y, fs, parent) => lines.forEach((l, i) => P.text(l, x, y - i * fs * 0.0145, fs, WH, CAPS, 'start', parent));
  const memeQ = P.group(), memeA = P.group(); live(memeQ, false); live(memeA, false);
  meme(['WHAT DOES', 'HE EVEN', 'DO?'], 3.05, 1.5, 50, memeQ);
  const RED = '#FF2A1F'; P.el('path', {d: 'M3 -1.1H1.72M2.02 -1.34L1.72 -1.1L2.02 -0.86', fill: 'none', stroke: RED, 'stroke-width': 0.09, 'stroke-linecap': 'round', 'stroke-linejoin': 'round'}, memeQ);
  meme(['HE IS THE MODEL.', 'TRAINING FITS HIM.'], -6.62, -2.82, 32, memeA);
  P.el('path', {d: 'M-6.82 -2.72V-0.42M-6.98 -0.62L-6.82 -0.42L-6.66 -0.62', transform: 'scale(1 -1)', fill: 'none', stroke: RED, 'stroke-width': 0.05, 'stroke-linecap': 'round', 'stroke-linejoin': 'round'}, memeA);
  let V;
  function values() {   // the numbers of this example's row: the reference W
    const r = ix(), l = W.slice(r * 27, r * 27 + 27), c = l.map(Math.exp), s = c.reduce((a, b) => a + b, 0), p = c.map(v => v / s);
    const order = l.map((_, j) => j).sort((a, b) => l[b] - l[a]), sorted = [order[0], order[1], order[2], order[3], null, order[24], order[25], order[26]];
    V = {l, c, s, p, sl: l.reduce((a, b) => a + b, 0), lo: Math.min(0, ...l), hi: Math.max(0, ...l), mc: Math.max(...c), sorted, rank: []}; order.forEach((j, q) => { V.rank[j] = q; });
    V.ax = BX - V.lo * BARL / (V.hi - V.lo);
    // W and the one-hot share their rows. A row outside . a b c d e z swaps into the slot of e.
    list = [0, 1, 2, 3, 4, r <= 5 || r === 26 ? 5 : r, null, 26]; hot = list.indexOf(r);
    layL.querySelectorAll('.e3oh').forEach(e => e.remove()); layM.textContent = '';
    const labels = list.map(v => v === null ? null : ITOS[v]);
    L = SP.onehot(P, labels, hot, {parent: layL, pitch: PITCH, fs: FS, axis: 0.7}); L.g.classList.add('e3oh'); SP.to(L.g, LX, Y0);
    vbox = SP.box(P, L.hotBox, L.g);
    // W stays a whole 27 x 27 picture (owner's mark on the Huge sheet): it is random here, and a click reads any cell
    const GW = 27 * GC, mE = Math.max(...W.map(Math.exp));
    M = {g: P.el('g', {}, layM), W: GW, bot: -GW, colG: P.el('g', {}), rowY: i => -i * GC};
    M.rowG = ITOS.map((_, i) => {
      const g = P.el('g', {}, M.g), gs = P.el('g', {}, g), ge = P.el('g', {}, g); g.dataset.h = 'w' + i; g.style.cursor = 'pointer';
      for (let j = 0; j < 27; j++) {
        const w = W[i * 27 + j], at0 = {x: j * GC, y: i * GC, width: GC - 0.012, height: GC - 0.012, 'data-w': i * 27 + j};
        P.el('rect', Object.assign({fill: w > 0 ? DE_BLUE : DE_RED, 'fill-opacity': Math.min(1, Math.abs(w) / 3)}, at0), gs);
        P.el('rect', Object.assign({fill: DE_BLUE, 'fill-opacity': Math.sqrt(Math.exp(w) / mE)}, at0), ge);
      }
      return {g, gs, ge};
    });
    M.name = P.text('W', GW / 2, 0.42, 36, DE_BLUE, F, 'middle', M.g);
    M.brace = SP.brace(P, 0, -GW - 0.06, GW, -GW - 0.06, '27 × 27', {parent: M.g, fs: 32, gap: 0.26});
    M.five = SP.box(P, [-0.03, -r * GC + 0.015, GW + 0.05, GC + 0.03], M.g);
    M.selBox = SP.box(P, [-0.03, 0, GW + 0.05, GC + 0.03], M.g);
    M.rowName = P.text(ITOS[r], -0.2, -r * GC - GC / 2, FS, '#BBBBBB', F, 'middle', M.g);
    live(M.five, false); live(M.selBox, false);
    SP.to(layL, 0, 0); opAt.setAttribute('y', -(Y0 - hot * PITCH)); opEq.setAttribute('y', -(Y0 - hot * PITCH));
    xName.textContent = 'xenc[' + ex + '] = one_hot(' + r + ')';
    nameL.textContent = 'logits[' + ex + '] = W[' + r + ']'; nameC.textContent = 'counts[' + ex + '] = W.exp()[' + r + ']'; nameP.textContent = 'probs[' + ex + ']'; inName.textContent = 'logits[' + ex + ']';
    tbox.setAttribute('y', -(TT - r * TC + 0.02));
    divT.textContent = 'every count ÷ ' + s.toFixed(2);
    sorted.forEach((j, a) => { if (j !== null) { inRows[a][0].textContent = ITOS[j]; inRows[a][1].textContent = SP.sgn(l[j]); inRows[a][1].setAttribute('fill', SP.vc(l[j], 2)); } });
    negs.forEach((g, i) => { g.dataset.neg = l[sorted[i + 5]] < 0 ? 1 : 0; });
    dots.forEach((d, j) => { d.setAttribute('cx', IXm(l[j])); d.setAttribute('fill', l[j] < 0 ? DE_RED : DE_BLUE); });
  }
  // the whole picture at beat k, move mv, time t of that move. mv = REST is the end of the beat.
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    const lin = (b, i, x, z) => k > b ? 1 : k < b ? 0 : mv > i ? 1 : mv < i ? 0 : clamp((t - x) / (z - x));   // linear time
    const obj = B(0, 0), names = B(0, 1);
    const empty = B(1, 0), vBox = lin(1, 1, 0, 0.33), rowBox = lin(1, 1, 0.33, 1), dim = B(1, 2), axE = B(1, 1, [0, 0.15]), sortM = B(1, 3), shortM = B(1, 4), fail = B(1, 5);
    const leave = B(2, 0, [0, 0.3]), moveE = B(2, 0, [0.3, 1]), expE = B(2, 1), dimE = B(2, 2), nE = B(2, 3);
    const clearE = B(3, 0), boxE = B(3, 1), divE = B(3, 2), probE = B(3, 3), topE = B(3, 4);
    head.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    const selW = sel && sel.w !== undefined ? sel.w : null, selR = sel && sel.r !== undefined ? sel.r : null;
    // xenc, on the left, as in Karpathy's line
    SP.fade(layL, 1 - leave);
    SP.fade(L.g, obj); SP.fade(xName, names); SP.fade(opAt, empty); SP.fade(opEq, empty);
    L.rowG.forEach((g, r) => SP.fade(g, r === hot ? 1 : SP.mix(1, 0.3, dim)));
    SP.fade(vbox, vBox > 0 ? 1 : 0); vbox.setAttribute('y', -(L.hotBox[1] + (hot - hot * vBox) * PITCH));
    // W: shrinks to the corner in beat 2, leaves in beat 3
    SP.to(M.g, SP.mix(MX, MX2, moveE), SP.mix(Y0, MY2, moveE), SP.mix(1, MS, moveE));
    SP.fade(layM, obj * (1 - clearE) * SP.mix(1, 0.6, dimE)); live(layM, k < 2);
    SP.fade(M.colG, 1 - moveE); SP.fade(M.name, names); SP.fade(M.brace.path, 1 - moveE); SP.fade(M.brace.words, names * (1 - moveE));
    SP.fade(M.rowName, names * (1 - moveE));
    M.rowG.forEach((R, r) => { const me = r === ix(), base = me ? 1 : SP.mix(1, 0.3, dim); SP.fade(R.g, selW === null ? base : r === selW ? 1 : Math.min(base, 0.33)); SP.fade(R.gs, 1 - expE); SP.fade(R.ge, expE); });
    M.five.setAttribute('width', (M.W + 0.05) * rowBox); SP.fade(M.five, rowBox > 0 ? 1 : 0);
    SP.fade(M.selBox, selW === null ? 0 : 1); if (selW !== null) M.selBox.setAttribute('y', selW * GC - 0.015);
    // the thumbnail joke: the caption and red arrow ask what W does, and beat 2 answers
    SP.fade(memeQ, k === 0 ? names : 0); SP.fade(memeA, k === 2 ? nE : k === 3 ? 1 - clearE : 0);
    // the result column
    const cx = k === 3 ? SP.mix(CX2, CX3, clearE) : SP.mix(CX1, CX2, moveE), cy = SP.mix(Y0, CY3, clearE), cs = SP.mix(1, S3, clearE);
    SP.to(col, cx, cy, cs); live(col, k >= 1);
    SP.fade(colBr, empty);
    const sortOf = j => V.sorted.indexOf(j), brX0 = SP.mix(-0.7, 0, shortM), brX1 = SP.mix(BX + BARL + 0.1, 1, shortM);
    [[brX0 + 0.1, brX0, brX0], [brX1 - 0.1, brX1, brX1]].forEach(([a, b, c], q) => brk[q].setAttribute('d', 'M' + a + ' ' + (-bTop) + 'H' + b + 'V' + (-bBot) + 'H' + a));
    rows.forEach((R, j) => {
      const b = sortOf(j), vis = b < 0 ? 1 - shortM : 1;   // b: its slot when shortened. A row left out goes as the list shortens
      SP.to(R.g, 0, SP.mix(SP.mix(TOP27 - j * PA27, TOP27 - V.rank[j] * PA27, sortM), -(b < 0 ? 4 : b) * PITCH, shortM));
      const hh = SP.mix(PA27, PITCH, shortM); R.hit.setAttribute('y', -hh / 2); R.hit.setAttribute('height', hh);
      // the number runs along W's row on linear time, then along the bracket to its row, and its bar grows there; the source stays as the ghost
      const s0 = 0.3 + 0.56 * j / 26, fly = lin(1, 1, s0, s0 + 0.14), grow = lin(1, 1, s0 + 0.1, s0 + 0.2), flying = fly > 0 && fly < 1;
      if (flying) { const dx = MX + (j + 0.5) * GC - (CX1 + 0.5), dy = -(ix() + 0.5) * GC - (TOP27 - j * PA27); R.num.setAttribute('transform', 'translate(' + dx * (1 - clamp(fly * 2)) + ' ' + (-dy) * (1 - clamp(fly * 2 - 1)) + ')'); } else R.num.removeAttribute('transform');
      const st = SP.mix(j % 2, V.rank[j] % 2, sortM) * (1 - shortM), fs = SP.mix(19, FS, shortM) * 0.0115;   // 27 letters stagger, to keep font size 19
      R.let.setAttribute('x', -0.28 - st * 0.22); R.let.setAttribute('font-size', fs); R.num.setAttribute('font-size', fs);
      SP.fade(R.let, empty * vis); SP.fade(R.num, (flying ? 1 : shortM) * vis);
      const l = V.l[j], cn = V.c[j], pr = V.p[j];
      R.num.textContent = expE === 0 ? SP.sgn(l) : divE === 0 ? (expE < 1 ? SP.mix(l, cn, expE).toFixed(2).replace('-', '−') : cn.toFixed(2)) : SP.mix(cn, pr, divE).toFixed(2);
      R.num.setAttribute('fill', expE === 0 ? SP.vc(l, 2) : divE === 0 ? SP.vc(SP.mix(l, cn, expE), 5) : WH);
      const x = SP.mix(l >= 0 ? V.ax : V.ax + l * BARL / (V.hi - V.lo), BX, expE), w = SP.mix(Math.abs(l) * BARL / (V.hi - V.lo) * grow, cn / V.mc * BARL2, expE), hb = SP.mix(0.1, 0.26, shortM);
      R.bar.setAttribute('y', -hb / 2); R.bar.setAttribute('height', hb);
      R.bar.setAttribute('x', x); R.bar.setAttribute('width', Math.max(0, w)); SP.fade(R.bar, vis);
      R.bar.setAttribute('fill', divE > 0 ? mixC(DE_BLUE, SLOTC[Math.max(0, b)], divE) : expE > 0.5 || l >= 0 ? DE_BLUE : DE_RED);
      SP.fade(R.g, selR === null ? 1 : selR === j ? 1 : 0.33); live(R.g, k >= 1 && vis > 0.5);
    });
    SP.to(dotsG, 0, -4 * PITCH); SP.fade(dotsG, shortM);
    axis.setAttribute('x1', V.ax); axis.setAttribute('x2', V.ax); SP.fade(axis, axE * (1 - expE));
    negs.forEach(g => SP.fade(g, +g.dataset.neg ? fail * (1 - expE) : 0));
    const sv = expE === 0 ? V.sl : divE === 0 ? SP.mix(V.sl, V.s, expE) : SP.mix(V.s, 1, divE);
    sumT.textContent = 'sum = ' + (expE === 0 ? SP.sgn(sv, 2) : sv.toFixed(2)); sumT.setAttribute('fill', divE > 0.5 ? DE_YEL : expE > 0.5 ? DE_BLUE : DE_RED);
    SP.fade(sumT, fail); SP.fade(notP, fail * (1 - expE));
    SP.fade(nameL, dim * (1 - at2(k, mv, t))); SP.fade(nameC, k === 2 ? at(2, [0, 0.5]) : k === 3 ? 1 - at(2, [0, 0.3]) : 0); SP.fade(nameP, k === 3 ? probE : 0);
    topBox.set(k === 3 && selR === null ? topE : 0);
    if (selR === null) SP.fade(colSel, 0); else { colSel.setAttribute('y', -(rowY(selR) + PITCH / 2 - 0.01)); colSel.setAttribute('width', BX + SP.mix(BARL, BARL2, moveE) + 0.55); SP.fade(colSel, 1); }
    // beat 2
    SP.fade(layI, k === 2 ? at(1, [0, 0.3]) * SP.mix(1, 0.3, dimE) : k === 3 ? 0.3 * (1 - clearE) : 0);
    dots.forEach((d, j) => d.setAttribute('cy', -SP.mix(IY0, IYm(V.c[j]), expE)));
    SP.fade(layN, nE * (1 - clearE));
    // beat 3
    SP.fade(layS, boxE); SP.to(inCol, IC, CY3, S3); SP.fade(inName, k === 3 ? at(2, [0, 0.4]) : 0); SP.fade(divT, k === 3 ? at(2, [0, 0.3]) : 0);
    // click to read
    if (sel === null) { SP.fade(det, 0); return; }
    const j = selR, i = ix();
    if (selW !== null) {
      const v = W.slice(selW * 27, selW * 27 + 27);
      det1.textContent = 'W[' + selW + "], '" + ITOS[selW] + "'"; det2.textContent = '27 numbers, ' + SP.sgn(Math.min(...v)) + ' to ' + SP.sgn(Math.max(...v));
    } else {
      det1.textContent = "'" + ITOS[i] + "' then '" + ITOS[j] + "'";
      det2.textContent = k <= 1 ? 'W[' + i + ', ' + j + '] = ' + SP.sgn(V.l[j], 4) : k === 2 ? 'exp(' + SP.sgn(V.l[j], 2) + ') = ' + V.c[j].toFixed(2) : V.c[j].toFixed(2) + ' / ' + V.s.toFixed(2) + ' = ' + V.p[j].toFixed(3);
    }
    const w = Math.max(det1.getComputedTextLength(), det2.getComputedTextLength()) + 0.36;
    const yr = selW !== null ? Y0 + M.rowY(selW) : cy + rowY(selR) * cs, yc = Math.max(-2.4, Math.min(2.4, yr));
    const x = selW !== null ? Math.min(MX + M.W + 0.2, 6.98 - w) : cx - 0.5 * cs - 0.15 - w;
    [det1, det2].forEach((d, q) => { d.setAttribute('x', x + 0.18); d.setAttribute('y', -(yc + 0.22 - q * 0.46)); });
    detF.setAttribute('x', x); detF.setAttribute('y', -(yc + 0.54)); detF.setAttribute('width', w); detF.setAttribute('height', 1.08);
    SP.fade(det, 1);
  }
  const at2 = (k, mv, t) => k === 2 ? SP.at(mv, t)(1, [0, 0.3]) : k > 2 ? 1 : 0;   // the logits name leaves as the bars change
  const rowY = j => { const b = V.sorted.indexOf(j); return -(b < 0 ? 4 : b) * PITCH; };
  function own() {   // probs has 135 values: only its type comes back from the Mac
    const x = ownName(n, 'e3', 'probs');
    strip.note(x ? 'your probs: ' + x[1] + ', numbers: reference W' : 'reference W, seed 2147483647');
  }
  const m = (k, i) => t => frame(k, i, t);
  const PLAN = {
    0: [[500, m(0, 0), 500], [400, m(0, 1)]],
    1: [[700, m(1, 0), 400], [2600, m(1, 1), 500], [700, m(1, 2), 900], [1400, m(1, 3), 900], [1000, m(1, 4), 400], [700, m(1, 5)]],
    2: [[1000, m(2, 0), 400], [1300, m(2, 1), 900], [700, m(2, 2), 400], [800, m(2, 3)]],
    3: [[1000, m(3, 0), 400], [800, m(3, 1), 700], [1200, m(3, 2), 500], [500, m(3, 3), 300], [800, m(3, 4)]],
  };
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  function go(k) { sel = null; SP.moves(P, [...PLAN[k], [1, () => frame(k, REST, 1)]], 500); }
  XS.forEach((v, i) => {
    const b = el('button', null, 'row ' + i + ': ' + ITOS[v]); b.type = 'button'; b.dataset.ex = i; b.setAttribute('aria-pressed', String(i === ex));
    b.addEventListener('click', () => { ex = i; P.bar.querySelectorAll('[data-ex]').forEach(x => x.setAttribute('aria-pressed', String(x === b))); values(); go(P.at); });
    P.bar.appendChild(b);
  });
  const read = e => {
    const c = e.target.dataset && e.target.dataset.w, h = e.target.closest && e.target.closest('[data-h]'), d = h ? h.dataset.h : '';
    if (c !== undefined) { const i = Math.floor(c / 27), j = c % 27, w = W[+c]; P.say('W[' + i + ', ' + j + ']: "' + esc(ITOS[i]) + '" then "' + esc(ITOS[j]) + '" = <em>' + w.toFixed(4) + '</em>'); return d; }
    if (d[0] === 'r' && P.at >= 1) { const j = +d.slice(1); P.say('"' + esc(ITOS[ix()]) + '" then <em>' + esc(ITOS[j]) + '</em>: logit ' + V.l[j].toFixed(4) + ', count ' + V.c[j].toFixed(4) + ', prob <em>' + V.p[j].toFixed(4) + '</em>'); return d; }
    if (d[0] === 'w') { const i = +d.slice(1); P.say('W[' + i + '] is the row for "' + esc(ITOS[i]) + '"'); return d; }
    P.say(null); return '';
  };
  P.svg.addEventListener('pointermove', read);
  P.svg.addEventListener('click', e => {
    const d = read(e);
    if (!d) return;
    const i = +d.slice(1), next = d[0] === 'w' ? {w: i} : {r: i};
    sel = sel && sel.w === next.w && sel.r === next.r ? null : next;
    rest();
  });
  values(); own(); P.press(0); go(0);
  LIVE_UPD.push(own);
  return P.box;
};
UNLOCK['2:e3'] = {
  beats: [
    [/\blogits\s*=\s*(xenc\s*@\s*W\b|torch\.matmul\(\s*xenc\s*,\s*W\s*\)|xenc\.(matmul|mm)\(\s*W\s*\))/],
    [/\b\w+\s*=\s*(logits\.exp\(\s*\)|torch\.exp\(\s*logits\s*\)|math\.e\s*\*\*\s*logits\b)/],
    [/\bprobs\s*=\s*(\w+\s*\/\s*(\w+\.sum\(|torch\.sum\()|F\.softmax\(|torch\.softmax\(|\w+\.softmax\()/],
  ],
  show: ['logits = xenc @ W', 'counts = logits.exp()', 'probs = counts / counts.sum(1, keepdims=True)'],
};
