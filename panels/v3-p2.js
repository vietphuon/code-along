// ---------- group p2: Video 3 parts D, E and F (d1 to f2), built 2 Nov after the 3b1b harvest ----------
// Redone 5 Nov against the 3Blue1Brown spec (visuals/REDO-agent-brief.md), after 3:b1 and 2:e3. The code line stays at the top; SP.strip replaces the old map on the canvas.
// Blue is data and positive values, red is negative and loss, yellow is the part in focus, greys are context.
// Reference numbers: panels/v3-p2.json (PANELDATA['p2']), from the given code + answer of each step in v03.py,
// run with PyTorch on this Mac (the same seeds, so a correct answer gives the same numbers).
// Own values: d1 to f2 except e1 run on the Mac (ownName); e1 runs in the page (ownLocal).
const P2_C = {B: '#58C4DD', Y: '#FFFF00', R: '#FC6255', G: '#BBBBBB', D: '#888888', W: '#FFFFFF', K: '#555555'};
const P2_D = PANELDATA['p2'] || {};
const P2_ITOS = ['.', ...'abcdefghijklmnopqrstuvwxyz'];
function P2_line(P, segs, x, y, fs, parent, anchor) {
  const t = P.text('', x, y, fs, P2_C.B, SP.MONO, anchor || 'start', parent);
  segs.forEach(([s, c]) => { P.el('tspan', {fill: c}, t).textContent = s; });
  return t;
}
const P2_set = (t, segs) => { t.textContent = ''; segs.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; }); };
const P2_head = (P, segs) => { const g = P.group(); P2_line(P, segs, -6.66, 3.45, 32, g); return g; };
const P2_show = (heads, k, t) => heads.forEach((g, i) => g.setAttribute('opacity', i === k ? (k ? SP.part([0, 0.3], t) : 1) : 0));
const P2_src = P => P.text('', 6.81, -3.7, 26, P2_C.G, SP.SERIF, 'end');
const P2_rect = (P, x, top, w, h, a, parent) => P.el('rect', Object.assign({x, y: -top, width: w, height: h}, a || {}), parent);
const P2_fill = (r, v, m) => { r.setAttribute('fill', v >= 0 ? P2_C.B : P2_C.R); r.setAttribute('fill-opacity', 0.12 + 0.88 * Math.min(1, Math.abs(v) / (m || 2))); };
const P2_button = (P, label, f) => { const b = el('button', null, label); b.type = 'button'; b.addEventListener('click', f); P.bar.appendChild(b); return b; };
const P2_shape = x => { const m = x && String(x[1]).match(/^tensor \(([\d, ]*)\)/); return m ? m[1].split(',').filter(s => s.trim()).map(Number) : null; };
const P2_num = x => { const v = SP.vals(x); if (v && v.length === 1) return v[0]; const m = x && String(x[1]).match(/^-?\d+(\.\d+)?(e-?\d+)?$/); return m ? +x[1] : null; };
const P2_fmt = v => v.toLocaleString('en-US');
const P2_hit = e => (e.target.closest && e.target.closest('[data-h]')) || null;
// a point in Manim units from a pointer event
const P2_pt = (P, e) => { const m = P.svg.getScreenCTM(); if (!m) return null; const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse()); return [p.x, -p.y]; };
// a tanh value saved as one letter: 'j' is 0, 'a' is -1, 's' is +1
const P2_unq = s => [...(s || '')].map(c => (c.charCodeAt(0) - 106) / 9);
function P2_chip(P, s, parent, stroke, z) {
  const g = P.el('g', {}, parent), q = z || 1;
  P.el('rect', {x: -0.31 * q, y: -0.34 * q, width: 0.62 * q, height: 0.68 * q, rx: 0.06, fill: '#000', stroke: stroke || P2_C.D, 'stroke-width': 0.035}, g);
  P.text(s, 0, 0, 34 * q, s === '.' ? P2_C.Y : P2_C.W, SP.MONO, 'middle', g);
  return g;
}
const P2_at = (g, x, y, o) => { g.setAttribute('transform', 'translate(' + x + ' ' + (-y) + ')'); if (o !== undefined) g.setAttribute('opacity', o); };
// a step button is locked while unlockWire marks it so
const P2_locked = (P, k) => { const b = P.bar.querySelector('button[data-k="' + k + '"]'); return !!b && b.dataset.state === 'lock' && !!P.lockMsg; };
const P2_go = (P, BEAT, frame) => k => { if (!k) { clearTimeout(P.timer); frame(0, 1); return; } P.tween(BEAT[k - 1], t => frame(k, t)); };

// the role strip of this group, above the canvas (the owner's Strip 1), and its note in red when an own value is wrong
const P2_strip = (P, first, last, now, more) => { const s = SP.strip(P, [[first, 'data'], ['C', 'learned'], ['W1 b1', 'learned'], ['W2 b2', 'learned'], [last, 'target'], ...(more || [])], now); s.say = (x, bad) => { s.note(x); s.el.querySelector('.note').style.color = bad ? P2_C.R : ''; }; return s; };

// The map, as in group p1: the Bengio et al. net in one row, under the code line.
// set(now, on, done): the stages in now are yellow (dashed before their line is typed), the stages in done blue, the rest dim.
function P2_map(P, xLabel) {
  const g = P.group(), Y = 2.72, parts = [];
  const stage = (i, label, x0, x1) => { const s = P.el('g', {}, g); parts[i] = s; P.text(label, (x0 + x1) / 2, 2.38, 19, P2_C.G, SP.MONO, 'middle', s); return s; };
  const box = (s, x, w, h, a) => P2_rect(P, x, Y + h / 2, w, h, Object.assign({fill: 'currentColor', 'fill-opacity': 0.35, stroke: 'currentColor', 'stroke-width': 0.022}, a || {}), s);
  const arrow = x => P.text('→', x, Y, 22, P2_C.K, SP.SANS, 'middle', g);
  let s = stage(0, xLabel, -6.66, -5.66);
  for (let j = 0; j < 3; j++) box(s, -6.62 + j * 0.33, 0.28, 0.32, {'fill-opacity': 0});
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
  [0.1, -0.06, 0.04, 0.16, -0.1, 0.05, -0.04, 0.12, 0.03].forEach((v, c) => P2_rect(P, -1.18 + c * 0.11, Y + Math.max(v, 0), 0.07, Math.max(Math.abs(v), 0.02), {fill: 'currentColor'}, s));
  arrow(0.0);
  s = stage(5, 'loss', 0.2, 1.2);
  for (let c = 0; c < 9; c++) { const v = c === 4 ? 0.3 : 0.05 + 0.03 * (c % 3); P2_rect(P, 0.2 + c * 0.11, Y - 0.15 + v, 0.07, v, {fill: c === 4 ? P2_C.Y : 'currentColor'}, s); }
  const lt = P.text('', 1.35, Y, 22, P2_C.R, SP.MONO, 'start', s);
  function set(now, on, done) {
    parts.forEach((p, i) => {
      const me = now.includes(i), was = done ? done.includes(i) : i < Math.min(...now);
      p.setAttribute('color', me ? P2_C.Y : was ? P2_C.B : P2_C.K);
      p.setAttribute('opacity', me ? (on ? 1 : 0.6) : was ? 0.85 : 0.5);
      p.querySelectorAll('rect,circle').forEach(r => { if (me && !on) r.setAttribute('stroke-dasharray', '0.04 0.03'); else r.removeAttribute('stroke-dasharray'); });
    });
  }
  return {g, set, loss: s => { lt.textContent = s || ''; }};
}

// Video 3 d1. Karpathy idea: a pass over all 228,146 examples is slow. Take 32 random rows; the loss and the gradient
// get rougher, but many cheap steps beat a few exact ones.
// Quotes: "it's much better to have an approximate gradient and just make more steps" (0:44:21);
// "the quality of our gradient is lower" (0:44:06).
// Moves: M35 (32 dots lit on a long strip, the rest dim), M10 (one dot stands for a crowd of rows), M16 (the loss as a dot).
STEPVIS['3:d1'] = n => {
  const D = P2_D.d1 || {}, NX = D.n || 228146, CR = D.C || [], FULL = D.full || 0, BL = D.batch || {};
  const P = stepPanel(['ix = torch.randint(…)', 'emb = C[X[ix]]', 'batch loss vs all'], 'Click a block, or point at a lit dot, to read its row.', k => go(k));
  P.zero = true;
  const strip = P2_strip(P, 'X[ix]', 'Y[ix]', 'X[ix]');
  const W = SP.WHITE, Y = P2_C.Y, G = P2_C.G, F = SP.SERIF, REST = 9;
  const heads = [
    [['X', P2_C.B], ['   # (228146, 3): every example', P2_C.D]],
    [['ix = torch.randint(0, X.shape[0], ', P2_C.B], ['(32,)', Y], [')', P2_C.B]],
    [['emb = C[X[', P2_C.B], ['ix', Y], [']]', P2_C.B], ['   # (32, 3, 2)', P2_C.D]],
    [['loss = F.cross_entropy(logits, Y[', P2_C.B], ['ix', Y], ['])', P2_C.B]],
  ].map(s => P2_head(P, s));
  // the strip: 384 dots for the 228,146 rows, about 594 rows each
  const COLS = 64, ND = 384, X0 = -6.3, Y0 = 2.72, dot = i => [X0 + (i % COLS) * 0.2, Y0 - Math.floor(i / COLS) * 0.2];
  const field = P.group(), dots = [];
  for (let i = 0; i < ND; i++) { const [x, y] = dot(i); dots.push(P.el('circle', {cx: x, cy: -y, r: 0.06, fill: G}, field)); }
  const xBr = P.group(), xB = SP.brace(P, X0, 1.55, X0 + (COLS - 1) * 0.2, 1.55, 'X: 228,146 rows, 1 dot = 594 rows', {parent: xBr, fs: 30});
  const ixT = P.text('', -6.3, 0.52, 28, Y, F, 'start');
  const links = P.group(), lit = P.group();   // the 32 lit dots, on top
  links.style.pointerEvents = 'none';
  // emb: 8 blocks, the dots, the last block, the brace (Blocks 8). Slot s = 8 is the dots, 9 is the last block.
  const BY = -0.05, BP = 0.27, BC = 0.56, slotX = s => -6.6 + s * 1.33;
  const blk = P.group(), blocks = [0, 1, 2, 3, 4, 5, 6, 7, 9].map(s => {
    const g = P.el('g', {}, blk), x = slotX(s), M = SP.matrix(P, ['', '', ''], ['', ''], {parent: g, pitch: BP, colw: BC, fs: 20});
    SP.to(M.g, x, BY); g.style.cursor = 'pointer';
    SP.rect(P, x - 0.05, BY + BP / 2 + 0.07, 2 * BC + 0.1, 3 * BP + 0.14, {fill: 'transparent'}, g);
    const ring = SP.rect(P, x - 0.07, BY + BP / 2 + 0.09, 2 * BC + 0.14, 3 * BP + 0.18, {fill: 'none', stroke: Y, 'stroke-width': 0.035}, g);
    return {g, M, ring, s, j: 0};
  });
  const bDots = SP.hdots(P, slotX(8) + BC, BY - BP, blk);
  const bBr = P.el('g', {}, blk);
  let bBrace = null;
  // the loss line: all rows (blue, fixed) and this batch (yellow), earlier batches grey
  const LX = v => -4.2 + Math.min(v, 40) / 40 * 10.6, LY = -2.75;
  const lossG = P.group(), allG = P.el('g', {}, lossG);
  P.el('line', {x1: LX(0), x2: LX(40), y1: -LY, y2: -LY, stroke: P2_C.D, 'stroke-width': 0.02}, lossG);
  [0, 10, 20, 30, 40].forEach(v => P.text(String(v), LX(v), LY - 0.33, 24, P2_C.D, F, 'middle', lossG));
  P.text('loss', -4.5, LY, 32, P2_C.R, F, 'end', lossG);
  P.el('line', {x1: LX(FULL), x2: LX(FULL), y1: -(LY + 0.3), y2: -(LY - 0.12), stroke: P2_C.B, 'stroke-width': 0.05}, allG);
  const fT = P.text('all rows ' + FULL.toFixed(2), 0, LY + 0.5, 28, P2_C.B, F, 'end', allG);
  const hist = P.el('g', {}, lossG);
  const bd = P.el('circle', {r: 0.11, fill: Y, cy: -LY}, lossG), bT = P.text('', 0, LY + 0.5, 28, Y, F, 'start', lossG);
  lossG.style.pointerEvents = 'none';
  let ix = D.ix || [], loss = D.loss || 0, ctx = D.ctx || [], own = false, bs = 32, draws = 0, past = [], sel = null, circles = [];
  const di = r => Math.min(ND - 1, Math.floor(r / NX * ND));
  const shown = () => { const m = ix.length; return blocks.filter((b, q) => m <= 9 ? q < m : q < 8 || (q === 8 && m === 32)); };
  // everything that follows the batch on screen: lit dots, block numbers, links, the words of the brace
  function values() {
    lit.textContent = ''; sel = null;
    circles = ix.map((r, j) => { const [x, y] = dot(di(r)), c = P.el('circle', {cx: x, cy: -y, r: 0.085, fill: Y}, lit); c.dataset.h = 'd' + j; return c; });
    ixT.textContent = 'ix = [' + ix.slice(0, 3).map(String).join(', ') + (ix.length > 3 ? ', …]' : ']');
    const m = ix.length, on = shown();
    blocks.forEach((b, q) => {
      b.j = q === 8 ? m - 1 : q; b.g.dataset.h = 'b' + b.j;
      const c = ctx[b.j];
      if (c) b.M.set((r, a) => CR[c[r] * 2 + a] || 0); else b.M.cell.forEach(r => r.forEach(x => { x.textContent = ''; }));
    });
    links.textContent = '';
    on.forEach(b => { const [x, y] = dot(di(ix[b.j])); b.link = P.el('line', {x1: x, y1: -y, x2: slotX(b.s) + BC, y2: -(BY + BP / 2 + 0.05), stroke: Y, 'stroke-width': 0.015}, links); });
    bBr.textContent = '';
    const last = on[on.length - 1], x1 = (m > 32 ? slotX(8) + 2 * BC : slotX(last.s) + 2 * BC), by = BY - 2 * BP - BP / 2 - 0.12;
    bBrace = SP.brace(P, slotX(0), by, x1, by, 'emb (' + m + ', 3, 2): ' + m + (m === 1 ? ' row' : ' rows') + ', not 228,146', {parent: bBr, fs: 30, gap: 0.26});
    if (m === 1) { bBrace.words.setAttribute('x', slotX(0)); bBrace.words.setAttribute('text-anchor', 'start'); }
    bT.textContent = (!draws ? (own ? 'your batch ' : 'this batch ') : bs + (bs === 1 ? ' row ' : ' rows ')) + loss.toFixed(2);
    const lft = loss < FULL;   // the two labels sit on opposite sides
    bT.setAttribute('x', LX(loss) + (lft ? -0.2 : 0.2)); bT.setAttribute('text-anchor', lft ? 'end' : 'start');
    fT.setAttribute('x', LX(FULL) + (lft ? 0.15 : -0.15)); fT.setAttribute('text-anchor', lft ? 'start' : 'end');
    hist.textContent = '';
    past.forEach(v => P.el('circle', {cx: LX(v), cy: -LY, r: 0.07, fill: G, 'fill-opacity': 0.6}, hist));
  }
  // the whole picture at beat k, move mv, time t of that move. mv = REST is the end of the beat.
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    const dimOld = B(3, 0), keep = SP.mix(1, 0.3, dimOld);
    // beat 1: the rest dims, then the 32 light up one by one on linear time, then the numbers
    SP.fade(field, SP.mix(1, 0.25, B(1, 0)) * keep); SP.fade(xBr, keep);
    const nl = k > 1 ? ix.length : k === 1 && mv > 1 ? ix.length : k === 1 && mv === 1 ? Math.floor(t * ix.length + 1e-9) : 0;
    circles.forEach((c, j) => SP.fade(c, j < nl ? 1 : 0));
    SP.fade(lit, keep); lit.style.pointerEvents = k >= 1 ? 'auto' : 'none';
    SP.fade(ixT, B(1, 2) * keep);
    // beat 2: the blocks, with a link from the dot of each one; then the dots and the last, then the brace and its words
    const on = shown();
    blk.style.pointerEvents = k >= 2 ? 'auto' : 'none';
    blocks.forEach(b => {
      const me = on.includes(b), o = b.s === 9 ? B(2, 1) : B(2, 0, [b.s * 0.07, b.s * 0.07 + 0.42]);
      const shownO = me ? o : 0;
      SP.fade(b.g, sel === null ? shownO * keep : b.j === sel ? shownO : shownO * Math.min(keep, 0.33));
      SP.fade(b.ring, b.j === sel ? 1 : 0);
      b.g.style.pointerEvents = me ? 'auto' : 'none';
      if (me) SP.fade(b.link, o * 0.5 * keep);
    });
    SP.fade(bDots, ix.length > 9 ? B(2, 1) * keep : 0);
    SP.fade(bBrace.path, B(2, 1) * keep); SP.fade(bBrace.words, B(2, 2) * keep);
    // beat 3: axis, then the fixed tick, then the batch dot leaves it and gives its number
    SP.fade(lossG, B(3, 1)); SP.fade(allG, B(3, 2));
    const e = B(3, 3);
    bd.setAttribute('cx', LX(SP.mix(FULL, loss, e))); SP.fade(bd, B(3, 2)); SP.fade(bT, e);
  }
  const m = (k, i) => t => frame(k, i, t);
  const PLAN = {
    1: [[600, m(1, 0), 300], [1000, m(1, 1), 300], [500, m(1, 2)]],
    2: [[1100, m(2, 0), 450], [500, m(2, 1), 450], [500, m(2, 2)]],
    3: [[700, m(3, 0), 400], [500, m(3, 1), 300], [500, m(3, 2), 450], [800, m(3, 3)]],
  };
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  let played = 0;
  function go(k) {
    sel = null;
    if (!k) { played = 0; rest(); return; }
    const lead = k === 3 && played < 2 ? [[1, () => P.press(2)], ...PLAN[2], [1, () => { frame(2, REST, 1); P.press(3); }]] : [];   // the emb line unlocks steps 2 and 3 together: the first play shows step 2 first
    played = Math.max(played, k);
    SP.moves(P, [...lead, ...PLAN[k], [1, () => frame(k, REST, 1)]], 450);
  }
  // a new batch: a real batch of the reference net (its rows, their contexts and its loss)
  const newB = P2_button(P, 'new batch', () => {
    if (P2_locked(P, 3)) { P.say(P.lockMsg(3)); return; }
    if (P.at !== 3) P.press(3);
    played = 3;
    const L = BL[String(bs)] || [];
    past.push(loss); if (past.length > 40) past.shift();
    const B = L[draws % L.length] || [0, [], []]; draws++;   // a real batch of the reference net: [loss, ix, contexts of its first 32 rows]
    loss = B[0]; ix = B[1]; ctx = B[2];
    values(); rest();
    P.say(bs + (bs === 1 ? ' row' : ' rows') + ': loss <em>' + loss.toFixed(2) + '</em>. All rows: <em>' + FULL.toFixed(2) + '</em>.');
  });
  const sizeB = P2_button(P, 'batch: 32 rows', () => {
    if (P2_locked(P, 3)) { P.say(P.lockMsg(3)); return; }
    if (P.at !== 3) P.press(3);
    bs = {1: 8, 8: 32, 32: 256, 256: 1}[bs]; sizeB.textContent = 'batch: ' + bs + (bs === 1 ? ' row' : ' rows'); sizeB.setAttribute('aria-pressed', String(bs !== 32));
    past = []; draws = 0; newB.click();
  });
  const read = e => {
    const h = P2_hit(e), d = h ? h.dataset.h : '';
    if (d && (d[0] === 'd' || (d[0] === 'b' && P.at >= 2))) {
      const j = +d.slice(1), c = ctx[j];
      P.say('ix[' + j + '] = <em>' + ix[j] + '</em>' + (c ? ': <em>' + esc(c.slice(0, 3).map(v => P2_ITOS[v]).join('')) + '</em> → <em>' + P2_ITOS[c[3]] + '</em>' : ''));
      return d;
    }
    P.say(null); return '';
  };
  P.svg.addEventListener('pointermove', read);
  P.svg.addEventListener('click', e => { const d = read(e); if (d[0] === 'b') { const j = +d.slice(1); sel = sel === j ? null : j; rest(); } });
  function ownV() {   // a Mac run sends ix (32 values) and loss (1 value)
    const x = SP.vals(ownName(n, 'd1', 'ix')), l = P2_num(ownName(n, 'd1', 'loss'));
    own = !!(x && l !== null);
    ix = x || D.ix || []; loss = l !== null ? l : D.loss || 0; bs = 32; draws = 0; past = [];
    sizeB.textContent = 'batch: 32 rows'; sizeB.setAttribute('aria-pressed', 'false');
    const same = x && D.ix && x.length === D.ix.length && x.every((v, i) => v === D.ix[i]);
    ctx = same || !x ? D.ctx || [] : [];
    strip.say(own ? 'your ix and loss' + (same ? ' (same rows as the reference)' : '') : 'reference: torch.manual_seed(2147483647)');
    values();
  }
  ownV(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { ownV(); rest(); });
  return P.box;
};
const P2_EMB = /\bemb\s*=\s*(C\s*\[|F\.embedding\(|torch\.nn\.functional\.embedding\()/;
UNLOCK['3:d1'] = {beats: [[/\bix\s*=\s*torch\.(randint|randperm|multinomial)\(/], [P2_EMB], [P2_EMB]],
  show: ['ix = torch.randint(0, X.shape[0], (32,))', 'emb = C[X[ix]]', 'emb = C[X[ix]]'], checks: [1, 2, 3]};

// Video 3 d2. Karpathy idea: we do not know the best rate, so try 1,000 of them from 0.001 to 1, with the exponents
// evenly spaced; every power of ten gets the same number of tries.
// Quotes: "stepping linearly between the exponents of these learning rates" (0:47:49); "10 to the -1 is .1" (0:50:52).
// Moves: M23 (the even exponent line squished onto the rate line), M34 (where does lrs[500] land?), M26 (lre blue, lrs yellow).
STEPVIS['3:d2'] = n => {
  const P = stepPanel(['lre = torch.linspace(-3, 0, 1000)', 'lrs = 10**lre', 'lrs[500] = ?'], 'Switch the lower axis between linear and log.', k => go(k));
  P.zero = true;
  const W = SP.WHITE, Y = P2_C.Y, BL = P2_C.B, F = SP.SERIF, REST = 9;
  const heads = [
    [['# rates to try: 0.001 to 1', P2_C.D]],
    [['lre', BL], [' = torch.linspace(-3, 0, 1000)', BL]],
    [['lrs', Y], [' = 10**', BL], ['lre', BL]],
    [['lrs[500]', Y], [' = 10**', BL], ['lre[500]', BL], [' = ?', P2_C.W]],
  ].map(s => P2_head(P, s));
  const XA = -5.4, XB = 5.6, TY = 1.5, BY = -1.4, NT = 41;
  const tx = e => XA + (e + 3) / 3 * (XB - XA);   // an exponent on the top line
  let logB = false, lm = 0, guess = null, drop = 0, played = 0, braceLm = null, bB = null;
  const bx = r => SP.mix(XA + r * (XB - XA), tx(Math.log10(r)), lm);   // a rate on the lower line: linear (lm 0) or log (lm 1)
  const axes = P.group();
  [TY, BY].forEach(y => P.el('line', {x1: XA - 0.1, x2: XB + 0.1, y1: -y, y2: -y, stroke: P2_C.D, 'stroke-width': 0.025}, axes));
  [-3, -2, -1, 0].forEach(e => P.text(String(e).replace('-', '−'), tx(e), TY + 0.42, 32, BL, F, 'middle', axes));
  P.text('lre', XA - 0.35, TY, 36, BL, F, 'end', axes);
  P.text('lrs', XA - 0.35, BY, 36, Y, F, 'end', axes);
  const bl = P.group();
  const blabels = () => { bl.textContent = ''; (logB ? [0.001, 0.01, 0.1, 1] : [0, 0.25, 0.5, 0.75, 1]).forEach(r => P.text(String(r), bx(r || 1e-9), BY - 0.42, 32, Y, F, 'middle', bl)); };
  // 41 of the 1000: i = 0, 25, ..., 1000 (the last is 999)
  const I = Array.from({length: NT}, (_, j) => Math.min(999, j * 25)), E = I.map(i => -3 + 3 * i / 999);
  const connG = P.group(), topG = P.group(), botG = P.group();
  const conn = E.map(() => P.el('line', {stroke: BL, 'stroke-width': 0.012, 'stroke-opacity': 0.45}, connG));
  const top = E.map(e => P.el('line', {x1: tx(e), x2: tx(e), y1: -(TY - 0.16), y2: -(TY + 0.16), stroke: BL, 'stroke-width': 0.03}, topG));
  const bot = E.map(() => P.el('line', {stroke: Y, 'stroke-width': 0.03}, botG));
  // two thirds of the rates are below 0.1: the brace follows the axis
  const braceG = P.group();
  // step 3: the middle tick, the guess and the answer
  const mid = P.group(), MI = 500, ME = -3 + 3 * MI / 999, MR = Math.pow(10, ME);
  const midTop = P.el('circle', {r: 0.12, fill: Y, cx: tx(ME), cy: -TY}, mid);
  const midLine = P.el('line', {stroke: Y, 'stroke-width': 0.04}, mid);
  const midDot = P.el('circle', {r: 0.12, fill: Y, cy: -BY}, mid);
  const midT = P.text('', 0, BY + 0.42, 36, Y, F, 'start', mid);
  P.text('lre[500] = ' + ME.toFixed(4).replace('-', '−'), tx(ME), TY + 0.95, 32, BL, F, 'middle', mid);
  const midQ = P.text('?', tx(ME) + 0.35, (TY + BY) / 2, 60, Y, F, 'middle', mid);
  const gG = P.group(), gDot = P.el('path', {fill: W}, gG), gT = P.text('', 0, BY + 1.05, 30, W, F, 'middle', gG);
  const src = P2_src(P);
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    E.forEach((e, j) => {
      SP.fade(top[j], B(1, 0, [j / NT * 0.7, j / NT * 0.7 + 0.3]));
      const d = B(2, 0, [0.05 + j / NT * 0.4, 0.45 + j / NT * 0.4]), x = SP.mix(tx(e), bx(Math.pow(10, e)), d), y = SP.mix(TY, BY, d);
      conn[j].setAttribute('x1', tx(e)); conn[j].setAttribute('y1', -TY); conn[j].setAttribute('x2', x); conn[j].setAttribute('y2', -y);
      SP.fade(conn[j], d > 0 ? 1 : 0);
      bot[j].setAttribute('x1', x); bot[j].setAttribute('x2', x); bot[j].setAttribute('y1', -(y - 0.16)); bot[j].setAttribute('y2', -(y + 0.16));
      SP.fade(bot[j], d > 0 ? 1 : 0);
    });
    // the brace comes after the ticks land
    if (braceLm !== lm) {
      braceLm = lm; braceG.textContent = '';
      const yb = BY - 0.72, x0 = bx(0.001), x1 = bx(0.1);
      bB = SP.brace(P, x0, yb, x1, yb, '667 of 1000 below 0.1', {parent: braceG, fs: 32, color: Y, gap: 0.26});
      bB.words.setAttribute('x', Math.max(XA + 1.95, (x0 + x1) / 2));
    }
    const old = k === 3 ? B(3, 0) : 0;
    SP.fade(bB.path, B(2, 1) * SP.mix(1, 0.5, old)); SP.fade(bB.words, B(2, 2) * SP.mix(1, 0.5, old));
    // step 3: the rest dims, the middle tick lights and asks; a guess lets it drop
    SP.fade(connG, SP.mix(1, 0.3, old)); SP.fade(topG, SP.mix(1, 0.4, old)); SP.fade(botG, SP.mix(1, 0.4, old));
    SP.fade(mid, k === 3 ? B(3, 0) : 0); mid.style.pointerEvents = 'none';
    const my = SP.mix(TY, BY, drop);
    midLine.setAttribute('x1', tx(ME)); midLine.setAttribute('y1', -TY); midLine.setAttribute('x2', SP.mix(tx(ME), bx(MR), drop)); midLine.setAttribute('y2', -my);
    midDot.setAttribute('cx', bx(MR)); SP.fade(midDot, drop);
    midT.setAttribute('x', bx(MR) + SP.mix(1.3, 0.2, lm)); midT.textContent = '0.0316'; SP.fade(midT, drop); SP.fade(midQ, 1 - drop);
    SP.fade(gG, k === 3 && guess !== null ? 1 : 0);
    if (guess !== null) {
      const gx = bx(guess);
      gDot.setAttribute('d', 'M ' + gx + ' ' + -(BY + 0.05) + ' l -0.13 -0.24 h 0.26 z');
      gT.setAttribute('x', gx); gT.textContent = 'guess ' + guess;
    }
  }
  const m = (k, i) => t => frame(k, i, t);
  const PLAN = {
    1: [[1400, m(1, 0)]],
    2: [[1400, m(2, 0), 500], [600, m(2, 1), 300], [500, m(2, 2)]],
    3: [[700, m(3, 0)]],
  };
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  function go(k) {
    if (lm !== (logB ? 1 : 0)) { lm = logB ? 1 : 0; blabels(); }   // a beat button during the axis move ends that move
    if (!k) { played = 0; rest(); return; }
    const lead = k === 3 && played < 2 ? [[1, () => P.press(2)], ...PLAN[2], [1, () => { frame(2, REST, 1); P.press(3); }]] : [];   // the lrs line unlocks steps 2 and 3 together: the first play shows step 2 first
    played = Math.max(played, k);
    SP.moves(P, [...lead, ...PLAN[k], [1, () => frame(k, REST, 1)]], 450);
  }
  const logBtn = P2_button(P, 'axis: linear', () => {
    logB = !logB; logBtn.textContent = 'axis: ' + (logB ? 'log' : 'linear'); logBtn.setAttribute('aria-pressed', String(logB));
    const a = lm, b = logB ? 1 : 0;
    bl.textContent = ''; P.tween(900, t => { lm = SP.mix(a, b, SP.smooth(t)); frame(P.at, REST, 1); if (t >= 1) blabels(); });
    P.say(logB ? 'Log axis: the ticks are even again.' : 'Linear axis: the ticks bunch up near 0.');
  });
  [0.5, 0.1, 0.03].forEach(g => P2_button(P, 'guess ' + g, () => {
    if (P2_locked(P, 3)) { P.say(P.lockMsg(3)); return; }
    if (P.at !== 3) P.press(3);
    played = 3; guess = g;
    const d0 = drop, l0 = lm, l1 = logB ? 1 : 0;   // the axis may be moving: this move finishes it too
    P.tween(900, t => { drop = SP.mix(d0, 1, SP.smooth(t)); if (l0 !== l1) { lm = SP.mix(l0, l1, SP.smooth(t)); if (t >= 1) blabels(); } frame(3, REST, 1); });
    const off = Math.abs(Math.log10(g / MR));
    P.say('lrs[500] = <em>0.0316</em>. Your guess ' + g + (off < 0.25 ? ' is close.' : ' is ' + (g > MR ? 'too big' : 'too small') + ': the middle exponent -1.5 gives 10**-1.5.'));
  }));
  function ownV() {   // lre and lrs have 1000 values: only their types come back
    const x = ownName(n, 'd2', 'lrs'), s = P2_shape(x);
    src.textContent = x ? 'your lrs: ' + x[1] + ', ticks: 41 of 1000' : 'ticks: 41 of the 1000 rates';
    src.setAttribute('fill', s && (s.length !== 1 || s[0] !== 1000) ? P2_C.R : P2_C.G);
  }
  blabels(); ownV(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { ownV(); rest(); });
  return P.box;
};
const P2_LRS = /\blrs\s*=\s*(10(\.0*)?\s*\*\*|torch\.pow\(\s*10|torch\.logspace\(|torch\.exp\(|\(?\s*10(\.0*)?\s*\)?\s*\*\*)/;
UNLOCK['3:d2'] = {beats: [[/\blre\s*=\s*\S/], [P2_LRS], [P2_LRS]],
  show: ['lre = torch.linspace(-3, 0, 1000)', 'lrs = 10**lre', 'lrs = 10**lre'], checks: [1, 2, 2]};

// Video 3 d3 (the pick of this group). Karpathy idea: at step i use the rate lrs[i]; keep the exponent and the loss.
// Loss against exponent shows a flat part (too slow), a valley (good) and a blow-up (too fast). Pick the valley.
// Quotes: "a good learning rate turns out to be somewhere around here" (0:50:05);
// "somewhere around -1 as the exponent of the learning rate" (0:50:47).
// Moves: M34 (drop a flag on the guess, then the sweep shows the valley), M16 (the loss as a dot that leaves a trail),
// M26 (lri blue on the x axis, lossi red on the y axis).
STEPVIS['3:d3'] = n => {
  const D = P2_D.d3 || {}, LS = D.lossi || [], NL = LS.length || 1000;
  const P = stepPanel(['lr = lrs[i]', 'p.data += -lr * p.grad', 'lri.append(lre[i])', 'lossi.append(loss.item())'], 'Tap the plot: where will the loss be lowest?', k => go(k));
  P.zero = true;
  const strip = P2_strip(P, 'X[ix]', 'Y[ix]', 'lr', [['lr', 'recipe']]);
  const W = SP.WHITE, Y = P2_C.Y, BL = P2_C.B, R = P2_C.R, G = P2_C.G, F = SP.SERIF, REST = 9;
  const heads = [
    [['for i in range(1000):', BL], ['   # one minibatch per step', P2_C.D]],
    [['lr = lrs[', BL], ['i', Y], [']', BL], ['   # 0.001 → 1', P2_C.D]],
    [['p.data += ', BL], ['-lr * p.grad', Y]],
    [['lri', BL], ['.append(lre[i])', BL]],
    [['lossi', R], ['.append(loss.item())', BL]],
  ].map(s => P2_head(P, s));
  const XA = -5.2, XB = 6.3, YA = -3.0, YB = 2.6, LMAX = 25;
  const px = e => XA + (e + 3) / 3 * (XB - XA), py = v => YA + Math.min(v, LMAX) / LMAX * (YB - YA);
  const lre = i => -3 + 3 * i / (NL - 1);
  const ax = P.group();
  P.el('line', {x1: XA, x2: XB, y1: -YA, y2: -YA, stroke: BL, 'stroke-width': 0.025}, ax);
  P.el('line', {x1: XA, x2: XA, y1: -YA, y2: -YB, stroke: R, 'stroke-width': 0.025}, ax);
  [-3, -2, -1, 0].forEach(e => P.text(String(e).replace('-', '−'), px(e), YA - 0.33, 30, BL, F, 'middle', ax));
  [0, 10, 20].forEach(v => P.text(String(v), XA - 0.15, py(v), 30, R, F, 'end', ax));
  P.text('lri', XB + 0.12, YA, 32, BL, F, 'start', ax);
  P.text('lossi', XA - 0.15, YB + 0.1, 30, R, F, 'end', ax);
  const tickG = P.group(), ticks = [];
  for (let j = 0; j < NL; j += 20) ticks.push(P.el('line', {x1: px(lre(j)), x2: px(lre(j)), y1: -YA, y2: -(YA + 0.14), stroke: BL, 'stroke-width': 0.02}, tickG));
  const trail = P.el('polyline', {fill: 'none', stroke: '#7FA6B5', 'stroke-width': 0.016});
  // the smoothed curve and the valley (a mean over 51 steps)
  const SM = LS.map((_, i) => { let s = 0, c = 0; for (let j = Math.max(0, i - 25); j <= Math.min(NL - 1, i + 25); j++) { s += LS[j]; c++; } return s / c; });
  let vi = 0; SM.forEach((v, i) => { if (v < SM[vi]) vi = i; });
  const VE = lre(vi);
  const smooth = P.el('polyline', {fill: 'none', stroke: BL, 'stroke-width': 0.05, pathLength: 1, 'stroke-dasharray': '1 1', points: SM.map((v, i) => px(lre(i)) + ',' + -py(v)).join(' ')});
  const val = P.group();
  P.el('line', {x1: px(VE), x2: px(VE), y1: -YA, y2: -(py(SM[vi]) + 1.6), stroke: Y, 'stroke-width': 0.03, 'stroke-dasharray': '0.08 0.06'}, val);
  P.text('valley: lre ≈ ' + VE.toFixed(1).replace('-', '−') + ', lr ≈ ' + Math.pow(10, VE).toFixed(2), px(VE), py(SM[vi]) + 1.9, 32, Y, F, 'middle', val);
  const words = P.group();
  [['too slow', -2.5, 21], ['good', VE - 0.3, SM[vi] - 1.4], ['unstable', -0.3, 17]].forEach(([s, e, v]) => P.text(s, px(e), py(v), 32, s === 'good' ? Y : G, F, 'middle', words));
  // the cursor: step i on the x axis, the size of the update above it
  const cur = P.group(), cDot = P.el('circle', {r: 0.11, fill: Y, cy: -YA}, cur), cT = P.text('', 0, YA + 0.42, 30, Y, F, 'middle', cur);
  const arrG = P.el('g', {}, cur), arr = P.el('line', {stroke: Y, 'stroke-width': 0.05}, arrG), arrT = P.text('−lr * grad', 0, 0, 30, Y, F, 'middle', arrG);
  const dotL = P.el('circle', {r: 0.1, fill: Y});
  // the flag: the learner's guess
  let flag = null, ownLast = null, revNow = false;
  const fG = P.group(), fPole = P.el('line', {stroke: W, 'stroke-width': 0.03}, fG), fTri = P.el('path', {fill: W}, fG), fT = P.text('', 0, 0, 30, W, F, 'start', fG);
  const gap = P.text('', 0, 0, 30, W, F, 'middle');
  const cue = P.group(), CX = px(-1.9), FY = YB - 0.2;   // before a guess: a ghost flag, with no words on the canvas
  P.el('line', {x1: CX, x2: CX, y1: -YA, y2: -FY, stroke: G, 'stroke-width': 0.025, 'stroke-dasharray': '0.08 0.08'}, cue);
  P.el('path', {d: 'M ' + CX + ' ' + -FY + ' l 0.45 0.15 l -0.45 0.15 z', fill: 'none', stroke: G, 'stroke-width': 0.025}, cue);
  const ownD = P.el('circle', {r: 0.13, fill: 'none', stroke: R, 'stroke-width': 0.04}), ownT = P.text('', XB - 0.35, 0, 30, R, F, 'end');
  P.svg.appendChild(val); val.querySelector('text').setAttribute('paint-order', 'stroke'); val.querySelector('text').setAttribute('stroke', '#000'); val.querySelector('text').setAttribute('stroke-width', 0.1);   // the valley words stay readable across a flag
  [ax, tickG, trail, smooth, val, words, cur, dotL, fG, gap, cue, ownD, ownT].forEach(g => { g.style.pointerEvents = 'none'; });
  function paintFlag(show) {
    SP.fade(fG, flag === null ? 0 : 1);
    if (flag === null) { gap.textContent = ''; return; }
    const x = px(flag);
    fPole.setAttribute('x1', x); fPole.setAttribute('x2', x); fPole.setAttribute('y1', -YA); fPole.setAttribute('y2', -FY);
    fTri.setAttribute('d', 'M ' + x + ' ' + -FY + ' l 0.45 0.15 l -0.45 0.15 z');
    const lf = x > XB - 2.2, tx = lf ? x - 0.12 : x + 0.5;   // near the right edge the words sit left of the pole
    fT.setAttribute('x', tx); fT.setAttribute('text-anchor', lf ? 'end' : 'start'); fT.setAttribute('y', -(FY - 0.15)); fT.textContent = 'guess ' + flag.toFixed(1).replace('-', '−');
    const off = Math.abs(flag - VE);
    gap.setAttribute('x', tx); gap.setAttribute('y', -(FY - 0.6)); gap.setAttribute('text-anchor', lf ? 'end' : 'start');
    gap.textContent = show ? (off < 0.3 ? 'close' : 'off by ' + off.toFixed(1)) : '';
    gap.setAttribute('fill', off < 0.3 ? Y : W);
  }
  // the whole picture at beat k, move mv, time t of that move. mv = REST is the end of the beat.
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    // steps 1 to 3 walk the cursor along the sweep; step 4 walks the loss
    const walk = k === 0 ? 0 : k <= 3 ? at(0, [0.02, 1]) : 1, i = Math.round(walk * (NL - 1)), xi = px(lre(i)), lr = Math.pow(10, lre(i));
    SP.fade(cur, k === 0 ? 0 : k <= 3 ? 1 : 1 - B(4, 0, [0, 0.1]));   // the cursor is a pointer, not a result: the loss dot takes over
    cDot.setAttribute('cx', xi); cT.setAttribute('x', Math.max(XA + 1.5, Math.min(XB - 1.5, xi)));
    cT.textContent = 'i = ' + i + ',  lr = ' + lr.toFixed(i < 500 ? 4 : 3);
    const big = lr * 3.2;   // the update grows 1000 times over the sweep
    arr.setAttribute('x1', xi); arr.setAttribute('x2', xi); arr.setAttribute('y1', -(YA + 0.75)); arr.setAttribute('y2', -(YA + 0.75 + big));
    arrT.setAttribute('x', Math.min(XB - 0.75, xi)); arrT.setAttribute('y', -(YA + 1.0 + big));
    SP.fade(arrG, k === 2 ? 1 : k > 2 ? 0.3 : 0);
    // lri: ticks drop on the x axis behind the cursor
    const tickTo = k > 3 ? NL : k === 3 ? i : 0;
    ticks.forEach((l, q) => SP.fade(l, q * 20 < tickTo ? 1 : 0));
    // lossi: the dot traces the loss and leaves a trail; then the trail dims and the smoothed curve draws
    const m = k === 4 ? Math.round(at(0, [0, 1]) * (NL - 1)) : -1;
    trail.setAttribute('points', m < 0 ? '' : LS.slice(0, m + 1).map((v, j) => px(lre(j)) + ',' + -py(v)).join(' '));
    trail.setAttribute('stroke-opacity', SP.mix(0.5, 0.3, B(4, 1, [0, 0.3])));
    SP.fade(dotL, m < 0 ? 0 : 1);
    if (m >= 0) { dotL.setAttribute('cx', px(lre(m))); dotL.setAttribute('cy', -py(LS[m])); }
    const se = B(4, 1); smooth.setAttribute('stroke-dashoffset', 1 - se); SP.fade(smooth, se > 0 ? 1 : 0);
    const ve = B(4, 2); SP.fade(val, ve); SP.fade(words, B(4, 3));
    revNow = ve >= 1;
    paintFlag(revNow);
    SP.fade(cue, flag === null ? 1 - ve : 0);
    SP.fade(gap, ve);
    const ol = ownLast !== null && k === 4 ? ve : 0;
    SP.fade(ownD, ol); SP.fade(ownT, ol);
    if (ownLast !== null) { ownD.setAttribute('cx', px(0)); ownD.setAttribute('cy', -py(ownLast)); ownT.setAttribute('y', -(py(ownLast) - 0.75)); ownT.textContent = 'yours ' + ownLast.toFixed(2); }
  }
  const m = (k, i) => t => frame(k, i, t);
  const PLAN = {
    1: [[3000, m(1, 0)]],
    2: [[3000, m(2, 0)]],
    3: [[3000, m(3, 0)]],
    4: [[2800, m(4, 0), 450], [1000, m(4, 1), 450], [600, m(4, 2), 450], [500, m(4, 3)]],
  };
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  function go(k) {
    if (!k) { rest(); return; }
    SP.moves(P, [...PLAN[k], [1, () => frame(k, REST, 1)]], 450);
  }
  P.svg.addEventListener('click', e => {
    const p = P2_pt(P, e);
    if (!p || p[1] > YB + 0.1 || p[1] < YA - 0.5 || p[0] < XA - 0.2 || p[0] > XB + 0.2) return;
    flag = Math.max(-3, Math.min(0, (p[0] - XA) / (XB - XA) * 3 - 3)); if (flag > -0.05) flag = 0;   // never print -0.0
    paintFlag(revNow); SP.fade(cue, 0);
    P.say(P.at === 4 ? 'Your guess: <em>' + flag.toFixed(1) + '</em>. Valley: <em>' + VE.toFixed(1) + '</em>.' : 'Guess: lre = <em>' + flag.toFixed(1) + '</em>. Step 4 draws the loss.');
  });
  function ownV() {   // lri and lossi are lists of 1000: only their first 3 items come back. loss is the last step.
    ownLast = P2_num(ownName(n, 'd3', 'loss'));
    const li = ownName(n, 'd3', 'lossi');
    const bad = ownLast !== null && Math.abs(ownLast - (D.last || 0)) > 0.01;
    ownD.setAttribute('stroke', bad ? R : Y); ownT.setAttribute('fill', bad ? R : Y);
    const c = li && String(li[1]).match(/^list of (\d+)/);
    strip.say((c ? 'your lossi: ' + c[1] + ' losses, curve: reference run' : 'one reference run') + ', one minibatch per step');
  }
  ownV(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { ownV(); rest(); });
  return P.box;
};
UNLOCK['3:d3'] = {beats: [
  [/\blr\s*=\s*(lrs\s*\[|float\(\s*lrs|10(\.0*)?\s*\*\*|torch\.pow\()/, /\bp\.data\s*(\+=\s*-\s*\(?\s*lrs\s*\[|-=\s*\(?\s*lrs\s*\[)/],
  [/\bp\.data\s*(\+=\s*-\s*\(?\s*(lr\b|lrs\s*\[|10)|-=\s*\(?\s*(lr\b|lrs\s*\[|10))/, /\bp\.data\s*=\s*p\.data\s*-/, /\bp\.data\.(add_|sub_)\(/],
  [/\blri\s*(\.append\(|\+=|\.extend\()/],
  [/\blossi\s*(\.append\(|\+=|\.extend\()/]],
  show: ['lr = lrs[i]', 'p.data += -lr * p.grad', 'lri.append(lre[i])', 'lossi.append(loss.item())'], checks: [4, 3, 2]};

// Drag a cut handle along a bar: drag(P, handleEl, toUnit(x) -> value, set(value)). Pointer events, so touch works too.
function P2_drag(P, h, toV, set, ok) {
  h.style.cursor = 'ew-resize'; h.style.touchAction = 'none';
  h.addEventListener('pointerdown', e => {
    if (ok && !ok()) return;
    e.preventDefault(); e.stopPropagation(); try { h.setPointerCapture(e.pointerId); } catch (x) { /* a pointer the page did not see */ }
    const mv = ev => { const p = P2_pt(P, ev); if (p) set(toV(p[0])); };
    const up = () => { h.removeEventListener('pointermove', mv); h.removeEventListener('pointerup', up); h.removeEventListener('pointercancel', up); };
    h.addEventListener('pointermove', mv); h.addEventListener('pointerup', up); h.addEventListener('pointercancel', up);
  });
}
// a cut handle: a triangle under the bar and a line through it
function P2_handle(P, color, y0, y1) {
  const g = P.group();
  P.el('line', {x1: 0, x2: 0, y1: -y0, y2: -y1, stroke: color, 'stroke-width': 0.04}, g);
  P.el('path', {d: 'M 0 ' + -y1 + ' l -0.2 0.32 h 0.4 z', fill: color}, g);
  P.el('rect', {x: -0.35, y: -y0 - 0.1, width: 0.7, height: y0 - y1 + 0.6, fill: 'transparent'}, g);
  const t = P.text('', 0, y1 - 0.55, 30, color, SP.SERIF, 'middle', g);
  return {g, t};
}

// Video 3 e1 (runs in the page). Karpathy idea: a big net can memorise its training data, so keep names aside.
// Shuffle, then cut at 80% and 90%: train fits the parameters, dev tunes the settings, test scores once at the end.
// Quotes: "memorizing your training set verbatim" (0:54:06); "evaluating the loss on the test split very, very sparingly" (0:55:54).
// Picture: Karpathy's 80/10/10 split bar. Moves: M10 (a strip split by share), M26 (n1 blue, n2 yellow, the parts in the same colours).
STEPVIS['3:e1'] = n => {
  const D = P2_D.e1 || {}, W0 = ['emma', 'olivia', 'ava', 'isabella', 'sophia', 'charlotte', 'mia', 'amelia', 'harper', 'evelyn',
    'abigail', 'emily', 'elizabeth', 'mila', 'ella', 'avery', 'sofia', 'camila', 'aria', 'scarlett', 'victoria', 'madison', 'luna', 'grace', 'chloe',
    'penelope', 'layla', 'riley', 'zoey', 'nora', 'lily', 'eleanor', 'hannah', 'lillian', 'addison', 'aubrey', 'ellie', 'stella', 'natalie', 'zoe'];
  const WS = D.words || W0, NW = 40;
  const P = stepPanel(['random.shuffle(words)', 'n1 = int(0.8*len(words))', 'n2 = int(0.9*len(words))'], 'Drag a cut on the bar.', k => go(k));
  P.zero = true;
  const W = SP.WHITE, F = SP.SERIF, GR = P2_C.G, REST = 9;
  const heads = [
    [['words', P2_C.W], ['   # 40 names, most common first', P2_C.D]],
    [['random.seed(42); random.shuffle(words)', P2_C.B]],
    [['n1', P2_C.B], [' = int(', P2_C.W], ['0.8', P2_C.B], ['*len(words))', P2_C.W]],
    [['n2', P2_C.Y], [' = int(', P2_C.W], ['0.9', P2_C.Y], ['*len(words))', P2_C.W]],
  ].map(s => P2_head(P, s));
  const BX = -6.0, CW = 0.3, BY = 2.5, BH = 0.42, PC = [P2_C.B, P2_C.Y, P2_C.R];   // the bar: three solid parts, 0.3 wide per name
  P2_rect(P, BX, BY, NW * CW, BH, {fill: P2_C.D, 'fill-opacity': 0.35});
  const seg = PC.map(c => P.el('rect', {fill: c, 'fill-opacity': 0.85}));
  P.text('0', BX, BY + 0.25, 26, P2_C.D, F, 'middle'); P.text('40', BX + NW * CW, BY + 0.25, 26, P2_C.D, F, 'middle');
  // the names: first all 40 in a 10 x 4 grid, then 8 chips, the dots, the last chip, the brace (Huge 1). Slot 8 is the dots, 9 is the last chip.
  const SX = s => -5.99 + s * 1.33, CY = 0.72, slotOf = i => i < 8 ? i : i === NW - 1 ? 9 : 8, GX = i => SX(i % 10), GY = i => 0.98 - Math.floor(i / 10) * 0.56;
  const chips = W0.map(w => { const g = P.group(); const r = P2_rect(P, -0.61, 0.26, 1.22, 0.52, {rx: 0.06, fill: '#000', stroke: P2_C.D, 'stroke-width': 0.03}, g);
    const t = P.text(w, 0, 0, 24, W, F, 'middle', g); g.style.pointerEvents = 'none'; return {g, r, t, w}; });
  const pos0 = W0.map((_, i) => i), pos1 = W0.map(w => WS.indexOf(w));   // where each name sits before and after the shuffle
  const shortG = P.group(); shortG.style.pointerEvents = 'none'; SP.hdots(P, SX(8), CY, shortG);
  SP.brace(P, SX(0) - 0.61, CY - 0.4, SX(9) + 0.61, CY - 0.4, '40 names', {fs: 32, gap: 0.26, parent: shortG});
  const h1 = P2_handle(P, P2_C.B, BY + 0.05, BY - BH - 0.15), h2 = P2_handle(P, P2_C.Y, BY + 0.05, BY - BH - 0.15);
  h1.t.setAttribute('text-anchor', 'end'); h1.t.setAttribute('x', -0.1); h2.t.setAttribute('text-anchor', 'start'); h2.t.setAttribute('x', 0.1);
  const roleT = [P2_line(P, [], -6.0, -1.35, 34), P2_line(P, [], -1.1, -1.35, 34), P2_line(P, [], 3.0, -1.35, 34)];
  roleT.forEach(t => t.setAttribute('font-family', F));
  const roleS = [P.text('fit the parameters', -6.0, -1.85, 28, GR, F, 'start'), P.text('tune the settings', -1.1, -1.85, 28, GR, F, 'start'),
    P.text('score once, at the end', 3.0, -1.85, 28, GR, F, 'start')];
  const fml = P2_line(P, [], -6.0, -2.6, 34); fml.setAttribute('font-family', F);
  const src = P2_src(P);
  let n1 = 32, n2 = 36, own = null;
  const part = i => i < n1 ? 0 : i < n2 ? 1 : 2;
  // the whole picture at beat k, move mv, time t of that move. mv = REST is the end of the beat.
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    const sh = B(1, 0), s1 = B(2, 0), s2 = B(3, 0), shE = B(3, 4), done = sh >= 1 || k > 1;
    SP.fade(shortG, shE);
    // the shuffle: one move with an arc, in the grid. The shorten comes last, after the split is coloured.
    chips.forEach((c, j) => {
      const a = pos0[j], b = pos1[j], e = B(1, 0, [(j % 8) * 0.03, 0.75 + (j % 8) * 0.03]);
      const i = done ? pos1[j] : pos0[j];   // the place it ends in
      P2_at(c.g, SP.mix(SP.mix(GX(a), GX(b), e), SX(slotOf(b)), shE), SP.mix(SP.mix(GY(a), GY(b), e) + Math.sin(Math.PI * e) * 0.3, CY, shE));
      const col = k >= 3 ? (s2 > 0 ? PC[part(i)] : P2_C.B) : k >= 2 && i < n1 ? P2_C.B : P2_C.D;
      c.r.setAttribute('stroke', col); c.t.setAttribute('fill', k >= 2 && (k >= 3 || i < n1) ? col : W);
      SP.fade(c.g, (slotOf(b) === 8 ? 1 - shE : 1) * (k === 2 && i >= n1 ? 0.6 : 1));
    });
    SP.put(seg[0], [BX, BY - BH, n1 * CW, BH]); SP.put(seg[1], [BX + n1 * CW, BY - BH, (n2 - n1) * CW, BH]); SP.put(seg[2], [BX + n2 * CW, BY - BH, (NW - n2) * CW, BH]);
    SP.fade(seg[0], s1); SP.fade(seg[1], s2); SP.fade(seg[2], s2);
    P2_at(h1.g, BX + n1 * CW, 0, s1); h1.t.textContent = 'n1 = ' + n1;
    P2_at(h2.g, BX + n2 * CW, 0, s2); h2.t.textContent = 'n2 = ' + n2;
    h1.g.style.pointerEvents = k >= 2 ? 'auto' : 'none'; h2.g.style.pointerEvents = k >= 3 ? 'auto' : 'none';
    P2_set(roleT[0], [['train ', P2_C.B], [String(n1), P2_C.W]]); P2_set(roleT[1], [['dev ', P2_C.Y], [String(n2 - n1), P2_C.W]]); P2_set(roleT[2], [['test ', P2_C.R], [String(NW - n2), P2_C.W]]);
    // each title, then its words after it
    roleT.forEach((r, j) => { SP.fade(r, j === 0 ? B(2, 1) : B(3, 1)); SP.fade(roleS[j], j === 0 ? B(2, 2) : B(3, 2)); });
    const both = k > 3 || (k === 3 && mv >= 3), fr = v => (v / NW).toFixed(3).replace(/0+$/, '').replace(/\.$/, '');
    if (both) P2_set(fml, [['n1', P2_C.B], [' = ' + n1 + ',  ', P2_C.W], ['n2', P2_C.Y], [' = int(' + fr(n2) + ' * 40) = ', P2_C.W], [String(n2), P2_C.Y]]);
    else P2_set(fml, [['n1', P2_C.B], [' = int(' + fr(n1) + ' * 40) = ', P2_C.W], [String(n1), P2_C.B]]);
    SP.fade(fml, k < 2 ? 0 : k === 2 ? B(2, 3) : mv === 3 ? at(3, [0, 1]) : 1);
  }
  const m = (k, i) => t => frame(k, i, t);
  const PLAN = {
    1: [[1400, m(1, 0)]],
    2: [[700, m(2, 0), 300], [400, m(2, 1), 500], [400, m(2, 2), 300], [400, m(2, 3)]],
    3: [[700, m(3, 0), 300], [400, m(3, 1), 500], [400, m(3, 2), 300], [400, m(3, 3), 900], [1000, m(3, 4)]],
  };
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  function go(k) {
    if (!k) { rest(); return; }
    SP.moves(P, [...PLAN[k], [1, () => frame(k, REST, 1)]], 450);
  }
  const toV = x => Math.round((x - BX) / CW);
  P2_drag(P, h1.g, toV, v => { n1 = Math.max(1, Math.min(n2 - 1, v)); rest(); P.say('n1 = <em>' + n1 + '</em>: train ' + n1 + ', dev ' + (n2 - n1) + '.'); }, () => P.at >= 2);
  P2_drag(P, h2.g, toV, v => { n2 = Math.max(n1 + 1, Math.min(NW - 1, v)); rest(); P.say('n2 = <em>' + n2 + '</em>: dev ' + (n2 - n1) + ', test ' + (NW - n2) + '.'); }, () => P.at >= 3);
  function ownV() {   // a page run sends n1 and n2 as their reprs; words is shuffled in place, so it does not come back
    const a = ownLocal(n, 'e1', 'n1'), b = ownLocal(n, 'e1', 'n2'), v1 = a ? SP.ints(a[1])[0] : null, v2 = b ? SP.ints(b[1])[0] : null;
    own = a || b ? [v1, v2] : null;
    n1 = v1 !== null && v1 !== undefined && v1 > 0 && v1 < NW ? v1 : 32; n2 = v2 !== null && v2 !== undefined && v2 > n1 && v2 < NW ? v2 : 36;
    src.textContent = own ? 'your n1 = ' + v1 + ', n2 = ' + v2 + ', order: CPython, seed 42' : 'order: CPython, seed 42';
    src.setAttribute('fill', own && (v1 !== 32 || v2 !== 36) ? P2_C.R : P2_C.G);
  }
  ownV(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { ownV(); rest(); });
  return P.box;
};
UNLOCK['3:e1'] = {beats: [[/\brandom\.shuffle\(/, /\bwords\s*=\s*random\.sample\(/, /\.shuffle\(\s*words\b/], [/\bn1\s*=/], [/\bn2\s*=/]],
  show: ['random.shuffle(words)', 'n1 = int(0.8*len(words))', 'n2 = int(0.9*len(words))'], checks: [2, 1]};

// Video 3 e2. Karpathy idea: build_dataset turns a list of names into X and Y. Call it once per slice of the shuffled
// names; one name gives several examples, so the splits count examples, not names.
// Quotes: "I'm converting this to be a function" (0:56:47); "the individual examples made from those words" (0:58:20).
// Moves: M10 (names become example piles: the names bar flows into the examples bar), M26 (train blue, dev yellow, test red).
STEPVIS['3:e2'] = n => {
  const D = P2_D.e2 || {}, NW = D.N || 32033, CUM = D.cum || [], TOT = D.tot || 228146, REF = D.sizes || [182625, 22655, 22866], FIRST = D.first || [];
  const P = stepPanel(['Xtr, Ytr = build_dataset(words[:n1])', 'Xdev, Ydev = …(words[n1:n2])', 'Xte, Yte = …(words[n2:])'], 'Drag a cut on the names bar.', k => go(k));
  P.zero = true;
  const strip = P2_strip(P, 'X', 'Y', 'X');
  const F = SP.SERIF, G = P2_C.G, REST = 9;
  const heads = [
    [['words', P2_C.W], ['   # 32,033 names, shuffled; n1, n2 at 80%, 90%', P2_C.D]],
    [['Xtr, Ytr', P2_C.B], [' = build_dataset(words[', P2_C.W], [':n1', P2_C.B], ['])', P2_C.W]],
    [['Xdev, Ydev', P2_C.Y], [' = build_dataset(words[', P2_C.W], ['n1:n2', P2_C.Y], ['])', P2_C.W]],
    [['Xte, Yte', P2_C.R], [' = build_dataset(words[', P2_C.W], ['n2:', P2_C.R], ['])', P2_C.W]],
  ].map(s => P2_head(P, s));
  const XA = -5.2, XW = 11.8, NY = 2.0, EY = -1.3, BH = 0.45, PC = [P2_C.B, P2_C.Y, P2_C.R], CNTX = [-2.0, 1.6, 4.9];
  let p1 = 80, p2 = 90, own = null;
  const cut = p => Math.floor(p / 100 * NW), ex = p => CUM[p] !== undefined ? CUM[p] : Math.round(p / 100 * TOT);
  P.text('names', XA - 0.15, NY - BH / 2, 32, G, F, 'end');
  const exName = P.text('examples', XA - 0.15, EY - BH / 2, 32, G, F, 'end');
  const flow = [0, 1, 2].map(j => P.el('polygon', {fill: PC[j], 'fill-opacity': 0.18}));
  const nb = [0, 1, 2].map(j => P.el('rect', {fill: PC[j], 'fill-opacity': 0.35, stroke: PC[j], 'stroke-width': 0.02}));
  const eb = [0, 1, 2].map(j => P.el('rect', {fill: PC[j], 'fill-opacity': 0.85}));
  P2_rect(P, XA, EY, XW, BH, {fill: 'none', stroke: P2_C.D, 'stroke-width': 0.02, 'stroke-dasharray': '0.08 0.06'});
  const h1 = P2_handle(P, P2_C.B, NY + 0.05, NY + 0.15), h2 = P2_handle(P, P2_C.Y, NY + 0.05, NY + 0.15);
  [h1, h2].forEach(h => { h.g.querySelector('path').setAttribute('transform', 'scale(1 -1) translate(0 ' + 2 * (NY + 0.15) + ')'); h.t.setAttribute('y', -(NY + 0.3)); });
  h1.t.setAttribute('text-anchor', 'end'); h1.t.setAttribute('x', -0.3); h2.t.setAttribute('text-anchor', 'start'); h2.t.setAttribute('x', 0.3);
  // one name and its examples, in the train part
  const w0 = FIRST[0] || 'yuheng', smp = P.group(), smpX = -4.2 + 0.2 * (w0.length + 4), smpY = 0.3;
  P.text("'" + w0 + "' →", -4.2, smpY, 32, P2_C.W, F, 'start', smp);
  for (let i = 0; i <= w0.length; i++) P2_rect(P, smpX + i * 0.32, smpY + 0.13, 0.26, 0.26, {rx: 0.04, fill: P2_C.B, 'fill-opacity': 0.85}, smp);
  P.text((w0.length + 1) + ' examples', smpX + (w0.length + 1) * 0.32 + 0.15, smpY, 30, G, F, 'start', smp);
  smp.style.pointerEvents = 'none';
  const cnt = [0, 1, 2].map(j => P.text('', CNTX[j], EY - BH - 0.45, 34, PC[j], F, 'middle'));   // examples, in colour, under their bar
  const nm = [0, 1, 2].map(() => P.text('', 0, NY - BH - 0.3, 28, G, F, 'middle'));   // names, under the names bar
  // the whole picture at beat k, move mv, time t of that move. mv = REST is the end of the beat.
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    const a = cut(p1), b = cut(p2), nx = [0, a, b, NW].map(v => XA + v / NW * XW), E = [0, ex(p1), ex(p2), TOT], exx = E.map(v => XA + v / TOT * XW);
    const sizes = [E[1], E[2] - E[1], TOT - E[2]], cuts80 = p1 === 80 && p2 === 90;
    const show = own && cuts80 ? own.map((v, j) => v === null ? sizes[j] : v) : sizes;
    [0, 1, 2].forEach(j => {
      SP.put(nb[j], [nx[j] + 0.01, NY - BH, nx[j + 1] - nx[j] - 0.02, BH]);
      const e = B(j + 1, 0), yb = SP.mix(NY - BH, EY, e);
      flow[j].setAttribute('points', [[nx[j], NY - BH], [nx[j + 1], NY - BH], [SP.mix(nx[j + 1], exx[j + 1], e), yb], [SP.mix(nx[j], exx[j], e), yb]].map(p => p[0] + ',' + -p[1]).join(' '));
      SP.fade(flow[j], e > 0 ? 1 : 0);
      SP.put(eb[j], [exx[j] + 0.01, EY - BH, (exx[j + 1] - exx[j] - 0.02) * (e >= 1 ? 1 : 0), BH]);
      const c = B(j + 1, 1);
      cnt[j].textContent = ['Xtr ', 'Xdev ', 'Xte '][j] + P2_fmt(Math.round(show[j] * c));   // the count ticks up in place
      SP.fade(cnt[j], c > 0 ? 1 : 0);
      cnt[j].setAttribute('fill', own && own[j] !== null && cuts80 && own[j] !== REF[j] ? P2_C.R : PC[j]);
      nm[j].setAttribute('x', (nx[j] + nx[j + 1]) / 2); nm[j].textContent = P2_fmt([a, b - a, NW - b][j]);
    });
    SP.fade(exName, B(1, 1));
    strip.say(own && cuts80 ? 'your splits: ' + own.map(v => v === null ? '?' : P2_fmt(v)).join(', ') + ' examples' : cuts80 ? 'reference: names.txt, seed 42' : 'cuts moved: reference counts');
    P2_at(h1.g, nx[1], 0, 1); h1.t.textContent = 'n1 ' + p1 + '%';
    P2_at(h2.g, nx[2], 0, 1); h2.t.textContent = 'n2 ' + p2 + '%';
    // the first train name, opened into its examples, comes after the train bar and dims at the next split
    SP.fade(smp, B(1, 2) * SP.mix(1, 0.3, B(2, 0, [0, 0.4])));
  }
  const m = (k, i) => t => frame(k, i, t);
  const PLAN = {
    1: [[1000, m(1, 0), 200], [700, m(1, 1), 450], [500, m(1, 2)]],
    2: [[1000, m(2, 0), 200], [700, m(2, 1)]],
    3: [[1000, m(3, 0), 200], [700, m(3, 1)]],
  };
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  function go(k) {
    if (!k) { rest(); return; }
    SP.moves(P, [...PLAN[k], [1, () => frame(k, REST, 1)]], 450);
  }
  const toP = x => Math.round((x - XA) / XW * 100);
  P2_drag(P, h1.g, toP, v => { p1 = Math.max(1, Math.min(p2 - 1, v)); rest(); P.say('n1 at ' + p1 + '%: train <em>' + P2_fmt(ex(p1)) + '</em> examples.'); });
  P2_drag(P, h2.g, toP, v => { p2 = Math.max(p1 + 1, Math.min(99, v)); rest(); P.say('n2 at ' + p2 + '%: dev <em>' + P2_fmt(ex(p2) - ex(p1)) + '</em>, test <em>' + P2_fmt(TOT - ex(p2)) + '</em>.'); });
  function ownV() {   // a Mac run sends each split as 'tensor (182625, 3) int64'
    const s = ['Xtr', 'Xdev', 'Xte'].map(k => P2_shape(ownName(n, 'e2', k)));
    own = s.some(Boolean) ? s.map(x => x ? x[0] : null) : null;
  }
  ownV(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { ownV(); rest(); });
  return P.box;
};
UNLOCK['3:e2'] = {beats: [[/\bXtr\s*,\s*Ytr\s*=/], [/\bXdev\s*,\s*Ydev\s*=/], [/\bXte\s*,\s*Yte\s*=/]],
  show: ['Xtr, Ytr = build_dataset(words[:n1])', 'Xdev, Ydev = build_dataset(words[n1:n2])', 'Xte, Yte = build_dataset(words[n2:])'], checks: [1, 2, 3]};

// Video 3 e3. Karpathy idea: the net trained on the train split only. The loss on the dev split, which it never saw,
// tells if it memorises. Dev about equal to train: not memorising, so the net is too small; a bigger net should help.
// Quotes: "the neural network when it was training did not see these dev examples" (1:00:01);
// "this model is not powerful enough to just be purely memorizing the data" (1:00:24).
// Moves: M34 (guess dev lower, equal or higher, then the dev bar rises), M10 (all 22,655 dev rows as one block whose width
// follows each tensor, beside d1's 32-row sliver), M29 (a ghost bar: the big gap of a net that memorises).
STEPVIS['3:e3'] = n => {
  const D = P2_D.e3 || {}, TR = D.train || 3.1281, DEV = D.dev || 3.1242, NDEV = 22655;
  const P = stepPanel(['emb = C[Xdev]', 'h = torch.tanh(…)', 'logits = h @ W2 + b2', 'dev_loss = …item()'], 'Guess first: is the dev loss lower, equal or higher?', k => go(k));
  P.zero = true;
  const strip = P2_strip(P, 'Xdev', 'Ydev', 'Xdev');
  const W = SP.WHITE, Y = P2_C.Y, BL = P2_C.B, G = P2_C.G, F = SP.SERIF, REST = 9;
  const heads = [
    [['# trained 200 steps on ', P2_C.D], ['Xtr', BL], [' only', P2_C.D]],
    [['emb = C[', BL], ['Xdev', Y], [']', BL]],
    [['h = torch.tanh(emb.view(-1, 6) @ W1 + b1)', BL]],
    [['logits = h @ W2 + b2', BL]],
    [['dev_loss', Y], [' = F.cross_entropy(logits, ', BL], ['Ydev', Y], [').item()', BL]],
  ].map(s => P2_head(P, s));
  // the block: all 22,655 dev rows, as tall as the panel; its width is the second size of each tensor (M10)
  const BX = -4.6, BT = 2.55, BHt = 4.05, BBt = BT - BHt;
  const ST = [['Xdev', 3, '(22655, 3)', P2_C.D], ['emb', 6, '(22655, 3, 2)', BL], ['h', 100, '(22655, 100)', BL], ['logits', 27, '(22655, 27)', Y]];
  const wOf = c => c > 10 ? c * 0.048 : c * 0.15;   // h: 4.8 wide, logits 1.3, emb 0.9, Xdev 0.45
  const blk = P2_rect(P, BX, BT, 0.6, BHt, {fill: P2_C.D, 'fill-opacity': 0.35, stroke: P2_C.D, 'stroke-width': 0.02});
  const cols = P.group();
  const left = P.group();
  SP.brace(P, BX - 0.12, BT, BX - 0.12, BBt, '', {parent: left});
  P.text('22,655', BX - 0.45, BT - BHt / 2 + 0.2, 32, W, F, 'end', left); P.text('rows', BX - 0.45, BT - BHt / 2 - 0.2, 32, W, F, 'end', left);
  const under = P.group();
  // d1's minibatch for contrast: 32 rows is a sliver at this scale
  const mb = P.group();
  P2_rect(P, BX - 1.9, BBt + 0.03, 0.6, 0.03, {fill: BL}, mb);
  P.text('32', BX - 1.6, BBt + 0.32, 30, BL, F, 'middle', mb);
  // the bars: train (blue) and dev (yellow), and a ghost of a dev bar for a net that memorises
  const BB = -2.55, SC = 0.95, bx = [1.2, 2.7], BW = 1.15, TX = bx[1] + BW + 0.5;
  P.el('line', {x1: 0.95, x2: 4.1, y1: -BB, y2: -BB, stroke: P2_C.D, 'stroke-width': 0.02});
  P2_rect(P, bx[0], BB + TR * SC, BW, TR * SC, {fill: BL, 'fill-opacity': 0.85});
  P.text('train', bx[0] + BW / 2, BB - 0.33, 32, BL, F, 'middle'); P.text('dev', bx[1] + BW / 2, BB - 0.33, 32, Y, F, 'middle');
  P.text(TR.toFixed(4), bx[0] + BW / 2, BB + TR * SC + 0.3, 32, BL, F, 'middle');
  const dvR = P.el('rect', {fill: Y, 'fill-opacity': 0.85});
  const dvQ = P2_rect(P, bx[1], BB + TR * SC, BW, TR * SC, {fill: 'none', stroke: Y, 'stroke-width': 0.03, 'stroke-dasharray': '0.1 0.07'});
  const qT = P.text('?', bx[1] + BW / 2, BB + TR * SC / 2, 60, Y, F, 'middle');
  const dvT = P.text('', bx[1] + BW / 2, 0, 32, Y, F, 'middle');
  const GH = TR + 1.6, gh = P.group();
  P2_rect(P, bx[1], BB + GH * SC, BW, GH * SC, {fill: 'none', stroke: G, 'stroke-width': 0.025, 'stroke-dasharray': '0.06 0.06'}, gh);
  P.el('path', {d: 'M ' + (bx[1] + BW + 0.2) + ' ' + -(BB + TR * SC) + ' h 0.12 V ' + -(BB + GH * SC) + ' h -0.12', fill: 'none', stroke: G, 'stroke-width': 0.03, 'stroke-dasharray': '0.06 0.05'}, gh);
  P.text('big gap', TX, BB + (TR + GH) / 2 * SC + 0.2, 30, G, F, 'start', gh);
  P.text('= overfit', TX, BB + (TR + GH) / 2 * SC - 0.2, 30, G, F, 'start', gh);
  const real = P.group(), realB = P.el('path', {fill: 'none', stroke: Y, 'stroke-width': 0.04}, real);
  const realT = P.text('', TX, 0, 30, Y, F, 'start', real), realT2 = P.text('', TX, 0, 30, Y, F, 'start', real);
  const guessT = P.text('', (bx[0] + bx[1] + BW) / 2, BB - 0.8, 28, G, F, 'middle');
  let dev = DEV, guess = null, shapes = {};
  // the whole picture at beat k, move mv, time t of that move. mv = REST is the end of the beat.
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    // the block takes the width of this step's tensor; at step 4 it squeezes into one number
    const si = Math.min(k, 3), [nm, c, sh, col] = ST[si], sq = B(4, 0);
    const w = k >= 1 && k <= 3 ? SP.mix(wOf(ST[k - 1][1]), wOf(c), at(0, [0, 1])) : wOf(c), ww = w * (1 - sq), keep = SP.mix(1, 0.3, sq);
    blk.setAttribute('width', ww + 0.02); blk.setAttribute('fill', col); blk.setAttribute('stroke', col);
    SP.fade(blk, keep); SP.fade(cols, keep); SP.fade(left, keep);
    cols.textContent = '';
    if (sq < 1) for (let j = 1; j < c; j++) { const x = BX + ww * j / c; P.el('line', {x1: x, x2: x, y1: -BT, y2: -(BT - BHt), stroke: '#000', 'stroke-width': c > 30 ? 0.008 : 0.025}, cols); }
    // the brace under the block: the second size, with the shape
    const mine = shapes[nm], bad = mine && mine !== sh;
    under.textContent = '';
    const br = SP.brace(P, BX, BBt - 0.12, BX + Math.max(ww, 0.02), BBt - 0.12, '', {parent: under, gap: 0.26});
    SP.fade(br.path, 1 - sq);
    br.words.setAttribute('x', BX); br.words.setAttribute('text-anchor', 'start'); br.words.setAttribute('font-size', 34 * 0.0115);
    if (k === 4) { P2_set(br.words, [['dev_loss', Y], [' = ' + dev.toFixed(4), W]]); }
    else P2_set(br.words, [[nm, col === P2_C.D ? G : col], ['  ' + (mine || sh), bad ? P2_C.R : W]]);
    SP.fade(mb, k === 0 ? 0 : k === 4 ? keep : 1);
    // step 4: the dev bar rises, hold, the real gap, hold, the ghost of a net that memorises
    const g = B(4, 1), h = dev * SC * g;
    SP.put(dvR, [bx[1], BB, BW, h]);
    dvT.setAttribute('y', -(BB + h + 0.3)); dvT.textContent = g > 0 ? (dev * g).toFixed(4) : '';
    SP.fade(dvQ, 1 - g); SP.fade(qT, 1 - g);
    const rv = B(4, 2), gp = dev - TR;
    SP.fade(real, rv); SP.fade(gh, B(4, 3));
    const y0 = BB + TR * SC, y1 = BB + dev * SC, xr = bx[1] + BW + 0.2, top = Math.max(y0, y1);
    realB.setAttribute('d', 'M ' + xr + ' ' + -y0 + ' h 0.12 V ' + -y1 + ' h -0.12');
    realT.setAttribute('y', -(top + 0.02)); realT.textContent = 'gap ' + (gp >= 0 ? '+' : '−') + Math.abs(gp).toFixed(3);
    realT2.setAttribute('y', -(top - 0.38)); realT2.textContent = Math.abs(gp) < 0.05 ? 'small = underfit' : gp > 0 ? 'dev worse' : 'dev better';
    if (!guess) guessT.textContent = '';
    else { const right = {lower: gp < -0.05, equal: Math.abs(gp) <= 0.05, higher: gp > 0.05}[guess];
      guessT.textContent = 'you said ' + guess + (rv >= 1 ? (right ? ': right' : ': wrong') : ''); guessT.setAttribute('fill', rv >= 1 ? (right ? Y : P2_C.R) : W); }
  }
  const m = (k, i) => t => frame(k, i, t);
  const PLAN = {
    1: [[1000, m(1, 0)]],
    2: [[1000, m(2, 0)]],
    3: [[1000, m(3, 0)]],
    4: [[800, m(4, 0), 300], [1000, m(4, 1), 700], [1000, m(4, 2), 700], [800, m(4, 3)]],
  };
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  function go(k) {
    if (!k) { rest(); return; }
    SP.moves(P, [...PLAN[k], [1, () => frame(k, REST, 1)]], 450);
  }
  const gb = ['lower', 'equal', 'higher'].map(g => P2_button(P, 'dev ' + g, () => {
    guess = g; gb.forEach(b => b.setAttribute('aria-pressed', String(b.textContent === 'dev ' + g)));
    rest();
    P.say(P2_locked(P, 4) ? 'Guess saved. Type the dev_loss line to check it.' : 'Dev <em>' + dev.toFixed(4) + '</em>, train <em>' + TR.toFixed(4) + '</em>.');
  }));
  function ownV() {   // a Mac run sends dev_loss (a float) and the shapes of emb, h and logits
    const v = P2_num(ownName(n, 'e3', 'dev_loss'));
    dev = v !== null ? v : DEV;
    shapes = {};
    ['emb', 'h', 'logits'].forEach(k => { const s = P2_shape(ownName(n, 'e3', k)); if (s) shapes[k] = '(' + s.join(', ') + ')'; });
    strip.say((v !== null ? 'your dev_loss and shapes, train: reference' : 'reference') + ', 200 steps (video: about 2.3)', v !== null && Math.abs(v - DEV) > 1e-3);
  }
  ownV(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { ownV(); rest(); });
  return P.box;
};
UNLOCK['3:e3'] = {beats: [[/\bC\s*\[\s*Xdev\b/, /embedding\(\s*Xdev\b/], [/\btanh\(/], [/@\s*W2\b/, /matmul\(\s*h\s*,\s*W2\b/], [/\bdev_loss\s*=/]],
  show: ['emb = C[Xdev]', 'h = torch.tanh(emb.view(-1, 6) @ W1 + b1)', 'logits = h @ W2 + b2', 'dev_loss = F.cross_entropy(logits, Ydev).item()'], checks: [4, 4]};

// Video 3 f1. Karpathy idea: 2 numbers per character may be the bottleneck, so give each character 10. Three characters
// then give 30 inputs; the hidden layer has 200 neurons. The same three lines, with new sizes: 11,897 parameters.
// Quotes: "10-dimensional embeddings for each word" (1:07:21); "you don't want to be hardcoding magic numbers" (1:07:56).
// Picture: Karpathy's 2-D scatter of C after training (step 0, from step06's net), then C at d = 10.
// Moves: M26 (d and 3d in yellow in the code, the shapes and the count), M35 (the 3 rows of '.em' lit), M37 ('.em' as in group p1).
STEPVIS['3:f1'] = n => {
  const D = P2_D.f1 || {}, C10 = D.C || [], C2 = D.C2 || [], HV = P2_unq(D.h), LG = D.logits || [], EX = [0, 5, 13];
  const P = stepPanel(['emb = C[Xtr[ix]]', 'h = torch.tanh(emb.view(-1, 30) …)', 'logits = h @ W2 + b2'], 'Change d to see what grows.', k => go(k));
  P.zero = true;
  const strip = P2_strip(P, 'X[ix]', 'Y[ix]', 'C');
  const W = SP.WHITE, Y = P2_C.Y, G = P2_C.G, F = SP.SERIF, REST = 9;
  let d = 10, shapes = {}, ownL = null, M = null, embBr = null, vCells = [], vBoxes = [], vBr = null;
  const heads = [
    [['C = torch.randn((27, ', P2_C.B], ['10', Y], ['))', P2_C.B], ['   # was (27, 2)', P2_C.D]],
    [['emb = C[Xtr[ix]]', P2_C.B], ['   # (32, 3, ', P2_C.D], ['10', Y], [')', P2_C.D]],
    [['h = torch.tanh(emb.view(-1, ', P2_C.B], ['30', Y], [') @ W1 + b1)', P2_C.B], ['   # (32, 200)', P2_C.D]],
    [['logits = h @ W2 + b2', P2_C.B], ['   # (32, 27)', P2_C.D]],
  ].map(s => P2_head(P, s));
  // step 0: Karpathy's picture, the 2-D C after training, alone on the canvas
  const sc = P.group(), SX = [-5.6, 5.6], SY = [-3.2, 2.7];
  P2_rect(P, SX[0], SY[1], SX[1] - SX[0], SY[1] - SY[0], {fill: 'none', stroke: P2_C.K, 'stroke-width': 0.02}, sc);
  P.text('C at d = 2, after training', SX[0] + 0.2, SY[1] - 0.3, 32, G, F, 'start', sc);
  if (C2.length === 54) {
    const xs = P2_ITOS.map((_, i) => C2[2 * i]), ys = P2_ITOS.map((_, i) => C2[2 * i + 1]);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    P2_ITOS.forEach((c, i) => {
      const x = SX[0] + 0.5 + (xs[i] - x0) / (x1 - x0 || 1) * (SX[1] - SX[0] - 1), y = SY[0] + 0.4 + (ys[i] - y0) / (y1 - y0 || 1) * (SY[1] - SY[0] - 1.2);
      const vow = 'aeiou'.includes(c), col = vow ? Y : c === '.' || c === 'q' ? P2_C.R : P2_C.B;
      P.el('circle', {cx: x, cy: -y, r: 0.24, fill: col, 'fill-opacity': 0.25, stroke: col, 'stroke-width': 0.02}, sc);
      P.text(c, x, y, 32, W, F, 'middle', sc);
    });
    P.text('vowels', SX[1] - 0.2, SY[0] + 0.3, 30, Y, F, 'end', sc);
  }
  // C: the whole 27 x d pattern grid (the owner's Huge 1 for this C), brace under it
  const TX = -6.2, TT = 2.55, RH = 0.19, CW = 0.24;
  const tab = P.group(), rowsG = [], cells = [];
  for (let i = 0; i < 27; i++) {
    const g = P.el('g', {}, tab); rowsG.push(g);
    P.text(P2_ITOS[i], TX - 0.17, TT - i * RH - RH / 2, 19, i ? G : Y, F, 'middle', g);
    const r = []; for (let c = 0; c < 10; c++) r.push(SP.rect(P, TX + c * CW, TT - i * RH, CW - 0.02, RH - 0.02, {fill: SP.vc(C10[i * 10 + c] || 0, 2)}, g)); cells.push(r);
  }
  const boxG = P.group(), cBrG = P.group();
  let cBr = null;
  const gridY = i => TT - i * RH - RH / 2;
  // emb: the rows of '.', 'e' and 'm' in brackets, pulled out of the grid; the source stays
  const EX0 = -2.6, EY = 2.32, EP = 0.35, EC = 0.66, embG = P.group(), emBr = P.group();
  // view: one row of 3d cells, h: all 200 cells (Huge 1, the pattern is the point), logits: 27 bars
  const VY = 1.08, VC = 0.2, viewG = P.group(), vBrG = P.group();
  const hG = P.group(), hC = [], HY = -0.1, HC = 0.032;
  for (let c = 0; c < 200; c++) hC.push(SP.rect(P, EX0 + c * HC, HY, HC - 0.006, 0.36, {fill: SP.vc(HV[c] || 0, 1)}, hG));
  const hBrG = P.group(), hBr = SP.brace(P, EX0, HY - 0.46, EX0 + 200 * HC, HY - 0.46, '', {parent: hBrG, fs: 30, gap: 0.26});
  const lG = P.group(), LB = -1.82, LP = 0.2, lR = [], lLet = P.el('g', {}, lG);
  for (let c = 0; c < 27; c++) { lR.push(P.el('rect', {}, lG)); P.text(P2_ITOS[c], EX0 + c * LP + 0.075, LB - 0.78, 19, G, F, 'middle', lLet); }
  const lT = P.text('', EX0 + 27 * LP + 0.3, LB, 30, W, F, 'start');
  const parT = P2_line(P, [], EX0, -3.1, 26), parT2 = P2_line(P, [], EX0, -3.5, 26);
  [parT, parT2].forEach(x => x.setAttribute('font-family', F));
  [sc, tab, boxG, embG, viewG, hG, lG].forEach(g => { g.style.pointerEvents = 'none'; });
  const brk = g => [...g.children].slice(0, 2);
  // everything that follows d: the grid's columns, its brace, the row boxes, emb, the view row and their braces
  function values() {
    cells.forEach(r => r.forEach((x, c) => SP.fade(x, c < d ? 1 : 0)));
    cBrG.textContent = ''; cBr = SP.brace(P, TX, TT - 27 * RH - 0.1, TX + d * CW, TT - 27 * RH - 0.1, '27 × ' + d, {parent: cBrG, fs: 32, gap: 0.2});
    if (d === 2) { cBr.words.setAttribute('x', TX); cBr.words.setAttribute('text-anchor', 'start'); }
    boxG.textContent = ''; EX.forEach(i => SP.box(P, [TX - 0.02, TT - i * RH + 0.01, d * CW + 0.02, RH], boxG));
    embG.textContent = ''; emBr.textContent = '';
    M = SP.matrix(P, EX.map(i => P2_ITOS[i]), Array.from({length: d}, () => ''), {parent: embG, pitch: EP, colw: EC, fs: 24});
    SP.to(M.g, EX0, EY); M.set((r, c) => C10[EX[r] * 10 + c] || 0);
    embBr = SP.brace(P, EX0 + M.W + 0.1, EY + EP / 2 + 0.02, EX0 + M.W + 0.1, EY - 2 * EP - EP / 2 - 0.02, '', {parent: emBr, fs: 30}); embBr.path.setAttribute('transform', embBr.path.getAttribute('transform') + ' scale(1 -1)');
    embBr.words.setAttribute('x', EX0 + M.W + 0.42); embBr.words.setAttribute('y', -(EY - EP)); embBr.words.setAttribute('text-anchor', 'start');
    viewG.textContent = ''; vBrG.textContent = '';
    vCells = []; EX.forEach((i, j) => { for (let c = 0; c < d; c++) vCells.push({j, c, r: P.el('rect', {width: VC - 0.02, height: 0.22, fill: SP.vc(C10[i * 10 + c] || 0, 2)}, viewG)}); });
    vBoxes = [0, 1, 2].map(j => SP.box(P, [EX0 + j * d * VC - 0.012, VY + 0.012, d * VC, 0.244], viewG));
    vBr = SP.brace(P, EX0, VY - 0.3, EX0 + 3 * d * VC, VY - 0.3, '', {parent: vBrG, fs: 30, gap: 0.22});
    if (d === 2) { vBr.words.setAttribute('x', EX0); vBr.words.setAttribute('text-anchor', 'start'); }
  }
  // the whole picture at beat k, move mv, time t of that move. mv = REST is the end of the beat.
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    SP.fade(sc, 1 - B(1, 0));
    // the grid, row by row, then its brace; then the 3 rows of '.em' are boxed and the rest dims
    const old = B(2, 2), keep = SP.mix(1, 0.3, old), picks = B(1, 3);
    rowsG.forEach((g, i) => SP.fade(g, B(1, 1, [i * 0.025, i * 0.025 + 0.35]) * (EX.includes(i) ? keep : SP.mix(1, 0.3, picks))));
    SP.fade(boxG, picks * keep);
    SP.fade(cBr.path, B(1, 2) * keep); SP.fade(cBr.words, B(1, 2) * keep);
    // emb: each row leaves a copy behind and slides out; then the bracket closes round them
    const fly = B(1, 4);
    SP.fade(M.g, keep);
    M.rowG.forEach((g, r) => { SP.to(g, SP.mix(TX - EX0, 0, fly), SP.mix(gridY(EX[r]) - (EY + M.rowY(r)), 0, fly)); SP.fade(g, B(1, 4, [0, 0.1])); });
    brk(M.g).forEach(b => SP.fade(b, B(1, 4, [0.7, 1])));
    embBr.words.textContent = shapes.emb || '(32, 3, ' + d + ')'; embBr.words.setAttribute('fill', shapes.emb && shapes.emb !== '(32, 3, 10)' ? P2_C.R : W);
    SP.fade(emBr, B(1, 5) * keep);
    // view: the three rows slide onto one line, then the brace; then the old tensors dim and h builds on linear time
    const v = B(2, 0), viewKeep = SP.mix(1, 0.3, B(3, 0));
    vCells.forEach(x => {
      const x0 = EX0 + M.colX(x.c) - VC / 2, y0 = EY + M.rowY(x.j) + 0.11, x1 = EX0 + (x.j * d + x.c) * VC;
      x.r.setAttribute('x', SP.mix(x0, x1, v)); x.r.setAttribute('y', -SP.mix(y0, VY, v));
      SP.fade(x.r, k >= 2 ? B(2, 0, [0, 0.1]) : 0);
    });
    SP.fade(viewG, viewKeep); vBoxes.forEach(b => SP.fade(b, B(2, 1)));
    vBr.words.textContent = 'view → (32, ' + 3 * d + ')';
    SP.fade(vBr.path, B(2, 1) * viewKeep); SP.fade(vBr.words, B(2, 1) * viewKeep);
    const real = d === 10, hb = k > 2 ? 200 : k === 2 && mv > 3 ? 200 : k === 2 && mv === 3 ? t * 200 : 0, hk = SP.mix(1, 0.3, B(3, 0));
    hC.forEach((r, c) => SP.fade(r, c < hb ? 1 : 0));
    SP.fade(hG, (real ? 1 : 0.3) * hk);
    hBr.words.textContent = 'tanh → ' + (shapes.h || '(32, 200)'); hBr.words.setAttribute('fill', shapes.h && shapes.h !== '(32, 200)' ? P2_C.R : W);
    SP.fade(hBr.path, B(2, 4) * hk); SP.fade(hBr.words, B(2, 4) * hk);
    // logits: the bars grow, then their name and shape
    const lo = B(3, 1), m = Math.max(1, ...LG.map(Math.abs));
    lR.forEach((r, c) => { const v2 = (LG[c] || 0) / m * 0.55 * lo; SP.put(r, [EX0 + c * LP, LB + Math.min(v2, 0), LP - 0.05, Math.abs(v2)]); r.setAttribute('fill', v2 >= 0 ? P2_C.B : P2_C.R); });
    SP.fade(lG, (lo > 0 ? 1 : 0) * (real ? 1 : 0.3));
    lT.textContent = 'logits ' + (shapes.logits || '(32, 27)'); SP.fade(lT, B(3, 2)); lT.setAttribute('fill', shapes.logits && shapes.logits !== '(32, 27)' ? P2_C.R : W);
    // the parameter count, d in yellow
    const tot = 27 * d + 3 * d * 200 + 200 + 200 * 27 + 27;
    P2_set(parT, [['C 27·', G], [String(d), Y], ['  W1 ', G], [String(3 * d), Y], ['·200  b1 200  W2 200·27  b2 27', G]]);
    P2_set(parT2, [['= ' + P2_fmt(tot) + ' parameters', W], [real ? '' : '   (h, logits: d = 10 values)', P2_C.D]]);
    [parT, parT2].forEach(x => SP.fade(x, B(1, 5)));
  }
  const m = (k, i) => t => frame(k, i, t);
  const PLAN = {
    1: [[600, m(1, 0), 300], [900, m(1, 1), 300], [500, m(1, 2), 450], [700, m(1, 3), 300], [1000, m(1, 4), 300], [500, m(1, 5)]],
    2: [[1000, m(2, 0), 300], [500, m(2, 1), 450], [500, m(2, 2), 200], [1000, m(2, 3), 200], [400, m(2, 4)]],
    3: [[500, m(3, 0), 200], [900, m(3, 1), 200], [400, m(3, 2)]],
  };
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  function go(k) {
    if (!k) { rest(); return; }
    SP.moves(P, [...PLAN[k], [1, () => frame(k, REST, 1)]], 450);
  }
  const dB = P2_button(P, 'd = 10', () => {
    d = {10: 2, 2: 5, 5: 10}[d]; dB.textContent = 'd = ' + d; dB.setAttribute('aria-pressed', String(d !== 10));
    values(); rest();
    P.say('d = <em>' + d + '</em>: view(-1, <em>' + 3 * d + '</em>), ' + P2_fmt(27 * d + 3 * d * 200 + 200 + 5427) + ' parameters.');
  });
  function ownV() {   // a Mac run sends loss and ix; emb, h and logits come back as their shapes only
    shapes = {}; ['emb', 'h', 'logits'].forEach(k => { const s = P2_shape(ownName(n, 'f1', k)); if (s) shapes[k] = '(' + s.join(', ') + ')'; });
    ownL = P2_num(ownName(n, 'f1', 'loss'));
    strip.say(ownL !== null ? 'your loss ' + ownL.toFixed(4) + ' and shapes, cells: reference, .em' : 'reference: seed 2147483647, example .em', ownL !== null && Math.abs(ownL - (D.loss || 0)) > 1e-3);
  }
  values(); ownV(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { ownV(); rest(); });
  return P.box;
};
const P2_H = /\bh\s*=\s*(torch\.tanh\(|F\.tanh\(|.*\.tanh\(\))/;
UNLOCK['3:f1'] = {beats: [[P2_EMB], [P2_H], [/\blogits\s*=/]],
  show: ['emb = C[Xtr[ix]]', 'h = torch.tanh(emb.view(-1, 30) @ W1 + b1)', 'logits = h @ W2 + b2'], checks: [2, 3, 2]};

// Video 3 f2. Karpathy idea: to sample, run the net on one example, the current context. The softmax gives the
// probabilities; draw the next character, slide the context, repeat until the dot.
// Quotes: "we sample from them using torch.multinomial" (1:14:18); "the words here are much more word-like or name-like" (1:14:36).
// Moves: M09 (27 bars, then a roulette hop that lands by weight), M37 (the 3-box window of a1), M24 (the map lights stage by stage).
STEPVIS['3:f2'] = n => {
  const D = P2_D.f2 || {}, DR = D.draws || [], CC = D.C || [], SAM = D.samples || [];
  const P = stepPanel(['emb = C[torch.tensor([context])]', 'h = torch.tanh(emb.view(1, -1) …)', 'logits = h @ W2 + b2', 'probs = F.softmax(logits, dim=1)', 'draw, slide'], 'Press next letter to run the loop once.', k => go(k));
  P.zero = true;
  const strip = P2_strip(P, 'context', 'probs', 'probs');
  const W = SP.WHITE, Y = P2_C.Y, G = P2_C.G, F = SP.SERIF, REST = 9;
  const heads = [
    [['context = [0] * block_size', P2_C.B], ['   # ...', P2_C.D]],
    [['emb = C[torch.tensor([', P2_C.B], ['context', Y], ['])]', P2_C.B], ['   # (1, 3, 10)', P2_C.D]],
    [['h = torch.tanh(emb.view(1, -1) @ W1 + b1)', P2_C.B], ['   # (1, 200)', P2_C.D]],
    [['logits = h @ W2 + b2', P2_C.B], ['   # (1, 27)', P2_C.D]],
    [['probs = F.softmax(logits, dim=1)', Y]],
    [['ix = torch.multinomial(', P2_C.B], ['probs', Y], [', …)', P2_C.B], ['; context slides', P2_C.D]],
  ].map(s => P2_head(P, s));
  // the window of 3 chips, and the name so far. Chip 3 is the drawn letter, on its way in.
  const win = [0, 1, 2, 3].map(() => P.group()), WX = j => -6.1 + j * 0.72, WY = 2.4;
  win.forEach(g => { g.style.pointerEvents = 'none'; });
  const winBox = P2_rect(P, WX(0) - 0.42, WY + 0.45, 0.72 * 3 + 0.12, 0.9, {rx: 0.08, fill: 'none', stroke: P2_C.B, 'stroke-width': 0.04});
  const nameT = P.text('', -3.75, WY, 40, W, F, 'start');
  // emb: the 3 context rows, 4 numbers, dots, the last; h: all 200 cells in 2 rows of 100 (Huge 1); earlier samples under them
  const EX0 = -6.0, EY = 1.32, COLS = [0, 1, 2, 3, null, 9];
  const embG = P.group(), M = SP.matrix(P, ['?', '?', '?'], COLS.map(c => c === null ? null : ''), {parent: embG, pitch: 0.33, colw: 0.63, fs: 24});
  SP.to(M.g, EX0, EY);
  const eHead = M.rowG.map(g => g.querySelector('text'));
  const eBr = SP.brace(P, EX0, EY + M.bot - 0.1, EX0 + M.W, EY + M.bot - 0.1, 'emb (1, 3, 10)', {parent: embG, fs: 28, gap: 0.2});
  const HX = -6.3, HY = -0.85, hG = P.group(), hc = [];
  for (let c = 0; c < 200; c++) { const q = SP.rect(P, HX + (c % 100) * 0.05, HY - Math.floor(c / 100) * 0.3, 0.042, 0.26, {}, hG); q.dataset.h = 'h' + c; q.style.pointerEvents = 'auto'; hc.push(q); }
  const hBr = SP.brace(P, HX, HY - 0.94, HX + 5, HY - 0.94, 'h (1, 200)', {parent: hG, fs: 28, gap: 0.2});
  // the short readable numbers under the whole h picture (the owner's mark): the first 4, dots, the last
  const hNum = [0, 1, 2, 3, 199].map((q, i) => ({q, t: P.text('', HX + 0.42 + (i < 4 ? i : 5) * 0.83, HY - 0.74, 24, W, F, 'middle', hG)})), hDots = SP.hdots(P, HX + 0.42 + 4 * 0.83, HY - 0.74, hG);
  // beat 2 only: emb grows to all 10 columns, its 30 numbers fly into one row, and that row goes through W1, b1 and tanh
  const W1V = D.W1 || [], B1V = D.b1 || [], CX = D.Cx || CC, CW = 0.63, slot = c => EX0 + (c + 0.5) * CW, ERY = r => EY - r * 0.33;
  const fullE = P.group(); fullE.style.pointerEvents = 'none';
  const fHead = [0, 1, 2].map(r => P.text('', EX0 - 0.35, ERY(r), 24, '#BBBBBB', F, 'middle', fullE));
  const fNum = [0, 1, 2].map(r => Array.from({length: 10}, (_, c) => P.text('', slot(c), ERY(r), 24, W, F, 'middle', fullE)));
  const fDots = [0, 1, 2].map(r => SP.hdots(P, slot(4), ERY(r), fullE));
  const fTop = EY + 0.185, fBot = EY - 0.66 - 0.185, brk = d => P.el('path', {d, fill: 'none', stroke: W, 'stroke-width': 0.03}, fullE);
  const fL = brk('M' + (EX0 + 0.1) + ' ' + -fTop + 'H' + EX0 + 'V' + -fBot + 'H' + (EX0 + 0.1)), fR = brk('M' + (EX0 + 6 * CW - 0.1) + ' ' + -fTop + 'H' + (EX0 + 6 * CW) + 'V' + -fBot + 'H' + (EX0 + 6 * CW - 0.1));
  const fBr = SP.brace(P, EX0, fBot - 0.1, EX0 + 10 * CW, fBot - 0.1, 'emb (1, 3, 10)', {parent: fullE, fs: 28, gap: 0.2}), fBs = SP.brace(P, EX0, fBot - 0.1, EX0 + 6 * CW, fBot - 0.1, 'emb (1, 3, 10)', {parent: fullE, fs: 28, gap: 0.2});
  const flatG = P.group(), flat = Array.from({length: 30}, () => P.text('', 0, 0, 24, W, F, 'middle', flatG));
  flatG.style.pointerEvents = 'none';
  // the matrices on the arrow, as real pictures: W1 is 30 x 200 and b1 is 200
  const tile = (vals, cols, rows) => { const c = document.createElement('canvas'); c.width = cols; c.height = rows; const x = c.getContext('2d'), im = x.createImageData(cols, rows); vals.forEach((v, i) => { const m = SP.vc(v, 2).match(/\d+/g); im.data.set([+m[0], +m[1], +m[2], 255], i * 4); }); x.putImageData(im, 0, 0); return c.toDataURL(); };
  const AY = -0.5, arG = P.group(), pW = P.group(), pB = P.group(), pT2 = P.text('tanh', -1.42, AY, 28, Y, F, 'start', arG);
  arG.append(pW, pB); [arG].forEach(g => { g.style.pointerEvents = 'none'; });
  P.el('line', {x1: -6.45, y1: -(AY + 0.2), x2: -6.45, y2: -(AY - 0.2), stroke: W, 'stroke-width': 0.03}, arG); P.el('path', {d: 'M-6.53 ' + -(AY - 0.12) + 'L-6.45 ' + -(AY - 0.22) + 'L-6.37 ' + -(AY - 0.12), fill: 'none', stroke: W, 'stroke-width': 0.03}, arG);
  P.text('@ W1', -6.25, AY, 28, W, F, 'start', pW); P.text('30 × 200', -4.22, AY, 20, G, F, 'start', pW); P.text('+ b1', -3.12, AY, 28, W, F, 'start', pB);
  P.text('emb.view(1, -1) @ W1 + b1,  tanh', -6.2, AY, 26, W, F, 'start', arG);
  if (W1V.length) P.el('image', {href: tile(W1V, 200, 30), x: -5.25, y: -(AY + 0.2), width: 0.95, height: 0.4, preserveAspectRatio: 'none', style: 'image-rendering:pixelated;pointer-events:auto'}, pW).dataset.h = 'wt';
  if (B1V.length) P.el('image', {href: tile(B1V, 200, 1), x: -2.45, y: -(AY + 0.05), width: 0.95, height: 0.1, preserveAspectRatio: 'none', style: 'image-rendering:pixelated'}, pB);
  // the row-and-column walk: 3 matrices over the whole panel
  const rng = (a, b) => Array.from({length: b - a}, (_, i) => a + i), PCS = [[0], [1], [2], [3], rng(4, 29), [29]], HQ = [0, 1, 2, 3, null, 199], RI = [0, 1, 2, 3, null, 29];
  const sumP = (x, q, p) => { let a = 0; for (let n = 0; n <= p; n++) PCS[n].forEach(i => { a += x[i] * (W1V[i * 200 + q] || 0); }); return a; };
  const walk = t => { const u = t * 6; if (u < 1.6) return {q: 0, cp: Math.min(5, Math.floor(u / 1.6 * 6)), fast: false}; if (u < 4.6) { const w = u - 1.6, q = 1 + Math.min(2, Math.floor(w)); return {q, cp: Math.min(5, Math.floor((w - (q - 1)) * 6)), fast: false}; } return {q: Math.min(199, 4 + Math.floor((u - 4.6) / 1.4 * 196)), cp: 5, fast: true}; };
  const vG = P.group(); vG.style.pointerEvents = 'none';
  const bBox = SP.rect(P, 0, 0, 0, 0, {fill: 'none', stroke: Y, 'stroke-width': 0.035}, vG), cBox = SP.rect(P, 0, 0, 0, 0, {fill: 'none', stroke: Y, 'stroke-width': 0.035}, vG), vTerm = P.text('', 0, 0, 28, Y, F, 'start', vG);
  const brk2 = (x0, x1, y0, y1, g) => { [[x0 + 0.09, x0], [x1 - 0.09, x1]].forEach(([a, b]) => P.el('path', {d: 'M' + a + ' ' + -y0 + 'H' + b + 'V' + -y1 + 'H' + a, fill: 'none', stroke: W, 'stroke-width': 0.028}, g)); };
  const S = {WX: -2.8, WC: 0.72, rows: [0.9, 0.4, -0.1, -0.6, -1.1, -1.6], top: 1.16, bot: -1.86, pitch: 0.5, HX: 2, HC: 0.78, fs: 22, at: -3.08, eq: 1.76, tr: 2.95, b1: [-0.1, -0.5], name: 1.78};
  const vL = {x: -6.95, y: 0.9, c: 0.6};
  const vRowDots = SP.hdots(P, vL.x + 4.5 * vL.c, vL.y, vG), vHT = [];
  let vBRow = null;
  {
    const RW = vL.c * 6;
    brk2(vL.x, vL.x + RW, vL.y + 0.26, vL.y - 0.26, vG);
    P.text('emb.view(1, -1)', vL.x + RW / 2, vL.y + 0.5, 28, W, F, 'middle', vG);
    SP.brace(P, vL.x, vL.y - 0.34, vL.x + RW, vL.y - 0.34, '(1, 30)', {parent: vG, fs: 28, gap: 0.2, depth: 0.14});
    P.text('@', S.at, vL.y, 30, W, F, 'middle', vG); P.text('=', S.eq, vL.y, 34, W, F, 'middle', vG);
    const WXs = S.WX, WC = S.WC, nC = HQ.length, HXs = S.HX, HCW = S.HC;
    brk2(WXs, WXs + nC * WC, S.top, S.bot, vG); P.text('W1', WXs + nC * WC / 2, S.name, 28, W, F, 'middle', vG); SP.brace(P, WXs, S.bot - 0.08, WXs + nC * WC, S.bot - 0.08, '30 × 200', {parent: vG, fs: 28, gap: 0.2, depth: 0.14});
    RI.forEach((i, ri) => HQ.forEach((q, ci) => { const x = WXs + (ci + 0.5) * WC, y = S.rows[ri]; if (i === null) { if (q !== null) SP.vdots(P, x, y, vG); return; } if (q === null) { SP.hdots(P, x, y, vG); return; } const v = W1V[i * 200 + q] || 0; P.text(SP.sgn(v, 1), x, y, S.fs, SP.vc(v, 2), F, 'middle', vG); }));
    HQ.forEach((q, ci) => { if (q === null) return; P.text(String(q), WXs + (ci + 0.5) * WC, 1.38, 22, G, F, 'middle', vG); P.text(String(q), HXs + (ci + 0.5) * HCW, 1.38, 22, G, F, 'middle', vG); });
    brk2(HXs, HXs + nC * HCW, vL.y + 0.26, vL.y - 0.26, vG); P.text('h', HXs + nC * HCW / 2, S.name, 28, W, F, 'middle', vG); SP.brace(P, HXs, vL.y - 0.34, HXs + nC * HCW, vL.y - 0.34, '(1, 200)', {parent: vG, fs: 28, gap: 0.2, depth: 0.14});
    HQ.forEach((q, ci) => { const x = HXs + (ci + 0.5) * HCW; if (q === null) vHT.push(SP.hdots(P, x, vL.y, vG)); else vHT.push(P.text('', x, vL.y, S.fs, W, F, 'middle', vG)); });
    vBRow = P.group(); vG.append(vBRow); P.text('+ b1', HXs, S.b1[0], 26, Y, F, 'start', vBRow); HQ.forEach((q, ci) => { const x = HXs + (ci + 0.5) * HCW; if (q === null) SP.hdots(P, x, S.b1[1], vBRow); else P.text(SP.sgn(B1V[q] || 0, 1), x, S.b1[1], 22, SP.vc(B1V[q] || 0, 2), F, 'middle', vBRow); });
  }
  vG.append(bBox, cBox, vTerm);   // the boxes draw over the W1 picture
  // x @ W1 for the context on screen, from the real weights
  const rawOf = (() => { let key = '', r = []; return ctx => { const K = ctx.join(); if (K === key) return r; key = K; const x = ctx.flatMap(ix => CX.slice(ix * 10, ix * 10 + 10)); r = Array.from({length: 200}, (_, q) => { let a = 0; for (let i = 0; i < 30; i++) a += x[i] * (W1V[i * 200 + q] || 0); return a; }); return r; }; })();
  // the real logits of a context: the stored probs are rounded, so their log is flat for every small p
  const trueLg = (() => { let key = '', r = []; return ctx => { const K = ctx.join(); if (K === key) return r; key = K; const R0 = rawOf(ctx), h = R0.map((u, q) => Math.tanh(u + (B1V[q] || 0))); r = Array.from({length: 27}, (_, c) => { let z = B2V[c] || 0; for (let q = 0; q < 200; q++) z += h[q] * (W2V[q * 27 + c] || 0); return z; }); return r; }; })();
  const doneT = [0, 1, 2, 3].map(j => P.text('', -6.4, -2.62 - j * 0.38, 28, G, F, 'start'));
  // logits (signed, around 1.35) and probs (from -2.85), in letter order for the roulette
  const arw = (e, x0, y0, x1, y1) => { const a = Math.atan2(y1 - y0, x1 - x0), h = 0.13; e.setAttribute('d', 'M' + x0 + ' ' + -y0 + 'L' + x1 + ' ' + -y1 + 'M' + (x1 - h * Math.cos(a - 0.45)) + ' ' + -(y1 - h * Math.sin(a - 0.45)) + 'L' + x1 + ' ' + -y1 + 'L' + (x1 - h * Math.cos(a + 0.45)) + ' ' + -(y1 - h * Math.sin(a + 0.45))); };
  // squish: his MotivateSquishing (nn/part1.py), a ghost line stays and the live line goes through tanh into the range. Slope ends on it
  const TOPY = 2.1, TX = ci => -2.35 + (ci + 0.5) * 0.78, mkTop = g => { const t = P.group(); g.append(t); brk2(TX(0) - 0.39, TX(5) + 0.39, TOPY + 0.26, TOPY - 0.26, t); P.text('h', TX(0) - 0.65, TOPY, 30, W, F, 'middle', t);
    return {t, c: HQ.map((q, ci) => q === null ? (SP.hdots(P, TX(ci), TOPY, t), null) : P.text('', 0, 0, 24, W, F, 'middle', g))}; };
  const flyTop = (T, U, p, done) => HQ.forEach((q, ci) => { const e = T.c[ci]; if (!e) return; const u = U(q), d = done(q), v = SP.mix(u, Math.tanh(u), d); e.textContent = SP.sgn(v, d > 0.5 ? 2 : 1); e.setAttribute('fill', SP.vc(v, d > 0.5 ? 1 : 4)); e.setAttribute('x', SP.mix(S.HX + (ci + 0.5) * S.HC, TX(ci), p)); e.setAttribute('y', -SP.mix(vL.y, TOPY, p)); });
  const RS = (() => { const g = P.group(), SC = 0.3, Y1 = 0.35, Y2 = -1.45, ZM = 5.5; g.style.pointerEvents = 'none'; const T = mkTop(g);
    const ghost = P.group(), live = P.group(), low = P.group(), lw = P.group(), lz = P.group(); g.append(ghost, low, live); low.append(lw, lz);
    [ghost, live].forEach((G_, i) => { P.el('line', {x1: -6.3, y1: -Y1, x2: 6.3, y2: -Y1, stroke: i ? P2_C.B : '#1C758A', 'stroke-width': 0.035}, G_); });
    const nums = P.group(); g.append(nums); [-20, -10, 0, 10, 20].forEach(v => P.text(v < 0 ? '−' + -v : String(v), v * SC, Y1 - 0.3, 22, W, F, 'middle', nums));
    const gt = [], lt = []; for (let v = -20; v <= 20; v++) { gt.push(P.el('line', {x1: v * SC, x2: v * SC, y1: -(Y1 + 0.07), y2: -(Y1 - 0.07), stroke: '#1C758A', 'stroke-width': 0.025}, ghost)); lt.push({v, e: P.el('line', {stroke: P2_C.B, 'stroke-width': 0.025}, live)}); }
    const lline = live.firstChild; P.el('line', {x1: -6.3, y1: -Y2, x2: 6.3, y2: -Y2, stroke: '#BBBBBB', 'stroke-width': 0.035}, low);
    [-20, -10, 0, 10, 20].forEach(v => P.text(v < 0 ? '−' + -v : String(v), v * SC, Y2 - 0.3, 22, W, F, 'middle', lw)); [-1, 0, 1].forEach(v => P.text(v < 0 ? '−1' : String(v), v * ZM, Y2 - 0.3, 24, W, F, 'middle', lz));
    const seg = P.el('line', {stroke: Y, 'stroke-width': 0.06}, g), br1 = P.group(), br2 = P.group(); g.append(br1, br2);
    SP.brace(P, -SC, Y2 - 0.55, SC, Y2 - 0.55, 'h lands in here', {parent: br1, fs: 26, gap: 0.2, depth: 0.12}); 
    const dots = Array.from({length: 200}, () => P.el('circle', {r: 0.04}, live)), down = P.el('path', {fill: 'none', stroke: Y, 'stroke-width': 0.035}, g), cap = P.text('', 0, Y2 - 1.05, 26, Y, F, 'middle', g), pc = [-1, 1].map(s_ => P.text('', s_ * ZM, Y2 + 1.95, 26, W, F, 'middle', g));
    return {g, T, ghost, live, lline, nums, lt, low, lw, lz, seg, br1, dots, down, cap, pc, SC, Y1, Y2, ZM}; })();
  const big = (v, d) => SP.sgn(v, d);
  const R10 = (() => { const g = P.group(), SC = 0.24, RY = 1.25, YC = -1.2, XL = -18 * SC - 0.15, XR = 23 * SC + 0.15; g.style.pointerEvents = 'none'; const T = mkTop(g);   // his graph: x = h before tanh, y = tanh(h)
    const ax = P.group(), gl = P.group(), band = P.group(), cv = P.group(), tg = P.group(), lab = P.group(); g.append(band, ax, gl, cv, tg);
    P.el('rect', {x: -2 * SC, y: -(YC + RY + 0.2), width: 4 * SC, height: 2 * RY + 0.4, fill: Y, 'fill-opacity': 0.12}, band);   // tanh still slopes only for |h| < 2
    P.el('line', {x1: XL, y1: -YC, x2: XR, y2: -YC, stroke: P2_C.B, 'stroke-width': 0.04}, ax); P.el('line', {x1: 0, y1: -(YC - RY - 0.3), x2: 0, y2: -(YC + RY + 0.3), stroke: P2_C.B, 'stroke-width': 0.04}, ax);
    [-15, -10, -5, 5, 10, 15, 20].forEach(v => { P.el('line', {x1: v * SC, x2: v * SC, y1: -(YC + 0.08), y2: -(YC - 0.08), stroke: P2_C.B, 'stroke-width': 0.03}, ax); P.text(v < 0 ? '−' + -v : String(v), v * SC, YC - 0.36, 24, W, F, 'middle', ax); });
    [-1, 1].forEach(s => { P.el('line', {x1: XL, x2: XR, y1: -(YC + s * RY), y2: -(YC + s * RY), stroke: Y, 'stroke-width': 0.025, 'stroke-dasharray': '0.1 0.08', 'stroke-opacity': 0.6}, gl); P.text(s < 0 ? '−1' : '1', -0.14, YC + s * RY + (s < 0 ? -0.12 : 0.1), 26, Y, F, 'end', gl); });   // the ±1 lines come with the curve
    const arm = (a, b) => { const p = []; for (let i = 0; i <= 120; i++) { const u = a + (b - a) * i / 120; p.push((u * SC).toFixed(3) + ',' + (-(YC + Math.tanh(u) * RY)).toFixed(3)); } return P.el('polyline', {points: p.join(' '), fill: 'none', stroke: Y, 'stroke-width': 0.05, pathLength: 1, 'stroke-dasharray': '1 1'}, cv); };
    const arms = [arm(0, -18), arm(0, 23)];
    const dots = Array.from({length: 200}, (_, q) => P.el('circle', {r: HQ.includes(q) ? 0.065 : 0.05, stroke: HQ.includes(q) ? W : 'none', 'stroke-width': 0.02}, g)); g.append(tg, lab);
    const tl = [0, 1].map(() => ({l: P.el('line', {stroke: W, 'stroke-width': 0.035}, tg), t: P.text('', 0, 0, 26, W, F, 'middle', tg)}));
    const cnt = [P.text('', -3.0, YC - RY + 0.4, 26, W, F, 'middle', lab), P.text('', 5.0, YC + RY - 0.4, 26, W, F, 'middle', lab), P.text('', 0, 0, 26, W, F, 'start', lab)];
    const c0 = P.text('All 200 values of h, before tanh', 0, -3.0, 30, W, F, 'middle', g), cap = P.text('', 0, -3.0, 30, Y, F, 'middle', g);
    const ms = 9600, w = (a, b) => [a / ms, b / ms];   // then the dots drop back to the line, and All 200 squeezes it
    const Wn = {ap: w(0, 700), ax: w(200, 800), dot: k => w(300 + k * 4, 1000 + k * 4), c0: w(900, 1400), cv: w(2200, 3400), rs: w(3600, 5600), tg: w(5900, 6600), lb: w(6900, 7400), ds: w(8600, 9600)};
    return {g, T, ax, gl, band, cv, arms, tg, tl, lab, cnt, dots, c0, cap, Wn, SC, RY, YC}; })();
  const CLR2 = RS || R10;
  const LX = -0.75, PX0 = -0.75, PW = 0.27, LB = 1.35, PB = -2.85, PH = 2.6, W2V = D.W2 || [], B2V = D.b2 || [];
  const lg0 = P.group(), prG = P.group(), lr = [], pr = [], prL = [];
  for (let c = 0; c < 27; c++) {
    lr.push(P.el('rect', {}, lg0)); pr.push(P.el('rect', {fill: Y, 'fill-opacity': 0.85}, prG)); pr[c].dataset.h = 'p' + c;
    prL.push(P.text(P2_ITOS[c], PX0 + c * PW + PW / 2 - 0.02, PB - 0.27, 22, c ? G : Y, F, 'middle', prG));
  }
  const lgT = P.group();
  P.text('logits', PX0 - 0.1, LB + 0.2, 28, W, F, 'end', lgT); P.text('(centred)', PX0 - 0.1, LB - 0.17, 26, G, F, 'end', lgT);
  const prT = P.text('probs', PX0 - 0.1, PB + 0.4, 30, Y, F, 'end');
  // the 3b1b options for beats 3 and 4 on Panel Styles. Sources: his unembedding scene (gpt 005029 to 005105), softmax (gpt 005639), full matrix (gpt 003134), network (nn3 000278).
  const TEAL = '#52B6A4', sG = P.group(); sG.style.pointerEvents = 'none';
  const SG = () => { const g = P.group(); sG.append(g); return g; };
  const lineTo = (g, stroke, w) => P.el('line', {stroke: stroke || W, 'stroke-width': w || 0.03}, g);
  const setL = (l, x1, y1, x2, y2) => { l.setAttribute('x1', x1); l.setAttribute('y1', -y1); l.setAttribute('x2', x2); l.setAttribute('y2', -y2); };
  const headOn = (g, stroke) => P.el('path', {fill: 'none', stroke: stroke || W, 'stroke-width': 0.03}, g);
  const setH = (h, x, y, ang) => { const a = 0.17, c = Math.cos(ang), s = Math.sin(ang), pt = (d, e) => (x - d * c + e * s) + ' ' + -(y - d * s - e * c); h.setAttribute('d', 'M' + pt(a, 0.1) + 'L' + x + ' ' + -y + 'L' + pt(a, -0.1)); };
  const hOf = ctx => rawOf(ctx).map((u, q) => Math.tanh(u + (B1V[q] || 0)));
  const z0Of = (ctx, c) => trueLg(ctx)[c] - (B2V[c] || 0);
  const ROWP = [[0], [1], [2], [3], rng(4, 199), [199]];
  const zPart = (ctx, c, p) => { const h = hOf(ctx); let a = 0; for (let n = 0; n <= p; n++) ROWP[n].forEach(q => { a += h[q] * (W2V[q * 27 + c] || 0); }); return a; };
  const wk3 = t => { const u = t * 6; if (u < 2) return {c: 0, cp: Math.min(5, Math.floor(u / 2 * 6)), fast: false}; if (u < 4.4) { const w = (u - 2) / 1.2, c = 1 + Math.min(1, Math.floor(w)); return {c, cp: Math.min(5, Math.floor((w - (c - 1)) * 6)), fast: false}; } return {c: Math.min(26, 3 + Math.floor((u - 4.4) / 1.6 * 24)), cp: 5, fast: true}; };
  const walkLine = (dr, wk) => { const c = wk.c, q0 = ROWP[wk.cp], h = hOf(dr[0]), L1 = "'" + P2_ITOS[c] + "':  "; return L1 + (q0.length > 1 ? q0.length + ' more products' : SP.sgn(h[q0[0]], 2) + ' × ' + SP.sgn(W2V[q0[0] * 27 + c] || 0, 2)) + ',  sum ' + SP.sgn(zPart(dr[0], c, wk.cp), 2); };
  const SHR = 0.5, mapX = x => x * SHR - 3.45, mapY = y => y * SHR - 2;   // beats 1 and 2 shrink to the lower left, as his layer does (gpt 005055)
  const RC = 1.12, RYS = [2.25, 1.8, 1.35, 0.9, 0.45, 0], RQ = [0, 1, 2, 3, null, 199], CQ = [0, 1, 2, 3, null, 26], HX3 = -6.95, HC3 = 0.6, WX3 = -2.8, WC3 = 0.72, LX3 = 2, LC3 = 0.78;
  const COLY = c => 2.85 - c * 0.225;
  let baseG = null, S3 = null;
  {
    baseG = P.group(); win[0].parentNode.insertBefore(baseG, win[0]); baseG.append(...win, winBox, nameT, embG, hG, arG, ...doneT);
    {
      const eqG = SG(), wG = SG(), hRG = SG(), lzG = SG(), bG = SG(), lbG = SG(), yG = SG();
      eqG.append(wG, hRG, lzG, bG, lbG, yG);
      brk2(WX3, WX3 + 6 * WC3, 2.5, -0.25, wG); P.text('W2  (200 × 27)', WX3 + 3 * WC3, 3.02, 26, W, F, 'middle', wG);
      CQ.forEach((c, ci) => { const x = WX3 + (ci + 0.5) * WC3; if (c === null) { SP.hdots(P, x, 2.66, wG, G); return; } P.text(P2_ITOS[c], x, 2.66, 26, c ? G : Y, F, 'middle', wG); });
      RQ.forEach((q, ri) => CQ.forEach((c, ci) => { const x = WX3 + (ci + 0.5) * WC3, y = RYS[ri]; if (q === null) { if (c !== null) SP.vdots(P, x, y, wG); return; } if (c === null) { SP.hdots(P, x, y, wG); return; } const v = W2V[q * 27 + c] || 0; P.text(SP.sgn(v, 1), x, y, 22, SP.vc(v, 2), F, 'middle', wG); }));
      const atT = P.text('@', -3.08, RC, 30, W, F, 'middle', eqG), eqT = P.text('=', 1.76, RC, 34, W, F, 'middle', eqG);
      brk2(HX3, HX3 + 6 * HC3, RC + 0.26, RC - 0.26, hRG); P.text('h  (1, 200)', HX3 + 3 * HC3, RC + 0.5, 26, W, F, 'middle', hRG);
      const hT = RQ.map(q => q === null ? null : P.text('', 0, 0, 22, W, F, 'middle', eqG)), hRD = SP.hdots(P, HX3 + 4.5 * HC3, RC, eqG);
      brk2(LX3, LX3 + 6 * LC3, RC + 0.26, RC - 0.26, lzG);
      const lzT = CQ.map((c, ci) => { const x = LX3 + (ci + 0.5) * LC3; if (c === null) { SP.hdots(P, x, RC, lzG); SP.hdots(P, x, RC + 0.42, lzG, G); return null; } P.text(P2_ITOS[c], x, RC + 0.42, 26, c ? G : Y, F, 'middle', lzG); return P.text('', x, RC, 22, W, F, 'middle', lzG); });
      P.text('+ b2', LX3, RC - 0.52, 26, Y, F, 'start', bG); CQ.forEach((c, ci) => { const x = LX3 + (ci + 0.5) * LC3; if (c === null) SP.hdots(P, x, RC - 0.88, bG); else P.text(SP.sgn(B2V[c] || 0, 1), x, RC - 0.88, 22, SP.vc(B2V[c] || 0, 2), F, 'middle', bG); });
      P.text('logits  (1, 27)', LX3 + 3 * LC3, RC + 0.82, 26, TEAL, F, 'middle', lbG);
      const cBx = SP.rect(P, 0, 0, 0, 0, {fill: 'none', stroke: Y, 'stroke-width': 0.035}, yG), rBx = SP.rect(P, 0, 0, 0, 0, {fill: 'none', stroke: Y, 'stroke-width': 0.035}, yG), stripB = SP.rect(P, 0, 0, 0, 0, {fill: 'none', stroke: Y, 'stroke-width': 0.035}, yG), aL = lineTo(yG, Y), aH = headOn(yG, Y), rd = P.text('', WX3, -0.62, 28, Y, F, 'start', yG);
      // box: the 27 logits as his column, the teal box, the probs column with bars to the right of each number
      const cG = SG(), cT = [], cL = [], pN = [], pL = [], lab = [];
      {
        for (let c = 0; c < 27; c++) { cT.push(P.text('', -5.65, COLY(c), 19, W, F, 'middle', cG)); cL.push(P.text(P2_ITOS[c], -6.3, COLY(c), 19, c ? G : Y, F, 'middle', cG)); pN.push(P.text('', 0.1, COLY(c), 19, W, F, 'middle', cG)); pL.push(P.text(P2_ITOS[c], 0.68, COLY(c), 19, c ? G : Y, F, 'middle', cG)); }
        const cB = SG(), cP = SG(), bx = SG(); cG.append(cB, cP, bx);
        brk2(-6.05, -5.2, COLY(0) + 0.15, COLY(26) - 0.15, cB); brk2(-0.32, 0.5, COLY(0) + 0.15, COLY(26) - 0.15, cP);
        SP.rect(P, -3.95, 2.95, 3.1, 6.05, {fill: '#083440', stroke: TEAL, 'stroke-width': 0.035}, bx); P.text('softmax', -2.4, 0.35, 40, W, F, 'middle', bx); P.text('eˣ / Σ eˣ', -2.4, -0.3, 32, W, F, 'middle', bx);
        const ar = lineTo(bx); setL(ar, -5.05, -0.08, -4.1, -0.08); setH(headOn(bx), -4.05, -0.08, 0); P.text('=', -0.58, -0.08, 34, W, F, 'middle', bx);
        lab.push(P.text('Logits', -5.65, 3.1, 28, TEAL, F, 'middle', cG), P.text('Probabilities', 0.1, 3.1, 28, Y, F, 'start', cG));
        S3 = {cB, cP, bx};
      }
      const draw3 = (k, mv, t, dr) => {
        const s3 = i => k > 3 ? 1 : k < 3 ? 0 : mv > i ? 1 : mv === i ? SP.smooth(t) : 0, s4 = i => k > 4 ? 1 : k < 4 ? 0 : mv > i ? 1 : mv === i ? SP.smooth(t) : 0, ctx = dr[0], h = hOf(ctx);
        const close = k === 5 ? (mv === 0 ? 1 - SP.part([0, 0.5], t) : 0) : 1, clr = k === 4 ? (mv === 0 ? 1 - SP.part([0, 0.4], t) : 0) : k > 4 ? 0 : 1;
        SP.fade(eqG, (k >= 3 ? close : 0) * clr);
        SP.fade(wG, s3(1)); SP.fade(atT, s3(1)); SP.fade(hRG, s3(3)); SP.fade(hRD, s3(3)); const eqOn = k > 3 || (k === 3 && mv >= 4) ? 1 : 0; SP.fade(eqT, eqOn); SP.fade(lzG, eqOn); SP.fade(bG, s3(5) * (1 - s3(6))); SP.fade(lbG, s3(7));
        const fly = s3(3); RQ.forEach((q, i) => { if (q === null) return; const n = hNum.find(z => z.q === q), j = i < 4 ? i : 4; hT[i].textContent = SP.sgn(h[q], 1); hT[i].setAttribute('fill', SP.vc(h[q], 1)); hT[i].setAttribute('x', SP.mix(mapX(HX + 0.42 + (j < 4 ? j : 5) * 0.83), HX3 + (i + 0.5) * HC3, fly)); hT[i].setAttribute('y', -SP.mix(mapY(HY - 0.74), RC, fly)); hT[i].setAttribute('font-size', SP.mix(12, 22, fly) * 0.0115); SP.fade(hT[i], k > 3 || (k === 3 && mv >= 3) ? 1 : 0); });
        const sb = s3(2); SP.fade(stripB, sb); SP.put(stripB, [mapX(HX) - 0.06, mapY(HY - 0.57) - 0.03, 5 * SHR + 0.12, 0.6 * SHR + 0.06]);
        const x0 = mapX(HX + 5) - 0.1, y0 = mapY(HY) + 0.08, x1 = x0, y1 = RC - 0.32, xe = SP.mix(x0, x1, fly), ye = SP.mix(y0, y1, fly); setL(aL, x0, y0, xe, ye); SP.fade(aL, fly > 0 ? 1 : 0); SP.fade(aH, fly > 0.02 ? 1 : 0); setH(aH, xe, ye, Math.atan2(y1 - y0, x1 - x0));
        const wk = k === 3 && mv === 4 && t < 1 ? wk3(t) : null, done = k > 3 || (k === 3 && mv > 4) || (k === 3 && mv === 4 && t >= 1), add = s3(6);
        const val = c => { if (done) return z0Of(ctx, c) + (B2V[c] || 0) * add; if (!wk) return null; if (c < wk.c) return z0Of(ctx, c); if (c === wk.c) return wk.fast ? z0Of(ctx, c) : zPart(ctx, c, wk.cp); return null; };
        CQ.forEach((c, i) => { if (c === null) return; const v = val(c); lzT[i].textContent = v === null ? '' : SP.sgn(v, 1); lzT[i].setAttribute('fill', SP.vc(v || 0, 6)); });
        SP.fade(cBx, wk ? 1 : 0); SP.fade(rBx, wk ? 1 : 0); rd.textContent = '';
        if (wk) { const col = CQ.indexOf(wk.c), ci = col >= 0 ? col : 4; SP.put(rBx, [HX3 + 0.02, RC - 0.25, (wk.cp + 1) * HC3 - 0.04, 0.5]); SP.put(cBx, [WX3 + ci * WC3 + 0.02, RYS[wk.cp] - 0.2, WC3 - 0.04, 2.48 - RYS[wk.cp]]); if (!wk.fast) rd.textContent = walkLine(dr, wk); }
        // softmax
        {
          const lg1 = trueLg(ctx), p = probs(at), shown = k === 4 || (k === 5 && mv === 0);
          SP.fade(cG, shown ? (k === 5 ? 1 - SP.part([0, 0.5], t) : 1) : 0);
          for (let c = 0; c < 27; c++) { const f = k === 4 && mv === 0 ? SP.part([0.3, 1], t) : s4(0), ci = CQ.indexOf(c), fromX = ci >= 0 ? LX3 + (ci + 0.5) * LC3 : -5.65, fromY = ci >= 0 ? RC : COLY(c); cT[c].textContent = SP.sgn(lg1[c], 1); cT[c].setAttribute('fill', SP.vc(lg1[c], 6)); cT[c].setAttribute('x', SP.mix(fromX, -5.65, f)); cT[c].setAttribute('y', -SP.mix(fromY, COLY(c), f)); SP.fade(cT[c], ci >= 0 ? 1 : f); SP.fade(cL[c], f); const pg = SP.part([c / 27 * 0.6, c / 27 * 0.6 + 0.4], k === 4 && mv === 2 ? t : k === 4 && mv > 2 ? 1 : k > 4 ? 1 : 0); pN[c].textContent = (p[c] || 0).toFixed(2); SP.fade(pN[c], pg); SP.fade(pL[c], pg); }
          SP.fade(S3.cB, s4(0)); SP.fade(S3.cP, k > 4 ? 1 : k === 4 && mv >= 2 ? 1 : 0); SP.fade(S3.bx, s4(1)); lab.forEach(x => SP.fade(x, s4(3)));
        }
      };
      S3 = Object.assign(S3 || {}, {draw: draw3});
    }
  }
  // the bars of these options. u: how far the bars have grown; mo: how far they have moved to their place of beat 5
  const scene = (k, mv, t, dr, B) => {
    const u0 = k < 3 ? 0 : k === 3 ? (mv === 0 ? SP.smooth(t) : 1) : k === 4 ? 1 : mv === 0 ? 1 - SP.smooth(t) : 0;
    baseG.setAttribute('transform', 'translate(' + -3.45 * u0 + ' ' + 2 * u0 + ') scale(' + SP.mix(1, SHR, u0) + ')'); SP.fade(baseG, (k === 4 || (k === 5 && mv === 0)) ? (k === 4 ? (mv === 0 ? 1 - SP.part([0, 0.4], t) : 0) : SP.part([0.5, 1], t)) : 1);
    S3.draw(k, mv, t, dr);
    SP.fade(lg0, 0); SP.fade(lgT, 0);
    const p = probs(at), rise = k < 4 ? 0 : k === 4 ? (mv < 2 ? 0 : mv === 2 ? t : 1) : 1, mo = k === 5 ? (mv === 0 ? SP.smooth(t) : 1) : 0;
    if (k < 5 || (k === 5 && mv === 0)) {
      const mx = Math.max(0.05, ...p), bx0 = 0.9, blen = 5.7;
      pr.forEach((r, c) => {
        const g = SP.part([c / 27 * 0.6, c / 27 * 0.6 + 0.4], rise), restG = [PX0 + c * PW, PB, PW - 0.05, top(p, c)];
        const from = [bx0, COLY(c) - 0.075, blen * (p[c] || 0) / mx * g, 0.15];
        if (mo < 0.5) { from[2] *= 1 - 2 * mo; SP.put(r, from); } else { restG[3] *= 2 * mo - 1; SP.put(r, restG); } r.setAttribute('fill', Y);
      });
      prL.forEach((x, c) => { const wx = PX0 + c * PW + PW / 2 - 0.02; x.setAttribute('x', SP.mix(wx, PX0 + c * PW + PW / 2 - 0.02, mo)); SP.fade(x, SP.part([0.5, 1], mo)); });
      SP.fade(prG, k >= 4 ? 1 : 0);
      SP.fade(prT, SP.part([0.5, 1], mo));
    } else { pr.forEach((r, c) => { if (!(picked && c === dr[2])) r.setAttribute('fill', Y); }); prL.forEach((x, c) => { x.setAttribute('x', PX0 + c * PW + PW / 2 - 0.02); SP.fade(x, 1); }); }
  };
  const hop = P.el('rect', {fill: 'none', stroke: Y, 'stroke-width': 0.035}), pT = P.text('', 0, 0, 30, Y, F, 'middle');
  pT.setAttribute('paint-order', 'stroke'); pT.setAttribute('stroke', '#000'); pT.setAttribute('stroke-width', 0.1);   // the number stays readable over a tall neighbour
  const fly = P.text('', 0, 0, 40, Y, F, 'middle');
  [hop, pT, fly, lg0, embG, hG].forEach(g => { g.style.pointerEvents = 'none'; });
  let at = 0, picked = false, slide = 0, ownP = null, ownS = null, played = 0, busy = false;   // at: the draw on screen. played: the last beat that finished. busy: a chain runs
  const nameAt = a => { let s = 0; for (let i = 0; i < a; i++) if (DR[i][2] === 0) s = i + 1; return s; };   // the first draw of this name
  const probs = a => (ownP && a === DR.length - 1 ? ownP : DR[a] ? DR[a][1] : []);
  const top = (p, c) => (p[c] || 0) / Math.max(0.05, ...p) * PH;
  const boxOn = (p, c) => { const h = top(p, c); hop.setAttribute('x', PX0 + c * PW - 0.04); hop.setAttribute('y', -(PB + h + 0.06)); hop.setAttribute('width', PW + 0.03); hop.setAttribute('height', h + 0.1); SP.fade(hop, 1); };
  // the whole picture at beat k, move mv, time t of that move. mv = REST is the end of the beat.
  function frame(k, mv, t) {
    const a = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : a(i, w || [0, 1]), dr = DR[at] || [[0, 0, 0], [], 0, ''];
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    const letters = [...dr[0], dr[2]];
    win.forEach((g, j) => { g.textContent = ''; P2_chip(P, P2_ITOS[letters[j]], g, P2_C.D, 0.95); P2_at(g, WX(j - slide), WY, j === 0 ? 1 - slide : j === 3 ? slide : 1); });
    const s0 = nameAt(at), nm = DR.slice(s0, at).map(x => P2_ITOS[x[2]]).join('');
    nameT.textContent = nm + (picked ? P2_ITOS[dr[2]] : '');
    const nNames = DR.slice(0, s0).filter(x => x[2] === 0).length;
    doneT.forEach((x, j) => { x.textContent = j < nNames && !(k === 2 && mv < 5) ? SAM[j] : ''; });
    // beat 5: the net's inner tensors dim. The window, the bars, the name and the samples stay.
    const keep = k === 5 ? SP.mix(1, 0.3, B(5, 0)) : 1;
    const e1 = B(1, 0);
    const vDone = k > 2 || (k === 2 && mv >= 5) ? 1 : 0;
    const hb = vDone * 200, add = vDone, th = vDone;
    // beat 2: the moves of the product. At mv = REST emb is back in its short form
    const live = k === 2 && mv <= 5, grow = !live ? 0 : mv === 0 ? SP.part([0, 1], t) : mv === 5 ? 1 - SP.part([0, 1], t) : 1;
    SP.fade(embG, live ? 0 : keep); SP.fade(fullE, !live ? 0 : mv === 0 ? 1 : mv === 1 ? SP.mix(1, 0, SP.part([0, 1], t)) : mv === 5 ? SP.mix(0, 1, SP.part([0, 1], t)) : 0);
    if (live) {
      fHead.forEach((x, r) => { x.textContent = P2_ITOS[dr[0][r]]; });
      fNum.forEach((row, r) => row.forEach((x, c) => { const v = CC[dr[0][r] * 10 + c] || 0; x.textContent = SP.sgn(v); x.setAttribute('fill', SP.vc(v, 2)); x.setAttribute('x', c === 9 ? SP.mix(slot(5), slot(9), grow) : slot(c)); SP.fade(x, c > 3 && c < 9 ? SP.part([(c - 4) * 0.15 + 0.2, (c - 4) * 0.15 + 0.4], grow) : 1); }));
      fDots.forEach(x => SP.fade(x, 1 - SP.part([0, 0.2], grow)));
      fR.setAttribute('transform', 'translate(' + grow * 4 * CW + ' 0)');
      SP.fade(fBr.path, grow); SP.fade(fBr.words, SP.part([0.6, 1], grow) * (1 - (mv >= 1 && mv < 5 ? (mv === 1 ? SP.part([0, 0.4], t) : 1) : 0))); SP.fade(fBs.path, 1 - grow); SP.fade(fBs.words, 1 - SP.part([0, 0.4], grow));
    }
    const flyU = !live || mv === 0 ? 0 : mv === 1 ? SP.part([0, 1], t) : 1;
    SP.fade(flatG, !live || mv === 0 ? 0 : CLR2 && k === 2 && mv >= 4 ? (mv === 4 ? 1 - SP.part([0, 0.1], t) : 0) : mv === 5 ? 1 - SP.part([0, 0.6], t) : 1);
    if (live && mv > 0) flat.forEach((x, i) => { const r = Math.floor(i / 10), c = i % 10, v = CC[dr[0][r] * 10 + c] || 0; x.textContent = flyU > 0.5 ? (v < 0 && v.toFixed(1) !== '-0.0' ? '−' : '') + Math.abs(v).toFixed(1) : SP.sgn(v); x.setAttribute('fill', SP.vc(v, 2)); const pc = i < 4 ? i : i < 29 ? 4 : 5, tx = vL.x + (pc + 0.5) * vL.c, ty = vL.y; x.setAttribute('x', SP.mix(slot(c), tx, flyU)); x.setAttribute('y', -SP.mix(ERY(r), ty, flyU)); x.setAttribute('font-size', SP.mix(24, 22, flyU) * 0.0115); SP.fade(x, pc === 4 ? 1 - SP.part([0.6, 1], flyU) : 1); });
    SP.fade(arG, (k > 2 ? 1 : k === 2 && mv === 5 ? t : k === 2 && mv === REST ? 1 : 0) * keep); SP.fade(pW, 0); SP.fade(pB, 0); SP.fade(pT2, 0);
    {   // the walk of this version. Nothing here shows after beat 2
      const on = k === 2 && mv <= 5, inn = !on ? 0 : mv === 0 ? 0 : mv === 1 ? SP.part([0.3, 1], t) : CLR2 && mv >= 4 ? (mv === 4 ? 1 - SP.part([0, 0.1], t) : 0) : mv === 5 ? 1 - SP.part([0, 0.6], t) : 1;
      SP.fade(vG, inn);
      const wk = on && mv === 2 ? walk(t) : null, x = dr[0].flatMap(ix => CX.slice(ix * 10, ix * 10 + 10)), aS = B(2, 3), tS = CLR2 && mv === 4 ? 0 : B(2, 4);
      const cell = q => { if (!on) return null; const done = mv > 2 || (mv === 2 && t >= 1); if (done) { const u = sumP(x, q, 5) + (B1V[q] || 0) * aS; return SP.mix(u, Math.tanh(u), tS); } if (!wk || mv < 2) return null; if (q < wk.q) return sumP(x, q, 5); if (q === wk.q) return sumP(x, q, wk.fast ? 5 : wk.cp); return null; };
      SP.fade(bBox, wk && t < 1 ? 1 : 0); SP.fade(cBox, wk && t < 1 ? 1 : 0); const tOn = wk && (wk.q === 0 || !wk.fast); SP.fade(vTerm, tOn ? 1 : 0);
      SP.fade(vRowDots, SP.part([0.5, 1], flyU));
      if (wk) {
        const pq = wk.cp, w0 = PCS[pq];
        if (tOn) { const more = w0.length > 1, q = wk.q, w = W1V[w0[0] * 200 + q] || 0; vTerm.textContent = 'h[' + q + ']:  ' + (more ? 25 + ' more products' : SP.sgn(x[w0[0]], 2) + ' × ' + SP.sgn(w, 2) + ' = ' + SP.sgn(x[w0[0]] * w, 2)) + ',  sum ' + SP.sgn(sumP(x, q, pq), 2); }
        const c = HQ.indexOf(wk.q), col = c >= 0 ? c : HQ.indexOf(null); SP.put(bBox, [vL.x + 0.02, vL.y - 0.25, (pq + 1) * vL.c - 0.04, 0.5]); SP.put(cBox, [S.WX + col * S.WC + 0.02, S.top - 0.01 - (pq + 1) * S.pitch, S.WC - 0.04, (pq + 1) * S.pitch]); vTerm.setAttribute('x', S.WX); vTerm.setAttribute('y', S.tr);
      }
      {
        HQ.forEach((q, ci) => { if (q === null) { SP.fade(vHT[ci], mv >= 2 && (mv > 2 || (wk && wk.fast)) ? 1 : 0); return; } const v = cell(q); vHT[ci].textContent = v === null ? '' : SP.sgn(v, tS > 0.5 ? 2 : 1); vHT[ci].setAttribute('fill', SP.vc(v || 0, tS > 0.5 ? 1 : 4)); });
        { const m4 = on && mv === 4, m5 = on && mv === 5, tt = m5 ? 1 : m4 ? t : 0, P_ = (a, b) => SP.part([a, b], tt), raw = rawOf(dr[0]), U = q => raw[q] + (B1V[q] || 0), cut = m5 ? 1 - SP.part([0, 0.6], t) : 1, nS = raw.filter((r, q) => Math.abs(Math.tanh(U(q))) > 0.99).length;
          if (RS) { const S2 = tt * 14000 - 9600, tq = m5 ? 1 : S2 < 0 ? 0 : Math.min(1, 0.46 + 0.54 * S2 / 4200), P_ = (a, b) => SP.part([a, b], tq); SP.fade(RS.g, m4 || m5 ? (m5 ? 1 : SP.part([0, 400], S2)) * cut : 0); if ((m4 || m5) && !(m4 && S2 < 0)) { const A = RS, sq = P_(0.66, 0.82), zm = P_(0.86, 0.95), Z = SP.mix(A.SC, A.ZM, zm), yy = SP.mix(A.Y1, A.Y2, sq), mx = v => SP.mix(Math.max(-21, Math.min(21, v)) * A.SC, Math.tanh(v) * Z, sq);
            flyTop(A.T, U, P_(0, 0.12), q => P_(0.82, 0.88)); SP.fade(A.T.t, P_(0.06, 0.12));
            const wr = P_(0.1, 0.2); SP.fade(A.live, wr); SP.fade(A.nums, wr * (1 - P_(0.6, 0.66))); SP.fade(A.ghost, sq > 0 ? 0.5 * (1 - P_(0.95, 1)) : 0); A.lline.setAttribute('x1', -6.3 * (1 - sq) + mx(-21) * sq); A.lline.setAttribute('x2', 6.3 * (1 - sq) + mx(21) * sq); A.lline.setAttribute('y1', -yy); A.lline.setAttribute('y2', -yy);
            A.lt.forEach(k => { const x = mx(k.v); k.e.setAttribute('x1', x); k.e.setAttribute('x2', x); k.e.setAttribute('y1', -(yy + 0.07)); k.e.setAttribute('y2', -(yy - 0.07)); });
            const pile = P_(0.95, 1), kf = u => Math.round(Math.tanh(u) * A.ZM / 0.12), cf = {}, us = raw.map((r, q) => U(q)), lf = us.map(u => cf[kf(u)] = (cf[kf(u)] || 0) + 1), sF = Math.min(0.075, 1.6 / Math.max(...Object.values(cf))), bin = us.map(u => Math.round(Math.max(-21, Math.min(21, u)))), cnt = {}, st = us.map((u, q) => q).sort((a, b) => Math.abs(us[a]) - Math.abs(us[b])), lv = []; st.forEach(q => { lv[q] = cnt[bin[q]] = (cnt[bin[q]] || 0) + 1; });
            A.dots.forEach((d, q) => { const u = us[q], hi = HQ.includes(q), ap = P_(0.18 + (bin[q] + 21) / 42 * 0.12, 0.22 + (bin[q] + 21) / 42 * 0.12); d.setAttribute('cx', SP.mix(bin[q] * A.SC, Math.tanh(u) * Z, sq)); d.setAttribute('cy', -(yy + 0.07 + (lv[q] - 1) * 0.075 * (1 - sq) + (lf[q] - 1) * sF * pile)); d.setAttribute('r', hi ? 0.075 : 0.04); d.setAttribute('fill', SP.vc(u, 1)); d.setAttribute('stroke', hi ? W : 'none'); d.setAttribute('stroke-width', 0.02); SP.fade(d, ap); });
            const lo = P_(0.5, 0.58); A.low.setAttribute('transform', 'translate(0 ' + (-(A.Y1 - A.Y2) * (1 - lo)) + ')'); SP.fade(A.low, lo); SP.fade(A.lw, 1 - P_(0.86, 0.9)); SP.fade(A.lz, P_(0.9, 0.95));
            const sg = P_(0.58, 0.64); A.seg.setAttribute('x1', -Z * sg); A.seg.setAttribute('x2', Z * sg); A.seg.setAttribute('y1', -A.Y2); A.seg.setAttribute('y2', -A.Y2); SP.fade(A.seg, sg > 0 ? 1 : 0); SP.fade(A.br1, P_(0.6, 0.66) * (1 - P_(0.84, 0.88)));
            const dw = P_(0.66, 0.74); arw(A.down, 0, A.Y1 - 0.45, 0, SP.mix(A.Y1 - 0.45, A.Y2 + 0.3, dw)); SP.fade(A.down, dw > 0 ? 1 - P_(0.84, 0.88) : 0);
            A.cap.textContent = nS + ' of 200 end near ±1'; SP.fade(A.cap, P_(0.95, 1)); [-1, 1].forEach((s_, i) => { A.pc[i].textContent = us.filter(u => Math.tanh(u) * s_ > 0.99).length + ' values'; SP.fade(A.pc[i], pile); }); } }
          if (R10) { const A = R10, Wn = A.Wn, TT = tt * 14000, P_ = (a, b) => SP.part([a, b], Math.min(TT, 9600) / 9600); SP.fade(A.g, m4 && TT < 10000 ? P_(0, 0.03) : 0); if (m4 && TT < 10000) { const ds = P_(...Wn.ds), kp = 1 - ds; const ap = P_(...Wn.ap), cv = P_(...Wn.cv), rs = P_(...Wn.rs), tg = P_(...Wn.tg), lb = P_(...Wn.lb), yc = A.YC, us = A.dots.map((d, q) => U(q));
            flyTop(A.T, U, ap, q => 0); SP.fade(A.T.t, P_(0.02, Wn.ap[1])); SP.fade(A.ax, P_(...Wn.ax) * kp); SP.fade(A.c0, P_(...Wn.c0) * (1 - P_(Wn.cv[0], Wn.cv[0] + 0.04)));
            A.arms.forEach(a => { a.setAttribute('stroke-dashoffset', 1 - cv); SP.fade(a, cv > 0 ? kp : 0); }); SP.fade(A.gl, P_(Wn.cv[0], Wn.cv[0] + 0.05) * kp); SP.fade(A.band, tg * kp);
            const kr = u => Math.round(u), cr = {}, lr = us.map(u => cr[kr(u)] = (cr[kr(u)] || 0) + 1), sR = Math.min(0.09, 1.6 / Math.max(...Object.values(cr)));   // the same dot plot as All 200, so the hand-over is exact
            const bn = us.map(u => Math.round(Math.max(-21, Math.min(21, u)))), cb = {}, lv = []; us.map((u, q) => q).sort((a, b) => Math.abs(us[a]) - Math.abs(us[b])).forEach(q => { lv[q] = cb[bn[q]] = (cb[bn[q]] || 0) + 1; });   // the Squish dot plot, to hand over to
            A.dots.forEach((d, q) => { const u = us[q], x0 = kr(u) * A.SC, y0 = yc + 0.08 + (lr[q] - 1) * sR, x1 = u * A.SC, y1 = yc + Math.tanh(u) * A.RY, e = P_(...Wn.dot(q)), on = rs, xd = bn[q] * 0.3, yd = 0.35 + 0.07 + (lv[q] - 1) * 0.075;   // on the curve: every dot sits on it, inside ±1
              d.setAttribute('cx', SP.mix(SP.mix(SP.mix(SP.mix(TX(0), TX(5), q / 199), x0, e), x1, on), xd, ds)); d.setAttribute('cy', -SP.mix(SP.mix(SP.mix(TOPY - 0.35, y0, e), y1, on), yd, ds)); d.setAttribute('r', HQ.includes(q) ? 0.075 : 0.04); d.setAttribute('fill', SP.vc(u, 1)); SP.fade(d, e > 0 ? 1 : 0); });
            const mid = us.findIndex(u => Math.abs(Math.tanh(u)) <= 0.8), big_ = HQ.map(U).reduce((a, b) => Math.abs(b) > Math.abs(a) && b > 0 ? b : a, 0);
            [mid >= 0 ? us[mid] : 0.9, big_].forEach((u, i) => { const o = A.tl[i], x = u * A.SC, y = yc + Math.tanh(u) * A.RY, s = 1 - Math.tanh(u) ** 2, m = A.RY * s / A.SC, L = 0.55 / Math.sqrt(1 + m * m);   // tangent: slope = 1 − tanh(h)²
              o.l.setAttribute('x1', x - L); o.l.setAttribute('x2', x + L); o.l.setAttribute('y1', -(y - m * L)); o.l.setAttribute('y2', -(y + m * L));
              o.t.textContent = 'slope ' + (s < 0.001 ? s.toFixed(7) : s.toFixed(2)); o.t.setAttribute('x', i ? x - 0.3 : x - 0.64); o.t.setAttribute('y', -(i ? y - 0.38 : y - 0.04)); o.t.setAttribute('text-anchor', i ? 'start' : 'end'); });
            SP.fade(A.tg, tg * kp); const th = us.map(Math.tanh), neg = th.filter(v => v < -0.99).length, pos = th.filter(v => v > 0.99).length, fl = us.filter(u => Math.abs(u) >= 2).length;
            A.cnt[0].textContent = neg + ' values'; A.cnt[1].textContent = pos + ' values'; if (mid >= 0) { A.cnt[2].textContent = big(th[mid], 2); A.cnt[2].setAttribute('x', us[mid] * A.SC + 0.16); A.cnt[2].setAttribute('y', -(yc + th[mid] * A.RY - 0.1)); A.cnt[2].setAttribute('fill', SP.vc(us[mid], 1)); }
            SP.fade(A.cnt[0], lb * kp); SP.fade(A.cnt[1], lb * kp); SP.fade(A.cnt[2], mid >= 0 ? lb * kp : 0); A.cap.textContent = 'Past ±2 tanh is flat: ' + fl + ' of 200 land there'; SP.fade(A.cap, lb * kp); } } }
        SP.fade(vBRow, on ? B(2, 3, [0, 0.4]) * SP.mix(1, 0.4, B(2, 3, [0.5, 1])) : 0);
      }
    }
    M.rowG.forEach((g, r) => { SP.fade(g, B(1, 0, [r * 0.15, r * 0.15 + 0.6])); eHead[r].textContent = P2_ITOS[dr[0][r]]; });
    [...M.g.children].slice(0, 2).forEach(x => SP.fade(x, e1));
    M.set((r, c) => CC[dr[0][r] * 10 + COLS[c]] || 0);
    SP.fade(eBr.path, B(1, 1)); SP.fade(eBr.words, B(1, 1));
    const RAW = rawOf(dr[0]), hv = q => { const u = RAW[q] + (B1V[q] || 0) * add; return SP.mix(u, Math.tanh(u), th); };
    hc.forEach((c, q) => { c.setAttribute('fill', SP.vc(hv(q), th > 0.5 ? 1 : 4)); SP.fade(c, q < hb ? 1 : 0); });
    hNum.forEach(n => { const v = hv(n.q); n.t.textContent = SP.sgn(v, 2); n.t.setAttribute('fill', SP.vc(v, th > 0.5 ? 1 : 4)); SP.fade(n.t, n.q < hb ? 1 : 0); });
    SP.fade(hDots, hb >= 199 ? 1 : 0);
    SP.fade(hG, keep * (k === 2 ? (mv < 5 ? 0 : mv === 5 ? t : 1) : 1)); SP.fade(hBr.path, B(2, 2)); SP.fade(hBr.words, B(2, 2));
    const p = probs(at), lg = p.map(v => Math.log(Math.max(v, 1e-6))), mu = lg.reduce((x, y) => x + y, 0) / (lg.length || 1), m = Math.max(1, ...lg.map(v => Math.abs(v - mu)));
    const e3 = B(3, 0), e4 = B(4, 0);
    lr.forEach((r, c) => { const v = ((lg[c] || 0) - mu) / m * 0.7 * e3; SP.put(r, [LX + c * PW, LB + Math.min(v, 0), PW - 0.05, Math.abs(v)]); r.setAttribute('fill', v >= 0 ? P2_C.B : P2_C.R); });
    SP.fade(lg0, keep); SP.fade(lgT, B(3, 1) * keep);
    pr.forEach((r, c) => { SP.put(r, [PX0 + c * PW, PB, PW - 0.05, top(p, c) * e4]); r.setAttribute('fill', picked && c === dr[2] ? W : Y); });
    SP.fade(prG, k >= 4 ? 1 : 0); SP.fade(prT, B(4, 1));
    prG.style.pointerEvents = k >= 4 ? 'auto' : 'none';
    // the result stays: the box and the percent on the picked bar
    SP.fade(fly, 0);
    if (picked && k === 5) {
      boxOn(p, dr[2]);
      const x = Math.max(PX0 + 0.6, Math.min(6.2, PX0 + dr[2] * PW + PW / 2)), c0 = Math.round((x - PX0) / PW), h = Math.max(...p.map((_, c) => Math.abs(c - c0) <= 3 ? top(p, c) : 0));   // above the bars under the number
      pT.setAttribute('x', x); pT.setAttribute('y', -(PB + h + 0.32)); pT.textContent = 'p = ' + (p[dr[2]] || 0).toFixed(2); SP.fade(pT, 1);
    } else { SP.fade(hop, 0); SP.fade(pT, 0); }
    scene(k, mv, t, dr, B);
  }
  // the roulette hop (M09): about 10 hops over the bars, landing on the drawn one; then the letter flies, then the window slides
  function draw(first) {
    const dr = DR[at]; if (!dr) return;
    const p = probs(at), seq = [];
    let s = 0x2545 + at * 977;
    for (let i = 0; i < 9; i++) { s = (s * 16807) % 2147483647; let u = s / 2147483647, c = 0; while (c < 26 && u > p[c]) { u -= p[c]; c++; } seq.push(c); }
    seq.push(dr[2]);
    picked = false; slide = 0; frame(5, first.length ? 0 : REST, first.length ? 0 : 1);
    const hopP = t => { frame(5, REST, 1); boxOn(p, seq[Math.min(seq.length - 1, Math.floor(Math.pow(t, 0.6) * seq.length))]); };
    const flyP = t => {
      frame(5, REST, 1); boxOn(p, dr[2]);
      const e = SP.smooth(t), x1 = -3.75 + nameT.getComputedTextLength() + 0.12;
      fly.textContent = P2_ITOS[dr[2]]; SP.fade(fly, t < 1 ? 1 : 0);
      fly.setAttribute('x', SP.mix(PX0 + dr[2] * PW + PW / 2, x1, e)); fly.setAttribute('y', -SP.mix(PB + top(p, dr[2]) + 0.4, WY, e));
    };
    const end = dr[2] === 0;   // the dot ends the name: nothing slides
    SP.moves(P, [...first, [1600, hopP, 300], [800, flyP, 200], [1, () => { picked = true; frame(5, REST, 1); }, end ? 0 : 450],
      ...(end ? [] : [[700, t => { slide = SP.smooth(t); frame(5, REST, 1); }]])], 300);
  }
  const m = (k, i) => t => frame(k, i, t);
  const PLAN = {
    1: [[900, m(1, 0), 200], [400, m(1, 1)]],
    2: [[800, m(2, 0), 300], [1100, m(2, 1), 300], [6000, m(2, 2), 300], [700, m(2, 3), 300], [14000, m(2, 4), 400], [800, m(2, 5)]],
    3: [[1000, m(3, 0), 200], [800, m(3, 1), 200], [500, m(3, 2), 100], [1000, m(3, 3), 300], [6000, m(3, 4), 300], [800, m(3, 5), 300], [800, m(3, 6), 200], [600, m(3, 7)]],
    4: [[800, m(4, 0), 150], [900, m(4, 1), 150], [1400, m(4, 2), 200], [500, m(4, 3)]],
  };
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  function go(k) {
    picked = false; slide = 0;
    if (!k) { played = 0; busy = false; rest(); return; }
    // typing or pasting can unlock several steps at once: each one that has not finished plays first, in order, so the h line is never skipped
    let f = k; while (f - 1 > played && !P2_locked(P, f - 1) && P.bar.querySelector('button[data-k="' + (f - 1) + '"]')) f--;
    const lead = [];
    for (let b = f; b < k; b++) lead.push([1, () => P.press(b), 0], ...PLAN[b], [1, () => { frame(b, REST, 1); played = Math.max(played, b); }, 450]);
    if (k === 5) { if (f < 5) lead.push([1, () => { P.press(5); busy = false; }, 0]); played = Math.max(played, 4); draw([...lead, [1000, m(5, 0), 300]]); return; }
    busy = true;
    SP.moves(P, [...lead, [1, () => P.press(k), 0], ...PLAN[k], [1, () => { frame(k, REST, 1); played = Math.max(played, k); busy = false; }]], 450);
  }
  P2_button(P, 'next letter', () => {
    if (P2_locked(P, 5)) { P.say(P.lockMsg(5)); return; }
    const was = P.at === 5;
    if (was && picked) at = (at + 1) % DR.length;
    P.press(5); played = 5;
    draw(was ? [] : [[1000, m(5, 0), 300]]);
    const dr = DR[at];
    if (dr) P.say('context <em>' + esc(dr[0].map(v => P2_ITOS[v]).join('')) + '</em>: P(' + P2_ITOS[dr[2]] + ') = <em>' + (probs(at)[dr[2]] || 0).toFixed(3) + '</em>');
  });
  const read = e => {
    const h = P2_hit(e), d = h ? h.dataset.h : '';
    if (d === 'wt' && P.at >= 2) P.say('W1: 30 × 200 = 6000 weights. Each column of W1 gives one number of h.');
    else if (d && d[0] === 'h' && P.at >= 2) { const q = +d.slice(1), dr = DR[at] || [[0, 0, 0]], u = rawOf(dr[0])[q] + (B1V[q] || 0); P.say('h[' + q + '] = tanh(<em>' + u.toFixed(3) + '</em>) = <em>' + Math.tanh(u).toFixed(3) + '</em>'); }
    if (d && d[0] === 'p') { const c = +d.slice(1); P.say('P(<em>' + P2_ITOS[c] + '</em> | ' + esc((DR[at] || [[0, 0, 0]])[0].map(v => P2_ITOS[v]).join('')) + ') = <em>' + (probs(at)[c] || 0).toFixed(3) + '</em>'); }
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  function ownV() {   // a Mac run sends probs (27 values, the last draw) and the first 3 of the 5 samples
    const x = SP.vals(ownName(n, 'f2', 'probs')), s = ownName(n, 'f2', 'samples');
    ownP = x && x.length === 27 ? x : null;
    ownS = s ? [...String(s[1]).matchAll(/'([a-z]*\.?)'/g)].map(q => q[1]) : null;
    const full = ownS && ownS.length >= 3 && ownS.every(w => w.endsWith('.'));   // the runner cuts long items: then the list cannot be compared
    const same = full && ownS.slice(0, 3).every((w, i) => w === SAM[i]);
    strip.say(!ownS ? 'reference: 200 training steps, so the names are rough'
      : full ? 'your samples: ' + ownS.slice(0, 3).join(' ') + ' … (3 of 5 come back)' + (same ? ', same as reference' : ', not the reference')
      : 'your samples: cut by the runner, not compared, bars: reference', ownS && full && !same);
  }
  ownV(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { ownV(); if (busy || (P.at === 5 && !picked)) return; rest(); });
  return P.box;
};
const P2_PROBS = /\bprobs\s*=/;
UNLOCK['3:f2'] = {beats: [[P2_EMB], [P2_H], [/\blogits\s*=/], [P2_PROBS], [P2_PROBS]],
  show: ['emb = C[torch.tensor([context])]', 'h = torch.tanh(emb.view(1, -1) @ W1 + b1)', 'logits = h @ W2 + b2', 'probs = F.softmax(logits, dim=1)', 'probs = F.softmax(logits, dim=1)'], checks: [4, 4]};
