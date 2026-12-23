// ---------- group s2: Video 6 parts C to F (c1, d1 to d4, e1, f1, f2), built 3 Nov after the 3b1b harvest ----------
// Redone to the 3b1b spec, 6 Nov: a code head line at the top, a strip of the net above the canvas with this panel's part
// filled and the source of the numbers in its note. Colours: blue is data and positive, red is negative,
// loss and a failed check, yellow is the part in focus, greys are context. One colour per position (as in b2) keeps the
// thread of part D: the 8 characters of one context, the shape (4, 8, 10).
// Reference numbers: panels/v6-s2.json (PANELDATA['s2']), made with PyTorch by scratchpad redo-s2/s2_data.py under the
// torch lock: e0 = e[0] of the d1 given code (seed 42, 80 numbers), lg = f2's 8 x 27 logits (untrained, eval mode),
// name = the name at Xtr rows 7 to 14 (diondre), N = 1484 examples in words[:200].
// Own values: the Mac run brings back only the names the box sets: c1 block_size and the shape of Xtr, d1 the shape of
// explicit, f1 n_embd and n_hidden, f2 the shape of logits. d2, d3, d4 and e1 define a class or a model object, so their
// source line shows the check count of the learner's run.
const S2_C = {B: '#58C4DD', Y: '#FFFF00', R: '#FC6255', W: '#FFFFFF', G: '#BBBBBB', D: '#888888', K: '#444444', O: '#F0AC5F'};
const S2_D = PANELDATA['s2'] || {};
const S2_CC = ['#58C4DD', '#5CD0B3', '#9A72AC', '#83C167', '#F0AC5F', '#C55F73', '#9CDCEB', '#CCCCCC'];   // position colours, as in b2
const S2_ITOS = ['.', ...'abcdefghijklmnopqrstuvwxyz'];
function S2_line(P, parts, x, y, fs, parent, anchor) {
  const t = P.text('', x, y, fs, S2_C.W, SP.MONO, anchor || 'start', parent);
  parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; });
  return t;
}
const S2_set = (t, parts) => { t.textContent = ''; parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; }); };
const S2_hd = (P, n) => { const g = [...Array(n)].map(() => P.group()); return {g, t: g.map(x => S2_line(P, [], -6.66, 3.45, 30, x))}; };
const S2_rect = (P, x, top, w, h, a, parent) => P.el('rect', Object.assign({x, y: -top, width: Math.max(w, 0), height: Math.max(h, 0)}, a || {}), parent);
const S2_box = (r, x, top, w, h) => { r.setAttribute('x', x); r.setAttribute('y', -top); r.setAttribute('width', Math.max(w, 0)); r.setAttribute('height', Math.max(h, 0)); };
const S2_ln = (P, x1, y1, x2, y2, a, parent) => P.el('line', Object.assign({x1, y1: -y1, x2, y2: -y2, stroke: S2_C.D, 'stroke-width': 0.02}, a || {}), parent);
const S2_lnTo = (l, x1, y1, x2, y2) => { l.setAttribute('x1', x1); l.setAttribute('y1', -y1); l.setAttribute('x2', x2); l.setAttribute('y2', -y2); };
const S2_mv = (e, x, y) => { e.setAttribute('x', x); e.setAttribute('y', -y); };
const S2_tr = (e, x, y) => e.setAttribute('transform', 'translate(' + x.toFixed(3) + ' ' + (-y).toFixed(3) + ')');
const S2_button = (P, label, f) => { const b = el('button', null, label); b.type = 'button'; b.addEventListener('click', f); P.bar.appendChild(b); return b; };
const S2_op = (e, v) => e.setAttribute('opacity', v);
// the Mac run of this step when it ran without an error; its check count; one name's text, integer and shape
const S2_run = (n, id) => { const r = typeof RES !== 'undefined' && RES[n] && RES[n].steps && RES[n].steps[id]; return r && !r.error ? r : null; };
const S2_chk = (n, id) => { const r = S2_run(n, id); return r && r.checks && r.checks.length ? {p: r.checks.filter(c => c[1]).length, t: r.checks.length} : null; };
const S2_int = (n, id, name) => { if (!S2_run(n, id)) return null; const x = ownName(n, id, name); return x && /^-?\d+$/.test(String(x[1]).trim()) ? +x[1] : null; };
const S2_shape = (n, id, name) => { if (!S2_run(n, id)) return null; const x = ownName(n, id, name), m = x && String(x[1]).match(/^tensor \(([\d, ]*)\)/); return m ? '(' + m[1].replace(/,\s*$/, '') + ')' : null; };
// the source line of a panel with no own numbers: the reference, or the check count of the learner's run
function S2_srcChk(src, n, id, ref, good) {
  const c = S2_chk(n, id);
  src.textContent = !c ? ref : 'your run: ' + c.p + ' of ' + c.t + ' checks pass' + (c.p === c.t && good ? good : '');
  src.setAttribute('fill', c && c.p < c.t ? S2_C.R : S2_C.G);
}
function S2_cycle(P, labels, start, f) {
  let i = start;
  const show = () => { b.textContent = labels[i]; b.setAttribute('aria-pressed', String(i !== start)); };
  const b = S2_button(P, labels[start], () => { i = (i + 1) % labels.length; show(); f(i); });
  return {b, to: j => { i = j; show(); }};
}
// a brick: a rounded box with a name, like the bricks of group s1
function S2_brick(P, x, yc, w, h, name, fs, parent) {
  const g = P.el('g', {}, parent);
  const r = S2_rect(P, x, yc + h / 2, w, h, {rx: 0.04, fill: '#111', stroke: S2_C.K, 'stroke-width': 0.025}, g);
  const t = P.text(name, x + w / 2, yc, Math.max(fs || 26, 19), S2_C.D, SP.SERIF, 'middle', g);
  return {g, r, t};
}
const S2_lit = (b, c, tc) => { b.r.setAttribute('stroke', c); b.t.setAttribute('fill', tc || c); };
// the context of 8 characters that ends one name: '.diondre' (Xtr row 14)
const S2_ctx = (len, name) => ('.'.repeat(16) + (name || S2_D.name || 'diondre')).slice(-len).split('');
// a fixed pseudo-random number in -1..1 for character ch, cell c (a stand-in embedding; never the learner's)
const S2_hash = (ch, c) => { const v = Math.sin(ch * 12.9898 + c * 78.233) * 43758.5453; return 2 * (v - Math.floor(v)) - 1; };

// ---------- the 3b1b method, as panels/v3-p1.js and v4-q1.js: frame(k, mv, t), a plan of moves, SP.moves with holds ----------
const S2_REST = 9, S2_A = (k, mv, t) => (b, m, w) => k > b ? 1 : k < b ? 0 : mv > m ? 1 : mv < m ? 0 : SP.part(w || [0, 1], t);
// plan: {beat: [[ms, move, hold?], ...]}. One line can unlock several beats, and the framework plays only the last: the first play starts at the first open beat not played yet.
function S2_plays(P, frame, plan, done) {
  let played = 0;
  const rest = k => { clearTimeout(P.timer); frame(k === undefined ? P.at : k, S2_REST, 1); };
  const go = k => {
    if (!k) { played = 0; rest(); return; }
    let f = k;
    for (;;) { const b = P.bar.querySelector('button[data-k="' + (f - 1) + '"]'); if (f - 1 <= played || !b || b.dataset.state === 'lock') break; f--; }
    const list = [];
    for (let b = f; b <= k; b++) {
      list.push([1, () => P.press(b), 0], ...plan[b].map(([ms, m, hold]) => [ms, t => frame(b, m, t), hold]));
      if (b < k) list.push([1, () => frame(b, S2_REST, 1)]);
    }
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => { frame(k, S2_REST, 1); if (done) done(k); }]], 450);
  };
  return {rest, go};
}
const S2_T = P => (s, x, y, fs, c, a, par) => P.text(s, x, y, Math.max(fs, 19), c, SP.SERIF, a || 'start', par);
const S2_head = (list, k, mv, t) => list.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
// the pipeline map above the canvas, with the source note in it. map.set(labels) moves the filled part. src.textContent and src.setAttribute('fill', red) as before.
function S2_map(P, parts, now) {
  const s = SP.strip(P, parts, now), e = s.el.querySelector('.note'), sp = [...s.el.children].filter(x => !x.classList.contains('ar') && x !== e);
  const set = list => sp.forEach((x, i) => { const [l, r] = parts[i], on = list.includes(l); x.className = on ? 'now' : r === 'learned' || r === 'recipe' ? 'dim' : ''; x.style.background = on ? SP.ROLE[r] : ''; x.style.color = on ? '' : SP.ROLE[r]; });
  return {set, set textContent(x) { s.note(x); }, setAttribute(a, v) { if (a === 'fill') e.style.color = v === S2_C.R ? v : ''; }};
}
const S2_NET = [['Embedding', 'learned'], ['Flatten', 'recipe'], ['Linear 1', 'learned'], ['BatchNorm1d', 'learned'], ['Tanh', 'recipe'], ['Linear 2', 'learned']];
const S2_FC = [['Embedding', 'learned'], ['FlattenConsecutive', 'recipe'], ['Linear', 'learned'], ['BatchNorm1d', 'learned'], ['Tanh', 'recipe']];
const S2_LEVELS = [['Embedding', 'learned'], ['level 1', 'learned'], ['level 2', 'learned'], ['level 3', 'learned'], ['Linear', 'learned']];
// a curly brace that can move and change: B.set(x0, y0, x1, y1, words, colour). Left to right its tip points down, as SP.brace.
function S2_brace(P, o) {
  o = o || {};
  const B = SP.brace(P, 0, 0, 1, 0, '', o), d = o.depth || 0.16, r = d / 2;
  B.set = (x0, y0, x1, y1, w, c) => {
    const L = Math.hypot(x1 - x0, y1 - y0), a = Math.atan2(-(y1 - y0), x1 - x0), gap = d + (o.gap || 0.24), nx = -Math.sin(a), ny = Math.cos(a), q = Math.max(0, L / 2 - r);
    B.path.setAttribute('d', 'M0 0q0 ' + r + ' ' + r + ' ' + r + 'H' + q + 'q' + r + ' 0 ' + r + ' ' + r + 'q0 ' + (-r) + ' ' + r + ' ' + (-r) + 'H' + (L - r) + 'q' + r + ' 0 ' + r + ' ' + (-r));
    B.path.setAttribute('transform', 'translate(' + x0 + ' ' + (-y0) + ') rotate(' + a * 180 / Math.PI + ')');
    B.words.setAttribute('x', (x0 + x1) / 2 + nx * gap); B.words.setAttribute('y', -((y0 + y1) / 2 - ny * gap));
    if (w !== undefined) B.words.textContent = w;
    const col = c || o.color || SP.WHITE; B.path.setAttribute('stroke', col); B.words.setAttribute('fill', col);
  };
  B.op = v => SP.fade(B.g, v);
  return B;
}
// an arrow, as his: a thin line and a small head
function S2_arrow(P, x1, y1, x2, y2, c, par) {
  const g = P.el('g', {stroke: c, 'stroke-width': 0.03, fill: 'none'}, par), a = Math.atan2(y2 - y1, x2 - x1), h = 0.17, q = 0.45;
  P.el('line', {x1, y1: -y1, x2, y2: -y2}, g);
  P.el('path', {d: 'M' + (x2 - h * Math.cos(a - q)) + ' ' + -(y2 - h * Math.sin(a - q)) + 'L' + x2 + ' ' + -y2 + 'L' + (x2 - h * Math.cos(a + q)) + ' ' + -(y2 - h * Math.sin(a + q))}, g);
  return g;
}

// ---------- c1 · Take 8 characters of context (0:19:56) ----------
// Idea: more context helps, but one hidden layer that takes all 8 characters at once crushes them in one step.
// Quote: "we're crushing way too much information way too fast" (0:20:23).
// Picture: the context row of the last example of 'diondre' grows from 3 to 8 characters; each character brings its
// 10-number embedding; all the embeddings run into one Linear brick (the sandwich), which widens from 30 to 80 inputs.
// The parameter count moves from 12097 to 22097. A button sets the context length 8, 16 or 3 (M28).
// Moves: M28 (the length redraws the row, the brick and the count), M26 (block_size yellow in code and row), M38.
STEPVIS['6:c1'] = n => {
  const C_ = S2_C, NX = S2_D.N || 1484, CTX = [8, 16, 3];
  const P = stepPanel(['block_size = 8', 'Linear(n_embd * block_size, …)'], 'Change the context length.', k => pl.go(k));
  P.zero = true;
  const T = S2_T(P), src = S2_map(P, S2_NET, 'Linear 1');
  let ci = 0, ownBs = null, ownX = null;
  const B = () => CTX[ci], cnt = b => 6097 + 2000 * b;
  const H = S2_hd(P, 3);
  const heads = () => {
    S2_set(H.t[0], [['block_size = 3', C_.D]]);
    S2_set(H.t[1], [['block_size = ' + B(), C_.Y], ['  # Xtr (' + NX + ', ' + B() + ')', C_.D]]);
    S2_set(H.t[2], [['Linear(', C_.W], ['n_embd * block_size', C_.Y], [', n_hidden, bias=False)', C_.W]]);
  };
  const W = 0.6, XC = -0.9, CY = 2.1, EY = 1.74, EH = 0.13, LY = -0.75, LH = 0.6;
  const ctx = S2_ctx(16);
  // the other examples of Xtr, behind this one
  const ghosts = [2, 1].map(q => S2_rect(P, 0, 0, 0, 0.42, {fill: '#000', stroke: C_.K, 'stroke-width': 0.02}));
  // one slot per character, counted from the right: slot 0 is the last character of the context
  const slots = ctx.slice().reverse().map((ch, r) => {
    const g = P.group(), ix = S2_ITOS.indexOf(ch);
    const box = S2_rect(P, 0, 0.21, W - 0.08, 0.42, {rx: 0.05, fill: '#111', stroke: C_.D, 'stroke-width': 0.02}, g);
    const t = T(ch, (W - 0.08) / 2, 0, 26, C_.W, 'middle', g);
    const cells = [...Array(10)].map((_, c) => S2_rect(P, 0.1, EY - CY - c * EH, W - 0.28, EH - 0.015, {fill: SP.vc(S2_hash(ix, c), 1)}, g));
    const ln = S2_ln(P, 0, 0, 0, 0, {stroke: C_.D, 'stroke-width': 0.015});
    return {g, box, t, cells, ln};
  });
  const brT = S2_brace(P, {fs: 26}), brX = S2_brace(P, {fs: 26, anchor: 'start', depth: 0.14, gap: 0.14});
  const lin = S2_brick(P, 0, LY, 1, LH, 'Linear', 30);
  const brW = S2_brace(P, {fs: 28});
  const totT = T('', XC, -2.42, 46, C_.Y, 'middle');
  const subT = T('', XC, -3.12, 28, C_.G, 'middle');
  function frame(k, mv, t) {
    const at = S2_A(k, mv, t), b = B();
    heads(); S2_head(H.g, k, mv, t);
    const e1 = at(1, 0), e2 = at(2, 0);
    const bs = k ? SP.mix(3, b, e1) : 3, fin = k >= 2 ? SP.mix(30, 10 * b, e2) : 30;
    const LW = Math.max(1.5, fin * 0.055), lx = XC - LW / 2, xl = XC - bs * W / 2 - 0.04, xr = XC + bs * W / 2 - 0.04;
    S2_box(lin.r, lx, LY + LH / 2, LW, LH);
    S2_mv(lin.t, XC, LY);
    ghosts.forEach((g, j) => { const q = 2 - j; S2_box(g, xl + 0.09 * q, CY + 0.21 + 0.09 * q, bs * W, 0.42); });
    slots.forEach((s, r) => {
      const x = XC + bs * W / 2 - (r + 1) * W, o = Math.max(0, Math.min(1, bs - r));
      S2_tr(s.g, x, CY); S2_op(s.g, o);
      s.box.setAttribute('stroke', k === 1 && r >= 3 && r < b ? C_.Y : C_.D);
      // the crush: every embedding runs into the middle of the one Linear
      const x1 = x + (W - 0.08) / 2, x2 = XC + (x1 - XC) * 0.18;
      S2_lnTo(s.ln, x1, EY - 9 * EH - 0.1, x2, LY + LH / 2);
      S2_op(s.ln, o * (k >= 2 ? 0.25 + 0.75 * e2 : 0.35));
      s.ln.setAttribute('stroke', k >= 2 ? C_.Y : C_.D);
    });
    const nb = Math.round(bs);
    brT.set(xr + 0.1, CY + 0.46, xl, CY + 0.46, nb + ' characters', k === 1 ? C_.Y : C_.G);
    brX.set(xr + 0.26, CY - 0.21, xr + 0.26, CY + 0.39, NX + ' examples', C_.G);
    // beat 1 alone: Flatten now gives 10·block_size numbers, the old Linear still wants 30
    const bad = k === 1 && b !== 3 && mv >= 1;
    S2_lit(lin, bad ? C_.R : k >= 2 ? C_.Y : C_.D, bad ? C_.R : k >= 2 ? C_.Y : C_.W);
    brW.set(lx, LY - LH / 2 - 0.1, lx + LW, LY - LH / 2 - 0.1, bad ? 'wants 30, gets ' + 10 * b : 'W (' + Math.round(fin) + ', 200)', bad ? C_.R : k >= 2 ? C_.Y : C_.G);
    const c = k >= 2 ? Math.round(SP.mix(cnt(3), cnt(b), e2)) : cnt(3);
    totT.textContent = c + ' parameters'; totT.setAttribute('fill', k >= 2 ? C_.Y : C_.G);
    subT.textContent = k >= 2 && b !== 3 ? (b > 3 ? '+' : '−') + Math.abs(cnt(b) - cnt(3)) + ' in the first Linear alone' : k ? '' : 'block_size 3, as in part B';
    S2_op(subT, k >= 2 ? at(2, 1) : 1);
    src.set(k === 1 ? ['Flatten'] : ['Linear 1']);
    const ch = S2_chk(n, 'c1');
    if (ownX || ownBs !== null) {
      src.textContent = 'your Xtr ' + (ownX || '?') + (ch ? ': ' + ch.p + ' of ' + ch.t + ' checks pass' : '');
      src.setAttribute('fill', ch && ch.p < ch.t ? C_.R : C_.G);
    } else S2_srcChk(src, n, 'c1', 'reference: words[:200], the last example of ' + (S2_D.name || 'diondre'));
  }
  function own() { ownBs = S2_int(n, 'c1', 'block_size'); ownX = S2_shape(n, 'c1', 'Xtr'); }
  const pl = S2_plays(P, frame, {1: [[1100, 0, 450], [1, 1]], 2: [[1200, 0, 300], [400, 1]]});
  S2_cycle(P, CTX.map(v => 'context ' + v), 0, i => {
    ci = i; pl.rest(Math.max(P.at, 2));
    P.say('block_size ' + B() + ': <em>' + 10 * B() + ' numbers</em> into one Linear, ' + cnt(B()) + ' parameters' + (B() === 8 ? '. The checks use 8.' : '.'));
  });
  own(); P.press(0); frame(0, S2_REST, 1);
  LIVE_UPD.push(() => { own(); pl.rest(); });
  return P.box;
};
UNLOCK['6:c1'] = {beats: [
  [/^block_size\s*=\s*(8|4\s*\*\s*2|2\s*\*\s*4)\s*$/m],
  [/\bLinear\(\s*(n_embd\s*\*\s*(block_size|8)|(block_size|8)\s*\*\s*n_embd|80)\s*,\s*(n_hidden|200)\b/]],
  show: ['block_size = 8', 'Linear(n_embd * block_size, n_hidden, bias=False),'],
  // check 2 (22097 parameters) blames the block_size line when the run's block_size is not 8
  get checks() { const b = S2_int(6, 'c1', 'block_size'); return [1, b !== null && b !== 8 ? 1 : 2, 2]; }};

// ---------- d1 · Pair up neighbours with even and odd slices (0:29:13) ----------
// Idea: take the even positions and the odd positions as two stacks and put them side by side on the last dimension:
// each output row holds a pair of neighbours, 0 with 1, 2 with 3. (4, 8, 10) becomes (4, 4, 20).
// Quote: "we are explicitly grabbing the even parts and the odd parts" (0:29:57).
// Picture: e[0], 8 rows of 10 numbers (one colour per position), with 3 ghost cards for the other examples. The even
// rows lift out (a ghost stays, M29), then the odd rows, then the odd stack slides against the even stack: 4 rows of 20.
// A click on an output row lights its two source rows. A button tries dim=1: 8 rows of 10, no pairs (M32).
// Moves: M29 (ghost), M31 (two moves read as one), M35 (one pair lit), M26 (::2 and 1::2 in the code and the stacks).
STEPVIS['6:d1'] = n => {
  const C_ = S2_C, E = S2_D.e0 || [];
  const P = stepPanel(['e[:, ::2, :]', 'e[:, 1::2, :]', 'torch.cat(…, dim=2)'], 'Click a row of explicit, or try dim=1.', k => pl.go(k));
  P.zero = true;
  const T = S2_T(P), src = S2_map(P, S2_FC, 'FlattenConsecutive');
  let d2 = true, sel = 0, ownSh = null;
  const H = S2_hd(P, 4);
  const heads = () => {
    S2_set(H.t[0], [['e = torch.randn(4, 8, 10)', C_.W], ['  # goal: (4, 4, 20)', C_.D]]);
    S2_set(H.t[1], [['e[:, ::2, :]', C_.Y], ['  # (4, 4, 10)', C_.D]]);
    S2_set(H.t[2], [['e[:, 1::2, :]', C_.Y], ['  # (4, 4, 10)', C_.D]]);
    S2_set(H.t[3], [['explicit = torch.cat([', C_.W], ['e[:, ::2, :]', C_.G], [', ', C_.W], ['e[:, 1::2, :]', C_.G], ['], ', C_.W], [d2 ? 'dim=2' : 'dim=1', d2 ? C_.Y : C_.R], [')', C_.W]]);
  };
  const SX = -5.9, ST = 2.45, CW = 0.28, RH = 0.5, OX = 0.75, RO = 0.6, GAP = 0.36;
  const op = (t, c) => 0.3 + 0.7 * Math.min(1, Math.abs(E[t * 10 + c] || 0.5) / 2.2);
  // the ghost cards of examples 1 to 3, behind e[0]
  [3, 2, 1].forEach(q => S2_rect(P, SX + 0.1 * q, ST + 0.1 * q, 10 * CW, 8 * RH, {fill: '#000', stroke: C_.K, 'stroke-width': 0.02}));
  const srcRows = [...Array(8)].map((_, t) => { const g = P.group(); [...Array(10)].map((_, c) => S2_rect(P, c * CW, 0, CW - 0.02, RH - 0.04, {fill: S2_CC[t], 'fill-opacity': op(t, c)}, g)); S2_tr(g, SX, ST - t * RH); return g; });
  [...Array(8)].forEach((_, t) => T(String(t), SX - 0.14, ST - t * RH - RH / 2 + 0.02, 24, S2_CC[t], 'end'));
  T('e[0] of (4, 8, 10)', SX, ST - 8 * RH - 0.32, 26, C_.G);
  const srcSel = [0, 1].map(() => S2_rect(P, SX - 0.03, ST, 10 * CW + 0.04, RH, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.03}));
  // the moving copies of the rows, each with its position number
  const mov = [...Array(8)].map((_, t) => { const g = P.group(); [...Array(10)].map((_, c) => S2_rect(P, c * CW, 0, CW - 0.02, RH - 0.04, {fill: S2_CC[t], 'fill-opacity': op(t, c)}, g)); const l = T(String(t), -0.08, -RH / 2 + 0.02, 24, S2_CC[t], 'end', g); return {g, l}; });
  const aT = T('', OX, ST + 0.34, 26, C_.G), bT = T('', OX + 10 * CW + GAP, ST + 0.34, 26, C_.G);
  const pairT = [...Array(8)].map(() => T('', 0, 0, 22, C_.G));
  const outSel = S2_rect(P, OX - 0.04, ST, 20 * CW + 0.08, RH + 0.04, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.035});
  const brA = S2_brace(P, {fs: 26}), brB = S2_brace(P, {fs: 26}), brJ = S2_brace(P, {fs: 26}), brV = S2_brace(P, {fs: 26, anchor: 'end', gap: 0.1});
  const viewT = T('', OX, -1, 26, C_.G);
  const srcHit = [...Array(8)].map((_, t) => { const r = S2_rect(P, SX - 0.35, ST - t * RH, 10 * CW + 0.35, RH, {fill: 'transparent'}); r.dataset.src = t; r.style.cursor = 'pointer'; return r; });
  const outHit = [...Array(8)].map((_, j) => { const r = S2_rect(P, OX, ST, 20 * CW, RO, {fill: 'transparent'}); r.dataset.out = j; r.style.cursor = 'pointer'; return r; });
  // where row t of e[0] ends: [x, top] at the end of beat 1 (evens), 2 (odds) and 3 (joined)
  const home = t => [SX, ST - t * RH];
  const outRow = t => d2 ? Math.floor(t / 2) : (t % 2 ? 4 + (t - 1) / 2 : t / 2);
  const parked = t => t % 2 === 0 ? [OX, ST - Math.floor(t / 2) * RO] : [OX + 10 * CW + GAP, ST - Math.floor(t / 2) * RO];
  const joined = t => t % 2 === 0 || !d2 ? [OX, ST - outRow(t) * RO] : [OX + 10 * CW, ST - outRow(t) * RO];
  function frame(k, mv, t) {
    const at = S2_A(k, mv, t);
    heads(); S2_head(H.g, k, mv, t);
    const j = at(3, 0), lab = at(3, 1), lift = (ev, q) => at(ev ? 1 : 2, 0, [0.04 + 0.16 * q, 0.5 + 0.16 * q]);
    for (let r = 0; r < 8; r++) {
      const ev = r % 2 === 0, e = lift(ev, Math.floor(r / 2));
      const p = j > 0 ? SP.mixG(parked(r), joined(r), j) : SP.mixG(home(r), parked(r), e);
      S2_tr(mov[r].g, p[0], p[1]); S2_op(mov[r].g, e > 0 || k >= 3 ? 1 : 0);
      S2_op(mov[r].l, 1 - j);
      S2_op(srcRows[r], e > 0 ? SP.mix(1, 0.45, e) : 1);
      const pj = outRow(r), pt = pairT[r];
      pt.textContent = d2 ? (ev ? r + '+' + (r + 1) : '') : String(r);
      S2_mv(pt, OX + (d2 ? 20 : 10) * CW + 0.1, ST - pj * RO - RH / 2 + 0.02);
      pt.setAttribute('fill', d2 ? C_.G : C_.R); S2_op(pt, lab);
    }
    aT.textContent = k >= 3 ? 'explicit' : 'e[:, ::2, :]'; S2_op(aT, k >= 3 ? lab : at(1, 1));
    bT.textContent = 'e[:, 1::2, :]'; S2_op(bT, k >= 3 ? 1 - j : at(2, 1));
    aT.setAttribute('fill', k === 1 || k >= 3 ? C_.Y : C_.G); bT.setAttribute('fill', k === 2 ? C_.Y : C_.G);
    // the braces: the shape of each stack, then the shape of explicit
    const nr = k >= 3 && !d2 ? 8 : 4, bot = ST - (nr - 1) * RO - RH + 0.04, by = bot - 0.1;
    brA.set(OX, ST - 3 * RO - RH - 0.06, OX + 10 * CW - 0.02, ST - 3 * RO - RH - 0.06, '10', C_.G); brA.op(k >= 3 ? 1 - j : at(1, 1));
    brB.set(OX + 10 * CW + GAP, ST - 3 * RO - RH - 0.06, OX + 20 * CW + GAP - 0.02, ST - 3 * RO - RH - 0.06, '10', C_.G); brB.op(k >= 3 ? 1 - j : at(2, 1));
    brJ.set(OX, by, OX + (d2 ? 20 : 10) * CW - 0.02, by, d2 ? '20' : '10', d2 ? C_.Y : C_.R); brJ.op(lab);
    brV.set(OX - 0.3, ST + 0.02, OX - 0.3, bot, String(nr), k >= 3 ? (d2 ? C_.Y : C_.R) : C_.G); brV.op(k >= 3 ? 1 : at(1, 1));
    // the pair in focus: output row sel and its source rows
    const rows = d2 ? [2 * sel, 2 * sel + 1] : [sel < 4 ? 2 * sel : 2 * (sel - 4) + 1];
    srcSel.forEach((r, i) => { const t2 = rows[i]; S2_op(r, t2 === undefined || k < 3 ? 0 : lab); if (t2 !== undefined) r.setAttribute('y', -(ST - t2 * RH)); });
    S2_op(outSel, lab); S2_box(outSel, OX - 0.04, ST - sel * RO + 0.02, (d2 ? 20 : 10) * CW + 0.04, RH);
    outHit.forEach((r, q) => { S2_box(r, OX, ST - q * RO + 0.07, (d2 ? 20 : 10) * CW, RO); r.style.display = k >= 3 && (d2 ? q < 4 : true) ? '' : 'none'; });
    srcHit.forEach(r => { r.style.display = k >= 3 ? '' : 'none'; });
    viewT.textContent = k >= 3 ? (d2 ? '== e.view(4, 4, 20): the same numbers' : 'dim=1 stacks evens over odds: no pairs') : '';
    S2_mv(viewT, OX - 0.3, d2 ? -0.95 : by - 0.95);
    viewT.setAttribute('fill', d2 ? C_.G : C_.R); S2_op(viewT, lab);
    if (ownSh) { const ok = ownSh === '(4, 4, 20)'; src.textContent = 'your explicit ' + ownSh + (ok ? '' : ', not (4, 4, 20)'); src.setAttribute('fill', ok ? C_.G : C_.R); }
    else S2_srcChk(src, n, 'd1', 'reference: e[0] of seed 42');
  }
  function own() { ownSh = S2_shape(n, 'd1', 'explicit'); }
  const pl = S2_plays(P, frame, {1: [[1300, 0, 300], [400, 1]], 2: [[1300, 0, 300], [400, 1]], 3: [[1100, 0, 450], [500, 1]]});
  P.svg.addEventListener('click', ev => {
    const d = ev.target.dataset || {};
    if (d.out !== undefined) sel = +d.out;
    else if (d.src !== undefined) sel = d2 ? Math.floor(d.src / 2) : (d.src % 2 ? 4 + (d.src - 1) / 2 : d.src / 2);
    else return;
    pl.rest(Math.max(P.at, 3));
    P.say(d2 ? 'explicit[0, ' + sel + '] = rows <em>' + 2 * sel + ' and ' + (2 * sel + 1) + '</em> of e[0], side by side.' : 'explicit[0, ' + sel + '] = row ' + (sel < 4 ? 2 * sel : 2 * (sel - 4) + 1) + ' alone.');
  });
  S2_cycle(P, ['dim=2', 'dim=1'], 0, i => {
    d2 = !i; if (!d2 && sel > 7) sel = 0; if (d2 && sel > 3) sel = 0; pl.rest(3);
    P.say(d2 ? 'dim=2: each row grows to 20, <em>(4, 4, 20)</em>. The checks use this.' : 'dim=1: 8 rows of 10, <em>(4, 8, 10)</em>. The evens sit over the odds.');
  });
  own(); P.press(0); frame(0, S2_REST, 1);
  LIVE_UPD.push(() => { own(); pl.rest(); });
  return P.box;
};
UNLOCK['6:d1'] = {beats: [
  [/\be\s*\[\s*:\s*,\s*0?\s*:\s*:\s*2\s*[\],]/],
  [/\be\s*\[\s*:\s*,\s*1\s*:\s*:\s*2\s*[\],]/],
  [/\bexplicit\s*=\s*torch\s*\.\s*(cat|concat|concatenate)\([^\n]*(dim\s*=\s*(2|-1)\s*\)|,\s*(2|-1)\s*\))\s*$/m,
   /\bexplicit\s*=\s*e\s*\.\s*(view|reshape)\(\s*\(?\s*4\s*,\s*4\s*,\s*20\s*\)?\s*\)/]],
  show: ['e[:, ::2, :]', 'e[:, 1::2, :]', 'explicit = torch.cat([e[:, ::2, :], e[:, 1::2, :]], dim=2)'], checks: [3, 3]};

// ---------- d2 · FlattenConsecutive: fuse n neighbours (0:32:21) ----------
// Idea: the view of d1 works for any group size n: read B, T and C, then the positions shrink to T//n and each vector
// grows to C*n. Only the view changes.
// Quote: "flattens only some n consecutive elements and puts them into the last dimension" (0:32:09).
// Picture: e[0] as a grid of T rows of C numbers (one colour per position), 3 ghost cards for B. Beat 1 names the three
// edges B, T, C. Beat 2 puts a bracket on each group of n rows; each group slides into one longer row. The old grid stays
// as a ghost (M29). A button sets n to 2, 4, 8 or 1: (4, 4, 20), (4, 2, 40), (4, 1, 80), (4, 8, 10).
// Moves: M29 (ghost), M28 (n redraws the grid), M26 (T blue and C orange in the code, the edges and the tag).
STEPVIS['6:d2'] = n => {
  const C_ = S2_C, E = S2_D.e0 || [], NS = [2, 4, 8, 1];
  const P = stepPanel(['B, T, C = x.shape', 'x.view(B, T//self.n, C*self.n)'], 'Change the group size n.', k => pl.go(k));
  P.zero = true;
  const T_ = S2_T(P), src = S2_map(P, S2_FC, 'FlattenConsecutive');
  let ni = 0;
  const N = () => NS[ni];
  const H = S2_hd(P, 3);
  const heads = () => {
    S2_set(H.t[0], [['x', C_.W], ['  # (4, 8, 10)', C_.D]]);
    S2_set(H.t[1], [['B', C_.G], [', ', C_.W], ['T', C_.B], [', ', C_.W], ['C', C_.O], [' = x.shape', C_.W], ['  # 4, 8, 10', C_.D]]);
    S2_set(H.t[2], [['x = x.view(B, ', C_.W], ['T//self.n', C_.B], [', ', C_.W], ['C*self.n', C_.O], [')', C_.W], ['  # (4, ' + 8 / N() + ', ' + 10 * N() + ')', C_.D]]);
  };
  // the old grid stays where it is, dimmed; the new rows land to its right. A long row gets thinner cells, so that n=8 still fits.
  const GX = -5.65, GT = 2.3, CW = 0.28, RH = 0.42, FX = -0.55, FW = 7.35, D = 0.1;
  const op = (t, c) => 0.3 + 0.7 * Math.min(1, Math.abs(E[t * 10 + c] || 0.5) / 2.2);
  const old = P.group();
  [3, 2, 1].forEach(q => S2_rect(P, GX + D * q, GT + D * q, 10 * CW, 8 * RH, {fill: '#000', stroke: C_.K, 'stroke-width': 0.02}, old));
  [...Array(8)].forEach((_, t) => { const g = P.el('g', {}, old); [...Array(10)].forEach((_, c) => S2_rect(P, c * CW, 0, CW - 0.02, RH - 0.04, {fill: S2_CC[t], 'fill-opacity': op(t, c)}, g)); S2_tr(g, GX, GT - t * RH); });
  const brB = S2_brace(P, {fs: 26, anchor: 'end', depth: 0.1, gap: 0.12, color: C_.G});
  const brT = S2_brace(P, {fs: 26, anchor: 'end', gap: 0.1, color: C_.B}), brC = S2_brace(P, {fs: 26, color: C_.O});
  const brk = [...Array(8)].map(() => P.el('path', {fill: 'none', stroke: C_.Y, 'stroke-width': 0.03}));
  const cards = [3, 2, 1].map(q => ({q, r: S2_rect(P, 0, 0, 0, 0, {fill: '#000', stroke: C_.K, 'stroke-width': 0.02})}));
  const rows = [...Array(8)].map((_, t) => { const g = P.group(), cs = [...Array(10)].map((_, c) => S2_rect(P, 0, 0, 0, RH - 0.04, {fill: S2_CC[t], 'fill-opacity': op(t, c)}, g)); return {g, cs}; });
  const brT2 = S2_brace(P, {fs: 26, anchor: 'end', gap: 0.1, color: C_.B}), brC2 = S2_brace(P, {fs: 26, color: C_.O});
  const tagT = T_('', GX - 0.9, -2.42, 44, C_.G), oldT = T_('', GX - 0.9, -3.12, 28, C_.G);
  function frame(k, mv, t) {
    const at = S2_A(k, mv, t), m = N(), b = at(2, 0), e = at(2, 1), lab = at(2, 2);
    heads(); S2_head(H.g, k, mv, t);
    const T2 = 8 / m, C2 = 10 * m, cwF = Math.min(CW, FW / C2), cw = SP.mix(CW, cwF, e);
    SP.fade(old, k >= 2 ? SP.mix(1, 0.4, e) : 1);
    rows.forEach(({g, cs}, r) => {
      const Ap = [GX, GT - r * RH], Bp = [FX + (r % m) * 10 * cwF, GT - Math.floor(r / m) * RH], p = SP.mixG(Ap, Bp, e);
      S2_tr(g, p[0], p[1]); S2_op(g, k >= 2 && mv >= 1 ? 1 : 0);
      cs.forEach((x, c) => { x.setAttribute('x', c * cw); x.setAttribute('width', Math.max(cw - (cw < 0.15 ? 0.008 : 0.02), 0.01)); });
    });
    // a bracket on each group of n rows, right of the old grid: it stays, as the link to the new rows
    brk.forEach((p, q) => {
      const on = q < T2 && m > 1, top = GT - q * m * RH - 0.01, bot = top - m * RH + 0.06, x = GX + 10 * CW + 0.42;
      p.setAttribute('d', 'M' + (x - 0.07) + ' ' + (-top) + 'H' + x + 'V' + (-bot) + 'H' + (x - 0.07));
      S2_op(p, on && k >= 2 ? b : 0);
    });
    // the three edges of the old grid: B on the ghost cards, T down the left, C under it
    brB.set(GX + 3 * D - 0.03, GT + 3 * D + 0.03, GX - 0.03, GT + 0.03, 'B = 4'); brB.op(at(1, 0));
    brT.set(GX - 0.1, GT, GX - 0.1, GT - 8 * RH + 0.04, 'T = 8'); brT.op(at(1, 1));
    brC.set(GX, GT - 8 * RH - 0.04, GX + 10 * CW - 0.02, GT - 8 * RH - 0.04, 'C = 10'); brC.op(at(1, 2));
    // the new rows: their cards and edges
    const tt = SP.mix(8, T2, e), cc = SP.mix(10, C2, e), wide = cc * cw, nx = SP.mix(GX, FX, e);
    cards.forEach(c => { S2_box(c.r, nx + D * c.q, GT + D * c.q, wide, tt * RH); S2_op(c.r, k >= 2 && mv >= 1 ? 1 : 0); });
    const bot2 = GT - T2 * RH + 0.04;
    brT2.set(FX - 0.1, GT, FX - 0.1, bot2, m > 1 ? 'T//n = ' + T2 : 'T = 8'); brT2.op(lab);
    brC2.set(FX, bot2 - 0.08, FX + C2 * cwF - 0.02, bot2 - 0.08, m > 1 ? 'C*n = ' + C2 : 'C = 10'); brC2.op(lab);
    const after = k >= 2 && lab > 0;
    S2_set(tagT, after ? [['(4, ', C_.G], [String(T2), C_.B], [', ', C_.G], [String(C2), C_.O], [')', C_.G]] : [['(4, ', C_.G], ['8', C_.B], [', ', C_.G], ['10', C_.O], [')', C_.G]]);
    S2_op(tagT, k ? 1 : 0.5);
    oldT.textContent = k >= 2 && m > 1 ? 'same 80 numbers' : ''; S2_op(oldT, lab);
    S2_srcChk(src, n, 'd2', 'reference: e[0] of d1, seed 42', ': (4, 4, 20)');
  }
  const pl = S2_plays(P, frame, {1: [[400, 0, 300], [400, 1, 300], [400, 2]], 2: [[500, 0, 450], [1200, 1, 300], [500, 2]]},
    k => { if (k === 2) P.say('T ÷ ' + N() + ', C × ' + N() + ': <em>(4, ' + 8 / N() + ', ' + 10 * N() + ')</em>. Was (4, 8, 10).'); });
  S2_cycle(P, NS.map(v => 'n=' + v), 0, i => {
    ni = i; pl.rest(Math.max(P.at, 2));
    const m = N();
    P.say('n=' + m + ': <em>(4, ' + 8 / m + ', ' + 10 * m + ')</em>' + (m === 2 ? '. The checks use 2.' : m === 8 ? ': one position left, d3 squeezes it.' : m === 1 ? ': nothing to fuse.' : '.'));
  });
  P.press(0); frame(0, S2_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['6:d2'] = {beats: [
  [/^B\s*,\s*T\s*,\s*C\s*=\s*x\s*\.\s*(shape|size\(\s*\))\s*$/m],
  [/^x\s*=\s*x\s*\.\s*(view|reshape)\(\s*\(?\s*B\s*,\s*(T\s*\/\/\s*self\s*\.\s*n|int\(\s*T\s*\/\s*self\s*\.\s*n\s*\)|-1)\s*,\s*(C\s*\*\s*self\s*\.\s*n|self\s*\.\s*n\s*\*\s*C)\s*\)?\s*\)/m]],
  show: ['B, T, C = x.shape', 'x = x.view(B, T//self.n, C*self.n)'], checks: [2, 2]};

// ---------- d3 · Squeeze out a dimension of size 1 (0:33:25) ----------
// Idea: when one group covers all positions, one position is left: (B, 1, C). That 1 is a spurious dimension; squeeze
// it out, and only that one, so the next Linear gets a plain 2-D table.
// Quote: "it's kind of like a spurious dimension" (0:33:37).
// Picture: the block (4, 1, 80) as 4 cards in depth, each a single row of 80 (8 coloured parts, one per position).
// Beat 1 lights the edge of size 1 and tests it. Beat 2: the cards fall into a flat 4 x 80 table, the 1 vanishes, and
// the table goes to the last Linear. A button picks the input: n=8 on (4, 8, 10), n=2 on (4, 2, 68) (the two checks),
// or n=2 on (4, 8, 10), where the test is False and nothing moves.
// Moves: M35 (the size-1 edge lit), M32 (a case where the if does not fire), M26.
STEPVIS['6:d3'] = n => {
  const C_ = S2_C;
  const CASES = [{lab: 'n=8 on (4, 8, 10)', T: 1, C: 80, seg: 8}, {lab: 'n=2 on (4, 2, 68)', T: 1, C: 136, seg: 2}, {lab: 'n=2 on (4, 8, 10)', T: 4, C: 20, seg: 2}];
  const P = stepPanel(['if x.shape[1] == 1:', 'x = x.squeeze(1)'], 'Change the input.', k => pl.go(k));
  P.zero = true;
  const T = S2_T(P), src = S2_map(P, S2_FC, 'FlattenConsecutive');
  let ci = 0;
  const K = () => CASES[ci], fires = () => K().T === 1;
  const H = S2_hd(P, 3);
  const heads = () => {
    const c = K(), sh = '(4, ' + c.T + ', ' + c.C + ')';
    S2_set(H.t[0], [['x = x.view(B, T//self.n, C*self.n)', C_.W], ['  # ' + sh, C_.D]]);
    S2_set(H.t[1], [['if x.shape[1] == 1:', C_.Y], ['  # ' + sh, C_.D]]);
    S2_set(H.t[2], [['x = x.squeeze(1)', fires() ? C_.Y : C_.D], ['  # ' + (fires() ? '(4, ' + c.C + ')' : sh), C_.D]]);
  };
  const CWd = 6.4, FX = -3.1, FT = 0.85, RH = 0.4, DX = 0.38, DY = 0.3, TY = 0.35, TR = 0.52;
  // 4 cards (one per example), back to front; each holds T rows of seg coloured parts
  const cards = [3, 2, 1, 0].map(q => {
    const g = P.group(), bg = S2_rect(P, 0, 0, CWd, RH, {fill: '#000', stroke: C_.K, 'stroke-width': 0.02}, g);
    const parts = [...Array(4)].map(() => [...Array(8)].map(() => S2_rect(P, 0, 0, 0, RH - 0.05, {}, g)));
    return {q, g, bg, parts};
  }).reverse();
  const oneT = T('1', FX - 0.22, FT - RH / 2, 30, C_.G, 'end');
  const ring = P.el('circle', {r: 0.24, fill: 'none', stroke: C_.Y, 'stroke-width': 0.03});
  const testT = T('', FX - 0.72, FT - RH / 2, 32, C_.Y, 'end');
  const brB = S2_brace(P, {fs: 28, anchor: 'end', gap: 0.12, color: C_.G}), brC = S2_brace(P, {fs: 28, color: C_.O});
  const LX = 4.4, LW = 1.75, LCY = TY - 1.5 * TR - RH / 2 + 0.02;
  const lin = S2_brick(P, LX, LCY, LW, 0.66, 'Linear', 30);
  const arr = S2_arrow(P, FX + CWd + 0.15, LCY, LX - 0.08, LCY, C_.Y);
  function frame(k, mv, t) {
    const at = S2_A(k, mv, t), c = K(), f = fires(), e = f ? at(2, 0) : 0, lt = at(1, 0);
    heads(); S2_head(H.g, k, mv, t);
    const ch = c.T * RH;
    cards.forEach(cd => {
      const A = [FX + cd.q * DX, FT + cd.q * DY], Bp = [FX, TY - cd.q * TR], p = SP.mixG(A, Bp, e);
      S2_tr(cd.g, p[0], p[1]);
      S2_box(cd.bg, 0, 0, CWd, ch);
      cd.parts.forEach((row, r) => row.forEach((x, s) => {
        const on = r < c.T && s < c.seg, w = CWd / c.seg;
        S2_box(x, s * w + 0.02, -r * RH - 0.025, w - 0.04, on ? RH - 0.05 : 0);
        if (on) {
          // a part's colour is the position it came from: n=8 fuses 8 positions, n=2 fuses 2
          const pos = c.seg === 8 ? s : c.T === 4 ? 2 * r + s : s;
          x.setAttribute('fill', S2_CC[pos]); x.setAttribute('fill-opacity', cd.q ? SP.mix(0.35, 0.8, e) : 0.8);
        }
      }));
    });
    // the edge of size 1: lit in beat 1, gone after beat 2
    oneT.textContent = String(c.T); S2_mv(oneT, FX - 0.22, FT - ch / 2);
    oneT.setAttribute('fill', k >= 1 ? (f ? C_.Y : C_.R) : C_.G); S2_op(oneT, 1 - e);
    ring.setAttribute('cx', FX - 0.3); ring.setAttribute('cy', -(FT - ch / 2)); ring.setAttribute('stroke', f ? C_.Y : C_.R);
    S2_op(ring, k === 1 ? lt : k >= 2 ? 1 - e : 0);
    // the test stays on screen, dimmed once the squeeze has run
    testT.textContent = c.T + ' == 1: ' + (f ? 'True' : 'False'); testT.setAttribute('fill', f ? C_.Y : C_.R); S2_mv(testT, FX - 0.72, FT - ch / 2);
    S2_op(testT, k ? lt * SP.mix(1, 0.35, e) : 0);
    // the two other edges: the 4 runs along the cards, then down the table; the width stays
    const b0 = SP.mixG([FX + 3 * DX, FT + 3 * DY + 0.04], [FX - 0.1, TY], e), b1 = SP.mixG([FX - 0.02, FT + 0.04], [FX - 0.1, TY - 3 * TR - RH + 0.05], e);
    brB.set(b0[0], b0[1], b1[0], b1[1], '4');
    const yb = SP.mix(FT - ch - 0.08, TY - 3 * TR - RH - 0.03, e);
    brC.set(FX, yb, FX + CWd, yb, String(c.C));
    const lo = f ? at(2, 1) : 0;
    S2_op(lin.g, lo); S2_op(arr, lo); S2_lit(lin, C_.Y);
    src.set(k >= 2 && f ? ['Linear'] : ['FlattenConsecutive']);
    S2_srcChk(src, n, 'd3', 'reference: the two inputs of the checks', ': (4, 80) and (4, 136)');
  }
  const pl = S2_plays(P, frame, {1: [[800, 0]], 2: [[1200, 0, 450], [500, 1]]});
  S2_cycle(P, CASES.map(c => c.lab), 0, i => {
    ci = i; pl.rest(Math.max(P.at, 2));
    const c = K();
    P.say(c.lab + ': <em>(4, ' + c.T + ', ' + c.C + ')</em>' + (fires() ? ' becomes <em>(4, ' + c.C + ')</em>.' : '. Dimension 1 is 4, so the if skips the squeeze.'));
  });
  P.press(0); frame(0, S2_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['6:d3'] = {beats: [
  [/^if\s+(x\s*\.\s*(shape\s*\[\s*1\s*\]|size\(\s*1\s*\)|size\(\s*\)\s*\[\s*1\s*\])|T\s*\/\/\s*self\s*\.\s*n)\s*==\s*1\s*:/m],
  [/(^|:)\s*x\s*=\s*(x\s*\.\s*squeeze\(\s*(dim\s*=\s*)?1?\s*\)|torch\s*\.\s*squeeze\(\s*x\s*(,\s*(dim\s*=\s*)?1\s*)?\)|x\s*\[\s*:\s*,\s*0\s*(,\s*:\s*)?\]|x\s*\.\s*(view|reshape)\(\s*B\s*,\s*-?\w*\s*\))/m]],
  show: ['if x.shape[1] == 1:', 'x = x.squeeze(1)'], checks: [2, 2, 2]};

// ---------- d4 · The tree: three levels of 2 (0:35:33) ----------
// Idea: fuse the context slowly. Each level joins two neighbours, mixes them with a Linear, normalises and squashes;
// after three levels the 8 characters are one vector. This is the WaveNet tree.
// Quote: "at each level we want to fuse only two consecutive elements" (0:19:22).
// Picture: the 8 characters of '.diondre' as leaves; each typed level adds a row of nodes, and a yellow wave runs up its
// edges (M24). The shape of x is on the right of each level, the parameters of the level on the left, the total on top.
// A button sets the group sizes: {2, 2, 2} (the checks), {4, 2}, or {8} (one level: the flat net of part C).
// Moves: M24 (a wave up the new level), M35 (the other levels dim), M28 (the group sizes redraw the tree and the count).
STEPVIS['6:d4'] = n => {
  const C_ = S2_C, CFG = [[2, 2, 2], [4, 2], [8]], NH = 68, NE = 10;
  const P = stepPanel(['level 1: n_embd * 2', 'level 2: n_hidden*2', 'level 3: n_hidden*2'], 'Change the group sizes.', k => { pl.go(k); P.say(null); });
  P.zero = true;
  const T = S2_T(P), src = S2_map(P, S2_LEVELS, 'Embedding');
  let gi = 0;
  const G = () => CFG[gi];
  const H = S2_hd(P, 4);
  const heads = () => {
    S2_set(H.t[0], [['Embedding(vocab_size, n_embd),', C_.W], ['  # (4, 8, 10)', C_.D]]);
    S2_set(H.t[1], [['FlattenConsecutive(2), Linear(', C_.W], ['n_embd * 2', C_.Y], [', n_hidden, …)', C_.W]]);
    S2_set(H.t[2], [['FlattenConsecutive(2), Linear(', C_.W], ['n_hidden*2', C_.Y], [', n_hidden, …)', C_.W]]);
    S2_set(H.t[3], [['FlattenConsecutive(2), Linear(', C_.W], ['n_hidden*2', C_.Y], [', n_hidden, …)', C_.W]]);
  };
  const ctx = S2_ctx(8), XL = p => -3.85 + p * 1.1, LY = -3.1, DYL = 1.2;
  ctx.forEach((ch, p) => {
    S2_rect(P, XL(p) - 0.3, LY + 0.24, 0.6, 0.48, {rx: 0.05, fill: '#111', stroke: S2_CC[p], 'stroke-width': 0.025});
    T(ch, XL(p), LY, 28, S2_CC[p], 'middle');
  });
  const edgeG = P.group(), nodeG = P.group();
  const lvT = [...Array(4)].map(() => T('', 6.81, 0, 26, C_.G, 'end'));
  const cnT = [...Array(4)].map(() => T('', -6.66, 0, 26, C_.B));
  T('(4, 8, 10)', 6.81, LY, 26, C_.G, 'end');
  T('+270', -6.66, LY, 26, C_.B);
  const outB = S2_rect(P, -0.5, 0, 1.0, 0.42, {rx: 0.05, fill: '#111', stroke: C_.D, 'stroke-width': 0.025});
  const outT = T('27 logits', 0, 0, 24, C_.G, 'middle');
  const totT = T('', -6.66, 2.55, 36, C_.Y);
  let built = -1, lv = [];
  // the tree of the group sizes: levels of nodes [{x, kids: [x...]}] over the leaves
  function build() {
    if (built === gi) return; built = gi;
    edgeG.textContent = ''; nodeG.textContent = '';
    let xs = ctx.map((_, p) => XL(p));
    lv = G().map((m, l) => {
      const y = LY + (l + 1) * DYL, nodes = [];
      for (let q = 0; q < xs.length / m; q++) {
        const kids = xs.slice(q * m, q * m + m), x = kids.reduce((a, b) => a + b, 0) / m;
        const y0 = y - DYL + (l ? 0.17 : 0.25), edges = kids.map(kx => S2_ln(P, kx, y0, x, y - 0.17, {stroke: C_.D, 'stroke-width': 0.025}, edgeG));
        const dot = P.el('circle', {cx: x, cy: -y, r: 0.17, fill: '#111', stroke: C_.D, 'stroke-width': 0.03}, nodeG);
        nodes.push({x, y, y0, kids, edges, dot});
      }
      xs = nodes.map(d => d.x);
      return nodes;
    });
  }
  function frame(k, mv, t) {
    build(); heads(); S2_head(H.g, k, mv, t);
    const g = G(), L = g.length, def = gi === 0, at = S2_A(k, mv, t);
    const showN = def ? k : k ? L : 0;
    let tot = 270, Tn = 8, C = NE;
    lv.forEach((nodes, l) => {
      const on = l < showN, cur = def ? l + 1 === k : k > 0, e = def ? at(l + 1, 0) : (k ? 1 : 0), lab = def ? at(l + 1, 1) : (k ? 1 : 0);
      nodes.forEach(d => {
        d.edges.forEach((ln, j) => {
          const kx = d.kids[j], x2 = SP.mix(kx, d.x, on ? e : 0), y2 = SP.mix(d.y0, d.y - 0.17, on ? e : 0);
          S2_lnTo(ln, kx, d.y0, x2, y2);
          ln.setAttribute('stroke', cur && on ? C_.Y : C_.D); S2_op(ln, on ? 1 : 0);
        });
        d.dot.setAttribute('stroke', cur && on ? C_.Y : C_.B); S2_op(d.dot, on ? lab : 0);
      });
      const m = g[l], fin = C * m, pc = fin * NH + 2 * NH;
      Tn = Tn / m; C = NH;
      lvT[l].textContent = Tn > 1 ? '(4, ' + Tn + ', ' + NH + ')' : '(4, ' + NH + ')';
      S2_mv(lvT[l], 6.81, LY + (l + 1) * DYL); lvT[l].setAttribute('fill', cur && on ? C_.Y : C_.G);
      S2_op(lvT[l], on ? lab : 0);
      cnT[l].textContent = '+' + pc; S2_mv(cnT[l], -6.66, LY + (l + 1) * DYL); S2_op(cnT[l], on ? lab : 0);
      if (on) tot += pc;
    });
    for (let l = L; l < 4; l++) { S2_op(lvT[l], 0); S2_op(cnT[l], 0); }
    const done = showN >= L, oy = LY + (L + 1) * DYL - 0.2, ox = lv[L - 1][0].x, oo = done ? (def ? at(L, 1) : 1) : 0;
    S2_box(outB, ox - 0.8, oy + 0.21, 1.6, 0.42); S2_mv(outT, ox, oy);
    S2_op(outB, oo); S2_op(outT, oo);
    lvT[3].textContent = '(4, 27)'; S2_mv(lvT[3], 6.81, oy); S2_op(lvT[3], oo); lvT[3].setAttribute('fill', C_.G);
    cnT[3].textContent = '+1863'; S2_mv(cnT[3], -6.66, oy); S2_op(cnT[3], oo);
    if (done) tot += 1863;
    totT.textContent = tot + ' parameters';
    totT.setAttribute('fill', done ? C_.Y : C_.G);
    src.set(def ? [['Embedding', 'level 1', 'level 2', 'level 3'][Math.min(k, 3)]] : k ? g.map((_, l) => 'level ' + (l + 1)) : ['Embedding']);
    S2_srcChk(src, n, 'd4', 'reference: n_embd 10, n_hidden 68', ': 22397 parameters');
  }
  const wave = [[1000, 0, 300], [450, 1]];
  const pl = S2_plays(P, frame, {1: wave, 2: wave, 3: wave});
  S2_cycle(P, CFG.map(c => '{' + c.join(', ') + '}'), 0, i => {
    gi = i; pl.rest(Math.max(P.at, 3));
    P.say(i === 0 ? '{2, 2, 2}: three levels, <em>22397</em> parameters. The checks use this.' : i === 1 ? '{4, 2}: fuse 4, then 2. <em>14373</em> parameters.' : '{8}: one level fuses all 8, the flat net of part C. <em>7709</em> parameters.');
  });
  P.press(0); frame(0, S2_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
const S2_LV1 = 'FlattenConsecutive\\(\\s*2\\s*\\)\\s*,\\s*Linear\\(\\s*(n_embd\\s*\\*\\s*2|2\\s*\\*\\s*n_embd|20)\\s*,\\s*(n_hidden|68)\\b';
const S2_LVH = 'FlattenConsecutive\\(\\s*2\\s*\\)\\s*,\\s*Linear\\(\\s*(n_hidden\\s*\\*\\s*2|2\\s*\\*\\s*n_hidden|136)\\s*,\\s*(n_hidden|68)\\b';
UNLOCK['6:d4'] = {beats: [[new RegExp(S2_LV1)], [new RegExp(S2_LVH)], [new RegExp(S2_LVH + '[\\s\\S]*' + S2_LVH)]],
  show: ['FlattenConsecutive(2), Linear(n_embd * 2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),',
    'FlattenConsecutive(2), Linear(n_hidden*2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),',
    'FlattenConsecutive(2), Linear(n_hidden*2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),'], checks: [3, 3, 2]};

// ---------- e1 · BatchNorm1d: treat dims 0 and 1 as batch (0:42:58) ----------
// Idea: BatchNorm needs one mean per channel. With (batch, position, channel) input, a mean over dim 0 alone gives one
// mean per position and channel; a mean over dims (0, 1) gives one mean per channel, from all batch and position cells.
// Quote: "treat this four as a batch Dimension just like the zeroth dimension" (0:41:15).
// Picture: a toy block, 4 samples x 4 positions x 3 channels, one panel per channel. Beat 1 (2-D input): one column per
// channel, 4 cells make one mean. Beat 2 (3-D input): the panels widen to 4 positions; first the old bug, 4 red means per
// channel, then they merge into 1 yellow mean of 16 cells. A click on a cell lights the cells of its mean (M35). A button
// shows the bug, dim = 0, on the 3-D input (M32).
// Moves: M35 (one group lit, the rest dim), M32 (dim = 0 against (0, 1)), M26 (dim yellow in the code and the means).
STEPVIS['6:e1'] = n => {
  const C_ = S2_C, CH = [S2_CC[0], S2_C.O, S2_CC[2]];
  const P = stepPanel(['dim = 0', 'dim = (0, 1)'], 'Click a cell, or show the bug.', k => pl.go(k));
  P.zero = true;
  const T = S2_T(P), src = S2_map(P, S2_FC, 'BatchNorm1d');
  let fix = true, sel = [0, 0, 0];
  const V = (b, p, c) => ((b * 5 + p * 3 + c * 7 + b * p) % 9) - 2;   // toy numbers, small integers
  const H = S2_hd(P, 3);
  const heads = () => {
    S2_set(H.t[0], [['x', C_.W], ['  # (4, 3)', C_.D]]);
    S2_set(H.t[1], [['if x.ndim == 2: ', C_.W], ['dim = 0', C_.Y], ['  # (32, 68)', C_.D]]);
    S2_set(H.t[2], [['elif x.ndim == 3: ', C_.W], [fix ? 'dim = (0, 1)' : 'dim = 0', fix ? C_.Y : C_.R], ['  # (32, 4, 68)', C_.D]]);
  };
  const PX = [-5.25, -1.1, 3.05], PT = 2.3, CS = 0.7, RS = 0.55;
  CH.forEach((col, c) => T('channel ' + c, PX[c], PT + 0.32, 26, col));
  const brBatch = S2_brace(P, {fs: 26, anchor: 'end', gap: 0.1, color: C_.G});
  brBatch.set(PX[0] - 0.1, PT, PX[0] - 0.1, PT - 4 * RS + 0.04, 'batch');
  const brPos = S2_brace(P, {fs: 26, color: C_.G});
  brPos.set(PX[0], PT - 4 * RS - 0.05, PX[0] + 4 * CS - 0.05, PT - 4 * RS - 0.05, 'position');
  const cells = [0, 1, 2].map(c => [0, 1, 2, 3].map(b => [0, 1, 2, 3].map(p => {
    const g = P.group(), r = S2_rect(P, 0, 0, CS - 0.05, RS - 0.04, {fill: CH[c], 'fill-opacity': 0.12, stroke: C_.K, 'stroke-width': 0.02}, g), v = V(b, p, c);
    const t = T(SP.sgn(v, 0), (CS - 0.05) / 2, -(RS - 0.04) / 2 + 0.01, 30, SP.vc(v, 5), 'middle', g);
    t.style.pointerEvents = 'none'; r.dataset.cell = c + ',' + b + ',' + p; r.style.cursor = 'pointer';
    return {g, r, t};
  })));
  // the mean chips: 4 per channel (one per position) and 1 per channel
  const MY = -0.85, chip = w => { const g = P.group(); const r = S2_rect(P, -w / 2, 0.23, w, 0.46, {rx: 0.05, fill: '#111', stroke: C_.Y, 'stroke-width': 0.03}, g); const t = T('', 0, 0, 26, C_.Y, 'middle', g); return {g, r, t}; };
  const pc = [0, 1, 2].map(() => [0, 1, 2, 3].map(() => chip(CS - 0.06)));
  const one = [0, 1, 2].map(() => chip(1.2));
  const brM = S2_brace(P, {fs: 34}), perT = T('', 0, -2.75, 30, C_.G, 'middle');
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const f1 = (v, q) => (Math.round(v * (q || 100)) / (q || 100)).toString().replace('-', '−');
  function frame(k, mv, t) {
    const at = S2_A(k, mv, t);
    heads(); S2_head(H.g, k, mv, t);
    // the number of positions on screen: 1 for 2-D input, 4 for 3-D input
    const w = k >= 2 ? at(2, 0) : 0, np = k >= 2 ? 1 + 3 * w : 1;
    const show3 = k >= 2 ? at(2, 1) : 0;               // 4 red means, one per position
    const m1 = k >= 2 && fix ? at(2, 2) : 0;            // they merge into 1
    // the group of the selected cell: its channel (2-D, or dims (0, 1)), or its channel and position (dim = 0 on 3-D)
    const perPos = k >= 2 && (!fix || m1 < 1);
    cells.forEach((pl_, c) => pl_.forEach((row, b) => row.forEach((x, p) => {
      S2_tr(x.g, PX[c] + p * CS, PT - b * RS);
      const o = p === 0 ? 1 : Math.max(0, Math.min(1, np - p));
      S2_op(x.g, o); x.r.style.pointerEvents = o > 0.5 ? '' : 'none';
      const inG = c === sel[0] && (k < 2 || !perPos || p === sel[2]);
      x.r.setAttribute('stroke', k && inG ? C_.Y : C_.K);
      x.r.setAttribute('fill-opacity', k && inG ? 0.3 : 0.12);
      x.t.setAttribute('opacity', k && !inG ? 0.75 : 1);
    })));
    brPos.op(w);
    const col = (c, p) => [0, 1, 2, 3].map(b => V(b, p, c)), all = c => [0, 1, 2, 3].flatMap(b => [0, 1, 2, 3].map(p => V(b, p, c)));
    [0, 1, 2].forEach(c => {
      // beat 1: one mean per channel, over its 4 cells; beat 2: 4 means (red), they stay a moment, then 1 (yellow)
      pc[c].forEach((ch, p) => {
        const x = PX[c] + p * CS + (CS - 0.05) / 2, x2 = PX[c] + 2 * CS - 0.025, xx = SP.mix(x, x2, m1);
        S2_tr(ch.g, xx, MY);
        ch.t.textContent = f1(mean(col(c, p)), 10);
        S2_op(ch.g, k >= 2 ? show3 * (1 - m1) : 0); ch.r.setAttribute('stroke', C_.R); ch.t.setAttribute('fill', C_.R);
      });
      const o = one[c], v1 = k === 1 ? mean(col(c, 0)) : mean(all(c));
      o.t.textContent = f1(v1);
      S2_tr(o.g, k === 1 ? PX[c] + (CS - 0.05) / 2 + 0.3 : PX[c] + 2 * CS - 0.025, MY);
      S2_op(o.g, k === 1 ? at(1, 0) : k >= 2 ? m1 : 0);
    });
    const tag = k === 1 ? '(1, 3)' : k >= 2 ? (perPos ? '(1, 4, 3)' : '(1, 1, 3)') : '';
    const col_ = perPos ? C_.R : C_.Y, to = k === 1 ? at(1, 1) : k >= 2 ? (perPos ? show3 : 1) : 0, bx1 = PX[2] + (k >= 2 ? 4 * CS - 0.05 : CS + 0.57);
    brM.set(PX[0], MY - 0.36, bx1, MY - 0.36, tag ? 'running_mean ' + tag : '', col_); brM.op(to);
    perT.textContent = k === 1 ? '4 per mean' : perPos ? '4 per mean' : k >= 2 ? '16 per mean' : '';
    S2_mv(perT, (PX[0] + bx1) / 2, -2.75); perT.setAttribute('fill', perPos ? C_.R : C_.G); S2_op(perT, to);
    S2_srcChk(src, n, 'e1', 'reference: toy numbers, 4 x 4 x 3', ': running_mean (1, 1, 68)');
  }
  const pl = S2_plays(P, frame, {1: [[800, 0, 300], [400, 1]], 2: [[900, 0, 450], [600, 1, 1100], [1000, 2]]},
    k => { if (k === 1) P.say('real: (32, 68) → <em>(1, 68)</em>, 32 per mean'); if (k === 2) P.say(fix ? 'real: (32, 4, 68) → <em>(1, 1, 68)</em>, 128 per mean' : 'real: (32, 4, 68) → <em>(1, 4, 68)</em>, 32 per mean'); });
  P.svg.addEventListener('click', ev => {
    const d = ev.target.dataset || {};
    if (!d.cell) return;
    const [c, b, p] = d.cell.split(',').map(Number); sel = [c, b, p];
    pl.rest(Math.max(P.at, 1));
    const pp = P.at >= 2 && !fix;
    P.say('This cell, ' + SP.sgn(V(b, p, c), 0) + ', shares its mean with <em>' + (P.at >= 2 ? (pp ? '4 cells' : '16 cells') : '4 cells') + '</em>' + (pp ? ': the same position only.' : ': its whole channel.'));
  });
  S2_cycle(P, ['dim = (0, 1)', 'dim = 0 (the bug)'], 0, i => {
    fix = !i; pl.rest(2);
    P.say(fix ? 'dims (0, 1): <em>1 mean per channel</em>, from all 16 cells. Real: (32, 4, 68) → (1, 1, 68), 128 per mean.' : 'dim 0 on 3-D input: <em>4 means per channel</em>, one per position. It still runs: no error. Real: (32, 4, 68) → (1, 4, 68), 32 per mean.');
  });
  P.press(0); frame(0, S2_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['6:e1'] = {beats: [
  [/^dim\s*=\s*(0|\(\s*0\s*,?\s*\)|\[\s*0\s*\])\s*$/m, /^dim\s*=\s*0\s+if\s+x\s*\.\s*ndim\s*==\s*2\b/m, /^dim\s*=\s*\(\s*0\s*,\s*1\s*\)\s+if\s+x\s*\.\s*ndim\s*==\s*3\s+else\s+(0|\(\s*0\s*,?\s*\))/m,
   /^dim\s*=\s*(tuple|list)\(\s*range\(\s*x\s*\.\s*(ndim|dim\(\s*\))\s*-\s*1\s*\)\s*\)/m],
  [/^dim\s*=\s*(\(\s*0\s*,\s*1\s*\)|\[\s*0\s*,\s*1\s*\])/m, /^dim\s*=\s*0\s+if\b[^\n]*\(\s*0\s*,\s*1\s*\)/m,
   /^dim\s*=\s*(tuple|list)\(\s*range\(\s*x\s*\.\s*(ndim|dim\(\s*\))\s*-\s*1\s*\)\s*\)/m]],
  show: ['dim = 0', 'dim = (0, 1)'], checks: [2, 2, 2, 1, 1]};

// ---------- f1 · Scale up: bigger embeddings, more hidden units (0:46:07) ----------
// Idea: the tree is general, so scaling up is two numbers. The net gets bigger and a little better, and each run takes
// longer. His log of the runs shows the loss falling and the gap between train and val growing.
// Quote: "we've crossed over the 2.0 sort of territory and right about 1.99" (0:46:33).
// Picture: the weight matrices of the net as rectangles, rows = fan_in, columns = fan_out (M21). n_embd 10 → 24 widens
// the embedding table and the first Linear; n_hidden 68 → 128 grows every level. The count moves 22397 → 76579. Right:
// Karpathy's log of the five runs, train and val; the last row lights at 76K. Buttons set n_embd and n_hidden (M28).
// Moves: M28 (the sizes redraw the matrices and the count), M16 (the val loss falls row by row), M26.
STEPVIS['6:f1'] = n => {
  const C_ = S2_C, NE = [24, 10, 48], NH = [128, 68, 200];
  // val: Karpathy's spoken numbers (0:20:48 to 0:46:31); train: the build-along runs (06-makemore-wavenet/README.md)
  const LOG = [['3 chars, flat', '12K', 2.058, 2.105], ['8 chars, flat', '22K', 1.916, 2.027], ['tree', '22K', 1.943, 2.029], ['BatchNorm fix', '22K', 1.911, 2.022], ['bigger tree', '76K', 1.769, 1.993]];
  const P = stepPanel(['n_embd = 24', 'n_hidden = 128'], 'Change n_embd or n_hidden.', k => pl.go(k));
  P.zero = true;
  const T = S2_T(P), src = S2_map(P, S2_LEVELS, 'Embedding');
  let ei = 0, hi = 0, ownE = null, ownH = null;
  const H = S2_hd(P, 3);
  const heads = () => {
    S2_set(H.t[0], [['n_embd = 10; n_hidden = 68', C_.D]]);
    S2_set(H.t[1], [['n_embd = ' + NE[ei], C_.Y]]);
    S2_set(H.t[2], [['n_hidden = ' + NH[hi], C_.Y]]);
  };
  const S = 0.0062, BY = -0.95, NAMES = ['Emb', 'L1', 'L2', 'L3', 'out'];
  const mats = NAMES.map(() => S2_rect(P, 0, 0, 0, 0, {fill: '#0e2a33', stroke: C_.B, 'stroke-width': 0.02}));
  const mT = NAMES.map(() => T('', 0, BY - 0.24, 19, C_.G, 'middle'));
  const nT = NAMES.map(s => T(s, 0, BY - 0.54, 24, C_.D, 'middle'));
  const totT = T('', -6.55, -2.32, 46, C_.Y), subT = T('', -6.55, -3.02, 28, C_.G);
  // the log: label, parameters, train, val
  const TX = 0.72, TY = 2.5, TR = 0.52, XP = 3.62, XV = 5.15, XL = 6.72;
  T('full-data runs', TX, TY, 24, C_.D);
  [['params', XP], ['train', XV], ['val', XL]].forEach(([s, x]) => T(s, x, TY, 24, C_.D, 'end'));
  const rowsT = LOG.map((r, i) => {
    const y = TY - (i + 1) * TR, g = P.group();
    T(r[0], TX, y, 26, C_.G, 'start', g);
    T(r[1], XP, y, 26, C_.G, 'end', g);
    T(r[2].toFixed(3), XV, y, 26, C_.B, 'end', g);
    T(r[3].toFixed(3), XL, y, 26, C_.R, 'end', g);
    return g;
  });
  const here = S2_rect(P, TX - 0.12, TY - 5 * TR + 0.25, XL - TX + 0.24, 0.5, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.03});
  const hereT = T('you are here', XL, TY - 5.5 * TR - 0.17, 24, C_.Y, 'end');
  const count = (ne, nh) => 27 * ne + (2 * ne * nh + 2 * nh) + 2 * (2 * nh * nh + 2 * nh) + (nh * 27 + 27);
  function frame(k, mv, t) {
    const at = S2_A(k, mv, t), e1 = at(1, 0), e2 = at(2, 0);
    heads(); S2_head(H.g, k, mv, t);
    const ne = SP.mix(10, NE[ei], k >= 1 ? e1 : 0), nh = SP.mix(68, NH[hi], k >= 2 ? e2 : 0);
    const dims = [[27, ne], [2 * ne, nh], [2 * nh, nh], [2 * nh, nh], [nh, 27]];
    let x = -6.55;
    dims.forEach(([r, c], i) => {
      const w = c * S, h = r * S, cx = x + Math.max(w, 1.02) / 2;
      S2_box(mats[i], cx - w / 2, BY + h, w, h);
      const lit = (k === 1 && (i === 0 || i === 1)) || (k === 2 && i > 0);
      mats[i].setAttribute('stroke', lit ? C_.Y : C_.B);
      mT[i].textContent = '(' + Math.round(r) + ', ' + Math.round(c) + ')'; S2_mv(mT[i], cx, BY - 0.24);
      mT[i].setAttribute('fill', lit ? C_.Y : C_.G);
      S2_mv(nT[i], cx, BY - 0.54);
      x += Math.max(w, 1.02) + 0.3;
    });
    const c = Math.round(count(ne, nh));
    totT.textContent = c + ' parameters'; totT.setAttribute('fill', k ? C_.Y : C_.G);
    subT.textContent = k ? '22397 before: ×' + (c / 22397).toFixed(1) : 'the tree of part D, BatchNorm fixed';
    const big = k >= 2 && NE[ei] === 24 && NH[hi] === 128, row = big ? at(2, 1) : 0;
    rowsT.forEach((g, i) => S2_op(g, i < 4 ? 1 : row));
    S2_op(here, row); S2_op(hereT, row);
    src.set(k === 1 ? ['Embedding', 'level 1'] : k === 2 ? ['level 1', 'level 2', 'level 3', 'Linear'] : ['Embedding']);
    if (ownE !== null || ownH !== null) {
      const oc = ownE !== null && ownH !== null ? count(ownE, ownH) : null, ok = oc === 76579;
      src.textContent = 'your n_embd ' + ownE + ', n_hidden ' + ownH + (oc !== null ? ': ' + oc + ' parameters' : '');
      src.setAttribute('fill', ok ? C_.G : C_.R);
    } else S2_srcChk(src, n, 'f1', 'val: Karpathy; train: build-along runs; not this net');
  }
  function own() { ownE = S2_int(n, 'f1', 'n_embd'); ownH = S2_int(n, 'f1', 'n_hidden'); }
  const pl = S2_plays(P, frame, {1: [[1100, 0]], 2: [[1200, 0, 450], [600, 1]]},
    k => { P.say(k === 1 ? 'Each character: <em>' + NE[ei] + ' numbers</em>' : 'Each level: <em>' + NH[hi] + ' units</em>'); });
  const say = () => P.say('n_embd ' + NE[ei] + ', n_hidden ' + NH[hi] + ': <em>' + count(NE[ei], NH[hi]) + '</em> parameters.');
  S2_cycle(P, NE.map(v => 'n_embd ' + v), 0, i => { ei = i; pl.rest(2); say(); });
  S2_cycle(P, NH.map(v => 'n_hidden ' + v), 0, i => { hi = i; pl.rest(2); say(); });
  own(); P.press(0); frame(0, S2_REST, 1);
  LIVE_UPD.push(() => { own(); pl.rest(); });
  return P.box;
};
UNLOCK['6:f1'] = {beats: [
  [/^n_embd\s*=\s*24\s*$/m, /^n_embd\s*,\s*n_hidden\s*=\s*\(?\s*24\s*,\s*128\b/m],
  [/^n_hidden\s*=\s*128\s*$/m, /^n_embd\s*,\s*n_hidden\s*=\s*\(?\s*24\s*,\s*128\b/m]],
  show: ['n_embd = 24', 'n_hidden = 128'],
  // check 1 (76579 parameters) blames the n_embd line when the run's n_embd is not 24
  get checks() { const e = S2_int(6, 'f1', 'n_embd'); return [e !== null && e !== 24 ? 1 : 2, 2]; }};

// ---------- f2 · One name, 8 examples, forwarded in a loop (0:48:47) ----------
// Idea: one name gives 8 independent examples; the loop calls the model 8 times. A convolution slides the same tree over
// the input in one call, and a node that two trees share is computed once.
// Quote: "this for Loop gets hidden into the convolution" (0:49:31).
// Picture: the padded name '........diondre' and, above it, the tree of one call (the WaveNet picture). Beat 1: the
// empty 8 x 27 logits. Beat 2: i steps the window along the name. Beat 3: for each i the tree lights over its window and
// fills row i. A button picks i; another shows the convolution: all 8 trees in one picture, all rows at once, and one
// node ringed that two trees use.
// Moves: M29 (the other trees stay faint), M37 (one window, one row), M32 (loop against convolution).
STEPVIS['6:f2'] = n => {
  const C_ = S2_C, NM = S2_D.name || 'diondre', LG = S2_D.lg || [], LM = 0.14;
  const P = stepPanel(['torch.zeros(8, 27)', 'for i in range(8)', 'logits[i] = model(…)'], 'Pick i, or show the convolution.', k => pl.go(k));
  P.zero = true;
  const T = S2_T(P), src = S2_map(P, [['Xtr[[7+i]]', 'data'], ['model', 'learned'], ['logits[i]', 'data']], 'model');
  let wi = 7, conv = false, ownSh = null;
  const H = S2_hd(P, 4);
  const heads = () => {
    S2_set(H.t[0], [['Xtr[7:15]', C_.W], ['  # (8, 8)', C_.D]]);
    S2_set(H.t[1], [['logits = ', C_.W], ['torch.zeros(8, 27)', C_.Y]]);
    S2_set(H.t[2], [['for i in range(8):', C_.Y]]);
    S2_set(H.t[3], [['logits[i] = ', C_.W], ['model(Xtr[[7+i]])', C_.Y], ['  # (1, 8) in, (1, 27) out', C_.D]]);
  };
  const seq = ('........' + NM + '.').split(''), XP = p => -6.4 + p * 0.5, IY = -3.05, YL = [-2.2, -1.25, -0.3], TYt = 0.42;
  // the inputs, then a node at each position of each level that any of the 8 trees uses
  seq.forEach((ch, p) => { S2_rect(P, XP(p) - 0.21, IY + 0.21, 0.42, 0.42, {rx: 0.04, fill: '#111', stroke: p >= 15 ? C_.K : C_.D, 'stroke-width': 0.02}); T(ch, XP(p), IY, 24, p >= 15 ? C_.D : C_.W, 'middle'); });
  const win = S2_rect(P, 0, IY + 0.27, 8 * 0.5 - 0.04, 0.54, {rx: 0.04, fill: 'none', stroke: C_.Y, 'stroke-width': 0.035});
  const winT = T('', 0, IY - 0.44, 24, C_.Y, 'middle');
  const LVP = [[1, 14], [3, 14], [7, 14]];   // positions of the nodes of levels 1, 2 and 3
  const kids = (l, q) => l === 0 ? [q - 1, q] : l === 1 ? [q - 2, q] : [q - 4, q];
  const edgeG = P.group();
  const edges = {}, dots = {};
  LVP.forEach(([a, b], l) => { for (let q = a; q <= b; q++) {
    const ky = l ? YL[l - 1] : IY + 0.21;
    edges[l + ':' + q] = kids(l, q).map(c => S2_ln(P, XP(c), ky + (l ? 0.1 : 0), XP(q), YL[l] - 0.1, {stroke: C_.D, 'stroke-width': 0.02}, edgeG));
  } });
  LVP.forEach(([a, b], l) => { for (let q = a; q <= b; q++) dots[l + ':' + q] = P.el('circle', {cx: XP(q), cy: -YL[l], r: 0.1, fill: '#111', stroke: C_.D, 'stroke-width': 0.025}); });
  const ring = P.el('circle', {r: 0.2, fill: 'none', stroke: C_.Y, 'stroke-width': 0.035});
  const ringT = T('used twice', 0, 0, 24, C_.Y); ringT.style.cssText = 'paint-order:stroke;stroke:#000;stroke-width:0.07';
  // the targets over the outputs: the next character of each example
  const tgT = [...Array(8)].map((_, i) => T(seq[i + 8], XP(i + 7), TYt, 24, C_.D, 'middle'));
  // the logits, 8 x 27: first at their true size, then 8 columns, dots, the last column, and a brace
  const LX = 2.62, LT = 2.2, LR = 0.36, LF = 3.66 / 27, LS = 0.36, COLS = [0, 1, 2, 3, 4, 5, 6, 7, 26];
  const xs = c => c < 8 ? c * LS : c === 26 ? 9 * LS : 8 * LS;
  const nameT = T('logits', LX, LT + 0.62, 30, C_.G);
  const cells = [...Array(8)].map((_, i) => [...Array(27)].map(() => S2_rect(P, LX, LT - i * LR, LF, LR - 0.05, {fill: '#1a1a1a'})));
  const headT = P.group(), dotsG = P.group();
  COLS.forEach(c => T(S2_ITOS[c], LX + xs(c) + (LS - 0.03) / 2, LT + 0.16, 22, C_.D, 'middle', headT));
  [...Array(8)].forEach((_, i) => SP.hdots(P, LX + 8 * LS + LS / 2, LT - i * LR - (LR - 0.05) / 2, dotsG, C_.G));
  const rowT = [...Array(8)].map((_, i) => T(String(i), LX - 0.12, LT - i * LR - LR / 2 + 0.02, 22, C_.D, 'end'));
  const rowSel = S2_rect(P, LX - 0.03, LT, 10 * LS + 0.03, LR, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.03});
  const brC = S2_brace(P, {fs: 28, color: C_.G}), brR = S2_brace(P, {fs: 28, anchor: 'start', gap: 0.1, color: C_.G});
  brC.set(LX, LT - 8 * LR - 0.03, LX + 10 * LS - 0.03, LT - 8 * LR - 0.03, '27');
  brR.set(LX + 10 * LS + 0.08, LT - 8 * LR + 0.05, LX + 10 * LS + 0.08, LT, '8');
  const iT = T('', -6.4, 2.55, 36, C_.Y), callT = T('', -6.4, 1.9, 26, C_.G);
  // the nodes and edges of the tree of window i
  const tree = i => [[0, [i + 1, i + 3, i + 5, i + 7]], [1, [i + 3, i + 7]], [2, [i + 7]]];
  function paintTree(i, col, op) { tree(i).forEach(([l, qs]) => qs.forEach(q => { edges[l + ':' + q].forEach(e => { e.setAttribute('stroke', col); S2_op(e, op); }); const d = dots[l + ':' + q]; d.setAttribute('stroke', col); S2_op(d, op); })); }
  function frame(k, mv, t) {
    const at = S2_A(k, mv, t), step = (k === 2 || k === 3) && mv === 0;
    heads(); S2_head(H.g, k, mv, t);
    // which window: beat 2 steps i along without a body, beat 3 runs the body for each i, a click picks i. Each step moves, then holds.
    const u = step ? t * 8 : 0, si = Math.min(7, Math.floor(u)), run = k === 3 && step ? si : null, i = step ? si : wi;
    const wx = step ? XP(si - 1 + SP.smooth(Math.min(1, (u - si) / 0.4))) - 0.23 : XP(i) - 0.23;
    Object.values(edges).forEach(es => es.forEach(e => { e.setAttribute('stroke', conv && k >= 3 ? C_.B : C_.D); S2_op(e, conv && k >= 3 ? 0.45 : 0.15); }));
    Object.values(dots).forEach(d => { d.setAttribute('stroke', conv && k >= 3 ? C_.B : C_.D); S2_op(d, conv && k >= 3 ? 0.8 : 0.3); });
    if (k >= 3 && !conv) paintTree(i, C_.Y, 1);
    if (k >= 3 && conv) paintTree(wi, C_.Y, 1);
    S2_op(win, k >= 2 ? 1 : 0); win.setAttribute('x', step && si === 0 ? XP(0) - 0.23 : wx);
    winT.textContent = 'Xtr[[' + (7 + i) + ']]'; S2_mv(winT, (step && si === 0 ? XP(0) - 0.23 : wx) + 1.98, IY - 0.44); S2_op(winT, k >= 2 ? 1 : 0);
    tgT.forEach((x, j) => { const on = k >= 3 && (conv || j === i); x.setAttribute('fill', on ? C_.Y : C_.D); });
    // the shared node: level 1 at i+5, the right child of one level-2 node and the left child of the next
    const sq = Math.min(wi + 5, 14), sh = conv && k >= 3 && wi + 5 <= 12;
    ring.setAttribute('cx', XP(sq)); ring.setAttribute('cy', -YL[0]); S2_op(ring, sh ? 1 : 0);
    S2_mv(ringT, XP(sq) + 0.28, YL[0] - 0.32); S2_op(ringT, sh ? 1 : 0);
    if (sh) [sq, sq + 2].forEach(q => edges['1:' + q].forEach(e => { if (+e.getAttribute('x1') === XP(sq)) { e.setAttribute('stroke', C_.Y); S2_op(e, 1); } }));
    // the table: zeros in beat 1 and 2, then filled row by row (all at once for the convolution)
    const app = at(1, 0), sho = at(1, 1), cw = SP.mix(LF - 0.012, LS - 0.03, sho);
    cells.forEach((row, r) => {
      const filled = k >= 3 && (conv || run === null || r <= run);
      row.forEach((x, c) => {
        const shown = c < 8 || c === 26;
        x.setAttribute('x', LX + SP.mix(c * LF, xs(c), sho)); x.setAttribute('width', cw);
        if (filled) x.setAttribute('fill', SP.vc((LG[r] || [])[c] || 0, LM)); else x.setAttribute('fill', '#2a2a2a');
        S2_op(x, app * (shown ? 1 : 1 - sho));
      });
      S2_op(rowT[r], app);
    });
    SP.fade(nameT, app); nameT.setAttribute('fill', k === 1 ? C_.Y : C_.G);
    SP.fade(headT, sho); SP.fade(dotsG, sho); brC.op(sho); brR.op(sho);
    S2_op(rowSel, k >= 2 && !conv ? 1 : 0); rowSel.setAttribute('y', -(LT - i * LR));
    iT.textContent = k >= 2 ? (conv && k >= 3 ? 'one call' : 'i = ' + i) : '';
    callT.textContent = k >= 2 ? (conv && k >= 3 ? 'all 8 outputs, one tree slid along' : 'model(Xtr[[' + (7 + i) + ']]): ' + "'" + seq.slice(i, i + 8).join('') + "' → '" + seq[i + 8] + "'") : "the 8 examples of '" + NM + "'";
    if (ownSh) { const ok = ownSh === '(8, 27)'; src.textContent = 'your logits ' + ownSh + (ok ? '' : ', not (8, 27)'); src.setAttribute('fill', ok ? C_.G : C_.R); }
    else S2_srcChk(src, n, 'f2', 'reference: the given model, not trained');
  }
  function own() { ownSh = S2_shape(n, 'f2', 'logits'); }
  const pl = S2_plays(P, frame, {1: [[600, 0, 600], [900, 1]], 2: [[4000, 0]], 3: [[4800, 0]]},
    k => { if (k === 2) P.say('<em>8 independent calls</em>, one per example.'); });
  S2_cycle(P, [...Array(8)].map((_, i) => 'i = ' + ((i + 7) % 8)), 0, j => {
    wi = (j + 7) % 8; pl.rest(Math.max(P.at, 3));
    P.say('i = ' + wi + ": <em>'" + seq.slice(wi, wi + 8).join('') + "'</em> predicts '" + seq[wi + 8] + "'. One call, one row.");
  });
  S2_cycle(P, ['loop', 'convolution'], 0, j => {
    conv = !!j; pl.rest(3);
    P.say(conv ? 'A convolution: <em>the same tree at all 8 places</em>, in one call. The ringed node serves two trees.' : 'The loop: <em>8 separate calls</em>, one tree each.');
  });
  own(); P.press(0); frame(0, S2_REST, 1);
  LIVE_UPD.push(() => { own(); pl.rest(); });
  return P.box;
};
const S2_F2CAT = /^logits\s*=\s*torch\s*\.\s*(cat|stack|vstack|concat)\(\s*[\[(][^\n]*\bfor\s+\w+\s+in\s+range\(\s*8\s*\)/m;
UNLOCK['6:f2'] = {beats: [
  [/^logits\s*=\s*torch\s*\.\s*(zeros|empty|ones)\(\s*\(?\s*8\s*,\s*(27|vocab_size)\b/m, S2_F2CAT],
  [/^for\s+\w+\s+in\s+range\(\s*8\s*\)\s*:/m, S2_F2CAT],
  [/\blogits\s*\[\s*\w+\s*\]\s*=\s*model\(\s*Xtr\s*\[\s*(\[\s*(7\s*\+\s*\w+|\w+\s*\+\s*7)\s*\]|(7\s*\+\s*\w+|\w+\s*\+\s*7)\s*:\s*(8\s*\+\s*\w+|\w+\s*\+\s*8))\s*\]\s*\)/, S2_F2CAT]],
  show: ['logits = torch.zeros(8, 27)', 'for i in range(8):', 'logits[i] = model(Xtr[[7+i]])'], checks: [1, 3]};
