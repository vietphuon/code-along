// ---------- group r1: Video 5 parts A and B (a1, b1 to b8), built 3 Nov ----------
// Redone to the 3b1b spec, 6 Nov, as panels/v4-q1.js: a mono code head line, serif text at size 19 or more, the pipeline strip
// and the source note above the canvas, frame(k, mv, t) with a plan of moves and holds. Green (#83C167) is a True from cmp.
// Colours after review 9 (one scheme for Video 5): blue = a gradient you already have, yellow = this line's result,
// gold = a second branch, white or grey = forward tensors, red = errors and negative values.
// One series: the same batch (seed 2147483647, n = 32, 64 hidden) in b1 to b8, and row 0 of it ("h" is its label) as
// the running example. Lists shorten to a few items, dots and a brace, and keep the max and label cells in view.
// Reference numbers: panels/v5-r1.json (PANELDATA['r1']), made with PyTorch by scratchpad redo-r1/r1_data.py under the
// torch lock: autograd's .grad of the given forward pass (loss 3.3112).
// Every step here runs on the Mac. Most gradients are 32 x 27 or bigger and do not come back, so the own values are
// the check results (the cmp against autograd), the shapes in the names list, and the four tensors that fit:
// dcounts_sum_inv, dcounts_sum, dlogit_maxes (32 each) and db2 (27).
const R1_C = {B: '#58C4DD', Y: '#FFFF00', R: '#FC6255', N: '#83C167', O: '#F0AC5F', W: '#F0F0F0', G: '#BBBBBB', D: '#888888', K: '#444444'};
const R1_D = PANELDATA['r1'] || {};
const R1_ITOS = ['.', ...'abcdefghijklmnopqrstuvwxyz'];
const R1_f = (v, d) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d === undefined ? 2 : d);
// one text line in code font, each part in its own colour (M26)
function R1_line(P, parts, x, y, fs, parent, anchor) {
  const t = P.text('', x, y, fs, R1_C.W, SP.MONO, anchor || 'start', parent);
  parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; });
  return t;
}
const R1_set = (t, parts) => { t.textContent = ''; parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; }); };
// head lines: size 30 as in Video 4, smaller when a long line would not fit the width
const R1_heads = (P, list) => list.map(parts => { const g = P.group(), len = parts.reduce((a, p) => a + p[0].length, 0); R1_line(P, parts, -6.66, 3.45, Math.max(19, Math.min(30, Math.floor(13.4 / (len * 0.0069)))), g); return g; });
const R1_rect = (P, x, top, w, h, a, parent) => P.el('rect', Object.assign({x, y: -top, width: Math.max(w, 0), height: Math.max(h, 0)}, a || {}), parent);
const R1_button = (P, label, f) => { const b = el('button', null, label); b.type = 'button'; b.addEventListener('click', f); P.bar.appendChild(b); return b; };
const R1_lineEl = (P, a, parent) => P.el('line', Object.assign({stroke: R1_C.K, 'stroke-width': 0.02}, a), parent);
const R1_seg = (l, x1, y1, x2, y2) => { l.setAttribute('x1', x1); l.setAttribute('x2', x2); l.setAttribute('y1', -y1); l.setAttribute('y2', -y2); };
const R1_xy = (P, e) => { const r = P.svg.getBoundingClientRect(); return [-7.111 + (e.clientX - r.left) / r.width * 14.222, 4 - (e.clientY - r.top) / r.height * 8]; };
// a cycling control; to(i) moves it without a press
function R1_cycle(P, labels, start, f) {
  let i = start;
  const show = () => { b.textContent = labels[i]; b.setAttribute('aria-pressed', String(i !== start)); };
  const b = R1_button(P, labels[start], () => { i = (i + 1) % labels.length; show(); f(i); });
  return {b, to: j => { i = j; show(); }};
}
// the Mac run of this step when it ran without an error; its check results; the shape and the values of a name it set
const R1_run = (n, id) => { const r = typeof RES !== 'undefined' && RES[n] && RES[n].steps && RES[n].steps[id]; return r && !r.error ? r : null; };
const R1_checks = (n, id) => { const r = R1_run(n, id); return r && r.checks ? r.checks.map(c => !!c[1]) : null; };
const R1_shape = (n, id, name) => { if (!R1_run(n, id)) return null; const x = ownName(n, id, name), m = x && String(x[1]).match(/^tensor \(([\d, ]*)\)/); return m ? '(' + m[1] + ')' : x ? '?' : 'missing'; };
const R1_vals = (n, id, name) => R1_run(n, id) ? SP.vals(ownName(n, id, name)) : null;
// a shape label: the owner's shape when a run has one (red when it is not the reference shape)
const R1_shapeT = (t, name, own, ref, color) => { t.textContent = name + ' ' + (own || ref); t.setAttribute('fill', own && own !== ref ? R1_C.R : color || R1_C.G); };
// the source line: the reference, or the cmp of each name against autograd from the owner's run
function R1_own(src, n, id, names, ref) {
  const ok = R1_checks(n, id);
  if (!ok) { src.textContent = ref; src.setAttribute('fill', R1_C.G); return null; }
  const bad = names.filter((_, i) => ok[i] === false);
  src.textContent = bad.length ? 'your run: ' + bad.join(', ') + ' ≠ autograd' : 'your run: ' + (names.length > 1 ? 'all' : names[0]) + ' = autograd';
  src.setAttribute('fill', bad.length ? R1_C.R : R1_C.N);
  return ok;
}
const R1_REF = 'reference: seed 2147483647';
// true when the owner's code box holds a line that matches re (comments stripped): the panel draws that mistake
const R1_has = (P, re) => { const c = P.box.closest('[id^="card-"]'), ta = c && c.querySelector('textarea.code'); if (!ta) return false; return re.test(codeOnly(typeof plain === 'function' ? plain(ta.value) : ta.value)); };
// a control may jump to step k only when its line is typed; else it says what to type
const R1_open = (P, k) => { const b = P.bar.querySelector('button[data-k="' + k + '"]'); if (b && b.dataset.state === 'lock' && P.lockMsg) { P.say(P.lockMsg(k)); return false; } return true; };
// a dot on a curve, a tangent through it, half length L in panel units; sx, sy map data to panel units
function R1_tangent(l, x, y, slope, L) { const a = Math.atan(slope), dx = Math.cos(a) * L, dy = Math.sin(a) * L; R1_seg(l, x - dx, y - dy, x + dx, y + dy); }

// ---------- the 3b1b method, as panels/v4-q1.js: frame(k, mv, t), a plan of moves, SP.moves with holds. Redone 6 Nov. ----------
// a piece that moves in beat b, move m, window w of that move: done, waiting, or at time t. mv = R1_REST is the end of the beat.
const R1_REST = 9, R1_A = (k, mv, t) => (b, m, w) => k > b ? 1 : k < b ? 0 : mv > m ? 1 : mv < m ? 0 : SP.part(w || [0, 1], t);
// plan: {beat: [[ms, move, hold?], ...]}. One line can unlock several beats, and the framework plays only the last: the first play starts at the first open beat not played yet.
function R1_plays(P, frame, plan, done) {
  let played = 0;
  const rest = () => { clearTimeout(P.timer); frame(P.at, R1_REST, 1); };
  const go = k => {
    if (!k) { played = 0; rest(); return; }
    let f = k;
    for (;;) { const b = P.bar.querySelector('button[data-k="' + (f - 1) + '"]'); if (f - 1 <= played || !b || b.dataset.state === 'lock') break; f--; }
    const list = [];
    for (let b = f; b <= k; b++) {
      list.push([1, () => P.press(b), 0], ...plan[b].map(([ms, m, hold]) => [ms, t => frame(b, m, t), hold]));
      if (b < k) list.push([1, () => frame(b, R1_REST, 1)]);
    }
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => { frame(k, R1_REST, 1); if (done) done(k); }]], 450);
  };
  return {rest, go};
}
const R1_head = (list, k, mv, t) => list.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
const R1_T = P => (s, x, y, fs, c, a, par) => P.text(s, x, y, Math.max(fs, 19), c, SP.SERIF, a || 'start', par);
// one serif line, each part in its own colour
const R1_parts = (P, parts, x, y, fs, par, anchor) => { const t = P.text('', x, y, Math.max(fs, 19), SP.WHITE, SP.SERIF, anchor || 'start', par); R1_set(t, parts); return t; };
// the pipeline strip above the canvas, forward, with the source note in it. src.textContent and src.setAttribute('fill', c) work as before. list: the parts, no list: only the note.
const R1_CHAIN = ['hpreact', 'h', 'logits', 'norm_logits', 'counts', 'probs', 'logprobs', 'loss'];
function R1_map(P, now, list) {
  const parts = (list || []).map(s => [s, s === 'loss' ? 'target' : 'recipe']), S = SP.strip(P, parts, now), e = S.el.querySelector('.note');
  return {set textContent(x) { S.note(x); }, setAttribute(a, v) { if (a === 'fill') e.style.color = v === R1_C.R || v === R1_C.N ? v : ''; }};
}
const R1_ramp = (i, n) => { const a = [0x3A, 0x8E, 0xA8], b = [0xC4, 0xB6, 0x00], e = n > 1 ? i / (n - 1) : 0; return 'rgb(' + a.map((c, j) => Math.round(SP.mix(c, b[j], e))).join(',') + ')'; };   // bars: TEAL to YELLOW by row (gpt 005639)
// a small gradient: explicit sign, two digits, as −3.1e−2. Never −0.0.
const R1_e = v => !v ? '0' : (v < 0 ? '−' : '+') + Math.abs(v).toExponential(1).replace('e-', 'e−').replace('e+', 'e');
// an arrow, as his: a thin line and a small head
function R1_arrow(P, x1, y1, x2, y2, c, par) {
  const g = P.el('g', {stroke: c, 'stroke-width': 0.03, fill: 'none'}, par), a = Math.atan2(y2 - y1, x2 - x1), h = 0.17, q = 0.45;
  P.el('line', {x1, y1: -y1, x2, y2: -y2}, g);
  P.el('path', {d: 'M' + (x2 - h * Math.cos(a - q)) + ' ' + -(y2 - h * Math.sin(a - q)) + 'L' + x2 + ' ' + -y2 + 'L' + (x2 - h * Math.cos(a + q)) + ' ' + -(y2 - h * Math.sin(a + q))}, g);
  return g;
}

// ---------- a1 · cmp(): compare your gradient with PyTorch (0:07:46) ----------
// Idea: every gradient written by hand needs a referee, PyTorch's .grad. Three answers: exactly equal, close enough,
// and how far off the worst number is.
// Quote: "checking for correctness assuming of course that pytorch is correct" (0:07:53).
// Picture: 5 pairs of bars, your dt and t.grad (the check's own test: t.grad is 3 everywhere), a zoom on the top of the
// worst pair with the allclose band, and the line cmp prints, filled one answer per beat.
// Moves: M34 (pick a wrong dt, predict the print, then see it), M26 (dt blue, t.grad grey, in code and picture),
// M35 (the worst pair keeps full light in beat 3).
STEPVIS['5:a1'] = n => {
  const C_ = R1_C, WH = SP.WHITE, G0 = 3, TOL = 1e-8 + 1e-5 * 3;
  const CASES = [[0, 0, 0, 0, 0], [1e-6, 0.4e-6, 0, 0.7e-6, 0.2e-6], [0.1, 0.5, 0.2, 0, 0.3]];
  const PR = [['True', 'True', '0.0'], ['False', 'True', '1e-06'], ['False', 'False', '0.5']];
  const LAB = ['dt = t.grad', 'dt off by 1e-6', 'dt off by 0.5'];
  const P = stepPanel(['ex', 'app', 'maxdiff'], 'Click the dt button to try a wrong dt.', k => pl.go(k));
  P.zero = true;
  const T = R1_T(P), src = R1_map(P, null);
  let ci = 0;
  const heads = R1_heads(P, [
    [["cmp('t', ", WH], ['dt', C_.B], [', ', WH], ['t', C_.G], [')', WH], ['  # your dt, autograd t.grad', C_.D]],
    [['ex = torch.all(', WH], ['dt', C_.B], [' == ', C_.Y], ['t.grad', C_.G], [').item()', WH]],
    [['app = torch.', WH], ['allclose', C_.Y], ['(', WH], ['dt', C_.B], [', ', WH], ['t.grad', C_.G], [')', WH]],
    [['maxdiff = (', WH], ['dt', C_.B], [' - ', WH], ['t.grad', C_.G], [').', WH], ['abs().max()', C_.Y], ['.item()', WH]]]);
  // left: 5 pairs of bars on one baseline
  const X0 = -6.4, PW = 1.15, BW = 0.4, BY = -1.45, S = 0.8, top = v => BY + v * S;
  R1_lineEl(P, {x1: X0 - 0.1, x2: X0 + 5 * PW - 0.2, y1: -BY, y2: -BY, stroke: C_.D});
  R1_parts(P, [['dt', C_.B], ['  and  ', C_.D], ['t.grad', C_.G]], X0, 2.65, 30);
  const dB = [0, 1, 2, 3, 4].map(i => R1_rect(P, X0 + i * PW, 0, BW, 0, {fill: C_.B}));
  const gB = [0, 1, 2, 3, 4].map(i => R1_rect(P, X0 + i * PW + BW + 0.04, top(G0), BW, G0 * S, {fill: C_.G}));
  [0, 1, 2, 3, 4].forEach(i => T(String(i), X0 + i * PW + BW + 0.02, BY - 0.28, 24, C_.G, 'middle'));
  const eqT = [0, 1, 2, 3, 4].map(i => T('', X0 + i * PW + BW + 0.02, 0, 36, C_.N, 'middle'));
  const box = SP.drawBox(P, [0, 0, 2 * BW + 0.24, 0]);
  const gap = R1_lineEl(P, {stroke: C_.Y, 'stroke-width': 0.04});
  // right: the one big object, a zoom on the top of the worst pair, 3 ± 6e-5
  const ZX0 = 0.2, ZX1 = 6.75, ZY0 = -1.7, ZY1 = 2.3, ZR = 6e-5, zy = v => ZY0 + (Math.max(-ZR, Math.min(ZR, v - G0)) + ZR) / (2 * ZR) * (ZY1 - ZY0);
  R1_rect(P, ZX0, ZY1, ZX1 - ZX0, ZY1 - ZY0, {fill: 'none', stroke: C_.D, 'stroke-width': 0.02});
  T('zoom', ZX0, ZY1 + 0.3, 30, WH, 'start');
  const band = R1_rect(P, ZX0, zy(G0 + TOL), ZX1 - ZX0, zy(G0 + TOL) - zy(G0 - TOL), {fill: C_.N, 'fill-opacity': 0.2});
  const bandT = T('allclose: ±3e−5', ZX1 - 0.12, zy(G0 + TOL) - 0.24, 26, C_.N, 'end');
  R1_lineEl(P, {x1: ZX0, x2: ZX1, y1: -zy(G0), y2: -zy(G0), stroke: C_.G, 'stroke-width': 0.05});
  T('t.grad 3.0', ZX0 + 0.12, zy(G0) - 0.26, 26, C_.G, 'start');
  const dL = R1_lineEl(P, {x1: ZX0, x2: ZX1, stroke: C_.B, 'stroke-width': 0.05, 'stroke-dasharray': '0.12 0.08'});
  const dT = T('', ZX0 + 2.5, 0, 26, C_.B, 'start');
  [[ZR, '+6e−5'], [-ZR, '−6e−5']].forEach(([v, s]) => T(s, ZX1 - 0.12, zy(G0 + v) + (v > 0 ? -0.2 : 0.2), 19, C_.G, 'end'));
  // the line cmp prints stays mono: it is printed output. One answer per beat.
  const outT = P.text('', -6.66, -2.75, 30, WH, SP.MONO, 'start');
  function frame(k, mv, t) {
    const at = R1_A(k, mv, t), off = CASES[ci], d = off.map(o => G0 + o), diff = off.map(Math.abs), w = diff.indexOf(Math.max(...diff)), pr = PR[ci], any = diff[w] > 0;
    R1_head(heads, k, mv, t);
    const dm = i => k === 3 && i !== w ? SP.mix(1, 0.35, at(3, 0)) : 1;
    dB.forEach((r, i) => { r.setAttribute('y', -top(d[i])); r.setAttribute('height', d[i] * S); SP.fade(r, dm(i)); });
    gB.forEach((r, i) => SP.fade(r, dm(i)));
    // beat 1: = or ≠ over each pair, left to right
    eqT.forEach((x, i) => { const same = off[i] === 0; x.textContent = same ? '=' : '≠'; x.setAttribute('fill', same ? C_.N : C_.R); x.setAttribute('y', -(top(Math.max(d[i], G0)) + 0.32)); SP.fade(x, at(1, 0, [0.1 * i, 0.5 + 0.1 * i]) * dm(i)); });
    // beat 3: the worst pair is boxed and its gap is drawn, only when there is a gap
    const bx = X0 + w * PW - 0.1, hi = top(Math.max(d[w], G0)) + 0.6;
    box.el.setAttribute('x', bx); box.el.setAttribute('y', -hi); box.el.setAttribute('height', hi - BY + 0.05); box.set(any ? at(3, 0) : 0);
    R1_seg(gap, X0 + w * PW + 2 * BW + 0.14, top(G0), X0 + w * PW + 2 * BW + 0.14, top(d[w])); SP.fade(gap, any ? at(3, 1) : 0);
    SP.fade(band, at(2, 0)); SP.fade(bandT, at(2, 0));
    const y = zy(d[w]); R1_seg(dL, ZX0, y, ZX1, y);
    dT.setAttribute('y', -(off[w] > ZR ? ZY1 - 0.28 : y + 0.26)); dT.textContent = off[w] > ZR ? 'dt ' + d[w].toFixed(1) + ' ↑ far above' : 'dt ' + (off[w] ? '3 + ' + off[w].toExponential(0).replace('e-0', 'e−') : '3.0');
    const seg = (b, m, s) => at(b, m) > 0 ? s : '?';
    const col = s => s === 'True' ? C_.N : s === 'False' ? C_.R : s === '?' ? C_.D : C_.Y;
    const a = [seg(1, 1, pr[0]), seg(2, 1, pr[1]), seg(3, 2, pr[2])];
    R1_set(outT, [['t', WH], [' | exact: ', C_.D], [a[0].padEnd(5), col(a[0])], [' | approximate: ', C_.D], [a[1].padEnd(5), col(a[1])], [' | maxdiff: ', C_.D], [a[2], col(a[2])]]);
    // the owner's cmp: one check per case, in the order of the buttons
    const ok = R1_checks(n, 'a1');
    if (!ok) { src.textContent = 't.grad = 3 everywhere'; src.setAttribute('fill', C_.G); }
    else { const bad = LAB.filter((_, i) => ok[i] === false); src.textContent = bad.length ? 'your cmp is wrong for: ' + bad.join(', ') : 'your cmp prints right for all 3 dt'; src.setAttribute('fill', bad.length ? C_.R : C_.N); }
  }
  const pl = R1_plays(P, frame, {1: [[900, 0, 300], [350, 1]], 2: [[800, 0, 300], [350, 1]], 3: [[800, 0, 300], [600, 1, 300], [350, 2]]});
  R1_cycle(P, LAB, 0, i => { ci = i; pl.rest(); P.say(LAB[i] + ': cmp prints <em>exact ' + PR[i][0] + '</em>, <em>approximate ' + PR[i][1] + '</em>, <em>maxdiff ' + PR[i][2] + '</em>'); });
  P.press(0); frame(0, R1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['5:a1'] = {beats: [
  [/\bex\s*=.*\b(all|equal)\s*\(/],
  [/\bapp\s*=.*\b(allclose|isclose|abs)\b/],
  [/\bmaxdiff\s*=(?=.*\babs\b)(?=.*\bmax\b)/]],
  show: ['ex = torch.all(dt == t.grad).item()', 'app = torch.allclose(dt, t.grad)', 'maxdiff = (dt - t.grad).abs().max().item()'],
  checks: [1, 2, 3]};

// ---------- b1 · dlogprobs: the gradient of the mean (0:16:45) ----------
// Idea: the gradient has the shape of the tensor. The loss is minus the mean of 32 picked numbers, so each picked
// cell gets -1/32 and every other cell gets 0.
// Quote: "negative 1 over n in all these places" (0:15:55); "they did not participate in the loss" (0:16:24).
// Picture: 5 rows, dots and a brace of logprobs (all 27 columns), the cell at Yb outlined in each row; beside it dlogprobs,
// the same shape: zeros, then -1/32 at the outlined cells. His toy -(a+b+c)/3 under it.
// Moves: M01 (one cell plucked per row), M35 (the 26 other cells stay dark), M20 (click a cell: +0.1 moves the loss
// by -0.1/32, or not at all).
STEPVIS['5:b1'] = n => {
  const C_ = R1_C, WH = SP.WHITE, YB = R1_D.Yb || Array(32).fill(0), LP = R1_D.logprobs || [], LOSS = R1_D.loss || 3.3112, R = 5;
  const P = stepPanel(['zeros_like', '−1/n at Yb'], 'Click a logprobs cell to add 0.1 to it.', k => pl.go(k));
  P.zero = true;
  const T = R1_T(P), src = R1_map(P, 'logprobs', R1_CHAIN);
  let nud = null;
  const heads = R1_heads(P, [
    [['loss = -', WH], ['logprobs', C_.G], ['[range(n), Yb]', WH], ['.mean()', WH]],
    [['dlogprobs', C_.Y], [' = torch.zeros_like(', WH], ['logprobs', C_.G], [')', WH]],
    [['dlogprobs', C_.Y], ['[range(n), Yb] = ', WH], ['-1.0/n', C_.Y]]]);
  // 5 rows, dots, a brace 32; all 27 columns, because the picked cell differs per row
  const CW = 0.19, RH = 0.46, GT = 2.3, LX = -5.35, RX = 0.95, cy = r => GT - r * RH, DOTY = cy(R) - RH / 2 + 0.02;
  T('logprobs', LX + 0.2, GT + 0.3, 32, C_.G);
  T('Yb', -5.6, GT + 0.3, 26, C_.G, 'middle');
  const lC = [], rC = [], pk = [], rG = P.group(), vG = P.group();
  for (let r = 0; r < R; r++) {
    T(R1_ITOS[YB[r]], -5.6, cy(r) - RH / 2, 28, WH, 'middle');
    lC.push([...Array(27)].map((_, c) => { const x = R1_rect(P, LX + c * CW + 0.01, cy(r) - 0.015, CW - 0.02, RH - 0.03, {fill: SP.WHITE, 'fill-opacity': 0.08 + 0.5 * Math.min(1, 1 - Math.abs((LP[r] || [])[c] || 0) / 6)}); x.dataset.c = r + ':' + c; return x; }));
    rC.push([...Array(27)].map((_, c) => R1_rect(P, RX + c * CW + 0.01, cy(r) - 0.015, CW - 0.02, RH - 0.03, {fill: '#2a2a2a'}, rG)));
    pk.push([R1_rect(P, LX + YB[r] * CW, cy(r), CW, RH, {fill: 'none', stroke: WH, 'stroke-width': 0.03}), R1_rect(P, RX + YB[r] * CW, cy(r), CW, RH, {fill: 'none', stroke: WH, 'stroke-width': 0.03}, rG)]);
  }
  SP.vdots(P, LX + 13.5 * CW, DOTY); SP.vdots(P, -5.6, DOTY, null, C_.G); SP.vdots(P, RX + 13.5 * CW, DOTY, rG);
  SP.brace(P, -5.92, GT, -5.92, DOTY - 0.12, '32', {fs: 30, depth: 0.14, gap: 0.14, anchor: 'end'});
  const vT = [...Array(R)].map((_, r) => T('−0.031', RX + 27 * CW + 0.08, cy(r) - RH / 2, 19, C_.R, 'start', vG));
  const rS = T('', RX, GT + 0.3, 32, C_.Y);
  const lS = R1_arrow(P, -0.15, cy(2) - RH / 2, 0.75, cy(2) - RH / 2, C_.Y);
  // both grids under one brace
  const sb = SP.brace(P, LX, DOTY - 0.25, RX + 27 * CW, DOTY - 0.25, 'same shape', {fs: 28, depth: 0.16, gap: 0.2, color: C_.Y});
  const flash = R1_rect(P, 0, 0, CW, RH, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.05, opacity: 0});
  // his toy, and the loss
  const toy1 = R1_parts(P, [['loss = −(a + b + c) / 3', WH], ['    →    ', C_.D], ['d loss / d a = ', C_.G], ['−1/3', C_.Y]], -5.35, -2.85, 30);
  const lossL = T('loss', 4.7, -2.85, 30, C_.R, 'end'), lossT = T('', 4.85, -2.85, 44, C_.R);
  function frame(k, mv, t) {
    const at = R1_A(k, mv, t), own = R1_shape(n, 'b1', 'dlogprobs');
    R1_head(heads, k, mv, t);
    SP.fade(rG, k ? 1 : 0); SP.fade(rS, at(1, 0, [0, 0.3])); SP.fade(lS, at(1, 0, [0, 0.3]));
    const pl2 = at(2, 0);
    for (let r = 0; r < R; r++) {
      const e1 = at(1, 0, [0.1 * r, 0.5 + 0.1 * r]), e2 = at(2, 0, [0.12 * r, 0.5 + 0.12 * r]);
      rC[r].forEach((x, c) => { const p = c === YB[r]; SP.fade(x, e1); x.setAttribute('fill', p && e2 > 0 ? C_.R : '#2a2a2a'); x.setAttribute('fill-opacity', p && e2 > 0 ? 0.35 + 0.65 * e2 : 1); });
      SP.fade(pk[r][1], e1);
      lC[r].forEach((x, c) => SP.fade(x, c !== YB[r] ? SP.mix(1, 0.3, pl2) : 1));
      SP.fade(vT[r], at(2, 1, [0.1 * r, 0.6 + 0.1 * r]));
    }
    SP.fade(sb.path, at(1, 1)); SP.fade(sb.words, at(1, 1));
    R1_shapeT(rS, 'dlogprobs', own, '(32, 27)', C_.Y);
    SP.fade(toy1, at(2, 2));
    const pick = nud && YB[nud[0]] === nud[1], L = LOSS - (nud && pick ? 0.1 / 32 : 0);
    lossT.textContent = L.toFixed(nud ? 4 : 2);
    SP.fade(flash, nud ? 1 : 0);
    if (nud) { flash.setAttribute('x', LX + nud[1] * CW); flash.setAttribute('y', -cy(nud[0])); }
    R1_own(src, n, 'b1', ['dlogprobs'], R1_REF);
  }
  const pl = R1_plays(P, frame, {1: [[900, 0, 300], [500, 1]], 2: [[1000, 0, 300], [500, 1, 450], [600, 2]]},
    k => { if (k === 2) P.say('The loss is <em>' + LOSS.toFixed(4) + '</em>. Only the picked cells feed it.'); });
  P.svg.addEventListener('click', ev => {
    const d = ev.target.dataset && ev.target.dataset.c; if (!d) return;
    const [r, c] = d.split(':').map(Number); nud = [r, c]; pl.rest();
    const pick = YB[r] === c;
    P.say("logprobs[" + r + ", '" + R1_ITOS[c] + "'] + 0.1: loss " + (pick ? '<em>− 0.0031</em>, gradient −1/32' : '<em>no change</em>, gradient 0'));
  });
  P.press(0); frame(0, R1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['5:b1'] = {beats: [
  [/\bdlogprobs\s*=.*\b(zeros|zeros_like|one_hot)\b/],
  [/\bdlogprobs\s*\[.*\bYb\b.*\]\s*(=\s*-|-=)/, /\bdlogprobs\s*=.*one_hot\s*\(\s*Yb\b/]],
  show: ['dlogprobs = torch.zeros_like(logprobs)', 'dlogprobs[range(n), Yb] = -1.0/n'], checks: [2]};

// ---------- b2 · dprobs: back through the log (0:19:08) ----------
// Idea: back through a function, multiply the local slope by the gradient from above. The slope of log is 1/p, so a
// right letter with a low probability gets a big gradient.
// Quote: "it's taking the examples that have a very low probability" (0:20:46).
// Picture: the log curve with a dot you move and its tangent (slope 1/p); the 8 picked p of rows 0 to 7 all sit near
// 1/27, on the steep part. Right: a bracket with 1/p and a bar per row in beat 1, then times -1/32 = dprobs in beat 2.
// Moves: M17 (a dot on a curve, the slope answers), M20 (move the dot: the slope follows), M26 (1/p yellow, dlogprobs
// blue, in the code and the picture), M34 (the slope button, or the owner's own line, draws the mistake 1/logprobs).
STEPVIS['5:b2'] = n => {
  const C_ = R1_C, WH = SP.WHITE, PS = R1_D.p || Array(8).fill(1 / 27), YB = R1_D.Yb || Array(32).fill(0), R = 8;
  const P = stepPanel(['slope 1/p', '× dlogprobs'], 'Move the pointer over the curve, or click the slope button.', k => pl.go(k));
  P.zero = true;
  const T = R1_T(P), src = R1_map(P, 'probs', R1_CHAIN);
  let pp = 0.5, userWrong = false, cyc = null;
  const heads = R1_heads(P, [
    [['logprobs', C_.G], [' = ', WH], ['probs', C_.G], ['.log()', WH]],
    [['dprobs', C_.Y], [' = ', WH], ['(1.0 / probs)', C_.Y], [' * dlogprobs', C_.D]],
    [['dprobs', C_.Y], [' = ', WH], ['(1.0 / probs)', C_.Y], [' * ', WH], ['dlogprobs', C_.B]]]);
  // left: y = log p on p from 0 to 1
  const AX0 = -6.2, AX1 = -1.3, AY0 = -3.0, AY1 = 2.3, LM = -5.3, px = p => AX0 + p * (AX1 - AX0), py = v => AY1 + Math.max(LM, v) / -LM * (AY1 - AY0);
  const SX = AX1 - AX0, SY = (AY1 - AY0) / -LM;   // panel units per unit of p, per unit of log p
  R1_lineEl(P, {x1: AX0, x2: AX1 + 0.1, y1: -AY1, y2: -AY1, stroke: C_.D});
  R1_lineEl(P, {x1: AX0, x2: AX0, y1: -AY1, y2: -AY0, stroke: C_.D});
  [0.5, 1].forEach(p => T(String(p), px(p), AY1 + 0.28, 24, C_.G, 'middle'));
  T('p', AX1 + 0.2, AY1, 28, C_.Y);
  [-2, -4].forEach(v => T(String(v).replace('-', '−'), AX0 - 0.1, py(v), 24, C_.G, 'end'));
  let d = ''; for (let p = 0.005; p <= 1.0001; p += 0.0025) d += (d ? 'L' : 'M') + px(p).toFixed(3) + ' ' + (-py(Math.log(p))).toFixed(3);
  P.el('path', {d, fill: 'none', stroke: WH, 'stroke-width': 0.035});
  T('log p', px(0.8), py(Math.log(0.8)) - 0.45, 30, WH, 'middle');
  PS.forEach(p => P.el('circle', {cx: px(p), cy: -py(Math.log(p)), r: 0.06, fill: WH}));
  T('p ≈ 1/27', px(0.075), py(-3.9), 28, C_.G);
  const tan = R1_lineEl(P, {stroke: C_.Y, 'stroke-width': 0.04});
  const dot = P.el('circle', {r: 0.1, fill: C_.Y});
  const dotT = T('', px(0.3), py(-2.9), 30, C_.Y);
  // right: per row a tag, 1/p, then dprobs, and a bar. Numbers before their name. The bars keep their length: the second column is the first × −1/32.
  const MX = 0.75, RP = 0.5, TOP = 2.15;
  const rows = [...PS.map((_, r) => "p(" + R1_ITOS[YB[r]] + ")"), null];
  const M = SP.matrix(P, rows, ['', ''], {pitch: RP, colw: 1.1, fs: 28, head: -0.5, fmt: v => v}); SP.to(M.g, MX, TOP);
  const BX = MX + M.W + 0.25, BL = 6.85 - BX, MB = 1 / Math.min(...PS);
  const bars = PS.map((p, r) => SP.rect(P, BX, TOP + M.rowY(r) + 0.15, 0, 0.3, {}));
  const colA = T('', MX + M.colX(0), TOP + 0.5, 28, C_.Y, 'middle'), colB = T('', MX + M.colX(1) - 0.4, TOP + 0.5, 28, C_.Y);
  const mulT = R1_parts(P, [['× ', WH], ['−1/32', C_.B]], BX + BL, TOP + 0.5, 28, null, 'end');
  const zero = T('0', BX + 0.1, TOP + M.rowY(R), 28, C_.G);
  const wrongT = T('', 6.85, -2.95, 26, C_.R, 'end');
  function frame(k, mv, t) {
    const at = R1_A(k, mv, t);
    // the mistake 1/logprobs: from the button, or from the owner's own line
    const mine = R1_has(P, R1_B2W), wrong = userWrong || mine;
    if (cyc) cyc.to(wrong ? 1 : 0);
    R1_head(heads, k, mv, t);
    const x = px(pp), y = py(Math.log(pp));
    dot.setAttribute('cx', x); dot.setAttribute('cy', -y);
    R1_tangent(tan, x, y, (1 / pp) * SY / SX, 0.7); SP.fade(tan, k ? at(1, 0) * 0.7 + 0.3 : 0.3);
    dotT.textContent = 'slope 1/p = ' + (1 / pp).toFixed(1);
    colA.textContent = wrong ? '1/log p' : '1/p'; colA.setAttribute('fill', wrong ? C_.R : C_.Y);
    SP.fade(M.g, at(1, 1)); SP.fade(colA, at(1, 1));
    // the numbers fill the empty bracket row by row
    M.dash(k === 1 && mv < 2);
    const vals = PS.map(p => wrong ? 1 / Math.log(p) : 1 / p);
    PS.forEach((_, r) => {
      const a = M.cell[r][0], b = M.cell[r][1], g = vals[r], e = -g / 32;
      a.textContent = wrong ? g.toFixed(2).replace('-', '−') : g.toFixed(0); a.setAttribute('fill', wrong ? C_.R : SP.WHITE);
      SP.fade(a, at(1, 2, [r * 0.07, r * 0.07 + 0.45]) * SP.mix(1, 0.5, at(2, 1)));
      b.textContent = SP.sgn(e, wrong ? 3 : 2); b.setAttribute('fill', wrong ? C_.R : SP.vc(e, 2)); SP.fade(b, at(2, 1, [r * 0.07, r * 0.07 + 0.45]));
      const len = BL * Math.max(Math.abs(g) / MB, wrong ? 0.012 : 0) * at(1, 2, [r * 0.07, r * 0.07 + 0.45]);
      bars[r].setAttribute('width', len);
      const c = at(2, 1);
      bars[r].setAttribute('fill', wrong || c > 0.5 ? C_.R : R1_ramp(r, R));
    });
    SP.fade(mulT, at(2, 0));
    R1_shapeT(colB, 'dprobs', R1_shape(n, 'b2', 'dprobs'), '(32, 27)', C_.Y); SP.fade(colB, at(2, 1));
    SP.fade(zero, at(2, 2));
    wrongT.textContent = wrong && k ? (mine ? 'your line: ' : '') + '1/logprobs, not 1/probs' : '';
    R1_own(src, n, 'b2', ['dprobs'], R1_REF);
  }
  const pl = R1_plays(P, frame, {1: [[600, 0, 300], [500, 1, 300], [900, 2]], 2: [[500, 0, 300], [900, 1, 300], [350, 2]]},
    k => { if (k === 2) P.say('A low probability gets a big gradient. The other 26 cells per row stay <em>0</em>.'); });
  // the slope button is never locked: it draws the mistake on top of whatever step is shown (step 2 before any line)
  cyc = R1_cycle(P, ['slope 1/probs', 'slope 1/logprobs'], 0, i => { userWrong = !!i; clearTimeout(P.timer); frame(P.at || 2, R1_REST, 1);
    P.say(userWrong || R1_has(P, R1_B2W) ? '1/logprobs: <em>wrong</em>, about −0.25 in place of 21 to 56' : '1/probs: <em>right</em>, the slope of log p'); });
  P.svg.addEventListener('pointermove', ev => {
    const [x] = R1_xy(P, ev), p = (x - AX0) / SX; if (p < 0.01 || p > 1) return;
    pp = p; pl.rest();
    P.say('p = <em>' + p.toFixed(3) + '</em>: slope 1/p = <em>' + (1 / p).toFixed(1) + '</em>, × −1/32 = <em>' + R1_f(-1 / p / 32, 3) + '</em>');
  });
  P.press(0); frame(0, R1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
const R1_B2 = /\bdprobs\s*=(?=.*\bdlogprobs\b)(?=.*(\b(log)?probs\b|reciprocal))/;   // the mistake 1/logprobs unlocks too: the panel draws it
const R1_B2W = /\bdprobs\s*=.*(\/\s*\(?\s*logprobs\b|\blogprobs\s*\*\*\s*-|reciprocal\s*\(\s*logprobs\b)/;
UNLOCK['5:b2'] = {beats: [[R1_B2], [R1_B2]], show: ['dprobs = (1.0 / probs) * dlogprobs', 'dprobs = (1.0 / probs) * dlogprobs'], checks: [2]};

// ---------- b3 · dcounts_sum_inv: a broadcast column (0:22:17) ----------
// Idea: the 32 x 1 column was copied across 27 columns before the multiply. One number used in 27 places gets the sum
// of their 27 gradients: a broadcast going forward is a sum going backward.
// Quote: "looks like a single operation but actually is two operations" (0:23:39);
// "the gradients for all of its uses sum during back propagation" (0:25:34).
// Picture: left, his 3 x 3 toy: counts * a column that copies itself across; backward, counts * dprobs per cell, then
// each row slides into its sum. Right, the same two moves on row 0 of the batch, shortened: counts_sum_inv[0] copied,
// the products, which slide into one cell; that cell drops into bar 0 of the 32 x 1 dcounts_sum_inv (it fits: yours).
// Moves: M31 (copy then multiply; multiply then sum), M20 (click a toy dprobs cell: only its row's sum moves),
// M37 (row 0 is the running example), M29 (the reference stays as an outline when your bars come back).
STEPVIS['5:b3'] = n => {
  const C_ = R1_C, WH = SP.WHITE, A = [[2, 1, 4], [3, 2, 1], [1, 5, 2]], REF = R1_D.dcsi || Array(32).fill(0), VAL = [0, 1, 2, -1];
  const CN = R1_D.counts0 || Array(27).fill(0), DP = R1_D.dprobs0 || Array(27).fill(0), CS0 = (R1_D.cs || [11.056])[0], Y0 = (R1_D.Yb || [8])[0];
  const G = [[1, 0, 2], [0, 1, 1], [2, 1, 0]];
  const P = stepPanel(['counts * dprobs', '.sum(1, keepdim)'], 'Click a dprobs cell of the toy to change it.', k => pl.go(k));
  P.zero = true;
  const T = R1_T(P), src = R1_map(P, 'counts_sum_inv', ['hpreact', 'h', 'logits', 'norm_logits', 'counts', 'counts_sum_inv', 'probs', 'logprobs', 'loss']);
  const heads = R1_heads(P, [
    [['probs', C_.G], [' = ', WH], ['counts', C_.G], [' * ', WH], ['counts_sum_inv', C_.G]],
    [['dcounts_sum_inv', C_.Y], [' = (', WH], ['counts', C_.G], [' * ', WH], ['dprobs', C_.B], [')', WH], ['.sum(1, keepdim=True)', C_.D]],
    [['dcounts_sum_inv', C_.Y], [' = (', WH], ['counts', C_.G], [' * ', WH], ['dprobs', C_.B], [')', WH], ['.sum(1, keepdim=True)', C_.Y]]]);
  const CS = 0.6, cell = (x0, top, r, c, a, par) => R1_rect(P, x0 + c * CS + 0.02, top - r * CS - 0.02, CS - 0.04, CS - 0.04, a, par);
  const num = (x0, top, r, c, s, color, par) => { const t = T(s, x0 + c * CS + CS / 2, top - r * CS - CS / 2, 26, color, 'middle', par); t.style.pointerEvents = 'none'; return t; };
  // the toy, forward, in grey: counts * a column that copies itself across
  const fG = P.group(), T1 = 2.45, AX = -6.5, BX = -4.2;
  T('counts', AX, T1 + 0.28, 26, C_.G, 'start', fG);
  T('counts_sum_inv, copied', BX, T1 + 0.28, 26, C_.G, 'start', fG);
  A.forEach((row, r) => row.forEach((v, c) => { cell(AX, T1, r, c, {fill: C_.G, 'fill-opacity': 0.1 + 0.3 * v / 5}, fG); num(AX, T1, r, c, String(v), WH, fG); }));
  T('*', AX + 3 * CS + 0.2, T1 - 1.5 * CS, 30, WH, 'middle', fG);
  const inv = A.map(row => '1/' + row.reduce((a, b) => a + b, 0));
  [0, 1, 2].forEach(c => A.forEach((_, r) => {
    cell(BX, T1, r, c, c ? {fill: 'none', stroke: C_.G, 'stroke-width': 0.02, 'stroke-dasharray': '0.06 0.05'} : {fill: C_.G, 'fill-opacity': 0.25, stroke: C_.G, 'stroke-width': 0.025}, fG);
    num(BX, T1, r, c, inv[r], c ? C_.D : WH, fG);
  }));
  // the toy, backward: dprobs, the products, the row sums
  const T2 = -0.2, GX = -6.5, QX = -4.2, SX = -1.75, bG = P.group();
  T('dprobs', GX, T2 + 0.28, 26, C_.B, 'start', bG);
  const gC = G.map((row, r) => row.map((_, c) => { const x = cell(GX, T2, r, c, {}, bG); x.dataset.c = r + ':' + c; x.style.cursor = 'pointer'; return x; }));
  const gT = G.map((row, r) => row.map((_, c) => num(GX, T2, r, c, '', WH, bG)));
  R1_arrow(P, GX + 3 * CS + 0.08, T2 - 1.5 * CS, QX - 0.08, T2 - 1.5 * CS, WH, bG);
  T('counts * dprobs', QX, T2 + 0.28, 26, WH, 'start', bG);
  const qC = G.map((row, r) => row.map((_, c) => cell(QX, T2, r, c, {fill: C_.Y}, bG)));
  const qT = G.map((row, r) => row.map((_, c) => num(QX, T2, r, c, '', WH, bG)));
  const arr = G.map((row, r) => row.map(() => R1_rect(P, 0, 0, CS - 0.04, CS - 0.04, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.03})));
  const sC = G.map((_, r) => cell(SX, T2, r, 0, {fill: C_.Y, 'fill-opacity': 0.25, stroke: C_.Y, 'stroke-width': 0.03}));
  const sT = G.map((_, r) => num(SX, T2, r, 0, '', C_.Y));
  const sL = T('sum(1)', SX + CS / 2, T2 + 0.28, 26, C_.Y, 'middle');
  // right: row 0 of the batch, shortened; the slots keep the one cell that is not 0
  const SL = [0, 1, 2, 3, null, Y0, null, 26], RX = 0.65, RW = 0.56, rx = i => RX + i * RW, RH = 0.42, RA = 2.45, RB = 1.5, rG = P.group();
  const rowCap = T('row 0: 1/' + CS0.toFixed(1) + ', copied', RX, RA + 0.28, 26, C_.G, 'start', rG);
  SL.forEach((j, i) => {
    if (j === null) { SP.hdots(P, rx(i) + RW / 2, RA - RH / 2, rG); return; }
    R1_rect(P, rx(i) + 0.03, RA, RW - 0.06, RH, i ? {fill: 'none', stroke: C_.G, 'stroke-width': 0.016, 'stroke-dasharray': '0.05 0.04'} : {fill: C_.G, 'fill-opacity': 0.4}, rG);
  });
  const pL = T('counts * dprobs', RX, RB + 0.28, 26, WH, 'start', rG);
  const prod = CN.map((c, j) => c * DP[j]);
  const pC = SL.map((j, i) => {
    if (j === null) { SP.hdots(P, rx(i) + RW / 2, RB - RH / 2, rG); return null; }
    const x = R1_rect(P, rx(i) + 0.03, RB, RW - 0.06, RH, {fill: prod[j] < 0 ? C_.R : '#2a2a2a', stroke: j === Y0 ? WH : 'none', 'stroke-width': 0.025}, rG);
    T(prod[j] ? R1_ITOS[j] : '0', rx(i) + RW / 2, RB - RH / 2, 24, prod[j] ? WH : C_.D, 'middle', rG);
    return x;
  });
  const brA = SP.brace(P, rx(0), RB - RH - 0.06, rx(SL.length), RB - RH - 0.06, '27', {parent: rG, fs: 28, depth: 0.12, gap: 0.14});
  const slide = SL.map(j => j === null ? null : R1_rect(P, 0, 0, RW - 0.06, RH, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.025}));
  const SY = 0.45, sumC = R1_rect(P, rx(0) + 0.03, SY, RW - 0.06, RH, {fill: C_.Y, 'fill-opacity': 0.35, stroke: C_.Y, 'stroke-width': 0.03});
  const sumT = T('', rx(1) + 0.1, SY - RH / 2, 34, C_.Y);
  // the 32 rows of dcounts_sum_inv: 8, dots, the last. Bar 0 sits under the sum cell.
  const BS = [0, 1, 2, 3, 4, 5, 6, 7, null, 31], BW = 5.0 / BS.length, BY = -0.75, BH = 2.9, bx = i => RX + i * BW, dG = P.group();
  const title = T('', rx(1) + 1.3, SY - RH / 2, 26, C_.Y);
  R1_lineEl(P, {x1: RX - 0.05, x2: bx(BS.length), y1: -BY, y2: -BY, stroke: C_.D}, dG);
  const refB = BS.map((j, i) => j === null ? null : R1_rect(P, bx(i) + 0.04, 0, BW - 0.08, 0, {fill: 'none', stroke: C_.G, 'stroke-width': 0.015}, dG));
  const ownB = BS.map((j, i) => j === null ? null : R1_rect(P, bx(i) + 0.04, 0, BW - 0.08, 0, {}, dG));
  SP.hdots(P, bx(8) + BW / 2, BY - 0.3, dG);
  const ring = R1_rect(P, bx(0), BY + 0.06, BW, 0, {fill: 'none', stroke: WH, 'stroke-width': 0.025}, dG);
  const brB = SP.brace(P, RX, BY - BH * 0.55 - 0.15, bx(BS.length), BY - BH * 0.55 - 0.15, '32', {parent: dG, fs: 28, depth: 0.12, gap: 0.14});
  const drop = R1_rect(P, 0, 0, RW - 0.06, RH, {fill: C_.Y, 'fill-opacity': 0.5});
  function frame(k, mv, t) {
    const at = R1_A(k, mv, t), own = R1_vals(n, 'b3', 'dcounts_sum_inv'), mine = own && own.length === 32 ? own : null, m = at(2, 0);
    R1_head(heads, k, mv, t);
    SP.dim(fG, at(1, 0), 0.45); SP.fade(bG, at(1, 1, [0, 0.4])); SP.fade(rG, at(1, 2));
    G.forEach((row, r) => row.forEach((g, c) => {
      gC[r][c].setAttribute('fill', C_.B); gC[r][c].setAttribute('fill-opacity', 0.1 + 0.45 * Math.min(1, Math.abs(g) / 2)); gT[r][c].textContent = String(g).replace('-', '−');
      const e = at(1, 1, [0.25 + 0.07 * (r * 3 + c), 0.4 + 0.07 * (r * 3 + c)]), q = A[r][c] * g;
      qC[r][c].setAttribute('fill-opacity', 0.08 + 0.3 * Math.min(1, Math.abs(q) / 10)); SP.fade(qC[r][c], e); qT[r][c].textContent = String(q).replace('-', '−'); SP.fade(qT[r][c], e);
      // step 2: a copy of each product slides right into its row's sum cell
      arr[r][c].setAttribute('x', SP.mix(QX + c * CS, SX, m) + 0.02); arr[r][c].setAttribute('y', -(T2 - r * CS - 0.02));
      SP.fade(arr[r][c], k === 2 && mv === 0 && m > 0 && m < 1 ? 1 : 0);
    }));
    const sumE = at(2, 1);
    G.forEach((row, r) => { sT[r].textContent = String(row.reduce((a, g, c) => a + A[r][c] * g, 0)).replace('-', '−'); SP.fade(sT[r], sumE); SP.fade(sC[r], sumE); });
    SP.fade(sL, sumE);
    // row 0: the products slide left into one cell, then it drops into bar 0
    SL.forEach((j, i) => {
      if (j === null) return;
      slide[i].setAttribute('x', SP.mix(rx(i), rx(0), m) + 0.03); slide[i].setAttribute('y', -SP.mix(RB, SY, m));
      SP.fade(slide[i], k === 2 && mv === 0 && m > 0 && m < 1 ? 1 : 0);
    });
    const s0 = mine ? mine[0] : REF[0];
    SP.fade(sumC, sumE); sumT.textContent = SP.sgn(s0, 2); SP.fade(sumT, sumE);
    R1_shapeT(title, 'dcounts_sum_inv', R1_shape(n, 'b3', 'dcounts_sum_inv'), '(32, 1)', C_.Y); SP.fade(title, at(2, 2));
    SP.fade(dG, at(2, 2, [0, 0.2]));
    const bar = (v, r) => { const h = Math.min(BH * 0.6, Math.abs(v) * BH); r.setAttribute('y', v < 0 ? -BY : -(BY + h)); r.setAttribute('height', h); };
    BS.forEach((j, i) => {
      if (j === null) return;
      const v = REF[j], w = mine ? mine[j] : v, e = i ? at(2, 2, [0.3 + 0.05 * i, 0.55 + 0.05 * i]) : at(2, 2, [0.15, 0.35]);
      bar(w * e, ownB[i]); bar(v, refB[i]); SP.fade(refB[i], mine && k === 2 ? 1 : 0);
      ownB[i].setAttribute('fill', mine && Math.abs(mine[j] - v) > 1e-3 ? C_.R : i ? C_.Y : C_.Y); ownB[i].setAttribute('fill-opacity', i ? 0.7 : 1);
    });
    ring.setAttribute('y', -(BY + 0.06)); ring.setAttribute('height', Math.min(BH * 0.6, Math.abs(s0) * BH) + 0.12); SP.fade(ring, at(2, 2, [0.3, 0.5]));
    const dr = at(2, 2, [0, 0.3]);
    SP.put(drop, [rx(0) + 0.03, SP.mix(SY - RH, BY - RH, dr), RW - 0.06, RH]); SP.fade(drop, k === 2 && mv === 2 && dr < 1 ? 1 : 0);
    R1_own(src, n, 'b3', ['dcounts_sum_inv'], R1_REF);
  }
  const pl = R1_plays(P, frame, {1: [[500, 0, 300], [1100, 1, 300], [600, 2]], 2: [[900, 0, 300], [500, 1, 300], [1200, 2]]});
  P.svg.addEventListener('click', ev => {
    const d = ev.target.dataset && ev.target.dataset.c; if (!d) return;
    const open = R1_open(P, 2); if (!P.at && !open) return;
    const [r, c] = d.split(':').map(Number); G[r][c] = VAL[(VAL.indexOf(G[r][c]) + 1) % VAL.length];
    clearTimeout(P.timer); if (open && P.at < 2) P.press(2); pl.rest();
    if (open) P.say('dprobs[' + r + ', ' + c + '] = ' + String(G[r][c]).replace('-', '−') + ': row ' + r + ' sums to <em>' + sT[r].textContent + '</em>. The other rows stay.');
  });
  P.press(0); frame(0, R1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
const R1_B3 = /\bdcounts_sum_inv\s*=(?=.*\bcounts\b)(?=.*\bdprobs\b)/;
UNLOCK['5:b3'] = {beats: [[R1_B3],
  [/\bdcounts_sum_inv\s*=(?=.*\bcounts\b)(?=.*\bdprobs\b).*\bsum\s*\((?:.*,)?\s*(dim\s*=\s*)?-?1\b.*(keepdims?\s*=\s*True|\[\s*:\s*,\s*None\s*\]|unsqueeze|view|reshape)/]],
  show: ['dcounts_sum_inv = (counts * dprobs).sum(1, keepdim=True)', 'dcounts_sum_inv = (counts * dprobs).sum(1, keepdim=True)'], checks: [2]};

// ---------- b4 · dcounts: two branches add up (0:26:32) ----------
// Idea: counts is used twice, straight into probs and through counts_sum. Each use sends a gradient back and the two
// add. The row sum sends its gradient to every cell it summed: a sum going forward is a broadcast going backward.
// Quote: "counts is a node that is being used twice" (0:27:42); "an addition is a router of gradient" (0:30:47).
// Picture: the graph, counts with a short arrow and a long arrow to probs; a red gradient dot runs back along each.
// Under it, row 0 of the batch as three shortened rows: branch 1, branch 2 (one number copied to all 27), dcounts.
// Moves: M25 (two arrivals add), M24 run backward (the dot), M34 (switch += to =: branch 1 is lost).
STEPVIS['5:b4'] = n => {
  const C_ = R1_C, WH = SP.WHITE, Y0 = (R1_D.Yb || [8])[0], CSI = (R1_D.csi || [0.0904])[0], DP = R1_D.dprobs0 || Array(27).fill(0), DCS = R1_D.dcs || Array(32).fill(0.00283);
  const P = stepPanel(['branch 1', 'dcounts_sum', 'branch 2 +='], 'Click the dcounts button to switch += and =.', k => pl.go(k));
  P.zero = true;
  const T = R1_T(P), NOW = 'counts · counts_sum', src = R1_map(P, NOW, ['hpreact', 'h', 'logits', 'norm_logits', NOW, 'probs', 'logprobs', 'loss']);
  let plus = true, cyc = null, seen = false;
  const heads = R1_heads(P, [
    [['counts', WH], [' → probs, and ', C_.D], ['counts', WH], [' → counts_sum → counts_sum_inv → probs', C_.D]],
    [['dcounts', C_.Y], [' = ', WH], ['counts_sum_inv', C_.G], [' * ', WH], ['dprobs', C_.B]],
    [['dcounts_sum', C_.O], [' = ', WH], ['(-counts_sum**-2)', C_.Y], [' * ', WH], ['dcounts_sum_inv', C_.B]],
    [['dcounts ', C_.Y], ['+=', C_.Y], [' torch.ones_like(counts) * ', WH], ['dcounts_sum', C_.O]]]);
  // the graph
  const node = (s, x, y, c) => T(s, x, y, 28, c, 'middle');
  const NC = [-5.7, 1.85], NP = [5.6, 1.85], NS = [-2.3, 1.0], NI = [1.6, 1.0], RT = 2.5;
  node('counts', NC[0], NC[1], WH); node('probs', NP[0], NP[1], WH);
  const nS = node('counts_sum', NS[0], NS[1], C_.D), nI = node('counts_sum_inv', NI[0], NI[1], C_.D);
  const pts1 = [[NP[0] - 0.6, NP[1] + 0.2], [NP[0] - 0.6, RT], [NC[0] + 0.7, RT], [NC[0] + 0.7, NC[1] + 0.2]];
  const path2 = [[NC[0] + 0.7, NC[1] - 0.2], [NC[0] + 0.7, NS[1]], [NS[0] - 0.95, NS[1]]], path3 = [[NS[0] + 0.95, NS[1]], [NI[0] - 1.2, NI[1]]], path4 = [[NI[0] + 1.2, NI[1]], [NP[0] - 0.6, NI[1]], [NP[0] - 0.6, NP[1] - 0.2]];
  const poly = pa => P.el('polyline', {points: pa.map(([x, y]) => x + ',' + -y).join(' '), fill: 'none', stroke: C_.D, 'stroke-width': 0.03});
  const e1 = poly(pts1), lines = [path2, path3, path4].map(poly);
  const b1L = T('branch 1', 0, RT + 0.27, 28, C_.B, 'middle');
  const b2N = T('branch 2', (NS[0] + NI[0]) / 2, NS[1] + 0.28, 26, C_.O, 'middle');
  const b2L = T('', NS[0] - 1.0, NS[1] - 0.42, 26, C_.O, 'start');
  const dot = P.el('circle', {r: 0.11, fill: C_.B});
  // a point on a polyline at e (0..1)
  const along = (pts, e) => { const L = []; let tot = 0; for (let i = 1; i < pts.length; i++) { const d = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); L.push(d); tot += d; }
    let s = e * tot; for (let i = 1; i < pts.length; i++) { if (s <= L[i - 1]) { const f = L[i - 1] ? s / L[i - 1] : 0; return [SP.mix(pts[i - 1][0], pts[i][0], f), SP.mix(pts[i - 1][1], pts[i][1], f)]; } s -= L[i - 1]; } return pts[pts.length - 1]; };
  // row 0: three rows, shortened: the label cell stays in view. A row appears when it is filled.
  const SL = [0, 1, 2, 3, null, Y0, null, 26], CX = -4.5, CW = 0.5, RH = 0.46, rowY = [-0.1, -0.95, -1.8];
  const rowG = rowY.map(() => P.group());
  const rowL = [['branch 1', C_.B], ['branch 2', C_.O], ['dcounts', C_.Y]].map(([s, c], i) => T(s, -6.66, rowY[i] - RH / 2, 28, c, 'start', rowG[i]));
  const head0 = T('row 0', -6.66, rowY[0] + 0.26, 22, C_.G);
  const lets = P.group(); SL.forEach((j, i) => { if (j !== null) T(R1_ITOS[j], CX + i * CW + CW / 2, rowY[0] + 0.24, 22, j === Y0 ? WH : C_.G, 'middle', lets); });
  const cells = rowY.map((y, ri) => SL.map((j, i) => { if (j === null) { SP.hdots(P, CX + i * CW + CW / 2, y - RH / 2, rowG[ri]); return null; } return R1_rect(P, CX + i * CW + 0.03, y, CW - 0.06, RH, {stroke: j === Y0 ? WH : 'none', 'stroke-width': 0.025}, rowG[ri]); }));
  const src1 = R1_rect(P, CX - 0.48, rowY[1], 0.4, RH, {fill: C_.O});
  const plusT = T('+', CX + 2 * CW, (rowY[1] + rowY[2]) / 2 - RH / 2 + 0.04, 30, WH, 'middle');
  const br = SP.brace(P, CX, rowY[2] - RH - 0.08, CX + SL.length * CW, rowY[2] - RH - 0.08, '27', {fs: 28, depth: 0.12, gap: 0.14});
  // the numbers: the label cell and the 26 others
  const NX = [1.8, 4.6];
  const colH = [T("at '" + R1_ITOS[Y0] + "'", NX[0], rowY[0] + 0.26, 24, C_.G, 'middle'), T('the other 26', NX[1], rowY[0] + 0.26, 24, C_.G, 'middle')];
  const vT = rowY.map((y, ri) => NX.map(x => T('', x, y - RH / 2, 30, WH, 'middle', rowG[ri])));
  const lostT = T('', 6.81, -3.05, 26, C_.R, 'end');
  function frame(k, mv, t) {
    const at = R1_A(k, mv, t), ownS = R1_vals(n, 'b4', 'dcounts_sum'), dcs = ownS && ownS.length === 32 ? ownS[0] : DCS[0];
    // the owner's own line `dcounts = …` (= in place of +=): draw that mistake once, the button can switch back
    const mine = R1_has(P, R1_B4W); if (mine && !seen && cyc) { plus = false; cyc.to(1); } seen = mine;
    R1_head(heads, k, mv, t);
    // the gradient dot: beat 1 along the short arrow, beat 2 from counts_sum_inv to counts_sum, beat 3 on to counts
    const pts2 = [...path3].reverse(), pts3 = [...path2].reverse(), mvs = mv === 0;
    const p = k === 1 ? along(pts1, at(1, 0)) : k === 2 ? along(pts2, at(2, 0)) : k === 3 ? along(pts3, at(3, 0)) : [0, 0];
    dot.setAttribute('cx', p[0]); dot.setAttribute('cy', -p[1]); SP.fade(dot, k && mvs ? 1 : 0); dot.setAttribute('fill', k === 1 ? C_.B : C_.O);
    e1.setAttribute('stroke', k >= 1 ? C_.B : C_.D); SP.fade(b1L, at(1, 0, [0.6, 1]));
    lines[1].setAttribute('stroke', k >= 2 ? C_.O : C_.D); lines[0].setAttribute('stroke', k >= 3 ? C_.O : C_.D); SP.fade(b2N, at(2, 0, [0.6, 1]));
    nI.setAttribute('fill', k >= 2 ? WH : C_.D); nS.setAttribute('fill', k >= 2 ? C_.O : C_.D);
    b2L.textContent = 'dcounts_sum[0] = ' + R1_e(dcs); SP.fade(b2L, at(2, 1));
    // branch 1: only the label cell is not 0; branch 2: one number copied to all 27 cells; dcounts: their sum
    const br1 = DP.map(v => CSI * v), sum = br1.map(v => (plus ? v : 0) + dcs);
    const tone = (x, c, v, m) => { x.setAttribute('fill', c); x.setAttribute('fill-opacity', 0.08 + 0.92 * Math.min(1, Math.abs(v) / m)); };   // branch colour, brightness = size
    const e1R = at(1, 1), e3a = at(3, 1), e3b = at(3, 2);
    SP.fade(rowG[0], (plus ? 1 : 0.4) * (e1R > 0 ? 1 : 0)); SP.fade(rowG[1], e3a > 0 ? 1 : 0); SP.fade(rowG[2], e3b > 0 ? 1 : 0);
    [head0, lets, ...colH].forEach(x => SP.fade(x, e1R));
    SL.forEach((j, i) => {
      if (j === null) return;
      const v = i / SL.length;
      tone(cells[0][i], C_.B, br1[j], 0.16); SP.fade(cells[0][i], at(1, 1, [0.5 * v, 0.5 + 0.5 * v]));
      tone(cells[1][i], C_.O, dcs, 0.006); SP.fade(cells[1][i], at(3, 1, [0.4 * v, 0.6 + 0.4 * v]));
      tone(cells[2][i], C_.Y, sum[j], 0.16); SP.fade(cells[2][i], e3b);
    });
    SP.fade(src1, k === 3 && mv === 1 ? 1 - at(3, 1, [0.7, 1]) : 0);
    SP.fade(plusT, e3b); plusT.textContent = plus ? '+' : '='; SP.fade(br.path, e1R); SP.fade(br.words, e1R); SP.to(br.g, 0, e3b > 0 ? 0 : e3a > 0 ? 0.85 : 1.7);
    const row = (i, a, b, e) => { vT[i][0].textContent = a; vT[i][1].textContent = b; vT[i].forEach(x => SP.fade(x, e)); };
    row(0, R1_e(br1[Y0]), '0', at(1, 2));
    row(1, R1_e(dcs), R1_e(dcs), at(3, 1, [0.6, 1]));
    row(2, R1_e(sum[Y0]), R1_e(dcs), e3b);
    vT[0].forEach(x => x.setAttribute('fill', plus ? WH : C_.D)); vT[2][0].setAttribute('fill', plus ? WH : C_.R);
    lostT.textContent = plus ? '' : (mine ? 'your line uses =: ' : 'with =, ') + 'branch 1 is lost'; SP.fade(lostT, e3b);
    R1_own(src, n, 'b4', ['dcounts_sum', 'dcounts'], R1_REF);
  }
  const pl = R1_plays(P, frame, {1: [[900, 0, 300], [700, 1, 300], [350, 2]], 2: [[800, 0, 300], [400, 1]], 3: [[700, 0, 300], [900, 1, 300], [600, 2]]});
  cyc = R1_cycle(P, ['dcounts += …', 'dcounts = …'], 0, i => { plus = !i; clearTimeout(P.timer); if (!R1_open(P, 3)) { pl.rest(); return; } P.press(3); pl.rest();
    P.say(plus ? "+=: <em>both branches</em>, the label cell " + R1_f(CSI * DP[Y0] + DCS[0], 4) : "=: branch 2 only, the label cell <em>+" + DCS[0].toFixed(5) + '</em>. The check fails.'); });
  P.press(0); frame(0, R1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
// the mistake: a line sets dcounts to branch 2 alone, and no later line sets or adds to dcounts
const R1_B4W = /^dcounts\s*=(?!.*\bdcounts\b)(?!.*\b(counts_sum_inv|dprobs)\b)(?=.*\bdcounts_sum\b)(?![^]*\ndcounts\s*(\+?=|\.add_))/m;
UNLOCK['5:b4'] = {beats: [
  [/\bdcounts\s*=\s*(?!dcounts\b)(?=.*\bcounts_sum_inv\b)(?=.*\bdprobs\b)/],
  [/\bdcounts_sum\s*=(?=.*\bcounts_sum\b)(?=.*\bdcounts_sum_inv\b)/],
  [/\bdcounts\s*(\+=|=\s*dcounts\s*\+).*\bdcounts_sum\b/, /\bdcounts\s*=(?!.*\bdcounts\b)(?=.*\bdcounts_sum\b)/]],   // the = mistake unlocks too: the panel draws it
  show: ['dcounts = counts_sum_inv * dprobs', 'dcounts_sum = (-counts_sum**-2) * dcounts_sum_inv', 'dcounts += torch.ones_like(counts) * dcounts_sum'],
  checks: [2, 3]};

// ---------- b5 · dnorm_logits: back through exp (0:32:29) ----------
// Idea: the slope of e^x is e^x, and that number is already stored as counts, so reuse it. Times the gradient from above.
// Quote: "it's famously just e to the x" (0:32:41); "we may as well potentially just reuse counts" (0:32:51).
// Picture: y = e^x with the 27 norm_logits of row 0 as dots; each dot's height is its slope. Right: shortened bars, counts
// (the slopes) in beat 1, then times dcounts = dnorm_logits under them in beat 2.
// Moves: M17 (a dot on a curve, the slope answers), M20 (move the dot: slope and height move together), M26.
STEPVIS['5:b5'] = n => {
  const C_ = R1_C, WH = SP.WHITE, NL = R1_D.norm0 || Array(27).fill(-1), CN = R1_D.counts0 || NL.map(Math.exp), DN = R1_D.dnorm0 || Array(27).fill(0), Y0 = (R1_D.Yb || [8])[0];
  const P = stepPanel(['slope = counts', '× dcounts'], 'Move the pointer over the curve.', k => pl.go(k));
  P.zero = true;
  const T = R1_T(P), src = R1_map(P, 'norm_logits', R1_CHAIN);
  let xp = -0.8;
  const heads = R1_heads(P, [
    [['counts', WH], [' = ', WH], ['norm_logits', C_.G], ['.exp()', WH]],
    [['dnorm_logits', C_.Y], [' = ', WH], ['counts', C_.Y], [' * dcounts', C_.D]],
    [['dnorm_logits', C_.Y], [' = ', WH], ['counts', C_.Y], [' * ', WH], ['dcounts', C_.B]]]);
  const AX0 = -6.3, AX1 = -1.0, AY0 = -2.7, AY1 = 2.6, XL = -2.6, XR = 0.4, YM = 1.5;
  const px = v => AX0 + (v - XL) / (XR - XL) * (AX1 - AX0), py = v => AY0 + v / YM * (AY1 - AY0), SXu = (AX1 - AX0) / (XR - XL), SYu = (AY1 - AY0) / YM;
  R1_lineEl(P, {x1: AX0, x2: AX1, y1: -AY0, y2: -AY0, stroke: C_.D});
  R1_lineEl(P, {x1: px(0), x2: px(0), y1: -AY0, y2: -AY1, stroke: C_.K});
  [-2, -1, 0].forEach(v => T(String(v).replace('-', '−'), px(v), AY0 - 0.28, 24, C_.G, 'middle'));
  T('1', px(0) - 0.1, py(1), 24, C_.G, 'end');
  T('norm_logits', AX1, AY0 - 0.68, 26, C_.G, 'end');
  let d = ''; for (let v = XL; v <= XR + 1e-9; v += 0.02) d += (d ? 'L' : 'M') + px(v).toFixed(3) + ' ' + (-py(Math.exp(v))).toFixed(3);
  P.el('path', {d, fill: 'none', stroke: WH, 'stroke-width': 0.035});
  const ex = T('e', px(0.27), py(Math.exp(0.3)) + 0.05, 34, WH, 'end'); sv('tspan', {dy: -0.12, 'font-size': 26 * 0.0115}, ex).textContent = 'x';
  const hts = NL.map(() => R1_lineEl(P, {stroke: C_.Y, 'stroke-width': 0.02}));
  NL.forEach((v, j) => P.el('circle', {cx: px(v), cy: -py(Math.exp(v)), r: 0.05, fill: j === Y0 ? WH : C_.G}));
  const tan = R1_lineEl(P, {stroke: C_.Y, 'stroke-width': 0.04});
  const hgt = R1_lineEl(P, {stroke: C_.Y, 'stroke-width': 0.03, 'stroke-dasharray': '0.06 0.05'});
  const dot = P.el('circle', {r: 0.1, fill: C_.Y});
  // the tag sits in the empty corner above the curve, off the stems
  const dotT = T('', AX0 + 0.1, 2.3, 30, C_.Y);
  // right: 8, 'h', dots, the last. The counts stay; dnorm_logits comes under them.
  const SL = [0, 1, 2, 3, 4, 5, 6, 7, Y0, null, 26], BX = 0.75, BW = 0.55, x = i => BX + i * BW, UY = 0.75, HC = 1.65, LY = -0.95, HD = 1.45 / 0.031, cG = P.group(), nG = P.group();
  const NUM = [0, 2, 4, 6, 8];
  T('counts', x(2) + 0.1, 2.3, 30, C_.Y, 'start', cG);
  R1_lineEl(P, {x1: BX - 0.05, x2: x(SL.length), y1: -UY, y2: -UY, stroke: C_.D}, cG);
  const cB = SL.map((j, i) => j === null ? (SP.hdots(P, x(i) + BW / 2, UY + 0.3, cG), null) : R1_rect(P, x(i) + 0.04, UY, BW - 0.08, 0, {fill: R1_ramp(i, SL.length)}, cG));
  SL.forEach((j, i) => { if (j !== null) T(R1_ITOS[j], x(i) + BW / 2, UY - 0.22, 22, j === Y0 ? WH : C_.G, 'middle', cG); });
  const cT = SL.map((j, i) => j === null ? null : T(CN[j].toFixed(2), x(i) + BW / 2, UY + CN[j] * HC + 0.2, 19, WH, 'middle', cG));
  const mulT = R1_parts(P, [['× ', WH], ['dcounts', C_.B]], x(SL.length), 0.18, 28, null, 'end');
  const nmT = T('', BX, 0.18, 28, C_.Y);
  R1_lineEl(P, {x1: BX - 0.05, x2: x(SL.length), y1: -LY, y2: -LY, stroke: C_.D}, nG);
  const dB = SL.map((j, i) => j === null ? (SP.hdots(P, x(i) + BW / 2, LY + 0.15, nG), null) : R1_rect(P, x(i) + 0.04, LY, BW - 0.08, 0, {}, nG));
  const dT = NUM.map(i => T(R1_e(DN[SL[i]]), x(i) + BW / 2, LY + 0.42, 19, DN[SL[i]] < 0 ? C_.R : C_.B, 'middle', nG));
  const brG = P.group(), br = SP.brace(P, BX, LY - 1.62, x(SL.length), LY - 1.62, '27', {parent: brG, fs: 28, depth: 0.12, gap: 0.14});
  function frame(k, mv, t) {
    const at = R1_A(k, mv, t);
    R1_head(heads, k, mv, t);
    NL.forEach((v, j) => { R1_seg(hts[j], px(v), AY0, px(v), py(Math.exp(v))); SP.fade(hts[j], SP.mix(0.6 * at(1, 0, [0.5 * j / 27, 0.5 + 0.5 * j / 27]), 0.12, at(1, 2))); });
    const X = px(xp), y = py(Math.exp(xp));
    dot.setAttribute('cx', X); dot.setAttribute('cy', -y);
    R1_tangent(tan, X, y, Math.exp(xp) * SYu / SXu, 0.8); SP.fade(tan, k ? 0.3 + 0.7 * at(1, 0) : 0.3);
    R1_seg(hgt, X, AY0, X, y); SP.fade(hgt, at(1, 0));
    dotT.textContent = 'slope = height = ' + Math.exp(xp).toFixed(2);
    SP.fade(cG, at(1, 1, [0, 0.3]));
    cB.forEach((r, i) => { if (!r) return; const h = CN[SL[i]] * HC * at(1, 1, [0.06 * i, 0.4 + 0.06 * i]); r.setAttribute('y', -(UY + h)); r.setAttribute('height', h); });
    cT.forEach(c => c && SP.fade(c, at(1, 2)));
    SP.dim(cG, at(2, 0), 0.55, at(1, 1, [0, 0.3]));
    SP.fade(mulT, at(2, 0)); SP.fade(nG, at(2, 1, [0, 0.2])); SP.fade(brG, at(2, 1, [0, 0.2]));
    dB.forEach((r, i) => { if (!r) return; const v = DN[SL[i]] * HD * at(2, 1, [0.05 * i, 0.5 + 0.05 * i]); r.setAttribute('y', v >= 0 ? -(LY + v) : -LY); r.setAttribute('height', Math.abs(v)); r.setAttribute('fill', DN[SL[i]] >= 0 ? C_.B : C_.R); });
    dT.forEach(x => SP.fade(x, at(2, 2)));
    R1_shapeT(nmT, 'dnorm_logits', R1_shape(n, 'b5', 'dnorm_logits'), '(32, 27)', C_.Y); SP.fade(nmT, at(2, 2));
    R1_own(src, n, 'b5', ['dnorm_logits'], R1_REF + ', row 0');
  }
  const pl = R1_plays(P, frame, {1: [[900, 0, 450], [1000, 1, 300], [450, 2]], 2: [[500, 0, 300], [1000, 1, 300], [400, 2]]},
    k => { if (k === 2) P.say("The slope of e<sup>x</sup> is e<sup>x</sup>, stored as <em>counts</em>. At '" + R1_ITOS[Y0] + "': <em>" + R1_f(DN[Y0], 4) + '</em>'); });
  P.svg.addEventListener('pointermove', ev => {
    const [x] = R1_xy(P, ev), v = XL + (x - AX0) / SXu; if (v < XL || v > XR) return;
    xp = v; pl.rest();
    P.say('x = <em>' + R1_f(v) + '</em>: e^x = <em>' + Math.exp(v).toFixed(3) + '</em> = slope');
  });
  P.press(0); frame(0, R1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
const R1_B5 = /\bdnorm_logits\s*=(?=.*\bdcounts\b)(?=.*(\bcounts\b|exp\s*\())/;
UNLOCK['5:b5'] = {beats: [[R1_B5], [R1_B5]], show: ['dnorm_logits = counts * dcounts', 'dnorm_logits = counts * dcounts'], checks: [2]};

// ---------- b6 · dlogits and dlogit_maxes: the max trick (0:34:50) ----------
// Idea: the minus copies the gradient to logits and sends minus its row sum to the max column. Shifting a row changes no
// probability, so that sum must come out as 0, and it does. Then it goes back to the one cell that held the max.
// Quote: "the values of [logit]Maxes are not impacting the loss as they shouldn't" (0:37:37).
// Picture: row 0 of logits as shortened bars, the max marked; a shift button moves the row and the probs under it do not move.
// Right: dnorm_logits, copied to dlogits; the bars squash into one number, about 0; the dlogit_maxes all sit on zero;
// his one-hot list comes in, and the 0 drops into the max cell.
// Moves: M20 (shift the row: probs stay), M34 (predict the sum, then see 1e-9), M35 (only the max cell is lit in beat 3).
STEPVIS['5:b6'] = n => {
  const C_ = R1_C, WH = SP.WHITE, LG = R1_D.logits0 || Array(27).fill(0), PB = R1_D.probs0 || Array(27).fill(1 / 27), DN = R1_D.dnorm0 || Array(27).fill(0), IM = R1_D.imax0 || 0, Y0 = (R1_D.Yb || [8])[0], DLM = R1_D.dlm || Array(32).fill(0);
  const SH = [0, 1, -1];
  const P = stepPanel(['clone', '−sum → maxes', 'one_hot +='], 'Click the shift button to move row 0.', k => pl.go(k));
  P.zero = true;
  const T = R1_T(P), src = R1_map(P, 'logits', R1_CHAIN);
  let si = 0;
  const heads = R1_heads(P, [
    [['norm_logits', WH], [' = ', WH], ['logits', C_.G], [' - ', WH], ['logit_maxes', C_.G]],
    [['dlogits', C_.Y], [' = ', WH], ['dnorm_logits', C_.B], ['.clone()', WH]],
    [['dlogit_maxes', C_.Y], [' = (', WH], ['-dnorm_logits', C_.B], [').sum(1, keepdim=True)', WH]],
    [['dlogits', C_.Y], [' += F.one_hot(', WH], ['logits.max(1).indices', C_.G], [', num_classes=logits.shape[1]) * ', WH], ['dlogit_maxes', C_.B]]]);
  // all rows shorten the same way; the max cell and the label cell stay in view
  const SL = [...new Set([0, 1, 2, 3, IM, Y0])].sort((a, b) => a - b).reduce((o, v, i, a) => { if (i && v !== a[i - 1] + 1) o.push(null); o.push(v); return o; }, []).concat([null, 26]);
  const imax = SL.indexOf(IM), N = SL.length;
  // left: logits of row 0, the max line, probs under them
  const LX = -6.55, BW = 0.46, LY = 0.95, LS = 0.55, PY = -2.75, PS = 16, x = i => LX + i * BW, XE = x(N);
  T('logits', LX, 2.72, 30, C_.G);
  R1_lineEl(P, {x1: LX - 0.05, x2: XE, y1: -LY, y2: -LY, stroke: C_.D});
  const lB = SL.map((j, i) => j === null ? (SP.hdots(P, x(i) + BW / 2, LY + 0.2), null) : R1_rect(P, x(i) + 0.03, 0, BW - 0.06, 0, {}));
  const mx = R1_lineEl(P, {stroke: C_.Y, 'stroke-width': 0.025, 'stroke-dasharray': '0.08 0.06'});
  const mxT = T('max', XE + 0.05, 0, 24, C_.Y);
  const ring = R1_rect(P, x(imax), 0, BW, 0, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.03});
  T('probs', LX, PY + 2.0, 30, C_.G);
  R1_lineEl(P, {x1: LX - 0.05, x2: XE, y1: -PY, y2: -PY, stroke: C_.D});
  SL.forEach((j, i) => { if (j === null) SP.hdots(P, x(i) + BW / 2, PY + 0.2); else { R1_rect(P, x(i) + 0.03, PY + PB[j] * PS, BW - 0.06, PB[j] * PS, {fill: R1_ramp(i, N)}); T(R1_ITOS[j], x(i) + BW / 2, PY - 0.2, 22, j === IM || j === Y0 ? WH : C_.G, 'middle'); } });
  SP.brace(P, LX, PY - 0.42, XE, PY - 0.42, '27', {fs: 26, depth: 0.1, gap: 0.12});
  const stayT = T('', XE, PY + 2.0, 26, C_.N, 'end');
  // right: dnorm_logits, then dlogits under it; the squash into one number; the 32 maxes; the one-hot
  const RX = -0.15, RW = 0.4, rx = i => RX + i * RW, RE = rx(N), TY = 2.05, DY = 0.2, GS = 1.05 / 0.031;
  T('dnorm_logits', RX, 2.72, 30, C_.B);
  R1_lineEl(P, {x1: RX - 0.05, x2: RE, y1: -TY, y2: -TY, stroke: C_.D});
  const bar = (r, y0, v) => { r.setAttribute('y', v >= 0 ? -(y0 + v) : -y0); r.setAttribute('height', Math.abs(v)); };
  const tB = SL.map((j, i) => j === null ? (SP.hdots(P, rx(i) + RW / 2, TY - 0.2), null) : R1_rect(P, rx(i) + 0.03, 0, RW - 0.06, 0, {fill: DN[j] >= 0 ? C_.B : C_.R}));
  const flyB = SL.map(j => j === null ? null : R1_rect(P, 0, 0, RW - 0.06, 0, {fill: DN[j] >= 0 ? C_.B : C_.R}));
  const dG = P.group();
  const dL = T('dlogits', RX, DY + 0.34, 30, C_.Y, 'start', dG);
  R1_lineEl(P, {x1: RX - 0.05, x2: RE, y1: -DY, y2: -DY, stroke: C_.D}, dG);
  const dB = SL.map((j, i) => j === null ? (SP.hdots(P, rx(i) + RW / 2, DY - 0.2, dG), null) : R1_rect(P, rx(i) + 0.03, 0, RW - 0.06, 0, {fill: DN[j] >= 0 ? C_.B : C_.R}, dG));
  const sq = R1_rect(P, 0, 0, 0.12, 0, {fill: C_.Y});
  const sumT = T('', 6.85, TY + 0.42, 28, C_.Y, 'end');
  // his named one-hot list, shortened, with 1 at the max row
  const ohR = SL.map(j => j === null ? null : R1_ITOS[j]), OH = SP.onehot(P, ohR, imax, {pitch: 0.36, fs: 22, axis: 0.85, color: C_.Y}); SP.to(OH.g, 4.45, 1.2);
  const ohT = T('one_hot', 4.45, 1.2 + 0.46, 28, C_.Y);
  const hotB = SP.box(P, OH.hotBox, OH.g);
  const drop = P.el('circle', {r: 0.08, fill: C_.Y});
  const dropT = T('+≈0', rx(imax) + RW / 2, DY + 0.38, 24, C_.Y, 'middle');
  const maxR = R1_rect(P, rx(imax) - 0.03, DY + 0.2, RW + 0.06, 0.32, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.035});
  // the 32 dlogit_maxes on the scale of the gradients: 6, dots, the last. All on the zero line.
  const mG = P.group(), MS = [0, 1, 2, 3, 4, 5, null, 31], MY = -1.8, MW = (RE - RX) / MS.length, MF = 0.9 / 0.031;
  R1_lineEl(P, {x1: RX - 0.05, x2: RE, y1: -MY, y2: -MY, stroke: C_.D}, mG);
  const mD = MS.map((j, i) => j === null ? (SP.hdots(P, RX + (i + 0.5) * MW, MY + 0.2, mG), null) : P.el('circle', {cx: RX + (i + 0.5) * MW, cy: -(MY + DLM[j] * MF), r: 0.07, fill: C_.Y}, mG));
  SP.brace(P, RX, MY - 0.2, RE, MY - 0.2, '32', {parent: mG, fs: 26, depth: 0.1, gap: 0.12});
  const mT = T('', RX, MY - 1.05, 26, C_.Y);
  function frame(k, mv, t) {
    const at = R1_A(k, mv, t), s = SH[si], m = LG[IM] + s, own = R1_vals(n, 'b6', 'dlogit_maxes');
    R1_head(heads, k, mv, t);
    const d3 = at(3, 2);
    lB.forEach((r, i) => { if (!r) return; const v = LG[SL[i]] + s; bar(r, LY, v * LS); r.setAttribute('fill', R1_ramp(i, N)); SP.fade(r, i !== imax ? SP.mix(1, 0.35, d3) : 1); });
    R1_seg(mx, LX - 0.05, LY + m * LS, XE, LY + m * LS); mxT.setAttribute('y', -(LY + m * LS));
    ring.setAttribute('y', -(LY + Math.max(m, 0) * LS + 0.05)); ring.setAttribute('height', Math.abs(m) * LS + 0.1);
    stayT.textContent = s ? 'shift ' + (s > 0 ? '+' : '−') + '1: probs stay' : '';
    // beat 1: a copy slides down; beat 2: a copy squashes right into one number; beat 3: it drops into the max cell
    const e1 = at(1, 0), e2 = at(2, 0);
    tB.forEach((r, i) => { if (r) { bar(r, TY, DN[SL[i]] * GS); SP.fade(r, SP.mix(1, 0.45, at(1, 1))); } });
    flyB.forEach((r, i) => { if (!r) return; const v = DN[SL[i]] * GS * (1 - 0.9 * e2); r.setAttribute('x', SP.mix(rx(i) + 0.03, 6.5, e2)); bar(r, TY - 0.0, v); SP.fade(r, k === 2 && mv === 0 && e2 < 1 ? 1 : 0); });
    SP.fade(dG, k ? 1 : 0); SP.fade(dL, at(1, 1));
    dB.forEach((r, i) => { if (!r) return; const y0 = SP.mix(TY, DY, e1); bar(r, y0, DN[SL[i]] * GS); SP.fade(r, i !== imax ? SP.mix(1, 0.35, d3) : 1); });
    sumT.textContent = '−sum = ' + R1_e(DLM[0]) + ' ≈ 0'; SP.fade(sumT, at(2, 1));
    SP.fade(mG, at(2, 2, [0, 0.2]));
    mD.forEach((c, i) => c && SP.fade(c, at(2, 2, [0.08 * i, 0.4 + 0.08 * i])));
    const mine = own && own.length === 32 ? own : null, big = mine ? Math.max(...mine.map(Math.abs)) : 0;
    mT.textContent = mine ? 'your dlogit_maxes: all |x| ' + (big < 1e-5 ? '< 1e−5' : '= ' + big.toFixed(5)) : 'dlogit_maxes: all below 1e−8';
    mT.setAttribute('fill', mine && big >= 1e-5 ? C_.R : C_.Y); SP.fade(mT, at(2, 3));
    SP.fade(OH.g, at(3, 0)); SP.fade(ohT, at(3, 0)); SP.fade(hotB, at(3, 2));
    const e3 = at(3, 1);
    drop.setAttribute('cx', SP.mix(RE - 0.4, rx(imax) + RW / 2, e3)); drop.setAttribute('cy', -SP.mix(MY, DY - 0.05, e3)); SP.fade(drop, k === 3 && mv === 1 ? 1 : 0);
    SP.fade(dropT, d3); SP.fade(maxR, d3);
    R1_own(src, n, 'b6', ['dlogit_maxes', 'dlogits'], R1_REF + ', row 0');
    const okT = R1_checks(n, 'b6'), badT = okT ? ['dlogit_maxes', 'dlogits'].filter((_, i) => okT[i] === false || okT[i + 2] === false) : [];
    if (badT.length) { src.textContent = 'your run: ' + badT.join(', ') + ' wrong, see the checks'; src.setAttribute('fill', R1_C.R); }
  }
  const pl = R1_plays(P, frame, {1: [[900, 0, 300], [300, 1]], 2: [[800, 0, 300], [400, 1, 300], [800, 2, 300], [300, 3]], 3: [[600, 0, 300], [800, 1, 300], [400, 2]]},
    k => { if (k === 2) P.say('A shift of the row moves no probability, so the sum is <em>' + R1_e(DLM[0]) + '</em>: zero.'); });
  R1_cycle(P, ['shift row 0', 'shift +1', 'shift −1'], 0, i => { si = i; pl.rest();
    P.say(SH[i] ? 'logits ' + (SH[i] > 0 ? '+1' : '−1') + ': the max moves too, <em>probs stay the same</em>' : 'Row 0 as it is.'); });
  P.press(0); frame(0, R1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['5:b6'] = {beats: [
  [/\bdlogits\s*=\s*(torch\s*\.\s*clone\s*\(\s*)?\(?\s*dnorm_logits\b/],
  [/\bdlogit_maxes\s*=(?=.*-)(?=.*\bsum\b).*\bdnorm_logits\b/],
  [/\bdlogits\s*(\+=|=\s*dlogits\s*\+).*(one_hot|argmax|indices|\bmax\b)/, /\bdlogits\s*\+=\s*[A-Za-z_]\w*\s*$/m]],
  show: ['dlogits = dnorm_logits.clone()', 'dlogit_maxes = (-dnorm_logits).sum(1, keepdim=True)', 'dlogits += F.one_hot(logits.max(1).indices, num_classes=logits.shape[1]) * dlogit_maxes'],
  checks: [2, 3, 2, 3]};

// ---------- b7 · dh, dW2, db2: back through a matmul (0:50:09) ----------
// Idea: the backward of a matmul is a matmul. Each gradient has the shape of its tensor, and only one arrangement of
// the other two tensors gives that shape. The bias was copied down the rows, so its gradient sums down the rows.
// Quote: "there is only a single way to make the shape work out" (0:50:37).
// Picture: boxes drawn to scale, 32 x 27, 27 x 64 and so on; the touching sides of each product light yellow when they
// match. The forward line stays small on top, and each finished product shrinks beside it. Beat 3 folds the 32 rows of
// dlogits into db2, shortened bars (they fit: yours).
// Moves: M34 (drop the .T: the touching sides turn red), M03 (the edges of a box flash), M29 (reference outline).
STEPVIS['5:b7'] = n => {
  const C_ = R1_C, WH = SP.WHITE, DB2 = R1_D.db2 || Array(27).fill(0), U = 0.05, FU = 0.017;
  const P = stepPanel(['dh', 'dW2', 'db2'], 'Click the .T button to drop the .T.', k => pl.go(k));
  P.zero = true;
  const T = R1_T(P), src = R1_map(P, 'h', R1_CHAIN);
  let noT = false;
  const heads = R1_heads(P, [
    [['logits', WH], [' = ', WH], ['h', C_.G], [' @ ', WH], ['W2', C_.G], [' + ', WH], ['b2', C_.G]],
    [['dh', C_.Y], [' = ', WH], ['dlogits', C_.B], [' @ ', WH], ['W2.T', C_.G]],
    [['dW2', C_.Y], [' = ', WH], ['h.T', C_.G], [' @ ', WH], ['dlogits', C_.B]],
    [['db2', C_.Y], [' = ', WH], ['dlogits', C_.B], ['.sum(0)', C_.Y]]]);
  // a box with a name and its two sides: rows on the left, columns on top
  const mk = fs => { const g = P.group(); return {g, fs, r: R1_rect(P, 0, 0, 0, 0, {fill: C_.B, 'fill-opacity': 0.25, stroke: C_.B, 'stroke-width': 0.025}, g),
    nm: T('', 0, 0, fs, WH, 'middle', g), rows: T('', 0, 0, fs, C_.G, 'end', g), cols: T('', 0, 0, fs, C_.G, 'middle', g)}; };
  const put = (b, x, top, R, Cc, name, color, rc, cc, u) => {
    u = u || U; const w = Cc * u, h = Math.max(R * u, 0.05), q = b.fs * 0.0115;
    b.r.setAttribute('x', x); b.r.setAttribute('y', -top); b.r.setAttribute('width', w); b.r.setAttribute('height', h); b.r.setAttribute('fill', color); b.r.setAttribute('stroke', color);
    b.nm.setAttribute('x', x + w / 2); b.nm.setAttribute('y', -(top - h - q * 0.8)); b.nm.textContent = name; b.nm.setAttribute('fill', color === C_.G ? WH : color);
    b.rows.setAttribute('x', x - 0.07); b.rows.setAttribute('y', -(top - h / 2)); b.rows.textContent = R > 1 ? R : ''; b.rows.setAttribute('fill', rc || C_.G);
    b.cols.setAttribute('x', x + w / 2); b.cols.setAttribute('y', -(top + q * 0.65)); b.cols.textContent = Cc; b.cols.setAttribute('fill', cc || C_.G);
    return x + w;
  };
  // the forward line stays on top, small
  const FT = 2.75, fG = P.group(), F = [mk(19), mk(19), mk(19), mk(19)], fOp = ['@', '+', '='].map(s => T(s, 0, FT - 0.3, 24, C_.D, 'middle'));
  let fx = -6.2;
  [[32, 64, 'h'], [64, 27, 'W2'], [1, 27, 'b2'], [32, 27, 'logits']].forEach(([R, Cc, s], i) => { fx = put(F[i], fx, FT, R, Cc, s, C_.G, null, null, FU) + 0.85; if (i < 3) fOp[i].setAttribute('x', fx - 0.62); });
  // the finished products shrink to the top right and stay
  const RS = [mk(19), mk(19), mk(19)], RX = [0.7, 2.6, 4.2], RDEF = [[32, 64, 'dh'], [64, 27, 'dW2'], [1, 27, 'db2']];
  RDEF.forEach(([R, Cc, s], i) => put(RS[i], RX[i], FT, R, Cc, s, C_.Y, null, null, FU));
  const fly = R1_rect(P, 0, 0, 0, 0, {fill: C_.Y, 'fill-opacity': 0.25, stroke: C_.Y, 'stroke-width': 0.025});
  // the backward line: A op B = result
  const BT = 1.05, B = [mk(28), mk(28), mk(28)], op1 = T('', 0, 0, 34, WH, 'middle'), op2 = T('=', 0, 0, 34, WH, 'middle');
  const okT = T('', 0, -2.95, 26, C_.N);
  const fold = R1_rect(P, 0, 0, 0, 0, {fill: C_.B, 'fill-opacity': 0.4});
  // db2: 8, dots, the last; yours over the reference outline
  const SL = [0, 1, 2, 3, 4, 5, 6, 7, null, 26], DX = 0.1, DW = 0.62, x = i => DX + i * DW, DY = -1.2, DS = 1.0 / 0.115, dG = P.group();
  R1_lineEl(P, {x1: DX - 0.05, x2: x(SL.length), y1: -DY, y2: -DY, stroke: C_.D}, dG);
  const refB = SL.map((j, i) => j === null ? (SP.hdots(P, x(i) + DW / 2, DY + 0.2, dG), null) : R1_rect(P, x(i) + 0.05, 0, DW - 0.1, 0, {fill: 'none', stroke: C_.G, 'stroke-width': 0.015}, dG));
  const ownB = SL.map(j => j === null ? null : R1_rect(P, 0, 0, DW - 0.1, 0, {}, dG));
  SL.forEach((j, i) => { if (j !== null) T(R1_ITOS[j], x(i) + DW / 2, DY - 1.18, 22, C_.G, 'middle', dG); });
  SP.brace(P, DX, DY - 1.4, x(SL.length), DY - 1.4, '27', {parent: dG, fs: 26, depth: 0.1, gap: 0.12});
  const dT = T('', DX, DY + 1.28, 26, C_.Y);
  const bar = (r, y0, v) => { r.setAttribute('y', v >= 0 ? -(y0 + v) : -y0); r.setAttribute('height', Math.abs(v)); };
  function frame(k, mv, t) {
    const at = R1_A(k, mv, t), e = k === 1 ? at(1, 0) : k === 2 ? at(2, 1) : k === 3 ? at(3, 1) : 0, eM = k === 1 ? at(1, 1) : k === 2 ? at(2, 2) : 0, eR = k === 1 ? at(1, 2) : k === 2 ? at(2, 3) : 0, eO = k === 1 ? at(1, 3) : k === 2 ? at(2, 4) : 0;
    R1_head(heads, k, mv, t);
    const dm = k ? 0.45 : 1;
    F.forEach(b => SP.fade(b.g, dm)); fOp.forEach(o => SP.fade(o, dm));
    const shp = name => R1_shape(n, 'b7', name);
    // the result of each earlier beat stays small and dim
    RS.forEach((b, i) => { SP.fade(b.g, k === 2 && i === 0 ? at(2, 0) * 0.6 : k === 3 && i === 0 ? 0.6 : k === 3 && i === 1 ? at(3, 0) * 0.6 : 0); });
    SP.fade(fly, 0);
    B.forEach(b => SP.fade(b.g, 0)); [op1, op2, okT].forEach(o => SP.fade(o, 0)); SP.fade(fold, 0);
    if ((k === 2 || k === 3) && mv === 0 && t < 1) {
      const i = k - 2, [R, Cc] = RDEF[i], f = at(k, 0), X = R * U, Y = Cc * U, sx = i ? 2.05 : 1.93;
      SP.put(fly, [SP.mix(sx, RX[i], f), SP.mix(BT - X, FT - R * FU, f), SP.mix(Y, Cc * FU, f), SP.mix(X, R * FU, f)]); SP.fade(fly, 1);
    }
    const showK = (k === 1 || k === 2) && !(k === 2 && mv === 0);
    if (showK) {
      // beat 1: dlogits (32, 27) @ W2.T (27, 64); beat 2: h.T (64, 32) @ dlogits (32, 27)
      const A = k === 1 ? [32, 27, 'dlogits', C_.B] : noT ? [32, 64, 'h', C_.G] : [64, 32, 'h.T', C_.G];
      const Bm = k === 1 ? (noT ? [64, 27, 'W2', C_.G] : [27, 64, 'W2.T', C_.G]) : [32, 27, 'dlogits', C_.B];
      const match = A[1] === Bm[0], col = eM > 0 ? (match ? C_.Y : C_.R) : C_.G;
      let x = -(A[1] + Bm[1] + Bm[1]) * U / 2 - 1.25;
      x = put(B[0], x, BT, A[0], A[1], A[2], A[3], null, col) + 1.25; op1.setAttribute('x', x - 0.85); op1.setAttribute('y', -(BT - 0.8)); op1.textContent = '@'; op1.setAttribute('font-size', 34 * 0.0115);
      x = put(B[1], x, BT, Bm[0], Bm[1], Bm[2], Bm[3], col) + 1.25; op2.setAttribute('x', x - 0.85); op2.setAttribute('y', -(BT - 0.8));
      const want = k === 1 ? [32, 64, 'dh', 'h'] : [64, 27, 'dW2', 'W2'], own = shp(want[2]), refS = '(' + want[0] + ', ' + want[1] + ')';
      okT.setAttribute('text-anchor', 'start');
      if (match) { put(B[2], x, BT, A[0], Bm[1], want[2], C_.Y); okT.setAttribute('x', x); okT.textContent = (own || refS) + (own && own !== refS ? ' ≠ ' : ' = ') + 'the shape of ' + want[3]; okT.setAttribute('fill', own && own !== refS ? C_.R : C_.N); }
      else { okT.setAttribute('x', x); okT.textContent = A[1] + ' ≠ ' + Bm[0] + ': no matmul'; okT.setAttribute('fill', C_.R); }
      SP.fade(B[0].g, e); SP.fade(B[1].g, e); SP.fade(op1, e);
      SP.fade(B[2].g, match ? eR : 0); SP.fade(op2, eR); SP.fade(okT, eO);
    }
    if (k === 3) {
      const x = put(B[0], -6.1, BT, 32, 27, 'dlogits', C_.B) + 0.15;
      op1.textContent = '.sum(0)'; op1.setAttribute('x', x + 0.55); op1.setAttribute('y', -(BT - 0.8)); op1.setAttribute('font-size', 26 * 0.0115);
      put(B[1], DX, BT - 0.1, 1, 27, 'db2', C_.Y);
      B[1].nm.textContent = ''; B[1].cols.textContent = '';
      SP.fade(B[0].g, at(3, 1)); SP.fade(op1, at(3, 1)); SP.fade(B[1].g, at(3, 2));
      const f = at(3, 2);
      fold.setAttribute('x', SP.mix(-6.1, DX, f)); fold.setAttribute('y', -SP.mix(BT, BT - 0.1, f)); fold.setAttribute('width', 27 * U); fold.setAttribute('height', SP.mix(32 * U, 0.05, f)); SP.fade(fold, f > 0 && f < 1 ? 1 : 0);
    }
    // db2 bars, beat 3
    const own = R1_vals(n, 'b7', 'db2'), mine = own && own.length === 27 ? own : null;
    SP.fade(dG, k === 3 ? at(3, 3, [0, 0.2]) : 0);
    SL.forEach((j, i) => {
      if (j === null) return;
      const v = DB2[j], g = at(3, 3, [0.06 * i, 0.5 + 0.06 * i]), w = mine ? mine[j] : v;
      ownB[i].setAttribute('x', x(i) + 0.05); bar(ownB[i], DY, w * DS * g); ownB[i].setAttribute('fill', mine && Math.abs(mine[j] - v) > 1e-3 ? C_.R : w >= 0 ? C_.B : C_.R);
      bar(refB[i], DY, v * DS); SP.fade(refB[i], mine && k === 3 ? 1 : 0);
    });
    R1_shapeT(dT, 'db2', shp('db2'), '(27,)', C_.Y); dT.textContent += mine ? ': yours' : ': reference'; SP.fade(dT, k === 3 ? at(3, 4) : 0);
    R1_own(src, n, 'b7', ['dh', 'dW2', 'db2'], R1_REF);
  }
  const m = (ms, i, h) => [ms, i, h];
  const pl = R1_plays(P, frame, {1: [m(700, 0, 300), m(400, 1, 300), m(700, 2, 300), m(350, 3)], 2: [m(700, 0, 200), m(700, 1, 300), m(400, 2, 300), m(700, 3, 300), m(350, 4)], 3: [m(700, 0, 200), m(600, 1, 300), m(900, 2, 300), m(900, 3, 200), m(300, 4)]},
    k => { if (k === 3) P.say('The backward of a matmul is a matmul. Only one arrangement makes the shapes work.'); });
  R1_cycle(P, ['with .T', 'drop the .T'], 0, i => { noT = !!i; clearTimeout(P.timer); const k = P.at === 2 ? 2 : 1; if (!R1_open(P, k)) { pl.rest(); return; } P.press(k); pl.rest();
    P.say(noT ? (k === 1 ? 'dlogits @ W2: 27 ≠ 64, <em>the shapes do not fit</em>' : 'h @ dlogits: 64 ≠ 32, <em>the shapes do not fit</em>') : 'With .T the touching sides match.'); });
  P.press(0); frame(0, R1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['5:b7'] = {beats: [
  [/\bdh\s*=(?=.*\bdlogits\b)(?=.*\bW2\b)/],
  [/\bdW2\s*=(?=.*\bh\b)(?=.*\bdlogits\b)/],
  [/\bdb2\s*=(?=.*\bdlogits\b)(?=.*\bsum\b)/]],
  show: ['dh = dlogits @ W2.T', 'dW2 = h.T @ dlogits', 'db2 = dlogits.sum(0)'], checks: [1, 2, 3]};

// ---------- b8 · dhpreact: back through tanh (0:54:49) ----------
// Idea: the slope of tanh is 1 minus the output squared, from the output h, not the input. Where tanh is flat (h near
// ±1) the slope is near 0 and the gradient dies there.
// Quote: "here is the output of the [tanh] not the input" (0:54:21).
// Picture: the tanh curve with the 64 neurons of row 0 as dots, a short tangent on the flat ones; right: 64 bars, the slopes
// 1 − h² in beat 1, then under them dh times that = dhpreact in beat 2 (dh is an outline). Flat neurons have a ring.
// Moves: M17 (dot, tangent), M19 (sign and size of each bar), M34 (slope from hpreact: wrong, the check fails).
STEPVIS['5:b8'] = n => {
  const C_ = R1_C, WH = SP.WHITE, HP = R1_D.hp0 || Array(64).fill(0), H = R1_D.h0 || HP.map(Math.tanh), DH = R1_D.dh0 || Array(64).fill(0), DHP = R1_D.dhp0 || Array(64).fill(0);
  const P = stepPanel(['slope 1 − h²', '× dh'], 'Move the pointer over the curve, or click the slope button.', k => pl.go(k));
  P.zero = true;
  const T = R1_T(P), src = R1_map(P, 'hpreact', R1_CHAIN);
  let xp = 1.0, fromIn = false, cyc = null;
  const heads = R1_heads(P, [
    [['h', WH], [' = torch.tanh(', WH], ['hpreact', C_.G], [')', WH]],
    [['dhpreact', C_.Y], [' = ', WH], ['(1.0 - h**2)', C_.Y], [' * dh', C_.D]],
    [['dhpreact', C_.Y], [' = ', WH], ['(1.0 - h**2)', C_.Y], [' * ', WH], ['dh', C_.B]]]);
  const AX0 = -6.4, AX1 = -1.0, AY0 = -2.4, AY1 = 2.6, XM = 4, px = v => AX0 + (v + XM) / (2 * XM) * (AX1 - AX0), py = v => (AY0 + AY1) / 2 + v / 1.1 * (AY1 - AY0) / 2;
  const SXu = (AX1 - AX0) / (2 * XM), SYu = (AY1 - AY0) / 2.2;
  R1_lineEl(P, {x1: AX0, x2: AX1, y1: -py(0), y2: -py(0), stroke: C_.D});
  R1_lineEl(P, {x1: px(0), x2: px(0), y1: -AY0, y2: -AY1, stroke: C_.D});
  [-1, 1].forEach(v => R1_lineEl(P, {x1: AX0, x2: AX1, y1: -py(v), y2: -py(v), stroke: C_.D, 'stroke-dasharray': '0.06 0.05'}));
  [-4, 4].forEach(v => T(String(v).replace('-', '−'), px(v) + (v < 0 ? 0.1 : -0.1), py(0) - 0.27, 24, C_.G, 'middle'));
  T('hpreact', AX1, py(0) - 0.6, 26, C_.G, 'end');
  T('h', px(0) + 0.12, AY1 - 0.05, 26, WH);
  let d = ''; for (let v = -XM; v <= XM + 1e-9; v += 0.05) d += (d ? 'L' : 'M') + px(v).toFixed(3) + ' ' + (-py(Math.tanh(v))).toFixed(3);
  P.el('path', {d, fill: 'none', stroke: WH, 'stroke-width': 0.035});
  const flat = j => Math.abs(H[j]) > 0.97, FLAT = HP.map((_, j) => j).filter(flat);
  const tans = FLAT.map(() => R1_lineEl(P, {stroke: C_.Y, 'stroke-width': 0.03}));
  HP.forEach((v, j) => P.el('circle', flat(j) ? {cx: px(v), cy: -py(H[j]), r: 0.09, fill: 'none', stroke: WH, 'stroke-width': 0.025} : {cx: px(v), cy: -py(H[j]), r: 0.045, fill: C_.G}));
  const tan = R1_lineEl(P, {stroke: C_.Y, 'stroke-width': 0.04});
  const dot = P.el('circle', {r: 0.1, fill: C_.Y});
  const dotT = T('', AX0 + 0.05, py(0.62), 28, C_.Y);
  // right: all 64 neurons. Top: the slopes. Under them: slope × dh = dhpreact, dh as an outline.
  const BX = 0.45, BW = 0.0985, x = j => BX + j * BW, UY = 1.55, HS = 0.95, LY = -0.75, MAXD = 1.3, HD = 1.3 / 0.009, sG = P.group(), dG = P.group();
  const axT = T('', BX, 2.8, 28, C_.Y, 'start', sG);
  R1_lineEl(P, {x1: BX - 0.05, x2: x(64), y1: -UY, y2: -UY, stroke: C_.D}, sG);
  const sB = HP.map((_, j) => R1_rect(P, x(j) + 0.01, 0, BW - 0.02, 0, {}, sG));
  const nmT = T('', BX, 0.82, 28, WH, 'start', dG);
  R1_lineEl(P, {x1: BX - 0.05, x2: x(64), y1: -LY, y2: -LY, stroke: C_.D}, dG);
  const ghost = DH.map((_, j) => R1_rect(P, x(j) + 0.01, 0, BW - 0.02, 0, {fill: 'none', stroke: C_.G, 'stroke-width': 0.01}, dG));
  const bars = HP.map((_, j) => R1_rect(P, x(j) + 0.01, 0, BW - 0.02, 0, {}, dG));
  FLAT.forEach(j => { P.el('circle', {cx: x(j) + BW / 2, cy: -(LY - 1.42), r: 0.05, fill: 'none', stroke: WH, 'stroke-width': 0.02}, dG); });
  // 5 readable numbers: the flat neurons first, the 2 biggest, at least 1.0 apart
  const NUMS = (() => { const big = HP.map((_, j) => j).sort((a, b) => Math.abs(DHP[b]) - Math.abs(DHP[a])).slice(0, 2), pick = []; [...big, ...FLAT, ...HP.map((_, j) => j)].forEach(j => { if (pick.length < 5 && pick.every(q => Math.abs(x(q) - x(j)) >= 1.15) && x(j) > BX + 0.35 && x(j) < x(64) - 0.4) pick.push(j); }); return pick.sort((a, b) => a - b); })();
  const sN = NUMS.map(j => { const t = T('', x(j) + BW / 2, UY - 0.27, 19, WH, 'middle', sG); t.setAttribute('stroke', '#000'); t.setAttribute('stroke-width', 0.05); t.setAttribute('paint-order', 'stroke'); return t; });
  const dN = NUMS.map(j => T('', x(j) + BW / 2, LY - 1.75, 19, WH, 'middle', dG));
  // legend swatches: a ring is a flat neuron; an outline bar is dh
  const satT = P.group(); P.el('circle', {cx: BX + 0.08, cy: 3.1, r: 0.07, fill: 'none', stroke: WH, 'stroke-width': 0.022}, satT); T('|h| > 0.97', BX + 0.24, -3.1, 24, C_.G, 'start', satT);
  const lgT = P.group(); R1_rect(P, 3.1, -2.95, 0.14, 0.3, {fill: 'none', stroke: C_.G, 'stroke-width': 0.015}, lgT); T('dh', 3.32, -3.1, 24, C_.B, 'start', lgT);
  const wrongT = T('', 6.85, -3.1, 24, C_.R, 'end');
  const bar = (r, y0, v) => { r.setAttribute('y', v >= 0 ? -(y0 + v) : -y0); r.setAttribute('height', Math.abs(v)); };
  function frame(k, mv, t) {
    const at = R1_A(k, mv, t);
    R1_head(heads, k, mv, t);
    // the mistake 1 − hpreact²: from the button, or from the owner's own line
    const mine = R1_has(P, R1_B8W), wrong = fromIn || mine;
    if (cyc) cyc.to(wrong ? 1 : 0);
    const slope = j => wrong ? 1 - HP[j] * HP[j] : 1 - H[j] * H[j], clip = (v, m) => Math.max(-m, Math.min(m, v));
    FLAT.forEach((j, i) => { R1_tangent(tans[i], px(HP[j]), py(H[j]), (1 - H[j] * H[j]) * SYu / SXu, 0.28); SP.fade(tans[i], at(1, 0)); });
    const X = px(xp), y = py(Math.tanh(xp)), th = Math.tanh(xp);
    dot.setAttribute('cx', X); dot.setAttribute('cy', -y); R1_tangent(tan, X, y, (1 - th * th) * SYu / SXu, 0.75); SP.fade(tan, k ? 0.3 + 0.7 * at(1, 0) : 0.3);
    dotT.textContent = 'h ' + R1_f(th) + ', slope ' + (1 - th * th).toFixed(2);
    axT.textContent = wrong ? '1 − hpreact²' : '1 − h²'; axT.setAttribute('fill', wrong ? C_.R : C_.Y);
    SP.fade(sG, at(1, 1, [0, 0.2]));
    sB.forEach((r, j) => { const s = slope(j); bar(r, UY, Math.max(-0.5, clip(s * HS, 1.1)) * at(1, 1, [0.5 * j / 64, 0.5 + 0.5 * j / 64])); r.setAttribute('fill', s < 0 ? C_.R : R1_ramp(j, 64)); });
    NUMS.forEach((j, i) => { sN[i].textContent = wrong ? R1_f(slope(j)) : slope(j).toFixed(2); SP.fade(sN[i], at(1, 2)); });
    SP.dim(sG, at(2, 0), 0.6, at(1, 1, [0, 0.2]));
    SP.fade(dG, at(2, 0));
    bars.forEach((r, j) => { const dv = slope(j) * DH[j]; bar(r, LY, clip(dv * HD, MAXD) * at(2, 1, [0.5 * j / 64, 0.5 + 0.5 * j / 64])); r.setAttribute('fill', dv >= 0 ? C_.B : C_.R); });
    ghost.forEach((r, j) => bar(r, LY, clip(DH[j] * HD, MAXD)));
    NUMS.forEach((j, i) => { dN[i].textContent = R1_e(slope(j) * DH[j]); dN[i].setAttribute('fill', slope(j) * DH[j] >= 0 ? C_.B : C_.R); SP.fade(dN[i], at(2, 2)); });
    R1_set(nmT, [[wrong ? '(1 − hpreact²)' : 'slope', wrong ? C_.R : C_.Y], [' × ', WH], ['dh', C_.B], [' = ', WH], ['dhpreact', C_.Y]]);
    SP.fade(lgT, k === 2 ? at(2, 0) : 0); SP.fade(satT, at(1, 0));
    wrongT.textContent = wrong && k ? (mine ? 'your line: the input, not the output' : 'the input, not the output') : '';
    R1_own(src, n, 'b8', ['dhpreact'], R1_REF + ', row 0');
  }
  const pl = R1_plays(P, frame, {1: [[700, 0, 300], [1000, 1, 300], [350, 2]], 2: [[500, 0, 300], [1000, 1, 300], [350, 2]]},
    k => { if (k === 2) P.say('Where tanh is flat, the slope is near 0 and <em>the gradient dies</em>.'); });
  // the slope button is never locked: it draws the mistake on top of whatever step is shown (step 2 before any line)
  cyc = R1_cycle(P, ['slope from h', 'slope from hpreact'], 0, i => { fromIn = !!i; clearTimeout(P.timer); frame(P.at || 2, R1_REST, 1);
    P.say(fromIn || R1_has(P, R1_B8W) ? '1 − hpreact²: <em>wrong</em>, it is below 0 for |hpreact| > 1. The check fails.' : '1 − h²: <em>the output</em> of tanh, as Karpathy says'); });
  P.svg.addEventListener('pointermove', ev => {
    const [x] = R1_xy(P, ev), v = -XM + (x - AX0) / SXu; if (v < -XM || v > XM) return;
    xp = v; pl.rest(); const th = Math.tanh(v);
    P.say('hpreact <em>' + R1_f(v) + '</em>: h = ' + R1_f(th, 3) + ', slope 1 − h² = <em>' + (1 - th * th).toFixed(3) + '</em>');
  });
  P.press(0); frame(0, R1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
const R1_B8W = /\bdhpreact\s*=.*\bhpreact\s*(\*\*\s*2|\*\s*hpreact\b|\.\s*pow\s*\()/;   // the mistake: the input of tanh
const R1_B8 = /\bdhpreact\s*=(?=.*\bdh\b)(?=.*(\bhpreact\s*(\*\*\s*2|\*\s*hpreact\b|\.\s*pow\s*\()|\bh\s*\*\*\s*2|\bh\s*\*\s*h\b|tanh\s*\(\s*hpreact\s*\)\s*\*\*\s*2|\bh\s*\.\s*pow\s*\(|square\s*\(\s*h\b))/;
UNLOCK['5:b8'] = {beats: [[R1_B8], [R1_B8]], show: ['dhpreact = (1.0 - h**2) * dh', 'dhpreact = (1.0 - h**2) * dh'], checks: [2]};
