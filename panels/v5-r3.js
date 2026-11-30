// ---------- group r3: Video 5 parts C, D and E (c1, d1, d2, e1), built 3 Nov ----------
// Redone to the 3b1b spec, 6 Nov. The look follows the Video 4 redo (panels/v4-q1.js): a mono code head line, all canvas
// text in CMU Serif at 19 or more, the chain in the strip above the canvas with the source of the numbers in its note,
// blue/red for the sign of a value, TEAL to YELLOW for a forward list, yellow for the part in focus, greys for context,
// green for a True from a check. Gold is the route through the mean and purple the route through the variance, in d1 and d2 both.
// Reference numbers: panels/v5-r3.json (PANELDATA['r3']), made with PyTorch by scratchpad redo-r3/r3_data.py under the
// torch lock, from v05.py's own given code and answers (the same seeded batch as r1 and r2).
// Every step runs on the Mac. The big tensors (32 x 27, 32 x 64) do not come back, so the own values are the check
// results, the shapes in the names list, and what the box prints: max diff in d1, lossi in e1.
const R3_C = {B: '#58C4DD', Y: '#FFFF00', R: '#FC6255', N: '#83C167', O: '#F0AC5F', V: '#9A72AC', W: SP.WHITE, G: '#BBBBBB', D: '#888888', K: '#444444'};
const R3_D = PANELDATA['r3'] || {};
const R3_ITOS = ['.', ...'abcdefghijklmnopqrstuvwxyz'];
const R3_f = (v, d) => { const a = Math.abs(v).toFixed(d === undefined ? 2 : d); return (v < 0 && +a !== 0 ? '−' : '') + a; };
const R3_e = v => (v < 0 ? '−' : '') + Math.abs(v).toExponential(1).replace('e-', 'e−');
const R3_sum = a => a.reduce((s, v) => s + v, 0);
function R3_line(P, parts, x, y, fs, parent, anchor) {
  const t = P.text('', x, y, fs, R3_C.W, SP.MONO, anchor || 'start', parent);
  parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; });
  return t;
}
const R3_set = (t, parts) => { t.textContent = ''; parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; }); };
// head lines: size 30 as in r1, smaller when a long line would not fit the width
const R3_heads = (P, list) => list.map(parts => { const g = P.group(), len = parts.reduce((a, p) => a + p[0].length, 0); R3_line(P, parts, -6.66, 3.45, Math.min(30, Math.floor(13.4 / (len * 0.0069))), g); return g; });
const R3_rect = (P, x, top, w, h, a, parent) => P.el('rect', Object.assign({x, y: -top, width: Math.max(w, 0), height: Math.max(h, 0)}, a || {}), parent);
const R3_vbar = (r, y0, y1) => { r.setAttribute('y', -Math.max(y0, y1)); r.setAttribute('height', Math.abs(y1 - y0)); };
const R3_button = (P, label, f) => { const b = el('button', null, label); b.type = 'button'; b.addEventListener('click', f); P.bar.appendChild(b); return b; };
const R3_fill = (r, v, m) => { r.setAttribute('fill', v >= 0 ? R3_C.B : R3_C.R); r.setAttribute('fill-opacity', 0.1 + 0.9 * Math.min(1, Math.abs(v) / m)); };
const R3_lineEl = (P, a, parent) => P.el('line', Object.assign({stroke: R3_C.K, 'stroke-width': 0.02}, a), parent);
const R3_seg = (l, x1, y1, x2, y2) => { l.setAttribute('x1', x1); l.setAttribute('x2', x2); l.setAttribute('y1', -y1); l.setAttribute('y2', -y2); };
// a cycling control; to(i) moves it without a press
function R3_cycle(P, labels, start, f) {
  let i = start;
  const show = () => { b.textContent = labels[i]; b.setAttribute('aria-pressed', String(i !== start)); };
  const b = R3_button(P, labels[start], () => { i = (i + 1) % labels.length; show(); f(i); });
  return {b, to: j => { i = j; show(); }};
}
// the Mac run of this step when it ran without an error; its check results; the shape of a name it set; what it printed
const R3_run = (n, id) => { const r = typeof RES !== 'undefined' && RES[n] && RES[n].steps && RES[n].steps[id]; return r && !r.error ? r : null; };
const R3_checks = (n, id) => { const r = R3_run(n, id); return r && r.checks ? r.checks.map(c => !!c[1]) : null; };
const R3_shape = (n, id, name) => { if (!R3_run(n, id)) return null; const x = ownName(n, id, name), m = x && String(x[1]).match(/^tensor \(([\d, ]*)\)/); return m ? '(' + m[1] + ')' : x ? '?' : 'missing'; };
const R3_out = (n, id) => { const r = R3_run(n, id); return r && typeof r.out === 'string' ? r.out : null; };
// the source line: the reference, or the owner's check results (ok: one text; bad: one text per check)
function R3_own(src, n, id, ok, bad, ref) {
  const c = R3_checks(n, id);
  if (!c) { src.textContent = ref; src.setAttribute('fill', R3_C.G); return null; }
  const b = bad.filter((_, i) => c[i] === false);
  src.textContent = 'your run: ' + (b.length ? b.join(', ') : ok); src.setAttribute('fill', b.length ? R3_C.R : R3_C.N);
  return c;
}
const R3_REF = 'reference: seed 2147483647';
// ---------- the 3b1b method, as panels/v4-q1.js and v5-r2.js: serif canvas text at 19 or more, frame(k, mv, t), a plan of moves, SP.moves with holds ----------
const R3_T = P => (s, x, y, fs, c, a, par) => { const t = P.text(s, x, y, Math.max(fs, 19), c, SP.SERIF, a || 'start', par); t.style.pointerEvents = 'none'; return t; };
// one canvas line in serif, each part in its own colour
function R3_lineS(P, parts, x, y, fs, parent, anchor) {
  const t = R3_T(P)('', x, y, fs, R3_C.W, anchor, parent);
  parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; });
  return t;
}
const R3_head = (list, k, mv, t) => list.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
// a piece that moves in beat b, move m, window w of that move: done, waiting, or at time t. mv = R3_REST is the end of the beat.
const R3_REST = 9, R3_A = (k, mv, t) => (b, m, w) => k > b ? 1 : k < b ? 0 : mv > m ? 1 : mv < m ? 0 : SP.part(w || [0, 1], t);
// plan: {beat: [[ms, move, hold?], ...]}. One line can unlock several beats, and the framework plays only the last: the first play starts at the first open beat not played yet.
function R3_plays(P, frame, plan, done) {
  let played = 0;
  const rest = () => { clearTimeout(P.timer); frame(P.at, R3_REST, 1); };
  const go = k => {
    if (!k) { played = 0; rest(); return; }
    let f = k;
    for (;;) { const b = P.bar.querySelector('button[data-k="' + (f - 1) + '"]'); if (f - 1 <= played || !b || b.dataset.state === 'lock') break; f--; }
    const list = [];
    for (let b = f; b <= k; b++) {
      list.push([1, () => P.press(b), 0], ...plan[b].map(([ms, m, hold]) => [ms, t => frame(b, m, t), hold]));
      if (b < k) list.push([1, () => frame(b, R3_REST, 1)]);
    }
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => { frame(k, R3_REST, 1); if (done) done(k); }]], 450);
  };
  return {rest, go};
}
// the strip above the canvas, in forward order, and the source note in it. R3_own sets src.textContent and the src fill as before.
function R3_map(P, parts, now) {
  const role = s => s === 'C' ? 'data' : s === 'loss' ? 'target' : /bngain|bnbias|W1|\bb1\b/.test(s) ? 'learned' : 'recipe';
  const s = SP.strip(P, parts.map(x => [x, role(x)]), now), e = s.el.querySelector('.note');
  return {set textContent(x) { s.note(x); }, setAttribute(a, v) { if (a === 'fill') e.style.color = v === R3_C.G || v === R3_C.W ? '' : v; }};
}
// an arrow as his: a thin shaft and a small head, one filled path from (x1, y1) to (x2, y2). A short arrow has a head to its size.
function R3_ar(p, x1, y1, x2, y2, w, hd) {
  const L = Math.hypot(x2 - x1, y2 - y1); if (L < 0.004) { p.setAttribute('d', ''); return; }
  const ux = (x2 - x1) / L, uy = (y2 - y1) / L, h = Math.min(hd === undefined ? 0.17 : hd, L * 0.7), a = (w === undefined ? 0.03 : w) / 2, b = h * 0.5, bx = x2 - ux * h, by = y2 - uy * h;
  const pt = (x, y, o) => (x - uy * o).toFixed(4) + ' ' + (-(y + ux * o)).toFixed(4);
  p.setAttribute('d', 'M' + pt(x1, y1, a) + 'L' + pt(bx, by, a) + 'L' + pt(bx, by, b) + 'L' + pt(x2, y2, 0) + 'L' + pt(bx, by, -b) + 'L' + pt(bx, by, -a) + 'L' + pt(x1, y1, -a) + 'Z');
}
// bars: TEAL to YELLOW by row (gpt 005639), as an [r, g, b] list; R3_rgb mixes it to another colour
const R3_ramp = (i, n) => { const a = [0x3A, 0x8E, 0xA8], b = [0xC4, 0xB6, 0x00], e = n > 1 ? i / (n - 1) : 0; return a.map((c, j) => SP.mix(c, b[j], e)); };
const R3_rgb = (a, b, e) => 'rgb(' + a.map((c, j) => Math.round(SP.mix(c, b[j], e))).join(',') + ')';
// a curly brace whose width changes: the path of SP.brace, tip down, x0 to x1 at y (y up)
const R3_braceD = (x0, x1, y, d) => { const L = Math.max(0, x1 - x0), r = Math.min(d / 2, L / 4), X = v => v.toFixed(3); return 'M' + X(x0) + ' ' + X(-y) + 'q0 ' + X(r) + ' ' + X(r) + ' ' + X(r) + 'H' + X(x0 + L / 2 - r) + 'q' + X(r) + ' 0 ' + X(r) + ' ' + X(r) + 'q0 ' + X(-r) + ' ' + X(r) + ' ' + X(-r) + 'H' + X(x1 - r) + 'q' + X(r) + ' 0 ' + X(r) + ' ' + X(-r); };
// a control may jump to step k only when its line is typed; else it says what to type
const R3_open = (P, k) => { const b = P.bar.querySelector('button[data-k="' + k + '"]'); if (b && b.dataset.state === 'lock' && P.lockMsg) { P.say(P.lockMsg(k)); return false; } return true; };
// unlock testers for one long line that sets `name`: step k needs parts 1 to k on that line, so the steps open as it is typed
function R3_nest(name, parts) {
  const head = new RegExp('^[ \\t]*' + name + '\\s*=(?!=)');
  const lines = src => src.split('\n').filter(l => head.test(l));
  return parts.map((_, k) => ({test: src => lines(src).some(l => parts.slice(0, k + 1).every(p => p(l)))}));
}
// the first step whose line is not in the code of the last run (that run's failed checks belong there), or null
const R3_firstMissing = (n, id, beats) => { const r = typeof RES !== 'undefined' && RES[n] && RES[n].steps && RES[n].steps[id]; if (!r || !r.code) return null; const src = codeOnly(plain(r.code)); const k = beats.findIndex(rs => !rs.some(re => re.test(src))); return k < 0 ? null : k + 1; };

// ---------- c1 · dlogits in one go: softmax minus one-hot (1:31:18) ----------
// Idea: the 8 small steps of b1 to b6 collapse into three lines: the probabilities, minus 1 at the right letter, over n.
// Each row of dlogits is a set of forces on the 27 logits: the right letter one way, the other 26 the other way, with the
// same total, so the row sums to 0. A step goes against the gradient: wrong letters down, the right letter up.
// Quote: "the amount of push and pull is exactly equalized" (1:34:29).
// Picture: his 32 x 27 table of dlogits with the right letters lit (1:33:10), whole as a small picture with a brace pair
// (lead's call: no digits in it), the row in focus as 27 arrows with 5 letters named, and a balance: the 26 small arrows stacked against the one big arrow. The cycle button puts the right letter at p = 0.5 or
// 1 (no pull at all, 1:35:39) or makes a wrong letter confident (pulled hard, 1:35:58).
// Moves: M25 (arrow length is the size), M26 (softmax blue, the −1 red, in code and picture), M35 (one row lit),
// M29 (beat 3 keeps the arrows before ÷ n at half strength), M37 (the r1 batch, row 0 first). Beat 1 draws the arrows on the ramp.
STEPVIS['5:c1'] = n => {
  const C_ = R3_C, PR = (R3_D.probs || [...Array(32)].map(() => Array(27).fill(1 / 27))).map(p => { const s = R3_sum(p); return p.map(v => v / s); }), YB = R3_D.Yb || Array(32).fill(0), N = 32;
  const P = stepPanel(['softmax', '−1 at Yb', '÷ n'], 'Click a row of the table. The button under the panel moves p.', k => pl.go(k));
  P.zero = true;
  const T = R3_T(P), src = R3_map(P, ['logits', 'norm_logits', 'counts', 'probs', 'logprobs', 'loss'], 'logits');
  let row = 0, mode = 0;
  const heads = R3_heads(P, [
    [['loss', C_.R], [' = F.cross_entropy(', C_.W], ['logits', C_.B], [', Yb)', C_.W], ['   # b1 to b6: 8 small steps', C_.D]],
    [['dlogits', C_.Y], [' = ', C_.W], ['F.softmax(logits, 1)', C_.B]],
    [['dlogits', C_.Y], ['[range(n), Yb] ', C_.W], ['-= 1', C_.R]],
    [['dlogits', C_.Y], [' /= n', C_.W]]]);
  // the probabilities of a row, with the cycle button's change on the row in focus
  const rowP = r => {
    const p = PR[r], y = YB[r];
    if (r !== row || !mode) return p;
    if (mode < 3) { const py = mode === 1 ? 0.5 : 1, s = (1 - py) / Math.max(1e-9, 1 - p[y]); return p.map((v, j) => j === y ? py : v * s); }
    const w = p.reduce((b, v, j) => j !== y && v > p[b] ? j : b, y === 0 ? 1 : 0), s = 0.1 / Math.max(1e-9, 1 - p[w]);
    return p.map((v, j) => j === w ? 0.9 : v * s);
  };
  // left: the table, whole, a small picture with a brace pair. No digits: the one lit cell per row is the pattern.
  const TX = -6.25, TT = 2.2, CW = 0.1, RH = 0.1;
  SP.brace(P, TX + 27 * CW, TT + 0.06, TX, TT + 0.06, '27', {fs: 26, depth: 0.16, gap: 0.2});
  SP.brace(P, TX - 0.06, TT, TX - 0.06, TT - 32 * RH, '32', {fs: 26, depth: 0.16, gap: 0.2});
  const cells = PR.map((p, r) => p.map((_, c) => R3_rect(P, TX + c * CW + 0.006, TT - r * RH - 0.006, CW - 0.012, RH - 0.012, {fill: '#222'})));
  const lit = PR.map((_, r) => R3_rect(P, TX + YB[r] * CW + 0.006, TT - r * RH - 0.006, CW - 0.012, RH - 0.012, {fill: SP.WHITE}));
  const rowBox = R3_rect(P, TX - 0.03, 0, 27 * CW + 0.06, RH + 0.04, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.025});
  PR.forEach((_, r) => { const h = R3_rect(P, TX - 0.1, TT - r * RH, 27 * CW + 0.2, RH, {fill: '#000', 'fill-opacity': 0, style: 'cursor:pointer'}); h.dataset.r = r; });
  const nameT = T('', TX, TT - 32 * RH - 0.4, 30, C_.Y), shT = T('', TX + 1.3, TT - 32 * RH - 0.4, 24, C_.G);
  const rT = T('', TX, TT - 32 * RH - 0.92, 26, C_.W);
  // middle: the row in focus as 27 arrows; right: the balance. Both enter with beat 1.
  const AX0 = -3.05, AW = 0.265, Y0 = 0.55, S = 2.3, ax = j => AX0 + j * AW + AW / 2, mid = P.group();
  R3_lineEl(P, {x1: AX0, x2: AX0 + 27 * AW, y1: -Y0, y2: -Y0, stroke: C_.D}, mid);
  const rowT = T('', AX0, 2.85, 26, C_.W, 'start', mid);
  const ghosts = [...Array(27)].map(() => P.el('path', {}));
  const arrows = [...Array(27)].map(() => P.el('path', {}));
  const letters = R3_ITOS.map((c, j) => T(c, ax(j), -2.1, 26, C_.G, 'middle', mid));
  const pick = SP.box(P, [0, -1.88, 0.34, 0.44]);
  const MX = 5.0, MW = 0.42, S2 = 1.7, MC = MX + MW + 0.07;
  T('Σ row', MC, 2.85, 26, C_.G, 'middle', mid);
  R3_lineEl(P, {x1: MX - 0.1, x2: MX + 2 * MW + 0.25, y1: -Y0, y2: -Y0, stroke: C_.D}, mid);
  const gU = R3_rect(P, MX, 0, MW, 0, {fill: C_.B}), gD = R3_rect(P, MX + MW + 0.15, Y0, MW, 0, {fill: C_.R});
  const upS = [...Array(27)].map(() => R3_rect(P, MX, 0, MW, 0, {stroke: '#000', 'stroke-width': 0.006}));
  const dnS = R3_rect(P, MX + MW + 0.15, Y0, MW, 0, {fill: C_.R});
  const sumT = T('', MC, -1.55, 28, C_.W, 'middle');
  const eqT = T('', MC, -2.1, 24, C_.G, 'middle');
  const valT = R3_lineS(P, [], AX0, -3.05, 32);
  const divT = T('÷ 32', 0, Y0 - 1.25, 30, C_.Y);
  const RMP = [...Array(27)].map((_, j) => R3_ramp(j, 27)), BL = SP_HEX(C_.B);
  function frame(k, mv, t) {
    const at = R3_A(k, mv, t), cT = at(1, 0), e1 = at(1, 2), bx = at(2, 0), e2 = at(2, 1), e2c = at(2, 2), g3 = at(3, 0), e3 = at(3, 1), sc = SP.mix(1, 1 / N, e3);
    R3_head(heads, k, mv, t);
    // dlogits of row r as far as beat k: p, minus 1 at Yb (beat 2), over n (beat 3)
    const vals = r => rowP(r).map((v, j) => (v - (j === YB[r] ? e2 : 0)) * sc);
    const m = SP.mix(0.2, 1, e2) * sc;
    // step 0: the right letters (Yb) lit, as in his picture; then the values of dlogits
    PR.forEach((_, r) => { const v = vals(r); cells[r].forEach((x, c) => { if (!k) { x.setAttribute('fill', '#222'); x.setAttribute('fill-opacity', 1); } else { R3_fill(x, v[c], m); x.setAttribute('fill-opacity', +x.getAttribute('fill-opacity') * SP.mix(0.2, 1, cT)); } x.setAttribute('opacity', r === row ? 1 : 0.55); }); lit[r].setAttribute('opacity', (1 - cT) * (r === row ? 1 : 0.7)); });
    rowBox.setAttribute('y', -(TT - row * RH + 0.02));
    const own = R3_shape(n, 'c1', 'dlogits');
    nameT.textContent = k ? 'dlogits' : 'Yb'; nameT.setAttribute('fill', k ? C_.Y : C_.W);
    shT.textContent = own ? 'yours ' + own : ''; shT.setAttribute('fill', own && own !== '(32, 27)' ? C_.R : C_.G);
    const y = YB[row], p = rowP(row), v = vals(row);
    rT.textContent = 'row ' + row + ': Yb = ' + R3_ITOS[y];
    rowT.textContent = 'row ' + row + ' of dlogits';
    SP.fade(mid, at(1, 1, [0, 0.3]));
    // the letter of a big wrong arrow is named too
    const wr = v.reduce((b, d, j) => j !== y && Math.abs(d) > Math.abs(v[b]) ? j : b, y === 0 ? 1 : 0), named = mode === 3 ? wr : -1;
    // the arrows: on the TEAL to YELLOW ramp while they are the probabilities (beat 1); then blue up for the 26 wrong letters, red down for the right one
    v.forEach((d, j) => {
      const g = k === 1 ? at(1, 1, [0.5 * j / 27, 0.5 + 0.5 * j / 27]) : k ? 1 : 0, c = d >= 0 ? R3_rgb(RMP[j], BL, e2) : C_.R;
      R3_ar(arrows[j], ax(j), Y0, ax(j), Y0 + d * S * g, j === y ? 0.05 : 0.035); arrows[j].setAttribute('fill', c);
      const d0 = p[j] - (j === y ? 1 : 0);
      R3_ar(ghosts[j], ax(j), Y0, ax(j), Y0 + d0 * S, j === y ? 0.05 : 0.035); ghosts[j].setAttribute('fill', d0 >= 0 ? C_.B : C_.R); ghosts[j].setAttribute('opacity', 0.5 * g3);
      const on = j === y || j === 0 || j === 1 || j === 13 || j === 26 || j === named;
      letters[j].setAttribute('opacity', on ? 1 : 0); letters[j].setAttribute('fill', j === y && k >= 2 ? C_.R : j === named ? C_.B : j === y ? C_.W : C_.G);
    });
    pick.setAttribute('x', ax(y) - 0.17); SP.fade(pick, bx);
    divT.setAttribute('x', ax(y) + 0.25); SP.fade(divT, g3);
    // the balance: the up arrows stacked against the down arrows. Beat 3 keeps the size before ÷ n, at half strength.
    let top = Y0;
    v.forEach((d, j) => { const h = Math.max(d, 0) * S2 * e1; upS[j].setAttribute('y', -(top + h)); upS[j].setAttribute('height', h); upS[j].setAttribute('fill', R3_rgb(RMP[j], BL, e2)); top += h; });
    const dn = R3_sum(v.map(d => Math.max(-d, 0))) * S2;
    dnS.setAttribute('height', dn);
    const up0 = (1 - p[y]) * S2; gU.setAttribute('y', -(Y0 + up0)); gU.setAttribute('height', up0); gD.setAttribute('height', up0); SP.fade(gU, 0.5 * g3); SP.fade(gD, 0.5 * g3);
    const s = R3_sum(v), z = Math.abs(s) < 5e-3;
    sumT.textContent = e1 ? 'Σ = ' + (z ? '0' : R3_f(s, 2)) : '';
    sumT.setAttribute('fill', k >= 2 && z ? C_.Y : C_.W);
    SP.fade(sumT, e1);
    eqT.textContent = (1 - p[y]) * S2 > 0.004 ? 'pull up = pull down' : 'p = 1: no pull';
    eqT.setAttribute('fill', (1 - p[y]) * S2 > 0.004 ? C_.G : C_.Y); SP.fade(eqT, e2c);
    const d0 = p[y] - 1, L = R3_ITOS[y], head = 'dlogits[' + row + ', ' + L + '] = ';
    R3_set(valT, !k ? [] : k === 1 ? [[head, C_.W], ['p[' + L + '] = ' + p[y].toFixed(2), C_.B]]
      : k === 2 ? [[head, C_.W], [p[y].toFixed(2), C_.B], [' − 1', C_.R], [' = ' + R3_f(d0, 2), C_.W]]
      : [[head + R3_f(d0, 2) + ' ÷ 32 = ', C_.W], [R3_f(d0 / N, 4), C_.Y]]);
    SP.fade(valT, k === 1 ? e1 : k === 2 ? at(2, 1, [0, 0.3]) : 1);
    R3_own(src, n, 'c1', 'dlogits = autograd, rows sum to 0', ['dlogits ≠ autograd', 'Σ row ≠ 0'], R3_REF);
  }
  const pl = R3_plays(P, frame, {1: [[700, 0], [1100, 1], [700, 2]], 2: [[500, 0], [1100, 1], [600, 2]], 3: [[500, 0], [1100, 1]]});
  const SAY = ['', 'p = 0.5 at the right letter: <em>half the pull</em>', 'p = 1 at the right letter: <em>no push, no pull</em>', 'a wrong letter at p = 0.9: <em>a big arrow</em>, so a step pulls it down hard'];
  R3_cycle(P, ['row as it is', 'right letter p = 0.5', 'right letter p = 1', 'wrong letter p = 0.9'], 0, i => { mode = i; clearTimeout(P.timer);
    if (P.at !== 2) { if (!R3_open(P, 2)) { frame(P.at, R3_REST, 1); return; } P.press(2); }   // the forces at full size
    frame(P.at, R3_REST, 1); P.say(i ? SAY[i] : 'Row ' + row + ' as it is.'); });
  P.svg.addEventListener('click', ev => {
    const d = ev.target.dataset && ev.target.dataset.r; if (d === undefined) return;
    row = +d; clearTimeout(P.timer); frame(P.at, R3_REST, 1);
    P.say('row ' + row + ': the right letter is <em>' + R3_ITOS[YB[row]] + '</em>, p = ' + rowP(row)[YB[row]].toFixed(3));
  });
  P.press(0); frame(0, R3_REST, 1);
  LIVE_UPD.push(() => { clearTimeout(P.timer); frame(P.at, R3_REST, 1); });
  return P.box;
};
const R3_NN = '(n|batch_size|32|\\w+\\.shape\\[0\\]|len\\(\\w+\\))';
const R3_C1 = [
  [/^[ \t]*dlogits\s*=\s*\(?\s*((F|torch|nn\s*\.\s*functional)\s*\.\s*softmax\s*\(\s*logits\s*,\s*(dim\s*=\s*)?-?1\s*\)|logits\s*\.\s*softmax\s*\(\s*(dim\s*=\s*)?-?1\s*\)|probs\b|logits\s*\.\s*exp\s*\(\s*\)\s*\/)/m],
  [/^[ \t]*dlogits\s*\[[^\]\n]*,\s*Yb\s*\]\s*(-=\s*1\b|=\s*dlogits\s*\[[^\]\n]*\]\s*-\s*1\b)/m, /^[ \t]*dlogits\s*[-+]?=.*one_hot\s*\(\s*Yb/m],
  [new RegExp('^[ \\t]*dlogits\\s*(\\/=\\s*' + R3_NN + '|\\*=\\s*1(\\.0?)?\\s*\\/\\s*' + R3_NN + '|=\\s*dlogits\\s*(\\/\\s*' + R3_NN + '|\\*\\s*1(\\.0?)?\\s*\\/\\s*' + R3_NN + '))\\s*$', 'm'),
   new RegExp('^[ \\t]*dlogits\\s*=.*one_hot.*\\)\\s*\\/\\s*' + R3_NN + '\\s*$', 'm')]];
// checks: allclose against autograd (the whole, so the ÷ n line), rows sum to 0 (the −1 line); a missing line takes both
UNLOCK['5:c1'] = {beats: R3_C1,
  show: ['dlogits = F.softmax(logits, 1)', 'dlogits[range(n), Yb] -= 1', 'dlogits /= n'],
  get checks() { const k = R3_firstMissing(5, 'c1', R3_C1); return k ? [k, k] : [3, 2]; }};

// ---------- d1 · The batchnorm forward pass in one line (1:37:18) ----------
// Idea: batchnorm is one formula. Subtract the batch mean, divide by the batch spread, then scale by bngain and shift
// by bnbias. The 7 small lines glue into one expression, with the same result.
// Quote: "we get the exact same result as before" (1:37:20).
// Picture: the paper formula y = γ (x − μ) / √(σ² + ε) + β, with his names under it (1:37:34), and the 32 values of one
// neuron as dots on a line. Each part of the line moves them: centre, squeeze, stretch, shift. A ghost of the start stays.
// Steps: one line, typed left to right: step k opens when the line has parts 1 to k.
// Moves: M26 (μ gold, σ² purple, in formula and picture), M29 (ghost dots), M28 (the gain and bias buttons move the dots),
// M35 (the other parts of the formula dim).
STEPVIS['5:d1'] = n => {
  const C_ = R3_C, D1 = R3_D.d1 || {x: [Array(32).fill(0)], gain: [1], bias: [0], maxdiff: 0}, NJ = D1.x.length;
  const P = stepPanel(['− mean', '÷ √(var + ε)', '× bngain', '+ bnbias'], 'The buttons under the panel change the neuron, bngain and bnbias.', k => pl.go(k));
  P.zero = true;
  const T = R3_T(P), src = R3_map(P, ['hprebn', '7 small lines', 'hpreact', '…', 'loss'], 'hpreact');
  let j = 0, gm = 0, bm = 0;
  const GM = [null, 2, 0.5], BM = [null, 1, -1];
  const heads = R3_heads(P, [
    [['hprebn', C_.B], [' = embcat @ W1 + b1', C_.W], ['   # x: 32 rows per neuron', C_.D]],
    [['hpreact_fast = … (', C_.D], ['hprebn - hprebn.mean(0, keepdim=True)', C_.O], [') …', C_.D]],
    [['… (…) / ', C_.D], ['torch.sqrt(hprebn.var(0, keepdim=True, unbiased=True) + 1e-5)', C_.V], [' …', C_.D]],
    [['hpreact_fast = ', C_.D], ['bngain', C_.W], [' * (…) / torch.sqrt(…) …', C_.D]],
    [['hpreact_fast = bngain * (…) / torch.sqrt(…) ', C_.D], ['+ bnbias', C_.W]]]);
  // the paper formula, each part with the step it belongs to: [text, x, y, colour, step]
  const DX = 0.6, FY = 2.62, FB = 2.28, FD = 1.86, FM = 2.28;
  const FP = [['y', -4.4, FM, C_.W, 4], ['=', -3.75, FM, C_.D, 4], ['γ', -3.05, FM, C_.W, 3], ['·', -2.5, FM, C_.D, 3], ['(', -1.3, FY, C_.D, 1], ['x', -0.9, FY, C_.B, 0], ['−', -0.25, FY, C_.O, 1], ['μ', 0.4, FY, C_.O, 1], [')', 0.85, FY, C_.D, 1], ['√(σ² + ε)', -0.2, FD, C_.V, 2], ['+', 2.35, FM, C_.W, 4], ['β', 3.05, FM, C_.W, 4]];
  const fS = FP.map(([s, x, y, c]) => T(s, x + DX, y, 44, c, 'middle'));
  const fB = R3_lineEl(P, {x1: -1.75 + DX, x2: 1.35 + DX, y1: -FB, y2: -FB, stroke: C_.V, 'stroke-width': 0.03});
  // his names under the parts, each in the colour of its symbol
  const LB = [[[['y', C_.W], [' hpreact', C_.G]], -4.5, 4], [[['γ', C_.W], [' bngain', C_.G]], -3.0, 3], [[['x', C_.B], [' hprebn', C_.G]], -1.45, 0], [[['μ', C_.O], [', ', C_.G], ['σ²', C_.V], [' over the batch', C_.G]], 0.7, 1], [[['β', C_.W], [' bnbias', C_.G]], 3.05, 4]];
  const lS = LB.map(([parts, x]) => R3_lineS(P, parts, x + DX, 1.22, 26, null, 'middle'));
  // the number line, -6 to 6: marks at each 2, numbers at -4, 0, 4
  const AY = -1.55, px = v => Math.max(-6.3, Math.min(6.3, v * 1.05));
  R3_lineEl(P, {x1: -6.4, x2: 6.4, y1: -AY, y2: -AY, stroke: C_.D});
  [-6, -4, -2, 0, 2, 4, 6].forEach(v => { R3_lineEl(P, {x1: px(v), x2: px(v), y1: -(AY + 0.06), y2: -(AY - 0.06), stroke: C_.D}); if (v % 4 === 0) T(String(v).replace('-', '−'), px(v), AY - 0.3, 26, C_.G, 'middle'); });
  const dy = i => AY + 0.22 + (i % 5) * 0.19;
  const ghost = [...Array(32)].map((_, i) => P.el('circle', {r: 0.065, cy: -dy(i), fill: 'none', stroke: C_.D, 'stroke-width': 0.016, opacity: 0.7}));
  const dots = [...Array(32)].map((_, i) => P.el('circle', {r: 0.065, cy: -dy(i), fill: C_.B}));
  const muL = R3_lineEl(P, {stroke: C_.O, 'stroke-width': 0.035});
  const muT = T('μ', 0, AY + 1.42, 30, C_.O, 'middle');
  const br = P.el('path', {fill: 'none', stroke: C_.V, 'stroke-width': 0.026});
  const brT = T('', 0, AY - 1.12, 26, C_.V, 'middle');
  const shift = P.el('path', {fill: C_.W});
  const statT = R3_lineS(P, [], -6.66, -3.5, 28);
  const nT = T('', 6.81, -3.5, 26, C_.G, 'end');
  const stats = v => { const m = R3_sum(v) / v.length, s2 = R3_sum(v.map(x => (x - m) * (x - m))) / (v.length - 1); return [m, s2]; };
  function frame(k, mv, t) {
    const at = R3_A(k, mv, t), x = D1.x[j], [m, s2] = stats(x), sd = Math.sqrt(s2 + 1e-5);
    const gain = GM[gm] === null ? D1.gain[j] : GM[gm], bias = BM[bm] === null ? D1.bias[j] : BM[bm];
    const e1 = at(1, 1), e2 = at(2, 1), e3 = at(3, 1), e4 = at(4, 1);
    R3_head(heads, k, mv, t);
    // the part of this step lights first; the dots move after a hold
    const op = q => q === 0 ? (k ? 0.7 : 1) : q === k ? SP.mix(0.2, 1, at(k, 0)) : q < k ? 0.7 : 0.2;
    fS.forEach((e, i) => SP.fade(e, op(FP[i][4]))); SP.fade(fB, op(2));
    lS.forEach((e, i) => SP.fade(e, op(LB[i][2])));
    const v = x.map(a => ((a - m * e1) / SP.mix(1, sd, e2)) * SP.mix(1, gain, e3) + bias * e4);
    v.forEach((a, i) => { dots[i].setAttribute('cx', px(a)); ghost[i].setAttribute('cx', px(x[i])); });
    const [m2, s22] = stats(v), s = Math.sqrt(s22);
    R3_seg(muL, px(m2), AY - 0.1, px(m2), AY + 1.2); muT.setAttribute('x', px(m2));
    br.setAttribute('d', R3_braceD(px(m2 - s), px(m2 + s), AY - 0.56, 0.2));
    brT.setAttribute('x', Math.max(-5.4, Math.min(5.4, px(m2)))); brT.textContent = '±σ = ' + s.toFixed(2);
    // beat 4: an arrow from the mean before + bnbias to the mean after
    R3_ar(shift, px(0), AY + 1.82, px(bias * e4), AY + 1.82, 0.03); SP.fade(shift, k === 4 ? 1 : 0);
    R3_set(statT, [['mean ', C_.G], [R3_f(m2, 2), C_.O], ['   std ', C_.G], [s.toFixed(2), C_.V], k >= 3 ? ['   γ ' + gain.toFixed(2), C_.W] : ['', C_.W], k >= 4 ? ['   β ' + R3_f(bias, 2), C_.W] : ['', C_.W]]);
    nT.textContent = 'neuron ' + j + ' of 64';
    // own: the max diff the box prints, after the check
    const o = R3_out(n, 'd1'), md = o && o.match(/max diff:\s*tensor\(\s*([-+0-9.eE]+)/), c = R3_checks(n, 'd1');
    if (c) { src.textContent = 'your run: max diff ' + (md ? R3_e(+md[1]) : '?') + (c[0] ? ', = hpreact' : ', ≠ hpreact'); src.setAttribute('fill', c[0] ? C_.N : C_.R); }
    else { src.textContent = R3_REF + ', max diff ' + R3_e(D1.maxdiff); src.setAttribute('fill', C_.G); }
  }
  const PL = [[400, 0, 200], [1000, 1]], pl = R3_plays(P, frame, {1: PL, 2: PL, 3: PL, 4: PL});
  const to = (k, s) => { clearTimeout(P.timer); if (P.at < k) { if (!R3_open(P, k)) { frame(P.at, R3_REST, 1); return; } P.press(k); } frame(P.at, R3_REST, 1); P.say(s); };
  R3_cycle(P, [...Array(NJ)].map((_, i) => 'neuron ' + i), 0, i => { j = i; clearTimeout(P.timer); frame(P.at, R3_REST, 1); const [m, s2] = stats(D1.x[i]); P.say('neuron ' + i + ': mean <em>' + R3_f(m) + '</em>, std <em>' + Math.sqrt(s2).toFixed(2) + '</em>'); });
  R3_cycle(P, ['bngain as trained', 'bngain = 2', 'bngain = 0.5'], 0, i => { gm = i; to(3, i ? 'bngain ' + GM[i] + ': the spread becomes <em>' + GM[i] + '</em>' : 'bngain as trained: <em>' + D1.gain[j].toFixed(2) + '</em>, near 1 at the start'); });
  R3_cycle(P, ['bnbias as trained', 'bnbias = +1', 'bnbias = −1'], 0, i => { bm = i; to(4, i ? 'bnbias ' + R3_f(BM[i], 0) + ': the mean moves to <em>' + R3_f(BM[i], 0) + '</em>' : 'bnbias as trained: <em>' + R3_f(D1.bias[j]) + '</em>, near 0 at the start'); });
  P.press(0); frame(0, R3_REST, 1);
  LIVE_UPD.push(() => { clearTimeout(P.timer); frame(P.at, R3_REST, 1); });
  return P.box;
};
const R3_D1 = R3_nest('hpreact_fast', [
  l => /\bhprebn\s*-\s*\(?\s*(hprebn\s*\.\s*(mean|sum)\s*\(|torch\s*\.\s*mean\s*\(\s*hprebn|bnmeani\b|\(?\s*1(\.0?)?\s*\/\s*n\s*\)?\s*\*\s*hprebn\s*\.\s*sum)/.test(l),
  l => /(\bsqrt\s*\(|\*\*\s*\(?\s*-?\s*0?\.5|\brsqrt\s*\(|\bbnvar_inv\b|\.\s*std\s*\()/.test(l) && /(\bvar\s*\(|\bstd\s*\(|\bbnvar(_inv)?\b)/.test(l) && !/unbiased\s*=\s*False|correction\s*=\s*0\b/.test(l),
  l => /\bbngain\b/.test(l),
  l => /\bbnbias\b/.test(l)]).map(t => [t]);
const R3_D1S = 'hpreact_fast = bngain * (hprebn - hprebn.mean(0, keepdim=True)) / torch.sqrt(hprebn.var(0, keepdim=True, unbiased=True) + 1e-5) + bnbias';
// the one check (max diff < 1e-5) belongs to the first part missing from the run's line; with all four parts, to the
// spread (no eps of 1e-5) or the whole line
UNLOCK['5:d1'] = {beats: R3_D1, show: [R3_D1S, R3_D1S, R3_D1S, R3_D1S],
  get checks() { const k = R3_firstMissing(5, 'd1', R3_D1); if (k) return [k]; const r = RES[5] && RES[5].steps && RES[5].steps.d1; return [r && r.code && !/hpreact_fast\s*=.*(1e-5|1e-05|0\.00001)/.test(r.code) ? 2 : 4]; }};

// ---------- d2 · The batchnorm backward pass in one line (1:48:02) ----------
// Idea: each input x has three routes to the output: straight through x̂, through the mean μ, and through the variance
// σ². μ and σ² are shared by all 32 rows, so every row's gradient takes a share of every other row's. The one line adds
// the three returns, times bngain·bnvar_inv/n. Each column of dhprebn sums to 0 (checked with torch: 3.6e-09).
// Quote: "there are three arrows mu Sigma squared and the associated X hat" (1:44:44); "in total there are 33 arrows"
// (1:42:19).
// Picture: his graph on paper (1:38:52): x on the left, μ and σ² in the middle, x̂ on the right, 8 of the 32 rows, dots and a brace. Each
// step lights one route back to every x. Right: dhpreact of one neuron, and the bracket built term by term, one bar per
// row: the straight part, then the same shift for all rows (μ), then a tilt along x̂ (σ²). Step 4 scales it to dhprebn,
// over autograd's outline. Click a dhpreact bar: its own bar jumps, and every other bar moves a little.
// Steps: one line, typed left to right: step k opens when the line has parts 1 to k (step 4: the factor, closed).
// Moves: M25 (the three returns add, tip to tail), M35 (row in focus lit), M20 (bump one bar, watch all move), M26.
STEPVIS['5:d2'] = n => {
  const C_ = R3_C, Z = Array(32).fill(0), D2 = R3_D.d2 || {g: [Z], xh: [Z], gain: [1], vinv: [1], ag: [Z]}, N = 32, NJ = D2.g.length;
  const P = stepPanel(['straight', 'through μ', 'through σ²', '× factor'], 'Click a dhpreact bar to bump it.', k => pl.go(k));
  P.zero = true;
  const TX = R3_T(P), src = R3_map(P, ['…', 'embcat', 'hprebn', 'b9 to b14', 'hpreact', '…', 'loss'], 'hprebn');
  let j = 0, f = 0;
  const bump = D2.g.map(() => Array(32).fill(0));
  const T = [['dhprebn = ', C_.W, 0], ['bngain*bnvar_inv/n', C_.Y, 4], [' * (', C_.W, 0], ['n*dhpreact', C_.B, 1], [' - dhpreact.sum(0)', C_.O, 2], [' - n/(n-1)*bnraw*(dhpreact*bnraw).sum(0)', C_.V, 3], [')', C_.W, 0]];
  const heads = R3_heads(P, [
    [['dhpreact', C_.R], [' (32, 64) from b8   ', C_.W], ['# x → μ, σ² → x̂ → y', C_.D]],
    ...[1, 2, 3, 4].map(k => T.map(([s, c, i]) => [s, i === 0 ? C_.W : i === k ? c : i < k || k === 4 ? c : C_.K]))]);
  heads.slice(1, 4).forEach(g => [...g.querySelectorAll('tspan')].forEach((e, i) => { if (T[i][2] && T[i][2] < 4 && T[i][2] !== heads.indexOf(g)) e.setAttribute('opacity', T[i][2] < heads.indexOf(g) ? 0.55 : 1); }));
  // left: the graph, rows 0 to 7, with dots and a brace for all 32. It dims at beat 4.
  const gr = P.group(), XL = -5.95, XR = -1.3, MU = [-3.6, 1.75], SG = [-3.6, -0.45], ry = i => 2.3 - i * 0.48, R8 = [0, 1, 2, 3, 4, 5, 6, 7], RB = ry(7) - 0.45;
  TX('x', XL, 2.82, 30, C_.B, 'middle', gr); TX('x̂', XR, 2.82, 30, C_.G, 'middle', gr);
  SP.vdots(P, XL, RB, gr, C_.G); SP.vdots(P, XR, RB, gr, C_.G);
  SP.brace(P, XL - 0.22, ry(0) + 0.15, XL - 0.22, RB - 0.15, '32', {fs: 28, depth: 0.16, gap: 0.22, parent: gr});
  const fw = (a, b) => R3_lineEl(P, {x1: a[0], y1: -a[1], x2: b[0], y2: -b[1], stroke: '#2C2C2C', 'stroke-width': 0.015}, gr);
  R8.forEach(i => { fw([XL, ry(i)], [XR, ry(i)]); fw([XL, ry(i)], MU); fw([XL, ry(i)], SG); fw(MU, [XR, ry(i)]); fw(SG, [XR, ry(i)]); });
  fw(MU, SG);
  // backward routes: lines that grow from their start to their end
  const mk = c => R3_lineEl(P, {stroke: c, 'stroke-width': 0.03, 'stroke-linecap': 'round'}, gr);
  const R = {d: R8.map(() => mk(C_.B)), mi: R8.map(() => mk(C_.O)), mo: R8.map(() => mk(C_.O)), vi: R8.map(() => mk(C_.V)), vo: R8.map(() => mk(C_.V)), sm: mk(C_.O)};
  const grow = (l, a, b, e) => { R3_seg(l, a[0], a[1], SP.mix(a[0], b[0], e), SP.mix(a[1], b[1], e)); l.setAttribute('opacity', e > 0 ? 1 : 0); };
  const xN = R8.map(i => P.el('circle', {cx: XL, cy: -ry(i), r: 0.13, fill: '#111', stroke: C_.B, 'stroke-width': 0.025}, gr));
  R8.forEach(i => P.el('circle', {cx: XR, cy: -ry(i), r: 0.13, fill: '#111', stroke: C_.G, 'stroke-width': 0.025}, gr));
  [[MU, 'μ', C_.O], [SG, 'σ²', C_.V]].forEach(([c, s, col]) => { P.el('circle', {cx: c[0], cy: -c[1], r: 0.29, fill: '#111', stroke: col, 'stroke-width': 0.03}, gr); TX(s, c[0], c[1], 30, col, 'middle', gr); });
  const t33 = TX('32 + 1 = 33 arrows into μ', MU[0], 2.82, 24, C_.O, 'middle', gr);
  // right top: dhpreact of the neuron; right bottom: the bracket, one bar per row
  const CX = 0.25, CW = 0.2, cx = i => CX + i * CW + CW / 2, GY = 2.05, MY = -1.0, top = P.group();
  const gL = TX('', CX, 2.85, 26, C_.W, 'start', top);
  R3_lineEl(P, {x1: CX, x2: CX + 32 * CW, y1: -GY, y2: -GY, stroke: C_.D}, top);
  const gB = Z.map(() => R3_rect(P, 0, 0, CW - 0.04, 0, {}, top));
  Z.forEach((_, i) => { const h = R3_rect(P, CX + i * CW, GY + 0.7, CW, 1.4, {fill: '#000', 'fill-opacity': 0, style: 'cursor:pointer'}); h.dataset.b = i; });
  const mL = TX('', CX, 0.95, 26, C_.W);
  R3_lineEl(P, {x1: CX, x2: CX + 32 * CW, y1: -MY, y2: -MY, stroke: C_.D});
  const sA = Z.map(() => R3_rect(P, 0, 0, CW - 0.04, 0, {fill: C_.B})), sB = Z.map(() => R3_rect(P, 0, 0, CW - 0.04, 0, {fill: C_.O})), sV = Z.map(() => R3_rect(P, 0, 0, CW - 0.04, 0, {fill: C_.V}));
  const fB = Z.map(() => R3_rect(P, 0, 0, CW - 0.04, 0, {fill: C_.Y})), aB = Z.map(() => R3_rect(P, 0, 0, CW - 0.04, 0, {fill: 'none', stroke: C_.G, 'stroke-width': 0.012}));
  const fa = {fill: 'none', stroke: C_.Y, 'stroke-width': 0.02, 'stroke-dasharray': '0.06 0.05', 'pointer-events': 'none'}, focus = [R3_rect(P, 0, GY + 0.72, CW, 1.44, fa), R3_rect(P, 0, MY + 1.75, CW, 3.5, fa)];
  // numbers under 3 bars, each on a thin leader: the row in focus and the two largest bars away from it
  const lead = [0, 1, 2].map(() => R3_lineEl(P, {stroke: C_.D, 'stroke-width': 0.012})), numT = [0, 1, 2].map(() => TX('', 0, -3.08, 24, C_.W, 'middle'));
  const pick3 = vals => { const out = [f], score = vals.map((v, i) => [Math.abs(v), i]).sort((a, b) => b[0] - a[0]); for (const [, i] of score) { if (out.length === 3) break; if (out.every(o => Math.abs(o - i) >= 7) && i > 2 && i < 29) out.push(i); } return out; };
  const sumT = R3_lineS(P, [], CX, -3.6, 26);
  const fT = TX('', 6.81, -3.6, 24, C_.G, 'end');
  // the three terms of the bracket and the factor, from dhpreact (with the bumps) and bnraw of neuron j
  const terms = jj => {
    const g = D2.g[jj].map((v, i) => v + bump[jj][i]), xh = D2.xh[jj], sg = R3_sum(g), sgx = R3_sum(g.map((v, i) => v * xh[i]));
    return {g, A: g.map(v => N * v), B: -sg, V: xh.map(x => -N / (N - 1) * x * sgx), fac: D2.gain[jj] * D2.vinv[jj] / N};
  };
  const base = D2.g.map((_, jj) => { const q = terms(jj), gm = Math.max(1e-12, ...q.g.map(Math.abs)); let mm = 1e-12, tm = 1e-12;
    q.A.forEach((a, i) => { mm = Math.max(mm, Math.abs(a), Math.abs(a + q.B), Math.abs(a + q.B + q.V[i])); tm = Math.max(tm, Math.abs((a + q.B + q.V[i]) * q.fac)); }); return {gm, mm, tm}; });
  function frame(k, mv, t) {
    const at = R3_A(k, mv, t), q = terms(j), b = base[j], GS = 0.6 / b.gm, MS = 1.3 / b.mm, FS = 1.3 / b.tm, cl = v => Math.max(-1.75, Math.min(1.75, v));
    R3_head(heads, k, mv, t);
    // beat 1: route back, hold, bars. Beats 2 and 3: into the node, hold, node to every x, hold, bars. Beat 4: the rest dims, hold, the factor, hold, autograd's outline.
    const e1 = at(1, 0), e1b = at(1, 1), e2i = at(2, 0), e2o = at(2, 1), e2b = at(2, 2), e3i = at(3, 0), e3o = at(3, 1), e3b = at(3, 2), dimE = at(4, 0), fin = at(4, 1), out = at(4, 2);
    SP.dim(gr, dimE, 0.3); SP.dim(top, dimE, 0.3);
    R8.forEach(i => {
      const o = i === f ? 1 : 0.35, w = i === f ? 0.045 : 0.022, X = [XL, ry(i)], H = [XR, ry(i)];
      grow(R.d[i], H, X, e1); grow(R.mi[i], H, MU, e2i); grow(R.mo[i], MU, X, e2o); grow(R.vi[i], H, SG, e3i); grow(R.vo[i], SG, X, e3o);
      ['d', 'mi', 'mo', 'vi', 'vo'].forEach(key => { if (+R[key][i].getAttribute('opacity')) R[key][i].setAttribute('opacity', o); R[key][i].setAttribute('stroke-width', w); });
      xN[i].setAttribute('fill', k === 4 ? C_.Y : '#111'); xN[i].setAttribute('fill-opacity', k === 4 ? SP.mix(0.15, 1, fin) * (i === f ? 1 : 0.5) : 1);
    });
    grow(R.sm, SG, MU, e2i); SP.fade(t33, at(2, 0, [0.5, 1]) * (k === 2 ? 1 : 0.4));
    gL.textContent = 'dhpreact[:, ' + j + ']';
    q.g.forEach((v, i) => { const r = gB[i]; r.setAttribute('x', cx(i) - (CW - 0.04) / 2); R3_vbar(r, GY, GY + Math.max(-0.75, Math.min(0.75, v * GS))); r.setAttribute('fill', v >= 0 ? C_.B : C_.R); r.setAttribute('opacity', i === f || !bump[j].some(Boolean) ? 1 : 0.6); });
    // the bracket: straight (blue), + the shared μ shift (gold), + the σ² tilt (purple); step 4: × factor (yellow)
    const shown = [];
    q.A.forEach((a, i) => {
      const x = cx(i) - (CW - 0.04) / 2, y1 = cl(a * MS), y2 = cl((a + q.B * e2b) * MS), y3 = cl((a + q.B * e2b + q.V[i] * e3b) * MS);
      [[sA[i], MY, MY + y1 * e1b], [sB[i], MY + y1, MY + y2], [sV[i], MY + y2, MY + y3]].forEach(([r, u, v]) => { r.setAttribute('x', x); R3_vbar(r, u, v); r.setAttribute('opacity', (1 - fin) * (k ? 1 : 0)); });
      const tot = (a + q.B + q.V[i]) * q.fac;
      fB[i].setAttribute('x', x); R3_vbar(fB[i], MY, MY + cl(tot * FS)); fB[i].setAttribute('opacity', fin);
      aB[i].setAttribute('x', x); R3_vbar(aB[i], MY, MY + cl(D2.ag[j][i] * FS)); aB[i].setAttribute('opacity', !bump[j].some(Boolean) ? out : 0);
      shown.push(k === 4 ? tot : a + q.B * (k >= 2 ? 1 : 0) + (k >= 3 ? q.V[i] : 0));
    });
    focus.forEach(r => { r.setAttribute('x', CX + f * CW); SP.fade(r, k ? 1 : 0.4); });
    mL.textContent = k === 4 ? 'dhprebn[:, ' + j + ']' + (bump[j].some(Boolean) ? '' : '   outline: autograd') : k ? 'inside the bracket' : '';
    // numbers under 3 bars, once the bars of this beat have landed
    const num = k === 1 ? e1b : k === 2 ? e2b : k === 3 ? e3b : k === 4 ? fin : 0;
    pick3(shown).forEach((i, u) => { const end = MY + Math.min(0, cl(shown[i] * (k === 4 ? FS : MS))); R3_seg(lead[u], cx(i), end - 0.03, cx(i), -2.92); SP.fade(lead[u], 0.8 * num);
      numT[u].setAttribute('x', Math.max(CX + 0.45, Math.min(6.4, cx(i)))); numT[u].textContent = R3_e(shown[i]); numT[u].setAttribute('fill', k === 4 ? C_.Y : C_.W); SP.fade(numT[u], num); });
    const s = R3_sum(shown);
    const z = Math.abs(s) < (k === 4 ? 1e-7 : 1e-5);
    R3_set(sumT, k ? [['Σ column = ', C_.G], [z ? '0' : R3_e(s), z ? C_.Y : C_.W]] : []);
    fT.textContent = k === 4 ? '× ' + q.fac.toFixed(4) + ', all 64 neurons at once' : 'neuron ' + j + ' of 64';
    R3_own(src, n, 'd2', 'dhprebn = autograd', ['dhprebn ≠ autograd'], R3_REF);
    const own = R3_shape(n, 'd2', 'dhprebn');
    if (own && own !== '(32, 64)') { const c = R3_checks(n, 'd2'), base0 = c ? 'your run: ' + (c[0] === false ? 'dhprebn ≠ autograd' : 'dhprebn = autograd') : R3_REF; src.textContent = base0 + ', shape ' + own; src.setAttribute('fill', C_.R); }
  }
  const pl = R3_plays(P, frame, {1: [[1000, 0], [900, 1]], 2: [[900, 0], [900, 1], [800, 2]], 3: [[900, 0], [900, 1], [800, 2]], 4: [[500, 0], [1000, 1], [600, 2]]});
  R3_cycle(P, [...Array(NJ)].map((_, i) => 'neuron ' + i), 0, i => { j = i; clearTimeout(P.timer); frame(P.at, R3_REST, 1); P.say('neuron ' + i + ': its own μ and σ², the same line'); });
  P.svg.addEventListener('click', ev => {
    const d = ev.target.dataset && ev.target.dataset.b; if (d === undefined) return;
    const i = +d; f = i; bump[j][i] = bump[j][i] ? 0 : (D2.g[j][i] < 0 ? -1 : 1) * 0.6 * base[j].gm;   // away from 0, so the bar grows
    clearTimeout(P.timer); frame(P.at, R3_REST, 1);
    P.say(bump[j][i] ? 'dhpreact[' + i + '] ' + (bump[j][i] < 0 ? '' : '+') + R3_f(bump[j][i], 4) + ': <em>its own bar jumps</em>, every other bar moves a little' : 'row ' + i + ' back as it was');
  });
  P.press(0); frame(0, R3_REST, 1);
  LIVE_UPD.push(() => { clearTimeout(P.timer); frame(P.at, R3_REST, 1); });
  return P.box;
};
const R3_bal = l => { let d = 0; for (const ch of l) { if (ch === '(') d++; else if (ch === ')' && --d < 0) return false; } return d === 0; };
const R3_D2 = R3_nest('dhprebn', [
  l => /(\(\s*|\bn\s*\*\s*)dhpreact\b(?!\s*(\.|\*\s*bnraw|\[))/.test(l) || /\bdhpreact\s*\*\s*n\b/.test(l),
  l => /\bdhpreact\s*\.\s*(sum|mean)\s*\(|torch\s*\.\s*(sum|mean)\s*\(\s*dhpreact\s*,/.test(l),
  l => /\(\s*(dhpreact\s*\*\s*bnraw|bnraw\s*\*\s*dhpreact)\s*\)\s*\.\s*(sum|mean)\s*\(|(sum|mean)\s*\(\s*(dhpreact\s*\*\s*bnraw|bnraw\s*\*\s*dhpreact)\s*,/.test(l),
  l => /\bbngain\b/.test(l) && /\bbnvar_inv\b|\bbnvar\b/.test(l) && /\)\s*$/.test(l) && R3_bal(l)]).map(t => [t]);
const R3_D2S = 'dhprebn = bngain*bnvar_inv/n * (n*dhpreact - dhpreact.sum(0) - n/(n-1)*bnraw*(dhpreact*bnraw).sum(0))';
// the one check (allclose against autograd) belongs to the first part missing from the run's line; with all parts, to
// the σ² route when Bessel's n/(n-1) is missing, else to the factor
UNLOCK['5:d2'] = {beats: R3_D2, show: [R3_D2S, R3_D2S, R3_D2S, R3_D2S],
  get checks() { const k = R3_firstMissing(5, 'd2', R3_D2); if (k) return [k]; const r = RES[5] && RES[5].steps && RES[5].steps.d2; return [r && r.code && !/dhprebn\s*=.*(\bn\s*-\s*1\b|\b31\b)/.test(r.code) ? 3 : 4]; }};

// ---------- e1 · Train with your own gradients (1:52:27) ----------
// Idea: put your gradients in a list in the same order as parameters, and step each parameter with its own gradient.
// loss.backward() is gone, and the loss goes the same way as PyTorch's, step for step.
// Quote: "I've arranged the grads to be in the same order as the parameters" (1:52:29).
// Picture: seven parameter boxes, seven gradient boxes under them in the same order; zip pairs them; each update moves
// a parameter against its gradient; then the loss per step, yours over loss.backward()'s (1:50:40: the same numbers).
// The 5 seeded steps do not fall every step (3.76, 3.57, 3.79, 3.59, 3.64): the batch is new each step.
// Moves: M16 (the loss as one red number), M36 (parameters blue, gradients red), M34 (swap two grads: predict, then see
// the shape error the Mac gives).
STEPVIS['5:e1'] = n => {
  const C_ = R3_C, E1 = R3_D.e1 || {mine: [0, 0, 0, 0, 0], pt: [0, 0, 0, 0, 0], w2: 0};
  const PN = ['C', 'W1', 'b1', 'W2', 'b2', 'bngain', 'bnbias'], SH = ['(27, 10)', '(30, 200)', '(200,)', '(200, 27)', '(27,)', '(1, 200)', '(1, 200)'];
  const P = stepPanel(['grads', 'zip', 'p.data += −lr·grad'], 'The buttons under the panel step the loop and swap two grads.', k => pl.go(k));
  P.zero = true;
  const T = R3_T(P), src = R3_map(P, ['C', 'emb', 'embcat', 'hprebn', 'hpreact', 'h', 'logits', 'loss'], 'loss');
  let sw = 0, st = 5;
  const heads = R3_heads(P, [
    [['# your backward: ', C_.D], ['dC dW1 db1 dW2 db2 dbngain dbnbias', C_.R], ['   no loss.backward()', C_.D]],
    [['grads', C_.Y], [' = [dC, dW1, db1, dW2, db2, dbngain, dbnbias]', C_.R]],
    [['for ', C_.W], ['p', C_.B], [', ', C_.W], ['grad', C_.R], [' in zip(', C_.W], ['parameters', C_.B], [', ', C_.W], ['grads', C_.R], ['):', C_.W]],
    [['p', C_.B], ['.data += ', C_.W], ['-lr', C_.Y], [' * ', C_.W], ['grad', C_.R]]]);
  const BX0 = -6.6, BW = 1.72, GAP = 0.18, bx = i => BX0 + i * (BW + GAP), PT = 2.95, GT = 1.4, BH = 0.76;
  const box = (x, top, c, name, shape, parent) => { const g = P.el('g', {}, parent); R3_rect(P, x, top, BW, BH, {fill: c, 'fill-opacity': 0.15, stroke: c, 'stroke-width': 0.025}, g); const a = T(name, x + BW / 2, top - 0.25, 26, C_.W, 'middle', g), b = T(shape, x + BW / 2, top - 0.56, 20, C_.G, 'middle', g); return {g, name: a, shape: b}; };
  const pB = PN.map((s, i) => box(bx(i), PT, C_.B, s, SH[i]));
  const pFl = PN.map((_, i) => R3_rect(P, bx(i), PT, BW, BH, {fill: C_.Y, opacity: 0}));
  // the grads have the shape of their parameters, so their row names that once, in a brace. A swapped grad shows its own shape, red.
  const gB = PN.map((s, i) => box(0, GT, C_.R, 'd' + s, SH[i]));
  const bb = SP.brace(P, bx(0), GT - BH - 0.08, bx(6) + BW, GT - BH - 0.08, 'same order, same shapes', {fs: 26, depth: 0.16, gap: 0.2});
  const zipL = PN.map(() => R3_lineEl(P, {stroke: C_.Y, 'stroke-width': 0.03}));
  const mark = PN.map((_, i) => T('', bx(i) + BW / 2 + 0.35, (PT - BH + GT) / 2, 26, C_.N, 'middle'));
  const upA = PN.map(() => P.el('path', {fill: C_.Y}));
  // the loss per step: all of it enters at beat 3
  const LX0 = -5.6, LX1 = 1.6, LY0 = -3.1, LY1 = -0.95, lo = Math.min(...E1.pt) - 0.06, hi = Math.max(...E1.pt) + 0.06;
  const lx = s => LX0 + (s - 1) / 4 * (LX1 - LX0), ly = v => LY0 + (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * (LY1 - LY0);
  const chart = P.group();
  R3_lineEl(P, {x1: LX0 - 0.3, x2: LX1 + 0.2, y1: -LY0 + 0.15, y2: -LY0 + 0.15, stroke: C_.D}, chart);
  [1, 2, 3, 4, 5].forEach(s => T(String(s), lx(s), LY0 - 0.42, 24, C_.G, 'middle', chart));
  T('step', LX1 + 0.3, LY0 - 0.42, 24, C_.G, 'start', chart);
  [lo + 0.06, hi - 0.06].forEach(v => T(v.toFixed(2), LX0 - 0.42, ly(v), 24, C_.G, 'end', chart));
  T('loss', LX0 - 0.42, LY1 + 0.28, 26, C_.R, 'end', chart);
  const ptL = P.el('polyline', {fill: 'none', stroke: C_.G, 'stroke-width': 0.025, 'stroke-dasharray': '0.1 0.07'}, chart);
  const ptD = E1.pt.map(() => P.el('circle', {r: 0.11, fill: 'none', stroke: C_.G, 'stroke-width': 0.025}, chart));
  const myL = P.el('polyline', {fill: 'none', stroke: C_.R, 'stroke-width': 0.035}, chart);
  const myD = E1.pt.map(() => P.el('circle', {r: 0.065, fill: C_.R}, chart));
  const errT = T('', 0, -1.85, 30, C_.R, 'middle');
  const side = P.group();
  const bigT = T('', 4.6, -1.3, 60, C_.R, 'middle', side);
  const bigL = T('', 4.6, -0.6, 24, C_.G, 'middle', side);
  R3_lineS(P, [['●', C_.R], [' your grads', C_.W]], 2.75, -2.1, 24, side);
  R3_lineS(P, [['○', C_.G], [' loss.backward()', C_.W]], 2.75, -2.55, 24, side);
  const w2T = T('', 2.75, -3.05, 24, C_.G, 'start', side);
  // the owner's lossi, from what the box printed: the last [..] list in the output
  const ownLoss = () => { const o = R3_out(n, 'e1'); if (!o) return null; const m = o.match(/\[[^\[\]]*\]/g); if (!m) return null; const v = m[m.length - 1].slice(1, -1).split(',').map(Number).filter(x => !isNaN(x)); return v.length ? v : null; };
  function frame(k, mv, t) {
    // the order of the grads: the swap button's, or the owner's own list from the last run
    const r = R3_run(n, 'e1'), m = r && r.code && codeOnly(plain(r.code)).match(/^[ \t]*grads\s*=\s*\[([^\]]*)\]/m);
    const mine0 = m ? m[1].split(',').map(x => R3_GR.split(',').indexOf(x.trim())) : null, ownOrder = mine0 && mine0.length === 7 && new Set(mine0).size === 7 && mine0.every(i => i >= 0) ? mine0 : null;
    const at = R3_A(k, mv, t), order = sw ? [0, 1, 2, 4, 3, 5, 6] : ownOrder || [0, 1, 2, 3, 4, 5, 6];
    R3_head(heads, k, mv, t);
    // beat 1: the grads rise under their parameters in the list's order, hold, then a ✓ per slot and the brace
    order.forEach((gi, slot) => { const e = at(1, 0, [0.1 * slot, 0.4 + 0.1 * slot]), g = gB[gi]; g.g.setAttribute('transform', 'translate(' + bx(slot) + ',' + (1 - e) * 1.2 + ')'); SP.fade(g.g, k ? e : 0.25); SP.fade(g.shape, gi === slot ? 0 : 1); g.shape.setAttribute('fill', C_.R); g.name.setAttribute('y', -(GT - (gi === slot ? 0.38 : 0.25))); });
    SP.fade(bb.g, at(1, 1)); const inOrder = order.every((gi, slot) => gi === slot); bb.words.textContent = inOrder ? 'same order, same shapes' : 'wrong order'; bb.words.setAttribute('fill', inOrder ? SP.WHITE : C_.R);
    order.forEach((gi, slot) => {
      const ok = gi === slot, e = at(2, 0, [0.1 * slot, 0.4 + 0.1 * slot]);
      R3_seg(zipL[slot], bx(slot) + BW / 2, GT, bx(slot) + BW / 2, GT + (PT - BH - GT) * e); SP.fade(zipL[slot], e > 0 ? 1 : 0); zipL[slot].setAttribute('stroke', ok ? C_.Y : C_.R);
      mark[slot].textContent = ok ? '✓' : '✗'; mark[slot].setAttribute('fill', ok ? C_.N : C_.R); SP.fade(mark[slot], at(1, 1, [0.1 * slot, 0.4 + 0.1 * slot]));
      pB[slot].shape.setAttribute('fill', ok ? C_.G : C_.R);
      // beat 3: an arrow up from each grad into its parameter, then the parameter flashes
      const e3 = ok ? at(3, 0, [0.08 * slot, 0.4 + 0.08 * slot]) : 0;
      R3_ar(upA[slot], bx(slot) + BW / 2 - 0.35, GT, bx(slot) + BW / 2 - 0.35, GT + (PT - BH - GT) * e3, 0.04); SP.fade(upA[slot], k === 3 ? 1 : 0);
      SP.fade(pFl[slot], k === 3 && ok && mv === 0 ? 0.35 * Math.sin(Math.PI * at(3, 0, [0.3 + 0.08 * slot, 0.55 + 0.08 * slot])) : 0);
    });
    // the loss: your 5 numbers over PyTorch's, one point per hold in beat 3
    const own = ownLoss(), mine = own || E1.mine, bad = sw && !own;
    const shown = k !== 3 ? 0 : Math.min(st, mv >= R3_REST ? 5 : Math.max(0, mv - 1));
    const inE = k === 3 && !bad ? at(3, 1) : 0;
    SP.fade(chart, inE); SP.fade(side, inE);
    ptL.setAttribute('points', E1.pt.slice(0, shown).map((v, i) => lx(i + 1).toFixed(3) + ',' + (-ly(v)).toFixed(3)).join(' '));
    ptD.forEach((c, i) => { c.setAttribute('cx', lx(i + 1)); c.setAttribute('cy', -ly(E1.pt[i])); SP.fade(c, i < shown ? 1 : 0); });
    const ms = bad ? 0 : Math.min(shown, mine.length);
    myL.setAttribute('points', mine.slice(0, ms).map((v, i) => lx(i + 1).toFixed(3) + ',' + (-ly(v)).toFixed(3)).join(' '));
    myD.forEach((c, i) => { c.setAttribute('cx', lx(i + 1)); c.setAttribute('cy', -ly(mine[i] === undefined ? lo : mine[i])); SP.fade(c, i < ms ? 1 : 0); c.setAttribute('fill', own && Math.abs(mine[i] - E1.pt[i]) > 1e-3 ? C_.Y : C_.R); });
    errT.textContent = k >= 1 && bad ? 'RuntimeError: shape [27] vs [200, 27]' : '';
    bigT.textContent = ms ? mine[ms - 1].toFixed(2) : '';
    bigL.textContent = ms ? 'loss, step ' + ms + (own ? ': yours' : ': reference') : '';
    const c = R3_checks(n, 'e1');
    w2T.textContent = 'W2 moved: ' + (c ? (c[1] ? '23.86, as seeded' : '≠ 23.86') : E1.w2.toFixed(2)); w2T.setAttribute('fill', c ? (c[1] ? C_.N : C_.R) : C_.G);
    R3_own(src, n, 'e1', 'loss and W2 as seeded', ['loss at step 5 ≠ 3.6363', 'W2 moved ≠ 23.86'], R3_REF + ', 5 steps');
  }
  const pl = R3_plays(P, frame, {1: [[1100, 0], [600, 1]], 2: [[1000, 0]], 3: [[1200, 0], [500, 1], [300, 2, 300], [300, 3, 300], [300, 4, 300], [300, 5, 300], [300, 6]]});
  const stepB = R3_cycle(P, ['step 1', 'step 2', 'step 3', 'step 4', 'step 5'], 4, i => {
    clearTimeout(P.timer); st = i + 1; if (P.at < 3) { if (!R3_open(P, 3)) { st = 5; stepB.to(4); frame(P.at, R3_REST, 1); return; } P.press(3); }
    frame(3, R3_REST, 1); const own = ownLoss(), v = (own || E1.mine)[i];
    P.say('step ' + (i + 1) + ': loss <em>' + (v === undefined ? '?' : v.toFixed(4)) + '</em>, loss.backward() gives <em>' + E1.pt[i].toFixed(4) + '</em>');
  });
  R3_cycle(P, ['grads in order', 'swap dW2 and db2'], 0, i => {
    sw = i; clearTimeout(P.timer); if (!P.at) { if (!R3_open(P, 1)) { sw = 0; frame(0, R3_REST, 1); return; } P.press(1); }
    frame(P.at, R3_REST, 1); P.say(i ? 'db2 (27,) goes to W2 (200, 27): <em>the shapes do not match</em>' : 'Each grad has the shape of its parameter.');
  });
  P.press(0); frame(0, R3_REST, 1);
  LIVE_UPD.push(() => { clearTimeout(P.timer); frame(P.at, R3_REST, 1); });
  return P.box;
};
const R3_E1 = [
  [/^[ \t]*grads\s*=\s*\[\s*\w/m],
  [/^[ \t]*for\s+\w+\s*,\s*\w+\s+in\s+zip\s*\(\s*(parameters\s*,\s*grads|grads\s*,\s*parameters)\s*\)/m, /^[ \t]*for\s+\w+\s*,\s*\w+\s+in\s+enumerate\s*\(\s*(parameters|grads)\s*\)/m, /^[ \t]*for\s+\w+\s+in\s+range\s*\(\s*(len\s*\(\s*(parameters|grads)\s*\)|7)\s*\)/m],
  [/^[ \t]*[\w\[\]]+(\.data)?\s*(\+=\s*-\s*\(?\s*lr\b|-=\s*\(?\s*lr\b)/m, /^[ \t]*\w+\.data\s*=\s*\w+\.data\s*-\s*lr\b/m, /\.data\s*\.\s*(add_|sub_)\s*\(/m]];
const R3_GR = 'dC,dW1,db1,dW2,db2,dbngain,dbnbias';
// checks: the loss at step 5, the W2 movement; both belong to the grads line when its order is wrong, else to the
// first missing line, else to the update
UNLOCK['5:e1'] = {beats: R3_E1,
  show: ['grads = [dC, dW1, db1, dW2, db2, dbngain, dbnbias]', 'for p, grad in zip(parameters, grads):', 'p.data += -lr * grad'],
  get checks() {
    const r = RES[5] && RES[5].steps && RES[5].steps.e1, m = r && r.code && codeOnly(plain(r.code)).match(/^[ \t]*grads\s*=\s*\[([^\]]*)\]/m);
    if (m && m[1].split(',').map(s => s.trim()).filter(Boolean).join(',') !== R3_GR) return [1, 1];
    const k = R3_firstMissing(5, 'e1', R3_E1); return k ? [k, k] : [3, 3];
  }};
