// ---------- group t1: Video 7 parts A and B (a1 to a4, b1 to b3), built 3 Nov, redone to the 3b1b spec 6 Nov ----------
// Spec: visuals/3b1b-panel-spec.md. Calls: visuals/gap/v7.md, then visuals/gap/v5-7-calls.md. No strip: this group has no pipeline map.
// A code head line at the top in mono, the picture in CMU Serif (letter tiles stay mono), at most 4 words of source at the bottom right.
// Colours: blue is a value you already have, yellow is this line's result, white and grey are plain data, red is an error, a negative
// value or the loss. The head line shows the owner's own spelling of the line once it is typed.
// A wrong typed line draws its own picture (the T1_mine tests): no sort, a decode that gives a list, a lost value at the
// cut, y = x, a table that is not 65 wide, no reshape, argmax or the first position or dim=0.
// Reference numbers: panels/v7-t1.json (PANELDATA['t1']), made with PyTorch by scratchpad redo-t1/t1_data.py under the
// torch lock, from v07.py's own given code and answers: the 65 characters of tiny Shakespeare, the cut, the seeded batch
// (torch.manual_seed(1337)), the seeded bigram table (90 levels, -3 to 3), its loss and the check's 20 sampled tokens.
// Own values: a1 and a2 run in the page (ownLocal: vocab_size and the start of chars, stoi). a3 brings back n and the
// shapes of data, train_data and val_data. The a4 to b3 boxes only define get_batch or the class, so their source shows
// the check count of the learner's run. The longer own-value text goes to the info line.
const T1_C = {B: '#58C4DD', Y: '#FFFF00', O: '#F0AC5F', R: '#FC6255', W: '#F0F0F0', G: '#BBBBBB', D: '#888888', K: '#444444'};
const T1_D = PANELDATA['t1'] || {};
const T1_TEXT = 'First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n';   // the given text of a1, a2
const T1_FIRST = [...new Set(T1_TEXT)];          // each character once, in the order it first comes
const T1_CH = T1_FIRST.slice().sort();          // sorted as Python sorts: by code point
const T1_I65 = (T1_D.itos || '').split('');     // the 65 characters of tiny Shakespeare
const T1_vis = c => c === '\n' ? '↵' : c === ' ' ? '␣' : c === undefined ? '?' : c;
const T1_q = c => "'" + (c === '\n' ? '\\n' : c) + "'";
const T1_comma = v => Number(v).toLocaleString('en-US');
const T1_T = P => (s, x, y, fs, c, a, par) => P.text(s, x, y, Math.max(fs, 19), c, SP.SERIF, a || 'start', par);
function T1_line(P, parts, x, y, fs, parent, anchor, fam) {
  const t = P.text('', x, y, Math.max(fs, 19), T1_C.W, fam || SP.SERIF, anchor || 'start', parent);
  parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; });
  return t;
}
const T1_set = (t, parts) => { t.textContent = ''; parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; }); };
const T1_rect = (P, x, top, w, h, a, parent) => P.el('rect', Object.assign({x, y: -top, width: Math.max(w, 0), height: Math.max(h, 0)}, a || {}), parent);
const T1_box = (r, x, top, w, h) => { r.setAttribute('x', x); r.setAttribute('y', -top); r.setAttribute('width', Math.max(w, 0)); r.setAttribute('height', Math.max(h, 0)); };
const T1_ln = (P, x1, y1, x2, y2, a, parent) => P.el('line', Object.assign({x1, y1: -y1, x2, y2: -y2, stroke: T1_C.D, 'stroke-width': 0.02}, a || {}), parent);
const T1_lnTo = (l, x1, y1, x2, y2) => { l.setAttribute('x1', x1); l.setAttribute('y1', -y1); l.setAttribute('x2', x2); l.setAttribute('y2', -y2); };
const T1_mv = (e, x, y) => { e.setAttribute('x', x); e.setAttribute('y', -y); };
const T1_tr = (e, x, y, s) => e.setAttribute('transform', 'translate(' + x.toFixed(3) + ' ' + (-y).toFixed(3) + ')' + (s === undefined ? '' : ' scale(' + s.toFixed(3) + ')'));
const T1_op = (e, v) => e.setAttribute('opacity', Math.max(0, Math.min(1, v)));
const T1_clamp = v => Math.max(0, Math.min(1, v));
const T1_button = (P, label, f) => { const b = el('button', null, label); b.type = 'button'; b.addEventListener('click', f); P.bar.appendChild(b); return b; };
function T1_cycle(P, labels, start, f) {
  let i = start;
  const show = () => { b.textContent = labels[i]; b.setAttribute('aria-pressed', String(i !== start)); };
  const b = T1_button(P, labels[start], () => { i = (i + 1) % labels.length; show(); f(i); });
  return {b, to: j => { i = j; show(); }, get i() { return i; }};
}
// the 3b1b method, as panels/v4-q1.js: frame(k, mv, t), a plan of moves with holds. mv = T1_REST is the end of the beat.
const T1_REST = 9, T1_A = (k, mv, t) => (b, m, w) => k > b ? 1 : k < b ? 0 : mv > m ? 1 : mv < m ? 0 : SP.part(w || [0, 1], t);
// plan: {beat: [[ms, move, hold?], ...]}. One line can unlock several beats, and the framework plays only the last: the first play starts at the first open beat not played yet.
function T1_plays(P, frame, plan, done) {
  let played = 0;
  const rest = () => { clearTimeout(P.timer); frame(P.at, T1_REST, 1); };
  const go = k => {
    if (!k) { played = 0; rest(); return; }
    let f = k;
    for (;;) { const b = P.bar.querySelector('button[data-k="' + (f - 1) + '"]'); if (f - 1 <= played || !b || b.dataset.state === 'lock') break; f--; }
    const list = [];
    for (let b = f; b <= k; b++) {
      list.push([1, () => P.press(b), 0], ...plan[b].map(([ms, m, hold]) => [ms, t => frame(b, m, t), hold]));
      if (b < k) list.push([1, () => frame(b, T1_REST, 1)]);
    }
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => { frame(k, T1_REST, 1); if (done) done(k); }]], 450);
  };
  return {rest, go};
}
// an arrow, as his: a thin line and a head of 0.17. a.set(x1, y1, x2, y2, e): e = how far it has grown from the start.
function T1_arrow(P, c, parent, w) {
  const g = P.el('g', {stroke: c, 'stroke-width': w || 0.026, fill: 'none'}, parent), l = P.el('line', {}, g), h = P.el('path', {}, g);
  return {g, set(x1, y1, x2, y2, e) {
    const q = e === undefined ? 1 : e, xe = SP.mix(x1, x2, q), ye = SP.mix(y1, y2, q), a = Math.atan2(ye - y1, xe - x1), s = Math.min(0.17, Math.hypot(xe - x1, ye - y1)), t = 0.45;
    T1_lnTo(l, x1, y1, xe, ye);
    h.setAttribute('d', 'M' + (xe - s * Math.cos(a - t)).toFixed(3) + ' ' + (-(ye - s * Math.sin(a - t))).toFixed(3) + 'L' + xe.toFixed(3) + ' ' + (-ye).toFixed(3) + 'L' + (xe - s * Math.cos(a + t)).toFixed(3) + ' ' + (-(ye - s * Math.sin(a + t))).toFixed(3));
  }, color(v) { g.setAttribute('stroke', v); }};
}
// a matrix of integers: thin brackets, plain numbers, no sign and no decimal (gpt 000895). M.put(vals, (r, c) => colour) writes it. Local x = 0 is the left bracket, y = 0 is row 0.
function T1_ints(P, nr, nc, o) {
  const M = SP.matrix(P, [...Array(nr)].map(() => ''), [...Array(nc)].map(() => ''), o);
  M.put = (vals, col) => { for (let r = 0; r < nr; r++) for (let c = 0; c < nc; c++) { const t = M.cell[r][c]; t.textContent = String((vals[r] || [])[c]); t.setAttribute('fill', col ? col(r, c) : SP.WHITE); } };
  return M;
}
// a character tile: a box with the character (mono, as his letter tiles), moved with T1_tr
function T1_tile(P, ch, w, h, fs, parent) {
  const g = P.el('g', {}, parent);
  const r = T1_rect(P, -w / 2, h / 2, w, h, {rx: 0.04, fill: '#000', stroke: T1_C.D, 'stroke-width': 0.02}, g);
  const t = P.text(T1_vis(ch), 0, 0, fs, ch === '\n' || ch === ' ' ? T1_C.D : T1_C.W, SP.MONO, 'middle', g);
  return {g, r, t};
}
const T1_lit = (tl, c, tc) => { tl.r.setAttribute('stroke', c); if (tc) tl.t.setAttribute('fill', tc); };
// the owner's code in this card's box: comments stripped, one line per statement; '' before the box exists
function T1_code(P) {
  if (!P.ta) { const c = P.box.closest('[id^="card-"]'); P.ta = c && c.querySelector('textarea.code'); }
  return P.ta ? codeOnly(typeof plain === 'function' ? plain(P.ta.value) : P.ta.value) : '';
}
const T1_mine = (P, re) => { const m = T1_code(P).split('\n').filter(l => re.test(l)); return m.length ? m[m.length - 1] : null; };   // the owner's last line that matches re
// redraw on every change of the code box, so a wrong line shows at once, before a run
function T1_watch(P, f) {
  const hook = () => { T1_code(P); if (P.ta && !P.watched) { P.watched = true; P.ta.addEventListener('code', f); f(); } };
  setTimeout(hook, 0); setTimeout(hook, 700);
}
// the head line in mono: the owner's typed line when there is one (the name before = yellow), else the reference parts.
// Up to 56 characters on one line at size 30. Longer: a comment tail goes, and it wraps at the first ( into 2 lines at size 26. A typed line is cut at 80.
function T1_head(P) {
  const a = T1_line(P, [], -6.66, 3.45, 30, null, 'start', SP.MONO), b = T1_line(P, [], -6.66, 3.14, 26, null, 'start', SP.MONO);
  return (parts, mine, op, bad) => {
    let p = parts;
    if (mine) {
      const s = mine.length > 80 ? mine.slice(0, 79) + '…' : mine, m = s.match(/^([^=]*?[^=!<>+\-*/])=(?!=)(.*)$/);
      p = m ? [[m[1], T1_C.Y], ['=' + m[2], bad ? T1_C.R : T1_C.W]] : [[s, bad ? T1_C.R : T1_C.W]];
    }
    const len = q => q.reduce((n, x) => n + x[0].length, 0);
    if (len(p) > 56 && /^\s*#/.test(p[p.length - 1][0])) p = p.slice(0, -1);
    const L = len(p);
    if (L <= 56) { T1_set(a, p); T1_set(b, []); a.setAttribute('font-size', 30 * 0.0115); T1_mv(a, -6.66, 3.45); }
    else {
      const at = p.map(x => x[0]).join('').indexOf('(') + 1 || Math.floor(L / 2), one = [], two = []; let n = 0;
      p.forEach(([s, c]) => { const q = Math.max(0, Math.min(s.length, at - n)); if (q) one.push([s.slice(0, q), c]); if (q < s.length) two.push([s.slice(q), c]); n += s.length; });
      T1_set(a, one); T1_set(b, two.map(([s, c], i) => [i ? s : '    ' + s, c])); T1_mv(a, -6.66, 3.55);
      const fs = Math.min(26, 1900 / Math.max(len(one), len(two) + 4)) * 0.0115; a.setAttribute('font-size', fs); b.setAttribute('font-size', fs);
    }
    T1_op(a, op); T1_op(b, op);
  };
}
// the learner's run of exactly this code (a Mac run, or a page run for a1 and a2), when it ran without an error
function T1_run(P, n, id, local) {
  const r = local ? LOCALCHK[n + ':' + id] : (typeof RES !== 'undefined' && RES[n] && RES[n].steps && RES[n].steps[id]);
  if (!r || r.error || !P.ta) return null;
  const cur = typeof plain === 'function' ? plain(P.ta.value) : P.ta.value;
  return r.code === cur || r.code === P.ta.value ? r : null;
}
const T1_chk = r => r && r.checks && r.checks.length ? {p: r.checks.filter(c => c[1]).length, t: r.checks.length} : null;
const T1_src = P => P.text('', 6.81, -3.66, 22, T1_C.D, SP.SERIF, 'end');
// the source on the canvas: 'reference run' or 'your run 3 of 3' (red when one fails). The longer text from the run goes to the info line.
function T1_srcSet(P, src, r, extra) {
  const c = T1_chk(r);
  src.textContent = c ? 'your run ' + c.p + ' of ' + c.t : 'reference run';
  src.setAttribute('fill', c && c.p < c.t ? T1_C.R : T1_C.D);
  const s = c && extra ? 'Your run: ' + extra + '.' : '';
  if (s !== (P.ownSaid || '')) { P.ownSaid = s; if (s) P.say(s); }
}
// the text of a beat, at its rest, in the info line: it follows an 'unlocked' message, and it keeps the hint after it
function T1_note(P, s) {
  const i = P.box.querySelector('.sp-info'), o = i.querySelector('.t1n'); if (o) o.remove();
  if (/unlocked by/.test(i.innerHTML)) { const e = el('span', 't1n'); e.innerHTML = ' ' + s; i.appendChild(e); } else P.say(s + ' ' + P.hint);
}
const T1_shape = (n, id, name) => { const x = ownName(n, id, name), m = x && String(x[1]).match(/^tensor \(([\d, ]*)\)/); return m ? +m[1].split(',')[0] : null; };
// draw a table of values as one image (a canvas), blue for positive and red for negative. A picture, so it keeps cell fills (spec section 14).
function T1_heat(P, rows, cols, val, x, top, w, h, parent) {
  const c = document.createElement('canvas'); c.width = cols; c.height = rows;
  const g = c.getContext('2d'), im = g.createImageData(cols, rows);
  for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
    const v = val(i, j), a = Math.min(1, Math.abs(v) / 2.5), o = 4 * (i * cols + j), col = v >= 0 ? [0x58, 0xc4, 0xdd] : [0xfc, 0x62, 0x55];
    im.data[o] = col[0] * a; im.data[o + 1] = col[1] * a; im.data[o + 2] = col[2] * a; im.data[o + 3] = 255;
  }
  g.putImageData(im, 0, 0);
  return P.el('image', {href: c.toDataURL(), x, y: -top, width: w, height: h, preserveAspectRatio: 'none', style: 'image-rendering:pixelated'}, parent);
}
// the bigram table of b1 to b3: row i, column j (90 levels in -3..3)
const T1_AL = (() => { let s = ''; for (let c = 35; c < 127; c++) if (c !== 92) s += String.fromCharCode(c); return s.slice(0, 90); })();
const T1_W = (i, j) => { const s = T1_D.Wq; if (!s) return 0; return T1_AL.indexOf(s[i * 65 + j]) / 89 * 6 - 3; };
const T1_ramp = (i, n) => { const a = [0x3A, 0x8E, 0xA8], b = [0xC4, 0xB6, 0x00], e = n > 1 ? i / (n - 1) : 0; return 'rgb(' + a.map((c, j) => Math.round(SP.mix(c, b[j], e))).join(',') + ')'; };   // bars: TEAL to YELLOW by row (gpt 005639)

// ---------- a1 · The vocabulary: every character in the text (0:09:29) ----------
// Idea: the model sees a stream of characters; set keeps each once, sorted fixes the order, len counts the choices.
// Quote: "the number of them is going to be our vocabulary size" (0:09:02).
// Picture: the 81 characters of the toy text as a row of 20 tiles, dots, the last tile and a brace 81 (a ghost stays, M29).
// Beat 1 drops all 81 into 30 stacks in 2 rows, in the order they first come; beat 2 sorts the 30 and numbers them 0 to 29; beat 3
// counts them under a brace. The button shows Karpathy's own list: the 65 characters of tiny Shakespeare (0:09:11), 8, dots, the last.
// Wrong lines drawn: list(set(text)) with no sort (a red "no fixed order"), vocab_size = len(text) (a red brace 81 on the text row).
STEPVIS['7:a1'] = n => {
  const C_ = T1_C, NT = T1_TEXT.length, NC = T1_CH.length, INFO = {1: '30 stacks: each character once, in the order it first comes.', 2: 'Sorted: the same order every time, 0 to 29.', 3: "Toy text: 30. Karpathy's tiny Shakespeare: 65."};
  const P = stepPanel(['set(text)', 'sorted(list(…))', 'vocab_size = len(chars)'], 'Point at a tile. The button shows tiny Shakespeare.', k => pl.go(k));
  P.zero = true;
  let big = false;
  const head = T1_head(P), T = T1_T(P), RY = 2.4, BT = 0.54, X = s => -6.2 + s * 0.585;   // slots 0 to 19, the dots at 20, the last tile at 21
  const posT = i => [X(i < 20 ? i : i === NT - 1 ? 21 : 20), RY];
  // the ghost row stays, with its brace
  const ghost = P.group();
  for (let s = 0; s < 22; s++) { if (s === 20) { SP.hdots(P, X(20), RY, null, C_.G); continue; } const ch = T1_TEXT[s === 21 ? NT - 1 : s]; T1_rect(P, X(s) - BT / 2, RY + 0.25, BT, 0.5, {rx: 0.04, fill: 'none', stroke: C_.K, 'stroke-width': 0.015}, ghost); P.text(T1_vis(ch), X(s), RY, 24, C_.D, SP.MONO, 'middle', ghost); }
  const bT = SP.brace(P, X(0) - BT / 2, RY - 0.33, X(21) + BT / 2, RY - 0.33, '81', {fs: 32, depth: 0.14, gap: 0.2});
  // the moving tiles: the ones past the row come out of the dots
  const GX = j => -6.02 + (j % 15) * 0.86, GY = j => (j < 15 ? 0.35 : -1.25), G = j => [GX(j), GY(j)], GS = 1.45;
  const seen = {}, tiles = [...T1_TEXT].map((ch, i) => { const tl = T1_tile(P, ch, BT, 0.5, 24); tl.ch = ch; tl.i = i; tl.dup = seen[ch] || 0; seen[ch] = tl.dup + 1; tl.past = i >= 20 && i !== NT - 1; tl.g.dataset.h = ch; return tl; });
  const cntT = T1_FIRST.map(() => T('', 0, 0, 22, C_.G, 'middle'));
  const idxT = T1_CH.map((_, j) => T(String(j), GX(j), GY(j) - 0.56, 24, C_.Y, 'middle'));
  const capT = T('', -6.45, 1.28, 30, C_.G), noteT = T('', -6.45, -3.05, 26, C_.R);
  const b30 = SP.brace(P, GX(0) - 0.4, -2.02, GX(14) + 0.4, -2.02, '', {fs: 36, depth: 0.16, gap: 0.2, color: C_.Y});
  // Karpathy's 65 characters shortened: 8, dots, the last
  const bigG = P.group(), BX = s => -4.6 + s * 1.02, BIG = [0, 1, 2, 3, 4, 5, 6, 7, 64];
  BIG.forEach((j, q) => { const s = j === 64 ? 9 : q, ch = T1_I65[j], tl = T1_tile(P, ch, 0.8, 0.72, 34, bigG); T1_tr(tl.g, BX(s), 0.1); T1_lit(tl, C_.Y); tl.g.dataset.h = ch; T(String(j), BX(s), -0.55, 26, C_.Y, 'middle', bigG); });
  SP.hdots(P, BX(8), 0.1, bigG);
  const b65 = SP.brace(P, BX(0) - 0.4, -0.9, BX(9) + 0.4, -0.9, '', {fs: 36, depth: 0.16, gap: 0.2, color: C_.Y, parent: bigG});
  const src = T1_src(P);
  function frame(k, mv, t) {
    const a = T1_A(k, mv, t);
    const chars = T1_mine(P, /^chars\s*=/), vs = T1_mine(P, /^vocab_size\s*=/);
    const unsorted = !!chars && !/\bsorted\s*\(/.test(chars);
    const cnt81 = !!vs && /\blen\s*\(\s*text\s*\)/.test(vs), lit = vs && vs.match(/^vocab_size\s*=\s*(\d+)\s*$/);
    const count = !vs ? NC : cnt81 ? NT : lit ? +lit[1] : NC;
    const e1 = a(1, 0), d1 = a(1, 1), e2 = k >= 2 && !unsorted ? a(2, 0) : 0, i2 = a(2, 1), e3 = a(3, 0), bigOn = big && k >= 2;
    head(k === 0 ? [['text', C_.B], ['   # 81 characters', C_.D]] : k === 1 ? [['set', C_.Y], ['(text)', C_.W], ['   # each character once', C_.D]]
      : k === 2 ? [['chars', C_.Y], [' = sorted(list(set(text)))', C_.W]] : [['vocab_size', C_.Y], [' = len(chars)', C_.W]],
      k === 1 || k === 2 ? chars : k === 3 ? vs : null, k && mv === 0 ? SP.part([0, 0.3], t) : 1, (k === 2 && unsorted) || (k === 3 && count !== NC));
    SP.fade(ghost, k >= 1 ? SP.mix(1, 0.55, e1) : 0);
    // the row of the text: tiles on top of the ghost at the start; once they leave, the ghost stays
    tiles.forEach(tl => {
      const fj = T1_FIRST.indexOf(tl.ch), sj = T1_CH.indexOf(tl.ch), p0 = posT(tl.i), p1 = SP.mixG(G(fj), G(sj), e2);
      const w = T1_clamp(e1 * 1.6 - (tl.i / NT) * 0.6), p = SP.mixG(p0, p1, w);
      T1_tr(tl.g, p[0], p[1], SP.mix(1, GS, w));
      const o = (tl.past ? T1_clamp(w * 12) : 1) * (tl.dup ? 1 - T1_clamp((w - 0.92) * 14) : 1);
      T1_op(tl.g, o); tl.g.style.display = bigOn || o <= 0 ? 'none' : '';
      const counted = k >= 3 && !tl.dup && sj < Math.round(e3 * NC) && !cnt81;
      T1_lit(tl, counted || (k === 2 && !tl.dup && e2 > 0.95) ? C_.Y : k >= 1 && !tl.dup && w > 0.99 ? (unsorted && k >= 2 ? C_.R : C_.B) : C_.D);
    });
    T1_FIRST.forEach((ch, j) => {
      const x = cntT[j], m = seen[ch], p = SP.mixG(G(j), G(T1_CH.indexOf(ch)), e2);
      x.textContent = m >= 3 ? '×' + m : ''; T1_mv(x, p[0], p[1] + 0.5);
      T1_op(x, bigOn ? 0 : k >= 1 ? d1 : 0);
    });
    idxT.forEach(x => { T1_op(x, k >= 2 && !unsorted && !big ? i2 : 0); x.setAttribute('fill', k === 2 ? C_.Y : C_.B); });
    capT.textContent = bigOn ? 'tiny Shakespeare, sorted' : k === 1 ? '30 stacks' : k >= 2 && !unsorted ? 'sorted' : '';
    T1_op(capT, k === 1 ? d1 : k >= 2 ? (bigOn ? 1 : i2) : 0); capT.setAttribute('fill', k === 2 || bigOn ? C_.G : C_.D);
    noteT.textContent = k >= 2 && unsorted && !big ? 'no fixed order: it can change from run to run' : ''; T1_op(noteT, k >= 2 ? (mv === 0 ? t : 1) : 0);
    bigG.style.display = bigOn ? '' : 'none';
    // the count: under the 30, or red on the text row when the line counts the text
    const c = k >= 3 ? Math.round(e3 * (big ? 65 : count)) : 0;
    b65.words.textContent = k >= 3 ? 'vocab_size = ' + c : '65'; SP.fade(b65.path, 1);
    const on30 = k >= 3 && !cnt81 && !big;
    SP.fade(b30.g, on30 ? 1 : 0); SP.fade(b30.path, on30 ? e3 : 0);
    b30.words.textContent = on30 ? 'vocab_size = ' + c : ''; b30.words.setAttribute('fill', count !== NC ? C_.R : C_.Y); b30.path.setAttribute('stroke', count !== NC ? C_.R : C_.Y);
    const red = k >= 3 && cnt81 && !big;
    bT.path.setAttribute('stroke', red ? C_.R : C_.W); bT.words.setAttribute('fill', red ? C_.R : C_.W);
    bT.words.textContent = red ? 'vocab_size = ' + c : '81'; SP.dim(bT.g, red ? 0 : k >= 1 ? e1 : 0, 0.55);
    const r = T1_run(P, n, 'a1', true), ov = r && ownLocal(n, 'a1', 'vocab_size'), oc = r && ownLocal(n, 'a1', 'chars');
    T1_srcSet(P, src, r, ov ? 'vocab_size ' + ov[1] + (oc ? ', chars ' + String(oc[1]).replace(/^list of \d+: /, '').slice(0, 22) : '') : '');
  }
  const PLAN = {1: [[1500, 0, 450], [500, 1]], 2: [[1100, 0, 450], [500, 1]], 3: [[1300, 0]]};
  const pl = T1_plays(P, (k, mv, t) => frame(k, mv, t), PLAN, k => T1_note(P, INFO[k]));
  T1_cycle(P, ['toy text', 'tiny Shakespeare'], 0, i => {
    big = !!i; clearTimeout(P.timer); frame(Math.max(P.at, 2), T1_REST, 1);
    P.say(big ? 'Karpathy\'s list: <em>65 characters</em>, a space first, then marks, capitals, lower case.' : 'The toy text: <em>30 characters</em>. The checks use this.');
  });
  P.svg.addEventListener('pointermove', e => { const h = e.target.closest && e.target.closest('[data-h]'); if (!h) return; const ch = h.dataset.h, inBig = h.parentNode === bigG, src2 = inBig ? T1_I65 : T1_CH; P.say(T1_q(ch) + ': chars[' + src2.indexOf(ch) + ']' + (inBig ? '' : ', ' + seen[ch] + '× in the text')); });
  T1_watch(P, () => pl.rest());
  P.press(0); frame(0, T1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['7:a1'] = {beats: [
  [/^chars\s*=.*(\bset\s*\(\s*text\s*\)|\{\s*\*\s*text\s*\})/m],
  [/^chars\s*=\s*sorted\s*\(\s*(list\s*\(\s*)?(set\s*\(\s*text\s*\)|\{\s*\*\s*text\s*\})/m],
  [/^vocab_size\s*=\s*\S/m]],
  show: ['chars = sorted(list(set(text)))', 'chars = sorted(list(set(text)))', 'vocab_size = len(chars)'], checks: [3, 2]};

// ---------- a2 · encode and decode (0:09:50) ----------
// Idea: a character is its place in the sorted list. stoi goes there, itos comes back, encode and decode do a whole string.
// Quote: "it's really just like a translation to integers and back" (0:10:20).
// Picture: the 30 characters of a1 in 2 rows. stoi grows an arrow down from each tile to its number; itos grows the arrows back up.
// encode draws an arrow from each chip of 'hear' to its column, and the number falls under the chip; the bracket [15, 13, 10, 23]
// comes last and stays. decode sends the numbers up through the table into new chips. Everything stays, dimmed (Lookup B).
// The button changes the word (Karpathy's 'hi there' at 0:10:02). Wrong lines drawn: stoi with i+1 (red numbers, one off),
// a decode with no join (a red list of characters in place of the chips).
STEPVIS['7:a2'] = n => {
  const C_ = T1_C, WORDS = ['hear', 'hi there', 'Speak.'], MAXL = 8;
  const P = stepPanel(['stoi', 'itos', 'encode', 'decode'], 'Point at the table. The button changes the word.', k => pl.go(k));
  P.zero = true;
  let wi = 0;
  const head = T1_head(P), T = T1_T(P);
  const CX = j => -6.02 + (j % 15) * 0.86, CY = j => (j < 15 ? 2.55 : 1.05), NY = j => CY(j) - 0.82, TW = 0.72, TH = 0.56;
  const cells = T1_CH.map((ch, j) => { const tl = T1_tile(P, ch, TW, TH, 30); T1_tr(tl.g, CX(j), CY(j)); tl.g.dataset.h = 'c' + j; return tl; });
  const nums = T1_CH.map((_, j) => { const t = T(String(j), CX(j), NY(j), 28, C_.B, 'middle'); t.dataset.h = 'c' + j; return t; });
  const arr = T1_CH.map(() => T1_arrow(P, C_.Y));
  const dirT = T('', -6.4, -0.32, 30, C_.G);
  // the word: chips, the number under each chip, an arrow to its column, the bracket at the right
  const WX = i => -6.1 + i * 0.68, WY = -1.05, WN = -1.62, DY = -2.75;
  const wordL = T('', -6.4, -0.52, 28, C_.G);
  const wt = [...Array(MAXL)].map(() => T1_tile(P, 'a', 0.58, 0.5, 26));
  const link = [...Array(MAXL)].map(() => T1_arrow(P, C_.Y));
  const wn = [...Array(MAXL)].map(() => T('', 0, WN, 28, C_.Y, 'middle'));
  const encT = T('', -0.35, WY - 0.28, 28, C_.Y);
  // decode: the same numbers go up through the table, and new chips come down to the last line
  const decT = T('', -6.4, DY, 30, C_.W);
  const dt = [...Array(MAXL)].map(() => T1_tile(P, 'a', 0.58, 0.5, 26));
  const dn = [...Array(MAXL)].map(() => T('', 0, 0, 28, C_.Y, 'middle'));
  const listT = T('', 0, DY, 28, C_.R), noteT = T('', -6.4, -3.4, 24, C_.R);
  const src = T1_src(P);
  function frame(k, mv, t) {
    const a = T1_A(k, mv, t), word = WORDS[wi].split(''), ids = word.map(c => T1_CH.indexOf(c)), L = word.length;
    const st = T1_mine(P, /^stoi\s*=/), dc = T1_mine(P, /^(decode\s*=|def\s+decode\b)/);
    const off = st && /\+\s*1\b/.test(st) ? 1 : 0, list = !!dc && !/\.join\s*\(/.test(dc), got = ids.map(i => i + off);
    const heads = [[['chars', C_.B], ['   # 30 characters, sorted', C_.D]], [['stoi', C_.Y], [' = {ch: i for i, ch in enumerate(chars)}', C_.W]],
      [['itos', C_.Y], [' = {i: ch for i, ch in enumerate(chars)}', C_.W]], [['encode', C_.Y], [' = lambda s: [stoi[c] for c in s]', C_.W]],
      [['decode', C_.Y], [' = lambda l: "".join([itos[i] for i in l])', C_.W]]];
    head(heads[k], [null, st, T1_mine(P, /^itos\s*=/), T1_mine(P, /^(encode\s*=|def\s+encode\b)/), dc][k], k && mv === 0 ? SP.part([0, 0.3], t) : 1, (k === 1 && off) || (k === 4 && list));
    // stoi: arrows grow down one by one, then their numbers enter. itos: the same arrows grow back up, and the tiles light.
    const e1 = a(1, 0), e2 = a(2, 0), dimT = k >= 3 ? a(3, 0, [0, 0.3]) : 0, used = new Set(ids);
    arr.forEach((ar, j) => {
      const s1 = T1_clamp(e1 * 1.5 - j / 30 * 0.5), s2 = T1_clamp(e2 * 1.5 - j / 30 * 0.5), up = k === 2, top = CY(j) - TH / 2 - 0.02, bot = NY(j) + 0.17;
      if (up) ar.set(CX(j), bot, CX(j), top, s2); else ar.set(CX(j), top, CX(j), bot, k === 1 ? s1 : 1);
      ar.color(k <= 2 ? C_.Y : C_.D); T1_op(ar.g, k === 0 ? 0 : k === 1 ? (s1 > 0 ? 1 : 0) : k === 2 ? 1 : SP.mix(1, 0.3, dimT));
    });
    nums.forEach((x, j) => {
      x.textContent = String(j + (k >= 1 ? off : 0)); x.setAttribute('fill', off ? C_.R : k === 1 ? C_.Y : C_.B);
      T1_op(x, k === 0 ? 0 : k === 1 ? T1_clamp(e1 * 1.5 - j / 30 * 0.5 - 0.6) * 2.5 : SP.mix(1, used.has(j) ? 1 : 0.45, k >= 3 ? dimT : 0));
    });
    cells.forEach((c, j) => { T1_lit(c, k === 2 && e2 > 0.5 ? C_.Y : k >= 3 && used.has(j) ? C_.B : C_.D); T1_op(c.g, SP.mix(1, used.has(j) ? 1 : 0.45, k >= 3 ? dimT : 0)); });
    dirT.textContent = k === 1 ? 'stoi: character → number' : k === 2 ? 'itos: number → character' : ''; T1_op(dirT, k === 1 ? a(1, 1) : k === 2 ? a(2, 1) : 0);
    // encode
    const e3 = a(3, 1), e3b = a(3, 2), d4 = a(4, 0), f4 = a(4, 1), g4 = a(4, 2);
    wordL.textContent = k === 0 ? 'word: ' + JSON.stringify(WORDS[wi]) : '';
    wt.forEach((tl, i) => {
      const on = i < L; tl.g.style.display = on ? '' : 'none'; if (!on) return;
      tl.t.textContent = T1_vis(word[i]); tl.t.setAttribute('fill', word[i] === ' ' ? C_.D : C_.W); T1_tr(tl.g, WX(i), WY);
      T1_lit(tl, k === 3 ? C_.Y : C_.B); T1_op(tl.g, k === 1 || k === 2 ? 0.45 : k === 4 ? SP.mix(1, 0.55, d4) : 1);
    });
    link.forEach((ar, i) => {
      if (i >= L || k < 3) { T1_op(ar.g, 0); return; }
      const j = ids[i], s = k === 3 ? T1_clamp(e3 * 1.5 - i * 0.5 / L) : 1;
      ar.set(WX(i), WY + 0.27, CX(j), NY(j) - 0.16, s); T1_op(ar.g, s > 0 ? (k === 3 ? SP.mix(1, 0.45, e3b) : 0.45) : 0);
    });
    wn.forEach((x, i) => {
      if (i >= L || k < 3) { x.textContent = ''; return; }
      const s = k === 3 ? T1_clamp(e3 * 1.5 - i * 0.5 / L - 0.5) * 2 : 1, j = ids[i], p = SP.mixG([CX(j), NY(j)], [WX(i), WN], SP.smooth(T1_clamp(s)));
      x.textContent = String(got[i]); T1_mv(x, p[0], p[1]); x.setAttribute('fill', off ? C_.R : k === 3 ? C_.Y : C_.B); T1_op(x, s > 0 ? 1 : 0);
    });
    encT.textContent = k >= 3 ? 'encode(' + JSON.stringify(WORDS[wi]) + ') = [' + got.join(', ') + ']' : ''; T1_mv(encT, WX(L) - 0.1, WY - 0.28); encT.setAttribute('fill', off ? C_.R : k === 3 ? C_.Y : C_.B);
    T1_op(encT, k === 3 ? e3b : k >= 4 ? SP.mix(1, 0.55, d4) : 0);
    // decode: the line, the numbers fly up through the table, the chips come down
    const back = got.map(i => T1_CH[i - off]);
    decT.textContent = k >= 4 ? 'decode([' + got.join(', ') + ']) =' : ''; T1_op(decT, k === 4 ? d4 : 0); decT.setAttribute('fill', C_.W);
    const dw = k >= 4 ? decT.getComputedTextLength() : 0, dx = i => -6.4 + dw + 0.5 + i * 0.68;
    dn.forEach((x, i) => {
      if (i >= L || k < 4) { x.textContent = ''; return; }
      const s = T1_clamp(f4 * 1.5 - i * 0.5 / L), j = ids[i], p = SP.mixG([WX(i), WN], [CX(j), NY(j)], SP.smooth(s));
      x.textContent = String(got[i]); T1_mv(x, p[0], p[1]); x.setAttribute('fill', C_.Y); T1_op(x, s > 0 && mv !== T1_REST && g4 < 1 ? 1 - g4 : 0);
    });
    dt.forEach((tl, i) => {
      const on = i < L && k >= 4 && !list; tl.g.style.display = on ? '' : 'none'; if (!on) return;
      const s = T1_clamp(g4 * 1.5 - i * 0.5 / L), j = ids[i], p = SP.mixG([CX(j), CY(j)], [dx(i), DY], SP.smooth(s));
      tl.t.textContent = T1_vis(word[i]); tl.t.setAttribute('fill', word[i] === ' ' ? C_.D : C_.W); T1_tr(tl.g, p[0], p[1]); T1_lit(tl, C_.Y); T1_op(tl.g, s > 0 ? 1 : 0);
    });
    listT.textContent = k >= 4 && list ? '[' + back.map(T1_q).join(', ') + ']' : ''; T1_mv(listT, -6.4 + dw + 0.2, DY); T1_op(listT, g4);
    noteT.textContent = k >= 4 && list ? 'a list of characters, not a string: join them with "".join' : k >= 3 && off ? "stoi is one off: 'hear' should be [15, 13, 10, 23]" : '';
    T1_op(noteT, k >= 3 ? 1 : 0);
    const r = T1_run(P, n, 'a2', true), os_ = r && ownLocal(n, 'a2', 'stoi');
    T1_srcSet(P, src, r, os_ ? 'stoi ' + String(os_[1]).replace(/^dict of \d+: /, '').slice(0, 26) : '');
  }
  const PLAN = {1: [[1200, 0, 300], [500, 1]], 2: [[1200, 0, 300], [500, 1]], 3: [[500, 0, 250], [1500, 1, 450], [700, 2]], 4: [[600, 0, 300], [1100, 1, 300], [1100, 2]]};
  const pl = T1_plays(P, frame, PLAN);
  T1_cycle(P, WORDS.map(w => 'word ' + JSON.stringify(w)), 0, i => { wi = i; clearTimeout(P.timer); frame(Math.max(P.at, 3), T1_REST, 1); P.say('encode(' + JSON.stringify(WORDS[i]) + ') = <em>[' + WORDS[i].split('').map(c => T1_CH.indexOf(c)).join(', ') + ']</em>' + (i ? '' : '. The checks use this word.')); });
  P.svg.addEventListener('pointermove', e => { const h = e.target.closest && e.target.closest('[data-h]'); if (!h) return; const j = +h.dataset.h.slice(1); P.say('stoi[' + T1_q(T1_CH[j]) + '] = <em>' + j + '</em>, itos[' + j + '] = ' + T1_q(T1_CH[j])); });
  T1_watch(P, () => pl.rest());
  P.press(0); frame(0, T1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['7:a2'] = {beats: [
  [/^stoi\s*=\s*(\{|dict\s*\()/m],
  [/^itos\s*=\s*(\{|dict\s*\()/m],
  [/^encode\s*=\s*lambda\b/m, /^def\s+encode\s*\(/m],
  [/^decode\s*=\s*lambda\b/m, /^def\s+decode\s*\(/m]],
  show: ['stoi = {ch: i for i, ch in enumerate(chars)}', 'itos = {i: ch for i, ch in enumerate(chars)}', 'encode = lambda s: [stoi[c] for c in s]', 'decode = lambda l: "".join([itos[i] for i in l])'],
  checks: [3, 4, 4]};

// ---------- a3 · The whole text as a tensor, split 90/10 (0:12:55) ----------
// Idea: the whole text becomes one long row of integers; the first 90% trains, the last 10% is held back.
// Quote: "we're going to withhold the last 10% at the end" (0:13:52).
// Picture: the first 16 characters of tiny Shakespeare as 8 tiles, dots, the last, and a brace; they turn into their integers (18, 47, 56, ...
// as at 0:13:10). The whole text is one bar of 1,115,394 integers under a brace; a cut falls at 90%, then a zoom opens on the 6 values around
// the cut; the left part becomes train_data (blue), the right part val_data (yellow), each under a brace. The button tries a cut at 80% or 99% (a what-if).
// Wrong lines drawn: a fraction other than 0.9 moves the cut (red); data[n + 1:] leaves a red gap of one value.
STEPVIS['7:a3'] = n => {
  const C_ = T1_C, D = T1_D, L = D.len || 1115394, I = T1_I65, HEAD = D.head || [], CUT = D.cut || [], FR = [null, 0.8, 0.99];
  const P = stepPanel(['data = torch.tensor(…)', 'n = int(0.9 * len(data))', 'train_data', 'val_data'], 'The button tries another cut.', k => pl.go(k));
  P.zero = true;
  let fi = 0;
  const head = T1_head(P), T = T1_T(P);
  const BX = -6.3, BW = 12.6, BY = 0.2, BH = 0.42, X = v => BX + BW * v / L;
  // 8 tiles, dots, the last of the first 16, with their numbers and a brace
  const TW = 0.74, SLOT = [0, 1, 2, 3, 4, 5, 6, 7, 15], TX = s => -4.6 + s * 1.02, TY = 2.0, NY = 1.42;
  const tiles = SLOT.map(i => T1_tile(P, I[HEAD[i]], TW, 0.58, 30)), tN = SLOT.map(i => T(String(HEAD[i]), 0, NY, 30, C_.Y, 'middle'));
  SLOT.forEach((i, q) => { const s = i === 15 ? 9 : q; T1_tr(tiles[q].g, TX(s), TY); T1_mv(tN[q], TX(s), NY); });
  SP.hdots(P, TX(8), TY);
  SP.brace(P, TX(9) + TW / 2, TY + 0.37, TX(0) - TW / 2, TY + 0.37, 'first 16', {fs: 28, depth: 0.14, gap: 0.2});
  // the bar and its brace
  const bar0 = T1_rect(P, BX, BY + BH / 2, BW, BH, {fill: 'none', stroke: C_.D, 'stroke-width': 0.02, 'stroke-dasharray': '0.06 0.06'});
  const trR = T1_rect(P, BX, BY + BH / 2, 0, BH, {fill: C_.Y}), vaR = T1_rect(P, BX, BY + BH / 2, 0, BH, {fill: C_.Y});
  const gap = T1_rect(P, 0, BY + BH / 2 + 0.06, 0.06, BH + 0.12, {fill: C_.R});
  const cut = T1_ln(P, 0, 0, 0, 0, {stroke: C_.Y, 'stroke-width': 0.04});
  const bB = SP.brace(P, BX + BW, BY + BH / 2 + 0.08, BX, BY + BH / 2 + 0.08, '', {fs: 28, depth: 0.14, gap: 0.18});
  const nT = T('', 0, BY + 0.62, 28, C_.Y, 'middle');
  // a brace under each part
  const SD = 0.25, UY = BY - BH / 2 - 0.1;
  const brT = P.el('path', {fill: 'none', stroke: C_.B, 'stroke-width': 0.026}), brV = P.el('path', {fill: 'none', stroke: C_.Y, 'stroke-width': 0.026});
  const curly = (x0, x1, y) => { const m = (x0 + x1) / 2, r = Math.min(0.07, (x1 - x0) / 4), s = -y; return 'M' + x0 + ' ' + s + 'q0 ' + r + ' ' + r + ' ' + r + 'H' + (m - r) + 'q' + r + ' 0 ' + r + ' ' + r + 'q0 ' + (-r) + ' ' + r + ' ' + (-r) + 'H' + (x1 - r) + 'q' + r + ' 0 ' + r + ' ' + (-r); };
  const trT = T('', 0, UY - 0.42, 28, C_.B, 'middle'), vaT = T('', BX + BW + SD, UY - 0.42, 28, C_.Y, 'end');
  // the zoom at the cut: train_data[-3:] | val_data[:3]
  const ZY = -1.95, ZW = 0.78, ZX = i => 0.4 + i * (ZW + 0.12) + (i >= 3 ? 0.4 : 0);
  const zl = [T1_ln(P, 0, 0, 0, 0, {stroke: C_.D, 'stroke-width': 0.016}), T1_ln(P, 0, 0, 0, 0, {stroke: C_.D, 'stroke-width': 0.016})];
  const zt = CUT.map(v => T1_tile(P, I[v], ZW, 0.56, 30)), zn = CUT.map(() => T('', 0, 0, 28, C_.G, 'middle'));
  const zc = T1_ln(P, 0, ZY + 0.45, 0, ZY - 0.85, {stroke: C_.Y, 'stroke-width': 0.035});
  const zx = T('', 0, ZY - 1.08, 26, C_.R, 'middle');
  const src = T1_src(P);
  function frame(k, mv, t) {
    const a = T1_A(k, mv, t);
    const nl = T1_mine(P, /^n\s*=/), vl = T1_mine(P, /^(val_data\s*=|train_data\s*,\s*val_data\s*=)/), tl_ = T1_mine(P, /^train_data\s*(=|,)/);
    // the fraction the typed n line uses: 0.9, 9 // 10, or a plain number of values
    let typed = 0.9;
    if (nl) { const m = nl.match(/(\d*\.\d+)/), m2 = nl.match(/(\d+)\s*\/\/\s*(\d+)/), m3 = nl.match(/^n\s*=\s*(\d+)\s*$/); typed = m ? +m[1] : m2 ? m2[1] / m2[2] : m3 ? m3[1] / L : 0.9; }
    const vOff = vl ? +((vl.match(/data\s*\[\s*n\s*([+-]\s*\d+)\s*:\s*\]/) || [0, '0'])[1].replace(/\s/g, '')) : 0;
    const tOff = tl_ ? +((tl_.match(/data\s*\[\s*:\s*n\s*([+-]\s*\d+)\s*\]/) || [0, '0'])[1].replace(/\s/g, '')) : 0;
    const what = FR[fi] !== null, f = what ? FR[fi] : typed, badN = !what && Math.abs(typed - 0.9) > 1e-9;
    const nv = Math.floor(f * L), cx = X(nv);
    const r = T1_run(P, n, 'a3'), on = r && ownName(n, 'a3', 'n'), own = on && /^\d+$/.test(String(on[1])) ? +on[1] : null;
    const oTr = r ? T1_shape(n, 'a3', 'train_data') : null, oVa = r ? T1_shape(n, 'a3', 'val_data') : null;
    const heads = [[['text', C_.B], ['   # tiny Shakespeare', C_.D]], [['data', C_.Y], [' = torch.tensor(encode(text), dtype=torch.long)', C_.W]],
      [['n', C_.Y], [' = int(0.9 * len(data))', C_.W], ['   # ' + nv, C_.D]], [['train_data', C_.Y], [' = data[:n]', C_.W]], [['val_data', C_.Y], [' = data[n:]', C_.W]]];
    head(heads[k], [null, T1_mine(P, /^data\s*=/), nl, tl_, vl][k], k && mv === 0 ? SP.part([0, 0.3], t) : 1, (k === 2 && badN) || (k === 3 && tOff) || (k === 4 && vOff));
    // the characters turn into integers, then the bar fills
    const e1 = a(1, 0), fill = a(1, 1), c2 = a(2, 0), zo = a(2, 1), e3 = a(3, 0), f3 = a(3, 1), e4 = a(4, 0), f4 = a(4, 1);
    tiles.forEach(tl => T1_lit(tl, k >= 1 ? C_.K : C_.B, k >= 1 ? C_.D : C_.W));
    tN.forEach((x, i) => { T1_op(x, k >= 1 ? T1_clamp(e1 * 2 - i * 0.1) : 0); x.setAttribute('fill', k === 1 ? C_.Y : C_.B); });
    const sl = k >= 3 ? SD * e3 : 0, sr = k >= 4 ? SD * e4 : 0;
    const vStart = cx + (vOff > 0 ? Math.max(0.06, BW * vOff / L) : 0);
    if (k <= 2) { T1_box(trR, BX, BY + BH / 2, BW * fill, BH); T1_box(vaR, BX, BY + BH / 2, 0, BH); }
    else { T1_box(trR, BX - sl, BY + BH / 2, cx - BX, BH); T1_box(vaR, vStart + sr, BY + BH / 2, BX + BW - vStart, BH); }
    trR.setAttribute('fill', k <= 2 ? C_.Y : C_.B); T1_op(trR, k ? 1 : 0);
    vaR.setAttribute('fill', C_.Y); T1_op(vaR, k === 3 ? 0.35 : k >= 4 ? SP.mix(0.35, 1, e4) : 0);
    T1_op(bar0, k ? 0 : 1);
    T1_op(gap, k >= 4 && vOff > 0 && !what ? 1 : 0); T1_box(gap, cx + sr * 0.5 - 0.03, BY + BH / 2 + 0.06, Math.max(0.06, vStart - cx), BH + 0.12);
    // the brace over the bar
    bB.words.textContent = k === 0 ? 'text: ' + T1_comma(L) + ' characters' : 'data: ' + T1_comma(L) + ' integers'; bB.words.setAttribute('fill', k === 1 ? C_.Y : C_.G);
    T1_op(bB.g, k === 1 ? 1 : k >= 2 ? 0.7 : 1);
    // the cut falls, and it holds; then the zoom opens
    const cyTop = SP.mix(BY + 1.3, BY + BH / 2 + 0.12, c2);
    T1_lnTo(cut, cx, cyTop, cx, BY - BH / 2 - 0.12); T1_op(cut, k >= 2 ? c2 : 0); cut.setAttribute('stroke', badN ? C_.R : C_.Y);
    nT.textContent = k >= 2 ? 'n = ' + T1_comma(own !== null && !what ? own : nv) : ''; T1_mv(nT, Math.min(cx, 5.75), BY + BH / 2 + 0.5); nT.setAttribute('fill', badN || (own !== null && own !== D.n && !what) ? C_.R : k === 2 ? C_.Y : C_.B); T1_op(nT, c2);
    // train_data and val_data: the parts slide apart, each with its brace
    const trLen = oTr !== null && !what ? oTr : nv + tOff, vaLen = oVa !== null && !what ? oVa : L - nv - vOff;
    const pc = v => Math.round(100 * v / L) + '%', trBad = trLen !== D.n && !what, vaBad = vaLen !== L - D.n && !what;
    brT.setAttribute('d', curly(BX - sl, cx - sl, UY)); brV.setAttribute('d', curly(vStart + sr, BX + BW + sr, UY));
    brT.setAttribute('stroke', trBad ? C_.R : C_.B); brV.setAttribute('stroke', vaBad ? C_.R : C_.Y);
    T1_op(brT, k >= 3 ? f3 : 0); T1_op(brV, k >= 4 ? f4 : 0);
    trT.textContent = k >= 3 ? pc(trLen) + ', train_data ' + T1_comma(trLen) : ''; T1_mv(trT, (BX - sl + cx - sl) / 2, UY - 0.42); T1_op(trT, f3); trT.setAttribute('fill', trBad ? C_.R : C_.B);
    vaT.textContent = k >= 4 ? pc(vaLen) + ', val_data ' + T1_comma(vaLen) : ''; T1_op(vaT, f4); vaT.setAttribute('fill', vaBad ? C_.R : C_.Y);
    // the zoom at the cut
    const lowY = k >= 3 ? SP.mix(BY - BH / 2 - 0.14, UY - 0.72, k === 3 ? f3 : 1) : BY - BH / 2 - 0.14;
    zl.forEach((l, j) => { T1_lnTo(l, cx, lowY, ZX(j ? 5 : 0) + (j ? ZW / 2 : -ZW / 2), ZY + 0.32); T1_op(l, k >= 2 && !what ? zo * 0.8 : 0); });
    zt.forEach((tl, i) => {
      T1_tr(tl.g, ZX(i), ZY); T1_op(tl.g, k >= 2 && !what ? zo : 0);
      const lost = k >= 4 && i >= 3 && i - 3 < vOff, extra = k >= 3 && i >= 3 && i - 3 < tOff;
      T1_lit(tl, lost || extra ? C_.R : i < 3 ? (k >= 3 ? C_.B : C_.D) : (k >= 4 ? C_.Y : C_.D));
      const z = zn[i]; z.textContent = String(CUT[i]); T1_mv(z, ZX(i), ZY - 0.58); T1_op(z, k >= 2 && !what ? zo : 0);
      z.setAttribute('fill', lost || extra ? C_.R : k >= 3 && i < 3 ? C_.B : k >= 4 ? C_.Y : C_.G);
    });
    T1_lnTo(zc, (ZX(2) + ZX(3)) / 2, ZY + 0.45, (ZX(2) + ZX(3)) / 2, ZY - 0.85); T1_op(zc, k >= 2 && !what ? zo : 0); zc.setAttribute('stroke', badN ? C_.R : C_.Y);
    zx.textContent = k >= 4 && vOff > 0 ? 'lost: in neither part' : k >= 3 && tOff > 0 ? 'in both parts' : badN && k >= 2 ? 'the check wants the cut at 90%' : '';
    T1_mv(zx, (ZX(2) + ZX(3)) / 2, ZY - 1.08); T1_op(zx, k >= 2 && !what ? 1 : 0);
    if (what) { src.textContent = 'what-if: ' + Math.round(f * 100) + '%'; src.setAttribute('fill', C_.D); }
    else T1_srcSet(P, src, r, own !== null ? 'n = ' + own : '');
  }
  const PLAN = {1: [[800, 0, 300], [1000, 1]], 2: [[900, 0, 1000], [700, 1]], 3: [[800, 0, 300], [500, 1]], 4: [[800, 0, 300], [500, 1]]};
  const pl = T1_plays(P, frame, PLAN);
  T1_cycle(P, ['cut at your n', 'what if 80%', 'what if 99%'], 0, i => {
    fi = i; clearTimeout(P.timer); frame(Math.max(P.at, 4), T1_REST, 1);
    const f = FR[i]; P.say(f === null ? 'The cut of your n line.' : f * 100 + '%: train ' + Math.floor(f * L) + ', val <em>' + (L - Math.floor(f * L)) + '</em> to check for overfitting. The checks use 90%.');
  });
  T1_watch(P, () => pl.rest());
  P.press(0); frame(0, T1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
// which step a failed a3 check belongs to, from the code of the run: a fraction that is not 0.9 is the n line
const T1_a3blame = () => {
  const r = typeof RES !== 'undefined' && RES[7] && RES[7].steps && RES[7].steps.a3, s = r && r.code ? codeOnly(plain(r.code)) : '';
  const nl = s.split('\n').find(l => /^n\s*=/.test(l)) || '', tr = s.split('\n').find(l => /^train_data\s*=/.test(l)) || '';
  if (nl && !/0?\.9\b|9\s*\/\/\s*10/.test(nl)) return 2;
  return /\[\s*:\s*n\s*[+-]/.test(tr) ? 3 : 4;
};
UNLOCK['7:a3'] = {beats: [
  [/^data\s*=\s*torch\s*\.\s*(tensor|LongTensor|as_tensor)\s*\(\s*encode\s*\(\s*text\s*\)/m],
  [/^n\s*=\s*\S/m],
  [/^train_data\s*=\s*data\s*\[/m, /^train_data\s*,\s*val_data\s*=\s*data\s*\[/m],
  [/^val_data\s*=\s*data\s*\[/m, /^train_data\s*,\s*val_data\s*=\s*data\s*\[[^\n]*\]\s*,\s*data\s*\[/m]],
  show: ['data = torch.tensor(encode(text), dtype=torch.long)', 'n = int(0.9 * len(data))', 'train_data = data[:n]', 'val_data = data[n:]'],
  get checks() { return [1, T1_a3blame(), T1_a3blame()]; }};

// ---------- a4 · get_batch: random chunks, targets shifted by one (0:19:21) ----------
// Idea: a chunk of 9 characters hides 8 examples: with context x[:t+1] the target is y[t], the next character.
// A batch stacks 4 independent chunks: 32 examples.
// Quote: "so it's offset by one and that's because y are the targets" (0:16:32).
// Picture: train_data as a thin strip under a brace, with the 4 random starts; the chunk of one row as 9 tiles; x takes tiles 0 to 7 and xb
// fills its bracket. When y comes, the strip shrinks up and dims, y slides in one place later, an arrow joins each x tile to the target under it,
// and yb fills its bracket. Click a tile: its context and its target light (M35). The button picks the row.
// Wrong lines drawn: y = x or a y with no +1 (no shift: each tile is its own target, red), torch.roll (the last
// target wraps round to x[0], red).
STEPVIS['7:a4'] = n => {
  const C_ = T1_C, D = T1_D, I = T1_I65, IX = D.ix || [0, 0, 0, 0], XB = D.xb || [], YB = D.yb || [], NT = D.ntrain || 1003854;
  const P = stepPanel(['ix = torch.randint(…)', 'x = torch.stack(…)', 'y = torch.stack(…)'], 'Click a tile of the row. The button picks the row. Reference: seed 1337, the train split, batch_size 4, block_size 8.', k => pl.go(k));
  P.zero = true;
  let row = 0, col = 7;
  const head = T1_head(P), T = T1_T(P);
  const SX = -6.3, SW = 12.6, SY0 = 1.75, X = v => SX + SW * v / NT;
  // the strip: built at SY0, the group moves up when y comes
  const stG = P.group(), bar = T1_rect(P, SX, SY0 + 0.09, SW, 0.18, {fill: '#222', stroke: C_.D, 'stroke-width': 0.015}, stG);
  const stB = SP.brace(P, SX + SW, SY0 + 0.15, SX, SY0 + 0.15, '', {depth: 0.14, parent: stG});
  const stT = T('train_data: ' + T1_comma(NT) + ' integers', 0, 0, 26, C_.G, 'middle', stG);
  const ticks = IX.map(() => T1_ln(P, 0, 0, 0, 0, {stroke: C_.Y, 'stroke-width': 0.05}, stG)), tickT = IX.map(() => T('', 0, SY0 - 0.38, 24, C_.Y, 'middle', stG));
  // the row in focus: 9 tiles, x on top, y under it
  const TW = 0.6, RX = j => -5.65 + j * 0.66, XY = 0.35, YY = -1.15;
  const lead = T1_ln(P, 0, 0, 0, 0, {stroke: C_.Y, 'stroke-width': 0.015, 'stroke-dasharray': '0.05 0.05'});
  const chunk = [...Array(9)].map(() => T1_tile(P, 'a', TW, 0.5, 26)), chN = [...Array(9)].map(() => T('', 0, 0, 24, C_.G, 'middle'));
  const ytl = [...Array(8)].map(() => T1_tile(P, 'a', TW, 0.5, 26)), yN = [...Array(8)].map(() => T('', 0, 0, 24, C_.G, 'middle'));
  const arrows = [...Array(8)].map(() => T1_arrow(P, C_.D));
  const xbr = T1_rect(P, 0, 0, 0, 0, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.035});
  const xLab = T('', -6.05, XY, 26, C_.Y, 'end'), yLab = T('', -6.05, YY, 26, C_.Y, 'end');
  const hit = [...Array(9)].map((_, j) => { const r = T1_rect(P, RX(j) - TW / 2, XY + 0.3, TW, XY - YY + 0.9, {fill: 'transparent'}); r.dataset.col = j; r.style.cursor = 'pointer'; return r; });
  // xb and yb: brackets, then numbers
  const GX = 0.85, O = {pitch: 0.36, colw: 0.62, fs: 24}, Mx = T1_ints(P, 4, 8, O), My = T1_ints(P, 4, 8, O);
  SP.to(Mx.g, GX, 0.45); SP.to(My.g, GX, -1.6);
  const bx = SP.brace(P, Mx.W, Mx.top + 0.05, 0, Mx.top + 0.05, 'xb (4, 8)', {parent: Mx.g, fs: 26, depth: 0.12, gap: 0.14}), by = SP.brace(P, My.W, My.top + 0.05, 0, My.top + 0.05, 'yb (4, 8)', {parent: My.g, fs: 26, depth: 0.12, gap: 0.14});
  const b32 = SP.brace(P, 0, My.bot - 0.06, My.W, My.bot - 0.06, '32 examples', {parent: My.g, fs: 28, depth: 0.12, gap: 0.14, color: C_.Y});
  const box = M => T1_rect(P, 0.03, 0, M.W - 0.06, M.pitch, {fill: 'none', stroke: C_.D, 'stroke-width': 0.022}, M.g), rowX = box(Mx), rowY = box(My);
  const ctxT = T1_line(P, [], -6.4, -2.4, 28, null), sumT = T('', -6.4, -3, 24, C_.R);
  const src = T1_src(P);
  function frame(k, mv, t) {
    const a = T1_A(k, mv, t), yl = T1_mine(P, /^y\s*=/), roll = !!yl && /\broll\s*\(/.test(yl), noShift = !!yl && !roll && !/\+\s*1\b|1\s*\+\s*i\b/.test(yl);
    const sh = k >= 3 && (noShift || roll) ? (roll ? 'roll' : 'none') : 'ok';
    const xr = XB[row] || [], ref = (YB[row] || []);
    const yr = sh === 'none' ? xr : sh === 'roll' ? xr.slice(1).concat(xr[0]) : ref;
    const nine = xr.concat(ref[7]);
    head([[['def get_batch(split, batch_size, block_size, device):', C_.W]], [['ix', C_.Y], [' = torch.randint(len(data) - block_size, (batch_size,))', C_.W]],
      [['x', C_.Y], [' = torch.stack([data[i:i + block_size] for i in ix])', C_.W]], [['y', C_.Y], [' = torch.stack([data[i + 1:i + block_size + 1] for i in ix])', C_.W]]][k],
      [null, T1_mine(P, /^ix\s*=/), T1_mine(P, /^x\s*=/), yl][k], k && mv === 0 ? SP.part([0, 0.3], t) : 1, k === 3 && sh !== 'ok');
    const e1 = a(1, 0), e2 = a(2, 0), f2 = a(2, 1), g2 = a(2, 2), shr = a(3, 0), e3 = a(3, 1), ar3 = a(3, 2), f3 = a(3, 3), z3 = a(3, 4);
    // the strip: up and dim when y comes
    SP.to(stG, 0, 0.65 * shr); SP.fade(stG, SP.mix(1, 0.5, shr)); SP.fade(stB.path, 1 - shr);
    bar.setAttribute('height', SP.mix(0.18, 0.08, shr)); T1_mv(stT, 0, SY0 + SP.mix(0.55, 0.3, shr));
    ticks.forEach((l, i) => { const x = X(IX[i]); T1_lnTo(l, x, SY0 + 0.2, x, SY0 - 0.2); T1_op(l, k >= 1 ? T1_clamp(e1 * 2 - i * 0.25) : 0); l.setAttribute('stroke', i === row ? C_.Y : C_.B); });
    tickT.forEach((x, i) => { x.textContent = T1_comma(IX[i]); T1_mv(x, Math.max(-5.95, Math.min(5.95, X(IX[i]))), SY0 - 0.38); T1_op(x, k >= 1 ? T1_clamp(e1 * 2 - i * 0.25) : 0); x.setAttribute('fill', i === row ? C_.Y : C_.B); });
    // the chunk of the row in focus: from the tick down to 9 tiles
    T1_lnTo(lead, X(IX[row]), SY0 - 0.55 + 0.65 * shr, RX(0), XY + 0.28); T1_op(lead, k >= 2 ? e2 * 0.7 * SP.mix(1, 0.5, shr) : 0);
    chunk.forEach((tl, j) => {
      tl.t.textContent = T1_vis(I[nine[j]]); T1_tr(tl.g, RX(j), XY); T1_op(tl.g, k >= 2 ? T1_clamp(e2 * 2 - j * 0.08) : 0);
      const inCtx = k >= 3 && j <= col, isX = j < 8;
      T1_lit(tl, inCtx && j < 8 ? C_.B : k === 2 && isX ? C_.Y : C_.D, j === 8 ? C_.D : C_.W);
      const z = chN[j]; z.textContent = String(nine[j]); T1_mv(z, RX(j), XY - 0.42); T1_op(z, k >= 2 ? e2 : 0); z.setAttribute('fill', k === 2 && isX ? C_.Y : C_.G);
    });
    T1_box(xbr, RX(0) - TW / 2 - 0.06, XY + 0.31, 7 * 0.66 + TW + 0.12, 0.92); T1_op(xbr, k === 2 ? e2 : 0);
    xLab.textContent = k >= 2 ? 'x[' + row + ']' : ''; xLab.setAttribute('fill', k === 2 ? C_.Y : C_.B); T1_op(xLab, k >= 2 ? e2 : 0);
    // y: the same chunk one place later; it slides in from one place right
    const shift = sh === 'none' ? 0 : 1;
    ytl.forEach((tl, j) => {
      const v = yr[j], wrong = sh !== 'ok' && v !== ref[j], s = T1_clamp(e3 * 1.3 - (7 - j) * 0.04);
      tl.t.textContent = T1_vis(I[v]); T1_tr(tl.g, SP.mix(RX(j + shift), RX(j), s), SP.mix(XY, YY, s)); T1_op(tl.g, k >= 3 && (mv >= 1) ? 1 : 0);
      T1_lit(tl, wrong || sh === 'none' ? C_.R : j === col ? C_.Y : C_.D, C_.W);
      const z = yN[j]; z.textContent = String(v); T1_mv(z, RX(j), YY - 0.42); T1_op(z, k >= 3 ? e3 : 0); z.setAttribute('fill', wrong || sh === 'none' ? C_.R : j === col ? C_.Y : C_.G);
      const ar = arrows[j]; ar.set(RX(j), XY - 0.6, RX(j), YY + 0.28, k >= 3 ? T1_clamp(ar3 * 1.4 - j * 0.05) : 0); T1_op(ar.g, k >= 3 && ar3 > 0 ? (j === col ? 1 : 0.35) : 0);
      ar.color(sh === 'none' ? C_.R : j === col ? C_.Y : C_.G);
    });
    yLab.textContent = k >= 3 ? 'y[' + row + ']' : ''; yLab.setAttribute('fill', sh !== 'ok' ? C_.R : C_.Y); T1_op(yLab, k >= 3 ? e3 : 0);
    hit.forEach(h => { h.style.display = k >= 3 ? '' : 'none'; });
    // xb and yb: the bracket, then the numbers row by row
    const yv = (r, c) => sh === 'none' ? (XB[r] || [])[c] : sh === 'roll' ? (c < 7 ? (XB[r] || [])[c + 1] : (XB[r] || [])[0]) : (YB[r] || [])[c];
    Mx.put(XB, (r, c) => r === row && k >= 3 && c <= col ? C_.B : k === 2 ? C_.Y : C_.W);
    My.put([0, 1, 2, 3].map(r => [0, 1, 2, 3, 4, 5, 6, 7].map(c => yv(r, c))), (r, c) => yv(r, c) !== (YB[r] || [])[c] ? C_.R : r === row && c === col ? C_.Y : k === 3 && t < 1 && mv !== T1_REST ? C_.Y : C_.W);
    SP.fade(Mx.g, k >= 2 ? f2 : 0); SP.fade(My.g, k >= 3 ? ar3 : 0);
    for (let r = 0; r < 4; r++) for (let c = 0; c < 8; c++) { T1_op(Mx.cell[r][c], T1_clamp(g2 * 1.6 - (r + c / 8) * 0.15)); T1_op(My.cell[r][c], T1_clamp(f3 * 1.6 - (r + c / 8) * 0.15)); }
    bx.words.setAttribute('fill', k === 2 ? C_.Y : C_.G); by.words.setAttribute('fill', k >= 3 ? (sh !== 'ok' ? C_.R : C_.Y) : C_.G);
    rowX.setAttribute('y', -(Mx.rowY(row) + Mx.pitch / 2)); rowY.setAttribute('y', -(My.rowY(row) + My.pitch / 2));
    T1_op(rowX, k >= 2 ? g2 : 0); T1_op(rowY, k >= 3 ? f3 : 0); SP.fade(b32.g, k >= 3 && sh === 'ok' ? z3 : 0);
    // the example in focus: context x[:col+1] gives target y[col]
    const ctx = xr.slice(0, col + 1);
    T1_set(ctxT, k >= 3 ? [['context ', C_.G], ['[' + (ctx.length > 4 ? '…, ' + ctx.slice(-3).join(', ') : ctx.join(', ')) + ']', C_.B], ['  →  target ', C_.G], [String(yr[col]), sh !== 'ok' && yr[col] !== ref[col] || sh === 'none' ? C_.R : C_.Y]] : []);
    T1_op(ctxT, z3);
    sumT.textContent = k >= 3 ? (sh === 'none' ? 'y = x: each position sees its own answer' : sh === 'roll' ? 'roll: the last target wraps round to x[0]' : '') : ''; T1_op(sumT, z3);
    T1_srcSet(P, src, T1_run(P, n, 'a4'), '');
  }
  const PLAN = {1: [[1000, 0]], 2: [[900, 0, 400], [500, 1, 250], [900, 2]], 3: [[700, 0, 300], [1000, 1, 400], [500, 2, 250], [900, 3, 300], [500, 4]]};
  const pl = T1_plays(P, frame, PLAN, k => { if (k === 3) T1_note(P, '4 rows × 8 positions = 32 examples, one per context length.'); });
  T1_cycle(P, ['row 0', 'row 1', 'row 2', 'row 3'], 0, i => { row = i; clearTimeout(P.timer); frame(Math.max(P.at, 3), T1_REST, 1); P.say('Row ' + i + ' starts at train_data[<em>' + IX[i] + '</em>].'); });
  P.svg.addEventListener('click', ev => {
    const d = ev.target.dataset || {}; if (d.col === undefined || P.at < 3) return;
    col = Math.min(7, +d.col); pl.rest();
    const xr = XB[row] || [], tg = (YB[row] || [])[col];
    P.say('when the input is <em>' + T1_q(I[xr[col]]) + '</em> after ' + col + ' more, the target is <em>' + T1_q(I[tg]) + '</em> (' + tg + ')');
  });
  T1_watch(P, () => pl.rest());
  P.press(0); frame(0, T1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
// a failed a4 check belongs to the ix line when it lacks the room for a chunk, else to x (check 2) or y (check 3)
const T1_a4blame = i => {
  const r = typeof RES !== 'undefined' && RES[7] && RES[7].steps && RES[7].steps.a4, s = r && r.code ? codeOnly(plain(r.code)) : '';
  const ix = s.split('\n').find(l => /^ix\s*=/.test(l)) || '';
  if (i === 2 && ix && !/-\s*block_size/.test(ix)) return 1;
  return i === 2 ? 2 : 3;
};
UNLOCK['7:a4'] = {beats: [
  [/^ix\s*=\s*torch\s*\.\s*randint\s*\(/m],
  [/^x\s*=\s*torch\s*\.\s*(stack|vstack)\s*\(/m],
  [/^y\s*=\s*\S/m]],
  show: ['ix = torch.randint(len(data) - block_size, (batch_size,))', 'x = torch.stack([data[i:i + block_size] for i in ix])', 'y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])'],
  get checks() { return [3, T1_a4blame(2), 3]; }};

// ---------- b1 · Bigram: each token reads its logits off a table (0:23:04) ----------
// Idea: the simplest net is a table with one row of 65 scores per token; a token plucks out its own row, and that row is
// the score for the next character. The tokens do not talk to each other yet.
// Quote: "pluck out a row of that embedding table corresponding to its index" (0:23:32).
// Picture: xb (4 x 8) in brackets on the right; the seeded 65 x 65 table whole on the left (blue positive, red negative, a picture, as W0 of 2:e3), with
// a brace for each size. Beat 2: the token xb[1, 2] (the check's token) points at its row, the row lifts out (a ghost stays, M01) and becomes a bracket
// column of signed scores with a bar each, shortened to the first rows, the top score and its neighbours, the last, and a brace 65. Click any number of xb to pluck its row.
// Wrong line drawn: an Embedding that is not 65 wide (a narrower red table: the check wants 65).
STEPVIS['7:b1'] = n => {
  const C_ = T1_C, D = T1_D, I = T1_I65, XB = D.xb || [[0]];
  const P = stepPanel(['nn.Embedding(vocab_size, vocab_size)', 'logits = table(idx)'], 'Click a number of xb. Reference: seed 1337, not trained.', k => pl.go(k));
  P.zero = true;
  let sr = 1, sc = 2, key = '', Lm = null, top = 0;
  const head = T1_head(P), T = T1_T(P);
  const TX = -5.0, TT = 2.25, TS = 3.6, cell = TS / 65;
  const outline = T1_rect(P, TX, TT, TS, TS, {fill: 'none', stroke: C_.D, 'stroke-width': 0.02, 'stroke-dasharray': '0.06 0.06'});
  const heat = T1_heat(P, 65, 65, T1_W, TX, TT, TS, TS);
  const bTop = SP.brace(P, TX + TS, TT + 0.07, TX, TT + 0.07, '', {depth: 0.13}), bLeft = SP.brace(P, TX - 0.07, TT, TX - 0.07, TT - TS, '65 tokens', {fs: 26, depth: 0.13, gap: 0.12, anchor: 'end'});
  const tabT = T('', TX + TS / 2, TT + 0.42, 26, C_.G, 'middle');
  const bBot = SP.brace(P, TX, TT - TS - 0.07, TX + TS, TT - TS - 0.07, 'logits (4, 8, 65)', {fs: 30, depth: 0.13, gap: 0.18, color: C_.Y});
  const rowL = T1_rect(P, TX, 0, TS, cell, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.03});
  const rowT = T('', 0, 0, 24, C_.Y), toRow = T1_arrow(P, C_.Y);
  // xb on the right: every number can be clicked
  const GX = 0.35, GY = 2.15, Mx = T1_ints(P, 4, 8, {pitch: 0.42, colw: 0.74, fs: 28}); SP.to(Mx.g, GX, GY);
  SP.brace(P, Mx.W, Mx.top + 0.05, 0, Mx.top + 0.05, 'xb (4, 8)', {parent: Mx.g, fs: 28, depth: 0.12, gap: 0.14});
  Mx.put(XB);
  const sel = T1_rect(P, 0, 0, 0.74, 0.42, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.035}, Mx.g);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 8; c++) { const h = T1_rect(P, Mx.colX(c) - 0.37, Mx.rowY(r) + 0.21, 0.74, 0.42, {fill: 'transparent'}, Mx.g); h.dataset.rc = r + ',' + c; h.style.cursor = 'pointer'; }
  // the plucked row: a copy lifts out; then the bracket column with its bars
  const lift = T1_rect(P, TX, 0, TS, cell, {fill: C_.Y, 'fill-opacity': 0.5});
  const lgT = T('', GX, 0.32, 30, C_.Y), listG = P.group(), LX = 1.05, LY = -0.15, BW = 1.5;
  const b65 = SP.brace(P, 5.5, -3.0, 5.5, 0.05, '65', {fs: 30, depth: 0.13, gap: 0.14, anchor: 'start'}), topT = T('top', 0, 0, 24, C_.Y, 'end');
  const src = T1_src(P);
  function list(tok, wd) {
    const k_ = tok + ':' + wd; if (k_ === key) return; key = k_;
    const vals = j => T1_W(tok, j);
    top = 0; for (let j = 1; j < wd; j++) if (vals(j) > vals(top)) top = j;
    const on = new Set([0, 1, Math.max(0, top - 1), top, Math.min(wd - 1, top + 1), wd - 1]), ids = [];
    [...on].sort((a, b) => a - b).forEach((v, j, a) => { if (j && v !== a[j - 1] + 1) ids.push(null); ids.push(v); });
    listG.textContent = '';
    const M = SP.matrix(P, ids.map(v => v === null ? null : T1_vis(I[v])), [''], {parent: listG, pitch: 0.39, colw: 1.1, fs: 28, max: 3, hit: 'L', ids});
    SP.to(M.g, LX, LY); M.set((r, c) => vals(ids[r]));
    const ax = M.W + 0.2 + BW, sc_ = BW / 3;
    M.bars = ids.map((v, r) => v === null ? null : SP.rect(P, ax, M.rowY(r) + 0.11, 0, 0.22, {fill: T1_ramp(r, ids.length)}, M.rowG[r]));
    P.el('line', {x1: ax, x2: ax, y1: M.top, y2: -M.bot, stroke: C_.D, 'stroke-width': 0.018}, M.g);
    const hr = ids.indexOf(top); M.box = SP.drawBox(P, [-0.62, M.rowY(hr) + 0.19, ax + BW + 0.72, 0.38], M.g);
    M.grow = e => ids.forEach((id, r) => { if (id === null) return; const w = Math.max(-BW, Math.min(BW, vals(id) * sc_)) * e; M.bars[r].setAttribute('x', ax + Math.min(0, w)); M.bars[r].setAttribute('width', Math.abs(w)); });
    M.topY = LY + M.rowY(hr);
    Lm = M;
  }
  function frame(k, mv, t) {
    const a = T1_A(k, mv, t), el_ = T1_mine(P, /^self\s*\.\s*token_embedding_table\s*=/);
    const m = el_ && el_.match(/Embedding\s*\(\s*(?:num_embeddings\s*=\s*)?([\w.]+)\s*,\s*(?:embedding_dim\s*=\s*)?([\w.]+)/);
    const wName = m ? m[2] : 'vocab_size', wNum = wName === 'vocab_size' || wName === '65' ? 65 : /^\d+$/.test(wName) ? +wName : null, bad = !!el_ && wNum !== 65;
    const wd = bad ? (wNum ? Math.min(65, wNum) : 32) : 65, tsw = TS * wd / 65;
    head([[['xb', C_.B], ['   # (4, 8) integers from get_batch', C_.D]], [['self.token_embedding_table', C_.Y], [' = nn.Embedding(vocab_size, vocab_size)', C_.W]],
      [['logits', C_.Y], [' = self.token_embedding_table(idx)', C_.W], ['  # (B,T,C)', C_.D]]][k], [null, el_, T1_mine(P, /^logits\s*=(?!\s*logits)/)][k], k && mv === 0 ? SP.part([0, 0.3], t) : 1, k === 1 && bad);
    const e1 = a(1, 0), f1 = a(1, 1), e2 = a(2, 0), l2 = a(2, 1), g2 = a(2, 2), z2 = a(2, 3);
    T1_op(heat, k >= 1 ? e1 : 0); heat.setAttribute('width', tsw); T1_box(outline, TX, TT, k >= 1 ? tsw : TS, TS);
    outline.setAttribute('stroke', bad && k >= 1 ? C_.R : C_.D); outline.setAttribute('stroke-dasharray', k >= 1 ? '' : '0.06 0.06');
    // the two sizes, the table's name
    const red = bad && k >= 1;
    SP.fade(bTop.g, k >= 1 ? f1 : 0); SP.fade(bLeft.g, k >= 1 ? f1 : 0); bTop.path.setAttribute('stroke', red ? C_.R : C_.W);
    tabT.textContent = k ? (red ? (wNum || wName) + ' scores: the check wants 65' : '65 scores') : 'table: not made yet'; tabT.setAttribute('fill', red ? C_.R : k === 1 ? C_.Y : C_.G); T1_op(tabT, k ? f1 : 1);
    // the token, its row, the lift
    const tok = (XB[sr] || [])[sc], ry = TT - (tok + 0.5) * cell;
    list(tok, wd);
    T1_box(rowL, TX - 0.03, ry + cell / 2 + 0.03, tsw + 0.06, cell + 0.06); T1_op(rowL, k >= 2 ? e2 : 0);
    rowT.textContent = k >= 2 ? 'row ' + tok + ' ' + T1_q(I[tok]) : ''; T1_mv(rowT, TX + tsw + 0.14, ry + (GY + Mx.rowY(sr) > ry ? -0.27 : 0.27)); T1_op(rowT, e2);
    Mx.cell.forEach((rw, r) => rw.forEach((x, c) => x.setAttribute('fill', k >= 2 && r === sr && c === sc ? C_.Y : C_.W)));
    sel.setAttribute('x', Mx.colX(sc) - 0.37); sel.setAttribute('y', -(Mx.rowY(sr) + 0.21)); T1_op(sel, k >= 2 ? e2 : 0);
    toRow.set(GX - 0.08, GY + Mx.rowY(sr), TX + tsw + 0.08, ry, k >= 2 ? e2 : 0); T1_op(toRow.g, k >= 2 ? 1 : 0);
    const lx = SP.mix(TX, LX, l2), ly = SP.mix(ry + cell / 2, LY + Lm.top, l2), lw = SP.mix(tsw, 4.5, l2), lh = SP.mix(cell, Lm.top - Lm.bot, l2);
    T1_box(lift, lx, ly, lw, lh); T1_op(lift, k === 2 && l2 > 0 && l2 < 1 ? 0.5 : 0);
    SP.fade(listG, k >= 2 ? g2 : 0); Lm.grow(k >= 2 ? g2 : 0); Lm.box.set(k >= 2 ? z2 : 0);
    lgT.textContent = k >= 2 ? 'logits[' + sr + ', ' + sc + '] = row ' + tok : ''; T1_op(lgT, k >= 2 ? l2 : 0);
    T1_op(b65.g, k >= 2 ? g2 : 0); b65.words.textContent = String(wd); T1_mv(topT, LX - 0.72, Lm.topY); T1_op(topT, k >= 2 ? z2 : 0);
    bBot.words.textContent = 'logits (4, 8, ' + wd + ')'; bBot.words.setAttribute('fill', bad ? C_.R : C_.Y); SP.fade(bBot.g, k >= 2 ? z2 : 0);
    T1_srcSet(P, src, T1_run(P, n, 'b1'), '');
  }
  const INFO = {1: 'One row of 65 scores per token.', 2: 'One row for each of the 32 tokens. Each token reads its own row: the tokens do not talk to each other yet.'};
  const PLAN = {1: [[1000, 0, 300], [500, 1]], 2: [[700, 0, 350], [900, 1, 150], [800, 2, 300], [600, 3]]};
  const pl = T1_plays(P, frame, PLAN, k => { if (!P.clicked) T1_note(P, INFO[k]); P.clicked = false; });
  P.svg.addEventListener('click', ev => {
    const d = ev.target.dataset || {}; if (!d.rc) return;
    if (P.bar.querySelector('button[data-k="2"]').dataset.state === 'lock') { P.say(P.lockMsg ? P.lockMsg(2) : ''); return; }
    [sr, sc] = d.rc.split(',').map(Number); P.press(2); P.clicked = true; pl.go(2);
    const tok = XB[sr][sc]; P.say('xb[' + sr + ', ' + sc + '] = ' + tok + ' ' + T1_q(I[tok]) + ': it plucks out <em>row ' + tok + '</em>' + (sr === 1 && sc === 2 ? '. The check reads this one.' : '.'));
  });
  T1_watch(P, () => pl.rest());
  P.press(0); frame(0, T1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['7:b1'] = {beats: [
  [/^self\s*\.\s*token_embedding_table\s*=\s*nn\s*\.\s*Embedding\s*\(/m],
  [/^logits\s*=\s*(self\s*\.\s*token_embedding_table\s*(\(|\.\s*weight\s*\[)|F\s*\.\s*embedding\s*\(\s*idx)/m]],
  show: ['self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)', 'logits = self.token_embedding_table(idx)'],
  get checks() {
    const r = typeof RES !== 'undefined' && RES[7] && RES[7].steps && RES[7].steps.b1, s = r && r.code ? codeOnly(plain(r.code)) : '';
    const l = s.split('\n').find(x => /^self\s*\.\s*token_embedding_table\s*=/.test(x)) || '';
    return [/Embedding\s*\(\s*(num_embeddings\s*=\s*)?(vocab_size|65)\s*,\s*(embedding_dim\s*=\s*)?(vocab_size|65)\s*\)/.test(l) ? 2 : 1, 2];
  }};

// ---------- b2 · The loss: reshape to (B*T, C) for cross_entropy (0:27:04) ----------
// Idea: cross_entropy wants a flat list of positions with 65 scores each, so the 4 x 8 positions stretch into 32 rows
// and the targets into 32 numbers. The loss is one number; a blind guess over 65 would give −ln(1/65) = 4.17.
// Quote: "we can actually guess at what the loss should be" (0:28:17).
// Picture: the logits block, 4 rows of 8 positions with 65 scores behind each, and targets in brackets; beat 1 names B, T, C with braces; beat 2 lays the
// 4 rows end to end into a bracket of 32 rows of 65 scores, shortened to 6 rows, dots, the last, and to 8 columns, dots, the last (the block stays as a ghost);
// beat 3 sets the targets beside the rows, each with an arrow into its column; beat 4 gives each row its −log p and the mean, beside the blind guess 4.17.
// The columns shown are the ones the shown targets need. Point at a row to read it.
// Wrong line drawn: a loss with no reshape (the block stays (4, 8, 65), red), a view that is not (B*T, C) (red tag).
STEPVIS['7:b2'] = n => {
  const C_ = T1_C, D = T1_D, I = T1_I65, XB = D.xb || [], YB = D.yb || [], NLL = D.nll || [], LOSS = D.loss || 4.8786, BLIND = Math.log(65);
  const P = stepPanel(['B, T, C = logits.shape', 'logits.view(B*T, C)', 'targets.view(B*T)', 'F.cross_entropy'], 'Point at a row. Reference: the seeded table on xb, yb.', k => pl.go(k));
  P.zero = true;
  const head = T1_head(P), T = T1_T(P);
  const flat = XB.flat(), tg = YB.flat();
  // the block: 4 rows x 8 cells, with 3 ghost cards behind for the 65 scores
  const KX = -5.85, KT = 2.0, KC = 0.36, DP = 0.12;
  const blockG = P.group();
  [3, 2, 1].forEach(q => T1_rect(P, KX + DP * q, KT + DP * q, 8 * KC, 4 * KC, {fill: '#000', stroke: C_.D, 'stroke-width': 0.015}, blockG));
  const ghosts = flat.map((_, i) => T1_rect(P, KX + (i % 8) * KC + 0.015, KT - Math.floor(i / 8) * KC - 0.015, KC - 0.03, KC - 0.03, {fill: '#111', stroke: C_.B, 'stroke-width': 0.02}, blockG));
  const cells = flat.map(() => T1_rect(P, 0, 0, KC - 0.03, KC - 0.03, {fill: '#111', stroke: C_.Y, 'stroke-width': 0.02}));
  const bB = SP.brace(P, KX - 0.08, KT, KX - 0.08, KT - 4 * KC, 'B = 4', {fs: 28, depth: 0.13, gap: 0.12, anchor: 'end', color: C_.Y});
  const bT = SP.brace(P, KX + 8 * KC, KT + 3 * DP + 0.05, KX, KT + 3 * DP + 0.05, 'T = 8', {fs: 28, depth: 0.13, gap: 0.14, color: C_.Y});
  const bC = SP.brace(P, KX + 8 * KC + 0.04, KT - 0.02, KX + 8 * KC + 3 * DP + 0.04, KT + 3 * DP - 0.02, 'C = 65', {fs: 28, depth: 0.1, gap: 0.14, anchor: 'start', color: C_.Y});
  const blkT = T('', KX, KT - 4 * KC - 0.28, 26, C_.G);
  // targets (4, 8)
  const Mt = T1_ints(P, 4, 8, {pitch: 0.34, colw: 0.4, fs: 21}); SP.to(Mt.g, KX, -0.42); Mt.put([0, 1, 2, 3].map(r => YB[r] || []));
  const tgL = T('', KX, -0.07, 26, C_.G);
  // the list: 6 rows, dots, the last; 8 columns, dots, the last
  const SHOW = [0, 1, 2, 3, 4, 5, 31], rowsI = [0, 1, 2, 3, 4, 5, null, 31], need = [...new Set(SHOW.map(i => tg[i]))], colsI = [...new Set([...need, ...[0, 1, 2, 3, 4, 5, 6, 7]])].slice(0, 8).sort((a, b) => a - b).concat([null, 64]);
  const MX = -1.55, MY = 2.0, PI = 0.42;
  const M = SP.matrix(P, rowsI.map(i => i === null ? null : T1_vis(I[flat[i]])), colsI.map(j => j === null ? null : T1_vis(I[j])), {pitch: PI, colw: 0.58, fs: 21, max: 3, head: -0.2});
  SP.to(M.g, MX, MY); M.set((r, c) => T1_W(flat[rowsI[r]], colsI[c]));
  const bR = SP.brace(P, MX - 0.42, MY + M.top, MX - 0.42, MY + M.bot, '32', {fs: 30, depth: 0.13, gap: 0.1, anchor: 'end'});
  const bK = SP.brace(P, MX + M.W, MY + M.top + 0.46, MX, MY + M.top + 0.46, '65', {fs: 30, depth: 0.13, gap: 0.14});
  const colL = T('', MX + M.W / 2, MY + M.bot - 0.32, 30, C_.Y, 'middle');
  const hits = rowsI.map((i, r) => { if (i === null) return null; const h = T1_rect(P, MX - 0.3, MY + M.rowY(r) + PI / 2, 8.4, PI, {fill: 'transparent'}); h.dataset.row = i; return h; }).filter(Boolean);
  // the targets beside the rows: a bracket, an arrow and a box per row
  const TCX = 4.33, Mc = SP.matrix(P, rowsI.map(i => i === null ? null : ''), [''], {pitch: PI, colw: 0.46, fs: 21, head: 0.23, fmt: String}); SP.to(Mc.g, TCX, MY);
  rowsI.forEach((i, r) => { if (i !== null) Mc.cell[r][0].textContent = String(tg[i]); });
  const tcL = T('targets (32,)', TCX + 0.02, MY + M.top + 0.5, 26, C_.Y, 'start');
  const colOf = i => colsI.indexOf(tg[i]);
  const links = SHOW.map(i => { const r = rowsI.indexOf(i), c = colOf(i), ar = T1_arrow(P, C_.Y, null, 0.02), y = MY + M.rowY(r); return {ar, x1: TCX - 0.02, y: y - 0.2, x2: MX + M.colX(c) + 0.24, y2: y - 0.14, box: SP.box(P, [MX + M.colX(c) - 0.26, y + 0.17, 0.52, 0.34])}; });
  const flyT = SHOW.map(i => T(String(tg[i]), 0, 0, 21, C_.Y, 'middle'));
  // per row: −log p, the mean, the blind guess
  const AX = 4.95, LS = 0.2, barsL = rowsI.map((i, r) => i === null ? null : {i, b: SP.rect(P, AX, MY + M.rowY(r) + 0.12, 0, 0.24, {fill: T1_ramp(r, rowsI.length)}), t: T(NLL[i] === undefined ? '' : NLL[i].toFixed(2), 6.85, MY + M.rowY(r), 21, C_.G, 'end')}).filter(Boolean);
  const dots2 = SP.vdots(P, AX + 0.5, MY + M.rowY(6)), logL = T('−log p', AX, MY + M.top + 0.2, 24, C_.G);
  const axL = T1_ln(P, AX, MY + M.top, AX, MY + M.bot, {stroke: C_.D, 'stroke-width': 0.018});
  const mean = T1_ln(P, AX + LOSS * LS, MY + M.top, AX + LOSS * LS, MY + M.bot, {stroke: C_.R, 'stroke-width': 0.026}), blind = T1_ln(P, AX + BLIND * LS, MY + M.top, AX + BLIND * LS, MY + M.bot, {stroke: C_.G, 'stroke-width': 0.02, 'stroke-dasharray': '0.06 0.05'});
  const blL = T('blind ' + BLIND.toFixed(2), AX + BLIND * LS, MY + M.bot - 0.3, 26, C_.G, 'middle');
  const lossT = T1_line(P, [], KX - 0.75, -2.4, 46, null), blindT = T('', KX - 0.75, -3.05, 26, C_.G);
  const src = T1_src(P);
  function frame(k, mv, t) {
    const a = T1_A(k, mv, t);
    const vl = T1_mine(P, /^logits\s*=\s*logits\s*\.\s*(view|reshape)/), tl = T1_mine(P, /^targets\s*=/), ll = T1_mine(P, /^loss\s*=(?!\s*None\b)/);
    const va = vl && vl.match(/\.\s*(?:view|reshape)\s*\(\s*([^,()]+)/), okV = !vl || (va && /^\s*(B\s*\*\s*T|T\s*\*\s*B|-1|32)\s*$/.test(va[1]));
    const noView = !!ll && !vl, badV = !!vl && !okV, noT = !!ll && !tl;
    head([[['logits', C_.B], [', ', C_.W], ['targets', C_.B], ['   # (4, 8, 65) and (4, 8)', C_.D]], [['B, T, C', C_.Y], [' = logits.shape', C_.W]],
      [['logits', C_.Y], [' = logits.view(B * T, C)', C_.W]], [['targets', C_.Y], [' = targets.view(B * T)', C_.W]], [['loss', C_.Y], [' = F.cross_entropy(logits, targets)', C_.W]]][k],
      [null, T1_mine(P, /^B\s*,\s*T\s*,\s*C\s*=/), vl, tl, ll][k], k && mv === 0 ? SP.part([0, 0.3], t) : 1, (k === 2 && badV) || (k === 4 && (noView || noT)));
    const stay = noView && k >= 2, e1 = a(1, 0), e2 = stay ? 0 : a(2, 0), f2 = stay ? 0 : a(2, 1), g2 = stay ? 0 : a(2, 2), e3 = a(3, 0), f3 = a(3, 1), e4 = a(4, 0), f4 = a(4, 1), g4 = a(4, 2);
    const gone = k >= 2 && !stay ? e2 : 0, showOn = !stay && !noT;
    // the block stays as a ghost. A copy of each cell flies to its row.
    SP.fade(blockG, SP.mix(1, 0.4, gone));
    ghosts.forEach(c => c.setAttribute('stroke', stay && k >= 4 ? C_.R : C_.B));
    cells.forEach((c, i) => {
      const r = Math.floor(i / 8), sr = SHOW.indexOf(i), rr = sr >= 0 ? rowsI.indexOf(i) : 6, s = k === 2 && !stay && mv <= 0 ? T1_clamp(e2 * 1.5 - r * 0.15) : 0;
      const p = SP.mixG([KX + (i % 8) * KC, KT - r * KC], [MX + 0.04, MY + M.rowY(rr) + 0.1], SP.smooth(s));
      T1_box(c, p[0] + 0.015, p[1] - 0.015, SP.mix(KC - 0.03, M.W - 0.08, s), SP.mix(KC - 0.03, 0.2, s)); T1_op(c, k === 2 && mv === 0 && s > 0 ? 0.6 : 0);
    });
    const brO = k === 1 ? 1 : k >= 2 && !stay ? 1 - e2 : k >= 2 ? 1 : 0;
    [[bB, 0], [bT, 1], [bC, 2]].forEach(([b, i]) => SP.fade(b.g, k === 1 ? T1_clamp(e1 * 1.8 - i * 0.4) : brO));
    blkT.textContent = stay && k >= 4 ? 'logits (4, 8, 65): cross_entropy wants (N, 65)' : 'logits (4, 8, 65)'; blkT.setAttribute('fill', stay && k >= 4 ? C_.R : C_.G);
    // the list: an empty bracket, the braces, then the numbers
    SP.fade(M.g, k >= 2 && !stay ? f2 : 0); SP.fade(bR.g, k >= 2 && !stay ? f2 : 0); SP.fade(bK.g, k >= 2 && !stay ? f2 : 0);
    M.rowG.forEach((G, r) => { if (rowsI[r] === null) { SP.fade(G, g2); return; } M.cell[r].forEach(x => { if (x) T1_op(x, g2); }); G.querySelector('text') && T1_op(G.querySelector('text'), g2); });
    colL.textContent = k >= 2 && !stay ? 'logits ' + (badV ? '(' + va[1].trim() + ', …)' : '(32, 65)') : ''; colL.setAttribute('fill', badV ? C_.R : k === 2 ? C_.Y : C_.B); T1_op(colL, g2);
    hits.forEach(h => { h.style.display = k >= 2 && !stay ? '' : 'none'; });
    // the targets: the ghost stays. A copy flies to the column beside the rows, then an arrow goes into each row's column.
    const tgOn = k >= 3 && !stay;
    SP.fade(Mt.g, tgOn ? SP.mix(1, 0.4, e3) : 1);
    Mt.cell.forEach(rw => rw.forEach(x => x.setAttribute('fill', noT && k >= 4 ? C_.R : SP.WHITE)));
    tgL.textContent = noT && k >= 4 ? 'targets (4, 8): not stretched' : 'targets (4, 8)'; tgL.setAttribute('fill', noT && k >= 4 ? C_.R : C_.G);
    SP.fade(Mc.g, tgOn ? e3 : 0); T1_op(tcL, tgOn ? f3 : 0); tcL.setAttribute('fill', k === 3 ? C_.Y : C_.B);
    rowsI.forEach((i, r) => { if (i !== null) { const x = Mc.cell[r][0]; x.setAttribute('fill', k === 3 ? C_.Y : C_.B); T1_op(x, k === 3 && mv === 0 ? 0 : 1); } });
    flyT.forEach((x, q) => {
      const i = SHOW[q], s = k === 3 && mv === 0 ? T1_clamp(e3 * 1.4 - q * 0.05) : 0, rr = Math.floor(i / 8), cc = i % 8;
      const p = SP.mixG([KX + Mt.colX(cc), -0.42 + Mt.rowY(rr)], [TCX + 0.23, MY + M.rowY(rowsI.indexOf(i))], SP.smooth(s)); T1_mv(x, p[0], p[1]); T1_op(x, k === 3 && mv === 0 ? 1 : 0);
    });
    const dimL = k >= 4 ? e4 : 0;
    links.forEach(L => { L.ar.set(L.x1, L.y, L.x2, L.y2, tgOn ? f3 : 0); T1_op(L.ar.g, tgOn && f3 > 0 ? SP.mix(1, 0.45, dimL) : 0); T1_op(L.box, tgOn ? f3 * SP.mix(1, 0.6, dimL) : 0); });
    // −log p per row, the mean, the blind guess
    barsL.forEach(B => { B.b.setAttribute('width', Math.max(0, NLL[B.i] * LS * (showOn && k >= 4 ? e4 : 0))); T1_op(B.t, showOn && k >= 4 ? f4 : 0); T1_op(B.b, showOn && k >= 4 ? 1 : 0); });
    const on4 = showOn && k >= 4;
    T1_op(dots2, on4 ? e4 : 0); T1_op(logL, on4 ? e4 : 0); T1_op(axL, on4 ? e4 : 0); T1_op(mean, on4 ? g4 : 0); T1_op(blind, on4 ? g4 : 0); T1_op(blL, on4 ? g4 : 0);
    T1_set(lossT, k >= 4 ? (stay || noT ? [['loss: error', C_.R]] : [['loss = ', C_.W], [LOSS.toFixed(2), C_.R]]) : []);
    T1_op(lossT, stay || noT ? 1 : g4);
    blindT.textContent = on4 ? 'a blind guess over 65: −ln(1/65) = ' + BLIND.toFixed(2) : stay && k >= 4 ? 'reshape logits first: (B*T, C)' : noT && k >= 4 ? 'reshape targets too: (B*T,)' : '';
    blindT.setAttribute('fill', stay || noT ? C_.R : C_.G); T1_op(blindT, stay || noT ? 1 : g4);
    T1_srcSet(P, src, T1_run(P, n, 'b2'), '');
  }
  const PLAN = {1: [[1100, 0]], 2: [[1100, 0, 200], [400, 1, 250], [800, 2]], 3: [[1000, 0, 350], [900, 1]], 4: [[900, 0, 200], [400, 1, 350], [600, 2]]};
  const INFO = {2: 'All 32 positions in one list, keeping the 65 scores. The columns shown are the ones the shown targets need.', 4: 'The loss on the reference table is 4.8786.'};
  const pl = T1_plays(P, frame, PLAN, k => { if (INFO[k]) T1_note(P, INFO[k]); });
  P.svg.addEventListener('pointermove', ev => {
    const d = ev.target.dataset || {}; if (d.row === undefined || P.at < 2) return;
    const i = +d.row; P.say('row ' + i + ' = position (' + Math.floor(i / 8) + ', ' + i % 8 + '), token ' + T1_q(I[flat[i]]) + (P.at >= 3 ? ', target ' + T1_q(I[tg[i]]) : '') + (P.at >= 4 ? ': −log p = <em>' + NLL[i].toFixed(2) + '</em>' : ''));
  });
  T1_watch(P, () => pl.rest());
  P.press(0); frame(0, T1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['7:b2'] = {beats: [
  [/^B\s*,\s*T\s*,\s*C\s*=\s*logits\s*\.\s*shape/m],
  [/^logits\s*=\s*logits\s*\.\s*(view|reshape)\s*\(/m],
  [/^targets\s*=\s*targets\s*\.\s*(view|reshape|flatten)\s*\(/m],
  [/^loss\s*=\s*F\s*\.\s*(cross_entropy|nll_loss)\s*\(/m]],
  show: ['B, T, C = logits.shape', 'logits = logits.view(B * T, C)', 'targets = targets.view(B * T)', 'loss = F.cross_entropy(logits, targets)'],
  get checks() {
    const r = typeof RES !== 'undefined' && RES[7] && RES[7].steps && RES[7].steps.b2, s = r && r.code ? codeOnly(plain(r.code)) : '';
    return [/^logits\s*=\s*logits\s*\.\s*(view|reshape)/m.test(s) ? 2 : 4, 4];
  }};

// ---------- b3 · generate: add one sampled token at a time (0:28:57) ----------
// Idea: to write, predict from everything so far, keep only the last step, turn its scores into probabilities, take one
// random pick by weight, add it to the end, repeat.
// Quote: "we are only focusing on the last step" (0:30:28).
// Picture: the text idx as tiles, from the single 0 ('\n'); the logits as one small bracket per position (3 numbers, dots, a brace 65), the last one boxed;
// the top 8 probabilities of that row as horizontal bars, then the other 57; a box hops and lands on the pick (M09); the pick joins the end.
// The numbers are the check's own run: the seeded table, 20 sampled tokens. "Sample next" adds the next one (the first press reaches 4 tiles).
// Wrong lines drawn: logits[:, 0, :] (the first position, red), argmax (always the tallest bar, red), cat on dim=0 (the
// new token goes under the row, red).
STEPVIS['7:b3'] = n => {
  const C_ = T1_C, D = T1_D, I = T1_I65, GEN = D.gen || [0], AM = D.argmax || [0], ST = D.steps || [];
  const P = stepPanel(['self(idx)', 'logits[:, -1, :]', 'softmax', 'multinomial', 'torch.cat'], 'Sample next adds a token. Reference: the check\'s run, seed 1337: ' + esc(JSON.stringify(GEN.slice(1).map(i => I[i]).join(''))) + '.', k => { if (!k) s = 0; pl.go(k); });
  P.zero = true;
  let s = 0;   // tokens so far: idx has s + 1 tiles before this pick
  const head = T1_head(P), T = T1_T(P);
  const TW = 0.5, TXp = j => -6.2 + j * 0.58, TY = 2.45, LY = 1.75;
  const tiles = [...Array(22)].map(() => T1_tile(P, 'a', TW, 0.48, 24));
  const lcol = [...Array(22)].map((_, j) => { const M = SP.matrix(P, ['', '', '', null], [''], {pitch: 0.29, colw: 0.54, fs: 19, max: 3, head: 0.27}); SP.to(M.g, TXp(j) - 0.27, LY); M.tok = -1; return M; });
  const lastB = SP.box(P, [0, 0, 0.62, 1.32]), bk = SP.brace(P, 0, LY - 1.0, 0, LY + 0.16, '65', {fs: 26, depth: 0.1, gap: 0.08, anchor: 'start'});
  const idxT = T('', 6.81, 2.95, 26, C_.B, 'end'), lgT = P.text('', -6.6, 0.0, 24, C_.Y, SP.MONO, 'start');
  const drop = T1_arrow(P, C_.Y);
  // the bars: the top 8 of the row, then the other 57
  const LX = -1.2, BX0 = -0.95, BWd = 5, RY = i => 0.1 - i * 0.37;
  const barsG = P.group(), cap = T('probs: the top 8 of 65', LX, 0.48, 24, C_.G, 'start', barsG);
  const bars = [...Array(8)].map((_, i) => SP.rect(P, BX0, RY(i) + 0.13, 0, 0.26, {fill: C_.Y}, barsG));
  const bl = bars.map((_, i) => P.text('', LX, RY(i), 24, C_.W, SP.MONO, 'middle', barsG)), bp = bars.map((_, i) => T('', 0, RY(i), 24, C_.G, 'start', barsG));
  SP.vdots(P, LX, RY(8), barsG, C_.G);
  const restT = T('', BX0, RY(8), 24, C_.G, 'start', barsG);
  const hop = SP.rect(P, LX - 0.27, 0, 6.9, 0.36, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.037});
  const fly = T1_tile(P, 'a', TW, 0.48, 24);
  const pickT = T('', -6.6, -0.62, 28, C_.Y), noteA = T('', -6.6, -1.3, 24, C_.R), noteB = T('', -6.6, -1.68, 24, C_.R);
  const src = T1_src(P);
  function frame(k, mv, t) {
    const a = T1_A(k, mv, t);
    const ll = T1_mine(P, /^logits\s*=\s*logits\s*\[/), nl = T1_mine(P, /^idx_next\s*=/), cl = T1_mine(P, /^idx\s*=/);
    const pos = ll ? ((ll.match(/\[\s*:\s*,\s*(-?\d+)/) || [0, '-1'])[1]) : '-1', first = pos !== '-1';
    const amax = !!nl && /argmax|\.max\s*\(|topk/.test(nl), d0 = !!cl && /dim\s*=\s*0\b|,\s*0\s*\)\s*$/.test(cl);
    const seq = amax ? AM : GEN, prev = seq.slice(0, s + 1);
    // the row the bars show: the last token's (or the first token's, when the line reads position 0)
    // the check's own top 8 and pick for the reference row; argmax rows come from the table (90 levels)
    const qtop = tok => { const v = [...Array(65)].map((_, j) => Math.exp(T1_W(tok, j))), z = v.reduce((x, y) => x + y, 0); return v.map((x, j) => [j, x / z]).sort((x, y) => y[1] - x[1]).slice(0, 8); };
    const St = first ? ST[0] : ST[s], top = amax ? qtop(prev[s]) : St ? St.top : qtop(prev[s]);
    const pick = amax ? top[0][0] : St ? St.pick[0] : seq[s + 1], pi = top.findIndex(x => x[0] === pick);
    head([[['idx', C_.B], [' = torch.zeros((1, 1), dtype=torch.long)', C_.W]], [['logits, loss', C_.Y], [' = self(idx)', C_.W]],
      [['logits', C_.Y], [' = logits[:, -1, :]', C_.W], ['   # the last step', C_.D]], [['probs', C_.Y], [' = F.softmax(logits, dim=-1)', C_.W]],
      [['idx_next', C_.Y], [' = torch.multinomial(probs, num_samples=1)', C_.W]], [['idx', C_.Y], [' = torch.cat((idx, idx_next), dim=1)', C_.W]]][k],
      [null, T1_mine(P, /^logits\s*,/), ll, T1_mine(P, /^probs\s*=/), nl, cl][k], k && mv === 0 ? SP.part([0, 0.3], t) : 1, (k === 2 && first) || (k === 4 && amax) || (k === 5 && d0));
    const Tn = s + 1, e1 = a(1, 0), e2 = a(2, 0), e3 = a(3, 0), f3 = a(3, 1), e4 = a(4, 0), f4 = a(4, 1), e5 = a(5, 0), f5 = a(5, 1), landed = k >= 5 && !d0;
    tiles.forEach((tl, j) => {
      const on = j < Tn; tl.g.style.display = on ? '' : 'none'; if (!on) return;
      tl.t.textContent = T1_vis(I[prev[j]]); T1_tr(tl.g, TXp(j), TY); T1_lit(tl, C_.B, prev[j] === 0 || prev[j] === 1 ? C_.D : C_.W);
    });
    const lastC = first ? 0 : Tn - 1, seqN = prev.concat(pick), nCols = landed ? Tn + 1 : Tn;
    lcol.forEach((M, j) => {
      const on = j < nCols && k >= 1; M.g.style.display = on ? '' : 'none'; if (!on) return;
      const tok = seqN[j]; if (M.tok !== tok) { M.tok = tok; M.set(r => T1_W(tok, r)); }
      T1_op(M.g, j === Tn ? 0.3 * f5 : k === 1 ? T1_clamp(e1 * 2 - j * 0.05) : j !== lastC ? SP.mix(1, 0.3, e2) : 1);
    });
    const colX = TXp(lastC) - 0.31;
    lastB.setAttribute('x', colX); lastB.setAttribute('y', -(LY + 0.2)); lastB.setAttribute('stroke', first ? C_.R : C_.Y); T1_op(lastB, k >= 2 ? e2 : 0);
    const rgt = TXp(nCols - 1) + 0.34; SP.to(bk.g, rgt, 0); SP.fade(bk.g, k >= 1 ? e1 : 0);
    idxT.textContent = k >= 5 ? (d0 ? 'idx (2, 1)' : 'idx (1, ' + (Tn + 1) + ')') : 'idx (1, ' + Tn + ')'; idxT.setAttribute('fill', k >= 5 && d0 ? C_.R : k >= 5 ? C_.Y : C_.B);
    lgT.textContent = k === 1 ? 'logits (1, ' + Tn + ', 65)' : k >= 2 ? 'logits[:, ' + pos + ', :]  (1, 65)' : ''; lgT.setAttribute('fill', k >= 2 && first ? C_.R : k <= 2 ? C_.Y : C_.B);
    T1_op(lgT, k === 1 ? e1 : k === 2 ? e2 : 1);
    drop.set(TXp(lastC) + 0.1, LY - 1.08, LX - 0.25, 0.46, k >= 3 ? e3 : 0); T1_op(drop.g, k >= 3 && e3 > 0 ? SP.mix(1, 0.45, k >= 4 ? 1 : 0) : 0); drop.color(first ? C_.R : C_.Y);
    // the bars: letter, bar, percent. The other 57 in one line.
    const mx = top[0][1];
    SP.fade(barsG, k >= 3 ? 1 : 0); T1_op(cap, f3);
    bars.forEach((b, i) => {
      const p = top[i][1], w = p / mx * BWd * e3;
      b.setAttribute('width', Math.max(0, w)); b.setAttribute('fill', C_.Y);
      const L = bl[i]; L.textContent = T1_vis(I[top[i][0]]); L.setAttribute('fill', k >= 4 && i === pi && e4 >= 1 ? C_.Y : C_.W);
      const Q = bp[i]; Q.textContent = Math.round(p * 100) + '%'; T1_mv(Q, BX0 + p / mx * BWd + 0.1, RY(i)); T1_op(Q, f3);
    });
    const rest = 1 - top.reduce((x, y) => x + y[1], 0);
    restT.textContent = 'other 57: ' + Math.round(rest * 100) + '%'; T1_op(restT, f3);
    // the hop: the box visits rows, then lands on the pick (or on the tallest bar for argmax). A pick outside the top 8 lands on the other 57.
    const land = pi >= 0 ? pi : 8, path = [0, 3, 1, 6, 2, land], hp = Math.min(path.length - 1, Math.floor(e4 * path.length)), hi = k === 4 ? path[hp] : land;
    hop.setAttribute('y', -(RY(hi) + 0.18)); T1_op(hop, k >= 4 ? 1 : 0); hop.setAttribute('stroke', amax ? C_.R : C_.Y);
    // the pick joins the end of idx (or goes under it for dim=0)
    fly.t.textContent = T1_vis(I[pick]); const fs = SP.mixG([LX, RY(land)], d0 ? [TXp(0), TY - 0.62] : [TXp(Tn), TY], e5);
    T1_tr(fly.g, fs[0], fs[1]); T1_op(fly.g, k >= 5 ? 1 : 0); T1_lit(fly, d0 ? C_.R : C_.Y);
    pickT.textContent = k >= 4 ? 'idx_next = ' + pick + ' ' + T1_q(I[pick]) + (pi >= 0 ? ', p = ' + top[pi][1].toFixed(2) : '') : '';
    pickT.setAttribute('fill', k >= 4 && amax ? C_.R : k === 4 ? C_.Y : C_.B); T1_op(pickT, k === 4 ? f4 : k > 4 ? 1 : 0);
    const nt = k >= 2 && first ? ['position 0:', 'what follows the first token'] : k >= 4 && amax ? ['argmax: always the tallest bar,', 'so no sampling'] : k >= 5 && d0 ? ['dim=0 stacks a new row under idx', ''] : ['', ''];
    noteA.textContent = nt[0]; noteB.textContent = nt[1];
    T1_srcSet(P, src, T1_run(P, n, 'b3'), '');
  }
  const PLAN = {1: [[900, 0]], 2: [[800, 0]], 3: [[1000, 0, 300], [400, 1]], 4: [[1700, 0, 300], [400, 1]], 5: [[900, 0, 200], [400, 1]]};
  const pl = T1_plays(P, frame, PLAN);
  T1_button(P, 'Sample next', () => {
    if (P.bar.querySelector('button[data-k="5"]').dataset.state === 'lock') { P.say(P.lockMsg ? P.lockMsg(5) : ''); return; }
    s = (s + 1) % 20;
    const seg = b => PLAN[b].map(([ms, m, h]) => [ms, t => frame(b, m, t), h]);
    SP.moves(P, [[1, () => { P.press(4); frame(4, -1, 0); }, 0], ...seg(4), [1, () => { frame(4, T1_REST, 1); P.press(5); }], ...seg(5), [1, () => frame(5, T1_REST, 1)]], 450);
    P.say('Pick ' + (s + 1) + ' of the check\'s 20.');
  });
  T1_watch(P, () => pl.rest());
  P.press(0); frame(0, T1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['7:b3'] = {beats: [
  [/^logits\s*,\s*(loss|_)\s*=\s*self\s*(\.\s*forward\s*)?\(\s*idx/m],
  [/^logits\s*=\s*logits\s*\[\s*:\s*,\s*-?\d+/m],
  [/^probs\s*=\s*(F\s*\.\s*softmax|torch\s*\.\s*softmax|logits\s*\.\s*softmax)\s*\(/m],
  [/^idx_next\s*=\s*\S/m],
  [/^idx\s*=\s*torch\s*\.\s*(cat|concat|concatenate)\s*\(/m]],
  show: ['logits, loss = self(idx)', 'logits = logits[:, -1, :]', 'probs = F.softmax(logits, dim=-1)', 'idx_next = torch.multinomial(probs, num_samples=1)', 'idx = torch.cat((idx, idx_next), dim=1)'],
  get checks() {
    const r = typeof RES !== 'undefined' && RES[7] && RES[7].steps && RES[7].steps.b3, s = r && r.code ? codeOnly(plain(r.code)) : '';
    const l = s.split('\n'), nl = l.find(x => /^idx_next\s*=/.test(x)) || '', ll = l.find(x => /^logits\s*=\s*logits\s*\[/.test(x)) || '';
    const two = /argmax|\.max\s*\(|topk/.test(nl) ? 4 : ll && !/\[\s*:\s*,\s*-1\b/.test(ll) ? 2 : 4;
    return [5, 5, two];
  }};

