// ---------- group ab: Video 2 parts A and B (a1 to b3), built 2 Nov after the 3b1b harvest ----------
// One series with part C: the same header line, chips, source line and colours as C1 and C4.
// Blue is data, yellow is the token or the part in focus, red is wrong, greys are context.
const AB_C = {B: '#58C4DD', Y: '#FFFF00', R: '#FC6255', G: '#BBBBBB', D: '#888888', W: '#FFFFFF'};
const AB_WORDS = ['emma', 'olivia', 'ava', 'isabella', 'sophia', 'charlotte', 'mia', 'amelia', 'harper', 'evelyn'];   // the given words of a1 to a3
const AB_TOK = s => s === '<S>' || s === '<E>' || s === '.';
const AB_q = s => "'" + s + "'";
// a code line in colours: segs = [[text, colour], ...]
function AB_line(P, segs, x, y, fs, parent, anchor) {
  const t = P.text('', x, y, fs, AB_C.B, SP.MONO, anchor || 'start', parent);
  segs.forEach(([s, c]) => { P.el('tspan', {fill: c}, t).textContent = s; });
  return t;
}
const AB_head = (P, segs) => { const g = P.group(); AB_line(P, segs, -6.66, 3.45, 34, g); return g; };
const AB_tup = (a, b) => [['(', AB_C.G], [AB_q(a), AB_TOK(a) ? AB_C.Y : AB_C.W], [', ', AB_C.G], [AB_q(b), AB_TOK(b) ? AB_C.Y : AB_C.W], [')', AB_C.G]];
// a token chip as in E1: a grey box with the character; moved with AB_at
function AB_chip(P, s, parent, stroke, z) {
  const g = P.el('g', {}, parent), q = z || 1;
  P.el('rect', {x: -0.47 * q, y: -0.4 * q, width: 0.94 * q, height: 0.8 * q, rx: 0.06, fill: '#000', stroke: stroke || AB_C.D, 'stroke-width': 0.035}, g);
  P.text(s, 0, 0, (s.length > 1 ? 30 : 40) * Math.max(q, 0.8), AB_TOK(s) ? AB_C.Y : AB_C.W, SP.MONO, 'middle', g);
  return g;
}
const AB_at = (g, x, y, o) => { g.setAttribute('transform', 'translate(' + x + ' ' + (-y) + ')'); if (o !== undefined) g.setAttribute('opacity', o); };
const AB_hit = e => (e.target.closest && e.target.closest('[data-h]')) || null;   // the readable piece under the pointer

// ---------- redo to the 3b1b spec (5 Nov): serif on the canvas, frame(k, mv, t), PLAN, SP.moves ----------
const AB_ser = (P, segs, x, y, fs, parent, anchor) => { const t = P.text('', x, y, fs, SP.WHITE, SP.SERIF, anchor || 'start', parent); segs.forEach(([s, c]) => { P.el('tspan', {fill: c}, t).textContent = s; }); return t; };
const AB_srcS = P => P.text('', 6.81, -3.72, 24, AB_C.G, SP.SERIF, 'end');
// the first beat to show when a line unlocks beat k: back over the open beats not played yet
const AB_from = (P, played, k) => { let f = k; for (;;) { const b = P.bar.querySelector('button[data-k="' + (f - 1) + '"]'); if (f - 1 <= played || !b || b.dataset.state === 'lock') return f; f--; } };
// go(k) plays beat k; when one line unlocks several beats, the first play runs them in order. rest() paints the end of the current beat.
function AB_player(P, plan, frame, REST, after) {
  let played = 0;
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  const go = k => {
    if (!k) { played = 0; rest(); return; }
    const f = AB_from(P, played, k), list = [];
    for (let b = f; b <= k; b++) { list.push([1, () => P.press(b), 0], ...plan(b)); if (b < k) list.push([1, () => frame(b, REST, 1)]); }
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => { frame(k, REST, 1); if (after) after(k); }]], 450);
  };
  return {go, rest};
}
const AB_headFade = (heads, k, mv, t) => heads.forEach((g, i) => g.setAttribute('opacity', i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
// Video 2 A1. Karpathy idea: a name is many small examples; slide a window of two over it, with a start and an end token.
// Quotes: "zip takes two iterators, and it pairs them up" (0:07:28); "hallucinate a special start token here" (0:08:24).
STEPVIS['2:a1'] = n => {
  const CH = ['<S>', 'e', 'm', 'm', 'a', '<E>'], D = 1.15, CX = i => -6.0 + i * D, Y1 = 1.1, Y2 = -0.2, LX = 3.0, LY = j => 1.4 - j * 0.6, REST = 9, F = SP.SERIF;
  const P = stepPanel(['chs', 'zip(chs, chs[1:])', 'pairs.append', 'all 10 names'], 'Point at a pair to read it.', k => go(k));
  P.zero = true;
  const heads = [
    [['for w in words:   ', AB_C.B], ["w = 'emma'", AB_C.W]],
    [['chs = [', AB_C.B], ["'<S>'", AB_C.Y], ['] + list(w) + [', AB_C.B], ["'<E>'", AB_C.Y], [']', AB_C.B]],
    [['for ', AB_C.B], ['ch1, ch2', AB_C.Y], [' in zip(', AB_C.B], ['chs', AB_C.W], [', ', AB_C.B], ['chs[1:]', AB_C.B], ['):', AB_C.B]],
    [['pairs.append(', AB_C.B], ['(ch1, ch2)', AB_C.Y], [')', AB_C.B]],
    [['pairs', AB_C.B], ['   # after all 10 names', AB_C.D]],
  ].map(s => AB_head(P, s));
  const top = P.group(), letters = CH.slice(1, 5).map(c => AB_chip(P, c, top));
  const cS = AB_chip(P, '<S>', top), cE = AB_chip(P, '<E>', top);
  const cp = CH.map(c => AB_chip(P, c, top, AB_C.B));   // the copy that becomes chs[1:]
  const lab1 = P.text('chs', CX(5) + 0.7, Y1, 30, SP.WHITE, F, 'start', top), lab2 = P.text('chs[1:]', CX(5) + 0.7, Y2, 30, AB_C.B, F, 'start', top);
  const win = SP.box(P, [0, Y1 + 0.52, 1.12, Y1 - Y2 + 1.04], top);
  const open = P.text('pairs = [', LX - 0.4, 2.0, 30, SP.WHITE, F, 'start', top), close = P.text(']', 0, 0, 30, SP.WHITE, F, 'start', top);
  const list = CH.slice(0, 5).map((c, j) => { const t = AB_ser(P, AB_tup(c, CH[j + 1]), 0, 0, 30, top); t.dataset.h = 'p' + j; return t; });
  // step 4: one row per name, one square per pair; a square with a token is yellow
  const all = P.group(), RY = r => 2.55 - r * 0.56, SQX = j => -3.9 + j * 0.42;
  const rowsA = AB_WORDS.map((w, r) => {
    const g = P.el('g', {}, all), ch = ['<S>', ...w, '<E>'], sq = [];
    const name = P.text(w, -6.66, RY(r), 30, SP.WHITE, F, 'start', g);
    for (let j = 0; j + 1 < ch.length; j++) {
      const q = P.el('rect', {x: SQX(j), y: -(RY(r) + 0.17), width: 0.34, height: 0.34, rx: 0.04, fill: AB_TOK(ch[j]) || AB_TOK(ch[j + 1]) ? AB_C.Y : AB_C.B, 'fill-opacity': 0.85}, g);
      q.dataset.h = 'r' + r + ',' + j; sq.push(q);
    }
    return {g, name, sq};
  });
  const cntL = P.text('len(pairs) =', 4.4, -2.15, 32, AB_C.G, F, 'middle', all), cnt = P.text('', 4.4, -3.05, 84, AB_C.Y, F, 'middle', all);
  const src = AB_srcS(P);
  let ownN = null;
  function own() {   // a page run sends 'list of 67: ('<S>', 'e'), ('e', 'm'), ...'
    const x = ownLocal(n, 'a1', 'pairs');
    if (!x) { ownN = null; src.textContent = 'reference: the 10 names in this step'; return; }
    const d = String(x[1]), m = d.match(/^list of (\d+)/);
    ownN = m ? +m[1] : (d.match(/\(/g) || []).length;
    src.textContent = 'your pairs: ' + d.replace(/^list of /, '');
  }
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    const live = (b, i) => k === b && mv === i;   // this move is playing: its raw time counts
    AB_headFade(heads, k, mv, t);
    const s1 = B(1, 0), drop = B(2, 0), lf = B(2, 1), winOn = B(2, 2), dim = B(3, 0), gone = 1 - B(4, 0), low = SP.mix(1, 0.35, dim);
    letters.forEach((g, i) => AB_at(g, CX(i + 1), Y1, gone * low));
    AB_at(cS, SP.mix(-7.9, CX(0), s1), Y1, SP.part([0, 0.4], s1) * gone * low);
    AB_at(cE, SP.mix(2.2, CX(5), s1), Y1, SP.part([0, 0.4], s1) * gone * low * SP.mix(1, 0.3, lf));   // <E> has no partner below
    cp.forEach((g, i) => AB_at(g, CX(i) - D * lf, SP.mix(Y1, Y2, drop), (drop > 0 ? 1 : 0) * gone * low * (i ? 1 : 1 - lf)));   // [1:] drops the first
    lab1.setAttribute('opacity', B(1, 1) * gone * low); lab2.setAttribute('opacity', lf * gone * low);
    // the window of two: it walks the 5 columns in step 2, and again in step 3 while each pair flies to the list
    const walk = u => { const s = u * 4, f = Math.min(3, Math.floor(s)); return u >= 1 ? 4 : f + SP.smooth(s - f); };
    const steps = u => [0, 1, 2, 3].reduce((a, j) => a + SP.part([j * 0.25, j * 0.25 + 0.1], u), 0);
    const wj = k === 2 ? (mv < 3 ? 0 : mv === 3 ? walk(t) : 4) : k === 3 ? (mv < 2 ? 0 : mv === 2 ? steps(t) : 4) : 4;
    win.setAttribute('x', CX(wj) - 0.56); win.setAttribute('opacity', k === 2 ? winOn : k === 3 ? 1 : k === 4 ? gone : 0);
    let got = 0;
    list.forEach((x, j) => {
      const e = j === 0 ? B(3, 1) : k > 3 || (k === 3 && mv > 2) ? 1 : live(3, 2) ? SP.part([(j - 1) * 0.25 + 0.06, (j - 1) * 0.25 + 0.25], t) : 0;
      if (e >= 1) got++;
      x.setAttribute('x', SP.mix(CX(j) - 0.95, LX, e)); x.setAttribute('y', -SP.mix(Y2 - 0.85, LY(j), e)); x.setAttribute('opacity', (e > 0 ? 1 : 0) * (1 - B(4, 0) * 0.65));
    });
    close.setAttribute('x', got ? LX - 0.4 : LX + 0.92); close.setAttribute('y', -(got ? LY(got - 1) - 0.6 : 2.0));
    [open, close].forEach(x => x.setAttribute('opacity', 1 - B(4, 0) * 0.65));
    // step 4: emma's list stays, dimmed; a copy of its 5 pairs lands in row 0 as squares, then the other names come
    const fly = B(4, 1); let shown = 0;
    rowsA.forEach((R, r) => {
      if (r === 0) {
        SP.fade(R.g, fly > 0 ? 1 : 0); SP.fade(R.name, fly);
        R.sq.forEach((q, j) => { const dx = (LX + 0.3 - SQX(j)) * (1 - fly), dy = (LY(j) - RY(0)) * (1 - fly); q.setAttribute('transform', 'translate(' + dx + ' ' + -dy + ')'); });
        shown += 5 * fly; return;
      }
      const e = k > 4 || (k === 4 && mv > 2) ? 1 : live(4, 2) ? SP.part([(r - 1) * 0.09, (r - 1) * 0.09 + 0.2], t) : 0;
      SP.fade(R.g, e); shown += (AB_WORDS[r].length + 1) * e;
    });
    const fin = ownN === null ? 67 : ownN;
    SP.fade(cntL, B(4, 1, [0, 0.4])); SP.fade(cnt, B(4, 1, [0, 0.4]));
    cnt.textContent = String(Math.round(shown / 67 * fin)); cnt.setAttribute('fill', fin === 67 ? AB_C.Y : AB_C.R);
    all.style.pointerEvents = k === 4 ? 'auto' : 'none';
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[900, m(1, 0), 450], [500, m(1, 1)]],
    2: [[800, m(2, 0), 450], [900, m(2, 1), 450], [500, m(2, 2), 300], [1800, m(2, 3)]],
    3: [[600, m(3, 0), 400], [1000, m(3, 1), 500], [2600, m(3, 2)]],
    4: [[600, m(4, 0), 300], [900, m(4, 1), 300], [2000, m(4, 2)]],
  })[k];
  const {go, rest} = AB_player(P, plan, frame, REST);
  const read = e => {
    const h = AB_hit(e), d = h ? h.dataset.h : '';
    if (d[0] === 'p') { const j = +d.slice(1); P.say('pairs[' + j + '] = <em>' + esc('(' + AB_q(CH[j]) + ', ' + AB_q(CH[j + 1]) + ')') + '</em>'); }
    else if (d[0] === 'r') { const [r, j] = d.slice(1).split(',').map(Number), ch = ['<S>', ...AB_WORDS[r], '<E>']; P.say(AB_WORDS[r] + ': <em>' + esc('(' + AB_q(ch[j]) + ', ' + AB_q(ch[j + 1]) + ')') + '</em>'); }
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
UNLOCK['2:a1'] = {beats: [[/\bchs\s*=/], [/\bzip\(\s*chs\b|\brange\(\s*len\(\s*chs\b/], [/\bpairs\s*(\.append\(|\+=|\.extend\(|=\s*pairs\s*\+)/], [/\bpairs\s*(\.append\(|\+=|\.extend\(|=\s*pairs\s*\+)/]],
  show: ["chs = ['<S>'] + list(w) + ['<E>']", 'for ch1, ch2 in zip(chs, chs[1:]):', 'pairs.append((ch1, ch2))', 'pairs.append((ch1, ch2))'], checks: [3, 4, 1]};   // first pair: a tuple from append; 67 pairs: the tokens of chs

// ---------- A2 and A3 share the dict b of the 10 names: 51 bigrams in the order they came, drawn as bars ----------
const AB_B = (() => {
  const b = new Map();
  AB_WORDS.forEach(w => { const ch = ['<S>', ...w, '<E>']; for (let j = 0; j + 1 < ch.length; j++) { const kk = ch[j] + ' ' + ch[j + 1]; b.set(kk, (b.get(kk) || 0) + 1); } });
  return [...b].map(([kk, c]) => [...kk.split(' '), c]);   // [ch1, ch2, count], dict order
})();
const AB_BX = i => -5.95 + i * 0.25, AB_BY = -2.3, AB_BU = 0.6;
const AB_short = s => s === '<S>' ? 'S' : s === '<E>' ? 'E' : s;   // a bar label: the two characters stacked, tokens as a yellow S or E
function AB_barset(P, parent) {
  const g = P.el('g', {}, parent);
  const bars = AB_B.map(([a, b, c], i) => {
    const h = P.el('g', {}, g);
    const r = P.el('rect', {x: -0.095, y: -(AB_BY + c * AB_BU), width: 0.19, height: c * AB_BU, fill: AB_C.B, 'fill-opacity': 0.85}, h); r.dataset.h = 'b' + i;
    // the pair, rotated as his column heads are, so neighbours do not run together into one string
    const lab = P.text('', 0, AB_BY - 0.12, 22, AB_C.G, SP.SERIF, 'end', h); lab.setAttribute('transform', 'rotate(-90 0 ' + -(AB_BY - 0.12) + ')');
    [[a, 0], [b, 1]].forEach(([s, m]) => { const q = P.el('tspan', {fill: AB_TOK(s) ? AB_C.Y : AB_C.G}, lab); q.textContent = (m ? ' ' : '') + AB_short(s); });
    const num = P.text(String(c), 0, AB_BY + c * AB_BU + 0.2, 22, SP.WHITE, SP.SERIF, 'middle', h);   // the count on top of its bar
    return {h, r, num, lab};
  });
  const axis = P.el('g', {}, g);   // the count axis
  P.el('line', {x1: -6.2, y1: -AB_BY, x2: -6.2, y2: -(AB_BY + 7 * AB_BU), stroke: AB_C.D, 'stroke-width': 0.025}, axis);
  [1, 3, 5, 7].forEach(v => { P.el('line', {x1: -6.27, y1: -(AB_BY + v * AB_BU), x2: -6.2, y2: -(AB_BY + v * AB_BU), stroke: AB_C.D, 'stroke-width': 0.025}, axis); P.text(String(v), -6.35, AB_BY + v * AB_BU, 24, AB_C.G, SP.SERIF, 'end', axis); });
  return {g, bars, axis};
}
const AB_say_b = i => { const [a, b, c] = AB_B[i]; return 'b[' + esc('(' + AB_q(a) + ', ' + AB_q(b) + ')') + '] = <em>' + c + '</em>'; };

// Video 2 A2. Karpathy idea: count how often each pair occurs; a new pair needs a default count of 0 before the + 1.
// Quotes: "by default return a zero" (0:10:07); "add up all the bigrams and count how often they occur" (0:10:13).
STEPVIS['2:a2'] = n => {
  const SEQ = [];   // the 16 pairs of emma, olivia and ava: [ch1, ch2, place in the name, name]
  AB_WORDS.slice(0, 3).forEach((w, wi) => { const ch = ['<S>', ...w, '<E>']; for (let j = 0; j + 1 < ch.length; j++) SEQ.push([ch[j], ch[j + 1], j, wi]); });
  const KEYS = [], RI = SEQ.map(([a, b]) => { const kk = a + ' ' + b; if (!KEYS.includes(kk)) KEYS.push(kk); return KEYS.indexOf(kk); });
  const NS = SEQ.length, CX = j => -6.2 + j * 0.7, CY = 1.7, RX = 0.9, RY = i => 2.6 - i * 0.4, NX = 3.75, REST = 9, F = SP.SERIF;
  const P = stepPanel(['b.get(bigram, 0) + 1', 'seen again: + 1', 'all 10 names'], 'Point at a row or a bar to read it.', k => go(k));
  P.zero = true;
  const heads = [
    [['bigram = (ch1, ch2)', AB_C.B], ['   # b = {}', AB_C.D]],
    [['b[bigram] = b.get(bigram, ', AB_C.B], ['0', AB_C.G], [')', AB_C.B], [' + 1', AB_C.Y]],
    [['b[bigram] = b.get(bigram, 0)', AB_C.B], [' + 1', AB_C.Y]],
    [['b', AB_C.B], ['   # after all 10 names', AB_C.D]],
  ].map(s => AB_head(P, s));
  const tbl = P.group();
  const names = AB_WORDS.slice(0, 3).map(w => { const g = P.el('g', {}, tbl); ['<S>', ...w, '<E>'].forEach((c, j) => AB_at(AB_chip(P, c, g, null, 0.62), CX(j), CY)); return g; });
  const win = SP.box(P, [0, CY + 0.34, 1.28, 0.68], tbl);
  const hl = SP.box(P, [RX - 0.15, 0, NX - RX + 0.7, 0.38], tbl);
  const rows = KEYS.map((kk, i) => {
    const [a, b] = kk.split(' '), g = P.el('g', {}, tbl);
    const lab = AB_ser(P, AB_tup(a, b), RX, RY(i), 28, g); lab.dataset.h = 'k' + i;
    const num = P.text('', NX, RY(i), 30, SP.WHITE, F, 'start', g);
    return {g, num};
  });
  const fly = AB_ser(P, AB_tup('<S>', 'e'), 0, 0, 28, tbl), flyT = [...fly.children];
  const bs = AB_barset(P), sumT = P.text('sum(b.values()) = 67', 6.8, 2.75, 30, AB_C.G, F, 'end');
  const topT = AB_ser(P, AB_tup('a', '<E>').concat([[': 7', AB_C.Y]]), AB_BX(AB_B.findIndex(r => r[0] === 'a' && r[1] === '<E>')) - 0.1, AB_BY + 7 * AB_BU + 0.62, 30);
  const src = AB_srcS(P);
  function own() {   // a page run sends "dict of 51: ('<S>', 'e'): 1, ('e', 'm'): 1, ..."
    const x = ownLocal(n, 'a2', 'b');
    src.textContent = x ? 'your b: ' + String(x[1]).replace(/^dict of /, '') : 'reference: the 10 names in this step';
  }
  // pairs counted so far. The first new pair is slow (it arrives, its row opens with the default 0, then + 1). So is the first pair seen again.
  const count = (k, mv, t) => {
    const e = SP.smooth(t);
    if (k === 0) return 0;
    if (k === 1) return mv === 0 ? 0.45 * e : mv === 1 ? 0.45 + 0.55 * e : mv === 2 ? 1 + 4 * t : 5;
    if (k === 2) return mv === 0 ? 5 + 6 * t : mv === 1 ? 11 + 0.45 * e : mv === 2 ? 11.45 + 0.55 * e : mv === 3 ? 12 + 4 * t : 16;
    return NS;
  };
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]), keep = 1 - B(3, 0);
    AB_headFade(heads, k, mv, t);
    const p = count(k, mv, t);
    const done = p > 0 ? Math.min(Math.ceil(p) - 1, NS - 1) : 0, u = p - done;   // the end of a step keeps its last pair on screen
    const cur = SEQ[done], cnt = KEYS.map(() => 0), last = KEYS.map(() => -1);
    for (let s = 0; s <= done; s++) last[RI[s]] = s;
    for (let s = 0; s < done; s++) cnt[RI[s]]++;
    if (u >= 0.8) cnt[RI[done]]++;
    SP.fade(tbl, keep); tbl.style.pointerEvents = keep ? 'auto' : 'none';
    names.forEach((g, wi) => SP.fade(g, +(wi === cur[3])));
    win.setAttribute('x', CX(cur[2]) - 0.29);
    const on = k > 0 && u >= 0.45, hr = RI[done];
    const recent = last.slice().filter(v => v >= 0).sort((a, b) => b - a);   // the rows touched last stay bright, older rows dim
    rows.forEach((r, i) => {
      const made = RI.indexOf(i), vis = made < done || (made === done && u >= 0.45), rank = recent.indexOf(last[i]);
      SP.fade(r.g, !vis ? 0 : i === hr && on ? 1 : rank < 6 ? 0.6 : 0.3);
      r.num.textContent = String(cnt[i]);
      r.num.setAttribute('fill', cnt[i] === 0 ? AB_C.D : i === hr && u >= 0.8 ? AB_C.Y : SP.WHITE);   // the faint 0 is the default of get
    });
    hl.setAttribute('y', -(RY(hr) + 0.19)); SP.fade(hl, +on);
    flyT[1].textContent = AB_q(cur[0]); flyT[1].setAttribute('fill', AB_TOK(cur[0]) ? AB_C.Y : SP.WHITE);
    flyT[3].textContent = AB_q(cur[1]); flyT[3].setAttribute('fill', AB_TOK(cur[1]) ? AB_C.Y : SP.WHITE);
    const e = SP.part([0.15, 0.45], u);
    fly.setAttribute('x', SP.mix(-6.5, RX, e)); fly.setAttribute('y', -SP.mix(0.7, RY(hr), e)); SP.fade(fly, +(u < 0.45 || k === 0));
    // step 3: all 10 names; the table gives way to one bar per bigram, in dict order. The same counts now stand on the bars.
    bs.bars.forEach((b, i) => { const g = k < 3 ? 0 : mv === 1 ? SP.part([i * 0.012, i * 0.012 + 0.4], t) : mv > 1 ? 1 : 0; AB_at(b.h, AB_BX(i), 0, g); b.r.setAttribute('fill', AB_B[i][2] === 7 ? AB_C.Y : AB_C.B); });
    SP.fade(bs.axis, B(3, 1, [0, 0.3])); SP.fade(sumT, B(3, 2)); SP.fade(topT, B(3, 2));
    bs.g.style.pointerEvents = k === 3 ? 'auto' : 'none';
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[800, m(1, 0), 500], [600, m(1, 1), 500], [2400, m(1, 2)]],
    2: [[2200, m(2, 0), 500], [900, m(2, 1), 300], [600, m(2, 2), 500], [1800, m(2, 3)]],
    3: [[500, m(3, 0), 200], [1700, m(3, 1), 300], [500, m(3, 2)]],
  })[k];
  const {go, rest} = AB_player(P, plan, frame, REST);
  const read = e => {
    const h = AB_hit(e), d = h ? h.dataset.h : '';
    if (d[0] === 'k') { const [a, b] = KEYS[+d.slice(1)].split(' '); P.say('b[' + esc('(' + AB_q(a) + ', ' + AB_q(b) + ')') + ']'); }
    else if (d[0] === 'b' && P.at === 3) P.say(AB_say_b(+d.slice(1)));
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
const AB_A2 = /\.get\(\s*bigram\b|\.setdefault\(|\bbigram\s+(not\s+)?in\s+b\b/;   // the default part; a bare b[bigram] += 1 stays locked
UNLOCK['2:a2'] = {beats: [[AB_A2], [AB_A2], [AB_A2]], show: Array(3).fill('b[bigram] = b.get(bigram, 0) + 1'), checks: [3, 3]};

// Video 2 A3. Karpathy idea: sort by the count, not by the pair; a few pairs are common, many are rare.
// Quotes: "we want to sort by the count of these elements" (0:12:03); "N almost always follows an A" (0:12:30).
STEPVIS['2:a3'] = n => {
  const P = stepPanel(['sorted(b.items())', 'key = lambda kv: -kv[1]', 'top[0]'], 'Point at a bar to read it.', k => go(k));
  P.zero = true;
  const REST = 9, F = SP.SERIF;
  const heads = [
    [['b.items()', AB_C.B], ['   # in dict order', AB_C.D]],
    [['sorted(b.items())', AB_C.B], ['   # by the pair', AB_C.D]],
    [['top = sorted(b.items(), key = lambda kv: ', AB_C.B], ['-kv[1]', AB_C.Y], [')', AB_C.B]],
    [['top[0]', AB_C.Y], ['   # the most common', AB_C.D]],
  ].map(s => AB_head(P, s));
  const idx = AB_B.map((_, i) => i), cmp = (x, y) => x < y ? -1 : x > y ? 1 : 0;
  const byKey = idx.slice().sort((i, j) => cmp(AB_B[i][0], AB_B[j][0]) || cmp(AB_B[i][1], AB_B[j][1]));   // Python compares the tuples
  const byCnt = idx.slice().sort((i, j) => AB_B[j][2] - AB_B[i][2]);   // stable, as sorted is
  const slot = o => { const s = []; o.forEach((i, at) => { s[i] = at; }); return s; };
  const S0 = idx, S1 = slot(byKey), S2 = slot(byCnt);
  // the short list, after the sort: the pairs above count 1, the first pair of count 1, dots, the last. His sorted list (brief 000205).
  const once = AB_B.filter(r => r[2] === 1).length, o1 = AB_B.length - once, LAST = AB_B.length - 1, RP = 0.42, R0 = 2.6, TX = -6.5, ZX = -3.7, BU2 = 0.5;
  const named = i => S2[i] <= o1 || S2[i] === LAST, rowOf = i => S2[i] === LAST ? o1 + 2 : S2[i], RYs = i => R0 - rowOf(i) * RP;
  const bs = AB_barset(P);
  const list = P.group(), tuples = bs.bars.map((b, i) => {
    if (!named(i)) return null;
    const [x, y] = AB_B[i], g = P.el('g', {}, list); g.dataset.h = 'b' + i;
    SP.rect(P, TX - 0.1, RYs(i) + RP / 2, 7.0, RP, {fill: 'transparent'}, g);
    AB_ser(P, AB_tup(x, y), TX, RYs(i), 28, g);
    return g;
  });
  const DY = R0 - (o1 + 1) * RP, blockT = P.group(), brace = SP.brace(P, 0.45, R0 - (o1 + 2) * RP - 0.2, 0.45, R0 + 0.2, AB_B.length + ' pairs', {fs: 32, anchor: 'start', gap: 0.14, depth: 0.16});
  SP.vdots(P, TX + 0.5, DY, blockT, AB_C.G);
  P.text(once + ' pairs, count 1', ZX, DY, 28, AB_C.G, F, 'start', blockT);
  const topI = byCnt[0], topBox = SP.drawBox(P, [TX - 0.12, RYs(topI) + RP / 2 - 0.01, 6.95, RP - 0.02]);
  const topL = P.text('top[0] =', 2.4, R0, 32, AB_C.G, F, 'start'), topT = AB_ser(P, [['', AB_C.Y]], 2.4, R0 - 0.52, 32), topV = topT.children[0];
  const src = AB_srcS(P);
  [list, blockT, brace.g, topBox.el, topL, topT].forEach(g => { if (g !== list) g.style.pointerEvents = 'none'; });
  let ownTop = null;
  function own() {   // a page run sends "list of 51: (('a', '<E>'), 7), (('i', 'a'), 4), ..."
    const x = ownLocal(n, 'a3', 'top'), d = x ? String(x[1]) : '';
    const m = d.replace(/^list of \d+:\s*/, '').match(/^\(\(.*?\), -?\d+\)/);
    ownTop = m ? m[0] : null;
    src.textContent = x ? 'your top: ' + d.replace(/^list of /, '') : 'reference: the 10 names in this step';
  }
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    AB_headFade(heads, k, mv, t);
    // a sort swaps the whole list (brief 000266, as e3): the old order fades out, the new order fades in, so no bars cross. It is its own move.
    const swap = (k === 1 || k === 2) && mv === 0, half = swap && t >= 0.5;
    const vis = swap ? (t < 0.45 ? 1 - SP.part([0, 0.45], t) : t > 0.55 ? SP.part([0.55, 1], t) : 0) : 1;
    const X = k === 0 ? S0 : k === 1 ? (swap && !half ? S0 : S1) : k === 2 ? (swap && !half ? S1 : S2) : S2;
    // after a hold, the shorten is a separate move: the named bars turn into rows, the others go
    const sh = B(2, 1), dim = B(3, 1), lit = dim > 0;
    bs.bars.forEach((b, i) => {
      const c = AB_B[i][2], yr = RYs(i), me = i === topI, nm = named(i);
      const x = SP.mix(AB_BX(X[i]), ZX, nm ? sh : 0);
      AB_at(b.h, x, 0, vis * (nm ? (me ? 1 : SP.mix(1, 0.35, dim)) : 1 - sh));
      b.r.setAttribute('x', SP.mix(-0.095, 0, nm ? sh : 0)); b.r.setAttribute('width', SP.mix(0.19, c * BU2, nm ? sh : 0));
      const top = SP.mix(AB_BY + c * AB_BU, yr + 0.13, nm ? sh : 0), hh = SP.mix(c * AB_BU, 0.26, nm ? sh : 0);
      b.r.setAttribute('y', -top); b.r.setAttribute('height', hh);
      SP.fade(b.lab, 1 - sh);
      b.num.setAttribute('x', nm ? SP.mix(0, c * BU2 + 0.22, sh) : 0); b.num.setAttribute('y', -(nm ? SP.mix(AB_BY + c * AB_BU + 0.2, yr, sh) : AB_BY + c * AB_BU + 0.2));
      b.num.setAttribute('font-size', (nm ? SP.mix(22, 28, sh) : 22) * 0.0115);
      b.r.setAttribute('fill', me && lit ? AB_C.Y : AB_C.B); b.num.setAttribute('fill', me && lit ? AB_C.Y : SP.WHITE);
      b.r.style.pointerEvents = sh > 0.5 ? 'none' : 'auto';
      if (tuples[i]) SP.fade(tuples[i], sh * (me ? 1 : SP.mix(1, 0.35, dim)));
    });
    SP.fade(bs.axis, vis * (1 - sh)); list.style.pointerEvents = sh > 0.5 ? 'auto' : 'none';
    SP.fade(blockT, sh * SP.mix(1, 0.35, dim)); SP.fade(brace.path, B(2, 2) * SP.mix(1, 0.35, dim)); SP.fade(brace.words, B(2, 2) * SP.mix(1, 0.35, dim));
    // his pick: a yellow box first, then it turns yellow
    topBox.set(B(3, 0));
    const ref = "(('a', '<E>'), 7)", v = ownTop || ref;
    topV.textContent = v; topV.setAttribute('fill', v === ref ? AB_C.Y : AB_C.R);
    SP.fade(topL, B(3, 2)); SP.fade(topT, B(3, 2));
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[1100, m(1, 0)]],
    2: [[1100, m(2, 0), 1000], [1100, m(2, 1), 300], [500, m(2, 2)]],
    3: [[800, m(3, 0), 500], [500, m(3, 1), 300], [500, m(3, 2)]],
  })[k];
  const {go, rest} = AB_player(P, plan, frame, REST);
  const read = e => { const h = AB_hit(e), d = h ? h.dataset.h : ''; P.say(d[0] === 'b' ? AB_say_b(+d.slice(1)) : null); };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
UNLOCK['2:a3'] = {beats: [[/\bsorted\(|\.sort\(/], [/\bkey\s*=/], [/\bkey\s*=/]],
  show: ['top = sorted(b.items())', 'top = sorted(b.items(), key = lambda kv: -kv[1])', 'top = sorted(b.items(), key = lambda kv: -kv[1])'], checks: [3, 2, 1]};

// ---------- B1 and B3 share the 27 x 27 grid of C4: same place, same cell size, brightness = sqrt(count) ----------
const AB_NMAX = Math.max(...SAMPLING.N.flat());
const AB_lum = (v, m) => v > 0 ? Math.sqrt(Math.min(1, v / m)) * 0.92 + 0.08 : 0;
function AB_grid(P, parent) {
  const C = 0.21, GX = -6.6, GT = 2.45, H = (C - 0.015) / 2, g = P.el('g', {}, parent), cells = [], labs = P.el('g', {}, g);   // C4's look, cells a little bigger for the letters
  SAMPLING.itos.forEach((c, j) => {
    P.text(c, GX + j * C + H, GT + 0.17, 19, AB_C.G, SP.SERIF, 'middle', labs);   // columns: the second letter
    P.text(c, GX - 0.16, GT - j * C - H, 19, AB_C.G, SP.SERIF, 'middle', labs);   // rows: the first letter
  });
  for (let i = 0; i < 27; i++) for (let j = 0; j < 27; j++) {
    const r = P.el('rect', {x: GX + j * C, y: -(GT - i * C), width: C - 0.015, height: C - 0.015, fill: AB_C.B, 'fill-opacity': 0}, g);
    r.dataset.h = 'c' + (i * 27 + j); cells.push(r);
  }
  return {g, cells, labs, C, GX, GT, cx: j => GX + j * C + H, cy: i => GT - i * C - H};
}
const AB_cellSay = (i, j, v) => { const I = SAMPLING.itos; return esc('(' + AB_q(I[i]) + ', ' + AB_q(I[j]) + ')') + ': N[' + i + ', ' + j + '] = <em>' + v + '</em>'; };

// Video 2 B1. Karpathy idea: a 2D table beats the dict; rows are the first letter, columns the second; counts are whole numbers.
// Quotes: "more convenient for us to keep this information in a two-dimensional array" (0:12:46);
// "because we are going to represent counts" (0:13:59).
STEPVIS['2:b1'] = n => {
  const NN = SAMPLING.N, I = SAMPLING.itos, ZX = 1.35, ZT = 1.75, REST = 9, F = SP.SERIF;
  const P = stepPanel(['torch.zeros((27, 27))', 'dtype=torch.int32', 'after the loop'], 'Click a big cell to add 1. Point at the grid to read it.', k => go(k));
  P.zero = true;
  const heads = [
    [['stoi', AB_C.B], ["   # '.': 0, 'a': 1, ..., 'z': 26", AB_C.D]],
    [['N = torch.zeros(', AB_C.B], ['(27, 27)', AB_C.Y], [')', AB_C.B]],
    [['N = torch.zeros((27, 27), ', AB_C.B], ['dtype=torch.int32', AB_C.Y], [')', AB_C.B]],
    [['N[ix1, ix2] += 1', AB_C.B], ['   # the loop below', AB_C.D]],
  ].map(s => AB_head(P, s));
  const G = AB_grid(P), add = [0, 1, 2].map(() => [0, 0, 0, 0, 0]);
  // N stays a whole 27 x 27 picture. Its corner opens as a matrix: numbers in thin brackets, dots at the edge.
  const GR = G.GX + 27 * G.C, GB = G.GT - 27 * G.C;
  const bBot = SP.brace(P, G.GX, GB - 0.05, GR, GB - 0.05, '27: second letter', {fs: 28, gap: 0.14, depth: 0.15});
  const bSide = SP.brace(P, GR + 0.05, GB, GR + 0.05, G.GT, '27: first letter', {fs: 28, gap: 0.2, depth: 0.15});
  { const w = bSide.words, x = +w.getAttribute('x'), y = +w.getAttribute('y'); w.setAttribute('transform', 'rotate(-90 ' + x + ' ' + y + ')'); }
  const zoom = P.group(), zbox = SP.box(P, [G.GX - 0.01, G.GT + 0.01, 5 * G.C, 3 * G.C], zoom);
  const M = SP.matrix(P, [I[0], I[1], I[2], null], [I[0], I[1], I[2], I[3], I[4], null], {parent: zoom, pitch: 0.62, colw: 0.88, fs: 30, head: -0.3}), MB = -3 * 0.62 - 0.33;
  SP.to(M.g, ZX, ZT);
  [[G.GT + 0.01, ZT + M.top], [G.GT - 3 * G.C, ZT + MB]].forEach(([a, b]) => P.el('line', {x1: G.GX + 5 * G.C, y1: -a, x2: ZX, y2: -b, stroke: AB_C.D, 'stroke-width': 0.016}, zoom));
  for (let r = 0; r < 3; r++) for (let c = 0; c < 5; c++) { const q = SP.rect(P, M.colX(c) - 0.44, M.rowY(r) + 0.31, 0.88, 0.62, {fill: 'transparent'}, M.g); q.dataset.h = 'z' + r + ',' + c; q.style.cursor = 'pointer'; }
  const dtT = AB_ser(P, [['N.dtype = torch.', AB_C.G], ['', AB_C.G]], ZX - 0.3, -1.0, 30), dtV = dtT.children[1];
  const sumT = AB_ser(P, [['N.sum() = ', AB_C.G], ['', SP.WHITE]], ZX - 0.3, -1.6, 30), sumV = sumT.children[1];
  const src = AB_srcS(P);
  let ownD = null, shown = null;
  function own() {   // a Mac run sends 'tensor (27, 27) int32': 729 values, too many to bring back
    const x = ownName(n, 'b1', 'N'), d = x ? String(x[1]) : '', m = d.match(/(int\d+|float\d+|bool|uint8)\s*$/);
    ownD = m ? m[1] : null;
    src.textContent = x ? 'your N: ' + d + ' (its values stay on the Mac)' : 'reference counts (names.txt)';
  }
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    AB_headFade(heads, k, mv, t);
    const fill = i => k < 3 ? 0 : mv === 0 ? SP.part([i * 0.023, i * 0.023 + 0.4], t) : 1;   // row by row, lag about 0.05
    const isInt = k > 2 || (k === 2 && B(2, 0) >= 0.5), dt = !isInt ? 'float32' : ownD || 'int32', flip = k === 2 && mv === 0;
    const val = (i, j) => Math.round(NN[i][j] * fill(i)) + (i < 3 && j < 5 ? add[i][j] : 0);
    const top = k >= 3 ? AB_NMAX : Math.max(1, ...add.flat());
    const empty = B(1, 0);
    shown = [];
    G.cells.forEach((c, x) => {
      const i = Math.floor(x / 27), j = x % 27, v = val(i, j); shown.push(v);
      c.setAttribute('fill-opacity', Math.max(0.07 * (k === 1 && mv === 0 ? SP.part([i * 0.015, 0.4 + i * 0.015], t) : empty), AB_lum(v, top)));
    });
    SP.fade(zoom, SP.mix(0.45, 1, B(1, 1))); M.dash(k === 0);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 5; c++) {
      const v = shown[r * 27 + c], x = M.cell[r][c];
      x.textContent = k === 0 ? '' : isInt && !/float/.test(dt) ? String(v) : v + '.';
      x.setAttribute('fill', SP.vc(v, top)); SP.fade(x, k === 1 ? B(1, 1) : flip ? 0.35 + 0.65 * Math.abs(2 * at(0, [0, 1]) - 1) : 1);
    }
    SP.fade(M.rowG[3], B(1, 1));
    SP.fade(bBot.path, B(1, 2)); SP.fade(bBot.words, B(1, 2)); SP.fade(bSide.path, B(1, 2)); SP.fade(bSide.words, B(1, 2));
    dtV.textContent = dt; dtV.setAttribute('fill', !isInt ? AB_C.G : dt === 'int32' ? AB_C.Y : AB_C.R);
    SP.fade(dtT, B(1, 1)); sumV.textContent = String(shown.reduce((a, b) => a + b, 0)); SP.fade(sumT, B(1, 1));
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[900, m(1, 0), 300], [700, m(1, 1), 300], [500, m(1, 2)]],
    2: [[900, m(2, 0)]],
    3: [[2600, m(3, 0)]],
  })[k];
  const {go, rest} = AB_player(P, plan, frame, REST);
  const read = e => {
    const h = AB_hit(e), d = h ? h.dataset.h : '';
    if (d[0] === 'c' && P.at >= 1) { const x = +d.slice(1), i = Math.floor(x / 27), j = x % 27; P.say('row <em>' + esc(I[i]) + '</em>, column <em>' + esc(I[j]) + '</em>: ' + AB_cellSay(i, j, shown[x])); return true; }
    if (d[0] === 'z' && P.at >= 1) return d;
    if (d[0] === 'z') { P.say('Type the N line first.'); return true; }
    P.say(null);
  };
  P.svg.addEventListener('pointermove', read);
  P.svg.addEventListener('click', e => {
    const d = read(e); if (typeof d !== 'string') return;
    const [r, c] = d.slice(1).split(',').map(Number); add[r][c]++;
    rest();
    const v = shown[r * 27 + c], f = P.at < 2 ? '.' : '';
    P.say('N[' + r + ', ' + c + '] += 1 → <em>' + v + f + '</em>: ' + esc('(' + AB_q(I[r]) + ', ' + AB_q(I[c]) + ')'));
  });
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
const AB_B1Z = /\bN\s*=\s*torch\.zeros\(/, AB_B1D = /\bdtype\s*=|\btorch\.zeros\(.*\)\s*\.(int|long|float|to|type)\(/;
UNLOCK['2:b1'] = {beats: [[AB_B1Z], [AB_B1D], [AB_B1D]],
  show: ['N = torch.zeros((27, 27))', 'N = torch.zeros((27, 27), dtype=torch.int32)', 'N = torch.zeros((27, 27), dtype=torch.int32)'], checks: [2, 3]};

// Video 2 B2. Karpathy idea: a table is indexed with numbers, so each letter gets one: '.' is 0, a is 1 ... z is 26; itos turns it around.
// Quotes: "some kind of a lookup table from characters to integers" (0:15:49); "S2I is a mapping from A to 0" (0:17:15).
STEPVIS['2:b2'] = n => {
  const X = i => -5.2 + i * 0.44, LY = 1.0, NY = -0.8, ABC = SAMPLING.itos.slice(1), REST = 9, F = SP.SERIF;   // the 27 places of C1's bars
  const P = stepPanel(['stoi: i+1', "stoi['.'] = 0", 'itos'], 'Point at a letter or a number to read it.', k => go(k));
  P.zero = true;
  const heads = [
    [['chars', AB_C.B], ["   # 'a' to 'z'", AB_C.D]],
    [['stoi = {s:', AB_C.B], ['i+1', AB_C.Y], [' for i,s in enumerate(chars)}', AB_C.B]],
    [["stoi['.'] = ", AB_C.B], ['0', AB_C.Y]],
    [['itos = {', AB_C.B], ['i:s', AB_C.Y], [' for s,i in stoi.items()}', AB_C.B]],
  ].map(s => AB_head(P, s));
  const card = (s, parent, color) => {
    const g = P.el('g', {}, parent);
    P.el('rect', {x: -0.19, y: -0.27, width: 0.38, height: 0.54, rx: 0.05, fill: '#000', stroke: color === AB_C.Y ? AB_C.Y : AB_C.D, 'stroke-width': 0.03}, g);
    P.text(s, 0, 0, 30, color || SP.WHITE, SP.MONO, 'middle', g); return g;
  };
  const arrow = (x, parent, color) => {
    const g = P.el('g', {}, parent);
    P.el('line', {x1: x, y1: -(LY - 0.35), x2: x, y2: -(NY + 0.42), stroke: color, 'stroke-width': 0.025}, g);
    P.el('path', {d: 'M ' + (x - 0.07) + ' ' + -(NY + 0.5) + ' L ' + x + ' ' + -(NY + 0.36) + ' L ' + (x + 0.07) + ' ' + -(NY + 0.5) + ' Z', fill: color}, g);
    return g;
  };
  const lines = ABC.map((_, i) => arrow(X(i + 1), null, AB_C.D)), dotLine = arrow(X(0), null, AB_C.Y);
  const empty = P.el('rect', {x: X(0) - 0.19, y: -(LY + 0.27), width: 0.38, height: 0.54, rx: 0.05, fill: 'none', stroke: AB_C.D, 'stroke-width': 0.03, 'stroke-dasharray': '0.06 0.05'});
  const cards = ABC.map((c, i) => { const g = card(c); g.dataset.h = 'l' + (i + 1); return g; });
  // each number is two texts, so i and i+1 cross-fade (nn2 000972)
  const num0 = ABC.map((_, i) => { const t = P.text('', 0, 0, 24, AB_C.D, F, 'middle'); t.dataset.h = 'n' + (i + 1); return t; });
  const nums = ABC.map((_, i) => { const t = P.text('', 0, 0, 24, AB_C.B, F, 'middle'); t.dataset.h = 'n' + (i + 1); return t; });
  const dot = card('.', null, AB_C.Y), dotN = P.text('0', X(0), 0, 24, AB_C.Y, F, 'middle');
  dot.dataset.h = 'l0'; dotN.dataset.h = 'n0';
  const sT = P.text('s', -6.3, 0, 34, SP.WHITE, F, 'middle'), iT = P.text('i', -6.3, 0, 34, AB_C.B, F, 'middle');
  const src = AB_srcS(P);
  let ownS = null, ownI = null, ownM = {};
  function own() {   // a page run sends "dict of 27: 'a': 1, 'b': 2, 'c': 3, ..."
    const s = ownLocal(n, 'b2', 'stoi'), i = ownLocal(n, 'b2', 'itos');
    ownS = s ? String(s[1]).replace(/^dict of /, '') : null; ownM = {};
    if (s) for (const m of String(s[1]).matchAll(/'([a-z.])': (-?\d+)/g)) ownM[m[1]] = +m[2];   // the first 3 keys of your stoi
    ownI = i ? String(i[1]).replace(/^dict of /, '') : null;
  }
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    AB_headFade(heads, k, mv, t);
    const sh = B(1, 0), cf = B(1, 1), up = B(1, 2), fl = B(3, 0, [0.1, 0.8]);
    const lyL = SP.mix(LY, NY, fl), lyN = SP.mix(NY, LY, fl);   // itos: the numbers go on top, the letters below
    cards.forEach((g, i) => AB_at(g, X(i + sh), lyL));
    const ny = k >= 3 ? lyN : SP.mix(LY - 0.52, NY, up);
    ABC.forEach((c, i) => {
      const v = ownM[c] !== undefined ? ownM[c] : i + 1, a = num0[i], x = nums[i];
      a.textContent = String(i); x.textContent = String(v); x.setAttribute('fill', v === i + 1 ? AB_C.B : AB_C.R);
      [a, x].forEach(q => { q.setAttribute('x', X(i + sh)); q.setAttribute('y', -ny); });
      SP.fade(a, 1 - cf); SP.fade(x, cf); x.style.pointerEvents = cf > 0.5 ? 'auto' : 'none';
    });
    const flipO = k === 3 && mv === 0 ? Math.max(1 - SP.part([0, 0.12], t), SP.part([0.85, 1], t)) : 1;
    lines.forEach(g => SP.fade(g, B(1, 2, [0.5, 1]) * flipO));
    const d = B(2, 0);
    AB_at(dot, X(0), k >= 3 ? lyL : SP.mix(3.0, LY, d), d > 0 ? 1 : 0);
    dotN.setAttribute('y', -(k >= 3 ? lyN : NY)); SP.fade(dotN, B(2, 1));
    SP.fade(dotLine, B(2, 1) * flipO);
    SP.fade(empty, B(1, 0, [0.5, 1]) * (1 - d));
    sT.setAttribute('y', -lyL); iT.setAttribute('y', -lyN); SP.fade(iT, up);
    src.textContent = k >= 3 && ownI ? 'your itos: ' + ownI : ownS ? 'your stoi: ' + ownS : 'reference: chars in this step';
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[800, m(1, 0), 400], [700, m(1, 1), 400], [900, m(1, 2)]],
    2: [[900, m(2, 0), 300], [500, m(2, 1)]],
    3: [[2000, m(3, 0)]],
  })[k];
  const {go, rest} = AB_player(P, plan, frame, REST);
  const read = e => {
    const h = AB_hit(e), d = h ? h.dataset.h : '';
    if (!d || P.at === 0 && d[0] === 'n') { P.say(null); return; }
    const i = +d.slice(1), c = SAMPLING.itos[i];
    if (P.at === 0) P.say('chars[' + (i - 1) + '] = <em>' + AB_q(c) + '</em>');
    else if (i === 0 && P.at < 2) P.say(null);
    else P.say(P.at >= 3 ? 'itos[' + i + '] = <em>' + AB_q(c) + '</em>' : 'stoi[' + AB_q(c) + '] = <em>' + i + '</em>');
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
UNLOCK['2:b2'] = {beats: [[/\bstoi\s*=\s*(\{|dict\()/], [/\bstoi\s*\[\s*['"]\.['"]\s*\]\s*=\s*0\b|\bstoi\.update\(|enumerate\(\s*\[\s*['"]\.['"]\s*\]\s*\+/], [/\bitos\s*=\s*(\{|dict\()/]],
  show: ['stoi = {s:i+1 for i,s in enumerate(chars)}', "stoi['.'] = 0", 'itos = {i:s for s,i in stoi.items()}'], checks: [1, 2, 3, 3]};

// Video 2 B3. Karpathy idea: each pair picks one cell, row = first letter, column = second letter; add 1 there.
// After the loop the table holds all the bigram statistics.
// Quotes: "N at IX1, IX2, this is the two-dimensional array indexing" (0:17:52);
// "this array actually has all of the information necessary" (0:23:59).
STEPVIS['2:b3'] = n => {
  const NN = SAMPLING.N, I = SAMPLING.itos, CH = ['.', 'e', 'm', 'm', 'a', '.'], IX = CH.map(c => I.indexOf(c)), REST = 9, F = SP.SERIF;
  const P = stepPanel(['ix1 = stoi[ch1]', 'ix2 = stoi[ch2]', 'N[ix1, ix2] += 1', 'all names'], 'Point at a cell to read it.', k => go(k));
  P.zero = true;
  const heads = [
    [['for ch1, ch2 in zip(chs, chs[1:]):', AB_C.B]],
    [['ix1', AB_C.Y], [' = stoi[ch1]', AB_C.B], ['   # the row', AB_C.D]],
    [['ix2', AB_C.Y], [' = stoi[ch2]', AB_C.B], ['   # the column', AB_C.D]],
    [['N[ix1, ix2] += 1', AB_C.B]],
    [['N', AB_C.B], ['   # after all 32033 names', AB_C.D]],
  ].map(s => AB_head(P, s));
  const G = AB_grid(P), W27 = 27 * G.C;
  const rowB = SP.box(P, [G.GX - 0.015, 0, W27 + 0.015, G.C + 0.005]), colB = SP.box(P, [0, G.GT + 0.015, G.C + 0.005, W27 + 0.015]), cellB = SP.box(P, [0, 0, G.C + 0.015, G.C + 0.015]);
  [rowB, colB, cellB].forEach(b => { b.style.pointerEvents = 'none'; });
  const tag = P.group(), tagBg = SP.rect(P, 0, 0, 0.42, 0.36, {fill: '#000', stroke: AB_C.Y, 'stroke-width': 0.02}, tag), tagT = P.text('', 0, 0, 28, AB_C.Y, F, 'middle', tag); tag.style.pointerEvents = 'none';
  const right = P.group(), CX = j => 0.15 + j * 0.85, CY = 2.45;
  const chips = CH.map((c, j) => { const g = AB_chip(P, c, right, null, 0.8); AB_at(g, CX(j), CY); return g; });
  const win = SP.box(P, [0, CY + 0.4, 1.6, 0.8], right);
  const lx = -0.35, l1 = AB_ser(P, [['ix1 = stoi[', AB_C.B], ['', SP.WHITE], ['] = ', AB_C.B], ['', AB_C.Y]], lx, 1.45, 32, right);
  const l2 = AB_ser(P, [['ix2 = stoi[', AB_C.B], ['', SP.WHITE], ['] = ', AB_C.B], ['', AB_C.Y]], lx, 0.9, 32, right);
  const l3 = AB_ser(P, [['N[', AB_C.B], ['', AB_C.Y], [', ', AB_C.B], ['', AB_C.Y], ['] += 1', AB_C.B], ['', SP.WHITE]], lx, 0.35, 32, right);
  const fin = P.group(); fin.style.pointerEvents = 'none';
  [[0, 1, ': start with a'], [1, 0, ': end with a']].forEach(([i, j, c], m) => {
    AB_ser(P, [['N[' + i + ', ' + j + '] = ', AB_C.B], [String(NN[i][j]), AB_C.Y], [c, AB_C.G]], lx, -0.45 - m * 0.55, 32, fin);
    SP.box(P, [G.GX + j * G.C - 0.015, G.GT - i * G.C + 0.015, G.C + 0.015, G.C + 0.015], fin);
  });
  AB_ser(P, [['N.sum() = ', AB_C.B], [String(NN.flat().reduce((a, b) => a + b, 0)), SP.WHITE]], lx, -1.6, 32, fin);
  const src = AB_srcS(P);
  let shown = [];
  function own() {   // a Mac run sends 'tensor (27, 27) int32' for N: 729 values, too many to bring back
    const x = ownName(n, 'b3', 'N');
    src.textContent = x ? 'your N: ' + x[1] + ' (values stay on the Mac; reference counts)' : 'reference counts (names.txt)';
  }
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    AB_headFade(heads, k, mv, t);
    // emma's 5 pairs: the first in three moves (row, column, cell + 1), the other four as one move each
    let cur = 0, ro = 0, co = 0, cl = 0, cnt = 0, plus = false;
    if (k === 1) ro = B(1, 0);
    else if (k === 2) { ro = 1; co = B(2, 0); }
    else if (k === 3 && mv === 0) { ro = co = 1; cl = SP.part([0, 0.4], t); cnt = t > 0.6 ? 1 : 0; plus = t <= 0.6; }
    else if (k === 3 && mv <= 4) { cur = mv; ro = SP.part([0, 0.25], t); co = SP.part([0.25, 0.5], t); cl = SP.part([0.5, 0.65], t); cnt = mv + (t > 0.75 ? 1 : 0); plus = t <= 0.75; }
    else if (k >= 3) { cur = 4; ro = co = cl = 1; cnt = 5; }
    const em = {}; for (let s = 0; s < cnt; s++) { const kk = IX[s] * 27 + IX[s + 1]; em[kk] = (em[kk] || 0) + 1; }
    const all = i => k < 4 ? 0 : mv === 0 ? SP.part([i * 0.023, i * 0.023 + 0.4], t) : 1, gone = 1 - B(4, 0, [0, 0.2]), i1 = IX[cur], i2 = IX[cur + 1], hold = Math.max(ro, co) * gone;
    shown = [];
    G.cells.forEach((c, x) => {
      const i = Math.floor(x / 27), j = x % 27, a = all(i), v = Math.round(SP.mix(em[x] || 0, NN[i][j], a));
      const dimC = SP.mix(1, 0.35, hold * (i === i1 || j === i2 && co > 0 ? 0 : 1));   // the rest dims while a box is on
      shown.push(v); c.setAttribute('fill-opacity', Math.max(0.07, SP.mix(AB_lum(em[x] || 0, 1), AB_lum(NN[i][j], AB_NMAX), a)) * dimC);
    });
    SP.fade(G.labs, SP.mix(1, 0.5, hold));
    rowB.setAttribute('y', -(G.GT - i1 * G.C + 0.015)); SP.fade(rowB, ro * gone);
    colB.setAttribute('x', G.GX + i2 * G.C - 0.015); SP.fade(colB, co * gone);
    cellB.setAttribute('x', G.GX + i2 * G.C - 0.015); cellB.setAttribute('y', -(G.GT - i1 * G.C + 0.015)); SP.fade(cellB, cl * gone);
    // the count beside the cell: + 1, then the new value in place
    const tx = G.GX + (i2 + 1) * G.C + 0.1, ty = G.GT - i1 * G.C - G.C / 2, val = em[i1 * 27 + i2] || 0;
    tagBg.setAttribute('x', tx); tagBg.setAttribute('y', -(ty + 0.18)); tagT.setAttribute('x', tx + 0.21); tagT.setAttribute('y', -ty); tagT.textContent = plus ? '+1' : String(val);
    SP.fade(tag, cl * gone);
    SP.fade(right, SP.mix(1, 0.35, B(4, 0, [0, 0.2]))); SP.fade(fin, B(4, 1));
    chips.forEach((g, j) => SP.fade(g, j < cur ? 0.3 : 1)); win.setAttribute('x', CX(cur) - 0.38);
    const L = (l, v, o) => { [...l.children].forEach((s, m) => { if (v[m] !== undefined) s.textContent = v[m]; }); SP.fade(l, o); };
    L(l1, [, AB_q(CH[cur]), , String(i1)], ro); L(l2, [, AB_q(CH[cur + 1]), , String(i2)], co);
    L(l3, [, String(i1), , String(i2), , '  → ' + (val + (plus ? 1 : 0))], cl);   // the value after the add
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[700, m(1, 0)]],
    2: [[700, m(2, 0)]],
    3: [[800, m(3, 0), 500], [900, m(3, 1), 300], [900, m(3, 2), 300], [900, m(3, 3), 300], [900, m(3, 4)]],
    4: [[2600, m(4, 0), 300], [600, m(4, 1)]],
  })[k];
  const {go, rest} = AB_player(P, plan, frame, REST);
  const read = e => { const h = AB_hit(e), d = h ? h.dataset.h : ''; if (d[0] !== 'c') { P.say(null); return; } const x = +d.slice(1); P.say(AB_cellSay(Math.floor(x / 27), x % 27, shown[x])); };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
const AB_B3N = /\bN\s*\[.*\]\s*(\+=|=\s*N\s*\[)/;
UNLOCK['2:b3'] = {beats: [[/\bstoi\s*(\[\s*ch1\b|\.get\(\s*ch1\b)/], [/\bstoi\s*(\[\s*ch2\b|\.get\(\s*ch2\b)/], [AB_B3N], [AB_B3N]],
  show: ['ix1 = stoi[ch1]', 'ix2 = stoi[ch2]', 'N[ix1, ix2] += 1', 'N[ix1, ix2] += 1'], checks: [4, 4, 3]};
