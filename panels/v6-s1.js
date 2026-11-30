// ---------- group s1: Video 6 parts A and B (a1, b1 to b7), built 3 Nov after the 3b1b harvest ----------
// Redone to the 3b1b spec, 6 Nov, as panels/v4-q1.js. A code head line at the top. Above the canvas, a strip of the net with this
// panel's part filled and the source of the numbers. Colours: blue is data and positive, red is negative, loss, nan and a
// failed check, yellow is the part in focus, greys are context, teal names logits.
// Part B turns the net into bricks that mirror torch.nn (Embedding, Flatten, Sequential).
// Reference numbers: panels/v6-s1.json (PANELDATA['s1']), made with PyTorch by scratchpad redo-s1/s1_data.py under the
// torch lock. It runs the given code and the answer of v06.py: a1 lossm [0.486, 0.504, 0.498, 0.496, 0.500],
// b5 12097 parameters, b6 loss 3.4983, b7 eval logits with no nan (training mode with 1 example: all nan).
// Own values: a1 lossm (5 numbers), b6 loss and Yb (1 and 32 numbers). The other steps define classes or set flags, so
// their source line shows the check count of the learner's run.
const S1_C = {B: '#58C4DD', Y: '#FFFF00', R: '#FC6255', W: '#FFFFFF', G: '#BBBBBB', D: '#888888', K: '#444444'};
const S1_D = PANELDATA['s1'] || {};
const S1_ITOS = ['.', ...'abcdefghijklmnopqrstuvwxyz'];
const S1_f = (v, d) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d === undefined ? 2 : d);
function S1_line(P, parts, x, y, fs, parent, anchor) {
  const t = P.text('', x, y, fs, S1_C.W, SP.MONO, anchor || 'start', parent);
  parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; });
  return t;
}
const S1_set = (t, parts) => { t.textContent = ''; parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; }); };
const S1_heads = (P, list) => list.map(parts => { const g = P.group(); S1_line(P, parts, -6.66, 3.45, 30, g); return g; });
const S1_rect = (P, x, top, w, h, a, parent) => P.el('rect', Object.assign({x, y: -top, width: Math.max(w, 0), height: Math.max(h, 0)}, a || {}), parent);
const S1_ln = (P, x1, y1, x2, y2, a, parent) => P.el('line', Object.assign({x1, y1: -y1, x2, y2: -y2, stroke: S1_C.D, 'stroke-width': 0.02}, a || {}), parent);
const S1_mv = (e, x, y) => { e.setAttribute('x', x); e.setAttribute('y', -y); };
const S1_path = pts => pts.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(3) + ' ' + (-p[1]).toFixed(3)).join('');
const S1_button = (P, label, f) => { const b = el('button', null, label); b.type = 'button'; b.addEventListener('click', f); P.bar.appendChild(b); return b; };
// the Mac run of this step when it ran without an error; its check count; one name's values; one name's shape
const S1_run = (n, id) => { const r = typeof RES !== 'undefined' && RES[n] && RES[n].steps && RES[n].steps[id]; return r && !r.error ? r : null; };
const S1_chk = (n, id) => { const r = S1_run(n, id); return r && r.checks && r.checks.length ? {p: r.checks.filter(c => c[1]).length, t: r.checks.length} : null; };
const S1_vals = (n, id, name) => S1_run(n, id) ? SP.vals(ownName(n, id, name)) : null;
const S1_shape = (n, id, name) => { if (!S1_run(n, id)) return null; const x = ownName(n, id, name), m = x && String(x[1]).match(/^tensor \(([\d, ]*)\)/); return m ? '(' + m[1].replace(/,\s*$/, '') + (m[1].split(',').filter(s => s.trim()).length === 1 ? ',' : '') + ')' : null; };
// the source line of a panel with no own numbers: the reference, or the check count of the learner's run
function S1_srcChk(src, n, id, ref, good) {
  const c = S1_chk(n, id);
  src.textContent = !c ? ref : 'your run: ' + c.p + ' of ' + c.t + ' checks pass' + (c.p === c.t && good ? good : '');
  src.setAttribute('fill', c && c.p < c.t ? S1_C.R : S1_C.G);
}
function S1_cycle(P, labels, start, f) {
  let i = start;
  const show = () => { b.textContent = labels[i]; b.setAttribute('aria-pressed', String(i !== start)); };
  const b = S1_button(P, labels[start], () => { i = (i + 1) % labels.length; show(); f(i); });
  return {b, to: j => { i = j; show(); }};
}
const S1_lit = (b, c, tc) => { b.r.setAttribute('stroke', c); b.t.setAttribute('fill', tc || c); };
const S1_b64 = s => { const b = atob(s || ''), out = new Array(b.length); for (let i = 0; i < b.length; i++) out[i] = b.charCodeAt(i) / 255; return out; };

// ---------- the 3b1b method, as panels/v4-q1.js: frame(k, mv, t), a plan of moves, SP.moves with holds ----------
// a piece that moves in beat b, move m, window w of that move: done, waiting, or at time t. mv = S1_REST is the end of the beat.
const S1_REST = 9, S1_A = (k, mv, t) => (b, m, w) => k > b ? 1 : k < b ? 0 : mv > m ? 1 : mv < m ? 0 : SP.part(w || [0, 1], t);
// plan: {beat: [[ms, move, hold?], ...]}. One line can unlock several beats, and the framework plays only the last: the first play starts at the first open beat not played yet.
function S1_plays(P, frame, plan, done) {
  let played = 0;
  const rest = () => { clearTimeout(P.timer); frame(P.at, S1_REST, 1); };
  const go = k => {
    if (!k) { played = 0; rest(); return; }
    let f = k;
    for (;;) { const b = P.bar.querySelector('button[data-k="' + (f - 1) + '"]'); if (f - 1 <= played || !b || b.dataset.state === 'lock') break; f--; }
    const list = [];
    for (let b = f; b <= k; b++) {
      list.push([1, () => P.press(b), 0], ...plan[b].map(([ms, m, hold]) => [ms, t => frame(b, m, t), hold]));
      if (b < k) list.push([1, () => frame(b, S1_REST, 1)]);
    }
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => { frame(k, S1_REST, 1); if (done) done(k); }]], 450);
  };
  return {rest, go};
}
// the strip above the canvas, and the source note in it: src.textContent and src.setAttribute('fill', red) as before
function S1_map(P, parts, now) {
  const s = SP.strip(P, parts, now), e = s.el.querySelector('.note');
  if (now === null) s.el.querySelectorAll('.dim').forEach(x => x.classList.remove('dim'));   // a container step: the whole net is in focus
  return {set textContent(x) { s.note(x); }, setAttribute(a, v) { if (a === 'fill') e.style.color = v === S1_C.R ? v : ''; }};
}
// the net of part B: now = the label of this step's layer, null = the whole net
const S1_netMap = (P, now) => S1_map(P, [['Embedding', 'learned'], ['Flatten', 'recipe'], ['Linear 1', 'learned'], ['BatchNorm1d', 'learned'], ['Tanh', 'recipe'], ['Linear 2', 'learned']], now);
const S1_head = (list, k, mv, t) => list.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
const S1_T = P => (s, x, y, fs, c, a, par) => P.text(s, x, y, Math.max(fs, 19), c, SP.SERIF, a || 'start', par);
const S1_num = (v, d) => { const a = Math.abs(v).toFixed(d === undefined ? 2 : d); return (v < 0 && +a !== 0 ? '−' : '') + a; };   // never −0.00
// an arrow, as his: a thin line and a small head
function S1_arrow(P, x1, y1, x2, y2, c, par, dash) {
  const g = P.el('g', {stroke: c, 'stroke-width': 0.03, fill: 'none'}, par), a = Math.atan2(y2 - y1, x2 - x1), h = 0.17, q = 0.45;
  const l = P.el('line', {x1, y1: -y1, x2, y2: -y2}, g); if (dash) l.setAttribute('stroke-dasharray', '0.09 0.07');
  P.el('path', {d: 'M' + (x2 - h * Math.cos(a - q)) + ' ' + -(y2 - h * Math.sin(a - q)) + 'L' + x2 + ' ' + -y2 + 'L' + (x2 - h * Math.cos(a + q)) + ' ' + -(y2 - h * Math.sin(a + q))}, g);
  return g;
}
const S1_ramp = (i, n) => { const a = [0x3A, 0x8E, 0xA8], b = [0xC4, 0xB6, 0x00], e = n > 1 ? i / (n - 1) : 0; return 'rgb(' + a.map((c, j) => Math.round(SP.mix(c, b[j], e))).join(',') + ')'; };   // bars: TEAL to YELLOW by row (gpt 005639)
// a brick, in his thin lines: the box and its name, in the serif
function S1_box(P, x, yc, w, h, name, fs, parent) {
  const g = P.el('g', {}, parent);
  const r = SP.rect(P, x, yc + h / 2, w, h, {rx: 0.06, fill: 'none', stroke: S1_C.D, 'stroke-width': 0.022}, g);
  const t = P.text(name, x + w / 2, yc, Math.max(fs || 24, 19), S1_C.G, SP.SERIF, 'middle', g);
  return {g, r, t, x, w, cx: x + w / 2, yc, h};
}
// a row of N cells cut down as Blocks 8: 8 cells, dots, the last. Local to its own g. set(val, m) colours them by value.
function S1_row(P, x, y, cw, ch, parent) {
  const g = P.el('g', {}, parent), cells = [...Array(9)].map((_, c) => SP.rect(P, x + (c < 8 ? c : 9) * cw, y + ch / 2, cw - 0.03, ch, {}, g));
  const dots = SP.hdots(P, x + 8.5 * cw - 0.015, y, g);
  return {g, cells, dots, right: x + 10 * cw - 0.03, set: (vals, m) => { const L = vals.length; cells.forEach((r, c) => r.setAttribute('fill', SP.vc(vals[c < 8 ? c : L - 1] || 0, m))); }};
}
// logits as his: a bracket column of signed numbers and a bar per row. ids: rows, null = dots. Bars from a thin axis, TEAL to YELLOW by row. Local x = 0 is the left bracket, y = 0 is row 0.
function S1_list(P, ids, o) {
  const M = SP.matrix(P, ids.map(v => v === null ? null : S1_ITOS[v]), [''], {parent: o.parent, pitch: o.pitch || 0.42, colw: o.colw || 1.1, fs: o.fs || 28, max: o.max || 3, fmt: v => SP.sgn(v, o.d === undefined ? 1 : o.d)});
  const bw = o.bw === undefined ? 1.2 : o.bw, ax = M.W + 0.2 + bw, n = ids.length, sc = o.scale || bw / 3;
  const bars = ids.map((v, r) => v === null ? null : SP.rect(P, ax, M.rowY(r) + 0.11, 0, 0.22, {fill: S1_ramp(r, n)}, M.rowG[r]));
  const axis = P.el('line', {x1: ax, x2: ax, y1: -M.top, y2: -M.bot, stroke: '#888888', 'stroke-width': 0.018}, M.g);
  const hotR = o.hot === undefined ? -1 : ids.indexOf(o.hot), box = hotR < 0 ? null : SP.box(P, [-0.62, M.rowY(hotR) + M.pitch / 2 - 0.01, ax + bw + 0.72, M.pitch - 0.02], M.g);
  const setV = (val, e) => { M.set((r, c) => val(ids[r]));
    ids.forEach((id, r) => { if (id === null) return; const w = Math.max(-bw, Math.min(bw, val(id) * sc)) * (e === undefined ? 1 : e); bars[r].setAttribute('x', ax + Math.min(0, w)); bars[r].setAttribute('width', Math.abs(w)); }); };
  return Object.assign(M, {setV, box, ids, axis, right: ax + bw});
}
// the rows a shortened list of 27 shows: the first ones, the rows it must keep, dots between, the last. Order kept (lead's call for b6, b7).
const S1_rows = (keep, first) => { const on = new Set([...Array(first === undefined ? 4 : first).keys(), ...keep, 26]), r = []; [...on].sort((a, b) => a - b).forEach((v, j, a) => { if (j && v !== a[j - 1] + 1) r.push(null); r.push(v); }); return r; };

// ---------- a1 · Average the losses in runs of 1000 (0:08:22) ----------
// Idea: a noisy list becomes a clear curve when you cut it into equal runs and average each run. view(-1, 1000) makes
// each run of neighbours a row; mean(1) averages each row.
// Quote: "this allows it to spread out some of the consecutive values into rows" (0:08:09).
// Picture: the noisy plot of lossi; it unfolds into 5 rows of 1000 (a ghost of the plot stays, M29); each row squeezes
// to its mean and flies back to its place; the 5 dots join into the smooth line. A second data set, a real training run
// of this net on the 200 names (lr 0.1, then 0.01 at step 3750), shows his point: the drop becomes visible.
// Moves: M29 (ghost), M28 (the run length redraws the line), M26 (view yellow in the code and the rows), M38.
STEPVIS['6:a1'] = n => {
  const C_ = S1_C, D = S1_D.a1 || {rand: {b: '', lo: 0, hi: 1}, train: {b: '', lo: 0, hi: 1}, rm: {}, tm: {}, lossm: []};
  const RUNS = [100, 500, 1000, 2500], SETS = [['rand', 'rm'], ['train', 'tm']];
  const P = stepPanel(['torch.tensor', '.view(-1, 1000)', '.mean(1)'], 'Change the run length or the data.', k => pl.go(k));
  P.zero = true;
  const T = S1_T(P), src = S1_map(P, [['model(Xb)', 'recipe'], ['loss', 'recipe'], ['lossi.append', 'recipe'], ['lossm', 'data'], ['plt.plot(lossm)', 'recipe']], 'lossm');
  let ri = 2, di = 0, own = null, ownSh = null;
  const R = () => RUNS[ri], NR = () => 5000 / R();
  const hd = [P.group(), P.group(), P.group(), P.group()];
  const hT = hd.map(g => S1_line(P, [], -6.66, 3.45, 30, g));
  const heads = () => {
    const v = '.view(-1, ' + R() + ')', sh = '  # (' + NR() + ', ' + R() + ')';
    S1_set(hT[0], [['lossi', C_.W]]);
    S1_set(hT[1], [['torch.tensor(lossi)', C_.Y], ['  # (5000,)', C_.D]]);
    S1_set(hT[2], [['torch.tensor(lossi)', C_.B], [v, C_.Y], [sh, C_.D]]);
    S1_set(hT[3], [['lossm = ', C_.W], ['torch.tensor(lossi)' + v, C_.B], ['.mean(1)', C_.Y], ['  # (' + NR() + ',)', C_.D]]);
  };
  const X0 = -5.55, X1 = 5.7, W = X1 - X0, PB = -2.3, PT = 2.6;
  // the axes, the ticks, the plot
  const axG = P.group();
  S1_ln(P, X0, PB, X1, PB, {stroke: C_.D, 'stroke-width': 0.022}, axG);
  S1_ln(P, X0, PB, X0, PT, {stroke: C_.D, 'stroke-width': 0.022}, axG);
  const tkG = P.group();
  const yT = [0, 1].map(i => T('', X0 - 0.14, PB + i * (PT - PB), 22, C_.G, 'end', tkG));
  const xT = [0, 2500, 5000].map(v => T(String(v), X0 + v / 5000 * W, PB - 0.28, 22, C_.G, 'middle', tkG));
  const axT = T('', X0, PT + 0.28, 26, C_.G, 'start', tkG);
  const ghost = P.el('path', {fill: 'none', stroke: C_.D, 'stroke-width': 0.9, 'vector-effect': 'non-scaling-stroke', opacity: 0});
  const rowsG = P.group();
  const line = P.el('path', {fill: 'none', stroke: C_.Y, 'stroke-width': 0.04});
  const dotsG = P.group();
  // the shape, in a brace: the length of the list under the axis, the rows at the right
  const brX = SP.brace(P, X0, PB - 0.52, X1, PB - 0.52, '', {fs: 28, depth: 0.14, gap: 0.2});
  const brY = SP.brace(P, X1 + 0.12, PB, X1 + 0.12, PT, '', {fs: 26, depth: 0.14, gap: 0.14, anchor: 'start'});
  let rows = [], dots = [], numT = [], labT = [], built = '';
  const yv = w => PB + w * (PT - PB);
  function build() {
    const key = di + ':' + ri; if (key === built) return; built = key;
    const S = D[SETS[di][0]], v = S1_b64(S.b);
    let gd = ''; for (let i = 0; i < v.length; i += 1) gd += (i ? 'L' : 'M') + (X0 + i / 5000 * W).toFixed(3) + ' ' + (-yv(v[i])).toFixed(3);
    ghost.setAttribute('d', gd);
    rowsG.textContent = ''; dotsG.textContent = '';
    const r = R(), nr = NR();
    rows = [...Array(nr)].map((_, j) => {
      let d = ''; for (let i = 0; i < r; i++) d += (i ? 'L' : 'M') + (i / (r - 1)).toFixed(4) + ' ' + (-v[j * r + i]).toFixed(3);
      return P.el('path', {d, fill: 'none', stroke: C_.D, 'stroke-width': 0.9, 'vector-effect': 'non-scaling-stroke'}, rowsG);
    });
    dots = [...Array(nr)].map(() => P.el('circle', {r: nr > 10 ? 0.05 : 0.08, fill: C_.Y}, dotsG));
    numT = [...Array(nr)].map(() => T('', 0, 0, 24, C_.Y, 'middle', dotsG));
    labT = [...Array(nr)].map((_, j) => T('row ' + j, X0 - 0.14, 0, 22, C_.G, 'end', rowsG));
    yT[0].textContent = S1_num(S.lo); yT[1].textContent = S1_num(S.hi);
    axT.textContent = di ? 'log10 loss' : 'lossi';
    heads();
  }
  const mine = () => !di && R() === 1000 && own && own.length === 5 ? own : null;
  // the mean of row j, as a fraction of the plot's height: the learner's own lossm when it fits this view
  const meanV = j => { const o = mine(); return o ? o[j] : ((D[SETS[di][1]] || {})[R()] || [])[j]; };
  const meanW = j => { const S = D[SETS[di][0]], m = meanV(j); return m === undefined ? 0.5 : (m - S.lo) / (S.hi - S.lo); };
  const place = (el, g) => el.setAttribute('transform', 'translate(' + g[0].toFixed(4) + ' ' + (-g[2]).toFixed(4) + ') scale(' + g[1].toFixed(5) + ' ' + g[3].toFixed(5) + ')');
  function frame(k, mv, t) {
    build();
    const at = S1_A(k, mv, t), r = R(), nr = NR(), BH = (PT - PB) / nr;
    S1_head(hd, k, mv, t);
    const e1 = at(1, 0), e2 = at(2, 0), q = at(3, 0), z = at(3, 1), dz = at(3, 2);
    rows.forEach((p, j) => {
      const Pl = [X0 + j * r / 5000 * W, r / 5000 * W, PB, PT - PB];
      const Fo = [X0, W, PT - (j + 1) * BH + 0.06 * BH, 0.82 * BH];
      const Qu = [X0, W, Fo[2] + meanW(j) * Fo[3], 0.001];   // not 0: a scale of 0 draws nothing
      const Zz = [Pl[0], Pl[1], yv(meanW(j)), 0.001];
      place(p, k < 2 ? Pl : k === 2 ? SP.mixG(Pl, Fo, e2) : q < 1 ? SP.mixG(Fo, Qu, q) : SP.mixG(Qu, Zz, z));
      p.setAttribute('stroke', k === 0 ? C_.D : k === 1 ? (e1 < 1 ? C_.D : C_.B) : S1_ramp(j, nr));
      p.setAttribute('stroke-width', k >= 3 && q >= 1 ? 2.5 : 0.9);
      p.setAttribute('stroke-opacity', k === 1 ? SP.mix(0.7, 1, e1) : 1);
      const lab = labT[j]; S1_mv(lab, X0 - 0.14, PT - (j + 0.5) * BH); SP.fade(lab, nr <= 10 ? (k === 2 ? at(2, 1) : k >= 3 ? 1 - z : 0) : 0);
    });
    SP.fade(ghost, k >= 2 ? 0.28 * (k === 2 ? e2 : 1) : 0);
    // the dots, then the smooth line; both stay
    const pts = rows.map((_, j) => [X0 + (j + 0.5) * r / 5000 * W, yv(meanW(j))]);
    dots.forEach((d, j) => { d.setAttribute('cx', pts[j][0]); d.setAttribute('cy', -pts[j][1]); SP.fade(d, k >= 3 ? dz : 0); });
    numT.forEach((x, j) => { const v = meanV(j); x.textContent = v === undefined ? '' : S1_num(v); S1_mv(x, pts[j][0], pts[j][1] + 0.3); SP.fade(x, k >= 3 && nr <= 10 ? dz : 0); });
    line.setAttribute('d', S1_path(pts)); SP.fade(line, k >= 3 ? dz : 0);
    SP.fade(tkG, k < 2 ? 1 : k === 2 ? 1 - e2 : z);
    // the braces
    brX.words.textContent = k === 0 ? 'list of 5000' : k === 1 ? 'tensor of 5000' : k === 2 ? r + ' per row' : nr + ' means';
    brX.words.setAttribute('fill', k ? C_.Y : SP.WHITE); brX.path.setAttribute('stroke', k ? C_.Y : SP.WHITE);
    SP.fade(brX.g, k === 2 ? at(2, 1) : k === 3 ? z : 1);
    brY.words.textContent = nr + ' rows'; SP.fade(brY.g, k === 2 ? at(2, 1) : k === 3 ? 1 - q : 0);
    // the source note
    const ok = own && own.length === 5 && D.lossm && own.every((v, j) => Math.abs(v - D.lossm[j]) < 1e-4);
    if (di) { src.textContent = 'reference: a training run of this net, 200 names'; src.setAttribute('fill', C_.G); }
    else if (ownSh === null) { src.textContent = 'reference: the given lossi, seed 42'; src.setAttribute('fill', C_.G); }
    else { src.textContent = ok ? 'your lossm ' + ownSh + ': the same as the reference' : 'your lossm ' + ownSh + (own && own.length === 5 ? ': other numbers than the reference' : ', not (5,)'); src.setAttribute('fill', ok ? C_.G : C_.R); }
  }
  function ownGet() { own = S1_vals(n, 'a1', 'lossm'); ownSh = S1_shape(n, 'a1', 'lossm'); }
  const pl = S1_plays(P, frame, {1: [[900, 0]], 2: [[1400, 0, 300], [400, 1]], 3: [[1000, 0], [1000, 1], [700, 2]]});
  S1_cycle(P, RUNS.map(v => 'run ' + v), 2, i => {
    ri = i; built = ''; P.press(3); pl.rest();
    P.say('view(-1, ' + R() + '): <em>' + NR() + ' rows</em> of ' + R() + ', so <em>' + NR() + ' points</em>' + (R() === 1000 ? '. The checks use 1000.' : ''));
  });
  S1_cycle(P, ['data: given lossi', 'data: a training run'], 0, i => {
    di = i; built = ''; P.press(3); pl.rest();
    P.say(i ? 'A real run, log10 of the loss. The drop at step 3750 is the learning-rate decay.' : 'The given lossi: random numbers. Their means sit near 0.5.');
  });
  ownGet(); P.press(0); frame(0, S1_REST, 1);
  LIVE_UPD.push(() => { ownGet(); pl.rest(); });
  return P.box;
};
UNLOCK['6:a1'] = {beats: [
  [/torch\s*\.\s*(tensor|as_tensor|Tensor|FloatTensor)\(\s*(lossi\b|\[\s*\w+\s+for\s+\w+\s+in\s+lossi\b)/],
  [/\.\s*(view|reshape|unflatten)\([^)\n]*\b1000\b/],
  [/\blossm\s*=.*(\.\s*mean\(|torch\s*\.\s*mean\()/]],
  show: ['torch.tensor(lossi)', '.view(-1, 1000)', 'lossm = torch.tensor(lossi).view(-1, 1000).mean(1)'], checks: [3, 2]};

// ---------- b1 · Embedding: a lookup table as a layer (0:10:40) ----------
// Idea: the table C becomes a layer. The layer holds the table as self.weight; calling it only indexes the table with
// the integers, so each integer plucks out its row.
// Quote: "that's an embedding table lookup just done with indexing" (0:09:58).
// Picture: the Embedding brick holds the 27 × 10 table (.weight). The check's IX, a 2 × 3 grid of integers, goes in;
// each integer lifts its row out of the table (a ghost stays, M01, M29) and the rows stack into a 2 × 3 × 10 block,
// kept as .out and returned.
// Moves: M01 (pluck a row and lift it), M26 (weight blue, [IX] yellow), M35 (the plucked row lights).
STEPVIS['6:b1'] = n => {
  const C_ = S1_C, WT = (S1_D.b1 || {}).w || [];
  const P = stepPanel(['self.weight', 'self.weight[IX]', 'return self.out'], 'Click an index, then a row of the table.', k => pl.go(k));
  P.zero = true;
  const tx = S1_T(P), src = S1_netMap(P, 'Embedding');
  const IX = [[1, 2, 3], [0, 5, 26]];
  let sel = [1, 1];
  const heads = S1_heads(P, [
    [['Embedding(27, 10)', C_.W]],
    [['self.weight = ', C_.W], ['torch.randn((num_embeddings, embedding_dim))', C_.B]],
    [['self.out = ', C_.W], ['self.weight', C_.B], ['[IX]', C_.Y]],
    [['return ', C_.W], ['self.out', C_.Y]]]);
  const BX0 = -4.8, BX1 = 4.95, BT = 3.0, BB = -3.2;
  const brick = SP.rect(P, BX0, BT, BX1 - BX0, BT - BB, {rx: 0.08, fill: 'none', stroke: C_.D, 'stroke-width': 0.025});
  const bT = tx('Embedding', BX1 - 0.15, BT - 0.24, 24, C_.G, 'end');
  // the table, .weight: 27 rows (one per character) × 10 columns, whole. It is centred, then slides left when the rows leave.
  const TT = 2.3, CS = 0.2, DX0 = -1.0, DX1 = -4.25, tbl = P.group();
  SP.rect(P, 0, TT, 10 * CS, 27 * CS, {fill: 'none', stroke: C_.D, 'stroke-width': 0.018}, tbl);
  const rowG = WT.map(() => P.el('g', {}, tbl));
  WT.forEach((row, i) => row.forEach((v, j) => SP.rect(P, j * CS, TT - i * CS, CS - 0.015, CS - 0.015, {fill: SP.vc(v, 2)}, rowG[i])));
  // the row letters that fit at the floor: the first, the rows IX names, the last; dots for the others
  const chT = S1_ITOS.map((c, i) => tx(c, -0.1, TT - (i + 0.5) * CS, 19, C_.G, 'end', tbl));
  const gapD = [...Array(8)].map(() => SP.vdots(P, 0, 0, tbl, C_.D));
  S1_ITOS.forEach((c, i) => { const r = S1_rect(P, -0.3, TT - i * CS, 10 * CS + 0.3, CS, {fill: 'transparent'}, tbl); r.dataset.row = i; r.style.cursor = 'pointer'; });
  const srcB = IX.flat().map(() => { const r = SP.box(P, [-0.02, TT, 10 * CS + 0.02, CS], tbl); r.style.pointerEvents = 'none'; return r; });
  const tbBr = P.el('g', {}, tbl);
  SP.brace(P, 10 * CS, TT + 0.06, 0, TT + 0.06, '10', {parent: tbBr, fs: 24, depth: 0.12, gap: 0.16});
  SP.brace(P, 10 * CS + 0.06, TT - 27 * CS, 10 * CS + 0.06, TT, '27', {parent: tbBr, fs: 24, depth: 0.12, gap: 0.12, anchor: 'start'});
  tx('.weight', 10 * CS + 0.32, TT - 13.5 * CS + 0.36, 26, C_.B, 'start', tbBr);
  // IX: the 2 × 3 integers, left of the brick. Each cell shows its integer and its character.
  const IXX = -6.85, IXT = 1.1, IS = 0.6, IH = 0.68;
  tx('IX', IXX, IXT + 0.26, 26, SP.WHITE);
  const ixC = IX.map((row, i) => row.map((v, j) => {
    const r = S1_rect(P, IXX + j * IS, IXT - i * IH, IS - 0.05, IH - 0.05, {fill: '#000', stroke: C_.D, 'stroke-width': 0.02});
    r.dataset.ix = i + ',' + j; r.style.cursor = 'pointer'; return r;
  }));
  const ixT = IX.map((row, i) => row.map((v, j) => { const t = tx('', IXX + j * IS + 0.275, IXT - i * IH - 0.19, 24, SP.WHITE, 'middle'); t.style.pointerEvents = 'none'; return t; }));
  const ixc = IX.map((row, i) => row.map((v, j) => { const t = tx('', IXX + j * IS + 0.275, IXT - i * IH - 0.45, 19, C_.G, 'middle'); t.style.pointerEvents = 'none'; return t; }));
  SP.brace(P, IXX, IXT - 2 * IH - 0.03, IXX + 3 * IS - 0.05, IXT - 2 * IH - 0.03, '2 × 3', {fs: 24, depth: 0.12, gap: 0.16});
  S1_ln(P, IXX + 3 * IS - 0.05, IXT - IH, BX0, IXT - IH, {stroke: C_.D});
  // .out: the 6 rows, as 2 examples of 3 bars of 10
  const OX = 0.75, OC = 0.3, otop = (i, j) => 1.75 - i * 2.05 - j * 0.42;
  const fly = IX.flat().map(() => { const g = P.group(); const rs = [...Array(10)].map((_, c) => S1_rect(P, c, 0, 0.9, 0.9, {}, g)); return {g, rs}; });
  const lab = IX.flat().map((_, m) => tx('', OX - 0.12, otop(Math.floor(m / 3), m % 3) - 0.15, 19, C_.G, 'end'));
  const outBr = P.group();
  SP.brace(P, OX + 3, otop(0, 0) + 0.12, OX, otop(0, 0) + 0.12, '10', {parent: outBr, fs: 24, depth: 0.12, gap: 0.16});
  SP.brace(P, OX + 3.14, otop(1, 2) - OC, OX + 3.14, otop(0, 0), '2 × 3', {parent: outBr, fs: 24, depth: 0.12, gap: 0.12, anchor: 'start'});
  const oT = tx('self.out', OX + 1.5, 2.55, 28, C_.Y, 'middle');
  const box = SP.drawBox(P, [OX - 0.06, otop(0, 0) + 0.06, 3.12, otop(0, 0) - otop(1, 2) + OC + 0.12]);
  // return: a short arrow out of the brick
  const arr = P.group();
  S1_arrow(P, BX1, 0.15, BX1 + 1.0, 0.15, C_.Y, arr);
  tx('return', BX1 + 0.5, 0.42, 22, C_.Y, 'middle', arr);
  tx('(2, 3, 10)', BX1 + 0.5, -0.13, 19, C_.G, 'middle', arr);
  function frame(k, mv, t) {
    const at = S1_A(k, mv, t), dx = SP.mix(DX0, DX1, at(2, 0)), used = new Set(IX.flat()), dim = at(2, 2);
    S1_head(heads, k, mv, t);
    SP.to(tbl, dx, 0);
    // the table fills in, row by row, in beat 1; after the rows left, the others dim
    rowG.forEach((g, i) => SP.fade(g, at(1, 0, [0.02 + 0.6 * i / 27, 0.3 + 0.6 * i / 27]) * (used.has(i) ? 1 : SP.mix(1, 0.4, dim))));
    const named = [...new Set([0, ...used, 26])].sort((a, b) => a - b), lo = at(1, 1);
    chT.forEach((x, i) => SP.fade(x, named.includes(i) ? lo : 0));
    gapD.forEach(g => SP.fade(g, 0));
    let d = 0; named.forEach((v, j) => { const w = named[j + 1]; if (w !== undefined && w - v >= 3) { SP.to(gapD[d], -0.16, TT - ((v + w) / 2 + 0.5) * CS); SP.fade(gapD[d], lo); d++; } });
    SP.fade(tbBr, lo);
    IX.forEach((row, i) => row.forEach((v, j) => {
      ixT[i][j].textContent = v; ixc[i][j].textContent = S1_ITOS[v];
      ixC[i][j].setAttribute('stroke', sel[0] === i && sel[1] === j ? C_.Y : C_.D);
    }));
    // beat 2: each integer lifts its row out of the table into .out; the source row keeps its box
    IX.flat().forEach((v, m) => {
      const i = Math.floor(m / 3), j = m % 3, e = k > 2 ? 1 : k < 2 ? 0 : mv > 1 ? 1 : mv < 1 ? 0 : SP.part([0.02 + m * 0.14, 0.02 + m * 0.14 + 0.26], t);
      const g = SP.mixG([dx, TT - v * CS, CS], [OX, otop(i, j), OC], e);
      fly[m].g.setAttribute('transform', 'translate(' + g[0].toFixed(3) + ' ' + (-g[1]).toFixed(3) + ') scale(' + g[2].toFixed(4) + ')');
      fly[m].rs.forEach((r, c) => r.setAttribute('fill', SP.vc((WT[v] || [])[c] || 0, 2)));
      SP.fade(fly[m].g, k >= 2 && e > 0 ? 1 : 0);
      srcB[m].setAttribute('y', -(TT - v * CS)); SP.fade(srcB[m], k >= 2 && e > 0 ? 1 : 0);
      lab[m].textContent = 'IX[' + i + ', ' + j + '] = ' + v; SP.fade(lab[m], e);
    });
    SP.fade(outBr, dim);
    box.set(at(3, 0)); SP.fade(oT, at(3, 0));
    SP.fade(arr, at(3, 1));
    S1_lit({r: brick, t: bT}, k >= 3 ? C_.Y : C_.D, k >= 3 ? C_.Y : C_.G);
    S1_srcChk(src, n, 'b1', 'reference: the table of the check, seed 1', ': the same as F.embedding');
  }
  const pl = S1_plays(P, frame, {1: [[1300, 0, 250], [400, 1]], 2: [[700, 0, 300], [2400, 1, 300], [500, 2]], 3: [[800, 0, 250], [500, 1]]},
    k => { if (k === 3) P.say('<code>self.out</code> keeps the result for later. The same layer exists as <code>nn.Embedding</code>.'); });
  P.svg.addEventListener('click', e => {
    const d = e.target.dataset || {};
    if (d.ix) { sel = d.ix.split(',').map(Number); pl.rest(); P.say('IX[' + sel.join(', ') + '] = ' + IX[sel[0]][sel[1]] + '. Now click a row of the table.'); return; }
    if (d.row !== undefined) {
      const v = +d.row; IX[sel[0]][sel[1]] = v;
      if (P.at === 2) P.tween(1200, t => t < 1 ? frame(2, 1, t) : frame(2, S1_REST, 1)); else pl.rest();
      P.say('IX[' + sel.join(', ') + '] = <em>' + v + '</em>: row ' + v + " ('" + S1_ITOS[v] + "') of the weight" + (P.at >= 2 ? '' : '. Click step 2 to pluck it.'));
    }
  });
  P.press(0); frame(0, S1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['6:b1'] = {beats: [
  [/\bself\s*\.\s*weight\s*=\s*(torch\s*\.\s*(randn|rand|empty|normal)\(|torch\s*\.\s*nn\s*\.\s*Parameter\()/],
  [/\bself\s*\.\s*out\s*=\s*(self\s*\.\s*weight\s*\[\s*IX\b|(F|torch\s*\.\s*nn\s*\.\s*functional)\s*\.\s*embedding\(\s*IX\s*,\s*self\s*\.\s*weight)/],
  [/^return\s+self\s*\.\s*out\b/m]],
  show: ['self.weight = torch.randn((num_embeddings, embedding_dim))', 'self.out = self.weight[IX]', 'return self.out'], checks: [1, 2, 3]};

// ---------- b2 · Flatten: one row per example (0:10:40) ----------
// Idea: Flatten lays the character vectors of each example side by side in one long row. It keeps the batch dimension
// and stretches the rest, with no copy: only the view changes.
// Quote: "except it's free because viewing is very cheap" (0:10:16).
// Picture: the check's x = arange(120).view(4, 3, 10): each example a stack of 3 bars of 10; the bars slide into one row
// of 30 (a ghost of the stack stays, M29). Example 1 (30 to 59) is lit (M35, M37). Under it the 120 numbers in memory,
// which never move.
// Moves: M29 (ghost), M35 (one example lit), M28 (context 3 or 8: the row grows to 80), M26 (x.shape[0] blue, -1 yellow).
STEPVIS['6:b2'] = n => {
  const C_ = S1_C, CC = ['#58C4DD', '#5CD0B3', '#9A72AC', '#83C167', '#F0AC5F', '#C55F73', '#9CDCEB', '#CCCCCC'];
  const P = stepPanel(['x.view(x.shape[0], -1)', 'return self.out'], 'Change the context length.', k => pl.go(k));
  P.zero = true;
  const tx = S1_T(P), src = S1_netMap(P, 'Flatten');
  let T = 3;
  const hd = [P.group(), P.group(), P.group()], hT = hd.map(g => S1_line(P, [], -6.66, 3.45, 30, g));
  const heads = () => {
    S1_set(hT[0], [['x', C_.W], ['  # (4, ' + T + ', 10)', C_.D]]);
    S1_set(hT[1], [['self.out = x.view(', C_.W], ['x.shape[0]', C_.B], [', ', C_.W], ['-1', C_.Y], [')', C_.W], ['  # (4, ' + 10 * T + ')', C_.D]]);
    S1_set(hT[2], [['return ', C_.W], ['self.out', C_.Y]]);
  };
  const SX = -5.55, TOP = [2.2, 1.05, -0.1, -1.25], FX = -0.5, FW = 6.8, RH = 0.32;
  const br = S1_box(P, -2.15, 0.6, 1.25, 3.9, 'Flatten', 22);
  const ghostG = P.group(), barG = P.group(), numG = P.group(), memG = P.group();
  const outBox = SP.drawBox(P, [FX - 0.08, TOP[0] + 0.08, FW + 0.16, TOP[0] - TOP[3] + RH + 0.16]);
  let bars = [], nums = [], fnum = [], brL = null, brO = null, builtT = 0;
  const ch = () => T === 3 ? 0.24 : 0.11, cwS = 0.2, cwF = () => FW / (10 * T);
  function build() {
    if (builtT === T) return; builtT = T;
    [ghostG, barG, numG, memG].forEach(g => { g.textContent = ''; });
    bars = [];
    for (let i = 0; i < 4; i++) for (let j = 0; j < T; j++) {
      const op = i === 1 ? 1 : 0.6;
      const gg = P.el('g', {opacity: i === 1 ? 1 : 0.6}, ghostG); S1_rect(P, SX, TOP[i] - j * ch(), 10 * cwS - 0.02, ch() - 0.02, {fill: CC[j], 'fill-opacity': 0.3, stroke: CC[j], 'stroke-opacity': 0.5, 'stroke-width': 0.015}, gg);
      const g = P.el('g', {opacity: op}, barG);
      for (let c = 0; c < 10; c++) S1_rect(P, c, 0, 0.88, 0.85, {fill: CC[j], 'fill-opacity': 0.35 + 0.65 * c / 9}, g);
      bars.push({g, i, j});
    }
    // the shape of x, in braces round the stacks
    const sb = TOP[3] - T * ch();
    SP.brace(P, SX + 2, TOP[0] + 0.08, SX, TOP[0] + 0.08, '10 numbers', {parent: numG, fs: 24, depth: 0.14, gap: 0.2});
    SP.brace(P, SX - 0.08, TOP[0], SX - 0.08, sb, '4', {parent: numG, fs: 26, depth: 0.14, gap: 0.14, anchor: 'end'});
    SP.brace(P, SX + 2.04, TOP[0] - T * ch(), SX + 2.04, TOP[0], T + ' chars', {parent: numG, fs: 24, depth: 0.1, gap: 0.12, anchor: 'start'});
    // example 1: the first number of each bar, beside the stack and over the row
    nums = T === 3 ? [0, 1, 2].map(j => tx(String(10 * T + 10 * j), SX + 10 * cwS + 0.1, TOP[1] - j * ch() - ch() / 2, 19, CC[j], 'start', numG)) : [];
    fnum = [...Array(T)].map((_, j) => tx(String(10 * T + 10 * j), FX + j * 10 * cwF(), TOP[1] + 0.17, 19, CC[j], 'start', numG));
    fnum.push(tx(String(20 * T - 1), FX + FW, TOP[1] + 0.17, 19, C_.G, 'end', numG));
    // the shape of the result
    brO = SP.brace(P, FX + FW, TOP[0] + 0.15, FX, TOP[0] + 0.15, '', {parent: numG, fs: 24, depth: 0.14, gap: 0.2});
    brL = SP.brace(P, FX + FW + 0.15, TOP[3] - RH, FX + FW + 0.15, TOP[0], '4', {parent: numG, fs: 26, depth: 0.14, gap: 0.14, anchor: 'start'});
    // memory: 8 cells, dots, the last, and a brace with the count. Each cell shows its number
    const N = 40 * T, MW = 0.62, MX = -3.1, MY = -2.45, MH = 0.38, last = N - 1;
    [0, 1, 2, 3, 4, 5, 6, 7, last].forEach((v, q) => {
      const x = MX + (q < 8 ? q : 9) * MW;
      S1_rect(P, x, MY + MH / 2, MW - 0.04, MH, {fill: q < 8 ? CC[0] : CC[T - 1], 'fill-opacity': 0.25, stroke: q < 8 ? CC[0] : CC[T - 1], 'stroke-width': 0.012}, memG);
      tx(String(v), x + (MW - 0.04) / 2, MY, 19, SP.WHITE, 'middle', memG);
    });
    SP.hdots(P, MX + 8.5 * MW - 0.02, MY, memG);
    tx('memory', MX - 0.15, MY, 24, C_.G, 'end', memG);
    SP.brace(P, MX, MY - 0.27, MX + 10 * MW - 0.04, MY - 0.27, 'same ' + N + ' numbers, no copy', {parent: memG, fs: 24, depth: 0.14, gap: 0.2});
    heads();
  }
  function frame(k, mv, t) {
    build();
    const at = S1_A(k, mv, t), slide = at(1, 0), lab = at(1, 1);
    S1_head(hd, k, mv, t);
    bars.forEach(b => {
      const e = k > 1 ? 1 : k < 1 ? 0 : mv > 0 ? 1 : SP.part([0.02 + 0.5 * b.j / T, 0.45 + 0.5 * b.j / T], t);
      const A = [SX, TOP[b.i] - b.j * ch(), cwS, ch()], B = [FX + b.j * 10 * cwF(), TOP[b.i], cwF(), RH], g = SP.mixG(A, B, e);
      b.g.setAttribute('transform', 'translate(' + g[0].toFixed(3) + ' ' + (-g[1]).toFixed(3) + ') scale(' + g[2].toFixed(4) + ' ' + g[3].toFixed(4) + ')');
    });
    SP.fade(ghostG, k >= 1 ? at(1, 0, [0, 0.3]) : 0);
    nums.forEach(x => SP.fade(x, 1 - at(1, 0, [0, 0.2])));
    fnum.forEach(x => SP.fade(x, lab));
    brO.words.textContent = (k >= 2 ? 'self.out: ' : '') + 10 * T + ' numbers';
    [brO.words].forEach(x => x.setAttribute('fill', k >= 2 ? C_.Y : SP.WHITE)); brO.path.setAttribute('stroke', k >= 2 ? C_.Y : SP.WHITE);
    SP.fade(brO.g, lab); SP.fade(brL.g, lab);
    S1_lit(br, k === 1 ? C_.Y : C_.D, k === 1 ? C_.Y : C_.G);
    outBox.set(at(2, 0));
    S1_srcChk(src, n, 'b2', 'reference: x = arange(' + 40 * T + ').view(4, ' + T + ', 10)', ': (4, 30)');
  }
  const pl = S1_plays(P, frame, {1: [[1500, 0, 300], [500, 1]], 2: [[800, 0]]}, k => { if (k === 2) P.say('The bars never left memory: only the view changed. The same layer exists as <code>nn.Flatten</code>.'); });
  S1_cycle(P, ['context 3', 'context 8'], 0, i => {
    T = i ? 8 : 3; P.press(Math.max(P.at, 1)); pl.rest();
    P.say('x (4, ' + T + ', 10) becomes <em>(4, ' + 10 * T + ')</em>' + (T === 3 ? '. The checks use 3.' : ': 8 characters in one row, as in part C.'));
  });
  P.press(0); frame(0, S1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['6:b2'] = {beats: [
  [/\bself\s*\.\s*out\s*=\s*(x\s*\.\s*(view|reshape)\(\s*(x\s*\.\s*(shape\s*\[\s*0\s*\]|size\(\s*0\s*\)|size\(\s*\)\s*\[\s*0\s*\])|len\(\s*x\s*\))\s*,|x\s*\.\s*flatten\(\s*(start_dim\s*=\s*)?1\s*\)|torch\s*\.\s*flatten\(\s*x\s*,\s*(start_dim\s*=\s*)?1\s*\))/],
  [/^return\s+self\s*\.\s*out\b/m]],
  show: ['self.out = x.view(x.shape[0], -1)', 'return self.out'], checks: [1, 1]};

// ---------- b3 · Sequential: call the layers in order (0:13:23) ----------
// Idea: a container holds a list of layers and passes the input through them in order. The output of one layer is the
// input of the next. The container is a layer itself.
// Quote: "just passes a given input through all the layers sequentially" (0:13:23).
// Picture: the check's Sequential brick with Linear(30, 20), Tanh, Linear(20, 27) inside, the shape between bricks.
// A pointer visits the bricks; then a yellow pulse carries x through them and row 0 of each output appears under it
// (M24); the last output is kept as .out and returned. A button swaps the first two bricks: same shape, other numbers.
// Moves: M24 (yellow wave), M32 (play both orders and compare), M35 (one brick lit), M22 (a cell's colour is its number).
STEPVIS['6:b3'] = n => {
  const C_ = S1_C, D = S1_D.b3 || {A: [[], [], [], []], B: [[], [], [], []]};
  const P = stepPanel(['for layer in self.layers', 'x = layer(x)', 'return self.out'], 'Swap the first two layers.', k => pl.go(k));
  P.zero = true;
  const tx = S1_T(P), src = S1_netMap(P, null);
  let sw = false;
  const heads = S1_heads(P, [
    [['Sequential([Linear(30, 20), Tanh(), Linear(20, 27)])', C_.W]],
    [['for layer in self.layers:', C_.Y]],
    [['x = layer(x)', C_.Y]],
    [['self.out = x', C_.Y], ['  then  ', C_.D], ['return self.out', C_.Y]]]);
  const CX0 = -5.0, CX1 = 5.0, CT = 2.9, CB = 0.65, YC = 1.4;
  const cont = SP.rect(P, CX0, CT, CX1 - CX0, CT - CB, {rx: 0.08, fill: 'none', stroke: C_.D, 'stroke-width': 0.025});
  const cT = tx('Sequential', CX0 + 0.15, CT - 0.24, 24, C_.G);
  const BW = 2.3, BXS = [-4.6, -1.15, 2.3];
  const bricks = BXS.map(x => S1_box(P, x, YC, BW, 0.6, '', 24));
  const tagX = [-5.85, -1.725, 1.725, 5.85];
  const tags = tagX.map(x => tx('', x, YC, 22, C_.G, 'middle'));
  const ptr = P.el('path', {d: 'M-0.12 -0.18L0.12 -0.18L0 0Z', fill: C_.Y});
  const pulse = P.el('circle', {r: 0.1, fill: C_.Y, cy: -YC});
  const outA = P.group();
  S1_arrow(P, CX1 + 0.05, YC - 0.48, CX1 + 1.05, YC - 0.48, C_.Y, outA);
  tx('.out', CX1 + 0.55, YC - 0.78, 24, C_.Y, 'middle', outA);
  // row 0 of x and of each layer's output, cut down: 8 cells, dots, the last, and a brace with the count
  const RX = -2.75, CW = 0.55, RY = [0.05, -0.72, -1.49, -2.26], RHt = 0.5;
  const rows = RY.map(y => {
    const g = P.group(), r = S1_row(P, RX, y, CW, RHt, g), lab = tx('', RX - 0.15, y, 24, C_.G, 'end', g);
    const br = SP.brace(P, r.right + 0.06, y - 0.25, r.right + 0.06, y + 0.25, '', {parent: g, fs: 26, depth: 0.1, gap: 0.12, anchor: 'start'});
    return {g, r, lab, br};
  });
  const outBox = SP.box(P, [RX - 0.07, RY[3] + 0.32, rows[3].r.right - RX + 0.14, 0.64]);
  const ghostG = P.group(), ghostR = S1_row(P, RX, -3.03, CW, RHt, ghostG);
  tx('first order', RX - 0.15, -3.03, 24, C_.G, 'end', ghostG);
  tx('≠', ghostR.right + 0.15, -3.03, 28, C_.R, 'start', ghostG);
  const order = () => sw ? ['Tanh()', 'Linear(30, 20)', 'Linear(20, 27)'] : ['Linear(30, 20)', 'Tanh()', 'Linear(20, 27)'];
  const shapes = () => sw ? ['(4, 30)', '(4, 30)', '(4, 20)', '(4, 27)'] : ['(4, 30)', '(4, 20)', '(4, 20)', '(4, 27)'];
  function frame(k, mv, t) {
    const at = S1_A(k, mv, t), V = sw ? D.B : D.A, names = order(), sh = shapes(), walk = mv < 3;
    S1_head(heads, k, mv, t);
    // beat 1: the pointer visits each brick, with a hold on each; beat 2: the pulse carries x through them, one brick per move
    const vis = k === 1 && walk ? mv : -1;
    const px = k === 2 && walk ? SP.mix(tagX[mv], tagX[mv + 1], SP.part([0, 1], t)) : null;
    bricks.forEach((b, i) => {
      b.t.textContent = names[i];
      const on = vis === i || (px !== null && px >= BXS[i] && px <= BXS[i] + BW) || (k === 1 && !walk);
      S1_lit(b, on ? C_.Y : k >= 1 ? C_.B : C_.D, on ? C_.Y : names[i][0] === 'L' ? C_.B : C_.G);
    });
    SP.to(ptr, vis >= 0 ? BXS[vis] + BW / 2 : 0, YC + 0.32); SP.fade(ptr, vis >= 0 ? 1 : 0);
    pulse.setAttribute('cx', px === null ? 0 : px); SP.fade(pulse, px === null ? 0 : 1);
    const lit = k === 2 && walk && t > 0.55 ? mv + 1 : -1;
    tags.forEach((x, i) => { x.textContent = sh[i]; x.setAttribute('fill', i === lit ? C_.Y : C_.G); });
    // the rows: x first, then each output as the pulse passes its brick; all stay
    rows.forEach((R, r) => {
      const vals = V[r] || [], show = r === 0 ? 1 : at(2, r - 1, [0.55, 1]);
      R.lab.textContent = r === 0 ? 'x[0]' : names[r - 1].replace(/\(.*/, '');
      R.br.words.textContent = sh[r].replace(/^\(4, /, '').replace(')', '');
      R.r.set(vals, r === 2 && !sw || r === 1 && sw ? 1 : 1.5);
      SP.fade(R.g, show);
    });
    SP.fade(outBox, at(3, 0));
    // the other order, when the bricks are swapped
    if (sw) ghostR.set(D.A[3] || [], 1.5);
    SP.fade(ghostG, sw ? 0.6 : 0);
    S1_lit({r: cont, t: cT}, k >= 3 ? C_.Y : C_.D, k >= 3 ? C_.Y : C_.G);
    SP.fade(outA, at(3, 1));
    S1_srcChk(src, n, 'b3', 'reference: the 3 layers of the check, seed 1', ': the same as by hand');
  }
  const pl = S1_plays(P, frame, {1: [[500, 0], [500, 1], [500, 2]], 2: [[700, 0, 250], [700, 1, 250], [700, 2]], 3: [[500, 0, 250], [500, 1]]},
    k => { if (k === 2) P.say('The output of one layer is the input of the next.'); if (k === 3) P.say('The container is a layer too. The same layer exists as <code>nn.Sequential</code>.'); });
  S1_cycle(P, ['Linear, Tanh, Linear', 'Tanh, Linear, Linear'], 0, i => {
    sw = !!i; P.press(Math.max(P.at, 2)); pl.rest();
    P.say(sw ? 'Tanh first: the output is still <em>(4, 27)</em>, but its numbers are not the same.' : 'The order of the check: Linear, Tanh, Linear.');
  });
  P.press(0); frame(0, S1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
const S1_REDUCE = /reduce\(\s*lambda\s+\w+\s*,\s*\w+\s*:\s*\w+\s*\(\s*\w+\s*\)\s*,\s*self\s*\.\s*layers/;
UNLOCK['6:b3'] = {beats: [
  [/^for\s+\w+\s+in\s+(self\s*\.\s*layers\s*(\[[^\]\n]*\])?|range\(\s*len\(\s*self\s*\.\s*layers\s*\)\s*\))\s*:/m, S1_REDUCE],
  [/^x\s*=\s*(\w+\s*\(\s*x\s*\)|self\s*\.\s*layers\s*\[\s*\w+\s*\]\s*\(\s*x\s*\)|\w+\s*\.\s*__call__\(\s*x\s*\))/m, /^for\s+\w+\s+in\s+self\s*\.\s*layers\s*:\s*x\s*=\s*\w+\s*\(\s*x\s*\)/m, S1_REDUCE],
  [/^self\s*\.\s*out\s*=\s*x\b/m]],
  show: ['for layer in self.layers:', 'x = layer(x)', 'self.out = x'], checks: [3, 2]};

// ---------- b4 · Sequential: all the parameters in one list (0:13:43) ----------
// Idea: the container holds no weights itself. It asks each layer for its parameters and joins the answers into one
// flat list, so the optimiser sees one list.
// Quote: "it's just all the parameters of the child modules" (0:13:45).
// Picture: the 3 bricks of the check, each with its tensors as chips (Tanh has none). The first for lights one brick at a
// time (M35); the second for drops each chip into one tray; the tray holds 4 tensors. A button shows the list without the
// second for: a list of 3 lists, which the check refuses.
// Moves: M35 (dim the rest), M32 (with and without the second for), M26 (each for has its colour in the code and picture).
STEPVIS['6:b4'] = n => {
  const C_ = S1_C, PK = '#D147BD';
  const P = stepPanel(['for layer in self.layers', 'for p in layer.parameters()', '4 tensors'], 'Show the list without the second for.', k => pl.go(k));
  P.zero = true;
  const tx = S1_T(P), src = S1_netMap(P, null);
  let nest = false;
  const heads = S1_heads(P, [
    [['Sequential([Linear(30, 20), Tanh(), Linear(20, 27)])', C_.W]],
    [['[p ', C_.D], ['for layer in self.layers', C_.B], [' for p in layer.parameters()]', C_.D]],
    [['[p for layer in self.layers ', C_.D], ['for p in layer.parameters()', C_.Y], [']', C_.D]],
    [['return ', C_.W], ['[p for layer in self.layers for p in layer.parameters()]', C_.Y]]]);
  const CX0 = -5.5, CX1 = 5.5, CT = 3.0, CB = 0.55, YC = 2.1;
  SP.rect(P, CX0, CT, CX1 - CX0, CT - CB, {rx: 0.08, fill: 'none', stroke: C_.D, 'stroke-width': 0.025});
  tx('Sequential', CX0 + 0.15, CT - 0.24, 24, C_.G);
  tx('.parameters()', CX1 - 0.15, CT - 0.24, 24, C_.G, 'end');
  const BW = 2.7, BXS = [-4.95, -1.35, 2.25], NAMES = ['Linear(30, 20)', 'Tanh()', 'Linear(20, 27)'];
  const bricks = BXS.map((x, i) => S1_box(P, x, YC, BW, 0.5, NAMES[i], 24));
  const none = tx('[ ]', BXS[1] + BW / 2, 1.35, 24, C_.G, 'middle');
  // the chips: [brick, label, numbers]. Each stays at its brick, dimmed, when its copy flies (spec 8.5).
  const CH = [[0, 'weight 30 × 20', 600], [0, 'bias 20', 20], [2, 'weight 20 × 27', 540], [2, 'bias 27', 27]];
  const CWd = 2.2, CHt = 0.38, home = m => [BXS[CH[m][0]] + (BW - CWd) / 2, 1.62 - (m % 2) * 0.46];
  const chip = (s, m, par) => { const g = P.el('g', {}, par), c = m % 2 ? PK : C_.B; SP.rect(P, 0, 0, CWd, CHt, {rx: 0.05, fill: 'none', stroke: c, 'stroke-width': 0.02}, g); tx(s, CWd / 2, -CHt / 2, 22, c, 'middle', g); return g; };
  const stay = CH.map(([b, s], m) => { const g = chip(s, m); const p = home(m); SP.to(g, p[0], p[1]); return g; });
  const chips = CH.map(([b, s], m) => chip(s, m));
  // the tray: one flat list, or (nest) a list of 3 lists
  const TY = -0.5, TX0 = -6.05, TW = 12.1;
  const trayT = tx('', TX0, TY + 0.3, 24, C_.G);
  const tray = SP.rect(P, TX0, TY, TW, 0.72, {rx: 0.08, fill: 'none', stroke: C_.D, 'stroke-width': 0.025});
  const LIST = [-5.75, -0.85, -0.05], slot = m => nest ? [LIST[CH[m][0]] + 0.1 + (m % 2) * (CWd + 0.1), TY - 0.17] : [TX0 + 0.22 + m * (CWd + 0.8), TY - 0.17];
  const subs = [0, 1, 2].map(b => SP.rect(P, LIST[b], TY - 0.08, b === 1 ? 0.7 : 2 * CWd + 0.3, 0.56, {rx: 0.06, fill: 'none', stroke: C_.R, 'stroke-width': 0.02, opacity: 0}));
  const subT = tx('[ ]', LIST[1] + 0.35, TY - 0.36, 24, C_.R, 'middle');
  const cntT = tx('', -5.0, -2.0, 44, C_.Y, 'start');
  const subC = tx('', -5.0, -2.75, 26, C_.G, 'start');
  function frame(k, mv, t) {
    const at = S1_A(k, mv, t), walk = (k === 1 || k === 2) && mv < 3 ? mv : -1;
    S1_head(heads, k, mv, t);
    // beat 1 lights one brick at a time; beat 2 lights a brick while its copies fly
    bricks.forEach((b, i) => S1_lit(b, walk === i ? C_.Y : C_.D, walk === i ? C_.Y : i === 1 ? C_.G : C_.B));
    none.setAttribute('fill', walk === 1 ? C_.Y : C_.G);
    chips.forEach((g, m) => {
      const b = CH[m][0], e = at(2, b, m % 2 ? [0.3, 1] : [0, 0.7]), p = SP.mixG(home(m), slot(m), e);
      SP.to(g, p[0].toFixed(3), p[1].toFixed(3));
      SP.fade(g, k === 1 && walk >= 0 && walk !== b ? 0.35 : 1);
      SP.fade(stay[m], e > 0 ? 0.45 : k === 1 && walk >= 0 && walk !== b ? 0.35 : 1);
    });
    subs.forEach(r => SP.fade(r, nest && k >= 2 ? 1 : 0)); SP.fade(subT, nest && k >= 2 ? 1 : 0);
    trayT.textContent = nest ? '[layer.parameters() for layer in self.layers]' : 'self.parameters()';
    trayT.setAttribute('fill', nest ? C_.R : C_.G);
    tray.setAttribute('stroke', k >= 3 ? (nest ? C_.R : C_.Y) : C_.D);
    cntT.textContent = nest ? '3 items: lists, not tensors' : '4 tensors, 1187 numbers';
    cntT.setAttribute('fill', nest ? C_.R : C_.Y); SP.fade(cntT, at(3, 0));
    subC.textContent = nest ? 'the check wants 4 tensors' : '600 + 20 + 540 + 27'; SP.fade(subC, at(3, 1));
    S1_srcChk(src, n, 'b4', 'reference: the 3 layers of the check', ': the real tensors, in order');
  }
  const pl = S1_plays(P, frame, {1: [[450, 0], [450, 1], [450, 2]], 2: [[800, 0, 250], [350, 1, 250], [800, 2]], 3: [[600, 0, 250], [400, 1]]});
  S1_cycle(P, ['one flat list', 'without the 2nd for'], 0, i => {
    nest = !!i; P.press(Math.max(P.at, 3)); pl.rest();
    P.say(nest ? 'Without <code>for p in layer.parameters()</code>: <em>3 lists</em>, one per layer.' : 'With both fors: <em>4 tensors</em> in one list.');
  });
  P.press(0); frame(0, S1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
const S1_B4P = [/\bfor\s+\w+\s+in\s+\w+\s*\.\s*parameters\(\s*\)/, /(\+=|\.\s*extend\()\s*\w+\s*\.\s*parameters\(\s*\)/, /sum\(\s*\[\s*\w+\s*\.\s*parameters\(\s*\)/, /from_iterable\(|chain\(\s*\*/];
UNLOCK['6:b4'] = {beats: [
  [/\[\s*\w+\s+for\s+\w+\s+in\s+self\s*\.\s*layers\s+for\b/, /\[\s*\w+\s*\.\s*parameters\(\s*\)\s+for\s+\w+\s+in\s+self\s*\.\s*layers/, /chain(\s*\.\s*from_iterable)?\(.*\bin\s+self\s*\.\s*layers/,
   /^for\s+(\w+)\s+in\s+self\s*\.\s*layers\s*:\s*(\n\s*)?\w+\s*(\+=|\.\s*extend\()\s*\1\s*\.\s*parameters\(\s*\)/m],
  S1_B4P, S1_B4P],
  show: ['return [p for layer in self.layers for p in layer.parameters()]', 'return [p for layer in self.layers for p in layer.parameters()]', 'return [p for layer in self.layers for p in layer.parameters()]'], checks: [3, 2]};

// ---------- b5 · The whole net as one Sequential model (0:13:43) ----------
// Idea: the embedding and the flatten are layers now, so the whole net is one list of six layers inside one container,
// and model is a layer that you call. The bricks mirror torch.nn.
// Quote: "we now have a notion of a model which is a module" (0:13:54).
// Picture: an empty Sequential (the given sizes above it); each typed layer drops its brick into place (BatchNorm1d and
// Tanh come together, as on their line). Under each brick its parameter count; between the bricks the shape of x. The
// counts add up to 12097 ("about 12 000 parameters", 0:05:36).
// Moves: M24 (the shapes update along the row), M28 (bias on the first Linear: 12297, the check fails), M26.
STEPVIS['6:b5'] = n => {
  const C_ = S1_C;
  const P = stepPanel(['Embedding', 'Flatten', 'Linear', 'BatchNorm1d, Tanh', 'Linear'], 'Toggle the bias, or the torch.nn names.', k => pl.go(k));
  P.zero = true;
  const tx = S1_T(P), src = S1_netMap(P, null);
  let bias = false, nn = false;
  const hd = [0, 1, 2, 3, 4, 5].map(() => P.group()), hT = hd.map(g => S1_line(P, [], -6.66, 3.45, 30, g));
  const heads = () => {
    S1_set(hT[0], [['model = Sequential([', C_.W], [' ... ', C_.D], ['])', C_.W]]);
    S1_set(hT[1], [['Embedding(vocab_size, n_embd),', C_.Y]]);
    S1_set(hT[2], [['Flatten(),', C_.Y]]);
    S1_set(hT[3], [['Linear(n_embd * block_size, n_hidden, ', C_.Y], ['bias=' + (bias ? 'True' : 'False'), bias ? C_.R : C_.Y], ['),', C_.Y]]);
    S1_set(hT[4], [['BatchNorm1d(n_hidden), Tanh(),', C_.Y]]);
    S1_set(hT[5], [['Linear(n_hidden, vocab_size),', C_.Y]]);
  };
  tx('vocab_size 27,  n_embd 10,  block_size 3,  n_hidden 200', -6.5, 2.85, 22, C_.G);
  const CX0 = -6.5, CX1 = 6.5, CT = 2.5, CB = 0.05, YC = 1.35;
  const cont = SP.rect(P, CX0, CT, CX1 - CX0, CT - CB, {rx: 0.08, fill: 'none', stroke: C_.D, 'stroke-width': 0.025});
  const cT = tx('model = Sequential', CX0 + 0.15, CT - 0.24, 24, C_.G);
  const SL = 2.1, BW = 1.75, BX = i => -6.12 + i * SL;
  const KIND = ['Embedding', 'Flatten', 'Linear', 'BatchNorm1d', 'Tanh', 'Linear'], ARGS = ['(27, 10)', '()', '(30, 200)', '(200)', '()', '(200, 27)'];
  const BEAT = [1, 2, 3, 4, 4, 5];
  const slots = KIND.map((s, i) => SP.rect(P, BX(i), YC + 0.3, BW, 0.6, {rx: 0.06, fill: 'none', stroke: C_.K, 'stroke-width': 0.015, 'stroke-dasharray': '0.06 0.06'}));
  const bricks = KIND.map((s, i) => S1_box(P, BX(i), YC, BW, 0.6, s, 19));
  const argT = ARGS.map((s, i) => tx(s, BX(i) + BW / 2, YC - 0.5, 19, C_.G, 'middle'));
  const cntT = KIND.map((s, i) => tx('', BX(i) + BW / 2, YC - 0.95, 26, C_.B, 'middle'));
  // the shape of x: one row under the container, each tag under its gap, with a short arrow
  const SH = ['(32, 3)', '(32, 3, 10)', '(32, 30)', '(32, 200)', '(32, 200)', '(32, 200)', '(32, 27)'];
  const GX = i => BX(i) - (SL - BW) / 2, shG = SH.map((s, i) => { const g = P.group(); S1_arrow(P, GX(i), CB - 0.42, GX(i), CB, C_.G, g); return g; });
  const shT = SH.map((s, i) => tx(s, GX(i), CB - 0.62, 19, C_.G, 'middle', shG[i]));
  const totT = tx('', -5.0, -1.75, 52, C_.Y);
  const wantT = tx('', -5.0, -2.55, 26, C_.R);
  const per = () => [270, 0, bias ? 6200 : 6000, 400, 0, 5427];
  function frame(k, mv, t) {
    const at = S1_A(k, mv, t), N = per();
    S1_head(hd, k, mv, t);
    let tot = 0, shown = [];
    KIND.forEach((s, i) => {
      const e = at(BEAT[i], 0), b = bricks[i];
      b.g.setAttribute('transform', 'translate(0 ' + (-(1 - e) * 0.9).toFixed(3) + ')');
      SP.fade(b.g, e);
      b.t.textContent = (nn ? 'nn.' : '') + s;
      S1_lit(b, k === BEAT[i] ? C_.Y : C_.D, k === BEAT[i] ? C_.Y : SP.WHITE);
      const c = at(BEAT[i], 1);
      cntT[i].textContent = String(Math.round(N[i] * c)); SP.fade(cntT[i], c > 0 ? 1 : 0);
      cntT[i].setAttribute('fill', i === 2 && bias ? C_.R : N[i] ? C_.B : C_.D);
      SP.fade(argT[i], e);
      tot += N[i] * c; shown.push(c > 0);
    });
    shG.forEach((g, i) => { const on = i === 0 || shown[i - 1]; SP.fade(g, i === 0 ? 1 : on ? at(BEAT[i - 1], 1) : 0); shT[i].setAttribute('fill', i > 0 && on && BEAT[i - 1] === k ? C_.Y : C_.G); });
    totT.textContent = Math.round(tot) + ' parameters'; totT.setAttribute('fill', bias && k >= 3 ? C_.R : C_.Y);
    SP.fade(totT, k >= 1 ? 1 : 0);
    wantT.textContent = bias && k >= 3 ? 'the check wants 12097: the first Linear has no bias' : '';
    S1_lit({r: cont, t: cT}, k >= 5 ? C_.Y : C_.D, k >= 5 ? C_.Y : C_.G);
    cT.textContent = (nn ? 'model = nn.Sequential' : 'model = Sequential');
    heads();
    S1_srcChk(src, n, 'b5', 'reference: the sizes of the given code', ': 12097 parameters');
  }
  const mv2 = [[700, 0, 250], [600, 1]];
  const pl = S1_plays(P, frame, {1: mv2, 2: mv2, 3: mv2, 4: mv2, 5: mv2});
  S1_cycle(P, ['bias=False', 'bias=True'], 0, i => {
    bias = !!i; P.press(Math.max(P.at, 3)); pl.rest();
    P.say(bias ? 'bias=True: 200 more numbers, <em>12297</em>. BatchNorm1d removes a bias anyway.' : 'bias=False: <em>12097</em> parameters.');
  });
  S1_cycle(P, ['our classes', 'torch.nn names'], 0, i => {
    nn = !!i; pl.rest();
    P.say(nn ? 'The same bricks exist in torch.nn, with the same arguments.' : 'Our classes, written in part B.');
  });
  P.press(0); frame(0, S1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['6:b5'] = {beats: [
  [/\bEmbedding\(\s*(vocab_size|27)\s*,\s*(n_embd|10)\s*\)/],
  [/\bFlatten\(\s*\)/],
  [/\bLinear\(\s*(n_embd\s*\*\s*block_size|block_size\s*\*\s*n_embd|30)\s*,\s*(n_hidden|200)\b/],
  [/\bBatchNorm1d\(\s*(n_hidden|200)\s*\)[\s\S]*\bTanh\(\s*\)/],
  [/\bLinear\(\s*(n_hidden|200)\s*,\s*(vocab_size|27)\s*\)/]],
  show: ['Embedding(vocab_size, n_embd),', 'Flatten(),', 'Linear(n_embd * block_size, n_hidden, bias=False),', 'BatchNorm1d(n_hidden), Tanh(),', 'Linear(n_hidden, vocab_size),'], checks: [3, 5]};

// ---------- b6 · The forward pass is now one call (0:14:28) ----------
// Idea: with all the layers inside one model, the forward pass is one call, model(Xb); the loss is the cross-entropy of
// the logits against the targets.
// Quote: "instead of just call the model on the input data" (0:14:22).
// Picture: the old forward pass as a chain of boxes (C[Xb], view, the layers); the model brick swallows it (a ghost
// stays, M29). One row of the batch goes in, its 27 logits come out; then the target's bar is boxed, its -log p is the
// row's loss, and the mean over the 32 rows is the red loss.
// Moves: M29 (ghost of the old chain), M24 (a wave along the chain), M37 (one row; a button picks another), M16.
STEPVIS['6:b6'] = n => {
  const C_ = S1_C, TEAL = '#52B6A4', D = S1_D.b6 || {X: [], Y: [], lg: [], rl: [], loss: 0};
  const P = stepPanel(['logits = model(Xb)', 'loss = F.cross_entropy'], 'Pick a row of the batch.', k => pl.go(k));
  P.zero = true;
  const tx = S1_T(P), src = S1_netMap(P, null);
  let row = 0, ownL = null, ownY = null;
  const heads = S1_heads(P, [
    [['Xb, Yb = Xtr[ix], Ytr[ix]', C_.W]],
    [['logits = ', C_.W], ['model(Xb)', C_.Y], ['  # (32, 27)', C_.D]],
    [['loss = ', C_.R], ['F.cross_entropy(', C_.W], ['logits', TEAL], [', ', C_.W], ['Yb', C_.Y], [')', C_.W]]]);
  // the context of the row, top left
  const ctxT = tx('', -6.4, 2.65, 26, C_.G);
  const ctx = [0, 1, 2].map(j => { SP.rect(P, -5.2 + j * 0.52, 2.88, 0.46, 0.46, {fill: 'none', stroke: C_.B, 'stroke-width': 0.02}); return tx('', -5.2 + j * 0.52 + 0.23, 2.65, 28, SP.WHITE, 'middle'); });
  S1_arrow(P, -4.42, 2.35, -4.42, 1.9, C_.D);
  // the old chain of 6 boxes, first and last named, and the model box over it
  const YC = 0.85, BW = 0.78, BS = 0.95, BX = i => -6.2 + i * BS, OLD = ['C[Xb]', '', '', '', '', 'Linear'];
  [0, 1, 2, 3, 4].forEach(i => S1_ln(P, BX(i) + BW, YC, BX(i + 1), YC, {stroke: C_.D}));
  const old = OLD.map((s, i) => { return S1_box(P, BX(i), YC, BW, 0.6, s, 19); });
  const MB = P.group();
  SP.rect(P, -6.4, 1.85, 6.15, 1.5, {rx: 0.08, fill: 'none', stroke: C_.Y, 'stroke-width': 0.03}, MB);
  tx('model', -6.25, 1.56, 28, C_.Y, 'start', MB);
  const pulse = P.el('circle', {r: 0.09, fill: C_.Y, cy: -YC});
  const outG = P.group();
  S1_arrow(P, -0.2, YC, 0.8, YC, C_.D, outG);
  // the logits of the row, as his list: 7 rows, dots, and the true row boxed. The list is built per true row: it must always be among the rows shown
  const LX = 1.75, LY = 2.25, lgG = P.group(), lgName = tx('', LX + 0.5, 2.78, 30, TEAL, 'middle');
  let LI = null, brk = null, lgKey = '';
  function buildList(y) {
    if (lgKey === String(y)) return;
    lgKey = String(y); lgG.textContent = '';
    LI = S1_list(P, S1_rows([y], y >= 5 && y < 26 ? 5 : 6), {parent: lgG, pitch: 0.46, colw: 1.0, fs: 28, d: 1, bw: 1.5, scale: 1.5 / 2.5, max: 1.5, hot: y});
    brk = SP.brace(P, LI.right + 0.1, LI.bot, LI.right + 0.1, LI.top, '27', {parent: LI.g, fs: 26, depth: 0.14, gap: 0.14, anchor: 'start'});
    SP.to(LI.g, LX, LY);
  }
  const rowT = tx('', -6.4, -0.55, 26, C_.G);
  const lossT = tx('', -6.4, -1.7, 76, C_.R);
  function frame(k, mv, t) {
    const at = S1_A(k, mv, t), x = D.X[row] || [0, 0, 0], lg = D.lg[row] || [], y = ownY && ownY.length === 32 ? ownY[row] : D.Y[row];
    S1_head(heads, k, mv, t); buildList(y);
    ctxT.textContent = 'Xb[' + row + ']'; x.forEach((c, j) => { ctx[j].textContent = S1_ITOS[c]; });
    // beat 1: the model box covers the old chain; a wave runs along it; the numbers come out. The chain stays, dimmed
    const cover = at(1, 0), wave = at(1, 1), bars = at(1, 2);
    SP.fade(MB, cover);
    old.forEach((b, i) => { const on = k === 1 && mv === 1 && wave > i / 6 && wave < (i + 1.5) / 6; S1_lit(b, on ? C_.Y : C_.D, on ? C_.Y : C_.G); SP.fade(b.g, SP.mix(1, 0.55, cover)); });
    pulse.setAttribute('cx', BX(0) + wave * (BX(5) + BW - BX(0))); SP.fade(pulse, k === 1 && mv === 1 ? 1 : 0);
    SP.fade(outG, at(1, 1, [0.7, 1]));
    // first the empty brackets, then the rows, top to bottom
    LI.dash(k < 1 || (k === 1 && mv < 2));
    LI.setV(j => lg[j] || 0, bars);
    LI.rowG.forEach((g, r) => SP.fade(g, at(1, 2, [0.6 * r / LI.rowG.length, 0.4 + 0.6 * r / LI.rowG.length])));
    SP.fade(brk.g, at(1, 2, [0.7, 1])); SP.fade(LI.axis, bars > 0 ? 1 : 0);
    lgName.textContent = 'logits[' + row + ']'; SP.fade(lgName, at(1, 2, [0.7, 1]));
    // beat 2: the true row's box, its -log p, the mean over the 32 rows; all stay
    SP.fade(LI.box, at(2, 0));
    const rl = D.rl[row];
    rowT.textContent = 'row ' + row + ": target '" + S1_ITOS[y] + "', −log p = " + (rl === undefined ? '?' : rl.toFixed(2));
    SP.fade(rowT, at(2, 1));
    lossT.textContent = 'loss ' + (ownL === null ? D.loss : ownL).toFixed(2); SP.fade(lossT, at(2, 2));
    src.textContent = ownL === null ? 'reference: the given batch, seed 42' : 'your loss ' + ownL.toFixed(4) + (Math.abs(ownL - D.loss) < 1e-3 ? ', the same as the reference' : ', the reference is ' + D.loss.toFixed(4));
    src.setAttribute('fill', ownL !== null && Math.abs(ownL - D.loss) >= 1e-3 ? C_.R : C_.G);
  }
  function own() { const v = S1_vals(n, 'b6', 'loss'); ownL = v && v.length === 1 ? v[0] : null; ownY = S1_vals(n, 'b6', 'Yb'); }
  const pl = S1_plays(P, frame, {1: [[800, 0, 300], [1000, 1, 300], [900, 2]], 2: [[500, 0, 300], [400, 1, 300], [700, 2]]},
    k => { if (k === 1) P.say('The old forward pass, line by line, is now one call.'); if (k === 2) P.say('loss <em>' + (ownL === null ? D.loss : ownL).toFixed(4) + '</em>: the mean of 32 rows.'); });
  const rb = S1_button(P, 'row 0 of 32', () => {
    row = (row + 1) % 32; rb.textContent = 'row ' + row + ' of 32'; rb.setAttribute('aria-pressed', String(row !== 0));
    P.press(Math.max(P.at, 1)); pl.rest();
    P.say('Row ' + row + ': <em>' + (D.X[row] || []).map(c => S1_ITOS[c]).join('') + '</em> → <em>' + S1_ITOS[D.Y[row]] + '</em>, −log p = <em>' + (D.rl[row] || 0).toFixed(2) + '</em>');
  });
  own(); P.press(0); frame(0, S1_REST, 1);
  LIVE_UPD.push(() => { own(); pl.rest(); });
  return P.box;
};
UNLOCK['6:b6'] = {beats: [
  [/^logits\s*=\s*model\s*(\.\s*(__call__|forward))?\(\s*Xb\s*\)/m],
  [/^loss\s*=\s*.*(cross_entropy\(\s*(input\s*=\s*)?logits\s*,\s*(target\s*=\s*)?Yb\b|CrossEntropyLoss\(\s*\)\s*\(\s*logits\s*,\s*Yb\s*\))/m]],
  show: ['logits = model(Xb)', 'loss = F.cross_entropy(logits, Yb)'], checks: [1, 2]};

// ---------- b7 · Fix the bug: eval mode before sampling (0:15:50) ----------
// Idea: BatchNorm acts differently in training and in eval. In training it uses the batch's own mean and variance; with
// a batch of one example the variance is not a number, and nan spreads to every later layer. Eval mode uses the running
// mean and variance.
// Quote: "the variance of a single number is is not a number" (0:16:20).
// Picture: the six bricks with their training flag; the BatchNorm1d brick opened up, with a switch between two paths:
// the batch's statistics and the running ones. Step 0 is the bug: one context of 3 dots gives 27 nan. The loop visits the
// bricks, the flags flip, the switch moves, and the same context gives 27 numbers.
// Moves: M35 (only BatchNorm1d reads the flag), M32 (a batch of 1 and of 32), M16 (nan in red).
STEPVIS['6:b7'] = n => {
  const C_ = S1_C, TEAL = '#52B6A4', D = S1_D.b7 || {ev: [], v32: 0, m32: 0};
  const P = stepPanel(['for layer in model.layers', 'layer.training = False', 'model(...) again'], 'Change the batch size.', k => pl.go(k));
  P.zero = true;
  const tx = S1_T(P), src = S1_netMap(P, 'BatchNorm1d');
  let b32 = false;
  const heads = S1_heads(P, [
    [['model(torch.tensor([[0, 0, 0]]))', C_.W]],
    [['for layer in model.layers:', C_.Y]],
    [['layer.training = False', C_.Y]],
    [['model(torch.tensor([[0, 0, 0]]))', C_.W]]]);
  const KIND = ['Embedding', 'Flatten', 'Linear', 'BatchNorm1d', 'Tanh', 'Linear'], SL = 2.17, BW = 1.95, BX = i => -6.55 + i * SL, YB = 2.6;
  const bricks = KIND.map((s, i) => S1_box(P, BX(i), YB, BW, 0.48, s, 22));
  const flags = KIND.map((s, i) => tx('', BX(i) + BW / 2, YB - 0.46, 19, C_.G, 'middle'));
  const ptr = P.el('path', {d: 'M-0.12 -0.16L0.12 -0.16L0 0Z', fill: C_.Y});
  // BatchNorm1d, opened: the input, a switch, two paths, the output
  const bx0 = -5.35, bx1 = 0.6, bt = 1.45, bb = -0.95, YI = 0.1;
  S1_ln(P, BX(3) + 0.1, YB - 0.66, bx0 + 0.3, bt, {stroke: C_.D, 'stroke-dasharray': '0.05 0.05'});
  S1_ln(P, BX(3) + BW - 0.1, YB - 0.66, bx1 - 0.3, bt, {stroke: C_.D, 'stroke-dasharray': '0.05 0.05'});
  SP.rect(P, bx0, bt, bx1 - bx0, bt - bb, {rx: 0.08, fill: '#000', stroke: C_.D, 'stroke-width': 0.025});
  tx('BatchNorm1d(200)', bx0 + 0.15, bt - 0.24, 22, C_.G);
  const YP1 = 0.62, YP2 = -0.5, SWX = bx0 + 0.45;
  const inT = tx('', -6.85, YI + 0.26, 19, C_.G);
  S1_arrow(P, -6.85, YI, bx0, YI, C_.D);
  S1_ln(P, bx0, YI, SWX, YI, {stroke: C_.D});
  P.el('circle', {cx: SWX, cy: -YI, r: 0.06, fill: C_.W});
  const lever = S1_ln(P, SWX, YI, SWX + 0.7, YP1, {stroke: C_.W, 'stroke-width': 0.04});
  const p1 = tx('', SWX + 0.85, YP1, 19, C_.B);
  const p1b = tx('', SWX + 0.85, YP1 - 0.34, 19, C_.R);
  const p2 = tx('running: running_mean, running_var', SWX + 0.85, YP2, 19, C_.B);
  S1_arrow(P, bx1, YI, bx1 + 1.0, YI, C_.D);
  const outT = tx('', bx1 + 0.52, YI + 0.26, 19, C_.G, 'middle');
  // the logits of the 3 dots, as his list: 6 rows, dots, the last. The red box is the whole wrong result (gpt 005496)
  const LX = 2.45, LY = 1.1, lgG = P.group(), LI = S1_list(P, [0, 1, 2, 3, 4, 5, null, 26], {parent: lgG, pitch: 0.44, colw: 1.0, fs: 28, d: 1, bw: 1.15, scale: 1.15 / 2, max: 1.5});
  SP.to(LI.g, LX, LY);
  SP.brace(P, LI.right + 0.1, LI.bot, LI.right + 0.1, LI.top, '27', {parent: LI.g, fs: 26, depth: 0.14, gap: 0.14, anchor: 'start'});
  tx('logits', LX + 0.5, LY + 0.48, 28, TEAL, 'middle');
  const redB = SP.box(P, [LX - 0.58, LY + 0.26, LI.right + 0.64, 0.3 - LI.bot], null, C_.R);
  const lgT = tx('', bx0, -1.7, 34, C_.R);
  function frame(k, mv, t) {
    const at = S1_A(k, mv, t);
    S1_head(heads, k, mv, t);
    const vis = k === 1 && mv < 6 ? mv : -1, flip = at(2, 0);
    bricks.forEach((b, i) => {
      const done = flip * 6 > i;
      S1_lit(b, vis === i || (k === 2 && done && i === 3) ? C_.Y : i === 3 ? C_.B : C_.D, vis === i ? C_.Y : i === 3 ? C_.B : C_.G);
      flags[i].textContent = done ? 'False' : 'True';
      flags[i].setAttribute('fill', i === 3 ? (done ? C_.Y : C_.R) : C_.G);
    });
    SP.to(ptr, vis >= 0 ? BX(vis) + BW / 2 : 0, YB + 0.26); SP.fade(ptr, vis >= 0 ? 1 : 0);
    // the switch: up (batch) while training, down (running) in eval. The batch path dims and stays readable
    const sw = at(2, 1);
    lever.setAttribute('y2', -SP.mix(YP1, YP2, sw));
    p1.textContent = 'batch: x.mean(0), x.var(0), ' + (b32 ? '32 examples' : '1 example');
    p1b.textContent = b32 ? 'var of neuron 0: ' + D.v32.toFixed(3) : 'var of 1 number: nan';
    p1b.setAttribute('fill', b32 ? C_.B : C_.R);
    [p1, p1b].forEach(x => SP.fade(x, 1 - 0.5 * sw)); SP.fade(p2, 0.5 + 0.5 * sw);
    // the logits: nan while training with 1 example; numbers after the eval run. A batch of 32 in training mode has no nan, but this panel draws only the one context of 3 dots
    const g = at(3, 0), nan = k < 3 || g < 0.12, many = nan && b32;
    inT.textContent = many ? 'x (32, 200)' : 'x (1, 200)';
    outT.textContent = nan && !b32 ? 'nan' : 'numbers'; outT.setAttribute('fill', nan && !b32 ? C_.R : C_.B);
    LI.setV(j => D.ev[j] || 0, nan ? 0 : g);
    if (nan) LI.ids.forEach((id, r) => { if (id !== null) { const c = LI.cell[r][0]; c.textContent = many ? '' : 'nan'; c.setAttribute('fill', C_.R); } });
    SP.fade(redB, many ? 0 : 1 - g); SP.fade(LI.axis, nan ? 0 : 1);
    lgT.textContent = many ? 'logits (32, 27): no nan' : nan ? 'logits: nan × 27' : 'logits: 27 numbers, no nan'; lgT.setAttribute('fill', nan && !b32 ? C_.R : C_.B);
    S1_srcChk(src, n, 'b7', 'reference: the given model, seed 42, not trained', ': eval mode, no nan');
  }
  const w6 = [0, 1, 2, 3, 4, 5].map(i => [220, i, 130]);
  const pl = S1_plays(P, frame, {1: w6, 2: [[1000, 0, 300], [700, 1]], 3: [[1100, 0]]},
    k => { if (k === 2) P.say('Only BatchNorm1d reads the flag: the other layers do not mind it.'); });
  S1_cycle(P, ['batch of 1', 'batch of 32'], 0, i => {
    b32 = !!i; pl.rest();
    P.say(b32 ? 'In training, 32 examples give a real variance: <em>' + D.v32.toFixed(3) + '</em> for neuron 0.' : 'In training, 1 example: the variance of one number is <em>nan</em>.');
  });
  P.press(0); frame(0, S1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
const S1_EVAL = [/^(?!model\s*\.)\w+\s*\.\s*training\s*=\s*False\b/m, /:\s*(?!model\s*\.)\w+\s*\.\s*training\s*=\s*False\b/, /setattr\(\s*\w+\s*,\s*['"]training['"]\s*,\s*False\s*\)/];
UNLOCK['6:b7'] = {beats: [
  [/^for\s+\w+\s+in\s+model\s*\.\s*layers\s*:/m, /\bfor\s+\w+\s+in\s+model\s*\.\s*layers\s*\]/],
  S1_EVAL, S1_EVAL],
  show: ['for layer in model.layers:', 'layer.training = False', 'layer.training = False'], checks: [2, 3]};
