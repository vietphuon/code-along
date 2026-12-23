const OB = f => 'obsidian://open?vault=ml-wiki&file=' + encodeURIComponent(f);
const CHBYN = Object.create(null); CHAPTERS.forEach(c => { CHBYN[c.n] = c; });
const BYN = Object.create(null); VIDEOS.forEach(v => { BYN[v.n] = v; });
function resolveChapter(n) {
  const num = typeof n === 'number' ? n : (typeof n === 'string' && /^\d+$/.test(n.trim()) ? Number(n.trim()) : NaN);
  return Number.isInteger(num) && CHBYN[num] ? CHBYN[num] : null;
}
window.__CA_CHAPTER_LOADED__ = window.__CA_CHAPTER_LOADED__ || {};
window.__CA_REGISTER_CHAPTER__ = (n, v) => { BYN[n] = v; window.__CA_CHAPTER_LOADED__[n] = true; };
const ST = {};    // per video: {code, local, hint}, saved to db codealong/code (video 1) or codealong/code-NN
const RES = {};   // per video: Mac results from db codealong/results-NN
const GRADE = {}; // per video: the last "Submit and grade"
const RUNS = {};  // per video: saved live training runs from db codealong/runs-NN
let SHOW_REF_CURVES = true;
let TRAIN_REDRAW = [];
const TR_COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#ec4899', '#8b5cf6', '#06b6d4', '#ef4444', '#f97316'];
let COLAB_USAGE = null;
let COLAB_USAGE_PROMISE = null;
function formatColabUsage(u) {
  if (!u) return 'Checking Colab balance…';
  if (!u.available) return 'Colab unavailable: ' + (u.error || 'check colab CLI');
  const balNum = ablNum(u.balance);
  const bal = balNum !== null ? balNum.toFixed(2) + ' units' : 'balance ?';
  const mtdCu = u.ledger ? ablNum(u.ledger.mtd_cu_spent) : null;
  const mtd = u.ledger && u.ledger.mtd_runs ? ' · ' + (mtdCu !== null ? mtdCu : 0).toFixed(2) + ' CU MTD (' + u.ledger.mtd_runs + 'r)' : '';
  const act = u.active != null ? u.active + ' active VM' + (u.active === 1 ? '' : 's') : 'active ?';
  const capNum = ablNum(u.max_secs);
  const cap = capNum && capNum > 0 ? Math.round(capNum / 60) + 'm default' : '30m default';
  return bal + mtd + ' · ' + act + ' · ' + cap + ' · auto-kill';
}
function formatCuSpent(cu) {
  if (!cu) return '';
  const n = ablNum(cu.cu_spent);
  if (n === null) return '';
  return cu.cu_measured ? ('−' + n.toFixed(2) + ' CU') : ('~' + n.toFixed(3) + ' CU est');
}
function paintColabBadges() {
  const txt = formatColabUsage(COLAB_USAGE);
  const bad = COLAB_USAGE && !COLAB_USAGE.available;
  document.querySelectorAll('.tr-colab-bal').forEach(node => {
    node.textContent = txt;
    node.classList.toggle('err', Boolean(bad));
  });
}
function refreshColabUsage(force) {
  const B = window.__CA_BRIDGE__;
  if (!B || typeof B.getColabUsage !== 'function') return Promise.resolve(null);
  if (!force && COLAB_USAGE) { paintColabBadges(); return Promise.resolve(COLAB_USAGE); }
  if (!force && COLAB_USAGE_PROMISE) return COLAB_USAGE_PROMISE;
  COLAB_USAGE_PROMISE = B.getColabUsage(Boolean(force)).then(u => {
    COLAB_USAGE = u;
    COLAB_USAGE_PROMISE = null;
    paintColabBadges();
    return u;
  }).catch(() => { COLAB_USAGE_PROMISE = null; return null; });
  return COLAB_USAGE_PROMISE;
}
let V = null, activeVideo = 0, db = null;
let dbState = 'wait';   // 'wait' until local bridge answers, then 'on' or 'off'
const LOAD = {};        // per video: 'busy', 'ok' or 'failed'. Only 'ok' may save: a save replaces the whole record.
const LOAD_ERR = {};    // per video: concise last load failure reason for diagnostics
const locked = n => dbState === 'wait' || (dbState === 'on' && LOAD[n] !== 'ok');
// the boxes stay off until the saved code is in them, and a bar at the bottom says why
function showLoad(n) {
  const off = locked(n), failed = dbState === 'on' && LOAD[n] === 'failed', status = document.getElementById('status'), grade = document.getElementById('grade');
  if (off) document.querySelectorAll('#steps textarea.code, #steps .keys button, #steps .q .row button').forEach(b => { b.disabled = true; });
  document.getElementById('steps').classList.toggle('locked', off);
  if (off) { grade.disabled = true; grade.dataset.lock = '1'; } else if (grade.dataset.lock) { grade.disabled = false; delete grade.dataset.lock; }
  let bar = document.getElementById('loadbar');
  if (!bar) { bar = el('div', 'fb'); bar.id = 'loadbar'; bar.setAttribute('role', 'status'); document.body.appendChild(bar); }
  bar.innerHTML = ''; bar.hidden = !off && dbState !== 'off'; bar.className = 'fb ' + (failed || dbState === 'off' ? 'no' : 'dk');
  if (failed) {
    const why = LOAD_ERR[n] ? ' (' + esc(LOAD_ERR[n]) + ')' : '';
    bar.append(el('b', null, 'Your saved code did not load'), el('span', null, 'The boxes show the starter code and are locked. Your saved code is not changed.' + why));
    const again = el('button', null, 'Try again'); again.type = 'button'; again.addEventListener('click', () => loadShow(n)); bar.appendChild(again);
  } else if (dbState === 'off') bar.append(el('b', null, 'Saving is not available here'), el('span', null, 'The boxes do not show your saved code, and new code is not saved. Reload the page, or copy your code into chat.'));
  else if (off) bar.append(el('span', null, 'Loading your saved code…'));
  status.textContent = dbState === 'off' ? 'Saving is not available here. Copy your code into chat.' : failed ? 'Your saved code did not load. Nothing is saved until it loads.' : off ? 'Loading your saved code…' : 'Your code is saved for me to read.';
}

function el(tag, cls, html) { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
function esc(s) { return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'})[c]); }
function fmtTime(ts) { if (!ts) return ''; const d = new Date(ts); return isNaN(d.getTime()) ? '' : d.toLocaleString(); }
function docs(n) { const x = n === 1 ? '' : '-' + String(n).padStart(2, '0'); return {code: 'codealong/code' + x, grade: 'codealong/grade' + x, results: 'codealong/results' + x, runs: 'codealong/runs' + x}; }
function st(n) { return ST[n] || (ST[n] = {code: {}, local: {}, hint: {}}); }
function phrase(n) { return 'Video ' + n + ' done'; }
function current(n, s) { const c = st(n).code[s.id]; return c != null ? c : s.box; }

// Typing code on a phone: the iPhone keyboard has no Tab key, and Smart Punctuation turns ' and " into curly quotes
function put(ta, s) { const a = ta.selectionStart, b = ta.selectionEnd; ta.value = ta.value.slice(0, a) + s + ta.value.slice(b); ta.selectionStart = ta.selectionEnd = a + s.length; }
function dedent(ta) { const a = ta.selectionStart, ls = a > 0 ? ta.value.lastIndexOf('\n', a - 1) + 1 : 0, n = ta.value.slice(ls, ls + 4).match(/^ */)[0].length; ta.value = ta.value.slice(0, ls) + ta.value.slice(ls + n); ta.selectionStart = ta.selectionEnd = Math.max(ls, a - n); }
function newline(ta) { const a = ta.selectionStart, ls = a > 0 ? ta.value.lastIndexOf('\n', a - 1) + 1 : 0, line = ta.value.slice(ls, a); put(ta, '\n' + line.match(/^ */)[0] + (/:\s*$/.test(line) ? '    ' : '')); }
function straightQuotes(ta) { if (!/[\u2018\u2019\u201C\u201D]/.test(ta.value)) return; const a = ta.selectionStart, b = ta.selectionEnd; ta.value = ta.value.replace(/[\u2018\u2019]/g, "'").replace(/[\u201C\u201D]/g, '"'); if (typeof ta.setSelectionRange === 'function') ta.setSelectionRange(a, b); else { ta.selectionStart = a; ta.selectionEnd = b; } }
function plain(s) { return String(s == null ? '' : s).replace(/[\u2018\u2019]/g, "'").replace(/[\u201C\u201D]/g, '"').replace(/\u2014/g, '--').replace(/\u2026/g, '...'); }

// All 175 steps run on the local Mac Python/PyTorch backend via __CA_BRIDGE__.runStep (zero Brython/CDN).

function showChecks(box, checks) {
  const list = Array.isArray(checks) ? checks.filter(c => Array.isArray(c)) : [];
  const n = list.filter(c => c[1]).length;
  const ul = el('ul', 'checks');
  list.forEach(c => { ul.appendChild(el('li', c[1] ? 'ok' : 'no', '<span class="m">' + (c[1] ? 'pass' : 'fail') + '</span><span>' + esc(c[0]) + (c[2] ? '<span class="err">' + esc(c[2]) + '</span>' : '') + '</span>')); });
  box.appendChild(el('b', null, n + ' of ' + list.length + ' checks pass'));
  box.appendChild(ul);
  return n;
}
const RUNG = ['Hint 1 of 3', 'Hint 2 of 3', 'Hint 3 of 3: the answer'];
function showHints(card, s, k) {
  const rung = Math.max(0, Math.min(3, Math.floor(Number(k) || 0)));
  const box = card.querySelector('.hints'); box.innerHTML = '';
  if (rung >= 1) box.appendChild(el('div', 'rung', '<span class="label">Hint 1 · clue</span><span>' + (s.hint || '') + '</span>'));
  if (rung >= 2) { const r = el('div', 'rung', '<span class="label">Hint 2 · the lines with gaps</span>'); r.appendChild(el('pre', 'ref', esc(s.holes || ''))); box.appendChild(r); }
  if (rung >= 3) { const r = el('div', 'rung', '<span class="label">Hint 3 · the answer (type it in the box yourself)</span>'); r.appendChild(el('pre', 'ref', esc(s.answer || ''))); box.appendChild(r); }
  const b = card.querySelector('.hintbtn');
  if (b) { b.textContent = rung < 3 ? RUNG[rung] : 'All hints shown'; b.disabled = rung >= 3; }
}
// Saved check result for any step (PyTorch or pure Python), from db codealong/results[-NN]
function macResult(n, s) { const r = RES[n]; return r && r.steps && r.steps[s.id]; }
function macOk(n, s) { const r = macResult(n, s); return !!r && !r.error && r.total > 0 && r.pass === r.total && r.code === current(n, s); }
function hydrateResults(n) {
  const steps = RES[n] && RES[n].steps;
  if (!steps) return;
  Object.keys(steps).forEach(id => {
    const r = steps[id];
    if (!r) return;
    LOCALCHK[n + ':' + id] = {checks: r.checks, error: r.error, code: r.code};
    if (!r.error) LOCALRES[n + ':' + id] = r.names || [];
  });
}
function showSavedFallback(box, n, s) {
  const loc = st(n).local[s.id];
  const gstep = GRADE[n] && GRADE[n].steps && GRADE[n].steps[s.id];
  const okLoc = loc && loc.total > 0 && loc.pass === loc.total;
  const okGrade = gstep && gstep.ok && gstep.total > 0;
  if (!okLoc && !okGrade) return;
  const pass = okLoc ? loc.pass : gstep.pass, total = okLoc ? loc.total : gstep.total;
  const at = (okLoc && loc.at) || (GRADE[n] && GRADE[n].at);
  const fb = el('div', 'fb ok');
  const atTxt = fmtTime(at);
  if (atTxt) fb.appendChild(el('span', 'label', 'Saved check · ' + esc(atTxt)));
  fb.appendChild(el('b', null, pass + ' of ' + total + ' checks pass'));
  box.appendChild(fb);
}
function parseAblations(out) {
  if (out == null || out === '') return {ablations: [], cleanOut: ''};
  const lines = String(out).split(/\r?\n/);
  const ablations = [];
  const kept = [];
  let stripped = false;
  for (const line of lines) {
    if (line.startsWith('@@ABLATION@@')) {
      stripped = true;
      const raw = line.slice(12).trim();
      if (raw) {
        try {
          const obj = JSON.parse(raw);
          if (obj && typeof obj === 'object' && !Array.isArray(obj) && typeof obj.title === 'string' && obj.title.trim()) {
            ablations.push(obj);
          }
        } catch (e) {}
      }
    } else {
      kept.push(line);
    }
  }
  const cleanOut = stripped ? kept.join('\n').replace(/^\n+|\n+$/g, '') : String(out);
  return {ablations, cleanOut};
}
function ablNum(v) {
  if (typeof v === 'number') return isFinite(v) ? v : null;
  if (typeof v === 'string' && v.trim() !== '') {
    const n = Number(v);
    return isFinite(n) ? n : null;
  }
  return null;
}
function ablFmtNum(v) {
  if (typeof v === 'number') {
    if (!isFinite(v)) return Number.isNaN(v) ? '—' : (v > 0 ? '∞' : '-∞');
    const av = Math.abs(v);
    if (av === 0) return '0';
    if (av < 0.001 || av >= 1e6) return v.toExponential(1);
    if (av >= 100) return Number(v.toFixed(1)).toString();
    if (av >= 1) return Number(v.toFixed(2)).toString();
    return Number(v.toFixed(3)).toString();
  }
  if (v == null || v === '') return '—';
  return String(v);
}
function ablFmtVal(v, unit) {
  const s = ablFmtNum(v);
  if (!unit || s === '—') return s;
  return (unit === '%' || unit === 'x' || unit === '×') ? (s + unit) : (s + ' ' + unit);
}
function ablDelta(m) {
  const b = ablNum(m.broken), f = ablNum(m.fixed);
  const finite = b !== null && f !== null;
  const better = m.better === 'high' ? 'high' : m.better === 'note' ? 'note' : 'low';
  let text = typeof m.delta === 'string' && m.delta.trim() ? m.delta.trim() : '';
  if (!text && finite && b !== f) {
    if (better === 'note') {
      const diff = f - b;
      text = (diff > 0 ? '+' : '') + ablFmtVal(diff, m.unit);
    } else if (b > 0 && f > 0) {
      if (better === 'low') {
        if (f < b) {
          const r = b / f;
          text = !isFinite(r) ? ('-' + ablFmtVal(b - f, m.unit)) : (r >= 1.5 ? ((r >= 1e4 ? ablFmtNum(r) : r.toFixed(2)) + 'x lower') : ('-' + Math.round((1 - f / b) * 100) + '%'));
        } else {
          const pct = Math.round((f / b - 1) * 100);
          text = isFinite(pct) ? ('+' + pct + '%') : ('+' + ablFmtVal(f - b, m.unit));
        }
      } else {
        if (f > b) {
          const r = f / b;
          text = !isFinite(r) ? ('+' + ablFmtVal(f - b, m.unit)) : (r >= 1.5 ? ((r >= 1e4 ? ablFmtNum(r) : r.toFixed(2)) + 'x higher') : ('+' + Math.round((f / b - 1) * 100) + '%'));
        } else {
          text = '-' + Math.round((1 - f / b) * 100) + '%';
        }
      }
    } else {
      const diff = f - b;
      text = (diff > 0 ? '+' : '') + ablFmtVal(diff, m.unit);
    }
  }
  let cls = 'note';
  if (better !== 'note' && finite) {
    cls = (better === 'low' ? f <= b : f >= b) ? 'ok' : 'no';
  }
  return {text, cls, better};
}
function renderAblationMetrics(metrics) {
  if (!Array.isArray(metrics) || !metrics.length) return '';
  const items = [];
  for (const m of metrics) {
    if (!m || typeof m !== 'object') continue;
    const b = ablNum(m.broken), f = ablNum(m.fixed);
    const hasB = b !== null, hasF = f !== null;
    if (!hasB && !hasF) continue;
    const maxV = Math.max(hasB ? Math.abs(b) : 0, hasF ? Math.abs(f) : 0, 1e-12);
    const bPct = hasB ? Math.max(3, Math.min(100, (Math.abs(b) / maxV) * 100)) : 0;
    const fPct = hasF ? Math.max(3, Math.min(100, (Math.abs(f) / maxV) * 100)) : 0;
    const {text: dTxt, cls: dCls, better} = ablDelta(m);
    const bCls = better === 'note' ? 'note' : 'broken';
    const fCls = better === 'note' ? 'note' : 'fixed';
    const bLbl = esc(m.broken_label || 'Broken');
    const fLbl = esc(m.fixed_label || 'Fixed');
    const bVal = esc(ablFmtVal(hasB ? b : m.broken, m.unit));
    const fVal = esc(ablFmtVal(hasF ? f : m.fixed, m.unit));
    items.push(
      '<div class="abl-metric">' +
        '<div class="abl-mhead">' +
          '<span class="abl-mlbl">' + esc(m.label || 'Metric') + '</span>' +
          (dTxt ? '<span class="abl-delta ' + dCls + '">' + esc(dTxt) + '</span>' : '') +
        '</div>' +
        '<div class="abl-bars">' +
          (hasB ? '<div class="abl-barrow"><span class="abl-blbl">' + bLbl + '</span><div class="abl-track"><span class="abl-fill ' + bCls + '" style="width:' + bPct.toFixed(1) + '%"></span></div><span class="abl-bval">' + bVal + '</span></div>' : '') +
          (hasF ? '<div class="abl-barrow"><span class="abl-blbl">' + fLbl + '</span><div class="abl-track"><span class="abl-fill ' + fCls + '" style="width:' + fPct.toFixed(1) + '%"></span></div><span class="abl-bval fixed">' + fVal + '</span></div>' : '') +
        '</div>' +
      '</div>'
    );
  }
  return items.length ? '<div class="abl-metrics">' + items.join('') + '</div>' : '';
}
function renderAblationCurves(curves) {
  if (!curves || typeof curves !== 'object' || !Array.isArray(curves.series) || !curves.series.length) return '';
  const xRaw = Array.isArray(curves.x) ? curves.x : null;
  const parsed = [];
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  const roleColors = {broken: 'var(--gap)', fixed: 'var(--proven)', neutral: 'var(--seen)'};
  const fallbackColors = ['var(--seen)', 'var(--started)', 'var(--muted)'];
  let fbIdx = 0;
  for (const sr of curves.series) {
    if (!sr || typeof sr !== 'object' || !Array.isArray(sr.y)) continue;
    const pts = [];
    for (let i = 0; i < sr.y.length; i++) {
      const xv = xRaw && i < xRaw.length ? ablNum(xRaw[i]) : i;
      const yv = ablNum(sr.y[i]);
      if (xv !== null && yv !== null) {
        pts.push([xv, yv]);
        if (xv < minX) minX = xv;
        if (xv > maxX) maxX = xv;
        if (yv < minY) minY = yv;
        if (yv > maxY) maxY = yv;
      }
    }
    if (!pts.length) continue;
    const role = sr.role === 'broken' || sr.role === 'fixed' || sr.role === 'neutral' ? sr.role : 'neutral';
    const color = sr.role && roleColors[sr.role] ? roleColors[sr.role] : fallbackColors[(fbIdx++) % fallbackColors.length];
    parsed.push({name: sr.name || role, role, color, dashed: role === 'broken', pts});
  }
  if (!parsed.length) return '';
  if (maxX === minX) { minX -= 1; maxX += 1; }
  if (maxY === minY) { minY -= 0.5; maxY += 0.5; }
  const yPad = (maxY - minY) * 0.1;
  const yLo = minY >= 0 ? Math.max(0, minY - yPad) : (minY - yPad);
  const yHi = maxY + yPad;
  const xSpan = maxX - minX, ySpan = Math.max(1e-9, yHi - yLo);
  const W = 360, H = 150, L = 42, R = 46, T = 16, B = 28;
  const pw = W - L - R, ph = H - T - B;
  const sx = x => L + ((x - minX) / xSpan) * pw;
  const sy = y => T + ((yHi - y) / ySpan) * ph;
  const parts = [];
  for (let i = 0; i <= 3; i++) {
    const yv = yLo + (ySpan * i) / 3;
    const yp = sy(yv).toFixed(1);
    parts.push('<line x1="' + L + '" y1="' + yp + '" x2="' + (W - R) + '" y2="' + yp + '" stroke="var(--line)" stroke-width="1" stroke-opacity="0.7"/>');
    parts.push('<text x="' + (L - 5) + '" y="' + (Number(yp) + 3.2).toFixed(1) + '" text-anchor="end" fill="var(--muted)" font-size="9.5" font-family="var(--mono)">' + esc(ablFmtNum(yv)) + '</text>');
  }
  parts.push('<line x1="' + L + '" y1="' + T + '" x2="' + L + '" y2="' + (H - B) + '" stroke="var(--line)" stroke-width="1"/>');
  const validX = xRaw ? xRaw.map(ablNum).filter(v => v !== null && v >= minX && v <= maxX) : [];
  const xTicks = validX.length >= 2 && validX.length <= 6
    ? validX
    : [minX, minX + xSpan / 2, maxX];
  xTicks.forEach(xv => {
    const xp = sx(xv).toFixed(1);
    parts.push('<line x1="' + xp + '" y1="' + (H - B) + '" x2="' + xp + '" y2="' + (H - B + 3) + '" stroke="var(--line)" stroke-width="1"/>');
    parts.push('<text x="' + xp + '" y="' + (H - B + 12) + '" text-anchor="middle" fill="var(--muted)" font-size="9.5" font-family="var(--mono)">' + esc(ablFmtNum(xv)) + '</text>');
  });
  if (curves.y_label) {
    parts.push('<text x="' + L + '" y="10" text-anchor="start" fill="var(--muted)" font-size="9.5" font-family="var(--mono)">' + esc(curves.y_label) + '</text>');
  }
  if (curves.x_label) {
    parts.push('<text x="' + (L + pw / 2).toFixed(1) + '" y="' + (H - 3) + '" text-anchor="middle" fill="var(--muted)" font-size="9.5" font-family="var(--mono)">' + esc(curves.x_label) + '</text>');
  }
  const endLabels = [];
  parsed.forEach(sr => {
    const ptsAttr = sr.pts.map(([x, y]) => sx(x).toFixed(1) + ',' + sy(y).toFixed(1)).join(' ');
    const sw = sr.role === 'fixed' ? '2.4' : sr.dashed ? '2' : '1.8';
    const da = sr.dashed ? ' stroke-dasharray="5 3"' : '';
    parts.push('<polyline fill="none" stroke="' + sr.color + '" stroke-width="' + sw + '" stroke-linejoin="round" stroke-linecap="round"' + da + ' points="' + ptsAttr + '"/>');
    const last = sr.pts[sr.pts.length - 1];
    const lx = sx(last[0]), ly = sy(last[1]);
    parts.push('<circle cx="' + lx.toFixed(1) + '" cy="' + ly.toFixed(1) + '" r="3" fill="' + sr.color + '"/>');
    endLabels.push({y: ly, text: ablFmtNum(last[1]), color: sr.color});
  });
  endLabels.sort((a, b) => a.y - b.y);
  for (let i = 1; i < endLabels.length; i++) {
    if (endLabels[i].y - endLabels[i - 1].y < 11) endLabels[i].y = endLabels[i - 1].y + 11;
  }
  endLabels.forEach(lb => {
    const yClamped = Math.max(T + 4, Math.min(H - B, lb.y));
    parts.push('<text x="' + (W - R + 5) + '" y="' + (yClamped + 3).toFixed(1) + '" text-anchor="start" fill="' + lb.color + '" font-size="9.5" font-weight="600" font-family="var(--mono)">' + esc(lb.text) + '</text>');
  });
  const svg = '<svg class="abl-svg" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="' + esc(curves.y_label || 'Ablation curves') + '">' + parts.join('') + '</svg>';
  const legend = parsed.map(sr => {
    const last = sr.pts[sr.pts.length - 1];
    const cls = sr.dashed ? 'abl-swatch dash' : 'abl-swatch';
    return '<span><i class="' + cls + '" style="background:' + sr.color + ';color:' + sr.color + '"></i>' + esc(sr.name) + ' <em>' + esc(ablFmtNum(last[1])) + '</em></span>';
  }).join('');
  return '<div class="abl-curves">' + svg + '<div class="abl-legend">' + legend + '</div></div>';
}
function renderAblationHeatmap(hm) {
  if (!hm || typeof hm !== 'object' || !Array.isArray(hm.values) || !hm.values.length) return '';
  const rows = hm.values.filter(r => Array.isArray(r) && r.length > 0);
  if (!rows.length) return '';
  const nRows = rows.length;
  const nCols = rows.reduce((m, r) => Math.max(m, r.length), 0);
  if (!nCols) return '';
  let minV = Infinity, maxV = -Infinity;
  for (let r = 0; r < nRows; r++) {
    for (let c = 0; c < rows[r].length; c++) {
      const v = ablNum(rows[r][c]);
      if (v !== null) { if (v < minV) minV = v; if (v > maxV) maxV = v; }
    }
  }
  if (!isFinite(minV)) return '';
  const lo = minV < 0 ? minV : 0;
  const hi = maxV > lo ? maxV : lo + 1;
  const rowLbls = Array.isArray(hm.rows) ? hm.rows : [];
  const colLbls = Array.isArray(hm.cols) ? hm.cols : [];
  let maxRowChars = 1;
  for (let r = 0; r < nRows; r++) maxRowChars = Math.max(maxRowChars, String(rowLbls[r] ?? r).length);
  const rowW = Math.min(72, Math.max(26, maxRowChars * 7.2 + 12));
  const cell = Math.min(34, Math.max(18, Math.floor(270 / Math.max(nCols, 4))));
  const colH = 22;
  const W = Math.round(rowW + nCols * cell + 8);
  const H = Math.round(colH + nRows * cell + 6);
  const showVals = cell >= 22 && nCols <= 12;
  const parts = [];
  for (let c = 0; c < nCols; c++) {
    const lbl = String(colLbls[c] ?? c);
    const cx = (rowW + c * cell + cell / 2).toFixed(1);
    parts.push('<text x="' + cx + '" y="' + (colH - 6) + '" text-anchor="middle" fill="var(--muted)" font-size="10" font-family="var(--mono)">' + esc(lbl) + '</text>');
  }
  for (let r = 0; r < nRows; r++) {
    const lbl = String(rowLbls[r] ?? r);
    const ry = colH + r * cell;
    parts.push('<text x="' + (rowW - 6).toFixed(1) + '" y="' + (ry + cell / 2 + 3.5).toFixed(1) + '" text-anchor="end" fill="var(--muted)" font-size="10" font-family="var(--mono)">' + esc(lbl) + '</text>');
    for (let c = 0; c < nCols; c++) {
      const v = ablNum(rows[r][c]);
      const ok = v !== null;
      const t = ok ? Math.max(0, Math.min(1, (v - lo) / (hi - lo))) : 0;
      const op = (0.06 + t * 0.86).toFixed(2);
      const rx = (rowW + c * cell).toFixed(1);
      parts.push('<rect x="' + rx + '" y="' + ry.toFixed(1) + '" width="' + cell + '" height="' + cell + '" rx="2" fill="var(--bg)"/>');
      parts.push('<rect x="' + rx + '" y="' + ry.toFixed(1) + '" width="' + cell + '" height="' + cell + '" rx="2" fill="var(--seen)" fill-opacity="' + op + '" stroke="var(--line)" stroke-width="0.6"/>');
      if (showVals && ok) {
        const txt = Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2);
        const tf = t > 0.55 ? '#ffffff' : 'var(--fg)';
        parts.push('<text x="' + (rowW + c * cell + cell / 2).toFixed(1) + '" y="' + (ry + cell / 2 + 3.2).toFixed(1) + '" text-anchor="middle" fill="' + tf + '" font-size="9" font-family="var(--mono)">' + esc(txt) + '</text>');
      }
    }
  }
  const titleHtml = hm.title ? '<div class="abl-sublbl">' + esc(hm.title) + '</div>' : '';
  const svg = '<svg class="abl-hm-svg" viewBox="0 0 ' + W + ' ' + H + '" style="max-width:' + W + 'px" role="img" aria-label="' + esc(hm.title || 'Heatmap') + '">' + parts.join('') + '</svg>';
  return '<div class="abl-heatmap">' + titleHtml + '<div class="abl-hm-wrap">' + svg + '</div></div>';
}
function renderAblationCard(a) {
  const card = el('div', 'abl-card');
  const head = '<div class="abl-head"><div class="abl-title-row"><span class="abl-tag">Ablation</span><span class="abl-title">' + esc(a.title) + '</span></div>' +
    (a.subtitle ? '<div class="abl-sub">' + esc(a.subtitle) + '</div>' : '') + '</div>';
  const metricsHtml = renderAblationMetrics(a.metrics);
  const curvesHtml = renderAblationCurves(a.curves);
  const hmHtml = renderAblationHeatmap(a.heatmap);
  const noteHtml = a.note ? '<div class="abl-note">' + esc(a.note) + '</div>' : '';
  card.innerHTML = head + metricsHtml + curvesHtml + hmHtml + noteHtml;
  return card;
}
function showAblationAndDebug(box, out, names) {
  const {ablations, cleanOut} = parseAblations(out);
  if (ablations.length) {
    const wrap = el('div', 'abl-wrap');
    ablations.forEach(a => wrap.appendChild(renderAblationCard(a)));
    box.appendChild(wrap);
  }
  if (cleanOut) {
    box.appendChild(el('span', 'label', 'Output'));
    box.appendChild(el('pre', 'printed', esc(cleanOut)));
  }
  if (Array.isArray(names) && names.length) {
    box.appendChild(el('span', 'label', 'Names your code set'));
    const ul = el('ul', 'names');
    names.forEach(x => { if (Array.isArray(x)) ul.appendChild(el('li', null, '<code>' + esc(x[0]) + '</code><span>' + esc(x[1]) + '</span>')); });
    box.appendChild(ul);
  }
}
window.showAblationAndDebug = showAblationAndDebug;
window.showDebug = showAblationAndDebug;
function showMac(card, n, s) {
  const box = card.querySelector('.mac'); if (!box) return; box.innerHTML = '';
  const r = macResult(n, s);
  if (!r) { showSavedFallback(box, n, s); return; }
  const fb = el('div', 'fb');
  const t = fmtTime(r.at || (RES[n] && RES[n].at));
  fb.appendChild(el('span', 'label', t ? 'Mac check · ' + esc(t) : 'Mac check'));
  if (r.error) { fb.className = 'fb no'; fb.appendChild(el('b', null, 'Your code did not run on the Mac')); fb.appendChild(el('pre', 'trace', esc(r.error))); }
  else { const checks = Array.isArray(r.checks) ? r.checks : []; const k = showChecks(fb, checks); fb.className = 'fb ' + (k > 0 && k === checks.length ? 'ok' : 'no'); }
  showAblationAndDebug(fb, r.out, r.names);
  if (r.code !== current(n, s)) fb.appendChild(el('span', 'muted', 'You changed the code after this check. Click Run checks to check it again.'));
  box.appendChild(fb);
}
function showLocal(card, n, s) {
  const box = card.querySelector('.out'); if (!box) return;
  box.innerHTML = '';
  const r = macResult(n, s);
  if (!r) { showSavedFallback(box, n, s); return; }
  const fb = el('div', 'fb');
  const t = fmtTime(r.at || (RES[n] && RES[n].at));
  fb.appendChild(el('span', 'label', t ? 'Saved check · ' + esc(t) : 'Saved check'));
  if (r.error) { fb.className = 'fb no'; fb.appendChild(el('b', null, 'Your code did not run')); fb.appendChild(el('pre', 'trace', esc(r.error))); }
  else { const checks = Array.isArray(r.checks) ? r.checks : []; const k = showChecks(fb, checks); fb.className = 'fb ' + (k > 0 && k === checks.length ? 'ok' : 'no'); }
  showAblationAndDebug(fb, r.out, r.names);
  if (r.code !== current(n, s)) fb.appendChild(el('span', 'muted', 'You changed the code after this check. Click Run checks to check it again.'));
  box.appendChild(fb);
}
// A Run on the Mac adds its step to db codealong/results-NN, one write at a time per video
const savingRes = {};
function saveResult(n, id, r) {
  if (!db) return;
  const ref = db.doc(docs(n).results);
  savingRes[n] = (savingRes[n] || Promise.resolve()).then(() => ref.update({steps: {[id]: r}})
    .catch(e => e && e.code === 'invalid_argument' ? ref.set({at: r.at, steps: {[id]: r}}) : null)).catch(() => {});
}
const savingRuns = {};
function saveRun(n, id, rec) {
  if (!db) return;
  const ref = db.doc(docs(n).runs);
  savingRuns[n] = (savingRuns[n] || Promise.resolve()).then(() => ref.update({steps: {[id]: rec}})
    .catch(e => e && e.code === 'invalid_argument' ? ref.set({at: rec.at, steps: {[id]: rec}}) : null)).catch(() => {});
}
function savedTrainRun(n, id) { return RUNS[n] && RUNS[n].steps && RUNS[n].steps[id]; }
function fmtWall(s) {
  const sec = Math.max(0, Math.round(Number(s) || 0));
  if (sec < 60) return sec + 's';
  const m = Math.floor(sec / 60), r = sec % 60;
  return r ? (m + 'm ' + r + 's') : (m + 'm');
}
function renderLossSvg(v, s, liveTicks) {
  const n = v.n;
  const trainSteps = v.steps.filter(st => st.kind === 'train');
  const series = [];
  trainSteps.forEach((st, idx) => {
    const color = TR_COLORS[idx % TR_COLORS.length];
    const tm = st.train_meta || {};
    const label = tm.label || st.id.toUpperCase();
    const isCur = st.id === s.id;
    const saved = savedTrainRun(n, st.id);
    const livePts = isCur && liveTicks && liveTicks.length ? liveTicks.map(t => [t.step, t.val != null ? t.val : t.train]) : null;
    const savedPts = !livePts && saved && saved.ticks && saved.ticks.length ? saved.ticks.map(t => [t.step, t.val != null ? t.val : t.train]) : null;
    const refPts = SHOW_REF_CURVES && tm.ref_curve && tm.ref_curve.length ? tm.ref_curve.map(r => [r[0], r[2] != null ? r[2] : r[1]]) : null;
    if (refPts && (!savedPts || isCur)) {
      series.push({id: st.id + '-ref', label: label + ' ref', color, pts: refPts, dashed: true, cur: false});
    }
    if (livePts) {
      series.push({id: st.id, label: label + ' (live)', color, pts: livePts, dashed: false, cur: true});
    } else if (savedPts) {
      series.push({id: st.id, label: label + ' (yours)', color, pts: savedPts, dashed: false, cur: isCur});
    }
  });
  if (!series.length) {
    return {svg: '<div class="muted" style="font-size:12px;padding:12px 4px">Run training to plot your live loss curve, or enable M1 reference curves above.</div>', legend: ''};
  }
  let maxX = 1, minY = Infinity, maxY = -Infinity;
  series.forEach(sr => sr.pts.forEach(p => {
    const x = ablNum(p[0]), y = ablNum(p[1]);
    if (x !== null && x > maxX) maxX = x;
    if (x !== null && y !== null) { if (y < minY) minY = y; if (y > maxY) maxY = y; }
  }));
  if (!isFinite(minY)) { minY = 1.5; maxY = 4.5; }
  const yPad = Math.max(0.15, (maxY - minY) * 0.12);
  const yLo = Math.max(0, Math.floor((minY - yPad) * 10) / 10);
  const yHi = Math.ceil((maxY + yPad) * 10) / 10;
  const ySpan = Math.max(0.2, yHi - yLo);
  const W = 440, H = 165, L = 40, R = 12, T = 12, B = 24;
  const pw = W - L - R, ph = H - T - B;
  const sx = x => L + (x / maxX) * pw;
  const sy = y => T + ((yHi - y) / ySpan) * ph;
  const grid = [];
  for (let i = 0; i <= 3; i++) {
    const yv = yLo + (ySpan * i) / 3, yp = sy(yv).toFixed(1);
    grid.push('<line x1="' + L + '" y1="' + yp + '" x2="' + (W - R) + '" y2="' + yp + '" stroke="var(--line)" stroke-width="1"/>');
    grid.push('<text x="' + (L - 5) + '" y="' + (Number(yp) + 4) + '" text-anchor="end" fill="var(--muted)" font-size="11" font-family="monospace">' + yv.toFixed(1) + '</text>');
  }
  [0, Math.round(maxX / 2), maxX].forEach(xv => {
    const xp = sx(xv).toFixed(1);
    const lbl = xv >= 1000 ? (xv / 1000).toFixed(xv % 1000 ? 1 : 0) + 'k' : String(xv);
    grid.push('<text x="' + xp + '" y="' + (H - 6) + '" text-anchor="middle" fill="var(--muted)" font-size="11" font-family="monospace">' + lbl + '</text>');
  });
  const paths = [];
  series.forEach(sr => {
    const valid = sr.pts.map(p => [ablNum(p[0]), ablNum(p[1])]).filter(p => p[0] !== null && p[1] !== null);
    if (!valid.length) return;
    const ptsAttr = valid.map(([x, y]) => sx(x).toFixed(1) + ',' + sy(y).toFixed(1)).join(' ');
    const sw = sr.cur ? '2.8' : sr.dashed ? '1.6' : '2.1';
    const da = sr.dashed ? ' stroke-dasharray="5 4" stroke-opacity="0.55"' : '';
    paths.push('<polyline fill="none" stroke="' + sr.color + '" stroke-width="' + sw + '"' + da + ' points="' + ptsAttr + '"/>');
    const last = valid[valid.length - 1];
    paths.push('<circle cx="' + sx(last[0]).toFixed(1) + '" cy="' + sy(last[1]).toFixed(1) + '" r="' + (sr.cur ? '4' : '2.8') + '" fill="' + sr.color + '"' + (sr.dashed ? ' fill-opacity="0.6"' : '') + '/>');
  });
  const svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Validation loss comparison">' + grid.join('') + paths.join('') + '</svg>';
  const legend = series.map(sr => {
    const valid = sr.pts.map(p => [ablNum(p[0]), ablNum(p[1])]).filter(p => p[0] !== null && p[1] !== null);
    const last = valid.length ? valid[valid.length - 1][1].toFixed(2) : '—';
    const cls = sr.dashed ? 'trswatch dash' : 'trswatch';
    return '<span><i class="' + cls + '" style="background:' + sr.color + ';color:' + sr.color + '"></i>' + esc(sr.label) + ' ' + last + '</span>';
  }).join('');
  return {svg, legend};
}
// one write at a time per video; resolves true when the code is in the db
const saving = {};
// per video: the steps this tab changed since its last save. A save writes only these, so it keeps what another tab or device saved.
const changed = {};
function mark(n, id) { (changed[n] || (changed[n] = new Set())).add(id); }
const localOnly = {};   // per video: steps whose Submit result changed but not their code. A save sends only their local.
function save(n, id) {
  if (id) mark(n, id);
  if (vstat(n) !== DRAWN[n]) nav();
  saving[n] = (saving[n] || Promise.resolve(true)).then(async () => {
    const status = document.getElementById('status');
    if (!db) { if (V && V.n === n) status.textContent = 'Saving is not available here. Copy your code into chat.'; return false; }
    if (locked(n)) return false;   // the saved code is not in memory, so a save would erase it
    const x = st(n), ids = [...(changed[n] || [])], lo = [...(localOnly[n] || [])], p = {};
    if (changed[n]) changed[n].clear();
    if (localOnly[n]) localOnly[n].clear();
    ['code', 'local', 'hint'].forEach(k => ids.forEach(i => { if (x[k][i] != null) (p[k] || (p[k] = {}))[i] = x[k][i]; }));
    lo.forEach(i => { if (x.local[i] != null) (p.local || (p.local = {}))[i] = x.local[i]; });
    if (!Object.keys(p).length) { if (V && V.n === n) status.textContent = 'Saved.'; return true; }
    p.at = new Date().toISOString();
    const ref = db.doc(docs(n).code);
    // no doc yet: update fails with 'invalid_argument'. set() replaces the doc, so first check that it is missing.
    try { await ref.update(p).catch(async e => { if (!e || e.code !== 'invalid_argument' || await read(docs(n).code)) throw e; return ref.set(p); }); if (V && V.n === n) status.textContent = 'Saved.'; return true; }
    catch (e) { ids.forEach(i => mark(n, i)); lo.forEach(i => (localOnly[n] || (localOnly[n] = new Set())).add(i)); if (V && V.n === n) status.textContent = 'The save failed. Copy your code into chat.'; return false; }
  });
  return saving[n];
}
// a run by the learner: count it, and keep the time of the first and the last run
function noteRun(n, s, pass, total) {
  const x = st(n), now = new Date().toISOString(), o = x.local[s.id] || {};
  x.local[s.id] = {pass, total, at: now, first: o.first || o.at || now, runs: (o.runs || 0) + 1};
}
const HINTNAME = ['none', 'clue', 'gaps', 'answer'];
function renderGrade(n, g) {
  const out = document.getElementById('gradeout'); out.innerHTML = '';
  if (!g || !g.steps) return;
  const v = BYN[n];
  if (!v) return;
  // a Mac check that came after the submit, on the same code, replaces the "waits" row
  const rows = {};
  v.steps.forEach(s => {
    const x = g.steps[s.id] || {pass: 0, total: 0, ok: false, hint: 0}, r = macResult(n, s);
    rows[s.id] = r && r.code === current(n, s) ? Object.assign({}, x, {pass: r.error ? 0 : r.pass, total: r.error ? 0 : r.total, ok: macOk(n, s), wait: false}) : x;
  });
  const reqSteps = v.steps.filter(s => !s.optional);
  const optSteps = v.steps.filter(s => s.optional);
  const reqPassed = reqSteps.filter(s => rows[s.id].ok).length;
  const optPassed = optSteps.filter(s => rows[s.id].ok).length;
  const done = reqSteps.length > 0 && reqPassed === reqSteps.length;
  const box = el('div', 'fb ' + (done ? 'ok' : 'no'));
  const titleTxt = optSteps.length
    ? 'Grade: ' + reqPassed + ' of ' + reqSteps.length + ' required steps pass (' + optPassed + ' of ' + optSteps.length + ' optional supplements)'
    : 'Grade: ' + reqPassed + ' of ' + reqSteps.length + ' steps pass';
  box.appendChild(el('b', null, titleTxt));
  const gt = fmtTime(g.at);
  if (gt) box.appendChild(el('span', 'muted', 'Submitted ' + esc(gt)));
  const tb = el('tbody');
  v.steps.forEach(s => {
    const x = rows[s.id];
    const tr = el('tr');
    const td = el('td'); const jump = el('button', 'link', esc(s.id.toUpperCase()) + ' · ' + esc(s.title)); jump.type = 'button';
    jump.addEventListener('click', () => { const target = document.getElementById('card-' + s.id); if (target) target.scrollIntoView({block: 'start'}); });
    td.appendChild(jump);
    if (s.optional) td.appendChild(el('span', 'opt-pill', 'optional'));
    tr.appendChild(td);
    let txt = x.total ? x.pass + ' of ' + x.total : 'did not run';
    if (s.kind === 'mac' || s.kind === 'train') txt = x.wait ? (x.syntax === 'error' ? 'syntax error' : (s.kind === 'train' ? 'run training on card' : 'waits for the Mac')) : txt + ' on the Mac';
    const cls = x.ok ? 'okc' : (s.optional ? 'optc' : 'noc');
    tr.appendChild(el('td', (s.kind === 'mac' || s.kind === 'train' ? '' : 'num ') + cls, txt));
    const hIdx = Math.max(0, Math.min(HINTNAME.length - 1, Math.floor(Number(x.hint) || 0)));
    tr.appendChild(el('td', null, HINTNAME[hIdx]));
    tb.appendChild(tr);
  });
  const wrap = el('div', 'tablewrap'); const t = el('table'); t.innerHTML = '<thead><tr><th>Step</th><th>Checks</th><th>Hints used</th></tr></thead>'; t.appendChild(tb); wrap.appendChild(t);
  box.appendChild(wrap);
  out.appendChild(box);
}
async function submitAll() {
  const v = V; if (!v) return;
  const n = v.n, x = st(n), vid = 'v' + String(n).padStart(2, '0');
  const btn = document.getElementById('grade'), out = document.getElementById('gradeout');
  btn.disabled = true; out.innerHTML = '<span class="muted">Grading ' + v.steps.length + ' steps locally…</span>';
  try {
    const steps = {};
    let idx = 0;
    for (const s of v.steps) {
      idx++;
      if (V && V.n === n) out.innerHTML = '<span class="muted">Grading step ' + idx + ' of ' + v.steps.length + ' (' + esc(s.id.toUpperCase()) + ')…</span>';
      const ta = V && V.n === n ? document.getElementById(s.id + '-code') : null;
      const code = ta ? (ta.value = plain(ta.value)) : plain(current(n, s));
      if (code !== current(n, s)) { mark(n, s.id); x.code[s.id] = code; }
      const o = x.local[s.id] || {}, hint = x.hint[s.id] || 0;
      if (s.kind === 'train') {
        const r = macResult(n, s);
        if (r && r.code === code) steps[s.id] = {kind: 'train', pass: r.error ? 0 : r.pass, total: r.error ? 0 : r.total, ok: macOk(n, s), hint, runs: o.runs || 0};
        else steps[s.id] = {kind: 'train', pass: 0, total: 0, ok: false, wait: true, hint, runs: o.runs || 0};
        continue;
      }
      if (s.kind === 'mac') {
        let r = macResult(n, s);
        if (!r || r.code !== code) {
          const m = await macRun({page: 'codealong', video: vid, step: s.id, code});
          if (m && !m.off && m.r) {
            r = Object.assign({}, m.r, {code, at: new Date().toISOString()});
            RES[n] = RES[n] || {}; RES[n].steps = Object.assign(RES[n].steps || {}, {[s.id]: r});
            saveResult(n, s.id, r);
            if (V && V.n === n) { const cardEl = document.getElementById('card-' + s.id); if (cardEl) showMac(cardEl, n, s); }
          }
        }
        if (r && r.code === code) steps[s.id] = {kind: 'mac', pass: r.error ? 0 : r.pass, total: r.error ? 0 : r.total, ok: macOk(n, s), hint, runs: o.runs || 0};
        else steps[s.id] = {kind: 'mac', pass: 0, total: 0, ok: false, wait: true, hint, runs: o.runs || 0};
        continue;
      }
      const m = await macRun({page: 'codealong', video: vid, step: s.id, code});
      const r = (!m || m.off || !m.r) ? {error: (m && m.off) || 'Local Python runner unavailable.', checks: []} : m.r;
      const checks = Array.isArray(r.checks) ? r.checks : [];
      const pass = r.error ? 0 : checks.filter(c => Array.isArray(c) && c[1]).length, total = r.error ? 0 : checks.length;
      if (o.pass !== pass || o.total !== total) (localOnly[n] || (localOnly[n] = new Set())).add(s.id);
      x.local[s.id] = Object.assign({}, o, {pass, total});
      if (m && !m.off && m.r) {
        const res = Object.assign({}, r, {code, at: new Date().toISOString(), pass, total});
        RES[n] = RES[n] || {}; RES[n].steps = Object.assign(RES[n].steps || {}, {[s.id]: res});
        saveResult(n, s.id, res);
      }
      LOCALCHK[n + ':' + s.id] = {checks, error: r.error, code};
      if (!r.error) LOCALRES[n + ':' + s.id] = r.names || [];
      if (V && V.n === n) { const cardEl = document.getElementById('card-' + s.id); if (cardEl) showLocal(cardEl, n, s); }
      steps[s.id] = {kind: 'here', pass, total, ok: total > 0 && pass === total, hint, runs: o.runs || 0};
    }
    if (V && V.n === n) LIVE_UPD.forEach(f => { try { f(); } catch (e) {} });
    const reqSteps = v.steps.filter(s => !s.optional);
    const optSteps = v.steps.filter(s => s.optional);
    const reqPassed = reqSteps.filter(s => steps[s.id] && steps[s.id].ok).length;
    const optPassed = optSteps.filter(s => steps[s.id] && steps[s.id].ok).length;
    const g = {
      at: new Date().toISOString(),
      passed: Object.values(steps).filter(y => y.ok).length,
      total: v.steps.length,
      reqPassed,
      reqTotal: reqSteps.length,
      optPassed,
      optTotal: optSteps.length,
      steps,
    };
    GRADE[n] = g;
    if (V && V.n === n) { renderGrade(n, g); summary(); }
    nav();
    let ok = await save(n);
    if (ok && db) { try { await db.doc(docs(n).grade).set(g); } catch (e) { ok = false; } } else ok = false;
    if (V && V.n === n) out.appendChild(el('p', ok ? null : 'muted', ok ? 'Saved locally on your Mac.' : 'The grade did not save. Check the local server connection.'));
  } finally {
    if (!btn.dataset.lock) btn.disabled = false;
  }
}
function summary() {
  const v = V; if (!v) return;
  const n = v.n, x = st(n), gs = (GRADE[n] && GRADE[n].steps) || {};
  const stepOk = s => {
    const r = macResult(n, s);
    if (r && r.code === current(n, s)) return macOk(n, s);
    if (s.kind !== 'mac' && s.kind !== 'train' && x.local[s.id] && x.local[s.id].total > 0) return x.local[s.id].pass === x.local[s.id].total;
    return !!(gs[s.id] && gs[s.id].ok);
  };
  const reqSteps = v.steps.filter(s => !s.optional);
  const optSteps = v.steps.filter(s => s.optional);
  const reqPassed = reqSteps.filter(stepOk).length;
  const optPassed = optSteps.filter(stepOk).length;
  const mac = reqSteps.filter(s => (s.kind === 'mac' || s.kind === 'train') && !stepOk(s)).length;
  const baseTxt = optSteps.length
    ? 'Video ' + n + ': passed ' + reqPassed + ' of ' + reqSteps.length + ' required steps (' + optPassed + ' of ' + optSteps.length + ' optional supplements).'
    : 'Video ' + n + ': passed ' + reqPassed + ' of ' + reqSteps.length + ' steps.';
  document.getElementById('sum').textContent = baseTxt + (mac ? ' ' + mac + ' required PyTorch/training step' + (mac > 1 ? 's' : '') + ' still need a pass on the Mac.' : '');
}
function testsView(checks) {
  const src = String(checks || '');
  const lines = src.split('\n'), tests = [], help = []; let n = 0;
  const lit = `'(?:[^'\\\\]|\\\\.)*'|"(?:[^"\\\\]|\\\\.)*"`;
  const one = new RegExp('^(\\s*)_chk\\((' + lit + '), (?:lambda: (.+)|([A-Za-z_]\\w*))\\)\\s*$');
  const ind = t => t.match(/^\s*/)[0].length;
  const depth = t => { let d = 0, q = null; for (let i = 0; i < t.length; i++) { const ch = t[i]; if (q) { if (ch === '\\') i++; else if (ch === q) q = null; } else if (ch === '#') break; else if (ch === "'" || ch === '"') q = ch; else if (ch === '(') d++; else if (ch === ')') d--; } return d; };
  const isChk = t => /^\s*_chk\(/.test(t);
  const add = (raw, guard) => {
    const m = raw.indexOf('\n') < 0 && raw.match(one);
    if (!m) { raw.split('_chk(').slice(1).forEach(() => n++); tests.push('# test ' + n + '\n' + (guard ? guard + '\n' : '') + raw); return; }
    const label = m[2].slice(1, -1).replace(/\\(.)/g, (x, c) => ({n: '\n', t: '\t'})[c] || c);
    tests.push('# test ' + (++n) + ': ' + label + '\n' + (guard ? guard + '\n' : '') + m[1] + 'assert ' + (m[3] != null ? m[3] : m[4] + '()'));
  };
  for (let i = 0; i < lines.length; i++) {
    const t = lines[i];
    if (isChk(t)) { let raw = t; while (depth(raw) > 0 && i + 1 < lines.length) raw += '\n' + lines[++i]; add(raw, null); continue; }
    if (/:\s*(#.*)?$/.test(t) && t.trim()) {
      let j = i + 1; const body = [];
      while (j < lines.length && lines[j].trim() && ind(lines[j]) > ind(t)) body.push(lines[j++]);
      if (body.length && body.every(b => isChk(b) && depth(b) === 0)) { body.forEach(b => add(b, t)); i = j - 1; continue; }
    }
    help.push(t);
  }
  while (help.length && !help[0].trim()) help.shift();
  while (help.length && !help[help.length - 1].trim()) help.pop();
  const head = '# Run checks runs the code from earlier steps, then your box, then these tests.' + (src.includes('_close(') ? '\n# _close(a, b, tol) is True when abs(a - b) <= tol (tol defaults to 1e-6)' : '');
  return {text: [head].concat(tests).join('\n\n'), help: help.join('\n')};
}
function card(v, s) {
  const n = v.n, x = st(n), isTrain = s.kind === 'train', tm = s.train_meta || {};
  const c = el('div', 'q' + (isTrain ? ' train-card' : '')); c.id = 'card-' + s.id;
  const kindBadge = isTrain
    ? (tm.default_backend === 'colab'
      ? '<span class="kind train">Colab GPU Train · ~' + fmtWall(tm.est_secs) + ' · auto-kill</span>'
      : '<span class="kind train">Live M1 Train · ~' + fmtWall(tm.est_secs) + ' · $0</span>')
    : (s.kind === 'mac' ? '<span class="kind">PyTorch · checked on the Mac</span>' : '');
  const optBadge = s.optional ? '<span class="kind opt">Optional supplement</span>' : '';
  const watchHtml = (v.vid && s.at)
    ? ' · <a class="watch" href="https://www.youtube.com/watch?v=' + encodeURIComponent(v.vid) + '&t=' + (Number(s.t) || 0) + 's">Watch ' + esc(s.at || '') + '</a>'
    : '';
  c.appendChild(el('div', 'meta', '<span class="mono muted">' + esc(s.id.toUpperCase()) + '</span>' + watchHtml + kindBadge + optBadge));
  c.appendChild(el('div', 'text', esc(s.title)));
  c.appendChild(el('div', 'task', s.say));
  if (s.given) {
    const det = el('details', 'given'); det.appendChild(el('summary', null, 'Code from earlier steps (' + s.given.split('\n').length + ' lines)'));
    det.appendChild(el('pre', 'ref', esc(s.given))); c.appendChild(det);
  }
  const ta = el('textarea', 'code'); ta.id = s.id + '-code';
  ta.spellcheck = false; ta.setAttribute('autocapitalize', 'off'); ta.setAttribute('autocorrect', 'off'); ta.setAttribute('autocomplete', 'off');
  ta.setAttribute('aria-label', 'Your code for ' + s.id.toUpperCase());
  ta.value = current(n, s); ta.rows = Math.min(30, String(s.box || '').split('\n').length + 2);
  // save 1.5 s after the typing stops, so typed code survives a reload
  let timer = null;
  const later = () => { clearTimeout(timer); timer = setTimeout(() => { x.code[s.id] = plain(ta.value); save(n, s.id); }, 1500); ta.dispatchEvent(new Event('code')); };   // 'code': a panel rescans its unlocks
  ta.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
    if (e.key === 'Tab') { e.preventDefault(); if (e.shiftKey) dedent(ta); else put(ta, '    '); later(); }
    else if (e.key === 'Enter') { e.preventDefault(); newline(ta); later(); }
  });
  ta.addEventListener('input', () => { straightQuotes(ta); later(); });
  // touchstart with preventDefault keeps the phone keyboard open
  const keys = el('div', 'keys');
  [['Tab', () => { put(ta, '    '); later(); }], ['Untab', () => { dedent(ta); later(); }]].forEach(([label, act]) => {
    const b = el('button', null, label); b.type = 'button'; b.tabIndex = -1;
    b.addEventListener('touchstart', e => { e.preventDefault(); act(); }, {passive: false});
    b.addEventListener('mousedown', e => e.preventDefault());
    b.addEventListener('click', act);
    keys.appendChild(b);
  });
  c.append(keys, ta, sigHints(ta));
  const tv = testsView(s.checks), tdet = el('details', 'tests');
  tdet.appendChild(el('summary', null, 'Tests that Run checks runs (' + (String(s.checks || '').split('_chk(').length - 1) + ')'));
  tdet.appendChild(el('pre', 'ref', esc(tv.text)));
  if (tv.help) { const hd = el('details'); hd.appendChild(el('summary', null, 'Helper code the tests use (can give away the answer)')); hd.appendChild(el('pre', 'ref', esc(tv.help))); tdet.appendChild(hd); }
  c.appendChild(tdet);
  let selectedBackend = isTrain && tm.default_backend === 'colab' ? 'colab' : 'local';
  let selectedGpu = (isTrain && tm.default_gpu) || 'T4';
  let selectedCapSecs = 1800;
  let freshRun = false;
  const runBtnLabel = () => {
    if (!isTrain) return 'Run checks';
    if (selectedBackend === 'colab') return 'Run on Colab ' + selectedGpu + ' (' + Math.round(selectedCapSecs / 60) + 'm cap)';
    return 'Run training (~' + fmtWall(tm.est_secs) + ')';
  };
  let computeBar = null;
  let gpuSel = null;
  let capSel = null;
  let freshLbl = null;
  if (isTrain) {
    computeBar = el('div', 'tr-compute');
    const seg = el('div', 'tr-seg');
    const bLocal = el('button', selectedBackend === 'local' ? 'on' : '', 'Local M1 ($0)'); bLocal.type = 'button';
    const bColab = el('button', selectedBackend === 'colab' ? 'on' : '', 'Colab GPU'); bColab.type = 'button';
    seg.append(bLocal, bColab);
    gpuSel = el('select', 'tr-gpu');
    gpuSel.setAttribute('aria-label', 'Colab GPU tier');
    ['T4', 'L4', 'A100'].forEach(g => {
      const opt = document.createElement('option');
      opt.value = g;
      opt.textContent = g === 'T4' ? 'T4 (~2 u/hr)' : (g === 'L4' ? 'L4 (~5 u/hr)' : 'A100 (~12 u/hr)');
      if (g === selectedGpu) opt.selected = true;
      gpuSel.appendChild(opt);
    });
    capSel = el('select', 'tr-gpu');
    capSel.setAttribute('aria-label', 'Colab safety cap');
    [[900, '15m cap'], [1800, '30m cap'], [3600, '60m cap']].forEach(([sec, lbl]) => {
      const opt = document.createElement('option');
      opt.value = String(sec);
      opt.textContent = lbl;
      if (sec === selectedCapSecs) opt.selected = true;
      capSel.appendChild(opt);
    });
    freshLbl = el('label', 'tr-fresh', '<input type="checkbox"> Fresh run');
    freshLbl.title = 'Unchecked: auto-resume matching Google Drive checkpoint if found';
    freshLbl.querySelector('input').addEventListener('change', e => { freshRun = !!e.target.checked; });
    const balBadge = el('span', 'tr-colab-bal', esc(formatColabUsage(COLAB_USAGE)));
    const syncComputeUi = () => {
      bLocal.classList.toggle('on', selectedBackend === 'local');
      bColab.classList.toggle('on', selectedBackend === 'colab');
      gpuSel.hidden = selectedBackend !== 'colab';
      capSel.hidden = selectedBackend !== 'colab';
      freshLbl.hidden = selectedBackend !== 'colab';
      balBadge.hidden = selectedBackend !== 'colab';
      go.textContent = runBtnLabel();
      if (selectedBackend === 'colab') refreshColabUsage(false);
    };
    bLocal.addEventListener('click', () => { selectedBackend = 'local'; syncComputeUi(); });
    bColab.addEventListener('click', () => { selectedBackend = 'colab'; syncComputeUi(); });
    gpuSel.addEventListener('change', () => { selectedGpu = gpuSel.value; go.textContent = runBtnLabel(); });
    capSel.addEventListener('change', () => { selectedCapSecs = Number(capSel.value) || 1800; go.textContent = runBtnLabel(); });
    computeBar.append(seg, gpuSel, capSel, freshLbl, balBadge);
    c.appendChild(computeBar);
    if (selectedBackend === 'colab') refreshColabUsage(false);
  }
  const row = el('div', 'row');
  const go = el('button', null, runBtnLabel()); go.type = 'button';
  if (isTrain && computeBar) {
    gpuSel.hidden = selectedBackend !== 'colab';
    capSel.hidden = selectedBackend !== 'colab';
    freshLbl.hidden = selectedBackend !== 'colab';
    computeBar.querySelector('.tr-colab-bal').hidden = selectedBackend !== 'colab';
  }
  const extendBtn = isTrain ? el('button', 'extendbtn', '+15m Extend') : null;
  if (extendBtn) { extendBtn.type = 'button'; extendBtn.hidden = true; }
  const finishBtn = isTrain ? el('button', 'finishbtn', 'Finish & Grade Now') : null;
  if (finishBtn) { finishBtn.type = 'button'; finishBtn.hidden = true; }
  const cancelBtn = isTrain ? el('button', 'cancelbtn', 'Cancel run') : null;
  if (cancelBtn) { cancelBtn.type = 'button'; cancelBtn.hidden = true; }
  const hb = el('button', 'hintbtn', RUNG[0]); hb.type = 'button';
  const reset = el('button', null, 'Reset to starter'); reset.type = 'button';
  if (cancelBtn) row.append(go, extendBtn, finishBtn, cancelBtn, hb, reset);
  else row.append(go, hb, reset);
  if (window.__CA_BRIDGE__ && window.__CA_BRIDGE__.canUpdateContext()) {
    const ask = el('button', 'chatbtn', 'Send to chat'); ask.type = 'button';
    ask.addEventListener('click', async () => {
      const r = (s.kind === 'mac' || isTrain) ? macResult(n, s) : LOCALCHK[n + ':' + s.id];
      const lines = [
        'Code-Along Video ' + n + ' (' + v.title + ') · Step ' + s.id.toUpperCase() + ': ' + s.title,
        'Prompt: ' + s.say.replace(/<[^>]+>/g, ''),
        '',
        'My current code:',
        '```python\n' + ta.value + '\n```'
      ];
      if (r) {
        if (r.error) lines.push('', 'Latest error:', '```\n' + r.error + '\n```');
        else if (r.checks) lines.push('', 'Latest checks (' + r.checks.filter(k => k[1]).length + '/' + r.checks.length + '):', ...r.checks.map(k => (k[1] ? 'PASS: ' : 'FAIL: ') + k[0] + (k[2] ? ' (' + k[2] + ')' : '')));
      }
      const sent = await window.__CA_BRIDGE__.sendStepToChat(lines.join('\n'));
      ask.textContent = sent ? 'Attached to chat' : 'Chat unavailable';
      setTimeout(() => { ask.textContent = 'Send to chat'; }, 2000);
    });
    row.appendChild(ask);
  }
  c.appendChild(row);
  c.appendChild(el('div', 'hints'));
  const out = el('div', 'out'); c.appendChild(out);
  if (s.kind === 'mac' || isTrain) c.appendChild(el('div', 'out mac'));
  reset.addEventListener('click', () => { ta.value = s.box; later(); });
  hb.addEventListener('click', () => { x.hint[s.id] = Math.min(3, (x.hint[s.id] || 0) + 1); showHints(c, s, x.hint[s.id]); save(n, s.id); });

  let trainPanel = null;
  let activeJobId = null;
  let liveTicks = [];
  let liveSample = null;
  if (isTrain) {
    trainPanel = el('div', 'trpanel');
    const head = el('div', 'trpanel-head');
    head.appendChild(el('span', 'label', esc((tm.label || s.id.toUpperCase()) + ' · live curve & comparison')));
    const refLbl = el('label', null, '<input type="checkbox" class="tr-reftog"' + (SHOW_REF_CURVES ? ' checked' : '') + '> Show M1 ref curves');
    refLbl.querySelector('input').addEventListener('change', e => {
      SHOW_REF_CURVES = !!e.target.checked;
      document.querySelectorAll('.tr-reftog').forEach(cb => { cb.checked = SHOW_REF_CURVES; });
      TRAIN_REDRAW.forEach(fn => { try { fn(); } catch (err) {} });
    });
    head.appendChild(refLbl);
    const prog = el('div', 'trprog');
    const progRow = el('div', 'trprog-row', '<span class="tr-st">' + (selectedBackend === 'colab' ? 'Ready to rent ephemeral Colab ' + esc(selectedGpu) + ' GPU' : 'Ready to train locally on M1') + '</span><span class="tr-el">0.0s</span>');
    const etaWarn = el('div', 'tr-etawarn'); etaWarn.hidden = true;
    const bar = el('div', 'trbar', '<span></span>');
    const logBox = el('div', 'trlog'); logBox.hidden = true;
    prog.append(progRow, etaWarn, bar, logBox);
    const chartBox = el('div', 'trchart');
    const sampBox = el('div', 'trsamples');
    const ladderBox = el('div', 'trladder');
    trainPanel.append(head, prog, chartBox, sampBox, ladderBox);
    if (tm.bridge_title || tm.bridge_body) {
      trainPanel.appendChild(el('div', 'trbridge', '<b>' + esc(tm.bridge_title || 'Why the next part exists') + '</b><span>' + esc(tm.bridge_body || '') + '</span>'));
    }
    const redrawPanel = () => {
      const saved = savedTrainRun(n, s.id);
      const ticks = liveTicks.length ? liveTicks : (saved && saved.ticks) || [];
      const {svg, legend} = renderLossSvg(v, s, liveTicks);
      chartBox.innerHTML = svg + (legend ? '<div class="trlegend">' + legend + '</div>' : '');
      const samp = liveSample || (saved && saved.sample) || null;
      sampBox.innerHTML = '';
      if (samp && (samp.before || samp.after)) {
        sampBox.append(
          el('div', 'trsamp', '<span class="label">Before training</span><pre>' + esc(samp.before || '') + '</pre>'),
          el('div', 'trsamp', '<span class="label">After training</span><pre>' + esc(samp.after || '') + '</pre>')
        );
      } else if (tm.ref_sample) {
        sampBox.append(
          el('div', 'trsamp', '<span class="label">M1 reference sample</span><pre>' + esc(tm.ref_sample) + '</pre>')
        );
      }
      ladderBox.innerHTML = '';
      v.steps.filter(st => st.kind === 'train').forEach(st => {
        const stm = st.train_meta || {};
        const sr = savedTrainRun(n, st.id);
        const fvNum = sr ? ablNum(sr.final_val) : null;
        const tvNum = ablNum(stm.target_val);
        const val = fvNum !== null ? fvNum.toFixed(2) : (tvNum !== null ? '~' + tvNum.toFixed(2) : '');
        const b = el('button', (st.id === s.id ? 'cur ' : '') + (sr ? 'ran' : ''), (sr ? '✓ ' : '') + esc(stm.label || st.id.toUpperCase()) + (val ? ' ' + val : ''));
        b.type = 'button';
        b.addEventListener('click', () => {
          const target = document.getElementById('card-' + st.id);
          if (target) target.scrollIntoView({block: 'start', behavior: 'smooth'});
        });
        ladderBox.appendChild(b);
      });
      if (!activeJobId && saved) {
        const stEl = progRow.querySelector('.tr-st'), elEl = progRow.querySelector('.tr-el'), fill = bar.querySelector('span');
        const sfv = ablNum(saved.final_val), sft = ablNum(saved.final_train);
        const fv = sfv !== null ? 'val ' + sfv.toFixed(4) : (sft !== null ? 'train ' + sft.toFixed(4) : 'done');
        const cuTag = saved.backend === 'colab' && saved.cu_spent != null ? (' · ' + formatCuSpent(saved)) : '';
        const where = saved.backend === 'colab' ? ('Colab ' + (saved.gpu || 'GPU') + cuTag) : 'M1';
        stEl.textContent = 'Last run (' + where + '): ' + fv;
        elEl.textContent = (saved.secs || 0) + 's';
        bar.className = 'trbar ok';
        fill.style.width = '100%';
      }
    };
    c._trainPanel = trainPanel;
    c._redrawTrain = redrawPanel;
    TRAIN_REDRAW.push(redrawPanel);
    if (extendBtn) {
      extendBtn.addEventListener('click', async () => {
        if (!activeJobId || !window.__CA_BRIDGE__ || typeof window.__CA_BRIDGE__.extendTrainJob !== 'function') return;
        extendBtn.disabled = true;
        extendBtn.textContent = 'Extending…';
        try {
          const r = await window.__CA_BRIDGE__.extendTrainJob(activeJobId, 900);
          if (r && r.job && r.job.max_secs) {
            extendBtn.textContent = '+15m (now ' + Math.round(r.job.max_secs / 60) + 'm)';
          } else {
            extendBtn.textContent = '+15m Extend';
          }
        } catch (e) {
          extendBtn.textContent = '+15m Extend';
        }
        setTimeout(() => { extendBtn.disabled = false; extendBtn.textContent = '+15m Extend'; }, 1500);
      });
    }
    if (finishBtn) {
      finishBtn.addEventListener('click', async () => {
        if (!activeJobId || !window.__CA_BRIDGE__ || typeof window.__CA_BRIDGE__.finishTrainJob !== 'function') return;
        finishBtn.disabled = true;
        finishBtn.textContent = 'Finishing & grading…';
        try { await window.__CA_BRIDGE__.finishTrainJob(activeJobId); } catch (e) {}
      });
    }
    if (cancelBtn) {
      cancelBtn.addEventListener('click', async () => {
        if (!activeJobId || !window.__CA_BRIDGE__) return;
        cancelBtn.disabled = true;
        cancelBtn.textContent = 'Cancelling…';
        try { await window.__CA_BRIDGE__.cancelTrainJob(activeJobId); } catch (e) {}
      });
    }
  }

  const hideRunBtns = () => {
    if (extendBtn) { extendBtn.hidden = true; extendBtn.disabled = false; extendBtn.textContent = '+15m Extend'; }
    if (finishBtn) { finishBtn.hidden = true; finishBtn.disabled = false; finishBtn.textContent = 'Finish & Grade Now'; }
    if (cancelBtn) { cancelBtn.hidden = true; cancelBtn.disabled = false; cancelBtn.textContent = 'Cancel run'; }
    const ew = trainPanel && trainPanel.querySelector('.tr-etawarn');
    if (ew) ew.hidden = true;
  };

  // an error in a run shows in the card and never leaves the button off
  go.addEventListener('click', () => (isTrain ? runTrain() : runIt()).catch(e => {
    out.appendChild(el('div', 'fb no', 'The page hit an error: ' + esc(String(e && e.message || e))));
    go.disabled = false;
    hideRunBtns();
    activeJobId = null;
  }));

  const jobStorageKey = 'ca-active-job-' + n + ':' + s.id;

  async function runTrain(reattachJobId) {
    const B = window.__CA_BRIDGE__;
    if (!B || typeof B.startTrainJob !== 'function') {
      out.innerHTML = ''; out.appendChild(el('div', 'fb no', 'Live training runner is not available here.'));
      return;
    }
    ta.value = plain(ta.value); x.code[s.id] = ta.value; mark(n, s.id);
    out.innerHTML = '';
    go.disabled = true;
    liveTicks = []; liveSample = null;
    const stEl = trainPanel.querySelector('.tr-st');
    const elEl = trainPanel.querySelector('.tr-el');
    const etaWarn = trainPanel.querySelector('.tr-etawarn');
    let runBackend = selectedBackend;
    let runGpu = selectedGpu;
    const bar = trainPanel.querySelector('.trbar');
    const fill = bar.querySelector('span');
    const logBox = trainPanel.querySelector('.trlog');
    bar.className = 'trbar'; fill.style.width = '2%';
    if (etaWarn) etaWarn.hidden = true;
    stEl.textContent = reattachJobId
      ? ('Reconnecting to live job ' + reattachJobId + '…')
      : (runBackend === 'colab' ? ('Renting ephemeral Colab ' + runGpu + ' VM…') : 'Starting PyTorch on M1…');
    elEl.textContent = '0.0s';
    logBox.hidden = false; logBox.textContent = '';

    let job = null;
    if (reattachJobId) {
      const polled = await B.pollTrainJob(reattachJobId);
      if (polled.off || !polled.job) {
        bar.className = 'trbar no'; fill.style.width = '100%';
        stEl.textContent = 'Could not reconnect';
        out.appendChild(el('div', 'fb no', '<b>Reconnect failed</b><span>' + esc(polled.off || 'Job not found') + '</span>'));
        go.disabled = false;
        return;
      }
      job = polled.job;
      if (job.backend) runBackend = job.backend;
      if (job.gpu) runGpu = job.gpu;
    } else {
      const started = await B.startTrainJob({
        video: 'v' + String(n).padStart(2, '0'),
        step: s.id,
        code: ta.value,
        backend: runBackend,
        gpu: runGpu,
        max_secs: runBackend === 'colab' ? selectedCapSecs : undefined,
        fresh_run: runBackend === 'colab' ? freshRun : false,
      });
      if (started.off) {
        const matchId = String(started.off).match(/tr_[0-9a-f]{6,}/i);
        let savedId = '';
        try { savedId = localStorage.getItem(jobStorageKey) || ''; } catch (e) {}
        if (!/^tr_[0-9a-f]{6,}$/i.test(savedId)) savedId = '';
        const candidateId = (matchId && matchId[0]) || (/already running/i.test(started.off) ? savedId : '');
        if (candidateId) {
          return runTrain(candidateId);
        }
        bar.className = 'trbar no'; fill.style.width = '100%';
        stEl.textContent = 'Could not start training';
        const errBox = el('div', 'fb no', '<b>Training did not start</b><span>' + esc(started.off) + '</span>');
        if (/already running/i.test(started.off)) {
          const reconRow = el('div', 'row');
          const inp = document.createElement('input');
          inp.type = 'text'; inp.placeholder = 'tr_... job id'; inp.className = 'tr-gpu';
          const rbtn = el('button', 'finishbtn', 'Reconnect live job'); rbtn.type = 'button';
          rbtn.addEventListener('click', () => { const id = inp.value.trim(); if (id) runTrain(id); });
          reconRow.append(inp, rbtn);
          errBox.appendChild(reconRow);
        }
        out.appendChild(errBox);
        go.disabled = false;
        return;
      }
      job = started.job;
    }

    activeJobId = job.job_id || reattachJobId || null;
    if (activeJobId) { try { localStorage.setItem(jobStorageKey, activeJobId); } catch (e) {} }
    if (activeJobId && job.status === 'running') {
      if (extendBtn && runBackend === 'colab') { extendBtn.hidden = false; extendBtn.disabled = false; extendBtn.textContent = '+15m Extend'; }
      if (finishBtn) { finishBtn.hidden = false; finishBtn.disabled = false; finishBtn.textContent = 'Finish & Grade Now'; }
      if (cancelBtn) {
        cancelBtn.hidden = false; cancelBtn.disabled = false;
        cancelBtn.textContent = runBackend === 'colab' ? 'Cancel & kill VM' : 'Cancel run';
      }
    }

    let pollMisses = 0;
    while (job && job.status === 'running' && activeJobId) {
      liveTicks = job.ticks || [];
      if (job.sample) liveSample = job.sample;
      const devLabel = job.device || (runBackend === 'colab' ? ('Colab ' + runGpu) : 'M1 MPS');
      if (job.phase === 'stopping') {
        fill.style.width = '99%';
        stEl.textContent = 'Stopping & killing Colab ' + runGpu + ' VM…';
      } else if (liveTicks.length) {
        const last = liveTicks[liveTicks.length - 1];
        const pct = Math.min(98, Math.max(6, Math.round(((last.step + 1) / Math.max(1, last.max_iters || 1)) * 100)));
        fill.style.width = pct + '%';
        const vlNum = ablNum(last.val), trNum = ablNum(last.train);
        const vl = vlNum !== null ? ', val ' + vlNum.toFixed(4) : '';
        stEl.textContent = 'Step ' + last.step + '/' + last.max_iters + ' · train ' + (trNum !== null ? trNum.toFixed(4) : '—') + vl + ' · ' + devLabel;
      } else if (runBackend === 'colab') {
        if (job.phase === 'provisioning') stEl.textContent = 'Renting ephemeral Colab ' + runGpu + ' VM…';
        else if (job.phase === 'uploading') stEl.textContent = 'Mounting Drive & staging dataset on Colab ' + runGpu + '…';
        else stEl.textContent = 'Running on ' + devLabel + ' (first eval)…';
      } else {
        stEl.textContent = 'Running on M1 MPS (warming up / first eval)…';
      }
      const etaTxt = job.eta_remaining_secs != null ? (' · ETA ~' + fmtWall(job.eta_remaining_secs)) : '';
      const capTxt = runBackend === 'colab' && job.max_secs ? (' · ' + Math.round(job.max_secs / 60) + 'm cap') : '';
      elEl.textContent = (job.elapsed || 0).toFixed(1) + 's' + etaTxt + capTxt;
      if (etaWarn) {
        if (job.over_cap && !job.finish_requested) {
          etaWarn.hidden = false;
          etaWarn.textContent = 'Pace projects ~' + fmtWall(job.projected_total_secs) + ' total (> ' + Math.round((job.max_secs || 1800) / 60) + 'm cap) — click +15m Extend or Finish & Grade Now (soft-stop will still save & grade automatically).';
        } else {
          etaWarn.hidden = true;
        }
      }
      if (job.logs && job.logs.length) {
        logBox.textContent = job.logs.join('\n');
        logBox.scrollTop = logBox.scrollHeight;
      }
      c._redrawTrain();
      await new Promise(r => setTimeout(r, pollMisses ? 2000 : 1200));
      const polled = await B.pollTrainJob(activeJobId);
      if (polled.off) {
        pollMisses++;
        stEl.textContent = 'Connection hiccup (' + pollMisses + '/20) — reconnecting to ' + activeJobId + '…';
        if (pollMisses >= 20) {
          job = {status: 'done', result: {error: 'Lost UI connection after 20 retries (' + polled.off + '). Job ' + activeJobId + ' may still be running — click Reconnect.', checks: [], pass: 0, total: 0, secs: job.elapsed || 0}};
          break;
        }
        continue;
      }
      pollMisses = 0;
      job = polled.job;
    }

    if (pollMisses < 20) { try { localStorage.removeItem(jobStorageKey); } catch (e) {} }
    activeJobId = null;
    hideRunBtns();
    liveTicks = (job && job.ticks) || liveTicks;
    if (job && job.sample) liveSample = job.sample;
    if (job && job.logs && job.logs.length) { logBox.textContent = job.logs.join('\n'); logBox.scrollTop = logBox.scrollHeight; }
    if (job && job.colab_usage) { COLAB_USAGE = job.colab_usage; paintColabBadges(); }
    else if (runBackend === 'colab') refreshColabUsage(true);

    if (job && job.status === 'cancelled') {
      bar.className = 'trbar no';
      stEl.textContent = 'Training cancelled (' + (job.elapsed || 0).toFixed(1) + 's)';
      elEl.textContent = (job.elapsed || 0).toFixed(1) + 's';
      const cuNote = job.cu ? (' · ' + formatCuSpent(job.cu)) : '';
      const cmsg = runBackend === 'colab'
        ? 'Colab ' + esc(runGpu) + ' VM stopped and released' + esc(cuNote) + '.'
        : 'PyTorch process stopped cleanly and lock released.';
      out.appendChild(el('div', 'fb dk', '<b>Cancelled</b><span>' + cmsg + '</span>'));
      c._redrawTrain();
      go.disabled = false;
      return;
    }

    const r = (job && job.result) || {error: 'No training result returned.', checks: [], pass: 0, total: 0, secs: 0};
    const res = Object.assign({}, r, {code: ta.value, at: new Date().toISOString()});
    RES[n] = RES[n] || {}; RES[n].steps = Object.assign(RES[n].steps || {}, {[s.id]: res});
    saveResult(n, s.id, res);
    noteRun(n, s, res.error ? 0 : res.pass, res.error ? 0 : res.total);
    showMac(c, n, s);

    if (!res.error && liveTicks.length) {
      const last = liveTicks[liveTicks.length - 1];
      const runRec = {
        at: res.at,
        secs: res.secs,
        backend: runBackend,
        gpu: runBackend === 'colab' ? runGpu : null,
        cu_spent: job && job.cu ? job.cu.cu_spent : null,
        cu_measured: job && job.cu ? Boolean(job.cu.cu_measured) : false,
        cu_before: job && job.cu ? job.cu.cu_before : null,
        cu_after: job && job.cu ? job.cu.cu_after : null,
        device: job && job.device ? job.device : '',
        label: tm.label || s.id.toUpperCase(),
        ticks: liveTicks,
        sample: liveSample,
        final_train: last.train,
        final_val: last.val,
      };
      RUNS[n] = RUNS[n] || {}; RUNS[n].steps = Object.assign(RUNS[n].steps || {}, {[s.id]: runRec});
      saveRun(n, s.id, runRec);
    }

    bar.className = 'trbar ' + (!res.error && res.total > 0 && res.pass === res.total ? 'ok' : 'no');
    fill.style.width = '100%';
    elEl.textContent = (res.secs || 0) + 's';
    const cuDone = runBackend === 'colab' && job && job.cu ? (' · ' + formatCuSpent(job.cu)) : '';
    const doneWhere = runBackend === 'colab' ? (' · Colab ' + runGpu + ' VM killed' + cuDone) : '';
    stEl.textContent = res.error ? ('Training stopped with an error' + doneWhere) : (res.pass + ' of ' + res.total + ' checks pass (' + res.secs + 's' + doneWhere + ')');
    TRAIN_REDRAW.forEach(fn => { try { fn(); } catch (err) {} });
    summary();
    await Promise.race([save(n, s.id), new Promise(r2 => setTimeout(() => r2(false), 20000))]);
    go.disabled = false;
  }
  async function runIt() {
    ta.value = plain(ta.value); x.code[s.id] = ta.value; mark(n, s.id);
    out.innerHTML = '';
    const box = el('div', 'fb'); out.appendChild(box);
    go.disabled = true; box.appendChild(el('span', 'muted', 'Running locally on your Mac…'));
    const m = await macRun({page: 'codealong', video: 'v' + String(n).padStart(2, '0'), step: s.id, code: ta.value});
    box.innerHTML = '';
    if (!m || m.off || !m.r) {
      box.className = 'fb no'; box.appendChild(el('b', null, 'Local Python runner unavailable')); box.appendChild(el('span', null, esc((m && m.off) || 'Empty response from local runner.')));
    } else if (s.kind === 'mac') {
      const res = Object.assign({}, m.r, {code: ta.value, at: new Date().toISOString()});
      RES[n] = RES[n] || {}; RES[n].steps = Object.assign(RES[n].steps || {}, {[s.id]: res});
      LIVE_UPD.forEach(f => { try { f(); } catch (e) {} });
      const secsNum = ablNum(res.secs);
      box.appendChild(el('span', 'muted', 'Ran on your Mac in ' + (secsNum !== null ? secsNum : 0) + ' s. The result is below.'));
      saveResult(n, s.id, res);
      noteRun(n, s, res.error ? 0 : res.pass, res.error ? 0 : res.total);
      showMac(c, n, s);
    } else {
      const r = m.r;
      const checks = Array.isArray(r.checks) ? r.checks : [];
      let pass = 0, total = 0;
      if (r.error) { box.className = 'fb no'; box.appendChild(el('b', null, 'Your code did not run')); box.appendChild(el('pre', 'trace', esc(r.error))); noteRun(n, s, 0, 0); }
      else { const k = showChecks(box, checks); pass = k; total = checks.length; box.className = 'fb ' + (k > 0 && k === total ? 'ok' : 'no'); noteRun(n, s, k, total); }
      showAblationAndDebug(box, r.out, r.names);
      const res = Object.assign({}, r, {code: ta.value, at: new Date().toISOString(), pass, total});
      RES[n] = RES[n] || {}; RES[n].steps = Object.assign(RES[n].steps || {}, {[s.id]: res});
      saveResult(n, s.id, res);
      LOCALCHK[n + ':' + s.id] = {checks, error: r.error, code: ta.value};
      if (!r.error) { LOCALRES[n + ':' + s.id] = r.names || []; LIVE_UPD.forEach(f => { try { f(); } catch (e) {} }); }
    }
    summary();
    const ok = await Promise.race([save(n, s.id), new Promise(r => setTimeout(() => r(false), 20000))]);
    box.appendChild(el('span', 'muted', ok ? 'Saved locally.' : 'Not saved. Check the local server connection.'));
    go.disabled = false;
  }
  return c;
}
function releaseStepsDom() {
  const root = document.getElementById('steps');
  if (!root) return null;
  root.querySelectorAll('video').forEach(v => {
    try { v.pause(); v.removeAttribute('src'); v.load(); } catch (e) {}
  });
  root.innerHTML = '';
  return root;
}
function render() {
  const v = V; if (!v) return;
  const n = v.n, x = st(n);
  const root = releaseStepsDom(); LIVE_UPD = []; TRAIN_REDRAW = [];
  const mac = v.steps.filter(s => s.kind === 'mac').length;
  const tr = v.steps.filter(s => s.kind === 'train').length;
  const opt = v.steps.filter(s => s.optional).length;
  const req = v.steps.length - opt;
  const stepSummary = opt
    ? req + ' required steps + ' + opt + ' optional supplement' + (opt > 1 ? 's' : '')
    : v.steps.length + ' steps';
  const vhead = document.getElementById('vhead');
  const isSR = v.track === 'speedrun';
  const heading = isSR ? esc(v.title) : ('Video ' + n + ': ' + esc(v.title));
  const vidLink = v.vid ? '<a href="https://www.youtube.com/watch?v=' + encodeURIComponent(v.vid) + '">Open the video</a>' : '';
  vhead.innerHTML = '<h2>' + heading + '</h2><p class="muted" style="margin:0">' + stepSummary + (tr ? ' (including ' + tr + ' live M1 training bridges)' : '') + '. ' + (mac ? mac + ' use PyTorch on your Mac. ' : '') + vidLink + '</p>';
  const partOrder = [], partCounts = {};
  v.steps.forEach(s => {
    if (!partCounts[s.part]) { partOrder.push(s.part); partCounts[s.part] = 0; }
    partCounts[s.part] += 1;
  });
  if (partOrder.length >= 5) {
    const bar = el('div', 'ca-era-bar');
    bar.setAttribute('role', 'navigation');
    bar.setAttribute('aria-label', 'Jump to part');
    bar.appendChild(el('span', 'ca-era-lbl mono muted', isSR ? 'Jump Era:' : 'Jump Part:'));
    partOrder.forEach((pk, idx) => {
      const pinfo = v.parts && v.parts[pk];
      const rawTitle = pinfo ? String(pinfo[0] || '') : '';
      const shortTitle = rawTitle.length > 26 ? rawTitle.slice(0, 25).trimEnd() + '…' : rawTitle;
      const btn = el('button', 'ca-era-btn', '<b>' + esc(pk) + '</b>' + (shortTitle ? ' · ' + esc(shortTitle) : '') + ' <span class="muted">(' + partCounts[pk] + ')</span>');
      btn.type = 'button';
      btn.setAttribute('aria-pressed', idx === 0 ? 'true' : 'false');
      btn.addEventListener('click', () => {
        bar.querySelectorAll('.ca-era-btn').forEach(b => b.setAttribute('aria-pressed', b === btn ? 'true' : 'false'));
        const target = document.getElementById('part-' + n + '-' + pk);
        if (target) {
          target.scrollIntoView({block: 'start', behavior: 'smooth'});
          target.classList.add('mc-flash');
          setTimeout(() => target.classList.remove('mc-flash'), 1400);
        }
      });
      bar.appendChild(btn);
    });
    vhead.appendChild(bar);
  }
  let part = null;
  v.steps.forEach(s => {
    if (s.part !== part) {
      part = s.part; const p = (v.parts && v.parts[part]) || [String(part), '', '', 0];
      const partSrc = (v.vid && p[2]) ? 'Video ' + n + ' from <a href="https://www.youtube.com/watch?v=' + encodeURIComponent(v.vid) + '&t=' + (Number(p[3]) || 0) + 's">' + esc(p[2]) + '</a> · ' : '';
      const pel = el('div', 'part', '<h2>' + esc(part) + ' · ' + esc(p[0]) + '</h2><p class="muted" style="margin:0">' + partSrc + 'Build-along: <a href="' + OB('build-along/' + (v.folder || '') + '/' + (p[1] || '')) + '">' + esc((v.folder || '') + '/' + (p[1] || '')) + '</a></p>');
      pel.id = 'part-' + n + '-' + part;
      root.appendChild(pel);
      if (p[4]) root.appendChild(partVisual(n, p[4]));
    }
    const c = card(v, s), vis = STEPVIS[n + ':' + s.id];
    const hasTrain = !!(s.kind === 'train' && c._trainPanel);
    if (hasTrain || vis) {   // the step's panel(s) go beside its code
      const main = el('div', 'qmain'), side = el('div', 'qvis');
      while (c.firstChild) main.appendChild(c.firstChild);
      if (hasTrain) side.appendChild(c._trainPanel);
      if (vis) {
        // a panel that throws loses only itself, never the page
        try { const vp = vis(n); side.appendChild(vp); unlockWire(vp, n, s, main.querySelector('textarea.code')); memeWire(vp, n + ':' + s.id); }
        catch (e) { console.error('panel ' + s.id, e); side.appendChild(el('p', 'muted', 'This panel hit an error: ' + esc(String(e && e.message || e)))); }
      }
      c.classList.add('withvis'); c.append(main, side);
      if (hasTrain) c._redrawTrain();
    }
    root.appendChild(c);
    if (x.hint[s.id]) showHints(c, s, x.hint[s.id]);
    if (s.kind === 'mac' || s.kind === 'train') showMac(c, n, s);
    else showLocal(c, n, s);
  });
  document.getElementById('phrase').textContent = phrase(n);
  document.getElementById('howto').textContent = 'Your code saves locally as you type. Tap "Submit and grade" to run all ' + v.steps.length + ' steps of video ' + n + ' on your Mac and save your grade.';
  renderGrade(n, GRADE[n]);
  summary();
  showLoad(n);
}
// per video: 'done', 'prog' or 'new' from one read of its grade and code docs at start. No entry: the read failed or has not finished.
const STATUS = {}, DRAWN = {};
const VMARK = {done: ['✓', 'done'], prog: ['◐', 'in progress'], new: ['○', 'not started']};
function gradeDone(n, g) {
  if (!g) return false;
  if (typeof g.done === 'boolean') return g.done;
  if (g.reqTotal != null && g.reqTotal > 0) return g.reqPassed === g.reqTotal;
  const ch = CHBYN[n], v = BYN[n];
  const reqIds = v ? v.steps.filter(s => !s.optional).map(s => s.id) : (ch && ch.requiredIds);
  if (reqIds && reqIds.length > 0 && g.steps) return reqIds.every(id => !!(g.steps[id] && g.steps[id].ok));
  const reqCount = v ? v.steps.filter(s => !s.optional).length : (ch ? (ch.requiredCount != null ? ch.requiredCount : ch.stepCount) : 0);
  return reqCount > 0 && g.passed === g.total && g.total === reqCount;
}
function statusOf(n, g, c) {
  if (gradeDone(n, g)) return 'done';
  return g || (c && c.code && Object.keys(c.code).length) || (c && c.local && Object.keys(c.local).length) ? 'prog' : 'new';
}
// a loaded video uses what this tab holds, so a Submit or a first save shows at once
function vstat(n) { return dbState !== 'on' ? undefined : LOAD[n] === 'ok' ? statusOf(n, GRADE[n], st(n)) : STATUS[n]; }
async function readStatus() {
  if (db && typeof db.status === 'function') {
    try {
      const m = await db.status();
      CHAPTERS.forEach(v => {
        const e = m[String(v.n)];
        if (!e) return;
        const g = e.grade;
        const k = gradeDone(v.n, g) ? 'done' : (g || e.hasCode ? 'prog' : 'new');
        STATUS[v.n] = k;
        if (LOAD[v.n] === 'ok' && k === 'done' && !GRADE[v.n]) delete LOAD[v.n];
      });
    } catch (e) {}
    nav();
    return;
  }
  for (const v of CHAPTERS) {
    try { const d = docs(v.n), [g, c] = await Promise.all([read(d.grade), read(d.code)]); STATUS[v.n] = statusOf(v.n, g, c); } catch (e) {}
  }
  nav();
}
function nav() {
  const box = document.getElementById('videos'); box.innerHTML = '';
  const mcOpen = Boolean(window.__CA_MC__ && window.__CA_MC__.isOpen());
  const mcb = el('button', 'mc-nav-btn', '⚡ Mission Control'); mcb.type = 'button';
  mcb.setAttribute('aria-pressed', mcOpen ? 'true' : 'false');
  mcb.addEventListener('click', () => {
    if (window.__CA_MC__) {
      if (window.__CA_MC__.isOpen()) window.__CA_MC__.close();
      else window.__CA_MC__.open('overview');
    }
  });
  box.appendChild(mcb);
  let marks = 0;
  const currCh = CHAPTERS.filter(v => v.track !== 'speedrun');
  const srCh = CHAPTERS.filter(v => v.track === 'speedrun');
  currCh.forEach(v => {
    const k = vstat(v.n); DRAWN[v.n] = k;
    const b = el('button', k ? k : null, (k ? VMARK[k][0] + ' ' : '') + v.n + ' · ' + esc(v.title)); b.type = 'button';
    if (k) { b.setAttribute('aria-label', v.n + ' · ' + v.title + ', ' + VMARK[k][1]); marks++; }
    b.setAttribute('aria-pressed', (!mcOpen && activeVideo === v.n) ? 'true' : 'false');
    b.addEventListener('click', () => { try { localStorage.setItem('ca-view', 'ex'); } catch (e) {} if (window.__CA_MC__ && window.__CA_MC__.isOpen()) window.__CA_MC__.close(); show(v.n, true); });
    box.appendChild(b);
  });
  if (srCh.length) {
    const grp = el('div', 'nav-track-group');
    const lbl = el('span', 'nav-track-lbl mono muted', 'Speedrun Tracks:');
    grp.appendChild(lbl);
    srCh.forEach(v => {
      const k = vstat(v.n); DRAWN[v.n] = k;
      const badge = v.badge || ('T' + v.n);
      const shortTitle = String(v.title || '').replace(/^Track\s+\d+\s*·\s*/i, '');
      const cls = ['speedrun-pill', k].filter(Boolean).join(' ');
      const b = el('button', cls, (k ? VMARK[k][0] + ' ' : '') + '<span class="sr-badge">' + esc(badge) + '</span> ' + esc(shortTitle)); b.type = 'button';
      if (k) { b.setAttribute('aria-label', badge + ' · ' + shortTitle + ', ' + VMARK[k][1]); marks++; }
      b.setAttribute('aria-pressed', (!mcOpen && activeVideo === v.n) ? 'true' : 'false');
      b.addEventListener('click', () => { try { localStorage.setItem('ca-view', 'ex'); } catch (e) {} if (window.__CA_MC__ && window.__CA_MC__.isOpen()) window.__CA_MC__.close(); show(v.n, true); });
      grp.appendChild(b);
    });
    box.appendChild(grp);
  }
  document.getElementById('vlegend').hidden = !marks;
}
window.__CA_NAV_SYNC__ = nav;
window.__CA_JUMP__ = async (video, step) => {
  const hasVideo = video != null && video !== '';
  const meta = hasVideo ? resolveChapter(video) : null;
  if (hasVideo && !meta) return false;
  if (window.__CA_MC__ && window.__CA_MC__.isOpen()) window.__CA_MC__.close();
  if (meta) {
    delete LOAD[meta.n];
    await show(meta.n, true);
  }
  if (step) {
    const target = document.getElementById('card-' + step);
    if (target) {
      target.scrollIntoView({block: 'start', behavior: 'smooth'});
      target.classList.add('mc-flash');
      setTimeout(() => target.classList.remove('mc-flash'), 1800);
    }
  }
  return true;
};
async function ensureChapter(n) {
  const meta = resolveChapter(n);
  if (!meta) throw new Error('Unknown chapter: ' + n);
  if (BYN[meta.n]) return BYN[meta.n];
  const B = window.__CA_BRIDGE__;
  if (!B || typeof B.loadChapterBundle !== 'function') throw new Error('Chapter loader bridge is unavailable.');
  await B.loadChapterBundle(meta.n, meta.bundle);
  if (!BYN[meta.n]) throw new Error('Chapter bundle did not register video ' + meta.n);
  return BYN[meta.n];
}
// one read: a try again on 'unavailable', and a 10 s limit. A missing doc gives null; an error throws.
async function read(p) {
  const get = () => db.doc(p).get();
  const go = get().catch(e => { if (!e || e.code !== 'unavailable') throw e; return new Promise(r => setTimeout(r, 400 + Math.random() * 600)).then(get); });
  const g = await Promise.race([go, new Promise((_, no) => setTimeout(() => no(new Error('timeout')), 10000))]);
  if (g && !g.exists && g.metadata && g.metadata.fromCache) throw new Error('not confirmed');
  const v = g && (g.data ? g.data() : g);
  return v == null ? null : JSON.parse(JSON.stringify(v));   // the db hands back frozen objects, so keep a copy the page can change
}
async function load(n) {
  if (!db || LOAD[n] === 'ok' || LOAD[n] === 'busy') return;
  LOAD[n] = 'busy';
  try {
    const d = docs(n);
    const [c, g, r, rn] = await Promise.all([read(d.code), read(d.grade), read(d.results), read(d.runs)]);
    const x = st(n);
    const isObj = o => o && typeof o === 'object' && !Array.isArray(o);
    if (isObj(c)) {
      if (isObj(c.code)) Object.assign(x.code, c.code);
      if (isObj(c.local)) Object.assign(x.local, c.local);
      if (isObj(c.hint)) Object.assign(x.hint, c.hint);
    }
    if (isObj(g) && isObj(g.steps)) GRADE[n] = g;
    if (isObj(r) && isObj(r.steps)) { RES[n] = r; hydrateResults(n); }
    if (isObj(rn) && isObj(rn.steps)) RUNS[n] = rn;
    LOAD[n] = 'ok';
    delete LOAD_ERR[n];
  } catch (e) {
    LOAD[n] = 'failed';
    LOAD_ERR[n] = String(e && e.message || e || 'unknown error');
    console.error('[code-along] load(' + n + ') failed:', e);
  }
}
async function loadShow(n) { const p = load(n); if (V && V.n === n) showLoad(n); await p; if (vstat(n) !== DRAWN[n]) nav(); if (V && V.n === n) render(); }
async function show(n, top) {
  const meta = resolveChapter(n) || CHAPTERS[0];
  if (!meta) return;
  const targetN = meta.n;
  activeVideo = targetN;
  try { localStorage.setItem('ca-video', String(targetN)); } catch (e) {}
  nav();
  if (top) document.getElementById('videos').scrollIntoView({block: 'start'});
  if (!BYN[targetN]) {
    V = null;
    document.getElementById('vhead').innerHTML = '<h2>Video ' + targetN + ': ' + esc(meta.title) + '</h2><p class="muted" style="margin:0">Loading ' + meta.stepCount + ' steps and visuals…</p>';
    releaseStepsDom();
    try {
      await ensureChapter(targetN);
    } catch (e) {
      if (activeVideo !== targetN) return;
      const box = el('div', 'fb no');
      box.append(el('b', null, 'Could not load Video ' + targetN), el('span', null, esc(String(e && e.message || e))));
      const retry = el('button', null, 'Try again'); retry.type = 'button';
      retry.addEventListener('click', () => show(targetN, false));
      box.appendChild(retry);
      document.getElementById('steps').innerHTML = '';
      document.getElementById('steps').appendChild(box);
      return;
    }
    if (activeVideo !== targetN) return;
  }
  V = BYN[targetN];
  const loadP = (db && LOAD[V.n] !== 'ok') ? load(V.n) : null;
  render();
  if (loadP) {
    showLoad(V.n);
    await loadP;
    if (vstat(V.n) !== DRAWN[V.n]) nav();
    if (V && V.n === targetN) render();
  }
}
document.getElementById('grade').addEventListener('click', submitAll);
// a tab shown again re-reads its code doc. It runs in the save queue, so no save of this tab lands between the read and the update.
const refreshing = {};
function refresh() {
  const n = V && V.n;
  if (!db || !n || LOAD[n] !== 'ok' || document.visibilityState === 'hidden' || refreshing[n]) return;
  refreshing[n] = 1;
  saving[n] = (saving[n] || Promise.resolve(true)).then(async () => {
    try {
      const d = docs(n), [c, g, r, rn] = await Promise.all([read(d.code), read(d.grade), read(d.results), read(d.runs)]), x = st(n);
      if (!V || V.n !== n || !BYN[n]) return true;
      if (r && r.steps) { RES[n] = r; hydrateResults(n); }
      if (rn && rn.steps) RUNS[n] = rn;
      if (g && g.steps) { GRADE[n] = g; renderGrade(n, g); }
      if (c) {
        BYN[n].steps.forEach(s => {
          const ta = document.getElementById(s.id + '-code'), card = document.getElementById('card-' + s.id);
          if (!ta || !card) return;
          const dirty = (changed[n] && changed[n].has(s.id)) || (localOnly[n] && localOnly[n].has(s.id)) || plain(ta.value) !== current(n, s);
          if (!dirty) {
            if (c.code && c.code[s.id] != null) x.code[s.id] = c.code[s.id];
            if (c.local && c.local[s.id] != null) x.local[s.id] = c.local[s.id];
            if (c.hint && c.hint[s.id] != null && c.hint[s.id] !== x.hint[s.id]) { x.hint[s.id] = c.hint[s.id]; showHints(card, s, x.hint[s.id]); }
            if (ta.value !== current(n, s)) { ta.value = current(n, s); ta.dispatchEvent(new Event('code')); }
          }
          if (s.kind === 'mac' || s.kind === 'train') showMac(card, n, s);
          else if (!dirty) showLocal(card, n, s);
        });
      }
      LIVE_UPD.forEach(f => { try { f(); } catch (e) {} });
      TRAIN_REDRAW.forEach(f => { try { f(); } catch (e) {} });
      summary(); await readStatus(); nav();
    } catch (e) {}
    finally { refreshing[n] = 0; }
    return true;
  });
}
document.addEventListener('visibilitychange', refresh);
window.addEventListener('focus', refresh);
function initFocusPomodoro() {
  const hdr = document.querySelector('main > header');
  if (!hdr || document.getElementById('ca-pomo')) return;
  const lbl = hdr.querySelector('.label');
  const bar = el('div', 'ca-head-bar');
  if (lbl) {
    lbl.replaceWith(bar);
    bar.appendChild(lbl);
  } else {
    hdr.prepend(bar);
  }
  const pill = el('div', 'ca-pomo');
  pill.id = 'ca-pomo';
  pill.innerHTML = '<span id="ca-pomo-dot" class="ca-pomo-dot" aria-hidden="true"></span>'
    + '<span class="muted">Focus (opt-in):</span>'
    + '<span id="ca-pomo-time" class="ca-pomo-time">25:00</span>'
    + '<button type="button" id="ca-pomo-toggle" class="ca-pomo-btn">Start</button>'
    + '<button type="button" id="ca-pomo-reset" class="ca-pomo-btn" title="Reset focus timer" aria-label="Reset focus timer">↺</button>';
  bar.appendChild(pill);

  let secs = 25 * 60, timer = null;
  const dot = pill.querySelector('#ca-pomo-dot');
  const timeEl = pill.querySelector('#ca-pomo-time');
  const toggleBtn = pill.querySelector('#ca-pomo-toggle');
  const resetBtn = pill.querySelector('#ca-pomo-reset');
  const paint = () => {
    const mm = String(Math.floor(secs / 60)).padStart(2, '0');
    const ss = String(secs % 60).padStart(2, '0');
    timeEl.textContent = mm + ':' + ss;
    dot.classList.toggle('on', !!timer);
    toggleBtn.textContent = timer ? 'Pause' : (secs === 0 ? 'Done' : 'Start');
  };
  toggleBtn.addEventListener('click', () => {
    if (timer) {
      clearInterval(timer); timer = null;
    } else {
      if (secs === 0) secs = 25 * 60;
      timer = setInterval(() => {
        if (secs > 0) { secs--; paint(); }
        else { clearInterval(timer); timer = null; paint(); }
      }, 1000);
    }
    paint();
  });
  resetBtn.addEventListener('click', () => {
    if (timer) { clearInterval(timer); timer = null; }
    secs = 25 * 60;
    paint();
  });
  paint();
}
initFocusPomodoro();
const initialHashVideo = (String(location && location.hash || '').match(/^#v(\d+)$/) || [])[1];
const initialSavedView = (() => {
  if (initialHashVideo) return 'ex';
  try { return localStorage.getItem('ca-view') || 'mc'; } catch (e) { return 'mc'; }
})();
const initialSavedMcTab = (() => {
  try { return localStorage.getItem('ca-mc-tab') || 'overview'; } catch (e) { return 'overview'; }
})();
const initialShowPromise = (() => {
  let n = 0;
  if (initialHashVideo) n = +initialHashVideo; else { try { n = +localStorage.getItem('ca-video') || 0; } catch (e) {} }
  const first = resolveChapter(n) || CHAPTERS[0];
  return first ? show(first.n, false) : Promise.resolve();
})();
// Intercept YouTube and ml-wiki build-along links in Antigravity MCP App mode
document.addEventListener('click', e => {
  const a = e.target && e.target.closest ? e.target.closest('a[href]') : null;
  const B = window.__CA_BRIDGE__;
  if (!a || !B || B.mode !== 'mcp') return;
  const href = a.getAttribute('href') || '';
  if (href.startsWith('https://') || href.startsWith('http://')) {
    e.preventDefault(); B.openExternal(href);
  } else if (href.startsWith('obsidian://open?vault=ml-wiki&file=')) {
    e.preventDefault();
    try {
      const rel = decodeURIComponent(href.slice('obsidian://open?vault=ml-wiki&file='.length));
      B.openBuildAlong(rel);
    } catch (err) {}
  }
});
(async () => {
  const B = window.__CA_BRIDGE__;
  try {
    const ok = B ? await B.ready : false;
    db = ok ? B.db : null;
    dbState = db ? 'on' : 'off';
  } catch (e) { db = null; dbState = 'off'; }
  if (B) {
    B.onNavigate(async (video, step, navObj) => {
      if (navObj && navObj.view === 'mission_control' && window.__CA_MC__) {
        window.__CA_MC__.open(navObj.tab || 'overview');
        return;
      }
      if (navObj && navObj.view === 'last' && !video && !step) {
        let savedView = 'mc';
        let savedTab = 'overview';
        try {
          savedView = localStorage.getItem('ca-view') || 'mc';
          savedTab = localStorage.getItem('ca-mc-tab') || 'overview';
        } catch (e) {}
        if (savedView === 'mc' && window.__CA_MC__) {
          if (!window.__CA_MC__.isOpen()) window.__CA_MC__.open(savedTab);
        } else if (window.__CA_MC__ && window.__CA_MC__.isOpen()) {
          window.__CA_MC__.close();
        }
        await readStatus();
        return;
      }
      if (window.__CA_MC__ && window.__CA_MC__.isOpen()) window.__CA_MC__.close();
      await readStatus();
      const meta = resolveChapter(video);
      if (meta) {
        delete LOAD[meta.n];
        await show(meta.n, true);
      }
      if (step) {
        const target = document.getElementById('card-' + step);
        if (target) {
          target.scrollIntoView({block: 'start', behavior: 'smooth'});
          target.classList.add('mc-flash');
          setTimeout(() => target.classList.remove('mc-flash'), 1800);
        }
      }
    });
  }
  await initialShowPromise;
  if (initialSavedView === 'mc' && window.__CA_MC__ && !window.__CA_MC__.isOpen()) {
    window.__CA_MC__.open(initialSavedMcTab);
  }
  if (db) { const p = loadShow(activeVideo); readStatus(); await p; } else if (V) render();
})();
