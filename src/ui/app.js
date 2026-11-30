const OB = f => 'obsidian://open?vault=ml-wiki&file=' + encodeURIComponent(f);
const BYN = {}; VIDEOS.forEach(v => { BYN[v.n] = v; });
const ST = {};    // per video: {code, local, hint}, saved to db codealong/code (video 1) or codealong/code-NN
const RES = {};   // per video: Mac results from db codealong/results-NN
const GRADE = {}; // per video: the last "Submit and grade"
let V = null, db = null;
let dbState = 'wait';   // 'wait' until local bridge answers, then 'on' or 'off'
const LOAD = {};        // per video: 'busy', 'ok' or 'failed'. Only 'ok' may save: a save replaces the whole record.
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
    bar.append(el('b', null, 'Your saved code did not load'), el('span', null, 'The boxes show the starter code and are locked. Your saved code is not changed.'));
    const again = el('button', null, 'Try again'); again.type = 'button'; again.addEventListener('click', () => loadShow(n)); bar.appendChild(again);
  } else if (dbState === 'off') bar.append(el('b', null, 'Saving is not available here'), el('span', null, 'The boxes do not show your saved code, and new code is not saved. Reload the page, or copy your code into chat.'));
  else if (off) bar.append(el('span', null, 'Loading your saved code…'));
  status.textContent = dbState === 'off' ? 'Saving is not available here. Copy your code into chat.' : failed ? 'Your saved code did not load. Nothing is saved until it loads.' : off ? 'Loading your saved code…' : 'Your code is saved for me to read.';
}

function el(tag, cls, html) { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
function esc(s) { return String(s).replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'})[c]); }
function docs(n) { const x = n === 1 ? '' : '-' + String(n).padStart(2, '0'); return {code: 'codealong/code' + x, grade: 'codealong/grade' + x, results: 'codealong/results' + x}; }
function st(n) { return ST[n] || (ST[n] = {code: {}, local: {}, hint: {}}); }
function phrase(n) { return 'Video ' + n + ' done'; }
function current(n, s) { const c = st(n).code[s.id]; return c != null ? c : s.box; }

// Typing code on a phone: the iPhone keyboard has no Tab key, and Smart Punctuation turns ' and " into curly quotes
function put(ta, s) { const a = ta.selectionStart, b = ta.selectionEnd; ta.value = ta.value.slice(0, a) + s + ta.value.slice(b); ta.selectionStart = ta.selectionEnd = a + s.length; }
function dedent(ta) { const a = ta.selectionStart, ls = ta.value.lastIndexOf('\n', a - 1) + 1, n = ta.value.slice(ls, ls + 4).match(/^ */)[0].length; ta.value = ta.value.slice(0, ls) + ta.value.slice(ls + n); ta.selectionStart = ta.selectionEnd = Math.max(ls, a - n); }
function newline(ta) { const a = ta.selectionStart, line = ta.value.slice(ta.value.lastIndexOf('\n', a - 1) + 1, a); put(ta, '\n' + line.match(/^ */)[0] + (/:\s*$/.test(line) ? '    ' : '')); }
function straightQuotes(ta) { if (!/[\u2018\u2019\u201C\u201D]/.test(ta.value)) return; const a = ta.selectionStart, b = ta.selectionEnd; ta.value = ta.value.replace(/[\u2018\u2019]/g, "'").replace(/[\u201C\u201D]/g, '"'); ta.setSelectionRange(a, b); }
function plain(s) { return s.replace(/[\u2018\u2019]/g, "'").replace(/[\u201C\u201D]/g, '"').replace(/\u2014/g, '--').replace(/\u2026/g, '...'); }

// All 175 steps run on the local Mac Python/PyTorch backend via __CA_BRIDGE__.runStep (zero Brython/CDN).

function showChecks(box, checks) {
  const n = checks.filter(c => c[1]).length;
  const ul = el('ul', 'checks');
  checks.forEach(c => { ul.appendChild(el('li', c[1] ? 'ok' : 'no', '<span class="m">' + (c[1] ? 'pass' : 'fail') + '</span><span>' + esc(c[0]) + (c[2] ? '<span class="err">' + esc(c[2]) + '</span>' : '') + '</span>')); });
  box.appendChild(el('b', null, n + ' of ' + checks.length + ' checks pass'));
  box.appendChild(ul);
  return n;
}
const RUNG = ['Hint 1 of 3', 'Hint 2 of 3', 'Hint 3 of 3: the answer'];
function showHints(card, s, k) {
  const box = card.querySelector('.hints'); box.innerHTML = '';
  if (k >= 1) box.appendChild(el('div', 'rung', '<span class="label">Hint 1 · clue</span><span>' + s.hint + '</span>'));
  if (k >= 2) { const r = el('div', 'rung', '<span class="label">Hint 2 · the lines with gaps</span>'); r.appendChild(el('pre', 'ref', esc(s.holes))); box.appendChild(r); }
  if (k >= 3) { const r = el('div', 'rung', '<span class="label">Hint 3 · the answer (type it in the box yourself)</span>'); r.appendChild(el('pre', 'ref', esc(s.answer))); box.appendChild(r); }
  const b = card.querySelector('.hintbtn');
  b.textContent = k < 3 ? RUNG[k] : 'All hints shown'; b.disabled = k >= 3;
}
// The Mac result of a PyTorch step, from db codealong/results-NN
function macResult(n, s) { const r = RES[n]; return r && r.steps && r.steps[s.id]; }
function macOk(n, s) { const r = macResult(n, s); return !!r && !r.error && r.total > 0 && r.pass === r.total && r.code === current(n, s); }
function showMac(card, n, s) {
  const box = card.querySelector('.mac'); box.innerHTML = '';
  const r = macResult(n, s); if (!r) return;
  const fb = el('div', 'fb');
  fb.appendChild(el('span', 'label', 'Mac check · ' + new Date(r.at || RES[n].at).toLocaleString()));
  if (r.error) { fb.className = 'fb no'; fb.appendChild(el('b', null, 'Your code did not run on the Mac')); fb.appendChild(el('pre', 'trace', esc(r.error))); }
  else { const k = showChecks(fb, r.checks); fb.className = 'fb ' + (k > 0 && k === r.checks.length ? 'ok' : 'no'); }
  showDebug(fb, r.out, r.names);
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
  // a Mac check that came after the submit, on the same code, replaces the "waits" row
  const rows = {};
  v.steps.forEach(s => {
    const x = g.steps[s.id] || {pass: 0, total: 0, ok: false, hint: 0}, r = macResult(n, s);
    rows[s.id] = s.kind === 'mac' && r && r.code === current(n, s) ? Object.assign({}, x, {pass: r.error ? 0 : r.pass, total: r.error ? 0 : r.total, ok: macOk(n, s), wait: false}) : x;
  });
  const passed = Object.values(rows).filter(x => x.ok).length;
  const box = el('div', 'fb ' + (passed === v.steps.length ? 'ok' : 'no'));
  box.appendChild(el('b', null, 'Grade: ' + passed + ' of ' + v.steps.length + ' steps pass'));
  box.appendChild(el('span', 'muted', 'Submitted ' + new Date(g.at).toLocaleString()));
  const tb = el('tbody');
  v.steps.forEach(s => {
    const x = rows[s.id];
    const tr = el('tr');
    const td = el('td'); const jump = el('button', 'link', s.id.toUpperCase() + ' · ' + esc(s.title)); jump.type = 'button';
    jump.addEventListener('click', () => document.getElementById('card-' + s.id).scrollIntoView({block: 'start'}));
    td.appendChild(jump); tr.appendChild(td);
    let txt = x.total ? x.pass + ' of ' + x.total : 'did not run';
    if (s.kind === 'mac') txt = x.wait ? (x.syntax === 'error' ? 'syntax error' : 'waits for the Mac') : txt + ' on the Mac';
    tr.appendChild(el('td', (s.kind === 'mac' ? '' : 'num ') + (x.ok ? 'okc' : 'noc'), txt));
    tr.appendChild(el('td', null, HINTNAME[x.hint || 0]));
    tb.appendChild(tr);
  });
  const wrap = el('div', 'tablewrap'); const t = el('table'); t.innerHTML = '<thead><tr><th>Step</th><th>Checks</th><th>Hints used</th></tr></thead>'; t.appendChild(tb); wrap.appendChild(t);
  box.appendChild(wrap);
  out.appendChild(box);
}
async function submitAll() {
  const v = V, n = v.n, x = st(n), vid = 'v' + String(n).padStart(2, '0');
  const btn = document.getElementById('grade'), out = document.getElementById('gradeout');
  btn.disabled = true; out.innerHTML = '<span class="muted">Grading ' + v.steps.length + ' steps locally…</span>';
  const steps = {};
  let idx = 0;
  for (const s of v.steps) {
    idx++;
    out.innerHTML = '<span class="muted">Grading step ' + idx + ' of ' + v.steps.length + ' (' + s.id.toUpperCase() + ')…</span>';
    const ta = document.getElementById(s.id + '-code');
    ta.value = plain(ta.value); if (ta.value !== current(n, s)) { mark(n, s.id); x.code[s.id] = ta.value; }
    const o = x.local[s.id] || {}, hint = x.hint[s.id] || 0;
    if (s.kind === 'mac') {
      let r = macResult(n, s);
      if (!r || r.code !== ta.value) {
        const m = await macRun({page: 'codealong', video: vid, step: s.id, code: ta.value});
        if (!m.off) {
          r = Object.assign({}, m.r, {code: ta.value, at: new Date().toISOString()});
          RES[n] = RES[n] || {}; RES[n].steps = Object.assign(RES[n].steps || {}, {[s.id]: r});
          saveResult(n, s.id, r);
          const cardEl = document.getElementById('card-' + s.id); if (cardEl) showMac(cardEl, n, s);
        }
      }
      if (r && r.code === ta.value) steps[s.id] = {kind: 'mac', pass: r.error ? 0 : r.pass, total: r.error ? 0 : r.total, ok: macOk(n, s), hint, runs: o.runs || 0};
      else steps[s.id] = {kind: 'mac', pass: 0, total: 0, ok: false, wait: true, hint, runs: o.runs || 0};
      continue;
    }
    const m = await macRun({page: 'codealong', video: vid, step: s.id, code: ta.value});
    const r = m.off ? {error: m.off, checks: []} : m.r;
    const pass = r.error ? 0 : r.checks.filter(c => c[1]).length, total = r.error ? 0 : r.checks.length;
    if (o.pass !== pass || o.total !== total) (localOnly[n] || (localOnly[n] = new Set())).add(s.id);
    x.local[s.id] = Object.assign({}, o, {pass, total});
    LOCALCHK[n + ':' + s.id] = {checks: r.checks, error: r.error, code: ta.value};
    if (!r.error) LOCALRES[n + ':' + s.id] = r.names || [];
    steps[s.id] = {kind: 'here', pass, total, ok: total > 0 && pass === total, hint, runs: o.runs || 0};
  }
  LIVE_UPD.forEach(f => { try { f(); } catch (e) {} });
  const g = {at: new Date().toISOString(), passed: Object.values(steps).filter(y => y.ok).length, total: v.steps.length, steps};
  GRADE[n] = g; renderGrade(n, g); summary(); nav();
  let ok = await save(n);
  if (ok && db) { try { await db.doc(docs(n).grade).set(g); } catch (e) { ok = false; } } else ok = false;
  out.appendChild(el('p', ok ? null : 'muted', ok ? 'Saved locally on your Mac.' : 'The grade did not save. Check the local server connection.'));
  btn.disabled = false;
}
function summary() {
  const v = V, n = v.n, x = st(n);
  const passed = v.steps.filter(s => s.kind === 'mac' ? macOk(n, s) : (x.local[s.id] && x.local[s.id].total > 0 && x.local[s.id].pass === x.local[s.id].total)).length;
  const mac = v.steps.filter(s => s.kind === 'mac' && !macOk(n, s)).length;
  document.getElementById('sum').textContent = 'Video ' + n + ': passed ' + passed + ' of ' + v.steps.length + ' steps.' + (mac ? ' ' + mac + ' PyTorch step' + (mac > 1 ? 's' : '') + ' still need a pass on the Mac.' : '');
}
function testsView(checks) {
  const lines = checks.split('\n'), tests = [], help = []; let n = 0;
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
  const head = '# Run checks runs the code from earlier steps, then your box, then these tests.' + (checks.includes('_close(') ? '\n# _close(a, b, tol) is True when abs(a - b) <= tol (tol defaults to 1e-6)' : '');
  return {text: [head].concat(tests).join('\n\n'), help: help.join('\n')};
}
function card(v, s) {
  const n = v.n, x = st(n);
  const c = el('div', 'q'); c.id = 'card-' + s.id;
  c.appendChild(el('div', 'meta', '<span class="mono muted">' + s.id.toUpperCase() + '</span> · <a class="watch" href="https://www.youtube.com/watch?v=' + v.vid + '&t=' + s.t + 's">Watch ' + s.at + '</a>' + (s.kind === 'mac' ? '<span class="kind">PyTorch · checked on the Mac</span>' : '')));
  c.appendChild(el('div', 'text', esc(s.title)));
  c.appendChild(el('div', 'task', s.say));
  if (s.given) {
    const det = el('details', 'given'); det.appendChild(el('summary', null, 'Code from earlier steps (' + s.given.split('\n').length + ' lines)'));
    det.appendChild(el('pre', 'ref', esc(s.given))); c.appendChild(det);
  }
  const ta = el('textarea', 'code'); ta.id = s.id + '-code';
  ta.spellcheck = false; ta.setAttribute('autocapitalize', 'off'); ta.setAttribute('autocorrect', 'off'); ta.setAttribute('autocomplete', 'off');
  ta.setAttribute('aria-label', 'Your code for ' + s.id.toUpperCase());
  ta.value = current(n, s); ta.rows = Math.min(30, s.box.split('\n').length + 2);
  // save 1.5 s after the typing stops, so typed code survives a reload
  let timer = null;
  const later = () => { clearTimeout(timer); timer = setTimeout(() => { x.code[s.id] = plain(ta.value); save(n, s.id); }, 1500); ta.dispatchEvent(new Event('code')); };   // 'code': a panel rescans its unlocks
  ta.addEventListener('keydown', e => {
    if (e.key === 'Tab') { e.preventDefault(); if (e.shiftKey) dedent(ta); else put(ta, '    '); later(); }
    else if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); newline(ta); later(); }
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
  tdet.appendChild(el('summary', null, 'Tests that Run checks runs (' + (s.checks.split('_chk(').length - 1) + ')'));
  tdet.appendChild(el('pre', 'ref', esc(tv.text)));
  if (tv.help) { const hd = el('details'); hd.appendChild(el('summary', null, 'Helper code the tests use (can give away the answer)')); hd.appendChild(el('pre', 'ref', esc(tv.help))); tdet.appendChild(hd); }
  c.appendChild(tdet);
  const row = el('div', 'row');
  const go = el('button', null, 'Run checks'); go.type = 'button';
  const hb = el('button', 'hintbtn', RUNG[0]); hb.type = 'button';
  const reset = el('button', null, 'Reset to starter'); reset.type = 'button';
  row.append(go, hb, reset);
  if (window.__CA_BRIDGE__ && window.__CA_BRIDGE__.canUpdateContext()) {
    const ask = el('button', 'chatbtn', 'Send to chat'); ask.type = 'button';
    ask.addEventListener('click', async () => {
      const r = s.kind === 'mac' ? macResult(n, s) : LOCALCHK[n + ':' + s.id];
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
  if (s.kind === 'mac') c.appendChild(el('div', 'out mac'));
  reset.addEventListener('click', () => { ta.value = s.box; later(); });
  hb.addEventListener('click', () => { x.hint[s.id] = Math.min(3, (x.hint[s.id] || 0) + 1); showHints(c, s, x.hint[s.id]); save(n, s.id); });
  // an error in a run shows in the card and never leaves the button off
  go.addEventListener('click', () => runIt().catch(e => { out.appendChild(el('div', 'fb no', 'The page hit an error: ' + esc(String(e && e.message || e)))); go.disabled = false; }));
  async function runIt() {
    ta.value = plain(ta.value); x.code[s.id] = ta.value; mark(n, s.id);
    out.innerHTML = '';
    const box = el('div', 'fb'); out.appendChild(box);
    go.disabled = true; box.appendChild(el('span', 'muted', 'Running locally on your Mac…'));
    const m = await macRun({page: 'codealong', video: 'v' + String(n).padStart(2, '0'), step: s.id, code: ta.value});
    box.innerHTML = '';
    if (m.off) {
      box.className = 'fb no'; box.appendChild(el('b', null, 'Local Python runner unavailable')); box.appendChild(el('span', null, m.off));
    } else if (s.kind === 'mac') {
      const res = Object.assign({}, m.r, {code: ta.value, at: new Date().toISOString()});
      RES[n] = RES[n] || {}; RES[n].steps = Object.assign(RES[n].steps || {}, {[s.id]: res});
      LIVE_UPD.forEach(f => { try { f(); } catch (e) {} });
      box.appendChild(el('span', 'muted', 'Ran on your Mac in ' + res.secs + ' s. The result is below.'));
      saveResult(n, s.id, res);
      const o = x.local[s.id] || {}; noteRun(n, s, res.error ? 0 : res.pass, res.error ? 0 : res.total);
      showMac(c, n, s);
    } else {
      const r = m.r;
      if (r.error) { box.className = 'fb no'; box.appendChild(el('b', null, 'Your code did not run')); box.appendChild(el('pre', 'trace', esc(r.error))); noteRun(n, s, 0, 0); }
      else { const k = showChecks(box, r.checks); box.className = 'fb ' + (k > 0 && k === r.checks.length ? 'ok' : 'no'); noteRun(n, s, k, r.checks.length); }
      showDebug(box, r.out, r.names);
      LOCALCHK[n + ':' + s.id] = {checks: r.checks, error: r.error, code: ta.value};
      if (!r.error) { LOCALRES[n + ':' + s.id] = r.names || []; LIVE_UPD.forEach(f => { try { f(); } catch (e) {} }); }
    }
    summary();
    const ok = await Promise.race([save(n, s.id), new Promise(r => setTimeout(() => r(false), 20000))]);
    box.appendChild(el('span', 'muted', ok ? 'Saved locally.' : 'Not saved. Check the local server connection.'));
    go.disabled = false;
  }
  return c;
}
function render() {
  const v = V, n = v.n, x = st(n);
  const root = document.getElementById('steps'); root.innerHTML = ''; LIVE_UPD = [];
  const mac = v.steps.filter(s => s.kind === 'mac').length;
  document.getElementById('vhead').innerHTML = '<h2>Video ' + n + ': ' + esc(v.title) + '</h2><p class="muted" style="margin:0">' + v.steps.length + ' steps. ' + (mac ? mac + ' of them use PyTorch and are checked on the Mac.' : 'All of them run in this page.') + ' <a href="https://www.youtube.com/watch?v=' + v.vid + '">Open the video</a></p>';
  let part = null;
  v.steps.forEach(s => {
    if (s.part !== part) {
      part = s.part; const p = v.parts[part];
      root.appendChild(el('div', 'part', '<h2>' + part + ' · ' + esc(p[0]) + '</h2><p class="muted" style="margin:0">Video ' + n + ' from <a href="https://www.youtube.com/watch?v=' + v.vid + '&t=' + p[3] + 's">' + p[2] + '</a> · Build-along: <a href="' + OB('build-along/' + v.folder + '/' + p[1]) + '">' + v.folder + '/' + p[1] + '</a></p>'));
      if (p[4]) root.appendChild(partVisual(n, p[4]));
    }
    const c = card(v, s), vis = STEPVIS[n + ':' + s.id];
    if (vis) {   // the step's panel goes beside its code
      const main = el('div', 'qmain'), side = el('div', 'qvis');
      while (c.firstChild) main.appendChild(c.firstChild);
      // a panel that throws loses only itself, never the page
      try { side.appendChild(vis(n)); unlockWire(side.firstChild, n, s, main.querySelector('textarea.code')); memeWire(side.firstChild, n + ':' + s.id); }
      catch (e) { console.error('panel ' + s.id, e); side.appendChild(el('p', 'muted', 'This panel hit an error: ' + esc(String(e && e.message || e)))); }
      c.classList.add('withvis'); c.append(main, side);
    }
    root.appendChild(c);
    if (x.hint[s.id]) showHints(c, s, x.hint[s.id]);
    if (s.kind === 'mac') showMac(c, n, s);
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
function statusOf(n, g, c) {
  if (g && g.passed === g.total && g.total === BYN[n].steps.length) return 'done';
  return g || (c && c.code && Object.keys(c.code).length) || (c && c.local && Object.keys(c.local).length) ? 'prog' : 'new';
}
// a loaded video uses what this tab holds, so a Submit or a first save shows at once
function vstat(n) { return dbState !== 'on' ? undefined : LOAD[n] === 'ok' ? statusOf(n, GRADE[n], st(n)) : STATUS[n]; }
async function readStatus() {
  if (db && typeof db.status === 'function') {
    try {
      const m = await db.status();
      VIDEOS.forEach(v => {
        const e = m[String(v.n)];
        if (!e) return;
        const g = e.grade;
        const k = (g && g.passed === g.total && g.total === BYN[v.n].steps.length) ? 'done' : (g || e.hasCode ? 'prog' : 'new');
        STATUS[v.n] = k;
        if (LOAD[v.n] === 'ok' && k === 'done' && !GRADE[v.n]) delete LOAD[v.n];
      });
    } catch (e) {}
    nav();
    return;
  }
  for (const v of VIDEOS) {
    try { const d = docs(v.n), [g, c] = await Promise.all([read(d.grade), read(d.code)]); STATUS[v.n] = statusOf(v.n, g, c); } catch (e) {}
  }
  nav();
}
function nav() {
  const box = document.getElementById('videos'); box.innerHTML = '';
  let marks = 0;
  VIDEOS.forEach(v => {
    const k = vstat(v.n); DRAWN[v.n] = k;
    const b = el('button', k ? k : null, (k ? VMARK[k][0] + ' ' : '') + v.n + ' · ' + esc(v.title)); b.type = 'button';
    if (k) { b.setAttribute('aria-label', v.n + ' · ' + v.title + ', ' + VMARK[k][1]); marks++; }
    b.setAttribute('aria-pressed', V && V.n === v.n ? 'true' : 'false');
    b.addEventListener('click', () => show(v.n, true));
    box.appendChild(b);
  });
  document.getElementById('vlegend').hidden = !marks;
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
    const [c, g, r] = await Promise.all([read(d.code), read(d.grade), n === 1 ? null : read(d.results)]);
    const x = st(n);
    if (c && c.code) { Object.assign(x.code, c.code); Object.assign(x.local, c.local || {}); Object.assign(x.hint, c.hint || {}); }
    if (g && g.steps) GRADE[n] = g;
    if (r && r.steps) RES[n] = r;
    LOAD[n] = 'ok';
  } catch (e) { LOAD[n] = 'failed'; }
}
async function loadShow(n) { const p = load(n); if (V.n === n) showLoad(n); await p; if (vstat(n) !== DRAWN[n]) nav(); if (V.n === n) render(); }
async function show(n, top) {
  V = BYN[n] || VIDEOS[0];
  try { localStorage.setItem('ca-video', String(V.n)); } catch (e) {}
  nav(); render();
  if (top) document.getElementById('videos').scrollIntoView({block: 'start'});
  if (db && LOAD[V.n] !== 'ok') await loadShow(V.n);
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
      const d = docs(n), [c, g, r] = await Promise.all([read(d.code), read(d.grade), n === 1 ? null : read(d.results)]), x = st(n);
      if (V.n !== n) return true;
      if (r && r.steps) RES[n] = r;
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
          if (s.kind === 'mac') showMac(card, n, s);
        });
      }
      LIVE_UPD.forEach(f => { try { f(); } catch (e) {} });
      summary(); await readStatus(); nav();
    } catch (e) {}
    finally { refreshing[n] = 0; }
    return true;
  });
}
document.addEventListener('visibilitychange', refresh);
window.addEventListener('focus', refresh);
(() => {
  let n = 0;
  const h = (location.hash.match(/^#v(\d+)$/) || [])[1];
  if (h) n = +h; else { try { n = +localStorage.getItem('ca-video') || 0; } catch (e) {} }
  show(BYN[n] ? n : VIDEOS[0].n, false);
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
    const rel = decodeURIComponent(href.slice('obsidian://open?vault=ml-wiki&file='.length));
    B.openBuildAlong(rel);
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
    B.onNavigate(async (video, step) => {
      await readStatus();
      if (video && BYN[video]) {
        delete LOAD[video];
        await show(video, true);
      }
      if (step) {
        const target = document.getElementById('card-' + step);
        if (target) target.scrollIntoView({block: 'start', behavior: 'smooth'});
      }
    });
  }
  if (db) { const p = loadShow(V.n); readStatus(); await p; } else render();
})();
