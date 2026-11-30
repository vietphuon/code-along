"""Build ~/code/_notes/speedrun-codealong.html: a code-along of Zero to Hero videos 1 to 9, in small steps.

Each step says in words what to write, links to the moment in the video, and has a 3-rung hint ladder
(clue, lines with gaps, full answer). The given code comes from the reference, so each step stands alone.
The steps live in ~/code/_notes/codealong/v01.py ... v09.py; the step format and self-test are in ca_lib.py.
Reference code is Andrej Karpathy's (MIT), from ~/code/ml-wiki/build-along.

Plain Python steps ('here') run in the page with Brython. PyTorch steps ('mac') get a syntax check in the page,
and speedrun-codealong-grade.py runs their checks on the Mac. Saves go to db codealong/code (video 1) and
codealong/code-NN (videos 2 to 9); Mac results go to codealong/results-NN.

Run:  python3 ~/code/_notes/speedrun-codealong-build.py                build the page
      python3 ~/code/_notes/speedrun-codealong-build.py --test [v02]   also self-test all videos, or the ones named
"""
import importlib, json, pathlib, sys

HOME = pathlib.Path.home()
SRC = HOME / 'code/_notes/speedrun-checkup.html'
OUT = HOME / 'code/_notes/speedrun-codealong.html'
LIB = HOME / 'code/_notes/codealong'
sys.path.insert(0, str(LIB))
import ca_lib, visuals

VIDEOS = [importlib.import_module(p.stem).V for p in sorted(LIB.glob('v[0-9][0-9].py'))]
VIDEOS.sort(key=lambda v: v.n)

lines = SRC.read_text().split('\n')

# ---------- Page ----------
head = '\n'.join(lines[:61]).replace('<title>Speedrun Concept Check</title>', '<title>Zero to Hero Code-Along</title>')
assert '<title>Zero to Hero Code-Along</title>' in head

css = '''<style>
.code{width:100%;box-sizing:border-box;font-family:var(--mono);font-size:13px;line-height:1.5;padding:10px 12px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--fg);tab-size:4;white-space:pre;overflow:auto;resize:vertical}
.code:focus-visible{outline:2px solid var(--seen);outline-offset:1px}
.keys{display:none;gap:8px;position:sticky;top:0;z-index:1;background:var(--card);padding:4px 0}
.keys button{font-family:var(--mono);padding:8px 16px}
@media (pointer:coarse){.q:has(.code:focus) .keys{display:flex}}
.task{max-width:68ch}
.watch{font-family:var(--mono);font-size:13px}
.part{display:grid;gap:6px;margin-top:10px}
.part h2{margin:0}
details.given summary{cursor:pointer;color:var(--muted);font-size:14px}
details.given pre{margin:8px 0 0}
.hints{display:grid;gap:8px}
.hints:empty{display:none}
.hints .rung{display:grid;gap:4px;font-size:14px}
.checks{display:grid;gap:4px;margin:0;padding:0;list-style:none;font-size:14px}
.checks li{display:flex;gap:8px;align-items:baseline}
.checks .m{font-family:var(--mono);font-weight:600;flex:none}
.checks .ok .m{color:var(--proven)} .checks .no .m{color:var(--gap)}
.checks .err{display:block;font-family:var(--mono);font-size:12px;color:var(--muted)}
.trace{font-family:var(--mono);font-size:12px;white-space:pre-wrap;color:var(--gap);margin:0;overflow-x:auto}
.ref{font-family:var(--mono);font-size:12.5px;line-height:1.5;white-space:pre;overflow-x:auto;margin:0;padding:10px 12px;border:1px dashed var(--line);border-radius:8px}
.out{display:grid;gap:8px}
.out:empty{display:none}
button.link{background:none;border:0;padding:0;font-weight:400;text-align:left;color:var(--fg);text-decoration:underline;text-underline-offset:2px}
.okc{color:var(--proven)} .noc{color:var(--gap)}
#gradeout table{min-width:0} #gradeout td{vertical-align:top} #gradeout td.num{white-space:nowrap}
#videos button{font-weight:500}
#videos button[aria-pressed="true"]{border-color:var(--seen);background:var(--pick);font-weight:700}
.kind{font-size:13px;color:var(--started)}
''' + ca_lib.DEBUG_CSS + ca_lib.SIG_CSS + visuals.CSS + '''</style>'''

markup = '''<main>
  <header style="display:grid;gap:10px">
    <span class="label">Zero to Hero · videos 1 to 9</span>
    <h1>Zero to Hero Code-Along</h1>
    <p>You build the code of each video along with the video, one small step at a time. Each step says what to write, and links to the moment in the video where Karpathy writes it. Watch that part, then type the code in the box.</p>
    <p>If you do not remember, tap Hint. Hint 1 gives a clue. Hint 2 gives the lines with gaps. Hint 3 gives the full answer. The answer never goes into the box for you: you type it.</p>
    <p>The page cannot run PyTorch itself. On a PyTorch step, "Run checks" sends your code to this Mac through the Claude app, and the result shows in a few seconds. In a browser or on the iPhone, you get a syntax check, and the real checks run when you reply in chat.</p>
    <p class="muted">Each step starts from working code, so a miss in one step does not break the next. "Code from earlier steps" shows what runs before your box. The first run loads Python, which takes a few seconds. A loop that never ends freezes the page, so reload it if that happens.</p>
    <p class="muted">To debug, add <span class="mono">print()</span> lines to your code. Under the result, you see what your code printed and the names it set, with each value or tensor shape. On a PyTorch step, you see them after the Mac check.</p>
    <p class="muted">Enter keeps the indent of the line, and adds 4 spaces after a colon. On a phone, Tab and Untab keys show above the box while you type. Curly quotes from the iPhone keyboard change back to straight quotes.</p>
  </header>
  <nav id="videos" class="row" aria-label="Videos"></nav>
  <div id="vhead" style="display:grid;gap:6px"></div>
  <div id="steps" style="display:grid;gap:14px"></div>
  <section class="result" aria-live="polite">
    <h2>Your progress</h2>
    <p id="sum"></p>
    <p class="muted" id="status">Your saved code loads here after the page opens.</p>
    <p id="howto"></p>
    <div class="row"><button type="button" id="grade">Submit and grade</button></div>
    <div id="gradeout" class="out"></div>
    <p>Then reply in chat: <span class="mono" id="phrase"></span></p>
  </section>
</main>'''

js = r'''
const OB = f => 'obsidian://open?vault=ml-wiki&file=' + encodeURIComponent(f);
const BRY = 'https://cdnjs.cloudflare.com/ajax/libs/brython/3.13.0/';
const BYN = {}; VIDEOS.forEach(v => { BYN[v.n] = v; });
const ST = {};    // per video: {code, local, hint}, saved to db codealong/code (video 1) or codealong/code-NN
const RES = {};   // per video: Mac results from db codealong/results-NN
const GRADE = {}; // per video: the last "Submit and grade"
let V = null, db = null, loaded = {};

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

// Brython loads on the first run: about 5 MB, then cached
let bryReady = null;
function loadScript(src) { return new Promise((ok, bad) => { const s = document.createElement('script'); s.src = src; s.onload = ok; s.onerror = () => bad(new Error('could not load ' + src)); document.head.appendChild(s); }); }
function brythonReady() {
  if (!bryReady) bryReady = loadScript(BRY + 'brython.min.js').then(() => loadScript(BRY + 'brython_stdlib.min.js')).then(() => { brython({debug: 0}); __BRYTHON__.runPythonSource(STDOUT_PY, {name: 'stdout'}); });
  return bryReady;
}
// off = lines of given code before the box, so that line numbers in an error match the box
// The program a 'here' step runs, the same as ca_lib.program: off counts the given code and the MARK line
function pageProgram(s, code) {
  return {src: (s.given ? s.given + '\n' : '') + MARK + code + '\n_src = ' + JSON.stringify(code) + '\n' + NAMES + CHECK_HEAD + s.checks + TAIL_PAGE,
          off: (s.given ? s.given.split('\n').length : 0) + 1};
}
function runPython(src, off) {
  window.DRILL_OUT = null; window.CA_NAMES = null; PR = ''; PRCUT = 0;
  try { __BRYTHON__.runPythonSource(src, {name: 'step_' + Date.now()}); return {checks: window.DRILL_OUT || [], names: window.CA_NAMES || [], out: printed()}; }
  catch (e) {
    let t = '';
    try { t = String(__BRYTHON__.error_trace(e)); } catch (x) { t = (e.__class__ ? e.__class__.__name__ + ': ' : '') + (e.args ? String(e.args[0]) : String(e)); }
    t = t.replace(/File "[^"]*"/g, 'your code').replace(/line (\d+)/g, (m, n) => +n > off ? 'line ' + (n - off) : 'the code from earlier steps');
    return {error: t.trim(), out: printed()};
  }
}
// PyTorch steps: parse the code without running it
const SYN = "from browser import window\ntry:\n    compile(window.CA_SRC, 'step', 'exec')\n    window.CA_SYN = ''\nexcept SyntaxError as e:\n    window.CA_SYN = [e.lineno or 0, e.msg, e.text or '']\n";
function syntaxCheck(src, off) {
  window.CA_SRC = src; window.CA_SYN = null;
  try { __BRYTHON__.runPythonSource(SYN, {name: 'syn_' + Date.now()}); } catch (e) { return {error: 'The syntax check did not run.'}; }
  const r = window.CA_SYN;
  if (r === '') return {ok: true};
  if (!r) return {error: 'The syntax check did not run.'};
  return {ok: false, line: r[0] - off, msg: r[1], text: String(r[2] || '').replace(/\s+$/, '')};
}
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
function save(n) {
  saving[n] = (saving[n] || Promise.resolve(true)).then(async () => {
    const status = document.getElementById('status');
    if (!db) { if (V && V.n === n) status.textContent = 'Saving is not available here. Copy your code into chat.'; return false; }
    const x = st(n);
    try { await db.doc(docs(n).code).set({ code: x.code, local: x.local, hint: x.hint, at: new Date().toISOString() }); if (V && V.n === n) status.textContent = 'Saved.'; return true; }
    catch (e) { if (V && V.n === n) status.textContent = 'The save failed. Copy your code into chat.'; return false; }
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
  const v = V, n = v.n, x = st(n);
  const btn = document.getElementById('grade'), out = document.getElementById('gradeout');
  btn.disabled = true; out.innerHTML = '<span class="muted">Loading Python…</span>';
  try { await brythonReady(); } catch (e) { out.innerHTML = '<b>Python did not load.</b>'; btn.disabled = false; return; }
  out.innerHTML = '<span class="muted">Grading ' + v.steps.length + ' steps…</span>';
  const steps = {};
  for (const s of v.steps) {
    await new Promise(r => setTimeout(r, 0));
    const ta = document.getElementById(s.id + '-code');
    ta.value = plain(ta.value); x.code[s.id] = ta.value;
    const o = x.local[s.id] || {}, hint = x.hint[s.id] || 0;
    if (s.kind === 'mac') {
      const r = macResult(n, s), fresh = r && r.code === ta.value;
      if (fresh) steps[s.id] = {kind: 'mac', pass: r.error ? 0 : r.pass, total: r.error ? 0 : r.total, ok: macOk(n, s), hint, runs: o.runs || 0};
      else { const y = syntaxCheck((s.given ? s.given + '\n' : '') + ta.value, s.given ? s.given.split('\n').length : 0); steps[s.id] = {kind: 'mac', pass: 0, total: 0, ok: false, wait: true, syntax: y.ok ? 'ok' : 'error', hint, runs: o.runs || 0}; }
      continue;
    }
    const p = pageProgram(s, ta.value), r = runPython(p.src, p.off);
    const pass = r.error ? 0 : r.checks.filter(c => c[1]).length, total = r.error ? 0 : r.checks.length;
    x.local[s.id] = Object.assign({}, o, {pass, total});   // keeps the time and count of the learner's own runs
    steps[s.id] = {kind: 'here', pass, total, ok: total > 0 && pass === total, hint, runs: o.runs || 0};
  }
  const g = {at: new Date().toISOString(), passed: Object.values(steps).filter(y => y.ok).length, total: v.steps.length, steps};
  GRADE[n] = g; renderGrade(n, g); summary();
  let ok = await save(n);
  if (ok && db) { try { await db.doc(docs(n).grade).set(g); } catch (e) { ok = false; } } else ok = false;
  const waits = Object.values(steps).filter(y => y.wait).length;
  out.appendChild(el('p', ok ? null : 'muted', ok ? 'Saved. Reply <span class="mono">' + phrase(n) + '</span> in chat, and I read your grade' + (waits ? ' and run the ' + waits + ' PyTorch step' + (waits > 1 ? 's' : '') + ' on the Mac.' : '.') : 'The grade is not saved. Copy your code into chat.'));
  btn.disabled = false;
}
function summary() {
  const v = V, n = v.n, x = st(n);
  const passed = v.steps.filter(s => s.kind === 'mac' ? macOk(n, s) : (x.local[s.id] && x.local[s.id].total > 0 && x.local[s.id].pass === x.local[s.id].total)).length;
  const mac = v.steps.filter(s => s.kind === 'mac' && !macOk(n, s)).length;
  document.getElementById('sum').textContent = 'Video ' + n + ': passed ' + passed + ' of ' + v.steps.length + ' steps.' + (mac ? ' ' + mac + ' PyTorch step' + (mac > 1 ? 's' : '') + ' still need a pass on the Mac.' : '');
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
  const later = () => { clearTimeout(timer); timer = setTimeout(() => { x.code[s.id] = plain(ta.value); save(n); }, 1500); ta.dispatchEvent(new Event('code')); };   // 'code': a panel rescans its unlocks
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
  const row = el('div', 'row');
  const go = el('button', null, 'Run checks'); go.type = 'button';
  const hb = el('button', 'hintbtn', RUNG[0]); hb.type = 'button';
  const reset = el('button', null, 'Reset to starter'); reset.type = 'button';
  row.append(go, hb, reset); c.appendChild(row);
  c.appendChild(el('div', 'hints'));
  const out = el('div', 'out'); c.appendChild(out);
  if (s.kind === 'mac') c.appendChild(el('div', 'out mac'));
  reset.addEventListener('click', () => { ta.value = s.box; later(); });
  hb.addEventListener('click', () => { x.hint[s.id] = Math.min(3, (x.hint[s.id] || 0) + 1); showHints(c, s, x.hint[s.id]); save(n); });
  // an error in a run shows in the card and never leaves the button off
  go.addEventListener('click', () => runIt().catch(e => { out.appendChild(el('div', 'fb no', 'The page hit an error: ' + esc(String(e && e.message || e)))); go.disabled = false; }));
  async function runIt() {
    ta.value = plain(ta.value); x.code[s.id] = ta.value;
    out.innerHTML = '';
    const box = el('div', 'fb'); out.appendChild(box);
    go.disabled = true; box.appendChild(el('span', 'muted', 'Loading Python…'));
    try { await brythonReady(); } catch (e) { box.innerHTML = '<b>Python did not load.</b><span>' + esc(e.message) + '</span>'; go.disabled = false; return; }
    box.innerHTML = '';
    const pre = s.given ? s.given + '\n' : '', off = s.given ? s.given.split('\n').length : 0;
    if (s.kind === 'mac') {
      const r = syntaxCheck(pre + ta.value, off);
      if (r.error) { box.className = 'fb no'; box.appendChild(el('b', null, r.error)); }
      else if (!r.ok) { box.className = 'fb no'; box.appendChild(el('b', null, 'Syntax error ' + (r.line > 0 ? 'on line ' + r.line : 'in the code from earlier steps'))); box.appendChild(el('pre', 'trace', esc(r.msg + (r.text ? '\n' + r.text : '')))); }
      else {
        box.appendChild(el('span', 'muted', 'Running on the Mac…'));
        const m = await macRun({page: 'codealong', video: 'v' + String(n).padStart(2, '0'), step: s.id, code: ta.value});
        box.innerHTML = '';
        if (m.off) { box.className = 'fb'; box.appendChild(el('b', null, 'Syntax OK')); box.appendChild(el('span', null, 'Mac check is off. ' + m.off + ' Your code still saves for ' + phrase(n) + '.')); }
        else {
          const res = Object.assign({}, m.r, {code: ta.value, at: new Date().toISOString()});
          RES[n] = RES[n] || {}; RES[n].steps = Object.assign(RES[n].steps || {}, {[s.id]: res});
          LIVE_UPD.forEach(f => { try { f(); } catch (e) {} });
          box.appendChild(el('span', 'muted', 'Ran on the Mac in ' + res.secs + ' s. The result is below.'));
          saveResult(n, s.id, res);
        }
      }
      const o = x.local[s.id] || {}; noteRun(n, s, o.pass || 0, o.total || 0);
      showMac(c, n, s);
    } else {
      const p = pageProgram(s, ta.value), r = runPython(p.src, p.off);
      if (r.error) { box.className = 'fb no'; box.appendChild(el('b', null, 'Your code did not run')); box.appendChild(el('pre', 'trace', esc(r.error))); noteRun(n, s, 0, 0); }
      else { const k = showChecks(box, r.checks); box.className = 'fb ' + (k > 0 && k === r.checks.length ? 'ok' : 'no'); noteRun(n, s, k, r.checks.length); }
      showDebug(box, r.out, r.names);
      LOCALCHK[n + ':' + s.id] = {checks: r.checks, error: r.error, code: ta.value};
      if (!r.error) { LOCALRES[n + ':' + s.id] = r.names || []; LIVE_UPD.forEach(f => { try { f(); } catch (e) {} }); }   // a panel can draw what this run set
    }
    summary();
    const ok = await Promise.race([save(n), new Promise(r => setTimeout(() => r(false), 20000))]);
    box.appendChild(el('span', 'muted', ok ? 'Saved for me to read.' : 'Not saved. Copy your code into chat.'));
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
  document.getElementById('howto').textContent = 'Your code saves as you type. When you finish, tap "Submit and grade". It runs the checks of all ' + v.steps.length + ' steps of video ' + n + ' on the code in the boxes now, and saves your grade for me.' + (mac ? ' On PyTorch steps, Run checks uses PyTorch on this Mac when the page is open in the Claude app.' : '');
  renderGrade(n, GRADE[n]);
  summary();
}
function nav() {
  const box = document.getElementById('videos'); box.innerHTML = '';
  VIDEOS.forEach(v => {
    const b = el('button', null, v.n + ' · ' + esc(v.title)); b.type = 'button';
    b.setAttribute('aria-pressed', V && V.n === v.n ? 'true' : 'false');
    b.addEventListener('click', () => show(v.n, true));
    box.appendChild(b);
  });
}
async function load(n) {
  if (!db || loaded[n]) return;
  loaded[n] = true;
  // the db hands back frozen objects, so keep a copy the page can change
  const d = docs(n), get = async p => { try { const g = await db.doc(p).get(); return g && JSON.parse(JSON.stringify(g.data ? g.data() : g)); } catch (e) { return null; } };
  const [c, g, r] = await Promise.all([get(d.code), get(d.grade), n === 1 ? null : get(d.results)]);
  const x = st(n);
  if (c && c.code) { Object.assign(x.code, c.code); Object.assign(x.local, c.local || {}); Object.assign(x.hint, c.hint || {}); }
  if (g && g.steps) GRADE[n] = g;
  if (r && r.steps) RES[n] = r;
}
async function show(n, top) {
  V = BYN[n] || VIDEOS[0];
  try { localStorage.setItem('ca-video', String(V.n)); } catch (e) {}
  nav(); render();
  if (top) document.getElementById('videos').scrollIntoView({block: 'start'});
  if (db && !loaded[V.n]) { await load(V.n); if (V.n === n) render(); }
}
document.getElementById('grade').addEventListener('click', submitAll);
(() => {
  let n = 0;
  const h = (location.hash.match(/^#v(\d+)$/) || [])[1];
  if (h) n = +h; else { try { n = +localStorage.getItem('ca-video') || 0; } catch (e) {} }
  show(BYN[n] ? n : VIDEOS[0].n, false);
})();
(async () => {
  const status = document.getElementById('status');
  try {
    db = await claude.use('db');
    if (!db) { status.textContent = 'Saving is not available here. Copy your code into chat.'; return; }
    const n = V.n; await load(n); if (V.n === n) render();
    status.textContent = 'Your code is saved for me to read.';
  } catch (e) { status.textContent = 'Your saved code could not load. Copy your code into chat.'; }
})();
'''

if __name__ == '__main__':
    args = sys.argv[1:]
    if '--test' in args:
        want = {a for a in args if a.startswith('v')}
        bad = [v.n for v in VIDEOS if (not want or 'v%02d' % v.n in want) and not ca_lib.selftest(v)]
        if bad:
            print('self-test problems in videos', bad); sys.exit(1)
    data = ('const CHECK_HEAD = ' + json.dumps(ca_lib.CHECK_HEAD) + ';\nconst TAIL_PAGE = ' + json.dumps(ca_lib.TAIL_PAGE) + ';\n'
            + 'const MARK = ' + json.dumps(ca_lib.MARK) + ';\nconst NAMES = ' + json.dumps(ca_lib.NAMES) + ';\nconst STDOUT_PY = ' + json.dumps(ca_lib.STDOUT_PY) + ';\n'
            + '// Code-along steps, one entry per video, from ~/code/_notes/codealong/vNN.py\n'
            + 'const VIDEOS = ' + json.dumps([v.data() for v in VIDEOS], ensure_ascii=False).replace('}, {"id"', '},\n {"id"') + ';')
    sigs = ca_lib.sig_table(ca_lib.sig_names(s[f] for v in VIDEOS for s in v.steps for f in ('given', 'box', 'ref')))
    data += '\nconst SIG_MODS = ' + json.dumps(ca_lib.SIG_MODS) + ';\nconst SIGS = ' + json.dumps(sigs, ensure_ascii=False) + ';'
    data += '\n' + visuals.data(VIDEOS)
    panels = ''.join('</script>\n<script>\n' + t for t in visuals.PANEL_SCRIPTS)
    out = '\n'.join([head, css, markup, '<script>', data, ca_lib.DEBUG_JS, ca_lib.MAC_JS, ca_lib.SIG_JS, visuals.JS, panels, '</script>\n<script>', js, '</script>', ''])
    OUT.write_text(out)
    print('clips for the Artifact files map:', json.dumps(visuals.clips(VIDEOS)))
    print('wrote', OUT, len(out.encode()), 'bytes;', ', '.join('v%02d %d steps' % (v.n, len(v.steps)) for v in VIDEOS))
