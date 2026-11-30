#!/usr/bin/env python3
"""Stage 1 deterministic builder: adapts audited vendor/codealong-v51.html + dist/bridge.js
into dist/app.html for Antigravity MCP App + token-gated LAN iPhone server.

Changes from audited v51 are asserted 1:1 replacements:
1. Proper HTML5 document shell + offline-only head (drops external Google Fonts <link>)
2. Inline bundled @modelcontextprotocol/ext-apps bridge (dist/bridge.js)
3. Replace Claude host:codealong MCP call with __CA_BRIDGE__.runStep (all 175 steps on local Python)
4. Route memeWire image loading through __CA_BRIDGE__.memeUrl (blob: URL in MCP App, /memes/ in HTTP)
5. Drop Brython CDN completely; run both 'here' and 'mac' steps via local Python/PyTorch backend
6. Update Claude-specific copy to Antigravity/local Python wording
7. Add 1-click "Send to chat" button per step (visible only in Antigravity side-pane mode)
8. Route Watch links via openLink() and build-along links via Antigravity fileView (+ open -g fallback)
9. Upgrade refresh() to also re-read results + grade when a tab regains focus
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
V51_PATH = ROOT / 'vendor/codealong-v51.html'
BRIDGE_PATH = ROOT / 'dist/bridge.js'
OUT_PATH = ROOT / 'dist/app.html'


def rep(src: str, old: str, new: str, label: str) -> str:
    n = src.count(old)
    assert n == 1, f'Anchor {label!r} matched {n} times (expected 1).'
    return src.replace(old, new, 1)


def build() -> pathlib.Path:
    assert V51_PATH.is_file(), f'Missing {V51_PATH}'
    assert BRIDGE_PATH.is_file(), f'Missing {BRIDGE_PATH} (run npm run build:bridge first)'

    html = V51_PATH.read_text(encoding='utf-8')
    bridge_js = BRIDGE_PATH.read_text(encoding='utf-8').replace('</script>', '<\\/script>')

    # 1. Remove external Google Fonts link + Claude viewport meta; wrap in standards HTML5 shell
    html = rep(
        html,
        '<title>Zero to Hero Code-Along</title>\n'
        '<meta name="claude:viewport-fit-sides" content="cover">\n'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono:wght@400;600&display=swap">\n',
        '<!doctype html>\n<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n'
        '<title>Zero to Hero Code-Along</title>\n'
        f'<script>{bridge_js}</script>\n',
        'head-shell',
    )

    # Close </head><body> right before <main>
    html = rep(
        html,
        '</style>\n<main>',
        '.row .chatbtn{margin-left:auto;font-weight:500}\n</style>\n</head>\n<body>\n<main>',
        'head-close',
    )

    # 2. Update intro copy (accurate for Antigravity + local Python/PyTorch)
    html = rep(
        html,
        '    <p>The page cannot run PyTorch itself. On a PyTorch step, "Run checks" sends your code to this Mac through the Claude app, and the result shows in a few seconds. In a browser or on the iPhone, you get a syntax check, and the real checks run when you reply in chat.</p>\n'
        '    <p class="muted">Each step starts from working code, so a miss in one step does not break the next. "Code from earlier steps" shows what runs before your box. The first run loads Python, which takes a few seconds. A loop that never ends freezes the page, so reload it if that happens.</p>\n'
        '    <p class="muted">To debug, add <span class="mono">print()</span> lines to your code. Under the result, you see what your code printed and the names it set, with each value or tensor shape. On a PyTorch step, you see them after the Mac check.</p>',
        '    <p>All 175 steps run locally on your Mac with real Python and PyTorch (both inside Antigravity and over your token-gated iPhone LAN link). No browser Python download is needed.</p>\n'
        '    <p class="muted">Each step starts from working code, so a miss in one step does not break the next. "Code from earlier steps" shows what runs before your box. Progress saves automatically to local JSON files on your Mac.</p>\n'
        '    <p class="muted">To debug, add <span class="mono">print()</span> lines to your code. Under the result, you see what your code printed and the names it set, with each value or tensor shape.</p>',
        'intro-copy',
    )

    # 3. Replace footer Claude reply line with cleaner Antigravity progress note
    html = rep(
        html,
        '    <p>Then reply in chat: <span class="mono" id="phrase"></span></p>',
        '    <p class="muted">Saved locally on your Mac (<span class="mono" id="phrase"></span>). Ask Antigravity in chat any time to review a step.</p>',
        'footer-phrase',
    )

    # 4. Replace MAC_JS (claude.use('mcp') -> __CA_BRIDGE__.runStep)
    html = rep(
        html,
        "const mcpReady = Promise.resolve().then(() => claude.use('mcp')).catch(() => null);\n"
        'async function macRun(args) {\n'
        '  const m = await mcpReady;\n'
        "  if (!m) return {off: 'It works only when this page is open in the Claude app on the Mac.'};\n"
        '  try {\n'
        "    const res = await m.callTool('host:codealong', 'run_step', args, {cache: false});\n"
        '    let r = res && (res.payload ?? res.structuredContent);\n'
        "    if (typeof r === 'string') try { r = JSON.parse(r); } catch (e) {}\n"
        "    if (!r || typeof r !== 'object') return {off: 'The Mac ran the code, but no result came back to the page. Click Run checks again.'};\n"
        '    return {r};\n'
        '  }\n'
        '  catch (e) {\n'
        "    if (e.code === 'server_not_connected') return {off: 'The Claude app on this Mac is not running the codealong extension. Click Run checks again. If it stays off, turn codealong on in Settings, Extensions.'};\n"
        "    if (e.code === 'cancelled' || e.code === 'approval_required') return {off: 'The app did not allow the run.'};\n"
        "    if (e.code === 'tool_error') return {off: 'The Mac server answered with an error: ' + e.message};\n"
        "    return {off: 'The run failed (' + (e.code || 'error') + '): ' + e.message};\n"
        '  }\n'
        '}',
        'async function macRun(args) {\n'
        '  const B = window.__CA_BRIDGE__;\n'
        "  if (!B) return {off: 'Local runner bridge is not available.'};\n"
        '  return await B.runStep({video: args.video, step: args.step, code: args.code});\n'
        '}',
        'mac-run',
    )

    # 5. Wire memeWire through __CA_BRIDGE__.memeUrl(m.f)
    html = rep(
        html,
        "    const i = el('img', 'sp-meme'); i.src = 'memes/' + m.f; i.alt = m.alt; i.style.cssText = 'left:' + m.l + '%;top:' + m.t + '%;width:' + m.w + '%';\n"
        '    i.onerror = () => i.remove(); st.append(i);',
        "    const i = el('img', 'sp-meme'); i.alt = m.alt; i.style.cssText = 'left:' + m.l + '%;top:' + m.t + '%;width:' + m.w + '%';\n"
        '    i.onerror = () => i.remove(); st.append(i);\n'
        "    (window.__CA_BRIDGE__ ? window.__CA_BRIDGE__.memeUrl(m.f) : Promise.resolve('memes/' + m.f)).then(u => { if (u) i.src = u; else i.remove(); });",
        'meme-wire',
    )

    # 6. Drop Brython CDN constants & helpers completely (lines 15746 and 15786-15818)
    html = rep(
        html,
        "let dbState = 'wait';   // 'wait' until claude.use answers, then 'on' or 'off' (no db in this view)",
        "let dbState = 'wait';   // 'wait' until local bridge answers, then 'on' or 'off'",
        'dbstate-comment',
    )

    html = rep(
        html,
        "const BRY = 'https://cdnjs.cloudflare.com/ajax/libs/brython/3.13.0/';\n",
        '',
        'drop-bry-const',
    )

    html = rep(
        html,
        '// Brython loads on the first run: about 5 MB, then cached\n'
        'let bryReady = null;\n'
        "function loadScript(src) { return new Promise((ok, bad) => { const s = document.createElement('script'); s.src = src; s.onload = ok; s.onerror = () => bad(new Error('could not load ' + src)); document.head.appendChild(s); }); }\n"
        'function brythonReady() {\n'
        "  if (!bryReady) bryReady = loadScript(BRY + 'brython.min.js').then(() => loadScript(BRY + 'brython_stdlib.min.js')).then(() => { brython({debug: 0}); __BRYTHON__.runPythonSource(STDOUT_PY, {name: 'stdout'}); });\n"
        '  return bryReady;\n'
        '}\n'
        '// off = lines of given code before the box, so that line numbers in an error match the box\n'
        "// The program a 'here' step runs, the same as ca_lib.program: off counts the given code and the MARK line\n"
        'function pageProgram(s, code) {\n'
        "  return {src: (s.given ? s.given + '\\n' : '') + MARK + code + '\\n_src = ' + JSON.stringify(code) + '\\n' + NAMES + CHECK_HEAD + s.checks + TAIL_PAGE,\n"
        "          off: (s.given ? s.given.split('\\n').length : 0) + 1};\n"
        '}\n'
        'function runPython(src, off) {\n'
        "  window.DRILL_OUT = null; window.CA_NAMES = null; PR = ''; PRCUT = 0;\n"
        "  try { __BRYTHON__.runPythonSource(src, {name: 'step_' + Date.now()}); return {checks: window.DRILL_OUT || [], names: window.CA_NAMES || [], out: printed()}; }\n"
        '  catch (e) {\n'
        "    let t = '';\n"
        "    try { t = String(__BRYTHON__.error_trace(e)); } catch (x) { t = (e.__class__ ? e.__class__.__name__ + ': ' : '') + (e.args ? String(e.args[0]) : String(e)); }\n"
        "    t = t.replace(/File \"[^\"]*\"/g, 'your code').replace(/line (\\d+)/g, (m, n) => +n > off ? 'line ' + (n - off) : 'the code from earlier steps');\n"
        '    return {error: t.trim(), out: printed()};\n'
        '  }\n'
        '}\n'
        '// PyTorch steps: parse the code without running it\n'
        'const SYN = "from browser import window\\ntry:\\n    compile(window.CA_SRC, \'step\', \'exec\')\\n    window.CA_SYN = \'\'\\nexcept SyntaxError as e:\\n    window.CA_SYN = [e.lineno or 0, e.msg, e.text or \'\']\\n";\n'
        'function syntaxCheck(src, off) {\n'
        '  window.CA_SRC = src; window.CA_SYN = null;\n'
        "  try { __BRYTHON__.runPythonSource(SYN, {name: 'syn_' + Date.now()}); } catch (e) { return {error: 'The syntax check did not run.'}; }\n"
        '  const r = window.CA_SYN;\n'
        "  if (r === '') return {ok: true};\n"
        "  if (!r) return {error: 'The syntax check did not run.'};\n"
        "  return {ok: false, line: r[0] - off, msg: r[1], text: String(r[2] || '').replace(/\\s+$/, '')};\n"
        '}',
        '// All 175 steps run on the local Mac Python/PyTorch backend via __CA_BRIDGE__.runStep (zero Brython/CDN).\n',
        'drop-brython-fns',
    )

    # 7. Update submitAll() to grade all 175 steps via local Python backend
    html = rep(
        html,
        'async function submitAll() {\n'
        '  const v = V, n = v.n, x = st(n);\n'
        "  const btn = document.getElementById('grade'), out = document.getElementById('gradeout');\n"
        "  btn.disabled = true; out.innerHTML = '<span class=\"muted\">Loading Python…</span>';\n"
        "  try { await brythonReady(); } catch (e) { out.innerHTML = '<b>Python did not load.</b>'; btn.disabled = false; return; }\n"
        "  out.innerHTML = '<span class=\"muted\">Grading ' + v.steps.length + ' steps…</span>';\n"
        '  const steps = {};\n'
        '  for (const s of v.steps) {\n'
        '    await new Promise(r => setTimeout(r, 0));\n'
        "    const ta = document.getElementById(s.id + '-code');\n"
        '    ta.value = plain(ta.value); if (ta.value !== current(n, s)) { mark(n, s.id); x.code[s.id] = ta.value; }   // a stale tab keeps the other steps as they are\n'
        '    const o = x.local[s.id] || {}, hint = x.hint[s.id] || 0;\n'
        "    if (s.kind === 'mac') {\n"
        '      const r = macResult(n, s), fresh = r && r.code === ta.value;\n'
        "      if (fresh) steps[s.id] = {kind: 'mac', pass: r.error ? 0 : r.pass, total: r.error ? 0 : r.total, ok: macOk(n, s), hint, runs: o.runs || 0};\n"
        "      else { const y = syntaxCheck((s.given ? s.given + '\\n' : '') + ta.value, s.given ? s.given.split('\\n').length : 0); steps[s.id] = {kind: 'mac', pass: 0, total: 0, ok: false, wait: true, syntax: y.ok ? 'ok' : 'error', hint, runs: o.runs || 0}; }\n"
        '      continue;\n'
        '    }\n'
        '    const p = pageProgram(s, ta.value), r = runPython(p.src, p.off);\n'
        '    const pass = r.error ? 0 : r.checks.filter(c => c[1]).length, total = r.error ? 0 : r.checks.length;\n'
        '    if (o.pass !== pass || o.total !== total) (localOnly[n] || (localOnly[n] = new Set())).add(s.id);\n'
        '    x.local[s.id] = Object.assign({}, o, {pass, total});   // keeps the time and count of the learner\'s own runs\n'
        "    steps[s.id] = {kind: 'here', pass, total, ok: total > 0 && pass === total, hint, runs: o.runs || 0};\n"
        '  }\n'
        '  const g = {at: new Date().toISOString(), passed: Object.values(steps).filter(y => y.ok).length, total: v.steps.length, steps};\n'
        '  GRADE[n] = g; renderGrade(n, g); summary(); nav();\n'
        '  let ok = await save(n);\n'
        '  if (ok && db) { try { await db.doc(docs(n).grade).set(g); } catch (e) { ok = false; } } else ok = false;\n'
        '  const waits = Object.values(steps).filter(y => y.wait).length;\n'
        "  out.appendChild(el('p', ok ? null : 'muted', ok ? 'Saved. Reply <span class=\"mono\">' + phrase(n) + '</span> in chat, and I read your grade' + (waits ? ' and run the ' + waits + ' PyTorch step' + (waits > 1 ? 's' : '') + ' on the Mac.' : '.') : 'The grade is not saved. Copy your code into chat.'));\n"
        '  btn.disabled = false;\n'
        '}',
        'async function submitAll() {\n'
        '  const v = V, n = v.n, x = st(n), vid = \'v\' + String(n).padStart(2, \'0\');\n'
        "  const btn = document.getElementById('grade'), out = document.getElementById('gradeout');\n"
        "  btn.disabled = true; out.innerHTML = '<span class=\"muted\">Grading ' + v.steps.length + ' steps locally…</span>';\n"
        '  const steps = {};\n'
        '  let idx = 0;\n'
        '  for (const s of v.steps) {\n'
        '    idx++;\n'
        "    out.innerHTML = '<span class=\"muted\">Grading step ' + idx + ' of ' + v.steps.length + ' (' + s.id.toUpperCase() + ')…</span>';\n"
        "    const ta = document.getElementById(s.id + '-code');\n"
        '    ta.value = plain(ta.value); if (ta.value !== current(n, s)) { mark(n, s.id); x.code[s.id] = ta.value; }\n'
        '    const o = x.local[s.id] || {}, hint = x.hint[s.id] || 0;\n'
        "    if (s.kind === 'mac') {\n"
        '      let r = macResult(n, s);\n'
        '      if (!r || r.code !== ta.value) {\n'
        "        const m = await macRun({page: 'codealong', video: vid, step: s.id, code: ta.value});\n"
        '        if (!m.off) {\n'
        '          r = Object.assign({}, m.r, {code: ta.value, at: new Date().toISOString()});\n'
        '          RES[n] = RES[n] || {}; RES[n].steps = Object.assign(RES[n].steps || {}, {[s.id]: r});\n'
        '          saveResult(n, s.id, r);\n'
        "          const cardEl = document.getElementById('card-' + s.id); if (cardEl) showMac(cardEl, n, s);\n"
        '        }\n'
        '      }\n'
        '      if (r && r.code === ta.value) steps[s.id] = {kind: \'mac\', pass: r.error ? 0 : r.pass, total: r.error ? 0 : r.total, ok: macOk(n, s), hint, runs: o.runs || 0};\n'
        "      else steps[s.id] = {kind: 'mac', pass: 0, total: 0, ok: false, wait: true, hint, runs: o.runs || 0};\n"
        '      continue;\n'
        '    }\n'
        "    const m = await macRun({page: 'codealong', video: vid, step: s.id, code: ta.value});\n"
        '    const r = m.off ? {error: m.off, checks: []} : m.r;\n'
        '    const pass = r.error ? 0 : r.checks.filter(c => c[1]).length, total = r.error ? 0 : r.checks.length;\n'
        '    if (o.pass !== pass || o.total !== total) (localOnly[n] || (localOnly[n] = new Set())).add(s.id);\n'
        '    x.local[s.id] = Object.assign({}, o, {pass, total});\n'
        '    LOCALCHK[n + \':\' + s.id] = {checks: r.checks, error: r.error, code: ta.value};\n'
        '    if (!r.error) LOCALRES[n + \':\' + s.id] = r.names || [];\n'
        "    steps[s.id] = {kind: 'here', pass, total, ok: total > 0 && pass === total, hint, runs: o.runs || 0};\n"
        '  }\n'
        '  LIVE_UPD.forEach(f => { try { f(); } catch (e) {} });\n'
        '  const g = {at: new Date().toISOString(), passed: Object.values(steps).filter(y => y.ok).length, total: v.steps.length, steps};\n'
        '  GRADE[n] = g; renderGrade(n, g); summary(); nav();\n'
        '  let ok = await save(n);\n'
        '  if (ok && db) { try { await db.doc(docs(n).grade).set(g); } catch (e) { ok = false; } } else ok = false;\n'
        "  out.appendChild(el('p', ok ? null : 'muted', ok ? 'Saved locally on your Mac.' : 'The grade did not save. Check the local server connection.'));\n"
        '  btn.disabled = false;\n'
        '}',
        'submit-all',
    )

    # 8. Add "Send to chat" button (side-pane only) + rewrite runIt() to use local Python backend for all 175 steps
    html = rep(
        html,
        "  const go = el('button', null, 'Run checks'); go.type = 'button';\n"
        "  const hb = el('button', 'hintbtn', RUNG[0]); hb.type = 'button';\n"
        "  const reset = el('button', null, 'Reset to starter'); reset.type = 'button';\n"
        '  row.append(go, hb, reset); c.appendChild(row);',
        "  const go = el('button', null, 'Run checks'); go.type = 'button';\n"
        "  const hb = el('button', 'hintbtn', RUNG[0]); hb.type = 'button';\n"
        "  const reset = el('button', null, 'Reset to starter'); reset.type = 'button';\n"
        '  row.append(go, hb, reset);\n'
        '  if (window.__CA_BRIDGE__ && window.__CA_BRIDGE__.canUpdateContext()) {\n'
        "    const ask = el('button', 'chatbtn', 'Send to chat'); ask.type = 'button';\n"
        '    ask.addEventListener(\'click\', async () => {\n'
        "      const r = s.kind === 'mac' ? macResult(n, s) : LOCALCHK[n + ':' + s.id];\n"
        '      const lines = [\n'
        "        'Code-Along Video ' + n + ' (' + v.title + ') · Step ' + s.id.toUpperCase() + ': ' + s.title,\n"
        "        'Prompt: ' + s.say.replace(/<[^>]+>/g, ''),\n"
        "        '',\n"
        "        'My current code:',\n"
        "        '```python\\n' + ta.value + '\\n```'\n"
        '      ];\n'
        '      if (r) {\n'
        "        if (r.error) lines.push('', 'Latest error:', '```\\n' + r.error + '\\n```');\n"
        '        else if (r.checks) lines.push(\'\', \'Latest checks (\' + r.checks.filter(k => k[1]).length + \'/\' + r.checks.length + \'):\', ...r.checks.map(k => (k[1] ? \'PASS: \' : \'FAIL: \') + k[0] + (k[2] ? \' (\' + k[2] + \')\' : \'\')));\n'
        '      }\n'
        '      const sent = await window.__CA_BRIDGE__.sendStepToChat(lines.join(\'\\n\'));\n'
        "      ask.textContent = sent ? 'Attached to chat' : 'Chat unavailable';\n"
        "      setTimeout(() => { ask.textContent = 'Send to chat'; }, 2000);\n"
        '    });\n'
        '    row.appendChild(ask);\n'
        '  }\n'
        '  c.appendChild(row);',
        'send-to-chat-btn',
    )

    html = rep(
        html,
        '  async function runIt() {\n'
        '    ta.value = plain(ta.value); x.code[s.id] = ta.value; mark(n, s.id);\n'
        "    out.innerHTML = '';\n"
        "    const box = el('div', 'fb'); out.appendChild(box);\n"
        "    go.disabled = true; box.appendChild(el('span', 'muted', 'Loading Python…'));\n"
        "    try { await brythonReady(); } catch (e) { box.innerHTML = '<b>Python did not load.</b><span>' + esc(e.message) + '</span>'; go.disabled = false; return; }\n"
        "    box.innerHTML = '';\n"
        "    const pre = s.given ? s.given + '\\n' : '', off = s.given ? s.given.split('\\n').length : 0;\n"
        "    if (s.kind === 'mac') {\n"
        '      const r = syntaxCheck(pre + ta.value, off);\n'
        "      if (r.error) { box.className = 'fb no'; box.appendChild(el('b', null, r.error)); }\n"
        "      else if (!r.ok) { box.className = 'fb no'; box.appendChild(el('b', null, 'Syntax error ' + (r.line > 0 ? 'on line ' + r.line : 'in the code from earlier steps'))); box.appendChild(el('pre', 'trace', esc(r.msg + (r.text ? '\\n' + r.text : '')))); }\n"
        '      else {\n'
        "        box.appendChild(el('span', 'muted', 'Running on the Mac…'));\n"
        "        const m = await macRun({page: 'codealong', video: 'v' + String(n).padStart(2, '0'), step: s.id, code: ta.value});\n"
        "        box.innerHTML = '';\n"
        "        if (m.off) { box.className = 'fb'; box.appendChild(el('b', null, 'Syntax OK')); box.appendChild(el('span', null, 'Mac check is off. ' + m.off + ' Your code still saves for ' + phrase(n) + '.')); }\n"
        '        else {\n'
        '          const res = Object.assign({}, m.r, {code: ta.value, at: new Date().toISOString()});\n'
        '          RES[n] = RES[n] || {}; RES[n].steps = Object.assign(RES[n].steps || {}, {[s.id]: res});\n'
        '          LIVE_UPD.forEach(f => { try { f(); } catch (e) {} });\n'
        "          box.appendChild(el('span', 'muted', 'Ran on the Mac in ' + res.secs + ' s. The result is below.'));\n"
        '          saveResult(n, s.id, res);\n'
        '        }\n'
        '      }\n'
        '      const o = x.local[s.id] || {}; noteRun(n, s, o.pass || 0, o.total || 0);\n'
        '      showMac(c, n, s);\n'
        '    } else {\n'
        '      const p = pageProgram(s, ta.value), r = runPython(p.src, p.off);\n'
        "      if (r.error) { box.className = 'fb no'; box.appendChild(el('b', null, 'Your code did not run')); box.appendChild(el('pre', 'trace', esc(r.error))); noteRun(n, s, 0, 0); }\n"
        "      else { const k = showChecks(box, r.checks); box.className = 'fb ' + (k > 0 && k === r.checks.length ? 'ok' : 'no'); noteRun(n, s, k, r.checks.length); }\n"
        '      showDebug(box, r.out, r.names);\n'
        "      LOCALCHK[n + ':' + s.id] = {checks: r.checks, error: r.error, code: ta.value};\n"
        "      if (!r.error) { LOCALRES[n + ':' + s.id] = r.names || []; LIVE_UPD.forEach(f => { try { f(); } catch (e) {} }); }   // a panel can draw what this run set\n"
        '    }\n'
        '    summary();\n'
        '    const ok = await Promise.race([save(n, s.id), new Promise(r => setTimeout(() => r(false), 20000))]);\n'
        "    box.appendChild(el('span', 'muted', ok ? 'Saved for me to read.' : 'Not saved. Copy your code into chat.'));\n"
        '    go.disabled = false;\n'
        '  }',
        '  async function runIt() {\n'
        '    ta.value = plain(ta.value); x.code[s.id] = ta.value; mark(n, s.id);\n'
        "    out.innerHTML = '';\n"
        "    const box = el('div', 'fb'); out.appendChild(box);\n"
        "    go.disabled = true; box.appendChild(el('span', 'muted', 'Running locally on your Mac…'));\n"
        "    const m = await macRun({page: 'codealong', video: 'v' + String(n).padStart(2, '0'), step: s.id, code: ta.value});\n"
        "    box.innerHTML = '';\n"
        '    if (m.off) {\n'
        "      box.className = 'fb no'; box.appendChild(el('b', null, 'Local Python runner unavailable')); box.appendChild(el('span', null, m.off));\n"
        "    } else if (s.kind === 'mac') {\n"
        '      const res = Object.assign({}, m.r, {code: ta.value, at: new Date().toISOString()});\n'
        '      RES[n] = RES[n] || {}; RES[n].steps = Object.assign(RES[n].steps || {}, {[s.id]: res});\n'
        '      LIVE_UPD.forEach(f => { try { f(); } catch (e) {} });\n'
        "      box.appendChild(el('span', 'muted', 'Ran on your Mac in ' + res.secs + ' s. The result is below.'));\n"
        '      saveResult(n, s.id, res);\n'
        '      const o = x.local[s.id] || {}; noteRun(n, s, res.error ? 0 : res.pass, res.error ? 0 : res.total);\n'
        '      showMac(c, n, s);\n'
        '    } else {\n'
        '      const r = m.r;\n'
        "      if (r.error) { box.className = 'fb no'; box.appendChild(el('b', null, 'Your code did not run')); box.appendChild(el('pre', 'trace', esc(r.error))); noteRun(n, s, 0, 0); }\n"
        "      else { const k = showChecks(box, r.checks); box.className = 'fb ' + (k > 0 && k === r.checks.length ? 'ok' : 'no'); noteRun(n, s, k, r.checks.length); }\n"
        '      showDebug(box, r.out, r.names);\n'
        "      LOCALCHK[n + ':' + s.id] = {checks: r.checks, error: r.error, code: ta.value};\n"
        "      if (!r.error) { LOCALRES[n + ':' + s.id] = r.names || []; LIVE_UPD.forEach(f => { try { f(); } catch (e) {} }); }\n"
        '    }\n'
        '    summary();\n'
        '    const ok = await Promise.race([save(n, s.id), new Promise(r => setTimeout(() => r(false), 20000))]);\n'
        "    box.appendChild(el('span', 'muted', ok ? 'Saved locally.' : 'Not saved. Check the local server connection.'));\n"
        '    go.disabled = false;\n'
        '  }',
        'run-it',
    )

    # 9. Update render() howto text (remove "Claude app" wording)
    html = rep(
        html,
        "  document.getElementById('howto').textContent = 'Your code saves as you type. When you finish, tap \"Submit and grade\". It runs the checks of all ' + v.steps.length + ' steps of video ' + n + ' on the code in the boxes now, and saves your grade for me.' + (mac ? ' On PyTorch steps, Run checks uses PyTorch on this Mac when the page is open in the Claude app.' : '');",
        "  document.getElementById('howto').textContent = 'Your code saves locally as you type. Tap \"Submit and grade\" to run all ' + v.steps.length + ' steps of video ' + n + ' on your Mac and save your grade.';",
        'howto-copy',
    )

    # 10. Upgrade refresh() to also re-read results + grade (fixes audit finding!)
    html = rep(
        html,
        '      const c = await read(docs(n).code), x = st(n);\n'
        '      if (!c || !c.code || V.n !== n) return true;\n'
        '      BYN[n].steps.forEach(s => {\n'
        "        const ta = document.getElementById(s.id + '-code'), card = document.getElementById('card-' + s.id);\n"
        "        if (!ta || !card || (changed[n] && changed[n].has(s.id)) || (localOnly[n] && localOnly[n].has(s.id)) || plain(ta.value) !== current(n, s)) return;   // this tab changed it and has not saved it\n"
        '        if (c.code[s.id] != null) x.code[s.id] = c.code[s.id];\n'
        '        if (c.local && c.local[s.id] != null) x.local[s.id] = c.local[s.id];\n'
        '        if (c.hint && c.hint[s.id] != null && c.hint[s.id] !== x.hint[s.id]) { x.hint[s.id] = c.hint[s.id]; showHints(card, s, x.hint[s.id]); }\n'
        "        if (ta.value !== current(n, s)) { ta.value = current(n, s); ta.dispatchEvent(new Event('code')); }\n"
        "        if (s.kind === 'mac') showMac(card, n, s);\n"
        '      });\n'
        '      summary();',
        '      const d = docs(n), [c, g, r] = await Promise.all([read(d.code), read(d.grade), n === 1 ? null : read(d.results)]), x = st(n);\n'
        '      if (V.n !== n) return true;\n'
        '      if (r && r.steps) RES[n] = r;\n'
        '      if (g && g.steps) { GRADE[n] = g; renderGrade(n, g); }\n'
        '      if (c) {\n'
        '        BYN[n].steps.forEach(s => {\n'
        "          const ta = document.getElementById(s.id + '-code'), card = document.getElementById('card-' + s.id);\n"
        '          if (!ta || !card) return;\n'
        '          const dirty = (changed[n] && changed[n].has(s.id)) || (localOnly[n] && localOnly[n].has(s.id)) || plain(ta.value) !== current(n, s);\n'
        '          if (!dirty) {\n'
        '            if (c.code && c.code[s.id] != null) x.code[s.id] = c.code[s.id];\n'
        '            if (c.local && c.local[s.id] != null) x.local[s.id] = c.local[s.id];\n'
        '            if (c.hint && c.hint[s.id] != null && c.hint[s.id] !== x.hint[s.id]) { x.hint[s.id] = c.hint[s.id]; showHints(card, s, x.hint[s.id]); }\n'
        "            if (ta.value !== current(n, s)) { ta.value = current(n, s); ta.dispatchEvent(new Event('code')); }\n"
        '          }\n'
        "          if (s.kind === 'mac') showMac(card, n, s);\n"
        '        });\n'
        '      }\n'
        '      LIVE_UPD.forEach(f => { try { f(); } catch (e) {} });\n'
        '      summary(); nav();',
        'refresh-sync',
    )

    # 11. Replace claude.use('db') init with __CA_BRIDGE__ + delegated link handler + tool-driven navigation
    html = rep(
        html,
        '(async () => {\n'
        '  try {\n'
        "    db = await claude.use('db');\n"
        "    dbState = db ? 'on' : 'off';\n"
        "  } catch (e) { db = null; dbState = 'off'; }\n"
        '  if (db) { const p = loadShow(V.n); readStatus(); await p; } else render();\n'
        '})();\n'
        '\n'
        '</script>',
        "// Intercept YouTube and ml-wiki build-along links in Antigravity MCP App mode\n"
        "document.addEventListener('click', e => {\n"
        "  const a = e.target && e.target.closest ? e.target.closest('a[href]') : null;\n"
        "  const B = window.__CA_BRIDGE__;\n"
        "  if (!a || !B || B.mode !== 'mcp') return;\n"
        "  const href = a.getAttribute('href') || '';\n"
        "  if (href.startsWith('https://') || href.startsWith('http://')) {\n"
        '    e.preventDefault(); B.openExternal(href);\n'
        "  } else if (href.startsWith('obsidian://open?vault=ml-wiki&file=')) {\n"
        '    e.preventDefault();\n'
        "    const rel = decodeURIComponent(href.slice('obsidian://open?vault=ml-wiki&file='.length));\n"
        '    B.openBuildAlong(rel);\n'
        '  }\n'
        '});\n'
        '(async () => {\n'
        '  const B = window.__CA_BRIDGE__;\n'
        '  try {\n'
        '    const ok = B ? await B.ready : false;\n'
        '    db = ok ? B.db : null;\n'
        "    dbState = db ? 'on' : 'off';\n"
        "  } catch (e) { db = null; dbState = 'off'; }\n"
        '  if (B) {\n'
        '    B.onNavigate(async (video, step) => {\n'
        '      if (video && BYN[video] && (!V || V.n !== video)) await show(video, true);\n'
        '      if (step) {\n'
        "        const target = document.getElementById('card-' + step);\n"
        "        if (target) target.scrollIntoView({block: 'start', behavior: 'smooth'});\n"
        '      }\n'
        '    });\n'
        '  }\n'
        '  if (db) { const p = loadShow(V.n); readStatus(); await p; } else render();\n'
        '})();\n'
        '\n'
        '</script>\n</body>\n</html>\n',
        'init-bridge',
    )

    # Sanity check: zero remaining window.claude / claude.use / brython CDN references!
    assert 'claude.use' not in html, 'Leftover claude.use reference!'
    assert 'cdnjs.cloudflare.com' not in html, 'Leftover cdnjs reference!'
    assert 'fonts.googleapis.com' not in html, 'Leftover Google Fonts reference!'

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(html, encoding='utf-8')
    size_mib = OUT_PATH.stat().st_size / (1024 * 1024)
    assert size_mib < 10.0, f'dist/app.html exceeds 10 MiB MCP App limit ({size_mib:.2f} MiB)'
    print(f'Built {OUT_PATH} ({size_mib:.2f} MiB, 0 external CDN/Claude refs)')
    return OUT_PATH


if __name__ == '__main__':
    build()
