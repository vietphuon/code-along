#!/usr/bin/env python3
"""Deterministic Node VM unit tests for src/ui/app.js and invariants for src/build.py.

Zero browser/Playwright/Manim/TTS/network calls; never mutates data/docs/.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import build as build_mod  # noqa: E402


NODE_APP_SHIM = r'''
const fs = require('fs');
const vm = require('vm');
const path = require('path');

function makeClassList(node) {
  return {
    add(...cs) {
      const s = new Set((node.className || '').split(/\s+/).filter(Boolean));
      cs.forEach(c => { if (c) s.add(c); });
      node.className = [...s].join(' ');
    },
    remove(...cs) {
      const s = new Set((node.className || '').split(/\s+/).filter(Boolean));
      cs.forEach(c => s.delete(c));
      node.className = [...s].join(' ');
    },
    toggle(c, force) {
      const next = force !== undefined ? !!force : !this.contains(c);
      if (next) this.add(c); else this.remove(c);
      return next;
    },
    contains(c) {
      return (node.className || '').split(/\s+/).filter(Boolean).includes(c);
    },
  };
}

function matchesSimple(node, sel) {
  sel = sel.trim();
  if (!sel || !node || !node.tagName) return false;
  if (sel.startsWith('#')) return node.id === sel.slice(1);
  const dotParts = sel.split('.');
  const tagPart = dotParts[0];
  const clsParts = dotParts.slice(1);
  if (tagPart && tagPart !== '*' && node.tagName !== tagPart.toUpperCase()) return false;
  const cls = (node.className || '').split(/\s+/).filter(Boolean);
  for (const c of clsParts) {
    if (!cls.includes(c)) return false;
  }
  return true;
}

function matchesDescendant(node, sel) {
  return sel.split(',').some(branch => {
    const parts = branch.trim().split(/\s+/).filter(Boolean);
    if (!parts.length) return false;
    if (!matchesSimple(node, parts[parts.length - 1])) return false;
    let cur = node.parentNode;
    for (let i = parts.length - 2; i >= 0; i--) {
      let ok = false;
      while (cur) {
        if (matchesSimple(cur, parts[i])) { ok = true; cur = cur.parentNode; break; }
        cur = cur.parentNode;
      }
      if (!ok) return false;
    }
    return true;
  });
}

function makeNode(tag) {
  const node = {
    tagName: String(tag).toUpperCase(),
    id: '',
    type: '',
    className: '',
    _innerHTML: '',
    _textContent: '',
    value: '',
    selectionStart: 0,
    selectionEnd: 0,
    checked: false,
    disabled: false,
    hidden: false,
    title: '',
    rows: 4,
    tabIndex: 0,
    scrollTop: 0,
    scrollHeight: 0,
    spellcheck: false,
    attrs: {},
    dataset: {},
    style: {},
    children: [],
    listeners: {},
    parentNode: null,
    scrolled: 0,
    get firstChild() { return this.children[0] || null; },
    get innerHTML() {
      if (this._innerHTML) return this._innerHTML;
      return this.children.map(c => c.outerHTML || c.innerHTML || c.textContent || '').join('');
    },
    set innerHTML(v) {
      const s = v == null ? '' : String(v);
      this._innerHTML = s;
      this._textContent = '';
      for (const ch of this.children) ch.parentNode = null;
      this.children = [];
      if (s.includes('<')) {
        // Lightweight element parser so querySelector finds elements created via innerHTML
        const voidTags = new Set(['input', 'br', 'hr', 'img', 'meta', 'link']);
        const stack = [this];
        const re = /<(\/?)([a-zA-Z][a-zA-Z0-9-]*)([^>]*)>|([^<]+)/g;
        let m;
        while ((m = re.exec(s)) !== null) {
          if (m[4]) {
            const top = stack[stack.length - 1];
            if (top !== this) top._textContent += m[4];
          } else if (m[1]) {
            if (stack.length > 1) stack.pop();
          } else {
            const tag = m[2].toLowerCase();
            const attrStr = m[3] || '';
            const child = makeNode(tag);
            const attrRe = /([a-zA-Z0-9_-]+)(?:=(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
            let am;
            while ((am = attrRe.exec(attrStr)) !== null) {
              const k = am[1];
              const val = am[2] !== undefined ? am[2] : (am[3] !== undefined ? am[3] : (am[4] !== undefined ? am[4] : ''));
              if (k === 'id') child.id = val;
              else if (k === 'class') child.className = val;
              else if (k === 'type') child.type = val;
              else if (k === 'checked') child.checked = true;
              child.attrs[k] = val;
            }
            stack[stack.length - 1].appendChild(child);
            if (!voidTags.has(tag) && !attrStr.trim().endsWith('/')) stack.push(child);
          }
        }
      }
    },
    get textContent() {
      if (this.children.length) return this.children.map(c => c.textContent || '').join('');
      return this._textContent || this._innerHTML;
    },
    set textContent(v) {
      this._textContent = v == null ? '' : String(v);
      this._innerHTML = '';
      for (const ch of this.children) ch.parentNode = null;
      this.children = [];
    },
    setAttribute(k, v) {
      const sv = String(v);
      if (k === 'id') this.id = sv;
      if (k === 'class') this.className = sv;
      this.attrs[k] = sv;
    },
    getAttribute(k) {
      if (k === 'id' && this.id) return this.id;
      return this.attrs[k] !== undefined ? this.attrs[k] : null;
    },
    setSelectionRange(a, b) {
      this.selectionStart = a;
      this.selectionEnd = b;
    },
    appendChild(c) {
      if (c.parentNode) c.parentNode.removeChild(c);
      c.parentNode = this;
      this.children.push(c);
      return c;
    },
    append(...xs) { xs.forEach(x => this.appendChild(x)); },
    prepend(c) {
      if (c.parentNode) c.parentNode.removeChild(c);
      c.parentNode = this;
      this.children.unshift(c);
      return c;
    },
    removeChild(c) {
      const i = this.children.indexOf(c);
      if (i >= 0) { this.children.splice(i, 1); c.parentNode = null; }
      return c;
    },
    replaceWith(rep) {
      if (!this.parentNode) return;
      const p = this.parentNode;
      const i = p.children.indexOf(this);
      if (i >= 0) {
        if (rep.parentNode) rep.parentNode.removeChild(rep);
        rep.parentNode = p;
        p.children.splice(i, 1, rep);
        this.parentNode = null;
      }
    },
    addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
    dispatchEvent(ev) {
      const list = this.listeners[ev.type] || [];
      for (const fn of list) fn(ev);
    },
    click() {
      const ev = { type: 'click', target: this, preventDefault() {} };
      this.dispatchEvent(ev);
    },
    scrollIntoView() { this.scrolled++; },
    closest(sel) {
      let cur = this;
      while (cur) {
        if (sel === 'a[href]' && cur.tagName === 'A' && cur.getAttribute('href') != null) return cur;
        if (matchesSimple(cur, sel)) return cur;
        cur = cur.parentNode;
      }
      return null;
    },
    querySelectorAll(sel) {
      const out = [];
      const walk = n => {
        for (const ch of n.children) {
          if (matchesDescendant(ch, sel)) out.push(ch);
          walk(ch);
        }
      };
      walk(this);
      return out;
    },
    querySelector(sel) {
      return this.querySelectorAll(sel)[0] || null;
    },
  };
  node.classList = makeClassList(node);
  return node;
}

function collectHtml(node) {
  let s = node._innerHTML || node._textContent || '';
  for (const ch of node.children) s += collectHtml(ch);
  return s;
}

function bootApp(opts = {}) {
  const appPath = path.join(process.env.CA_ROOT, 'src/ui/app.js');
  const appCode = fs.readFileSync(appPath, 'utf8');

  const body = makeNode('body');
  const main = makeNode('main');
  const header = makeNode('header');
  const hdrLbl = makeNode('span'); hdrLbl.className = 'label'; hdrLbl.textContent = 'Zero to Hero';
  header.appendChild(hdrLbl);
  main.appendChild(header);

  const ids = ['videos', 'vlegend', 'mc-root', 'vhead', 'steps', 'sum', 'status', 'howto', 'grade', 'gradeout', 'phrase'];
  const byId = {};
  for (const id of ids) {
    const tag = id === 'grade' ? 'button' : (id === 'videos' ? 'nav' : 'div');
    const n = makeNode(tag);
    n.id = id;
    main.appendChild(n);
    byId[id] = n;
  }
  body.appendChild(main);

  const docListeners = {};
  const winListeners = {};
  const doc = {
    body,
    visibilityState: 'visible',
    createElement: makeNode,
    getElementById(id) {
      if (byId[id]) return byId[id];
      const find = n => {
        if (n.id === id) return n;
        for (const ch of n.children) {
          const r = find(ch);
          if (r) return r;
        }
        return null;
      };
      return find(body);
    },
    querySelector(sel) {
      if (sel === 'main > header') return header;
      return body.querySelector(sel);
    },
    querySelectorAll(sel) { return body.querySelectorAll(sel); },
    addEventListener(ev, fn) { (docListeners[ev] = docListeners[ev] || []).push(fn); },
    _emit(ev, payload) { (docListeners[ev] || []).forEach(fn => fn(payload)); },
  };

  const intervals = [];
  const timeouts = [];
  const defaultChapters = opts.chapters !== undefined ? opts.chapters : [
    { n: 1, title: 'Micrograd', stepCount: 2, requiredCount: 2, optionalCount: 0, requiredIds: ['a1', 'a2'], bundle: 'v01.test.js' },
    { n: 2, title: 'Makemore', stepCount: 1, requiredCount: 1, optionalCount: 0, requiredIds: ['a1'], bundle: 'v02.test.js' },
  ];
  const defaultVideos = opts.videos !== undefined ? opts.videos : [
    {
      n: 1,
      title: 'Micrograd',
      vid: 'VMj-3S1tku0',
      folder: '01-micrograd',
      parts: { A: ['Values', 'part_a.py', '0:00', 0] },
      steps: [
        { id: 'a1', part: 'A', t: 10, at: '0:10', title: 'Init Value', say: 'Write <code>x = 1</code>.', box: 'x = ', given: 'y = 0', hint: 'Assign <code>1</code>.', holes: 'x = ___', answer: 'x = 1', checks: "_chk('x is 1', lambda: x == 1)", kind: 'here' },
        { id: 'a2', part: 'A', t: 20, at: '0:20', title: 'Double', say: 'Compute <code>z = x * 2</code>.', box: 'z = ', given: '', hint: 'Multiply.', holes: 'z = ___', answer: 'z = x * 2', checks: "_chk('z is 2', lambda: z == 2)", kind: 'mac' },
      ],
    },
    {
      n: 2,
      title: 'Makemore',
      vid: 'PaCmpygFfXo',
      folder: '02-makemore',
      parts: { A: ['Bigrams', 'part_a.py', '0:00', 0] },
      steps: [
        { id: 'a1', part: 'A', t: 5, at: '0:05', title: 'Count', say: 'Count pairs.', box: 'c = {}', given: '', hint: 'Dict.', holes: 'c = ___', answer: 'c = {}', checks: "_chk('dict', lambda: isinstance(c, dict))", kind: 'here' },
      ],
    },
  ];

  const storageMap = Object.assign({}, opts.initialStorage || {});
  const localStorage = opts.localStorage || {
    getItem(k) { return Object.prototype.hasOwnProperty.call(storageMap, k) ? storageMap[k] : null; },
    setItem(k, v) { storageMap[k] = String(v); },
    removeItem(k) { delete storageMap[k]; },
  };

  const ctx = {
    console,
    Math, Number, String, Boolean, Array, Object, Set, Map, JSON, RegExp, Date, Error, Promise,
    isFinite, isNaN, encodeURIComponent, decodeURIComponent,
    Event: function Event(type) { this.type = type; },
    setTimeout(fn, ms) { const id = timeouts.length + 1; timeouts.push({ id, fn, ms, cleared: false }); return id; },
    clearTimeout(id) { const t = timeouts.find(x => x.id === id); if (t) t.cleared = true; },
    setInterval(fn, ms) { const id = intervals.length + 1; intervals.push({ id, fn, ms, cleared: false }); return id; },
    clearInterval(id) { const t = intervals.find(x => x.id === id); if (t) t.cleared = true; },
    location: { hash: opts.hash || '' },
    localStorage,
    document: doc,
    CHAPTERS: defaultChapters,
    VIDEOS: defaultVideos,
    PANELDATA: {},
    LIVE_UPD: [],
    LOCALCHK: {},
    LOCALRES: {},
    STEPVIS: {},
    sigHints: () => makeNode('div'),
    partVisual: () => makeNode('div'),
    unlockWire: () => {},
    memeWire: () => {},
    macRun: opts.macRun || (async () => ({ r: { checks: [['ok', true, '']], error: '', out: '', names: [], pass: 1, total: 1, secs: 0.01 } })),
    addEventListener(ev, fn) { (winListeners[ev] = winListeners[ev] || []).push(fn); },
    __CA_BRIDGE__: opts.bridge !== undefined ? opts.bridge : null,
  };
  ctx.window = ctx;

  vm.createContext(ctx);
  vm.runInContext(appCode, ctx, { filename: 'app.js' });
  const evalIn = expr => vm.runInContext(expr, ctx);
  return { ctx, evalIn, doc, byId, storageMap, intervals, timeouts, collectHtml };
}
'''


def _run_node(test_body: str) -> dict:
    script = NODE_APP_SHIM + '\n(async () => {\n' + test_body + '\n})().catch(e => { console.error(e && e.stack || String(e)); process.exit(1); });\n'
    proc = subprocess.run(
        ['node', '-e', script],
        env={'PATH': '/usr/local/bin:/usr/bin:/bin:/opt/homebrew/bin', 'CA_ROOT': str(ROOT)},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f'Node VM test failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return json.loads(lines[-1]) if lines else {}


class TestAppJsNodeVM(unittest.TestCase):
    def test_all_ui_js_node_check(self) -> None:
        ui_files = sorted((ROOT / 'src' / 'ui').glob('*.js'))
        self.assertGreaterEqual(len(ui_files), 3)
        for js in ui_files:
            proc = subprocess.run(['node', '--check', str(js)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f'node --check failed on {js.name}:\n{proc.stderr}')

    def test_escaping_and_xss_defense_in_app_js(self) -> None:
        res = _run_node(r'''
const xss = '<img src=x onerror="alert(1)" data-x=\'y\'>&';
const xssVideos = [{
  n: 1,
  title: 'Title ' + xss,
  vid: 'abc" onclick="alert(1)',
  folder: '01-dir"<b>',
  parts: { 'A"<b>': ['Part ' + xss, 'file"<b>.py', '1:23"<b>', 83] },
  steps: [
    {
      id: 'a1', part: 'A"<b>', t: 10, at: '0:10"<b>',
      title: 'Step ' + xss, say: 'Safe <code>prompt</code>',
      box: 'x = 1', given: 'g = "<tag>"', hint: 'Clue', holes: 'h = "<tag>"', answer: 'a = "<tag>"',
      checks: "_chk('c', lambda: True)", kind: 'here',
    },
    {
      id: 'a2', part: 'MISSING_PART', t: 'bad', at: '0:20',
      title: 'Missing part step', say: 'Say', box: '', given: '', hint: '', holes: '', answer: '',
      checks: '', kind: 'here',
    },
  ],
}];
const xssChapters = [{ n: 1, title: 'Title ' + xss, stepCount: 2, requiredCount: 2, optionalCount: 0, requiredIds: ['a1', 'a2'], bundle: 'v01.x.js' }];
const { ctx, doc, byId, collectHtml } = bootApp({
  chapters: xssChapters,
  videos: xssVideos,
  macRun: async () => ({ off: '<img src=x onerror=alert(1)>' }),
});
await new Promise(r => setImmediate(r));

// 1. esc() escapes &, <, >, ", ' and handles null/undefined/0
if (ctx.esc(xss) !== '&lt;img src=x onerror=&quot;alert(1)&quot; data-x=&#39;y&#39;&gt;&amp;') {
  throw new Error('esc failed: ' + ctx.esc(xss));
}
if (ctx.esc(null) !== '' || ctx.esc(undefined) !== '' || ctx.esc(0) !== '0') {
  throw new Error('esc null/0 handling failed');
}

// 2. Rendered vhead and steps must not contain unescaped XSS payload
const pageHtml = collectHtml(byId.vhead) + collectHtml(byId.steps);
if (pageHtml.includes('<img src=x') || pageHtml.includes('onclick="alert(1)"')) {
  throw new Error('Unescaped XSS in page render: ' + pageHtml.slice(0, 300));
}

// 3. runIt() with malicious m.off error string must escape HTML
const card = doc.getElementById('card-a1');
const runBtn = card.querySelectorAll('button').find(b => b.innerHTML === 'Run checks');
runBtn.click();
await new Promise(r => setImmediate(r));
await new Promise(r => setImmediate(r));
const outHtml = collectHtml(card.querySelector('.out'));
if (outHtml.includes('<img src=x')) throw new Error('Unescaped m.off XSS: ' + outHtml);
if (!outHtml.includes('&lt;img src=x onerror=alert(1)&gt;')) throw new Error('Expected escaped m.off: ' + outHtml);

// 4. showChecks escapes check label and detail, handles malformed entries
const chkBox = doc.createElement('div');
const passed = ctx.showChecks(chkBox, [['check ' + xss, false, 'err ' + xss], null, 'bad', ['ok', true, '']]);
const chkHtml = collectHtml(chkBox);
if (passed !== 1) throw new Error('Expected 1 passed check, got ' + passed);
if (chkHtml.includes('<img src=x')) throw new Error('Unescaped XSS in showChecks');

// 5. Ablation attribute XSS (quotes in aria-label for curves and heatmap)
const ablBox = doc.createElement('div');
const payload = {
  title: 'T ' + xss,
  subtitle: 'S ' + xss,
  note: 'N ' + xss,
  metrics: [{ label: 'M ' + xss, broken: 2, fixed: 1, unit: 'ms"<b>', broken_label: 'B"<b>', fixed_label: 'F"<b>', delta: 'D"<b>' }],
  curves: { x_label: 'X"<b>', y_label: 'Y" onload="alert(1)', x: [0, 1], series: [{ name: 'S"<b>', role: 'fixed', y: [1, 2] }] },
  heatmap: { title: 'H" onload="alert(1)', rows: ['R"<b>'], cols: ['C"<b>'], values: [[0.5]] },
};
ctx.showAblationAndDebug(ablBox, '@@ABLATION@@' + JSON.stringify(payload) + '\n' + xss, [['v' + xss, 'val' + xss], 'bad-entry']);
const ablHtml = collectHtml(ablBox);
if (ablHtml.includes('<img src=x') || ablHtml.includes('onload="alert(1)"')) {
  throw new Error('Unescaped XSS in ablation/debug: ' + ablHtml);
}
console.log(JSON.stringify({ ok: true, passed }));
''')
        self.assertTrue(res['ok'])

    def test_ablation_parser_metrics_curves_heatmap_edge_cases(self) -> None:
        res = _run_node(r'''
const { ctx, doc, collectHtml } = bootApp();
await new Promise(r => setImmediate(r));

// 1. parseAblations edge cases
const pEmpty = ctx.parseAblations('');
if (pEmpty.ablations.length !== 0 || pEmpty.cleanOut !== '') throw new Error('empty parse failed');
const pNull = ctx.parseAblations(null);
if (pNull.ablations.length !== 0 || pNull.cleanOut !== '') throw new Error('null parse failed');

const mixed = [
  'hello',
  '@@ABLATION@@',
  '@@ABLATION@@{broken json',
  '@@ABLATION@@[1,2,3]',
  '@@ABLATION@@{"title":"   "}',
  '@@ABLATION@@{"title":"Valid 1"}',
  '@@ABLATION@@{"title":"Valid 2"}',
  'world',
].join('\r\n');
const pMixed = ctx.parseAblations(mixed);
if (pMixed.ablations.length !== 2) throw new Error('Expected 2 valid ablations, got ' + pMixed.ablations.length);
if (pMixed.cleanOut !== 'hello\nworld') throw new Error('Unexpected cleanOut: ' + JSON.stringify(pMixed.cleanOut));

// 2. ablNum & ablFmtNum edge cases (no NaN/Infinity leakage, no null/""->0 coercion)
const invalidNums = [null, undefined, '', '   ', NaN, Infinity, -Infinity, true, false, [], {}, 'abc'];
for (const v of invalidNums) {
  if (ctx.ablNum(v) !== null) throw new Error('Expected ablNum(' + JSON.stringify(v) + ') === null');
}
if (ctx.ablNum(0) !== 0 || ctx.ablNum(-3.5) !== -3.5 || ctx.ablNum('4.25') !== 4.25) {
  throw new Error('Valid ablNum failed');
}
if (ctx.ablFmtNum(NaN) !== '—' || ctx.ablFmtNum(Infinity) !== '∞' || ctx.ablFmtNum(-Infinity) !== '-∞' || ctx.ablFmtNum(-0) !== '0') {
  throw new Error('ablFmtNum special values failed');
}

// 3. ablDelta & renderAblationMetrics: missing/empty broken must NOT coerce to 0!
const dMissingB = ctx.ablDelta({ broken: null, fixed: 2.5, better: 'low' });
if (dMissingB.text !== '' || dMissingB.cls !== 'note') {
  throw new Error('Missing broken fabricated delta: ' + JSON.stringify(dMissingB));
}
const dEmptyStr = ctx.ablDelta({ broken: '', fixed: 2.5, better: 'low' });
if (dEmptyStr.text !== '' || dEmptyStr.cls !== 'note') {
  throw new Error('Empty string broken fabricated delta: ' + JSON.stringify(dEmptyStr));
}

// Negative values (log-likelihood / reward)
const dNegHigh = ctx.ablDelta({ broken: -10, fixed: -2, better: 'high' });
if (dNegHigh.cls !== 'ok' || dNegHigh.text !== '+8') {
  throw new Error('Negative high delta wrong: ' + JSON.stringify(dNegHigh));
}
const dNegLow = ctx.ablDelta({ broken: -2, fixed: -10, better: 'low' });
if (dNegLow.cls !== 'ok' || dNegLow.text !== '-8') {
  throw new Error('Negative low delta wrong: ' + JSON.stringify(dNegLow));
}

// Zero values (no divide-by-zero / NaN)
const dZero = ctx.ablDelta({ broken: 0, fixed: 0, better: 'low' });
if (dZero.text !== '' || dZero.cls !== 'ok') throw new Error('Zero delta wrong: ' + JSON.stringify(dZero));

// Extreme ratio overflow (must not emit Infinity)
const dExtreme = ctx.ablDelta({ broken: 1e308, fixed: 1e-308, better: 'low' });
if (/\b(NaN|Infinity)\b/.test(dExtreme.text)) throw new Error('Overflowed ratio emitted NaN/Infinity: ' + dExtreme.text);

// renderAblationMetrics with edge-case rows
const mHtml = ctx.renderAblationMetrics([
  null,
  { label: 'Both invalid', broken: '', fixed: null },
  { label: 'Only fixed', broken: '', fixed: 1.5, better: 'low' },
  { label: 'Both zero', broken: 0, fixed: 0, better: 'low' },
  { label: 'Negative', broken: -5, fixed: -1, better: 'high' },
  { label: 'Invalid broken', broken: NaN, fixed: 2, better: 'low' },
]);
if (/\b(NaN|Infinity|undefined)\b/.test(mHtml)) throw new Error('Bad token in metrics HTML: ' + mHtml);
if (mHtml.includes('Both invalid')) throw new Error('Both-invalid metric should be skipped');
if ((mHtml.match(/abl-barrow/g) || []).length !== 6) {
  // Only fixed (1) + Both zero (2) + Negative (2) + NaN broken (1) = 6 bars
  throw new Error('Unexpected bar count (null/empty coerced to 0?): ' + (mHtml.match(/abl-barrow/g) || []).length);
}

// 4. renderAblationCurves with null/""/NaN/single-point/out-of-range xRaw
const cHtml = ctx.renderAblationCurves({
  x: [0, null, '', 2, 999],
  series: [
    { name: 'Broken', role: 'broken', y: [1.0, null, '', NaN, Infinity] },
    { name: 'Fixed', role: 'fixed', y: [2.0, 2.0, 2.0, 2.0] },
  ],
});
if (/\b(NaN|Infinity|undefined)\b/.test(cHtml)) throw new Error('Bad token in curves HTML: ' + cHtml);
if (!cHtml.includes('<polyline')) throw new Error('Expected polyline in curves SVG');

const cEmpty = ctx.renderAblationCurves({ series: [{ name: 'Bad', y: [null, '', NaN] }] });
if (cEmpty !== '') throw new Error('All-invalid curves should return empty string');

// 5. renderAblationHeatmap with null/""/NaN/ragged/negative values
const hHtml = ctx.renderAblationHeatmap({
  title: 'HM',
  rows: ['r0', 'r1'],
  cols: ['c0', 'c1', 'c2'],
  values: [[null, '', -2.5], [0, NaN, 5.0]],
});
if (/\b(NaN|Infinity|undefined)\b/.test(hHtml)) throw new Error('Bad token in heatmap HTML: ' + hHtml);
// Only 3 valid cells (-2.5, 0, 5.0) should render numeric labels (null, "", NaN must NOT render "0.00")
const zeroTexts = (hHtml.match(/>0\.00</g) || []).length;
if (zeroTexts !== 1) throw new Error('Expected exactly 1 cell with 0.00 (null/"" coerced to 0?), got ' + zeroTexts);

const hEmpty = ctx.renderAblationHeatmap({ values: [[null, '', NaN]] });
if (hEmpty !== '') throw new Error('All-invalid heatmap should return empty string');

console.log(JSON.stringify({ ok: true, zeroTexts }));
''')
        self.assertTrue(res['ok'])

    def test_storage_corruption_quota_and_chapter_step_bounds(self) -> None:
        res = _run_node(r'''
// 1. Throwing localStorage (QuotaExceededError / SecurityError) + bad hash must still boot to chapter 1
const throwingStorage = {
  getItem() { throw new Error('SecurityError'); },
  setItem() { throw new Error('QuotaExceededError'); },
  removeItem() { throw new Error('SecurityError'); },
};
const env1 = bootApp({ localStorage: throwingStorage, hash: '#v999' });
await new Promise(r => setImmediate(r));
if (env1.evalIn('activeVideo') !== 1) throw new Error('Expected fallback to video 1, got ' + env1.evalIn('activeVideo'));

// 2. Corrupted localStorage string ('constructor', 'NaN', '-5') must fall back to chapter 1
for (const badVal of ['constructor', 'toString', 'NaN', '-5', '999', '1.5', '']) {
  const envBad = bootApp({ initialStorage: { 'ca-video': badVal } });
  await new Promise(r => setImmediate(r));
  if (envBad.evalIn('activeVideo') !== 1) throw new Error('Bad storage ' + badVal + ' gave ' + envBad.evalIn('activeVideo'));
}

// 3. Empty CHAPTERS array must not throw at startup
const envEmpty = bootApp({ chapters: [], videos: [] });
await new Promise(r => setImmediate(r));

// 4. Prototype keys & bounds on resolveChapter, show, and __CA_JUMP__
const env2 = bootApp();
await new Promise(r => setImmediate(r));
for (const badCh of [0, -1, 99, 1.5, NaN, 'constructor', 'toString', '__proto__', 'abc']) {
  if (env2.ctx.resolveChapter(badCh) !== null) throw new Error('resolveChapter accepted ' + String(badCh));
  const ok = await env2.ctx.window.__CA_JUMP__(badCh, 'a1');
  if (ok !== false) throw new Error('__CA_JUMP__ accepted invalid video ' + String(badCh));
}
if (env2.ctx.resolveChapter(2).n !== 2 || env2.ctx.resolveChapter('2').n !== 2) {
  throw new Error('resolveChapter rejected valid chapter 2');
}
const jumped = await env2.ctx.window.__CA_JUMP__(2, 'a1');
if (jumped !== true || env2.evalIn('activeVideo') !== 2) throw new Error('__CA_JUMP__(2, a1) failed');
const cardA1 = env2.doc.getElementById('card-a1');
if (!cardA1 || cardA1.scrolled < 1) throw new Error('Expected target card to scrollIntoView');

// Out-of-bounds step in __CA_JUMP__ must not throw
const jumpedMissingStep = await env2.ctx.window.__CA_JUMP__(2, 'nonexistent_step');
if (jumpedMissingStep !== true) throw new Error('__CA_JUMP__ with missing step failed');

// 5. Corrupted DB docs in load(), invalid timestamps, and out-of-bounds hints
const corruptDb = {
  doc(key) {
    return {
      async get() {
        if (key === 'codealong/code') return { exists: true, data: () => ({ code: 'NOT_AN_OBJECT', local: [], hint: { a1: 99, a2: -5 } }) };
        if (key === 'codealong/grade') return { exists: true, data: () => ({ at: 'not-a-date', passed: 1, total: 2, steps: { a1: { pass: 1, total: 1, ok: true, hint: 99 }, a2: { pass: 0, total: 1, ok: false, hint: -3 } } }) };
        if (key === 'codealong/results') return { exists: true, data: () => ({ at: 'bad-date', steps: { a1: { at: 'bad-date', checks: null, error: '', code: 'x = ', pass: 0, total: 0 } } }) };
        return { exists: false, data: () => null };
      },
      async set() {},
      async update() {},
    };
  },
};
const envDb = bootApp({
  bridge: {
    ready: Promise.resolve(true),
    db: corruptDb,
    canUpdateContext: () => false,
    onNavigate: () => {},
  },
});
await new Promise(r => setImmediate(r));
await new Promise(r => setImmediate(r));
await new Promise(r => setImmediate(r));
const gradeHtml = envDb.collectHtml(envDb.byId.gradeout);
const stepsHtml = envDb.collectHtml(envDb.byId.steps);
if (gradeHtml.includes('Invalid Date') || stepsHtml.includes('Invalid Date')) {
  throw new Error('Invalid Date leaked into DOM');
}
if (gradeHtml.includes('undefined') || stepsHtml.includes('undefined')) {
  throw new Error('undefined leaked into DOM from out-of-bounds hint/checks');
}
// Clicking a grade jump button when card is removed must not throw
const jumpBtn = envDb.byId.gradeout.querySelector('button.link');
envDb.byId.steps.innerHTML = '';
jumpBtn.click();

// 6. submitAll() switching chapters mid-flight must not throw or leave #grade disabled
let resolveFirstRun;
const envRace = bootApp({
  macRun: () => new Promise(res => {
    if (!resolveFirstRun) resolveFirstRun = () => res({ r: { checks: [['ok', true, '']], error: '', out: '', names: [], pass: 1, total: 1, secs: 0.01 } });
    else res({ r: { checks: [['ok', true, '']], error: '', out: '', names: [], pass: 1, total: 1, secs: 0.01 } });
  }),
});
await new Promise(r => setImmediate(r));
const submitP = envRace.ctx.submitAll();
await new Promise(r => setImmediate(r));
// Switch to video 2 while video 1 is mid-grading!
await envRace.ctx.show(2, false);
resolveFirstRun();
await submitP;
if (envRace.byId.grade.disabled) throw new Error('#grade left disabled after mid-flight chapter switch');

// 7. refresh() when V becomes null mid-flight must not throw
let resolveDbGet;
const envRef = bootApp({
  bridge: {
    ready: Promise.resolve(true),
    db: {
      doc() {
        return {
          get() { return new Promise(r => { resolveDbGet = () => r({ exists: false, data: () => null }); }); },
          async set() {},
          async update() {},
        };
      },
    },
    canUpdateContext: () => false,
    onNavigate: () => {},
  },
});
await new Promise(r => setImmediate(r));
envRef.evalIn('LOAD[1] = "ok";');
envRef.ctx.refresh();
envRef.evalIn('V = null;');
if (resolveDbGet) resolveDbGet();
await new Promise(r => setImmediate(r));

// 8. runTrain ignores corrupted localStorage job id when bridge says 'already running'
const polledIds = [];
const trainVideos = [{
  n: 7, title: 'GPT', vid: 'kCc8FmEb1nY', folder: '07-gpt',
  parts: { B: ['Bigram', 'b.py', '0:00', 0] },
  steps: [{
    id: 'b4', part: 'B', t: 1, at: '0:01', title: 'Train Bigram', say: 'Train',
    box: 'x = 1', given: '', hint: '', holes: '', answer: 'x = 1', checks: "_chk('ok', lambda: True)",
    kind: 'train', train_meta: { label: 'Bigram', est_secs: 10 },
  }],
}];
const trainCh = [{ n: 7, title: 'GPT', stepCount: 1, requiredCount: 1, optionalCount: 0, requiredIds: ['b4'], bundle: 'v07.x.js' }];
const envTrain = bootApp({
  chapters: trainCh,
  videos: trainVideos,
  initialStorage: { 'ca-video': '7', 'ca-active-job-7:b4': '<script>evil</script>' },
  bridge: {
    ready: Promise.resolve(false),
    canUpdateContext: () => false,
    onNavigate: () => {},
    startTrainJob: async () => ({ off: 'A training job is already running.' }),
    pollTrainJob: async id => { polledIds.push(id); return { off: 'not found' }; },
  },
});
await new Promise(r => setImmediate(r));
const trCard = envTrain.doc.getElementById('card-b4');
const trBtn = trCard.querySelectorAll('button').find(b => b.innerHTML.includes('Run training'));
trBtn.click();
await new Promise(r => setImmediate(r));
await new Promise(r => setImmediate(r));
if (polledIds.length !== 0) throw new Error('Corrupted saved job id should not be polled: ' + JSON.stringify(polledIds));

console.log(JSON.stringify({ ok: true }));
''')
        self.assertTrue(res['ok'])

    def test_editor_helpers_keyboard_guards_loss_svg_and_pomo(self) -> None:
        res = _run_node(r'''
const openedExternal = [];
const openedBuildAlong = [];
const { ctx, doc } = bootApp({
  bridge: {
    mode: 'mcp',
    ready: Promise.resolve(false),
    canUpdateContext: () => false,
    onNavigate: () => {},
    openExternal: u => openedExternal.push(u),
    openBuildAlong: p => openedBuildAlong.push(p),
  },
});
await new Promise(r => setImmediate(r));

// 1. dedent at cursor 0 on leading-newline text must NOT corrupt line 2!
const ta = doc.createElement('textarea');
ta.value = '\n    x = 1';
ta.selectionStart = 0;
ta.selectionEnd = 0;
ctx.dedent(ta);
if (ta.value !== '\n    x = 1' || ta.selectionStart !== 0) {
  throw new Error('dedent at pos 0 corrupted line 2: ' + JSON.stringify(ta.value) + ' pos=' + ta.selectionStart);
}

// Normal dedent on line 2
ta.selectionStart = ta.selectionEnd = 7;
ctx.dedent(ta);
if (ta.value !== '\nx = 1' || ta.selectionStart !== 3) {
  throw new Error('normal dedent failed: ' + JSON.stringify(ta.value) + ' pos=' + ta.selectionStart);
}

// newline after colon adds 4 spaces; newline at pos 0 works
ta.value = '  if True:';
ta.selectionStart = ta.selectionEnd = ta.value.length;
ctx.newline(ta);
if (ta.value !== '  if True:\n      ') {
  throw new Error('newline indent failed: ' + JSON.stringify(ta.value));
}

// straightQuotes preserves cursor
ta.value = 'x = \u201Chi\u201D + \u2018!\u2019';
ta.selectionStart = 5; ta.selectionEnd = 7;
ctx.straightQuotes(ta);
if (ta.value !== 'x = "hi" + \'!\'' || ta.selectionStart !== 5 || ta.selectionEnd !== 7) {
  throw new Error('straightQuotes failed: ' + JSON.stringify(ta.value));
}

// 2. Keyboard shortcut guards on card textarea
const cardTa = doc.getElementById('a1-code');
cardTa.value = 'abc';
cardTa.selectionStart = cardTa.selectionEnd = 3;

// Modified shortcuts (Ctrl+Tab, Meta+Enter, Alt+Enter) and IME composing must NOT be hijacked
for (const evInit of [
  { key: 'Tab', ctrlKey: true },
  { key: 'Tab', metaKey: true },
  { key: 'Tab', altKey: true },
  { key: 'Tab', isComposing: true },
  { key: 'Enter', metaKey: true },
  { key: 'Enter', ctrlKey: true },
  { key: 'Enter', isComposing: true },
]) {
  let prevented = false;
  cardTa.dispatchEvent(Object.assign({ type: 'keydown', preventDefault() { prevented = true; } }, evInit));
  if (prevented || cardTa.value !== 'abc') {
    throw new Error('Modified/composing key was hijacked: ' + JSON.stringify(evInit));
  }
}

// Plain Tab inserts 4 spaces
let tabPrevented = false;
cardTa.dispatchEvent({ type: 'keydown', key: 'Tab', preventDefault() { tabPrevented = true; } });
if (!tabPrevented || cardTa.value !== 'abc    ') {
  throw new Error('Plain Tab failed: ' + JSON.stringify(cardTa.value));
}

// 3. renderLossSvg with NaN / null / "" points emits zero NaN/Infinity
const vTrain = {
  n: 7,
  steps: [{
    id: 'b4', kind: 'train',
    train_meta: { label: 'Bigram', ref_curve: [[0, 4.1, 4.2], [NaN, 3.0, 3.1], [10, '', ''], [20, 2.5, 2.6]] },
  }],
};
const lossOut = ctx.renderLossSvg(vTrain, vTrain.steps[0], [{ step: 0, train: 4.0, val: null }, { step: NaN, train: 2.0, val: 2.1 }, { step: 5, train: 2.8, val: 2.9 }]);
if (/\b(NaN|Infinity|undefined)\b/.test(lossOut.svg + lossOut.legend)) {
  throw new Error('NaN/Infinity in renderLossSvg: ' + lossOut.svg + lossOut.legend);
}

// 4. formatColabUsage & formatCuSpent with NaN / bad inputs
const cu1 = ctx.formatColabUsage({ available: true, balance: NaN, active: 0, max_secs: 'bad', ledger: { mtd_runs: 2, mtd_cu_spent: NaN } });
if (/\bNaN\b/.test(cu1)) throw new Error('NaN in formatColabUsage: ' + cu1);
if (ctx.formatCuSpent({ cu_spent: NaN, cu_measured: true }) !== '') throw new Error('NaN in formatCuSpent');
if (ctx.formatCuSpent({ cu_spent: 0.5, cu_measured: true }) !== '−0.50 CU') throw new Error('Unexpected formatCuSpent');

// 5. testsView with null/empty and _close
const tvEmpty = ctx.testsView(null);
if (!tvEmpty.text.includes('# Run checks')) throw new Error('testsView(null) failed');
const tvClose = ctx.testsView("_chk('near', lambda: _close(a, 1.0))");
if (!tvClose.text.includes('_close(a, b, tol)') || !tvClose.text.includes('assert _close(a, 1.0)')) {
  throw new Error('testsView _close failed: ' + tvClose.text);
}

// 6. Focus Pomodoro timer exists and toggles/resets cleanly
const pomoTime = doc.getElementById('ca-pomo-time');
const pomoToggle = doc.getElementById('ca-pomo-toggle');
const pomoReset = doc.getElementById('ca-pomo-reset');
if (pomoTime.textContent !== '25:00') throw new Error('Expected 25:00 initial pomo');
pomoToggle.click();
if (pomoToggle.textContent !== 'Pause') throw new Error('Expected Pause after start');
pomoReset.click();
if (pomoTime.textContent !== '25:00' || pomoToggle.textContent !== 'Start') throw new Error('Pomo reset failed');

// 7. MCP click interceptor handles valid obsidian:// and survives malformed % encoding
const aGood = doc.createElement('a');
aGood.setAttribute('href', 'obsidian://open?vault=ml-wiki&file=build-along%2Ftest.py');
doc._emit('click', { target: aGood, preventDefault() {} });
if (openedBuildAlong[0] !== 'build-along/test.py') throw new Error('Valid obsidian link failed');

const aBad = doc.createElement('a');
aBad.setAttribute('href', 'obsidian://open?vault=ml-wiki&file=%E0%A4%A');
doc._emit('click', { target: aBad, preventDefault() {} }); // must not throw URIError

console.log(JSON.stringify({ ok: true }));
''')
        self.assertTrue(res['ok'])


class TestBuildPyInvariants(unittest.TestCase):
    def test_safe_js_and_safe_json_escaping(self) -> None:
        self.assertEqual(build_mod._safe_js('a="</script>"'), 'a="<\\/script>"')
        self.assertEqual(build_mod._safe_js('a="</SCRIPT>"'), 'a="<\\/SCRIPT>"')
        self.assertEqual(build_mod._safe_js('a="</Script >"'), 'a="<\\/Script >"')
        self.assertEqual(build_mod._safe_json({'x': '</script>'}), '{"x":"<\\/script>"}')

    def test_validate_app_html_forbidden_refs_and_size_ceiling(self) -> None:
        for bad in ('claude.use', 'cdnjs.cloudflare.com', 'fonts.googleapis.com'):
            with self.assertRaises(ValueError):
                build_mod.validate_app_html(f'<html><script src="https://{bad}/x.js"></script></html>')

        with self.assertRaises(RuntimeError):
            build_mod.validate_app_html('x' * 2048, max_app_mib=0.001)

        mib = build_mod.validate_app_html('<!doctype html><html><body>ok</body></html>')
        self.assertGreater(mib, 0.0)
        self.assertLess(mib, 0.01)

    def test_read_required_and_corrupt_config_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            with self.assertRaises(FileNotFoundError):
                build_mod._read_required(td / 'missing.js', 'build bridge first')

            bad_cdn = td / 'cdn.json'
            bad_cdn.write_text('{not valid json', encoding='utf-8')
            with mock.patch.object(build_mod, 'CDN_CONFIG_PATH', bad_cdn), mock.patch.dict('os.environ', {}, clear=False):
                # Clear CODEALONG_CDN_URL if set in env
                with mock.patch.dict('os.environ', {'CODEALONG_CDN_URL': ''}):
                    with self.assertRaises(ValueError):
                        build_mod.load_cdn_origin(None)

            bad_cdn.write_text('["not", "a", "dict"]', encoding='utf-8')
            with mock.patch.object(build_mod, 'CDN_CONFIG_PATH', bad_cdn), mock.patch.dict('os.environ', {'CODEALONG_CDN_URL': ''}):
                with self.assertRaises(ValueError):
                    build_mod.load_cdn_origin(None)

            bad_sigs = td / 'sigs.json'
            bad_sigs.write_text('{bad', encoding='utf-8')
            with mock.patch.object(build_mod, 'STEPS_DIR', td):
                with self.assertRaises(ValueError):
                    build_mod.load_sigs([], refresh=False)

    def test_load_ref_curve_traversal_nan_and_downsampling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            outside = td / 'secret.csv'
            outside.write_text('step,train_loss,val_loss\n0,1.0,1.0\n', encoding='utf-8')
            ba = td / 'ba'
            ba.mkdir()
            csv_file = ba / 'loss.csv'
            csv_file.write_text(
                'step,train_loss,val_loss\n'
                '0,4.12345,4.2\n'
                '1,nan,3.9\n'
                '2,inf,3.8\n'
                '3,3.5,nan\n'
                '4,2.9,3.0\n'
                '5,2.1,2.2\n',
                encoding='utf-8',
            )
            with mock.patch.object(build_mod.ca_lib, 'BA', ba):
                # Path traversal must be rejected
                self.assertEqual(build_mod._load_ref_curve('../secret.csv'), [])
                # NaN/inf train rows dropped; NaN val becomes None
                rows = build_mod._load_ref_curve('loss.csv', max_points=40)
                self.assertEqual(rows, [[0, 4.1235, 4.2], [3, 3.5, None], [4, 2.9, 3.0], [5, 2.1, 2.2]])
                # Downsampling and edge max_points
                self.assertEqual(len(build_mod._load_ref_curve('loss.csv', max_points=3)), 3)
                self.assertEqual(build_mod._load_ref_curve('loss.csv', max_points=1), [[0, 4.1235, 4.2]])
                self.assertEqual(build_mod._load_ref_curve('loss.csv', max_points=0), [])

    def test_normalize_manim_beats_edge_cases(self) -> None:
        self.assertEqual(build_mod._normalize_manim_beats(None), [])
        self.assertEqual(build_mod._normalize_manim_beats('bad'), [])
        beats = build_mod._normalize_manim_beats([
            'not-a-dict',
            {'title': 'NaN beat', 'caption': 'x', 'start': float('nan'), 'end': 2.0},
            {'title': 'Inf beat', 'caption': 'x', 'start': 0.0, 'end': float('inf')},
            {'title': 'Second', 'caption': 'cap2', 'start': 5.0, 'end': 3.0},
            {'title': 'First', 'caption': None, 'start': -2.0, 'end': 4.5},
        ])
        self.assertEqual(len(beats), 2)
        self.assertEqual(beats[0], {'title': 'First', 'caption': '', 'start': 0.0, 'end': 4.5})
        self.assertEqual(beats[1], {'title': 'Second', 'caption': 'cap2', 'start': 5.0, 'end': 5.0})

    def test_build_cdn_assets_handles_corrupt_and_traversal_manim_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            manim_dir = td / 'manim'
            manim_dir.mkdir()
            panels_dir = td / 'panels'
            panels_dir.mkdir()
            memes_dir = td / 'memes'
            memes_dir.mkdir()
            cdn_dir = td / 'cdn'
            # 1. Corrupt JSON manifest (skipped safely)
            (manim_dir / 'v01_corrupt.json').write_text('{half written', encoding='utf-8')
            # 2. Traversal MP4 path (rejected safely)
            (td / 'outside.mp4').write_bytes(b'fake-outside')
            (manim_dir / 'v01_trav.json').write_text(json.dumps({
                'step': '1:a1', 'video': '../outside.mp4', 'duration': 5, 'beats': [],
            }), encoding='utf-8')
            # 3. Bad step key (skipped safely)
            (manim_dir / 'good.mp4').write_bytes(b'fake-mp4-bytes')
            (manim_dir / 'v01_badkey.json').write_text(json.dumps({
                'step': 'notanint:a1', 'video': 'good.mp4', 'duration': 5, 'beats': [],
            }), encoding='utf-8')
            # 4. Valid manifest with unsorted/corrupt beats and zero duration (normalized cleanly)
            (manim_dir / 'v01_ok.json').write_text(json.dumps({
                'step': '1:a1',
                'title': 'Good',
                'video': 'good.mp4',
                'duration': 0,
                'beats': [
                    {'title': 'B2', 'caption': 'c2', 'start': 4.0, 'end': 7.5},
                    {'title': 'B1', 'caption': 'c1', 'start': 0.0, 'end': 4.0},
                    {'title': 'Bad', 'caption': 'x', 'start': 'nan', 'end': 2.0},
                ],
            }), encoding='utf-8')

            fake_videos = [{
                'n': 1, 'title': 'Micrograd', 'vid': 'abc', 'folder': '01',
                'parts': {'A': ['A', 'a.py', '0:00', 0]},
                'steps': [{'id': 'a1', 'part': 'A', 'title': 'Init'}],
            }]
            with mock.patch.object(build_mod, 'MANIM_DIR', manim_dir), \
                 mock.patch.object(build_mod, 'PANELS_DIR', panels_dir), \
                 mock.patch.object(build_mod, 'MEMES_DIR', memes_dir), \
                 mock.patch.object(build_mod, 'CDN_DIR', cdn_dir):
                chapters = build_mod.build_cdn_assets(fake_videos, 'https://cdn.example')
            self.assertEqual(len(chapters), 1)
            bundle_txt = (cdn_dir / chapters[0]['bundle']).read_text(encoding='utf-8')
            self.assertIn('manimPanel', bundle_txt)
            self.assertIn('duration:7.5', bundle_txt)
            self.assertNotIn('outside.mp4', bundle_txt)
            self.assertEqual(len(list((cdn_dir / 'manim').glob('*.mp4'))), 1)

    def test_built_dist_artifacts_and_size_invariants(self) -> None:
        app_html = ROOT / 'dist' / 'app.html'
        manifest_path = ROOT / 'dist' / 'cdn' / 'manifest.json'
        self.assertTrue(app_html.is_file(), 'dist/app.html missing; run npm run build')
        self.assertTrue(manifest_path.is_file(), 'dist/cdn/manifest.json missing; run npm run build')

        raw_html = app_html.read_text(encoding='utf-8')
        size_mib = build_mod.validate_app_html(raw_html, build_mod.MAX_APP_MIB)
        self.assertLess(size_mib, build_mod.MAX_APP_MIB)

        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        chapters = manifest['chapters']
        self.assertGreaterEqual(len(chapters), 14)
        curr_chapters = [c for c in chapters if c.get('track') != 'speedrun']
        self.assertEqual(len(curr_chapters), 12)
        self.assertGreaterEqual(sum(c['stepCount'] for c in chapters), 300)
        for ch in chapters:
            bundle = ROOT / 'dist' / 'cdn' / ch['bundle']
            self.assertTrue(bundle.is_file(), f'Missing CDN bundle {bundle}')
            self.assertEqual(bundle.stat().st_size, ch['bytes'])

    def test_empty_timestamp_hides_watch_link_cleanly(self) -> None:
        res = _run_node(r'''
const { byId, collectHtml } = bootApp({
  chapters: [{ n: 10, title: 'NanoChat 1', stepCount: 2, requiredCount: 2, optionalCount: 0, requiredIds: ['a1', 'a3'], bundle: 'v10.test.js' }],
  videos: [{
    n: 10, title: 'NanoChat 1', vid: '7xTGNNLPyMI', folder: '10-nanochat-sft',
    parts: { A: ['Base', 'part_a.py', '0:01:00', 60], B: ['Code Only', 'part_b.py', '', 0] },
    steps: [
      { id: 'a1', part: 'A', t: 60, at: '0:01:00', title: 'With TS', say: 'Hi', box: 'x = 1', given: '', hint: '', holes: '', answer: 'x = 1', checks: "_chk('ok', lambda: True)", kind: 'here' },
      { id: 'a3', part: 'B', t: 0, at: '', title: 'Code Only', say: 'Hi', box: 'y = 2', given: '', hint: '', holes: '', answer: 'y = 2', checks: "_chk('ok', lambda: True)", kind: 'here' },
    ],
  }],
});
await new Promise(r => setImmediate(r));
const stepsEl = byId.steps;
const fullHtml = collectHtml(stepsEl);
if (!fullHtml.includes('Watch 0:01:00')) throw new Error('Expected Watch link for step with timestamp');
const cardA3 = stepsEl.children.find(c => c.id === 'card-a3');
const metaA3 = collectHtml(cardA3.children[0]);
if (metaA3.includes('class="watch"') || metaA3.includes('youtube.com')) throw new Error('Expected no Watch link when at is empty: ' + metaA3);
const partB = stepsEl.children.find(c => c.id === 'part-10-B');
const partBHtml = collectHtml(partB);
if (partBHtml.includes('youtube.com')) throw new Error('Expected no part YouTube link when part at is empty: ' + partBHtml);
console.log(JSON.stringify({ ok: true }));
''')
        self.assertTrue(res.get('ok'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
