#!/usr/bin/env python3
"""End-to-end Node VM verification suite for all 22 panels/*.js (v1–v10).

Exercises every registered LIVE[...] and STEPVIS[...] panel in a rich DOM/SVG
shim without launching a browser (zero Playwright/Chrome overhead):
- `node --check` syntax check across all 22 `panels/*.js` files
- Full render + button clicks (beat buttons + full cycle of toggle/cycle buttons)
  + slider/select `input`/`change` dispatch + interactive SVG pointer/drag events
  + `LIVE_UPD` callbacks in both reduced-motion and animated modes
- Strict assertions: zero uncaught exceptions, zero `NaN`/`undefined`/`Infinity`
  in SVG coordinates/attributes (`x`, `y`, `width`, `height`, `cx`, `cy`, `r`,
  `d`, `points`, `transform`, `viewBox`, etc.) or `textContent`/`innerHTML`,
  and zero negative SVG dimensions
- Targeted regression tests for fixed v1–v7 edge-case bugs
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent

NODE_HARNESS = r'''
const fs = require('fs');
const vm = require('vm');
const path = require('path');

const root = process.env.CA_ROOT;
const mode = process.env.CA_MODE || 'full';

function parseSimpleSelector(sel) {
  sel = sel.trim();
  const nots = [];
  sel = sel.replace(/:not\(([^)]+)\)/g, (_, inner) => { nots.push(inner.trim()); return ''; });
  let nthChild = null;
  sel = sel.replace(/:nth-child\((\d+)\)/g, (_, d) => { nthChild = parseInt(d, 10); return ''; });
  const attrs = [];
  sel = sel.replace(/\[([^\]]+)\]/g, (_, body) => {
    const m = body.match(/^([^\^=~|\s]+)(?:(\^?=)["']?([^"'\]]*)["']?)?$/);
    if (m) attrs.push({ name: m[1], op: m[2] || null, val: m[3] !== undefined ? m[3] : null });
    return '';
  });
  const classes = [];
  sel = sel.replace(/\.([a-zA-Z0-9_-]+)/g, (_, c) => { classes.push(c); return ''; });
  let id = null;
  sel = sel.replace(/#([a-zA-Z0-9_-]+)/g, (_, i) => { id = i; return ''; });
  const tag = sel.trim() ? sel.trim().toUpperCase() : null;
  return { tag, id, classes, attrs, nots, nthChild };
}

function matchesSimple(node, spec) {
  if (!node || !node.tagName) return false;
  if (spec.tag && spec.tag !== '*' && node.tagName !== spec.tag) return false;
  if (spec.id && node.id !== spec.id) return false;
  if (spec.classes.length) {
    const cls = (node.className || '').split(/\s+/).filter(Boolean);
    for (const c of spec.classes) if (!cls.includes(c)) return false;
  }
  for (const a of spec.attrs) {
    let v;
    if (a.name.startsWith('data-')) {
      const dk = a.name.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      v = node.dataset[dk] !== undefined ? String(node.dataset[dk]) : node.attrs[a.name];
    } else if (a.name === 'id') {
      v = node.id || node.attrs.id;
    } else {
      v = node.attrs[a.name];
    }
    if (v === undefined || v === null) return false;
    if (a.op === '=' && String(v) !== a.val) return false;
    if (a.op === '^=' && !String(v).startsWith(a.val)) return false;
  }
  if (spec.nthChild !== null) {
    if (!node.parentNode) return false;
    if (node.parentNode.children.indexOf(node) + 1 !== spec.nthChild) return false;
  }
  for (const n of spec.nots) {
    if (matchesSimple(node, parseSimpleSelector(n))) return false;
  }
  return true;
}

function matchesSelector(node, sel) {
  return sel.split(',').some(part => {
    const tokens = part.trim().split(/\s+/);
    if (tokens.length === 1) return matchesSimple(node, parseSimpleSelector(tokens[0]));
    if (!matchesSimple(node, parseSimpleSelector(tokens[tokens.length - 1]))) return false;
    let cur = node.parentNode;
    for (let i = tokens.length - 2; i >= 0; i--) {
      const sp = parseSimpleSelector(tokens[i]);
      let found = false;
      while (cur) {
        if (matchesSimple(cur, sp)) { found = true; cur = cur.parentNode; break; }
        cur = cur.parentNode;
      }
      if (!found) return false;
    }
    return true;
  });
}

function isInteractiveVisible(node) {
  let cur = node;
  while (cur) {
    if (cur.style && (cur.style.display === 'none' || cur.style.pointerEvents === 'none')) return false;
    if (cur.attrs && cur.attrs.opacity !== undefined && Number(cur.attrs.opacity) === 0) return false;
    if (cur.hidden) return false;
    cur = cur.parentNode;
  }
  return true;
}

class DOMPointShim {
  constructor(x = 0, y = 0, z = 0, w = 1) {
    this.x = x; this.y = y; this.z = z; this.w = w;
  }
  matrixTransform(m) {
    return new DOMPointShim(
      this.x * m.a + this.y * m.c + m.e,
      this.x * m.b + this.y * m.d + m.f,
      this.z, this.w
    );
  }
}

const SVG_COORD_ATTRS = new Set([
  'x', 'y', 'x1', 'y1', 'x2', 'y2', 'width', 'height',
  'cx', 'cy', 'r', 'rx', 'ry', 'd', 'points', 'transform', 'viewBox',
]);
const NONNEG_ATTRS = new Set(['width', 'height', 'r', 'rx', 'ry']);
const BAD_TOKEN_RE = /\b(NaN|undefined|Infinity)\b/;

function createEnv(opts = {}) {
  const reducedMotion = opts.reducedMotion !== undefined ? !!opts.reducedMotion : true;
  let nullCtm = !!opts.nullCtm;
  let currentPanel = '<load>';
  let currentAction = 'init';
  const issues = [];
  const seenIssue = new Set();
  let nowMs = 0;
  let nextTimerId = 1;
  const timers = new Map();

  function recordIssue(msg) {
    const key = `${currentPanel}|${msg.slice(0, 120)}`;
    if (seenIssue.has(key)) return;
    seenIssue.add(key);
    issues.push({ panel: currentPanel, action: currentAction, msg });
  }

  function flushTimers(maxSteps = 40) {
    for (let step = 0; step < maxSteps && timers.size > 0; step++) {
      let minDue = Infinity;
      for (const t of timers.values()) if (t.due < minDue) minDue = t.due;
      nowMs = Math.max(nowMs + 150, minDue);
      const ready = [];
      for (const [id, t] of timers.entries()) if (t.due <= nowMs) ready.push([id, t]);
      for (const [id, t] of ready) {
        timers.delete(id);
        try { t.fn(); } catch (err) { recordIssue(`TIMER ERROR: ${err.stack || err}`); }
      }
    }
    timers.clear();
  }

  function clearChildren(node) {
    for (const ch of node.children) ch.parentNode = null;
    node.children = [];
  }

  function makeClassList(node) {
    return {
      add(...cs) {
        const s = new Set((node.className || '').split(/\s+/).filter(Boolean));
        cs.forEach(c => s.add(c));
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

  function makeNode(tag, isSvg = false) {
    const t = String(tag).toLowerCase();
    const styleObj = new Proxy({}, {
      set(obj, prop, val) {
        const sv = String(val);
        if (BAD_TOKEN_RE.test(sv)) recordIssue(`Bad style.${String(prop)}=${sv.slice(0, 80)} on <${t}>`);
        obj[prop] = val;
        return true;
      },
    });
    const node = {
      tagName: t.toUpperCase(),
      _isSvg: isSvg,
      id: '',
      type: '',
      value: '',
      min: '0',
      max: '100',
      step: '1',
      checked: false,
      disabled: false,
      hidden: false,
      title: '',
      tabIndex: 0,
      width: 100,
      height: 100,
      _className: '',
      get className() { return this._className; },
      set className(v) { this._className = String(v); },
      _textContent: '',
      get textContent() {
        if (this.children.length === 0) return this._textContent;
        return this._textContent + this.children.map(c => c.textContent || '').join('');
      },
      set textContent(v) {
        const s = v == null ? '' : String(v);
        if (BAD_TOKEN_RE.test(s)) recordIssue(`Bad textContent on <${t}>: ${s.slice(0, 120)}`);
        this._textContent = s;
        clearChildren(this);
      },
      _innerHTML: '',
      get innerHTML() { return this._innerHTML; },
      set innerHTML(v) {
        const s = v == null ? '' : String(v);
        if (BAD_TOKEN_RE.test(s)) recordIssue(`Bad innerHTML on <${t}>: ${s.slice(0, 120)}`);
        this._innerHTML = s;
        clearChildren(this);
      },
      attrs: {},
      dataset: new Proxy({}, {
        set(obj, prop, val) { obj[prop] = String(val); return true; },
      }),
      style: styleObj,
      children: [],
      listeners: {},
      parentNode: null,
      get firstChild() { return this.children[0] || null; },
      get lastChild() { return this.children[this.children.length - 1] || null; },
      get nextSibling() {
        if (!this.parentNode) return null;
        const i = this.parentNode.children.indexOf(this);
        return i >= 0 ? (this.parentNode.children[i + 1] || null) : null;
      },
      setAttribute(k, v) {
        const sv = String(v);
        if (k === 'id') this.id = sv;
        if (k === 'class') this._className = sv;
        if (k.startsWith('data-')) {
          const dk = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
          this.dataset[dk] = sv;
        }
        if (SVG_COORD_ATTRS.has(k) || this._isSvg) {
          if (BAD_TOKEN_RE.test(sv)) {
            recordIssue(`Bad SVG attr <${t}> ${k}=${sv.slice(0, 120)}`);
          }
          if (NONNEG_ATTRS.has(k) && this._isSvg && t !== 'svg') {
            const num = Number(v);
            if (Number.isFinite(num) && num < -1e-9) {
              recordIssue(`Negative SVG attr <${t}> ${k}=${sv}`);
            }
          }
        }
        this.attrs[k] = sv;
      },
      getAttribute(k) {
        if (k === 'id' && this.id) return this.id;
        if (k === 'class' && this._className) return this._className;
        return this.attrs[k] !== undefined ? this.attrs[k] : null;
      },
      removeAttribute(k) {
        delete this.attrs[k];
        if (k === 'id') this.id = '';
      },
      appendChild(c) {
        if (typeof c === 'string') { this._textContent += c; return c; }
        if (c.parentNode) c.parentNode.removeChild(c);
        c.parentNode = this;
        this.children.push(c);
        return c;
      },
      append(...xs) { xs.forEach(x => this.appendChild(x)); },
      insertBefore(c, ref) {
        if (c.parentNode) c.parentNode.removeChild(c);
        c.parentNode = this;
        const i = ref ? this.children.indexOf(ref) : -1;
        if (i >= 0) this.children.splice(i, 0, c); else this.children.push(c);
        return c;
      },
      before(...xs) {
        if (!this.parentNode) return;
        for (const x of xs) this.parentNode.insertBefore(x, this);
      },
      removeChild(c) {
        const i = this.children.indexOf(c);
        if (i >= 0) { this.children.splice(i, 1); c.parentNode = null; }
        return c;
      },
      remove() { if (this.parentNode) this.parentNode.removeChild(this); },
      replaceChildren(...xs) { clearChildren(this); this.append(...xs); },
      addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
      removeEventListener(ev, fn) {
        if (!this.listeners[ev]) return;
        this.listeners[ev] = this.listeners[ev].filter(f => f !== fn);
      },
      dispatchEvent(ev) {
        const e = Object.assign({
          target: this, currentTarget: this,
          preventDefault() {}, stopPropagation() {},
          clientX: 200, clientY: 150, pointerId: 1, button: 0,
          touches: [{ clientX: 200, clientY: 150 }],
        }, ev);
        let cur = this;
        while (cur) {
          e.currentTarget = cur;
          const fns = (cur.listeners && cur.listeners[e.type]) || [];
          for (const fn of fns) fn(e);
          cur = cur.parentNode;
        }
        return true;
      },
      click() { this.dispatchEvent({ type: 'click' }); },
      closest(sel) {
        let cur = this;
        while (cur) {
          if (matchesSelector(cur, sel)) return cur;
          cur = cur.parentNode;
        }
        return null;
      },
      matches(sel) { return matchesSelector(this, sel); },
      querySelectorAll(sel) {
        const out = [];
        const walk = n => {
          for (const ch of n.children) {
            if (matchesSelector(ch, sel)) out.push(ch);
            walk(ch);
          }
        };
        walk(this);
        return out;
      },
      querySelector(sel) { return this.querySelectorAll(sel)[0] || null; },
      getBoundingClientRect() { return { left: 0, top: 0, width: 698, height: 393, right: 698, bottom: 393 }; },
      getScreenCTM() {
        if (nullCtm) return null;
        const sx = 698 / 14.222, sy = 393 / 8, ex = 698 / 2, ey = 393 / 2;
        return {
          a: sx, b: 0, c: 0, d: sy, e: ex, f: ey,
          inverse() { return { a: 1 / sx, b: 0, c: 0, d: 1 / sy, e: -ex / sx, f: -ey / sy }; },
        };
      },
      getBBox() { return { x: 0, y: 0, width: 1.5, height: 0.4 }; },
      getComputedTextLength() {
        const fs = parseFloat(this.attrs['font-size']) || 0.3;
        return Math.max(0.1, (this.textContent || '').length * fs * 0.55);
      },
      getTotalLength() { return 10; },
      setPointerCapture() {},
      releasePointerCapture() {},
      getContext(kind) {
        if (kind !== '2d') return null;
        return {
          fillStyle: '#000', strokeStyle: '#000',
          createImageData(w, h) { return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; },
          putImageData() {}, fillRect() {}, clearRect() {},
          beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, fill() {},
        };
      },
      toDataURL() { return 'data:image/png;base64,iVBORw0KGgo='; },
    };
    node.classList = makeClassList(node);
    return node;
  }

  const ST = {};
  const ctx = {
    window: {},
    document: {
      body: makeNode('body'),
      createElement: tag => makeNode(tag, false),
      createElementNS: (_, tag) => makeNode(tag, true),
      createComment: txt => ({ nodeType: 8, textContent: txt, parentNode: null, remove() { if (this.parentNode) this.parentNode.removeChild(this); } }),
      addEventListener() {}, removeEventListener() {},
      getElementById: () => null, querySelector: () => null, querySelectorAll: () => [],
    },
    addEventListener() {}, removeEventListener() {},
    matchMedia: () => ({ matches: reducedMotion }),
    performance: { now: () => nowMs },
    setTimeout: (fn, ms) => { const id = nextTimerId++; timers.set(id, { fn, due: nowMs + (Number(ms) || 0) }); return id; },
    clearTimeout: id => { timers.delete(id); },
    setInterval: () => 1, clearInterval: () => {},
    requestAnimationFrame: fn => { fn(nowMs); return 1; }, cancelAnimationFrame: () => {},
    MutationObserver: class { observe() {} disconnect() {} },
    DOMPoint: DOMPointShim,
    atob: s => Buffer.from(s, 'base64').toString('binary'),
    btoa: s => Buffer.from(s, 'binary').toString('base64'),
    TextEncoder, TextDecoder,
    Math, Number, String, Array, Object, Map, Set, JSON, RegExp,
    Uint8Array, Uint8ClampedArray, Float32Array, Float64Array, Int32Array,
    isFinite, isNaN, parseInt, parseFloat, encodeURIComponent, decodeURIComponent,
    el(tag, cls, html) {
      const e = makeNode(tag, false);
      if (cls) e.className = cls;
      if (html != null) e.innerHTML = String(html);
      return e;
    },
    esc(s) { return String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]); },
    plain(s) { return String(s || '').replace(/[\u2018\u2019]/g, "'").replace(/[\u201C\u201D]/g, '"').replace(/\u2014/g, '--').replace(/\u2026/g, '...'); },
    st(n) { return ST[n] || (ST[n] = { code: {}, local: {}, hint: {} }); },
    macResult: (n, s) => ctx.RES[n] && ctx.RES[n].steps && ctx.RES[n].steps[s.id],
    RES: {},
    PANELDATA: {},
    console,
  };
  ctx.window = ctx;
  const vmCtx = vm.createContext(ctx);

  vm.runInContext(fs.readFileSync(path.join(root, 'src/ui/visuals_kit.js'), 'utf8'), vmCtx, { filename: 'visuals_kit.js' });

  const panelsDir = path.join(root, 'panels');
  const jsonFiles = fs.readdirSync(panelsDir).filter(f => f.endsWith('.json')).sort();
  for (const jf of jsonFiles) {
    const key = jf.slice(0, -5).split('-').slice(1).join('-');
    ctx.PANELDATA[key] = JSON.parse(fs.readFileSync(path.join(panelsDir, jf), 'utf8'));
  }

  const jsFiles = fs.readdirSync(panelsDir).filter(f => f.endsWith('.js')).sort();
  for (const pf of jsFiles) {
    currentPanel = pf;
    currentAction = 'load';
    try {
      vm.runInContext(fs.readFileSync(path.join(panelsDir, pf), 'utf8'), vmCtx, { filename: pf });
    } catch (err) {
      recordIssue(`LOAD ERROR: ${err.stack || err}`);
    }
  }

  return {
    ctx,
    vmCtx,
    jsFiles,
    jsonFiles,
    issues,
    makeNode,
    flushTimers,
    setContext(p, a) { currentPanel = p; currentAction = a; },
    setNullCtm(v) { nullCtm = !!v; },
    LIVE: vm.runInContext('LIVE', vmCtx),
    STEPVIS: vm.runInContext('STEPVIS', vmCtx),
    LIVE_UPD: vm.runInContext('LIVE_UPD', vmCtx),
    UNLOCK: vm.runInContext('UNLOCK', vmCtx),
  };
}

function walkAudit(node, record) {
  if (node._isSvg) {
    for (const [k, v] of Object.entries(node.attrs)) {
      if ((SVG_COORD_ATTRS.has(k) || k === 'fill' || k === 'stroke' || k === 'opacity') && BAD_TOKEN_RE.test(v)) {
        record(`Post-render bad SVG attr <${node.tagName.toLowerCase()}> ${k}=${v.slice(0, 120)}`);
      }
    }
  }
  if (node.children.length === 0 && BAD_TOKEN_RE.test(node._textContent || '')) {
    record(`Post-render bad textContent <${node.tagName.toLowerCase()}>: ${node._textContent.slice(0, 120)}`);
  }
  for (const ch of node.children) walkAudit(ch, record);
}

function collectDatasetSvgNodes(rootEl) {
  const out = [];
  const walk = n => {
    for (const c of n.children) {
      if (c._isSvg && Object.keys(c.dataset).length > 0) out.push(c);
      walk(c);
    }
  };
  walk(rootEl);
  return out;
}

if (mode === 'full') {
  const summary = { passes: {} };
  for (const reducedMotion of [true, false]) {
    const env = createEnv({ reducedMotion });
    let buttonsClicked = 0;
    let controlsDispatched = 0;
    let pointerEvents = 0;

    const exercisePanel = (name, fn, vidNum) => {
      env.setContext(name, 'render');
      const card = env.makeNode('div');
      card.id = 'card-' + name.replace(':', '-');
      const ta = env.makeNode('textarea');
      ta.className = 'code';
      card.appendChild(ta);

      let box;
      try {
        box = fn(vidNum);
        if (!box) throw new Error('Panel returned falsy');
        card.appendChild(box);
        env.flushTimers();
      } catch (err) {
        env.issues.push({ panel: name, action: 'render', msg: `RENDER ERROR: ${err.stack || err}` });
        return;
      }

      const allBtns = box.querySelectorAll('button');
      const beatBtns = allBtns.filter(b => b.dataset.k !== undefined);
      const otherBtns = allBtns.filter(b => b.dataset.k === undefined);

      // Cycle every non-beat button through its full option list (up to 10 clicks)
      for (let oi = 0; oi < otherBtns.length; oi++) {
        const ob = otherBtns[oi];
        const startLabel = ob.textContent || ob.innerHTML;
        for (let rep = 0; rep < 10; rep++) {
          env.setContext(name, `cycleBtn[${oi}] rep=${rep}`);
          try { ob.click(); env.flushTimers(); buttonsClicked++; } catch (err) {
            env.issues.push({ panel: name, action: `cycleBtn[${oi}]`, msg: `CLICK ERROR: ${err.stack || err}` });
          }
          if (rep > 0 && (ob.textContent || ob.innerHTML) === startLabel) break;
        }
      }

      // Click every beat button forward
      for (let bi = 0; bi < beatBtns.length; bi++) {
        env.setContext(name, `beatBtn[${bi}]`);
        try { beatBtns[bi].click(); env.flushTimers(); buttonsClicked++; } catch (err) {
          env.issues.push({ panel: name, action: `beatBtn[${bi}]`, msg: `CLICK ERROR: ${err.stack || err}` });
        }
      }

      // Exercise any sliders / inputs / selects
      const ctrls = [...box.querySelectorAll('input'), ...box.querySelectorAll('select')];
      for (let ci = 0; ci < ctrls.length; ci++) {
        const c = ctrls[ci];
        env.setContext(name, `ctrl[${ci}] ${c.tagName}`);
        try {
          if (c.tagName === 'INPUT') {
            c.value = c.max || '1';
            c.dispatchEvent({ type: 'input' });
            c.dispatchEvent({ type: 'change' });
          } else {
            c.dispatchEvent({ type: 'change' });
          }
          env.flushTimers();
          controlsDispatched++;
        } catch (err) {
          env.issues.push({ panel: name, action: `ctrl[${ci}]`, msg: `CTRL ERROR: ${err.stack || err}` });
        }
      }

      // Exercise visible interactive SVG elements (pointermove + click) in reduced pass
      if (reducedMotion) {
        const dataNodes = collectDatasetSvgNodes(box);
        for (const nd of dataNodes) {
          if (!isInteractiveVisible(nd)) continue;
          env.setContext(name, `pointer <${nd.tagName.toLowerCase()}>`);
          try {
            nd.dispatchEvent({ type: 'pointermove', clientX: 250, clientY: 180 });
            nd.dispatchEvent({ type: 'click', clientX: 250, clientY: 180 });
            pointerEvents++;
          } catch (err) {
            env.issues.push({ panel: name, action: 'pointer', msg: `POINTER ERROR: ${err.stack || err}` });
          }
        }
      }

      walkAudit(box, msg => env.issues.push({ panel: name, action: 'post-audit', msg }));
    };

    for (const [k, fn] of Object.entries(env.LIVE)) {
      const m = k.match(/^v(\d+)/);
      exercisePanel('LIVE:' + k, fn, m ? Number(m[1]) : 1);
    }
    for (const [k, fn] of Object.entries(env.STEPVIS)) {
      const m = k.match(/^(\d+):/);
      exercisePanel('STEPVIS:' + k, fn, m ? Number(m[1]) : 1);
    }
    for (let i = 0; i < env.LIVE_UPD.length; i++) {
      env.setContext(`LIVE_UPD[${i}]`, 'call');
      try { env.LIVE_UPD[i](); env.flushTimers(); } catch (err) {
        env.issues.push({ panel: `LIVE_UPD[${i}]`, action: 'call', msg: `LIVE_UPD ERROR: ${err.stack || err}` });
      }
    }

    summary.passes[reducedMotion ? 'reduced' : 'animated'] = {
      jsFiles: env.jsFiles.length,
      jsonFiles: env.jsonFiles.length,
      liveCount: Object.keys(env.LIVE).length,
      stepvisCount: Object.keys(env.STEPVIS).length,
      liveUpdCount: env.LIVE_UPD.length,
      buttonsClicked,
      controlsDispatched,
      pointerEvents,
      issues: env.issues,
    };
  }
  console.log(JSON.stringify(summary));
} else if (mode === 'regressions') {
  const results = [];

  // Regression 1: STEPVIS['6:d3'] cycling to case 2 (n=2 on (4, 8, 10)) must never emit fill="undefined"
  {
    const env = createEnv({ reducedMotion: true });
    const box = env.STEPVIS['6:d3'](6);
    env.flushTimers();
    const cycleBtn = box.querySelectorAll('button').find(b => b.dataset.k === undefined);
    if (!cycleBtn) throw new Error('6:d3 missing case cycle button');
    for (let i = 0; i < 4; i++) { cycleBtn.click(); env.flushTimers(); }
    if (env.issues.length) throw new Error('6:d3 regression failed: ' + JSON.stringify(env.issues));
    results.push('6:d3_ok');
  }

  // Regression 2: STEPVIS['7:a1'] toggling tiny Shakespeare from beat 0 and hovering '!'/'$'/'&'/'\''/'-'
  {
    const env = createEnv({ reducedMotion: true });
    const box = env.STEPVIS['7:a1'](7);
    env.flushTimers();
    const cycleBtn = box.querySelectorAll('button').find(b => b.dataset.k === undefined);
    if (!cycleBtn) throw new Error('7:a1 missing cycle button');
    cycleBtn.click(); // switches to tiny Shakespeare while P.at === 0
    env.flushTimers();
    const info = box.querySelector('.sp-info');
    const tiles = collectDatasetSvgNodes(box).filter(n => isInteractiveVisible(n) && n.dataset.h);
    if (tiles.length < 9) throw new Error('7:a1 expected >= 9 visible tiny Shakespeare tiles, got ' + tiles.length);
    for (const tl of tiles) {
      tl.dispatchEvent({ type: 'pointermove', clientX: 250, clientY: 180 });
      if (info.innerHTML.includes('chars[-1]') || info.innerHTML.includes('undefined')) {
        throw new Error(`7:a1 invalid hover readout for ${JSON.stringify(tl.dataset.h)}: ${info.innerHTML}`);
      }
    }
    if (env.issues.length) throw new Error('7:a1 regression failed: ' + JSON.stringify(env.issues));
    results.push('7:a1_ok');
  }

  // Regression 3: STEPVIS['2:c1'] dragging all 27 bars to 0 then playing beat 3 in animated mode must not emit NaN
  {
    const env = createEnv({ reducedMotion: false });
    const box = env.STEPVIS['2:c1'](2);
    env.flushTimers();
    const beatBtns = box.querySelectorAll('button').filter(b => b.dataset.k !== undefined);
    beatBtns[0].click(); env.flushTimers();
    const bars = box.querySelectorAll('[data-i]');
    if (bars.length !== 27) throw new Error('2:c1 expected 27 bars, got ' + bars.length);
    for (const bar of bars) {
      bar.dispatchEvent({ type: 'pointerdown', clientX: 200, clientY: 393 });
      bar.dispatchEvent({ type: 'pointermove', clientX: 200, clientY: 393 });
      bar.dispatchEvent({ type: 'pointerup', clientX: 200, clientY: 393 });
    }
    beatBtns[2].click(); // beat 3: p / p.sum()
    env.flushTimers();
    if (env.issues.length) throw new Error('2:c1 zero-drag regression failed: ' + JSON.stringify(env.issues));
    results.push('2:c1_ok');
  }

  // Regression 4: null getScreenCTM() during pointer drag in v1-m1, v1-m2, and v2-cd must not throw
  {
    const env = createEnv({ reducedMotion: true, nullCtm: true });
    for (const [k, vn] of [['1:a2', 1], ['1:c1', 1], ['1:c2', 1], ['2:c1', 2]]) {
      const box = env.STEPVIS[k](vn);
      env.flushTimers();
      const targets = [
        ...box.querySelectorAll('svg'),
        ...box.querySelectorAll('[data-node]'),
        ...box.querySelectorAll('[data-i]'),
      ];
      for (const t of targets) {
        t.dispatchEvent({ type: 'pointerdown', clientX: 200, clientY: 150 });
        t.dispatchEvent({ type: 'pointermove', clientX: 220, clientY: 120 });
        t.dispatchEvent({ type: 'pointerup', clientX: 220, clientY: 120 });
        t.dispatchEvent({ type: 'touchstart', touches: [{ clientX: 200, clientY: 150 }] });
      }
    }
    if (env.issues.length) throw new Error('nullCtm regression failed: ' + JSON.stringify(env.issues));
    results.push('null_ctm_ok');
  }

  console.log(JSON.stringify({ ok: true, results }));
}
'''


class TestAllPanels(unittest.TestCase):
    def test_all_22_panel_files_node_check(self) -> None:
        panel_files = sorted((ROOT / 'panels').glob('*.js'))
        self.assertGreaterEqual(len(panel_files), 22, f'Expected >=22 panel JS files, found {len(panel_files)}')
        for pf in panel_files:
            proc = subprocess.run(
                ['node', '--check', str(pf)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f'node --check failed for {pf.name}:\n{proc.stderr}')

    def test_all_live_and_stepvis_panels_render_and_interact_cleanly(self) -> None:
        proc = subprocess.run(
            ['node', '-e', NODE_HARNESS],
            env={**os.environ, 'CA_ROOT': str(ROOT), 'CA_MODE': 'full'},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f'Panel Node VM harness crashed:\n{proc.stderr}\n{proc.stdout}')
        data = json.loads(proc.stdout)
        for pass_name in ('reduced', 'animated'):
            p = data['passes'][pass_name]
            self.assertGreaterEqual(p['jsFiles'], 22)
            self.assertGreaterEqual(p['liveCount'], 8)
            self.assertEqual(p['stepvisCount'], 121)
            self.assertGreaterEqual(p['buttonsClicked'], 500)
            self.assertEqual(
                p['issues'],
                [],
                f"{pass_name} pass found {len(p['issues'])} panel issue(s):\n"
                + '\n'.join(f"  [{i['panel']}] ({i['action']}): {i['msg']}" for i in p['issues'][:25]),
            )

    def test_legacy_panel_edge_case_regressions(self) -> None:
        proc = subprocess.run(
            ['node', '-e', NODE_HARNESS],
            env={**os.environ, 'CA_ROOT': str(ROOT), 'CA_MODE': 'regressions'},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f'Regression check failed:\n{proc.stderr}\n{proc.stdout}')
        data = json.loads(proc.stdout)
        self.assertTrue(data.get('ok'))
        self.assertEqual(data.get('results'), ['6:d3_ok', '7:a1_ok', '2:c1_ok', 'null_ctm_ok'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
