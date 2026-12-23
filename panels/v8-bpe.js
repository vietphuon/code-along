// ---------- Video 8 interactive SVG labs: BPE merge step-through, UTF-8 bytes & GPT-2/GPT-4 regex chunker ----------
(() => {
  const C = {
    B: '#58C4DD', T: '#5CD0B3', G: '#83C167', Y: '#FFFF00',
    O: '#F0AC5F', R: '#FC6255', P: '#9A72AC',
    W: '#F0F0F0', M: '#BBBBBB', D: '#888888', K: '#2A303A',
  };
  const ENC = new TextEncoder();
  const DEC = new TextDecoder('utf-8', {fatal: false});

  function utf8Bytes(str) {
    return Array.from(ENC.encode(str));
  }
  function byteLabel(bytes) {
    const s = DEC.decode(new Uint8Array(bytes));
    return s.replace(/\n/g, '↵').replace(/ /g, '␣');
  }
  function hexByte(b) {
    return b.toString(16).toUpperCase().padStart(2, '0');
  }
  function getStats(ids) {
    const map = new Map();
    for (let i = 0; i + 1 < ids.length; i++) {
      const k = ids[i] + ',' + ids[i + 1];
      const cur = map.get(k);
      if (cur) cur.count++;
      else map.set(k, {a: ids[i], b: ids[i + 1], count: 1});
    }
    return Array.from(map.values()).sort((x, y) => y.count - x.count);
  }
  function mergeIds(ids, a, b, idx) {
    const out = [];
    for (let i = 0; i < ids.length; ) {
      if (i + 1 < ids.length && ids[i] === a && ids[i + 1] === b) {
        out.push(idx);
        i += 2;
      } else {
        out.push(ids[i]);
        i += 1;
      }
    }
    return out;
  }

  // ---------- LIVE['v8_bpe']: Interactive UTF-8 Bytes + BPE Merge Step-Through ----------
  LIVE['v8_bpe'] = () => {
    const PRESETS = [
      {name: 'Karpathy text', text: 'the cat sat on the mat. the cat ate the rat.'},
      {name: 'Korean + Emoji', text: '안녕하세요 👋 (hi!)'},
      {name: 'Classic BPE', text: 'aaabdaaabac'},
    ];
    let presetIdx = 0;
    let mergeCount = 0;
    let selectedTok = null;
    let beat = 1;

    function computeState() {
      const text = PRESETS[presetIdx].text;
      const raw = utf8Bytes(text);
      const vocab = {};
      const parents = {};
      for (let i = 0; i < 256; i++) vocab[i] = [i];
      let ids = raw.slice();
      const history = [];
      for (let m = 0; m < mergeCount; m++) {
        const st = getStats(ids);
        if (!st.length || st[0].count < 2) break;
        const best = st[0];
        const idx = 256 + m;
        vocab[idx] = vocab[best.a].concat(vocab[best.b]);
        parents[idx] = [best.a, best.b];
        ids = mergeIds(ids, best.a, best.b, idx);
        history.push({idx, a: best.a, b: best.b, count: best.count, label: byteLabel(vocab[idx])});
      }
      mergeCount = history.length;
      const stats = getStats(ids);
      return {text, raw, ids, vocab, parents, history, stats};
    }

    const P = stepPanel(
      ['UTF-8 bytes', 'get_stats pairs', 'BPE merge loop', 'Vocab decode tree'],
      'Hover any tile to inspect bytes or merge lineage. Use + Merge / − Undo to step BPE live.',
      k => { beat = k; render(true); }
    );
    const strip = SP.strip(P, [
      ['str (Unicode)', 'data'],
      ['UTF-8 bytes', 'recipe'],
      ['get_stats', 'recipe'],
      ['merge → 256+', 'learned'],
      ['vocab decode', 'target'],
    ], 'UTF-8 bytes');
    strip.note('interactive SVG lab');

    const root = P.group();
    const head = P.text('', -6.7, 3.45, 29, C.W, SP.MONO, 'start');
    const sub = P.text('', 6.7, 3.45, 21, C.D, SP.MONO, 'end');

    function clearRoot() {
      while (root.firstChild) root.removeChild(root.firstChild);
    }

    function drawUtf8(st, ease) {
      head.textContent = 's.encode("utf-8")  →  bytes 0..255';
      const chars = Array.from(st.text);
      const shown = chars.slice(0, 18);
      sub.textContent = `${chars.length} chars → ${st.raw.length} UTF-8 bytes`;

      const cw = Math.min(0.68, 12.6 / Math.max(shown.length, 1));
      const x0 = -((shown.length * cw) / 2);
      const charY = 1.95;
      const byteRows = [];
      shown.forEach((ch, ci) => {
        const bs = utf8Bytes(ch);
        const col = bs.length === 1 ? C.B : bs.length === 2 ? C.T : bs.length === 3 ? C.O : C.R;
        const cx = x0 + (ci + 0.5) * cw;
        const g = P.el('g', {opacity: ease}, root);
        g.dataset.tip = `'${ch === ' ' ? '␣' : ch}'  U+${ch.codePointAt(0).toString(16).toUpperCase().padStart(4, '0')}  →  ${bs.length} byte${bs.length > 1 ? 's' : ''}: [${bs.join(', ')}] (0x${bs.map(hexByte).join(' ')})`;
        SP.rect(P, cx - cw * 0.44, charY + 0.34, cw * 0.88, 0.68, {rx: 0.06, fill: '#0b1118', stroke: col, 'stroke-width': 0.028}, g);
        P.text(ch === ' ' ? '␣' : ch, cx, charY, 24, C.W, SP.MONO, 'middle', g);
        P.text(bs.length + 'B', cx, charY - 0.52, 16, col, SP.MONO, 'middle', g);
        bs.forEach(b => byteRows.push({b, col, srcX: cx, ch}));
      });

      const shownB = byteRows.slice(0, 26);
      const bw = Math.min(0.49, 13.0 / Math.max(shownB.length, 1));
      const bx0 = -((shownB.length * bw) / 2);
      const byteY = -0.75;
      shownB.forEach((item, bi) => {
        const bx = bx0 + (bi + 0.5) * bw;
        P.el('line', {
          x1: item.srcX, y1: -(charY - 0.66),
          x2: bx, y2: -(byteY + 0.38),
          stroke: item.col, 'stroke-width': 0.015, opacity: 0.45 * ease,
        }, root);
        const g = P.el('g', {opacity: ease}, root);
        g.dataset.tip = `byte[${bi}] = ${item.b} (0x${hexByte(item.b)}) from '${item.ch === ' ' ? '␣' : item.ch}'`;
        SP.rect(P, bx - bw * 0.44, byteY + 0.34, bw * 0.88, 0.68, {rx: 0.05, fill: '#101620', stroke: item.col, 'stroke-width': 0.022}, g);
        P.text(String(item.b), bx, byteY + 0.08, 15, C.W, SP.MONO, 'middle', g);
        P.text(hexByte(item.b), bx, byteY - 0.16, 13, item.col, SP.MONO, 'middle', g);
      });

      // Legend at bottom
      const leg = [
        [C.B, '1 byte (ASCII 0–127)'],
        [C.O, '3 bytes (CJK / Hangul)'],
        [C.R, '4 bytes (Emoji)'],
      ];
      leg.forEach(([col, lbl], i) => {
        const lx = -5.6 + i * 4.1;
        SP.rect(P, lx, -2.55, 0.24, 0.24, {rx: 0.04, fill: col}, root);
        P.text(lbl, lx + 0.36, -2.67, 19, C.M, SP.SERIF, 'start', root);
      });
      P.text('Raw UTF-8 fixes vocab_size = 256, but sequences are long — BPE merges frequent pairs into 256+.', 0, -3.45, 20, C.D, SP.SERIF, 'middle', root);
    }

    function drawStats(st, ease) {
      const top = st.stats[0];
      head.textContent = 'stats = get_stats(ids)  # count consecutive (a, b)';
      sub.textContent = `${st.ids.length} tokens · ${st.stats.length} unique pairs`;

      const shown = st.ids.slice(0, 22);
      const tw = Math.min(0.58, 13.0 / Math.max(shown.length, 1));
      const x0 = -((shown.length * tw) / 2);
      const yTop = 2.0;

      shown.forEach((id, i) => {
        const isBest = top && (
          (i + 1 < shown.length && shown[i] === top.a && shown[i + 1] === top.b) ||
          (i > 0 && shown[i - 1] === top.a && shown[i] === top.b)
        );
        const col = isBest ? C.Y : id >= 256 ? C.T : C.B;
        const cx = x0 + (i + 0.5) * tw;
        const g = P.el('g', {opacity: ease}, root);
        g.dataset.tip = `pos ${i}: token ${id} = "${byteLabel(st.vocab[id])}"`;
        SP.rect(P, cx - tw * 0.44, yTop + 0.34, tw * 0.88, 0.68, {
          rx: 0.05, fill: isBest ? '#242208' : '#0d131b', stroke: col, 'stroke-width': isBest ? 0.032 : 0.02,
        }, g);
        P.text(byteLabel(st.vocab[id]).slice(0, 3), cx, yTop + 0.1, 16, C.W, SP.MONO, 'middle', g);
        P.text(String(id), cx, yTop - 0.16, 13, col, SP.MONO, 'middle', g);
      });

      // Top 6 pairs bar chart
      const bars = st.stats.slice(0, 6);
      const maxC = bars.length ? Math.max(bars[0].count, 1) : 1;
      P.text('Top adjacent pairs (max wins next merge):', -6.4, 0.72, 22, C.M, SP.SERIF, 'start', root);
      bars.forEach((p, i) => {
        const y = 0.1 - i * 0.56;
        const la = byteLabel(st.vocab[p.a]), lb = byteLabel(st.vocab[p.b]);
        const win = i === 0 && p.count >= 2;
        const col = win ? C.Y : C.B;
        const bw = (p.count / maxC) * 7.0 * ease;
        const g = P.el('g', {}, root);
        g.dataset.tip = `pair (${p.a}, ${p.b}) = "${la}" + "${lb}" → "${la + lb}" occurs ${p.count}×`;
        P.text(`(${p.a}, ${p.b})`, -6.4, y, 19, col, SP.MONO, 'start', g);
        P.text(`"${la}"+"${lb}"`, -3.55, y, 18, C.W, SP.MONO, 'start', g);
        SP.rect(P, -1.1, y + 0.16, Math.max(bw, 0.08), 0.32, {rx: 0.04, fill: col, opacity: win ? 0.92 : 0.65}, g);
        P.text(`${p.count}×${win ? '  ← max(stats)' : ''}`, -0.9 + bw, y, 19, win ? C.Y : C.M, SP.MONO, 'start', g);
      });
      if (!top || top.count < 2) {
        P.text('No pair occurs ≥ 2 times — compression saturated.', 0, -2.9, 22, C.O, SP.SERIF, 'middle', root);
      }
    }

    function drawMergeLoop(st, ease) {
      const ratio = (st.raw.length / Math.max(st.ids.length, 1)).toFixed(2);
      head.textContent = `merges = ${st.history.length}  |  vocab = ${256 + st.history.length}  |  ratio = ${ratio}×`;
      sub.textContent = `${st.raw.length}B → ${st.ids.length} tok`;

      const shown = st.ids.slice(0, 24);
      const perRow = 12;
      const tw = 0.72;
      const x0 = -6.45;
      const lastNew = st.history.length ? st.history[st.history.length - 1].idx : -1;

      shown.forEach((id, i) => {
        const row = Math.floor(i / perRow), colIdx = i % perRow;
        const cx = x0 + (colIdx + 0.5) * tw;
        const cy = 2.05 - row * 0.98;
        const isLatest = id === lastNew;
        const isMerged = id >= 256;
        const col = isLatest ? C.Y : isMerged ? C.T : C.B;
        const g = P.el('g', {opacity: ease, style: 'cursor:pointer'}, root);
        g.dataset.tip = `token ${id} = "${byteLabel(st.vocab[id])}" (${st.vocab[id].length} bytes)` + (st.parents[id] ? ` ← merged from (${st.parents[id][0]}, ${st.parents[id][1]})` : ' (raw byte)');
        g.addEventListener('click', () => { selectedTok = id; beat = 4; P.press(4); render(true); });
        SP.rect(P, cx - 0.33, cy + 0.34, 0.66, 0.68, {
          rx: 0.06, fill: isLatest ? '#262407' : isMerged ? '#0b2220' : '#0d131b',
          stroke: col, 'stroke-width': isLatest ? 0.035 : 0.022,
        }, g);
        P.text(byteLabel(st.vocab[id]).slice(0, 4), cx, cy + 0.11, 16, C.W, SP.MONO, 'middle', g);
        P.text(String(id), cx, cy - 0.16, 13, col, SP.MONO, 'middle', g);
      });

      // Compression meter
      const barW = 8.0;
      const frac = st.ids.length / Math.max(st.raw.length, 1);
      P.text('Sequence length compression:', -6.45, -0.35, 20, C.M, SP.SERIF, 'start', root);
      SP.rect(P, -6.45, -0.68, barW, 0.34, {rx: 0.05, fill: '#171b22', stroke: C.K, 'stroke-width': 0.02}, root);
      SP.rect(P, -6.45, -0.68, barW * frac, 0.34, {rx: 0.05, fill: C.T}, root);
      P.text(`${st.ids.length} / ${st.raw.length} (${ratio}×)`, -6.45 + barW + 0.25, -0.85, 19, C.T, SP.MONO, 'start', root);

      // Right-side / bottom merge table
      P.text('Learned merge rules (click + Merge):', -6.45, -1.48, 20, C.M, SP.SERIF, 'start', root);
      const recent = st.history.slice(-6);
      if (!recent.length) {
        P.text('No merges yet — press "+ Merge" below to mint token 256.', -6.45, -2.15, 21, C.Y, SP.SERIF, 'start', root);
      } else {
        recent.forEach((h, i) => {
          const r = i % 3, c = Math.floor(i / 3);
          const mx = -6.45 + c * 6.7;
          const my = -2.05 - r * 0.56;
          const isLast = h.idx === lastNew;
          const g = P.el('g', {style: 'cursor:pointer'}, root);
          g.dataset.tip = `Click to inspect merge tree for token ${h.idx} ("${h.label}")`;
          g.addEventListener('click', () => { selectedTok = h.idx; beat = 4; P.press(4); render(true); });
          P.text(`${h.idx}`, mx, my, 19, isLast ? C.Y : C.T, SP.MONO, 'start', g);
          P.text(`← (${h.a}, ${h.b})  "${h.label}"  (${h.count}×)`, mx + 0.72, my, 18, isLast ? C.W : C.M, SP.MONO, 'start', g);
        });
      }
    }

    function drawTree(st, ease) {
      if (mergeCount === 0) { mergeCount = 4; st = computeState(); }
      const target = (selectedTok != null && st.vocab[selectedTok])
        ? selectedTok
        : (st.history.length ? st.history[st.history.length - 1].idx : st.ids[0]);
      selectedTok = target;
      const bytes = st.vocab[target] || [];
      head.textContent = `vocab[${target}] = b"${byteLabel(bytes)}"  (${bytes.length}B)`;
      sub.textContent = 'binary merge tree';

      function nodeDepth(id, d) {
        if (!st.parents[id] || d >= 4) return d;
        return Math.max(nodeDepth(st.parents[id][0], d + 1), nodeDepth(st.parents[id][1], d + 1));
      }
      const maxD = Math.max(1, nodeDepth(target, 0));

      function plot(id, xMin, xMax, depth) {
        const cx = (xMin + xMax) / 2;
        const cy = 2.25 - depth * (4.3 / maxD);
        const kids = st.parents[id];
        if (kids && depth < 4) {
          const mid = (xMin + xMax) / 2;
          const lcx = (xMin + mid) / 2, rcx = (mid + xMax) / 2;
          const ncy = 2.25 - (depth + 1) * (4.3 / maxD);
          P.el('line', {x1: cx, y1: -(cy - 0.34), x2: lcx, y2: -(ncy + 0.34), stroke: C.T, 'stroke-width': 0.026, opacity: 0.8 * ease}, root);
          P.el('line', {x1: cx, y1: -(cy - 0.34), x2: rcx, y2: -(ncy + 0.34), stroke: C.T, 'stroke-width': 0.026, opacity: 0.8 * ease}, root);
          plot(kids[0], xMin, mid, depth + 1);
          plot(kids[1], mid, xMax, depth + 1);
        }
        const isLeaf = !kids;
        const col = id === target ? C.Y : isLeaf ? C.B : C.T;
        const w = Math.min(1.85, Math.max(0.85, (xMax - xMin) * 0.78));
        const g = P.el('g', {opacity: ease}, root);
        g.dataset.tip = `token ${id} = "${byteLabel(st.vocab[id])}"  bytes=[${st.vocab[id].join(', ')}]`;
        SP.rect(P, cx - w / 2, cy + 0.34, w, 0.68, {rx: 0.08, fill: '#0d141c', stroke: col, 'stroke-width': 0.03}, g);
        P.text(`"${byteLabel(st.vocab[id])}"`, cx, cy + 0.11, 18, C.W, SP.MONO, 'middle', g);
        P.text(isLeaf ? `byte ${id}` : `id ${id}`, cx, cy - 0.16, 15, col, SP.MONO, 'middle', g);
      }
      plot(target, -6.2, 6.2, 0);
      P.text('decode(ids) joins vocab[idx] leaf bytes and calls .decode("utf-8", errors="replace").', 0, -3.42, 20, C.D, SP.SERIF, 'middle', root);
    }

    function render(animate) {
      const st = computeState();
      const stageNames = ['', 'UTF-8 bytes', 'get_stats', 'merge → 256+', 'vocab decode'];
      const stripEl = strip.el;
      if (stripEl) {
        [...stripEl.querySelectorAll('span:not(.ar):not(.note)')].forEach(sp => {
          const on = sp.textContent === stageNames[beat];
          sp.className = on ? 'now' : '';
          sp.style.background = on ? C.B : '';
          sp.style.color = on ? '#000' : C.M;
        });
      }
      const paint = t => {
        const ease = SP.smooth(t);
        clearRoot();
        if (beat === 1) drawUtf8(st, ease);
        else if (beat === 2) drawStats(st, ease);
        else if (beat === 3) drawMergeLoop(st, ease);
        else drawTree(st, ease);
      };
      if (animate) P.tween(320, paint);
      else paint(1);
    }

    // Extra interactive controls in P.bar
    const addBtn = (label, fn) => {
      const b = el('button', null, label);
      b.type = 'button';
      b.addEventListener('click', fn);
      P.bar.appendChild(b);
      return b;
    };
    addBtn('+ Merge', () => {
      mergeCount = Math.min(mergeCount + 1, 12);
      selectedTok = null;
      if (beat === 1) { beat = 3; P.press(3); }
      render(true);
    });
    addBtn('− Undo', () => {
      mergeCount = Math.max(0, mergeCount - 1);
      selectedTok = null;
      render(false);
    });
    addBtn('Reset', () => {
      mergeCount = 0;
      selectedTok = null;
      render(false);
    });
    const presetBtn = addBtn('Text: ' + PRESETS[0].name, () => {
      presetIdx = (presetIdx + 1) % PRESETS.length;
      mergeCount = beat === 4 ? 4 : 0;
      selectedTok = null;
      presetBtn.textContent = 'Text: ' + PRESETS[presetIdx].name;
      render(true);
    });

    P.svg.addEventListener('pointermove', e => {
      const h = e.target.closest && e.target.closest('[data-tip]');
      if (h) P.say('<em>' + esc(h.dataset.tip) + '</em>');
    });

    P.press(1);
    render(false);
    return P.box;
  };

  // ---------- LIVE['v8_regex']: Interactive GPT-2 vs GPT-4 Pre-Tokenization Chunker ----------
  LIVE['v8_regex'] = () => {
    const SAMPLES = [
      {name: 'Contractions + Spaces', text: "Hello'VE world12345   how's spacing?!?"},
      {name: 'Python Indentation', text: "def add(x=1024):\n    return x + 42"},
      {name: 'Punctuation Walls', text: "dog. dog! dog? DON'T split 2026!"},
    ];
    const GPT2_RE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
    const GPT4_RE = /'(?:[sSdDmMtT]|[lL]{2}|[vV][eE]|[rR][eE])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+/gu;

    function chunkCategory(s) {
      if (/^'/.test(s)) return {cat: 'contraction', col: C.Y};
      if (/\p{N}/u.test(s) && !/\p{L}/u.test(s)) return {cat: 'digits', col: C.O};
      if (/\p{L}/u.test(s)) return {cat: 'letters', col: C.B};
      if (/^\s+$/.test(s)) return {cat: 'whitespace', col: C.P};
      return {cat: 'punct', col: C.R};
    }

    let sampleIdx = 0;
    let beat = 3; // default to GPT-4 upgrade comparison

    const P = stepPanel(
      ['No regex (raw)', 'GPT-2 regex', 'GPT-4 cl100k_base'],
      'Switch modes or text samples. Hover any chunk pill to inspect category & byte length.',
      k => { beat = k; render(true); }
    );
    const strip = SP.strip(P, [
      ['raw text', 'data'],
      ['regex pre-split', 'recipe'],
      ['chunk walls', 'learned'],
      ['independent BPE', 'target'],
    ], 'regex pre-split');
    strip.note('GPT-2 vs GPT-4 chunker');

    const root = P.group();
    const head = P.text('', -6.7, 3.45, 28, C.W, SP.MONO, 'start');
    const sub = P.text('', 6.7, 3.45, 21, C.D, SP.MONO, 'end');

    function render(animate) {
      const txt = SAMPLES[sampleIdx].text;
      const chunks = beat === 1 ? [txt] : (txt.match(beat === 2 ? GPT2_RE : GPT4_RE) || []);

      const paint = t => {
        const ease = SP.smooth(t);
        while (root.firstChild) root.removeChild(root.firstChild);
        head.textContent = beat === 1
          ? 'No regex pre-split  (BPE crosses every boundary)'
          : beat === 2
            ? 'GPT-2 pattern  (case-sensitive, unbounded \\p{N}+)'
            : 'GPT-4 cl100k_base  ((?i:...), \\p{N}{1,3}, smart spaces)';
        sub.textContent = `${chunks.length} chunk${chunks.length === 1 ? '' : 's'}`;

        // Raw input strip at top
        P.text('Input: ' + txt.replace(/\n/g, '↵'), -6.65, 2.58, 21, C.M, SP.MONO, 'start', root);

        // Flow-wrap chunks into rows
        let curX = -6.65, curY = 1.48;
        const maxRight = 6.65;
        chunks.forEach((ck, i) => {
          const vis = ck.replace(/\n/g, '↵').replace(/ /g, '␣');
          const {cat, col} = beat === 1 ? {cat: 'unsplit stream', col: C.R} : chunkCategory(ck);
          const w = Math.max(0.68, Math.min(12.8, vis.length * 0.21 + 0.42));
          if (curX + w > maxRight && curX > -6.6) {
            curX = -6.65;
            curY -= 1.05;
          }
          const g = P.el('g', {opacity: ease}, root);
          g.dataset.tip = `chunk[${i}] = "${vis}"  |  category: ${cat}  |  ${utf8Bytes(ck).length} UTF-8 bytes`;
          SP.rect(P, curX, curY + 0.36, w, 0.72, {
            rx: 0.08, fill: '#0e141c', stroke: col, 'stroke-width': 0.028,
          }, g);
          P.text(vis.length > 52 ? vis.slice(0, 51) + '…' : vis, curX + w / 2, curY + 0.07, 19, C.W, SP.MONO, 'middle', g);
          P.text(cat, curX + w / 2, curY - 0.2, 13, col, SP.MONO, 'middle', g);
          // Boundary wall between chunks
          if (beat > 1 && i + 1 < chunks.length && curX + w + 0.16 <= maxRight) {
            P.el('line', {
              x1: curX + w + 0.08, y1: -(curY + 0.4),
              x2: curX + w + 0.08, y2: -(curY - 0.4),
              stroke: C.D, 'stroke-width': 0.02, 'stroke-dasharray': '0.07 0.06', opacity: 0.65,
            }, root);
          }
          curX += w + 0.18;
        });

        // Key diagnostic callout box at bottom
        const noteY = -2.35;
        const notes = {
          1: [C.R, 'Without regex walls, BPE merges letters + punctuation ("dog.", "dog!", "dog?") into duplicate vocab slots.'],
          2: [C.O, "GPT-2 misses uppercase 'VE, keeps 12345 as one token, and merges spaces differently from Python indent runs."],
          3: [C.T, "GPT-4 fixes all 4: (?i:...) catches 'VE, \\p{N}{1,3} splits 123|45, and whitespace stays clean for code."],
        };
        const [nc, nt] = notes[beat];
        SP.rect(P, -6.65, noteY + 0.45, 13.3, 0.9, {rx: 0.08, fill: '#0d1218', stroke: nc, 'stroke-width': 0.026}, root);
        P.text(nt, 0, noteY, 20, C.W, SP.SERIF, 'middle', root);

        // Category legend
        const cats = [[C.B, 'letters'], [C.Y, 'contractions'], [C.O, 'digits (1–3)'], [C.R, 'punct'], [C.P, 'whitespace']];
        cats.forEach(([col, lbl], i) => {
          const lx = -6.1 + i * 2.65;
          SP.rect(P, lx, -3.35, 0.2, 0.2, {rx: 0.03, fill: col}, root);
          P.text(lbl, lx + 0.3, -3.45, 17, C.M, SP.MONO, 'start', root);
        });
      };
      if (animate) P.tween(260, paint);
      else paint(1);
    }

    const sBtn = el('button', null, 'Sample: ' + SAMPLES[0].name);
    sBtn.type = 'button';
    sBtn.addEventListener('click', () => {
      sampleIdx = (sampleIdx + 1) % SAMPLES.length;
      sBtn.textContent = 'Sample: ' + SAMPLES[sampleIdx].name;
      render(true);
    });
    P.bar.appendChild(sBtn);

    P.svg.addEventListener('pointermove', e => {
      const h = e.target.closest && e.target.closest('[data-tip]');
      if (h) P.say('<em>' + esc(h.dataset.tip) + '</em>');
    });

    P.press(3);
    render(false);
    return P.box;
  };
})();
