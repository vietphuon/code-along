// ---------- Lesson 10 (Part B) interactive SVG lab: 9 Special Tokens, SFT Masking, Shift & BOS Best-Fit Packing ----------
(() => {
  const C = {
    B: '#58C4DD', T: '#5CD0B3', G: '#83C167', Y: '#FFFF00',
    O: '#F0AC5F', R: '#FC6255', P: '#9A72AC',
    W: '#F0F0F0', M: '#BBBBBB', D: '#888888', K: '#2A303A',
  };
  const safeW = v => Math.max(0, Number.isFinite(v) ? v : 0);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  // All 9 verified SPECIAL_TOKENS from nanochat/tokenizer.py:L9-L21
  const SPECIAL_LIST = [
    '<|bos|>', '<|user_start|>', '<|user_end|>',
    '<|assistant_start|>', '<|assistant_end|>',
    '<|python_start|>', '<|python_end|>',
    '<|output_start|>', '<|output_end|>',
  ];

  function buildTokens(withTool, withSys) {
    const out = [
      {t: '<|bos|>', m: 0, sp: true, why: 'doc delimiter (mask=0)'},
      {t: '<|user_start|>', m: 0, sp: true, why: 'user turn header (mask=0)'},
    ];
    if (withSys) {
      out.push(
        {t: 'Be', m: 0, why: 'system merged into user[0] + "\\n\\n" (mask=0)'},
        {t: 'concise.', m: 0, why: 'system merged into user[0] (mask=0)'},
      );
    }
    out.push(
      {t: '12/60', m: 0, why: 'user prompt token (mask=0)'},
      {t: 'hrs?', m: 0, why: 'user prompt token (mask=0)'},
      {t: '<|user_end|>', m: 0, sp: true, why: 'user turn end (mask=0)'},
      {t: '<|assistant_start|>', m: 0, sp: true, why: 'prompt boundary (mask=0 as target!)'},
    );
    if (withTool) {
      out.push(
        {t: '<|python_start|>', m: 1, sp: true, why: 'model learns to open tool call (mask=1)'},
        {t: '12/60', m: 1, why: 'model writes calculator expr (mask=1)'},
        {t: '<|python_end|>', m: 1, sp: true, why: 'model learns to close tool call (mask=1)'},
        {t: '<|output_start|>', m: 0, sp: true, why: 'Engine injects output header (mask=0)'},
        {t: '0.2', m: 0, why: 'forced calculator result — NOT sampled (mask=0)'},
        {t: '<|output_end|>', m: 0, sp: true, why: 'Engine injects output end (mask=0)'},
      );
    }
    out.push(
      {t: '0.2', m: 1, why: 'assistant text token (mask=1)'},
      {t: 'hours.', m: 1, why: 'assistant text token (mask=1)'},
      {t: '<|assistant_end|>', m: 1, sp: true, why: 'model learns WHEN TO STOP (mask=1)'},
    );
    return out;
  }

  // Packing demo (capacity = 32 tokens per row, buffer conversations)
  const CONV_LENS = [14, 11, 18, 9, 12, 7, 15, 6];
  const CAP = 32;

  function packRows(mode) {
    // Returns rows: [{segs: [{len, label, col, pad?}], dropped: bool}]
    const palette = [C.B, C.T, C.G, C.O, C.P, C.Y, C.B, C.T];
    const items = CONV_LENS.map((len, i) => ({len, label: `c${i}(${len})`, col: palette[i % palette.length]}));
    if (mode === 'bestfit') {
      const pool = [...items];
      const rows = [];
      while (pool.length > 0 && rows.length < 3) {
        const segs = [];
        let rem = CAP;
        while (rem > 0) {
          let bestIdx = -1, bestLen = -1;
          for (let i = 0; i < pool.length; i++) {
            if (pool[i].len <= rem && pool[i].len > bestLen) { bestLen = pool[i].len; bestIdx = i; }
          }
          if (bestIdx < 0) break;
          segs.push(pool.splice(bestIdx, 1)[0]);
          rem -= bestLen;
        }
        if (rem > 0) segs.push({len: rem, label: `BOS pad(${rem})`, col: C.R, pad: true});
        rows.push({segs, dropped: 0});
      }
      return {rows, droppedTotal: 0, note: 'NanoChat best-fit: every row starts w/ <|bos|>, picks largest fitting conv, pads remainder w/ <|bos|> mask=0 (0 dropped!).'};
    }
    if (mode === 'crop') {
      const rows = [];
      let idx = 0, droppedTotal = 0;
      for (let r = 0; r < 3 && idx < items.length; r++) {
        const segs = [];
        let rem = CAP;
        while (rem > 0 && idx < items.length) {
          const it = items[idx++];
          if (it.len <= rem) { segs.push(it); rem -= it.len; }
          else {
            segs.push({len: rem, label: `${it.label}→cut`, col: C.O});
            droppedTotal += (it.len - rem);
            rem = 0;
          }
        }
        rows.push({segs, dropped: droppedTotal});
      }
      return {rows, droppedTotal, note: `Naive cropping discards ${droppedTotal} tail tokens mid-answer and breaks <|bos|> document starts.`};
    }
    // simple: one conversation per row
    const rows = items.slice(0, 3).map(it => ({
      segs: [it, {len: CAP - it.len, label: `pad(${CAP - it.len})`, col: C.R, pad: true}],
      dropped: 0,
    }));
    return {rows, droppedTotal: 0, note: 'One conv per row wastes ~55% of compute on padding tokens (mask=0).'};
  }

  LIVE['v10_sft_mask'] = () => {
    let beat = 1;
    let withTool = true;
    let withSys = true;
    let shiftIdx = 6; // highlights assistant_start -> first supervised token
    const packModes = ['bestfit', 'crop', 'simple'];
    let packIdx = 0;

    const P = stepPanel(
      ['Special Tokens & Mask', 'Shifted mask[:, 1:]', 'BOS Best-Fit Packing'],
      'Toggle tool call / system surgery, scrub the shift index, or compare packing strategies.',
      k => { beat = k; render(true); }
    );
    const strip = SP.strip(P, [
      ['role surgery', 'data'],
      ['render_conversation', 'recipe'],
      ['mask[:, 1:] shift', 'learned'],
      ['BOS best-fit pack', 'target'],
    ], 'render_conversation');
    strip.note('tokenizer.py + chat_sft.py');

    const root = P.group();
    const head = P.text('', -6.7, 3.45, 26, C.W, SP.MONO, 'start');
    const sub = P.text('', 6.7, 3.45, 19, C.D, SP.MONO, 'end');

    function drawMask(ease) {
      const toks = buildTokens(withTool, withSys);
      const nSup = toks.filter(x => x.m === 1).length;
      head.textContent = `render_conversation(): ${nSup}/${toks.length} tokens supervised (mask=1)`;
      sub.textContent = `tool=${withTool ? 'ON' : 'OFF'} · sys=${withSys ? 'ON' : 'OFF'}`;
      sub.setAttribute('fill', withTool ? C.T : C.O);

      // Top ribbon: All 9 SPECIAL_TOKENS chips
      P.text('9 SPECIAL_TOKENS (appended after vocab_size − 9 BPE merges):', -6.55, 2.72, 14, C.M, SP.MONO, 'start', root);
      SPECIAL_LIST.forEach((sp, i) => {
        const x = -6.55 + (i % 5) * 2.64;
        const y = 2.28 - Math.floor(i / 5) * 0.42;
        SP.rect(P, x, y + 0.16, 2.5, 0.33, {rx: 0.05, fill: '#121822', stroke: C.P, 'stroke-width': 0.018}, root);
        P.text(sp, x + 1.25, y, 12, C.P, SP.MONO, 'middle', root);
      });

      // Main token grid (6 per row)
      P.text('Token stream:  GREEN = supervised (mask=1)   RED = ignored (mask=0)', -6.55, 1.25, 14, C.W, SP.MONO, 'start', root);
      const cols = 6, cw = 2.08, gapX = 0.12, rh = 0.72, gapY = 0.18;
      toks.forEach((tk, i) => {
        const col = i % cols, row = Math.floor(i / cols);
        const x = -6.55 + col * (cw + gapX);
        const y = 0.65 - row * (rh + gapY);
        const colStroke = tk.m === 1 ? C.G : C.R;
        const fill = tk.m === 1 ? '#0c2317' : '#241013';
        const g = P.el('g', {opacity: ease}, root);
        g.dataset.tip = `[${i}] "${tk.t}"  mask=${tk.m}  |  ${tk.why}`;
        SP.rect(P, x, y + 0.34, cw, rh, {rx: 0.07, fill, stroke: colStroke, 'stroke-width': tk.sp ? 0.032 : 0.02}, g);
        P.text(tk.t, x + cw / 2, y + 0.08, tk.t.length > 14 ? 10 : tk.t.length > 10 ? 11.5 : 13.5, C.W, SP.MONO, 'middle', g);
        P.text(`m=${tk.m}`, x + cw / 2, y - 0.19, 11, colStroke, SP.MONO, 'middle', g);
      });

      P.text('Tool outputs (<|output_start|>…<|output_end|>) get mask=0 — only tokens the model samples are supervised!', 0, -3.35, 16, C.M, SP.SERIF, 'middle', root);
    }

    function drawShift(ease) {
      const toks = buildTokens(withTool, withSys);
      const maxT = Math.max(0, toks.length - 2);
      const idx = clamp(shiftIdx, 0, maxT);
      const inp = toks[idx];
      const tgt = toks[idx + 1];

      head.textContent = 'Shifted Alignment: targets = batch[:, 1:],  mask_targets = mask[:, 1:]';
      sub.textContent = `pos t=${idx} → predicts t+1=${idx + 1}`;
      sub.setAttribute('fill', tgt.m === 1 ? C.G : C.R);

      // Show a sliding window of 7 positions around idx
      const winStart = clamp(idx - 2, 0, Math.max(0, toks.length - 8));
      const winEnd = Math.min(toks.length - 1, winStart + 7);
      const nSlots = Math.max(1, winEnd - winStart);
      const sw = 1.72, gx = 0.14;
      const startX = -(nSlots * sw + (nSlots - 1) * gx) / 2;

      P.text('inputs = batch[:, :-1]', -6.45, 1.85, 15, C.B, SP.MONO, 'start', root);
      P.text('targets = batch[:, 1:]', -6.45, 0.05, 15, C.T, SP.MONO, 'start', root);
      P.text('loss active?', -6.45, -1.25, 15, C.Y, SP.MONO, 'start', root);

      for (let j = 0; j < nSlots; j++) {
        const tPos = winStart + j;
        const x = startX + j * (sw + gx);
        const tkIn = toks[tPos];
        const tkTg = toks[tPos + 1];
        const hi = tPos === idx;

        // Input chip
        const gi = P.el('g', {opacity: ease}, root);
        gi.dataset.tip = `inputs[${tPos}] = "${tkIn.t}" (raw mask=${tkIn.m})`;
        SP.rect(P, x, 1.50, sw, 0.78, {rx: 0.06, fill: hi ? '#142636' : '#0b1017', stroke: hi ? C.Y : C.B, 'stroke-width': hi ? 0.04 : 0.02}, gi);
        P.text(tkIn.t, x + sw / 2, 1.18, tkIn.t.length > 11 ? 10.5 : 12.5, C.W, SP.MONO, 'middle', gi);
        P.text(`t=${tPos}`, x + sw / 2, 0.90, 10.5, C.D, SP.MONO, 'middle', gi);

        // Down arrow
        P.el('line', {x1: x + sw / 2, y1: -0.68, x2: x + sw / 2, y2: -0.05, stroke: hi ? C.Y : C.D, 'stroke-width': hi ? 0.036 : 0.018}, root);

        // Target chip (mask from t+1!)
        const gt = P.el('g', {opacity: ease}, root);
        gt.dataset.tip = `targets[${tPos}] = "${tkTg.t}"  mask_targets=${tkTg.m} → ${tkTg.m === 1 ? 'CE loss active' : 'set to ignore_index = −1'}`;
        const tCol = tkTg.m === 1 ? C.G : C.R;
        SP.rect(P, x, -0.05, sw, 0.80, {rx: 0.06, fill: tkTg.m === 1 ? '#0e281d' : '#261013', stroke: hi ? C.Y : tCol, 'stroke-width': hi ? 0.04 : 0.022}, gt);
        P.text(tkTg.m === 1 ? tkTg.t : '−1 (ign)', x + sw / 2, -0.37, tkTg.t.length > 11 && tkTg.m === 1 ? 10.5 : 12.5, tkTg.m === 1 ? C.W : C.R, SP.MONO, 'middle', gt);
        P.text(`m[${tPos + 1}]=${tkTg.m}`, x + sw / 2, -0.66, 10.5, tCol, SP.MONO, 'middle', gt);

        // Bottom badge
        P.text(tkTg.m === 1 ? '∇ > 0' : '∇ = 0', x + sw / 2, -1.25, 13, tCol, SP.MONO, 'middle', root);
      }

      // Summary box for highlighted slot
      SP.rect(P, -5.8, -1.78, 11.6, 0.90, {rx: 0.08, fill: '#0b1118', stroke: tgt.m === 1 ? C.G : C.R, 'stroke-width': 0.025}, root);
      const summary = `At t=${idx}: input "${inp.t}" predicts "${tgt.t}" → mask_targets[${idx}] = mask[${idx + 1}] = ${tgt.m}  (${tgt.m === 1 ? 'GRADIENT FLOWS ✓' : 'IGNORED (−1), ZERO GRAD ✗'})`;
      P.text(summary, 0, -2.23, 14, tgt.m === 1 ? C.G : C.O, SP.MONO, 'middle', root);

      P.text('Notice the +1 shift: <|assistant_start|> is masked as a TARGET, yet it predicts the very first assistant token!', 0, -3.35, 15.5, C.M, SP.SERIF, 'middle', root);
    }

    function drawPacking(ease) {
      const mode = packModes[packIdx];
      const packed = packRows(mode);
      const totalSlots = packed.rows.length * CAP;
      const usedSlots = packed.rows.reduce((acc, r) => acc + r.segs.filter(s => !s.pad).reduce((a, s) => a + s.len, 0), 0);
      const util = totalSlots > 0 ? (100 * usedSlots) / totalSlots : 0;

      head.textContent = `Packing Mode: ${mode.toUpperCase()}  (row_capacity = max_seq_len + 1 = ${CAP})`;
      sub.textContent = `util=${util.toFixed(0)}% · dropped=${packed.droppedTotal} tok`;
      sub.setAttribute('fill', mode === 'bestfit' ? C.G : mode === 'crop' ? C.O : C.R);

      const x0 = -5.75, fullW = 11.5;
      packed.rows.forEach((row, ri) => {
        const y = 1.85 - ri * 1.38;
        P.text(`Row ${ri}`, -6.45, y - 0.12, 15, C.M, SP.MONO, 'start', root);
        let cur = x0;
        row.segs.forEach(sg => {
          const w = safeW((sg.len / CAP) * fullW * ease);
          const g = P.el('g', {}, root);
          g.dataset.tip = `${sg.label} (${sg.len}/${CAP} tokens) · ${sg.pad ? 'mask=0 padding' : 'starts w/ <|bos|>'}`;
          SP.rect(P, cur, y + 0.30, Math.max(0.02, w - 0.04), 0.84, {
            rx: 0.06,
            fill: sg.pad ? '#2a1014' : '#0f1b24',
            stroke: sg.col,
            'stroke-width': 0.025,
            'stroke-dasharray': sg.pad ? '0.09 0.06' : '',
          }, g);
          if (w > 1.05) {
            P.text(sg.label, cur + w / 2 - 0.02, y - 0.12, 13, sg.col, SP.MONO, 'middle', g);
          }
          cur += (sg.len / CAP) * fullW;
        });
      });

      // Buffer pill bar
      P.text(`Buffer conv lengths: [${CONV_LENS.join(', ')}]   (real chat_sft.py uses 100-item buffer)`, 0, -2.15, 14, C.D, SP.MONO, 'middle', root);
      P.text(packed.note, 0, -3.28, 15, mode === 'bestfit' ? C.G : C.O, SP.SERIF, 'middle', root);
    }

    function render(animate) {
      const paint = t => {
        const ease = SP.smooth(t);
        while (root.firstChild) root.removeChild(root.firstChild);
        if (beat === 1) drawMask(ease);
        else if (beat === 2) drawShift(ease);
        else drawPacking(ease);
      };
      if (animate) P.tween(240, paint);
      else paint(1);
    }

    const toolBtn = el('button', null, 'Tool call: ON');
    toolBtn.type = 'button';
    toolBtn.addEventListener('click', () => {
      withTool = !withTool;
      toolBtn.textContent = withTool ? 'Tool call: ON' : 'Tool call: OFF';
      shiftIdx = clamp(shiftIdx, 0, Math.max(0, buildTokens(withTool, withSys).length - 2));
      if (beat === 3) { beat = 1; P.press(1); }
      render(true);
    });

    const sysBtn = el('button', null, 'System msg: ON');
    sysBtn.type = 'button';
    sysBtn.addEventListener('click', () => {
      withSys = !withSys;
      sysBtn.textContent = withSys ? 'System msg: ON' : 'System msg: OFF';
      shiftIdx = clamp(shiftIdx, 0, Math.max(0, buildTokens(withTool, withSys).length - 2));
      if (beat === 3) { beat = 1; P.press(1); }
      render(true);
    });

    const shWrap = el('label', null, 'Shift t: ' + shiftIdx + ' ');
    shWrap.style.cssText = 'display:inline-flex;align-items:center;gap:5px;font:12px Menlo,monospace;color:#bbb;';
    const shSlider = el('input');
    shSlider.type = 'range'; shSlider.min = '0'; shSlider.max = '15'; shSlider.step = '1'; shSlider.value = String(shiftIdx);
    shSlider.style.width = '82px';
    shSlider.addEventListener('input', () => {
      const mx = Math.max(0, buildTokens(withTool, withSys).length - 2);
      shiftIdx = clamp(parseInt(shSlider.value, 10) || 0, 0, mx);
      shWrap.firstChild.textContent = 'Shift t: ' + shiftIdx + ' ';
      beat = 2; P.press(2);
      render(false);
    });
    shWrap.appendChild(shSlider);

    const pkBtn = el('button', null, 'Pack: Best-Fit');
    pkBtn.type = 'button';
    const pkNames = ['Best-Fit', 'Naive Crop', 'Simple Pad'];
    pkBtn.addEventListener('click', () => {
      packIdx = (packIdx + 1) % packModes.length;
      pkBtn.textContent = 'Pack: ' + pkNames[packIdx];
      beat = 3; P.press(3);
      render(true);
    });

    P.bar.append(toolBtn, sysBtn, shWrap, pkBtn);
    P.svg.addEventListener('pointermove', e => {
      const h = e.target.closest && e.target.closest('[data-tip]');
      if (h) P.say('<em>' + esc(h.dataset.tip) + '</em>');
    });

    P.press(1);
    render(false);
    return P.box;
  };
})();
