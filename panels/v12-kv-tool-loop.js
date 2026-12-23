// ---------- Lesson 10 (Part E) interactive SVG lab: RowState Tool Loop, KVCache Prefill-Clone & Roofline MBU ----------
(() => {
  const C = {
    B: '#58C4DD', T: '#5CD0B3', G: '#83C167', Y: '#FFFF00',
    O: '#F0AC5F', R: '#FC6255', P: '#9A72AC',
    W: '#F0F0F0', M: '#BBBBBB', D: '#888888', K: '#2A303A',
  };
  const safeW = v => Math.max(0, Number.isFinite(v) ? v : 0);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  // Step-by-step Engine.generate / RowState trace (nanochat/engine.py:L160-L275)
  const TRACE = [
    {tok: 'What', src: 'prompt', mask: 0, py: false, q: [], note: 'Prefilled prompt token (B=1)'},
    {tok: '12*14+7?', src: 'prompt', mask: 0, py: false, q: [], note: 'Prefilled prompt end + <|assistant_start|>'},
    {tok: 'Let', src: 'sample', mask: 1, py: false, q: [], note: 'Sampled by model (token_mask = 1)'},
    {tok: '<|python_start|>', src: 'sample', mask: 1, py: true, q: [], note: 'Enters python block: in_python_block = True'},
    {tok: '12*14+7', src: 'sample', mask: 1, py: true, q: [], note: 'Buffered into state.python_expr_tokens'},
    {tok: '<|python_end|>', src: 'sample', mask: 1, py: false, q: ['<|output_start|>', '175', '<|output_end|>'], note: 'use_calculator("12*14+7") → 175! Pushed to forced_tokens'},
    {tok: '<|output_start|>', src: 'forced', mask: 0, py: false, q: ['175', '<|output_end|>'], note: 'Popped from forced_tokens (token_mask = 0!)'},
    {tok: '175', src: 'forced', mask: 0, py: false, q: ['<|output_end|>'], note: 'Calculator output injected — NO RL gradient!'},
    {tok: '<|output_end|>', src: 'forced', mask: 0, py: false, q: [], note: 'forced_tokens deque now empty → resume sampling'},
    {tok: 'is', src: 'sample', mask: 1, py: false, q: [], note: 'Model reads 175 from KV cache & continues'},
    {tok: '175.', src: 'sample', mask: 1, py: false, q: [], note: 'Sampled final answer token (token_mask = 1)'},
    {tok: '<|assistant_end|>', src: 'sample', mask: 1, py: false, q: [], note: 'completed = True → stops row!'},
  ];

  // NanoChat d24 constants for Roofline calculation (nanochat/gpt.py:L351-L388)
  const WEIGHT_PARAMS = 860e6;   // ~d24 total params
  const BYTES_BF16 = 2;
  const N_LAYER = 24, N_KV_HEAD = 12, HEAD_DIM = 128;
  const KV_BYTES_PER_TOK = N_LAYER * 2 * N_KV_HEAD * HEAD_DIM * BYTES_BF16; // 147,456 B/tok
  const H100_TFLOPS = 989;       // BF16 Tensor Core peak TFLOPs/s
  const H100_BW_TB = 3.35;       // HBM3 bandwidth TB/s
  const RIDGE_PT = (H100_TFLOPS * 1e12) / (H100_BW_TB * 1e12); // ~295.2 FLOPs/byte

  LIVE['v12_kv_tool_loop'] = () => {
    let beat = 1;
    let traceIdx = 5;    // default: right when use_calculator fires!
    let blockBad = false;
    let numSamples = 4;  // 1, 2, 4, 8
    let batchB = 1;      // 1..64
    let ctxLen = 2048;   // 512 or 2048

    const P = stepPanel(
      ['RowState Tool Loop', 'KVCache Prefill→Clone', 'Prefill vs Decode MBU'],
      'Step through Engine.generate, clone the KV cache to parallel samples, or sweep decode batch size.',
      k => { beat = k; render(true); }
    );
    const strip = SP.strip(P, [
      ['KVCache B=1', 'data'],
      ['prefill() clone', 'recipe'],
      ['RowState deque', 'learned'],
      ['MBU roofline', 'target'],
    ], 'RowState deque');
    strip.note('engine.py + execution.py + infer_bench.py');

    const root = P.group();
    const head = P.text('', -6.7, 3.45, 26, C.W, SP.MONO, 'start');
    const sub = P.text('', 6.7, 3.45, 19, C.D, SP.MONO, 'end');

    function drawToolLoop(ease) {
      const idx = clamp(traceIdx, 0, TRACE.length - 1);
      const cur = TRACE[idx];
      head.textContent = `Engine.generate()  step ${idx + 1}/${TRACE.length}:  "${cur.tok}"`;
      sub.textContent = cur.src === 'forced' ? 'FORCED (mask=0)' : cur.src === 'sample' ? 'SAMPLED (mask=1)' : 'PREFILL (mask=0)';
      sub.setAttribute('fill', cur.src === 'forced' ? C.O : cur.src === 'sample' ? C.G : C.B);

      // Token stream tape up to idx
      P.text('Streamed token sequence:', -6.55, 2.55, 14, C.M, SP.MONO, 'start', root);
      for (let i = 0; i < TRACE.length; i++) {
        const it = TRACE[i];
        const col = i % 6, row = Math.floor(i / 6);
        const x = -6.55 + col * 2.20, y = 2.02 - row * 0.78;
        const done = i <= idx;
        const active = i === idx;
        const stCol = it.src === 'forced' ? C.O : it.src === 'sample' ? C.G : C.B;
        const g = P.el('g', {opacity: done ? ease : 0.28}, root);
        g.dataset.tip = `[step ${i + 1}] "${it.tok}" (${it.src}, mask=${it.mask}) | ${it.note}`;
        SP.rect(P, x, y + 0.26, 2.08, 0.62, {
          rx: 0.06,
          fill: active ? '#1a2430' : (it.src === 'forced' ? '#261a0b' : it.src === 'sample' ? '#0d2217' : '#0b1924'),
          stroke: active ? C.Y : stCol,
          'stroke-width': active ? 0.042 : 0.02,
        }, g);
        P.text(it.tok, x + 1.04, y + 0.02, it.tok.length > 14 ? 9.5 : it.tok.length > 10 ? 11 : 12.5, C.W, SP.MONO, 'middle', g);
        P.text(`m=${it.mask}`, x + 1.04, y - 0.20, 10, stCol, SP.MONO, 'middle', g);
      }

      // RowState inspector boxes
      SP.rect(P, -6.55, 0.35, 6.2, 2.55, {rx: 0.09, fill: '#090f16', stroke: C.T, 'stroke-width': 0.025}, root);
      P.text('RowState Fields', -6.22, -0.05, 17, C.T, SP.SERIF, 'start', root);
      P.text(`in_python_block = ${cur.py}`, -6.22, -0.58, 14, cur.py ? C.Y : C.M, SP.MONO, 'start', root);
      P.text(`forced_tokens   = [${cur.q.join(', ')}]`, -6.22, -1.08, 12.5, cur.q.length ? C.O : C.D, SP.MONO, 'start', root);
      P.text(`token_mask      = ${cur.mask}  (${cur.mask === 1 ? 'policy grad ON' : 'excluded!'})`, -6.22, -1.58, 13.5, cur.mask === 1 ? C.G : C.R, SP.MONO, 'start', root);

      // Right box: use_calculator sandbox guard
      SP.rect(P, 0.25, 0.35, 6.3, 2.55, {rx: 0.09, fill: blockBad ? '#261013' : '#0b1411', stroke: blockBad ? C.R : C.G, 'stroke-width': 0.025}, root);
      P.text('use_calculator() Guard', 0.58, -0.05, 17, blockBad ? C.R : C.G, SP.SERIF, 'start', root);
      if (blockBad) {
        P.text('Input: "__import__(\'os\')" or "9**9**9"', 0.58, -0.58, 13, C.R, SP.MONO, 'start', root);
        P.text('→ BLOCKED! (bans **, __, import, eval, open)', 0.58, -1.08, 12.5, C.W, SP.MONO, 'start', root);
        P.text('Returns None (no forced tokens injected)', 0.58, -1.58, 13, C.O, SP.MONO, 'start', root);
      } else {
        P.text('Input: "12*14+7"  (allow: 0-9*+-/.())', 0.58, -0.58, 13, C.G, SP.MONO, 'start', root);
        P.text('→ eval(..., {"__builtins__": {}}, {}) + 3s SIGALRM', 0.58, -1.08, 12, C.W, SP.MONO, 'start', root);
        P.text('Result: 175  (or safe .count() string op)', 0.58, -1.58, 13, C.T, SP.MONO, 'start', root);
      }

      P.text(cur.note, 0, -3.28, 16, C.Y, SP.SERIF, 'middle', root);
    }

    function drawKVCache(ease) {
      const promptTok = 16;
      const genTok = 10;
      const totalKVMB = (numSamples * (promptTok + genTok) * KV_BYTES_PER_TOK) / (1024 * 1024);

      head.textContent = `KVCache Prefill (B=1) → Clone to ${numSamples} Parallel Lanes`;
      sub.textContent = `kv_bytes/tok = ${(KV_BYTES_PER_TOK / 1024).toFixed(0)} KB · total=${totalKVMB.toFixed(1)} MB`;
      sub.setAttribute('fill', C.B);

      // Left: batch=1 prompt prefill block
      SP.rect(P, -6.55, 2.35, 3.1, 1.35, {rx: 0.08, fill: '#0b1924', stroke: C.B, 'stroke-width': 0.03}, root);
      P.text('Prefill (B=1)', -5.0, 1.98, 17, C.B, SP.SERIF, 'middle', root);
      P.text(`${promptTok} prompt toks`, -5.0, 1.56, 13, C.W, SP.MONO, 'middle', root);
      P.text('prev_embedding', -5.0, 1.24, 11.5, C.P, SP.MONO, 'middle', root);

      // Arrow to cloned decode lanes
      P.el('line', {x1: -3.35, y1: -1.68, x2: -2.2, y2: -1.68, stroke: C.Y, 'stroke-width': 0.038}, root);
      P.text('clone', -2.78, 1.94, 12.5, C.Y, SP.MONO, 'middle', root);

      // Parallel lanes (numSamples)
      const laneH = Math.min(0.56, 4.2 / Math.max(1, numSamples) - 0.10);
      const stepY = laneH + 0.12;
      const topY = 2.45;
      for (let s = 0; s < numSamples; s++) {
        const y = topY - s * stepY;
        const g = P.el('g', {}, root);
        g.dataset.tip = `Sample lane ${s}: shares prefilled K/V (${promptTok} tok), appends ${genTok} independent decoded tokens`;
        P.text(`s${s}`, -2.0, y - laneH / 2, 13, C.M, SP.MONO, 'end', g);
        // Shared prompt prefix (copied once)
        SP.rect(P, -1.8, y, safeW(3.9 * ease), laneH, {rx: 0.05, fill: '#0d2230', stroke: C.B, 'stroke-width': 0.02}, g);
        // Independent decode tokens
        const genW = safeW(3.6 * ease * (0.65 + 0.35 * ((s % 3) / 2)));
        SP.rect(P, 2.2, y, genW, laneH, {rx: 0.05, fill: '#0f261b', stroke: C.G, 'stroke-width': 0.02}, g);
        if (laneH >= 0.34) {
          P.text('shared K/V prefix', 0.15, y - laneH / 2, 11.5, C.B, SP.MONO, 'middle', g);
          P.text('decode', 2.2 + genW / 2, y - laneH / 2, 11, C.G, SP.MONO, 'middle', g);
        }
      }

      // Tensor shape badge
      SP.rect(P, -6.55, -1.95, 13.1, 0.85, {rx: 0.08, fill: '#0a1017', stroke: C.K, 'stroke-width': 0.022}, root);
      P.text(`Shape: (n_layers=${N_LAYER}, B=${numSamples}, T, n_kv_head=${N_KV_HEAD}, head_dim=${HEAD_DIM})  ·  cache_seqlens int32`, 0, -2.375, 14, C.T, SP.MONO, 'middle', root);

      P.text('Prefill runs prompt ONCE at B=1; kv_cache_decode.prefill() clones K/V + Smear prev_embedding to all samples.', 0, -3.35, 15.5, C.M, SP.SERIF, 'middle', root);
    }

    function drawRoofline(ease) {
      // Compute d24 decode arithmetic intensity at batchB, ctxLen
      const decodeFlops = 2 * WEIGHT_PARAMS + N_LAYER * 4 * (N_KV_HEAD * HEAD_DIM) * ctxLen; // per seq
      const totalFlops = batchB * decodeFlops;
      const weightBytes = WEIGHT_PARAMS * BYTES_BF16; // read once per batch!
      const kvReadBytes = batchB * ctxLen * KV_BYTES_PER_TOK;
      const totalBytes = weightBytes + kvReadBytes;
      const arithInt = totalFlops / Math.max(1, totalBytes); // FLOPs/byte
      const memBound = arithInt < RIDGE_PT;
      const estTflops = memBound ? arithInt * H100_BW_TB : H100_TFLOPS;

      // Prefill arithmetic intensity (prompt len = ctxLen, big matmul)
      const prefillAI = (2 * ctxLen) / 2; // rough compute-bound regime > 500
      const prefillClamped = Math.min(2000, prefillAI);

      head.textContent = `H100 Roofline:  batch B = ${batchB},  ctx = ${ctxLen}  →  ${arithInt.toFixed(1)} FLOPs/byte`;
      sub.textContent = memBound ? 'DECODE: MEMORY-BOUND' : 'DECODE: COMPUTE-BOUND';
      sub.setAttribute('fill', memBound ? C.R : C.G);

      // Log-x (AI: 1..2000), Log-y (TFLOPs/s: 1..1500)
      const x0 = -5.65, x1 = 5.65, y0 = -1.95, y1 = 2.40;
      const sx = ai => x0 + (Math.log10(clamp(ai, 1, 2000)) / Math.log10(2000)) * (x1 - x0);
      const sy = tf => y0 + (Math.log10(clamp(tf, 1, 1500)) / Math.log10(1500)) * (y1 - y0);

      SP.rect(P, x0, y1, x1 - x0, y1 - y0, {rx: 0.08, fill: '#080c12', stroke: C.K, 'stroke-width': 0.022}, root);

      // Roofline curve: diagonal slope (3.35 TB/s) -> ridge (295) -> flat (989 TFLOPs/s)
      const roofPts = [
        `${sx(1).toFixed(3)},${(-sy(H100_BW_TB)).toFixed(3)}`,
        `${sx(RIDGE_PT).toFixed(3)},${(-sy(H100_TFLOPS)).toFixed(3)}`,
        `${sx(2000).toFixed(3)},${(-sy(H100_TFLOPS)).toFixed(3)}`,
      ];
      P.el('polyline', {points: roofPts.join(' '), fill: 'none', stroke: C.B, 'stroke-width': 0.048}, root);

      // Ridge point vertical dashed line
      P.el('line', {x1: sx(RIDGE_PT), y1: -y0, x2: sx(RIDGE_PT), y2: -sy(H100_TFLOPS), stroke: C.Y, 'stroke-width': 0.02, 'stroke-dasharray': '0.09 0.07'}, root);
      P.text(`ridge ≈ ${RIDGE_PT.toFixed(0)} F/B`, sx(RIDGE_PT) + 0.12, y0 + 0.30, 12.5, C.Y, SP.MONO, 'start', root);

      // Decode operating dot
      const dx = sx(arithInt), dy = sy(SP.mix(1, estTflops, ease));
      const gD = P.el('g', {}, root);
      gD.dataset.tip = `Decode (B=${batchB}, ctx=${ctxLen}): AI=${arithInt.toFixed(1)} F/B · weights=${(weightBytes / 1e9).toFixed(2)} GB · KV=${(kvReadBytes / 1e9).toFixed(2)} GB`;
      P.el('circle', {cx: dx, cy: -dy, r: 0.15, fill: memBound ? C.R : C.G, stroke: '#000', 'stroke-width': 0.028}, gD);
      P.text(`Decode (B=${batchB})`, dx, dy + 0.34, 13, memBound ? C.R : C.G, SP.MONO, arithInt > 400 ? 'end' : 'middle', gD);

      // Prefill operating dot
      const px = sx(prefillClamped), py = sy(H100_TFLOPS);
      const gP = P.el('g', {}, root);
      gP.dataset.tip = 'Prefill (prompt matmul): deeply compute-bound on H100 Tensor Cores';
      P.el('circle', {cx: px, cy: -py, r: 0.13, fill: C.T, stroke: '#000', 'stroke-width': 0.025}, gP);
      P.text('Prefill', px - 0.18, py - 0.32, 13, C.T, SP.MONO, 'end', gP);

      // Axis labels
      [1, 10, 100, 1000].forEach(t => P.text(`${t}`, sx(t), y0 - 0.28, 12.5, C.M, SP.MONO, 'middle', root));
      P.text('Arithmetic Intensity (FLOPs / byte, log scale)', 0, y0 - 0.65, 14.5, C.M, SP.SERIF, 'middle', root);
      [10, 100, 1000].forEach(t => P.text(`${t}`, x0 - 0.16, sy(t), 12.5, C.M, SP.MONO, 'end', root));

      const foot = memBound
        ? `At B=${batchB}, H100 reads ${(totalBytes / 1e9).toFixed(2)} GB per token (${(weightBytes / 1e9).toFixed(2)} GB weights + ${(kvReadBytes / 1e9).toFixed(2)} GB KV) — MBU is the bottleneck!`
        : 'High batch size amortizes weight reads across requests, crossing the H100 ridge into compute-bound regime!';
      P.text(foot, 0, -3.35, 15, C.M, SP.SERIF, 'middle', root);
    }

    function render(animate) {
      const paint = t => {
        const ease = SP.smooth(t);
        while (root.firstChild) root.removeChild(root.firstChild);
        if (beat === 1) drawToolLoop(ease);
        else if (beat === 2) drawKVCache(ease);
        else drawRoofline(ease);
      };
      if (animate) P.tween(240, paint);
      else paint(1);
    }

    const nextBtn = el('button', null, 'Next Step');
    nextBtn.type = 'button';
    nextBtn.addEventListener('click', () => {
      traceIdx = (traceIdx + 1) % TRACE.length;
      stSlider.value = String(traceIdx);
      stWrap.firstChild.textContent = 'Step: ' + (traceIdx + 1) + ' ';
      beat = 1; P.press(1);
      render(true);
    });

    const stWrap = el('label', null, 'Step: ' + (traceIdx + 1) + ' ');
    stWrap.style.cssText = 'display:inline-flex;align-items:center;gap:4px;font:12px Menlo,monospace;color:#bbb;';
    const stSlider = el('input');
    stSlider.type = 'range'; stSlider.min = '0'; stSlider.max = String(TRACE.length - 1); stSlider.step = '1'; stSlider.value = String(traceIdx);
    stSlider.style.width = '72px';
    stSlider.addEventListener('input', () => {
      traceIdx = clamp(parseInt(stSlider.value, 10) || 0, 0, TRACE.length - 1);
      stWrap.firstChild.textContent = 'Step: ' + (traceIdx + 1) + ' ';
      beat = 1; P.press(1);
      render(false);
    });
    stWrap.appendChild(stSlider);

    const gBtn = el('button', null, 'Guard: Safe');
    gBtn.type = 'button';
    gBtn.addEventListener('click', () => {
      blockBad = !blockBad;
      gBtn.textContent = blockBad ? 'Guard: Blocked!' : 'Guard: Safe';
      beat = 1; P.press(1);
      render(true);
    });

    const sOpts = [1, 2, 4, 8];
    let sIdx = 2;
    const sBtn = el('button', null, 'Samples G=4');
    sBtn.type = 'button';
    sBtn.addEventListener('click', () => {
      sIdx = (sIdx + 1) % sOpts.length;
      numSamples = sOpts[sIdx];
      sBtn.textContent = 'Samples G=' + numSamples;
      beat = 2; P.press(2);
      render(true);
    });

    const bWrap = el('label', null, 'B: ' + batchB + ' ');
    bWrap.style.cssText = 'display:inline-flex;align-items:center;gap:4px;font:12px Menlo,monospace;color:#bbb;';
    const bSlider = el('input');
    bSlider.type = 'range'; bSlider.min = '1'; bSlider.max = '64'; bSlider.step = '1'; bSlider.value = String(batchB);
    bSlider.style.width = '72px';
    bSlider.addEventListener('input', () => {
      batchB = clamp(parseInt(bSlider.value, 10) || 1, 1, 64);
      bWrap.firstChild.textContent = 'B: ' + batchB + ' ';
      beat = 3; P.press(3);
      render(false);
    });
    bWrap.appendChild(bSlider);

    P.bar.append(nextBtn, stWrap, gBtn, sBtn, bWrap);
    P.svg.addEventListener('pointermove', e => {
      const h = e.target.closest && e.target.closest('[data-tip]');
      if (h) P.say('<em>' + esc(h.dataset.tip) + '</em>');
    });

    P.press(1);
    render(false);
    return P.box;
  };
})();
