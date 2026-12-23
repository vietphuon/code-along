// ---------- Video 9 interactive SVG labs: FlashAttention SRAM tiling, Vocab 50257->50304 padding, BF16/TF32 & DDP sync ----------
(() => {
  const C = {
    B: '#58C4DD', T: '#5CD0B3', G: '#83C167', Y: '#FFFF00',
    O: '#F0AC5F', R: '#FC6255', P: '#9A72AC',
    W: '#F0F0F0', M: '#BBBBBB', D: '#888888', K: '#2A303A',
  };

  // ---------- LIVE['v9_flash']: FlashAttention SRAM Tiling vs Standard HBM Attention ----------
  LIVE['v9_flash'] = () => {
    const T_OPTS = [1024, 2048, 4096, 8192];
    let beat = 2;
    let tileJ = 1; // active K/V block tile (0..3) for query row i=2
    let tIdx = 0;

    const P = stepPanel(
      ['Standard O(T²) HBM', 'FlashAttention SRAM tiles', 'HBM traffic scaling'],
      'Click "Next Tile" to step K/V blocks through SRAM, or cycle T to compare HBM bytes.',
      k => { beat = k; render(true); }
    );
    const strip = SP.strip(P, [
      ['Q, K, V (HBM)', 'data'],
      ['SRAM tile Q@Kᵀ', 'recipe'],
      ['online softmax', 'learned'],
      ['O_i → HBM', 'target'],
    ], 'SRAM tile Q@Kᵀ');
    strip.note('F.scaled_dot_product_attention');

    const root = P.group();
    const head = P.text('', -6.7, 3.45, 28, C.W, SP.MONO, 'start');
    const sub = P.text('', 6.7, 3.45, 21, C.D, SP.MONO, 'end');

    function drawStandard(ease) {
      head.textContent = 'Naive: att = softmax(q @ kᵀ / √d) @ v';
      sub.textContent = '4 HBM trips · O(T²) memory';

      // Left box: HBM
      SP.rect(P, -6.5, 2.55, 5.2, 5.3, {rx: 0.12, fill: '#140c0e', stroke: C.R, 'stroke-width': 0.032}, root);
      P.text('GPU HBM (slow, 2–3 TB/s)', -3.9, 2.2, 22, C.R, SP.MONO, 'middle', root);
      const hbmItems = [
        ['Q, K, V', 'O(T·d)', 1.35, C.B],
        ['S = Q @ Kᵀ', 'O(T²)  ← bottleneck!', 0.2, C.R],
        ['P = softmax(S)', 'O(T²)  ← bottleneck!', -0.95, C.R],
        ['Output O', 'O(T·d)', -2.1, C.T],
      ];
      hbmItems.forEach(([lbl, sz, y, col]) => {
        const g = P.el('g', {opacity: ease}, root);
        g.dataset.tip = `HBM tensor ${lbl}: size ${sz}`;
        SP.rect(P, -6.1, y + 0.36, 4.4, 0.72, {rx: 0.07, fill: '#0c1016', stroke: col, 'stroke-width': 0.025}, g);
        P.text(lbl, -5.85, y + 0.09, 19, C.W, SP.MONO, 'start', g);
        P.text(sz, -5.85, y - 0.17, 15, col, SP.MONO, 'start', g);
      });

      // Right box: SRAM / Compute
      SP.rect(P, 1.3, 2.55, 5.2, 5.3, {rx: 0.12, fill: '#0b141a', stroke: C.B, 'stroke-width': 0.032}, root);
      P.text('On-Chip SRAM (~19 TB/s)', 3.9, 2.2, 22, C.B, SP.MONO, 'middle', root);
      const ops = [
        ['1. Matmul Q @ Kᵀ', 1.25],
        ['2. Mask + Softmax', 0.05],
        ['3. Matmul P @ V', -1.15],
      ];
      ops.forEach(([op, y]) => {
        SP.rect(P, 1.7, y + 0.34, 4.4, 0.68, {rx: 0.07, fill: '#101924', stroke: C.K, 'stroke-width': 0.025}, root);
        P.text(op, 3.9, y, 19, C.W, SP.MONO, 'middle', root);
      });

      // Red traffic arrows between HBM and SRAM
      const arrows = [
        [1.35, C.B, 'read Q,K'],
        [0.42, C.R, 'write S (T×T)'],
        [-0.35, C.R, 'read S → write P'],
        [-1.35, C.R, 'read P,V → O'],
      ];
      arrows.forEach(([y, col, lbl]) => {
        P.el('line', {x1: -1.25, y1: -y, x2: 1.25, y2: -y, stroke: col, 'stroke-width': 0.035, 'stroke-dasharray': '0.12 0.08', opacity: ease}, root);
        P.text(lbl, 0, y + 0.24, 16, col, SP.MONO, 'middle', root);
      });

      P.text('GPU Tensor Cores sit idle waiting for the huge (B, H, T, T) matrix to shuttle across HBM.', 0, -3.35, 20, C.M, SP.SERIF, 'middle', root);
    }

    function drawFlash(ease) {
      const qRow = 2; // query block i = 2 attends to k blocks j <= 2
      head.textContent = 'FlashAttention: fused SRAM tiling (zero T×T HBM)';
      sub.textContent = `Query block i=${qRow} · K/V tile j=${tileJ}`;

      // Left: 4x4 Causal Tile Grid of virtual T x T attention
      const gx = -6.2, gy = 2.25, cell = 1.05;
      P.text('Virtual T×T blocks (never materialized)', gx + 2.1, 2.65, 19, C.M, SP.SERIF, 'middle', root);
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          const masked = c > r;
          const active = r === qRow && c === tileJ;
          const done = r === qRow && c < tileJ && !masked;
          const col = masked ? '#262b34' : active ? C.Y : done ? C.T : C.B;
          const fill = masked ? '#0b0d11' : active ? '#282608' : done ? '#0b2421' : '#0e1722';
          const g = P.el('g', {style: 'cursor:pointer', opacity: ease}, root);
          g.dataset.tip = masked
            ? `Block (${r},${c}): skipped! Causal mask zeros future keys without computing Q@Kᵀ`
            : `Block (${r},${c}): ${active ? 'ACTIVE in SRAM right now' : done ? 'fused into running (m_i, l_i, O_i)' : 'causal tile'}`;
          g.addEventListener('click', () => { tileJ = c; render(false); });
          SP.rect(P, gx + c * cell, gy - r * cell, cell - 0.08, cell - 0.08, {
            rx: 0.06, fill, stroke: col, 'stroke-width': active ? 0.04 : 0.022,
          }, g);
          P.text(masked ? 'skip' : `(${r},${c})`, gx + (c + 0.46) * cell, gy - (r + 0.46) * cell, 17, masked ? C.D : active ? C.Y : C.W, SP.MONO, 'middle', g);
        }
      }
      P.text('i (Q blocks)', gx - 0.28, gy - 2.05, 17, C.B, SP.MONO, 'end', root);
      P.text('j (K,V blocks)  →  click any block', gx + 2.05, -2.35, 17, C.M, SP.MONO, 'middle', root);

      // Right: On-chip SRAM fused kernel box
      SP.rect(P, -0.7, 2.5, 7.2, 4.9, {rx: 0.12, fill: '#081715', stroke: C.T, 'stroke-width': 0.032}, root);
      P.text('On-Chip SRAM (Fused Kernel · 19 TB/s)', 2.9, 2.1, 21, C.T, SP.MONO, 'middle', root);

      const skipped = tileJ > qRow;
      if (skipped) {
        P.text(`Tile (i=${qRow}, j=${tileJ}): CAUSAL SKIP`, 2.9, 0.55, 26, C.O, SP.MONO, 'middle', root);
        P.text('j > i lies in the future — FlashAttention skips the', 2.9, -0.25, 21, C.M, SP.SERIF, 'middle', root);
        P.text('entire tile, saving ~50% FLOPs automatically!', 2.9, -0.75, 21, C.T, SP.SERIF, 'middle', root);
      } else {
        const steps = [
          [`1. Load Q_${qRow}, K_${tileJ}, V_${tileJ} into SRAM`, C.B, 1.25],
          [`2. S_ij = Q_${qRow} @ K_${tileJ}ᵀ / √d  (stays in SRAM)`, C.Y, 0.35],
          ['3. Online softmax: update running (m_i, l_i)', C.T, -0.55],
          ['4. Rescale & accumulate O_i += P_ij @ V_j', C.G, -1.45],
        ];
        steps.forEach(([txt, col, y]) => {
          SP.rect(P, -0.3, y + 0.32, 6.4, 0.64, {rx: 0.06, fill: '#0d161b', stroke: col, 'stroke-width': 0.022, opacity: ease}, root);
          P.text(txt, -0.05, y, 18, C.W, SP.MONO, 'start', root);
        });
      }
      P.text('Only final O_i is written to HBM once — 7.6× fewer HBM reads/writes in GPT-2 124M!', 0, -3.35, 20, C.T, SP.SERIF, 'middle', root);
    }

    function drawScaling(ease) {
      const T = T_OPTS[tIdx];
      // B=16, H=12, d=64, bf16 (2 bytes)
      const B = 16, H = 12, d = 64;
      // Standard attention writes S and P (2 tensors of B*H*T*T*2 bytes) + reads them
      const stdMB = (4 * B * H * T * T * 2) / (1024 * 1024);
      // FlashAttention reads Q,K,V and writes O (4 * B * H * T * d * 2 bytes)
      const flashMB = (4 * B * H * T * d * 2) / (1024 * 1024);
      const ratio = (stdMB / flashMB).toFixed(1);

      head.textContent = `HBM Traffic @ B=${B}, H=${H}, d=${d}, T=${T} (bf16)`;
      sub.textContent = `Flash saves ${ratio}× HBM bandwidth`;

      const maxVal = Math.max(stdMB, 1);
      const drawBar = (y, label, valMB, col, note) => {
        const w = Math.max(0.28, (valMB / maxVal) * 9.8 * ease);
        const g = P.el('g', {}, root);
        g.dataset.tip = `${label}: ${valMB >= 1024 ? (valMB / 1024).toFixed(2) + ' GB' : valMB.toFixed(1) + ' MB'} HBM traffic per layer`;
        P.text(label, -6.4, y + 0.48, 22, col, SP.MONO, 'start', g);
        SP.rect(P, -6.4, y + 0.14, 10.0, 0.54, {rx: 0.06, fill: '#151922', stroke: C.K, 'stroke-width': 0.02}, g);
        SP.rect(P, -6.4, y + 0.14, w, 0.54, {rx: 0.06, fill: col}, g);
        const fmt = valMB >= 1024 ? (valMB / 1024).toFixed(2) + ' GB' : valMB.toFixed(1) + ' MB';
        P.text(fmt, -6.4 + w + 0.24, y - 0.13, 21, C.W, SP.MONO, 'start', g);
        P.text(note, -6.4, y - 0.65, 18, C.M, SP.SERIF, 'start', g);
      };

      drawBar(1.55, 'Standard Attention  O(B·H·T²)', stdMB, C.R, 'Quadratically explodes with context length T — completely memory-bandwidth bound.');
      drawBar(-0.65, 'FlashAttention      O(B·H·T·d)', flashMB, C.T, 'Linear in T! Never allocates S or P in HBM; recomputes in SRAM during backward.');

      SP.rect(P, -6.4, -2.05, 12.8, 1.0, {rx: 0.08, fill: '#0b1918', stroke: C.Y, 'stroke-width': 0.024}, root);
      P.text(`At T = ${T}: FlashAttention moves ${ratio}× less data across HBM (ratio = T / d = ${T} / ${d}).`, 0, -2.55, 21, C.Y, SP.SERIF, 'middle', root);
      P.text('Click "T = …" below to see why long-context LLMs are impossible without FlashAttention.', 0, -3.42, 19, C.D, SP.SERIF, 'middle', root);
    }

    function render(animate) {
      const paint = t => {
        const ease = SP.smooth(t);
        while (root.firstChild) root.removeChild(root.firstChild);
        if (beat === 1) drawStandard(ease);
        else if (beat === 2) drawFlash(ease);
        else drawScaling(ease);
      };
      if (animate) P.tween(300, paint);
      else paint(1);
    }

    const tileBtn = el('button', null, 'Next Tile j');
    tileBtn.type = 'button';
    tileBtn.addEventListener('click', () => {
      tileJ = (tileJ + 1) % 4;
      beat = 2; P.press(2);
      render(false);
    });
    const tBtn = el('button', null, 'T = ' + T_OPTS[0]);
    tBtn.type = 'button';
    tBtn.addEventListener('click', () => {
      tIdx = (tIdx + 1) % T_OPTS.length;
      tBtn.textContent = 'T = ' + T_OPTS[tIdx];
      beat = 3; P.press(3);
      render(true);
    });
    P.bar.append(tileBtn, tBtn);

    P.svg.addEventListener('pointermove', e => {
      const h = e.target.closest && e.target.closest('[data-tip]');
      if (h) P.say('<em>' + esc(h.dataset.tip) + '</em>');
    });

    P.press(2);
    render(false);
    return P.box;
  };

  // ---------- LIVE['v9_scaling']: Vocab 50257->50304 Padding, BF16/TF32 & DDP Grad-Accum Sync ----------
  LIVE['v9_scaling'] = () => {
    const K_OPTS = [4, 8, 16];
    let beat = 1;
    let padded = true;
    let smartSync = true;
    let kIdx = 0;

    const P = stepPanel(
      ['Vocab 50,257 → 50,304', 'TF32 + bf16 bits', 'DDP grad-accum sync'],
      'Toggle padding or DDP sync mode below. Hover blocks for hardware alignment & comm savings.',
      k => { beat = k; render(true); }
    );
    const strip = SP.strip(P, [
      ['50,304 pad', 'learned'],
      ['TF32 / bf16', 'recipe'],
      ['grad_accum K', 'recipe'],
      ['DDP sync on K−1', 'target'],
    ], '50,304 pad');
    strip.note('GPT-2 124M throughput lab');

    const root = P.group();
    const head = P.text('', -6.7, 3.45, 28, C.W, SP.MONO, 'start');
    const sub = P.text('', 6.7, 3.45, 21, C.D, SP.MONO, 'end');

    function drawVocab(ease) {
      const V = padded ? 50304 : 50257;
      const fullTiles = Math.floor(V / 128);
      const rem = V % 128;
      head.textContent = padded
        ? 'vocab_size = 50304  (393 × 128 · zero remainder!)'
        : 'vocab_size = 50257  (392 × 128 + 81 ugly remainder)';
      sub.textContent = padded ? '+47 dummy rows · ~4% faster' : 'divisible by 1 only!';

      // Visual Tensor Core 128-row tiles
      P.text('lm_head output rows tiled in 128-wide Tensor Core blocks:', -6.5, 2.45, 21, C.M, SP.SERIF, 'start', root);
      const cols = 8;
      const tileW = 1.48, tileH = 0.78;
      for (let i = 0; i < cols; i++) {
        const tx = -6.45 + i * (tileW + 0.14);
        const ty = 1.9;
        const isDots = i === 5;
        const isLast = i === 7;
        if (isDots) {
          P.text('···', tx + tileW / 2, ty - tileH / 2, 30, C.D, SP.MONO, 'middle', root);
          continue;
        }
        const label = i < 5 ? `T${i} (128)` : i === 6 ? 'T391 (128)' : (padded ? 'T392 (128)' : 'T392 (81!)');
        const fill = isLast && !padded ? '#2b1014' : isLast && padded ? '#0d2621' : '#0e1722';
        const col = isLast ? (padded ? C.T : C.R) : C.B;
        const g = P.el('g', {opacity: ease}, root);
        g.dataset.tip = isLast
          ? (padded
            ? 'Final tile T392: 81 real tokens + 47 padded dummy tokens = 128 exact! Full warp occupancy.'
            : 'Final tile T392: only 81/128 lanes active — triggers a partial tail wave and fallback kernel!')
          : `Full 128-row Tensor Core tile ${label}`;
        SP.rect(P, tx, ty, tileW, tileH, {rx: 0.06, fill, stroke: col, 'stroke-width': isLast ? 0.036 : 0.022}, g);
        if (isLast) {
          // Split 81 real vs 47 pad/idle
          const realW = tileW * (81 / 128);
          SP.rect(P, tx + realW, ty, tileW - realW, tileH, {
            rx: 0.04, fill: padded ? C.O : '#3d151b', opacity: padded ? 0.38 : 0.55,
          }, g);
          P.text(padded ? '81 + 47' : '81 + idle', tx + tileW / 2, ty - tileH / 2 - 0.14, 15, padded ? C.Y : C.R, SP.MONO, 'middle', g);
        }
        P.text(label, tx + tileW / 2, ty - tileH / 2 + (isLast ? 0.15 : 0), 15, C.W, SP.MONO, 'middle', g);
      }

      // Factor table comparison
      const rows = [
        ['Power-of-2 factors', '2⁰ = 1  (odd!)', '2⁷ = 128  (64, 32, 16, 8)', padded ? C.T : C.R],
        ['Extra wte/lm_head params', '0', '+36,096 (+0.03% of 124M)', C.O],
        ['Extra logits (50257..50303)', 'none', 'never in targets → driven to −∞', C.B],
        ['A100/H100 step time impact', 'baseline (tail-wave stall)', '~4% faster wall-clock!', padded ? C.G : C.M],
      ];
      rows.forEach(([k, v0, v1, col], i) => {
        const y = 0.25 - i * 0.72;
        SP.rect(P, -6.5, y + 0.28, 13.0, 0.56, {rx: 0.06, fill: i % 2 ? '#0c1016' : '#10151e', stroke: C.K, 'stroke-width': 0.016}, root);
        P.text(k, -6.25, y, 18, C.M, SP.SERIF, 'start', root);
        P.text(padded ? v1 : v0, 0.1, y, 18, col, SP.MONO, 'start', root);
      });
      P.text('Click "Toggle 50,257 / 50,304" below to compare the tail wave!', 0, -3.35, 19, C.D, SP.SERIF, 'middle', root);
    }

    function drawPrecision(ease) {
      head.textContent = 'TF32 matmul + torch.autocast(bfloat16)';
      sub.textContent = 'same 8-bit exponent as FP32!';

      const formats = [
        {name: 'FP32 (32b)', s: 1, e: 8, m: 23, col: C.B, note: 'Master weights & Adam states (precision)'},
        {name: 'TF32 (19b)', s: 1, e: 8, m: 10, col: C.Y, note: 'set_float32_matmul_precision("high") · 8× Tensor Core TFLOPs'},
        {name: 'BF16 (16b)', s: 1, e: 8, m: 7,  col: C.T, note: 'autocast activations/logits · NO GradScaler needed'},
        {name: 'FP16 (16b)', s: 1, e: 5, m: 10, col: C.R, note: '5-bit exponent overflows >65504 → needs GradScaler'},
      ];
      const bitW = 0.31;
      formats.forEach((f, idx) => {
        const y = 2.05 - idx * 1.32;
        P.text(f.name, -6.55, y + 0.08, 20, f.col, SP.MONO, 'start', root);
        let bx = -3.75;
        const segs = [
          {n: f.s, col: C.P, lbl: '1S', tip: `${f.name}: 1 sign bit`},
          {n: f.e, col: f.e === 8 ? C.G : C.R, lbl: `${f.e} exp`, tip: `${f.name}: ${f.e} exponent bits (range ${f.e === 8 ? '±3.4e38' : '±65504'})`},
          {n: f.m, col: C.B, lbl: `${f.m} mantissa`, tip: `${f.name}: ${f.m} mantissa bits`},
        ];
        segs.forEach(sg => {
          const w = sg.n * bitW * ease;
          const g = P.el('g', {}, root);
          g.dataset.tip = sg.tip;
          SP.rect(P, bx, y + 0.3, Math.max(w, 0.25), 0.56, {rx: 0.05, fill: '#0e141c', stroke: sg.col, 'stroke-width': 0.026}, g);
          P.text(sg.lbl, bx + Math.max(w, 0.25) / 2, y + 0.02, 15, sg.col, SP.MONO, 'middle', g);
          bx += Math.max(w, 0.25) + 0.08;
        });
        P.text(f.note, -3.75, y - 0.5, 17, C.M, SP.SERIF, 'start', root);
      });
      P.text('BF16 keeps all 8 exponent bits of FP32 — activations halve in memory without underflow/overflow.', 0, -3.42, 19, C.T, SP.SERIF, 'middle', root);
    }

    function drawDDP(ease) {
      const K = K_OPTS[kIdx];
      const syncs = smartSync ? 1 : K;
      const savedPct = smartSync ? Math.round(((K - 1) / K) * 100) : 0;
      head.textContent = smartSync
        ? `require_backward_grad_sync = (micro_step == ${K - 1})`
        : `Naive DDP: AllReduce after EVERY micro-step (${K}×)`;
      sub.textContent = `K=${K} micro-steps · ${syncs} sync${syncs > 1 ? 's' : ''} (${savedPct}% saved)`;

      const nRanks = 4;
      const xStart = -5.4, totalW = 11.7;
      const slotW = totalW / K;

      for (let r = 0; r < nRanks; r++) {
        const y = 2.05 - r * 1.12;
        P.text(`GPU ${r}`, -6.55, y, 20, C.B, SP.MONO, 'start', root);
        for (let m = 0; m < K; m++) {
          const sx = xStart + m * slotW;
          const hasSync = !smartSync || m === K - 1;
          const compW = (hasSync ? slotW * 0.62 : slotW * 0.9) * ease;
          const g = P.el('g', {}, root);
          g.dataset.tip = `GPU ${r}, micro_step ${m}/${K - 1}: fwd+bwd (loss/${K})` + (hasSync ? ' → AllReduce gradients across all ranks!' : ' → local grad += (NO network sync!)');
          SP.rect(P, sx, y + 0.3, Math.max(compW, 0.12), 0.6, {
            rx: 0.05, fill: '#0e1f26', stroke: C.B, 'stroke-width': 0.022,
          }, g);
          if (K <= 8) P.text(`μ${m}`, sx + compW / 2, y, 15, C.W, SP.MONO, 'middle', g);

          if (hasSync) {
            const commW = Math.max(slotW * 0.28 * ease, 0.14);
            const cx = sx + compW + 0.04;
            const sg = P.el('g', {}, root);
            sg.dataset.tip = `NVLink/NCCL AllReduce on micro_step ${m}: averages gradients across all ${nRanks} GPUs`;
            SP.rect(P, cx, y + 0.3, commW, 0.6, {
              rx: 0.05, fill: smartSync ? '#0d261d' : '#2d1014', stroke: smartSync ? C.G : C.R, 'stroke-width': 0.026,
            }, sg);
            if (K <= 8) P.text('AR', cx + commW / 2, y, 14, smartSync ? C.G : C.R, SP.MONO, 'middle', sg);
          }
        }
      }

      // Sync vertical bar across all 4 GPUs on final step
      const finalX = xStart + (K - 1) * slotW + slotW * 0.78;
      P.el('line', {
        x1: finalX, y1: -2.4, x2: finalX, y2: 1.7,
        stroke: C.Y, 'stroke-width': 0.025, 'stroke-dasharray': '0.09 0.07', opacity: 0.75 * ease,
      }, root);
      P.text('dist.all_reduce(loss_accum, AVG) + optimizer.step()', 0, -2.55, 20, C.Y, SP.MONO, 'middle', root);
      P.text(
        smartSync
          ? `Smart sync skips ${K - 1} redundant AllReduces per step — mathematically identical sum of gradients!`
          : 'Naive DDP blocks all GPUs on NCCL AllReduce after every single micro-step — wasting bandwidth.',
        0, -3.32, 19, smartSync ? C.T : C.R, SP.SERIF, 'middle', root
      );
    }

    function render(animate) {
      const paint = t => {
        const ease = SP.smooth(t);
        while (root.firstChild) root.removeChild(root.firstChild);
        if (beat === 1) drawVocab(ease);
        else if (beat === 2) drawPrecision(ease);
        else drawDDP(ease);
      };
      if (animate) P.tween(280, paint);
      else paint(1);
    }

    const padBtn = el('button', null, 'Vocab: 50,304 (padded)');
    padBtn.type = 'button';
    padBtn.addEventListener('click', () => {
      padded = !padded;
      padBtn.textContent = padded ? 'Vocab: 50,304 (padded)' : 'Vocab: 50,257 (raw)';
      beat = 1; P.press(1);
      render(true);
    });
    const syncBtn = el('button', null, 'DDP: Sync Last Only');
    syncBtn.type = 'button';
    syncBtn.addEventListener('click', () => {
      smartSync = !smartSync;
      syncBtn.textContent = smartSync ? 'DDP: Sync Last Only' : 'DDP: Naive Every μ-Step';
      beat = 3; P.press(3);
      render(true);
    });
    const kBtn = el('button', null, 'K = 4');
    kBtn.type = 'button';
    kBtn.addEventListener('click', () => {
      kIdx = (kIdx + 1) % K_OPTS.length;
      kBtn.textContent = 'K = ' + K_OPTS[kIdx];
      beat = 3; P.press(3);
      render(true);
    });
    P.bar.append(padBtn, syncBtn, kBtn);

    P.svg.addEventListener('pointermove', e => {
      const h = e.target.closest && e.target.closest('[data-tip]');
      if (h) P.say('<em>' + esc(h.dataset.tip) + '</em>');
    });

    P.press(1);
    render(false);
    return P.box;
  };
})();
