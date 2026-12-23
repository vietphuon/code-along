// ---------- Track 1 (n=11) interactive SVG lab: 2D RoPE pair rotation + FlexAttention document & L S S S sliding-window masks ----------
(() => {
  const C = {
    B: '#58C4DD', T: '#5CD0B3', G: '#83C167', Y: '#FFFF00',
    O: '#F0AC5F', R: '#FC6255', P: '#9A72AC',
    W: '#F0F0F0', M: '#BBBBBB', D: '#888888', K: '#2A303A',
  };

  LIVE['v13_rope_window'] = () => {
    let beat = 1;
    let shift = 1;        // base position n = shift, m = shift + lag
    let lag = 3;          // relative distance m - n
    let winMask = 4;      // sliding window in 12x12 doc mask (4 or 12 = full doc)
    let warmIdx = 2;      // 0 = early (128), 1 = mid (1024), 2 = late (1792)

    const P = stepPanel(
      ['2D RoPE rotation', 'Doc + Window mask', 'L S S S warmup'],
      'Click "Shift (m,n) +2" to verify RoPE relative-offset invariance, or hover any mask cell.',
      k => { beat = k; render(true); }
    );
    const strip = SP.strip(P, [
      ['q, k pairs', 'data'],
      ['R_m, R_n (RoPE)', 'recipe'],
      ['doc & window mask', 'learned'],
      ['L S S S FlexAttn', 'target'],
    ], 'R_m, R_n (RoPE)');
    strip.note('Records #2, #13, #17, #20');

    const root = P.group();
    const head = P.text('', -6.7, 3.45, 28, C.W, SP.MONO, 'start');
    const sub = P.text('', 6.7, 3.45, 21, C.D, SP.MONO, 'end');

    function drawVec(cx, cy, r, ang, col, lbl, tip) {
      const ex = cx + r * Math.cos(ang), ey = cy + r * Math.sin(ang);
      const g = P.el('g', {}, root);
      g.dataset.tip = tip;
      P.el('line', {x1: cx, y1: -cy, x2: ex, y2: -ey, stroke: col, 'stroke-width': 0.045, 'stroke-linecap': 'round'}, g);
      P.el('circle', {cx: ex, cy: -ey, r: 0.08, fill: col}, g);
      const lx = cx + (r + 0.34) * Math.cos(ang), ly = cy + (r + 0.34) * Math.sin(ang);
      P.text(lbl, lx, ly, 19, col, SP.MONO, 'middle', g);
    }

    function drawRoPE(ease) {
      const nPos = shift, mPos = shift + lag;
      head.textContent = `apply_rotary_emb:  m=${mPos}, n=${nPos}  →  m − n = ${lag}`;
      sub.textContent = '<R_m q, R_n k> = f(m − n)';

      const freqs = [
        {cx: -3.25, cy: 0.25, theta: 0.42, title: 'High-freq pair (dim 0, D/2)', col: C.B},
        {cx: 3.15,  cy: 0.25, theta: 0.14, title: 'Low-freq pair (dim k, k+D/2)', col: C.T},
      ];
      const R = 1.9;
      freqs.forEach(f => {
        const angN = nPos * f.theta * ease;
        const angM = mPos * f.theta * ease;
        const diffDeg = Math.round(((mPos - nPos) * f.theta * 180) / Math.PI);
        const dotVal = Math.cos((mPos - nPos) * f.theta).toFixed(4);

        // Unit circle + axes
        P.el('circle', {cx: f.cx, cy: -f.cy, r: R, fill: '#0b1017', stroke: C.K, 'stroke-width': 0.025}, root);
        P.el('line', {x1: f.cx - R - 0.18, y1: -f.cy, x2: f.cx + R + 0.18, y2: -f.cy, stroke: C.K, 'stroke-width': 0.018}, root);
        P.el('line', {x1: f.cx, y1: -(f.cy - R - 0.18), x2: f.cx, y2: -(f.cy + R + 0.18), stroke: C.K, 'stroke-width': 0.018}, root);

        // Arc between n and m
        const ar = 0.82;
        const x1 = f.cx + ar * Math.cos(angN), y1 = f.cy + ar * Math.sin(angN);
        const x2 = f.cx + ar * Math.cos(angM), y2 = f.cy + ar * Math.sin(angM);
        const largeArc = Math.abs(angM - angN) > Math.PI ? 1 : 0;
        P.el('path', {
          d: `M ${x1.toFixed(3)} ${(-y1).toFixed(3)} A ${ar} ${ar} 0 ${largeArc} 0 ${x2.toFixed(3)} ${(-y2).toFixed(3)}`,
          fill: 'none', stroke: C.Y, 'stroke-width': 0.036,
        }, root);

        drawVec(f.cx, f.cy, R * 0.92, angN, C.B, `k_${nPos}`, `Key k at position n=${nPos}: angle = ${(nPos * f.theta).toFixed(2)} rad`);
        drawVec(f.cx, f.cy, R * 0.92, angM, C.Y, `q_${mPos}`, `Query q at position m=${mPos}: angle = ${(mPos * f.theta).toFixed(2)} rad`);

        P.text(f.title, f.cx, 2.58, 20, f.col, SP.SERIF, 'middle', root);
        P.text(`Δθ = ${diffDeg}°  ·  cos(Δθ) = ${dotVal}`, f.cx, -2.18, 19, C.Y, SP.MONO, 'middle', root);
      });

      SP.rect(P, -6.5, -2.72, 13.0, 0.78, {rx: 0.08, fill: '#0b1815', stroke: C.G, 'stroke-width': 0.024}, root);
      P.text(`Click "Shift (m,n) +2": both vectors spin together, yet Δθ and dot product cos((m−n)θ) never change!`, 0, -3.11, 19, C.W, SP.SERIF, 'middle', root);
    }

    function drawDocMask(ease) {
      // 12 tokens across 3 documents separated by BOS (0, 4, 9)
      const N = 12;
      const docs = [0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2];
      const bos = new Set([0, 4, 9]);
      head.textContent = `FlexAttention mask: causal & same_doc & (q − kv < ${winMask})`;
      sub.textContent = winMask >= N ? 'Full doc causal' : `Sliding window w=${winMask}`;

      const cell = 0.44;
      const gx = -5.55, gy = 2.42;
      let activeCells = 0, causalCells = 0;

      for (let q = 0; q < N; q++) {
        // Row doc label
        const dCol = docs[q] === 0 ? C.B : docs[q] === 1 ? C.T : C.O;
        P.text(bos.has(q) ? 'BOS' : `t${q}`, gx - 0.16, gy - (q + 0.5) * cell, 14, bos.has(q) ? C.Y : dCol, SP.MONO, 'end', root);
        P.text(bos.has(q) ? 'B' : `${q}`, gx + (q + 0.5) * cell, gy + 0.2, 14, bos.has(q) ? C.Y : dCol, SP.MONO, 'middle', root);

        for (let kv = 0; kv < N; kv++) {
          const causal = q >= kv;
          const sameDoc = docs[q] === docs[kv];
          const inWin = (q - kv) < winMask;
          if (causal) causalCells++;
          const ok = causal && sameDoc && inWin;
          if (ok) activeCells++;

          const fill = !causal ? '#080a0e'
            : !sameDoc ? '#301016'
            : !inWin ? '#291f0c'
            : (docs[q] === 0 ? '#113a46' : docs[q] === 1 ? '#0e3c35' : '#3e2b10');
          const stroke = ok ? dCol : !causal ? '#141820' : !sameDoc ? '#6e222e' : '#5e4518';
          const reason = !causal ? 'future (causal masked)'
            : !sameDoc ? `BLOCKED: doc[${q}]=${docs[q]} ≠ doc[${kv}]=${docs[kv]}`
            : !inWin ? `TRIMMED: lag ${q - kv} ≥ window ${winMask}`
            : `ATTEND: doc ${docs[q]}, lag ${q - kv}`;

          const g = P.el('g', {opacity: ease}, root);
          g.dataset.tip = `(q=${q}, kv=${kv}) → ${reason}`;
          SP.rect(P, gx + kv * cell + 0.02, gy - q * cell - 0.02, cell - 0.04, cell - 0.04, {
            rx: 0.04, fill, stroke, 'stroke-width': ok ? 0.022 : 0.012,
          }, g);
        }
      }

      // Right-side explanation + live density stats
      const rx = 0.65;
      const density = Math.round((activeCells / causalCells) * 100);
      SP.rect(P, rx, 2.45, 5.95, 5.15, {rx: 0.1, fill: '#0b1017', stroke: C.K, 'stroke-width': 0.024}, root);
      P.text('Packed Token Stream (3 Docs)', rx + 0.3, 2.02, 21, C.W, SP.SERIF, 'start', root);
      P.text('Doc 0: [BOS, t1, t2, t3]', rx + 0.3, 1.38, 18, C.B, SP.MONO, 'start', root);
      P.text('Doc 1: [BOS, t5, t6, t7, t8]', rx + 0.3, 0.86, 18, C.T, SP.MONO, 'start', root);
      P.text('Doc 2: [BOS, t10, t11]', rx + 0.3, 0.34, 18, C.O, SP.MONO, 'start', root);

      P.el('line', {x1: rx + 0.3, y1: 0.08, x2: rx + 5.65, y2: 0.08, stroke: C.K, 'stroke-width': 0.02}, root);
      P.text(`Active cells: ${activeCells} / ${causalCells} (${density}% of causal)`, rx + 0.3, -0.5, 18, C.Y, SP.MONO, 'start', root);
      P.text('Red: cross-doc leakage blocked', rx + 0.3, -1.08, 17, C.R, SP.SERIF, 'start', root);
      P.text('Amber: outside sliding window', rx + 0.3, -1.56, 17, C.O, SP.SERIF, 'start', root);
      P.text('FlexAttention skips empty 128×128', rx + 0.3, -2.08, 17, C.T, SP.SERIF, 'start', root);
      P.text('blocks at kernel level — zero wasted FLOPs!', rx + 0.3, -2.46, 17, C.T, SP.SERIF, 'start', root);

      P.text('Toggle "Window: w=4 / Full Doc" below to see sparse block-diagonal savings.', 0, -3.42, 19, C.D, SP.SERIF, 'middle', root);
    }

    function drawSchedule(ease) {
      // Record #20 12-layer schedule: L S S S L S S (skip L7) L S S S L -> 12 layers indexed 0..11 (layer 7 skipped in Rec #17/#20)
      const STAGES = [
        {name: 'Early (step 0%)',  S: 128, L: 256},
        {name: 'Mid (step 50%)',   S: 512, L: 1024},
        {name: 'Late (step 100%)', S: 896, L: 1792},
      ];
      const st = STAGES[warmIdx];
      const pattern = ['L', 'S', 'S', 'S', 'L', 'S', 'S', '0', 'S', 'S', 'S', 'L'];
      const fullCost = 12 * 1792;
      let curCost = 0;
      const vals = pattern.map(p => {
        const w = p === 'L' ? st.L : p === 'S' ? st.S : 0;
        curCost += w;
        return w;
      });
      const savedPct = Math.round((1 - curCost / fullCost) * 100);

      head.textContent = `Record #17/#20 Schedule: L S S S L S S · S S S L`;
      sub.textContent = `${st.name} · ${savedPct}% fewer attn tokens`;

      const x0 = -6.15, bw = 0.84, gap = 0.2, baseY = -2.05, maxH = 4.25;
      // Reference dashed line at 1792
      P.el('line', {x1: -6.35, y1: -(baseY + maxH), x2: 6.45, y2: -(baseY + maxH), stroke: C.D, 'stroke-width': 0.018, 'stroke-dasharray': '0.1 0.08'}, root);
      P.text('1792 max', 6.5, baseY + maxH, 16, C.D, SP.MONO, 'end', root);

      pattern.forEach((p, i) => {
        const w = vals[i];
        const h = (w / 1792) * maxH * ease;
        const bx = x0 + i * (bw + gap);
        const col = p === 'L' ? C.Y : p === 'S' ? C.B : C.R;
        const g = P.el('g', {}, root);
        g.dataset.tip = p === '0'
          ? `Layer ${i}: Attention DROPPED (MLP-only block — Record #17 cut layer 7 with zero val-loss hit!)`
          : `Layer ${i} (${p === 'L' ? 'Long' : 'Short'}): FlexAttention window = ${w} tokens (${w / 128} × 128-tok blocks)`;
        if (w > 0) {
          SP.rect(P, bx, baseY + h, bw, h, {rx: 0.06, fill: p === 'L' ? '#2c2909' : '#0f2330', stroke: col, 'stroke-width': 0.028}, g);
          P.text(String(w), bx + bw / 2, baseY + h + 0.24, 15, col, SP.MONO, 'middle', g);
        } else {
          SP.rect(P, bx, baseY + 0.55, bw, 0.55, {rx: 0.06, fill: '#2a0f14', stroke: C.R, 'stroke-width': 0.024, 'stroke-dasharray': '0.07 0.05'}, g);
          P.text('drop', bx + bw / 2, baseY + 0.27, 15, C.R, SP.MONO, 'middle', g);
        }
        P.text(p === '0' ? '×' : p, bx + bw / 2, baseY - 0.3, 20, col, SP.MONO, 'middle', g);
        P.text(`L${i}`, bx + bw / 2, baseY - 0.68, 16, C.M, SP.MONO, 'middle', g);
      });

      P.text(`Window warmup ramps in 128-token FlexAttention blocks (${st.S} short / ${st.L} long) — saving ${savedPct}% attention work.`, 0, -3.38, 19, C.T, SP.SERIF, 'middle', root);
    }

    function render(animate) {
      const paint = t => {
        const ease = SP.smooth(t);
        while (root.firstChild) root.removeChild(root.firstChild);
        if (beat === 1) drawRoPE(ease);
        else if (beat === 2) drawDocMask(ease);
        else drawSchedule(ease);
      };
      if (animate) P.tween(280, paint);
      else paint(1);
    }

    const shiftBtn = el('button', null, 'Shift (m,n) +2');
    shiftBtn.type = 'button';
    shiftBtn.addEventListener('click', () => {
      shift = (shift + 2) % 9;
      beat = 1; P.press(1);
      render(true);
    });
    const lagBtn = el('button', null, 'Lag m−n = 3');
    lagBtn.type = 'button';
    lagBtn.addEventListener('click', () => {
      lag = lag === 3 ? 5 : lag === 5 ? 1 : 3;
      lagBtn.textContent = 'Lag m−n = ' + lag;
      beat = 1; P.press(1);
      render(true);
    });
    const winBtn = el('button', null, 'Window: w=4');
    winBtn.type = 'button';
    winBtn.addEventListener('click', () => {
      winMask = winMask === 4 ? 12 : 4;
      winBtn.textContent = winMask === 4 ? 'Window: w=4' : 'Window: Full Doc';
      beat = 2; P.press(2);
      render(true);
    });
    const warmBtn = el('button', null, 'Warmup: Late');
    warmBtn.type = 'button';
    warmBtn.addEventListener('click', () => {
      warmIdx = (warmIdx + 1) % 3;
      warmBtn.textContent = 'Warmup: ' + ['Early', 'Mid', 'Late'][warmIdx];
      beat = 3; P.press(3);
      render(true);
    });
    P.bar.append(shiftBtn, lagBtn, winBtn, warmBtn);

    P.svg.addEventListener('pointermove', e => {
      const h = e.target.closest && e.target.closest('[data-tip]');
      if (h) P.say('<em>' + esc(h.dataset.tip) + '</em>');
    });

    P.press(1);
    render(false);
    return P.box;
  };
})();
