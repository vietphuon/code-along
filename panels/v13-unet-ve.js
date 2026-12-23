// ---------- Track 1 (n=11) interactive SVG lab: U-Net skips, Sparse Value Embeddings, Backout & ANVIL2 Twin-Rail ----------
(() => {
  const C = {
    B: '#58C4DD', T: '#5CD0B3', G: '#83C167', Y: '#FFFF00',
    O: '#F0AC5F', R: '#FC6255', P: '#9A72AC',
    W: '#F0F0F0', M: '#BBBBBB', D: '#888888', K: '#2A303A',
  };

  function makeUnetPanel(startBeat) {
    let beat = startBeat || 1;
    let activeLayer = 1; // highlights L1 <-> L10 pair by default
    let sparseVE = true;

    const P = stepPanel(
      ['U-Net skip arcs', 'Sparse Value Embeds', 'Backout + ANVIL2'],
      'Click or hover any layer block to trace U-Net skips, VE sharing, or ANVIL2 twin-rail stages.',
      k => { beat = k; render(true); }
    );
    const strip = SP.strip(P, [
      ['wte x₀', 'data'],
      ['U-Net L0–L11', 'learned'],
      ['Sparse VE + Backout', 'recipe'],
      ['ANVIL2 (39.9s)', 'target'],
    ], startBeat === 3 ? 'ANVIL2 (39.9s)' : 'U-Net L0–L11');
    strip.note('Records #11, #15, #17, #40, #92');

    const root = P.group();
    const head = P.text('', -6.7, 3.45, 28, C.W, SP.MONO, 'start');
    const sub = P.text('', 6.7, 3.45, 21, C.D, SP.MONO, 'end');

    function drawUnet(ease) {
      const pairIdx = activeLayer < 6 ? activeLayer : 11 - activeLayer;
      const encL = pairIdx, decL = 11 - pairIdx;
      head.textContent = `U-Net Skip:  x_${decL} += λ_${pairIdx} · x_${encL}  (Rec #11: 7.8m → 7.2m)`;
      sub.textContent = `Active pair: L${encL} ↔ L${decL}`;

      const lx = i => -5.95 + i * 1.08;
      const ly = -0.35;

      // x0 residual rail below all blocks
      P.el('line', {x1: -6.2, y1: -(-1.95), x2: 6.2, y2: -(-1.95), stroke: C.B, 'stroke-width': 0.032, opacity: 0.75}, root);
      P.text('x₀ (initial token embedding rail: x = λ_r·x + λ_0·x₀)', 0, -2.35, 18, C.B, SP.MONO, 'middle', root);

      // Draw 6 symmetric U-Net arcs above blocks
      for (let i = 0; i < 6; i++) {
        const j = 11 - i;
        const x1 = lx(i), x2 = lx(j);
        const midX = (x1 + x2) / 2;
        const apexY = 0.55 + (5 - i) * 0.44 * ease;
        const isSel = i === pairIdx;
        const col = isSel ? C.Y : C.P;
        const g = P.el('g', {style: 'cursor:pointer'}, root);
        g.dataset.tip = `U-Net skip ${i}: saves encoder L${i} hidden state → adds λ_${i}·x_${i} into decoder L${j}`;
        g.addEventListener('click', () => { activeLayer = i; render(false); });
        P.el('path', {
          d: `M ${x1.toFixed(3)} ${(-(ly + 0.45)).toFixed(3)} Q ${midX.toFixed(3)} ${(-apexY).toFixed(3)} ${x2.toFixed(3)} ${(-(ly + 0.45)).toFixed(3)}`,
          fill: 'none', stroke: col, 'stroke-width': isSel ? 0.048 : 0.022,
          opacity: isSel ? 1 : 0.48,
        }, g);
        if (isSel) {
          P.text(`λ_${i} · x_${i}`, midX, apexY - 0.14, 18, C.Y, SP.MONO, 'middle', g);
        }
      }

      // Draw 12 layer blocks
      for (let i = 0; i < 12; i++) {
        const x = lx(i);
        const isEnc = i < 6;
        const isSel = i === encL || i === decL;
        const col = isSel ? C.Y : isEnc ? C.B : C.T;
        const g = P.el('g', {style: 'cursor:pointer'}, root);
        g.dataset.tip = `Layer L${i} (${isEnc ? 'Encoder' : 'Decoder'}): paired with L${11 - i}`;
        g.addEventListener('click', () => { activeLayer = i; render(false); });
        SP.rect(P, x - 0.4, ly + 0.45, 0.8, 0.9, {
          rx: 0.08, fill: isSel ? '#262408' : isEnc ? '#0d1a26' : '#0b2220',
          stroke: col, 'stroke-width': isSel ? 0.036 : 0.022,
        }, g);
        P.text(`L${i}`, x, ly + 0.1, 18, isSel ? C.Y : C.W, SP.MONO, 'middle', g);
        P.text(isEnc ? 'enc' : 'dec', x, ly - 0.2, 13, col, SP.MONO, 'middle', g);
        // Vertical tap from x0 rail
        P.el('line', {x1: x, y1: -(-1.95), x2: x, y2: -(ly - 0.45), stroke: C.B, 'stroke-width': 0.015, opacity: 0.45}, root);
      }

      P.text('Click any layer L0–L11! Decoder layers recover low-level lexical features directly from encoder twins.', 0, -3.35, 19, C.M, SP.SERIF, 'middle', root);
    }

    function drawVE(ease) {
      head.textContent = sparseVE
        ? 'Sparse VE (Rec #17): 3 tables → outer [0,1,2] & [9,10,11] + drop L7 attn'
        : 'Dense U-Net VE (Rec #15): 6 tables shared across all 12 layers';
      sub.textContent = sparseVE ? '50% fewer VE tables · L7 MLP-only' : '6 VE tables · all layers';

      const lx = i => -5.95 + i * 1.08;
      const topY = 1.65, botY = -1.65;
      const veCols = [C.Y, C.T, C.O, C.B, C.P, C.G];
      const nTables = sparseVE ? 3 : 6;

      // VE lookup tables at bottom
      const tx0 = sparseVE ? -3.4 : -5.4;
      const tStep = sparseVE ? 3.4 : 2.16;
      const tablePos = [];
      for (let t = 0; t < nTables; t++) {
        const tx = tx0 + t * tStep;
        tablePos.push(tx);
        const col = veCols[t];
        const g = P.el('g', {opacity: ease}, root);
        g.dataset.tip = `Shared Value Embedding table VE[${t}](idx): injected via v = v + ve_gate * VE[${t}](idx)`;
        SP.rect(P, tx - 0.82, botY + 0.36, 1.64, 0.72, {rx: 0.08, fill: '#0e161d', stroke: col, 'stroke-width': 0.03}, g);
        P.text(`VE[${t}](idx)`, tx, botY, 18, col, SP.MONO, 'middle', g);
      }

      // Layer blocks at top + injection lines
      for (let i = 0; i < 12; i++) {
        const x = lx(i);
        const dropAttn = sparseVE && i === 7;
        let veIdx = null;
        if (!sparseVE) {
          veIdx = Math.min(i, 11 - i);
        } else if (i < 3) {
          veIdx = i;
        } else if (i >= 9) {
          veIdx = i - 9; // Rec #17 symmetric/aligned outer 3 decoder layers
        }
        const col = dropAttn ? C.R : veIdx !== null ? veCols[veIdx] : C.K;
        if (veIdx !== null) {
          const sx = tablePos[veIdx];
          P.el('path', {
            d: `M ${sx.toFixed(3)} ${(-(botY + 0.36)).toFixed(3)} C ${sx.toFixed(3)} ${(-0.1).toFixed(3)} ${x.toFixed(3)} ${(-0.1).toFixed(3)} ${x.toFixed(3)} ${(-(topY - 0.45)).toFixed(3)}`,
            fill: 'none', stroke: col, 'stroke-width': 0.026, opacity: 0.78 * ease,
          }, root);
        }
        const g = P.el('g', {}, root);
        g.dataset.tip = dropAttn
          ? 'Layer L7: attention dropped (MLP-only) in Record #17!'
          : veIdx !== null
            ? `Layer L${i}: v += ve_gate · VE[${veIdx}](idx)  (clean token identity straight into V!)`
            : `Layer L${i}: no VE needed in middle semantic layers`;
        SP.rect(P, x - 0.4, topY + 0.45, 0.8, 0.9, {
          rx: 0.08,
          fill: dropAttn ? '#2c1015' : veIdx !== null ? '#0f1b24' : '#0b0e13',
          stroke: col, 'stroke-width': veIdx !== null || dropAttn ? 0.03 : 0.018,
          'stroke-dasharray': dropAttn ? '0.07 0.05' : '',
        }, g);
        P.text(`L${i}`, x, topY + 0.12, 18, dropAttn ? C.R : veIdx !== null ? C.W : C.D, SP.MONO, 'middle', g);
        P.text(dropAttn ? 'no attn' : veIdx !== null ? `ve${veIdx}` : '—', x, topY - 0.2, 13, col, SP.MONO, 'middle', g);
      }

      P.text('Outer layers need sharp lexical cues in V; middle layers operate in abstract residual space.', 0, -3.35, 19, C.T, SP.SERIF, 'middle', root);
    }

    function drawAnvil(ease) {
      head.textContent = 'Backout Skip (Rec #40)  +  ANVIL2 Twin-Rail (Rec #92: 39.9s!)';
      sub.textContent = '45.0m → 39.9s (67.7× speedup)';

      // Top band: Backout Skip (2/3 depth residual subtraction)
      SP.rect(P, -6.55, 2.75, 13.1, 2.25, {rx: 0.1, fill: '#0b1017', stroke: C.O, 'stroke-width': 0.025}, root);
      P.text('Backout Skip (Record #40: −5.3 s):  x_out = x_11 − λ · x_8', -6.25, 2.38, 19, C.O, SP.MONO, 'start', root);
      const boxes = [
        [-5.6, 'L0..L7', 'early/mid', C.B],
        [-2.7, 'L8 (2/3)', 'save x_bo', C.Y],
        [0.4,  'L9..L11', 'late', C.T],
        [3.6,  'x − λ·x_bo', 'clean logits', C.G],
      ];
      boxes.forEach(([bx, t1, t2, col], i) => {
        const g = P.el('g', {opacity: ease}, root);
        g.dataset.tip = `${t1}: ${t2}`;
        SP.rect(P, bx, 1.88, 2.15, 0.88, {rx: 0.07, fill: '#0f1620', stroke: col, 'stroke-width': 0.026}, g);
        P.text(t1, bx + 1.075, 1.56, 17, C.W, SP.MONO, 'middle', g);
        P.text(t2, bx + 1.075, 1.24, 14, col, SP.MONO, 'middle', g);
        if (i < boxes.length - 1) {
          P.el('line', {x1: bx + 2.18, y1: -1.44, x2: boxes[i + 1][0] - 0.05, y2: -1.44, stroke: C.M, 'stroke-width': 0.026}, root);
        }
      });
      // Subtraction bypass arc from L8 to x - lambda*x_bo
      P.el('path', {
        d: `M -1.62 -0.98 Q 1.5 -0.45 4.65 -0.98`,
        fill: 'none', stroke: C.Y, 'stroke-width': 0.032, 'stroke-dasharray': '0.1 0.06', opacity: ease,
      }, root);
      P.text('− λ_backout · x_8  (strips mid-depth clutter before lm_head)', 1.5, 0.72, 15, C.Y, SP.MONO, 'middle', root);

      // Bottom band: ANVIL2 4-pillar architecture (Record #92, 39.9s)
      SP.rect(P, -6.55, 0.12, 13.1, 3.05, {rx: 0.1, fill: '#091512', stroke: C.T, 'stroke-width': 0.028}, root);
      P.text('ANVIL2 Stack (Record #92 · 1.126m → 39.9s on 8×H100)', -6.25, -0.25, 19, C.T, SP.MONO, 'start', root);

      const pillars = [
        {x: -6.25, w: 2.95, col: C.B, title: '1. N-Gram Table', l1: 'Hashed 2+3-gram', l2: 'O(1) lexical prior', tip: 'Hashed Bigram + Trigram table adds cheap local n-gram capacity straight into embeddings.'},
        {x: -3.05, w: 2.95, col: C.P, title: '2. Sampled Softmax', l1: 'Pos + K random neg', l2: 'Cuts lm_head cost', tip: 'Early stages compute softmax only over active batch targets + K random negatives, slashing 50k vocab FLOPs.'},
        {x: 0.15,  w: 3.35, col: C.Y, title: '3. Twin-Rail Opt', l1: 'v_fast (0.85) + v_slow (0.98)', l2: '6-step whiten + slow CWD', tip: 'Twin-Rail splits velocity into fast (β=0.85) for agile updates and slow (β=0.98) for stable Cautious Weight Decay.'},
        {x: 3.75,  w: 2.55, col: C.G, title: '4. Tail EMA', l1: 'Polyak weight avg', l2: 'Free val-loss drop', tip: 'Exponential moving average of live weights during the final tail steps lowers val loss without extra step time.'},
      ];
      pillars.forEach(p => {
        const g = P.el('g', {opacity: ease}, root);
        g.dataset.tip = p.tip;
        SP.rect(P, p.x, -0.68, p.w, 1.98, {rx: 0.08, fill: '#0c1518', stroke: p.col, 'stroke-width': 0.028}, g);
        P.text(p.title, p.x + p.w / 2, -1.04, 17, p.col, SP.MONO, 'middle', g);
        P.text(p.l1, p.x + p.w / 2, -1.62, 15, C.W, SP.SERIF, 'middle', g);
        P.text(p.l2, p.x + p.w / 2, -2.14, 15, C.M, SP.SERIF, 'middle', g);
      });

      P.text('Hover any ANVIL2 pillar to see how Record #92 broke the 1-minute barrier at 39.9 seconds!', 0, -3.45, 19, C.D, SP.SERIF, 'middle', root);
    }

    function render(animate) {
      const paint = t => {
        const ease = SP.smooth(t);
        while (root.firstChild) root.removeChild(root.firstChild);
        if (beat === 1) drawUnet(ease);
        else if (beat === 2) drawVE(ease);
        else drawAnvil(ease);
      };
      if (animate) P.tween(280, paint);
      else paint(1);
    }

    const pairBtn = el('button', null, 'Next U-Net Pair');
    pairBtn.type = 'button';
    pairBtn.addEventListener('click', () => {
      activeLayer = (activeLayer + 1) % 6;
      beat = 1; P.press(1);
      render(false);
    });
    const veBtn = el('button', null, 'VE: Sparse (Rec #17)');
    veBtn.type = 'button';
    veBtn.addEventListener('click', () => {
      sparseVE = !sparseVE;
      veBtn.textContent = sparseVE ? 'VE: Sparse (Rec #17)' : 'VE: Dense (Rec #15)';
      beat = 2; P.press(2);
      render(true);
    });
    P.bar.append(pairBtn, veBtn);

    P.svg.addEventListener('pointermove', e => {
      const h = e.target.closest && e.target.closest('[data-tip]');
      if (h) P.say('<em>' + esc(h.dataset.tip) + '</em>');
    });

    P.press(beat);
    render(false);
    return P.box;
  }

  LIVE['v13_unet_ve'] = () => makeUnetPanel(1);
  LIVE['v13_anvil2'] = () => makeUnetPanel(3);
})();
