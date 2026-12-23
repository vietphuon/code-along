// ---------- Track 1 (n=11) interactive SVG lab: Muon NS5 vs Polar Express, Logit SoftCap & NorMuon / Cautious WD ----------
(() => {
  const C = {
    B: '#58C4DD', T: '#5CD0B3', G: '#83C167', Y: '#FFFF00',
    O: '#F0AC5F', R: '#FC6255', P: '#9A72AC',
    W: '#F0F0F0', M: '#BBBBBB', D: '#888888', K: '#2A303A',
  };
  const NS5 = [3.4445, -4.7750, 2.0315];
  const POLAR = [
    [8.156554524902461, -22.48329292557795, 15.878769915207462],
    [4.042929935166739, -2.808917465908714, 0.5000178451051316],
    [3.8916678022926607, -2.772484153217685, 0.5060648178503393],
    [3.285753657755655, -2.3681294933425376, 0.46449024233003106],
    [2.3465413258596377, -1.7097828382687081, 0.42323551169305323],
  ];

  function evalNS5(sigma, k) {
    let x = sigma;
    for (let i = 0; i < k; i++) {
      const x2 = x * x;
      x = NS5[0] * x + NS5[1] * x * x2 + NS5[2] * x * x2 * x2;
    }
    return x;
  }
  function evalPolar(sigma, k) {
    let x = sigma / 1.02;
    for (let i = 0; i < Math.min(k, POLAR.length); i++) {
      const [a, b, c] = POLAR[i];
      const x2 = x * x;
      x = a * x + b * x * x2 + c * x * x2 * x2;
    }
    return x;
  }

  LIVE['v13_muon_polar'] = () => {
    let beat = 1;
    let iterK = 5;
    let normuonOn = true;
    let capTight = true; // 15 vs 30

    const P = stepPanel(
      ['NS5 vs Polar Express', 'Logit SoftCap', 'NorMuon + CWD'],
      'Step Newton-Schulz / Polar Express iterations k=0..5, or toggle SoftCap & NorMuon/CWD.',
      k => { beat = k; render(true); }
    );
    const strip = SP.strip(P, [
      ['grad G (UΣVᵀ)', 'data'],
      ['p_k(Σ) → I', 'recipe'],
      ['NorMuon RMS', 'learned'],
      ['CWD mask + SoftCap', 'target'],
    ], 'p_k(Σ) → I');
    strip.note('Records #9, #10, #18, #38, #41, #43');

    const root = P.group();
    const head = P.text('', -6.7, 3.45, 28, C.W, SP.MONO, 'start');
    const sub = P.text('', 6.7, 3.45, 21, C.D, SP.MONO, 'end');

    function drawPolar(ease) {
      head.textContent = `Singular-Value Squashing:  k = ${iterK} of 5 iterations`;
      sub.textContent = 'U Σ Vᵀ → U p_k(Σ) Vᵀ ≈ U Vᵀ';

      // Plot frame: x in [-5.6, 5.6] -> sigma in [0, 1]; y in [-2.3, 2.3] -> val in [0, 1.35]
      const x0 = -5.6, x1 = 5.6, y0 = -2.25, y1 = 2.35;
      const sx = v => x0 + v * (x1 - x0);
      const sy = v => y0 + (Math.max(-0.05, Math.min(1.4, v)) / 1.35) * (y1 - y0);

      // Axes & target line y=1.0
      SP.rect(P, x0, y1, x1 - x0, y1 - y0, {fill: '#080c12', stroke: C.K, 'stroke-width': 0.022}, root);
      P.el('line', {x1: x0, y1: -sy(1.0), x2: x1, y2: -sy(1.0), stroke: C.G, 'stroke-width': 0.022, 'stroke-dasharray': '0.12 0.08'}, root);
      P.text('target σ′ = 1.0 (exact UVᵀ)', x1 - 0.15, sy(1.0) + 0.22, 17, C.G, SP.MONO, 'end', root);

      // Axis ticks
      [0, 0.2, 0.4, 0.6, 0.8, 1.0].forEach(t => {
        const px = sx(t);
        P.el('line', {x1: px, y1: -y0, x2: px, y2: -(y0 - 0.1), stroke: C.D, 'stroke-width': 0.018}, root);
        P.text(t.toFixed(1), px, y0 - 0.28, 16, C.M, SP.MONO, 'middle', root);
      });
      [0, 0.5, 1.0].forEach(t => {
        const py = sy(t);
        P.el('line', {x1: x0 - 0.1, y1: -py, x2: x0, y2: -py, stroke: C.D, 'stroke-width': 0.018}, root);
        P.text(t.toFixed(1), x0 - 0.22, py, 16, C.M, SP.MONO, 'end', root);
      });
      P.text('input singular value σ (normalized by ||G||_F)', 0, y0 - 0.65, 18, C.M, SP.SERIF, 'middle', root);

      // Identity line y = x (k=0)
      P.el('line', {x1: sx(0), y1: -sy(0), x2: sx(1), y2: -sy(1), stroke: C.D, 'stroke-width': 0.018, 'stroke-dasharray': '0.07 0.07', opacity: 0.6}, root);

      // Build polylines
      const N = 80;
      const ptsNS = [], ptsPE = [];
      for (let i = 0; i <= N; i++) {
        const s = i / N;
        const vNS = SP.mix(s, evalNS5(s, iterK), ease);
        const vPE = SP.mix(s, evalPolar(s, iterK), ease);
        ptsNS.push(`${sx(s).toFixed(3)},${(-sy(vNS)).toFixed(3)}`);
        ptsPE.push(`${sx(s).toFixed(3)},${(-sy(vPE)).toFixed(3)}`);
      }
      P.el('polyline', {points: ptsNS.join(' '), fill: 'none', stroke: C.B, 'stroke-width': 0.042}, root);
      P.el('polyline', {points: ptsPE.join(' '), fill: 'none', stroke: C.Y, 'stroke-width': 0.046}, root);

      // Interactive probe dots along curves
      [0.05, 0.15, 0.35, 0.65, 0.95].forEach(s => {
        const vNS = evalNS5(s, iterK);
        const vPE = evalPolar(s, iterK);
        const g1 = P.el('g', {}, root);
        g1.dataset.tip = `σ = ${s.toFixed(2)} @ k=${iterK}  |  Muon NS5 = ${vNS.toFixed(3)}  |  Polar Express = ${vPE.toFixed(3)}`;
        P.el('circle', {cx: sx(s), cy: -sy(SP.mix(s, vNS, ease)), r: 0.09, fill: C.B, stroke: '#000', 'stroke-width': 0.02}, g1);
        P.el('circle', {cx: sx(s), cy: -sy(SP.mix(s, vPE, ease)), r: 0.095, fill: C.Y, stroke: '#000', 'stroke-width': 0.02}, g1);
      });

      // Legend
      SP.rect(P, -5.2, 2.1, 0.35, 0.08, {fill: C.B}, root);
      P.text('Muon NS5 (fixed 3.44, −4.78, 2.03)', -4.72, 2.06, 17, C.B, SP.MONO, 'start', root);
      SP.rect(P, -5.2, 1.72, 0.35, 0.08, {fill: C.Y}, root);
      P.text('Polar Express (5 minimax quintics · 1.02×)', -4.72, 1.68, 17, C.Y, SP.MONO, 'start', root);

      P.text(`At σ=0.05, k=${iterK}: NS5=${evalNS5(0.05, iterK).toFixed(2)} vs Polar Express=${evalPolar(0.05, iterK).toFixed(2)} (steeper convergence on small singular values).`, 0, -3.42, 18, C.T, SP.SERIF, 'middle', root);
    }

    function drawSoftcap(ease) {
      const cap = capTight ? 15 : 30;
      head.textContent = `Logit SoftCap:  ${cap} * tanh(z / ${cap})`;
      sub.textContent = capTight ? 'Record #18: cap=15 (3.4m)' : 'Record #9: cap=30 (8.2m)';

      const x0 = -5.6, x1 = 5.6, y0 = -2.25, y1 = 2.35;
      const sx = z => x0 + ((z + 45) / 90) * (x1 - x0);
      const sy = v => y0 + ((Math.max(-36, Math.min(36, v)) + 36) / 72) * (y1 - y0);

      SP.rect(P, x0, y1, x1 - x0, y1 - y0, {fill: '#080c12', stroke: C.K, 'stroke-width': 0.022}, root);
      // Zero axes
      P.el('line', {x1: x0, y1: -sy(0), x2: x1, y2: -sy(0), stroke: C.K, 'stroke-width': 0.02}, root);
      P.el('line', {x1: sx(0), y1: -y0, x2: sx(0), y2: -y1, stroke: C.K, 'stroke-width': 0.02}, root);

      // Asymptotes ±cap
      [cap, -cap].forEach(v => {
        P.el('line', {x1: x0, y1: -sy(v), x2: x1, y2: -sy(v), stroke: C.Y, 'stroke-width': 0.02, 'stroke-dasharray': '0.1 0.08', opacity: 0.75}, root);
        P.text((v > 0 ? '+' : '') + v, x1 - 0.14, sy(v) + (v > 0 ? 0.2 : -0.22), 16, C.Y, SP.MONO, 'end', root);
      });

      // Uncapped y=z (clamped inside box)
      P.el('line', {x1: sx(-36), y1: -sy(-36), x2: sx(36), y2: -sy(36), stroke: C.R, 'stroke-width': 0.024, 'stroke-dasharray': '0.09 0.07', opacity: 0.7}, root);

      // Curves: 30*tanh(z/30) and 15*tanh(z/15)
      const pts30 = [], pts15 = [];
      for (let i = 0; i <= 90; i++) {
        const z = -45 + i;
        const v30 = SP.mix(Math.max(-36, Math.min(36, z)), 30 * Math.tanh(z / 30), ease);
        const v15 = SP.mix(Math.max(-36, Math.min(36, z)), 15 * Math.tanh(z / 15), ease);
        pts30.push(`${sx(z).toFixed(3)},${(-sy(v30)).toFixed(3)}`);
        pts15.push(`${sx(z).toFixed(3)},${(-sy(v15)).toFixed(3)}`);
      }
      P.el('polyline', {points: pts30.join(' '), fill: 'none', stroke: C.O, 'stroke-width': capTight ? 0.026 : 0.048, opacity: capTight ? 0.55 : 1}, root);
      P.el('polyline', {points: pts15.join(' '), fill: 'none', stroke: C.T, 'stroke-width': capTight ? 0.048 : 0.026, opacity: capTight ? 1 : 0.55}, root);

      // Interactive hover points
      [-30, -15, -5, 0, 5, 15, 30, 40].forEach(z => {
        const yv = cap * Math.tanh(z / cap);
        const sech2 = 1 - Math.pow(Math.tanh(z / cap), 2);
        const g = P.el('g', {}, root);
        g.dataset.tip = `z = ${z}  →  ${cap}·tanh(${z}/${cap}) = ${yv.toFixed(2)}  |  grad scale sech² = ${sech2.toFixed(3)}`;
        P.el('circle', {cx: sx(z), cy: -sy(yv), r: 0.09, fill: capTight ? C.T : C.O, stroke: '#000', 'stroke-width': 0.02}, g);
      });

      P.text('uncapped y=z (FP8 overflow risk)', -5.3, 2.0, 16, C.R, SP.MONO, 'start', root);
      P.text('30·tanh(z/30)  (Rec #9)', -5.3, 1.62, 16, C.O, SP.MONO, 'start', root);
      P.text('15·tanh(z/15)  (Rec #18)', -5.3, 1.24, 16, C.T, SP.MONO, 'start', root);
      P.text('Linear near 0 (slope ≈ 1), smoothly saturates extreme logits to prevent FP8/bf16 loss spikes.', 0, -3.38, 19, C.M, SP.SERIF, 'middle', root);
    }

    function drawNorMuonCWD(ease) {
      head.textContent = normuonOn
        ? 'NorMuon (per-row RMS norm)  +  Cautious WD (u·w ≥ 0)'
        : 'Plain Muon + Unconditional Weight Decay (fights gradients!)';
      sub.textContent = normuonOn ? 'Records #41 & #43 ON' : 'Baseline (OFF)';

      // Left panel: NorMuon per-neuron update energy
      SP.rect(P, -6.55, 2.55, 6.2, 5.2, {rx: 0.1, fill: '#0a1017', stroke: C.B, 'stroke-width': 0.026}, root);
      P.text('Per-Neuron Update RMS (NorMuon)', -3.45, 2.15, 19, C.B, SP.SERIF, 'middle', root);
      const rawRMS = [2.15, 0.38, 1.72, 0.45, 0.62, 1.35];
      const avgRMS = Math.sqrt(rawRMS.reduce((a, b) => a + b * b, 0) / rawRMS.length);
      rawRMS.forEach((v, i) => {
        const cur = normuonOn ? SP.mix(v, avgRMS, ease) : v;
        const y = 1.35 - i * 0.66;
        const bw = (cur / 2.3) * 3.8;
        const col = normuonOn ? C.T : (v > 1.5 ? C.R : v < 0.55 ? C.O : C.B);
        const g = P.el('g', {}, root);
        g.dataset.tip = `Neuron row ${i}: raw RMS=${v.toFixed(2)} → ${normuonOn ? 'NorMuon normalized=' + avgRMS.toFixed(2) + ' (total ||O||_F preserved!)' : 'unbalanced'}`;
        P.text(`r${i}`, -6.2, y, 17, C.M, SP.MONO, 'start', g);
        SP.rect(P, -5.55, y + 0.18, 3.8, 0.36, {rx: 0.04, fill: '#151b24'}, g);
        SP.rect(P, -5.55, y + 0.18, bw, 0.36, {rx: 0.04, fill: col}, g);
        P.text(cur.toFixed(2), -1.55, y, 16, col, SP.MONO, 'start', g);
      });
      P.text('v_buf.lerp_(O².mean(-1)) · preserves ||O||_F', -3.45, -2.3, 15, C.M, SP.MONO, 'middle', root);

      // Right panel: Cautious Weight Decay sign mask
      SP.rect(P, 0.35, 2.55, 6.2, 5.2, {rx: 0.1, fill: '#0b1411', stroke: C.G, 'stroke-width': 0.026}, root);
      P.text('Cautious Weight Decay (u · w ≥ 0)', 3.45, 2.15, 19, C.G, SP.SERIF, 'middle', root);
      const weights = [
        {id: 'w0', w: +0.8, u: +0.3},
        {id: 'w1', w: +0.6, u: -0.4},
        {id: 'w2', w: -0.9, u: -0.2},
        {id: 'w3', w: -0.5, u: +0.5},
        {id: 'w4', w: +0.4, u: +0.6},
        {id: 'w5', w: -0.7, u: +0.3},
      ];
      weights.forEach((p, i) => {
        const y = 1.35 - i * 0.66;
        const agree = p.w * p.u >= 0;
        const decayApplied = !normuonOn || agree;
        const col = agree ? C.G : normuonOn ? C.Y : C.R;
        const badge = agree ? 'DECAY ✓' : normuonOn ? 'MASKED 0' : 'FIGHTS ✗';
        const g = P.el('g', {}, root);
        g.dataset.tip = `${p.id}: param=${p.w > 0 ? '+' : ''}${p.w}, update=${p.u > 0 ? '+' : ''}${p.u} → u·w ${agree ? '≥ 0 (aligned: apply WD)' : '< 0 (' + (normuonOn ? 'CWD masks WD to 0!' : 'standard WD opposes gradient!') + ')'}`;
        P.text(`${p.id}  w:${p.w > 0 ? '+' : ''}${p.w}  u:${p.u > 0 ? '+' : ''}${p.u}`, 0.65, y, 16, C.W, SP.MONO, 'start', g);
        SP.rect(P, 4.45, y + 0.2, 1.82, 0.4, {
          rx: 0.06, fill: decayApplied && !agree ? '#2f1015' : agree ? '#0e281d' : '#262309',
          stroke: col, 'stroke-width': 0.022,
        }, g);
        P.text(badge, 5.36, y, 15, col, SP.MONO, 'middle', g);
      });
      P.text('Only decay weights moving toward 0!', 3.45, -2.3, 15, C.M, SP.MONO, 'middle', root);

      P.text('Toggle "NorMuon + CWD: ON / OFF" below to compare balanced neuron updates & masked decay.', 0, -3.38, 19, C.D, SP.SERIF, 'middle', root);
    }

    function render(animate) {
      const paint = t => {
        const ease = SP.smooth(t);
        while (root.firstChild) root.removeChild(root.firstChild);
        if (beat === 1) drawPolar(ease);
        else if (beat === 2) drawSoftcap(ease);
        else drawNorMuonCWD(ease);
      };
      if (animate) P.tween(280, paint);
      else paint(1);
    }

    const kBtn = el('button', null, 'Iter k = 5');
    kBtn.type = 'button';
    kBtn.addEventListener('click', () => {
      iterK = (iterK + 1) % 6;
      kBtn.textContent = 'Iter k = ' + iterK;
      beat = 1; P.press(1);
      render(true);
    });
    const capBtn = el('button', null, 'SoftCap: 15');
    capBtn.type = 'button';
    capBtn.addEventListener('click', () => {
      capTight = !capTight;
      capBtn.textContent = capTight ? 'SoftCap: 15' : 'SoftCap: 30';
      beat = 2; P.press(2);
      render(true);
    });
    const nmBtn = el('button', null, 'NorMuon + CWD: ON');
    nmBtn.type = 'button';
    nmBtn.addEventListener('click', () => {
      normuonOn = !normuonOn;
      nmBtn.textContent = normuonOn ? 'NorMuon + CWD: ON' : 'NorMuon + CWD: OFF';
      beat = 3; P.press(3);
      render(true);
    });
    P.bar.append(kBtn, capBtn, nmBtn);

    P.svg.addEventListener('pointermove', e => {
      const h = e.target.closest && e.target.closest('[data-tip]');
      if (h) P.say('<em>' + esc(h.dataset.tip) + '</em>');
    });

    P.press(1);
    render(false);
    return P.box;
  };
})();
