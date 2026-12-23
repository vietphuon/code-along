// ---------- Track 3 Optimizer Arena & Track 2 (350M) interactive SVG panels ----------
(() => {
  const C = {
    B: '#58C4DD', T: '#5CD0B3', G: '#83C167', Y: '#FFFF00',
    O: '#F0AC5F', R: '#FC6255', P: '#9A72AC',
    W: '#F0F0F0', M: '#BBBBBB', D: '#888888', K: '#2A303A',
  };

  // Real Record #46 (2026-06-19_cwd_rowfloor_tailema) n=8 validation means (val_ema)
  const REC46 = [
    {step: 2680, losses: [3.27858, 3.27853, 3.27840, 3.28070, 3.27995, 3.27871, 3.27772, 3.27894]},
    {step: 2685, losses: [3.27825, 3.27823, 3.27806, 3.28039, 3.27964, 3.27840, 3.27742, 3.27865]},
    {step: 2690, losses: [3.27795, 3.27791, 3.27776, 3.28008, 3.27935, 3.27810, 3.27713, 3.27835]},
    {step: 2695, losses: [3.27769, 3.27765, 3.27749, 3.27979, 3.27907, 3.27783, 3.27686, 3.27806]},
    {step: 2700, losses: [3.27741, 3.27739, 3.27723, 3.27953, 3.27877, 3.27756, 3.27658, 3.27783]},
  ];

  // Safe numeric helpers (never NaN / negative SVG dims)
  const safeW = v => Math.max(0, Number.isFinite(v) ? v : 0);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  LIVE['v14_track3_arena'] = () => {
    let beat = 1;
    let stepIdx = 2;    // default: 2690 (first passing step in #46!)
    let seedN = 8;      // 4, 6, 8, 16
    let cuBudget = 938; // Fang's verified Colab Ultra CU balance

    const P = stepPanel(
      ['Stat-Sig Gate', 'Lever Stack', 'CU Budget'],
      'Click buttons below to scrub Record #46 steps, seed count n, or monthly Colab A100 CU.',
      k => { beat = k; render(true); }
    );
    const strip = SP.strip(P, [
      ['124M · 524K B', 'data'],
      ['(3.28−μ)·√n', 'recipe'],
      ['Non-SOAP levers', 'learned'],
      ['n=8 Certified PR', 'target'],
    ], '(3.28−μ)·√n');
    strip.note('Track 3 #36, #44, #45, #46');

    const root = P.group();
    const head = P.text('', -6.7, 3.45, 27, C.W, SP.MONO, 'start');
    const sub = P.text('', 6.7, 3.45, 20, C.D, SP.MONO, 'end');

    function drawStatSig(ease) {
      const rec = REC46[stepIdx];
      const used = rec.losses.slice(0, Math.min(seedN, rec.losses.length));
      const mean = used.reduce((a, b) => a + b, 0) / used.length;
      const zVal = (3.28 - mean) * Math.sqrt(seedN);
      const passed = zVal >= 0.004;

      head.textContent = `Step ${rec.step} (n=${seedN}):  (3.28 − ${mean.toFixed(5)})·√${seedN} = ${zVal.toFixed(5)}`;
      sub.textContent = passed ? 'PASS ≥ 0.004 ✓' : 'FAIL < 0.004 ✗';
      sub.setAttribute('fill', passed ? C.G : C.R);

      // Loss axis plot: [3.2760, 3.2815]
      const x0 = -5.9, x1 = 5.9, lo = 3.2760, hi = 3.2815;
      const sx = v => x0 + ((clamp(v, lo, hi) - lo) / (hi - lo)) * (x1 - x0);

      SP.rect(P, x0, 2.55, x1 - x0, 3.45, {rx: 0.08, fill: '#080c12', stroke: C.K, 'stroke-width': 0.022}, root);

      // Target 3.28 line
      const tx = sx(3.28);
      P.el('line', {x1: tx, y1: -2.55, x2: tx, y2: 0.9, stroke: C.Y, 'stroke-width': 0.028, 'stroke-dasharray': '0.12 0.08'}, root);
      P.text('target 3.28', tx, 2.75, 16, C.Y, SP.MONO, 'middle', root);

      // Required mean threshold: 3.28 - 0.004/sqrt(n)
      const req = 3.28 - 0.004 / Math.sqrt(seedN);
      const rx = sx(req);
      P.el('line', {x1: rx, y1: -2.55, x2: rx, y2: 0.9, stroke: C.G, 'stroke-width': 0.024, 'stroke-dasharray': '0.07 0.06'}, root);
      P.text(`req ≤ ${req.toFixed(4)}`, rx, 2.75, 15, C.G, SP.MONO, 'middle', root);

      // Green pass zone shading
      SP.rect(P, x0, 2.55, safeW(rx - x0), 3.45, {fill: '#0e281d', opacity: 0.45}, root);

      // Tick labels
      [3.276, 3.277, 3.278, 3.279, 3.280, 3.281].forEach(v => {
        const px = sx(v);
        P.el('line', {x1: px, y1: 0.9, x2: px, y2: 1.0, stroke: C.D, 'stroke-width': 0.018}, root);
        P.text(v.toFixed(3), px, -1.2, 15, C.M, SP.MONO, 'middle', root);
      });

      // Individual seed dots (Record #46 seeds 0..7)
      rec.losses.forEach((lv, i) => {
        const active = i < seedN;
        const y = 2.08 - i * 0.36;
        const cx = SP.mix(sx(3.2785), sx(lv), ease);
        const col = active ? (lv < 3.28 ? C.T : C.O) : '#444b55';
        const g = P.el('g', {}, root);
        g.dataset.tip = `Seed ${i} @ step ${rec.step}: val_ema = ${lv.toFixed(5)} (${active ? 'included' : 'excluded for n=' + seedN})`;
        P.text(`s${i}`, x0 - 0.22, y, 14, active ? C.M : '#555', SP.MONO, 'end', g);
        P.el('circle', {cx, cy: -y, r: active ? 0.095 : 0.065, fill: col, stroke: '#000', 'stroke-width': 0.018, opacity: active ? 1 : 0.45}, g);
      });

      // Sample mean diamond marker
      const mx = SP.mix(tx, sx(mean), ease);
      P.el('line', {x1: mx, y1: -2.42, x2: mx, y2: 0.85, stroke: passed ? C.G : C.R, 'stroke-width': 0.04}, root);
      P.text(`mean ${mean.toFixed(5)}`, mx, 2.25, 16, passed ? C.G : C.R, SP.MONO, mean > 3.279 ? 'end' : 'start', root);

      // Z-gate progress bar at bottom
      const bx = -5.9, bw = 11.8, by = -1.95;
      SP.rect(P, bx, by + 0.26, bw, 0.42, {rx: 0.06, fill: '#151b24', stroke: C.K, 'stroke-width': 0.02}, root);
      const frac = clamp(zVal / 0.008, 0, 1);
      SP.rect(P, bx, by + 0.26, safeW(bw * frac * ease), 0.42, {rx: 0.06, fill: passed ? C.G : C.R}, root);
      const gx = bx + bw * 0.5; // 0.004 is half of 0.008 scale
      P.el('line', {x1: gx, y1: -(by + 0.34), x2: gx, y2: -(by - 0.26), stroke: C.Y, 'stroke-width': 0.032}, root);
      P.text('0.004 stat-sig gate (p < 0.001, σ = 0.0013)', gx, by - 0.45, 16, C.Y, SP.MONO, 'middle', root);

      const note = seedN > rec.losses.length
        ? `Note: doubling n from 8 → 16 tightens req margin from 0.00141 to 0.00100 (real #46 only ran 8 seeds).`
        : `Record #46 formal stop: step 2685 fails (0.00387 < 0.004); step 2690 clears (0.00473 ≥ 0.004)!`;
      P.text(note, 0, -3.28, 17, C.M, SP.SERIF, 'middle', root);
    }

    function drawLevers(ease) {
      head.textContent = 'Track 3 Step-Count Waterfall: Non-SOAP vs SOAP #46';
      sub.textContent = 'Locked 124M · 524,288 batch';
      sub.setAttribute('fill', C.D);

      const bars = [
        {label: '#36 Tuned Muon', steps: 3250, col: C.B, note: 'Official baseline · ~2.6s/step'},
        {label: '+ Aux-β2 split', steps: 3205, col: C.T, note: 'gains .99 / bias .997 · ~0% overhead'},
        {label: '+ RowFloor (ρ=1)', steps: 3187, col: C.T, note: 'Per-row u/w floor · survives radius pin'},
        {label: '+ Post-pin CWD', steps: 3168, col: C.T, note: 'CWD=0.025 after rescale · shape lever'},
        {label: '+ Tail-EMA λ=.6', steps: 3126, col: C.G, note: 'Eval-only blend · ≈−42 steps free!'},
        {label: '#46 SOAP-Muon', steps: 2690, col: C.O, note: 'Exact eigh · ~5.8s/step on 1×A100'},
        {label: '#438 Open PR', steps: 2255, col: C.P, note: '8×H200 K-FAC+SOAP (n=16)'},
      ];

      const x0 = -3.4, maxW = 8.4, minS = 2000, maxS = 3400;
      const sw = s => safeW(((s - minS) / (maxS - minS)) * maxW);

      bars.forEach((b, i) => {
        const y = 2.35 - i * 0.72;
        const w = sw(b.steps) * ease;
        const g = P.el('g', {}, root);
        g.dataset.tip = `${b.label}: ${b.steps} steps  |  ${b.note}`;
        P.text(b.label, x0 - 0.25, y, 16, C.W, SP.MONO, 'end', g);
        SP.rect(P, x0, y + 0.22, maxW, 0.44, {rx: 0.05, fill: '#121821'}, g);
        SP.rect(P, x0, y + 0.22, w, 0.44, {rx: 0.05, fill: b.col}, g);
        P.text(`${b.steps}`, x0 + w + 0.16, y, 16, b.col, SP.MONO, 'start', g);
      });

      // Reference dashed line at 2930 (best open non-SOAP MuonH PR #411)
      const x411 = x0 + sw(2930);
      P.el('line', {x1: x411, y1: -2.6, x2: x411, y2: 2.35, stroke: C.Y, 'stroke-width': 0.022, 'stroke-dasharray': '0.1 0.08'}, root);
      P.text('PR #411 MuonH (2,930)', x411, 2.74, 15, C.Y, SP.MONO, 'middle', root);

      P.text('Stacking zero-eigh levers (Aux-β2 + RowFloor + CWD + Tail-EMA) cuts ~124 steps at ~2.6s/step.', 0, -3.28, 17, C.M, SP.SERIF, 'middle', root);
    }

    function drawBudget(ease) {
      head.textContent = `1× Colab A100 Budget Planner:  ${cuBudget} CU / month`;
      sub.textContent = '1,400-step proxy vs full certified PR';
      sub.setAttribute('fill', C.D);

      const lanes = [
        {name: 'Clean Muon / MuonH', cuSeed: 23, cuProxy: 11, col: C.G, target: '< 2,930 steps'},
        {name: 'Pure AdamW / AdamH', cuSeed: 37, cuProxy: 18, col: C.B, target: '< 4,760 steps'},
        {name: 'SOAP-Muon (eigh)', cuSeed: 50, cuProxy: 24, col: C.R, target: '2,690 (needs H200)'},
      ];

      lanes.forEach((ln, i) => {
        const top = 2.4 - i * 1.65;
        const proxies = Math.floor(cuBudget / ln.cuProxy);
        const seeds = Math.floor(cuBudget / ln.cuSeed);
        const prs = Math.floor(seeds / 8);

        SP.rect(P, -6.4, top, 12.8, 1.38, {rx: 0.09, fill: '#0a1017', stroke: ln.col, 'stroke-width': 0.025}, root);
        P.text(ln.name, -6.05, top - 0.34, 20, ln.col, SP.SERIF, 'start', root);
        P.text(ln.target, 6.05, top - 0.34, 15, C.M, SP.MONO, 'end', root);

        const maxSeeds = 45;
        const bx = -6.05, bw = 7.4;
        SP.rect(P, bx, top - 0.72, bw, 0.34, {rx: 0.05, fill: '#151b24'}, root);
        const sw = safeW(Math.min(1, seeds / maxSeeds) * bw * ease);
        SP.rect(P, bx, top - 0.72, sw, 0.34, {rx: 0.05, fill: ln.col}, root);

        const g = P.el('g', {}, root);
        g.dataset.tip = `${ln.name}: ~${ln.cuSeed} CU/full seed, ~${ln.cuProxy} CU/half-horizon screen → ${prs} complete n=8 PRs/mo`;
        SP.rect(P, bx, top - 0.65, bw, 0.5, {fill: 'transparent'}, g);
        P.text(`${seeds} full seeds  ·  ${proxies} proxy screens  ·  ${prs} n=8 PRs`, 1.65, top - 0.89, 15, C.W, SP.MONO, 'start', root);
      });

      P.text('Rule of thumb: screen non-lr/wd knobs at half-horizon (~1,400 steps), then certify winner with n=8 seeds.', 0, -3.28, 17, C.T, SP.SERIF, 'middle', root);
    }

    function render(animate) {
      const paint = t => {
        const ease = SP.smooth(t);
        while (root.firstChild) root.removeChild(root.firstChild);
        if (beat === 1) drawStatSig(ease);
        else if (beat === 2) drawLevers(ease);
        else drawBudget(ease);
      };
      if (animate) P.tween(260, paint);
      else paint(1);
    }

    const sBtn = el('button', null, 'Step: 2690');
    sBtn.type = 'button';
    sBtn.addEventListener('click', () => {
      stepIdx = (stepIdx + 1) % REC46.length;
      sBtn.textContent = 'Step: ' + REC46[stepIdx].step;
      beat = 1; P.press(1);
      render(true);
    });
    const nOpts = [4, 6, 8, 16];
    let nIdx = 2;
    const nBtn = el('button', null, 'Seeds n = 8');
    nBtn.type = 'button';
    nBtn.addEventListener('click', () => {
      nIdx = (nIdx + 1) % nOpts.length;
      seedN = nOpts[nIdx];
      nBtn.textContent = 'Seeds n = ' + seedN;
      beat = 1; P.press(1);
      render(true);
    });
    const cuOpts = [250, 500, 938];
    let cuIdx = 2;
    const cuBtn = el('button', null, 'Budget: 938 CU');
    cuBtn.type = 'button';
    cuBtn.addEventListener('click', () => {
      cuIdx = (cuIdx + 1) % cuOpts.length;
      cuBudget = cuOpts[cuIdx];
      cuBtn.textContent = 'Budget: ' + cuBudget + ' CU';
      beat = 3; P.press(3);
      render(true);
    });
    P.bar.append(sBtn, nBtn, cuBtn);

    P.svg.addEventListener('pointermove', e => {
      const h = e.target.closest && e.target.closest('[data-tip]');
      if (h) P.say('<em>' + esc(h.dataset.tip) + '</em>');
    });

    P.press(1);
    render(false);
    return P.box;
  };

  LIVE['v14_soap_pareto'] = () => {
    let beat = 1;
    const lambdas = [0.0, 0.3, 0.6, 1.0];
    let lamIdx = 2; // default λ = 0.6 (Record #45/#46)
    let postPin = true;
    let onlySweet = false;

    const P = stepPanel(
      ['Tail-EMA Readout', 'Post-Pin CWD', 'SOAP Pareto'],
      'Explore why partial Tail-EMA (λ=0.6) beats raw & full SWA, and why exact eigh breaks 1×A100 budgets.',
      k => { beat = k; render(true); }
    );
    const strip = SP.strip(P, [
      ['Raw traj w_t', 'data'],
      ['Tail-EMA τ=150', 'recipe'],
      ['RowFloor+CWD', 'learned'],
      ['Pareto Sweet Spot', 'target'],
    ], 'Tail-EMA τ=150');
    strip.note('Records #44–#46 & PR #438');

    const root = P.group();
    const head = P.text('', -6.7, 3.45, 27, C.W, SP.MONO, 'start');
    const sub = P.text('', 6.7, 3.45, 20, C.D, SP.MONO, 'end');

    function drawTailEMA(ease) {
      const lam = lambdas[lamIdx];
      head.textContent = `Tail-EMA Eval Readout:  w_eval = ${(1 - lam).toFixed(1)}·w + ${lam.toFixed(1)}·EMA (τ=150)`;
      sub.textContent = lam === 0.6 ? 'Record #46 optimal (≈−42 steps)' : lam === 0 ? 'Raw noisy weights' : lam === 1 ? 'Full SWA (lags!)' : 'Partial blend';
      sub.setAttribute('fill', lam === 0.6 ? C.G : lam === 1 ? C.O : C.D);

      const x0 = -5.7, x1 = 5.7, y0 = -2.25, y1 = 2.35;
      SP.rect(P, x0, y1, x1 - x0, y1 - y0, {fill: '#080c12', stroke: C.K, 'stroke-width': 0.022}, root);

      // Deterministic descending noisy loss curve over tail steps 2400..2750
      const T = 36;
      const raw = [], ema = [], blend = [];
      let eVal = 0;
      for (let i = 0; i <= T; i++) {
        const s = 2400 + i * 10;
        const base = 3.310 - 0.036 * (i / T);
        const osc = 0.0042 * Math.sin(i * 1.15) + 0.0018 * Math.cos(i * 2.3);
        const r = base + osc;
        if (i === 0) eVal = r;
        else eVal = eVal + (r - eVal) / 6.5; // τ scaled to plot step
        // Slight lag penalty modeled in loss space for visualization
        const b = base + (1 - lam) * osc + lam * 0.0012 * (lam > 0.75 ? 4.5 : -1.2);
        raw.push([s, r]);
        ema.push([s, eVal + 0.0035]);
        blend.push([s, b - 0.0012 * Math.sin(lam * Math.PI * 0.7)]);
      }

      const sx = s => x0 + ((s - 2400) / 360) * (x1 - x0);
      const sy = v => y0 + ((clamp(v, 3.268, 3.318) - 3.268) / 0.050) * (y1 - y0);

      // 3.28 target line
      P.el('line', {x1: x0, y1: -sy(3.28), x2: x1, y2: -sy(3.28), stroke: C.Y, 'stroke-width': 0.022, 'stroke-dasharray': '0.11 0.07'}, root);
      P.text('target 3.28', x0 + 0.14, sy(3.28) + 0.18, 15, C.Y, SP.MONO, 'start', root);

      const toPts = arr => arr.map(([s, v], idx) => {
        const vv = SP.mix(raw[idx][1], v, ease);
        return `${sx(s).toFixed(3)},${(-sy(vv)).toFixed(3)}`;
      }).join(' ');

      P.el('polyline', {points: toPts(raw), fill: 'none', stroke: C.R, 'stroke-width': 0.026, opacity: 0.7}, root);
      P.el('polyline', {points: toPts(ema), fill: 'none', stroke: C.O, 'stroke-width': 0.026, opacity: 0.65, 'stroke-dasharray': '0.09 0.06'}, root);
      P.el('polyline', {points: toPts(blend), fill: 'none', stroke: C.G, 'stroke-width': 0.048}, root);

      P.text('Raw w_t (cross-valley noise)', -5.3, 2.05, 15, C.R, SP.MONO, 'start', root);
      P.text('Full EMA λ=1.0 (lags descent)', -5.3, 1.7, 15, C.O, SP.MONO, 'start', root);
      P.text(`Selected blend λ=${lam.toFixed(1)} (embed skipped)`, -5.3, 1.35, 15, C.G, SP.MONO, 'start', root);

      P.text('Partial blending cancels late oscillation while tracking the downward slope; token embed stays raw.', 0, -3.28, 17, C.M, SP.SERIF, 'middle', root);
    }

    function drawPostPin(ease) {
      head.textContent = postPin
        ? 'POST-pin CWD + RowFloor: Shape Survives Radius Pin ✓'
        : 'PRE-pin CWD / Scalar Scaling: Radius Pin Erases It ✗';
      sub.textContent = postPin ? 'Record #46 ordering' : 'Naive ordering (broken)';
      sub.setAttribute('fill', postPin ? C.G : C.R);

      const stages = postPin
        ? ['1. NS5 Update', '2. RowFloor', '3. Radius Pin', '4. CWD (POST)']
        : ['1. NS5 Update', '2. CWD (PRE)', '3. Radius Pin', '4. Net Result'];
      const cols = [C.B, postPin ? C.T : C.O, C.Y, postPin ? C.G : C.R];
      const vals = [
        [0.9, 0.3, 0.85, 0.45],
        postPin ? [0.9, 0.72, 0.85, 0.72] : [0.76, 0.3, 0.72, 0.45],
        postPin ? [0.82, 0.65, 0.77, 0.65] : [0.89, 0.35, 0.84, 0.52],
        postPin ? [0.78, 0.65, 0.73, 0.62] : [0.89, 0.35, 0.84, 0.52],
      ];

      stages.forEach((st, ci) => {
        const cx = -5.0 + ci * 3.32;
        SP.rect(P, cx - 1.3, 2.3, 2.6, 4.1, {rx: 0.08, fill: '#0a1017', stroke: cols[ci], 'stroke-width': 0.025}, root);
        P.text(st, cx, 1.92, 16, cols[ci], SP.MONO, 'middle', root);

        vals[ci].forEach((v, ri) => {
          const y = 1.05 - ri * 0.72;
          const bw = safeW(SP.mix(0.4, v, ease) * 1.9);
          const g = P.el('g', {}, root);
          g.dataset.tip = `${st} · row ${ri}: relative norm = ${v.toFixed(2)}`;
          P.text(`r${ri}`, cx - 1.12, y, 14, C.M, SP.MONO, 'start', g);
          SP.rect(P, cx - 0.82, y + 0.16, 1.9, 0.32, {rx: 0.04, fill: '#151b24'}, g);
          SP.rect(P, cx - 0.82, y + 0.16, bw, 0.32, {rx: 0.04, fill: cols[ci]}, g);
        });
        if (ci < 3) P.text('→', cx + 1.66, 0.2, 26, C.D, SP.MONO, 'middle', root);
      });

      const msg = postPin
        ? 'Applying CWD (m = 1[u·p > 0]) AFTER rescale_to_radius preserves anisotropic coordinate shrinkage.'
        : 'Applying isotropic WD or PRE-pin shrinkage gets scaled right back up by rescale_to_radius!';
      P.text(msg, 0, -2.95, 17, postPin ? C.G : C.R, SP.SERIF, 'middle', root);
    }

    function drawPareto(ease) {
      head.textContent = 'Steps vs 1×A100 Cost (n=8 Certified PR)';
      sub.textContent = onlySweet ? 'Showing 1×A100 sweet spot' : 'All Track 3 families';
      sub.setAttribute('fill', C.D);

      const x0 = -5.6, x1 = 5.6, y0 = -2.25, y1 = 2.35;
      SP.rect(P, x0, y1, x1 - x0, y1 - y0, {fill: '#080c12', stroke: C.K, 'stroke-width': 0.022}, root);

      // Sweet-spot region: CU <= 260
      const sx = s => x0 + ((clamp(s, 2100, 5800) - 2100) / 3700) * (x1 - x0);
      const sy = c => y0 + (clamp(c, 0, 520) / 520) * (y1 - y0);

      SP.rect(P, x0, sy(260), x1 - x0, safeW(sy(260) - y0), {fill: '#0d2219', opacity: 0.5}, root);
      P.text('1×A100 Viable Zone (≤ 260 CU / n=8 PR)', x1 - 0.16, sy(260) - 0.22, 15, C.G, SP.MONO, 'end', root);

      [2500, 3000, 3500, 4500, 5500].forEach(s => {
        P.text(`${s}`, sx(s), y0 - 0.26, 15, C.M, SP.MONO, 'middle', root);
      });
      P.text('Steps to 3.28 (lower = better)', 0, y0 - 0.62, 16, C.M, SP.SERIF, 'middle', root);
      [100, 200, 350, 500].forEach(c => {
        P.text(`${c}`, x0 - 0.18, sy(c), 15, C.M, SP.MONO, 'end', root);
      });

      const pts = [
        {name: '#2 Adam', s: 5625, cu: 290, col: C.B, sweet: false},
        {name: '#4 AdamH', s: 4875, cu: 265, col: C.B, sweet: true},
        {name: '#36 Muon', s: 3250, cu: 184, col: C.T, sweet: true},
        {name: '#411 MuonH', s: 2930, cu: 176, col: C.G, sweet: true},
        {name: '#44 SOAP-f1', s: 2750, cu: 410, col: C.O, sweet: false},
        {name: '#46 SOAP+', s: 2690, cu: 400, col: C.R, sweet: false},
        {name: '#438 H200', s: 2255, cu: 495, col: C.P, sweet: false},
      ];

      pts.forEach(pt => {
        if (onlySweet && !pt.sweet) return;
        const cx = sx(pt.s), cy = sy(SP.mix(0, pt.cu, ease));
        const g = P.el('g', {}, root);
        g.dataset.tip = `${pt.name}: ${pt.s} steps  |  ~${pt.cu} CU for n=8 PR on 1×A100`;
        P.el('circle', {cx, cy: -cy, r: pt.sweet ? 0.14 : 0.12, fill: pt.col, stroke: '#000', 'stroke-width': 0.025}, g);
        const anchor = pt.s > 4800 ? 'end' : 'start';
        const dx = anchor === 'end' ? -0.22 : 0.22;
        P.text(pt.name, cx + dx, cy + 0.02, 15, pt.col, SP.MONO, anchor, g);
      });

      P.text('Exact-eigh SOAP wins step count but ~2.5× step time on world_size=1 pushes n=8 above 400 CU.', 0, -3.28, 17, C.M, SP.SERIF, 'middle', root);
    }

    function render(animate) {
      const paint = t => {
        const ease = SP.smooth(t);
        while (root.firstChild) root.removeChild(root.firstChild);
        if (beat === 1) drawTailEMA(ease);
        else if (beat === 2) drawPostPin(ease);
        else drawPareto(ease);
      };
      if (animate) P.tween(260, paint);
      else paint(1);
    }

    const lamBtn = el('button', null, 'EMA λ = 0.6');
    lamBtn.type = 'button';
    lamBtn.addEventListener('click', () => {
      lamIdx = (lamIdx + 1) % lambdas.length;
      lamBtn.textContent = 'EMA λ = ' + lambdas[lamIdx].toFixed(1);
      beat = 1; P.press(1);
      render(true);
    });
    const pinBtn = el('button', null, 'CWD: POST-pin');
    pinBtn.type = 'button';
    pinBtn.addEventListener('click', () => {
      postPin = !postPin;
      pinBtn.textContent = postPin ? 'CWD: POST-pin' : 'CWD: PRE-pin';
      beat = 2; P.press(2);
      render(true);
    });
    const swBtn = el('button', null, 'Filter: All');
    swBtn.type = 'button';
    swBtn.addEventListener('click', () => {
      onlySweet = !onlySweet;
      swBtn.textContent = onlySweet ? 'Filter: 1×A100' : 'Filter: All';
      beat = 3; P.press(3);
      render(true);
    });
    P.bar.append(lamBtn, pinBtn, swBtn);

    P.svg.addEventListener('pointermove', e => {
      const h = e.target.closest && e.target.closest('[data-tip]');
      if (h) P.say('<em>' + esc(h.dataset.tip) + '</em>');
    });

    P.press(1);
    render(false);
    return P.box;
  };
})();
