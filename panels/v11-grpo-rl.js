// ---------- Lesson 10 (Part D) interactive SVG lab: Group Rollouts, Zero-Reward, DAPO Length Bias & RLHF Reward Hacking ----------
(() => {
  const C = {
    B: '#58C4DD', T: '#5CD0B3', G: '#83C167', Y: '#FFFF00',
    O: '#F0AC5F', R: '#FC6255', P: '#9A72AC',
    W: '#F0F0F0', M: '#BBBBBB', D: '#888888', K: '#2A303A',
  };
  const safeW = v => Math.max(0, Number.isFinite(v) ? v : 0);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  const PRESETS = [
    {name: 'Mixed 4/8', r: [1, 0, 1, 0, 0, 1, 1, 0]},
    {name: 'Sparse 1/8', r: [0, 0, 0, 0, 1, 0, 0, 0]},
    {name: 'All 0 (collapse)', r: [0, 0, 0, 0, 0, 0, 0, 0]},
    {name: 'All 1 (collapse)', r: [1, 1, 1, 1, 1, 1, 1, 1]},
  ];

  LIVE['v11_grpo_rl'] = () => {
    let beat = 1;
    let rewards = [1, 0, 1, 0, 0, 1, 1, 0];
    let presetIdx = 0;
    let lenRatio = 6; // long = 60 tok, short = 10 tok -> 6x
    let klBeta = 0.04; // 0.00 -> severe reward hacking, 0.15 -> safe

    const P = stepPanel(
      ['Group Advantage & 0-Rew', 'DAPO Length Bias', 'RLHF Reward Hacking'],
      'Click any rollout bar to toggle reward 0/1, scrub verbosity ratio, or tune the KL penalty β.',
      k => { beat = k; render(true); }
    );
    const strip = SP.strip(P, [
      ['G rollouts', 'data'],
      ['A = r − μ (no /σ)', 'recipe'],
      ['DAPO / num_valid', 'learned'],
      ['KL & proxy limit', 'target'],
    ], 'A = r − μ (no /σ)');
    strip.note('scripts/chat_rl.py ("GRPO")');

    const root = P.group();
    const head = P.text('', -6.7, 3.45, 26, C.W, SP.MONO, 'start');
    const sub = P.text('', 6.7, 3.45, 19, C.D, SP.MONO, 'end');

    function drawAdvantage(ease) {
      const G = rewards.length;
      const mu = rewards.reduce((a, b) => a + b, 0) / G;
      const variance = rewards.reduce((a, r) => a + (r - mu) * (r - mu), 0) / G;
      const sigma = Math.sqrt(variance);
      const collapsed = sigma < 1e-6;

      head.textContent = `Group Rollouts (G=${G}):  μ = ${mu.toFixed(3)},  σ = ${sigma.toFixed(3)}`;
      sub.textContent = collapsed ? 'ZERO-REWARD COLLAPSE! ∇ = 0' : 'Click any bar to toggle r∈{0,1}';
      sub.setAttribute('fill', collapsed ? C.R : C.G);

      // Left axis box for r - mu (NanoChat) vs right comparison for z-score (r-mu)/sigma
      SP.rect(P, -6.55, 2.65, 13.1, 4.7, {rx: 0.09, fill: '#080c12', stroke: collapsed ? C.R : C.K, 'stroke-width': collapsed ? 0.035 : 0.022}, root);
      P.el('line', {x1: -6.2, y1: -0.2, x2: 6.2, y2: -0.2, stroke: C.D, 'stroke-width': 0.02}, root);
      P.text('0', -6.38, 0.2, 13, C.D, SP.MONO, 'end', root);

      // Bars for each rollout i=0..7
      const colW = 1.48;
      rewards.forEach((r, i) => {
        const cx = -5.2 + i * colW;
        const adv = r - mu; // NanoChat centered advantage (NO / sigma)
        const z = collapsed ? 0 : adv / (sigma + 1e-4);
        const hAdv = Math.abs(adv) * 1.95 * ease;
        const hZ = clamp(Math.abs(z), 0, 2.8) * 0.72 * ease;

        const g = P.el('g', {}, root);
        g.style.cursor = 'pointer';
        g.dataset.tip = `Rollout #${i}: r=${r}  |  NanoChat (r−μ)=${adv >= 0 ? '+' : ''}${adv.toFixed(2)}  |  z-score=${z >= 0 ? '+' : ''}${z.toFixed(2)}  (click to flip)`;
        g.addEventListener('click', () => {
          rewards[i] = rewards[i] === 1 ? 0 : 1;
          render(false);
        });

        // NanoChat bar (solid green/red)
        const baseCol = collapsed ? C.D : (r === 1 ? C.G : C.R);
        if (adv >= 0) {
          SP.rect(P, cx - 0.42, 0.2 + hAdv, 0.38, safeW(hAdv), {rx: 0.04, fill: baseCol}, g);
        } else {
          SP.rect(P, cx - 0.42, 0.2, 0.38, safeW(hAdv), {rx: 0.04, fill: baseCol}, g);
        }

        // z-score bar (outline yellow/blue)
        const zCol = collapsed ? C.D : (z >= 0 ? C.Y : C.B);
        if (z >= 0) {
          SP.rect(P, cx + 0.04, 0.2 + hZ, 0.34, safeW(hZ), {rx: 0.04, fill: '#121821', stroke: zCol, 'stroke-width': 0.025}, g);
        } else {
          SP.rect(P, cx + 0.04, 0.2, 0.34, safeW(hZ), {rx: 0.04, fill: '#121821', stroke: zCol, 'stroke-width': 0.025}, g);
        }

        // Hit box & labels
        SP.rect(P, cx - 0.56, 2.35, 1.12, 4.1, {fill: 'transparent'}, g);
        P.text(`r=${r}`, cx, 2.35, 14, r === 1 ? C.G : C.R, SP.MONO, 'middle', g);
        P.text(`#${i}`, cx, -1.78, 13, C.M, SP.MONO, 'middle', g);
      });

      // Legend
      SP.rect(P, -6.15, -2.35, 0.28, 0.16, {fill: C.G}, root);
      P.text('NanoChat A = r − μ (no /σ)', -5.75, -2.43, 14, C.G, SP.MONO, 'start', root);
      SP.rect(P, -1.35, -2.35, 0.28, 0.16, {fill: '#121821', stroke: C.Y, 'stroke-width': 0.022}, root);
      P.text('Classic z = (r − μ) / (σ + ε)', -0.95, -2.43, 14, C.Y, SP.MONO, 'start', root);

      const foot = collapsed
        ? 'All rewards equal → r − μ = 0 for every rollout → zero gradient! (The Zero-Reward Problem)'
        : sigma < 0.35
          ? `Sparse signal (σ=${sigma.toFixed(2)}): z-score spikes up to ${(Math.max(...rewards.map(r => Math.abs(r - mu))) / sigma).toFixed(2)}×! NanoChat omits /σ.`
          : '4 deliberate chat_rl.py simplifications: no KL penalty, no PPO clip, DAPO norm, and r − μ (no /σ).';
      P.text(foot, 0, -3.35, 15.5, collapsed ? C.R : C.M, SP.SERIF, 'middle', root);
    }

    function drawDapo(ease) {
      const shortLen = 10;
      const longLen = shortLen * lenRatio;
      const totalTok = shortLen + longLen;

      head.textContent = `DAPO Token-Level vs Sequence-Level Norm  (L_long/L_short = ${lenRatio}×)`;
      sub.textContent = `short=${shortLen} tok · long=${longLen} tok`;
      sub.setAttribute('fill', C.T);

      // Left panel: Sequence-level GRPO (divides each response by its own L_i)
      SP.rect(P, -6.55, 2.55, 6.25, 4.95, {rx: 0.1, fill: '#120b0d', stroke: C.O, 'stroke-width': 0.026}, root);
      P.text('Sequence-Level GRPO (1 / L_i)', -3.425, 2.12, 19, C.O, SP.SERIF, 'middle', root);
      P.text('Per-token gradient weight (wrong long vs right short):', -3.425, 1.62, 13, C.M, SP.MONO, 'middle', root);

      const seqShort = 1 / shortLen;
      const seqLong = 1 / longLen;
      const maxSeq = 0.12;
      P.text(`Short (${shortLen}t): ${(seqShort).toFixed(3)} / tok`, -6.15, 0.92, 14, C.G, SP.MONO, 'start', root);
      SP.rect(P, -6.15, 0.64, safeW(clamp(seqShort / maxSeq, 0, 1) * 5.4 * ease), 0.36, {rx: 0.05, fill: C.G}, root);
      P.text(`Long (${longLen}t):  ${(seqLong).toFixed(3)} / tok`, -6.15, -0.15, 14, C.R, SP.MONO, 'start', root);
      SP.rect(P, -6.15, -0.43, safeW(clamp(seqLong / maxSeq, 0, 1) * 5.4 * ease), 0.36, {rx: 0.05, fill: C.R}, root);
      P.text(`Ratio: ${lenRatio}.0× weaker penalty per token`, -3.425, -1.42, 14, C.O, SP.MONO, 'middle', root);
      P.text('→ Encourages rambling on wrong answers!', -3.425, -1.92, 14, C.M, SP.SERIF, 'middle', root);

      // Right panel: DAPO token-level norm (chat_rl.py: divides by num_valid across whole batch)
      SP.rect(P, 0.3, 2.55, 6.25, 4.95, {rx: 0.1, fill: '#091512', stroke: C.G, 'stroke-width': 0.026}, root);
      P.text('DAPO Token-Level (chat_rl.py)', 3.425, 2.12, 19, C.G, SP.SERIF, 'middle', root);
      P.text('Per-token weight = A_i / num_valid (equal!):', 3.425, 1.62, 13, C.M, SP.MONO, 'middle', root);

      const dapoTok = 1 / totalTok;
      const dapoBar = safeW(clamp((dapoTok * 3) / maxSeq, 0.18, 0.9) * 5.4 * ease);
      P.text(`Short (${shortLen}t): ${dapoTok.toFixed(3)} / tok`, 0.70, 0.92, 14, C.G, SP.MONO, 'start', root);
      SP.rect(P, 0.70, 0.64, dapoBar, 0.36, {rx: 0.05, fill: C.T}, root);
      P.text(`Long (${longLen}t):  ${dapoTok.toFixed(3)} / tok`, 0.70, -0.15, 14, C.G, SP.MONO, 'start', root);
      SP.rect(P, 0.70, -0.43, dapoBar, 0.36, {rx: 0.05, fill: C.T}, root);
      P.text('Ratio: 1.0× (exact token-level parity)', 3.425, -1.42, 14, C.G, SP.MONO, 'middle', root);
      P.text('loss = −pg_obj / (num_valid · passes · ex)', 3.425, -1.92, 12.5, C.W, SP.MONO, 'middle', root);

      P.text('Notice: forced <|output_start|>…<|output_end|> tool tokens keep targets = −1 (excluded from num_valid!).', 0, -3.35, 15.5, C.M, SP.SERIF, 'middle', root);
    }

    function drawRewardHacking(ease) {
      head.textContent = `RLHF Reward Hacking  (KL penalty β = ${klBeta.toFixed(2)})`;
      sub.textContent = klBeta < 0.03 ? 'β too low → HACKING!' : klBeta > 0.12 ? 'β high → over-constrained' : 'Sweet spot (balanced)';
      sub.setAttribute('fill', klBeta < 0.03 ? C.R : klBeta > 0.12 ? C.O : C.G);

      const x0 = -5.85, x1 = 5.85, y0 = -2.05, y1 = 2.35;
      SP.rect(P, x0, y1, x1 - x0, y1 - y0, {rx: 0.08, fill: '#080c12', stroke: C.K, 'stroke-width': 0.022}, root);
      P.text('Bradley-Terry RM:  L = −log σ(r_chosen − r_rejected)', x0 + 0.25, y1 - 0.32, 14, C.P, SP.MONO, 'start', root);

      const sx = s => x0 + (s / 100) * (x1 - x0);
      const sy = v => y0 + (clamp(v, 0, 1.35) / 1.35) * (y1 - y0);

      // Compute proxy reward & true quality trajectories vs RL optimization steps
      const ptsProxy = [], ptsTrue = [];
      for (let i = 0; i <= 50; i++) {
        const step = i * 2;
        const drift = (step / 100) / (1 + 14 * klBeta);
        const proxy = 0.25 + 1.05 * (1 - Math.exp(-3.2 * drift));
        // True reward peaks around drift=0.35 then collapses (Goodhart's Law)
        const hack = Math.max(0, drift - 0.35);
        const trueQ = 0.25 + 0.72 * (1 - Math.exp(-4.0 * drift)) - 1.35 * hack * hack;
        ptsProxy.push(`${sx(step).toFixed(3)},${(-sy(SP.mix(0.25, proxy, ease))).toFixed(3)}`);
        ptsTrue.push(`${sx(step).toFixed(3)},${(-sy(SP.mix(0.25, trueQ, ease))).toFixed(3)}`);
      }
      P.el('polyline', {points: ptsProxy.join(' '), fill: 'none', stroke: C.O, 'stroke-width': 0.042}, root);
      P.el('polyline', {points: ptsTrue.join(' '), fill: 'none', stroke: C.G, 'stroke-width': 0.048}, root);

      // Baseline reference SFT level
      P.el('line', {x1: x0, y1: -sy(0.25), x2: x1, y2: -sy(0.25), stroke: C.D, 'stroke-width': 0.018, 'stroke-dasharray': '0.09 0.07'}, root);
      P.text('SFT base', x1 - 0.16, sy(0.25) - 0.18, 13, C.D, SP.MONO, 'end', root);

      // Legend
      P.text('— Proxy RM score (keeps rising!)', 5.65, 2.02, 13.5, C.O, SP.MONO, 'end', root);
      P.text('— True human quality (drops past peak)', 5.65, 1.66, 13.5, C.G, SP.MONO, 'end', root);
      P.text('RL optimization steps →', 0, y0 - 0.38, 15, C.M, SP.SERIF, 'middle', root);

      const foot = klBeta < 0.03
        ? 'Without KL penalty, the policy exploits blind spots in the imperfect RM ("Goodharting" / sycophancy)!'
        : 'Unlike unverifiable RLHF, verifiable math/code tasks (GSM8K) cannot be reward-hacked by flattery.';
      P.text(foot, 0, -3.35, 15.5, klBeta < 0.03 ? C.R : C.M, SP.SERIF, 'middle', root);
    }

    function render(animate) {
      const paint = t => {
        const ease = SP.smooth(t);
        while (root.firstChild) root.removeChild(root.firstChild);
        if (beat === 1) drawAdvantage(ease);
        else if (beat === 2) drawDapo(ease);
        else drawRewardHacking(ease);
      };
      if (animate) P.tween(240, paint);
      else paint(1);
    }

    const pBtn = el('button', null, 'Preset: ' + PRESETS[presetIdx].name);
    pBtn.type = 'button';
    pBtn.addEventListener('click', () => {
      presetIdx = (presetIdx + 1) % PRESETS.length;
      rewards = [...PRESETS[presetIdx].r];
      pBtn.textContent = 'Preset: ' + PRESETS[presetIdx].name;
      beat = 1; P.press(1);
      render(true);
    });

    const lWrap = el('label', null, 'Len: ' + lenRatio + '× ');
    lWrap.style.cssText = 'display:inline-flex;align-items:center;gap:5px;font:12px Menlo,monospace;color:#bbb;';
    const lSlider = el('input');
    lSlider.type = 'range'; lSlider.min = '2'; lSlider.max = '10'; lSlider.step = '1'; lSlider.value = String(lenRatio);
    lSlider.style.width = '78px';
    lSlider.addEventListener('input', () => {
      lenRatio = clamp(parseInt(lSlider.value, 10) || 6, 2, 10);
      lWrap.firstChild.textContent = 'Len: ' + lenRatio + '× ';
      beat = 2; P.press(2);
      render(false);
    });
    lWrap.appendChild(lSlider);

    const kWrap = el('label', null, 'KL β: ' + klBeta.toFixed(2) + ' ');
    kWrap.style.cssText = 'display:inline-flex;align-items:center;gap:5px;font:12px Menlo,monospace;color:#bbb;';
    const kSlider = el('input');
    kSlider.type = 'range'; kSlider.min = '0'; kSlider.max = '0.20'; kSlider.step = '0.01'; kSlider.value = String(klBeta);
    kSlider.style.width = '82px';
    kSlider.addEventListener('input', () => {
      klBeta = clamp(parseFloat(kSlider.value) || 0, 0, 0.20);
      kWrap.firstChild.textContent = 'KL β: ' + klBeta.toFixed(2) + ' ';
      beat = 3; P.press(3);
      render(false);
    });
    kWrap.appendChild(kSlider);

    P.bar.append(pBtn, lWrap, kWrap);
    P.svg.addEventListener('pointermove', e => {
      const h = e.target.closest && e.target.closest('[data-tip]');
      if (h) P.say('<em>' + esc(h.dataset.tip) + '</em>');
    });

    P.press(1);
    render(false);
    return P.box;
  };
})();
