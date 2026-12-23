// ---------- Lesson 10 (Part A) interactive SVG lab: NanoChat Pipeline, Depth Dial & MuonAdamW Routing ----------
(() => {
  const C = {
    B: '#58C4DD', T: '#5CD0B3', G: '#83C167', Y: '#FFFF00',
    O: '#F0AC5F', R: '#FC6255', P: '#9A72AC',
    W: '#F0F0F0', M: '#BBBBBB', D: '#888888', K: '#2A303A',
  };
  const safeW = v => Math.max(0, Number.isFinite(v) ? v : 0);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  // Verified README.md:L14-L22 Time-to-GPT-2 leaderboard (8xH100, target DCLM CORE > 0.256525)
  const LEADERBOARD = [
    {label: 'GPT-2 (2019)', hrs: 168.0, core: 0.2565, bpb: '—', col: C.D, desc: '32 TPU v3 · ~$43,000'},
    {label: 'd24 baseline', hrs: 3.04, core: 0.2585, bpb: '0.74833', col: C.B, desc: 'Commit 348fbb3 · slightly overtrained'},
    {label: 'd26 + fp8', hrs: 2.91, core: 0.2578, bpb: '0.74504', col: C.B, desc: 'Commit a67eba3 · slightly undertrained'},
    {label: '1M token batch', hrs: 2.76, core: 0.2602, bpb: '0.74645', col: C.T, desc: 'Commit 2c062aa · larger batch size'},
    {label: 'ClimbMix data', hrs: 2.02, core: 0.2571, bpb: '0.71854', col: C.O, desc: 'Commit 324e69c · NVIDIA ClimbMix'},
    {label: 'autoresearch r1', hrs: 1.80, core: 0.2690, bpb: '0.71808', col: C.G, desc: 'Commit 6ed7d1d · automated tuning'},
    {label: 'autoresearch r2', hrs: 1.65, core: 0.2626, bpb: '0.71800', col: C.Y, desc: 'Commit a825e63 · ~$48 ($15 spot)'},
  ];

  // Verified nanochat/gpt.py:L419-L457 & nanochat/optim.py:L24-L459 optimizer routing
  const OPT_GROUPS = [
    {name: 'transformer.h (2D)', opt: 'Muon', lr: '0.02·√max(1,m/n)', wd: 'CWD (g·p≥0)', col: C.Y,
      detail: 'Nesterov 0.95 → MuonEq row equil → 5-step Polar Express → Muon+ norm snap → NorMuon'},
    {name: 'lm_head', opt: 'AdamW', lr: '0.004 · s', wd: '0.01', col: C.B,
      detail: 'fp32 adamw_step_fused · betas=(0.8, 0.96) · untied & padded to mult of 64'},
    {name: 'wte (embed)', opt: 'AdamW', lr: '0.200 · s', wd: '0.001', col: C.T,
      detail: 'fp32 adamw_step_fused · betas=(0.8, 0.995) · 32,768 vocab (incl. 9 special tokens)'},
    {name: 'value_embeds', opt: 'AdamW', lr: '0.100 · s', wd: '0.01', col: C.P,
      detail: 'ResFormer alternating layers (last always on) · gated by 3·σ(ve_gate(x[...,:12]))'},
    {name: 'resid_lambdas', opt: 'AdamW', lr: '0.005 · s', wd: '0.05', col: C.O,
      detail: 'Per-layer residual scalar (init 1.15 → 1.05 across depth)'},
    {name: 'x0_lambdas', opt: 'AdamW', lr: '0.500 · s', wd: '0.00', col: C.G,
      detail: 'Per-layer skip from initial norm(wte) (init 0.20 → 0.05) · betas=(0.96, 0.95)'},
    {name: 'smear_params', opt: 'AdamW', lr: '0.200 · s', wd: '0.00', col: C.R,
      detail: 'Bigram residual mixing x[:,:-1] into x[:,1:] · cached in kv_cache.prev_embedding'},
  ];

  // Estimate non-embedding params cleanly from NanoChat build_model_meta(depth)
  function modelMeta(depth, ratio) {
    const aspect = 64, headDim = 128, vocab = 32768;
    const d = Math.ceil((depth * aspect) / headDim) * headDim;
    const heads = Math.max(1, Math.floor(d / headDim));
    // Approx: per layer 4*d^2 (attn) + 8*d^2 (2-proj ReLU² MLP) = 12*d^2, plus embeddings
    const nonEmbedM = (depth * 12 * d * d) / 1e6;
    const totalM = nonEmbedM + (2 * vocab * d) / 1e6;
    const tokensB = (nonEmbedM * 1e6 * ratio) / 1e9;
    const shortWin = Math.ceil(2048 / 4 / 128) * 128; // 768 for sequence_len=2048
    return {depth, d, heads, nonEmbedM, totalM, tokensB, shortWin};
  }

  LIVE['v10_arch_pipeline'] = () => {
    let beat = 1;
    let depth = 24;
    let ratio = 8; // speedrun uses 8 at d24 w/ fp8; default is 12
    let selGroup = 0;

    const P = stepPanel(
      ['Pipeline & Speedrun', 'Depth Dial & Block', 'MuonAdamW Routing'],
      'Explore the NanoChat pipeline, drag the --depth dial, or inspect MuonAdamW parameter routing.',
      k => { beat = k; render(true); }
    );
    const strip = SP.strip(P, [
      ['ClimbMix (Base)', 'data'],
      ['SFT (chat_sft)', 'recipe'],
      ['RL (chat_rl)', 'learned'],
      ['Chat CLI (Engine)', 'target'],
    ], 'ClimbMix (Base)');
    strip.note('karpathy/nanochat @ 92d63d4');

    const root = P.group();
    const head = P.text('', -6.7, 3.45, 27, C.W, SP.MONO, 'start');
    const sub = P.text('', 6.7, 3.45, 19, C.D, SP.MONO, 'end');

    function drawPipeline(ease) {
      head.textContent = 'NanoChat Stack: Base → SFT → RL → Inference';
      sub.textContent = '8×H100 target: CORE > 0.2565';
      sub.setAttribute('fill', C.Y);

      // Top row: 4-stage pipeline boxes
      const stages = [
        {t: '1. Pretrain', s: 'base_train.py', m: 'ClimbMix · BPB', col: C.B, tip: 'Textbook exposition → stochastic internet simulator (val_bpb = 0.71800 @ 1.65h)'},
        {t: '2. SFT', s: 'chat_sft.py', m: 'mask=1 assistant', col: C.T, tip: 'Worked examples → SmolTalk + MMLU×3 + GSM8K×4, BOS best-fit packing'},
        {t: '3. Verifiable RL', s: 'chat_rl.py', m: 'r−μ · DAPO norm', col: C.G, tip: 'Practice problems → on-policy REINFORCE ("GRPO"), no KL, no PPO clip'},
        {t: '4. Inference', s: 'chat_cli.py', m: 'KVCache + calc', col: C.O, tip: 'Engine.generate + RowState tool loop (mask=0 forced outputs)'},
      ];
      stages.forEach((st, i) => {
        const x = -6.55 + i * 3.38;
        const g = P.el('g', {opacity: ease}, root);
        g.dataset.tip = st.tip;
        SP.rect(P, x, 2.75, 2.95, 1.38, {rx: 0.09, fill: '#0b1118', stroke: st.col, 'stroke-width': 0.028}, g);
        P.text(st.t, x + 1.475, 2.40, 20, st.col, SP.SERIF, 'middle', g);
        P.text(st.s, x + 1.475, 1.98, 15, C.W, SP.MONO, 'middle', g);
        P.text(st.m, x + 1.475, 1.64, 13, C.M, SP.MONO, 'middle', g);
        if (i < 3) P.text('→', x + 3.165, 2.06, 22, C.D, SP.MONO, 'middle', root);
      });

      // Bottom chart: Speedrun leaderboard (log-ish or linear zoom on nanochat 1.5..3.2h + GPT-2 badge)
      SP.rect(P, -6.55, 0.95, 13.1, 3.85, {rx: 0.09, fill: '#080c12', stroke: C.K, 'stroke-width': 0.022}, root);
      P.text('Time-to-GPT-2 Leaderboard (8×H100 hours, lower = faster)', -6.25, 0.62, 18, C.W, SP.SERIF, 'start', root);
      P.text('GPT-2 (2019): 168 h (~$43k) → 102× faster!', 6.25, 0.62, 14, C.D, SP.MONO, 'end', root);

      const barRows = LEADERBOARD.slice(1); // 6 nanochat rows (1.65h..3.04h)
      const x0 = -3.45, maxW = 7.45, maxH = 3.25;
      barRows.forEach((r, i) => {
        const y = 0.05 - i * 0.49;
        const w = safeW((r.hrs / maxH) * maxW * ease);
        const g = P.el('g', {}, root);
        g.dataset.tip = `${r.label}: ${r.hrs.toFixed(2)}h · val_bpb=${r.bpb} · CORE=${r.core.toFixed(4)} | ${r.desc}`;
        P.text(r.label, x0 - 0.22, y, 14, r.hrs === 1.65 ? C.Y : C.M, SP.MONO, 'end', g);
        SP.rect(P, x0, y + 0.16, maxW, 0.30, {rx: 0.04, fill: '#121821'}, g);
        SP.rect(P, x0, y + 0.16, w, 0.30, {rx: 0.04, fill: r.col}, g);
        P.text(`${r.hrs.toFixed(2)}h · CORE ${r.core.toFixed(4)}`, x0 + Math.min(w + 0.16, maxW + 0.12), y, 13, r.col, SP.MONO, 'start', g);
      });

      P.text('Note: chat_web.py & HF datasets were deleted at 92d63d4 — Lesson 10 uses chat_cli.py & PyArrow HubDataset.', 0, -3.35, 16, C.M, SP.SERIF, 'middle', root);
    }

    function drawDepthBlock(ease) {
      const m = modelMeta(depth, ratio);
      head.textContent = `--depth ${m.depth}  →  d_model=${m.d},  heads=${m.heads},  ratio=${ratio}×`;
      sub.textContent = m.depth === 24 && ratio === 8 ? 'Speedrun config (fp8)' : `head_dim=128 · SSSL (S=${m.shortWin})`;
      sub.setAttribute('fill', m.depth === 24 && ratio === 8 ? C.Y : C.T);

      // Left card: Depth dial computed specs
      SP.rect(P, -6.55, 2.7, 5.15, 5.45, {rx: 0.1, fill: '#091018', stroke: C.B, 'stroke-width': 0.025}, root);
      P.text('Single Complexity Dial', -3.975, 2.30, 20, C.B, SP.SERIF, 'middle', root);
      const specs = [
        ['aspect_ratio', '64'],
        ['n_layer (depth)', `${m.depth}`],
        ['n_embd (ceil 128)', `${m.d}`],
        ['n_head = n_kv_head', `${m.heads}`],
        ['vocab_size', '32,768 (pad 64)'],
        ['window_pattern', `SSSL (S=${m.shortWin})`],
        ['Non-embed params', `~${m.nonEmbedM.toFixed(0)} M`],
        ['Total params', `~${m.totalM.toFixed(0)} M`],
        [`Data (${ratio}× ratio)`, `~${m.tokensB.toFixed(1)} B tok`],
      ];
      specs.forEach(([k, v], i) => {
        const y = 1.62 - i * 0.48;
        P.text(k, -6.25, y, 14, C.M, SP.MONO, 'start', root);
        P.text(v, -1.68, y, 14, i >= 6 ? C.Y : C.W, SP.MONO, 'end', root);
      });

      // Right card: Modern NanoChat Transformer Block anatomy
      SP.rect(P, -0.95, 2.7, 7.5, 5.45, {rx: 0.1, fill: '#091012', stroke: C.T, 'stroke-width': 0.025}, root);
      P.text('Modern NanoChat Block (nanochat/gpt.py)', 2.80, 2.30, 20, C.T, SP.SERIF, 'middle', root);

      const layers = [
        ['Smear (bigram residual)', 'mix x[:,−1] → x[:,1:] · cached in KV', C.R, 'smear_lambda * sigmoid(smear_gate(x[:,1:,:24]))'],
        ['F.rms_norm (param-free)', 'no γ/β weights · no bias anywhere', C.M, 'def norm(x): return F.rms_norm(x, (x.size(-1),))'],
        ['RoPE (−θ) + QK-Norm ×1.2', 'base=100,000 · window SSSL', C.B, 'q, k = norm(q) * 1.2, norm(k) * 1.2; apply_rotary_emb(−θ)'],
        ['Value Embeds (ResFormer)', 'alt layers (last on) · 3·σ gate', C.P, 'v = v + 3 * sigmoid(ve_gate(x[...,:12])) * ve'],
        ['ReLU² MLP (no bias)', 'F.relu(c_fc(x)).square()', C.G, 'Explicit dtype Linear (no torch.amp.autocast)'],
        ['Backout (n_layer // 2)', 'subtract backout_lambda · x_mid', C.O, 'Init 0.2 · applied before final norm(x)'],
        ['Logit SoftCap (fp32)', '15 · tanh(logits / 15)', C.Y, 'Bounds logits smoothly to ±15 for FP8/bf16 stability'],
      ];
      layers.forEach(([nm, ds, col, tip], i) => {
        const y = 1.62 - i * 0.62;
        const g = P.el('g', {opacity: ease}, root);
        g.dataset.tip = `${nm}: ${tip}`;
        SP.rect(P, -0.62, y + 0.22, 6.84, 0.48, {rx: 0.06, fill: '#101822', stroke: col, 'stroke-width': 0.022}, g);
        P.text(nm, -0.38, y + 0.04, 15, col, SP.MONO, 'start', g);
        P.text(ds, 6.0, y + 0.04, 13, C.M, SP.MONO, 'end', g);
      });

      P.text('Slide "--depth" below (12..32) to watch n_embd round up to multiples of head_dim=128.', 0, -3.35, 16, C.M, SP.SERIF, 'middle', root);
    }

    function drawOptRouting(ease) {
      const grp = OPT_GROUPS[selGroup];
      const lrScale = Math.pow(modelMeta(depth, ratio).d / 768, -0.5);
      head.textContent = 'Unified MuonAdamW Optimizer (nanochat/optim.py)';
      sub.textContent = `d=${modelMeta(depth, ratio).d} → s = (d/768)^−0.5 = ${lrScale.toFixed(2)}`;
      sub.setAttribute('fill', C.T);

      // Left: clickable parameter group rows
      OPT_GROUPS.forEach((gInfo, i) => {
        const y = 2.15 - i * 0.66;
        const active = i === selGroup;
        const g = P.el('g', {}, root);
        g.style.cursor = 'pointer';
        g.dataset.tip = `${gInfo.name} → ${gInfo.opt} (lr=${gInfo.lr}, wd=${gInfo.wd}) | ${gInfo.detail}`;
        g.addEventListener('click', () => { selGroup = i; render(false); });

        SP.rect(P, -6.55, y + 0.24, 6.5, 0.50, {
          rx: 0.06,
          fill: active ? '#15202b' : '#0b1017',
          stroke: active ? gInfo.col : C.K,
          'stroke-width': active ? 0.036 : 0.02,
        }, g);
        P.text(gInfo.name, -6.28, y, 15, active ? C.W : C.M, SP.MONO, 'start', g);
        SP.rect(P, -1.62, y + 0.16, 1.36, 0.34, {rx: 0.05, fill: gInfo.opt === 'Muon' ? '#2c2908' : '#0e1d29', stroke: gInfo.col, 'stroke-width': 0.018}, g);
        P.text(gInfo.opt, -0.94, y, 14, gInfo.col, SP.MONO, 'middle', g);
      });

      // Right: Inspector card + Muon pipeline steps
      SP.rect(P, 0.35, 2.4, 6.2, 4.95, {rx: 0.1, fill: '#090f16', stroke: grp.col, 'stroke-width': 0.03}, root);
      P.text(grp.name, 0.72, 1.92, 22, grp.col, SP.SERIF, 'start', root);
      P.text(`Optimizer: ${grp.opt}`, 0.72, 1.42, 15, C.W, SP.MONO, 'start', root);
      P.text(`LR: ${grp.lr}`, 0.72, 1.00, 15, C.Y, SP.MONO, 'start', root);
      P.text(`WD: ${grp.wd}`, 0.72, 0.58, 15, C.T, SP.MONO, 'start', root);

      const pipe = grp.opt === 'Muon'
        ? ['1. Nesterov m=0.95', '2. MuonEq row equil', '3. Polar Express (×5)', '4. Muon+ snap √min', '5. NorMuon + CWD']
        : ['1. fp32 grad cast', '2. m₁/m₂ fused EMA', '3. bias corr (β₁,β₂)', '4. LR · (d/768)^−0.5', '5. decoupled WD'];
      pipe.forEach((step, idx) => {
        const py = -0.05 - idx * 0.44;
        const w = safeW(5.4 * ease);
        SP.rect(P, 0.72, py + 0.16, w, 0.33, {rx: 0.04, fill: '#121b26', stroke: grp.col, 'stroke-width': 0.015, opacity: 0.9}, root);
        P.text(step, 0.92, py, 14, C.W, SP.MONO, 'start', root);
      });

      P.text('Click any parameter group row on the left (or cycle "Group") to inspect AdamW vs Muon.', 0, -3.35, 16, C.M, SP.SERIF, 'middle', root);
    }

    function render(animate) {
      const paint = t => {
        const ease = SP.smooth(t);
        while (root.firstChild) root.removeChild(root.firstChild);
        if (beat === 1) drawPipeline(ease);
        else if (beat === 2) drawDepthBlock(ease);
        else drawOptRouting(ease);
      };
      if (animate) P.tween(240, paint);
      else paint(1);
    }

    const dWrap = el('label', null, 'Depth: ' + depth + ' ');
    dWrap.style.cssText = 'display:inline-flex;align-items:center;gap:5px;font:12px Menlo,monospace;color:#bbb;';
    const dSlider = el('input');
    dSlider.type = 'range'; dSlider.min = '12'; dSlider.max = '32'; dSlider.step = '2'; dSlider.value = String(depth);
    dSlider.style.width = '90px';
    dSlider.addEventListener('input', () => {
      depth = clamp(parseInt(dSlider.value, 10) || 24, 12, 32);
      dWrap.firstChild.textContent = 'Depth: ' + depth + ' ';
      beat = 2; P.press(2);
      render(false);
    });
    dWrap.appendChild(dSlider);

    const rBtn = el('button', null, 'Ratio: 8×');
    rBtn.type = 'button';
    rBtn.addEventListener('click', () => {
      ratio = ratio === 8 ? 12 : 8;
      rBtn.textContent = 'Ratio: ' + ratio + '×';
      beat = 2; P.press(2);
      render(true);
    });

    const gBtn = el('button', null, 'Group: transformer.h');
    gBtn.type = 'button';
    gBtn.addEventListener('click', () => {
      selGroup = (selGroup + 1) % OPT_GROUPS.length;
      gBtn.textContent = 'Group: ' + OPT_GROUPS[selGroup].name.split(' ')[0];
      beat = 3; P.press(3);
      render(true);
    });

    P.bar.append(dWrap, rBtn, gBtn);
    P.svg.addEventListener('pointermove', e => {
      const h = e.target.closest && e.target.closest('[data-tip]');
      if (h) P.say('<em>' + esc(h.dataset.tip) + '</em>');
    });

    P.press(1);
    render(false);
    return P.box;
  };
})();
