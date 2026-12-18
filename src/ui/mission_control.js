(() => {
  const MC_TABS = [
    ['overview', 'Road Map & Queue'],
    ['gpt-lab', 'V7 GPT Lab'],
    ['compute', 'Compute & CU'],
    ['speedrun', 'Speedrun Arena'],
    ['manim', 'Manim 3b1b Studio'],
    ['ops', 'Siblings & Ops'],
  ];

  const SPEEDRUN_TECH = [
    { cat: 'optimizer', name: 'ANVIL2 & Muon / NorMuon', desc: 'Twin-rail fast+slow momentum, Polar Express orthogonalization maps, and cautious weight decay gated on the slow rail.' },
    { cat: 'optimizer', name: 'Tail Weight Averaging (EMA)', desc: 'Raised LR floor with tail weight averaging to lock in 3.28 FineWeb val convergence.' },
    { cat: 'arch', name: 'RoPE + QK-Norm + ReLU²', desc: 'Rotary embeddings, QK-Norm, and squared ReLU replacing learned absolute positions and GELU.' },
    { cat: 'arch', name: 'MUDD Skips & Value Embeddings', desc: 'Extra value embeddings, paired-head attention, smear 1-token lookback, and U-Net skip connections.' },
    { cat: 'arch', name: 'Hashed N-Gram Table (65B)', desc: '84.6M-row hashed bigram+trigram table with sign trick, sharded across GPUs with sparse row updates.' },
    { cat: 'arch', name: 'Multi-Token & Prefix Loss', desc: 'Auxiliary multi-token and prefix prediction losses to accelerate learning under 330M tokens.' },
    { cat: 'systems', name: 'Full-Stack FP8 & Softcap Logits', desc: 'FP8 MLP forward/backward, QKV projections, and lm_head with asymmetric rescaling and softcapping.' },
    { cat: 'systems', name: 'FlashAttention-3 + YaRN Warmup', desc: 'Long-short sliding window attention with dynamic window warmup and EoS-aligned document packing.' },
    { cat: 'systems', name: 'Sampled Softmax & CUDA Graphs', desc: 'Shared-candidate sampled softmax plus CUDA-graph capture of step, optimizer, and FP8 refresh.' },
  ];

  const DECISIONS = [
    {
      id: 'speedrun_entry',
      title: 'Stage 2 / Stage 3 Cloud Target',
      desc: 'Stage 1 (193/193) is complete. Choose your next cloud GPU milestone.',
      options: ['Smoke Test Track 3 + Stage 2', 'Stage 2 GPT-2 124M (Colab A100)', 'Track 3 (Colab G4)', 'Track 1 (Modal 8×H100)'],
      chatPrompt: c => 'Speedrun Arena next cloud target pick: ' + c + '.',
    },
    {
      id: 'next_curriculum',
      title: 'Optional Supplements & Socratic Drills',
      desc: 'All 193/193 required steps passed across V01–V09. Decide how to handle the 12 optional steps and 2 open Socratic drills.',
      options: ['Focus on Cloud Runs', 'Clear V09 f5b + V08 Opts', 'Drill Socratic Queue'],
      chatPrompt: c => 'Optional drills pick from Mission Control: ' + c + '. Help me execute it.',
    },
    {
      id: 'manim_qa_v4',
      title: 'Manim QA v4 Gate (Step7C4 & Step7D1)',
      desc: 'All 88/88 V07–V09 Manim 3b1b 720p60 Gemini TTS videos are rendered and deployed.',
      options: ['Done (88/88 Rendered)', 'Needs Tweaks'],
      chatPrompt: c => c.startsWith('Done')
        ? 'Manim QA v4 is complete (88/88 V07–V09 720p60 Gemini TTS MP4s rendered).'
        : 'Manim QA v4 needs tweaks. Help me inspect the scenes.',
    },
    {
      id: 'cdn_deploy',
      title: 'Cloudflare Workers CDN Deploy',
      desc: 'Live CDN at code-along-assets.vietphuon.workers.dev serves 88/88 V07–V09 Manim MP4s with HTTP 206 Range.',
      options: ['Synced (Live)', 'Deploy Now', 'Hold'],
      chatPrompt: c => c === 'Deploy Now'
        ? 'Run npm run build, python3 tests/test_all.py, and python3 src/deploy_cdn.py to sync the live Cloudflare CDN.'
        : 'Decision logged in Mission Control for Cloudflare CDN deploy: ' + c + '.',
    },
    {
      id: 'ml_wiki_audit',
      title: 'ML-Wiki Post-Migration Audit (2026-11-28)',
      desc: 'Pass 1 (2026-11-28) and Pass 2 (2026-11-29) tamper audits completed with zero tampering and 0 broken links.',
      options: ['Audit Complete (0 Issues)', 'Re-run Audit'],
      chatPrompt: c => c === 'Re-run Audit'
        ? 'Start a fresh fact-check audit of ~/code/ml-wiki research notes and Code-Along checker scripts.'
        : 'ML-Wiki post-migration audit confirmed complete.',
    },
  ];

  const V7_MANIM_SLOTS = ['c1','c2','c3','c4','d1','d2','d3','e1','f1','g1','h1','h2','i1','i2','i3','i4'];
  const CHART_COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#ec4899', '#8b5cf6', '#06b6d4', '#ef4444', '#f97316'];

  const state = {
    open: false,
    tab: 'overview',
    snap: null,
    loading: false,
    error: '',
    selChapter: 7,
    chartMetric: 'val',
    chartXAxis: 'pct',
    enabledRuns: null,
    selSample: 'i5',
    v7Filter: 'all',
    computeFilter: 'all',
    techFilter: 'all',
    selBeats: {},
    selQaImg: null,
    qaImgUrl: null,
    qaImgLoading: false,
    checks: {},
    relayTarget: '',
    relayStatus: '',
    toast: '',
    timer: null,
  };

  function h(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function fmtAge(sec) {
    if (sec == null) return '—';
    if (sec < 60) return sec + 's ago';
    if (sec < 3600) return Math.round(sec / 60) + 'm ago';
    return (sec / 3600).toFixed(1) + 'h ago';
  }

  function fmtDur(sec) {
    const s = Number(sec || 0);
    if (s < 60) return s.toFixed(1) + 's';
    const m = Math.floor(s / 60);
    const rem = Math.round(s % 60);
    if (m < 60) return `${m}m ${rem}s`;
    const hr = Math.floor(m / 60);
    return `${hr}h ${m % 60}m`;
  }

  function flashToast(msg) {
    state.toast = msg;
    const node = document.getElementById('mc-toast');
    if (node) {
      node.textContent = msg;
      node.hidden = !msg;
    }
    if (msg) {
      setTimeout(() => {
        if (state.toast === msg) {
          state.toast = '';
          const n = document.getElementById('mc-toast');
          if (n) n.hidden = true;
        }
      }, 3600);
    }
  }

  async function jumpToExercise(video, step) {
    close();
    if (typeof window.__CA_JUMP__ === 'function') {
      await window.__CA_JUMP__(video, step);
    }
  }

  async function dispatchChat(text, label) {
    const B = window.__CA_BRIDGE__;
    if (!B || typeof B.sendChatMessage !== 'function') {
      flashToast('Chat bridge unavailable here.');
      return;
    }
    const mode = await B.sendChatMessage(text);
    if (mode === 'sent') flashToast((label || 'Action') + ' sent to Antigravity chat.');
    else if (mode === 'attached') flashToast((label || 'Action') + ' attached to your next chat message.');
    else flashToast('Open Mission Control inside a chat side pane to send messages.');
  }

  async function openFile(absPath) {
    const B = window.__CA_BRIDGE__;
    if (!B || typeof B.openWorkspaceFile !== 'function') return;
    const ok = await B.openWorkspaceFile(absPath);
    flashToast(ok ? 'Opened in Antigravity side pane.' : 'Side pane file open unavailable in global sidebar.');
  }

  async function openObs(relPath) {
    const B = window.__CA_BRIDGE__;
    if (!B || typeof B.openObsidian !== 'function') return;
    const ok = await B.openObsidian(relPath);
    flashToast(ok ? 'Opened in Obsidian (ml-wiki).' : 'Could not open Obsidian.');
  }

  async function fetchSnapshot(opts) {
    const B = window.__CA_BRIDGE__;
    if (!B || typeof B.mcSnapshot !== 'function') {
      state.error = 'Mission Control bridge unavailable.';
      render();
      return;
    }
    state.loading = true;
    state.error = '';
    if (!state.snap) render();
    try {
      const data = await B.mcSnapshot(opts || false);
      state.snap = data;
      if (!state.enabledRuns && Array.isArray(data.runsV7)) {
        state.enabledRuns = new Set(data.runsV7.map(r => r.id));
        if (data.runsV7.length && !data.runsV7.some(r => r.id === state.selSample)) {
          state.selSample = data.runsV7[data.runsV7.length - 1].id;
        }
      }
      if (!state.selQaImg && data.manim && Array.isArray(data.manim.qaFiles) && data.manim.qaFiles.length) {
        const preferred = data.manim.qaFiles.find(f => f.startsWith('check_')) || data.manim.qaFiles[0];
        state.selQaImg = preferred;
      }
    } catch (e) {
      state.error = String((e && e.message) || e);
    } finally {
      state.loading = false;
      render();
    }
  }

  async function loadQaImage(name) {
    const B = window.__CA_BRIDGE__;
    if (!B || typeof B.mcQaImageUrl !== 'function' || !name) return;
    state.selQaImg = name;
    state.qaImgLoading = true;
    state.qaImgUrl = null;
    render();
    try {
      state.qaImgUrl = await B.mcQaImageUrl(name);
    } finally {
      state.qaImgLoading = false;
      render();
    }
  }

  async function runCheck(target) {
    const B = window.__CA_BRIDGE__;
    if (!B || typeof B.mcRunCheck !== 'function') return;
    state.checks[target] = { busy: true };
    render();
    try {
      state.checks[target] = await B.mcRunCheck(target);
      if (target === 'cdn_probe' && state.snap && state.snap.ops && state.checks[target].detail) {
        state.snap.ops.cdnProbe = state.checks[target].detail;
      }
    } catch (e) {
      state.checks[target] = { ok: false, summary: String((e && e.message) || e), tail: '' };
    }
    render();
  }

  async function pickDecision(id, choice) {
    const B = window.__CA_BRIDGE__;
    if (!B || typeof B.mcSaveDecision !== 'function') return;
    try {
      const r = await B.mcSaveDecision(id, choice, '');
      if (state.snap && r && r.decisions) state.snap.decisions = r.decisions;
      flashToast('Saved decision: ' + choice);
      render();
    } catch (e) {
      flashToast('Could not save decision: ' + String((e && e.message) || e));
    }
  }

  async function killColabVms() {
    const B = window.__CA_BRIDGE__;
    if (!B || typeof B.mcKillColabVms !== 'function' || state.killingColab) return;
    state.killingColab = true;
    render();
    try {
      const r = await B.mcKillColabVms();
      const killed = Array.isArray(r && r.killed) ? r.killed : [];
      const rem = Array.isArray(r && r.remaining) ? r.remaining : [];
      if (r && r.ok) {
        flashToast(
          killed.length
            ? `Unassigned ${killed.length} Colab VM(s) (${killed.join(', ')}) · ${rem.length} active`
            : `Verified 0 active Colab VMs · ${r.balance != null ? Number(r.balance).toFixed(2) + ' CU' : 'OK'}`
        );
      } else {
        flashToast('Colab sweep error: ' + String((r && (r.error || (r.errors && r.errors.join('; ')))) || 'unknown'));
      }
      await fetchSnapshot({ refreshColab: true });
    } catch (e) {
      flashToast('Colab sweep failed: ' + String((e && e.message) || e));
    } finally {
      state.killingColab = false;
      render();
    }
  }

  function startPoll() {
    stopPoll();
    state.timer = setInterval(() => {
      if (state.open && document.visibilityState !== 'hidden' && !state.loading) {
        fetchSnapshot(false);
      }
    }, 15000);
  }

  function stopPoll() {
    if (state.timer) {
      clearInterval(state.timer);
      state.timer = null;
    }
  }

  function open(tab) {
    if (tab && MC_TABS.some(t => t[0] === tab)) state.tab = tab;
    state.open = true;
    document.querySelector('main').classList.add('mc-mode');
    const root = document.getElementById('mc-root');
    if (root) root.hidden = false;
    if (typeof window.__CA_NAV_SYNC__ === 'function') window.__CA_NAV_SYNC__();
    render();
    fetchSnapshot(false);
    startPoll();
  }

  function close() {
    state.open = false;
    stopPoll();
    document.querySelector('main').classList.remove('mc-mode');
    const root = document.getElementById('mc-root');
    if (root) root.hidden = true;
    if (typeof window.__CA_NAV_SYNC__ === 'function') window.__CA_NAV_SYNC__();
  }

  function renderLossSvg(runs) {
    if (!runs || !runs.length) return '<p class="muted">No V7 training runs logged yet.</p>';
    const W = 740, H = 260, pad = { l: 50, r: 92, t: 16, b: 34 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const minY = 1.4, maxY = 4.7;
    const yPx = y => pad.t + ph * (1 - (y - minY) / (maxY - minY));
    const xPx = (step, maxStep) => {
      const f = state.chartXAxis === 'pct' ? (step / Math.max(1, maxStep)) : (step / 5000);
      return pad.l + Math.min(1, f) * pw;
    };
    const yTicks = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5];
    const xTicks = state.chartXAxis === 'pct'
      ? [[0, '0%'], [0.25, '25%'], [0.5, '50%'], [0.75, '75%'], [1, '100%']]
      : [[0, '0'], [0.2, '1k'], [0.4, '2k'], [0.6, '3k'], [0.8, '4k'], [1, '5k']];

    let s = `<svg viewBox="0 0 ${W} ${H}" class="mc-svg" role="img" aria-label="V7 GPT training loss curves">`;
    yTicks.forEach(yv => {
      const py = yPx(yv);
      s += `<line x1="${pad.l}" y1="${py}" x2="${W - pad.r}" y2="${py}" stroke="var(--line)" stroke-dasharray="3 4"/>`;
      s += `<text x="${pad.l - 7}" y="${py + 4}" text-anchor="end" fill="var(--muted)" font-size="12" font-family="var(--mono)">${yv.toFixed(1)}</text>`;
    });
    xTicks.forEach(([f, lbl]) => {
      const px = pad.l + f * pw;
      s += `<text x="${px}" y="${H - 10}" text-anchor="middle" fill="var(--muted)" font-size="12" font-family="var(--mono)">${lbl}</text>`;
    });
    const bgY = yPx(2.4903);
    s += `<line x1="${pad.l}" y1="${bgY}" x2="${W - pad.r}" y2="${bgY}" stroke="var(--muted)" stroke-dasharray="5 4" stroke-opacity="0.65"/>`;
    s += `<text x="${W - pad.r - 4}" y="${bgY - 5}" text-anchor="end" fill="var(--muted)" font-size="12">bigram ref 2.490</text>`;

    const active = runs.filter(r => !state.enabledRuns || state.enabledRuns.has(r.id));
    const labels = active.map((r, idx) => {
      const last = r.ticks[r.ticks.length - 1] || [0, r.train, r.val];
      const v = state.chartMetric === 'val' ? last[2] : last[1];
      const ci = runs.findIndex(x => x.id === r.id);
      return { id: r.id, x: xPx(last[0], r.maxStep), y: yPx(v), val: v, color: CHART_COLORS[ci % CHART_COLORS.length] };
    }).sort((a, b) => a.y - b.y);
    for (let i = 1; i < labels.length; i++) {
      if (labels[i].y - labels[i - 1].y < 15) labels[i].y = labels[i - 1].y + 15;
    }

    active.forEach(r => {
      const ci = runs.findIndex(x => x.id === r.id);
      const col = CHART_COLORS[ci % CHART_COLORS.length];
      const pts = r.ticks.map(t => ({
        x: xPx(t[0], r.maxStep),
        y: yPx(state.chartMetric === 'val' ? t[2] : t[1]),
        step: t[0], tr: t[1], vl: t[2],
      }));
      if (!pts.length) return;
      const d = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
      s += `<path d="${d}" fill="none" stroke="${col}" stroke-width="${r.id === 'i5' ? 2.8 : 2}" stroke-linejoin="round" stroke-linecap="round"/>`;
      pts.forEach(p => {
        s += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${r.id === 'i5' ? 4 : 3}" fill="${col}" stroke="var(--card)" stroke-width="1.2" class="mc-pt" data-run="${h(r.id)}" data-label="${h(r.label)}" data-step="${p.step}" data-tr="${p.tr}" data-vl="${p.vl}" data-secs="${r.secs}"/>`;
      });
    });

    labels.forEach(lp => {
      s += `<text x="${lp.x + 8}" y="${lp.y + 4}" fill="${lp.color}" font-size="12" font-family="var(--mono)" font-weight="600">${h(lp.id)} ${lp.val.toFixed(2)}</text>`;
    });
    s += '</svg>';
    return s;
  }

  function renderOverview(snap) {
    const chs = snap.chapters || [];
    const selCh = chs.find(c => c.n === state.selChapter) || chs[6] || chs[0];
    const decisions = snap.decisions || {};
    const v7 = chs.find(c => c.n === 7) || { passed: 0, total: 31, reqPassed: 0, reqTotal: 31 };
    const totReqP = snap.totals.reqPassed != null ? snap.totals.reqPassed : snap.totals.passed;
    const totReqT = snap.totals.reqTotal != null ? snap.totals.reqTotal : snap.totals.total;
    const totOptP = snap.totals.optPassed || 0;
    const totOptT = snap.totals.optTotal || 0;
    const v7ReqP = v7.reqPassed != null ? v7.reqPassed : v7.passed;
    const v7ReqT = v7.reqTotal != null ? v7.reqTotal : v7.total;

    const v9 = chs.find(c => c.n === 9) || { passed: 0, total: 26, reqPassed: 0, reqTotal: 26 };
    const v9ReqP = v9.reqPassed != null ? v9.reqPassed : v9.passed;
    const v9ReqT = v9.reqTotal != null ? v9.reqTotal : v9.total;
    const stage1Done = totReqT > 0 && totReqP >= totReqT;
    const runnersReady = snap.speedrun.runners.filter(r => r.exists).length;
    const runnersTotal = snap.speedrun.runners.length || 2;
    const stage2Pct = stage1Done ? 50 : Math.min(45, Math.round((v9ReqP / Math.max(1, v9ReqT)) * 45));
    const railChip = stage1Done
      ? '<span class="mc-chip proven">STAGE 1 DONE · STAGE 2 ACTIVE</span>'
      : `<span class="mc-chip seen">STAGE 1 · ${snap.totals.pct}%</span>`;

    const stageRail = `
      <div class="mc-card">
        <div class="mc-head">
          <div><h3>4-Stage Road to GPT-2 Speedrun</h3><p class="muted">From hand-built autograd to 3.28 FineWeb val in &lt;40s on 8×H100</p></div>
          ${railChip}
        </div>
        <div class="mc-grid-4">
          <div class="mc-sub ${stage1Done ? '' : 'active'}">
            <div class="mc-row-sb"><b class="mono">STAGE 1</b>${stage1Done ? '<span class="mc-chip proven">✓ DONE</span>' : '<span class="mc-chip seen">ACTIVE</span>'}</div>
            <div class="mc-title">Zero to Hero Foundations</div>
            <div class="muted">${totReqP}/${totReqT} required${totOptT ? ` · +${totOptP}/${totOptT} opt` : ''} · V7 at ${v7ReqP}/${v7ReqT}.</div>
            <div class="mc-bar"><div style="width:${snap.totals.pct}%;background:${stage1Done ? 'var(--proven)' : 'var(--seen)'}"></div></div>
          </div>
          <div class="mc-sub ${stage1Done ? 'active' : ''}">
            <div class="mc-row-sb"><b class="mono">STAGE 2</b>${stage1Done ? '<span class="mc-chip seen">ACTIVE</span>' : '<span class="mc-chip muted">STAGED</span>'}</div>
            <div class="mc-title">GPT-2 124M Repro</div>
            <div class="muted">V9 ${v9ReqP}/${v9ReqT} req done · Colab A100/G4 (~90 CU).</div>
            <div class="mc-bar"><div style="width:${stage2Pct}%;background:${stage1Done ? 'var(--seen)' : 'var(--started)'}"></div></div>
          </div>
          <div class="mc-sub">
            <div class="mc-row-sb"><b class="mono">STAGE 3</b><span class="mc-chip started">RUNNERS READY</span></div>
            <div class="mc-title">Modded-NanoGPT</div>
            <div class="muted">${runnersReady}/${runnersTotal} cloud runners drafted.</div>
            <div class="mc-bar"><div style="width:20%;background:var(--started)"></div></div>
          </div>
          <div class="mc-sub">
            <div class="mc-row-sb"><b class="mono">STAGE 4</b><span class="mc-chip muted">PARKED</span></div>
            <div class="mc-title">Record &amp; Grants</div>
            <div class="muted">Prime Intellect 8×H100 + RL Residency / Nebius.</div>
            <div class="mc-bar"><div style="width:5%;background:var(--muted)"></div></div>
          </div>
        </div>
      </div>`;

    const chList = chs.map(c => {
      const reqP = c.reqPassed != null ? c.reqPassed : c.passed;
      const reqT = c.reqTotal != null ? c.reqTotal : c.total;
      const optP = c.optPassed || 0;
      const optT = c.optTotal || 0;
      const pct = reqT ? Math.round((reqP / reqT) * 100) : 0;
      const badge = c.status === 'done'
        ? (optT > 0 && optP < optT ? '<span class="mc-chip proven">✓ Done</span>' : '<span class="mc-chip proven">100%</span>')
        : c.status === 'active'
        ? '<span class="mc-chip seen">ACTIVE</span>'
        : '<span class="mc-chip muted">QUEUED</span>';
      const barCol = c.status === 'active' ? 'var(--seen)' : (reqP > 0 ? 'var(--proven)' : 'var(--muted)');
      const countTxt = optT > 0 ? `${reqP}/${reqT} <span class="muted">+${optP}/${optT} opt</span>` : `${reqP}/${reqT}`;
      const isSel = selCh && selCh.n === c.n;
      return `
        <button type="button" class="mc-ch-row ${isSel ? 'sel' : ''}" data-mc-ch="${c.n}">
          <div class="mc-row-sb">
            <span><b class="mono muted">V0${c.n}</b> ${h(c.title)}</span>
            <span class="mc-row-gap">${badge} <b class="mono">${countTxt}</b></span>
          </div>
          <div class="mc-bar"><div style="width:${pct}%;background:${barCol}"></div></div>
        </button>`;
    }).join('');

    const selReqRem = selCh ? selCh.unpassed.filter(u => !u.optional) : [];
    const selOptRem = selCh ? selCh.unpassed.filter(u => u.optional) : [];
    const selReqTotal = selCh ? (selCh.reqTotal != null ? selCh.reqTotal : selCh.total) : 0;
    const chDetail = selCh ? `
      <div class="mc-drawer">
        <div class="mc-row-sb">
          <div>
            <b>V0${selCh.n} · ${h(selCh.title)}</b>
            <span class="mono muted"> · ${selCh.kb} KB · ${selCh.panels} panels · ${h(selCh.gradeAt)}</span>
          </div>
          <button type="button" class="mc-btn primary" data-jump-v="${selCh.n}" data-jump-s="">Open V0${selCh.n} →</button>
        </div>
        ${selReqRem.length === 0
          ? `<div class="mc-ok-txt">All ${selReqTotal} required steps passed${selCh.graded ? ' (graded ' + h(selCh.graded) + ')' : ''}.</div>`
          : `<div class="mc-step-jumps">
              <div class="muted">Remaining required (${selReqRem.length} steps — click any step to jump straight in):</div>
              ${selReqRem.slice(0, 8).map(u => `
                <div class="mc-jump-row">
                  <span><b class="mono">${h(u.id)}</b> ${h(u.title)} <span class="mc-chip muted">${h(u.kind)}</span></span>
                  <button type="button" class="mc-btn" data-jump-v="${selCh.n}" data-jump-s="${h(u.id)}">Do ${h(u.id)} →</button>
                </div>`).join('')}
              ${selReqRem.length > 8 ? `<div class="muted">… +${selReqRem.length - 8} more required steps in V0${selCh.n}.</div>` : ''}
            </div>`}
        ${selOptRem.length > 0
          ? `<div class="mc-step-jumps">
              <div class="muted">Optional supplements (${selOptRem.length} — not required to pass):</div>
              ${selOptRem.slice(0, 8).map(u => `
                <div class="mc-jump-row">
                  <span><b class="mono">${h(u.id)}</b> ${h(u.title)} <span class="mc-chip muted">optional</span></span>
                  <button type="button" class="mc-btn" data-jump-v="${selCh.n}" data-jump-s="${h(u.id)}">Try ${h(u.id)} →</button>
                </div>`).join('')}
            </div>`
          : ''}
      </div>` : '';

    const decCards = DECISIONS.map(d => {
      const saved = decisions[d.id];
      const picked = saved ? saved.choice : '';
      return `
        <div class="mc-sub">
          <div class="mc-row-sb">
            <b>${h(d.title)}</b>
            ${picked ? `<span class="mc-chip proven">Picked: ${h(picked)}</span>` : '<span class="mc-chip started">Open</span>'}
          </div>
          <div class="muted">${h(d.desc)}</div>
          <div class="row">
            ${d.options.map(opt => `
              <button type="button" class="mc-btn ${picked === opt ? 'primary' : ''}" data-dec-id="${h(d.id)}" data-dec-opt="${h(opt)}">${h(opt)}</button>
            `).join('')}
            ${picked ? `<button type="button" class="mc-btn ghost" data-dec-send="${h(d.id)}">Send to Chat ↗</button>` : ''}
          </div>
        </div>`;
    }).join('');

    const studyRows = (snap.mlWiki && snap.mlWiki.studyTopics || []).map(t => `
      <div class="mc-sub">
        <div class="mc-row-sb">
          <b>${h(t.title)}</b>
          <span class="mc-chip ${t.status === 'mastered' ? 'proven' : 'started'}">${t.overall}%</span>
        </div>
        <div class="mc-bar"><div style="width:${Math.max(5, t.overall)}%;background:${t.status === 'mastered' ? 'var(--proven)' : 'var(--started)'}"></div></div>
        ${t.watchout ? `<div class="muted">${h(t.watchout)}</div>` : ''}
        <div class="row">
          <button type="button" class="mc-btn" data-open-obs="${h(t.relPath)}">Open in Obsidian</button>
          ${t.status !== 'mastered' ? `<button type="button" class="mc-btn ghost" data-chat-msg="Drill me on ${h(t.title)} using socratic-tutor, starting from my saved watch-outs.">Drill in Chat ↗</button>` : ''}
        </div>
      </div>`).join('');

    return `
      ${stageRail}
      <div class="mc-cols-2">
        <div class="mc-card">
          <div class="mc-head">
            <div><h3>Zero to Hero Curriculum (V1–V9)</h3><p class="muted">Click a chapter to inspect &amp; jump straight into any unrun exercise</p></div>
          </div>
          <div class="mc-stack">${chList}</div>
          ${chDetail}
        </div>
        <div class="mc-stack">
          <div class="mc-card">
            <div class="mc-head">
              <div><h3>Decision &amp; Action Inbox</h3><p class="muted">Picks save locally to data/mission_control.json · dispatch straight to chat</p></div>
            </div>
            <div class="mc-stack">${decCards}</div>
          </div>
          <div class="mc-card">
            <div class="mc-head">
              <div><h3>ML-Wiki Second Brain &amp; Mastery</h3><p class="muted">${snap.mlWiki.counts.total} pages (${snap.mlWiki.counts.concepts} concepts · ${snap.mlWiki.counts.sources} sources)</p></div>
              <button type="button" class="mc-btn" data-open-obs="study/index">Index</button>
            </div>
            <div class="mc-stack">${studyRows}</div>
          </div>
        </div>
      </div>`;
  }

  function renderGptLab(snap) {
    const runs = snap.runsV7 || [];
    const selRun = runs.find(r => r.id === state.selSample) || runs[runs.length - 1];
    const toggles = runs.map((r, i) => {
      const on = !state.enabledRuns || state.enabledRuns.has(r.id);
      const col = CHART_COLORS[i % CHART_COLORS.length];
      return `
        <button type="button" class="mc-btn ${on ? '' : 'dim'}" data-run-toggle="${h(r.id)}">
          <span class="mc-dot" style="background:${col}"></span>
          <b class="mono">${h(r.id)}</b> ${h(r.label)} <span class="mono muted">${(state.chartMetric === 'val' ? r.val : r.train).toFixed(3)}</span>
        </button>`;
    }).join('');

    const abRows = runs.map((r, i) => {
      const prev = i > 0 ? runs[i - 1].val : null;
      const d = prev != null ? (r.val - prev) : null;
      const col = CHART_COLORS[i % CHART_COLORS.length];
      return `
        <tr class="mc-click" data-pick-sample="${h(r.id)}">
          <td><span class="mc-dot" style="background:${col}"></span> <b class="mono">${h(r.id)}</b> ${h(r.label)}</td>
          <td class="num">${r.train.toFixed(4)}</td>
          <td class="num"><b>${r.val.toFixed(4)}</b></td>
          <td class="num ${d != null ? 'okc' : 'muted'}">${d != null ? d.toFixed(4) : 'base'}</td>
          <td class="num muted">${r.secs.toFixed(1)}s</td>
          <td><button type="button" class="mc-btn sm" data-jump-v="7" data-jump-s="${h(r.id)}">Open →</button></td>
        </tr>`;
    }).join('');

    const steps = (snap.v7Steps || []).filter(s => {
      if (state.v7Filter === 'passed') return s.ok;
      if (state.v7Filter === 'unrun') return !s.ok;
      if (state.v7Filter === 'train') return s.kind === 'train';
      if (state.v7Filter === 'manim') return s.manim;
      return true;
    });

    const fBtns = [
      ['all', `All (${(snap.v7Steps || []).length})`],
      ['unrun', `Unrun (${(snap.v7Steps || []).filter(s => !s.ok).length})`],
      ['train', `Train (${(snap.v7Steps || []).filter(s => s.kind === 'train').length})`],
      ['manim', `Manim (${(snap.v7Steps || []).filter(s => s.manim).length})`],
    ].map(([k, l]) => `<button type="button" class="mc-btn ${state.v7Filter === k ? 'primary' : ''}" data-v7-f="${k}">${l}</button>`).join('');

    return `
      <div class="mc-card">
        <div class="mc-head">
          <div><h3>V7 GPT Scaling Ladder — Live M1 Runs</h3><p class="muted">Direct from codealong/runs-07 · hover points to inspect exact step &amp; gap</p></div>
          <div class="row">
            <button type="button" class="mc-btn ${state.chartMetric === 'val' ? 'primary' : ''}" data-metric="val">Val Loss</button>
            <button type="button" class="mc-btn ${state.chartMetric === 'train' ? 'primary' : ''}" data-metric="train">Train Loss</button>
            <button type="button" class="mc-btn ${state.chartXAxis === 'pct' ? 'primary' : ''}" data-xaxis="pct">% Progress</button>
            <button type="button" class="mc-btn ${state.chartXAxis === 'step' ? 'primary' : ''}" data-xaxis="step">Raw Steps</button>
          </div>
        </div>
        <div class="row">${toggles}</div>
        <div class="mc-scroll">${renderLossSvg(runs)}</div>
        <div id="mc-chart-readout" class="mc-readout mono muted">Hover or tap any plotted point to inspect step, train/val loss, and generalization gap.</div>
      </div>
      <div class="mc-cols-2">
        <div class="mc-card">
          <div class="mc-head"><h3>Ablation Ladder</h3><span class="mc-chip proven">${runs.length} runs logged</span></div>
          <div class="tablewrap">
            <table>
              <thead><tr><th>Run</th><th>Train</th><th>Val</th><th>Δ Val</th><th>M1 Time</th><th></th></tr></thead>
              <tbody>${abRows}</tbody>
            </table>
          </div>
        </div>
        <div class="mc-card">
          <div class="mc-head">
            <h3>Tiny Shakespeare Emergence</h3>
            <div class="row">${runs.map(r => `<button type="button" class="mc-btn sm ${selRun && selRun.id === r.id ? 'primary' : ''}" data-pick-sample="${h(r.id)}">${h(r.id)}</button>`).join('')}</div>
          </div>
          ${selRun ? `
            <div class="mc-row-sb mono muted"><span><b>${h(selRun.id)} · ${h(selRun.label)}</b> (${selRun.secs}s)</span><span>val <b class="okc">${selRun.val.toFixed(4)}</b></span></div>
            <div class="mc-cols-2">
              <div><div class="muted">Before (step 0)</div><pre class="mc-pre">${h(selRun.before)}</pre></div>
              <div><div class="okc">After (trained)</div><pre class="mc-pre">${h(selRun.after)}</pre></div>
            </div>` : '<p class="muted">No sample available.</p>'}
        </div>
      </div>
      <div class="mc-card">
        <div class="mc-head">
          <div><h3>V7 Step Matrix</h3><p class="muted">Click Open on any card to jump directly into that exercise</p></div>
          <div class="row">${fBtns}</div>
        </div>
        <div class="mc-grid-3">
          ${steps.map(s => `
            <div class="mc-sub ${s.ok ? '' : 'warn'}">
              <div class="mc-row-sb">
                <span class="mono"><b>${h(s.id)}</b> <span class="mc-chip muted">${h(s.kind)}</span>${s.manim ? ' <span class="mc-chip started">3b1b</span>' : ''}</span>
                <span class="mono ${s.ok ? 'okc' : 'mc-warn-txt'}">${s.ok ? '✓ ' + h(s.checks) : '○ unrun'}</span>
              </div>
              <div>${h(s.title)}</div>
              <div class="mc-row-sb">
                <span class="mono muted">${s.secs != null ? s.secs + 's' : 'pending'}</span>
                <button type="button" class="mc-btn sm" data-jump-v="7" data-jump-s="${h(s.id)}">Open →</button>
              </div>
            </div>`).join('')}
        </div>
      </div>`;
  }

  function renderBalanceSvg(hist) {
    if (!hist || !hist.length) return '<p class="muted">No balance snapshots logged yet.</p>';
    const W = 540, H = 150, pad = { l: 56, r: 22, t: 16, b: 28 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const vals = hist.map(x => Number(x.balance || 0));
    const maxY = Math.max(100, Math.ceil(Math.max(...vals) / 100) * 100);
    const yPx = y => pad.t + ph * (1 - y / maxY);
    const xPx = i => pad.l + (hist.length === 1 ? pw / 2 : (i / (hist.length - 1)) * pw);

    let s = `<svg viewBox="0 0 ${W} ${H}" class="mc-svg" style="min-width:340px" role="img" aria-label="Colab CU balance history">`;
    [0, maxY / 2, maxY].forEach(yv => {
      const py = yPx(yv);
      s += `<line x1="${pad.l}" y1="${py}" x2="${W - pad.r}" y2="${py}" stroke="var(--line)" stroke-dasharray="3 4"/>`;
      s += `<text x="${pad.l - 6}" y="${py + 4}" text-anchor="end" fill="var(--muted)" font-size="12" font-family="var(--mono)">${Math.round(yv)}</text>`;
    });
    const pts = hist.map((x, i) => ({ x: xPx(i), y: yPx(Number(x.balance || 0)), ...x }));
    if (pts.length > 1) {
      const d = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
      s += `<path d="${d}" fill="none" stroke="var(--proven)" stroke-width="2.4" stroke-linejoin="round"/>`;
    }
    pts.forEach((p, i) => {
      s += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="4" fill="var(--proven)" stroke="var(--card)" stroke-width="1.2"/>`;
      if (i === 0 || i === pts.length - 1 || hist.length <= 6) {
        s += `<text x="${p.x.toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="12" font-family="var(--mono)">${h(String(p.ts || '').slice(5, 10))}</text>`;
      }
    });
    s += '</svg>';
    return s;
  }

  function renderCompute(snap) {
    const comp = snap.compute || { account: {}, summary: {}, runway: [], byGpu: [], sessions: [] };
    const acc = comp.account || {};
    const sum = comp.summary || {};
    const decs = snap.decisions || {};
    const savedQuota = decs.plan_quota_cu ? Number(decs.plan_quota_cu.choice) : null;
    const quota = (savedQuota && Number.isFinite(savedQuota) && savedQuota > 0) ? savedQuota : (acc.subTier === 2 ? 1000 : 200);
    const bal = acc.balance != null ? Number(acc.balance) : 0;
    const quotaPct = quota > 0 ? Math.min(100, Math.round((bal / quota) * 100)) : 0;
    const rollover = bal > quota ? (bal - quota) : 0;
    const usedFromQuota = Math.max(0, quota - bal);

    const allSessions = comp.sessions || [];
    const filtSessions = allSessions.filter(s => {
      if (state.computeFilter === 'ca_colab') return s.scope === 'code_along_colab';
      if (state.computeFilter === 'other_colab') return s.scope === 'other_colab';
      if (state.computeFilter === 'local_m1') return s.scope === 'local_m1';
      return true;
    });

    const fBtns = [
      ['all', `All (${allSessions.length})`],
      ['ca_colab', `Code-Along Colab (${sum.codeAlongColabRuns || 0})`],
      ['other_colab', `Other Colab (${sum.otherColabRuns || 0})`],
      ['local_m1', `Local M1 (${sum.localM1Runs || 0})`],
    ].map(([k, l]) => `<button type="button" class="mc-btn ${state.computeFilter === k ? 'primary' : ''}" data-comp-f="${k}">${l}</button>`).join('');

    const quotaPresets = [
      [100, 'Pro (100)'],
      [200, 'AI Pro (200)'],
      [600, 'Pro+ (600)'],
      [1000, 'Ultra 5x (1000)'],
      [2000, 'Ultra 20x (2000)'],
    ].map(([v, l]) => `<button type="button" class="mc-btn sm ${quota === v ? 'primary' : ''}" data-set-quota="${v}">${l}</button>`).join('');

    const maxGpuSecs = Math.max(1, ...(comp.byGpu || []).map(g => g.secs || 0));
    const activeAssigns = Array.isArray(acc.activeAssignments) ? acc.activeAssignments : [];
    const hasActiveVm = (Number(acc.active || 0) > 0) || activeAssigns.length > 0;

    return `
      <div class="mc-card">
        <div class="mc-head">
          <div>
            <h3>Subscription Plan &amp; Live Colab CU Quota</h3>
            <p class="muted">${h(acc.tierLabel || 'Unknown tier')} · Safety auto-kill cap: ${Math.round((acc.maxSecs || 1800) / 60)}m · Direct orphan guard: <code class="mono">ON</code></p>
          </div>
          <div class="row">
            <span class="mc-chip ${hasActiveVm ? 'started' : 'proven'}">${acc.active || 0} active VM · ${(acc.rate || 0).toFixed(2)} CU/hr</span>
            <button type="button" class="mc-btn ${hasActiveVm ? 'danger' : ''}" id="mc-kill-colab" ${state.killingColab ? 'disabled' : ''}>${state.killingColab ? 'Sweeping VMs…' : (hasActiveVm ? '✕ Kill Active VMs' : '✓ Sweep / Kill VMs')}</button>
            <button type="button" class="mc-btn primary" id="mc-refresh-cu" ${state.loading ? 'disabled' : ''}>↻ Refresh Live CU</button>
          </div>
        </div>
        ${hasActiveVm ? `
          <div class="mc-sub warn">
            <div class="mc-row-sb">
              <b class="mc-warn-txt">Active Colab VM Assignment${activeAssigns.length === 1 ? '' : 's'} Detected (${activeAssigns.length || acc.active || 0})</b>
              <button type="button" class="mc-btn danger sm" id="mc-kill-colab-banner" ${state.killingColab ? 'disabled' : ''}>Unassign All Now</button>
            </div>
            <div class="mono muted">${activeAssigns.length ? activeAssigns.map(a => `${h(a.endpoint)} (${h(a.accelerator || a.variant || 'GPU')})`).join(' · ') : 'Click Refresh Live CU to list endpoint IDs, or Unassign All Now to terminate immediately.'}</div>
          </div>` : ''}

        <div class="mc-grid-4">
          <div class="mc-sub active">
            <div class="mc-row-sb"><span class="muted">Live Balance</span><span class="mc-chip proven">LIVE</span></div>
            <div class="mc-big mono">${acc.balance != null ? acc.balance.toFixed(2) + ' CU' : 'Unavailable'}</div>
            <div class="muted mono">${rollover > 0 ? '+' + rollover.toFixed(2) + ' rollover above ' + quota : usedFromQuota.toFixed(2) + ' / ' + quota + ' used'}</div>
          </div>
          <div class="mc-sub">
            <div class="mc-row-sb"><span class="muted">Code-Along Colab</span><span class="mc-chip seen">${sum.codeAlongColabRuns || 0} runs</span></div>
            <div class="mc-big mono">${(sum.codeAlongColabCu || 0).toFixed(3)} CU</div>
            <div class="muted mono">${fmtDur(sum.codeAlongColabSecs || 0)} GPU time</div>
          </div>
          <div class="mc-sub">
            <div class="mc-row-sb"><span class="muted">Other Colab</span><span class="mc-chip muted">${sum.otherColabRuns || 0} runs</span></div>
            <div class="mc-big mono">${(sum.otherColabCu || 0).toFixed(3)} CU</div>
            <div class="muted mono">${fmtDur(sum.otherColabSecs || 0)} (incl. free tier)</div>
          </div>
          <div class="mc-sub">
            <div class="mc-row-sb"><span class="muted">Local M1 Runs</span><span class="mc-chip proven">0.00 CU</span></div>
            <div class="mc-big mono">${sum.localM1Runs || 0} runs</div>
            <div class="muted mono">${fmtDur(sum.localM1Secs || 0)} · Today ${(sum.todayCu || 0).toFixed(3)} / MTD ${(sum.mtdCu || 0).toFixed(3)} CU</div>
          </div>
        </div>

        <div class="mc-sub">
          <div class="mc-row-sb">
            <span><b>Monthly Plan Quota Baseline:</b> <span class="mono">${quota} CU</span> (${quotaPct}% available${rollover > 0 ? ', +' + rollover.toFixed(2) + ' CU rollover' : ''})</span>
            <div class="row">${quotaPresets}</div>
          </div>
          <div class="mc-bar"><div style="width:${quotaPct}%;background:var(--proven)"></div></div>
          <div class="mc-row-sb muted">
            <span>Eligible GPUs: ${(acc.eligibleGpus || []).map(g => `<span class="mc-chip seen">${h(g)}</span>`).join(' ')} ${(acc.eligibleTpus || []).length ? ' · TPUs: ' + acc.eligibleTpus.map(t => `<span class="mc-chip muted">${h(t)}</span>`).join(' ') : ''}</span>
            <span class="mono">Peak seen: ${acc.peakBalance || 0} CU</span>
          </div>
        </div>
      </div>

      <div class="mc-cols-2">
        <div class="mc-card">
          <div class="mc-head"><h3>GPU Runway &amp; Planned Budgets</h3><span class="mc-chip proven">At ${bal.toFixed(1)} CU</span></div>
          <div class="tablewrap">
            <table>
              <thead><tr><th>GPU</th><th>Rate</th><th>Runway</th><th>Planned Milestones</th></tr></thead>
              <tbody>
                ${(comp.runway || []).map(rw => `
                  <tr>
                    <td><b class="mono">${h(rw.gpu)}</b> ${rw.eligible ? '<span class="mc-chip proven">ok</span>' : ''}</td>
                    <td class="num">${rw.rateHr.toFixed(2)}/hr <span class="mc-chip ${rw.rateSource === 'live' ? 'proven' : 'muted'}">${rw.rateSource === 'live' ? 'live' : 'est'}</span></td>
                    <td class="num"><b>${rw.hoursLeft}h</b></td>
                    <td class="muted">${rw.gpu === 'A100' ? 'V9 GPT-2 124M ~90 CU (' + (bal ? ((90 / bal) * 100).toFixed(1) : '?') + '%)' : rw.gpu === 'T4' ? 'V7:i6 10.7M GPT ~1–3 CU' : rw.gpu === 'G4' ? 'Track 3 verify ~0.5 CU' : rw.gpu === 'H100' ? '1×H100 speedrun dev' : 'Fast mid-tier GPT'}</td>
                  </tr>`).join('')}
              </tbody>
            </table>
          </div>
        </div>

        <div class="mc-stack">
          <div class="mc-card">
            <div class="mc-head"><h3>Spend &amp; Time by Accelerator</h3><span class="mono muted">${allSessions.length} total runs</span></div>
            <div class="mc-stack">
              ${(comp.byGpu || []).map(g => `
                <div class="mc-sub">
                  <div class="mc-row-sb mono">
                    <span><b>${h(g.gpu)}</b> · ${g.sessions} run${g.sessions === 1 ? '' : 's'}</span>
                    <span>${fmtDur(g.secs)} · <b class="${g.cu > 0 ? 'mc-warn-txt' : 'okc'}">${g.cu.toFixed(3)} CU</b></span>
                  </div>
                  <div class="mc-bar"><div style="width:${Math.max(3, Math.round((g.secs / maxGpuSecs) * 100))}%;background:${g.gpu.startsWith('M1') ? 'var(--proven)' : 'var(--seen)'}"></div></div>
                </div>`).join('')}
            </div>
          </div>

          <div class="mc-card">
            <div class="mc-head"><h3>CU Balance History</h3><span class="mono muted">colab.log + live</span></div>
            <div class="mc-scroll">${renderBalanceSvg(acc.balanceHistory || [])}</div>
          </div>
        </div>
      </div>

      <div class="mc-card">
        <div class="mc-head">
          <div><h3>All Tracked Runs &amp; Sessions (${filtSessions.length})</h3><p class="muted">Unified ledger: ~/.config/code-along/colab_usage.jsonl + ~/.config/colab-cli/history/ + local M1 runs</p></div>
          <div class="row">${fBtns}</div>
        </div>
        <div class="tablewrap">
          <table>
            <thead><tr><th>Time (UTC)</th><th>Session / Step</th><th>Scope</th><th>Accelerator</th><th>Duration</th><th>CU</th><th>Status / Detail</th><th></th></tr></thead>
            <tbody>
              ${filtSessions.map(s => {
                const scBadge = s.scope === 'code_along_colab'
                  ? '<span class="mc-chip seen">Code-Along</span>'
                  : s.scope === 'other_colab'
                  ? '<span class="mc-chip started">Other Colab</span>'
                  : '<span class="mc-chip proven">Local M1</span>';
                const cuTxt = s.scope === 'local_m1'
                  ? '<span class="okc">0.000</span>'
                  : (s.cuMeasured ? `<b>−${s.cu.toFixed(3)}</b>` : `~${s.cu.toFixed(3)}`);
                return `
                  <tr>
                    <td class="num muted">${h(String(s.ts || '').replace('T', ' ').slice(0, 16) || '—')}</td>
                    <td class="mono"><b>${h(s.label)}</b></td>
                    <td>${scBadge}</td>
                    <td class="mono">${h(s.gpu)}</td>
                    <td class="num">${fmtDur(s.secs)}</td>
                    <td class="num">${cuTxt}</td>
                    <td class="muted">${h(s.status)} · ${h(s.detail)}</td>
                    <td>${s.video ? `<button type="button" class="mc-btn sm" data-jump-v="${s.video}" data-jump-s="${h(s.step || '')}">Open →</button>` : ''}</td>
                  </tr>`;
              }).join('')}
            </tbody>
          </table>
        </div>
      </div>`;
  }

  function renderSpeedrun(snap) {
    const sr = snap.speedrun || { head: 'unknown', runners: [] };
    const colabTxt = snap.colab && snap.colab.available
      ? `${snap.colab.balance != null ? snap.colab.balance.toFixed(1) + ' units' : 'ready'} · ${snap.colab.active || 0} active VM`
      : 'Check colab CLI';
    const techItems = SPEEDRUN_TECH.filter(t => state.techFilter === 'all' || t.cat === state.techFilter);
    const tBtns = [['all', 'All (9)'], ['optimizer', 'Optimizers'], ['arch', 'Architecture'], ['systems', 'Systems & FP8']]
      .map(([k, l]) => `<button type="button" class="mc-btn ${state.techFilter === k ? 'primary' : ''}" data-tech-f="${k}">${l}</button>`).join('');

    return `
      <div class="mc-cols-2">
        <div class="mc-card">
          <div class="mc-head">
            <div><h3>Modded-NanoGPT Target (3.28 FineWeb Val)</h3><p class="mono muted">~/code/modded-nanogpt · ${h(sr.head)}</p></div>
            <span class="mc-chip seen">67.7× FASTER</span>
          </div>
          <div class="mc-grid-3">
            <div class="mc-sub"><div class="muted">llm.c Baseline</div><div class="mc-big mono">45.0m</div><div class="muted">10B tokens</div></div>
            <div class="mc-sub active"><div class="seen">Record #360</div><div class="mc-big mono">39.9s</div><div class="muted">ANVIL2 · &lt;330M tok</div></div>
            <div class="mc-sub"><div class="muted">Track 3 Opt</div><div class="mc-big mono">Min Steps</div><div class="muted">Fixed arch/bsz</div></div>
          </div>
          <div class="mc-stack">
            <div><div class="mc-row-sb mono"><span>llm.c (2,700s)</span><span>1.0×</span></div><div class="mc-bar"><div style="width:100%;background:var(--muted)"></div></div></div>
            <div><div class="mc-row-sb mono"><span>ANVIL2 (39.9s)</span><span class="okc">67.7×</span></div><div class="mc-bar"><div style="width:2%;background:var(--proven)"></div></div></div>
          </div>
        </div>

        <div class="mc-card">
          <div class="mc-head"><h3>Compute Guardrails &amp; Grants</h3><span class="mc-chip proven">LIVE</span></div>
          <div class="mc-stack">
            <div class="mc-sub">
              <div class="mc-row-sb"><b>Google AI Pro (Colab)</b><span class="mc-chip proven">${h(colabTxt)}</span></div>
              <div class="muted">~90 units budgeted for Lesson 10 GPT-2 124M on A100 + G4 Track 3 smoke runs.</div>
            </div>
            <div class="mc-sub">
              <div class="mc-row-sb"><b>Modal Starter (H100)</b><span class="mc-chip started">$30/mo free</span></div>
              <div class="muted">1×H100 dev (~$0.70/run), 8×H100 Track 1 (~$4.20 cold / ~$1.05 warm).</div>
            </div>
            <div class="mc-sub">
              <div class="mc-row-sb"><b>Grants &amp; Sponsored Nodes</b><span class="mc-chip muted">PARKED</span></div>
              <div class="muted">Prime Intellect 8×H100 official timing, RL Residency, Nebius credits.</div>
            </div>
          </div>
        </div>
      </div>

      <div class="mc-cols-2">
        ${sr.runners.map(rn => `
          <div class="mc-card">
            <div class="mc-row-sb">
              <b class="mono">${h(rn.name)}</b>
              <span class="mc-chip ${rn.exists ? 'proven' : 'gap'}">${rn.exists ? rn.lines + ' lines ready' : 'missing'}</span>
            </div>
            <div class="muted">${rn.name.includes('modal')
              ? 'Zero-waste Modal 8×H100 runner with persistent FineWeb + FlashAttention-3 volume cache.'
              : 'Fail-fast Colab G4 10-step Track 3 verifier with torch==2.11 and zero CU leak.'}</div>
            <div class="row">
              ${rn.exists ? `<button type="button" class="mc-btn primary" data-open-file="${h(rn.absPath)}">Open in Side Pane</button>` : ''}
              <button type="button" class="mc-btn" data-chat-msg="Review ${h(rn.absPath)} before I spend any GPU budget on it.">Ask Agent to Review ↗</button>
            </div>
          </div>`).join('')}
      </div>

      <div class="mc-card">
        <div class="mc-head">
          <div><h3>Record #360 Innovation Stack</h3><p class="muted">Key techniques powering 39.9s GPT-2 speedrun</p></div>
          <div class="row">${tBtns}</div>
        </div>
        <div class="mc-grid-3">
          ${techItems.map(t => `
            <div class="mc-sub">
              <div class="mc-row-sb"><b>${h(t.name)}</b><span class="mc-chip ${t.cat === 'optimizer' ? 'seen' : t.cat === 'arch' ? 'proven' : 'started'}">${h(t.cat)}</span></div>
              <div class="muted">${h(t.desc)}</div>
            </div>`).join('')}
        </div>
      </div>`;
  }

  function renderManim(snap) {
    const m = snap.manim || { pilots: [], qaFiles: [], rendering: false };
    const pilotCards = m.pilots.map(p => {
      const selIdx = state.selBeats[p.slug] || 1;
      const beat = (p.beats || []).find(b => b.index === selIdx) || (p.beats || [])[0];
      const cuesInBeat = beat ? (p.microbeats || []).filter(mb => mb.start >= beat.start - 0.15 && mb.end <= beat.end + 0.15) : [];
      const stepParts = String(p.step || '').split(':');
      const vNum = Number(stepParts[0]) || 7;
      const sId = stepParts[1] || '';
      return `
        <div class="mc-card">
          <div class="mc-row-sb">
            <div>
              <span class="mc-chip seen">${h(p.step)}</span> <b>${h(p.title)}</b>
              <div class="mono muted">${p.width}×${p.height}@${p.fps} · ${h(p.ttsEngine)} · ${p.duration}s · ${(p.bytes / (1024 * 1024)).toFixed(2)} MiB</div>
            </div>
            <div class="row">
              <span class="mc-chip proven">${(p.microbeats || []).length} cues</span>
              ${sId ? `<button type="button" class="mc-btn sm" data-jump-v="${vNum}" data-jump-s="${h(sId)}">Step →</button>` : ''}
            </div>
          </div>
          <div class="mc-tl">
            ${(p.beats || []).map((b, i) => {
              const pct = p.duration ? ((b.end - b.start) / p.duration) * 100 : 25;
              return `<button type="button" class="mc-tl-seg ${b.index === selIdx ? 'sel' : ''}" style="width:${pct.toFixed(1)}%;background:${CHART_COLORS[i % CHART_COLORS.length]}" data-beat-slug="${h(p.slug)}" data-beat-idx="${b.index}">Ch${b.index}</button>`;
            }).join('')}
          </div>
          ${beat ? `
            <div class="mc-sub">
              <div class="mc-row-sb"><b>Ch ${beat.index} · ${h(beat.title)}</b><span class="mono muted">${beat.start.toFixed(1)}s–${beat.end.toFixed(1)}s</span></div>
              <div>${h(beat.caption)}</div>
              <div class="row">${cuesInBeat.map(mb => `<span class="mc-chip muted mono">${h(mb.id)}</span>`).join('')}</div>
            </div>` : ''}
        </div>`;
    }).join('');

    const qaList = (m.qaFiles || []).slice().sort((a, b) => (b.startsWith('check_') ? 1 : 0) - (a.startsWith('check_') ? 1 : 0));
    const pilotSteps = new Set(m.pilots.map(p => String(p.step || '').split(':')[1]));

    return `
      <div class="mc-card">
        <div class="mc-row-sb">
          <div>
            <span class="mc-chip ${m.rendering ? 'started' : 'proven'}">${m.rendering ? 'RENDER IN FLIGHT' : 'QA v4 READY · IDLE'}</span>
            <b style="margin-left:8px">Manim 3b1b Explainer Studio</b>
            <div class="muted">${m.pilots.length} pilots on disk · ${qaList.length} QA keyframes in <code class="mono">${h(m.qaDir)}</code></div>
          </div>
          <div class="row">
            <button type="button" class="mc-btn primary" data-chat-msg="Review the /tmp/qa_v4 keyframes, verify the 9/10 polish gate, and render final 720p60 with --engine gemini --clean-cache.">Render Gemini 720p60 ↗</button>
          </div>
        </div>
      </div>

      <div class="mc-cols-2">${pilotCards}</div>

      <div class="mc-cols-2">
        <div class="mc-card">
          <div class="mc-head">
            <div><h3>Inline QA v4 Keyframe Filmstrip (${qaList.length})</h3><p class="muted">Click any PNG to inspect directly inside Mission Control</p></div>
            ${state.selQaImg ? `<button type="button" class="mc-btn sm" data-open-file="${h(m.qaDir + '/' + state.selQaImg)}">Open PNG Tab</button>` : ''}
          </div>
          <div class="mc-qa-viewer">
            ${state.qaImgLoading
              ? '<div class="muted">Loading PNG…</div>'
              : state.qaImgUrl
              ? `<img src="${state.qaImgUrl}" alt="${h(state.selQaImg)}"/>`
              : `<button type="button" class="mc-btn primary" data-load-qa="${h(state.selQaImg || qaList[0] || '')}">Load Preview (${h(state.selQaImg || 'none')})</button>`}
          </div>
          <div class="mc-qa-pills">
            ${qaList.map(fn => `<button type="button" class="mc-btn sm ${state.selQaImg === fn ? 'primary' : ''}" data-load-qa="${h(fn)}">${h(fn.replace(/\.png$/, ''))}</button>`).join('')}
          </div>
        </div>

        <div class="mc-card">
          <div class="mc-head"><h3>V7 Video Coverage (${pilotSteps.size} / ${V7_MANIM_SLOTS.length})</h3></div>
          <div class="mc-grid-4">
            ${V7_MANIM_SLOTS.map(sid => `
              <button type="button" class="mc-slot ${pilotSteps.has(sid) ? 'ready' : ''}" data-jump-v="7" data-jump-s="${sid}">
                <b class="mono">${sid}</b><span>${pilotSteps.has(sid) ? 'pilot' : 'queue'}</span>
              </button>`).join('')}
          </div>
        </div>
      </div>`;
  }

  function renderOps(snap) {
    const sib = snap.siblings || { sessions: [], claims: [], handoffs: [] };
    const ops = snap.ops || { modified: [], untracked: [] };
    const maxDiff = Math.max(1, ...ops.modified.map(d => d.ins + d.del));

    const checkBtn = (id, label) => {
      const r = state.checks[id];
      const badge = !r ? '' : r.busy
        ? '<span class="mc-chip started">Running…</span>'
        : `<span class="mc-chip ${r.ok ? 'proven' : 'gap'}">${h(r.summary)}</span>`;
      return `
        <div class="mc-sub">
          <div class="mc-row-sb">
            <b>${label}</b>
            <div class="row">${badge}<button type="button" class="mc-btn sm" data-run-check="${id}" ${r && r.busy ? 'disabled' : ''}>Run</button></div>
          </div>
          ${r && r.tail ? `<pre class="mc-pre sm">${h(r.tail)}</pre>` : ''}
        </div>`;
    };

    return `
      <div class="mc-cols-2">
        <div class="mc-card">
          <div class="mc-head">
            <div><h3>Live Sibling Session Monitor (${sib.sessions.length})</h3><p class="muted">Auto-polled from fstack Cross-Session Relay beacons &amp; claims</p></div>
            <button type="button" class="mc-btn primary" data-chat-msg="Show fresh clickable conversation:// switch links and live runState for all my recent code-along sibling sessions.">Post Switch Links to Chat ↗</button>
          </div>
          <div class="mc-stack">
            ${sib.sessions.length ? sib.sessions.map(s => `
              <div class="mc-sub ${s.active ? 'active' : ''}">
                <div class="mc-row-sb">
                  <span><span class="mc-dot" style="background:${s.active ? 'var(--proven)' : 'var(--muted)'}"></span> <b class="mono">${h(s.shortId)}</b> <span class="mc-chip ${s.active ? 'proven' : 'muted'}">${s.active ? 'ACTIVE' : 'idle · ' + fmtAge(s.ageSec)}</span></span>
                  <div class="row">
                    <button type="button" class="mc-btn sm" data-relay-pick="${h(s.shortId)}">Target</button>
                    <button type="button" class="mc-btn sm" data-copy-id="${h(s.id)}">Copy ID</button>
                  </div>
                </div>
                <div class="mono muted">${s.files.length ? s.files.map(h).join(', ') : 'No file edits logged'}</div>
              </div>`).join('') : '<div class="muted">No sibling sessions logged in the last 24h.</div>'}
          </div>
          <form id="mc-relay-form" class="mc-relay-form">
            <input id="mc-relay-to" type="text" placeholder="Target prefix (blank = all)" value="${h(state.relayTarget)}"/>
            <input id="mc-relay-msg" type="text" placeholder="Push mid-flight handoff to sibling tab…" style="flex:1"/>
            <button type="submit" class="mc-btn primary">Relay Send</button>
          </form>
          ${state.relayStatus ? `<div class="mono muted">${h(state.relayStatus)}</div>` : ''}
        </div>

        <div class="mc-stack">
          <div class="mc-card">
            <div class="mc-head"><h3>Live Verification Runner</h3><span class="mc-chip proven">Safe Read-Only</span></div>
            <div class="mc-stack">
              ${checkBtn('code_along_tests', 'Code-Along Test Suite (tests/test_all.py)')}
              ${checkBtn('ml_wiki_links', 'ML-Wiki Link Check (scripts/check_links.py)')}
              ${checkBtn('cdn_probe', 'Cloudflare CDN Drift Probe')}
            </div>
          </div>

          <div class="mc-card">
            <div class="mc-head"><h3>M1 Air &amp; Build Caps</h3></div>
            <div class="mc-stack">
              <div>
                <div class="mc-row-sb mono"><span>dist/app.html</span><span class="okc">${ops.appHtmlMib} / ${ops.appCapMib} MiB</span></div>
                <div class="mc-bar"><div style="width:${Math.min(100, Math.round((ops.appHtmlMib / ops.appCapMib) * 100))}%;background:var(--proven)"></div></div>
              </div>
              <div>
                <div class="mc-row-sb mono"><span>Disk Free (/)</span><span class="${ops.diskFreeGib >= 6 ? 'okc' : 'noc'}">${ops.diskFreeGib} GiB free (${ops.diskUsedPct}% used)</span></div>
                <div class="mc-bar"><div style="width:${ops.diskUsedPct}%;background:var(--seen)"></div></div>
              </div>
              <div class="muted mono">ml-wiki dirty: ${snap.mlWiki.gitDirtyCount} · modded-nanogpt dirty: ${snap.speedrun.dirtyCount}</div>
            </div>
          </div>
        </div>
      </div>

      <div class="mc-card">
        <div class="mc-head">
          <div><h3>code-along Working Tree (${ops.modified.length} modified · ${ops.untracked.length} untracked)</h3><p class="mono muted">${h(ops.head)}</p></div>
          <div class="row"><span class="mc-chip proven">+${ops.totalIns}</span><span class="mc-chip gap">−${ops.totalDel}</span></div>
        </div>
        <div class="mc-stack">
          ${ops.modified.map(d => `
            <div class="mc-diff-row mono">
              <span class="mc-diff-file">${h(d.file)}</span>
              <div class="mc-bar" style="flex:1"><div style="width:${Math.max(3, Math.round(((d.ins + d.del) / maxDiff) * 100))}%;background:var(--proven)"></div></div>
              <span class="okc">+${d.ins}</span>
              <span class="noc">${d.del ? '−' + d.del : ''}</span>
            </div>`).join('')}
        </div>
      </div>`;
  }

  function render() {
    const root = document.getElementById('mc-root');
    if (!root || !state.open) return;
    const snap = state.snap;

    const header = `
      <div class="mc-topbar">
        <div>
          <div class="row">
            <span class="mc-chip proven">LIVE MCP APP</span>
            <span class="mono muted">${snap ? h(snap.ts) : 'Loading…'}</span>
            ${snap && snap.siblings && snap.siblings.activeCount ? `<span class="mc-chip started">${snap.siblings.activeCount} sibling active</span>` : ''}
            ${snap && snap.manim && snap.manim.rendering ? '<span class="mc-chip started">Manim Rendering</span>' : ''}
          </div>
          <h2>Road to GPT-2 Speedrun — Mission Control</h2>
        </div>
        <div class="row">
          <button type="button" class="mc-btn" id="mc-refresh" ${state.loading ? 'disabled' : ''}>${state.loading ? 'Refreshing…' : '↻ Refresh'}</button>
          <button type="button" class="mc-btn primary" id="mc-back">Back to Exercises</button>
        </div>
      </div>
      <div class="mc-tabs" role="tablist">
        ${MC_TABS.map(([id, lbl]) => `<button type="button" class="mc-tab ${state.tab === id ? 'active' : ''}" data-mc-tab="${id}">${lbl}</button>`).join('')}
      </div>
      <div id="mc-toast" class="mc-toast" ${state.toast ? '' : 'hidden'}>${h(state.toast)}</div>`;

    if (state.error && !snap) {
      root.innerHTML = header + `<div class="fb no"><b>Mission Control load failed</b><span>${h(state.error)}</span></div>`;
      wireEvents(root);
      return;
    }
    if (!snap) {
      root.innerHTML = header + '<div class="mc-card"><p class="muted">Collecting live telemetry across code-along, ml-wiki, modded-nanogpt, and sibling sessions…</p></div>';
      wireEvents(root);
      return;
    }

    const v7 = (snap.chapters || []).find(c => c.n === 7) || { passed: 0, total: 31, reqPassed: 0, reqTotal: 31, optPassed: 0, optTotal: 0 };
    const totReqP = snap.totals.reqPassed != null ? snap.totals.reqPassed : snap.totals.passed;
    const totReqT = snap.totals.reqTotal != null ? snap.totals.reqTotal : snap.totals.total;
    const totOptP = snap.totals.optPassed || 0;
    const totOptT = snap.totals.optTotal || 0;
    const v7ReqP = v7.reqPassed != null ? v7.reqPassed : v7.passed;
    const v7ReqT = v7.reqTotal != null ? v7.reqTotal : v7.total;
    const v7OptP = v7.optPassed || 0;
    const v7OptT = v7.optTotal || 0;
    const v7Pct = Math.round((v7ReqP / Math.max(1, v7ReqT)) * 100);
    const v7Sub = v7ReqP >= v7ReqT
      ? ('✓ Required done' + (v7OptT ? ` · +${v7OptP}/${v7OptT} opt` : ''))
      : (`${v7ReqT - v7ReqP} required left` + (v7OptT ? ` · +${v7OptP}/${v7OptT} opt` : ''));
    const bestRun = (snap.runsV7 || []).reduce((best, r) => (!best || r.val < best.val ? r : best), null);
    const kpis = `
      <div class="mc-grid-4">
        <div class="mc-kpi"><div class="mc-row-sb muted"><span>Foundations</span><span class="mono okc">${snap.totals.pct}%</span></div><div class="mc-big mono">${totReqP} / ${totReqT}</div><div class="muted">${totOptT ? `required · +${totOptP}/${totOptT} optional` : 'required steps'}</div><div class="mc-bar"><div style="width:${snap.totals.pct}%;background:var(--proven)"></div></div></div>
        <div class="mc-kpi"><div class="mc-row-sb muted"><span>V7 GPT</span><span class="mono ${v7ReqP >= v7ReqT ? 'okc' : 'seen'}">${v7Pct}%</span></div><div class="mc-big mono">${v7ReqP} / ${v7ReqT}</div><div class="muted">${v7Sub}</div></div>
        <div class="mc-kpi"><div class="mc-row-sb muted"><span>Colab CU Quota</span><span class="mono okc">${snap.compute && snap.compute.account && snap.compute.account.active ? snap.compute.account.active + ' active' : '0 active'}</span></div><div class="mc-big mono">${snap.compute && snap.compute.account && snap.compute.account.balance != null ? snap.compute.account.balance.toFixed(1) + ' CU' : '—'}</div><div class="muted">${snap.compute && snap.compute.summary ? snap.compute.summary.codeAlongColabCu.toFixed(3) + ' CU Code-Along · ' + snap.compute.summary.localM1Runs + ' M1 runs' : 'Click Compute & CU'}</div></div>
        <div class="mc-kpi"><div class="mc-row-sb muted"><span>Best V7 Val</span><span class="mono okc">${bestRun ? h(bestRun.id) : '—'}</span></div><div class="mc-big mono">${bestRun ? bestRun.val.toFixed(4) : '—'}</div><div class="muted">${snap.mlWiki.counts.total} wiki pages · ${snap.siblings.sessions.length} siblings</div></div>
      </div>`;

    let body = '';
    if (state.tab === 'overview') body = renderOverview(snap);
    else if (state.tab === 'gpt-lab') body = renderGptLab(snap);
    else if (state.tab === 'compute') body = renderCompute(snap);
    else if (state.tab === 'speedrun') body = renderSpeedrun(snap);
    else if (state.tab === 'manim') body = renderManim(snap);
    else if (state.tab === 'ops') body = renderOps(snap);

    root.innerHTML = header + kpis + body;
    wireEvents(root);
  }

  function wireEvents(root) {
    const ref = root.querySelector('#mc-refresh');
    if (ref) ref.addEventListener('click', () => fetchSnapshot({ probeCdn: state.tab === 'ops', refreshColab: state.tab === 'compute' }));
    const refCu = root.querySelector('#mc-refresh-cu');
    if (refCu) refCu.addEventListener('click', () => fetchSnapshot({ refreshColab: true }));
    const killBtn = root.querySelector('#mc-kill-colab');
    if (killBtn) killBtn.addEventListener('click', killColabVms);
    const killBanner = root.querySelector('#mc-kill-colab-banner');
    if (killBanner) killBanner.addEventListener('click', killColabVms);
    const back = root.querySelector('#mc-back');
    if (back) back.addEventListener('click', close);

    root.querySelectorAll('[data-mc-tab]').forEach(b => b.addEventListener('click', () => {
      state.tab = b.dataset.mcTab;
      render();
    }));
    root.querySelectorAll('[data-mc-ch]').forEach(b => b.addEventListener('click', () => {
      state.selChapter = Number(b.dataset.mcCh);
      render();
    }));
    root.querySelectorAll('[data-jump-v]').forEach(b => b.addEventListener('click', e => {
      e.stopPropagation();
      jumpToExercise(Number(b.dataset.jumpV), b.dataset.jumpS || undefined);
    }));
    root.querySelectorAll('[data-open-file]').forEach(b => b.addEventListener('click', () => openFile(b.dataset.openFile)));
    root.querySelectorAll('[data-open-obs]').forEach(b => b.addEventListener('click', () => openObs(b.dataset.openObs)));
    root.querySelectorAll('[data-chat-msg]').forEach(b => b.addEventListener('click', () => dispatchChat(b.dataset.chatMsg, 'Prompt')));
    root.querySelectorAll('[data-dec-id]').forEach(b => b.addEventListener('click', () => pickDecision(b.dataset.decId, b.dataset.decOpt)));
    root.querySelectorAll('[data-dec-send]').forEach(b => b.addEventListener('click', () => {
      const def = DECISIONS.find(d => d.id === b.dataset.decSend);
      const saved = state.snap && state.snap.decisions && state.snap.decisions[b.dataset.decSend];
      if (def && saved) dispatchChat(def.chatPrompt(saved.choice), def.title);
    }));
    root.querySelectorAll('[data-metric]').forEach(b => b.addEventListener('click', () => { state.chartMetric = b.dataset.metric; render(); }));
    root.querySelectorAll('[data-xaxis]').forEach(b => b.addEventListener('click', () => { state.chartXAxis = b.dataset.xaxis; render(); }));
    root.querySelectorAll('[data-run-toggle]').forEach(b => b.addEventListener('click', () => {
      const id = b.dataset.runToggle;
      if (!state.enabledRuns) state.enabledRuns = new Set((state.snap.runsV7 || []).map(r => r.id));
      if (state.enabledRuns.has(id) && state.enabledRuns.size > 1) state.enabledRuns.delete(id);
      else state.enabledRuns.add(id);
      render();
    }));
    root.querySelectorAll('[data-pick-sample]').forEach(b => b.addEventListener('click', () => { state.selSample = b.dataset.pickSample; render(); }));
    root.querySelectorAll('[data-v7-f]').forEach(b => b.addEventListener('click', () => { state.v7Filter = b.dataset.v7F; render(); }));
    root.querySelectorAll('[data-comp-f]').forEach(b => b.addEventListener('click', () => { state.computeFilter = b.dataset.compF; render(); }));
    root.querySelectorAll('[data-set-quota]').forEach(b => b.addEventListener('click', () => pickDecision('plan_quota_cu', b.dataset.setQuota)));
    root.querySelectorAll('[data-tech-f]').forEach(b => b.addEventListener('click', () => { state.techFilter = b.dataset.techF; render(); }));
    root.querySelectorAll('[data-beat-slug]').forEach(b => b.addEventListener('click', () => {
      state.selBeats[b.dataset.beatSlug] = Number(b.dataset.beatIdx);
      render();
    }));
    root.querySelectorAll('[data-load-qa]').forEach(b => b.addEventListener('click', () => loadQaImage(b.dataset.loadQa)));
    root.querySelectorAll('[data-run-check]').forEach(b => b.addEventListener('click', () => runCheck(b.dataset.runCheck)));
    root.querySelectorAll('[data-relay-pick]').forEach(b => b.addEventListener('click', () => {
      state.relayTarget = b.dataset.relayPick;
      const inp = root.querySelector('#mc-relay-to');
      if (inp) inp.value = state.relayTarget;
    }));
    root.querySelectorAll('[data-copy-id]').forEach(b => b.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(b.dataset.copyId); flashToast('Copied session ID ' + b.dataset.copyId.slice(0, 8)); }
      catch { flashToast('ID: ' + b.dataset.copyId); }
    }));
    root.querySelectorAll('.mc-pt').forEach(pt => {
      const show = () => {
        const ro = root.querySelector('#mc-chart-readout');
        if (!ro) return;
        const tr = Number(pt.dataset.tr), vl = Number(pt.dataset.vl);
        ro.textContent = `${pt.dataset.run} (${pt.dataset.label}) · step ${pt.dataset.step} · train ${tr.toFixed(4)} · val ${vl.toFixed(4)} · gap +${(vl - tr).toFixed(4)} · ${pt.dataset.secs}s`;
      };
      pt.addEventListener('mouseenter', show);
      pt.addEventListener('click', show);
    });
    const rForm = root.querySelector('#mc-relay-form');
    if (rForm) {
      rForm.addEventListener('submit', async e => {
        e.preventDefault();
        const to = (root.querySelector('#mc-relay-to')?.value || '').trim();
        const msg = (root.querySelector('#mc-relay-msg')?.value || '').trim();
        if (!msg) return;
        state.relayTarget = to;
        state.relayStatus = 'Sending handoff…';
        render();
        try {
          const r = await window.__CA_BRIDGE__.mcRelaySend(msg, to || undefined);
          state.relayStatus = r.ok ? 'Sent: ' + r.output : 'Error: ' + r.output;
        } catch (err) {
          state.relayStatus = 'Error: ' + String((err && err.message) || err);
        }
        render();
      });
    }
  }

  window.__CA_MC__ = {
    open,
    close,
    isOpen: () => state.open,
    refresh: () => fetchSnapshot(false),
  };
})();
