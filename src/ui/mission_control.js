(() => {
  const MC_TABS = [
    ['overview', 'Road Map & Queue'],
    ['gpt-lab', 'Unified Training Lab'],
    ['compute', 'Compute & CU'],
    ['speedrun', 'Speedrun Museum'],
    ['drills', 'Timed Socratic Drill'],
    ['manim', 'Manim 3b1b Studio'],
    ['ops', 'Siblings & Ops'],
  ];

  const SOCRATIC_DRILLS = [
    {
      id: 'muon',
      topic: 'Speedrun Optimizers',
      title: 'Muon 5-Step Newton-Schulz Loop',
      par: 120,
      prompt: 'From blank memory: write zeropower_via_newtonschulz5(G, steps=5) with the bfloat16 cast, tall-matrix transpose guard, Frobenius normalization, and quintic update.',
      ref: `def zeropower_via_newtonschulz5(G, steps=5):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.mT if G.size(-2) > G.size(-1) else X`,
    },
    {
      id: 'ddp',
      topic: 'V9 Distributed Training',
      title: 'DDP Micro-Step Sync + all_reduce Loss',
      par: 75,
      prompt: 'Write the micro-step gradient accumulation guard using model.require_backward_grad_sync and average loss_accum across ranks with dist.all_reduce.',
      ref: `for micro_step in range(grad_accum_steps):
    x, y = train_loader.next_batch()
    logits, loss = model(x, y)
    loss = loss / grad_accum_steps
    loss_accum += loss.detach()
    model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1)
    loss.backward()
dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)`,
    },
    {
      id: 'rope',
      topic: 'Speedrun Architecture',
      title: 'RoPE 2D Pair Rotation on (q, k)',
      par: 90,
      prompt: 'Split head_dim into halves (x1, x2) and apply rotary cos/sin rotation cleanly without allocating a full rotation matrix.',
      ref: `x1, x2 = x.chunk(2, dim=-1)
y1 = x1 * cos + x2 * sin
y2 = x1 * (-sin) + x2 * cos
return torch.cat((y1, y2), dim=-1)`,
    },
    {
      id: 'softcap',
      topic: 'Speedrun Logits',
      title: 'Logit Softcapping (Record #9 & #18)',
      par: 45,
      prompt: 'Write Gemma-2 / Modded-NanoGPT logit softcapping with cap=15.0 and explain why it stabilizes high-LR Muon training.',
      ref: `logits = 15.0 * torch.tanh(logits / 15.0)
# Bounds logits in (-15, 15) so softmax cannot saturate or produce huge CE gradient spikes.`,
    },
    {
      id: 'cwd',
      topic: 'Speedrun Optimizers',
      title: 'Cautious Weight Decay (Record #43 & #50)',
      par: 60,
      prompt: 'Write the sign-aligned mask update for Cautious Weight Decay so weight decay applies ONLY where update u and parameter p share the same sign.',
      ref: `mask = (u * p >= 0).to(p.dtype)
p.add_(p * mask, alpha=-lr * wd)
p.add_(u, alpha=-lr)
# Decays only coordinates where the update already shrinks |p|; avoids fighting active gradient signal.`,
    },
  ];

  const GPU_MODES = {
    l4: { label: 'Colab L4 (2.73 CU/hr · Measured Live)', rate: 2.73, unit: 'CU', sPerStep: 13.24, total: 3250 },
    a100: { label: 'Colab A100 Camp (11.77 CU/hr est · Pending Live Rate)', rate: 11.77, unit: 'CU', sPerStep: 3.1, total: 3250 },
    modal: { label: 'Modal 8×H100 ($31.6/hr · Track 1 ~2m warm / $1.05)', rate: 31.6, unit: '$', sPerStep: 0.08, total: 510 },
  };

  const MANIM_CH_NOTES = {
    v07: 'Parts A–I + c4b/d3b Encoder & Cross-Attention + 8 stacked train+Manim panels.',
    v08: 'Parts A–I including g2b regex pollution, GPT-4 recover_merges, SentencePiece.',
    v09: 'Parts A–G + Final Hour (H/I): FineWeb shards, torchrun DDP, HellaSwag, resume.',
    v10: 'Lesson 10 NanoChat 1 (11/15 Manim): Base, Mid-Training history, PR #582 SFT masking & forgetting.',
    v11: 'Lesson 11 NanoChat 2 (10/13 Manim): LLM psychology, tools, GRPO/DAPO & Discussion #558.',
    v12: 'Lesson 12 NanoChat 3 (7/12 Manim): KVCache SDPA/smear, RowState, sandbox, ChatCORE & Capstone.',
    v13: 'Track 1 NanoGPT Short (35/35, 45m → 39.9s): RoPE, Muon, FlexAttention, NorMuon, MUDD, XSA, ANVIL2.',
    v14: 'Track 3 Optimizer Arena & Track 2 350M (12/12): Stat-sig gate, Aux-β2, CWD, Tail-EMA, SOAP, μP.',
  };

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
      desc: 'All V07–V09 + Track 1 (V11) Manim 3b1b 720p60 Gemini TTS videos are rendered and ready.',
      options: ['Done (Rendered)', 'Needs Tweaks'],
      chatPrompt: c => c.startsWith('Done')
        ? 'Manim QA v4 is complete (V07–V09 + T1 720p60 Gemini TTS MP4s rendered).'
        : 'Manim QA v4 needs tweaks. Help me inspect the scenes.',
    },
    {
      id: 'cdn_deploy',
      title: 'Cloudflare Workers CDN Deploy',
      desc: 'Live CDN at code-along-assets.vietphuon.workers.dev serves Manim MP4s with HTTP 206 Range.',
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
    labMode: 'l4compare',
    gpuMode: 'l4',
    gpuSim: { running: false, sec: 0, step: 0, watchdog: 25 * 60, status: 'idle', timer: null },
    computeFilter: 'all',
    museumTrack: 't1',
    museumCat: 'all',
    museumQuery: '',
    museumSelIdx: { t1: null, t2: null, t3: null },
    drillIdx: 0,
    drillLeft: SOCRATIC_DRILLS[0].par,
    drillElapsed: 0,
    drillRunning: false,
    drillRevealed: false,
    drillStatus: '',
    drillDrafts: {},
    drillPbs: {},
    drillTimer: null,
    manimFilter: 'all',
    selManimSlug: null,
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

  function chCode(n, ch) {
    if (ch && ch.badge) return String(ch.badge);
    if (n === 13) return 'T1';
    if (n === 14) return 'T3';
    return n < 10 ? 'V0' + n : 'V' + n;
  }

  function fmtSecCompact(s) {
    const v = Number(s || 0);
    if (!Number.isFinite(v) || v < 0) return '0.0s';
    if (v >= 3600) return (v / 3600).toFixed(2) + 'h';
    if (v >= 120) return (v / 60).toFixed(2) + 'm';
    return v.toFixed(1) + 's';
  }

  function fmtHMS(sec) {
    const n = Number(sec || 0);
    const a = Number.isFinite(n) ? Math.max(0, Math.floor(n)) : 0;
    const hr = String(Math.floor(a / 3600)).padStart(2, '0');
    const mn = String(Math.floor((a % 3600) / 60)).padStart(2, '0');
    const sc = String(a % 60).padStart(2, '0');
    return `${hr}:${mn}:${sc}`;
  }

  function fmtMS(sec) {
    const n = Number(sec || 0);
    if (!Number.isFinite(n)) return '00:00';
    const neg = n < 0;
    const a = Math.abs(Math.trunc(n));
    return `${neg ? '-' : ''}${String(Math.floor(a / 60)).padStart(2, '0')}:${String(a % 60).padStart(2, '0')}`;
  }

  function mergeDrillPbs(a, b) {
    const out = {};
    for (const src of [a, b]) {
      if (!src || typeof src !== 'object') continue;
      for (const [k, raw] of Object.entries(src)) {
        const v = Number(raw);
        if (Number.isFinite(v) && v > 0 && (out[k] == null || v < out[k])) {
          out[k] = v;
        }
      }
    }
    return out;
  }

  function stopGpuSimTimer() {
    if (state.gpuSim.timer) {
      clearInterval(state.gpuSim.timer);
      state.gpuSim.timer = null;
    }
    state.gpuSim.running = false;
  }

  function stopDrillTimer() {
    if (state.drillTimer) {
      clearInterval(state.drillTimer);
      state.drillTimer = null;
    }
    state.drillRunning = false;
  }

  function fmtAge(sec) {
    if (sec == null) return '—';
    if (sec < 60) return sec + 's ago';
    if (sec < 3600) return Math.round(sec / 60) + 'm ago';
    return (sec / 3600).toFixed(1) + 'h ago';
  }

  function fmtDur(sec) {
    const s = Number(sec || 0);
    if (!Number.isFinite(s) || s < 0) return '0.0s';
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
    const cleanStep = step && String(step).includes(':') ? String(step).split(':')[1] : step;
    if (typeof window.__CA_JUMP__ === 'function') {
      const ok = await window.__CA_JUMP__(video, cleanStep);
      if (ok === false) {
        flashToast(`Chapter V${video} (${cleanStep || 'intro'}) is not built in this bundle yet.`);
        return;
      }
    } else {
      close();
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
      if (data && data.drills && data.drills.pbs) {
        state.drillPbs = mergeDrillPbs(data.drills.pbs, state.drillPbs);
      }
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
      if (!state.selManimSlug && data.manim && Array.isArray(data.manim.pilots) && data.manim.pilots.length) {
        state.selManimSlug = data.manim.pilots[0].slug;
      }
    } catch (e) {
      state.error = String((e && e.message) || e);
    } finally {
      state.loading = false;
      const ae = document.activeElement;
      const typing = ae && (ae.id === 'mc-museum-search' || ae.id === 'mc-drill-input' || ae.id === 'mc-relay-msg' || ae.id === 'mc-relay-to');
      if (!typing && !(state.tab === 'drills' && state.drillRunning)) render();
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

  function persistMcView(isOpen) {
    try {
      localStorage.setItem('ca-view', isOpen ? 'mc' : 'ex');
      if (isOpen && state.tab) localStorage.setItem('ca-mc-tab', state.tab);
    } catch {}
  }

  function open(tab) {
    if (tab && MC_TABS.some(t => t[0] === tab)) state.tab = tab;
    state.open = true;
    persistMcView(true);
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
    persistMcView(false);
    stopPoll();
    stopGpuSimTimer();
    stopDrillTimer();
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
    const currChs = chs.filter(c => c.track !== 'speedrun');
    const srChs = chs.filter(c => c.track === 'speedrun');
    const selCh = chs.find(c => c.n === state.selChapter) || currChs[6] || chs[0];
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
    const runners = (snap.speedrun && Array.isArray(snap.speedrun.runners)) ? snap.speedrun.runners : [];
    const runnersReady = runners.filter(r => r.exists).length;
    const runnersTotal = runners.length || 2;
    const stage2Pct = stage1Done ? 50 : Math.min(45, Math.round((v9ReqP / Math.max(1, v9ReqT)) * 45));
    const railChip = stage1Done
      ? '<span class="mc-chip proven">STAGE 1 DONE · STAGE 2 ACTIVE</span>'
      : `<span class="mc-chip seen">STAGE 1 · ${snap.totals.pct}%</span>`;

    const stageRail = `
      <div class="mc-card">
        <div class="mc-head">
          <div><h3>4-Stage GPT-2 Speedrun</h3><p class="muted">From hand-built autograd to 3.28 FineWeb val in &lt;40s on 8×H100</p></div>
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

    const renderChRow = c => {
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
            <span><b class="mono muted">${chCode(c.n, c)}</b> ${h(c.title)}</span>
            <span class="mc-row-gap">${badge} <b class="mono">${countTxt}</b></span>
          </div>
          <div class="mc-bar"><div style="width:${pct}%;background:${barCol}"></div></div>
        </button>`;
    };
    const chList = currChs.map(renderChRow).join('');
    const srList = srChs.map(renderChRow).join('');

    const selReqRem = selCh ? selCh.unpassed.filter(u => !u.optional) : [];
    const selOptRem = selCh ? selCh.unpassed.filter(u => u.optional) : [];
    const selReqTotal = selCh ? (selCh.reqTotal != null ? selCh.reqTotal : selCh.total) : 0;
    const chDetail = selCh ? `
      <div class="mc-drawer">
        <div class="mc-row-sb">
          <div>
            <b>${chCode(selCh.n, selCh)} · ${h(selCh.title)}</b>
            <span class="mono muted"> · ${selCh.kb} KB · ${selCh.panels} panels · ${h(selCh.gradeAt)}</span>
          </div>
          <button type="button" class="mc-btn primary" data-jump-v="${selCh.n}" data-jump-s="">Open ${chCode(selCh.n, selCh)} →</button>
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
              ${selReqRem.length > 8 ? `<div class="muted">… +${selReqRem.length - 8} more required steps in ${chCode(selCh.n, selCh)}.</div>` : ''}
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
        <div class="mc-stack">
          <div class="mc-card">
            <div class="mc-head">
              <div><h3>Zero to Hero Curriculum (V1–V${currChs.length || 10})</h3><p class="muted">Core lessons · click a chapter to inspect &amp; jump into any step</p></div>
            </div>
            <div class="mc-stack">${chList}</div>
            ${selCh && selCh.track !== 'speedrun' ? chDetail : ''}
          </div>
          ${srChs.length ? `
          <div class="mc-card">
            <div class="mc-head">
              <div><h3>Speedrun Tracks (${srChs.map(c => chCode(c.n, c)).join(' · ')})</h3><p class="muted">Separate competitive tracks · Track 1 Short, Track 3 Optimizer Arena &amp; Track 2 (350M)</p></div>
              <span class="mc-chip started">${(snap.speedrunTotals && snap.speedrunTotals.reqPassed) || 0}/${(snap.speedrunTotals && snap.speedrunTotals.reqTotal) || 0}</span>
            </div>
            <div class="mc-stack">${srList}</div>
            ${selCh && selCh.track === 'speedrun' ? chDetail : ''}
          </div>` : ''}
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
              <div><h3>ML-Wiki Second Brain &amp; Mastery</h3><p class="muted">${(snap.mlWiki && snap.mlWiki.counts && snap.mlWiki.counts.total) || 0} pages (${(snap.mlWiki && snap.mlWiki.counts && snap.mlWiki.counts.concepts) || 0} concepts · ${(snap.mlWiki && snap.mlWiki.counts && snap.mlWiki.counts.sources) || 0} sources)</p></div>
              <button type="button" class="mc-btn" data-open-obs="study/index">Index</button>
            </div>
            <div class="mc-stack">${studyRows}</div>
          </div>
        </div>
      </div>`;
  }

  function renderUnifiedLabSvg(mode, runsV7) {
    const W = 540, H = 190, padL = 46, padR = 16, padT = 18, padB = 30;
    let series = [];
    let note = '';
    if (mode === 'l4compare') {
      series = [
        { name: 'Stage 2 GPT-2 (L4 live)', color: 'var(--seen)', pts: [10.96, 10.82, 10.68, 10.52, 10.35, 10.20, 10.05, 9.92] },
        { name: 'Track 3 Muon (L4 live)', color: 'var(--proven)', pts: [10.83, 9.90, 9.05, 8.28, 7.62, 7.12, 6.72, 6.44] },
      ];
      note = 'Live Colab L4 telemetry (2.73 CU/hr): Track 3 dropped val loss <b>4.2× faster</b> (10.83 → 6.44) than vanilla Stage 2 GPT-2 (10.96 → 9.92) in 10 steps (0.38 CU total).';
    } else if (mode === 'v7') {
      const rB4 = (runsV7 || []).find(r => r.id === 'b4');
      const rD4 = (runsV7 || []).find(r => r.id === 'd4');
      const rI6 = (runsV7 || []).find(r => r.id === 'i6');
      const extractVals = (r, fb) => {
        if (!r || !Array.isArray(r.ticks)) return fb;
        const pts = r.ticks.map(t => Number(t && t[2])).filter(v => Number.isFinite(v));
        return pts.length >= 2 ? pts : fb;
      };
      series = [
        { name: 'V7 Bigram (b4)', color: 'var(--muted)', pts: extractVals(rB4, [4.2, 3.1, 2.75, 2.55, 2.49, 2.46]) },
        { name: 'V7 1-Head SA (d4)', color: 'var(--seen)', pts: extractVals(rD4, [4.1, 2.8, 2.45, 2.31, 2.25, 2.21]) },
        { name: 'V7 10.7M GPT (i6)', color: 'var(--proven)', pts: extractVals(rI6, [4.1, 2.4, 1.95, 1.72, 1.56, 1.48]) },
      ];
      note = 'V7 Tiny Shakespeare scaling ladder unified directly alongside V9 Stage 2 and T1/T3 Speedrun cloud runs.';
    } else {
      series = [
        { name: 'V9 124M Target (10B tok)', color: 'var(--seen)', pts: [10.96, 6.2, 4.4, 3.75, 3.45, 3.28] },
        { name: '3.28 GPT-2 Target', color: 'var(--started)', pts: [3.28, 3.28, 3.28, 3.28, 3.28, 3.28], dash: true },
      ];
      note = 'V9 GPT-2 124M target trajectory: Colab A100 Camp rate pending live benchmark; L4 1B-token milestone takes ~7.4h (~20 CU).';
    }
    const all = series.flatMap(s => s.pts);
    const minV = Math.min(...all) * 0.94, maxV = Math.max(...all) * 1.03;
    const y = v => padT + (1 - (v - minV) / Math.max(0.01, maxV - minV)) * (H - padT - padB);
    const paths = series.map(s => {
      const denom = Math.max(1, s.pts.length - 1);
      const x = i => padL + (i / denom) * (W - padL - padR);
      const d = s.pts.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ');
      return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.4" ${s.dash ? 'stroke-dasharray="5 4"' : ''}/>`;
    }).join('');
    const legend = series.map((s, idx) =>
      `<text x="${padL + idx * 170}" y="${H - 6}" font-size="11" font-family="var(--mono)" fill="${s.color}">■ ${h(s.name)}</text>`
    ).join('');
    const svg = `<svg viewBox="0 0 ${W} ${H}" class="mc-svg" role="img" aria-label="Unified training lab loss comparison">
      <line x1="${padL}" y1="${padT}" x2="${W - padR}" y2="${padT}" stroke="var(--line)" stroke-dasharray="3 3"/>
      <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--line)"/>
      <text x="${padL - 6}" y="${padT + 4}" text-anchor="end" font-size="11" font-family="var(--mono)" fill="var(--muted)">${maxV.toFixed(1)}</text>
      <text x="${padL - 6}" y="${H - padB + 4}" text-anchor="end" font-size="11" font-family="var(--mono)" fill="var(--muted)">${minV.toFixed(1)}</text>
      ${paths}${legend}
    </svg>`;
    return { svg, note };
  }

  function paintGpuWatchdogDom(root) {
    const scope = root || document.getElementById('mc-root');
    if (!scope) return;
    const cfg = GPU_MODES[state.gpuMode] || GPU_MODES.l4;
    const sim = state.gpuSim;
    const burned = (sim.sec / 3600) * cfg.rate;
    const rem = Math.max(0, (cfg.total - sim.step) * cfg.sPerStep);
    const pct = Math.min(100, (sim.step / Math.max(1, cfg.total)) * 100);
    const setTxt = (id, v) => { const n = scope.querySelector('#' + id); if (n) n.textContent = v; };
    setTxt('mc-gpu-elapsed', fmtHMS(sim.sec));
    setTxt('mc-gpu-eta', fmtHMS(rem));
    setTxt('mc-gpu-burn', cfg.unit === '$' ? `$${burned.toFixed(3)}` : `${burned.toFixed(3)} CU`);
    setTxt('mc-gpu-watchdog', fmtMS(sim.watchdog));
    setTxt('mc-gpu-step', String(sim.step));
    setTxt('mc-gpu-total', String(cfg.total));
    setTxt('mc-gpu-pct', `${pct.toFixed(1)}%`);
    const bar = scope.querySelector('#mc-gpu-bar');
    if (bar) bar.style.width = `${pct.toFixed(1)}%`;
    const chip = scope.querySelector('#mc-gpu-chip');
    const acct = state.snap && state.snap.compute && state.snap.compute.account;
    if (chip) {
      if (acct && acct.active > 0) {
        chip.textContent = `LIVE · ${Number(acct.rate || 0).toFixed(2)} CU/hr`;
        chip.className = 'mc-chip gap';
      } else if (sim.running) {
        chip.textContent = `SIM · ${cfg.rate} ${cfg.unit}/hr`;
        chip.className = 'mc-chip started';
      } else if (sim.status === 'paused') {
        chip.textContent = 'SIM PAUSED';
        chip.className = 'mc-chip started';
      } else if (sim.status === 'stopped') {
        chip.textContent = 'STOPPED · 0.00/hr';
        chip.className = 'mc-chip proven';
      } else {
        chip.textContent = 'IDLE · 0.00/hr';
        chip.className = 'mc-chip proven';
      }
    }
    const startBtn = scope.querySelector('#mc-gpu-start');
    if (startBtn) {
      startBtn.textContent = sim.running ? '⏸ Pause Sim' : (sim.sec > 0 ? '▶ Resume Sim' : '▶ Sim Live Run');
    }
  }

  function renderGptLab(snap) {
    const runs = snap.runsV7 || [];
    const selRun = runs.find(r => r.id === state.selSample) || runs[runs.length - 1];
    const uni = renderUnifiedLabSvg(state.labMode, runs);
    const cfg = GPU_MODES[state.gpuMode] || GPU_MODES.l4;
    const sim = state.gpuSim;
    const burned = (sim.sec / 3600) * cfg.rate;
    const rem = Math.max(0, (cfg.total - sim.step) * cfg.sPerStep);
    const pct = Math.min(100, (sim.step / Math.max(1, cfg.total)) * 100);
    const acct = snap.compute && snap.compute.account;
    const balTxt = acct && acct.balance != null ? `${Number(acct.balance).toFixed(2)} CU` : '—';
    const liveVmChip = acct && acct.active > 0
      ? `<span id="mc-gpu-chip" class="mc-chip gap">LIVE · ${Number(acct.rate || 0).toFixed(2)} CU/hr</span>`
      : sim.running
      ? `<span id="mc-gpu-chip" class="mc-chip started">SIM · ${cfg.rate} ${cfg.unit}/hr</span>`
      : sim.status === 'paused'
      ? '<span id="mc-gpu-chip" class="mc-chip started">SIM PAUSED</span>'
      : `<span id="mc-gpu-chip" class="mc-chip proven">${sim.status === 'stopped' ? 'STOPPED · 0.00/hr' : 'IDLE · 0.00/hr'}</span>`;

    const labBtns = [
      ['l4compare', 'Live L4: Track 3 vs Stage 2'],
      ['v7', `V7 Tiny GPT Ladder (${runs.length})`],
      ['v9', 'V9 GPT-2 124M (Target 3.28)'],
    ].map(([k, lbl]) => `<button type="button" class="mc-btn sm ${state.labMode === k ? 'primary' : ''}" data-lab-mode="${k}">${lbl}</button>`).join('');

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
      <div class="mc-cols-2-1">
        <div class="mc-card">
          <div class="mc-head">
            <div><h3>Unified Training Lab (V7 + V9 Stage 2 + T1/T3 Speedrun)</h3><p class="muted">Compare local M1 Tiny GPT, Stage 2 GPT-2 124M, and Track 3 Muon curves</p></div>
            <span class="mc-chip proven">LIVE L4 TELEMETRY</span>
          </div>
          <div class="row">${labBtns}</div>
          <div class="mc-scroll">${uni.svg}</div>
          <div class="mc-readout muted">${uni.note}</div>
        </div>

        <div class="mc-card">
          <div class="mc-head">
            <div><h3>Live GPU Timer &amp; Watchdog</h3><p class="muted">Hard auto-stop prevents idle CU leaks</p></div>
            ${liveVmChip}
          </div>
          <div class="mc-stack">
            <label class="muted mono" for="mc-gpu-mode" style="font-size:11.5px">GPU Execution Mode</label>
            <select id="mc-gpu-mode" class="mc-select">
              ${Object.entries(GPU_MODES).map(([k, m]) => `<option value="${k}" ${state.gpuMode === k ? 'selected' : ''}>${h(m.label)}</option>`).join('')}
            </select>
          </div>
          <div class="mc-grid-2">
            <div class="mc-sub"><div class="muted">Wall Elapsed</div><div id="mc-gpu-elapsed" class="mc-big mono tabular">${fmtHMS(sim.sec)}</div></div>
            <div class="mc-sub"><div class="muted">Est. Remaining</div><div id="mc-gpu-eta" class="mc-big mono tabular">${fmtHMS(rem)}</div></div>
            <div class="mc-sub"><div class="muted">Live Burn</div><div id="mc-gpu-burn" class="mc-big mono tabular mc-warn-txt">${cfg.unit === '$' ? '$' + burned.toFixed(3) : burned.toFixed(3) + ' CU'}</div></div>
            <div class="mc-sub"><div class="muted">Hard Auto-Stop</div><div id="mc-gpu-watchdog" class="mc-big mono tabular noc">${fmtMS(sim.watchdog)}</div></div>
          </div>
          <div class="mc-stack" style="gap:4px">
            <div class="mc-row-sb mono muted" style="font-size:12px">
              <span>Step <b id="mc-gpu-step" style="color:var(--fg)">${sim.step}</b> / <span id="mc-gpu-total">${cfg.total}</span></span>
              <span id="mc-gpu-pct">${pct.toFixed(1)}%</span>
            </div>
            <div class="mc-bar"><div id="mc-gpu-bar" style="width:${pct.toFixed(1)}%;background:var(--seen)"></div></div>
          </div>
          <div class="row">
            <button type="button" id="mc-gpu-start" class="mc-btn primary" style="flex:1">${sim.running ? '⏸ Pause Sim' : (sim.sec > 0 ? '▶ Resume Sim' : '▶ Sim Live Run')}</button>
            <button type="button" id="mc-gpu-reset" class="mc-btn" title="Reset simulator">↺</button>
            <button type="button" id="mc-gpu-stop" class="mc-btn danger">■ Kill VM</button>
          </div>
          <div class="muted" style="font-size:12px">Live balance: <b class="mono">${h(balTxt)}</b> · Auto-kill watchdog ensures idle VMs return to 0.00/hr.</div>
        </div>
      </div>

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
                    <td class="muted">${rw.gpu === 'A100' ? 'V9 GPT-2 124M ~90 CU (' + (bal > 0 ? ((90 / bal) * 100).toFixed(1) : '?') + '%)' : rw.gpu === 'T4' ? 'V7:i6 10.7M GPT ~1–3 CU' : rw.gpu === 'G4' ? 'Track 3 verify ~0.5 CU' : rw.gpu === 'H100' ? '1×H100 speedrun dev' : 'Fast mid-tier GPT'}</td>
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

  function museumRows(snap, track) {
    const recs = (snap && snap.speedrun && snap.speedrun.records) || {};
    return Array.isArray(recs[track]) ? recs[track] : [];
  }

  function museumSelectedIndex(snap, track) {
    const rows = museumRows(snap, track);
    if (!rows.length) return -1;
    const saved = state.museumSelIdx[track];
    if (saved != null && saved >= 0 && saved < rows.length) return saved;
    return rows.length - 1;
  }

  function museumFiltered(snap, track) {
    const rows = museumRows(snap, track);
    const q = (state.museumQuery || '').trim().toLowerCase();
    const cat = state.museumCat || 'all';
    return rows.map((r, i) => [r, i]).filter(([r]) => {
      const desc = String(r.desc || '').toLowerCase();
      const who = String(r.who || '').toLowerCase();
      const srRef = String(r.stepRef || r.v13 || r.v11 || '').toLowerCase();
      if (q && !desc.includes(q) && !who.includes(q) && !srRef.includes(q) && !String(r.num).includes(q)) return false;
      if (track === 't1') {
        if (cat === 'v11' && !(r.stepRef || r.v13 || r.v11)) return false;
        if (cat !== 'all' && cat !== 'v11' && r.cat !== cat) return false;
      } else if (track === 't2') {
        if (cat !== 'all' && cat !== 'v11' && r.cat !== cat) return false;
      } else if (track === 't3') {
        if (cat === 'rec' && !r.record) return false;
        if (cat === 'study' && r.record) return false;
      }
      return true;
    });
  }

  function renderMuseumChartSvg(snap, track, selIdx) {
    const rows = museumRows(snap, track);
    if (!rows.length) return '<p class="muted">No speedrun records parsed (check ~/code/modded-nanogpt).</p>';
    const W = 740, H = 185, padL = 58, padR = 18, padT = 16, padB = 28;
    const valOf = r => (track === 't3' ? Number(r.steps || 0) : Number(r.sec || 0));
    const vals = rows.map(valOf).filter(v => Number.isFinite(v) && v > 0);
    if (!vals.length) return '<p class="muted">No valid speedrun metrics to plot.</p>';
    const minV = Math.min(...vals), maxV = Math.max(...vals);
    const isLog = track !== 't3';
    const yMap = v => {
      const safeV = Math.max(0.1, v);
      const t = isLog
        ? (Math.log10(safeV) - Math.log10(Math.max(0.1, minV))) / Math.max(0.001, Math.log10(Math.max(0.1, maxV)) - Math.log10(Math.max(0.1, minV)))
        : (safeV - minV) / Math.max(1, maxV - minV);
      return padT + (1 - t) * (H - padT - padB);
    };
    const xMap = i => padL + (i / Math.max(1, rows.length - 1)) * (W - padL - padR);
    const pts = rows.map((r, i) => [xMap(i), yMap(valOf(r)), r, i]);
    const path = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
    const ticks = track === 't1'
      ? [2700, 600, 180, 60, minV]
      : track === 't2'
      ? [20880, 3600, 1500, minV]
      : [maxV, 5625, 3600, minV];
    const seenY = [];
    const grid = ticks.map(v => {
      const y = yMap(v);
      if (seenY.some(prev => Math.abs(prev - y) < 13)) return '';
      seenY.push(y);
      const lbl = track === 't3' ? String(Math.round(v)) : fmtSecCompact(v);
      return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--line)" stroke-dasharray="3 3"/>
              <text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" font-family="var(--mono)" fill="var(--muted)">${lbl}</text>`;
    }).join('');
    const dots = pts.map(([x, y, r, i]) => {
      const mapped = track === 't1' && (r.stepRef || r.v13 || r.v11);
      const isRec = track === 't3' && r.record;
      const sel = i === selIdx;
      const fill = sel ? 'var(--gap)' : (mapped || isRec) ? 'var(--proven)' : 'var(--seen)';
      const rad = sel ? 5.5 : (mapped || isRec) ? 3.5 : 2.6;
      const metric = track === 't3' ? `${r.steps} steps` : fmtSecCompact(r.sec);
      return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${rad}" fill="${fill}" class="mc-pt" data-museum-dot="${i}"><title>#${r.num} · ${metric} · ${h(r.desc)}</title></circle>`;
    }).join('');
    const footRight = track === 't1'
      ? `Latest (#${rows[rows.length - 1].num}) · Green = Mapped to Track 1 Step`
      : track === 't3'
      ? `Latest (#${rows[rows.length - 1].num}) · Green = World Record (!)`
      : `Latest (#${rows[rows.length - 1].num}) · Log-scale time`;
    return `<svg viewBox="0 0 ${W} ${H}" class="mc-svg" role="img" aria-label="Modded-NanoGPT world record progression curve">
      ${grid}
      <path d="${path}" fill="none" stroke="var(--seen)" stroke-width="2" opacity="0.85"/>
      ${dots}
      <text x="${padL}" y="${H - 6}" font-size="11" font-family="var(--mono)" fill="var(--muted)">Record #1 (Baseline)</text>
      <text x="${W - padR}" y="${H - 6}" text-anchor="end" font-size="11" font-family="var(--mono)" fill="var(--muted)">${h(footRight)}</text>
    </svg>`;
  }

  function renderMuseumTbodyHtml(snap, track, selIdx) {
    const filtered = museumFiltered(snap, track);
    if (!filtered.length) {
      return {
        countTxt: `Showing 0 of ${museumRows(snap, track).length} ${track.toUpperCase()} records`,
        html: '<tr><td colspan="5" class="muted">No matching records. Clear search or switch category filter.</td></tr>',
      };
    }
    const html = filtered.slice().reverse().map(([r, i]) => {
      const sel = i === selIdx;
      const metric = track === 't3' ? Number(r.steps || 0).toLocaleString() : fmtSecCompact(r.sec);
      const refKey = r.stepRef || r.v13 || r.v11;
      const v11Badge = track === 't1' && refKey
        ? `<span class="mc-chip proven">${h(refKey)}</span>`
        : track === 't3'
        ? `<span class="mc-chip ${r.record ? 'proven' : 'muted'}">${r.record ? '★ Record' : 'Study'}</span>`
        : '<span class="muted mono">Read/Diff</span>';
      return `<tr data-museum-row="${i}" class="mc-click ${sel ? 'mc-row-sel' : ''}">
        <td data-label="#" class="mono">#${r.num}</td>
        <td data-label="${track === 't3' ? 'Steps' : 'Time'}" class="num"><b>${metric}</b></td>
        <td data-label="Breakthrough">${h(r.desc)}</td>
        <td data-label="${track === 't3' ? 'Type' : 'T1 Map'}" class="mc-nowrap">${v11Badge}</td>
        <td data-label="Date" class="mono muted mc-nowrap">${h(r.date)}</td>
      </tr>`;
    }).join('');
    return {
      countTxt: `Showing ${filtered.length} of ${museumRows(snap, track).length} ${track.toUpperCase()} records`,
      html,
    };
  }

  function renderMuseumInspectorHtml(snap, track, selIdx) {
    const rows = museumRows(snap, track);
    const r = rows[selIdx] || rows[rows.length - 1];
    if (!r) {
      return '<div class="mc-card"><p class="muted">Select a record to inspect its breakthrough, PR, and Lesson 10 step.</p></div>';
    }
    const baseVal = track === 't3' ? 5625 : Number((rows[0] && rows[0].sec) || 1);
    const curVal = track === 't3' ? Number(r.steps || 1) : Number(r.sec || 1);
    const speedup = (baseVal / Math.max(0.1, curVal)).toFixed(2) + '×';
    const metric = track === 't3' ? `${Number(r.steps || 0).toLocaleString()} steps` : fmtSecCompact(r.sec);
    const prText = track === 't3'
      ? (r.pr ? `PR #${r.pr} · ${r.evidence || ''}` : (r.evidence || 'Baseline'))
      : (r.pr ? `PR #${r.pr}` : 'Direct commit');
    const refKey = r.stepRef || r.v13 || r.v11 || '';
    const refChNum = refKey ? Number(String(refKey).replace(/^v/i, '').split(':')[0]) || 13 : 13;
    const stepCode = refKey ? String(refKey).split(':')[1] || '' : '';
    const repoPath = (snap.speedrun && snap.speedrun.repoPath) || '';
    const logAbs = r.log && repoPath ? `${repoPath}/${r.log}` : '';
    return `
      <aside id="mc-museum-inspector" class="mc-card mc-sticky">
        <div class="mc-row-sb">
          <span class="label">Record Inspector</span>
          <span class="mc-chip seen">${track.toUpperCase()} #${r.num}</span>
        </div>
        <h3 style="margin:0;font-size:15px;line-height:1.35">${h(r.desc)}</h3>
        <div class="mc-grid-2">
          <div class="mc-sub"><div class="muted">Metric</div><div class="mc-big mono tabular">${h(metric)}</div></div>
          <div class="mc-sub"><div class="muted">vs Baseline</div><div class="mc-big mono tabular okc">${h(speedup)}</div></div>
        </div>
        <div class="mc-stack" style="gap:5px;font-size:12.5px">
          <div class="mc-row-sb"><span class="muted">Date</span><span class="mono">${h(r.date || '—')}</span></div>
          <div class="mc-row-sb"><span class="muted">Contributor</span><span class="mono" style="text-align:right">${h(r.who || '—')}</span></div>
          <div class="mc-row-sb"><span class="muted">Category</span><span class="mc-chip muted">${h((r.cat || 'opt').toUpperCase())}</span></div>
          <div class="mc-row-sb"><span class="muted">${track === 't3' ? 'Evidence / PR' : 'Upstream PR'}</span><span class="mono">${h(prText)}</span></div>
        </div>
        <div class="mc-sub">
          <b>Hands-On Code-Along Mapping</b>
          ${refKey
            ? `<div class="muted">Mapped to Track 1 step <code class="mono">${h(refKey)}</code>. Build and verify the local @@ABLATION@@ win on your Mac ($0).</div>
               <button type="button" class="mc-btn primary" data-jump-v="${refChNum}" data-jump-s="${h(stepCode)}">Jump to Track 1 Step (${h(refKey)}) ↗</button>`
            : `<div class="muted">${track === 't3'
                ? 'Track 3 optimizer benchmark entry. Explore Track 3 Optimizer Arena (T3) for hands-on steps.'
                : 'Reference-only record (PyTorch upgrade, re-timing, or H100 kernel micro-tune). Inspect the upstream log directly.'}</div>`}
          ${logAbs ? `<button type="button" class="mc-btn sm" data-open-file="${h(logAbs)}">Open Upstream Log in Side Pane</button>` : ''}
        </div>
      </aside>`;
  }

  function renderSpeedrun(snap) {
    const sr = snap.speedrun || { head: 'unknown', runners: [], records: { t1: [], t2: [], t3: [] }, counts: {} };
    const t1 = museumRows(snap, 't1');
    const t2 = museumRows(snap, 't2');
    const t3 = museumRows(snap, 't3');
    const track = state.museumTrack || 't1';
    const selIdx = museumSelectedIndex(snap, track);
    const t1Vals = t1.map(r => Number(r.sec || 0)).filter(v => Number.isFinite(v) && v > 0);
    const t2Vals = t2.map(r => Number(r.sec || 0)).filter(v => Number.isFinite(v) && v > 0);
    const t3Vals = t3.map(r => Number(r.steps || 0)).filter(v => Number.isFinite(v) && v > 0);
    const t1First = t1Vals.length ? t1Vals[0] : 2700;
    const t1Best = t1Vals.length ? Math.min(...t1Vals) : 39.9;
    const t2First = t2Vals.length ? t2Vals[0] : 20880;
    const t2Best = t2Vals.length ? Math.min(...t2Vals) : 1041;
    const t3Best = t3Vals.length ? Math.min(...t3Vals) : 2690;
    const t1Mapped = t1.filter(r => r.stepRef || r.v13 || r.v11).length;
    const totalCount = t1.length + t2.length + t3.length;

    const trackBtns = [
      ['t1', `Track 1 (${t1.length})`],
      ['t2', `Track 2 (${t2.length})`],
      ['t3', `Track 3 (${t3.length})`],
    ].map(([k, l]) => `<button type="button" class="mc-btn sm ${track === k ? 'primary' : ''}" data-museum-track="${k}">${l}</button>`).join('');

    const cats = track === 't3'
      ? [['all', 'All'], ['rec', '★ Records'], ['study', 'Studies']]
      : track === 't1'
      ? [['all', 'All'], ['v11', `T1 Coded (${t1Mapped})`], ['opt', 'Optimizer'], ['arch', 'Arch'], ['attn', 'Attn'], ['sys', 'Systems']]
      : [['all', 'All'], ['opt', 'Optimizer'], ['arch', 'Arch'], ['attn', 'Attn'], ['sys', 'Systems']];
    const catBtns = cats.map(([k, l]) => `<button type="button" class="mc-btn sm ${state.museumCat === k ? 'primary' : ''}" data-museum-cat="${k}">${l}</button>`).join('');

    const tb = renderMuseumTbodyHtml(snap, track, selIdx);
    const colabTxt = snap.colab && snap.colab.available
      ? `${snap.colab.balance != null ? snap.colab.balance.toFixed(1) + ' units' : 'ready'} · ${snap.colab.active || 0} active VM`
      : 'Check colab CLI';

    return `
      <div class="mc-grid-4">
        <div class="mc-kpi">
          <div class="muted">Track 1 Short (3.28 Val)</div>
          <div class="mc-big mono tabular">${fmtSecCompact(t1First)} → ${fmtSecCompact(t1Best)}</div>
          <div class="mono okc">${(t1First / Math.max(0.1, t1Best)).toFixed(1)}× faster · ${t1.length} logs</div>
        </div>
        <div class="mc-kpi">
          <div class="muted">Track 2 Medium (2.92 Val)</div>
          <div class="mc-big mono tabular">${fmtSecCompact(t2First)} → ${fmtSecCompact(t2Best)}</div>
          <div class="mono seen">${(t2First / Math.max(0.1, t2Best)).toFixed(1)}× faster · ${t2.length} logs</div>
        </div>
        <div class="mc-kpi">
          <div class="muted">Track 3 Min-Steps (Fixed Arch)</div>
          <div class="mc-big mono tabular">5,625 → ${t3Best.toLocaleString()}</div>
          <div class="mono mc-warn-txt">${(5625 / Math.max(1, t3Best)).toFixed(2)}× fewer steps · ${t3.length} logs</div>
        </div>
        <div class="mc-kpi">
          <div class="muted">Hands-On Track 1 Coverage</div>
          <div class="mc-big mono tabular">${t1Mapped} / ${t1.length || 94} mapped</div>
          <div class="muted">${totalCount} live records · ${h(sr.head.slice(0, 24))}</div>
        </div>
      </div>

      <div class="mc-card">
        <div class="mc-head">
          <div><h3>World-Record Progression Curve (${totalCount} Live Records)</h3><p class="muted">Click any point on the curve or table row to inspect its breakthrough, PR, and mapped Track 1 step</p></div>
          <div class="row">${trackBtns}</div>
        </div>
        <div id="mc-museum-chart" class="mc-scroll">${renderMuseumChartSvg(snap, track, selIdx)}</div>
      </div>

      <div class="mc-cols-2-1">
        <div class="mc-card">
          <div class="mc-museum-toolbar">
            <input id="mc-museum-search" type="search" class="mc-search" placeholder="Search records, Muon, XSA, @classiclarryd, FP8…" value="${h(state.museumQuery)}"/>
            <div class="row">${catBtns}</div>
          </div>
          <div id="mc-museum-count" class="mono muted" style="font-size:12px">${h(tb.countTxt)}</div>
          <div tabindex="0" role="region" aria-labelledby="mc-museum-caption" class="mc-table-wrap">
            <table class="mc-museum-table">
              <caption id="mc-museum-caption" class="sr-only">Modded-NanoGPT World Record Progression</caption>
              <thead>
                <tr>
                  <th>#</th>
                  <th style="text-align:right">${track === 't3' ? 'Steps' : 'Time'}</th>
                  <th>Breakthrough</th>
                  <th>${track === 't3' ? 'Type' : 'T1 Map'}</th>
                  <th>Date</th>
                </tr>
              </thead>
              <tbody id="mc-museum-tbody">${tb.html}</tbody>
            </table>
          </div>
        </div>

        ${renderMuseumInspectorHtml(snap, track, selIdx)}
      </div>

      <div class="mc-cols-2">
        ${(sr.runners || []).map(rn => `
          <div class="mc-card">
            <div class="mc-row-sb">
              <b class="mono">${h(rn.name)}</b>
              <span class="mc-chip ${rn.exists ? 'proven' : 'gap'}">${rn.exists ? rn.lines + ' lines ready' : 'missing'}</span>
            </div>
            <div class="muted">${rn.name.includes('modal')
              ? 'Zero-waste Modal 8×H100 runner with persistent FineWeb + FlashAttention-3 volume cache.'
              : 'Fail-fast Colab L4/A100 10-step Track 3 verifier with torch==2.11 and zero CU leak.'}</div>
            <div class="row">
              ${rn.exists ? `<button type="button" class="mc-btn primary" data-open-file="${h(rn.absPath)}">Open in Side Pane</button>` : ''}
              <button type="button" class="mc-btn" data-chat-msg="Review ${h(rn.absPath)} before I spend any GPU budget on it.">Ask Agent to Review ↗</button>
              <span class="mc-chip muted">${h(colabTxt)}</span>
            </div>
          </div>`).join('')}
      </div>`;
  }

  function paintDrillClockDom(root) {
    const scope = root || document.getElementById('mc-root');
    if (!scope) return;
    const d = SOCRATIC_DRILLS[state.drillIdx] || SOCRATIC_DRILLS[0];
    const clk = scope.querySelector('#mc-drill-clock');
    const bar = scope.querySelector('#mc-drill-pace');
    if (clk) {
      clk.textContent = fmtMS(state.drillLeft);
      clk.style.color = state.drillLeft < 0 ? 'var(--gap)' : 'var(--fg)';
    }
    if (bar) {
      const pct = Math.max(0, Math.min(100, (state.drillLeft / Math.max(1, d.par)) * 100));
      bar.style.width = `${pct.toFixed(1)}%`;
      bar.style.background = state.drillLeft < 0 ? 'var(--gap)' : pct < 30 ? 'var(--started)' : 'var(--proven)';
    }
    const startBtn = scope.querySelector('#mc-drill-start');
    if (startBtn) {
      startBtn.textContent = state.drillRunning ? '⏸ Pause Par' : (state.drillElapsed > 0 ? '▶ Resume Par' : '▶ Start Par Timer');
    }
  }

  function renderDrills(snap) {
    const persistedPbs = (snap && snap.drills && snap.drills.pbs) || {};
    const pbs = mergeDrillPbs(persistedPbs, state.drillPbs);
    const history = (snap && snap.drills && Array.isArray(snap.drills.history)) ? snap.drills.history : [];
    const d = SOCRATIC_DRILLS[state.drillIdx] || SOCRATIC_DRILLS[0];
    const pb = pbs[d.id];
    const pct = Math.max(0, Math.min(100, (state.drillLeft / Math.max(1, d.par)) * 100));
    const paceCol = state.drillLeft < 0 ? 'var(--gap)' : pct < 30 ? 'var(--started)' : 'var(--proven)';
    const draft = state.drillDrafts[d.id] || '';

    const queue = SOCRATIC_DRILLS.map((item, idx) => {
      const itemPb = pbs[item.id];
      const active = idx === state.drillIdx;
      return `
        <button type="button" class="mc-ch-row ${active ? 'sel' : ''}" data-drill-pick="${idx}">
          <div class="mc-row-sb">
            <b>${h(item.title)}</b>
            <span class="mono muted">Par ${fmtMS(item.par)}</span>
          </div>
          <div class="mc-row-sb" style="font-size:12px">
            <span class="muted">${h(item.topic)}</span>
            <span class="mono ${itemPb ? 'okc' : 'muted'}">${itemPb ? 'PB ' + fmtMS(itemPb) : 'No PB'}</span>
          </div>
        </button>`;
    }).join('');

    const recentRows = history.slice(-5).reverse().map(ev => {
      const sc = Number(ev.score);
      const safeScore = Number.isFinite(sc) ? Math.max(0, Math.min(5, Math.trunc(sc))) : 0;
      const el = Number(ev.elapsed);
      return `
      <div class="mc-row-sb mono" style="font-size:12px">
        <span><b>${h(ev.id)}</b> · ${safeScore}/5</span>
        <span class="muted">${Number.isFinite(el) && el > 0 ? fmtMS(el) : 'untimed'} · ${h(String(ev.at || '').slice(0, 10))}</span>
      </div>`;
    }).join('');

    return `
      <div class="mc-cols-1-2">
        <div class="mc-stack">
          <div class="mc-card">
            <div class="mc-head">
              <div><h3>Socratic Recall Queue (${SOCRATIC_DRILLS.length})</h3><p class="muted">Timers live here for blank-page mastery recall, never on first-pass lessons</p></div>
            </div>
            <div class="mc-stack">${queue}</div>
          </div>
          <div class="mc-card">
            <div class="mc-head"><h3>Recent Drill Logs</h3><span class="mc-chip muted">${history.length} saved</span></div>
            <div class="mc-stack">${recentRows || '<div class="muted">No drill runs persisted yet. Score a recall card to save PBs to data/mission_control.json.</div>'}</div>
          </div>
        </div>

        <div class="mc-card">
          <div class="mc-head">
            <div>
              <div class="mono muted" style="font-size:12px">Topic: ${h(d.topic)}</div>
              <h3 style="margin-top:2px">${h(d.title)}</h3>
            </div>
            <div class="row">
              <div class="mc-sub mc-clock-box">
                <div class="muted" style="font-size:11px">Par Countdown</div>
                <div id="mc-drill-clock" class="mc-big mono tabular" style="color:${state.drillLeft < 0 ? 'var(--gap)' : 'var(--fg)'}">${fmtMS(state.drillLeft)}</div>
              </div>
              <div class="mc-sub mc-clock-box">
                <div class="muted" style="font-size:11px">Personal Best</div>
                <div id="mc-drill-pb" class="mc-big mono tabular okc">${pb ? fmtMS(pb) : '—'}</div>
              </div>
            </div>
          </div>

          <div class="mc-bar"><div id="mc-drill-pace" style="width:${pct.toFixed(1)}%;background:${paceCol}"></div></div>
          <p class="muted" style="font-size:13.5px">${h(d.prompt)}</p>

          <textarea id="mc-drill-input" class="code" rows="8" placeholder="Write from blank memory or click Start Par Timer…">${h(draft)}</textarea>

          <div class="row">
            <button type="button" id="mc-drill-start" class="mc-btn primary">${state.drillRunning ? '⏸ Pause Par' : (state.drillElapsed > 0 ? '▶ Resume Par' : '▶ Start Par Timer')}</button>
            <button type="button" id="mc-drill-reset" class="mc-btn">Reset</button>
            <button type="button" id="mc-drill-reveal" class="mc-btn" style="border-color:var(--proven);color:var(--proven)">Reveal &amp; Self-Grade (0–5)</button>
          </div>

          <div id="mc-drill-answer" class="mc-sub" ${state.drillRevealed ? '' : 'hidden'}>
            <div class="mc-row-sb">
              <b>Reference Answer &amp; Mastery Score</b>
              <span id="mc-drill-msg" class="mono muted" style="font-size:12px">${h(state.drillStatus || (state.drillElapsed > 0 ? `Finished in ${fmtMS(state.drillElapsed)} (Par ${fmtMS(d.par)})` : 'Revealed without timer'))}</span>
            </div>
            <pre class="mc-pre" style="max-height:16em">${h(d.ref)}</pre>
            <div class="row">
              <span class="muted" style="font-size:12px">Self-grade &amp; persist:</span>
              <button type="button" class="mc-btn sm" data-drill-score="0">0</button>
              <button type="button" class="mc-btn sm" data-drill-score="1">1</button>
              <button type="button" class="mc-btn sm" data-drill-score="2">2</button>
              <button type="button" class="mc-btn sm" data-drill-score="3">3 · Recall Lag</button>
              <button type="button" class="mc-btn sm" style="border-color:var(--seen);color:var(--seen)" data-drill-score="4">4 · Clean Under Par</button>
              <button type="button" class="mc-btn sm" style="border-color:var(--proven);color:var(--proven)" data-drill-score="5">5 · Instant Mastery (Save PB)</button>
            </div>
          </div>
        </div>
      </div>`;
  }

  function renderManim(snap) {
    const m = snap.manim || { pilots: [], qaFiles: [], rendering: false, summary: {} };
    const pilots = Array.isArray(m.pilots) ? m.pilots : [];
    const sum = m.summary || {
      total: pilots.length,
      totalMib: 0,
      totalMinutes: 0,
      byChapter: {},
      phase2Queue: [],
      phase2Total: 46,
    };
    const byCh = sum.byChapter || {};
    const chKeys = Object.keys(byCh).sort();
    const p2Queue = Array.isArray(sum.phase2Queue) ? sum.phase2Queue : [];
    const p2Total = sum.phase2Total || 0;
    const grandTotal = (sum.total || 0) + p2Total;
    const filt = state.manimFilter || 'all';

    const chLabel = ck => (ck === 'v13' ? 'T1 (V13)' : ck === 'v14' ? 'T3 (V14)' : ck.toUpperCase());
    const chGroups = [
      ...chKeys.map(ck => ({
        id: ck,
        ch: ck,
        live: true,
        title: `${chLabel(ck)} Rendered (${byCh[ck].count}/${byCh[ck].count})`,
        status: 'RENDERED · 720p60',
        size: `${byCh[ck].mib} MiB · ${byCh[ck].minutes}m`,
        note: MANIM_CH_NOTES[ck] || 'Rendered 720p60 Gemini TTS Manim 3b1b scenes.',
      })),
      ...p2Queue.map(q => ({
        id: q.id,
        ch: 'p2',
        live: false,
        title: q.title,
        status: `QUEUED · ${q.estCost}`,
        size: `Est ${q.estMib}`,
        note: q.note,
      })),
    ];

    const visGroups = chGroups.filter(g => filt === 'all' || g.ch === filt);
    const filtBtns = [
      ['all', `All (${grandTotal})`],
      ...chKeys.map(ck => [ck, `${chLabel(ck)} (${byCh[ck].count}/${byCh[ck].count})`]),
      ...(p2Total > 0 ? [['p2', `Queue (${p2Total})`]] : []),
    ].map(([k, l]) => `<button type="button" class="mc-btn sm ${filt === k ? 'primary' : ''}" data-manim-f="${k}">${l}</button>`).join('');

    const sceneList = pilots.filter(p => filt === 'all' || filt === 'p2' || p.chapter === filt);
    const selPilot = sceneList.find(p => p.slug === state.selManimSlug) || sceneList[0] || pilots[0];
    const selBeatIdx = selPilot ? (state.selBeats[selPilot.slug] || 1) : 1;
    const beat = selPilot ? ((selPilot.beats || []).find(b => b.index === selBeatIdx) || (selPilot.beats || [])[0]) : null;
    const cuesInBeat = (selPilot && beat)
      ? (selPilot.microbeats || []).filter(mb => mb.start >= beat.start - 0.15 && mb.end <= beat.end + 0.15)
      : [];
    const selStepParts = selPilot ? String(selPilot.step || '').split(':') : [];
    const selVNum = Number(selStepParts[0]) || 7;
    const selSId = selStepParts[1] || '';

    const qaList = (m.qaFiles || []).slice().sort((a, b) => (b.startsWith('check_') ? 1 : 0) - (a.startsWith('check_') ? 1 : 0));

    return `
      <div class="mc-grid-4">
        <div class="mc-kpi">
          <div class="muted">Live CDN Coverage</div>
          <div class="mc-big mono tabular okc">${sum.total} / ${sum.total} (${sum.total ? '100%' : '0%'})</div>
          <div class="muted">${chKeys.map(ck => `${ck.toUpperCase()}: ${byCh[ck].count}`).join(' · ') || 'No assets scanned'}</div>
        </div>
        <div class="mc-kpi">
          <div class="muted">Total Runtime &amp; Size</div>
          <div class="mc-big mono tabular">${sum.totalMinutes} min</div>
          <div class="mono muted">${sum.totalMib} MiB · 720p60 H.264</div>
        </div>
        <div class="mc-kpi">
          <div class="muted">HTTP 206 Seeking</div>
          <div class="mc-big mono okc">${m.rendering ? 'RENDERING' : 'VERIFIED'}</div>
          <div class="muted">Cloudflare Range Worker live</div>
        </div>
        <div class="mc-kpi">
          <div class="muted">${p2Total > 0 ? 'Remaining Render Queue' : 'Render Queue Status'}</div>
          <div class="mc-big mono tabular ${p2Total > 0 ? '' : 'okc'}">${p2Total > 0 ? `~${p2Total} scenes` : '0 queued'}</div>
          <div class="mono ${p2Total > 0 ? 'seen' : 'okc'}">${p2Total > 0 ? 'Batch TTS · 0 RPD' : 'ALL COMPLETE · 720p60'}</div>
        </div>
      </div>

      <div class="mc-card">
        <div class="mc-head">
          <div>
            <h3>Chapter Breakdown (${chKeys.length} Manim Chapters)</h3>
            <p class="muted">Scanned live from assets/manim/v*_*.json · ${sum.total} rendered${p2Total > 0 ? ` + ${p2Total} queued` : ' (100% complete)'}</p>
          </div>
          <div class="row">${filtBtns}</div>
        </div>
        <div class="mc-grid-3">
          ${visGroups.map(g => `
            <div class="mc-sub ${g.live ? '' : 'warn'}">
              <div class="mc-row-sb">
                <b>${h(g.title)}</b>
                <span class="mc-chip ${g.live ? 'proven' : 'started'}">${h(g.status)}</span>
              </div>
              <div class="mono muted">${h(g.size)}</div>
              <div class="muted">${h(g.note)}</div>
            </div>`).join('')}
        </div>
      </div>

      <div class="mc-cols-2">
        <div class="mc-card">
          <div class="mc-head">
            <div><h3>Scene Browser (${sceneList.length} rendered)</h3><p class="muted">Pick any rendered 3b1b explainer to inspect beats &amp; jump to step</p></div>
          </div>
          <div class="mc-qa-pills" style="max-height:220px">
            ${sceneList.map(p => `<button type="button" class="mc-btn sm ${selPilot && selPilot.slug === p.slug ? 'primary' : ''}" data-manim-pick="${h(p.slug)}">${h(p.slug)}</button>`).join('')}
          </div>
          ${selPilot ? `
            <div class="mc-sub">
              <div class="mc-row-sb">
                <div>
                  <span class="mc-chip seen">${h(selPilot.step)}</span> <b>${h(selPilot.title)}</b>
                  <div class="mono muted">${selPilot.width}×${selPilot.height}@${selPilot.fps} · ${h(selPilot.ttsEngine)} · ${selPilot.duration}s · ${(selPilot.bytes / (1024 * 1024)).toFixed(2)} MiB</div>
                </div>
                <div class="row">
                  <span class="mc-chip proven">${(selPilot.microbeats || []).length} cues</span>
                  ${selSId ? `<button type="button" class="mc-btn sm" data-jump-v="${selVNum}" data-jump-s="${h(selSId)}">Step →</button>` : ''}
                </div>
              </div>
              <div class="mc-tl">
                ${(selPilot.beats || []).map((b, i) => {
                  const pct = selPilot.duration ? Math.max(0, ((Number(b.end || 0) - Number(b.start || 0)) / selPilot.duration) * 100) : 25;
                  return `<button type="button" class="mc-tl-seg ${b.index === selBeatIdx ? 'sel' : ''}" style="width:${pct.toFixed(1)}%;background:${CHART_COLORS[i % CHART_COLORS.length]}" data-beat-slug="${h(selPilot.slug)}" data-beat-idx="${b.index}">Ch${b.index}</button>`;
                }).join('')}
              </div>
              ${beat ? `
                <div class="mc-stack" style="gap:4px">
                  <div class="mc-row-sb"><b>Ch ${beat.index} · ${h(beat.title)}</b><span class="mono muted">${Number(beat.start || 0).toFixed(1)}s–${Number(beat.end || 0).toFixed(1)}s</span></div>
                  <div>${h(beat.caption)}</div>
                  <div class="row">${cuesInBeat.map(mb => `<span class="mc-chip muted mono">${h(mb.id)}</span>`).join('')}</div>
                </div>` : ''}
            </div>` : '<p class="muted">No rendered Manim metadata found in assets/manim/.</p>'}
        </div>

        <div class="mc-card">
          <div class="mc-head">
            <div><h3>Inline QA Keyframe Filmstrip (${qaList.length})</h3><p class="muted">Inspect local QA PNGs in <code class="mono">${h(m.qaDir)}</code></p></div>
            ${state.selQaImg ? `<button type="button" class="mc-btn sm" data-open-file="${h(m.qaDir + '/' + state.selQaImg)}">Open PNG Tab</button>` : ''}
          </div>
          <div class="mc-qa-viewer">
            ${state.qaImgLoading
              ? '<div class="muted">Loading PNG…</div>'
              : state.qaImgUrl
              ? `<img src="${h(state.qaImgUrl)}" alt="${h(state.selQaImg)}"/>`
              : qaList.length
              ? `<button type="button" class="mc-btn primary" data-load-qa="${h(state.selQaImg || qaList[0])}">Load Preview (${h(state.selQaImg || qaList[0])})</button>`
              : `<div class="muted">No local /tmp/qa_v4 keyframes present. ${sum.total} rendered Manim scenes indexed dynamically.</div>`}
          </div>
          ${qaList.length ? `<div class="mc-qa-pills">${qaList.map(fn => `<button type="button" class="mc-btn sm ${state.selQaImg === fn ? 'primary' : ''}" data-load-qa="${h(fn)}">${h(fn.replace(/\.png$/, ''))}</button>`).join('')}</div>` : ''}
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
                <div class="mc-row-sb mono"><span>dist/app.html</span><span class="okc">${ops.appHtmlMib || 0} / ${ops.appCapMib || 1.8} MiB</span></div>
                <div class="mc-bar"><div style="width:${Math.min(100, Math.round(((ops.appHtmlMib || 0) / (ops.appCapMib || 1.8)) * 100))}%;background:var(--proven)"></div></div>
              </div>
              <div>
                <div class="mc-row-sb mono"><span>Disk Free (/)</span><span class="${(ops.diskFreeGib || 0) >= 6 ? 'okc' : 'noc'}">${ops.diskFreeGib || 0} GiB free (${ops.diskUsedPct || 0}% used)</span></div>
                <div class="mc-bar"><div style="width:${Math.min(100, Math.max(0, ops.diskUsedPct || 0))}%;background:var(--seen)"></div></div>
              </div>
              <div class="muted mono">ml-wiki dirty: ${(snap.mlWiki && snap.mlWiki.gitDirtyCount) || 0} · modded-nanogpt dirty: ${(snap.speedrun && snap.speedrun.dirtyCount) || 0}</div>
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
          <h2>GPT-2 Speedrun — Mission Control</h2>
        </div>
        <div class="row">
          <button type="button" class="mc-btn" id="mc-refresh" ${state.loading ? 'disabled' : ''}>${state.loading ? 'Refreshing…' : '↻ Refresh'}</button>
          <button type="button" class="mc-btn primary" id="mc-back">Back to Exercises</button>
        </div>
      </div>
      <div class="mc-tabs" role="tablist" aria-label="Mission Control sections">
        ${MC_TABS.map(([id, lbl]) => `<button type="button" role="tab" id="mc-tab-${id}" class="mc-tab ${state.tab === id ? 'active' : ''}" aria-selected="${state.tab === id ? 'true' : 'false'}" tabindex="${state.tab === id ? '0' : '-1'}" data-mc-tab="${id}">${lbl}</button>`).join('')}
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
        <div class="mc-kpi"><div class="mc-row-sb muted"><span>Best V7 Val</span><span class="mono okc">${bestRun ? h(bestRun.id) : '—'}</span></div><div class="mc-big mono">${bestRun ? bestRun.val.toFixed(4) : '—'}</div><div class="muted">${(snap.mlWiki && snap.mlWiki.counts && snap.mlWiki.counts.total) || 0} wiki pages · ${(snap.siblings && snap.siblings.sessions && snap.siblings.sessions.length) || 0} siblings</div></div>
      </div>`;

    let body = '';
    if (state.tab === 'overview') body = renderOverview(snap);
    else if (state.tab === 'gpt-lab') body = renderGptLab(snap);
    else if (state.tab === 'compute') body = renderCompute(snap);
    else if (state.tab === 'speedrun') body = renderSpeedrun(snap);
    else if (state.tab === 'drills') body = renderDrills(snap);
    else if (state.tab === 'manim') body = renderManim(snap);
    else if (state.tab === 'ops') body = renderOps(snap);

    root.innerHTML = header + kpis + `<div role="tabpanel" aria-labelledby="mc-tab-${state.tab}" class="mc-stack">${body}</div>`;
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

    const tabEls = [...root.querySelectorAll('[data-mc-tab]')];
    tabEls.forEach((b, idx) => {
      b.addEventListener('click', () => {
        state.tab = b.dataset.mcTab;
        persistMcView(true);
        render();
        const cur = root.querySelector(`[data-mc-tab="${state.tab}"]`);
        if (cur && cur.scrollIntoView) cur.scrollIntoView({ block: 'nearest', inline: 'nearest' });
      });
      b.addEventListener('keydown', e => {
        let next = -1;
        if (e.key === 'ArrowRight') next = (idx + 1) % tabEls.length;
        else if (e.key === 'ArrowLeft') next = (idx - 1 + tabEls.length) % tabEls.length;
        else if (e.key === 'Home') next = 0;
        else if (e.key === 'End') next = tabEls.length - 1;
        if (next >= 0) {
          e.preventDefault();
          state.tab = tabEls[next].dataset.mcTab;
          persistMcView(true);
          render();
          const cur = root.querySelector(`[data-mc-tab="${state.tab}"]`);
          if (cur) {
            cur.focus();
            if (cur.scrollIntoView) cur.scrollIntoView({ block: 'nearest', inline: 'nearest' });
          }
        }
      });
    });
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
    root.querySelectorAll('[data-lab-mode]').forEach(b => b.addEventListener('click', () => { state.labMode = b.dataset.labMode; render(); }));

    const gpuModeSel = root.querySelector('#mc-gpu-mode');
    if (gpuModeSel) {
      gpuModeSel.addEventListener('change', () => {
        state.gpuMode = gpuModeSel.value;
        const cfg = GPU_MODES[state.gpuMode] || GPU_MODES.l4;
        state.gpuSim.step = Math.min(state.gpuSim.step, cfg.total);
        paintGpuWatchdogDom(root);
      });
    }
    const gpuStartBtn = root.querySelector('#mc-gpu-start');
    if (gpuStartBtn) {
      gpuStartBtn.addEventListener('click', () => {
        const sim = state.gpuSim;
        if (sim.running) {
          stopGpuSimTimer();
          sim.status = 'paused';
          paintGpuWatchdogDom(root);
        } else {
          const curCfg = GPU_MODES[state.gpuMode] || GPU_MODES.l4;
          if (sim.watchdog <= 0 || sim.step >= curCfg.total) {
            sim.sec = 0;
            sim.step = 0;
            sim.watchdog = 25 * 60;
          }
          sim.running = true;
          sim.status = 'running';
          sim.timer = setInterval(() => {
            const cfg = GPU_MODES[state.gpuMode] || GPU_MODES.l4;
            sim.sec += 4;
            sim.step = Math.min(cfg.total, sim.step + (cfg.sPerStep < 1 ? 15 : 1));
            sim.watchdog = Math.max(0, sim.watchdog - 4);
            if (sim.watchdog === 0 || sim.step >= cfg.total) {
              stopGpuSimTimer();
              sim.status = 'stopped';
            }
            paintGpuWatchdogDom();
          }, 500);
          paintGpuWatchdogDom(root);
        }
      });
    }
    const gpuResetBtn = root.querySelector('#mc-gpu-reset');
    if (gpuResetBtn) {
      gpuResetBtn.addEventListener('click', () => {
        stopGpuSimTimer();
        state.gpuSim.sec = 0;
        state.gpuSim.step = 0;
        state.gpuSim.watchdog = 25 * 60;
        state.gpuSim.status = 'idle';
        paintGpuWatchdogDom(root);
      });
    }
    const gpuStopBtn = root.querySelector('#mc-gpu-stop');
    if (gpuStopBtn) {
      gpuStopBtn.addEventListener('click', () => {
        stopGpuSimTimer();
        state.gpuSim.sec = 0;
        state.gpuSim.step = 0;
        state.gpuSim.watchdog = 25 * 60;
        state.gpuSim.status = 'stopped';
        paintGpuWatchdogDom(root);
        const acct = state.snap && state.snap.compute && state.snap.compute.account;
        if (acct && acct.active > 0) {
          killColabVms();
        } else {
          flashToast('Watchdog stopped · verified 0.00/hr burn.');
        }
      });
    }

    const wireMuseumRows = () => {
      root.querySelectorAll('[data-museum-row]').forEach(tr => tr.addEventListener('click', () => {
        state.museumSelIdx[state.museumTrack] = Number(tr.dataset.museumRow);
        render();
      }));
    };
    wireMuseumRows();
    root.querySelectorAll('[data-museum-dot]').forEach(c => c.addEventListener('click', () => {
      state.museumSelIdx[state.museumTrack] = Number(c.dataset.museumDot);
      render();
    }));
    root.querySelectorAll('[data-museum-track]').forEach(b => b.addEventListener('click', () => {
      state.museumTrack = b.dataset.museumTrack;
      state.museumCat = 'all';
      render();
    }));
    root.querySelectorAll('[data-museum-cat]').forEach(b => b.addEventListener('click', () => {
      state.museumCat = b.dataset.museumCat;
      render();
    }));
    const mSearch = root.querySelector('#mc-museum-search');
    if (mSearch) {
      mSearch.addEventListener('input', () => {
        state.museumQuery = mSearch.value;
        const tb = renderMuseumTbodyHtml(state.snap, state.museumTrack, museumSelectedIndex(state.snap, state.museumTrack));
        const tbodyEl = root.querySelector('#mc-museum-tbody');
        const countEl = root.querySelector('#mc-museum-count');
        if (tbodyEl) tbodyEl.innerHTML = tb.html;
        if (countEl) countEl.textContent = tb.countTxt;
        wireMuseumRows();
      });
    }

    root.querySelectorAll('[data-drill-pick]').forEach(b => b.addEventListener('click', () => {
      stopDrillTimer();
      state.drillIdx = Number(b.dataset.drillPick);
      const d = SOCRATIC_DRILLS[state.drillIdx] || SOCRATIC_DRILLS[0];
      state.drillLeft = d.par;
      state.drillElapsed = 0;
      state.drillRevealed = false;
      state.drillStatus = '';
      render();
    }));
    const drillInput = root.querySelector('#mc-drill-input');
    if (drillInput) {
      drillInput.addEventListener('input', () => {
        const d = SOCRATIC_DRILLS[state.drillIdx] || SOCRATIC_DRILLS[0];
        state.drillDrafts[d.id] = drillInput.value;
      });
    }
    const drillStart = root.querySelector('#mc-drill-start');
    if (drillStart) {
      drillStart.addEventListener('click', () => {
        if (state.drillRunning) {
          stopDrillTimer();
          paintDrillClockDom(root);
        } else {
          state.drillRunning = true;
          state.drillTimer = setInterval(() => {
            state.drillLeft -= 1;
            state.drillElapsed += 1;
            paintDrillClockDom();
          }, 1000);
          paintDrillClockDom(root);
        }
      });
    }
    const drillReset = root.querySelector('#mc-drill-reset');
    if (drillReset) {
      drillReset.addEventListener('click', () => {
        stopDrillTimer();
        const d = SOCRATIC_DRILLS[state.drillIdx] || SOCRATIC_DRILLS[0];
        state.drillLeft = d.par;
        state.drillElapsed = 0;
        state.drillRevealed = false;
        state.drillStatus = '';
        state.drillDrafts[d.id] = '';
        render();
      });
    }
    const drillReveal = root.querySelector('#mc-drill-reveal');
    if (drillReveal) {
      drillReveal.addEventListener('click', () => {
        stopDrillTimer();
        const d = SOCRATIC_DRILLS[state.drillIdx] || SOCRATIC_DRILLS[0];
        state.drillRevealed = true;
        state.drillStatus = state.drillElapsed > 0
          ? `Finished in ${fmtMS(state.drillElapsed)} (Par ${fmtMS(d.par)})`
          : 'Revealed without timer';
        render();
      });
    }
    root.querySelectorAll('[data-drill-score]').forEach(b => b.addEventListener('click', async () => {
      const sc = Number(b.dataset.drillScore);
      const d = SOCRATIC_DRILLS[state.drillIdx] || SOCRATIC_DRILLS[0];
      const elapsed = state.drillElapsed;
      if (sc >= 5 && elapsed > 0 && (!state.drillPbs[d.id] || elapsed < state.drillPbs[d.id])) {
        state.drillPbs[d.id] = elapsed;
      }
      const choice = `${sc}/5 (${elapsed > 0 ? elapsed + 's' : 'untimed'})`;
      const note = JSON.stringify({ score: sc, elapsed, par: d.par });
      state.drillStatus = `Saved ${sc}/5${elapsed > 0 ? ' in ' + fmtMS(elapsed) : ''} to data/mission_control.json`;
      const B = window.__CA_BRIDGE__;
      if (B && typeof B.mcSaveDecision === 'function') {
        try {
          const r = await B.mcSaveDecision('drill_' + d.id, choice, note);
          if (state.snap && r && r.decisions) state.snap.decisions = r.decisions;
          if (state.snap && r && r.drills) {
            state.snap.drills = r.drills;
            if (r.drills.pbs) state.drillPbs = mergeDrillPbs(state.drillPbs, r.drills.pbs);
          }
          flashToast(`Drill logged: ${d.id} · ${sc}/5`);
        } catch (e) {
          flashToast('Could not save drill score: ' + String((e && e.message) || e));
        }
      } else {
        flashToast(`Drill logged locally: ${d.id} · ${sc}/5`);
      }
      render();
    }));

    root.querySelectorAll('[data-manim-f]').forEach(b => b.addEventListener('click', () => {
      state.manimFilter = b.dataset.manimF;
      render();
    }));
    root.querySelectorAll('[data-manim-pick]').forEach(b => b.addEventListener('click', () => {
      state.selManimSlug = b.dataset.manimPick;
      render();
    }));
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
    root.querySelectorAll('.mc-pt[data-run]').forEach(pt => {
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
