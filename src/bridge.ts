import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from '@modelcontextprotocol/ext-apps/app-with-deps';

type AnyObj = Record<string, any>;

interface ToolResultLike {
  isError?: boolean;
  structuredContent?: AnyObj;
  content?: Array<{ type: string; text?: string }>;
}

interface AssetConfig {
  cdnOrigin?: string;
  localAssets?: boolean;
}

const AuxPaneResultSchema = {
  safeParse: (v: unknown) => ({
    success: true as const,
    data: (v && typeof v === 'object' ? v : {}) as { isError?: boolean },
  }),
  parse: (v: unknown) => (v && typeof v === 'object' ? v : {}) as { isError?: boolean },
} as any;

function unwrap(res: ToolResultLike | null | undefined): AnyObj {
  if (!res) throw new Error('Empty response from MCP server.');
  if (res.isError) {
    const msg = res.content?.find((c) => c.type === 'text')?.text || 'Tool call failed.';
    throw new Error(msg);
  }
  if (res.structuredContent && typeof res.structuredContent === 'object') {
    return res.structuredContent;
  }
  const txt = res.content?.find((c) => c.type === 'text')?.text;
  if (txt) {
    try {
      return JSON.parse(txt);
    } catch {
      return { text: txt };
    }
  }
  return {};
}

function b64ToBlobUrl(b64: string, mime: string): string {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return URL.createObjectURL(new Blob([bytes], { type: mime }));
}

function applyTheme(ctx: AnyObj | undefined | null): void {
  if (!ctx) return;
  if (ctx.theme === 'dark' || ctx.theme === 'light') {
    applyDocumentTheme(ctx.theme);
    document.documentElement.dataset.theme = ctx.theme;
  }
  if (ctx.styles?.variables) {
    applyHostStyleVariables(ctx.styles.variables);
  }
}

async function httpJson(url: string, init?: RequestInit): Promise<AnyObj> {
  const res = await fetch(url, {
    credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  const txt = await res.text();
  let data: AnyObj = {};
  try {
    data = txt ? JSON.parse(txt) : {};
  } catch {
    data = { error: txt };
  }
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

function createBridge() {
  const isMcp = window.parent !== window;
  const memeCache = new Map<string, Promise<string | null>>();
  const manimCache = new Map<string, Promise<string | null>>();
  const qaImgCache = new Map<string, Promise<string | null>>();
  const chapterCache = new Map<number, Promise<void>>();
  let navHandler: ((video?: number, step?: string, nav?: AnyObj) => void) | null = null;
  let pendingNav: { video?: number; step?: string; view?: string; tab?: string } | null = null;
  let app: App | null = null;
  let hostCaps: AnyObj = {};

  function getAssetConfig(): AssetConfig {
    const raw = (window as any).__CA_ASSET_CONFIG__;
    if (!raw || typeof raw !== 'object') return {};
    return {
      cdnOrigin: typeof raw.cdnOrigin === 'string' ? raw.cdnOrigin.replace(/\/+$/, '') : '',
      localAssets: Boolean(raw.localAssets),
    };
  }

  function loadExternalScript(url: string, timeoutMs = 15000): Promise<void> {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      let done = false;
      const timer = setTimeout(() => {
        if (done) return;
        done = true;
        s.remove();
        reject(new Error('Script load timeout: ' + url));
      }, timeoutMs);
      s.onload = () => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        resolve();
      };
      s.onerror = () => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        s.remove();
        reject(new Error('Script load failed: ' + url));
      };
      s.src = url;
      document.head.appendChild(s);
    });
  }

  function execInlineScript(code: string): void {
    const s = document.createElement('script');
    s.textContent = code;
    document.head.appendChild(s);
    s.remove();
  }

  // Antigravity caps an MCP App at 4 concurrent serverTool calls; queue above 3 in flight.
  // Keep heavy media blob tools on a low-priority 1-slot lane so db_get / run_step / mc_snapshot
  // can never be starved behind multi-megabyte Manim MP4 or meme fallbacks.
  const MAX_IN_FLIGHT = 3;
  const MAX_MEDIA_IN_FLIGHT = 1;
  const MEDIA_TOOLS = new Set(['get_manim_video', 'get_meme', 'mc_get_qa_image']);
  let inFlight = 0;
  let mediaInFlight = 0;
  const highQueue: Array<() => void> = [];
  const lowQueue: Array<() => void> = [];
  function pumpQueue(): void {
    while (inFlight < MAX_IN_FLIGHT && highQueue.length > 0) {
      const next = highQueue.shift();
      if (next) {
        inFlight++;
        next();
      }
    }
    while (inFlight < MAX_IN_FLIGHT && mediaInFlight < MAX_MEDIA_IN_FLIGHT && lowQueue.length > 0) {
      const next = lowQueue.shift();
      if (next) {
        inFlight++;
        mediaInFlight++;
        next();
      }
    }
  }
  async function callToolQueued(name: string, args: AnyObj): Promise<AnyObj> {
    await ready;
    if (!app) throw new Error('MCP App not connected.');
    const isMedia = MEDIA_TOOLS.has(name);
    const canRunNow = inFlight < MAX_IN_FLIGHT && (!isMedia || (mediaInFlight < MAX_MEDIA_IN_FLIGHT && highQueue.length === 0));
    if (canRunNow) {
      inFlight++;
      if (isMedia) mediaInFlight++;
    } else {
      await new Promise<void>((resolve) => (isMedia ? lowQueue : highQueue).push(resolve));
    }
    try {
      return unwrap(await app.callServerTool({ name, arguments: args }));
    } finally {
      inFlight--;
      if (isMedia) mediaInFlight--;
      pumpQueue();
    }
  }

  function dispatchNav(payload: AnyObj | undefined): void {
    if (!payload) return;
    const video = typeof payload.video === 'number' ? payload.video : undefined;
    const step = typeof payload.step === 'string' && payload.step ? payload.step : undefined;
    const view = typeof payload.view === 'string' && payload.view ? payload.view : undefined;
    const tab = typeof payload.tab === 'string' && payload.tab ? payload.tab : undefined;
    if (!video && !step && !view) return;
    const navObj = { video, step, view, tab };
    if (navHandler) navHandler(video, step, navObj);
    else pendingNav = navObj;
  }

  const ready: Promise<boolean> = (async () => {
    if (!isMcp) return true;
    try {
      app = new App({ name: 'Code-Along', version: '1.0.0' }, {});
      app.ontoolresult = (result: any) => {
        try {
          const data = unwrap(result);
          dispatchNav(data);
        } catch {
          // ignore non-navigation results
        }
      };
      app.onhostcontextchanged = (ctx: any) => applyTheme(ctx);
      await app.connect();
      hostCaps = (app.getHostCapabilities() as AnyObj) || {};
      applyTheme(app.getHostContext() as AnyObj);
      return true;
    } catch (e) {
      console.error('[code-along] MCP App connect failed:', e);
      app = null;
      return false;
    }
  })();

  const db = {
    doc(key: string) {
      return {
        async get() {
          if (isMcp) {
            const r = await callToolQueued('db_get', { key });
            return { exists: Boolean(r.exists), data: () => (r.exists ? r.data : null) };
          }
          const r = await httpJson('/api/db?key=' + encodeURIComponent(key));
          return { exists: Boolean(r.exists), data: () => (r.exists ? r.data : null) };
        },
        async set(value: AnyObj) {
          if (isMcp) {
            await callToolQueued('db_set', { key, value });
            return;
          }
          await httpJson('/api/db/set', { method: 'POST', body: JSON.stringify({ key, value }) });
        },
        async update(patch: AnyObj) {
          if (isMcp) {
            await callToolQueued('db_update', { key, patch });
            return;
          }
          await httpJson('/api/db/update', { method: 'POST', body: JSON.stringify({ key, patch }) });
        },
      };
    },
    async status(): Promise<Record<string, { grade: { passed: number; total: number; reqPassed?: number; reqTotal?: number; optPassed?: number; optTotal?: number; done?: boolean } | null; hasCode: boolean }>> {
      if (isMcp) {
        const r = await callToolQueued('db_status', {});
        return r.videos || {};
      }
      const r = await httpJson('/api/status');
      return r.videos || {};
    },
  };

  async function runStep(args: { video: string; step: string; code: string }): Promise<{ r?: AnyObj; off?: string }> {
    try {
      if (isMcp) {
        const r = await callToolQueued('run_step', args);
        return { r };
      }
      const r = await httpJson('/api/run', { method: 'POST', body: JSON.stringify(args) });
      return { r };
    } catch (e: any) {
      return { off: 'The local Python runner returned an error: ' + String(e?.message || e) };
    }
  }

  async function startTrainJob(args: {
    video: string;
    step: string;
    code: string;
    backend?: string;
    gpu?: string;
    max_secs?: number;
    fresh_run?: boolean;
  }): Promise<{ job?: AnyObj; off?: string }> {
    try {
      if (isMcp) {
        const job = await callToolQueued('start_train_job', args);
        return { job };
      }
      const job = await httpJson('/api/train/start', { method: 'POST', body: JSON.stringify(args) });
      return { job };
    } catch (e: any) {
      return { off: String(e?.message || e) };
    }
  }

  async function getColabUsage(refresh = false): Promise<AnyObj> {
    try {
      if (isMcp) {
        return await callToolQueued('colab_usage', { refresh });
      }
      return await httpJson('/api/colab/usage' + (refresh ? '?refresh=1' : ''));
    } catch (e: any) {
      return { available: false, balance: null, active: null, gpus: ['T4', 'L4', 'A100'], error: String(e?.message || e) };
    }
  }

  async function pollTrainJob(job_id: string): Promise<{ job?: AnyObj; off?: string }> {
    try {
      if (isMcp) {
        const job = await callToolQueued('poll_train_job', { job_id });
        return { job };
      }
      const job = await httpJson('/api/train/poll', { method: 'POST', body: JSON.stringify({ job_id }) });
      return { job };
    } catch (e: any) {
      return { off: String(e?.message || e) };
    }
  }

  async function extendTrainJob(job_id: string, add_secs = 900): Promise<{ job?: AnyObj; off?: string }> {
    try {
      if (isMcp) {
        const job = await callToolQueued('extend_train_job', { job_id, add_secs });
        return { job };
      }
      const job = await httpJson('/api/train/extend', { method: 'POST', body: JSON.stringify({ job_id, add_secs }) });
      return { job };
    } catch (e: any) {
      return { off: String(e?.message || e) };
    }
  }

  async function finishTrainJob(job_id: string): Promise<{ job?: AnyObj; off?: string }> {
    try {
      if (isMcp) {
        const job = await callToolQueued('finish_train_job', { job_id });
        return { job };
      }
      const job = await httpJson('/api/train/finish', { method: 'POST', body: JSON.stringify({ job_id }) });
      return { job };
    } catch (e: any) {
      return { off: String(e?.message || e) };
    }
  }

  async function cancelTrainJob(job_id: string): Promise<{ job?: AnyObj; off?: string }> {
    try {
      if (isMcp) {
        const job = await callToolQueued('cancel_train_job', { job_id });
        return { job };
      }
      const job = await httpJson('/api/train/cancel', { method: 'POST', body: JSON.stringify({ job_id }) });
      return { job };
    } catch (e: any) {
      return { off: String(e?.message || e) };
    }
  }

  function memeFallbackUrl(name: string): Promise<string | null> {
    if (!isMcp) return Promise.resolve('memes/' + encodeURIComponent(name));
    let p = memeCache.get(name);
    if (!p) {
      p = (async () => {
        try {
          const r = await callToolQueued('get_meme', { name });
          if (!r.b64) return null;
          return b64ToBlobUrl(String(r.b64), String(r.mime || 'image/gif'));
        } catch (e) {
          console.error('[code-along] get_meme failed:', name, e);
          return null;
        }
      })();
      memeCache.set(name, p);
    }
    return p;
  }

  function memeUrl(name: string): Promise<string | null> {
    if (!isMcp) return Promise.resolve('memes/' + encodeURIComponent(name));
    const cfg = getAssetConfig();
    if (cfg.cdnOrigin && !cfg.localAssets) {
      return Promise.resolve(cfg.cdnOrigin + '/memes/' + encodeURIComponent(name));
    }
    return memeFallbackUrl(name);
  }

  function manimFallbackUrl(name: string): Promise<string | null> {
    if (!isMcp) return Promise.resolve('/cdn/manim/' + encodeURIComponent(name));
    let p = manimCache.get(name);
    if (!p) {
      p = (async () => {
        try {
          const r = await callToolQueued('get_manim_video', { name });
          if (!r.b64) return null;
          return b64ToBlobUrl(String(r.b64), String(r.mime || 'video/mp4'));
        } catch (e) {
          console.error('[code-along] get_manim_video failed:', name, e);
          return null;
        }
      })();
      manimCache.set(name, p);
    }
    return p;
  }

  function manimUrl(name: string): Promise<string | null> {
    if (!isMcp) return Promise.resolve('/cdn/manim/' + encodeURIComponent(name));
    const cfg = getAssetConfig();
    if (cfg.cdnOrigin && !cfg.localAssets) {
      return Promise.resolve(cfg.cdnOrigin + '/manim/' + encodeURIComponent(name));
    }
    return manimFallbackUrl(name);
  }

  function loadChapterBundle(video: number, bundleFile: string): Promise<void> {
    if ((window as any).__CA_CHAPTER_LOADED__?.[video]) {
      return Promise.resolve();
    }
    let p = chapterCache.get(video);
    if (!p) {
      p = (async () => {
        if (!isMcp) {
          await loadExternalScript('/cdn/' + encodeURIComponent(bundleFile));
          return;
        }
        const cfg = getAssetConfig();
        if (cfg.cdnOrigin && !cfg.localAssets) {
          try {
            await loadExternalScript(cfg.cdnOrigin + '/' + encodeURIComponent(bundleFile));
            if ((window as any).__CA_CHAPTER_LOADED__?.[video]) return;
          } catch (e) {
            console.warn('[code-along] CDN chapter load failed, falling back to local MCP tool:', video, e);
          }
        }
        const r = await callToolQueued('get_chapter_bundle', { video });
        if (!r || typeof r.code !== 'string') {
          throw new Error('Local chapter bundle missing for video ' + video);
        }
        execInlineScript(r.code);
      })().catch((e) => {
        chapterCache.delete(video);
        throw e;
      });
      chapterCache.set(video, p);
    }
    return p;
  }

  async function openExternal(url: string): Promise<boolean> {
    if (!isMcp) return false;
    await ready;
    if (!app) return false;
    try {
      await app.openLink({ url });
      return true;
    } catch (e) {
      console.error('[code-along] openLink failed:', url, e);
      return false;
    }
  }

  async function openBuildAlong(relPath: string): Promise<boolean> {
    if (!isMcp) return false;
    await ready;
    if (!app) return false;
    const uri = 'file:///Users/fang/code/ml-wiki/' + relPath.replace(/^\/+/, '');
    try {
      const res = await app.request(
        {
          method: 'com.google.antigravity/toggle-aux-pane',
          params: { tabType: 'fileView', uri },
        },
        AuxPaneResultSchema,
      );
      if (!res?.isError) return true;
    } catch {
      // Expected in full-page global view where no aux pane exists; fall back to Obsidian
    }
    try {
      unwrap(await app.callServerTool({ name: 'open_obsidian', arguments: { path: relPath } }));
      return true;
    } catch (e) {
      console.error('[code-along] open_obsidian fallback failed:', relPath, e);
      return false;
    }
  }

  function canUpdateContext(): boolean {
    return isMcp && Boolean(hostCaps?.updateModelContext);
  }

  function canSendMessage(): boolean {
    return isMcp && Boolean(hostCaps?.message);
  }

  async function sendStepToChat(text: string): Promise<boolean> {
    if (!isMcp || !app || !canUpdateContext()) return false;
    try {
      await app.updateModelContext({ content: [{ type: 'text', text }] });
      return true;
    } catch (e) {
      console.error('[code-along] updateModelContext failed:', e);
      return false;
    }
  }

  async function sendChatMessage(text: string): Promise<'sent' | 'attached' | 'unavailable'> {
    if (!isMcp || !app) return 'unavailable';
    await ready;
    if (hostCaps?.message) {
      try {
        await (app as any).sendMessage({ role: 'user', content: [{ type: 'text', text }] });
        return 'sent';
      } catch (e) {
        console.warn('[code-along] sendMessage failed, falling back to context:', e);
      }
    }
    if (hostCaps?.updateModelContext) {
      try {
        await app.updateModelContext({ content: [{ type: 'text', text }] });
        return 'attached';
      } catch (e) {
        console.error('[code-along] updateModelContext fallback failed:', e);
      }
    }
    return 'unavailable';
  }

  async function openWorkspaceFile(absPath: string): Promise<boolean> {
    if (!isMcp || !absPath) return false;
    await ready;
    if (!app) return false;
    const uri = absPath.startsWith('file://') ? absPath : 'file://' + absPath;
    try {
      const res = await app.request(
        {
          method: 'com.google.antigravity/toggle-aux-pane',
          params: { tabType: 'fileView', uri },
        },
        AuxPaneResultSchema,
      );
      return !res?.isError;
    } catch {
      return false;
    }
  }

  async function openObsidian(relPath: string): Promise<boolean> {
    if (!isMcp) return false;
    await ready;
    if (!app) return false;
    try {
      unwrap(await app.callServerTool({ name: 'open_obsidian', arguments: { path: relPath } }));
      return true;
    } catch (e) {
      console.error('[code-along] open_obsidian failed:', relPath, e);
      return false;
    }
  }

  async function mcSnapshot(opts: boolean | { probeCdn?: boolean; refreshColab?: boolean } = false): Promise<AnyObj> {
    const probeCdn = typeof opts === 'boolean' ? opts : Boolean(opts?.probeCdn);
    const refreshColab = typeof opts === 'object' && opts !== null ? Boolean(opts.refreshColab) : false;
    if (isMcp) return await callToolQueued('mc_snapshot', { probe_cdn: probeCdn, refresh_colab: refreshColab });
    const qs = new URLSearchParams();
    if (probeCdn) qs.set('probe_cdn', '1');
    if (refreshColab) qs.set('refresh_colab', '1');
    const q = qs.toString();
    return await httpJson('/api/mc/snapshot' + (q ? '?' + q : ''));
  }

  async function mcRunCheck(target: string): Promise<AnyObj> {
    if (isMcp) return await callToolQueued('mc_run_check', { target });
    return await httpJson('/api/mc/check', { method: 'POST', body: JSON.stringify({ target }) });
  }

  function mcQaImageUrl(name: string): Promise<string | null> {
    let p = qaImgCache.get(name);
    if (!p) {
      p = (async () => {
        try {
          const r = isMcp
            ? await callToolQueued('mc_get_qa_image', { name })
            : await httpJson('/api/mc/qa_image?name=' + encodeURIComponent(name));
          if (!r?.b64) return null;
          return b64ToBlobUrl(String(r.b64), String(r.mime || 'image/png'));
        } catch (e) {
          console.error('[code-along] mc_get_qa_image failed:', name, e);
          return null;
        }
      })();
      qaImgCache.set(name, p);
    }
    return p;
  }

  async function mcRelaySend(message: string, to?: string): Promise<AnyObj> {
    const args: AnyObj = { message };
    if (to) args.to = to;
    if (isMcp) return await callToolQueued('mc_relay_send', args);
    return await httpJson('/api/mc/relay_send', { method: 'POST', body: JSON.stringify(args) });
  }

  async function mcSaveDecision(id: string, choice: string, note = ''): Promise<AnyObj> {
    const args = { id, choice, note };
    if (isMcp) return await callToolQueued('mc_save_decision', args);
    return await httpJson('/api/mc/decision', { method: 'POST', body: JSON.stringify(args) });
  }

  async function mcKillColabVms(): Promise<AnyObj> {
    if (isMcp) return await callToolQueued('mc_kill_colab_vms', {});
    return await httpJson('/api/mc/kill_colab', { method: 'POST', body: JSON.stringify({}) });
  }

  function onNavigate(cb: (video?: number, step?: string, nav?: AnyObj) => void): void {
    navHandler = cb;
    if (pendingNav) {
      const p = pendingNav;
      pendingNav = null;
      cb(p.video, p.step, p);
    }
  }

  return {
    mode: isMcp ? 'mcp' : 'http',
    ready,
    db,
    runStep,
    startTrainJob,
    pollTrainJob,
    extendTrainJob,
    finishTrainJob,
    cancelTrainJob,
    getColabUsage,
    memeUrl,
    memeFallbackUrl,
    manimUrl,
    manimFallbackUrl,
    loadChapterBundle,
    openExternal,
    openBuildAlong,
    openWorkspaceFile,
    openObsidian,
    canUpdateContext,
    canSendMessage,
    sendStepToChat,
    sendChatMessage,
    mcSnapshot,
    mcRunCheck,
    mcQaImageUrl,
    mcRelaySend,
    mcSaveDecision,
    mcKillColabVms,
    onNavigate,
  };
}

(window as any).__CA_BRIDGE__ = createBridge();
