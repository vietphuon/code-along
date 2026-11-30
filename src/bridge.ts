import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from '@modelcontextprotocol/ext-apps';
import { z } from 'zod';

type AnyObj = Record<string, any>;

interface ToolResultLike {
  isError?: boolean;
  structuredContent?: AnyObj;
  content?: Array<{ type: string; text?: string }>;
}

const AuxPaneResultSchema = z.object({ isError: z.boolean().optional() }).passthrough();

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
  let navHandler: ((video?: number, step?: string) => void) | null = null;
  let pendingNav: { video?: number; step?: string } | null = null;
  let app: App | null = null;
  let hostCaps: AnyObj = {};

  // Antigravity caps an MCP App at 4 concurrent serverTool calls; queue above 3 in flight.
  const MAX_IN_FLIGHT = 3;
  let inFlight = 0;
  const waitQueue: Array<() => void> = [];
  async function callToolQueued(name: string, args: AnyObj): Promise<AnyObj> {
    await ready;
    if (!app) throw new Error('MCP App not connected.');
    if (inFlight >= MAX_IN_FLIGHT) {
      await new Promise<void>((resolve) => waitQueue.push(resolve));
    }
    inFlight++;
    try {
      return unwrap(await app.callServerTool({ name, arguments: args }));
    } finally {
      inFlight--;
      const next = waitQueue.shift();
      if (next) next();
    }
  }

  function dispatchNav(payload: AnyObj | undefined): void {
    if (!payload) return;
    const video = typeof payload.video === 'number' ? payload.video : undefined;
    const step = typeof payload.step === 'string' && payload.step ? payload.step : undefined;
    if (!video && !step) return;
    if (navHandler) navHandler(video, step);
    else pendingNav = { video, step };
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
    async status(): Promise<Record<string, { grade: { passed: number; total: number } | null; hasCode: boolean }>> {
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

  function memeUrl(name: string): Promise<string | null> {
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

  function onNavigate(cb: (video?: number, step?: string) => void): void {
    navHandler = cb;
    if (pendingNav) {
      const p = pendingNav;
      pendingNav = null;
      cb(p.video, p.step);
    }
  }

  return {
    mode: isMcp ? 'mcp' : 'http',
    ready,
    db,
    runStep,
    memeUrl,
    openExternal,
    openBuildAlong,
    canUpdateContext,
    sendStepToChat,
    onNavigate,
  };
}

(window as any).__CA_BRIDGE__ = createBridge();
