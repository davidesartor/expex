// "expex: Show diagram": a webview beside the editor with the diagram of the typed function or
// struct method under the cursor (a struct class: its __call__), from `python -m expex diagram
// FILE:QUALNAME --json` (src/expex/cli/diagram.py). The page is expex.diagram's own interactive
// page; this adds the VS Code theme, the error with its code and link, and click to open a
// node's source line.

import * as crypto from "crypto";
import * as path from "path";
import * as vscode from "vscode";
import { Answer, Superseded } from "./server";

export interface DiagramResult {
  file: string;
  qualname: string | null;
  name: string | null;
  line: number | null;
  status: string | null; // expex.prove's verdict
  svg: string | null;
  html: string | null;
  sources: Record<string, { file: string; line: number }>;
  error: {
    code: string | null;
    href: string | null;
    message: string;
    kind: string | null;
    node: string | null;
    path: string[];
    line: number | null;
  } | null;
  reason: string | null; // why there is no diagram
}

export type RunDiagram = (doc: vscode.Uri, target: string) => Promise<Answer<DiagramResult>>;

/** The function or class a line is in, from the indentation of the `def` and `class` lines above it:
 *  the classes around it, then its outermost `def` (`Block.__call__`), or a class (`Block`). */
export function qualnameAt(doc: vscode.TextDocument, line: number): string | undefined {
  const header = /^(\s*)(?:async\s+)?(def|class)\s+([A-Za-z_]\w*)/;
  // on a decorator: the def or class it decorates
  let at = line;
  while (at < doc.lineCount && /^\s*@/.test(doc.lineAt(at).text)) {
    at++;
  }
  if (at >= doc.lineCount) {
    return undefined;
  }
  const chain: { kind: string; name: string }[] = [];
  let limit = Infinity;
  for (let i = at; i >= 0 && limit > 0; i--) {
    const text = doc.lineAt(i).text;
    if (!text.trim() || /^\s*#/.test(text)) {
      continue;
    }
    const indent = text.length - text.trimStart().length;
    if (indent >= limit) {
      continue;
    }
    const m = header.exec(text);
    if (m) {
      chain.unshift({ kind: m[2], name: m[3] });
    } else if (i !== at && /^\s*[)\]}]/.test(text)) {
      continue; // the closing bracket of a multi-line expression: not a block
    }
    limit = indent;
  }
  const parts: string[] = [];
  for (const c of chain) {
    parts.push(c.name);
    if (c.kind === "def") {
      break; // a function nested in a function is drawn as its outermost one
    }
  }
  return parts.length ? parts.join(".") : undefined;
}

type Theme = "light" | "dark" | "hc-dark" | "hc-light";

function themeOf(kind: vscode.ColorThemeKind): Theme {
  switch (kind) {
    case vscode.ColorThemeKind.Light:
      return "light";
    case vscode.ColorThemeKind.HighContrast:
      return "hc-dark";
    case 4 as vscode.ColorThemeKind: // HighContrastLight (VS Code 1.76+)
      return "hc-light";
    default:
      return "dark";
  }
}

const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);

export class DiagramPanel {
  private panel?: vscode.WebviewPanel;
  private target?: { uri: vscode.Uri; qualname: string; column?: vscode.ViewColumn };
  private shown?: { uri: string; qualname: string };
  private timer?: NodeJS.Timeout;
  private lastJump?: { uri: string; line: number };
  private pending = 0; // requests in flight
  private result?: DiagramResult;

  constructor(private run: RunDiagram, private log: vscode.OutputChannel) {}

  get visible(): boolean {
    return !!this.panel;
  }

  /** Open the panel (or reveal it) on the function under the cursor of the active editor. */
  show(): void {
    const editor = vscode.window.activeTextEditor;
    if (!this.panel) {
      this.panel = vscode.window.createWebviewPanel(
        "expex.diagram",
        "expex diagram",
        { viewColumn: vscode.ViewColumn.Beside, preserveFocus: true },
        { enableScripts: true, retainContextWhenHidden: true, localResourceRoots: [] }
      );
      this.panel.onDidDispose(() => {
        this.panel = undefined;
        this.shown = undefined;
      });
      this.panel.webview.onDidReceiveMessage((m) => this.onMessage(m));
      this.panel.webview.html = this.page(undefined, "Put the cursor in a typed function or struct method.");
    } else {
      this.panel.reveal(undefined, true);
    }
    if (editor) {
      this.follow(editor, true);
    }
  }

  /** The cursor moved (or another editor became active): draw its function if it is another one. */
  follow(editor: vscode.TextEditor, now = false): void {
    if (!this.panel || editor.document.languageId !== "python" || editor.document.uri.scheme !== "file") {
      return;
    }
    const line = editor.selection.active.line;
    const uri = editor.document.uri.toString();
    if (this.lastJump && this.lastJump.uri === uri && this.lastJump.line === line) {
      return; // the panel sent the cursor here: keep the diagram it was clicked in
    }
    this.lastJump = undefined;
    const qualname = qualnameAt(editor.document, line);
    if (!qualname) {
      return; // outside any function: keep the last diagram
    }
    this.retarget(editor.document.uri, qualname, editor.viewColumn);
    if (this.shown && this.shown.uri === uri && this.shown.qualname === qualname && !now) {
      return;
    }
    clearTimeout(this.timer);
    const delay = now ? 0 : vscode.workspace.getConfiguration("expex").get<number>("diagram.debounce", 300);
    this.timer = setTimeout(() => this.update("cursor"), delay);
  }

  /** A Python file was saved: draw the current function again (it may call into the saved file). */
  saved(doc: vscode.TextDocument): void {
    if (!this.panel || doc.languageId !== "python") {
      return;
    }
    const editor = vscode.window.activeTextEditor;
    if (editor && editor.document === doc) {
      const qualname = qualnameAt(doc, editor.selection.active.line);
      if (qualname) {
        this.retarget(doc.uri, qualname, editor.viewColumn);
      }
    }
    if (this.target) {
      clearTimeout(this.timer);
      this.update("save");
    }
  }

  /** Point the panel at a function; the same object while it is the same function. */
  private retarget(uri: vscode.Uri, qualname: string, column?: vscode.ViewColumn): void {
    if (this.target && this.target.uri.toString() === uri.toString() && this.target.qualname === qualname) {
      this.target.column = column ?? this.target.column;
    } else {
      this.target = { uri, qualname, column };
    }
  }

  themeChanged(): void {
    this.panel?.webview.postMessage({ type: "theme", theme: themeOf(vscode.window.activeColorTheme.kind) });
  }

  dispose(): void {
    clearTimeout(this.timer);
    this.panel?.dispose();
  }

  private async update(why: string): Promise<void> {
    const t = this.target;
    if (!this.panel || !t) {
      return;
    }
    const target = `${t.uri.fsPath}:${t.qualname}`;
    const started = Date.now();
    this.pending++;
    this.panel.webview.postMessage({ type: "busy", busy: true, what: t.qualname });
    try {
      const a = await this.run(t.uri, target);
      if (!this.panel || this.target !== t) {
        this.log.appendLine(`diagram ${t.qualname} (${why}): not shown, the cursor moved on to ${this.target?.qualname}`);
        return; // closed, or the cursor moved on
      }
      const r = a.result;
      this.result = r;
      this.shown = { uri: t.uri.toString(), qualname: t.qualname };
      this.panel.title = `expex: ${r.name ?? t.qualname}`;
      this.panel.webview.html = this.page(r);
      this.log.appendLine(
        `diagram ${r.name ?? t.qualname} (${why}): ${r.status ?? r.reason}, ` +
          `${a.seconds.toFixed(2)} s in expex${a.fresh ? " (new process)" : `, ${a.reloaded} modules re-imported`}, ` +
          `${((Date.now() - started) / 1000).toFixed(2)} s to the panel, ${Math.round((r.html?.length ?? 0) / 1024)} KB`
      );
    } catch (e) {
      if (e instanceof Superseded) {
        this.log.appendLine(`diagram ${t.qualname} (${why}): superseded by a newer request`);
        return;
      }
      this.log.appendLine(`diagram ${t.qualname} failed: ${e}`);
      if (this.panel && this.target === t) {
        this.shown = undefined;
        this.panel.webview.html = this.page(undefined, `expex could not draw ${t.qualname}: ${e}`);
      }
    } finally {
      this.pending--;
      if (this.pending === 0) {
        this.panel?.webview.postMessage({ type: "busy", busy: false });
      }
    }
  }

  private async onMessage(m: any): Promise<void> {
    if (m?.type === "open" && typeof m.file === "string" && typeof m.line === "number") {
      const uri = vscode.Uri.file(m.file);
      const doc = await vscode.workspace.openTextDocument(uri);
      const line = Math.max(0, Math.min(m.line - 1, doc.lineCount - 1));
      const col = doc.lineAt(line).firstNonWhitespaceCharacterIndex;
      const range = new vscode.Range(line, col, line, doc.lineAt(line).text.length);
      this.lastJump = { uri: uri.toString(), line };
      const column =
        vscode.window.visibleTextEditors.find((e) => e.document.uri.toString() === uri.toString())?.viewColumn ??
        this.target?.column ??
        vscode.ViewColumn.One;
      const editor = await vscode.window.showTextDocument(doc, { viewColumn: column, selection: range });
      editor.revealRange(range, vscode.TextEditorRevealType.InCenterIfOutsideViewport);
    } else if (m?.type === "link" && typeof m.href === "string" && /^https?:/.test(m.href)) {
      vscode.env.openExternal(vscode.Uri.parse(m.href));
    } else if (m?.type === "rendered") {
      this.log.appendLine(`  rendered in the panel`);
    }
  }

  /** The webview's page: expex's diagram page with the editor's chrome, or a message. */
  private page(r?: DiagramResult, message?: string): string {
    const nonce = crypto.randomBytes(16).toString("base64");
    const theme = themeOf(vscode.window.activeColorTheme.kind);
    const csp =
      `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data: blob:; ` +
      `style-src 'unsafe-inline'; script-src 'nonce-${nonce}';">`;
    const where = r?.file ? `${path.basename(r.file)}${r.line ? ":" + r.line : ""}` : "";
    const status = r?.status ? `<span class="xs-status ${r.error ? "bad" : "ok"}">${esc(r.status)}</span>` : "";
    const err = r?.error;
    const errBox = err
      ? `<div class="xs-error"><div class="xs-error-head">✗ ` +
        (err.code
          ? `<a href="#" data-href="${esc(err.href ?? "")}" class="xs-code">${esc(err.code)}</a> `
          : "") +
        `${esc(err.kind ?? "error")}` +
        (err.line ? ` · <a href="#" data-line="${err.line}">line ${err.line}</a>` : "") +
        (err.href ? ` · <a href="#" data-href="${esc(err.href)}">what this error means</a>` : "") +
        `</div><pre>${esc(err.message || "")}</pre></div>`
      : "";
    const bar =
      `<div class="xs-bar"><b>${esc(r?.name ?? r?.qualname ?? "expex diagram")}</b>` +
      (where ? ` <a href="#" data-line="${r?.line ?? 1}" class="xs-where">${esc(where)}</a>` : "") +
      ` ${status}<span class="xs-busy" hidden>updating…</span>` +
      `<span class="xs-hint">click a node to open its source</span></div>`;
    const state = { theme, file: r?.file ?? null, sources: r?.sources ?? {}, error: r?.error ?? null };
    const style = `<style>${CSS}</style>`;
    const script = `<script nonce="${nonce}">const XS = ${JSON.stringify(state).replace(/</g, "\\u003c")};\n${SCRIPT}</script>`;
    if (!r?.html) {
      const text = message ?? r?.reason ?? "No diagram.";
      return (
        `<!doctype html><html lang="en" data-vscode="1"><head><meta charset="utf-8">${csp}${style}</head>` +
        `<body class="xs-empty">${r ? bar : ""}<div class="xs-reason">${esc(text)}</div>${errBox}${script}</body></html>`
      );
    }
    // (function replacements: the texts may hold `$&` and the like)
    return r.html
      .replace('<html lang="en">', () => `<html lang="en" data-vscode="1">`)
      .replace("<head>", () => `<head>${csp}`)
      .replace("</head>", () => `${style}</head>`)
      .replace(/<script>/g, () => `<script nonce="${nonce}">`)
      .replace("<body>", () => `<body>${bar}${errBox}`)
      .replace("</body>", () => `${script}</body>`);
  }
}

// The page's own colours (var(--bg) ...) follow VS Code's; the SVG keeps its light and dark palette
// (data-theme), with the editor's background, and plain black and white ink in high contrast.
const CSS = `
html:root[data-vscode][data-vscode] { --bg: var(--vscode-editor-background); --fg: var(--vscode-editor-foreground);
  --muted: var(--vscode-descriptionForeground); --panel: var(--vscode-sideBar-background, var(--vscode-editor-background));
  --border: var(--vscode-panel-border, var(--vscode-widget-border, #8884)); --accent: var(--vscode-focusBorder);
  --code: var(--vscode-textCodeBlock-background, var(--vscode-editor-background)); --bad: var(--vscode-errorForeground); }
html[data-vscode] body { font-family: var(--vscode-font-family); background: var(--bg); color: var(--fg); margin: 0; }
html[data-vscode] svg.expex-diagram.expex-diagram { --xd-bg: var(--vscode-editor-background); }
html[data-hc="dark"] svg.expex-diagram.expex-diagram { --xd-bg: #000; --xd-ink: #fff; --xd-ink2: #fff; --xd-axis: #c8c8c8;
  --xd-panel2: #000; --xd-wash: #000; }
html[data-hc="light"] svg.expex-diagram.expex-diagram { --xd-bg: #fff; --xd-ink: #000; --xd-ink2: #000; --xd-axis: #333;
  --xd-panel2: #fff; --xd-wash: #fff; }
html[data-hc] svg.expex-diagram path, html[data-hc] svg.expex-diagram rect { stroke-width: 1.5px; }
#theme, #download { display: none !important; }
header span.hint { display: none; }
@media (max-width: 720px) { aside { max-height: 30% !important; } }
#stage g.nd, #stage g.pn, #stage g.pt { cursor: pointer; }
.xs-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 10px; padding: 6px 16px; font-size: 12px;
  border-bottom: 1px solid var(--border); }
.xs-bar a, .xs-error a { color: var(--vscode-textLink-foreground); text-decoration: none; }
.xs-bar a:hover, .xs-error a:hover { text-decoration: underline; }
.xs-status { padding: 0 6px; border-radius: 8px; border: 1px solid currentColor; font-size: 11px; }
.xs-status.ok { color: var(--vscode-testing-iconPassed, #3a3); }
.xs-status.bad { color: var(--bad); }
.xs-busy { color: var(--muted); font-style: italic; }
.xs-hint { color: var(--muted); margin-left: auto; }
.xs-error { margin: 8px 16px 0; padding: 6px 10px; border: 1px solid var(--bad); border-left-width: 4px; border-radius: 4px;
  background: var(--vscode-inputValidation-errorBackground, transparent); font-size: 12px; max-height: 30vh; overflow: auto; }
.xs-error-head { color: var(--bad); font-weight: 600; }
.xs-error pre { margin: 4px 0 0; white-space: pre-wrap; background: none; border: 0; padding: 0;
  font: 12px/1.45 var(--vscode-editor-font-family, monospace); color: var(--fg); }
.xs-reason { padding: 16px; color: var(--muted); white-space: pre-wrap; }
body.xs-empty .xs-error { margin: 0 16px; }
`;

// Runs after the page's own script: the theme, clicks to the source, links, the busy mark.
const SCRIPT = `
const vscodeApi = acquireVsCodeApi();
function applyTheme(t) {
  const dark = t === "dark" || t === "hc-dark";
  if (typeof setTheme === "function") setTheme(dark ? "dark" : "light", false);
  else document.documentElement.dataset.theme = dark ? "dark" : "light";
  if (t.startsWith("hc-")) document.documentElement.dataset.hc = t.slice(3); else delete document.documentElement.dataset.hc;
}
applyTheme(XS.theme);
// VS Code also marks the body: vscode-light, vscode-dark, vscode-high-contrast(-light)
function fromBody() {
  const c = document.body.classList;
  if (c.contains("vscode-high-contrast-light")) return "hc-light";
  if (c.contains("vscode-high-contrast")) return "hc-dark";
  if (c.contains("vscode-light")) return "light";
  if (c.contains("vscode-dark")) return "dark";
  return null;
}
new MutationObserver(() => { const t = fromBody(); if (t) applyTheme(t); }).observe(document.body, {attributes: true, attributeFilter: ["class"]});
addEventListener("message", ev => {
  const m = ev.data || {};
  if (m.type === "theme") applyTheme(m.theme);
  if (m.type === "busy") {
    const b = document.querySelector(".xs-busy");
    if (b) { b.hidden = !m.busy; b.textContent = m.busy ? "updating " + (m.what || "") + "…" : ""; }
  }
});
function sourceOf(g) {
  const ids = [g.dataset.id, g.dataset.box != null && +g.dataset.box >= 0 ? "b" + g.dataset.box : null,
               g.dataset.loop != null ? "b" + g.dataset.loop : null];
  for (const id of ids) if (id && XS.sources[id]) return XS.sources[id];
  return null;
}
// capture: before the page opens a call in place (it still does), and not after a drag
document.addEventListener("click", ev => {
  const a = ev.target.closest && ev.target.closest("a[data-line], a[data-href]");
  if (a) {
    ev.preventDefault();
    if (a.dataset.href) vscodeApi.postMessage({type: "link", href: a.dataset.href});
    else vscodeApi.postMessage({type: "open", file: XS.file, line: +a.dataset.line});
    return;
  }
  if (typeof moved !== "undefined" && moved) return;
  const g = ev.target.closest && ev.target.closest("#stage g.nd, #stage g.pn, #stage g.pt");
  if (!g) return;
  const src = sourceOf(g);
  if (src) vscodeApi.postMessage({type: "open", file: src.file, line: src.line});
}, true);
vscodeApi.postMessage({type: "rendered"});
`;
