// The Diagram view, in an editor tab beside the code (or the side bar while no tab is open): expex.tools.diagram of the function under the cursor (or one picked),
// from `python -m expex serve`'s "diagram" command (src/expex/dev/cli/diagram.py). The page is expex's own
// interactive page with the editor's theme and a bar of its own. Clicking a box opens its source; the cursor's
// line lights up its boxes, and hovering a box lights up its line. A new diagram of the function already shown
// (after a save) is given to the live page's `reload`, which keeps the calls opened, the depth, the zoom and pan.

import * as crypto from "crypto";
import * as vscode from "vscode";
import { functionsIn, qualnameAt } from "./python";
import { Answer, Superseded } from "./server";

export interface DiagramResult {
  file: string;
  qualname: string | null;
  name: string | null;
  line: number | null;
  status: string | null; // expex.tools.prove's verdict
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
  page?: unknown; // the page's data, for its reload() (asked with "page": true)
}

export type Flow = "down" | "right";
export type RunDiagram = (doc: vscode.Uri, target: string, flow: Flow) => Promise<Answer<DiagramResult>>;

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

const EMPTY = "Put the cursor in a function to see its diagram,\nor pick one from the list.";

export class DiagramView implements vscode.WebviewViewProvider, vscode.Disposable {
  static readonly id = "expex.diagram";
  private sidebar?: vscode.WebviewView;
  private tab?: vscode.WebviewPanel; // the diagram in an editor tab: shown there while it is open, else in the side bar
  private target?: { uri: vscode.Uri; qualname: string; column?: vscode.ViewColumn };
  private file?: vscode.Uri; // the file the list of functions is from
  private shown?: { uri: string; qualname: string };
  private timer?: NodeJS.Timeout;
  private lastJump?: { uri: string; line: number };
  private result?: DiagramResult;
  private gen = 0; // the page set last (its XS.gen)
  private live?: { fn: string; gen: number; ready: boolean }; // the diagram the page shows, once its script ran
  private following = true; // off while a function picked from the list or a lens is kept
  private started = false; // a diagram was asked of expex before (the first one loads JAX)
  private stale = false; // something changed while the view was hidden
  private lit = ""; // the boxes lit for the cursor
  private size?: { w: number; h: number }; // the view's, as its page last measured it
  private drawn?: Flow; // the direction of the diagram shown
  private hoverLine = vscode.window.createTextEditorDecorationType({
    isWholeLine: true,
    backgroundColor: new vscode.ThemeColor("editor.rangeHighlightBackground"),
  });

  constructor(private run: RunDiagram, private log: vscode.OutputChannel, private icon?: vscode.Uri) {
    this.setContext();
  }

  private get view(): vscode.WebviewView | vscode.WebviewPanel | undefined {
    return this.tab ?? this.sidebar;
  }

  private label(text: string): void {
    if (this.tab) {
      this.tab.title = `Diagram: ${text}`;
    } else if (this.sidebar) {
      this.sidebar.description = text;
    }
  }

  /** Messages of a page that is not the one shown (the side bar's, while the tab is open) are dropped. */
  private listen(host: vscode.WebviewView | vscode.WebviewPanel): void {
    host.webview.options = { enableScripts: true, localResourceRoots: [] };
    host.webview.onDidReceiveMessage((m) => {
      if (host === this.view) {
        this.onMessage(m);
      }
    });
  }

  private visibleAgain(): void {
    if (this.view?.visible && this.stale) {
      this.stale = false;
      this.refresh();
    }
  }

  resolveWebviewView(view: vscode.WebviewView): void {
    this.sidebar = view;
    this.listen(view);
    view.onDidDispose(() => {
      this.sidebar = undefined;
      if (!this.tab) {
        this.live = undefined;
        this.shown = undefined;
      }
    });
    view.onDidChangeVisibility(() => this.visibleAgain());
    if (this.tab) {
      view.webview.html = this.page(undefined, "The diagram is open in an editor tab.");
      return;
    }
    this.live = undefined;
    this.shown = undefined;
    this.setPage(undefined, EMPTY);
    this.refresh();
  }

  private refresh(): void {
    const editor = vscode.window.activeTextEditor;
    if (this.following && editor) {
      this.follow(editor, true);
    } else if (this.target) {
      this.update("shown");
    }
  }

  /** Open the diagram's tab, following the cursor again. */
  async show(): Promise<void> {
    const editor = vscode.window.activeTextEditor;
    this.following = true;
    this.setContext();
    await this.reveal();
    if (editor) {
      this.follow(editor, true);
    }
  }

  /** Reveal the view on a given function, and keep it there. */
  async showFunction(uri: vscode.Uri, qualname: string): Promise<void> {
    this.following = false;
    this.setContext();
    const column = vscode.window.visibleTextEditors.find((e) => e.document.uri.toString() === uri.toString())?.viewColumn;
    this.retarget(uri, qualname, column);
    await this.reveal();
    clearTimeout(this.timer);
    this.update("picked");
  }

  /** The diagram's editor tab, beside the code; opened if it is not. */
  private async reveal(): Promise<void> {
    if (this.tab) {
      this.tab.reveal(undefined, true);
      return;
    }
    const tab = vscode.window.createWebviewPanel(
      DiagramView.id,
      "Diagram",
      { viewColumn: vscode.ViewColumn.Beside, preserveFocus: true },
      { enableScripts: true, retainContextWhenHidden: true, localResourceRoots: [] }
    );
    tab.iconPath = this.icon;
    this.tab = tab;
    this.size = undefined;
    this.listen(tab);
    tab.onDidChangeViewState(() => this.visibleAgain());
    tab.onDidDispose(() => {
      this.tab = undefined;
      this.live = undefined;
      this.shown = undefined;
      this.size = undefined;
      if (this.sidebar) {
        this.setPage(undefined, EMPTY);
        this.refresh();
      }
    });
    this.live = undefined;
    this.shown = undefined;
    this.setPage(undefined, EMPTY);
  }

  setFollowing(on: boolean): void {
    this.following = on;
    this.setContext();
    const editor = vscode.window.activeTextEditor;
    if (on && editor) {
      this.follow(editor, true);
    }
  }

  private setContext(): void {
    vscode.commands.executeCommand("setContext", "expex.following", this.following);
  }

  /** The cursor moved (or another editor became active): draw its function if it is another one, else light its line. */
  follow(editor: vscode.TextEditor, now = false): void {
    const doc = editor.document;
    if (!this.view || doc.languageId !== "python" || doc.uri.scheme !== "file") {
      return;
    }
    if (!this.view.visible) {
      this.stale = true;
      return;
    }
    if (!this.following) {
      this.light(editor);
      return;
    }
    const line = editor.selection.active.line;
    const uri = doc.uri.toString();
    if (this.lastJump && this.lastJump.uri === uri && this.lastJump.line === line) {
      this.light(editor);
      return; // the view sent the cursor here: keep the diagram it was clicked in
    }
    this.lastJump = undefined;
    if (!this.target) {
      this.file = doc.uri;
    }
    const qualname = qualnameAt(doc, line);
    if (!qualname) {
      return; // outside any function: keep the last diagram
    }
    this.retarget(doc.uri, qualname, editor.viewColumn);
    if (this.shown && this.shown.uri === uri && this.shown.qualname === qualname && !now) {
      this.light(editor);
      return;
    }
    clearTimeout(this.timer);
    const delay = now ? 0 : vscode.workspace.getConfiguration("expex").get<number>("diagram.debounce", 300);
    this.timer = setTimeout(() => this.update("cursor"), delay);
  }

  /** A Python file was saved or changed on disk: draw the current function again (it may call into that file). */
  saved(doc: vscode.TextDocument): void {
    if (!this.view || doc.languageId !== "python") {
      return;
    }
    if (!this.view.visible) {
      this.stale = true;
      return;
    }
    const editor = vscode.window.activeTextEditor;
    if (this.following && editor && editor.document === doc) {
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

  /** Light the boxes of the cursor's line: the nearest line above it with boxes, up to two lines up. */
  private light(editor: vscode.TextEditor): void {
    const r = this.result;
    if (!this.view || !r || !this.live?.ready) {
      return;
    }
    const file = editor.document.uri.fsPath;
    const cursor = editor.selection.active.line + 1;
    let best = -1;
    let ids: string[] = [];
    for (const [id, s] of Object.entries(r.sources ?? {})) {
      if (s.file !== file || s.line > cursor || cursor - s.line > 2 || s.line < best) {
        continue;
      }
      if (s.line > best) {
        best = s.line;
        ids = [];
      }
      ids.push(id);
    }
    const key = ids.join(",");
    if (key !== this.lit) {
      this.lit = key;
      this.view.webview.postMessage({ type: "light", ids });
    }
  }

  private lightActive(): void {
    this.lit = "";
    const editor = vscode.window.activeTextEditor;
    if (editor) {
      this.light(editor);
    }
  }

  private retarget(uri: vscode.Uri, qualname: string, column?: vscode.ViewColumn): void {
    if (this.target && this.target.uri.toString() === uri.toString() && this.target.qualname === qualname) {
      this.target.column = column ?? this.target.column;
    } else {
      this.target = { uri, qualname, column };
    }
    this.file = uri;
  }

  fit(): void {
    this.view?.webview.postMessage({ type: "fit" });
  }

  async goToSource(): Promise<void> {
    const r = this.result;
    if (r?.file) {
      await this.open(r.file, r.line ?? 1);
    }
  }

  /** The function the view is on. */
  get current(): { uri: vscode.Uri; qualname: string } | undefined {
    return this.target;
  }

  themeChanged(): void {
    this.view?.webview.postMessage({ type: "theme", theme: themeOf(vscode.window.activeColorTheme.kind) });
  }

  dispose(): void {
    clearTimeout(this.timer);
    this.hoverLine.dispose();
  }

  private async update(why: string): Promise<void> {
    const t = this.target;
    const view = this.view;
    if (!view || !t) {
      return;
    }
    const started = Date.now();
    this.label(t.qualname);
    if (!this.live) {
      const first = this.started ? "" : "\n\nThe first diagram takes a few seconds while expex starts.";
      this.setPage(undefined, `Drawing ${t.qualname}…${first}`);
    }
    this.started = true;
    const flow = this.flow();
    const work = this.run(t.uri, `${t.uri.fsPath}:${t.qualname}`, flow);
    const where = this.tab ? vscode.ProgressLocation.Window : { viewId: DiagramView.id };
    vscode.window.withProgress({ location: where, title: this.tab ? `Drawing ${t.qualname}` : undefined }, () => work.catch(() => undefined));
    try {
      const a = await work;
      if (!this.view || this.target !== t) {
        this.log.appendLine(`diagram ${t.qualname} (${why}): not shown, the cursor moved on to ${this.target?.qualname}`);
        return;
      }
      const r = a.result;
      this.result = r;
      this.shown = { uri: t.uri.toString(), qualname: t.qualname };
      this.label(r.name ?? t.qualname);
      this.drawn = flow;
      const how = this.draw(r, `${t.qualname}|${flow}`);
      this.log.appendLine(
        `diagram ${r.name ?? t.qualname} (${why}, ${how}): ${r.status ?? r.reason}, ` +
          `${a.seconds.toFixed(2)} s in expex${a.fresh ? " (new process)" : `, ${a.reloaded} modules re-imported${a.cached ? ", kept from before" : ""}`}, ` +
          `${((Date.now() - started) / 1000).toFixed(2)} s to the view, ${Math.round((r.html?.length ?? 0) / 1024)} KB`
      );
    } catch (e) {
      if (e instanceof Superseded) {
        return;
      }
      this.log.appendLine(`diagram ${t.qualname} failed: ${e}`);
      if (this.view && this.target === t) {
        this.shown = undefined;
        this.setPage(undefined, `expex could not draw ${t.qualname}:\n${e}`);
      }
    }
  }

  /** Show a result: in the live page when it shows the same function, else in a new page. */
  private draw(r: DiagramResult, asked: string): string {
    const [qualname, flow] = asked.split("|");
    const fn = `${r.file}:${r.qualname ?? qualname}|${flow}`;
    const live = this.live;
    if (this.view && live && live.ready && live.fn === fn && (r.page || !r.html)) {
      const c = this.chrome(r);
      this.view.webview.postMessage({
        type: "update",
        dot: c.dot,
        pick: c.pick,
        after: c.err + (r.html ? "" : `<div class="xs-note">${esc(r.reason ?? "not drawn")}: showing the last diagram</div>`),
        xs: r.html ? { file: r.file, sources: r.sources ?? {}, error: r.error ?? null } : { error: r.error ?? null },
        data: r.html ? r.page : null,
      });
      return r.html ? "updated in place" : "kept the last diagram";
    }
    this.setPage(r, undefined, fn);
    return "new page";
  }

  private setPage(r?: DiagramResult, message?: string, fn?: string): void {
    if (!this.view) {
      return;
    }
    this.gen++;
    this.lit = "";
    this.live = r?.html && fn ? { fn, gen: this.gen, ready: false } : undefined;
    this.view.webview.html = this.page(r, message);
  }

  private async open(file: string, line: number): Promise<void> {
    const uri = vscode.Uri.file(file);
    const doc = await vscode.workspace.openTextDocument(uri);
    const at = Math.max(0, Math.min(line - 1, doc.lineCount - 1));
    const range = new vscode.Range(at, doc.lineAt(at).firstNonWhitespaceCharacterIndex, at, doc.lineAt(at).text.length);
    this.lastJump = { uri: uri.toString(), line: at };
    const column =
      vscode.window.visibleTextEditors.find((e) => e.document.uri.toString() === uri.toString())?.viewColumn ??
      this.target?.column ??
      vscode.ViewColumn.One;
    const editor = await vscode.window.showTextDocument(doc, { viewColumn: column, selection: range });
    editor.revealRange(range, vscode.TextEditorRevealType.InCenterIfOutsideViewport);
  }

  private hover(file?: string, line?: number): void {
    for (const e of vscode.window.visibleTextEditors) {
      const here = !!file && !!line && e.document.uri.fsPath === file && line <= e.document.lineCount;
      e.setDecorations(this.hoverLine, here ? [new vscode.Range(line! - 1, 0, line! - 1, 0)] : []);
    }
  }

  private async onMessage(m: any): Promise<void> {
    if (m?.type === "open" && typeof m.file === "string" && typeof m.line === "number") {
      this.hover();
      await this.open(m.file, m.line);
    } else if (m?.type === "hover") {
      this.hover(m.file, m.line);
    } else if (m?.type === "link" && typeof m.href === "string" && /^https?:/.test(m.href)) {
      vscode.env.openExternal(vscode.Uri.parse(m.href));
    } else if (m?.type === "pick" && typeof m.qualname === "string" && this.file) {
      this.showFunction(this.file, m.qualname);
    } else if (m?.type === "size" && typeof m.w === "number" && typeof m.h === "number") {
      this.size = { w: m.w, h: m.h };
      this.turn();
    } else if (m?.type === "rendered" || m?.type === "updated") {
      if (this.live && this.live.gen === m.gen) {
        this.live.ready = true;
      }
      this.lightActive();
    }
  }

  /** Draw the diagram again when the direction it should flow in changed. */
  turn(): void {
    if (this.drawn && this.flow() !== this.drawn && this.target) {
      this.update("turned");
    }
  }

  /** Top to bottom in a tall view (a side bar), left to right in a wide one, unless the setting fixes it. */
  private flow(): Flow {
    const fixed = vscode.workspace.getConfiguration("expex").get<string>("diagram.direction", "auto");
    if (fixed === "down" || fixed === "right") {
      return fixed;
    }
    return !this.size || this.size.h >= this.size.w ? "down" : "right";
  }

  /** The bar's parts (the verdict's dot, the list of functions) and the error box. */
  private chrome(r?: DiagramResult): { dot: string; pick: string; err: string } {
    const ok = r?.status ? (r.error ? "bad" : "ok") : "none";
    const dot = `<span class="xs-dot ${ok}" title="${esc(r?.status ?? "not proved")}"></span>`;
    const err = r?.error;
    const errBox = err
      ? `<details class="xs-error" open><summary>` +
        (err.code ? `<a href="#" data-href="${esc(err.href ?? "")}" class="xs-code">${esc(err.code)}</a> ` : "") +
        `${esc(err.kind ?? "error")}` +
        (err.line ? ` · <a href="#" data-line="${err.line}">line ${err.line}</a>` : "") +
        (err.href ? ` · <a href="#" data-href="${esc(err.href)}">explain</a>` : "") +
        `</summary><pre>${esc(err.message || "")}</pre></details>`
      : "";
    const doc = this.file && vscode.workspace.textDocuments.find((d) => d.uri.toString() === this.file!.toString());
    const names = doc ? functionsIn(doc) : [];
    const current = this.target?.uri.toString() === this.file?.toString() ? this.target?.qualname : undefined;
    if (current && !names.includes(current)) {
      names.unshift(current);
    }
    const pick =
      `<select class="xs-pick" title="Function to draw">` +
      (current ? "" : `<option value="" selected disabled>Pick a function…</option>`) +
      names.map((n) => `<option${n === current ? " selected" : ""}>${esc(n)}</option>`).join("") +
      `</select>`;
    return { dot, pick, err: errBox };
  }

  /** The webview's page: expex's diagram page with the view's bar, or a message. */
  private page(r?: DiagramResult, message?: string): string {
    const nonce = crypto.randomBytes(16).toString("base64");
    const theme = themeOf(vscode.window.activeColorTheme.kind);
    const csp =
      `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data: blob:; ` +
      `style-src 'unsafe-inline'; script-src 'nonce-${nonce}';">`;
    const c = this.chrome(r);
    const bar = `<div class="xs-bar">${c.dot}${c.pick}<span class="xs-tools"></span></div>`;
    const state = { theme, gen: this.gen, file: r?.file ?? null, sources: r?.sources ?? {}, error: r?.error ?? null };
    const style = `<style>${CSS}</style>`;
    const script = `<script nonce="${nonce}">const XS = ${JSON.stringify(state).replace(/</g, "\\u003c")};\n(() => {${SCRIPT}})();</script>`;
    if (!r?.html) {
      const text = message ?? r?.reason ?? "No diagram.";
      const loading = text.startsWith("Drawing ") ? " xs-loading" : "";
      return (
        `<!doctype html><html lang="en" data-vscode="1"><head><meta charset="utf-8">${csp}${style}</head>` +
        `<body class="xs-empty">${this.file ? bar : ""}${c.err}<div class="xs-reason${loading}">${esc(text)}</div>${script}</body></html>`
      );
    }
    // (function replacements: the texts may hold `$&` and the like)
    return r.html
      .replace('<html lang="en">', () => `<html lang="en" data-vscode="1">`)
      .replace("<head>", () => `<head>${csp}`)
      .replace("</head>", () => `${style}</head>`)
      .replace(/<script>/g, () => `<script nonce="${nonce}">`)
      .replace("<body>", () => `<body>${bar}${c.err}`)
      .replace("</body>", () => `${script}</body>`);
  }
}

// The page's own colours (var(--bg) ...) follow VS Code's; the SVG keeps its light and dark palette
// (data-theme), with the side bar's background, and plain black and white ink in high contrast.
const CSS = `
html:root[data-vscode][data-vscode] { --bg: var(--vscode-sideBar-background, var(--vscode-editor-background));
  --fg: var(--vscode-foreground); --muted: var(--vscode-descriptionForeground);
  --panel: var(--vscode-sideBar-background, var(--vscode-editor-background));
  --border: var(--vscode-sideBarSectionHeader-border, var(--vscode-panel-border, #8884)); --accent: var(--vscode-focusBorder);
  --code: var(--vscode-textCodeBlock-background, var(--vscode-editor-background)); --bad: var(--vscode-errorForeground); }
html[data-vscode] body { font-family: var(--vscode-font-family); font-size: var(--vscode-font-size, 13px);
  background: var(--bg); color: var(--fg); margin: 0; }
html[data-vscode] header { display: none; }
html[data-vscode] svg.expex-diagram.expex-diagram { --xd-bg: var(--bg); }
html[data-hc="dark"] svg.expex-diagram.expex-diagram { --xd-bg: #000; --xd-ink: #fff; --xd-ink2: #fff; --xd-axis: #c8c8c8;
  --xd-panel2: #000; --xd-wash: #000; }
html[data-hc="light"] svg.expex-diagram.expex-diagram { --xd-bg: #fff; --xd-ink: #000; --xd-ink2: #000; --xd-axis: #333;
  --xd-panel2: #fff; --xd-wash: #fff; }
html[data-hc] svg.expex-diagram path, html[data-hc] svg.expex-diagram rect { stroke-width: 1.5px; }
html[data-vscode] aside { font-size: 12px; padding: 8px 12px; }
@media (max-width: 720px) { html[data-vscode] aside { max-height: 32% !important; } html[data-vscode] aside:empty, html[data-vscode] aside.xs-overview { display: none; } }
#stage g.nd, #stage g.pn, #stage g.pt { cursor: pointer; }
#stage g.xs-hl > rect, #stage g.xs-hl > path { stroke: var(--vscode-editorCursor-foreground, var(--accent)) !important;
  stroke-width: 2.5px !important; }
.xs-bar { display: flex; align-items: center; gap: 6px; padding: 6px 8px 6px 12px; min-height: 22px; }
.xs-bar select { font: inherit; color: var(--vscode-dropdown-foreground, var(--fg));
  background: var(--vscode-dropdown-background, var(--bg)); border: 1px solid var(--vscode-dropdown-border, var(--border));
  border-radius: 2px; padding: 2px 4px; cursor: pointer; min-width: 0; }
.xs-bar select:focus { outline: 1px solid var(--accent); outline-offset: -1px; }
.xs-pick { flex: 1 1 auto; }
.xs-tools { display: inline-flex; align-items: center; flex: none; }
.xs-tools label { display: inline-flex; align-items: center; font-size: 0; }
.xs-tools select { font-size: var(--vscode-font-size, 13px); }
.xs-dot { flex: none; width: 8px; height: 8px; border-radius: 50%; background: var(--muted); opacity: .5; }
.xs-dot.ok { background: var(--vscode-testing-iconPassed, #3a3); opacity: 1; }
.xs-dot.bad { background: var(--bad); opacity: 1; }
.xs-bar a, .xs-error a { color: var(--vscode-textLink-foreground); text-decoration: none; }
.xs-bar a:hover, .xs-error a:hover { text-decoration: underline; }
.xs-error { margin: 0 8px 6px; padding: 4px 8px; border-left: 3px solid var(--bad);
  background: var(--vscode-inputValidation-errorBackground, transparent); font-size: 12px; max-height: 30vh; overflow: auto; }
.xs-error summary { color: var(--bad); font-weight: 600; cursor: pointer; }
.xs-error pre { margin: 4px 0 2px; white-space: pre-wrap; background: none; border: 0; padding: 0;
  font: 12px/1.45 var(--vscode-editor-font-family, monospace); color: var(--fg); }
.xs-reason { padding: 32px 20px; color: var(--muted); white-space: pre-wrap; text-align: center; line-height: 1.6; }
.xs-reason.xs-loading::before { content: ""; display: block; margin: 0 auto 12px; width: 14px; height: 14px; border-radius: 50%;
  border: 2px solid currentColor; border-right-color: transparent; animation: xs-spin .8s linear infinite; }
@keyframes xs-spin { to { transform: rotate(360deg); } }
.xs-note { margin: 0 12px 6px; color: var(--muted); font-size: 12px; font-style: italic; }
`;

// Runs after the page's own script, in a function of its own (the page declares `stage` and the like): the theme, the bar, clicks and hovers to the source, the cursor's boxes.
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
// the page's depth joins the bar
const tools = document.querySelector(".xs-tools"), depth = document.getElementById("depth");
if (tools && depth) { tools.append(depth.closest("label") || depth); depth.title = "Depth: how many levels of calls are open"; }
const stage = document.getElementById("stage");
// a narrow view keeps its height for the diagram: the details show once a box is hovered or clicked
const aside = document.getElementById("panel");
const overview = () => aside && aside.classList.toggle("xs-overview", !aside.querySelector("h2 + p:not(.muted)") && !aside.querySelector(".msg"));
if (aside) { overview(); new MutationObserver(overview).observe(aside, {childList: true}); }
if (stage) stage.title = "Click a box to open its source, a call to open or fold it. Drag to pan, wheel to zoom.";
function light(ids) {
  document.querySelectorAll(".xs-hl").forEach(e => e.classList.remove("xs-hl"));
  for (const id of ids || []) {
    const sel = '#stage g[data-id="' + id + '"]' + (id[0] === "b" ? ', #stage g.pn[data-loop="' + id.slice(1) + '"]' : "");
    document.querySelectorAll(sel).forEach(e => e.classList.add("xs-hl"));
  }
}
let lit = [];
addEventListener("message", ev => {
  const m = ev.data || {};
  if (m.type === "theme") applyTheme(m.theme);
  if (m.type === "fit") { const f = document.getElementById("fit"); if (f) f.click(); }
  if (m.type === "light") { lit = m.ids; light(lit); }
  if (m.type === "update") {  // the same function drawn again: the page's reload() keeps its state
    document.querySelectorAll(".xs-error, .xs-note").forEach(e => e.remove());
    const t = document.createElement("template");
    t.innerHTML = m.dot + m.pick;
    const [dot, pick] = [...t.content.children];
    document.querySelector(".xs-dot").replaceWith(dot);
    document.querySelector(".xs-pick").replaceWith(pick);
    document.querySelector(".xs-bar").insertAdjacentHTML("afterend", m.after);
    Object.assign(XS, m.xs);
    if (m.data) reload(m.data);
    vscodeApi.postMessage({type: "updated", gen: XS.gen});
  }
});
// a fold or depth change draws the boxes again: light them again
if (stage) new MutationObserver(() => { if (lit.length && !document.querySelector(".xs-hl")) light(lit); }).observe(stage, {childList: true, subtree: true});
document.addEventListener("change", ev => {
  if (ev.target.matches(".xs-pick") && ev.target.value) vscodeApi.postMessage({type: "pick", qualname: ev.target.value});
});
function sourceOf(g) {
  const ids = [g.dataset.id, g.dataset.box != null && +g.dataset.box >= 0 ? "b" + g.dataset.box : null,
               g.dataset.loop != null ? "b" + g.dataset.loop : null];
  for (const id of ids) if (id && XS.sources[id]) return XS.sources[id];
  return null;
}
const boxAt = t => t.closest && t.closest("#stage g.nd, #stage g.pn, #stage g.pt");
let hovered = null;
document.addEventListener("mouseover", ev => {
  const g = boxAt(ev.target);
  if (g === hovered) return;
  hovered = g;
  const src = g && sourceOf(g);
  vscodeApi.postMessage(src ? {type: "hover", file: src.file, line: src.line} : {type: "hover"});
});
document.documentElement.addEventListener("mouseleave", () => { hovered = null; vscodeApi.postMessage({type: "hover"}); });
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
  const g = boxAt(ev.target);
  const src = g && sourceOf(g);
  if (src) vscodeApi.postMessage({type: "open", file: src.file, line: src.line});
}, true);
vscodeApi.postMessage({type: "rendered", gen: XS.gen});
let sized = 0;
const size = () => vscodeApi.postMessage({type: "size", w: window.innerWidth, h: window.innerHeight});
window.addEventListener("resize", () => { clearTimeout(sized); sized = setTimeout(size, 250); });
size();
`;
