// expex shapes for VS Code: on save of a .py file, ask expex for
//     python -m expex shapes <file> --json
// and show its hints as inlay hints at the end of the lines, and its failures
// as diagnostics. The output format is described in src/expex/dev/cli/shapes.py.
// The Diagram view (diagram.ts) draws the function under the cursor; "Edit graph" (editor.ts) opens expex's graph editor.
// Both go through one long-lived `python -m expex serve` per interpreter (server.ts).

import * as fs from "fs";
import * as path from "path";
import * as vscode from "vscode";
import { DiagramResult, DiagramView } from "./diagram";
import { GraphEditors } from "./editor";
import { defRange, entryPoints, qualnameAt, usesExpex } from "./python";
import { Servers, Superseded } from "./server";

interface Hint {
  file: string;
  line: number; // 1-based
  column: number; // 0-based
  end_column: number;
  text: string;
}

interface Diagnostic {
  file: string;
  line: number;
  column: number;
  end_column: number;
  severity: "error" | "warning" | "information";
  message: string;
  code?: string | null; // "EX102": the section of docs/errors.md that explains the error
  href?: string; // the link to that section
}

interface Result {
  hints: Hint[];
  diagnostics: Diagnostic[];
}

const SEVERITY: Record<string, vscode.DiagnosticSeverity> = {
  error: vscode.DiagnosticSeverity.Error,
  warning: vscode.DiagnosticSeverity.Warning,
  information: vscode.DiagnosticSeverity.Information,
};

const hints = new Map<string, Hint[]>(); // document uri -> its hints
const hintsChanged = new vscode.EventEmitter<void>();
let diagnostics: vscode.DiagnosticCollection;
let log: vscode.OutputChannel;
let servers: Servers;
let view: DiagramView;
let editors: GraphEditors;
const lensesChanged = new vscode.EventEmitter<void>();
let hintBlock = ""; // the function whose hints are shown, with `expex.hints.scope` "function"
let status: vscode.StatusBarItem;
let running = 0; // requests to expex in flight
let failed: string | undefined; // the last request's failure, until one succeeds

/** Count a request to expex in the status bar while it runs. */
async function track<T>(request: Promise<T>): Promise<T> {
  running++;
  showStatus();
  try {
    const answer = await request;
    failed = undefined;
    return answer;
  } catch (e) {
    if (!(e instanceof Superseded)) {
      failed = String(e);
    }
    throw e;
  } finally {
    running--;
    showStatus();
  }
}

function showStatus(): void {
  status.text = running ? "$(sync~spin) expex" : failed ? "$(error) expex" : "$(symbol-structure) expex";
  status.tooltip = running ? "expex is working…" : failed ? `expex failed: ${failed}\nClick for options` : "expex: click for options";
  status.backgroundColor = failed && !running ? new vscode.ThemeColor("statusBarItem.errorBackground") : undefined;
}

/** Shift a file's hints by the lines an edit added or removed; hints on lines it rewrote go. */
function moveHints(e: vscode.TextDocumentChangeEvent): void {
  const key = e.document.uri.toString();
  let hs = hints.get(key);
  if (!hs) {
    return;
  }
  const changes = [...e.contentChanges].sort((a, b) => b.range.start.line - a.range.start.line);
  let moved = false;
  for (const c of changes) {
    const first = c.range.start.line + 1; // 1-based, like the hints
    const last = c.range.end.line + 1;
    const delta = c.text.split("\n").length - 1 - (last - first);
    if (delta === 0 && first === last) {
      continue;
    }
    moved = true;
    hs = hs
      .filter((h) => h.line <= first || h.line > last)
      .map((h) => (h.line > last ? { ...h, line: h.line + delta } : h));
  }
  if (moved) {
    hints.set(key, hs);
    hintsChanged.fire();
  }
}

/** Check a Python file that uses expex when it is opened, if it has no hints yet. */
function checkIfExpex(doc: vscode.TextDocument): void {
  if (
    doc.languageId === "python" &&
    doc.uri.scheme === "file" &&
    config().get<boolean>("runOnSave", true) &&
    !hints.has(doc.uri.toString()) &&
    usesExpex(doc)
  ) {
    check(doc);
  }
}

function config(): vscode.WorkspaceConfiguration {
  return vscode.workspace.getConfiguration("expex");
}

/** `expex.python`, else the selected interpreter if it is a virtual environment, else the folder's `.venv`, else the selected one, else `python`. */
async function interpreter(uri: vscode.Uri): Promise<string> {
  const setting = config().get<string>("python");
  if (setting) {
    return setting;
  }
  const selected = await selectedInterpreter(uri);
  const isVenv = (exe: string) => fs.existsSync(path.join(path.dirname(path.dirname(exe)), "pyvenv.cfg"));
  if (selected && isVenv(selected)) {
    return selected;
  }
  const folder = vscode.workspace.getWorkspaceFolder(uri)?.uri.fsPath;
  const local = folder && path.join(folder, ".venv", process.platform === "win32" ? "Scripts\\python.exe" : "bin/python");
  if (local && fs.existsSync(local)) {
    return local;
  }
  return selected ?? "python";
}

/** The interpreter the Python extension selected for this file, if it says. */
async function selectedInterpreter(uri: vscode.Uri): Promise<string | undefined> {
  const ext = vscode.extensions.getExtension("ms-python.python");
  if (ext) {
    try {
      const api: any = ext.isActive ? ext.exports : await ext.activate();
      const envs = api?.environments;
      if (envs?.getActiveEnvironmentPath) {
        const active = envs.getActiveEnvironmentPath(uri);
        const env = await envs.resolveEnvironment(active);
        const exe: string | undefined = env?.executable?.uri?.fsPath ?? active?.path;
        if (exe) {
          return exe;
        }
      }
      const details = api?.settings?.getExecutionDetails?.(uri);
      if (details?.execCommand?.length) {
        return details.execCommand[0];
      }
    } catch (e) {
      log.appendLine(`could not ask the Python extension for an interpreter: ${e}`);
    }
  }
  return undefined;
}

/** The server for a file: its interpreter, in its workspace folder. */
async function serverFor(uri: vscode.Uri) {
  const python = await interpreter(uri);
  const cwd = vscode.workspace.getWorkspaceFolder(uri)?.uri.fsPath ?? path.dirname(uri.fsPath);
  return servers.get(python, cwd);
}

async function check(doc: vscode.TextDocument): Promise<void> {
  if (doc.languageId !== "python" || doc.uri.scheme !== "file") {
    return;
  }
  const file = doc.uri.fsPath;
  const started = Date.now();
  try {
    const server = await serverFor(doc.uri);
    const a = await track(server.request<Result>(`shapes:${file}`, { command: "shapes", file }, timeout()));
    log.appendLine(
      `${path.basename(file)}: ${a.result.hints.length} hints, ${a.result.diagnostics.length} diagnostics ` +
        `in ${((Date.now() - started) / 1000).toFixed(2)} s` +
        (a.fresh
          ? " (new process)"
          : ` (${a.seconds.toFixed(2)} s in expex, ${a.reloaded} modules re-imported, ${a.cached} functions not proved again)`)
    );
    show(doc.uri, a.result);
  } catch (e) {
    if (!(e instanceof Superseded)) {
      log.appendLine(`${path.basename(file)}: expex failed: ${e}`);
    }
  }
}

function timeout(): number {
  return config().get<number>("timeout", 120);
}

function show(uri: vscode.Uri, result: Result): void {
  hints.set(uri.toString(), result.hints);
  diagnostics.set(
    uri,
    result.diagnostics.map((d) => {
      const range = new vscode.Range(d.line - 1, d.column, d.line - 1, d.end_column);
      const diag = new vscode.Diagnostic(range, d.message, SEVERITY[d.severity] ?? vscode.DiagnosticSeverity.Error);
      diag.source = "expex";
      if (d.code) {
        diag.code = d.href ? { value: d.code, target: vscode.Uri.parse(d.href) } : d.code;
      }
      return diag;
    })
  );
  hintsChanged.fire();
}

/** One hint per line, at its end: `f32[B, T]`, or `h: f32[D], c: f32[D]` when a line assigns several names. */
class ShapeHints implements vscode.InlayHintsProvider {
  onDidChangeInlayHints = hintsChanged.event;

  provideInlayHints(doc: vscode.TextDocument, range: vscode.Range): vscode.InlayHint[] {
    if (!config().get<boolean>("hints.enabled", true)) {
      return [];
    }
    let shown: vscode.Range | undefined = range;
    if (config().get<string>("hints.scope", "function") === "function") {
      const editor = vscode.window.activeTextEditor;
      const block = editor?.document === doc ? defRange(doc, editor.selection.active.line) : undefined;
      shown = block && range.intersection(block);
    }
    if (!shown) {
      return [];
    }
    const byLine = new Map<number, Hint[]>();
    for (const h of hints.get(doc.uri.toString()) ?? []) {
      const line = h.line - 1;
      if (line < shown.start.line || line > shown.end.line || line >= doc.lineCount) {
        continue;
      }
      byLine.set(line, [...(byLine.get(line) ?? []), h]);
    }
    const out: vscode.InlayHint[] = [];
    for (const [line, hs] of byLine) {
      const text = doc.lineAt(line).text;
      const label =
        hs.length === 1
          ? hs[0].text
          : hs
              .map((h) => (h.text.startsWith("->") ? h.text : `${text.slice(h.column, h.end_column)}: ${h.text}`))
              .join(", ");
      const hint = new vscode.InlayHint(new vscode.Position(line, text.length), label, vscode.InlayHintKind.Type);
      hint.paddingLeft = true;
      out.push(hint);
    }
    return out;
  }
}

/** The shape of the name under the mouse, or of every name a line assigns. */
class ShapeHover implements vscode.HoverProvider {
  provideHover(doc: vscode.TextDocument, pos: vscode.Position): vscode.Hover | undefined {
    const line = (hints.get(doc.uri.toString()) ?? []).filter((h) => h.line - 1 === pos.line);
    const at = line.filter((h) => h.column <= pos.character && pos.character < h.end_column);
    if (!at.length) {
      return undefined;
    }
    const text = doc.lineAt(pos.line).text;
    const md = new vscode.MarkdownString();
    md.appendCodeblock(
      at.map((h) => (h.text.startsWith("->") ? h.text : `${text.slice(h.column, h.end_column)}: ${h.text}`)).join("\n"),
      "python"
    );
    return new vscode.Hover(md, new vscode.Range(pos.line, at[0].column, pos.line, at[0].end_column));
  }
}

/** "Diagram" and "Edit graph" above each struct and decorated function of a file that imports expex. */
class EntryLenses implements vscode.CodeLensProvider {
  onDidChangeCodeLenses = lensesChanged.event;

  provideCodeLenses(doc: vscode.TextDocument): vscode.CodeLens[] {
    if (!config().get<boolean>("codeLens", true) || !usesExpex(doc)) {
      return [];
    }
    return entryPoints(doc).flatMap(({ line, name }) => {
      const range = new vscode.Range(line, 0, line, 0);
      return [
        new vscode.CodeLens(range, { title: "$(type-hierarchy) Diagram", command: "expex.showDiagramOf", arguments: [doc.uri, name] }),
        new vscode.CodeLens(range, { title: "$(edit) Edit graph", command: "expex.editGraph", arguments: [doc.uri, name] }),
      ];
    });
  }
}

/** With hints for the current function only: show the new function's when the cursor enters it. */
function cursorMoved(editor: vscode.TextEditor): void {
  if (config().get<string>("hints.scope", "function") !== "function" || editor.document.languageId !== "python") {
    return;
  }
  const r = defRange(editor.document, editor.selection.active.line);
  const key = r ? `${editor.document.uri}:${r.start.line}` : "";
  if (key !== hintBlock) {
    hintBlock = key;
    hintsChanged.fire();
  }
}

/** The graph editor's target for the cursor: its top-level struct or function, or the one the view shows. */
function editTarget(): { uri: vscode.Uri; target: string } | undefined {
  const editor = vscode.window.activeTextEditor;
  if (editor?.document.languageId === "python") {
    const q = qualnameAt(editor.document, editor.selection.active.line);
    if (q) {
      return { uri: editor.document.uri, target: q.split(".")[0] };
    }
  }
  const shown = view.current;
  return shown && { uri: shown.uri, target: shown.qualname.split(".")[0] };
}

export function activate(context: vscode.ExtensionContext): void {
  log = vscode.window.createOutputChannel("expex");
  diagnostics = vscode.languages.createDiagnosticCollection("expex");
  servers = new Servers(log);
  status = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
  status.command = "expex.menu";
  showStatus();
  status.show();
  view = new DiagramView(async (uri, target, flow) => {
    const server = await serverFor(uri);
    return track(server.request<DiagramResult>("diagram", { command: "diagram", target, page: true, flow }, timeout()));
  }, log, vscode.Uri.joinPath(context.extensionUri, "media", "expex.svg"));
  editors = new GraphEditors(interpreter, log, (uri) => {
    // an edit was applied: VS Code reloads the file; check it and draw it again once it has
    setTimeout(() => {
      const doc = vscode.workspace.textDocuments.find((d) => d.uri.toString() === uri.toString());
      if (doc) {
        view.saved(doc);
        check(doc);
      }
    }, 300);
  });
  const command = (id: string, f: (...args: any[]) => unknown) => vscode.commands.registerCommand(id, f);
  context.subscriptions.push(
    log,
    diagnostics,
    hintsChanged,
    lensesChanged,
    servers,
    view,
    editors,
    status,
    vscode.window.registerWebviewViewProvider(DiagramView.id, view, { webviewOptions: { retainContextWhenHidden: true } }),
    vscode.languages.registerInlayHintsProvider({ language: "python", scheme: "file" }, new ShapeHints()),
    vscode.languages.registerHoverProvider({ language: "python", scheme: "file" }, new ShapeHover()),
    vscode.languages.registerCodeLensProvider({ language: "python", scheme: "file" }, new EntryLenses()),
    vscode.workspace.onDidSaveTextDocument((doc) => {
      view.saved(doc); // first: the diagram is what one is looking at
      if (config().get<boolean>("runOnSave", true)) {
        check(doc);
      }
    }),
    vscode.window.onDidChangeTextEditorSelection((e) => {
      view.follow(e.textEditor);
      cursorMoved(e.textEditor);
    }),
    vscode.window.onDidChangeActiveTextEditor((e) => {
      if (e) {
        view.follow(e);
        cursorMoved(e);
      }
    }),
    vscode.window.onDidChangeActiveColorTheme(() => view.themeChanged()),
    vscode.workspace.onDidChangeTextDocument(moveHints),
    vscode.workspace.onDidOpenTextDocument(checkIfExpex),
    vscode.workspace.onDidCloseTextDocument((doc) => {
      hints.delete(doc.uri.toString());
      diagnostics.delete(doc.uri);
    }),
    vscode.workspace.onDidChangeConfiguration((e) => {
      if (e.affectsConfiguration("expex.hints")) {
        hintBlock = "";
        hintsChanged.fire();
      }
      if (e.affectsConfiguration("expex.codeLens")) {
        lensesChanged.fire();
      }
      if (e.affectsConfiguration("expex.diagram.direction")) {
        view.turn();
      }
    }),
    command("expex.check", () => {
      const doc = vscode.window.activeTextEditor?.document;
      if (doc) {
        check(doc);
      }
    }),
    command("expex.showDiagram", () => view.show()),
    command("expex.showDiagramOf", (uri: vscode.Uri, qualname: string) => view.showFunction(uri, qualname)),
    command("expex.pin", () => view.setFollowing(false)),
    command("expex.follow", () => view.setFollowing(true)),
    command("expex.fit", () => view.fit()),
    command("expex.goToSource", () => view.goToSource()),
    command("expex.editGraph", (uri?: vscode.Uri, target?: string) => {
      const t = uri && target ? { uri, target } : editTarget();
      if (t) {
        editors.edit(t.uri, t.target);
      } else {
        vscode.window.showInformationMessage("Put the cursor in a struct or an @fn function to edit its graph.");
      }
    }),
    command("expex.restart", () => {
      servers.restart();
      failed = undefined;
      showStatus();
      log.appendLine("expex servers stopped; the next request starts a new one");
      const doc = vscode.window.activeTextEditor?.document;
      if (doc) {
        check(doc);
      }
    }),
    command("expex.showLog", () => log.show(true)),
    command("expex.toggleHints", async () => {
      const on = config().get<boolean>("hints.enabled", true);
      await config().update("hints.enabled", !on, vscode.ConfigurationTarget.Global);
    }),
    command("expex.menu", async () => {
      const hintsOn = config().get<boolean>("hints.enabled", true);
      const items: (vscode.QuickPickItem & { command: string })[] = [
        { label: "$(type-hierarchy) Show diagram", description: "of the function under the cursor", command: "expex.showDiagram" },
        { label: "$(edit) Edit graph", description: "of the struct or function under the cursor", command: "expex.editGraph" },
        { label: "$(check) Check this file", description: "shapes and errors", command: "expex.check" },
        { label: `$(eye${hintsOn ? "-closed" : ""}) ${hintsOn ? "Hide" : "Show"} shape hints`, command: "expex.toggleHints" },
        { label: "$(output) Show log", command: "expex.showLog" },
        { label: "$(debug-restart) Restart expex", description: "after changing expex itself", command: "expex.restart" },
      ];
      const picked = await vscode.window.showQuickPick(items, { title: failed ? `expex failed: ${failed}` : "expex" });
      if (picked) {
        vscode.commands.executeCommand(picked.command);
      }
    })
  );
  vscode.workspace.textDocuments.forEach(checkIfExpex);
}

export function deactivate(): void {
  servers?.dispose();
}
