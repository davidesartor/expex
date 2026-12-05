// expex shapes for VS Code: on save of a .py file, ask expex for
//     python -m expex shapes <file> --json
// and show its hints as inlay hints at the end of the lines, and its failures
// as diagnostics. The output format is described in src/expex/cli/shapes.py.
// "expex: Show diagram" (diagram.ts) draws the function under the cursor beside the editor.
// Both go through one long-lived `python -m expex serve` per interpreter (server.ts).

import * as path from "path";
import * as vscode from "vscode";
import { DiagramPanel, DiagramResult } from "./diagram";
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
let panel: DiagramPanel;

function config(): vscode.WorkspaceConfiguration {
  return vscode.workspace.getConfiguration("expex");
}

/** The interpreter the Python extension selected for this file, else `expex.python`, else `python`. */
async function interpreter(uri: vscode.Uri): Promise<string> {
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
  return config().get<string>("python") || "python";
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
    const a = await server.request<Result>(`shapes:${file}`, { command: "shapes", file }, timeout());
    log.appendLine(
      `${path.basename(file)}: ${a.result.hints.length} hints, ${a.result.diagnostics.length} diagnostics ` +
        `in ${((Date.now() - started) / 1000).toFixed(2)} s` +
        (a.fresh ? " (new process)" : ` (${a.seconds.toFixed(2)} s in expex, ${a.reloaded} modules re-imported)`)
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
    const byLine = new Map<number, Hint[]>();
    for (const h of hints.get(doc.uri.toString()) ?? []) {
      const line = h.line - 1;
      if (line < range.start.line || line > range.end.line || line >= doc.lineCount) {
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

export function activate(context: vscode.ExtensionContext): void {
  log = vscode.window.createOutputChannel("expex");
  diagnostics = vscode.languages.createDiagnosticCollection("expex");
  servers = new Servers(log);
  panel = new DiagramPanel(async (uri, target) => {
    const server = await serverFor(uri);
    return server.request<DiagramResult>("diagram", { command: "diagram", target }, timeout());
  }, log);
  context.subscriptions.push(
    log,
    diagnostics,
    hintsChanged,
    servers,
    panel,
    vscode.languages.registerInlayHintsProvider({ language: "python", scheme: "file" }, new ShapeHints()),
    vscode.workspace.onDidSaveTextDocument((doc) => {
      panel.saved(doc); // first: the panel is what one is looking at
      if (config().get<boolean>("runOnSave", true)) {
        check(doc);
      }
    }),
    vscode.window.onDidChangeTextEditorSelection((e) => panel.follow(e.textEditor)),
    vscode.window.onDidChangeActiveTextEditor((e) => e && panel.follow(e)),
    vscode.window.onDidChangeActiveColorTheme(() => panel.themeChanged()),
    vscode.workspace.onDidChangeTextDocument((e) => {
      // hints are by line number: once lines move, they are stale until the next save
      if (e.contentChanges.some((c) => c.text.includes("\n") || c.range.start.line !== c.range.end.line)) {
        if (hints.delete(e.document.uri.toString())) {
          hintsChanged.fire();
        }
      }
    }),
    vscode.workspace.onDidCloseTextDocument((doc) => {
      hints.delete(doc.uri.toString());
      diagnostics.delete(doc.uri);
    }),
    vscode.workspace.onDidChangeConfiguration((e) => {
      if (e.affectsConfiguration("expex.hints")) {
        hintsChanged.fire();
      }
    }),
    vscode.commands.registerCommand("expex.check", () => {
      const doc = vscode.window.activeTextEditor?.document;
      if (doc) {
        check(doc);
      }
    }),
    vscode.commands.registerCommand("expex.showDiagram", () => panel.show()),
    vscode.commands.registerCommand("expex.restart", () => {
      servers.restart();
      log.appendLine("expex servers stopped; the next request starts a new one");
    }),
    vscode.commands.registerCommand("expex.toggleHints", async () => {
      const on = config().get<boolean>("hints.enabled", true);
      await config().update("hints.enabled", !on, vscode.ConfigurationTarget.Global);
    })
  );
}

export function deactivate(): void {
  servers?.dispose();
}
