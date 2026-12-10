// "expex: Edit graph": `python -m expex edit FILE:TARGET --no-browser` (src/expex/dev/edit/) in an editor tab.
// Its page is served on localhost by that process, and shown in a frame at the address VS Code forwards it to.

import { ChildProcess, spawn } from "child_process";
import * as path from "path";
import * as vscode from "vscode";

const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);

export class GraphEditors implements vscode.Disposable {
  private panels = new Map<string, vscode.WebviewPanel>();

  constructor(
    private python: (uri: vscode.Uri) => Promise<string>,
    private log: vscode.OutputChannel,
    private changedOnDisk: (uri: vscode.Uri) => void
  ) {}

  async edit(uri: vscode.Uri, target: string): Promise<void> {
    const key = `${uri.fsPath}:${target}`;
    const open = this.panels.get(key);
    if (open) {
      open.reveal();
      return;
    }
    const panel = vscode.window.createWebviewPanel(
      "expex.edit",
      `Edit ${target}`,
      vscode.ViewColumn.Beside,
      { enableScripts: true, retainContextWhenHidden: true, localResourceRoots: [] }
    );
    this.panels.set(key, panel);
    panel.webview.html = message(`Starting the graph editor for ${target}…`, true);

    const cwd = vscode.workspace.getWorkspaceFolder(uri)?.uri.fsPath ?? path.dirname(uri.fsPath);
    const python = await this.python(uri);
    this.log.appendLine(`graph editor: ${python} -m expex edit ${key} --no-browser`);
    const proc = spawn(python, ["-u", "-m", "expex", "edit", key, "--no-browser"], {
      cwd,
      detached: process.platform !== "win32",
      env: { ...process.env, PYTHONUNBUFFERED: "1" },
    });
    let closed = false;
    let out = "";
    let err = "";
    let url: string | undefined;
    proc.stdout?.on("data", async (d) => {
      out += d;
      const m = /(http:\/\/127\.0\.0\.1:\d+\/)/.exec(out);
      if (m && !url) {
        url = m[1];
        const external = (await vscode.env.asExternalUri(vscode.Uri.parse(url))).toString(true);
        this.log.appendLine(`graph editor ${target}: ${url}${external !== url ? ` (forwarded to ${external})` : ""}`);
        if (!closed) {
          panel.webview.html = frame(external);
        }
      }
    });
    proc.stderr?.on("data", (d) => {
      err += d;
      this.log.append(String(d));
    });
    const stopped = (why: string) => {
      this.log.appendLine(`graph editor ${target}: ${why}`);
      if (!closed) {
        panel.webview.html = message(`The graph editor stopped: ${why}.\n\n${err.slice(-4000)}`, false);
      }
    };
    proc.on("error", (e) => stopped(String(e)));
    proc.on("exit", (code, signal) => stopped(signal ? `killed by ${signal}` : `exit code ${code}`));

    // an applied edit writes the file: check it and draw it again
    const watcher = vscode.workspace.createFileSystemWatcher(
      new vscode.RelativePattern(vscode.Uri.file(path.dirname(uri.fsPath)), path.basename(uri.fsPath))
    );
    watcher.onDidChange(() => this.changedOnDisk(uri));
    panel.onDidDispose(() => {
      closed = true;
      this.panels.delete(key);
      watcher.dispose();
      kill(proc);
    });
  }

  dispose(): void {
    for (const p of [...this.panels.values()]) {
      p.dispose();
    }
  }
}

function kill(proc: ChildProcess): void {
  if (proc.exitCode !== null || !proc.pid) {
    return;
  }
  try {
    process.kill(-proc.pid, "SIGTERM"); // its whole group: expex's worker threads and anything it started
  } catch {
    proc.kill();
  }
}

function frame(url: string): string {
  const origin = new URL(url).origin;
  return (
    `<!doctype html><html><head><meta charset="utf-8">` +
    `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; frame-src ${origin}; style-src 'unsafe-inline';">` +
    `<style>html, body { height: 100%; margin: 0; padding: 0; overflow: hidden; } iframe { border: 0; width: 100%; height: 100%; }</style>` +
    `</head><body><iframe src="${esc(url)}" allow="clipboard-read; clipboard-write"></iframe></body></html>`
  );
}

function message(text: string, loading: boolean): string {
  return (
    `<!doctype html><html><head><meta charset="utf-8">` +
    `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';">` +
    `<style>body { font-family: var(--vscode-font-family); color: var(--vscode-descriptionForeground); padding: 40px 24px;` +
    ` text-align: center; white-space: pre-wrap; line-height: 1.6; }` +
    ` pre { text-align: left; font: 12px/1.45 var(--vscode-editor-font-family, monospace); color: var(--vscode-foreground); }` +
    ` .spin { margin: 0 auto 12px; width: 14px; height: 14px; border-radius: 50%; border: 2px solid currentColor;` +
    ` border-right-color: transparent; animation: s .8s linear infinite; } @keyframes s { to { transform: rotate(360deg); } }</style>` +
    `</head><body>${loading ? `<div class="spin"></div>` : ""}${loading ? esc(text) : `<pre>${esc(text)}</pre>`}</body></html>`
  );
}
