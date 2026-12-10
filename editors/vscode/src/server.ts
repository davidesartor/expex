// One long-lived `python -m expex serve` per interpreter and folder, spoken to in JSON lines
// (src/expex/dev/cli/serve.py). It imports JAX once, re-imports only the user's modules that changed
// and those that import them, and does not prove again a function whose code did not change.
//
// Requests run one at a time, in order. A request waiting in the queue is replaced by a newer one
// with the same key (a save while the previous save's check is still waiting). If the interpreter's
// expex has no `serve` (an older version), each request runs its own process instead.

import { ChildProcess, execFile, spawn } from "child_process";
import * as vscode from "vscode";

export type Request =
  | { command: "shapes"; file: string }
  | { command: "diagram"; target: string; depth?: number; page?: boolean; flow?: "down" | "right" }; // page: the page's data too

export interface Answer<T> {
  result: T;
  seconds: number; // time spent in Python on the request
  reloaded: number; // user modules re-imported for it
  cached: number; // functions whose proof or diagram was kept from an earlier request
  fresh: boolean; // answered by a new process (no server)
}

export class Superseded extends Error {
  constructor() {
    super("superseded by a newer request");
  }
}

interface Job {
  key: string;
  body: Request;
  timeout: number;
  resolve: (a: Answer<any>) => void;
  reject: (e: Error) => void;
}

export class Server {
  private child?: ChildProcess;
  private ready?: Promise<boolean>;
  private buf = "";
  private nextId = 1;
  private queue: Job[] = [];
  private running?: { id: number; job: Job; timer: NodeJS.Timeout };
  private starting = false; // pump() is waiting for the server to say it is ready
  private noServer = false; // the interpreter's expex cannot `serve`: one process per request

  constructor(readonly python: string, readonly cwd: string, private log: vscode.OutputChannel, useServer = true) {
    this.noServer = !useServer;
  }

  /** Run a request; resolves with its result, rejects with Superseded if a newer one with its key replaced it. */
  request<T>(key: string, body: Request, timeoutSeconds: number): Promise<Answer<T>> {
    return new Promise((resolve, reject) => {
      const old = this.queue.findIndex((j) => j.key === key);
      if (old >= 0) {
        this.queue[old].reject(new Superseded());
        this.queue.splice(old, 1);
      }
      this.queue.push({ key, body, timeout: timeoutSeconds * 1000, resolve, reject });
      this.pump();
    });
  }

  dispose(): void {
    this.stop(new Error("expex server stopped"));
    for (const j of this.queue.splice(0)) {
      j.reject(new Error("expex server stopped"));
    }
  }

  private start(): Promise<boolean> {
    if (this.ready) {
      return this.ready;
    }
    const args = ["-m", "expex", "serve"];
    this.log.appendLine(`starting ${this.python} ${args.join(" ")}  (in ${this.cwd})`);
    const started = Date.now();
    const child = spawn(this.python, args, { cwd: this.cwd, stdio: ["pipe", "pipe", "pipe"] });
    this.child = child;
    this.buf = "";
    let stderr = "";
    this.ready = new Promise<boolean>((resolve) => {
      let said = false;
      const onLine = (line: string) => {
        let msg: any;
        try {
          msg = JSON.parse(line);
        } catch {
          this.log.appendLine(`expex serve: ${line}`);
          return;
        }
        if (msg.ready) {
          said = true;
          this.log.appendLine(`expex serve ready in ${((Date.now() - started) / 1000).toFixed(2)} s`);
          resolve(true);
        } else {
          this.answer(msg);
        }
      };
      child.stdout!.setEncoding("utf8");
      child.stdout!.on("data", (chunk: string) => {
        this.buf += chunk;
        let nl: number;
        while ((nl = this.buf.indexOf("\n")) >= 0) {
          const line = this.buf.slice(0, nl);
          this.buf = this.buf.slice(nl + 1);
          if (line.trim()) {
            onLine(line);
          }
        }
      });
      child.stderr!.setEncoding("utf8");
      child.stderr!.on("data", (chunk: string) => {
        if (!said) {
          stderr += chunk;
        }
        this.log.append(chunk);
      });
      const gone = (why: string) => {
        if (this.child !== child) {
          return;
        }
        this.child = undefined;
        this.ready = undefined;
        if (!said) {
          // no `serve` in this expex (or no expex): fall back to one process per request
          if (/No module named expex/.test(stderr)) {
            vscode.window.showWarningMessage(
              `expex is not installed for ${this.python}. Select another interpreter, or set expex.python.`
            );
          } else {
            this.log.appendLine(`expex serve is not available (${why}): running one process per request`);
            this.noServer = true;
          }
          resolve(false);
        }
        if (this.running) {
          const { job, timer } = this.running;
          clearTimeout(timer);
          this.running = undefined;
          job.reject(new Error(`expex serve exited (${why})`));
          this.pump();
        }
      };
      child.on("exit", (code, signal) => gone(signal ? `signal ${signal}` : `exit code ${code}`));
      child.on("error", (e) => gone(e.message));
    });
    return this.ready;
  }

  private stop(why: Error): void {
    const child = this.child;
    this.child = undefined;
    this.ready = undefined;
    if (this.running) {
      clearTimeout(this.running.timer);
      this.running.job.reject(why);
      this.running = undefined;
    }
    child?.kill();
  }

  private async pump(): Promise<void> {
    if (this.running || this.starting || !this.queue.length) {
      return;
    }
    // claimed before the first await, so that a second pump() waits for this job
    this.starting = true;
    let served: boolean;
    try {
      served = !this.noServer && (await this.start());
    } finally {
      this.starting = false;
    }
    const job = this.queue.shift();
    if (!job) {
      return;
    }
    if (!served || !this.child) {
      this.running = { id: 0, job, timer: setTimeout(() => undefined, 0) };
      this.once(job).then(job.resolve, job.reject).finally(() => {
        this.running = undefined;
        this.pump();
      });
      return;
    }
    const id = this.nextId++;
    const timer = setTimeout(() => {
      this.log.appendLine(`expex serve: request ${id} took over ${job.timeout / 1000} s; restarting the server`);
      this.stop(new Error(`timed out after ${job.timeout / 1000} s`));
      this.pump();
    }, job.timeout);
    this.running = { id, job, timer };
    this.child!.stdin!.write(JSON.stringify({ id, ...job.body }) + "\n");
  }

  private answer(msg: any): void {
    if (!this.running || msg.id !== this.running.id) {
      return;
    }
    const { job, timer } = this.running;
    clearTimeout(timer);
    this.running = undefined;
    if (msg.error) {
      job.reject(new Error(msg.error));
    } else {
      job.resolve({ result: msg.result, seconds: msg.seconds, reloaded: msg.reloaded ?? 0, cached: msg.cached ?? 0, fresh: false });
    }
    this.pump();
  }

  /** The request in a process of its own: `python -m expex shapes FILE --json` or `diagram TARGET --json`. */
  private once(job: Job): Promise<Answer<any>> {
    const b = job.body;
    const args =
      b.command === "shapes"
        ? ["-m", "expex", "shapes", b.file, "--json"]
        : ["-m", "expex", "diagram", b.target, "--json", "--depth", String(b.depth ?? 1)];
    this.log.appendLine(`${this.python} ${args.join(" ")}`);
    const started = Date.now();
    return new Promise((resolve, reject) => {
      execFile(
        this.python,
        args,
        { cwd: this.cwd, maxBuffer: 256 * 1024 * 1024, timeout: job.timeout },
        (err, stdout, stderr) => {
          try {
            // exit code 1 with JSON on stdout just means "there are errors"
            resolve({ result: JSON.parse(stdout), seconds: (Date.now() - started) / 1000, reloaded: 0, cached: 0, fresh: true });
          } catch {
            this.log.appendLine(`expex failed${err ? ` (${err.message.split("\n")[0]})` : ""}:\n${stderr}`);
            if (/No module named expex/.test(stderr)) {
              vscode.window.showWarningMessage(
                `expex is not installed for ${this.python}. Select another interpreter, or set expex.python.`
              );
            }
            reject(new Error(stderr.trim().split("\n").pop() || "expex failed"));
          }
        }
      );
    });
  }
}

/** The servers, one per interpreter and folder. */
export class Servers {
  private all = new Map<string, Server>();

  constructor(private log: vscode.OutputChannel) {}

  get(python: string, cwd: string): Server {
    const useServer = vscode.workspace.getConfiguration("expex").get<boolean>("server", true);
    const key = `${python}\0${cwd}\0${useServer}`;
    let s = this.all.get(key);
    if (!s) {
      s = new Server(python, cwd, this.log, useServer);
      this.all.set(key, s);
    }
    return s;
  }

  restart(): void {
    this.dispose();
  }

  dispose(): void {
    for (const s of this.all.values()) {
      s.dispose();
    }
    this.all.clear();
  }
}
