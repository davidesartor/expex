// What the extension reads of a Python file's structure, from its `def` and `class` lines and their indentation.

import * as vscode from "vscode";

const HEADER = /^(\s*)(?:async\s+)?(def|class)\s+([A-Za-z_]\w*)/;

interface Block {
  kind: string;
  name: string;
  line: number;
  indent: number;
}

/** The `def` and `class` blocks around a line, outermost first; on a decorator, those of what it decorates. */
function enclosing(doc: vscode.TextDocument, line: number): Block[] {
  let at = line;
  while (at < doc.lineCount && /^\s*@/.test(doc.lineAt(at).text)) {
    at++;
  }
  const chain: Block[] = [];
  let limit = Infinity;
  for (let i = Math.min(at, doc.lineCount - 1); i >= 0 && limit > 0; i--) {
    const text = doc.lineAt(i).text;
    if (!text.trim() || /^\s*#/.test(text)) {
      continue;
    }
    const indent = text.length - text.trimStart().length;
    if (indent >= limit) {
      continue;
    }
    const m = HEADER.exec(text);
    if (m) {
      chain.unshift({ kind: m[2], name: m[3], line: i, indent });
    } else if (i !== at && /^\s*[)\]}]/.test(text)) {
      continue; // the closing bracket of a multi-line expression: not a block
    }
    limit = indent;
  }
  return chain;
}

/** The function or class a line is in: the classes around it, then its outermost `def` (`Block.__call__`), or a class (`Block`). */
export function qualnameAt(doc: vscode.TextDocument, line: number): string | undefined {
  const parts: string[] = [];
  for (const b of enclosing(doc, line)) {
    parts.push(b.name);
    if (b.kind === "def") {
      break; // a function nested in a function is drawn as its outermost one
    }
  }
  return parts.length ? parts.join(".") : undefined;
}

/** The lines of the outermost `def` a line is in. */
export function defRange(doc: vscode.TextDocument, line: number): vscode.Range | undefined {
  const d = enclosing(doc, line).find((b) => b.kind === "def");
  if (!d) {
    return undefined;
  }
  let end = d.line;
  for (let i = d.line + 1; i < doc.lineCount; i++) {
    const text = doc.lineAt(i).text;
    if (!text.trim() || /^\s*#/.test(text)) {
      continue;
    }
    if (text.length - text.trimStart().length <= d.indent && !/^\s*[)\]}]/.test(text)) {
      break;
    }
    end = i;
  }
  return new vscode.Range(d.line, 0, end, doc.lineAt(end).text.length);
}

/** Every function and struct method of a file; a class only when none of its methods is listed. */
export function functionsIn(doc: vscode.TextDocument): string[] {
  const seen = new Set<string>();
  for (let i = 0; i < doc.lineCount; i++) {
    if (HEADER.test(doc.lineAt(i).text)) {
      const q = qualnameAt(doc, i);
      if (q) {
        seen.add(q);
      }
    }
  }
  const all = [...seen];
  return all.filter((q) => q.includes(".") || !all.some((o) => o.startsWith(q + ".")));
}

/** Whether a file imports expex. */
export function usesExpex(doc: vscode.TextDocument): boolean {
  return /^\s*(?:from|import)\s+expex\b/m.test(doc.getText());
}

/** The top-level structs (a class with `__call__`) and decorated functions: what a diagram or the graph editor takes. */
export function entryPoints(doc: vscode.TextDocument): { line: number; name: string }[] {
  const out: { line: number; name: string }[] = [];
  let decorator = -1;
  for (let i = 0; i < doc.lineCount; i++) {
    const text = doc.lineAt(i).text;
    if (/^@/.test(text)) {
      decorator = decorator < 0 ? i : decorator;
      continue;
    }
    if (!text.trim() || /^\s/.test(text) || /^[#)\]}]/.test(text)) {
      continue;
    }
    const m = /^(?:async\s+)?(def|class)\s+([A-Za-z_]\w*)/.exec(text);
    if (m) {
      const start = decorator >= 0 ? decorator : i;
      if (m[1] === "def" ? decorator >= 0 : hasCall(doc, i)) {
        out.push({ line: start, name: m[2] });
      }
    }
    decorator = -1;
  }
  return out;
}

function hasCall(doc: vscode.TextDocument, classLine: number): boolean {
  for (let i = classLine + 1; i < doc.lineCount; i++) {
    const text = doc.lineAt(i).text;
    if (/^\s+(?:async\s+)?def\s+__call__\b/.test(text)) {
      return true;
    }
    if (text.trim() && !/^[\s#)\]}]/.test(text)) {
      return false;
    }
  }
  return false;
}
