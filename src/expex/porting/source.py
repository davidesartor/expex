"""Edits of a source file, shared by ``annotate``, ``migrate`` and the graph editor."""

import ast
import difflib
import pathlib
import re
from typing import Any, Iterator, Sequence

from ..core.annotations.errors import coded


class Rewrite:
    """A rewrite of one source file: :meth:`diff` shows it, :meth:`apply` writes it."""

    path: pathlib.Path
    text: str  # the file as read
    new: str  # the file as rewritten
    tool = ""

    def source(self) -> str:
        """The file as it would be after :meth:`apply`."""
        return self.new

    def diff(self) -> str:
        """The rewrite as a unified diff, the file named relative to the working directory."""
        new, path, cwd = self.source(), self.path.resolve(), pathlib.Path.cwd()
        name = path.relative_to(cwd) if path.is_relative_to(cwd) else path.name
        old_lines, new_lines = self.text.splitlines(keepends=True), new.splitlines(keepends=True)
        return "".join(difflib.unified_diff(old_lines, new_lines, f"a/{name}", f"b/{name}"))

    def apply(self) -> pathlib.Path:
        """Write the rewrite into the file (refused if the file changed since it was read)."""
        new = self.source()
        if self.path.read_text() != self.text:
            raise coded("EX707", RuntimeError(f"{self.path} changed since {self.tool} read it; run {self.tool} again"))
        self.path.write_text(new)
        self.text = new
        return self.path


def offset(lines: Sequence[str], line: int, col: int) -> int:
    """Character offset of an ast (line, byte column) position in the file of ``lines`` (kept ends)."""
    return sum(map(len, lines[: line - 1])) + len(lines[line - 1].encode()[:col].decode(errors="ignore"))


def span(lines: Sequence[str], node: Any) -> tuple[int, int]:
    """Character offsets of an ast node."""
    return offset(lines, node.lineno, node.col_offset), offset(lines, node.end_lineno, node.end_col_offset)


def defined(tree: ast.Module) -> set[str]:
    """Names a module defines or imports at the top level."""
    out: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, ast.Assign):
            out |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return out


#: Names of ``expex`` that edits may use, and import when they do.
EXPEX_NAMES = (
    "f16", "f32", "f64", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "c64", "c128",
    "Int", "UInt", "Float", "Complex", "Inexact", "Num", "Bool", "Key", "Arr",
)  # fmt: skip
#: Those of them that are imported from ``expex.types``.
TYPES_NAMES = frozenset({"UInt", "Complex", "Inexact", "Num", "Arr"})


def find_name(code: str, name: str) -> int:
    """Where ``code`` first uses ``name`` (as a name, not an attribute), or -1."""
    m = re.search(rf"(?<![\w.]){re.escape(name)}(?!\w)", code)
    return m.start() if m else -1


def import_edits(tree: ast.Module, text: str, code: str, module: bool, have: set[str] | None = None) -> list[tuple[int, int, str]]:
    """Edits importing what the new ``code`` uses and the module lacks (``have``, by default what it
    defines): ``import expex`` if ``module``, expex's names (added to a one-line ``from expex import``
    if there is one) and those of ``expex.types``, and ``typing.Any``."""
    lines = text.splitlines(keepends=True)
    have = defined(tree) if have is None else have
    names = [w for w in EXPEX_NAMES if w not in have and find_name(code, w) >= 0]
    typed, names = [n for n in names if n in TYPES_NAMES], [n for n in names if n not in TYPES_NAMES]
    edits: list[tuple[int, int, str]] = []
    for node in tree.body:
        if names and isinstance(node, ast.ImportFrom) and node.module == "expex" and not node.level:
            if node.lineno == node.end_lineno and "(" not in lines[node.lineno - 1]:
                old = [a.name if a.asname is None else f"{a.name} as {a.asname}" for a in node.names]
                edits.append((*span(lines, node), f"from expex import {', '.join(old + names)}"))
                names = []
    new = "from typing import Any\n" if find_name(code, "Any") >= 0 and "Any" not in have else ""
    new += "import expex\n" if module and "expex" not in have else ""
    new += f"from expex import {', '.join(names)}\n" if names else ""
    new += f"from expex.types import {', '.join(typed)}\n" if typed else ""
    if not new:
        return edits
    last = None  # after the imports at the top (and the docstring)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            last = node
        elif last is not None or not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            break
    at = offset(lines, last.end_lineno + 1, 0) if last is not None else 0  # type: ignore[operator]
    return edits + [(at, at, new)]


def apply_edits(text: str, edits: Sequence[tuple[int, int, str]]) -> str:
    """``text`` with each ``(start, end, replacement)`` applied (offsets into the original)."""
    for st, en, new in sorted(edits, key=lambda x: (x[0], x[1]), reverse=True):
        text = text[:st] + new + text[en:]
    return text


def own_nodes(fn: Any) -> Iterator[Any]:
    """The nodes of a function's own body, breadth first (not those of a nested function or class)."""
    queue = list(fn.body)
    for n in queue:
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            queue.extend(ast.iter_child_nodes(n))


def camel(name: str) -> str:
    """``b`` -> ``B``, ``seq_len`` -> ``SeqLen``, ``params`` -> ``Params``."""
    return "".join(p[:1].upper() + p[1:] for p in re.split(r"[_\W]+", name) if p)
