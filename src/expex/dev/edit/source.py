"""The editor's refusal, and the helpers that read names and edit text."""

import ast
import builtins
import difflib
import hashlib
import itertools
import re
from pathlib import Path
from typing import Any

from ...porting.source import Rewrite, apply_edits


class Refused(Exception):
    """An edit that cannot be made, with the reason (shown to the user as it is)."""


def _rewrite(path: Path, old: str, new: str) -> Any:
    """``old`` -> ``new`` of ``path`` as annotate's ``Rewrite``: its ``diff()``, and ``apply()``, which refuses
    to write a file that changed since it was read."""
    r = Rewrite()
    r.path, r.text, r.new, r.tool = path, old, new, "the editor"
    return r


def _apply(text: str, edits: list[tuple[int, int, str]]) -> str:
    for (_, b, _), (c, _, _) in itertools.pairwise(sorted(edits)):
        if c < b:
            raise Refused("internal: overlapping edits")  # never write a mangled file
    return apply_edits(text, edits)


def _wrap(text: str, wraps: list[tuple[int, int, str, str]]) -> str:
    """``text`` with each ``(start, end, before, after)`` wrapped around its span; spans nest (they are ast nodes)."""
    order = sorted(range(len(wraps)), key=lambda i: (wraps[i][0], -wraps[i][1], i))
    out: list[str] = []
    pos, stack = 0, list[int]()
    for i in order:
        s, e, pre, _ = wraps[i]
        while stack and wraps[stack[-1]][1] <= s:
            j = stack.pop()
            out.append(text[pos : wraps[j][1]] + wraps[j][3])
            pos = wraps[j][1]
        out.append(text[pos:s] + pre)
        pos = s
        stack.append(i)
    while stack:
        j = stack.pop()
        out.append(text[pos : wraps[j][1]] + wraps[j][3])
        pos = wraps[j][1]
    out.append(text[pos:])
    return "".join(out)


def _dotted(e: ast.expr) -> str | None:
    if isinstance(e, ast.Name):
        return e.id
    if isinstance(e, ast.Attribute) and (head := _dotted(e.value)):
        return f"{head}.{e.attr}"
    return None


def _resolve(ns: dict[str, Any] | None, dotted: str | None) -> Any:
    if ns is None or not dotted:
        return None
    head, *rest = dotted.split(".")
    obj = ns.get(head, getattr(builtins, head, None))
    for part in rest:
        obj = getattr(obj, part, None)
    return obj


def _is_struct(obj: Any) -> bool:
    return isinstance(obj, type) and bool(getattr(obj, "__expex_struct__", False))


def _fn_of(obj: Any) -> Any:
    """The ``Fn`` behind an object (an ``@fn``, a bound or static one), or None."""
    from ...core.function import BoundFn, Fn

    if isinstance(obj, staticmethod):
        obj = obj.__func__
    if isinstance(obj, BoundFn):
        return obj.fn
    return obj if isinstance(obj, Fn) else None


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _hunks(old: str, new: str) -> list[tuple[int, int, str]]:
    """``old`` -> ``new`` as replacements of whole lines at ``old``'s offsets (a source diff)."""
    a, b = old.splitlines(keepends=True), new.splitlines(keepends=True)
    at = [0, *itertools.accumulate(map(len, a))]
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            out.append((at[i1], at[i2], "".join(b[j1:j2])))
    return out


def _docstring(st: ast.stmt) -> bool:
    return isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str)
