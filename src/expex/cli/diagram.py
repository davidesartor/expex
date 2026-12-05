"""``python -m expex diagram FILE:QUALNAME [--json]``: one function's diagram, for editors.

The target is a typed function or struct method in a file: ``model.py:attend``,
``model.py:Block.__call__``, ``model.py:Block`` (a struct: its ``__call__``), or
``model.py:42``, the function the line is in. A plain function nested in a typed
one is its typed parent.

It draws ``expex.diagram(f)``, with the sizes ``expex.diagram`` picks without
arguments, and proves ``f`` (``expex.prove``). When ``f`` fails on those sizes,
the diagram is the trace up to the call that raised, drawn in red with the path
into it, as ``expex.diagram.explain`` draws it. With ``--json`` the output is
one object::

    {"file": "/abs/model.py", "qualname": "Block.__call__", "name": "Block.__call__",
     "line": 40,                  # the def line (1-based)
     "status": "proved",          # expex.prove's verdict: proved, failed, error, spot-checked, unchecked
     "svg": "<svg ...>",          # the figure at depth 1 (light and dark, by data-theme or the colour scheme)
     "html": "<!doctype html>...",  # the interactive page (expex.diagram(f).html()), self-contained
     "sources": {"b3": {"file": "/abs/model.py", "line": 12}, "n7": {...}},  # node id -> where it is
     "error": null,               # or {"code", "href", "message", "kind", "node", "path"}
     "reason": null}              # why there is no diagram, when "svg" is null

``sources`` covers every node and box of every view of the page: ``b<i>`` (a
call: its ``def``; a loop or branch: the line that makes it), ``n<i>`` and
``e<i>`` (an operation: the line that made it), and the inputs and outputs
(the function's ``def``). In the SVG, nodes are ``<g class="nd" data-id=...>``
and boxes ``<g class="pn" data-box=...>`` (``b`` + ``data-box`` is the key).
``error.node`` is the failing node's id and ``error.path`` the ids of the nodes
on the path into it. Lines are 1-based. Exits with 1 when ``f`` fails to prove
or cannot be drawn, and the file's own output goes to stderr.
"""

import argparse
import ast
import contextlib
import json
import os
import re
import sys
from typing import Any

#: Views of the page (``_diagram._states``' budget): each depth and the clicks from it. Fewer than
#: ``Diagram.html``'s 40, so that the page is smaller and faster to build; a click past them shows
#: the nearest depth.
BUDGET = 12


def _split_target(target: str) -> tuple[str, str]:
    """``model.py:Block.__call__`` -> (``model.py``, ``Block.__call__``); a Windows drive's colon is kept."""
    m = re.match(r"^(.*\.pyw?):([\w.]*)$", target)
    if m:
        return m.group(1), m.group(2)
    return target, ""


def qualname_at(tree: ast.Module, line: int) -> str | None:
    """The qualified name of the function or class ``line`` is in: classes, then the outermost ``def``.

    A decorator line counts as its function's. Nested functions are their outermost function's.
    """
    names: list[str] = []
    body: list[ast.stmt] = tree.body
    while True:
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            start = min([d.lineno for d in node.decorator_list] + [node.lineno])
            if start <= line <= (node.end_lineno or node.lineno):
                names.append(node.name)
                if isinstance(node, ast.ClassDef):
                    body = node.body
                    break
                return ".".join(names)
        else:
            return ".".join(names) or None


def _def_line(tree: ast.Module, qualname: str) -> int | None:
    body: list[ast.stmt] = tree.body
    found = None
    for part in qualname.split("."):
        found = next((n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                      and n.name == part), None)  # fmt: skip
        if found is None:
            return None
        body = found.body if isinstance(found, ast.ClassDef) else []
    return found.lineno if found is not None else None


def _resolve(mod: Any, qualname: str) -> tuple[Any, str]:
    """The object ``qualname`` names in ``mod`` (a struct class: its ``__call__``), and its qualname."""
    obj: Any = mod
    parts = qualname.split(".")
    for i, part in enumerate(parts):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise LookupError(f"`{'.'.join(parts[: i + 1])}` is not defined when the file is imported") from None
    if isinstance(obj, type):
        call = obj.__dict__.get("__call__")
        if call is None:
            raise LookupError(f"class `{qualname}` has no `__call__` to draw: put the cursor in one of its methods")
        obj, qualname = getattr(obj, "__call__"), qualname + ".__call__"
    if not (callable(obj) and hasattr(obj, "raw") and hasattr(obj, "params")):  # an @fn (Fn), unbound
        raise LookupError(f"`{qualname}` is not a typed function (@expex.fn or a method of an @expex.struct): "
                          "there is nothing to draw")  # fmt: skip
    return obj, qualname


def _where(loc: Any) -> dict[str, Any] | None:
    """``"file:line"`` or ``(file, line)`` as ``{"file", "line"}`` (an absolute path)."""
    if isinstance(loc, (tuple, list)) and len(loc) == 2:
        file, line = loc
    elif isinstance(loc, str) and ":" in loc:
        file, _, line = loc.rpartition(":")
    else:
        return None
    try:
        return {"file": os.path.abspath(file), "line": int(line)}
    except (TypeError, ValueError):
        return None


def sources(model: dict[str, Any], root: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Node and box id -> ``{"file", "line"}``, for every view of a diagram's page."""
    out: dict[str, dict[str, Any]] = {}
    for i, b in enumerate(model["boxes"]):
        if (w := _where(b.get("loc") if b["k"] == "call" else b.get("at"))) is not None:
            out[f"b{i}"] = w
    for i, atom in enumerate(model["atoms"]):
        box, label, kind = atom[0], atom[1], atom[2]
        w = _where(atom[4]) if len(atom) > 4 else None
        if kind in ("in", "out") and root is not None:
            w = w or root
        elif w is None and box >= 0:
            w = out.get(f"b{box}")  # no frame of user code: the call it is in
        if w is not None:
            out[f"n{i}" if label else f"e{i}"] = w  # e<i>: an elementwise node whose first atom is i
    return out


def build(target: str, depth: int = 1, budget: int = BUDGET) -> dict[str, Any]:
    """The JSON object described in the module docstring, for ``FILE:QUALNAME`` or ``FILE:LINE``."""
    from ..annotations.errors import DOCS_URL, code_of, strip_see
    from ..tools.prove import ERROR, FAILED, PROVED, _summ, import_target, prove
    from .. import _diagram

    path, name = _split_target(target)
    file = os.path.abspath(path)
    out: dict[str, Any] = dict(file=file, qualname=name or None, name=None, line=None, status=None, svg=None,
                               html=None, sources={}, error=None, reason=None)  # fmt: skip

    def fail(reason: str, e: BaseException | None = None, line: int | None = None) -> dict[str, Any]:
        out["reason"] = reason
        if e is not None:
            code = code_of(e)
            out["error"] = dict(code=code, href=f"{DOCS_URL}#{code.lower()}" if code else None,
                                message=strip_see(_summ(e)), kind=type(e).__name__, node=None, path=[], line=line)  # fmt: skip
        return out

    try:
        with open(file) as fh:
            tree = ast.parse(fh.read(), file)
    except OSError as e:
        return fail(f"cannot read {path}: {e.strerror or e}")
    except SyntaxError as e:
        return fail(f"the file has a syntax error (line {e.lineno})", e, e.lineno)
    if name.isdigit():
        found = qualname_at(tree, int(name))
        if found is None:
            return fail(f"line {name} is not in a function or class")
        name = found
    if not name:
        return fail("no function given: FILE:QUALNAME or FILE:LINE")
    out["qualname"] = name
    out["line"] = _def_line(tree, name)
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    try:
        mod = import_target(file)
    except Exception as e:
        return fail("cannot import the file", e)
    try:
        f, name = _resolve(mod, name)
    except LookupError as e:
        return fail(str(e))
    out["qualname"], out["name"] = name, f.name
    out["line"] = _def_line(tree, name) or out["line"]
    root = {"file": file, "line": out["line"]} if out["line"] else None

    try:
        report = prove(f)
        out["status"] = report.status
    except Exception as e:
        report = None
        out["status"] = ERROR
        out["error"] = dict(code=code_of(e) or "EX704", message=f"the prover raised:\n    {_summ(e)}", kind=type(e).__name__)
    if report is not None and report.status != PROVED:
        message = "\n".join([report.detail, *report.notes]).strip()
        out["error"] = dict(code=report.code, message=strip_see(message), kind=report.status)
    diagram: Any = None
    why: BaseException | None = None
    try:
        diagram = _diagram.diagram(f, depth=depth)
    except Exception as e:
        why = e
        try:
            diagram = _diagram._explain_traced(f, depth)
        except Exception:
            diagram = None
    if why is not None and out["error"] is None:  # proved, but not drawable as is
        code = code_of(why)
        out["error"] = dict(code=code, message=strip_see(_summ(why)), kind=type(why).__name__)
    if out["error"] is not None:
        err = out["error"]
        err.setdefault("kind", None)
        err["href"] = f"{DOCS_URL}#{err['code'].lower()}" if err.get("code") else None
        err["node"], err["path"], err["line"] = None, [], None
        if diagram is not None and diagram.failed is not None:
            err["node"], err["path"] = diagram.failed, sorted(diagram.feeds)
    if diagram is None:
        return fail(f"{f.name} cannot be drawn without arguments: {_summ(why).splitlines()[0]}" if why else
                    f"{f.name} cannot be drawn")  # fmt: skip
    out["svg"] = diagram.svg
    out["html"] = _diagram._page(diagram.model, budget)
    out["sources"] = sources(diagram.model, root)
    if out["error"] is not None:
        err = out["error"]
        # where in this function it failed: the innermost line of it in the traceback (as `shapes` finds it)
        node = next((n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and n.lineno == out["line"]), None)  # fmt: skip
        if why is not None and node is not None:
            from .shapes import _error_line

            err["line"] = _error_line(file, f, node, why, err["message"])
        if err["node"] is not None and err["node"] not in out["sources"] and err["line"]:
            out["sources"][err["node"]] = {"file": file, "line": err["line"]}  # the root itself failed
    if report is not None and report.status in (FAILED, ERROR) and out["error"] is None:
        out["error"] = dict(code=report.code, message="", kind=report.status, node=None, path=[], line=None, href=None)
    return out


def failing(result: dict[str, Any]) -> bool:
    """Whether the result is an error: no diagram, or a function that fails to prove."""
    return result["svg"] is None or result["status"] in ("failed", "error")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="expex diagram",
        description="The diagram of one typed function or struct method of a file (FILE:QUALNAME or FILE:LINE), "
        "with its failure drawn in red, and where each node is in the source.",
    )
    ap.add_argument("target", help="FILE:QUALNAME (model.py:Block.__call__, model.py:Block) or FILE:LINE")
    ap.add_argument("--json", action="store_true", help="the SVG, the page, the source map and the error, as JSON")
    ap.add_argument("--depth", type=int, default=1, help="levels of calls opened (default 1)")
    ap.add_argument("-o", "--output", help="also save the diagram: .svg, .html or .png")
    ap.add_argument("--x64", action="store_true", help="enable 64-bit floats before importing")
    args = ap.parse_args(argv)
    if args.x64:
        import jax

        jax.config.update("jax_enable_x64", True)
    real = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):  # the file's own prints must not end up in the output
        result = build(args.target, args.depth)
        if args.output and result["html"] is not None:
            from pathlib import Path

            out = Path(args.output)
            if out.suffix.lower() == ".svg":
                out.write_text(result["svg"], encoding="utf-8")
            elif out.suffix.lower() in (".html", ".htm"):
                out.write_text(result["html"], encoding="utf-8")
            else:
                print(f"cannot save a diagram as {out.suffix!r} here: use .svg or .html", file=sys.stderr)
    if args.json:
        real.write(json.dumps(result) + "\n")
    else:
        head = result["name"] or result["qualname"] or result["file"]
        if result["reason"]:
            real.write(f"{head}: {result['reason']}\n")
        if result["error"]:
            e = result["error"]
            real.write(f"{head}: {result['status'] or 'error'}" + (f" [{e['code']}]" if e.get("code") else "") + "\n")
            real.write(e["message"] + "\n" + (f"see {e['href']}\n" if e.get("href") else ""))
        if result["svg"] is not None:
            real.write(f"{head}: {len(result['sources'])} nodes with a source; "
                       + (f"saved {args.output}" if args.output else "--json for the SVG and the page, -o to save") + "\n")  # fmt: skip
    return 1 if failing(result) else 0
