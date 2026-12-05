"""``python -m expex migrate jaxtyping FILE``: jaxtyping annotations rewritten in expex's style.

``Float[Array, "b t d"]`` becomes ``Float[B, T, D]``, with the sizes as type parameters and
``@expex.fn`` on the function. The file is read, not imported. What has no expex spelling
stays jaxtyping's (expex reads it as is), and so does the rest of its function or class.
"""

import argparse
import ast
import builtins
import keyword
import pathlib
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Iterator, NamedTuple, Sequence

from ..annotations import jaxtyping as jt
from ..annotations.dims import DBroad, DBroadConst, DConst, DEllipsis, DExpr, DName, DVar, DVarBroad
from .annotate import EXPEX_NAMES, TYPES_NAMES, Rewrite, apply_edits, camel, defined, import_edits, find_name, offset, own_nodes, span

__all__ = ["migrate", "Migration", "main"]

#: jaxtyping dtype -> expex's name. Those not here (BFloat16, Real, Float8..., Int4, ...) have none.
DTYPES = {k: "Key" if v == "key" else v.name for k, v in jt.DTYPES.items() if v == "key" or v.name in EXPEX_NAMES}
#: jaxtyping names that are whole annotations.
WHOLE = {"PRNGKeyArray": "Key", "Scalar": "Arr", "ScalarLike": "Arr"}
#: Methods whose annotations are rewritten but that do not get ``@expex.fn``: they build ``self``.
CONSTRUCTORS = {"__init__", "__post_init__", "__check_init__", "__new__"}
Edit = tuple[int, int, str]


class _Keep(Exception):
    """An annotation that stays jaxtyping's: why, and whether expex reads it (so ``@expex.fn`` may go on)."""

    def __init__(self, why: str, readable: bool = True):
        super().__init__(why)
        self.readable = readable


@dataclass
class Migration(Rewrite):
    """The rewrite of one file: ``str(m)`` / :meth:`diff` show it, :meth:`apply` writes it."""

    path: pathlib.Path
    text: str
    new: str
    #: One line per function or class rewritten.
    changes: list[str] = field(default_factory=list)
    #: What was left as jaxtyping (expex still reads it), and why.
    kept: list[str] = field(default_factory=list)
    tool = "migrate"

    @property
    def changed(self) -> bool:
        return self.new != self.text

    def __str__(self) -> str:
        notes = [f"# kept as jaxtyping (expex reads it as is): {k}" for k in self.kept]
        return "\n".join([self.diff().rstrip("\n"), *notes]).strip("\n")


def migrate(path: str | pathlib.Path, *, float_as: str | None = None) -> Migration:
    """The rewrite of the jaxtyping annotations in the file ``path``; nothing is written. ``float_as="f32"`` writes
    ``Float`` as ``f32`` and ``Int`` as ``i32``: stricter than jaxtyping's, which accept any float (integer) dtype."""
    return _Rewriter(pathlib.Path(path), float_as).run()


# ------------------------------------------------------------------ the rewrite


class _Ann(NamedTuple):
    node: ast.expr  # a jaxtyping subscript, a name such as PRNGKeyArray, or a class of this file
    text: str  # expex's dtype (``Float``), the whole replacement (``Key``, ``float``), or a class of this file
    dims: tuple[Any, ...] = ()
    kind: str = "array"  # "array", "whole" or "class"


def _args(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    a = node.args
    return [*a.posonlyargs, *a.args, *a.kwonlyargs, *[x for x in (a.vararg, a.kwarg) if x]]


def _names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | {n.arg for n in ast.walk(node) if isinstance(n, ast.arg)}


class _Rewriter:
    def __init__(self, path: pathlib.Path, float_as: str | None):
        self.path, self.text, self.float_as = path, path.read_text(), float_as
        self.lines = self.text.splitlines(keepends=True)
        self.tree = ast.parse(self.text)
        self.edits: list[Edit] = []
        self.generic: dict[str, list[tuple[str, bool]]] = {}  # classes of this file made generic: their sizes
        self.changes: list[str] = []
        self.kept: list[str] = []
        self.taken = defined(self.tree) | set(dir(builtins)) | set(EXPEX_NAMES) | {"Any", "expex"}
        self.names: dict[str, str] = {}  # what the file calls jaxtyping's names: `from jaxtyping import Float as F`
        self.modules: set[str] = set()  # and jaxtyping itself: `import jaxtyping as jt`
        self.imports: list[ast.ImportFrom | ast.Import] = []
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom) and node.module == "jaxtyping":
                self.imports.append(node)
                self.names.update({a.asname or a.name: a.name for a in node.names})
            elif isinstance(node, ast.Import) and any(a.name == "jaxtyping" for a in node.names):
                self.imports.append(node)
                self.modules |= {a.asname or a.name for a in node.names if a.name == "jaxtyping"}

    def ref(self, node: ast.AST) -> str | None:
        """The jaxtyping name ``node`` refers to (``Float`` for ``F`` or ``jt.Float``), or None."""
        if isinstance(node, ast.Name):
            return self.names.get(node.id)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in self.modules:
            return node.attr
        return None

    def anns(self, ann: ast.expr | None) -> Iterator[_Ann]:
        """The jaxtyping annotations inside the annotation ``ann``. Raises :class:`_Keep`."""
        if ann is None:
            return
        if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
            raise _Keep(f"a quoted annotation, {ann.value!r}")
        many: set[int] = set()  # in list[X], tuple[X, ...]: each element may have its own sizes, so X stays as it is
        for s in ast.walk(ann):
            if isinstance(s, ast.Subscript):
                head, sl = ast.unparse(s.value).split(".")[-1], s.slice
                ell = isinstance(sl, ast.Tuple) and len(sl.elts) == 2 and getattr(sl.elts[1], "value", None) is Ellipsis
                if head in ("list", "List", "Sequence") or head in ("tuple", "Tuple") and ell:
                    many |= {id(n) for n in ast.walk(sl)}
        for node in ast.walk(ann):
            if isinstance(node, ast.Name) and node.id in self.generic and id(node) not in many:
                yield _Ann(node, node.id, tuple(DVar(n) if v else DName(n) for n, v in self.generic[node.id]), "class")
                continue
            name = self.ref(node.value if isinstance(node, ast.Subscript) else node)
            written = f"`{ast.unparse(node)}`"
            if name == "PyTree":
                raise _Keep(f"{written}: expex has no PyTree{'[...]' * isinstance(node, ast.Subscript)} annotation")
            if not isinstance(node, ast.Subscript):
                if name in WHOLE and isinstance(node, (ast.Name, ast.Attribute)):
                    yield _Ann(node, WHOLE[name], (), "whole")
                continue
            if name not in jt.DTYPES:
                continue
            if name not in DTYPES:
                raise _Keep(f"{written}: {name} has no expex name")
            sl = node.slice
            if not (isinstance(sl, ast.Tuple) and len(sl.elts) == 2 and isinstance(sl.elts[1], ast.Constant) and isinstance(sl.elts[1].value, str)):
                raise _Keep(f"{written}: not an array type and a shape string", readable=False)
            array_type = sl.elts[0]
            if isinstance(array_type, ast.Subscript) and self.ref(array_type.value) in jt.DTYPES:
                raise _Keep(f"{written}: a jaxtyping type extended with more axes")
            try:
                dims, _ = jt.parse_shape(sl.elts[1].value, ast.unparse(node))
            except Exception as e:
                raise _Keep(f"{written}: {str(e).splitlines()[0]}", readable=False) from None
            for d in dims:
                if isinstance(d, (DBroad, DBroadConst, DVarBroad)):
                    raise _Keep(f"{written}: `{d}` broadcasts, which expex's own annotations do not say")
            if isinstance(array_type, ast.Name) and array_type.id in ("float", "int", "bool", "complex"):
                yield _Ann(node, array_type.id, (), "whole")  # Float[float, ""] is `float`
            else:
                yield _Ann(node, DTYPES[name], dims)

    def fn_anns(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[_Ann]:
        """The jaxtyping annotations of a function: its arguments, result and locals. Raises :class:`_Keep`."""
        anns = [x.annotation for x in _args(node)] + [node.returns] + [s.annotation for s in own_nodes(node) if isinstance(s, ast.AnnAssign)]
        return [f for a in anns for f in self.anns(a)]

    def class_anns(self, node: ast.ClassDef) -> list[_Ann]:
        """Those of a class's fields; raises :class:`_Keep` if a field, or a method of a class with such fields, has
        one that cannot be rewritten (the class is then kept whole)."""
        found = [f for s in node.body if isinstance(s, ast.AnnAssign) for f in self.anns(s.annotation)]
        for m in node.body if found else ():
            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                try:
                    self.fn_anns(m)
                except _Keep as e:
                    raise _Keep(f"its method {m.name} has {e}") from None
        return found

    def sizes(self, found: Sequence[_Ann], params: set[str] = set()) -> list[tuple[str, bool]]:
        """The sizes the annotations name, in order: ``(name, variadic)``; int parameters (``{n}``) excluded."""
        out: dict[str, bool] = {}
        for d in (d for a in found for d in a.dims):
            if isinstance(d, (DVar, DName)):
                out.setdefault(d.name, isinstance(d, DVar))
            elif isinstance(d, DExpr):
                for n in sorted(d.expr.names - params, key=d.expr.src.find):
                    out.setdefault(n, False)
        return list(out.items())

    def rename(self, sizes: Sequence[tuple[str, bool]], avoid: set[str], given: dict[str, str]) -> dict[str, str]:
        """New names: ``b`` -> ``B``, ``seq_len`` -> ``SeqLen``; as written, or with a ``_``, if taken."""
        out = dict(given)
        for name, _ in sizes:
            if name not in out:
                used = avoid | set(out.values())
                out[name] = next(c for c in (camel(name), name, camel(name) + "_", name + "_")
                                 if c.isidentifier() and not keyword.iskeyword(c) and c not in used)  # fmt: skip
        return out

    def replace(self, found: Sequence[_Ann], names: dict[str, str]) -> list[Edit]:
        """Edits writing the annotations in expex's style. An expex name is put between NULs, settled by :meth:`finish`."""
        out = []
        for a in found:
            items = []
            for d in a.dims:
                if isinstance(d, (DVar, DName)):
                    items.append("*" * isinstance(d, DVar) + names[d.name])
                elif isinstance(d, DExpr):
                    tree = ast.parse(d.expr.src, mode="eval")
                    for n in ast.walk(tree):
                        if isinstance(n, ast.Name) and n.id in names:
                            n.id = names[n.id]
                    items.append(ast.unparse(tree))
                else:
                    items.append(str(d.value) if isinstance(d, DConst) else "..." if isinstance(d, DEllipsis) else "Any")
            text = a.text
            if a.kind == "array" and self.float_as == "f32":
                text = {"Float": "f32", "Int": "i32"}.get(text, text)
            if a.kind != "class" and not (a.kind == "whole" and isinstance(a.node, ast.Subscript)):
                text = f"\x00{text}\x00"
            out.append((*span(self.lines, a.node), f"{text}[{', '.join(items)}]" if items or a.kind == "class" else text))
        return out

    def type_params(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, params: list[str]) -> list[Edit]:
        """Insert ``[B, T]`` after the name of a ``def`` / ``class`` (or extend its type parameters)."""
        if not params:
            return []
        if node.type_params:
            at = span(self.lines, node.type_params[-1])[1]
            return [(at, at, ", " + ", ".join(params))]
        m = re.compile(rf"\b(def|class)\s+{re.escape(node.name)}\b").search(self.text, offset(self.lines, node.lineno, node.col_offset))
        assert m is not None
        return [(m.end(), m.end(), f"[{', '.join(params)}]")]

    def decorate(self, node: ast.FunctionDef | ast.AsyncFunctionDef, drop: bool = True) -> list[Edit]:
        """``@expex.fn`` directly above the ``def`` (unless it has one, or builds ``self``); ``@jaxtyped`` removed if ``drop``."""
        out: list[Edit] = []
        has = node.name in CONSTRUCTORS
        for d in node.decorator_list:
            target = d.func if isinstance(d, ast.Call) else d
            has |= ast.unparse(target) in ("expex.fn", "fn", "expex.jit")
            if drop and "jaxtyped" in (self.ref(target), ast.unparse(target)):
                out.append((offset(self.lines, d.lineno, 0), offset(self.lines, d.end_lineno + 1, 0), ""))  # type: ignore[operator]
        at = offset(self.lines, node.lineno, 0)
        return out + [(at, at, " " * node.col_offset + "@expex.fn\n")] * (not has)

    def function(self, node: ast.FunctionDef | ast.AsyncFunctionDef, outer: dict[str, str], where: str, keep: bool = False) -> None:
        """Rewrite one function (its sizes beyond those of its class, ``outer``); with ``keep``, only decorate it."""
        try:
            found = self.fn_anns(node)
        except _Keep as e:  # expex reads jaxtyping as it is: still checked, if expex can read it
            decorated = e.readable and node.name not in CONSTRUCTORS
            self.edits += self.decorate(node, drop=False) if decorated else []
            if not keep:
                self.kept.append(f"{where}{node.name}: {e}" + "; decorated with @expex.fn" * decorated)
            return
        if not found or keep:
            self.edits += self.decorate(node, drop=False) if found else []
            return
        own = [(n, v) for n, v in self.sizes(found, {x.arg for x in _args(node)}) if n not in outer]
        names = self.rename(own, self.taken | _names_in(node), outer)
        tps = [("*" if v else "") + names[n] for n, v in own]
        self.edits += self.replace(found, names) + self.type_params(node, tps) + self.decorate(node)
        self.changes.append(f"{where}{node.name}" + f"[{', '.join(tps)}]" * bool(tps) + _renamed(own, names))

    def cls(self, node: ast.ClassDef) -> None:
        methods = [s for s in node.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))]
        try:
            found = self.class_anns(node)
        except _Keep as e:  # the class and its methods stay jaxtyping's, their sizes having one name
            self.kept.append(f"class {node.name}: {e}; its methods too (decorated with @expex.fn where readable)")
            for m in methods:
                self.function(m, {}, f"{node.name}.", keep=True)
            return
        sizes = self.generic.get(node.name) or self.sizes(found)
        names = self.rename(sizes, self.taken | {node.name}.union(*map(_names_in, methods)), {}) if found else {}
        for m in methods:
            self.function(m, names, f"{node.name}.")
        if found:
            tps = [("*" if v else "") + names[n] for n, v in sizes]
            self.edits += self.replace(found, names) + self.type_params(node, tps)
            self.changes.append(f"class {node.name}[{', '.join(tps)}]" + _renamed(sizes, names))

    def visit(self, body: list[ast.stmt], where: str = "") -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                self.cls(node)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.function(node, {}, where)
                self.visit(node.body, f"{where}{node.name}.<locals>.")  # nested functions are their own
            elif isinstance(node, (ast.If, ast.Try, ast.With)):
                self.visit(node.body + getattr(node, "orelse", []), where)
            elif isinstance(node, (ast.AnnAssign, ast.Assign)) and where == "":
                try:
                    if any(True for _ in self.anns(node.value if isinstance(node, ast.Assign) else node.annotation)):
                        target = ast.unparse(node.targets[0] if isinstance(node, ast.Assign) else node.target)
                        self.kept.append(f"{target}: an alias at module level, whose sizes no function declares")
                except _Keep:
                    pass

    def plan(self) -> None:
        """The classes of this file that become generic, with their sizes in order.

        A class whose fields are annotated with jaxtyping gets the sizes they name as
        type parameters; a class with a field of such a class (``initial: Initial``)
        gets that class's sizes too, and the field says them (``Initial[State]``), as
        do the functions that take it: jaxtyping's names mean one size throughout.
        """
        classes = {n.name: n for n in self.tree.body if isinstance(n, ast.ClassDef) and not n.type_params}
        sizes: dict[str, list[tuple[str, bool]]] = {}
        refs: dict[str, list[str]] = {}
        for name, c in classes.items():
            try:
                sizes[name] = self.sizes(self.class_anns(c))
            except _Keep:
                continue
            fields = [s.annotation for s in c.body if isinstance(s, ast.AnnAssign)]
            refs[name] = [n.id for a in fields for n in ast.walk(a) if isinstance(n, ast.Name) and n.id in classes and n.id != name]
        changed = True
        while changed:
            changed = False
            for n in sizes:
                for item in (item for r in refs[n] for item in sizes.get(r, ())):
                    if item[0] not in {x for x, _ in sizes[n]}:
                        sizes[n].append(item)
                        changed = True
        self.generic = {n: v for n, v in sizes.items() if v and sum(var for _, var in v) <= 1}

    def finish(self) -> None:
        """Settle expex's names and the imports.

        Edits write expex's names between NULs: ``Float`` is expex's unless the file
        still uses jaxtyping's ``Float`` (in what was kept), in which case it is
        ``expex.Float``. jaxtyping's names no longer used are dropped from its
        imports, and its import if none is.
        """
        rest = apply_edits(self.text, [(st, en, "") for st, en, _ in self.edits] + [(*span(self.lines, i), "") for i in self.imports])
        dropped = {n for n in self.names if find_name(rest, n) < 0}
        have = defined(self.tree) - dropped
        from_expex = {a.asname or a.name for n in self.tree.body if isinstance(n, ast.ImportFrom) and n.module in ("expex", "expex.types") for a in n.names}
        settle = lambda m: f"expex.{'types.' * (m[1] in TYPES_NAMES)}{m[1]}" if m[1] in have - from_expex else m[1]  # noqa: E731
        self.edits = [(st, en, re.sub(r"\x00(\w+)\x00", settle, t)) for st, en, t in self.edits]
        self.edits += import_edits(self.tree, self.text, " ".join(t for _, _, t in self.edits), module=True, have=have)
        for imp in self.imports:
            if isinstance(imp, ast.ImportFrom):
                keep = [a for a in imp.names if a.name == "*" or (a.asname or a.name) not in dropped]
                if keep and len(keep) < len(imp.names):
                    names = ", ".join(a.name if a.asname is None else f"{a.name} as {a.asname}" for a in keep)
                    self.edits.append((*span(self.lines, imp), f"from jaxtyping import {names}"))
                elif not keep:
                    self.edits.append(self.drop(imp))
            elif len(imp.names) == 1 and not re.search(rf"(?<![\w.]){re.escape(imp.names[0].asname or 'jaxtyping')}\s*\.", rest):
                self.edits.append(self.drop(imp))

    def drop(self, stmt: ast.stmt) -> Edit:
        """Remove a whole-line statement; ``pass`` if it was the only one in its block."""
        alone = any(getattr(p, f, None) == [stmt] for p in ast.walk(self.tree) if p is not self.tree for f in ("body", "orelse"))
        st, en = offset(self.lines, stmt.lineno, 0), offset(self.lines, stmt.end_lineno + 1, 0)  # type: ignore[operator]
        return (st, en, " " * stmt.col_offset + "pass\n" if alone else "")

    def run(self) -> Migration:
        if self.names or self.modules:
            self.plan()
            self.visit(self.tree.body)
        if self.edits:
            self.finish()
        return Migration(self.path, self.text, apply_edits(self.text, self.edits), self.changes, self.kept)


def _renamed(sizes: Sequence[tuple[str, bool]], names: dict[str, str]) -> str:
    shown = ", ".join(f"{n}->{names[n]}" for n, _ in sizes if names[n] != n)
    return f" (renamed {shown})" if shown else ""


# ------------------------------------------------------------------ the command line


def main(argv: Sequence[str]) -> int:
    """``python -m expex migrate jaxtyping PATH ... [--write] [--float f32]``."""
    cli = argparse.ArgumentParser(
        prog="python -m expex migrate",
        description="Rewrite jaxtyping annotations (Float[Array, \"b t d\"]) in expex's style (Float[B, T, D], with the sizes "
        "as type parameters and @expex.fn on the function). Prints a diff; --write applies it.",
    )  # fmt: skip
    cli.add_argument("what", choices=["jaxtyping"])
    cli.add_argument("paths", nargs="+", help="files, or directories searched for .py files")
    cli.add_argument("--write", action="store_true", help="apply the rewrite")
    cli.add_argument("--float", choices=["f32", "Float"], help="f32 writes Float as f32 and Int as i32 (jaxtyping's accept any)")
    args = cli.parse_args(argv)
    n = 0
    for p in map(pathlib.Path, args.paths):
        files = sorted(x for x in p.rglob("*.py") if not any(part.startswith(".") for part in x.parts)) if p.is_dir() else [p]
        for f in files:
            try:
                m = migrate(f, float_as=args.float)
            except (OSError, SyntaxError, UnicodeDecodeError) as e:
                print(f"{f}: skipped ({type(e).__name__}: {e})", file=sys.stderr)
                continue
            if m.changed:
                n += 1
                if args.write:
                    m.apply()
                    print(f"rewrote {f}: " + "; ".join(m.changes))
                else:
                    print(m.diff(), end="")
            for k in m.kept:
                print(f"{f}: kept as jaxtyping (expex reads it as is): {k}")
    if args.write:
        print(f"{n} file{'s' if n != 1 else ''} rewritten")
    return 0
