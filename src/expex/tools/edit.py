"""``python -m expex edit file.py:Block``: a graph editor whose every edit is an edit of the source (experimental).

The graph is derived from the code each time it is shown: the target's body (a
struct's ``__call__``, or an ``@fn`` function) is read with ``ast`` into nodes and
the values flowing between them, and drawn by ``_diagram.py``'s layout and SVG
painter. An edit (insert, delete, swap, rewire, residual, rename) is a list of
text replacements at ``ast`` positions, so everything else in the file keeps
its formatting. Before an edit is offered, the edited file is imported as a
temporary module and checked with expex itself: the prover on every function in
it, the target's constructor, and the cost and parameters before and after.
Nothing is written until the edit is applied, and not then if the file changed
on disk since it was read.

The pieces, in order:

- :class:`Graph` reads the target's body. A call of a module field
  (``self.norm1(x)``), of an ``@fn`` function or method (``attend(q, k)``,
  ``self.split(x)``), a ``+`` of two different values (a residual), a ``@`` with
  a weight (``matmul``) and an index into a weight (``index``) are nodes; other
  expressions pass their values through, as in ``expex.diagram``. Each argument
  of a node is a *slot*; an edge goes from the nodes a slot's value comes from
  to the node that takes it. Statements other than assignments, ``return`` and
  expressions (``for``, ``if``, ``while``, ...) are regions: drawn as panels, read
  but not edited.
- Types: the target is traced on symbolic sizes (``tools/trace.py``) from a
  copy of the file in which every node and slot is wrapped in a probe that
  records its type (``f32[T, D]``).
- Checks while dragging use expex's spec matching (``ArraySpec.match``) on
  concrete sizes: the sizes the file builds its models with
  (``Transformer(key, D=32, F=64)``), the command line's, or distinct
  defaults, so that a number names its size back (``D is 32, but this is F = 64``).
- :class:`Session` holds the file, proposes edits (``propose``) with their
  diff and checks, and writes them (``apply``); :func:`serve` puts it behind a
  small HTTP server for the page, which is ``_diagram.html`` with
  ``_edit.html`` added.
"""

import ast
import builtins
import dataclasses
import hashlib
import importlib.util
import inspect
import itertools
import json
import keyword
import re
import sys
import tempfile
import threading
import time
import traceback
import types
from pathlib import Path
from typing import Any

from ..annotations.errors import Mismatch
from . import annotate as _annotate

_PROBE = "_expex_probe"
_HERE = Path(__file__).with_name("_edit.html")
#: Sizes given to names nothing else sets, distinct so that a size names itself back.
_DEFAULTS = [16, 24, 40, 56, 72, 88, 104, 120, 136, 152, 168, 184]
_OPS = {ast.Add: "+", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.MatMult: "matmul", ast.Pow: "pow",
        ast.FloorDiv: "floordiv", ast.Mod: "mod"}  # fmt: skip


class Refused(Exception):
    """An edit that cannot be made, with the reason (shown to the user as it is)."""


class _Unknown(Exception):
    """Internal: a size expression with a name no size is given for (caught where it is raised)."""


# ------------------------------------------------------------------ the file and its text


def _offset(lines: list[str], line: int, col: int) -> int:
    return _annotate.offset(lines, line, col)


def _span(lines: list[str], node: ast.AST) -> tuple[int, int]:
    return (_offset(lines, node.lineno, node.col_offset),  # type: ignore[attr-defined]
            _offset(lines, node.end_lineno, node.end_col_offset))  # type: ignore[attr-defined]  # fmt: skip


def _rewrite(path: Path, old: str, new: str) -> "_annotate.Rewrite":
    """``old`` -> ``new`` of ``path`` as annotate's ``Rewrite``: its ``diff()``, and ``apply()``, which refuses
    to write a file that changed since it was read."""
    r = _annotate.Rewrite()
    r.path, r.text, r.new, r.tool = path, old, new, "the editor"
    return r


def _apply(text: str, edits: list[tuple[int, int, str]]) -> str:
    for (_, b, _), (c, _, _) in itertools.pairwise(sorted(edits)):
        if c < b:
            raise Refused("internal: overlapping edits")  # never write a mangled file
    return _annotate.apply_edits(text, edits)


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
    from ..function import BoundFn, Fn

    if isinstance(obj, staticmethod):
        obj = obj.__func__
    if isinstance(obj, BoundFn):
        return obj.fn
    return obj if isinstance(obj, Fn) else None


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


# ------------------------------------------------------------------ the graph of a body


@dataclasses.dataclass
class Field:
    name: str
    stmt: ast.AnnAssign
    ann: str
    head: str | None  # `LayerNorm` in `LayerNorm[D]`, `list` in `list[Block[D]]`
    elem: str | None  # `Block` in `list[Block[D]]`
    args: list[str]  # the type arguments' source: ["D"]
    module: bool  # a module (struct) field, called as `self.name(x)`


@dataclasses.dataclass
class Node:
    id: str
    kind: str  # in | call | fn | op | out
    label: str
    expr: ast.AST | None
    stmt: ast.stmt | None  # the top-level statement of the body that holds it
    region: int  # -1 outside any region
    order: int  # evaluation order
    field: str | None = None
    cls: str | None = None  # the module's class (call), the function's reference (fn)
    slots: list[str] = dataclasses.field(default_factory=list)
    type: str | None = None
    editable: bool = True
    why: str = ""  # why not editable


@dataclasses.dataclass
class Slot:
    id: str
    node: str
    expr: ast.expr
    name: str
    producers: frozenset[str]
    type: str | None = None


@dataclasses.dataclass
class Region:
    id: int
    kind: str
    label: str
    parent: int
    stmt: ast.stmt


class Graph:
    """The dataflow of the target's body, read off its syntax tree. See the module docstring."""

    def __init__(self, text: str, target: str, ns: dict[str, Any] | None):
        self.text, self.target, self.ns = text, target, ns
        self.tree = ast.parse(text)
        self.lines = text.splitlines(keepends=True)
        self.cls: ast.ClassDef | None = None
        self.func: ast.FunctionDef
        self._find(target)
        self.fields: dict[str, Field] = {}
        self.methods: set[str] = set()
        if self.cls is not None:
            self._fields()
        self.nodes: dict[str, Node] = {}
        self.slots: dict[str, Slot] = {}
        self.regions: list[Region] = []
        self.loopvars: dict[str, str] = {}  # loop variable -> the list field it runs over
        self.params: list[str] = []
        self.bound: dict[str, list[tuple[int, str]]] = {}  # name -> [(order, node id) of each binding]
        self.notes: list[str] = []
        self._order = itertools.count()
        self._read()

    # -- the target

    def _find(self, target: str) -> None:
        cls_name, _, meth = target.partition(".")
        for node in self.tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                self.cls = node
                want = meth or "__call__"
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == want:
                        self.func = item
                        return
                raise Refused(f"{cls_name} has no method {want}: the editor shows a struct's __call__ or a function")
            if isinstance(node, ast.FunctionDef) and node.name == target:
                self.func = node
                return
        raise Refused(f"no class or function named {target!r} at the top level of the file")

    @property
    def self_name(self) -> str | None:
        if self.cls is None or not self.func.args.args:
            return None
        return self.func.args.args[0].arg

    def _fields(self) -> None:
        assert self.cls is not None
        for item in self.cls.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.methods.add(item.name)
            if not (isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)):
                continue
            ann = item.annotation
            head = elem = None
            args: list[str] = []
            base = ann.value if isinstance(ann, ast.Subscript) else ann
            head = _dotted(base)
            if isinstance(ann, ast.Subscript):
                inner = ann.slice.elts if isinstance(ann.slice, ast.Tuple) else [ann.slice]
                args = [ast.get_source_segment(self.text, a) or "" for a in inner]
                if head in ("list", "tuple", "List", "Tuple") and inner:
                    e = inner[0]
                    elem = _dotted(e.value if isinstance(e, ast.Subscript) else e)
            module = _is_struct(_resolve(self.ns, elem or head)) if self.ns is not None else bool(
                (elem or head or "")[:1].isupper() and not re.fullmatch(r"[fiuc]\d+|bf16|bool", head or ""))
            self.fields[item.target.id] = Field(item.target.id, item, ast.get_source_segment(self.text, ann) or "",
                                                head, elem, args, module)  # fmt: skip

    # -- reading the body

    def _node(self, kind: str, label: str, expr: ast.AST | None, **kw: Any) -> Node:
        n = Node(f"n{len(self.nodes)}", kind, label, expr, self._stmt, self._region, next(self._order), **kw)
        if self._region >= 0 or not self._editable:
            n.editable, n.why = False, self._why
        self.nodes[n.id] = n
        return n

    def _slot(self, n: Node, expr: ast.expr, name: str, producers: frozenset[str]) -> None:
        s = Slot(f"s{len(self.slots)}", n.id, expr, name, producers)
        self.slots[s.id] = s
        n.slots.append(s.id)

    def _read(self) -> None:
        self.env: dict[str, frozenset[str]] = {}
        self._region, self._editable, self._why = -1, True, ""
        self._stmt: ast.stmt | None = None
        a = self.func.args
        params = a.posonlyargs + a.args + a.kwonlyargs
        if self.self_name is not None:
            params = params[1:]
        for p in params:
            n = self._node("in", p.arg, p)
            self.params.append(p.arg)
            self.env[p.arg] = frozenset({n.id})
            self.bound.setdefault(p.arg, []).append((n.order, n.id))
        self._block(self.func.body)

    def _block(self, stmts: list[ast.stmt]) -> None:
        for st in stmts:
            if self._region < 0:
                self._stmt = st
            self._statement(st)

    def _bind(self, target: ast.expr, prods: frozenset[str], value: ast.expr | None) -> None:
        if isinstance(target, ast.Name):
            self.env[target.id] = prods
            self.bound.setdefault(target.id, []).append((next(self._order), ",".join(sorted(prods))))
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts):
                for t, v in zip(target.elts, value.elts):
                    self._bind(t, self._elt.get(id(v), prods), None)
            else:
                for t in target.elts:
                    self._bind(t, prods, None)

    def _statement(self, st: ast.stmt) -> None:
        self._elt: dict[int, frozenset[str]] = {}
        if isinstance(st, ast.Assign):
            prods = self.visit(st.value)
            for t in st.targets:
                self._bind(t, prods, st.value)
        elif isinstance(st, ast.AnnAssign) and st.value is not None:
            self._bind(st.target, self.visit(st.value), st.value)
        elif isinstance(st, ast.Return):
            if st.value is not None:
                prods = self.visit(st.value)
                n = self._node("out", "return", st)
                self._slot(n, st.value, "return", prods)
        elif isinstance(st, (ast.Expr, ast.Assert, ast.Pass, ast.AnnAssign)):
            if isinstance(st, ast.Expr):
                self.visit(st.value)
        elif isinstance(st, (ast.For, ast.While, ast.If, ast.With)):
            self._compound(st)
        else:
            was, self._editable = self._editable, False
            self._why = self._why or f"a `{type(st).__name__.lower()}` statement: edit it in the source"
            for child in ast.iter_child_nodes(st):
                if isinstance(child, ast.expr):
                    prods = self.visit(child)
                    if isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                        self.env[st.target.id] = self.env.get(st.target.id, frozenset()) | prods
            self._editable = was
            if self._region < 0:
                self._why = ""

    def _compound(self, st: ast.stmt) -> None:
        kind = type(st).__name__.lower()
        label = kind
        if isinstance(st, ast.For):
            it = _dotted(st.iter)
            f = it.split(".", 1)[1] if it and self.self_name and it.startswith(self.self_name + ".") else None
            label = "× L" if f in self.fields else "for"
        r = Region(len(self.regions), kind, label, self._region, st)
        self.regions.append(r)
        outer, self._region = self._region, r.id
        why, self._why = self._why, f"inside a `{kind}`: loops and branches are read-only here, edit them in the source"
        if isinstance(st, ast.For):
            prods = self.visit(st.iter)
            it = _dotted(st.iter)
            if isinstance(st.target, ast.Name) and it and self.self_name and it.startswith(self.self_name + "."):
                self.loopvars[st.target.id] = it.split(".", 1)[1]
            self._bind(st.target, prods, None)
            self._block(st.body + st.orelse)
        elif isinstance(st, ast.While):
            self.visit(st.test)
            self._block(st.body + st.orelse)
        elif isinstance(st, ast.If):
            self.visit(st.test)
            before = dict(self.env)
            self._block(st.body)
            then, self.env = self.env, dict(before)
            self._block(st.orelse)
            for k in set(then) | set(self.env):
                self.env[k] = then.get(k, frozenset()) | self.env.get(k, frozenset())
        elif isinstance(st, ast.With):
            for item in st.items:
                self.visit(item.context_expr)
            self._block(st.body)
        self._region, self._why = outer, why

    def _callee(self, func: ast.expr) -> tuple[str, str | None, str | None, str] | None:
        """(kind, field, class or reference, label) for a call that is a node, else None."""
        me = self.self_name
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and me and func.value.id == me:
            f = self.fields.get(func.attr)
            if f is not None and f.module and f.elem is None:
                return "call", f.name, f.head, f"{f.name} · {(f.head or '').rsplit('.', 1)[-1]}"
            if func.attr in self.methods:
                return "fn", None, f"{me}.{func.attr}", func.attr
            return None
        if isinstance(func, ast.Name) and func.id in self.loopvars:
            f = self.fields.get(self.loopvars[func.id])
            cls = f.elem if f else None
            return "call", f.name if f else None, cls, (cls or func.id).rsplit(".", 1)[-1]
        dotted = _dotted(func)
        if dotted and _fn_of(_resolve(self.ns, dotted)) is not None:
            return "fn", None, dotted, dotted.rsplit(".", 1)[-1] if "." not in dotted else dotted
        return None

    def _weight(self, e: ast.expr) -> bool:
        """``self.w``, an array field."""
        me = self.self_name
        return (isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id == me
                and e.attr in self.fields and not self.fields[e.attr].module)  # fmt: skip

    def visit(self, e: ast.expr) -> frozenset[str]:
        """The nodes the value of ``e`` comes from, making nodes for the calls and operations in it."""
        if isinstance(e, ast.Name):
            return self.env.get(e.id, frozenset())
        if isinstance(e, ast.Call):
            callee = self._callee(e.func)
            if callee is not None:
                args: list[tuple[ast.expr, str]] = [(a.value if isinstance(a, ast.Starred) else a, f"arg{k}") for k, a in enumerate(e.args)]
                args += [(k.value, k.arg or "**") for k in e.keywords]
                prods = [(v, name, self.visit(v)) for v, name in args]
                kind, field, cls, label = callee
                n = self._node(kind, label, e, field=field, cls=cls)
                for v, name, p in prods:
                    if p:
                        self._slot(n, v, name, p)
                return frozenset({n.id})
            parts = [self.visit(e.func)] + [self.visit(a.value if isinstance(a, ast.Starred) else a) for a in e.args]
            parts += [self.visit(k.value) for k in e.keywords]
            computed = [p for p in parts[1:] if p]
            if len(set(computed)) >= 2:  # values meet: jnp.concatenate([a, b]), jnp.where(m, a, b)
                n = self._node("op", (_dotted(e.func) or "call").rsplit(".", 1)[-1], e)
                for k, a in enumerate(e.args):
                    if p := self.visit(a):
                        self._slot(n, a, f"arg{k}", p)
                return frozenset({n.id})
            return frozenset().union(*parts)
        if isinstance(e, ast.BinOp):
            left, right = self.visit(e.left), self.visit(e.right)
            label = _OPS.get(type(e.op), "elementwise")
            if left and right and left != right:
                n = self._node("op", label, e)
                self._slot(n, e.left, "left", left)
                self._slot(n, e.right, "right", right)
                return frozenset({n.id})
            if isinstance(e.op, ast.MatMult) and (left or right) and (self._weight(e.left) or self._weight(e.right)):
                n = self._node("op", "matmul", e)
                side = e.left if left else e.right
                self._slot(n, side, "left" if left else "right", left or right)
                return frozenset({n.id})
            return left | right
        if isinstance(e, ast.Subscript):
            value, index = self.visit(e.value), self.visit(e.slice)
            if index and self._weight(e.value):
                n = self._node("op", "index", e)
                self._slot(n, e.slice, "index", index)
                return frozenset({n.id})
            return value | index
        if isinstance(e, (ast.Tuple, ast.List)):
            out: frozenset[str] = frozenset()
            for x in e.elts:
                p = self.visit(x)
                self._elt[id(x)] = p
                out |= p
            return out
        if isinstance(e, (ast.Lambda, ast.ListComp, ast.GeneratorExp, ast.DictComp, ast.SetComp)):
            return frozenset()
        out = frozenset()
        for child in ast.iter_child_nodes(e):
            if isinstance(child, ast.expr):
                out |= self.visit(child)
        return out

    # -- queries

    def edges(self) -> list[tuple[str, str, str]]:
        """(from node, to node, slot), one per value a slot takes."""
        return [(u, s.node, s.id) for s in self.slots.values() for u in sorted(s.producers, key=lambda x: int(x[1:]))]

    def find(self, label: str | None = None, field: str | None = None, kind: str | None = None) -> str:
        """The id of the one node with this field, label or kind (for tests and scripts)."""
        hits = [n.id for n in self.nodes.values() if (field is None or n.field == field)
                and (label is None or n.label == label or n.label.split(" · ")[-1] == label)
                and (kind is None or n.kind == kind)]  # fmt: skip
        if len(hits) != 1:
            raise Refused(f"{len(hits)} nodes match field={field} label={label} kind={kind}")
        return hits[0]

    def edge(self, u: str, v: str) -> str:
        """The slot of ``v`` that takes ``u``'s value."""
        hits = [s for a, b, s in self.edges() if a == u and b == v]
        if len(hits) != 1:
            raise Refused(f"{len(hits)} edges from {u} to {v}")
        return hits[0]

    def span(self, node: ast.AST) -> tuple[int, int]:
        return _span(self.lines, node)

    def src(self, node: ast.AST) -> str:
        a, b = self.span(node)
        return self.text[a:b]

    def uses(self, attr: str) -> list[ast.Attribute]:
        """``self.attr`` in every method of the class."""
        assert self.cls is not None
        out = []
        for item in self.cls.body:
            if isinstance(item, ast.FunctionDef) and item.args.args:
                me = item.args.args[0].arg
                for n in ast.walk(item):
                    if isinstance(n, ast.Attribute) and n.attr == attr and isinstance(n.value, ast.Name) and n.value.id == me:
                        out.append(n)
        return out


# ------------------------------------------------------------------ types and sizes


_TYPE = re.compile(r"^([a-z]+\d*)(?:\[(.*)\])?$")


def _parse_type(t: str | None) -> tuple[str, list[str]] | None:
    if not t:
        return None
    m = _TYPE.match(t.strip())
    if not m:
        return None
    dims = [d.strip() for d in m.group(2).split(",")] if m.group(2) else []
    return m.group(1), dims


def _eval_dim(text: str, sizes: dict[str, int]) -> int | None:
    try:
        tree = ast.parse(text, mode="eval").body
    except SyntaxError:
        return None

    def ev(e: ast.expr) -> int:
        if isinstance(e, ast.Constant) and isinstance(e.value, int):
            return e.value
        if isinstance(e, ast.Name):
            return sizes[e.id]
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub):
            return -ev(e.operand)
        if isinstance(e, ast.BinOp):
            a, b = ev(e.left), ev(e.right)
            ops = {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}
            if type(e.op) in ops:
                return ops[type(e.op)]
            if isinstance(e.op, ast.FloorDiv) and b:
                return a // b
        raise _Unknown(text)

    try:
        return ev(tree)
    except (_Unknown, KeyError, ZeroDivisionError):
        return None


_DTYPES = {"f16": "float16", "bf16": "bfloat16", "f32": "float32", "f64": "float64", "i8": "int8", "i16": "int16",
           "i32": "int32", "i64": "int64", "u8": "uint8", "u32": "uint32", "bool": "bool", "c64": "complex64"}  # fmt: skip


class Sizes:
    """Concrete sizes for the checks: a number for each size name, distinct so that numbers name sizes back."""

    def __init__(self, given: dict[str, int]):
        self.values = dict(given)

    def need(self, names: list[str]) -> None:
        used = set(self.values.values())
        pool = (v for v in _DEFAULTS if v not in used)
        for n in names:
            if n not in self.values:
                self.values[n] = next(pool, 200 + len(self.values))

    def name(self, v: Any) -> str:
        """``D`` for the number D is (several names: the first); the number itself if none."""
        v = int(v)
        hits = [k for k, x in self.values.items() if x == v]
        return hits[0] if hits else str(v)

    def concrete(self, t: str | None) -> Any:
        import jax
        import numpy as np

        p = _parse_type(t)
        if p is None or p[0] not in _DTYPES:
            return None
        dims = [_eval_dim(d, self.values) for d in p[1]]
        if any(d is None for d in dims):
            return None
        return jax.ShapeDtypeStruct(tuple(dims), np.dtype(_DTYPES[p[0]]) if p[0] != "bf16" else jax.numpy.bfloat16)

    def named(self, dtype: str, shape: tuple[int, ...]) -> str:
        return f"{dtype}[{', '.join(self.name(d) for d in shape)}]" if shape else dtype


def _short_dtype(dt: Any) -> str:
    from ..annotations.dims import short_dtype

    return short_dtype(dt)


@dataclasses.dataclass
class Entry:
    """A module or function of the palette."""

    id: str
    ref: str  # how the target's file names it: `LayerNorm`, `layers.RMSNorm`, `Attention.causal`
    kind: str  # struct | fn
    module: str  # the module that defines it
    obj: Any
    fn: Any  # its Fn (a struct's __call__)
    tparams: list[str]
    inputs: list[tuple[str, Any]]  # (name, spec) of the array parameters
    sig: str
    doc: str = ""

    def json(self) -> dict[str, Any]:
        return dict(id=self.id, ref=self.ref, kind=self.kind, module=self.module, sig=self.sig, doc=self.doc)


def _entry(ref: str, obj: Any, module: str) -> Entry | None:
    from ..annotations.spec import ArraySpec

    if _is_struct(obj):
        call = vars(obj).get("__call__")
        fn = _fn_of(call)
        if fn is None:
            return None
        kind, tp = "struct", [t.__name__ for t in getattr(obj, "__type_params__", ())]
    elif (fn := _fn_of(obj)) is not None:
        kind, tp = "fn", [t.__name__ for t in getattr(fn.raw, "__type_params__", ())]
    else:
        return None
    if fn._lazy:
        try:
            fn._resolve_owner()
        except Exception:
            return None
    names = list(fn.params)
    if kind == "struct" and names:
        names = names[1:]
    inputs = [(n, fn.params[n].spec) for n in names if isinstance(fn.params[n].spec, ArraySpec)]
    head = ref.rsplit(".", 1)[-1] + (f"[{', '.join(tp)}]" if tp else "")
    sig = f"{head}: {', '.join(str(s) for _, s in inputs) or '()'} -> {fn.ret}"
    doc = (inspect.getdoc(obj) or "").split("\n")[0]
    return Entry(ref, ref, kind, module, obj, fn, tp, inputs, sig, doc)


def _palette(ns: dict[str, Any], name: str) -> list[Entry]:
    """Every struct with a ``__call__`` and every ``@fn`` in the module's namespace and in the modules it imports from."""
    out: dict[int, Entry] = {}

    def add(ref: str, obj: Any, module: str) -> None:
        if id(obj) in out:
            return
        if (e := _entry(ref, obj, module)) is not None:
            out[id(obj)] = e
        if _is_struct(obj):  # static @fn methods: Attention.causal
            for k, v in vars(obj).items():
                if isinstance(v, staticmethod) and (f := _fn_of(v)) is not None and id(f) not in out:
                    if (e := _entry(f"{ref}.{k}", f, module)) is not None:
                        out[id(f)] = e

    for k, v in list(ns.items()):
        if not k.startswith("_") and getattr(v, "__module__", None) == name:
            add(k, v, name)
    for k, v in list(ns.items()):
        if k.startswith("_"):
            continue
        if isinstance(v, types.ModuleType) and not v.__name__.startswith(("expex", "jax", "numpy")):
            for k2, v2 in list(vars(v).items()):
                if not k2.startswith("_") and getattr(v2, "__module__", None) == v.__name__:
                    add(f"{k}.{k2}", v2, v.__name__)
        elif (mod := getattr(v, "__module__", None)) and mod != name and not mod.startswith(("expex", "jax", "numpy")):
            add(k, v, mod)
            other = sys.modules.get(mod)
            for k2, v2 in list(vars(other).items()) if other else []:
                if not k2.startswith("_") and getattr(v2, "__module__", None) == mod and k2 not in ns:
                    add(k2, v2, mod)  # importable from there: an edit adds the import
    return sorted(out.values(), key=lambda e: (e.module != name, e.kind, e.ref))


# ------------------------------------------------------------------ one version of the file, imported and checked


class Version:
    """One text of the file: imported as a temporary module, traced for types, proved, costed."""

    _counter = itertools.count()

    def __init__(self, path: Path, text: str, target: str, sizes: dict[str, int], full: bool = True):
        self.path, self.text, self.target = path, text, target
        self.hash = hashlib.sha256(text.encode()).hexdigest()[:16]
        self.error: str | None = None
        self.module: types.ModuleType | None = None
        try:
            self.module = _load(path, text, "v")
        except BaseException as e:  # a syntax or import error: still drawn, from the syntax tree
            self.error = f"the file does not import: {type(e).__name__}: {e}"
        ns = vars(self.module) if self.module else None
        self.graph = Graph(text, target, ns)
        self.palette = _palette(ns, self.module.__name__) if ns is not None and self.module else []
        self.sizes = Sizes(sizes)
        self.types_error: str | None = None
        if self.module is not None:
            self._types()
        types_ = [n.type for n in self.graph.nodes.values()] + [s.type for s in self.graph.slots.values()]
        names = [x for t in types_ for d in (_parse_type(t) or ("", []))[1] for x in re.findall(r"[A-Za-z_]\w*", d)]
        names += [t for e in self.palette for t in e.tparams if e.module == getattr(self.module, "__name__", "")]
        self.sizes.need([n for n in dict.fromkeys(names) if not n.startswith("_")])
        self.reports: dict[str, tuple[bool, str]] = {}
        self.metrics: dict[str, Any] = {}
        if full and self.module is not None:
            self._check()

    def obj(self) -> Any:
        assert self.module is not None
        cls, _, meth = self.target.partition(".")
        o = getattr(self.module, cls)
        return getattr(o, meth or "__call__") if _is_struct(o) else o

    def struct(self) -> Any:
        o = getattr(self.module, self.target.split(".")[0], None)
        return o if _is_struct(o) else None

    def _types(self) -> None:
        """Every node's and slot's type, from a trace of a copy with probes on them."""
        from .._diagram import _brief  # symbolic sizes print as their names: f32[T, D]
        from . import trace as _trace

        g = self.graph
        wraps: list[tuple[int, int, str, str]] = []
        for n in g.nodes.values():
            if n.kind in ("call", "fn", "op") and n.expr is not None:
                a, b = g.span(n.expr)
                wraps.append((a, b, f"{_PROBE}({n.id!r}, ", ")"))
        for s in g.slots.values():
            a, b = g.span(s.expr)
            wraps.append((a, b, f"{_PROBE}({s.id!r}, ", ")"))
        text = _wrap(self.text, wraps)
        first = g.func.body[0]
        if first.lineno > g.func.lineno and g.params:  # the parameters' types, as the body starts
            lines = text.splitlines(keepends=True)
            at = _offset(lines, first.lineno, 0)
            indent = " " * first.col_offset
            probes = "".join(f"{indent}{_PROBE}('p:{p}', {p})\n" for p in g.params)
            text = text[:at] + probes + text[at:]
        seen: dict[str, str | None] = {}

        def probe(key: str, v: Any) -> Any:
            if key not in seen:
                seen[key] = _brief(v)
            return v

        mod = None
        try:
            mod = _load(self.path, text, "t", {_PROBE: probe})
            cls, _, meth = self.target.partition(".")
            o = getattr(mod, cls)
            f = getattr(o, meth or "__call__") if _is_struct(o) else o
            _trace.resolve(f, {}, "edit").trace(3)
        except BaseException as e:
            self.types_error = f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
        finally:
            if mod is not None:
                _unload(mod)
        for n in g.nodes.values():
            n.type = seen.get(f"p:{n.label}") if n.kind == "in" else seen.get(n.id)
        for s in g.slots.values():
            s.type = seen.get(s.id)
        for n in g.nodes.values():
            if n.kind == "out" and n.slots:
                n.type = g.slots[n.slots[0]].type

    def _check(self) -> None:
        """Prove every function of the module; the target's cost; its parameters; whether it builds."""
        from .cost import cost
        from .prove import prove

        assert self.module is not None
        t0 = time.time()
        try:
            for r in prove(self.module):  # named as in the file, not as the temporary module
                self.reports[r.fn.name] = (r.ok, str(r).replace(self.module.__name__, self.path.stem))
        except BaseException as e:
            self.reports["(module)"] = (False, f"{type(e).__name__}: {e}")
        m: dict[str, Any] = {}
        try:
            c = cost(self.obj())
            m["flops"] = c.flops.format(c.sizes)
            if c.parameters is not None:
                m["params"] = c.parameters.format(c.sizes)
        except BaseException as e:
            m["cost_error"] = f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
        cls = self.struct()
        if cls is not None:
            m["count"], m["count_error"] = self._count(cls)
            m["builds"], m["build_error"] = self._builds(cls)
        m["seconds"] = round(time.time() - t0, 2)
        self.metrics = m

    def _tries(self, run: Any) -> tuple[Any, str | None]:
        """``run(**sizes)``, dropping the sizes it says it does not know (a tool takes only its target's)."""
        given = dict(self.sizes.values)
        err = None
        for _ in range(4):
            try:
                return run(**given), None
            except BaseException as e:
                msg = str(e)
                err = f"{type(e).__name__}: {msg.splitlines()[0] if msg else ''}"
                bad = set()
                if m := re.search(r"unknown size ([\w, ]+?) \(", msg):
                    bad |= {x.strip() for x in m.group(1).split(",")}
                bad |= set(re.findall(r"(\w+)=\.\.\.", msg.split(": not a size")[0])) if ": not a size" in msg else set()
                if not bad & set(given):
                    break
                given = {k: v for k, v in given.items() if k not in bad}
        return None, err

    def _count(self, cls: Any) -> tuple[int | None, str | None]:
        from .summary import summary

        out, err = self._tries(lambda **kw: summary(cls, **kw).total.params)
        return out, err

    def _builds(self, cls: Any) -> tuple[bool, str | None]:
        import jax
        import jax.random as jr

        from ..modules import build

        out, err = self._tries(lambda **kw: jax.eval_shape(lambda k: build(cls, k, **kw), jr.key(0)))
        return out is not None, err

    def proved(self) -> tuple[bool | None, str]:
        """Whether the target proved, and the report."""
        name = self.target if "." in self.target else (
            f"{self.target}.__call__" if self.struct() is not None else self.target)  # fmt: skip
        hit = self.reports.get(name)
        if hit is None:
            return None, self.error or "not proved"
        return hit


_LOCK = threading.RLock()


def _unload(mod: types.ModuleType) -> None:
    """Forget a temporary module: its entry in ``sys.modules`` and its file."""
    sys.modules.pop(mod.__name__, None)
    try:
        Path(mod.__file__ or "").unlink(missing_ok=True)
    except OSError:
        pass


def _load(path: Path, text: str, tag: str, extra: dict[str, Any] | None = None) -> types.ModuleType:
    """``text`` imported as a new module next to nothing (a temporary file), with ``path``'s folder importable."""
    folder = Path(tempfile.gettempdir()) / "expex-edit"
    folder.mkdir(exist_ok=True)
    name = f"_expex_edit_{tag}{next(Version._counter)}_{re.sub(r'\W', '_', path.stem)}"
    file = folder / f"{name}.py"
    file.write_text(text, encoding="utf-8")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    mod.__dict__.update(extra or {})
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


# ------------------------------------------------------------------ live checks: does a value fit a parameter?


@dataclasses.dataclass
class Fit:
    status: str  # ok | maps | bad | unknown
    text: str
    env: dict[str, Any] = dataclasses.field(default_factory=dict)
    lead: tuple[int, ...] = ()

    def json(self) -> dict[str, str]:
        return dict(status=self.status, text=self.text)


def _fit(fn: Any, pname: str, spec: Any, t: str | None, sizes: Sizes, bound: dict[str, int], what: str) -> Fit:
    """Whether a value of type ``t`` fits ``fn``'s parameter ``pname`` with the sizes ``bound`` set, by expex's own matching."""
    from ..annotations.dims import DName, Env
    from ..batching import extra_axes

    value = sizes.concrete(t)
    if value is None:
        return Fit("unknown", f"{t or 'this value'}: its type is not known, so only the prover can check it")

    def env() -> Env:
        e = Env()
        for k, v in bound.items():
            e.dims[k], e.origin[k] = v, "the field's annotation"
        return e

    def explain(m: Mismatch, val: Any, e: Env) -> str:
        head = f"{what} takes {pname}: {spec}"
        if "dtype" in m.reason:
            return f"{head}; this is {sizes.named(_short_dtype(val.dtype), val.shape)}: {m.reason[0].lower() + m.reason[1:]}"
        dims = list(spec.dims)
        if spec.var_index is None and len(dims) == len(val.shape):
            for d, size in zip(dims, val.shape):
                if isinstance(d, DName) and d.name in e.dims and int(e.dims[d.name]) != int(size):
                    return f"{head}: {d.name} is {int(e.dims[d.name])}, but this is {sizes.name(size)} = {int(size)}"
        return f"{head}; this is {sizes.named(_short_dtype(val.dtype), val.shape)}: {m.reason}"

    e = env()
    try:
        spec.match(value, pname, e)
        return Fit("ok", f"fits {pname}: {spec}", dict(e.dims))
    except Mismatch as m:
        rank = getattr(spec, "core_rank", None)
        if extra_axes(fn, m) and rank is not None:
            import jax

            lead = tuple(value.shape[: len(value.shape) - rank])
            core = jax.ShapeDtypeStruct(tuple(value.shape[len(lead) :]), value.dtype)
            e2 = env()
            try:
                spec.match(core, pname, e2)
                over = ", ".join(sizes.name(d) for d in lead)
                return Fit("maps", f"maps over {over}: {pname}: {spec} per element", dict(e2.dims), lead)
            except Mismatch as m2:
                return Fit("bad", explain(m2, core, e2))
        return Fit("bad", explain(m, value, e))


def _out_type(fn: Any, env: dict[str, Any], lead: tuple[int, ...], sizes: Sizes) -> str | None:
    """The type ``fn`` returns with these sizes (and mapped over ``lead``), in size names; None if unknown."""
    from ..annotations.dims import DConst, DExpr, DName
    from ..annotations.spec import ArraySpec

    r = fn.ret
    if not isinstance(r, ArraySpec) or r.var_index is not None:
        return None
    shape: list[int] = list(lead)
    for d in r.dims:
        if isinstance(d, DName) and d.name in env:
            shape.append(int(env[d.name]))
        elif isinstance(d, DConst):
            shape.append(int(d.value))
        elif isinstance(d, DExpr) and all(n in env for n in d.expr.names):
            shape.append(int(d.expr({n: env[n] for n in d.expr.names})))
        else:
            return None
    dt = r.dtype.name
    return sizes.named(dt if dt in _DTYPES else "f32", tuple(shape)) if dt in _DTYPES or dt == "Float" else None


def _same_type(a: str | None, b: str | None, sizes: Sizes) -> bool:
    ca, cb = sizes.concrete(a), sizes.concrete(b)
    if ca is None or cb is None:
        return a == b
    return tuple(ca.shape) == tuple(cb.shape) and ca.dtype == cb.dtype


# ------------------------------------------------------------------ the session: proposals and writes


@dataclasses.dataclass
class Proposal:
    ok: bool
    op: str
    what: str = ""
    reason: str = ""
    diff: str = ""
    old: str = ""
    new: str = ""
    token: str = ""
    checks: list[tuple[str, bool, str]] = dataclasses.field(default_factory=list)  # (name, ok, detail)
    before: dict[str, Any] = dataclasses.field(default_factory=dict)
    after: dict[str, Any] = dataclasses.field(default_factory=dict)
    notes: list[str] = dataclasses.field(default_factory=list)

    def json(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d.pop("old")
        d.pop("new")
        d["checks"] = [dict(name=n, ok=o, detail=t) for n, o, t in self.checks]
        return d


class Session:
    """The file being edited: its current version, proposals and writes. All methods are thread-safe."""

    def __init__(self, path: str | Path, target: str, sizes: dict[str, int] | None = None):
        self.path = Path(path).resolve()
        self.target = target
        self.given = dict(sizes or {})
        self.proposals: dict[str, Proposal] = {}
        self._versions: dict[tuple[str, str], Version] = {}
        self.current()

    def _sizes(self, text: str) -> dict[str, int]:
        """The command line's sizes, then those the file builds its models with: ``Transformer(key, D=32)``."""
        out: dict[str, int] = {}
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return dict(self.given)
        classes = {c.name for c in tree.body if isinstance(c, ast.ClassDef)} | {"build", "summary", "cost", "diagram"}
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and (_dotted(n.func) or "").rsplit(".", 1)[-1] in classes:
                for k in n.keywords:
                    if k.arg and isinstance(k.value, ast.Constant) and type(k.value.value) is int:
                        out.setdefault(k.arg, k.value.value)
        return {**out, **self.given}

    def version(self, text: str, target: str | None = None) -> Version:
        with _LOCK:
            key = (hashlib.sha256(text.encode()).hexdigest(), target or self.target)
            if key not in self._versions:
                if len(self._versions) > 8:
                    old = self._versions.pop(next(iter(self._versions)))
                    if old.module is not None:
                        _unload(old.module)
                self._versions[key] = Version(self.path, text, key[1], self._sizes(text))
            return self._versions[key]

    def current(self) -> Version:
        return self.version(self.path.read_text(encoding="utf-8"))

    @property
    def graph(self) -> Graph:
        return self.current().graph

    def targets(self, v: Version) -> list[str]:
        out = []
        for node in v.graph.tree.body:
            if isinstance(node, ast.ClassDef) and any(isinstance(i, ast.FunctionDef) and i.name == "__call__" for i in node.body):
                out.append(node.name)
            elif isinstance(node, ast.FunctionDef) and any(_dotted(d.func if isinstance(d, ast.Call) else d) in ("expex.fn", "fn") for d in node.decorator_list):
                out.append(node.name)
        return out

    # -- live checks

    def check(self, req: dict[str, Any]) -> dict[str, Any]:
        """Compatibility while dragging: of a palette entry with every edge (insert) and node (swap),
        or of a node's output with every slot (rewire)."""
        with _LOCK:
            v = self.current()
            if req.get("kind") == "wire":
                return dict(slots={s: self._wire_fit(v, req["from"], s).json() for s in v.graph.slots})
            if req.get("kind") == "swap":
                n = v.graph.nodes[req["node"]]
                out = {}
                for e in v.palette:
                    try:
                        out[e.id] = self._swap_fit(v, e, n)[0].json()
                    except Refused as r:
                        out[e.id] = dict(status="bad", text=str(r))
                return dict(entries=out)
            e = self._entry(v, req["entry"])
            edges = {}
            for u, w, s in v.graph.edges():
                try:
                    edges[f"{u}>{s}"] = self._insert_fit(v, e, u, s)[0].json()
                except Refused as r:
                    edges[f"{u}>{s}"] = dict(status="bad", text=str(r))
            nodes = {}
            for n in v.graph.nodes.values():
                if n.kind in ("call", "fn"):
                    try:
                        nodes[n.id] = self._swap_fit(v, e, n)[0].json()
                    except Refused as r:
                        nodes[n.id] = dict(status="bad", text=str(r))
            return dict(edges=edges, nodes=nodes)

    def _entry(self, v: Version, ref: str) -> Entry:
        for e in v.palette:
            if e.id == ref:
                return e
        raise Refused(f"no module or function {ref!r} in the palette")

    def _bound(self, v: Version, f: Field | None, e: Entry) -> dict[str, int]:
        """The sizes a field's annotation sets for its class: ``LayerNorm[D]`` sets LayerNorm's D to the host's D."""
        out: dict[str, int] = {}
        if f is None:
            return out
        for name, arg in zip(e.tparams, f.args):
            if (val := _eval_dim(arg, v.sizes.values)) is not None:
                out[name] = val
        return out

    def _one_input(self, e: Entry) -> tuple[str, Any]:
        if len(e.inputs) != 1:
            raise Refused(f"{e.ref} takes {len(e.inputs)} arrays ({', '.join(n for n, _ in e.inputs) or 'none'}): "
                          f"only a module or function of one array goes on an edge")  # fmt: skip
        return e.inputs[0]

    def _insert_fit(self, v: Version, e: Entry, u: str, slot: str) -> tuple[Fit, str | None]:
        """Whether ``e`` fits between ``u`` and the slot: its input takes the value, and it returns the same type."""
        g = v.graph
        s = g.slots[slot]
        if not g.nodes[s.node].editable:
            raise Refused(g.nodes[s.node].why)
        if e.kind == "struct" and g.cls is None:
            raise Refused(f"{e.ref} is a module: it needs a struct to hold its parameters, and {self.target} is a function")
        pname, spec = self._one_input(e)
        fit = _fit(e.fn, pname, spec, s.type, v.sizes, {}, e.ref)
        if fit.status in ("bad", "unknown"):
            return fit, None
        args = self._type_args(v, e, fit.env) if e.kind == "struct" else None
        out = _out_type(e.fn, self._completed(v, e, fit.env), fit.lead, v.sizes)
        if out is not None and not _same_type(out, s.type, v.sizes):
            want = v.sizes.named(*self._concrete_named(v, s.type))
            return Fit("bad", f"{e.ref} returns {out} here, but {want} goes on to the next block"), None
        if e.kind == "struct" and (err := self._unbuildable(v, e, self._completed(v, e, fit.env))):
            return Fit("bad", err), None
        return fit, args

    def _unbuildable(self, v: Version, e: Entry, env: dict[str, Any]) -> str | None:
        """Why a new field of ``e``'s class could not be built from a key with the others (None if it can)."""
        import jax
        import jax.random as jr

        from ..modules import build

        given = {k: int(x) for k, x in env.items() if k in e.tparams}
        key = (e.id, tuple(sorted(given.items())))
        cache = v.__dict__.setdefault("_buildable", {})
        if key not in cache:
            try:
                if not dataclasses.fields(e.obj):  # kept as a plain dataclass: a parent's key does not build it
                    raise Refused(f"{e.ref} has no fields, so nothing to build from a key.")
                jax.eval_shape(lambda k: build(e.obj, k, **given), jr.key(0))
                cache[key] = None
            except BaseException as x:
                msg = str(x).splitlines()[0] if str(x) else type(x).__name__
                cache[key] = (f"a new field of {e.ref} would be built from the key with the others, but {e.ref}(key, ...) "
                              f"cannot be: {msg} Give it an initializer default in the source, or pick another module.")  # fmt: skip
        return cache[key]

    @staticmethod
    def _completed(v: Version, e: Entry, env: dict[str, Any]) -> dict[str, Any]:
        """``env`` with the class's sizes that the input leaves open set to the host's of the same name (``F``)."""
        out = dict(env)
        if e.kind == "struct":
            for t in e.tparams:
                if t not in out and t in v.sizes.values:
                    out[t] = v.sizes.values[t]
        return out

    def _concrete_named(self, v: Version, t: str | None) -> tuple[str, tuple[int, ...]]:
        c = v.sizes.concrete(t)
        return (_short_dtype(c.dtype), tuple(c.shape)) if c is not None else (t or "?", ())

    def _type_args(self, v: Version, e: Entry, env: dict[str, Any]) -> str:
        """``LayerNorm[D]``: the class's sizes named by the host's, as the input fixed them."""
        host = {t.__name__ for t in getattr(v.struct(), "__type_params__", ())} if v.struct() is not None else set()
        args = []
        for t in e.tparams:
            if t in env:
                name = v.sizes.name(env[t])
                if not name.isidentifier():
                    raise Refused(f"{e.ref}'s {t} would be {name}, which is not a size of {self.target}")
                if name not in host and not self._global_size(v, name):
                    raise Refused(f"{e.ref}'s {t} is {name}, which {self.target} does not have as a size")
                args.append(name)
            elif t in host:
                args.append(t)
            else:
                raise Refused(f"{e.ref}'s size {t} is not fixed by its input, and {self.target} has no size {t}: "
                              f"add it to the class's sizes, or pick a module whose sizes follow from its input")  # fmt: skip
        ref = self._ref(v, e)[0]
        return f"{ref}[{', '.join(args)}]" if args else ref

    @staticmethod
    def _global_size(v: Version, name: str) -> bool:
        """``Vocab`` in ``class Vocab(Dim): ...``: a size of the whole module."""
        from ..annotations.types import Dim

        o = getattr(v.module, name, None)
        return isinstance(o, type) and issubclass(o, Dim)

    def _swap_fit(self, v: Version, e: Entry, n: Node) -> tuple[Fit, str | None]:
        g = v.graph
        if not n.editable:
            raise Refused(n.why)
        if n.kind == "call" and e.kind != "struct":
            raise Refused(f"{n.label} is a module field; swap it for another module (a struct), not the function {e.ref}")
        if n.kind == "fn" and (e.kind != "fn" or n.cls and n.cls.startswith((g.self_name or "\0") + ".")):
            raise Refused("only a call of an @fn function can be swapped for another function")
        if len(n.slots) != 1:
            raise Refused(f"{n.label} takes {len(n.slots)} values; swap works on blocks of one input")
        s = g.slots[n.slots[0]]
        pname, spec = self._one_input(e)
        fit = _fit(e.fn, pname, spec, s.type, v.sizes, {}, e.ref)
        if fit.status in ("bad", "unknown"):
            return fit, None
        args = self._type_args(v, e, fit.env) if e.kind == "struct" else None
        out = _out_type(e.fn, self._completed(v, e, fit.env), fit.lead, v.sizes)
        if out is not None and not _same_type(out, n.type, v.sizes):
            want = v.sizes.named(*self._concrete_named(v, n.type))
            return Fit("bad", f"{e.ref} returns {out} here, where {n.label} returned {want}"), None
        return fit, args

    def _wire_fit(self, v: Version, u: str, slot: str) -> Fit:
        g = v.graph
        s = g.slots[slot]
        target, src = g.nodes[s.node], g.nodes[u]
        if s.node == u:
            return Fit("bad", "a block cannot take its own output")
        if u in s.producers:
            return Fit("same", "already connected here")
        if src.order > target.order:
            return Fit("bad", f"{src.label} is computed after {target.label}: wiring it there would use it before it exists")
        if not target.editable:
            return Fit("bad", target.why)
        if not src.editable and src.kind != "in":
            return Fit("bad", src.why)
        if target.kind == "call":
            f = g.fields.get(target.field or "")
            e = next((x for x in v.palette if f and x.ref == f.head), None)
            if f is not None and e is not None and len(e.inputs) == len(target.slots) == 1:
                pname, spec = e.inputs[0]
                return _fit(e.fn, pname, spec, src.type, v.sizes, self._bound(v, f, e), f"{target.field}: {f.ann}")
        takes = "the return is declared" if target.kind == "out" else f"{target.label} takes"
        if _same_type(src.type, s.type, v.sizes):
            return Fit("ok", f"{src.type}, as {takes}")
        want = v.sizes.named(*self._concrete_named(v, s.type))
        got = v.sizes.concrete(src.type)
        if got is not None and v.sizes.concrete(s.type) is not None:
            w = v.sizes.concrete(s.type)
            if len(got.shape) == len(w.shape) and got.dtype == w.dtype:
                for a, b in zip(w.shape, got.shape):
                    if a != b:
                        return Fit("bad", f"{takes} {want}: {v.sizes.name(a)} is {a}, but this is {v.sizes.name(b)} = {b}")
            have = v.sizes.named(_short_dtype(got.dtype), tuple(got.shape))
            return Fit("bad", f"{takes} {want}; this is {have}")
        return Fit("unknown", f"{takes} {s.type}; this is {src.type}: the prover decides")

    # -- proposals

    def propose(self, op: str, **args: Any) -> Proposal:
        """An edit of the file, checked; ``apply(p.token)`` writes it. A refused edit has ``ok`` False and the reason."""
        with _LOCK:
            v = self.current()
            try:
                edits, what, notes = self._edits(v, op, args)
                new = _apply(v.text, edits)
            except Refused as r:
                return Proposal(False, op, reason=str(r))
            p = Proposal(True, op, what=what, notes=notes, old=v.text, new=new,
                         diff=_rewrite(self.path, v.text, new).diff())  # fmt: skip
            self._verify(v, p)
            if p.ok:
                p.token = hashlib.sha256((v.hash + new).encode()).hexdigest()[:20]
                self.proposals[p.token] = p
            return p

    def _verify(self, v: Version, p: Proposal) -> None:
        """Check the edited file with expex itself; refuse (``p.ok = False``) whatever it gets wrong."""
        try:
            ast.parse(p.new)
        except SyntaxError as e:
            p.ok, p.reason = False, f"internal: the edit would not parse ({e}); nothing is written"
            return
        nv = Version(self.path, p.new, self.target, self._sizes(p.new))
        if nv.error:
            p.ok, p.reason = False, nv.error
            p.checks.append(("imports", False, nv.error))
            return
        p.checks.append(("imports", True, ""))
        why: list[str] = []
        ok, report = nv.proved()
        p.checks.append((f"expex.prove({self.target})", bool(ok), report))
        if not ok:
            why.append(f"the edited {self.target} does not prove:\n{report}")
        worse = [k for k, (o, _) in nv.reports.items() if not o and v.reports.get(k, (False, ""))[0]]
        for k in worse:
            p.checks.append((f"expex.prove({k})", False, nv.reports[k][1]))
        if worse:
            why.append(f"{', '.join(worse)} proved before this edit and no longer does:\n{nv.reports[worse[0]][1]}")
        others = sum(1 for k, (o, _) in nv.reports.items() if o)
        p.checks.append((f"every function in the file ({len(nv.reports)})", not worse, f"{others} proved"))
        if v.metrics.get("builds") and not nv.metrics.get("builds"):
            why.append(f"{self.target} no longer builds from a key: {nv.metrics.get('build_error')}")
        if why:
            p.ok, p.reason = False, "\n\n".join(why)
        if v.metrics.get("builds") is not None:
            p.checks.append((f"{self.target}(key, ...) builds", bool(nv.metrics.get("builds")), nv.metrics.get("build_error") or ""))
        p.before, p.after = self._metrics(v), self._metrics(nv)

    def _metrics(self, v: Version) -> dict[str, Any]:
        ok, report = v.proved()
        m = dict(v.metrics)
        m["proved"], m["report"] = ok, report
        m["sizes"] = {k: x for k, x in v.sizes.values.items()}
        return m

    def apply(self, token: str) -> dict[str, Any]:
        """Write a proposal, unless the file changed since it was read."""
        with _LOCK:
            p = self.proposals.pop(token, None)
            if p is None:
                return dict(ok=False, reason="no such proposal (it was applied, or the file changed): propose it again")
            try:
                _rewrite(self.path, p.old, p.new).apply()
            except RuntimeError as e:
                self.proposals.clear()
                return dict(ok=False, reason=str(e))
            self.proposals.clear()
            return dict(ok=True, what=p.what, before=p.before, after=p.after)

    # -- the edits

    def _edits(self, v: Version, op: str, a: dict[str, Any]) -> tuple[list[tuple[int, int, str]], str, list[str]]:
        if v.error:
            raise Refused(v.error)
        g = v.graph
        if op == "insert":
            return self._insert(v, a["edge"].split(">")[0] if ">" in a["edge"] else a["source"], a["edge"].split(">")[-1], a["entry"], a.get("name"))
        if op == "rename":
            return self._rename(g, a["field"] if "field" in a else g.nodes[a["node"]].field, a["name"])
        if op == "rewire":
            return self._rewire(v, a["source"], a["slot"])
        n = g.nodes.get(a.get("node", ""))
        if n is None:
            raise Refused("no such block: the graph changed, reload")
        if op == "delete":
            return self._delete(v, n)
        if op == "swap":
            return self._swap(v, n, a["entry"])
        if op == "residual":
            return self._residual(v, n)
        raise Refused(f"unknown edit {op!r}")

    def _ref(self, v: Version, e: Entry) -> tuple[str, list[tuple[int, int, str]]]:
        """How the file names ``e``, and the import that edit needs (none if it is already in scope)."""
        ns = vars(v.module) if v.module else {}
        head = e.ref.split(".")[0]
        if ns.get(head) is not None and (_resolve(ns, e.ref) is e.obj or _fn_of(_resolve(ns, e.ref)) is e.fn):
            return e.ref, []
        lines = v.text.splitlines(keepends=True)
        last = None
        for node in v.graph.tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                last = node
            elif last is not None:
                break
        at = _offset(lines, (last.end_lineno or last.lineno) + 1, 0) if last is not None else 0
        return head, [(at, at, f"from {e.module} import {head}\n")]

    def _field_name(self, g: Graph, cls: str, want: str | None) -> str:
        taken = set(g.fields) | g.methods | {n.id for n in ast.walk(g.cls) if isinstance(n, ast.Name)}  # type: ignore[arg-type]
        if want:
            self._check_name(g, want)
            return want
        same = [f for f in g.fields.values() if f.head and f.head.rsplit(".", 1)[-1] == cls.rsplit(".", 1)[-1]]
        nums = [re.fullmatch(r"(.*?)(\d+)", f.name) for f in same]
        if nums and all(nums):
            prefix = nums[0].group(1)  # type: ignore[union-attr]
            k = max(int(m.group(2)) for m in nums if m) + 1  # type: ignore[union-attr]
            base = f"{prefix}{{}}"
        elif same:
            base, k = same[0].name + "{}", 2
        else:
            base, k = _snake(cls.rsplit(".", 1)[-1]) + "{}", 1
        name = base.format("" if k == 1 and not nums else k)
        while name in taken:
            k += 1
            name = base.format(k)
        return name

    def _check_name(self, g: Graph, name: str) -> None:
        if not name.isidentifier() or keyword.iskeyword(name):
            raise Refused(f"{name!r} is not a valid name")
        if name in g.fields or name in g.methods:
            raise Refused(f"{g.cls.name if g.cls else self.target} already has {name!r}")

    def _field_line(self, g: Graph, name: str, ann: str, near: list[str | None]) -> tuple[int, int, str]:
        """The edit adding ``name: ann`` after the first field of ``near`` (or the last field, or before the methods)."""
        assert g.cls is not None
        anchor = next((g.fields[f].stmt for f in near if f and f in g.fields), None)
        if anchor is None and g.fields:
            anchor = list(g.fields.values())[-1].stmt
        if anchor is not None:
            at = _offset(g.lines, (anchor.end_lineno or anchor.lineno) + 1, 0)
            indent = g.lines[anchor.lineno - 1][: anchor.col_offset]
            return at, at, f"{indent}{name}: {ann}\n"
        first = g.cls.body[0]
        line = min([first.lineno] + [d.lineno for d in getattr(first, "decorator_list", [])])
        at = _offset(g.lines, line, 0)
        return at, at, f"{' ' * first.col_offset}{name}: {ann}\n"

    @staticmethod
    def _paren(g: Graph, node: ast.AST, text: str, replacement: ast.AST | None) -> str:
        """``text`` (replacing ``node``) in parentheses when the context needs them."""
        if isinstance(replacement, (ast.Name, ast.Call, ast.Attribute, ast.Subscript, ast.Constant)):
            return text
        parent = getattr(node, "_parent", None)
        if isinstance(parent, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.Attribute, ast.Subscript, ast.Await)):
            return f"({text})"
        if isinstance(parent, ast.Call) and parent.func is node:
            return f"({text})"
        return text

    @staticmethod
    def _parents(g: Graph) -> None:
        for p in ast.walk(g.func):
            for c in ast.iter_child_nodes(p):
                c._parent = p  # type: ignore[attr-defined]

    def _insert(self, v: Version, u: str, slot: str, ref: str, want: str | None) -> tuple[list[tuple[int, int, str]], str, list[str]]:
        g = v.graph
        if slot not in g.slots:
            raise Refused("no such edge: the graph changed, reload")
        s = g.slots[slot]
        if len(s.producers) != 1:
            raise Refused(f"this input of {g.nodes[s.node].label} merges {len(s.producers)} values; "
                          f"insert on an edge that carries one")  # fmt: skip
        e = self._entry(v, ref)
        fit, ann = self._insert_fit(v, e, u, slot)
        if fit.status == "bad":
            raise Refused(fit.text)
        ref_text, imports = self._ref(v, e)
        edits = list(imports)
        a, b = g.span(s.expr)
        inner = g.src(s.expr)
        notes = [fit.text] if fit.status == "maps" else []
        if e.kind == "struct":
            assert ann is not None
            name = self._field_name(g, e.ref, want)
            edits.append((a, b, f"{g.self_name}.{name}({inner})"))
            src = g.nodes[u]
            edits.append(self._field_line(g, name, ann, [src.field if src.kind == "call" else None]))
            what = f"insert {name}: {ann} between {src.label} and {g.nodes[s.node].label}"
            notes.append(f"{name} is built from the key like the other modules ({e.ref}(key, ...) needs no default)")
        else:
            edits.append((a, b, f"{ref_text}({inner})"))
            what = f"insert {e.ref} between {g.nodes[u].label} and {g.nodes[s.node].label}"
        return edits, what, notes

    def _delete(self, v: Version, n: Node) -> tuple[list[tuple[int, int, str]], str, list[str]]:
        g = v.graph
        if not n.editable:
            raise Refused(n.why)
        self._parents(g)
        if n.kind == "op" and n.label == "+" and isinstance(n.expr, ast.BinOp):
            left, right = n.expr.left, n.expr.right
            keep = right if not isinstance(right, ast.Name) or isinstance(left, ast.Name) else left
            a, b = g.span(n.expr)
            if not _same_type(g.slots[n.slots[0]].type, n.type, v.sizes) or not _same_type(g.slots[n.slots[1]].type, n.type, v.sizes):
                raise Refused("the two sides of this + have different types")
            return [(a, b, self._paren(g, n.expr, g.src(keep), keep))], f"remove the residual add ({g.src(n.expr)})", []
        if n.kind not in ("call", "fn"):
            raise Refused(f"{n.label}: only calls of modules and functions, and residual adds, can be deleted here")
        if len(n.slots) != 1:
            raise Refused(f"{n.label} takes {len(n.slots)} values: there is no one input to wire to its output")
        s = g.slots[n.slots[0]]
        if not _same_type(s.type, n.type, v.sizes):
            raise Refused(f"{n.label} turns {s.type} into {n.type}: deleting it would leave its users the wrong shape")
        assert isinstance(n.expr, ast.Call)
        extra = [x for x in list(n.expr.args) + [k.value for k in n.expr.keywords] if x is not s.expr]
        if extra:
            raise Refused(f"{n.label} has other arguments ({', '.join(g.src(x) for x in extra)}); edit it in the source")
        a, b = g.span(n.expr)
        edits = [(a, b, self._paren(g, n.expr, g.src(s.expr), s.expr))]
        notes = []
        if n.kind == "call" and n.field and len(g.uses(n.field)) == 1:
            f = g.fields[n.field]
            st = f.stmt
            line = g.lines[st.lineno - 1]
            end_line = g.lines[(st.end_lineno or st.lineno) - 1]
            if line[: st.col_offset].strip() == "" and end_line[st.end_col_offset or 0 :].split("#")[0].strip() == "":
                fa = _offset(g.lines, st.lineno, 0)
                fb = _offset(g.lines, (st.end_lineno or st.lineno) + 1, 0)
                edits.append((fa, fb, ""))
                notes.append(f"the field {n.field} is no longer used, so it is removed")
        elif n.kind == "call" and n.field:
            notes.append(f"the field {n.field} is still used elsewhere in the class, so it stays")
        refs = self._outside_refs(g, n.field) if n.field and notes and "removed" in notes[0] else []
        notes += refs
        return edits, f"delete {n.label}, wiring {g.src(s.expr)} to its users", notes

    def _outside_refs(self, g: Graph, name: str | None) -> list[str]:
        if not name or g.cls is None:
            return []
        inside = {id(x) for x in g.uses(name)}
        hits = [x.lineno for x in ast.walk(g.tree) if isinstance(x, ast.Attribute) and x.attr == name and id(x) not in inside
                and not (g.cls.lineno <= x.lineno <= (g.cls.end_lineno or 0))]  # fmt: skip
        hits += [x.lineno for x in ast.walk(g.tree) if isinstance(x, ast.keyword) and x.arg == name]
        return [f"line {k} also names `{name}` outside the class: not changed, check it" for k in sorted(set(hits))]

    def _swap(self, v: Version, n: Node, ref: str) -> tuple[list[tuple[int, int, str]], str, list[str]]:
        g = v.graph
        e = self._entry(v, ref)
        fit, ann = self._swap_fit(v, e, n)
        if fit.status == "bad":
            raise Refused(fit.text)
        notes = [fit.text] if fit.status == "maps" else []
        if n.kind == "call":
            assert ann is not None and n.field
            f = g.fields[n.field]
            if f.elem is not None:
                raise Refused("a list of modules is swapped in the source")
            a, b = g.span(f.stmt.annotation)
            _, imports = self._ref(v, e)
            if len(g.uses(n.field)) > 1:
                notes.append(f"{n.field} is called in {len(g.uses(n.field))} places: all of them now call {e.ref}")
            return [*imports, (a, b, ann)], f"swap {n.field}: {f.ann} for {ann}", notes
        assert isinstance(n.expr, ast.Call)
        ref_text, imports = self._ref(v, e)
        a, b = g.span(n.expr.func)
        return [*imports, (a, b, ref_text)], f"swap {n.label} for {e.ref}", notes

    def _hoist_name(self, g: Graph, base: str = "h") -> str:
        used = {x.id for x in ast.walk(g.func) if isinstance(x, ast.Name)} | {x.arg for x in ast.walk(g.func) if isinstance(x, ast.arg)}
        for k in itertools.count():
            name = base if k == 0 else f"{base}{k}"
            if name not in used:
                return name
        raise AssertionError

    def _before(self, g: Graph, st: ast.stmt, line: str) -> tuple[int, int, str]:
        at = _offset(g.lines, st.lineno, 0)
        return at, at, " " * st.col_offset + line + "\n"

    def _residual(self, v: Version, n: Node) -> tuple[list[tuple[int, int, str]], str, list[str]]:
        g = v.graph
        if not n.editable:
            raise Refused(n.why)
        if n.kind not in ("call", "fn") or len(n.slots) != 1:
            raise Refused(f"{n.label}: a residual goes around a block of one input")
        s = g.slots[n.slots[0]]
        if not _same_type(s.type, n.type, v.sizes):
            raise Refused(f"{n.label} turns {s.type} into {n.type}: x + {n.label}(x) needs one type")
        self._parents(g)
        assert n.expr is not None and n.stmt is not None
        a, b = g.span(n.expr)
        call = g.src(n.expr)
        if isinstance(s.expr, ast.Name):
            skip, edits = s.expr.id, []
        else:  # the input is computed in place: name it first, so it is computed once
            skip = self._hoist_name(g)
            sa, sb = g.span(s.expr)
            edits = [self._before(g, n.stmt, f"{skip} = {g.src(s.expr)}")]
            call = call[: sa - a] + skip + call[sb - a :]
        text = f"{skip} + {call}"
        parent = getattr(n.expr, "_parent", None)
        if isinstance(parent, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.Attribute, ast.Subscript)) or (
            isinstance(parent, ast.Call) and parent.func is n.expr
        ):
            text = f"({text})"
        edits.append((a, b, text))
        short = n.field or n.label
        return edits, f"add a residual around {short}: {skip} + {short}({skip})", []

    def _rename(self, g: Graph, old: str | None, new: str) -> tuple[list[tuple[int, int, str]], str, list[str]]:
        if g.cls is None or not old or old not in g.fields:
            raise Refused("only a field of the struct can be renamed")
        self._check_name(g, new)
        f = g.fields[old]
        t = f.stmt.target
        a, b = g.span(t)
        edits = [(a, b, new)]
        for x in g.uses(old):
            end = _offset(g.lines, x.end_lineno, x.end_col_offset)  # type: ignore[arg-type]
            edits.append((end - len(old), end, new))
        return edits, f"rename {old} to {new} ({len(edits) - 1} uses)", self._outside_refs(g, old)

    def _rewire(self, v: Version, u: str, slot: str) -> tuple[list[tuple[int, int, str]], str, list[str]]:
        g = v.graph
        if u not in g.nodes or slot not in g.slots:
            raise Refused("no such block or input: the graph changed, reload")
        fit = self._wire_fit(v, u, slot)
        if fit.status == "bad":
            raise Refused(fit.text)
        src, s = g.nodes[u], g.slots[slot]
        tgt = g.nodes[s.node]
        assert tgt.stmt is not None
        edits: list[tuple[int, int, str]] = []
        ref = self._reference(g, src, tgt, edits)
        a, b = g.span(s.expr)
        edits = [x for x in edits if x[0] == x[1] or not (a <= x[0] and x[1] <= b)]  # inside the input replaced anyway
        edits.append((a, b, ref))
        notes = [fit.text] if fit.status in ("maps", "unknown") else []
        dropped = [g.nodes[p].label for p in s.producers]
        return edits, f"wire {src.label} into {tgt.label} (in place of {', '.join(dropped)})", notes

    def _reference(self, g: Graph, src: Node, tgt: Node, edits: list[tuple[int, int, str]]) -> str:
        """A name for ``src``'s value that ``tgt``'s statement can read, adding the assignment that makes one if needed."""
        assert tgt.stmt is not None
        body = g.func.body
        tpos = body.index(tgt.stmt) if tgt.stmt in body else -1

        def rebound(name: str, after: int) -> bool:  # assigned again between `after` (a body index) and tgt
            for st in body[after + 1 : tpos]:
                for t in ast.walk(st):
                    if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store) and t.id == name:
                        return True
            return False

        if src.kind == "in":
            if not rebound(src.label, -1):
                return src.label
            name = self._hoist_name(g, f"{src.label}0")
            edits.append(self._before(g, body[0] if not _docstring(body[0]) else body[1], f"{name} = {src.label}"))
            return name
        assert src.stmt is not None and src.expr is not None
        spos = body.index(src.stmt)
        st = src.stmt
        if isinstance(st, (ast.Assign, ast.AnnAssign)) and (st.value is src.expr) and isinstance(
            st.targets[0] if isinstance(st, ast.Assign) else st.target, ast.Name
        ):
            name = (st.targets[0] if isinstance(st, ast.Assign) else st.target).id  # type: ignore[union-attr,attr-defined]
            if not rebound(name, spos) and st is not tgt.stmt:
                return name
            fresh = self._hoist_name(g, f"{name}_")
            at = _offset(g.lines, (st.end_lineno or st.lineno) + 1, 0)
            edits.append((at, at, " " * st.col_offset + f"{fresh} = {name}\n"))
            return fresh
        fresh = self._hoist_name(g)
        a, b = g.span(src.expr)
        edits.append(self._before(g, st, f"{fresh} = {g.src(src.expr)}"))
        edits.append((a, b, fresh))
        return fresh

    # -- the page

    def state(self, target: str | None = None) -> dict[str, Any]:
        """Everything the page shows, read from the file now."""
        with _LOCK:
            if target and target != self.target:
                self.target = target
                self.proposals.clear()
            v = self.current()
            return _page_state(self, v)


def _docstring(st: ast.stmt) -> bool:
    return isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str)


# ------------------------------------------------------------------ the page: the graph as _diagram.py draws it


def _model(v: Version) -> tuple[dict[str, Any], dict[str, str]]:
    """The graph as a ``_diagram`` model (boxes, atoms, edges, types), and each node's id in the SVG."""
    g = v.graph
    boxes: list[dict[str, Any]] = []
    atoms: list[list[Any]] = []
    rbox: dict[int, int] = {}
    for r in g.regions:
        rbox[r.id] = len(boxes)
        boxes.append(dict(k="loop", l=r.label, p=rbox.get(r.parent, -1), d=0, o=False))
    svg: dict[str, str] = {}
    atom_of: dict[str, int] = {}
    sources: dict[str, str] = {}
    for n in sorted(g.nodes.values(), key=lambda n: n.order):
        parent = rbox.get(n.region, -1)
        if n.kind in ("call", "fn"):
            ins = ", ".join(g.slots[s].type or "?" for s in n.slots)
            f = g.fields.get(n.field or "")
            obj = _resolve(vars(v.module), n.cls) if v.module and n.cls and not n.cls.startswith(f"{g.self_name}.") else None
            src = n.cls or n.label
            if obj is not None and src not in sources:
                try:
                    sources[src] = inspect.getsource(obj)
                except (OSError, TypeError):
                    pass
            fn = _fn_of(vars(obj).get("__call__")) if _is_struct(obj) else _fn_of(obj)
            boxes.append(dict(k="call", l=n.label, p=parent, d=1, o=False, vectorize=False, ins=ins,
                              outs=n.type or "?", sig=(f"{n.field}: {f.ann}  ·  " if f else "") + (fn.signature if fn else ""),
                              loc=f"line {n.expr.lineno}" if n.expr is not None else "", src=src, path=n.field))  # type: ignore[attr-defined]  # fmt: skip
            svg[n.id] = f"b{len(boxes) - 1}"
            atom_of[n.id] = len(atoms)
            atoms.append([len(boxes) - 1, "call", "op", ""])
        else:
            label = {"in": f"{n.label}: {n.type or '?'}", "out": f"return {n.type or '?'}"}.get(n.kind, n.label)
            if n.kind == "op" and n.label not in ("+", "matmul", "index"):
                label = f"elementwise\n{n.label}" if n.label in _OPS.values() else n.label
            svg[n.id] = f"n{len(atoms)}"
            atom_of[n.id] = len(atoms)
            atoms.append([parent, label, n.kind, ""])
    types: dict[str, int] = {}
    edges = []
    for u, w, s in g.edges():
        t = g.slots[s].type or "?"
        edges.append((atom_of[u], atom_of[w], types.setdefault(t, len(types))))
    m = dict(name=f"{v.target}" + (".__call__" if g.cls is not None and "." not in v.target else ""), depth=1,
             boxes=boxes, atoms=atoms, edges=edges, types=list(types), sources=sources, timing=None, error=None)  # fmt: skip
    if any(r.label == "× L" for r in g.regions):
        m["lists"] = {"L": ", ".join(g.loopvars.values())}
    return m, svg


def _page_state(session: Session, v: Version) -> dict[str, Any]:
    from .._diagram import _Figure, _outline, _svg

    g = v.graph
    m, svgid = _model(v)
    fig = _Figure(m, set())
    sc = fig.scene
    page = dict(name=m["name"], start="", depths=[""], svgs={"": _svg(fig.cv, fig.w, fig.h)}, clicks={},
                boxes=[dict(name=b["l"], k=b["k"], sig=b.get("sig", ""), loc=b.get("loc", ""), ins=b.get("ins", ""),
                            outs=b.get("outs", ""), src=b.get("src", ""), vectorize=False, err=0, t=None, s=None, n=None,
                            o=False, p=b["p"], path=b.get("path")) for b in m["boxes"]],
                sources=m["sources"], timing=None, error=None, text=_outline(m))  # fmt: skip
    rect = {}
    for nid, sid in svgid.items():
        if sid in sc.nodes:
            x, y, w, h = sc.rect_of(sid)
            rect[nid] = [round(x, 1), round(y, 1), round(w, 1), round(h, 1)]
    paths = {}
    for u, w, *_ in sc.edges:
        paths[(u, w)] = [[round(a + sc.x0, 1), round(o + sc.y0, 1)] for o, a in sc.edge_path(u, w)]
    nodes = {}
    for n in g.nodes.values():
        nodes[n.id] = dict(id=n.id, svg=svgid[n.id], kind=n.kind, label=n.label, field=n.field, cls=n.cls, type=n.type,
                           editable=n.editable, why=n.why, slots=n.slots, rect=rect.get(n.id),
                           line=getattr(n.expr, "lineno", None), code=g.src(n.expr) if isinstance(n.expr, ast.expr) else None)  # fmt: skip
    slots = {s.id: dict(id=s.id, node=s.node, name=s.name, type=s.type, producers=sorted(s.producers), code=g.src(s.expr))
             for s in g.slots.values()}  # fmt: skip
    edges = [dict(id=f"{u}>{s}", u=u, v=w, slot=s, type=g.slots[s].type, pts=paths.get((svgid[u], svgid[w]), []))
             for u, w, s in g.edges()]  # fmt: skip
    metrics = session._metrics(v)
    return dict(file=str(session.path), target=v.target, targets=session.targets(v), version=v.hash, M=page,
                nodes=nodes, slots=slots, edges=edges, palette=[e.json() for e in v.palette], metrics=metrics,
                sizes=v.sizes.values, notes=g.notes + ([f"types unknown: {v.types_error}"] if v.types_error else []),
                error=v.error, regions=[dict(kind=r.kind, label=r.label) for r in g.regions], source=v.text)  # fmt: skip


def page_html() -> str:
    """``_diagram.html`` with the editor (``_edit.html``: palette, edit layer, proposals) added; data comes from the server."""
    from .._diagram import _PAGE

    page = _PAGE.read_text(encoding="utf-8").replace("__TITLE__", "expex edit").replace("/*DATA*/null", "window.EXPEX_EDIT_M")
    extra = _HERE.read_text(encoding="utf-8")
    style, rest = extra.split("<!--BODY-->", 1)
    nav, script = rest.split("<!--SCRIPT-->", 1)
    anchor_main, anchor_script = '<main>\n  <div id="stage"></div>', "<script>\nconst M ="
    if anchor_main not in page or anchor_script not in page or "</head>" not in page:
        raise Refused("_diagram.html changed: the editor cannot find where to attach to it")
    page = page.replace("</head>", style + "</head>", 1)
    page = page.replace(anchor_main, "<main>\n" + nav + '  <div id="stage"></div>', 1)
    boot = "<script>\nwindow.EXPEX_EDIT_M = " + "{name: '', start: '', depths: [''], svgs: {'': '<svg viewBox=\"0 0 10 10\"></svg>'}, clicks: {}, boxes: [], sources: {}, text: ''};\n</script>\n"
    page = page.replace(anchor_script, boot + anchor_script, 1)
    return page.replace("</body>", script + "</body>", 1)


# ------------------------------------------------------------------ the server


def serve(session: Session, port: int = 0, open_browser: bool = True) -> Any:
    """Serve the page and its API on localhost; returns the server (``.server_address``, ``.shutdown()``)."""
    import http.server

    page = page_html().encode()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # quiet
            pass

        def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page moved on (a drag ended before its check came back)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj, default=str).encode())

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                return self._send(200, page, "text/html; charset=utf-8")
            if self.path.startswith("/api/state"):
                from urllib.parse import parse_qs, urlparse

                q = parse_qs(urlparse(self.path).query)
                try:
                    return self._json(session.state(q.get("target", [None])[0]))
                except Refused as r:
                    return self._json(dict(fatal=str(r)), 400)
                except Exception as e:
                    return self._json(dict(fatal=f"{type(e).__name__}: {e}", trace=traceback.format_exc()), 500)
            self._send(404, b"{}")

        def do_POST(self) -> None:
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
                return self._json(dict(ok=False, reason="cross-origin request refused"), 403)
            n = int(self.headers.get("Content-Length") or 0)
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json(dict(ok=False, reason="bad request"), 400)
            try:
                if self.path == "/api/check":
                    return self._json(session.check(req))
                if self.path == "/api/propose":
                    op = req.pop("op")
                    return self._json(session.propose(op, **req).json())
                if self.path == "/api/apply":
                    return self._json(session.apply(req["token"]))
            except Refused as r:
                return self._json(dict(ok=False, reason=str(r)))
            except Exception as e:
                return self._json(dict(ok=False, reason=f"internal error: {type(e).__name__}: {e}", trace=traceback.format_exc()), 500)
            self._send(404, b"{}")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if open_browser:
        import webbrowser

        webbrowser.open(f"http://127.0.0.1:{server.server_address[1]}/")
    return server


USAGE = """\
usage: python -m expex edit FILE:TARGET [SIZE=N ...] [--port N] [--no-browser]

  Opens a graph editor for TARGET (a struct, for its __call__, or an @fn function) in FILE.
  Every edit is an edit of FILE's source, shown as a diff and checked with expex.prove
  before it is written. SIZE=N sets the sizes the live checks use (default: those the file
  builds its models with). Experimental.
"""


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE, end="")
        return 0 if argv else 2
    port, browser, sizes, spec = 0, True, {}, None
    it = iter(argv)
    for a in it:
        if a == "--no-browser":
            browser = False
        elif a == "--port":
            port = int(next(it))
        elif re.fullmatch(r"\w+=\d+", a):
            k, x = a.split("=")
            sizes[k] = int(x)
        elif spec is None:
            spec = a
        else:
            print(f"unexpected argument {a!r}\n{USAGE}", end="", file=sys.stderr)
            return 2
    if spec is None or ":" not in spec:
        print(f"expected FILE:TARGET, e.g. model.py:Block\n{USAGE}", end="", file=sys.stderr)
        return 2
    file, target = spec.rsplit(":", 1)
    if not Path(file).is_file():
        print(f"no such file: {file}", file=sys.stderr)
        return 2
    try:
        session = Session(file, target, sizes)
    except Refused as r:
        print(f"expex edit: {r}", file=sys.stderr)
        return 1
    server = serve(session, port, browser)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"expex edit: {file}:{target} at {url}  (Ctrl-C to stop)", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.shutdown()
    return 0
