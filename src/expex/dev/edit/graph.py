"""The graph of a body: nodes, the slots values flow into, and the loop regions."""

import ast
import dataclasses
import itertools
import re
from typing import Any

from ...porting.source import span
from .source import Refused, _dotted, _fn_of, _is_struct, _resolve


#: The annotations of array fields, drawn as parameters: ``f32[D, F]``, ``Int[V]``.
_ARRAY = re.compile(r"[fiuc]\d+|bf16|bool_|Int|Float|Bool|Num|Array|Key")


_OPS = {ast.Add: "+", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.MatMult: "matmul", ast.Pow: "pow",
        ast.FloorDiv: "floordiv", ast.Mod: "mod"}  # fmt: skip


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
    kind: str  # in | param | call | fn | op | out
    label: str
    expr: ast.AST | None
    stmt: ast.stmt | None  # the innermost statement that holds it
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
    carried: bool = False  # in a loop, it reads the value the loop carries: later iterations get the loop's own


@dataclasses.dataclass
class Region:
    id: int
    kind: str
    label: str
    parent: int
    stmt: ast.stmt
    editable: bool = False  # a `for` whose body is straight-line: its blocks are edited like any others
    why: str = ""  # why not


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
        self.weights: dict[str, str] = {}  # array field -> its param node, made where the body first reads it
        self.bound: dict[str, list[tuple[int, str]]] = {}  # name -> [(order, node id) of each binding]
        self.notes: list[str] = []
        self.where: dict[int, tuple[list[ast.stmt], int]] = {}  # id(statement) -> (the block that holds it, index)
        self.outer: dict[int, ast.stmt | None] = {}  # id(statement) -> the loop or branch around it (None: the body)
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
        if not self._editable:
            n.editable, n.why = False, self._why
        self.nodes[n.id] = n
        return n

    def _param(self, name: str) -> str:
        """The node of an array field (``self.w``): a source drawn outside every loop, before everything."""
        if name not in self.weights:
            why = f"a parameter: edit its field `{name}: {self.fields[name].ann}` in the class"
            n = Node(f"n{len(self.nodes)}", "param", name, None, None, -1, -1 - len(self.weights), editable=False, why=why)
            n.type = self.fields[name].ann
            self.nodes[n.id] = n
            self.weights[name] = n.id
        return self.weights[name]

    def _slot(self, n: Node, expr: ast.expr, name: str, producers: frozenset[str]) -> None:
        s = Slot(f"s{len(self.slots)}", n.id, expr, name, producers)
        self.slots[s.id] = s
        n.slots.append(s.id)

    def _read(self) -> None:
        self.env: dict[str, frozenset[str]] = {}
        self._region, self._editable, self._why = -1, True, ""
        self._stmt: ast.stmt | None = None
        self._outer: ast.stmt | None = None
        self._reads: dict[int, frozenset[str] | None] | None = None  # in a loop body: id(Name) -> its value's producers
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
        for i, st in enumerate(stmts):
            self.where[id(st)] = (stmts, i)
            self.outer[id(st)] = self._outer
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
            was = self._editable, self._why
            if self._editable:
                self._editable, self._why = False, f"a `{type(st).__name__.lower()}` statement: edit it in the source"
            for child in ast.iter_child_nodes(st):
                if isinstance(child, ast.expr):
                    prods = self.visit(child)
                    if isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                        self.env[st.target.id] = self.env.get(st.target.id, frozenset()) | prods
            self._editable, self._why = was

    def _compound(self, st: ast.stmt) -> None:
        kind = type(st).__name__.lower()
        label = kind
        if isinstance(st, ast.For):
            it = _dotted(st.iter)
            f = it.split(".", 1)[1] if it and self.self_name and it.startswith(self.self_name + ".") else None
            label = "× L" if f in self.fields else "for"
        r = Region(len(self.regions), kind, label, self._region, st)
        self.regions.append(r)
        was = self._region, self._editable, self._why, self._outer
        r.editable, r.why = self._editable, self._why
        if r.editable:
            r.editable, r.why = False, _READ_ONLY.get(kind, f"inside a `{kind}`: edit it in the source")
            if isinstance(st, ast.For):
                bad = _not_straight(st)
                r.editable = bad is None
                r.why = "" if bad is None else (f"inside a `for` whose body {bad}: only loops whose body is straight-line "
                                                f"code (assignments and calls) are edited here; edit this one in the source")  # fmt: skip
        self._region, self._outer = r.id, st
        self._editable, self._why = False, r.why or "the loop's iterable: edit it in the source"  # the header
        if isinstance(st, ast.For):
            prods = self.visit(st.iter)
            it = _dotted(st.iter)
            if isinstance(st.target, ast.Name) and it and self.self_name and it.startswith(self.self_name + "."):
                self.loopvars[st.target.id] = it.split(".", 1)[1]
            self._bind(st.target, prods, None)
            self._editable, self._why = r.editable, r.why
            before, first, reads = dict(self.env), len(self.slots), self._reads
            self._reads = {}
            self._block(st.body)
            self._block(st.orelse)
            stored = {t.id for b in st.body for t in ast.walk(b) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)}
            for sl in list(self.slots.values())[first:]:  # read before the body assigns it: the carry
                sl.carried = any(isinstance(t, ast.Name) and t.id in stored and id(t) in self._reads
                                 and self._reads[id(t)] == before.get(t.id) for t in ast.walk(sl.expr))  # fmt: skip
            self._reads = reads if reads is None else {**reads, **self._reads}
        elif isinstance(st, ast.While):
            self.visit(st.test)
            self._block(st.body)
            self._block(st.orelse)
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
        self._region, self._editable, self._why, self._outer = was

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
                and e.attr in self.fields and not self.fields[e.attr].module
                and bool(_ARRAY.fullmatch(self.fields[e.attr].head or "")))  # fmt: skip

    def visit(self, e: ast.expr) -> frozenset[str]:
        """The nodes the value of ``e`` comes from, making nodes for the calls and operations in it."""
        if self._weight(e):
            return frozenset({self._param(e.attr)})  # type: ignore[attr-defined]
        if isinstance(e, ast.Name):
            if self._reads is not None:
                self._reads[id(e)] = self.env.get(e.id)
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
            # each part visited once: a second visit would make its nodes again
            func = self.visit(e.func)
            ins = [(e.func.value, "self", func)] if isinstance(e.func, ast.Attribute) and func else []  # cache.write(k, v)
            ins += [(v, f"arg{k}", self.visit(v)) for k, v in enumerate(a.value if isinstance(a, ast.Starred) else a for a in e.args)]
            ins += [(k.value, k.arg or "**", self.visit(k.value)) for k in e.keywords]
            if len({p for _, _, p in ins if p}) >= 2:  # values meet: jnp.concatenate([a, b]), jnp.where(m, a, b)
                n = self._node("op", (_dotted(e.func) or "call").rsplit(".", 1)[-1], e)
                for v, name, p in ins:
                    if p:
                        self._slot(n, v, name, p)
                return frozenset({n.id})
            return frozenset().union(func, *[p for _, _, p in ins])
        if isinstance(e, ast.BinOp):
            left, right = self.visit(e.left), self.visit(e.right)
            label = _OPS.get(type(e.op), "elementwise")
            if left and right and left != right:
                n = self._node("op", label, e)
                self._slot(n, e.left, "left", left)
                self._slot(n, e.right, "right", right)
                return frozenset({n.id})
            return left | right
        if isinstance(e, ast.Subscript):
            value, index = self.visit(e.value), self.visit(e.slice)
            if value and index and value != index:  # a lookup: embed[tokens]
                n = self._node("op", "index", e)
                self._slot(n, e.value, "array", value)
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
        return span(self.lines, node)

    def src(self, node: ast.AST) -> str:
        a, b = self.span(node)
        return self.text[a:b]

    def chain(self, st: ast.stmt) -> list[tuple[list[ast.stmt], int]]:
        """(block, index) of ``st``, then of the loop or branch around it, and so on out to the function's body."""
        out: list[tuple[list[ast.stmt], int]] = []
        cur: ast.stmt | None = st
        while cur is not None:
            out.append(self.where[id(cur)])
            cur = self.outer.get(id(cur))
        return out

    def inside(self, n: Node) -> set[int]:
        """The regions ``n`` is in (its own and those around it)."""
        out, r = set(), n.region
        while r >= 0:
            out.add(r)
            r = self.regions[r].parent
        return out

    def list_call(self, n: Node) -> bool:
        """``block(x)`` in ``for block in self.blocks``: a call of the loop's own element of a list of modules."""
        f = self.fields.get(n.field or "")
        return n.kind == "call" and f is not None and f.elem is not None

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


#: Why the blocks inside each kind of statement stay read-only.
_READ_ONLY = {
    "if": "inside an `if`: only one branch runs in a call, so a value made in one is missing in the other, and the "
          "graph draws both as one dataflow; branches are edited in the source",
    "while": "inside a `while`: how many times it runs depends on values, so it is edited in the source",
    "with": "inside a `with`: edited in the source",
}  # fmt: skip


def _not_straight(st: ast.For) -> str | None:
    """Why a ``for``'s body is not straight-line code (None if it is: assignments, calls, ``pass``)."""
    if st.orelse:
        return "has an `else`"
    for s in st.body:
        if not isinstance(s, (ast.Assign, ast.AnnAssign, ast.Expr, ast.Pass)):
            return f"has a `{type(s).__name__.lower()}` statement"
    return None


_ESCAPES = ("{src} is computed inside a loop that {tgt} is not in: after the loop it holds the last iteration's value, "
            "and a loop may not run at all. Wire it inside the loop, or change the code in the source")
