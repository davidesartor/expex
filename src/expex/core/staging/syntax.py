"""Names and AST builders shared by the conversion passes."""

import ast
from typing import Callable, Iterable

from . import analysis

FLOW = "__expex_flow__"
CALL = "__bn_call__"  # the running call, for nested functions to see its sizes
RET = "__bn_ret__"
RETF = "__bn_returned__"
SELF0 = "__bn_self0__"  # `self` as the method received it
LOST = "__bn_lost__"  # edits of parameters nothing reads again
KEEP = "__bn_keep__"  # a filtered comprehension's condition

SKIP = "__bn_skip__"


class NotConverted(Exception):
    """Conversion was skipped; the message says why."""


def _rebuild_if(s: ast.If, then: list[ast.stmt], other: list[ast.stmt]) -> ast.If:
    new = ast.copy_location(ast.If(test=s.test, body=then or [ast.Pass()], orelse=other), s)
    if hasattr(s, "_bn_site"):
        new._bn_site = s._bn_site  # type: ignore[attr-defined]
    return new


def _path(t: ast.AST) -> tuple[ast.Name, list[ast.expr]] | None:
    """``x.a[i].b`` as the variable ``x`` and its attribute and subscript steps, outermost first."""
    steps: list[ast.expr] = []
    while isinstance(t, (ast.Subscript, ast.Attribute)):
        steps.append(t)
        t = t.value
    return (t, steps[::-1]) if steps and isinstance(t, ast.Name) else None


def _step(t: ast.expr) -> ast.expr:
    """One step as ``(is_attribute, name or index)``."""
    is_attr = isinstance(t, ast.Attribute)
    key = ast.Constant(t.attr) if is_attr else _index_expr(t.slice)  # type: ignore
    return ast.Tuple(elts=[ast.Constant(is_attr), key], ctx=ast.Load())


def _index_expr(node: ast.expr) -> ast.expr:
    """A subscript's index as an ordinary expression (``1:3`` -> ``slice(1, 3)``)."""
    if isinstance(node, ast.Slice):
        none = ast.Constant(None)
        return ast.Call(
            func=_flow_attr("slice_"),
            args=[node.lower or none, node.upper or none, node.step or none],
            keywords=[],
        )
    if isinstance(node, ast.Tuple):
        return ast.Tuple(elts=[_index_expr(e) for e in node.elts], ctx=ast.Load())
    return node


def _name(n: str, store: bool = False) -> ast.Name:
    return ast.Name(id=n, ctx=ast.Store() if store else ast.Load())


def _flow_attr(attr: str) -> ast.Attribute:
    return ast.Attribute(value=_name(FLOW), attr=attr, ctx=ast.Load())


def _call(attr: str, *args: ast.expr) -> ast.Call:
    return ast.Call(func=_flow_attr(attr), args=list(args), keywords=[])


def _thunk(e: ast.expr, params: Iterable[str] = ()) -> ast.Lambda:
    return ast.Lambda(
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=p) for p in params],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=e,
    )


def _tuple(names: list[str], store: bool = False) -> ast.Tuple:
    return ast.Tuple(elts=[_name(n, store) for n in names], ctx=ast.Store() if store else ast.Load())


def _strs(names: Iterable[str]) -> ast.Tuple:
    return ast.Tuple(elts=[ast.Constant(n) for n in names], ctx=ast.Load())


def _state(names: list[str]) -> ast.Tuple:
    return ast.Tuple(elts=[_call("ld", _thunk(_name(n))) for n in names], ctx=ast.Load())


def _unbind(names: list[str]) -> list[ast.stmt]:
    """``if x is UNDEF: del x`` for each name: undefined variables stay unbound."""
    return [
        ast.If(
            test=ast.Compare(left=_name(n), ops=[ast.Is()], comparators=[_flow_attr("UNDEF")]),
            body=[ast.Delete(targets=[ast.Name(id=n, ctx=ast.Del())])],
            orelse=[],
        )
        for n in names
    ]


def _def(
    name: str,
    params: list[str],
    body: list[ast.stmt],
    ret: ast.expr,
    state: list[str] | None = None,
    shared: dict[str, type] = {},
) -> ast.FunctionDef:
    """A generated helper; a variable in ``shared`` is written through to the scope that owns it."""
    held = [p for p in params if p in shared]
    declare: list[ast.stmt] = [shared[p](names=[p]) for p in held]
    take: list[ast.stmt] = [ast.Assign(targets=[_name(p, store=True)], value=_name(_arg(p))) for p in held]
    body = [*declare, *take, *_unbind(params if state is None else state), *body]
    f = ast.FunctionDef(
        name=name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=_arg(p) if p in shared else p) for p in params],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=[*body, ast.Return(value=ret)],
        decorator_list=[],
        type_params=[],
    )
    return f


def _arg(name: str) -> str:
    """The parameter that brings a shared variable's value into a helper."""
    return f"__bn_in_{name}__"


def _bind(names: list[str], call: ast.expr) -> list[ast.stmt]:
    """Assign the helper's result back, leaving undefined variables unbound."""
    if not names:
        return [ast.Expr(value=call)]
    return [ast.Assign(targets=[_tuple(names, store=True)], value=call), *_unbind(names)]


def _has_walrus(node: ast.AST) -> bool:
    return any(isinstance(m, ast.NamedExpr) for m in ast.walk(node))


def _locate(new: ast.stmt, old: ast.stmt) -> ast.stmt:
    """Give generated code the location of the expression it is part of, else of the statement it replaces."""

    def place(node: ast.AST, near: ast.stmt | ast.expr) -> None:
        if isinstance(node, (ast.stmt, ast.expr)):
            if not hasattr(node, "lineno"):
                ast.copy_location(node, near)
            else:  # a call rewritten in place (`a == b`) keeps its own line in a traceback, not the statement's last
                near = node if isinstance(node, ast.expr) else old
        for child in ast.iter_child_nodes(node):
            place(child, near)

    place(new, old)
    return new


def _grouped(to: ast.expr) -> ast.expr:
    """``(T, H * K)`` -> ``(T, (H, K))``: a product of names in ``to`` is one axis of several names."""

    def factors(e: ast.expr) -> list[ast.expr]:
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mult):
            return factors(e.left) + factors(e.right)
        return [e]

    if not isinstance(to, (ast.Tuple, ast.List)):
        return to
    elts = [ast.Tuple(elts=factors(e), ctx=ast.Load()) if isinstance(e, ast.BinOp) else e for e in to.elts]
    return ast.copy_location(ast.Tuple(elts=elts, ctx=ast.Load()), to)


_INDEX_NODES = (ast.Name, ast.Constant, ast.Slice, ast.Tuple, ast.UnaryOp, ast.BinOp, ast.operator, ast.unaryop, ast.expr_context)


class _Pass:
    """State shared by the passes of one conversion."""

    def __init__(
        self,
        fdef: ast.FunctionDef,
        filename: str,
        shadowed: set[str],
    ):
        self.fdef = fdef
        self.filename = filename
        self.n = 0
        self.count = 0
        self.sizes = 0  # uses of size names in the body
        self.lifted: list[list[str]] = []  # leading asserts on sizes, as constraints
        self.defs: dict[str, str] = {}  # leading size definitions, H = heads
        self.uses_return_flag = False
        #: Some path may fall off the end of the function (returning None): every return sets the flag.
        self.falloff = False
        #: Names the annotated locals use (`n` in `h: f32[n + T] = ...`).
        self.local_names: set[str] = set()
        args = fdef.args
        params = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
        if args.vararg:
            params.append(args.vararg.arg)
        if args.kwarg:
            params.append(args.kwarg.arg)
        declared: set[str] = set()
        #: Variables other scopes see: a helper that assigns one declares it as this scope does.
        self.shared: dict[str, type] = {}
        for m in analysis.walk_all(fdef.body):
            if isinstance(m, (ast.Global, ast.Nonlocal)):
                declared |= set(m.names)
                self.shared.update(dict.fromkeys(m.names, type(m)))
        self.declared = declared
        self.params = set(params)
        #: Inside a `try` / `with` body: an exception may leave a helper early, so helpers write
        #: every variable through as they go instead of handing them back at their end.
        self.guarded = False
        #: "pair" / "only": a method that assigns into `self` returns the new `self` (see `_return_self`).
        self.self_mode: str | None = None
        self.method = False
        self.first_param = (args.posonlyargs + args.args)[0].arg if args.posonlyargs + args.args else None
        self.locals: set[str] = (set(params) | analysis.assigned(fdef.body)) - declared
        # Names used inside nested functions, lambdas and generator expressions:
        # a helper assigning one of them shares it (`nonlocal`), so the closure sees the updates.
        self.captured: set[str] = set()
        for m in ast.walk(fdef):
            if m is not fdef and isinstance(m, analysis.SCOPES[:3] + (ast.GeneratorExp,)):
                self.captured |= analysis.free_names(m)
        for n in self.captured & self.locals:
            self.shared[n] = ast.Nonlocal
        #: names whose values may be traced: locals and enclosing-function variables
        self.builtins_ok = {
            b for b in ("range", "enumerate", "zip", "reversed", *analysis.STAGED_BUILTINS)
            if b not in self.locals and b not in shadowed
        }
        self.shadowed = shadowed
        self.axis_names: set[str] | frozenset[str] | None = None
        nodes = list(analysis.walk_all(fdef.body))
        defined = {m.name for m in nodes if isinstance(m, analysis.SCOPES[:2] + (ast.ClassDef,))}
        defined |= {(a.asname or a.name).split(".")[0] for m in nodes if isinstance(m, (ast.Import, ast.ImportFrom)) for a in m.names}
        #: Variables a call may rebind: to the object it made of its receiver or of an argument.
        self.rebindable = self.locals - self.captured - defined
        # made here by a call (`cell = Cell()`): its updates may be dropped with it
        stores = [m.id for m in nodes if isinstance(m, ast.Name) and isinstance(m.ctx, ast.Store)]
        made = [
            n.id for m in nodes if isinstance(m, ast.Assign) and isinstance(m.value, ast.Call)
            for t in m.targets for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        ]  # fmt: skip
        self.made = {n for n in made if made.count(n) == stores.count(n)} - self.params
        #: Parameters edited and never plainly rebound, with their positions: the caller's variables follow.
        self.inout: dict[str, int] = {}

    def site(self, node: ast.AST) -> ast.expr:
        extra = getattr(node, "_bn_site", "")
        return ast.Constant(f"{self.filename}:{getattr(node, 'lineno', 0)}{extra}")

    def fresh(self, kind: str) -> str:
        self.n += 1
        return f"__bn_{kind}_{self.n}__"

    def variables(self, names: set[str]) -> list[str]:
        """Those of ``names`` that are this function's state: its locals and the variables it declares."""
        return sorted(names & (self.locals | self.declared))

    # -- pre-passes
    def _rooted(self, e: ast.expr) -> tuple[str, list[ast.expr]] | None:
        """``e`` as a variable this function may rebind and the steps from it (``x``, ``x.a[i]``)."""
        root, steps = (e, []) if isinstance(e, ast.Name) else _path(e) or (None, [])
        if root is None or root.id not in self.rebindable:
            return None
        if any(
            isinstance(t, ast.Subscript) and not all(isinstance(n, _INDEX_NODES) for n in ast.walk(t.slice))
            for t in steps
        ):  # fmt: skip
            return None
        return root.id, steps

    def _nested(self, s: ast.stmt, visit: Callable[[list[ast.stmt]], list[ast.stmt]]) -> None:
        """Apply ``visit`` to every block of statements inside ``s`` (not to nested functions)."""
        if isinstance(s, analysis.SCOPES):
            return
        for fld in ("body", "orelse", "finalbody"):
            seq = getattr(s, fld, None)
            if isinstance(seq, list) and seq and isinstance(seq[0], ast.stmt):
                setattr(s, fld, visit(seq))
        for h in getattr(s, "handlers", []) or []:
            h.body = visit(h.body)
        for c in getattr(s, "cases", []) or []:
            c.body = visit(c.body)
