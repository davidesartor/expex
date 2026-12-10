"""Expressions: ``and`` / ``or`` / ``not`` / conditional expressions into staged helpers."""

import ast
from typing import Any, Callable

from . import analysis, axes
from .syntax import CALL, KEEP, _call, _flow_attr, _grouped, _has_walrus, _name, _thunk


class _Exprs(ast.NodeTransformer):
    """``and`` / ``or`` / ``not`` / ``a if c else b`` -> staged helpers."""

    def __init__(
        self,
        site: Callable[[ast.AST], ast.expr],
        first_param: str | None = None,
        builtins_ok: set[str] | frozenset[str] = frozenset(),
        axis_names: set[str] | frozenset[str] = frozenset(),
        einsums: tuple[dict[str, str], set[str]] = ({}, set()),
    ):
        self.site = site
        self.first_param = first_param
        self.builtins_ok = builtins_ok
        self.axis_names = axis_names
        #: How `expex.einsum` is spelled here: bare names, and modules it is an attribute of.
        self.einsums = einsums
        #: Calls rewritten to take axes by name.
        self.named = 0
        #: Inside a nested function or lambda: the sizes are those of the call it was
        #: created in (``__bn_call__``), not of whatever call is running when it runs.
        self.call: ast.expr | None = None
        #: Some nested function or lambda uses sizes: the body must capture its call.
        self.uses_call = False
        #: Inside a nested ``def``: only sizes and axes are rewritten; the rest stays plain Python.
        self.plain = False
        #: Variables of nested scopes: not the enclosing function's annotated variables.
        self.hidden: set[str] = set()

    def _nested(self, node: ast.AST, body: Callable[[], Any], plain: bool) -> None:
        """Visit a nested scope's body with its own names hiding the enclosing sizes and variables."""
        bound = analysis.bound_names(node)
        names = self.axis_names - bound
        comp = isinstance(node, analysis.COMPS)  # runs right away, in the call
        parts = [] if comp else node.body if isinstance(node.body, list) else [node.body]  # type: ignore[attr-defined]
        used = not comp and any(isinstance(m, ast.Name) and m.id in names for p in parts for m in ast.walk(p))
        if plain and not used:
            return  # a nested function that uses no size is left alone
        saved = self.axis_names, self.call, self.plain, self.hidden
        self.axis_names, self.hidden = names, self.hidden | bound
        if used:
            self.call, self.plain, self.uses_call = _name(CALL), self.plain or plain, True
        try:
            body()
        finally:
            self.axis_names, self.call, self.plain, self.hidden = saved

    def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
        # A nested function sees the sizes of the call it is defined in, as a closure
        # would: `def score(row): return row.sum(D)`. Its own control flow is left alone.
        node.decorator_list = [self.visit(d) for d in node.decorator_list]  # evaluated outside
        a = node.args
        a.defaults = [self.visit(d) for d in a.defaults]
        a.kw_defaults = [d if d is None else self.visit(d) for d in a.kw_defaults]

        def body() -> None:
            node.body = [self.visit(s) for s in node.body]

        self._nested(node, body, plain=True)
        return node

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_ClassDef(self, node: ast.ClassDef) -> Any:
        return node  # nested classes are left alone

    def visit_Lambda(self, node: ast.Lambda) -> Any:
        if getattr(node, "_expex_annotation", False):
            return node  # `f32[B, T]` in a local annotation: the names stay names
        self._nested(node, lambda: self.generic_visit(node), plain=False)
        return node

    def _comp(self, node: ast.AST) -> Any:
        self._nested(node, lambda: self.generic_visit(node), plain=False)
        return node

    visit_SetComp = visit_DictComp = visit_GeneratorExp = _comp

    def visit_ListComp(self, node: ast.ListComp) -> Any:
        gen = node.generators[0]
        if self.plain or len(node.generators) != 1 or not gen.ifs or gen.is_async or _has_walrus(node):
            return self._comp(node)
        # [f(v) for v in xs if c(v)] -> filter_([(k, f(v)) for v in xs for k in (c(v),) if keep_(k)])
        cond = gen.ifs[0] if len(gen.ifs) == 1 else ast.BoolOp(op=ast.And(), values=gen.ifs)
        pick = ast.comprehension(
            target=_name(KEEP, store=True),
            iter=ast.Tuple(elts=[cond], ctx=ast.Load()),
            ifs=[_call("keep_", _name(KEEP))],
            is_async=0,
        )
        gen.ifs = []
        pairs = ast.ListComp(elt=ast.Tuple(elts=[_name(KEEP), node.elt], ctx=ast.Load()), generators=[gen, pick])
        return ast.copy_location(_call("filter_", self._comp(pairs)), node)

    def visit_Subscript(self, node: ast.Subscript) -> Any:
        index = node.slice
        maybe_mask = isinstance(index, ast.Name) or analysis.is_mask(index)
        self.generic_visit(node)
        if self.plain or not maybe_mask or not isinstance(node.ctx, ast.Load):
            return node
        return ast.copy_location(_call("getitem_", node.value, node.slice), node)  # x[mask], mask traced

    def _with_call(self, call: ast.Call) -> ast.Call:
        if self.call is not None:
            call.args.append(self.call)
        return call

    def _var(self, v: Any) -> Any:
        """A variable's name, unless a nested scope's own variable hides the enclosing one."""
        if isinstance(v, str) and v.split(".")[0] in self.hidden:
            return None
        return v

    def visit_AnnAssign(self, node: ast.AnnAssign) -> Any:
        if node.value is not None:
            node.value = self.visit(node.value)
        return node

    def visit_Name(self, node: ast.Name) -> Any:
        if isinstance(node.ctx, ast.Load) and node.id in self.axis_names:
            self.named += 1
            return ast.copy_location(self._with_call(_call("size_", node)), node)  # `T` as a value: its size
        return node

    def _by_name(self, f: ast.expr) -> str | None:
        """``"einsum"`` / ``"rearrange"`` if ``f`` is expex's, however it was imported."""
        names, modules = self.einsums
        if isinstance(f, ast.Name):
            return names.get(f.id)
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in modules:
            return f.attr if f.attr in ("einsum", "rearrange") else None
        return None

    def visit_Call(self, node: ast.Call) -> Any:
        which = self._by_name(node.func)
        if which and not any(isinstance(a, ast.Starred) for a in node.args):
            # expex.einsum(q, k, to=(B, T, S)): the operands' variable names find their
            # annotations, and the names in `to` stay names
            to = next((k.value for k in node.keywords if k.arg == "to"), None)
            if to is not None and len(node.keywords) == 1:
                self.named += 1
                ops = [self.visit(a) for a in node.args]
                variables: list[ast.expr] = [
                    _constant(self._var(_operand_name(a)) or self._names(a)) for a in node.args
                ]
                if which == "rearrange" and len(ops) == 1:
                    call = _call("rearrange_", ops[0], variables[0], _grouped(to), self.site(node))
                else:
                    call = _call(
                        "einsum_", ast.Tuple(elts=ops, ctx=ast.Load()),
                        ast.Tuple(elts=variables, ctx=ast.Load()), _grouped(to), self.site(node),
                    )  # fmt: skip
                return ast.copy_location(self._with_call(call), node)
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "rearrange"
            and node.args
            and not node.keywords
            and all(self._axis_group(a) for a in node.args)
            and any(isinstance(n, ast.Name) and n.id in self.axis_names for a in node.args for n in ast.walk(a))
        ):
            # x.rearrange(H, T, K): as expex.rearrange(x, to=(H, T, K))
            self.named += 1
            x = node.func.value
            var = _constant(self._var(_operand_name(x)) or self._names(x))
            to = _grouped(ast.Tuple(elts=list(node.args), ctx=ast.Load()))
            call = _call("rearrange_", self.visit(x), var, to, self.site(node))
            return ast.copy_location(self._with_call(call), node)
        if self.axis_names and analysis.named_axes_call(node, self.axis_names):
            # axis positions keep the names; everything else is visited as usual
            method = isinstance(node.func, ast.Attribute) and node.func.attr in axes.AXIS_METHODS
            node.func = self.visit(node.func)
            if not method:
                node.args = [self.visit(a) for a in node.args]
            for k in node.keywords:
                if k.arg not in axes.AXIS_KEYWORDS:
                    k.value = self.visit(k.value)
            return self._named(node)
        self.generic_visit(node)
        if self.plain:
            return node
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "super"
            and not node.args
            and not node.keywords
            and self.first_param
        ):
            # zero-argument super() reads the *current* function's first argument,
            # which is wrong once the call sits inside a generated branch function
            node.args = [_name("__class__"), _name(self.first_param)]
        elif (
            isinstance(node.func, ast.Name)
            and node.func.id in analysis.STAGED_BUILTINS
            and node.func.id in self.builtins_ok
        ):
            # builtins that need a concrete value: staged versions handle traced ones
            node.func = ast.copy_location(_flow_attr(node.func.id + "_"), node.func)
        return node

    def _axis_group(self, e: ast.expr) -> bool:
        """Is ``e`` a name, or a product of names (``H * K``)?"""
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mult):
            return self._axis_group(e.left) and self._axis_group(e.right)
        return isinstance(e.value if isinstance(e, ast.Starred) else e, ast.Name)

    def _names(self, e: ast.expr | None) -> tuple[str, ...] | None:
        """The axis names of an expression, when its syntax says: an einsum or rearrange's ``to``,
        also through ``jnp.where`` and arithmetic (``jnp.where(m, expex.einsum(..., to=X), -inf)``)."""
        operands: list[ast.expr] = []
        e = _same_shape(e) if e is not None else e
        if isinstance(e, ast.Call):
            to = next((k.value for k in e.keywords if k.arg == "to"), None) if self._by_name(e.func) else None
            if isinstance(e.func, ast.Attribute) and e.func.attr in ("einsum_", "rearrange_") and len(e.args) > 2:
                to = e.args[2]  # already rewritten
            if isinstance(e.func, ast.Attribute) and e.func.attr == "rearrange" and e.args and not e.keywords:
                to = ast.Tuple(elts=list(e.args), ctx=ast.Load())  # x.rearrange(H, T, K)
            if to is not None:
                elts = to.elts if isinstance(to, (ast.Tuple, ast.List)) else [to]
                names = tuple(x.id for x in elts if isinstance(x, ast.Name))
                return names if len(names) == len(elts) else None
            if isinstance(e.func, ast.Attribute) and e.func.attr == "where":
                operands = e.args[1:]
        elif isinstance(e, ast.BinOp) and not isinstance(e.op, ast.MatMult):
            operands = [e.left, e.right]
        elif isinstance(e, ast.UnaryOp):
            operands = [e.operand]
        return next((n for o in operands if (n := self._names(o))), None)

    def _named(self, node: ast.Call) -> ast.expr:
        """``x.sum(T)`` -> ``named_(x, "sum", (T,), {}, site, "x")``."""
        self.named += 1
        if isinstance(node.func, ast.Attribute) and node.func.attr in axes.AXIS_METHODS:
            target: ast.expr = node.func.value
            attr: ast.expr = ast.Constant(node.func.attr)
            var = target.id if isinstance(target, ast.Name) else self._names(target)
        else:
            target, attr = node.func, ast.Constant(None)
            first = node.args[0] if node.args else None
            var = first.id if isinstance(first, ast.Name) else self._names(first)
        kwargs = ast.Dict(
            keys=[ast.Constant(k.arg) for k in node.keywords],
            values=[k.value for k in node.keywords],
        )
        args = ast.Tuple(elts=list(node.args), ctx=ast.Load())
        call = _call("named_", target, attr, args, kwargs, self.site(node), _constant(self._var(var)))
        return ast.copy_location(self._with_call(call), node)

    def visit_Compare(self, node: ast.Compare) -> Any:
        # `if T == 6`, `n in (4, 5)`: a size may be symbolic (under the prover), where
        # JAX answers a plain `==` by comparing expressions, False for T == 6 (see ops.cmp_)
        operands = [node.left, *node.comparators]
        sized = (
            len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Eq, ast.NotEq, ast.In, ast.NotIn))
            and not any(isinstance(e, ast.Constant) and type(e.value) is not int for e in operands)
        )
        self.generic_visit(node)
        if self.plain or (len(node.ops) < 2 and not sized) or _has_walrus(node):
            return node
        ops = ast.Tuple(elts=[ast.Constant(type(o).__name__) for o in node.ops], ctx=ast.Load())
        return ast.copy_location(
            _call("cmp_", node.left, ops, *[_thunk(c) for c in node.comparators]), node
        )

    def visit_BoolOp(self, node: ast.BoolOp) -> Any:
        self.generic_visit(node)
        if self.plain or _has_walrus(node):
            return node  # `:=` inside a thunk would bind in the wrong scope
        attr = "and_" if isinstance(node.op, ast.And) else "or_"
        acc = node.values[0]
        for v in node.values[1:]:
            acc = ast.copy_location(_call(attr, _thunk(acc), _thunk(v)), node)
        return acc

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        self.generic_visit(node)
        if isinstance(node.op, ast.Not) and not self.plain:
            return ast.copy_location(_call("not_", node.operand), node)
        return node

    def visit_JoinedStr(self, node: ast.JoinedStr) -> Any:
        fields = [v for v in node.values if isinstance(v, ast.FormattedValue)]
        for v in fields:
            v.value = self.visit(v.value)
        specs = [v.format_spec.values if isinstance(v.format_spec, ast.JoinedStr) else [] for v in fields]
        if self.plain or not fields or not all(isinstance(c, ast.Constant) for spec in specs for c in spec):
            return node
        # f"{loss:.3f}": the pieces and the values apart, so a traced value is formatted when the code runs
        parts: list[ast.expr] = []
        for v in node.values:  # type: ignore
            if isinstance(v, ast.FormattedValue):
                spec = "".join(c.value for c in v.format_spec.values) if v.format_spec else ""  # type: ignore[attr-defined]
                parts.append(ast.Tuple(elts=[ast.Constant(v.conversion), ast.Constant(spec)], ctx=ast.Load()))
            else:
                parts.append(v)
        pieces = ast.Tuple(elts=parts, ctx=ast.Load())
        return ast.copy_location(_call("fstr_", pieces, *[v.value for v in fields]), node)

    def visit_IfExp(self, node: ast.IfExp) -> Any:
        self.generic_visit(node)
        if self.plain or _has_walrus(node):
            return node
        return ast.copy_location(
            _call("ifexp", node.test, _thunk(node.body), _thunk(node.orelse), self.site(node)), node
        )


def _constant(v: str | tuple[str, ...] | None) -> ast.expr:
    """A name, or a tuple of names, as a literal."""
    return ast.Tuple(elts=[ast.Constant(x) for x in v], ctx=ast.Load()) if isinstance(v, tuple) else ast.Constant(v)


_ELEMENTWISE = frozenset(
    "abs negative sign square sqrt exp expm1 log log1p sin cos tanh sigmoid erf floor ceil round clip "
    "relu relu6 gelu silu swish elu selu celu leaky_relu softplus softmax log_softmax stop_gradient".split()
)


def _same_shape(a: ast.expr) -> ast.expr:
    """``a`` without what keeps its shape: ``jnp.tanh(x) / 2`` is shaped as ``x``."""
    while True:
        if isinstance(a, ast.UnaryOp):
            a = a.operand
        elif isinstance(a, ast.BinOp) and not isinstance(a.op, ast.MatMult) and isinstance(a.right, ast.Constant):
            a = a.left
        elif isinstance(a, ast.BinOp) and not isinstance(a.op, ast.MatMult) and isinstance(a.left, ast.Constant):
            a = a.right
        elif (
            isinstance(a, ast.Call)
            and a.args
            and isinstance(a.func, ast.Attribute)
            and a.func.attr in _ELEMENTWISE
            and not isinstance(a.args[0], ast.Starred)
        ):
            a = a.args[0]
        else:
            return a


def _operand_name(a: ast.expr) -> str | None:
    """An einsum operand's name for finding its annotation: ``q``, or ``self.wq`` for a field."""
    a = _same_shape(a)
    if isinstance(a, ast.Name):
        return a.id
    if isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name):
        return f"{a.value.id}.{a.attr}"
    return None
