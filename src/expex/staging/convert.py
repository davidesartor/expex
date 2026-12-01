"""Source conversion: plain ``if`` / ``while`` / ``for`` into staged control flow."""

import ast
import builtins
import copy
import inspect
import textwrap
import types
from typing import Any, Callable, Iterable


from . import analysis, axes, runtime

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


# ------------------------------------------------------------------ analysis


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
    key = ast.Constant(t.attr) if is_attr else _index_expr(t.slice)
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


# ---------------------------------------------------------------- generation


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
    """Give generated code the location of the statement it replaces."""
    for m in ast.walk(new):
        if not hasattr(m, "lineno") and isinstance(m, (ast.stmt, ast.expr)):
            ast.copy_location(m, old)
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
            and node.func.id in ("print", "max", "min", "breakpoint")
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
        for v in node.values:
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


GUARDS = analysis.CATCHES + (ast.With, ast.AsyncWith)
#: methods that change an array or a list in place
INPLACE = ("sort", "fill", "partition", "reverse")
_INDEX_NODES = (ast.Name, ast.Constant, ast.Slice, ast.Tuple, ast.UnaryOp, ast.BinOp, ast.operator, ast.unaryop, ast.expr_context)


def _rebound(s: ast.stmt) -> set[str]:
    """The names ``s`` binds, in-place edits (rewritten as rebinding) apart."""
    if hasattr(s, "_bn_edit"):
        return set()
    if hasattr(s, "_bn_soft"):  # a call: it rebinds its receiver and arguments only if it replaced them
        return analysis.assigned([s]) - {root for root, _ in s._bn_soft}
    blocks = [getattr(s, f, None) for f in ("body", "orelse", "finalbody")]
    blocks += [h.body for h in getattr(s, "handlers", []) or []]
    inner = [m for b in blocks if isinstance(b, list) for m in b if isinstance(m, ast.stmt)]
    if isinstance(s, analysis.SCOPES + (ast.Match,)) or not inner:
        return analysis.assigned([s])
    header = [getattr(s, "target", None), *(i.optional_vars for i in getattr(s, "items", []))]
    names = {n.id for h in header if h is not None for n in ast.walk(h) if isinstance(n, ast.Name)}
    names |= {h.name for h in getattr(s, "handlers", []) or [] if h.name}
    names |= {m.target.id for m in ast.walk(s) if isinstance(m, ast.NamedExpr)}
    return names.union(*(_rebound(m) for m in inner))


def _catches(handler: ast.expr | None, raised: str) -> bool | None:
    """Does ``except handler`` catch the exception class named ``raised``? None if that cannot be told."""
    if handler is None:
        return True
    if not isinstance(handler, ast.Name):
        return None
    if handler.id == raised:
        return True
    a, b = getattr(builtins, handler.id, None), getattr(builtins, raised, None)
    if isinstance(a, type) and isinstance(b, type):
        return issubclass(b, a)
    return None


def _lower_matches(stmts: list[ast.stmt], count: list[int]) -> list[ast.stmt]:
    """``match`` on values (constants, dotted names, ``|``, ``_``, one capture) -> ``if`` / ``elif``."""
    out: list[ast.stmt] = []
    for s in stmts:
        if not isinstance(s, analysis.SCOPES):
            for fld in ("body", "orelse", "finalbody"):
                seq = getattr(s, fld, None)
                if isinstance(seq, list) and seq and isinstance(seq[0], ast.stmt):
                    setattr(s, fld, _lower_matches(seq, count))
            for h in getattr(s, "handlers", []) or []:
                h.body = _lower_matches(h.body, count)
            for c in getattr(s, "cases", []) or []:
                c.body = _lower_matches(c.body, count)
        tests = [_case_test(c) for c in s.cases] if isinstance(s, ast.Match) else [None]
        if any(t is None for t in tests) or _has_walrus(s.subject):  # type: ignore[attr-defined]
            out.append(s)
            continue
        count[0] += 1
        subject = f"__bn_subject_{count[0]}__"
        out.append(_locate(ast.Assign(targets=[_name(subject, store=True)], value=s.subject), s))  # type: ignore[attr-defined]
        chain: list[ast.stmt] = []
        for case, make in reversed(list(zip(s.cases, tests))):  # type: ignore[attr-defined]
            test, bind = make(subject)  # type: ignore[misc]
            if case.guard is not None:
                test = case.guard if test is None else ast.BoolOp(op=ast.And(), values=[test, case.guard])
            body = [*bind, *case.body]
            chain = body if test is None else [ast.copy_location(ast.If(test=test, body=body, orelse=chain), case.body[0])]
        out += [_locate(c, s) if isinstance(c, ast.If) else c for c in chain]
    return out


def _case_test(case: ast.match_case) -> Callable[[str], tuple[ast.expr | None, list[ast.stmt]]] | None:
    """How to test a ``case`` that only compares values: (the test or None if it always matches, bindings)."""
    p = case.pattern

    def value_test(q: ast.pattern, subject: str) -> ast.expr | None:
        if isinstance(q, ast.MatchValue):
            return ast.Compare(left=_name(subject), ops=[ast.Eq()], comparators=[q.value])
        if isinstance(q, ast.MatchSingleton):
            return ast.Compare(left=_name(subject), ops=[ast.Is()], comparators=[ast.Constant(q.value)])
        return None

    if isinstance(p, ast.MatchAs) and p.pattern is None:
        if p.name is not None and case.guard is not None:
            return None  # a capture stays bound when its guard fails
        name = p.name
        bind = lambda subject: [] if name is None else [ast.Assign(targets=[_name(name, store=True)], value=_name(subject))]  # noqa: E731
        return lambda subject: (None, bind(subject))
    options = p.patterns if isinstance(p, ast.MatchOr) else [p]
    if not all(isinstance(q, (ast.MatchValue, ast.MatchSingleton)) for q in options):
        return None

    def test(subject: str) -> tuple[ast.expr | None, list[ast.stmt]]:
        tests = [value_test(q, subject) for q in options]
        return (tests[0] if len(tests) == 1 else ast.BoolOp(op=ast.Or(), values=tests)), []  # type: ignore[arg-type]

    return test


class _Converter:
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
        self.locals = (set(params) | analysis.assigned(fdef.body)) - declared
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
            b for b in ("range", "enumerate", "zip", "reversed", "print", "max", "min", "breakpoint")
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

    def stateful(self, s: ast.stmt, dry: bool = False) -> list[ast.stmt] | None:
        """``y = cell(x)``, ``normalize(x)``: the call, then ``cell`` / ``x`` rebound to what it made of them."""
        call = s.value if isinstance(s, (ast.Expr, ast.Return, ast.Assign, ast.AnnAssign)) else None
        if not isinstance(call, ast.Call) or _has_walrus(s):
            return None
        f = call.func
        chain = [t for t in ast.walk(f) if isinstance(t, ast.Attribute)]
        if any(t.attr == "at" for t in chain) or (isinstance(f, ast.Attribute) and f.attr == "rearrange"):
            return None  # `x.at[i].set(v)` and `x.rearrange(...)` are the array's own
        base = (_path(f) or [f])[0]
        if isinstance(base, ast.Name) and base.id not in self.locals:
            if base.id == FLOW or (isinstance(f, ast.Name) and hasattr(builtins, f.id) and f.id not in self.shadowed):
                return None
        if analysis.named_axes_call(call, self.axis_names):
            return None
        sites: list[tuple[str, Any, list[ast.expr]]] = []
        receiver = self._rooted(f)
        if receiver is not None:
            sites.append((receiver[0], None, receiver[1]))
        if isinstance(s, ast.Expr):  # a call statement: the arguments it edits are the caller's variables
            for i, a in enumerate(call.args):
                if isinstance(a, ast.Starred):
                    break
                if (r := self._rooted(a)) is not None:
                    sites.append((r[0], i, r[1]))
            for k in call.keywords:
                if k.arg is not None and (r := self._rooted(k.value)) is not None:
                    sites.append((r[0], k.arg, r[1]))
        seen: set[str] = set()
        sites = [site for site in sites if not (site[0] in seen or seen.add(site[0]))]  # type: ignore[func-returns-value]
        if not sites or dry:
            return sites or None  # type: ignore[return-value]
        result = self.fresh("res")
        self.locals.add(result)
        roots = [root for root, _, _ in sites]
        specs = ast.Tuple(
            elts=[
                ast.Tuple(
                    elts=[ast.Constant(where), ast.Tuple(elts=[_step(copy.deepcopy(t)) for t in steps], ctx=ast.Load())],
                    ctx=ast.Load(),
                )
                for _, where, steps in sites
            ],
            ctx=ast.Load(),
        )  # fmt: skip
        value = ast.Call(
            func=_flow_attr("io_"), args=[f, _tuple(roots), specs, ast.Constant(None), *call.args], keywords=call.keywords
        )
        new = ast.Assign(targets=[_tuple([*roots, result], store=True)], value=value)
        new._bn_soft = [(root, where is None) for root, where, _ in sites]  # type: ignore[attr-defined]
        new._bn_text = ast.unparse(call)  # type: ignore[attr-defined]
        if isinstance(s, ast.Expr):
            # `xs.append(v)` on a list that is not this function's: still an update in place
            new._bn_mutator = isinstance(f, ast.Attribute) and f.attr in analysis.MUTATORS  # type: ignore[attr-defined]
            return [new]
        s.value = _name(result)
        return [new, s]

    def rewrite_mutations(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        """Every statement that changes a variable rebinds it instead: list operations and in-place
        methods of a local, calls that may replace their receiver or an argument, item and attribute updates."""
        out: list[ast.stmt] = []
        for s in stmts:
            own = self._list_op(s) or self._method(s)
            for part in [own] if own is not None else self.stateful(s) or [s]:
                edits = None if own is not None else self._update_all(part)
                if edits is None and part is s:
                    self._nested(s, self.rewrite_mutations)
                out += [_locate(n, s) for n in ([part] if edits is None else edits)]
        return out

    def find_inout(self, fdef: ast.FunctionDef) -> None:
        """The parameters the body edits (in place, or through a call) and never plainly rebinds."""
        stmts = [m for m in analysis.walk_all(fdef.body) if isinstance(m, ast.stmt)]
        edited = {m._bn_edit[0] for m in stmts if hasattr(m, "_bn_edit")}  # type: ignore[attr-defined]
        edited |= {root for m in stmts for root, _ in getattr(m, "_bn_soft", ())}
        plain: set[str] = set().union(*(_rebound(s) for s in fdef.body))
        positional = [a.arg for a in fdef.args.posonlyargs + fdef.args.args]
        for i, name in enumerate(positional + [a.arg for a in fdef.args.kwonlyargs]):
            if i == 0 and name == "self" and self.method:
                continue  # a method's `self` goes back with the result (see `_return_self`)
            if name in edited and name not in plain | self.captured | self.declared:
                self.inout[name] = i if i < len(positional) else -1

    def _soft(self, body: list[ast.stmt], targets: Iterable[str] = ()) -> list[str]:
        """Variables only calls rebind in a loop body: carried only if a call does replace one."""
        stmts = [m for m in analysis.walk_all(body) if isinstance(m, ast.stmt)]
        soft = {root for m in stmts for root, _ in getattr(m, "_bn_soft", ())}
        hard = {m._bn_edit[0] for m in stmts if hasattr(m, "_bn_edit")}  # type: ignore[attr-defined]
        return sorted(soft - hard - set(targets) - set().union(*(_rebound(s) for s in body)))

    def _lost(self, root: str, receiver: bool, s: ast.stmt, live: set[str]) -> ast.expr:
        """What to tell if the call replaced ``root`` and nothing reads it again, or None."""
        none = ast.Constant(None)
        if root in live | self.captured or (root == "self" and self.method and self.self_mode is not None):
            return none
        if root in self.inout:
            lost: ast.expr = _name(LOST)
        elif root in self.params or (receiver and root not in self.made):
            lost = none
        else:
            return none
        told = [ast.Constant(root), ast.Constant(s._bn_text), self.site(s), lost]  # type: ignore[attr-defined]
        return ast.Tuple(elts=told, ctx=ast.Load())

    def wrap_returns(self, fdef: ast.FunctionDef) -> None:
        """Every ``return`` hands back the replaced ``self`` and the edited parameters with its value."""
        soft = (self.self_mode or "").endswith("?")
        if not soft and not self.inout:
            return
        if not isinstance(fdef.body[-1], ast.Return):
            fdef.body.append(_locate(ast.Return(value=None), fdef.body[-1]))
        names = list(self.inout)
        for r in [m for m in analysis.walk_all(fdef.body) if isinstance(m, ast.Return)]:
            value = r.value or ast.Constant(None)
            if soft:
                value = _call("selfsoft_", _name(SELF0), _name("self"), value, ast.Constant(self.self_mode == "only?"))
            if names:
                index = ast.Tuple(elts=[ast.Constant(self.inout[n]) for n in names], ctx=ast.Load())
                olds = _tuple([f"__bn_in_{n}__" for n in names])
                value = _call("edits_", value, _name(LOST), _strs(names), index, olds, _tuple(names))
            r.value = _locate(ast.Expr(value=value), r).value  # type: ignore[attr-defined]
        start: list[ast.stmt] = []
        if names:
            start.append(ast.Assign(targets=[_name(LOST, store=True)], value=_call("lost_")))
            start += [ast.Assign(targets=[_name(f"__bn_in_{n}__", store=True)], value=_name(n)) for n in names]
        if soft:
            start.append(ast.Assign(targets=[_name(SELF0, store=True)], value=_name("self")))
        fdef.body[:0] = [_locate(s, fdef.body[0]) for s in start]

    def _list_op(self, s: ast.stmt) -> ast.stmt | None:
        """``xs.append(v)`` -> ``xs = append_(xs, v)`` for a local (lets loops collect);
        likewise ``extend``, ``insert``, ``pop`` and ``del xs[i]``."""
        if isinstance(s, ast.Delete):
            t = s.targets[0]
            if len(s.targets) == 1 and isinstance(t, ast.Subscript) and self._local(t.value):
                n = t.value.id  # type: ignore[attr-defined]
                return ast.Assign(targets=[_name(n, store=True)], value=_call("delitem_", _name(n), _index_expr(t.slice)))
            return None
        call = s.value if isinstance(s, (ast.Expr, ast.Assign)) else None
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and self._local(call.func.value)
            and not call.keywords
            and not any(isinstance(a, ast.Starred) for a in call.args)
        ):
            return None
        n, method, args = call.func.value.id, call.func.attr, call.args  # type: ignore[attr-defined]
        if isinstance(s, ast.Expr) and (method, len(args)) in (("append", 1), ("extend", 1), ("insert", 2)):
            return ast.Assign(targets=[_name(n, store=True)], value=_call(method + "_", _name(n), *args))
        if method != "pop" or len(args) > 1:
            return None
        popped = _call("pop_", _name(n), *args)  # (the list, the item)
        if isinstance(s, ast.Expr):
            first = ast.Subscript(value=popped, slice=ast.Constant(0), ctx=ast.Load())
            return ast.Assign(targets=[_name(n, store=True)], value=first)
        if len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
            pair = ast.Tuple(elts=[_name(n, store=True), s.targets[0]], ctx=ast.Store())
            return ast.Assign(targets=[pair], value=popped)
        return None

    def _local(self, e: ast.expr) -> bool:
        return isinstance(e, ast.Name) and e.id in self.locals

    def _update_all(self, s: ast.stmt) -> list[ast.stmt] | None:
        """``x[i] = v``, ``x.a += v`` and the like on a local variable, as assignments to its name."""
        if isinstance(s, ast.Assign) and (len(s.targets) > 1 or isinstance(s.targets[0], (ast.Tuple, ast.List))):
            # `a[i] = b[j] = v`, `a[i], b[j] = v, w`: the value once, then each target in order
            parts = [n for t in s.targets for n in ast.walk(t)]
            if not any(self._updatable(n) for n in parts) or any(isinstance(n, ast.Starred) for n in parts):
                return None
            value = self.fresh("value")
            out: list[ast.stmt] = [ast.Assign(targets=[_name(value, store=True)], value=s.value)]
            for t in s.targets:
                out += self._assign(t, value)
            return out
        new = self._update(s)
        return None if new is None else [new]

    def _method(self, s: ast.stmt) -> ast.stmt | None:
        """``x.sort()`` on a local variable: the new value is bound to its name."""
        call = s.value if isinstance(s, ast.Expr) else None
        if (
            not isinstance(call, ast.Call)
            or _has_walrus(s)
            or any(isinstance(a, ast.Starred) for a in call.args)
            or any(k.arg is None for k in call.keywords)
        ):
            return None
        f = call.func
        if not (isinstance(f, ast.Attribute) and f.attr in INPLACE and self._local(f.value)):
            return None
        n = f.value.id  # type: ignore[attr-defined]
        if n in self.declared:
            return None
        args = [_name(n), ast.Constant(f.attr), *call.args]
        value = ast.Call(func=_flow_attr("method_"), args=args, keywords=call.keywords)
        new = ast.Assign(targets=[_name(n, store=True)], value=value)
        new._bn_edit = (n, ast.unparse(call))  # type: ignore[attr-defined]
        return new

    def _updatable(self, t: ast.AST) -> bool:
        """``x[i]``, ``x.a`` or a longer path such as ``x.a[i].b`` of a local variable ``x``."""
        path = _path(t)
        return path is not None and path[0].id in self.locals

    def _assign(self, target: ast.expr, value: str) -> list[ast.stmt]:
        """``target = value``, with tuples unpacked one element at a time and in-place updates rewritten."""
        if isinstance(target, (ast.Tuple, ast.List)):
            items = [self.fresh("item") for _ in target.elts]
            out: list[ast.stmt] = [ast.Assign(targets=[_tuple(items, store=True)], value=_name(value))]
            for t, item in zip(target.elts, items):
                out += self._assign(t, item)
            return out
        plain = ast.Assign(targets=[target], value=_name(value))
        return [self._update(plain) or plain]

    def _update(self, s: ast.stmt) -> ast.stmt | None:
        if isinstance(s, ast.Assert):
            msg = _thunk(s.msg) if s.msg is not None else ast.Constant(None)
            return ast.Expr(value=_call("assert_", s.test, msg, self.site(s)))
        if isinstance(s, ast.Assign) and len(s.targets) == 1:
            target, op = s.targets[0], None
        elif isinstance(s, ast.AugAssign):
            target, op = s.target, type(s.op).__name__
        else:
            return None
        path = _path(target)
        if path is None or path[0].id not in self.locals:
            return None
        base, steps = path
        # A variable a nested function reads is rebound here, in its own scope, so the
        # function sees the new value as it would the mutated array. (A statement that
        # assigns it is then not moved into a generated helper: see `_blocked`.)
        if base.id in self.declared or _has_walrus(s):
            return None
        if len(steps) > 1:  # x.a[i].b: the steps from x down
            where: ast.expr = ast.Tuple(elts=[_step(t) for t in steps], ctx=ast.Load())
            helper = "setpath_" if op is None else "augpath_"
        elif isinstance(target, ast.Subscript):
            where = _index_expr(target.slice)
            helper = "setitem_" if op is None else "augitem_"
        elif isinstance(target, ast.Attribute):
            where = ast.Constant(target.attr)
            helper = "setattr_" if op is None else "augattr_"
        else:
            return None
        if op is None:  # Python evaluates the value, then the target
            args = [s.value, _name(base.id), where]
        else:  # ... but for `op=` it reads the target first, then evaluates the value
            args = [_name(base.id), where, _thunk(s.value), ast.Constant(op)]
        new = ast.Assign(targets=[_name(base.id, store=True)], value=_call(helper, *args))
        new._bn_edit = (base.id, ast.unparse(target))  # type: ignore[attr-defined]
        return new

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

    def _escape(
        self, stmts: list[ast.stmt], leave: Callable[[ast.stmt], list[ast.stmt] | None], flags: list[str]
    ) -> tuple[list[ast.stmt], bool]:
        """Replace the jumps ``leave`` picks (by statements setting a flag) and skip what follows one."""
        out: list[ast.stmt] = []
        for i, s in enumerate(stmts):
            new = leave(s)
            if new is not None:
                return out + [_locate(n, s) for n in new], True
            out.append(s)
            if not isinstance(s, ast.If):
                continue
            s.body, a = self._escape(s.body, leave, flags)
            s.orelse, b = self._escape(s.orelse, leave, flags)
            if a or b:
                rest, _ = self._escape(stmts[i + 1 :], leave, flags)
                if rest:
                    left: ast.expr = _name(flags[0])
                    if len(flags) > 1:
                        left = ast.BoolOp(op=ast.Or(), values=[_name(f) for f in flags])
                    out.append(_locate(ast.If(test=ast.UnaryOp(op=ast.Not(), operand=left), body=rest, orelse=[]), s))
                return out, True
        return out, False

    def lower_catches(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        """``raise E`` under ``try: ... except E:`` -> a flag, and the handler in a branch on it."""
        out: list[ast.stmt] = []
        for s in stmts:
            self._nested(s, self.lower_catches)
            handlers = getattr(s, "handlers", [])
            if not isinstance(s, ast.Try) or s.orelse or s.finalbody or not analysis.count_via_ifs(s.body, (ast.Raise,)):
                out.append(s)
                continue
            usable = [
                (h.name is None or h.name not in analysis.reads(h.body) | analysis.assigned(h.body))
                and not any(isinstance(m, ast.Raise) and m.exc is None for m in analysis.walk_all(h.body))
                for h in handlers
            ]
            flags = [self.fresh("caught") for _ in handlers]
            used: set[int] = set()

            def leave(m: ast.stmt) -> list[ast.stmt] | None:
                if not isinstance(m, ast.Raise) or m.exc is None or m.cause is not None or _has_walrus(m):
                    return None
                exc = m.exc.func if isinstance(m.exc, ast.Call) else m.exc
                if not isinstance(exc, ast.Name):
                    return None
                for k, h in enumerate(handlers):
                    caught = _catches(h.type, exc.id)
                    if caught is None or (caught and not usable[k]):
                        return None
                    if caught:
                        used.add(k)
                        return [ast.Assign(targets=[_name(flags[k], store=True)], value=ast.Constant(True))]
                return None

            s.body, _ = self._escape(s.body, leave, flags)
            if not used:
                out.append(s)
                continue
            self.locals |= set(flags)
            out += [_locate(ast.Assign(targets=[_name(f, store=True)], value=ast.Constant(False)), s) for f in flags]
            out.append(s)
            for k in sorted(used):
                out.append(_locate(ast.If(test=_name(flags[k]), body=copy.deepcopy(handlers[k].body), orelse=[]), s))
        return out

    def flag_returns(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        """A ``return`` under an ``if`` inside ``try`` / ``with`` -> a flag, and the return after the statement."""
        out: list[ast.stmt] = []
        for s in stmts:
            self._nested(s, self.flag_returns)
            rest = [*getattr(s, "orelse", []), *getattr(s, "finalbody", [])]
            rest += [m for h in getattr(s, "handlers", []) for m in h.body]
            if (
                not isinstance(s, GUARDS)
                or analysis.has_return(rest)
                or not any(isinstance(m, ast.If) and analysis.returns_via_ifs([m]) for m in s.body)
                or analysis.count_via_ifs(s.body, (ast.Return,)) != sum(isinstance(m, ast.Return) for m in analysis.walk_all(s.body))
            ):
                out.append(s)
                continue
            value, flag = self.fresh("result"), self.fresh("returned")
            self.locals |= {value, flag}

            def leave(m: ast.stmt) -> list[ast.stmt] | None:
                if not isinstance(m, ast.Return):
                    return None
                return [
                    ast.Assign(targets=[_name(value, store=True)], value=m.value or ast.Constant(None)),
                    ast.Assign(targets=[_name(flag, store=True)], value=ast.Constant(True)),
                ]

            s.body, _ = self._escape(s.body, leave, [flag])  # type: ignore[attr-defined]
            done = ast.If(test=_name(flag), body=[ast.Return(value=_name(value))], orelse=[])
            out += [_locate(ast.Assign(targets=[_name(flag, store=True)], value=ast.Constant(False)), s), s, _locate(done, s)]
        return out

    def rewrite_raises(self, stmts: list[ast.stmt]) -> None:
        """``raise X`` -> ``raise_(lambda: X)``: raised at once in plain Python, and
        when the compiled code reaches it if it sits in a traced branch."""
        for i, s in enumerate(stmts):
            if isinstance(s, analysis.SCOPES + analysis.CATCHES):
                continue  # a `raise` under `try` stays real: its handler catches it as it runs
            if isinstance(s, ast.Raise) and s.exc is not None and not _has_walrus(s):
                cause = _thunk(s.cause) if s.cause is not None else ast.Constant(None)
                call = _call("raise_", _thunk(s.exc), cause, self.site(s))
                stmts[i] = _locate(ast.Expr(value=call), s)
                continue
            for fld in ("body", "orelse"):
                seq = getattr(s, fld, None)
                if isinstance(seq, list) and seq and isinstance(seq[0], ast.stmt):
                    self.rewrite_raises(seq)
            for c in getattr(s, "cases", []) or []:
                self.rewrite_raises(c.body)

    def rewrite_annotations(self, stmts: list[ast.stmt]) -> int:
        """``h: f32[B, T] = v`` -> ``h = local_(v, lambda: f32[B, T], ...)`` (a checked local)."""
        count = 0
        holder = ast.Module(body=stmts, type_ignores=[])
        for m in [holder, *analysis.walk_all(stmts)]:
            if isinstance(m, analysis.SCOPES):
                continue
            for fld in ("body", "orelse", "finalbody"):
                seq = getattr(m, fld, None)
                if not isinstance(seq, list):
                    continue
                for i, s in enumerate(seq):
                    if analysis.is_local_annotation(s) and s.target.id in self.locals:
                        self.local_names |= analysis.reads([s.annotation])
                        if isinstance(s.annotation, ast.Constant) and isinstance(s.annotation.value, str):  # in quotes
                            try:
                                self.local_names |= analysis.reads([ast.parse(s.annotation.value, mode="eval")])
                            except SyntaxError:
                                pass
                        ann = _thunk(s.annotation)
                        ann._expex_annotation = True  # type: ignore[attr-defined]
                        call = _call(
                            "local_", s.value, ann,
                            ast.Constant(s.target.id), self.site(s), ast.Constant(ast.unparse(s.annotation)),
                        )  # fmt: skip
                        seq[i] = _locate(
                            ast.Assign(targets=[_name(s.target.id, store=True)], value=call), s
                        )
                        count += 1
        return count

    # -- break / continue / return inside loops

    def lower_jumps(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        """Rewrite loops so that they contain no ``break`` / ``continue`` / ``return``."""
        out: list[ast.stmt] = []
        for s in stmts:
            if not isinstance(s, analysis.SCOPES):
                for fld in ("body", "orelse", "finalbody"):
                    seq = getattr(s, fld, None)
                    if isinstance(seq, list) and seq and isinstance(seq[0], ast.stmt):
                        setattr(s, fld, self.lower_jumps(seq))
                for h in getattr(s, "handlers", []) or []:
                    h.body = self.lower_jumps(h.body)
                for c in getattr(s, "cases", []) or []:
                    c.body = self.lower_jumps(c.body)
            new = self._lower_loop(s) if isinstance(s, (ast.For, ast.While)) else None
            out.extend(new if new is not None else [s])
        return out

    def _lower_loop(self, s: ast.For | ast.While) -> list[ast.stmt] | None:
        body = s.body
        jumps = sum(isinstance(m, (ast.Break, ast.Continue)) for m in analysis.walk_all(body, False))
        returns = sum(isinstance(m, ast.Return) for m in analysis.walk_all(body))
        if s.orelse and not analysis.has(body, (ast.Break,), into_loops=False):
            # without a `break` the `else` always follows the loop (a `return` leaves before it)
            orelse, s.orelse = s.orelse, []
            return [*(self._lower_loop(s) or [s]), *orelse]
        if not jumps and not returns:
            return None
        if analysis.count_via_ifs(body) != jumps + returns:
            return None  # a jump inside try/with/match, or in a loop that was left alone
        if analysis.mutates(s) or analysis.has([s], analysis.DECL + (ast.NamedExpr,)):
            return None  # this loop will not be converted, so it keeps its real jumps
        if isinstance(s, ast.For):
            targets = analysis.target_names(s.target)
            if targets is None or set(targets) - self.locals - self.declared:
                return None

        self.n += 1
        brk = f"__bn_break_{self.n}__"
        state = {"break": False, "return": False, "skip": False}
        new_body, _ = self._skip(body, brk, state)
        if state["skip"]:  # reset at the start of every iteration
            self.locals.add(SKIP)
            new_body.insert(0, ast.Assign(targets=[_name(SKIP, store=True)], value=ast.Constant(False)))
        pre: list[ast.stmt] = []
        post: list[ast.stmt] = []
        if state["break"]:
            self.locals.add(brk)
            pre.append(ast.Assign(targets=[_name(brk, store=True)], value=ast.Constant(False)))
            if isinstance(s, ast.For):
                # the loop variable must not advance once the loop has been left
                item = f"__bn_item_{self.n}__"
                self.locals.add(item)
                unpack = ast.Assign(targets=[s.target], value=_name(item))
                guard = ast.If(test=_call("not_", _name(brk)), body=[unpack, *new_body], orelse=[])
                guard._bn_site = "#break guard"  # type: ignore[attr-defined]
                new_body = [guard]
                s.target = _name(item, store=True)
                s._bn_break = brk  # type: ignore[attr-defined]
            else:
                s.test = _call("and_", _thunk(_call("not_", _name(brk))), _thunk(s.test))
        if state["return"]:
            self.uses_return_flag = True
            self.locals |= {RET, RETF}
            leave = ast.If(test=_name(RETF), body=[ast.Return(value=_name(RET))], orelse=[])
            leave._bn_site = "#return"  # type: ignore[attr-defined]
            post.append(leave)
        if s.orelse:  # runs unless the loop was left by `break`
            orelse, s.orelse = s.orelse, []
            if state["break"]:
                unbroken = ast.If(test=_call("not_", _name(brk)), body=orelse, orelse=[])
                unbroken._bn_site = "#else"  # type: ignore[attr-defined]
                orelse = [unbroken]
            post += orelse
        final: list[ast.stmt] = list(new_body) or [ast.Pass()]
        s.body = final
        return [_locate(n, s) for n in [*pre, s, *post]]

    def _skip(
        self, stmts: list[ast.stmt], brk: str, state: dict[str, bool], flagged: bool = False
    ) -> tuple[list[ast.stmt], bool]:
        """Replace the jumps in a loop body; returns the new block and "always jumps"."""
        out: list[ast.stmt] = []

        def set_flag(name: str, at: ast.stmt) -> ast.stmt:
            return _locate(ast.Assign(targets=[_name(name, store=True)], value=ast.Constant(True)), at)

        for i, s in enumerate(stmts):
            if isinstance(s, ast.Continue):
                if flagged:
                    out.append(set_flag(SKIP, s))
                return out, True
            if isinstance(s, (ast.Break, ast.Return)):
                state["break"] = True
                if isinstance(s, ast.Return):
                    state["return"] = True
                    value = s.value or ast.Constant(None)
                    if not _is_ret(value):  # an inner loop's return, passed on: the value is there already
                        out.append(_locate(ast.Assign(targets=[_name(RET, store=True)], value=value), s))
                    out.append(set_flag(RETF, s))
                out.append(set_flag(brk, s))
                if flagged:
                    out.append(set_flag(SKIP, s))
                return out, True
            if isinstance(s, ast.If) and (analysis.count_via_ifs(s.body) or analysis.count_via_ifs(s.orelse)):
                rest = stmts[i + 1 :]
                ja, jb = analysis.always(s.body, analysis.JUMPS), analysis.always(s.orelse, analysis.JUMPS)
                if flagged or not (ja or jb):
                    state["skip"] = True
                    then, _ = self._skip(s.body, brk, state, True)
                    other, _ = self._skip(s.orelse, brk, state, True)
                    out.append(_rebuild_if(s, then, other))
                    if rest:
                        tail, _ = self._skip(rest, brk, state, flagged)
                        guard = ast.If(test=_call("not_", _name(SKIP)), body=tail or [ast.Pass()], orelse=[])
                        guard._bn_site = "#skip guard"  # type: ignore[attr-defined]
                        out.append(_locate(guard, s))
                    return out, False
                # exactly the branches that fall through continue with the rest
                then, a = self._skip(s.body if ja else s.body + rest, brk, state)
                other, b2 = self._skip(s.orelse if jb else s.orelse + rest, brk, state)
                out.append(_rebuild_if(s, then, other))
                return out, a and b2
            out.append(s)
        return out, False

    def lower_returns(self, stmts: list[ast.stmt], flagged: bool = False) -> tuple[list[ast.stmt], bool]:
        """Rewrite early returns inside ``if`` so that the function has a single exit."""
        out: list[ast.stmt] = []
        for i, s in enumerate(stmts):
            if isinstance(s, ast.Return):
                value = s.value or ast.Constant(None)
                if not _is_ret(value):  # `RET = RET` would read it in a traced branch where it is unset
                    out.append(ast.copy_location(ast.Assign(targets=[_name(RET, store=True)], value=value), s))
                if flagged or self.falloff:
                    self.uses_return_flag = True
                    out.append(_locate(ast.Assign(targets=[_name(RETF, store=True)], value=ast.Constant(True)), s))
                return out, True
            if isinstance(s, ast.If) and (analysis.returns_via_ifs(s.body) or analysis.returns_via_ifs(s.orelse)):
                rest = stmts[i + 1 :]
                ja, jb = analysis.always(s.body, (ast.Return,)), analysis.always(s.orelse, (ast.Return,))
                if flagged or not (ja or jb):
                    self.uses_return_flag = True
                    self.locals.add(RETF)
                    then, _ = self.lower_returns(s.body, True)
                    other, _ = self.lower_returns(s.orelse, True)
                    out.append(_rebuild_if(s, then, other))
                    if rest:
                        tail, _ = self.lower_returns(rest, flagged)
                        guard = ast.If(test=_call("not_", _name(RETF)), body=tail or [ast.Pass()], orelse=[])
                        guard._bn_site = "#return guard"  # type: ignore[attr-defined]
                        out.append(_locate(guard, s))
                    return out, False
                then, a = self.lower_returns(s.body if ja else s.body + rest)
                other, b2 = self.lower_returns(s.orelse if jb else s.orelse + rest)
                out.append(_rebuild_if(s, then, other))
                return out, a and b2
            out.append(s)
        return out, False

    # -- statements

    def block(self, stmts: list[ast.stmt], live_out: set[str]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for i, s in enumerate(stmts):
            # live after s: read by the rest before being rewritten, or live at the
            # end of the block and not definitely rewritten by the rest
            reads, definite = analysis.read_before_written(stmts[i + 1 :], set())
            out.extend(self.stmt(s, reads | (live_out - definite) | set(self.shared)))
        return out

    def stmt(self, s: ast.stmt, live: set[str]) -> list[ast.stmt]:
        if isinstance(s, ast.If):
            return self.if_(s, live)
        if isinstance(s, ast.While):
            return self.while_(s, live)
        if isinstance(s, ast.For):
            return self.for_(s, live)
        if isinstance(s, analysis.SCOPES):
            return [s]
        edit = getattr(s, "_bn_edit", None)
        if edit is not None and edit[0] in self.params and edit[0] not in live | self.captured:
            # nothing reads the edited parameter again: an error if the edit made a new object
            # (unless a converted caller takes it: then its variable is rebound)
            assert isinstance(s, ast.Assign)
            told = [ast.Constant(edit[0]), ast.Constant(edit[1]), self.site(s)]
            if edit[0] in self.inout:
                told.append(_name(LOST))
            checked = _call("unused_", _name(edit[0]), s.value, *told)
            return [_locate(ast.Assign(targets=s.targets, value=checked), s)]
        soft = getattr(s, "_bn_soft", None)
        if soft is not None:
            assert isinstance(s, ast.Assign) and isinstance(s.value, ast.Call)
            checks = [self._lost(root, receiver, s, live) for root, receiver in soft]
            if any(isinstance(c, ast.Tuple) for c in checks):
                s.value.args[3] = _locate(ast.Expr(value=ast.Tuple(elts=checks, ctx=ast.Load())), s).value  # type: ignore[attr-defined]
            return [s]
        inner = live | analysis.reads([s])
        outer = self.guarded
        for field in ("body", "orelse", "finalbody"):
            seq = getattr(s, field, None)
            if isinstance(seq, list) and seq and isinstance(seq[0], ast.stmt):
                self.guarded = outer or (field == "body" and isinstance(s, GUARDS))
                setattr(s, field, self.block(seq, inner))
        self.guarded = outer
        for h in getattr(s, "handlers", []):
            h.body = self.block(h.body, inner)
        for c in getattr(s, "cases", []) or []:
            c.body = self.block(c.body, inner)
        return [s]

    def through(self) -> dict[str, type]:
        """The variables helpers made here write through, with how each is declared."""
        return dict.fromkeys(self.locals, ast.Nonlocal) | self.shared if self.guarded else self.shared

    def iterable(self, it: ast.expr) -> ast.expr:
        """``range`` / ``enumerate`` / ``zip`` calls -> their staged versions (nested too)."""
        if (
            isinstance(it, ast.Call)
            and isinstance(it.func, ast.Name)
            and it.func.id in self.builtins_ok
        ):
            args = it.args if it.func.id == "range" else [self.iterable(a) for a in it.args]
            return ast.copy_location(
                ast.Call(func=_flow_attr(it.func.id + "_"), args=args, keywords=it.keywords), it
            )
        return it

    def _blocked(self, s: ast.stmt) -> bool:
        if analysis.mutates(s):
            return True  # in-place updates must happen exactly as written
        return analysis.has([s], analysis.DECL + (ast.NamedExpr, ast.Raise)) or analysis.has_return([s])

    def if_(self, s: ast.If, live: set[str]) -> list[ast.stmt]:
        names = self.variables(analysis.assigned(s.body) | analysis.assigned(s.orelse))
        ok = not self._blocked(s) and not analysis.has_jump(s.body + s.orelse)
        body = self.block(s.body, live)
        orelse = self.block(s.orelse, live)
        if not ok:
            s.body, s.orelse = body, orelse
            return [s]
        self.count += 1
        t, f = self.fresh("true"), self.fresh("false")
        ret = _state(names)
        call = _call("if_", s.test, _name(t), _name(f), _state(names), _strs(names), self.site(s))
        new = [
            _def(t, names, body, ret, shared=self.through()),
            _def(f, names, orelse, copy.deepcopy(ret), shared=self.through()),
            *_bind(names, call),
        ]
        return [_locate(n, s) for n in new]

    def while_(self, s: ast.While, live: set[str]) -> list[ast.stmt]:
        names = self.variables(analysis.assigned(s.body))
        ok = not s.orelse and not self._blocked(s) and not analysis.has_jump(s.body)
        back = analysis.read_before_written(s.body, set())[0] | analysis.reads([s.test]) | analysis.reads(s.orelse)
        soft = self._soft(s.body)
        body = self.block(s.body, live | back)
        if not ok:
            s.body = body
            return [s]
        self.count += 1
        t, b = self.fresh("test"), self.fresh("body")
        call = _call(
            "while_", _name(t), _name(b), _state(names), _strs(names),
            _strs(sorted(set(names) & live)), self.site(s),
        )  # fmt: skip
        if soft:
            call.keywords.append(ast.keyword(arg="soft", value=_strs(soft)))
        new = [
            _def(t, names, [], s.test, shared=self.through()),
            _def(b, names, body, _state(names), shared=self.through()),
            *_bind(names, call),
        ]
        return [_locate(n, s) for n in new]

    def for_(self, s: ast.For, live: set[str]) -> list[ast.stmt]:
        targets = analysis.target_names(s.target)
        ok = (
            targets is not None
            and not s.orelse
            and not self._blocked(s)
            and not analysis.has_jump(s.body)
            and not set(targets) - self.locals - self.declared
        )
        rbw, definite = analysis.read_before_written(s.body, set(targets or ()))
        if not ok:
            s.body = self.block(s.body, live | rbw | analysis.reads(s.orelse))
            return [s]
        assert targets is not None
        names = self.variables(analysis.assigned(s.body) | set(targets))
        nameset = set(names)
        # Carried from one iteration to the next: read before being written, or
        # only conditionally written and needed after the loop.
        carried = (rbw | ((nameset - definite) & live)) & nameset
        soft = self._soft(s.body, targets)
        body = self.block(s.body, live | rbw)
        self.count += 1
        b, item = self.fresh("body"), "__bn_item__"
        unpack = ast.Assign(targets=[s.target], value=_name(item))
        it = self.iterable(s.iter)
        call = _call(
            "for_", it, _name(b), _state(names), _strs(names),
            _strs(sorted(carried)), _strs(sorted(nameset & live)), self.site(s),
            ast.Constant(getattr(s, "_bn_break", None)),
        )  # fmt: skip
        if soft:
            call.keywords.append(ast.keyword(arg="soft", value=_strs(soft)))
        new = [_def(b, [item, *names], [unpack, *body], _state(names), names, self.through()), *_bind(names, call)]
        return [_locate(n, s) for n in new]


# ----------------------------------------------------------------- top level


def _is_method(fdef: ast.FunctionDef, raw: Any) -> bool:
    params = fdef.args.posonlyargs + fdef.args.args
    return bool(params) and params[0].arg == "self" and "." in raw.__qualname__.replace(".<locals>.", "")


def _assigns_self(fdef: ast.FunctionDef) -> bool:
    """Does the body assign into ``self`` (``self.a = v``, ``self.a[i] += v``)?"""
    nodes = analysis.walk_all(fdef.body)
    edits = [n for n in nodes if isinstance(n, (ast.Subscript, ast.Attribute)) and isinstance(n.ctx, ast.Store)]
    return any(isinstance(p := (_path(n) or [None])[0], ast.Name) and p.id == "self" for n in edits)


def _return_self(fdef: ast.FunctionDef, raw: Any, hard: bool) -> str | None:
    """A method that assigns into ``self`` and does not return it: every ``return`` gives the new ``self`` too.

    "only?" / "pair?": only its calls may replace ``self``; the returns are wrapped at the end (``wrap_returns``)."""
    if not _is_method(fdef, raw):
        return None
    if fdef.name.startswith("__") and fdef.name != "__call__":
        return None  # `__init__` and the like return what Python expects of them
    nodes = list(analysis.walk_all(fdef.body))

    def is_self(e: ast.AST | None) -> bool:
        return isinstance(e, ast.Name) and e.id == "self"

    if not hard and not any(root == "self" for n in nodes for root, _ in getattr(n, "_bn_soft", ())):
        return None
    returns = [n for n in nodes if isinstance(n, ast.Return)]
    if any(is_self(e) for r in returns for e in [r.value, *getattr(r.value, "elts", [])]):
        return None  # returned as written
    nothing = all(r.value is None or (isinstance(r.value, ast.Constant) and r.value.value is None) for r in returns)
    if not hard:
        return "only?" if nothing else "pair?"
    if analysis.may_fall_off(fdef.body):
        returns.append(_locate(ast.Return(value=None), fdef.body[-1]))  # type: ignore[arg-type]
        fdef.body.append(returns[-1])
    for r in returns:
        value = [] if nothing else [r.value or ast.Constant(None)]
        r.value = _locate(ast.Expr(value=_call("self_", _name("self"), *value)), r).value  # type: ignore[attr-defined]
    return "only" if nothing else "pair"


def _is_ret(e: ast.expr) -> bool:
    """``__bn_ret__`` itself: a return passed on from a loop, whose value is already stored."""
    return isinstance(e, ast.Name) and e.id == RET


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


def convert(raw: Callable[..., Any]) -> Callable[..., Any]:
    """Return a control-flow-converted copy of ``raw``, or raise :class:`NotConverted`."""
    if not isinstance(raw, types.FunctionType):
        raise NotConverted("not a plain Python function")
    if hasattr(raw, "__wrapped__"):
        raise NotConverted("wraps another function (its source is the inner function's)")
    code = raw.__code__
    if code.co_flags & (inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR | inspect.CO_GENERATOR):
        raise NotConverted("generators and async functions are not converted")
    try:
        src = textwrap.dedent(inspect.getsource(raw))
        tree = ast.parse(src)
    except (OSError, TypeError, SyntaxError, IndentationError) as e:
        raise NotConverted(f"source not available ({type(e).__name__})") from None
    fdef = tree.body[0] if tree.body else None
    if not isinstance(fdef, ast.FunctionDef) or fdef.name != raw.__name__:
        raise NotConverted("could not locate the function definition in its source")
    names = analysis.axis_names(raw, fdef)  # size names, used as sizes or axes
    masks = analysis.mask_names(fdef.body) | {a.arg for a in ast.walk(fdef.args) if isinstance(a, ast.arg)}
    probe = _Converter(fdef, code.co_filename, set(getattr(raw, "__globals__", {})) | set(code.co_freevars))
    probe.axis_names = names
    if not any(
        (isinstance(m, ast.stmt) and probe.stateful(m, dry=True))
        or isinstance(m, analysis.INTERESTING + (ast.Match,))
        or (isinstance(m, ast.UnaryOp) and isinstance(m.op, ast.Not))
        or (isinstance(m, ast.Compare) and len(m.ops) > 1)  # a chained comparison
        or analysis.is_local_annotation(m)
        or analysis.is_rewritable(m)
        or (isinstance(m, ast.Name) and m.id in names)
        or (isinstance(m, ast.Subscript) and isinstance(m.slice, ast.Name) and m.slice.id in masks)
        for m in analysis.walk_all(fdef.body)
    ) and not analysis.size_asserts(fdef, names, {}, []) and not any(
        isinstance(m, ast.Name) and m.id in names for s in fdef.body for m in ast.walk(s)
    ):  # a size used in a nested function
        raise NotConverted("no control flow to convert")
    if "." in raw.__qualname__.replace(".<locals>.", "") and analysis.MANGLED.search(src):
        raise NotConverted("uses private (name-mangled) attributes")

    conv, n_locals = _rewrite(tree, fdef, raw)

    # Re-create the function: same globals, defaults and closure cells, new code.
    fdef.decorator_list = []
    fdef.returns = None
    fdef.type_params = []
    a = fdef.args
    for arg in a.posonlyargs + a.args + a.kwonlyargs + [x for x in (a.vararg, a.kwarg) if x]:
        arg.annotation = None
    a.defaults = [ast.Constant(None) for _ in a.defaults]
    a.kw_defaults = [None if d is None else ast.Constant(None) for d in a.kw_defaults]
    orig_name = fdef.name
    fdef.name = "__bn_fn__"
    cells = dict(zip(code.co_freevars, raw.__closure__ or ()))
    if n_locals:  # local annotations may name the function's type parameters
        for tp in getattr(raw, "__type_params__", ()):
            cells.setdefault(tp.__name__, types.CellType(tp))
    for name, dim in getattr(raw, "__expex_fixed__", {}).items():  # @fn(Rows=6): Rows in the body
        cells.setdefault(name, types.CellType(dim))
    pre: list[ast.stmt] = [
        ast.Assign(targets=[_name(v, store=True)], value=ast.Constant(None)) for v in cells
    ]
    factory = ast.FunctionDef(
        name="__bn_factory__",
        args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[*pre, fdef, ast.Return(value=_name(fdef.name))],
        decorator_list=[],
        type_params=[],
    )
    module = ast.Module(body=[factory], type_ignores=[])
    ast.fix_missing_locations(module)
    try:
        compiled = compile(module, code.co_filename, "exec")
    except (SyntaxError, ValueError) as e:
        raise NotConverted(f"generated code did not compile ({e})") from None
    fcode = next(c for c in compiled.co_consts if isinstance(c, types.CodeType))
    inner = next(
        c for c in fcode.co_consts if isinstance(c, types.CodeType) and c.co_name == fdef.name
    )
    try:
        closure = tuple(cells[v] for v in inner.co_freevars)
    except KeyError as e:
        raise NotConverted(f"free variable {e} could not be resolved") from None
    raw.__globals__.setdefault(FLOW, runtime)
    inner = _renamed(inner.replace(co_name=orig_name, co_qualname=raw.__qualname__),
                     f"{factory.name}.<locals>.{fdef.name}", raw.__qualname__)  # fmt: skip
    new = types.FunctionType(inner, raw.__globals__, raw.__name__, raw.__defaults__, closure or None)
    new.__kwdefaults__ = raw.__kwdefaults__
    new.__qualname__ = raw.__qualname__
    new.__module__ = raw.__module__
    new.__doc__ = raw.__doc__
    new.__dict__.update(raw.__dict__)
    new.__expex_converted__ = conv.count  # type: ignore[attr-defined]
    new.__expex_locals__ = n_locals  # type: ignore[attr-defined]
    new.__expex_sizes__ = conv.sizes  # type: ignore[attr-defined]
    new.__expex_where__ = conv.lifted  # type: ignore[attr-defined]
    new.__expex_defs__ = conv.defs  # type: ignore[attr-defined]
    new.__expex_local_names__ = conv.local_names  # type: ignore[attr-defined]
    new.__expex_self__ = conv.self_mode  # type: ignore[attr-defined]
    new.__expex_inout__ = bool(conv.inout)  # type: ignore[attr-defined]
    return new


def _renamed(code: types.CodeType, old: str, new: str) -> types.CodeType:
    """``code`` with the generated functions inside it named after the user's function."""
    consts = tuple(
        _renamed(c.replace(co_qualname=new + c.co_qualname[len(old):]) if c.co_qualname.startswith(old) else c, old, new)
        if isinstance(c, types.CodeType) else c
        for c in code.co_consts
    )  # fmt: skip
    changed = any(a is not b for a, b in zip(consts, code.co_consts))  # code objects compare equal renamed
    return code.replace(co_consts=consts) if changed else code


def _rewrite(tree: ast.Module, fdef: ast.FunctionDef, raw: Any) -> tuple[_Converter, int]:
    """Rewrite ``fdef`` (parsed from ``raw``'s source) in place; the shared pipeline."""
    code = raw.__code__
    ast.increment_lineno(tree, code.co_firstlineno - 1)
    defs: dict[str, str] = {}
    def_stmts: list[ast.Assign] = []
    lifted = analysis.size_asserts(fdef, analysis.axis_names(raw, fdef), defs, def_stmts)
    # `H, K = heads, D // heads` defines sizes: H and K become size names, whose
    # value in the body is computed like any size of the call
    for s in def_stmts:
        names = [n.id for n in ast.walk(s.targets[0]) if isinstance(n, ast.Name)]
        new = [
            _locate(ast.Assign(targets=[_name(n, store=True)], value=_call("dim_", ast.Constant(n))), s)
            for n in names
        ]
        i = fdef.body.index(s)
        fdef.body[i : i + 1] = new
    # An assert that became a constraint is checked before the body runs (or
    # after, if it involves the result): the body skips it then.
    for i, (stmt, _) in enumerate(lifted):
        guard = ast.If(
            test=ast.UnaryOp(op=ast.Not(), operand=_call("lifted_", ast.Constant(i))),
            body=[stmt], orelse=[],
        )  # fmt: skip
        fdef.body[fdef.body.index(stmt)] = _locate(guard, stmt)
    fdef.body = _lower_matches(fdef.body, [0])
    conv = _Converter(fdef, code.co_filename, set(getattr(raw, "__globals__", {})) | set(code.co_freevars))
    conv.axis_names = analysis.axis_names(raw, fdef)
    conv.method = _is_method(fdef, raw)
    assigns_self = _assigns_self(fdef)
    fdef.body = conv.rewrite_mutations(fdef.body)
    conv.self_mode = _return_self(fdef, raw, assigns_self)
    falloff = analysis.may_fall_off(fdef.body)  # before `raise` is rewritten
    fdef.body = conv.lower_catches(fdef.body)
    fdef.body = conv.flag_returns(fdef.body)
    conv.find_inout(fdef)
    conv.rewrite_raises(fdef.body)
    n_locals = conv.rewrite_annotations(fdef.body)
    exprs = _Exprs(
        conv.site, conv.first_param, conv.builtins_ok, (analysis.axis_names(raw, fdef) - conv.locals) | set(defs),
        analysis.einsum_spellings(raw),
    )
    fdef.body = [exprs.visit(s) for s in fdef.body]
    if exprs.uses_call:  # nested functions see the sizes of the call they are defined in
        fdef.body.insert(0, _locate(ast.Assign(targets=[_name(CALL, store=True)], value=_call("call_")), fdef.body[0]))
    n_locals += exprs.named  # axes by name need the call's sizes, as checked locals do
    conv.sizes = exprs.named
    conv.lifted = [srcs for _, srcs in lifted]
    conv.defs = defs
    fdef.body = conv.lower_jumps(fdef.body)
    if any(
        isinstance(s, ast.If) and (analysis.returns_via_ifs(s.body) or analysis.returns_via_ifs(s.orelse))
        for s in fdef.body
    ):
        conv.falloff = falloff
        if falloff:  # whether a value was returned: a traced answer cannot be None or a value
            conv.uses_return_flag = True
            conv.locals.add(RETF)
        body, _ = conv.lower_returns(fdef.body)
        # a path that falls off the end leaves the variable unset: that is `None`
        args = [_thunk(_name(RET))] + ([_name(RETF)] if falloff else [])
        body.append(ast.Return(value=_call("ret_", *args)))
        fdef.body = body
        conv.locals.add(RET)
    if conv.uses_return_flag:
        fdef.body.insert(0, ast.Assign(targets=[_name(RETF, store=True)], value=ast.Constant(False)))
    fdef.body = conv.block(fdef.body, set())
    conv.wrap_returns(fdef)
    return conv, n_locals


def source(raw: Callable[..., Any]) -> str:
    """The converted source of ``raw`` (for inspection)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(raw)))
    fdef = tree.body[0]
    assert isinstance(fdef, ast.FunctionDef)
    _rewrite(tree, fdef, raw)
    fdef.decorator_list = []
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)
