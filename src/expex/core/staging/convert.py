"""Source conversion: plain ``if`` / ``while`` / ``for`` into staged control flow."""

import ast
import copy
import inspect
import textwrap
import types
from typing import Any, Callable

from . import analysis, runtime
from .exprs import _Exprs
from .jumps import GUARDS, _Jumps
from .mutation import _Mutation
from .syntax import (
    CALL,
    FLOW,
    LOST,
    NotConverted,
    RET,
    RETF,
    _bind,
    _call,
    _def,
    _flow_attr,
    _has_walrus,
    _locate,
    _name,
    _path,
    _state,
    _strs,
    _thunk,
)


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
        return lambda subject: (None, bind(subject))  # type: ignore
    options = p.patterns if isinstance(p, ast.MatchOr) else [p]
    if not all(isinstance(q, (ast.MatchValue, ast.MatchSingleton)) for q in options):
        return None

    def test(subject: str) -> tuple[ast.expr | None, list[ast.stmt]]:
        tests = [value_test(q, subject) for q in options]
        return (tests[0] if len(tests) == 1 else ast.BoolOp(op=ast.Or(), values=tests)), []  # type: ignore[arg-type]

    return test


class _Converter(_Mutation, _Jumps):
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
