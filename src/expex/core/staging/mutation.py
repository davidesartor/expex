"""Mutation pass: item, attribute and list updates into rebinding assignments."""

import ast
import builtins
import copy
from typing import Any, Iterable

from . import analysis
from .syntax import (
    FLOW,
    LOST,
    _Pass,
    _call,
    _flow_attr,
    _has_walrus,
    _index_expr,
    _locate,
    _name,
    _path,
    _step,
    _thunk,
    _tuple,
)

#: methods that change an array or a list in place
INPLACE = ("sort", "fill", "partition", "reverse")


def _rebound(s: ast.stmt) -> set[str]:
    """The names ``s`` binds, in-place edits (rewritten as rebinding) apart."""
    if hasattr(s, "_bn_edit"):
        return set()
    if hasattr(s, "_bn_soft"):  # a call: it rebinds its receiver and arguments only if it replaced them
        return analysis.assigned([s]) - {root for root, _ in s._bn_soft}  # type: ignore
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


class _Mutation(_Pass):
    """Mutations of locals rewritten as rebinding."""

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
        s.value = _name(result)  # type: ignore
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
        if len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):  # type: ignore
            pair = ast.Tuple(elts=[_name(n, store=True), s.targets[0]], ctx=ast.Store())  # type: ignore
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
