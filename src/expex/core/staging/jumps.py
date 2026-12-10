"""Jump pass: ``return`` / ``break`` / ``continue`` / ``raise`` into flags and guards."""

import ast
import builtins
import copy
from typing import Callable

from . import analysis
from .syntax import (
    LOST,
    RET,
    RETF,
    SELF0,
    SKIP,
    _Pass,
    _call,
    _has_walrus,
    _locate,
    _name,
    _rebuild_if,
    _strs,
    _thunk,
    _tuple,
)

GUARDS = analysis.CATCHES + (ast.With, ast.AsyncWith)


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


class _Jumps(_Pass):
    """Jumps rewritten as flags that guard the rest of the block."""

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


def _is_ret(e: ast.expr) -> bool:
    """``__bn_ret__`` itself: a return passed on from a loop, whose value is already stored."""
    return isinstance(e, ast.Name) and e.id == RET
