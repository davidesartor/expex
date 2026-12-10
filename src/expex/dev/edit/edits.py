"""The source edits behind each proposal, and the live checks of what fits where."""

import ast
import dataclasses
import itertools
import keyword
import re
from typing import Any

from ...porting.source import offset
from .graph import _ESCAPES, Field, Graph, Node
from .sizes import Fit, _eval_dim, _fit, _out_type, _same_type, _short_dtype
from .source import Refused, _docstring, _fn_of, _resolve, _snake
from .version import Entry, Version
from .worker import Worker


class _Fits:
    """The live checks: does a palette entry or a value fit a slot, from the types a version recorded."""

    target: str
    worker: Worker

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
        args = f.args
        if f.elem is not None:  # list[Block[D, F]]: Block's are D, F
            inner = ast.parse(f.args[0], mode="eval").body if f.args else None
            sub = inner.slice if isinstance(inner, ast.Subscript) else None
            args = [ast.unparse(a) for a in (sub.elts if isinstance(sub, ast.Tuple) else [sub] if sub else [])]
        for name, arg in zip(e.tparams, args):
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
        if e.kind == "struct" and e.obj is v.struct():
            raise Refused(f"{e.ref} cannot hold a field of its own class")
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

        from ...core.modules import build

        given = {k: int(x) for k, x in env.items() if k in e.tparams}
        mine = v.module is not None and e.module == v.module.__name__
        key = (e.id, v.key(e.ref) if mine else f"{e.module}:{v.stamp}", tuple(sorted(given.items())))
        cache = self.worker.buildable
        if key not in cache:
            try:
                if not dataclasses.fields(e.obj):  # kept as a plain dataclass: a parent's key does not build it
                    raise Refused(f"{e.ref} has no fields, so nothing to build from a key.")
                jax.eval_shape(lambda k: build(e.obj, k, **given), jr.key(0))
                cache[key] = None
            except BaseException as x:
                msg = str(x).splitlines()[0] if str(x) else type(x).__name__
                cache[key] = (f"a new field of {e.ref} would be built from the key with the others, but {e.ref}.build(key, ...) "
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
        from ...core.annotations.types import Dim

        o = getattr(v.module, name, None)
        return isinstance(o, type) and issubclass(o, Dim)

    def _swap_fit(self, v: Version, e: Entry, n: Node) -> tuple[Fit, str | None]:
        g = v.graph
        if not n.editable:
            raise Refused(n.why)
        if g.list_call(n):
            raise Refused(f"{n.label} is one element of the list self.{n.field}: a list of modules is swapped in the source")
        if n.kind == "call" and e.kind != "struct":
            raise Refused(f"{n.label} is a module field; swap it for another module (a struct), not the function {e.ref}")
        if n.kind == "fn" and (e.kind != "fn" or n.cls and n.cls.startswith((g.self_name or "\0") + ".")):
            raise Refused("only a call of an @fn function can be swapped for another function")
        if e.kind == "struct" and e.obj is v.struct():
            raise Refused(f"{e.ref} cannot hold a field of its own class")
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
            return Fit("same", "already connected here" + (" (on the first iteration; later ones get the value the loop "
                                                             "carries)" if s.carried else ""))  # fmt: skip
        if src.order > target.order:
            return Fit("bad", f"{src.label} is computed after {target.label}: wiring it there would use it before it exists")
        if not target.editable:
            return Fit("bad", target.why)
        if not src.editable and src.kind not in ("in", "param"):
            return Fit("bad", src.why)
        if not g.inside(src) <= g.inside(target):
            return Fit("bad", _ESCAPES.format(src=src.label, tgt=target.label))
        if target.kind == "call":
            f = g.fields.get(target.field or "")
            e = next((x for x in v.palette if f and x.ref == (f.elem or f.head)), None)
            if f is not None and e is not None and len(e.inputs) == len(target.slots) == 1:
                pname, spec = e.inputs[0]
                what = f"{target.label} ({target.field}: {f.ann})" if f.elem else f"{target.field}: {f.ann}"
                return _fit(e.fn, pname, spec, src.type, v.sizes, self._bound(v, f, e), what)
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
        at = offset(lines, (last.end_lineno or last.lineno) + 1, 0) if last is not None else 0
        return head, [(at, at, f"from {e.module} import {head}\n")]


class _Edits(_Fits):
    """The source edits of each operation, as lists of ``(start, end, text)`` replacements."""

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
        if anchor is None and g.fields:  # the last field without a default (the modules), else the last field
            plain = [f.stmt for f in g.fields.values() if f.stmt.value is None]
            anchor = (plain or [f.stmt for f in g.fields.values()])[-1]
        if anchor is not None:
            at = offset(g.lines, (anchor.end_lineno or anchor.lineno) + 1, 0)
            indent = g.lines[anchor.lineno - 1][: anchor.col_offset]
            return at, at, f"{indent}{name}: {ann}\n"
        first = g.cls.body[0]
        line = min([first.lineno] + [d.lineno for d in getattr(first, "decorator_list", [])])
        at = offset(g.lines, line, 0)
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
        loop = g.regions[g.nodes[s.node].region] if g.nodes[s.node].region >= 0 else None
        if e.kind == "struct":
            assert ann is not None
            name = self._field_name(g, e.ref, want)
            edits.append((a, b, f"{g.self_name}.{name}({inner})"))
            src = g.nodes[u]
            edits.append(self._field_line(g, name, ann, [src.field if src.kind == "call" and not g.list_call(src) else None]))
            what = f"insert {name}: {ann} between {src.label} and {g.nodes[s.node].label}"
            notes.append(f"{name} is built from the key like the other modules ({e.ref}.build(key, ...) needs no default)")
            if loop is not None:
                notes.append(f"inside the loop: self.{name} runs on every iteration, and is one module shared by all of "
                             f"them (its parameters are not per iteration)")  # fmt: skip
        else:
            edits.append((a, b, f"{ref_text}({inner})"))
            what = f"insert {e.ref} between {g.nodes[u].label} and {g.nodes[s.node].label}"
            if loop is not None:
                notes.append(f"inside the loop: {e.ref} runs on every iteration")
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
        if g.list_call(n):
            raise Refused(f"{n.label} is what the loop over self.{n.field} runs: without it the loop does nothing. "
                          f"Remove the loop in the source")  # fmt: skip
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
                fa = offset(g.lines, st.lineno, 0)
                fb = offset(g.lines, (st.end_lineno or st.lineno) + 1, 0)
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
        at = offset(g.lines, st.lineno, 0)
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
        short = g.src(n.expr.func) if g.list_call(n) and isinstance(n.expr, ast.Call) else n.field or n.label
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
            end = offset(g.lines, x.end_lineno, x.end_col_offset)  # type: ignore[arg-type]
            edits.append((end - len(old), end, new))
        return edits, f"rename {old} to {new} ({len(edits) - 1} uses)", self._outside_refs(g, old)

    def _rewire(self, v: Version, u: str, slot: str) -> tuple[list[tuple[int, int, str]], str, list[str]]:
        g = v.graph
        if u not in g.nodes or slot not in g.slots:
            raise Refused("no such block or input: the graph changed, reload")
        fit = self._wire_fit(v, u, slot)
        if fit.status in ("bad", "same"):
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
        """A name for ``src``'s value that ``tgt``'s statement can read, adding the assignment that makes one if needed.

        ``tgt`` may be inside a loop that ``src`` is outside of: then a name the loop assigns is the loop's carry, not
        ``src``'s value, so the value gets a name of its own first."""
        assert tgt.stmt is not None
        if src.kind == "param":
            return f"{g.self_name}.{src.label}"
        chain = g.chain(tgt.stmt)  # tgt's statement, then the loops around it
        if src.kind == "in":
            block, spos = g.func.body, -1
        else:
            assert src.stmt is not None
            block, spos = g.where[id(src.stmt)]
        level = next((k for k, (b, _) in enumerate(chain) if b is block), None)
        if level is None:
            raise Refused(_ESCAPES.format(src=src.label, tgt=tgt.label))
        apos = chain[level][1]  # the statement of `block` that holds tgt (a loop, if level > 0)

        def rebound(name: str) -> bool:  # assigned between src and tgt, or anywhere in a loop around tgt
            between = block[spos + 1 : apos] + ([block[apos]] if level else [])
            return any(isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store) and t.id == name
                       for st in between for t in ast.walk(st))  # fmt: skip

        if src.kind == "in":
            if not rebound(src.label):
                return src.label
            body = g.func.body
            name = self._hoist_name(g, f"{src.label}0")
            edits.append(self._before(g, body[0] if not _docstring(body[0]) else body[1], f"{name} = {src.label}"))
            return name
        assert src.stmt is not None and src.expr is not None
        st = src.stmt
        if isinstance(st, (ast.Assign, ast.AnnAssign)) and (st.value is src.expr) and isinstance(
            st.targets[0] if isinstance(st, ast.Assign) else st.target, ast.Name
        ):
            name = (st.targets[0] if isinstance(st, ast.Assign) else st.target).id  # type: ignore[union-attr,attr-defined]
            if not rebound(name) and st is not tgt.stmt:
                return name
            fresh = self._hoist_name(g, f"{name}_")
            at = offset(g.lines, (st.end_lineno or st.lineno) + 1, 0)
            edits.append((at, at, " " * st.col_offset + f"{fresh} = {name}\n"))
            return fresh
        fresh = self._hoist_name(g)
        a, b = g.span(src.expr)
        edits.append(self._before(g, st, f"{fresh} = {g.src(src.expr)}"))
        edits.append((a, b, fresh))
        return fresh

    # -- the page
