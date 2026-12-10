"""One version of the file: imported as a temporary module, traced for types, proved, costed; and the palette."""

import ast
import dataclasses
import inspect
import re
import sys
import time
import types
from pathlib import Path
from typing import Any

from ...porting.source import offset
from ..loading import unload_file
from .graph import Graph
from .sizes import Sizes, _parse_type
from .source import _fn_of, _hash, _is_struct, _wrap
from .worker import Worker, _load, _unit_keys


_PROBE = "_expex_probe"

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
    from ...core.annotations.spec import ArraySpec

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


class Version:
    """One text of the file: imported as a temporary module, traced for types, proved, costed.

    With a :class:`Worker`, what does not depend on the edit comes from its caches: a function is proved again only
    if its definition, or one it uses, changed (see :func:`_unit_keys`), and the target's types and cost only if
    the target's did."""

    def __init__(self, path: Path, text: str, target: str, sizes: dict[str, int], full: bool = True,
                 worker: "Worker | None" = None, stamp: str = ""):  # fmt: skip
        self.path, self.text, self.target = path, text, target
        self.hash = _hash(text)[:16]
        self.worker = worker or Worker(start=False)
        self.stamp = stamp  # of the local modules the file imports
        self.keys = _unit_keys(text, stamp)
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

    def key(self, name: str) -> str | None:
        """The cache key of a top-level name (``Block``, or ``Block.__call__``'s ``Block``); None: not cacheable."""
        return self.keys.get(name.split(".")[0])

    def obj(self) -> Any:
        assert self.module is not None
        cls, _, meth = self.target.partition(".")
        o = getattr(self.module, cls)
        return getattr(o, meth or "__call__") if _is_struct(o) else o

    def struct(self) -> Any:
        o = getattr(self.module, self.target.split(".")[0], None)
        return o if _is_struct(o) else None

    def _types(self) -> None:
        """Every node's and slot's type, from a trace of a copy with probes on them (or the worker's, if the target
        and what it uses read the same as when it was traced: the ids of nodes and slots follow from the code)."""
        g = self.graph
        k = self.key(self.target)
        hit = self.worker.types.get((self.target, k)) if k else None
        seen, self.types_error = hit if hit is not None else self._trace()
        if k and hit is None:
            self.worker.types[(self.target, k)] = (seen, self.types_error)
        for n in g.nodes.values():
            if n.kind != "param":  # a parameter's type is its field's
                n.type = seen.get(f"p:{n.label}") if n.kind == "in" else seen.get(n.id)
        for s in g.slots.values():
            s.type = seen.get(s.id)
        for n in g.nodes.values():
            if n.kind == "out" and n.slots:
                n.type = g.slots[n.slots[0]].type

    def _trace(self) -> tuple[dict[str, str | None], str | None]:
        from ...tools import trace as _trace
        from ...tools.diagram.model import brief  # symbolic sizes print as their names: f32[T, D]

        g = self.graph
        wraps: list[tuple[int, int, str, str]] = []
        for n in g.nodes.values():
            if n.kind in ("call", "fn", "op") and n.expr is not None:
                a, b = g.span(n.expr)
                wraps.append((a, b, f"{_PROBE}({n.id!r}, (", "))"))
        for s in g.slots.values():
            a, b = g.span(s.expr)
            wraps.append((a, b, f"{_PROBE}({s.id!r}, (", "))"))
        text = _wrap(self.text, wraps)
        # after the docstring and leading asserts, which expex reads as the signature's constraints
        body = g.func.body
        k = 1 if len(body) > 1 and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) else 0
        while k < len(body) - 1 and isinstance(body[k], ast.Assert):
            k += 1
        first = body[k]
        if first.lineno > g.func.lineno and g.params:  # the parameters' types, as the body starts
            lines = text.splitlines(keepends=True)
            at = offset(lines, first.lineno, 0)
            indent = " " * first.col_offset
            probes = "".join(f"{indent}{_PROBE}('p:{p}', {p})\n" for p in g.params)
            text = text[:at] + probes + text[at:]
        seen: dict[str, str | None] = {}

        def probe(key: str, v: Any) -> Any:
            if key not in seen:
                seen[key] = brief(v)
            return v

        mod, error = None, None
        try:
            mod = _load(self.path, text, "t", {_PROBE: probe})
            cls, _, meth = self.target.partition(".")
            o = getattr(mod, cls)
            f = getattr(o, meth or "__call__") if _is_struct(o) else o
            _trace.resolve(f, {}, "edit").trace(3)
        except BaseException as e:
            error = f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
        finally:
            if mod is not None:
                unload_file(mod)
        return seen, error

    def _check(self) -> None:
        """Prove every function of the module; the target's cost; its parameters; whether it builds.

        A function whose definition and what it uses are unchanged keeps the worker's report (one that failed, only
        if it is still on the same line: its message names lines)."""
        from ...tools.prove import collect, prove

        assert self.module is not None
        t0 = time.time()
        w = self.worker
        try:
            fns = collect(self.module)
        except BaseException as e:
            fns = []
            self.reports["(module)"] = (False, f"{type(e).__name__}: {e}")
        for f in fns:
            k = self.key(getattr(f.raw, "__qualname__", ""))
            line = getattr(getattr(f.raw, "__code__", None), "co_firstlineno", 0)
            hit = w.proofs.get((f.name, k)) if k else None
            if hit is None or not (hit[0] or hit[2] == line):
                w.proved.append(f.name)
                try:  # named as in the file, not as the temporary module
                    r = prove(f)
                    hit = (r.ok, str(r).replace(self.module.__name__, self.path.stem), line)
                except BaseException as e:
                    hit = (False, f"{f.name}: the prover raised {type(e).__name__}: {e}", line)
                if k:
                    w.proofs[(f.name, k)] = hit
            self.reports[f.name] = hit[:2]
        k = self.key(self.target)
        mkey = (self.target, k, tuple(sorted(self.sizes.values.items())))
        m = dict(w.metrics[mkey]) if k and mkey in w.metrics else self._measure()
        if k:
            w.metrics[mkey] = dict(m)
        m["seconds"] = round(time.time() - t0, 2)
        self.metrics = m

    def _measure(self) -> dict[str, Any]:
        from ...tools.cost import cost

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
            m["builds"], m["build_error"], m["count"] = self._build(cls)
            m["count_error"] = None if m["count"] is not None else m["build_error"]
        return m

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

    def _build(self, cls: Any) -> tuple[bool, str | None, int | None]:
        """Whether ``cls`` builds from a key (under ``jax.eval_shape``: nothing is allocated), and its parameters."""
        import jax
        import jax.random as jr

        from ...core.modules import build
        from ...tools.cost import arrays

        out, err = self._tries(lambda **kw: jax.eval_shape(lambda k: build(cls, k, **kw), jr.key(0)))
        return out is not None, err, (sum(int(a.size) for a in arrays(out)) if out is not None else None)

    def target_name(self) -> str:
        """The target's name in the prover's reports: ``Block.__call__``."""
        return self.target if "." in self.target else (
            f"{self.target}.__call__" if self.struct() is not None else self.target)  # fmt: skip

    def proved(self) -> tuple[bool | None, str]:
        """Whether the target proved, and the report."""
        hit = self.reports.get(self.target_name())
        if hit is None:
            return None, self.error or "not proved"
        return hit

    def failing(self) -> frozenset[str]:
        """What fails in this version: the functions that do not prove, ``(import)``, ``(build)``."""
        out = {k for k, (ok, _) in self.reports.items() if not ok}
        if self.error:
            out.add("(import)")
        if self.metrics.get("builds") is False:
            out.add("(build)")
        return frozenset(out)
