"""The diagram's model: what a function's trace says about its calls, read from the jaxpr.

While the target is traced, :class:`_Hook` (installed as ``function.CALL_HOOK``) runs
every typed call inside a ``jax.named_scope`` named after it and records what it
was; :class:`_Builder` then walks the jaxpr and turns the scopes into nested boxes,
the drawn operations into nodes and the data flow into edges: the model dict
(``boxes``, ``atoms``, ``edges``, ``sources``, ...) that the rest of the package draws.
"""

import dataclasses
import inspect
import math
import re
import textwrap
import types
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from ...core import function as _fn
from ...core import stream
from ...core.annotations.dims import fmt_dims, short_dtype, user_sizes
from ...core.annotations.errors import ShapeError
from ..cost import flops as _flops
from .. import trace as _trace
from ..trace import sub_jaxprs

#: Operations that are drawn (as small nodes) when outside every closed call.
OPS = {
    "dot_general": "matmul", "gather": "index", "dynamic_update_slice": "update",
    "scatter": "scatter", "scatter-add": "scatter", "scatter_add": "scatter",
    "reduce_sum": "sum", "reduce_max": "max", "reduce_min": "min", "reduce_prod": "prod",
    "argmax": "argmax", "argmin": "argmin", "cumsum": "cumsum", "cumprod": "cumprod",
    "cummax": "cummax", "cumlogsumexp": "cumlogsumexp", "conv_general_dilated": "conv",
    "sort": "sort", "concatenate": "concat", "fft": "fft", "top_k": "top_k",
    "random_bits": "random", "all_gather": "all_gather", "psum": "psum",
}  # fmt: skip


_TOKEN = re.compile(r"(vmap\()?([^/()]+)#(\d+)")


def _type(x: Any) -> str | None:
    """``f32[T, D]`` for an array (or aval), None for keys and non-arrays."""
    dt, shape = getattr(x, "dtype", None), getattr(x, "shape", None)
    if dt is None or shape is None or jnp.issubdtype(dt, jax.dtypes.prng_key):
        return None
    return short_dtype(dt) + ("[" + ", ".join(fmt_dims(shape)) + "]" if len(shape) else "")


def brief(v: Any) -> str | None:
    """An argument or result as text: its array type, or its class for a pytree of arrays."""
    if (t := _type(v)) is not None:
        return t
    if isinstance(v, (tuple, list)) and not hasattr(v, "_fields"):
        parts = [p for p in map(brief, v) if p]
        return f"({', '.join(parts)})" if parts else None
    return type(v).__name__ if any(_type(x) for x in jax.tree.leaves(v)) else None


def _result(v: Any) -> str | None:
    """A result that holds structs, short: ``Pixel(rgb, disp, acc)``, ``(Pixel(...), f32[S])``; None for arrays."""
    if _type(v) is not None:
        return None
    if isinstance(v, (tuple, list)) and not hasattr(v, "_fields"):
        parts = [_result(x) or brief(x) for x in v]
        if not any(_result(x) for x in v):
            return None  # a tuple of arrays: drawn as their types
        return f"({', '.join(p for p in parts if p)})"
    if not any(_type(x) for x in jax.tree.leaves(v)):
        return None
    name = type(v).__name__
    names = [f.name for f in dataclasses.fields(v)] if dataclasses.is_dataclass(v) else list(getattr(v, "_fields", ()))
    if names:
        fields = [f for f in names if any(_type(x) for x in jax.tree.leaves(getattr(v, f)))]
        return f"{name}({', '.join(fields)})" if len(fields) <= 4 else f"{name}({len(fields)} fields)"
    return name


def _get(env: dict[Any, list[int]], v: Any) -> list[int]:
    """The atoms a variable comes from (none for a literal)."""
    return [] if type(v).__name__ == "Literal" else env.get(v, [])


def _short(name: str) -> str:
    return name.rsplit("<locals>.", 1)[-1]


def _barrier(v: Any) -> Any:
    """``v`` through ``optimization_barrier``: an equation that marks where it enters or leaves."""
    leaves, tree = jax.tree.flatten(v)
    idx = [i for i, x in enumerate(leaves) if _type(x) is not None]
    for i, x in zip(idx, jax.lax.optimization_barrier([leaves[i] for i in idx])):
        leaves[i] = x
    return jax.tree.unflatten(tree, leaves)


class _Stop(BaseException):
    """Raised by the hook (with ``stop=True``) in place of a call's ``ShapeError``."""

    def __init__(self) -> None:
        super().__init__()
        self.payload: list[Any] | None = None
        self.at = -1


def _arrays(v: Any) -> list[Any]:
    return [x for x in jax.tree.leaves(v) if _type(x) is not None]


class _Hook:
    """Installed as ``_fn.CALL_HOOK``: scopes every call and records what it was."""

    def __init__(self, stop: bool = False, catch: Any = ShapeError) -> None:
        self.uid, self.depth, self.root = 0, 0, -1
        self.catch = catch
        self.calls: dict[int, dict[str, Any]] = {}
        self.inputs: dict[str, str] = {}
        self.result: str | None = None  # the top call's result when it holds structs: `Pixel(rgb, disp, acc)`
        self.sources: dict[str, str] = {}
        self.stop = stop
        self.open: list[int] = []  # the calls running now, outermost first
        self.batched: list[bool] = []  # whether their arguments are batched (inside a vmap)
        self.lifted: dict[int, bool] = {}
        self.error: dict[str, Any] | None = None
        self.top: Any = None  # the trace the root call's arguments belong to
        self.leaves: dict[int, tuple[str, Any]] = {}  # id(array of a module) -> (its path, the array)
        self.modules: list[tuple[str | None, Any]] = []  # (path, module) of the open method calls

    def path(self, fn: Any, args: Any) -> str | None:
        """The module a method is called on, by path from the root's (``blocks[*].attn``); None if unknown."""
        if next(iter(fn.params), None) != "self" or not args:
            return None
        me = args[0]
        leaves = jax.tree_util.tree_flatten_with_path(me)[0]
        rel = jax.tree_util.keystr(leaves[0][0]) if leaves else ""
        known = self.leaves.get(id(leaves[0][1])) if leaves else None
        if known is not None and known[0].endswith(rel) and known[1] is leaves[0][1]:
            return known[0][: len(known[0]) - len(rel)].lstrip(".")
        if not self.modules:
            if self.depth:  # inside a plain function: no module to start from
                return None
            path = ""
        else:
            up, parent = self.modules[-1]
            if up is None:
                return None
            names = []
            for f in getattr(type(parent), "__dataclass_fields__", {}):
                v = getattr(parent, f, None)
                if type(v) is type(me):
                    names.append(f)
                elif isinstance(v, (list, tuple)) and v and all(type(x) is type(me) for x in v):
                    names.append(f + "[*]")
            if len(names) != 1:
                return None
            path = f"{up}.{names[0]}".lstrip(".")
        for p, x in leaves:
            self.leaves.setdefault(id(x), ((f".{path}" if path else "") + jax.tree_util.keystr(p), x))
        return path

    def __call__(self, fn: Any, args: Any, kwargs: Any, run: Any) -> Any:
        self.uid += 1
        uid, top = self.uid, self.depth == 0
        try:
            bound = dict(fn._sig.bind(*args, **kwargs).arguments)
        except TypeError:
            bound = {}
        if (first := next(iter(fn.params), None)) in ("self", "cls"):
            bound.pop(first, None)
        ins = [b for b in map(brief, bound.values()) if b]
        if top:
            self.root = uid
            tracers = [x for x in _arrays((args, kwargs)) if isinstance(x, Tracer)]
            self.top = getattr(tracers[0], "_trace", None) if tracers else None
        if top and bound:  # mark the inputs, so the diagram can name them
            full = fn._sig.bind(*args, **kwargs)
            for k in [k for k in bound if _arrays(bound[k])]:  # static arguments are not inputs
                with jax.named_scope(f"expex-in.{k}"):
                    full.arguments[k] = _barrier(full.arguments[k])
                self.inputs[k] = brief(bound[k]) or ""
            args, kwargs = full.args, full.kwargs
            bound = {k: full.arguments[k] for k in bound}  # a failure in the body is fed by the marked inputs
        if fn.name not in self.sources:
            try:
                self.sources[fn.name] = textwrap.dedent(inspect.getsource(fn.raw))
            except (OSError, TypeError):
                self.sources[fn.name] = ""
        path = self.path(fn, args)
        self.calls[uid] = dict(name=_short(fn.name), sig=fn.signature, loc=fn.location,
                               src=fn.name, ins=", ".join(ins), outs="", path=path)  # fmt: skip
        method = path is not None or next(iter(fn.params), None) == "self"
        if method:
            self.modules.append((path, args[0] if args else None))
        batched = self.stop and any(isinstance(x, _fn._BatchTracer) for x in _arrays(list(bound.values())))
        self.lifted[uid] = batched and not (self.batched and self.batched[-1])
        self.open.append(uid)
        self.batched.append(batched)
        self.depth += 1
        try:
            with jax.named_scope(f"{_short(fn.name)}#{uid}"):
                out = run(args, kwargs)
        except _Stop as s:
            self._carry(s, uid, bound)
            raise
        except Exception as e:
            if not self.stop or self.error is not None or not isinstance(e, self.catch):
                raise
            self.error = dict(uid=uid, path=list(self.open), message=user_sizes(str(e)),
                              notes=[user_sizes(n) for n in getattr(e, "__notes__", ())],
                              kind=type(e).__name__)  # fmt: skip
            stop = _Stop()
            self._carry(stop, uid, bound)
            raise stop from None
        finally:
            self.depth -= 1
            self.open.pop()
            self.batched.pop()
            if method:
                self.modules.pop()
        self.calls[uid]["outs"] = brief(out) or ""
        if top:
            self.result = _result(out)
            with jax.named_scope("expex-out"):
                out = _barrier(out)
        return out

    def _carry(self, s: _Stop, uid: int, bound: dict[str, Any]) -> None:
        """Let ``s`` carry this call's arguments if it carries none yet and they are top-level."""
        if s.payload is not None:
            return
        xs = []
        for x in _arrays(list(bound.values())):
            while isinstance(x, _fn._BatchTracer):
                x = x.val  # the batched array, traced one level up
            if isinstance(x, Tracer) and getattr(x, "_trace", None) is not self.top:
                return  # inside a scan, cond or while: cannot leave it
            xs.append(x)
        s.payload, s.at = xs, uid


def _at(eqn: Any) -> tuple[str, int] | None:
    """``(file, line)`` of the user code that made an equation (for editors: ``python -m expex diagram``)."""
    try:
        frame = _trace._user_frame(eqn) if eqn is not None else None
    except Exception:
        return None
    return (frame.file_name, frame.start_line) if frame is not None else None


class _Builder:
    """Walks the jaxpr into boxes (calls, loops), atoms (equations, inputs) and edges."""

    def __init__(self, hook: _Hook, length: Any, flops: bool = False):
        self.hook, self.length = hook, length
        self.flops: list[float] | None = [] if flops else None  # per atom, when estimating time
        self.mult = 1  # trip count of the loops around the equations being walked
        self.fail = -1  # the failing call's box (see ``error``)
        self.error: dict[str, Any] | None = None
        self.boxes: list[dict[str, Any]] = []
        #: [box, label or None (passed through), kind, primitive, (file, line) of the user code or None]
        self.atoms: list[list[Any]] = []
        self.sums: dict[Any, tuple[int, int]] = {}  # a reduce_sum's result (through reshapes) -> (atom, count)
        self.within: list[str] = []  # the names of the jit-ed functions being walked (``_var``, ...)
        self.made: dict[Any, str] = {}  # each variable's primitive
        self.data: list[bool] = []  # depends on an input (else on constants and sizes only)
        #: depends on the inputs only through loop tests (a counter: `n += 1` while ...)
        self.counted: list[bool] = []
        self.near: list[frozenset[int]] = []  # the nearest drawn atoms each atom is computed from
        self.edges: list[tuple[int, int, int]] = []  # (from atom, to atom, type index)
        self.types: dict[str, int] = {}
        self.by_uid: dict[int, int] = {}

    def box(self, parent: int, kind: str, label: str, **info: Any) -> int:
        up = parent
        while up >= 0 and self.boxes[up]["k"] != "call":
            up = self.boxes[up]["p"]
        depth = (self.boxes[up]["d"] if up >= 0 else 0) + (kind == "call")
        self.boxes.append(dict(k=kind, l=label, p=parent, d=depth, **info))
        return len(self.boxes) - 1

    def call(self, parent: int, uid: int, lifted: bool) -> int:
        if uid not in self.by_uid:
            lifted = lifted or self.hook.lifted.get(uid, False)
            c = self.hook.calls.get(uid, dict(name="?", sig="", loc="", src="", ins="", outs=""))
            self.by_uid[uid] = self.box(parent, "call", c["name"], vectorize=lifted, **c)
        return self.by_uid[uid]

    def atom(self, box: int, label: str | None, kind: str, ins: list[Any], env: dict[Any, list[int]], eqn: Any = None) -> int:  # fmt: skip
        me = len(self.atoms)
        self.atoms.append([box, label, kind, eqn.primitive.name if eqn is not None else "", _at(eqn)])
        if self.flops is not None:
            n = _flops(types.SimpleNamespace(eqns=[eqn]), []).value if eqn is not None else 0
            self.flops.append(float(n or 0) * self.mult)
        srcs = [a for v in ins for a in _get(env, v) if self.data[a]]
        self.data.append(kind == "in" or bool(srcs))
        self.counted.append(kind == "op" and label != "test" and bool(srcs)
                            and all(self.counted[a] or self.atoms[a][1] == "test" for a in srcs))  # fmt: skip
        self.near.append(frozenset({me}) if label else frozenset().union(*[self.near[a] for v in ins for a in _get(env, v)]))
        for v in ins:
            if (t := _type(v.aval)) is not None:
                ti = self.types.setdefault(t, len(self.types))
                self.edges.extend((src, me, ti) for src in _get(env, v))
        return me

    def walk(self, jaxpr: Any, base: int, env: dict[Any, list[int]]) -> None:
        for eqn in jaxpr.eqns:
            stack, name, p = str(eqn.source_info.name_stack), eqn.primitive.name, eqn.params
            b = base
            for vectorize, short, uid in _TOKEN.findall(stack):
                if int(uid) != self.hook.root:
                    b = self.call(b, int(uid), bool(vectorize))
            srcs = lambda vs: [_get(env, v) for v in vs]
            outs: list[list[int]] | None = None
            if name == "optimization_barrier" and "expex-" in stack:
                kind, what = ("in", stack.split("expex-in.")[-1].split("/")[0]) if "expex-in." in stack else ("out", "")
                text = f"{what}: {self.hook.inputs.get(what, '')}" if kind == "in" else "return " + (
                    self.hook.result or " ".join(filter(None, (_type(v.aval) for v in eqn.outvars))))  # fmt: skip
                me = self.atom(-1, text, kind, eqn.invars if kind == "out" else [], env)
                outs = [[me]] * len(eqn.outvars)
            elif name == "optimization_barrier":  # between unrolled layers (staging/loops.py): the values themselves
                outs = srcs(eqn.invars)
            elif name == "scan":
                loop = self.box(b, "loop", f"× {self.length(p['length'])}", at=_at(eqn))
                mult, self.mult = self.mult, self.mult * (p["length"] if isinstance(p["length"], int) else 1)
                outs = self.sub(p["jaxpr"], loop, srcs(eqn.invars))
                self.mult = mult
            elif name == "cond":
                box = self.box(b, "loop", "if" if len(p["branches"]) == 2 else "switch", at=_at(eqn))
                self.atom(box, "condition", "op", eqn.invars[:1], env)
                names = ["else", "then"] if len(p["branches"]) == 2 else [f"case {i}" for i in range(len(p["branches"]))]
                results = [self.sub(br, self.box(box, "loop", n), srcs(eqn.invars[1:])) for n, br in zip(names, p["branches"])]  # fmt: skip
                outs = [sum(r, []) for r in zip(*results)]
            elif name == "while":
                box, nc, nb = self.box(b, "loop", "while", at=_at(eqn)), p["cond_nconsts"], p["body_nconsts"]
                init = srcs(eqn.invars[nc + nb :])
                cj = p["cond_jaxpr"].jaxpr
                cenv = dict(zip(cj.invars, srcs(eqn.invars[:nc]) + init))
                self.walk(cj, box, cenv)
                test = self.atom(box, "test", "op", cj.outvars, cenv)
                body = self.sub(p["body_jaxpr"], box, srcs(eqn.invars[nc : nc + nb]) + init)
                outs = [a + c for a, c in zip(init, body)]
                # a value the loop only counts (`n += 1` while a test on the inputs holds) depends
                # on the inputs through the test: draw that edge, or `return` would float unfed
                counts = lambda c: not any(self.data[x] and not self.counted[x] and self.atoms[x][1] != "test" for x in c)  # noqa: E731
                outs = [o + [test] if c and counts(c) and c != a else o for o, a, c in zip(outs, init, body)]
            elif name in ("pjit", "jit") and p.get("name") in stream.INTERNAL:
                outs = [[] for _ in eqn.outvars]  # a key of the stream: not data
            elif (subs := [j for _, j in sub_jaxprs(p)]) and len(subs[0].invars) == len(eqn.invars):
                self.within.append(str(p.get("name", "")))
                outs = self.sub(subs[0], b, srcs(eqn.invars))  # jit, custom_jvp, remat, ...: inline
                self.within.pop()
            if outs is None:
                label = OPS.get(name)
                if name == "reduce_sum" and self.within and self.within[-1].lstrip("_") == "var":
                    label = "var"  # inside jnp.var (or std): the sum of squared deviations
                self.mean(eqn, env)
                if name == "gather" and not any(self.data[a] for a in _get(env, eqn.invars[1])):
                    label = None  # a slice by sizes, not a lookup
                if name == "add" and self.joins(eqn, env):
                    label = "+"  # two computed values of one shape: a residual or skip connection
                outs = [[self.atom(b, label, "op", eqn.invars, env, eqn)]] * len(eqn.outvars)
                if name == "reduce_sum" and label:
                    shape = getattr(eqn.invars[0].aval, "shape", ())
                    self.sums[eqn.outvars[0]] = (outs[0][0], math.prod(shape[a] for a in p["axes"]) if shape else 1)
            env.update({o: s for o, s in zip(eqn.outvars, outs) if _type(o.aval) is not None})
            self.made.update((o, name) for o in eqn.outvars)

    def mean(self, eqn: Any, env: dict[Any, list[int]]) -> None:
        """Relabel a ``sum`` divided by the number of elements it adds up (``jnp.mean``) as ``mean``."""
        name, ins = eqn.primitive.name, eqn.invars
        if not ins or type(ins[0]).__name__ == "Literal" or ins[0] not in self.sums:
            return
        if name in ("broadcast_in_dim", "reshape", "squeeze", "expand_dims", "convert_element_type"):
            self.sums[eqn.outvars[0]] = self.sums[ins[0]]
        elif name == "div" and len(ins) == 2:
            atom, n = self.sums[ins[0]]
            d = ins[1]
            if type(d).__name__ == "Literal":
                try:
                    count = float(d.val) == n
                except (TypeError, ValueError):
                    count = False
            else:  # a symbolic size: the count itself as a float, not a sum of it with something (n - ddof)
                count = (self.made.get(d) == "convert_element_type" and getattr(d.aval, "shape", None) == ()
                         and not any(self.data[a] for a in _get(env, d)))  # fmt: skip
            if count and self.atoms[atom][1] in ("sum", "var"):
                self.atoms[atom][1] = "mean"

    def joins(self, eqn: Any, env: dict[Any, list[int]]) -> bool:
        """Whether an ``add`` joins two branches: both depend on the inputs, have one shape, and neither is
        computed only from what the other is (``x + x**3`` in ``gelu`` is not drawn, ``x + attn(x)`` is)."""
        shapes = {getattr(v.aval, "shape", None) for v in [*eqn.invars, *eqn.outvars]}
        if len(shapes) != 1 or not next(iter(shapes)) or any(type(v).__name__ == "Literal" for v in eqn.invars):
            return False
        if not all(any(self.data[a] for a in _get(env, v)) for v in eqn.invars):
            return False
        a, b = (frozenset().union(*[self.near[x] for x in _get(env, v)]) for v in eqn.invars)
        return not (a <= b or b <= a)

    def sub(self, jaxpr: Any, box: int, ins: list[list[int]]) -> list[list[int]]:
        jaxpr = getattr(jaxpr, "jaxpr", jaxpr)
        env = dict(zip(jaxpr.invars, ins))
        self.walk(jaxpr, box, env)
        return [_get(env, v) for v in jaxpr.outvars]

    def stopped(self, outvars: list[Any], env: dict[Any, list[int]]) -> None:
        """Draw the call the trace stopped at, fed by what ``_Stop`` carried out (``outvars``)."""
        err = self.hook.error
        if err is None:
            return
        box = -1
        for uid in err["path"]:  # the calls open when it failed, outermost first
            if uid != self.hook.root:
                box = self.call(box, uid, False)
        label = None if box >= 0 else f"✗ {err.get('kind', 'ShapeError')}"  # the root itself failed: a node of its own
        me = self.atom(box, label, "op", outvars, env)
        self.fail = box
        lines = err["message"].splitlines()
        grab = lambda word: next((ln.split(word, 1)[1].strip() for ln in lines if ln.strip().startswith(word)), "")
        got = next((grab(w) for w in ("received", "returned", "assigned") if grab(w)), "")
        self.error = dict(atom=me, box=box, message=err["message"], head=lines[0] if lines else "",
                          declared=grab("declared"), got=got, notes=err["notes"])  # fmt: skip
        if box >= 0:
            self.boxes[box]["err"] = 2
            up = self.boxes[box]["p"]
            while up >= 0:
                self.boxes[up]["err"] = 1  # contains the failing call
                up = self.boxes[up]["p"]

    def model(self, name: str, depth: int) -> dict[str, Any]:
        has = [False] * len(self.boxes)  # anything to show inside (else a call cannot open)
        marks = [a[0] for a in self.atoms if a[1] and a[2] == "op"] + [b["p"] for b in self.boxes if b["k"] == "call"]
        for i in marks:
            while i >= 0 and not has[i]:
                has[i], i = True, self.boxes[i]["p"]
        for i, b in enumerate(self.boxes):
            b["o"] = b["k"] == "call" and has[i] and i != self.fail  # the failing call stays closed
        types = sorted(self.types, key=self.types.__getitem__)
        return dict(name=name, depth=depth, boxes=self.boxes, atoms=self.atoms, edges=self.edges,
                    types=types, sources=self.hook.sources, timing=None, error=self.error)  # fmt: skip


def _split(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[list[Any], Callable[[tuple[Any, ...]], Any]]:
    """The arrays in ``(args, kwargs)``, and a function putting new ones in their place."""
    leaves, tree = jax.tree.flatten((args, kwargs))
    at = [i for i, x in enumerate(leaves) if isinstance(x, (jax.Array, np.ndarray, jax.ShapeDtypeStruct))]

    def put(arrays: tuple[Any, ...]) -> Any:
        new = list(leaves)
        for i, x in zip(at, arrays):
            new[i] = x
        return jax.tree.unflatten(tree, new)

    return [leaves[i] for i in at], put


def _name(target: Any, hook: _Hook) -> str:
    root = hook.calls.get(hook.root)
    if root is not None:
        return root["name"]
    return getattr(target, "__qualname__", getattr(target, "__name__", type(target).__name__))
