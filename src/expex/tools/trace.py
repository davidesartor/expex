"""Tracing for the tools: an ``@fn`` traced on symbolic sizes, or a function on its arguments."""

import collections.abc
import dataclasses
import enum
import inspect
import math
import os
import re
import types
import typing
from typing import Any, Callable, Iterator

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import export

from .. import lowering
from ..core import keys
from ..core.annotations.dims import DAny, DConst, DEllipsis, DExpr, DName, DVar, Env, traced_as
from ..core.annotations.dims import resolve as solve_deferred
from ..core.annotations.errors import ShapeError, StageError, coded
from ..core.annotations.expr import divisibility, to_jax_constraint
from ..core.annotations.spec import KeySpec, SizeSpec, SizesSpec, Spec, StaticSpec, Unsynthesizable, parse
from ..core.function import BoundFn, Fn, unwrap
from ..core.jax_private import source_info_util

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the expex package
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
#: The choice for a parameter that is traced as an abstract value.
ABSTRACT = object()


class Unchecked(Exception):
    """The function cannot be traced without data: a value is missing (the message says which)."""


class BadSizes(Exception):
    """The concrete sizes tried make a size negative."""


class Template:
    """An example object to keep, except for its annotated arrays."""

    def __init__(self, obj: Any):
        self.obj = obj

    def __repr__(self) -> str:
        return f"<{type(self.obj).__name__} instance>"


class Sizes:
    """Supplies sizes for abstract inputs: symbolic (``scope``) or concrete (``sizes``)."""

    def __init__(
        self,
        scope: Any | None,
        sizes: dict[str, int] | None,
        var_rank: dict[str, int],
        preset: dict[str, int] | None = None,
        list_length: int = 2,
        multiples: dict[str, int | str] | None = None,
    ):
        self.scope = scope
        self.sizes = sizes
        self.var_rank = var_rank
        self.dims: dict[str, Any] = dict(preset or {})
        self.vars: dict[str, tuple[Any, ...]] = {}
        self._anon = 0
        self.need_x64 = False
        self.legacy_keys = False
        self.list_length = list_length
        self.multiples = multiples or {}
        self.lists: list[str] = []
        #: The arguments of the last trace (examples as given, as :class:`Template` if so).
        self.arguments: dict[str, Any] = {}

    def _sym(self, name: str) -> Any:
        if self.scope is not None:
            return export.symbolic_shape(name, scope=self.scope)[0]
        assert self.sizes is not None
        if name not in self.sizes:
            self.sizes[name] = PRIMES[len(self.sizes) % len(PRIMES)]
        return self.sizes[name]

    def dim(self, name: str) -> Any:
        if name not in self.dims:
            m = self.multiples.get(name) if self.scope is not None else None
            if m:  # D % 4 == 0: traced as 4·D_div4; H % P == 0: as P·H_divP
                traced_as(f"{name}_div{m}", ("div", name, m))
                self.dims[name] = (self.dim(m) if isinstance(m, str) else m) * self._sym(f"{name}_div{m}")
            else:
                self.dims[name] = self._sym(name)
        return self.dims[name]

    def fresh(self) -> Any:
        self._anon += 1
        traced_as(f"_a{self._anon}", ("any",))
        return self._sym(f"_a{self._anon}")

    def var(self, name: str) -> tuple[Any, ...]:
        if name not in self.vars:
            rank = self.var_rank.get(name, 1)
            for i in range(rank):
                traced_as(f"{name}_{i}", ("var", name, i, rank))
            self.vars[name] = tuple(self._sym(f"{name}_{i}") for i in range(rank))
        return self.vars[name]

    def shape(self, dims: tuple[Any, ...]) -> tuple[Any, ...]:
        out: list[Any] = []
        for d in dims:
            if isinstance(d, DName):
                out.append(self.dim(d.name))
            elif isinstance(d, DConst):
                out.append(d.value)
            elif isinstance(d, DAny):
                out.append(self.fresh())
            elif isinstance(d, DVar):
                out.extend(self.var(d.name))
            elif isinstance(d, DEllipsis):
                out.extend(self.fresh() for _ in range(self.var_rank.get("...", 1)))
            elif isinstance(d, DExpr):
                v = d.expr({n: self.dim(n) for n in d.expr.names})
                if isinstance(v, (int, np.integer)) and v < 0:
                    raise BadSizes(f"`{d}` is negative")
                out.append(v)
        return tuple(out)

    def dtype(self, dt: Any) -> Any:
        d = dt.example
        if d.itemsize * (1 if d.kind != "c" else 0.5) >= 8 and not jax.config.jax_enable_x64:
            self.need_x64 = True
        return d

    def key(self, shape: tuple[Any, ...]) -> Any:
        if self.legacy_keys:
            return jax.ShapeDtypeStruct(shape + (2,), np.uint32)
        return jax.ShapeDtypeStruct(shape, jr.key(0).dtype)


# ------------------------------------------------------------------ what to trace


class StandIn:
    """Stands in for a ``Callable[..., R]`` parameter while proving: any function returning an ``R``."""

    def __init__(self, result: Spec, ctx: Any = None):
        self.result, self.ctx = result, ctx

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        def zeros(s: Any) -> Any:
            if jnp.issubdtype(s.dtype, jax.dtypes.prng_key):
                return jnp.broadcast_to(jr.key(0), s.shape)
            return jnp.zeros(s.shape, s.dtype)

        return jax.tree.map(zeros, self.result.abstract(self.ctx, "the result"))

    def __repr__(self) -> str:
        return f"<any function returning {self.result}>"


def auto_examples(ann: Any) -> list[Any]:
    """Values tried for a static parameter that has no default."""
    if isinstance(ann, typing.TypeAliasType):
        return auto_examples(ann.__value__)
    if typing.get_origin(ann) is collections.abc.Callable and typing.get_args(ann):
        try:
            result = parse(typing.get_args(ann)[-1])
        except TypeError:
            return []
        return [StandIn(result)] if result.leafy else []
    if ann is bool:
        return [False, True]
    if ann is int:
        return [1, 2]
    if ann in (float, complex):
        return [ann(0.5)]  # a number sets no size, so one value is enough
    if isinstance(ann, type) and issubclass(ann, enum.Enum):
        return list(ann)
    origin = typing.get_origin(ann)
    if origin is typing.Literal:
        return list(typing.get_args(ann))
    if origin in (typing.Union, types.UnionType):
        out: list[Any] = []
        for a in typing.get_args(ann):
            out += [None] if a is type(None) else auto_examples(a)
        return out
    if isinstance(ann, type) and (dataclasses.is_dataclass(ann) or hasattr(ann, "_fields")):
        try:
            return [ann()]  # a configuration class whose fields all have defaults
        except TypeError:
            return []
    return []


def choices(f: Fn[Any, Any], examples: dict[str, Any]) -> dict[str, list[Any]]:
    """For each parameter: ``[ABSTRACT]`` or the list of concrete values to try."""
    for k in examples:
        if k not in f.params:
            raise coded("EX706", TypeError(f"{f.name}: examples given for unknown parameter `{k}`"))
    out: dict[str, list[Any]] = {}
    for name, p in f.params.items():
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if name in examples:
            ex = examples[name]
            out[name] = list(ex) if isinstance(ex, (list, tuple)) else [ex]
            if not out[name]:
                raise Unchecked(f"`examples` for `{name}` is empty.")
        elif isinstance(p.spec, SizesSpec) and p.default is inspect.Parameter.empty:
            out[name] = [tuple(range(2, 2 + len(p.spec.sizes)))]
        elif isinstance(p.spec, StaticSpec) and p.default is inspect.Parameter.empty and (
            auto := auto_examples(p.spec.inner)
        ):
            out[name] = auto
        elif isinstance(p.spec, StaticSpec) or not p.spec.leafy:
            if p.default is inspect.Parameter.empty:
                owner = getattr(f, "_owner_cls", None)
                if name == "cls" and name == next(iter(f.params)) and owner is not None:
                    out[name] = [owner]  # a classmethod: the class itself
                    continue
                if name in ("self", "cls") and name == next(iter(f.params)):
                    raise Unchecked(
                        "it is a method, so it needs an instance: "
                        "prove it with expex.tools.prove(instance.method)."
                    )
                what = "Static parameter" if isinstance(p.spec, StaticSpec) else "parameter"
                why = "" if isinstance(p.spec, StaticSpec) else " and no shape annotation"
                raise Unchecked(
                    f"{what} `{name}` has no default{why}, so the prover cannot invent "
                    f'a value for it. Add @fn(examples={{"{name}": [...]}}).'
                )
            # otherwise: leave it out and let the default apply
        else:
            out[name] = [ABSTRACT]
    return out


def _size_fields(spec: Any, obj: Any, out: dict[str, int]) -> None:
    """Sizes set by int fields of a struct, `heads: H`, here and in the structs it holds."""
    for n, s in (getattr(spec, "fields", None) or {}).items():
        v = getattr(obj, n, None)
        if isinstance(s, SizeSpec) and isinstance(v, int) and not isinstance(v, bool):
            out[s.name] = v
        elif v is not None and not isinstance(s, StaticSpec):
            _size_fields(s, v, out)


def statics(f: Fn[Any, Any], fixed: dict[str, Any]) -> dict[str, int]:
    """Values of the Static int parameters that dimension expressions refer to."""
    out = {}
    for n in f.static_refs:
        v = fixed[n] if n in fixed else f.params[n].default
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            out[f.size_params.get(n, n)] = int(v)
    for n, p in f.params.items():
        if isinstance(p.spec, SizesSpec) and isinstance(v := fixed.get(n, p.default), tuple):
            out.update({s.name: int(x) for s, x in zip(p.spec.sizes, v)})  # `shape: tuple[H, W]`
        elif n in fixed:
            _size_fields(p.spec, getattr(fixed[n], "obj", fixed[n]), out)
    if f.field_refs:  # int fields of `self`: from the example instance, or the class default
        first = next(iter(f.params))
        obj = fixed.get(first)
        obj = getattr(obj, "obj", obj)
        owner: Any = getattr(f, "_owner_cls", None)
        defaults = (
            {fl.name: fl.default for fl in dataclasses.fields(owner)}
            if dataclasses.is_dataclass(owner)
            else {n: getattr(owner, n, None) for n in f.field_refs}  # a class attribute (a Flax NNX module)
        )
        for n in f.field_refs:
            v = getattr(obj, n, defaults.get(n))
            if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                out[n] = int(v)
    return out


def pinned(f: Fn[Any, Any], statics: dict[str, int]) -> dict[str, int]:
    """Sizes a constraint fixes to a number: ``V == 3 * (1 + 2 * self.deg_view)`` with ``deg_view=4``."""
    import ast

    from ..core.annotations.expr import _eval

    inputs = {n for n in f.input_names if not n.startswith("*")}
    out: dict[str, int] = {}
    for w in [*f.where, *f.assumed]:
        t = w._tree
        if not (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)):
            continue
        for a, b in ((t.left, t.comparators[0]), (t.comparators[0], t.left)):
            if isinstance(a, ast.Name) and a.id in inputs and a.id not in statics and a.id not in out:
                try:
                    v = _eval(b, {**statics, **out})
                except Exception:
                    continue
                if isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v >= 0:
                    out[a.id] = int(v)
    return out


def constraints(f: Fn[Any, Any], statics: dict[str, int]) -> tuple[list[str], list[str]]:
    """``where`` constraints in jax.export syntax, and those that cannot be expressed."""
    good, dropped = [], []
    inputs = {n for n in f.input_names if not n.startswith("*")} | statics.keys()
    made = multiples(f, statics)
    for w in [*f.where, *f.assumed]:
        if not w.names <= inputs:
            continue
        d = divisibility(w, statics, inputs)
        if w.names <= statics.keys() or d and (isinstance(d[1], int) or made.get(d[0]) == d[1]):
            continue  # no free sizes, or a multiple by construction: checked directly when the function is called
        j = to_jax_constraint(w, statics)
        try:
            if j is None:
                raise ValueError
            export.SymbolicScope([j])
            good.append(j)
        except Exception:
            dropped.append(w.src)
    return good, dropped


def _solved_product(w: Any, statics: dict[str, int], inputs: set[str]) -> tuple[str, int | str] | None:
    """``("D", "H")`` for ``assert D == H * K`` that gives K: D is a multiple of H."""
    import ast

    t = w._tree
    if not (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)):
        return None
    for a, b in ((t.left, t.comparators[0]), (t.comparators[0], t.left)):
        if not (isinstance(a, ast.Name) and a.id in inputs and a.id not in statics):
            continue
        if not (isinstance(b, ast.BinOp) and isinstance(b.op, ast.Mult)):
            continue
        for known, solved in ((b.left, b.right), (b.right, b.left)):
            if not isinstance(solved, ast.Name) or solved.id in inputs or solved.id in statics:
                continue
            if isinstance(known, ast.Constant) and isinstance(known.value, int):
                return (a.id, known.value) if known.value > 1 else None  # `T == 2 * K`
            if not isinstance(known, ast.Name):
                continue
            if known.id in statics:
                return (a.id, statics[known.id]) if statics[known.id] > 1 else None
            if known.id in inputs:
                return (a.id, known.id)
    return None


def multiples(f: Fn[Any, Any], statics: dict[str, int]) -> dict[str, int | str]:
    """Sizes the constraints say are multiples: ``{"K": 2}`` for ``assert K % 2 == 0``."""
    inputs = {n for n in f.input_names if not n.startswith("*")}
    out: dict[str, int | str] = {}
    for w in [*f.where, *f.assumed]:
        d = divisibility(w, statics, inputs) or _solved_product(w, statics, inputs)
        if d is None or d[0] not in inputs:
            continue
        name, m = d
        if isinstance(m, int):
            if not isinstance(out.get(name), str):
                out[name] = math.lcm(int(out.get(name, 1)), m)
            continue
        if name in out or m not in inputs:
            continue
        seen: set[str] = {name}
        k: int | str | None = m
        while isinstance(k, str) and k not in seen:  # P % H == 0 too would be a cycle
            seen.add(k)
            k = out.get(k)
        if not isinstance(k, str):
            out[name] = m
    return out


# ------------------------------------------------------------------ tracing


def trace(f: Fn[Any, Any], fixed: dict[str, Any], abstract: list[str], ctx: Sizes) -> Any:
    """Trace ``f`` once on abstract inputs and return the jaxpr."""
    arguments: dict[str, Any] = dict(fixed)
    for name, v in fixed.items():
        if isinstance(v, StandIn):  # its result in this trace's sizes
            arguments[name] = StandIn(v.result.replace_dims(f._derive) if f.defs else v.result, ctx)
    abstract = list(abstract)
    for name in abstract:
        arguments[name] = f.params[name].spec.abstract(ctx, name)
    ctx.arguments = dict(arguments)
    for name, v in fixed.items():
        if isinstance(v, Template):
            # a real object whose annotated arrays are replaced by abstract ones
            arguments[name] = f.params[name].spec.walk(v.obj, name, lambda s, x, p: s.abstract(ctx, p))
            abstract.append(name)

    leaves: list[Any] = []

    def collect(spec: Spec, v: Any, path: str) -> Any:
        leaves.append(v)
        return v

    abstract_args = {n: arguments[n] for n in abstract}
    f._walk(abstract_args, collect)
    leaves.append(ctx.key(()))  # a key, in case anything inside draws random numbers

    fixed_by = _fixed_by(f, ctx.dims)

    def g(*lv: Any) -> Any:
        it = iter(lv[:-1])
        new = dict(arguments)
        new.update(f._walk(abstract_args, lambda s, x, p: next(it)))
        ordered = {n: new[n] for n in f.params if n in new}
        ba = inspect.BoundArguments(f._sig, ordered)  # type: ignore[arg-type]
        env = Env()
        for n, v in ctx.dims.items():
            env.dims[n] = v
            env.origin[n] = fixed_by.get(n, "the declared inputs")
        with keys.seed(lv[-1]):
            f._run(ba.args, ba.kwargs, env, force=True)
        return ()

    with lowering.quiet():  # a trace on abstract sizes: not the function's last trace for explain
        if ctx.need_x64:
            with jax.enable_x64(True):
                return jax.make_jaxpr(g)(*leaves)
        return jax.make_jaxpr(g)(*leaves)


def _fixed_by(f: Fn[Any, Any], dims: dict[str, Any]) -> dict[str, str]:
    """For the sizes traced as a number a constraint fixes (:func:`pinned`), that constraint:
    where an error message says the size comes from."""
    import ast

    out: dict[str, str] = {}
    for w in [*f.where, *f.assumed]:
        t = w._tree
        if isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq):
            for a in (t.left, t.comparators[0]):
                if isinstance(a, ast.Name) and isinstance(dims.get(a.id), (int, np.integer)) and a.id not in f.params:
                    out.setdefault(a.id, f"`{w.src}`")
    return out


def attempt(
    f: Fn[Any, Any], fixed: dict[str, Any], abstract: list[str], make_ctx: Callable[..., Sizes]
) -> tuple[Any, Sizes, BaseException | None]:
    """Trace with new-style keys, retrying with legacy keys if that fails: (jaxpr, sizes, error)."""
    first: tuple[Sizes, BaseException] | None = None
    for legacy in (False, True):
        ctx = make_ctx()
        ctx.legacy_keys = legacy
        try:
            return trace(f, fixed, abstract, ctx), ctx, None
        except (Unsynthesizable, BadSizes):
            raise
        except Exception as e:
            if first is None:
                first = (ctx, e)
            if isinstance(e, (ShapeError, StageError)) or not _mentions_key(f):
                break
    assert first is not None
    return None, first[0], first[1]


def _mentions_key(f: Fn[Any, Any]) -> bool:
    found = False

    def visit(spec: Spec, v: Any, path: str) -> Any:
        nonlocal found
        found = found or isinstance(spec, KeySpec)
        return v

    ctx = Sizes(None, {}, {})
    for p in f.params.values():
        if p.spec.leafy and not isinstance(p.spec, StaticSpec):
            try:
                p.spec.walk(p.spec.abstract(ctx, p.name), p.name, visit)
            except Exception:
                pass
    return found


@dataclasses.dataclass
class Target:
    """A function resolved for tracing on symbolic sizes. See :func:`resolve`."""

    f: Any  # the Fn (typed Any: Fn is a descriptor, so a dataclass field of type Fn reads as bound)
    fixed: dict[str, Any]  # parameters with a value: static ones, a bound method's instance
    abstract: list[str]  # parameters traced as abstract values
    scope: list[str]  # size constraints, in jax.export syntax
    statics: dict[str, int]  # sizes set by static parameters
    static_kw: dict[str, Any]  # keywords that chose static parameters
    sizes: dict[str, Any]  # the keywords, plus a bound method's own sizes
    notes: list[str]  # the static parameters that took a default value
    assumed: list[str] = dataclasses.field(default_factory=list)  # constraints the last trace added, to decide a branch on sizes

    def trace(self, n: int = 2, preset: dict[str, int] | None = None) -> tuple[Any, dict[str, Any], list[str]]:
        """Trace once with lists of length ``n``: (jaxpr, arguments, paths of the lists)."""
        var_rank = {v[1:]: 1 for v in self.f.input_names if v.startswith("*")}
        scope, splits = list(self.scope), 0
        while True:
            new = lambda cs=scope: Sizes(export.SymbolicScope(cs), None, var_rank, {**(preset or {}), **self.statics}, n)  # noqa: E731
            with lowering.scope({"scan_layers": True}):
                jaxpr, ctx, err = attempt(self.f, self.fixed, self.abstract, new)
            # a branch on sizes (`if M > N`): traced in its first region, the others not drawn
            narrowed = regions(scope, err) if err is not None and splits < MAX_SPLITS else None
            narrower = next((r for r in narrowed or [] if r is not None), None)
            if narrower is None:
                break
            scope, splits = narrower, splits + 1
        if err is not None:
            raise err
        self.assumed = scope[len(self.scope):]
        return jaxpr, ctx.arguments, list(dict.fromkeys(ctx.lists))


_INCONCLUSIVE = re.compile(r"comparison '(.+?)' (>=|>|<=|<|==|!=) '(.+?)' is inconclusive")
#: How many comparisons of sizes one trace may decide region by region.
MAX_SPLITS = 16


def regions(scope: list[str], err: BaseException) -> list[list[str] | None] | None:
    """``scope`` narrowed to each nonempty region deciding the comparison ``err`` found inconclusive.

    None if ``err`` is no such comparison; a None entry is a region JAX cannot take as a constraint."""
    m = _INCONCLUSIVE.search(str(err))
    if m is None:
        return None
    a, op, b = m.groups()
    if op in ("<", "<="):
        a, b, op = b, a, {"<": ">", "<=": ">="}[op]
    if op == ">":
        spellings = [[f"{a} >= {b} + 1"], [f"{b} >= {a}"]]
    elif op == ">=":
        spellings = [[f"{a} >= {b}"], [f"{b} >= {a} + 1"]]
    else:  # == / !=: above, below, and equal (JAX takes `term == expression` only)
        spellings = [[f"{a} >= {b} + 1"], [f"{b} >= {a} + 1"], [f"{a} == {b}", f"{b} == {a}"]]
    out: list[list[str] | None] = []
    for region in spellings:
        for c in region:  # the first form of the constraint that JAX accepts
            try:
                export.SymbolicScope([*scope, c])
            except ValueError as e:
                if "Unsatisfiable" in str(e):
                    break  # an empty region
                continue
            out.append(_pinned_equal([*scope, c], *m.group(1, 3)))
            break
        else:
            out.append(None)
    return out


def _pinned_equal(cs: list[str], a: str, b: str) -> list[str]:
    """``cs``, with ``a == b`` added where ``cs`` already forces it (``1 >= T`` for ``T >= 1``)."""
    try:
        scope = export.SymbolicScope(cs)
        ea, eb = export.symbolic_shape(f"{a}, {b}", scope=scope)
        if not (ea >= eb and eb >= ea):
            return cs
    except Exception:
        return cs
    for c in (f"{a} == {b}", f"{b} == {a}"):
        try:
            export.SymbolicScope([*cs, c])
            return [*cs, c]
        except ValueError:
            continue
    return cs


def resolve(target: Any, sizes: dict[str, Any] | None = None, what: str = "trace") -> Target:
    """An ``@fn``, unbound or bound method (and keywords choosing static parameters) as a :class:`Target`."""
    sizes = dict(sizes or {})
    target = unwrap(target)
    f: Fn[Any, Any] = target.fn if isinstance(target, BoundFn) else target
    if not isinstance(f, Fn):
        raise coded("EX705", TypeError(f"cannot {what} {target!r}: expected an @fn function or a struct method"))
    fixed: dict[str, Any] = {}
    if f._lazy:
        f._resolve_owner()
    first = next(iter(f.params), None)
    if isinstance(target, BoundFn) and first is not None:  # the instance's own sizes count as given
        env, spec = Env(), f.params[first].spec
        fixed[first] = Template(target.obj) if spec.leafy else target.obj
        spec.match(target.obj, first, env)
        if env.deferred:  # sizes only inside a sum (`W + V`): solved for
            try:
                solve_deferred(env)
            except Exception:
                env.deferred = []
        sizes = {**{k: int(v) for k, v in env.dims.items() if isinstance(v, int)}, **sizes}
    static_kw = {k: v for k, v in sizes.items() if k in f.params}
    try:
        options = choices(f, {**f.examples, **static_kw, **fixed})
    except Unchecked as u:
        raise coded("EX701", TypeError(f"cannot {what} {f.name}: {u}")) from None
    abstract = [a for a, c in options.items() if c == [ABSTRACT]]
    fixed = {a: c[0] for a, c in options.items() if a not in abstract}
    notes = [f"{a}={v!r} (choose with {a}=...)" for a, v in fixed.items()
             if a not in static_kw and a not in f.examples and a != first]  # fmt: skip
    found = statics(f, fixed)
    found.update({k: v for k, v in pinned(f, found).items() if k not in sizes})
    scope, _ = constraints(f, found)
    return Target(f, fixed, abstract, scope, found, static_kw, sizes, notes)


# ------------------------------------------------------------------ on real arguments


def keyed(
    f: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any]]:
    """The un-jitted callable behind ``f``, taking a random key first, and the arguments to trace it with."""
    f = unwrap(f)
    fn: Any = f.fn if isinstance(f, BoundFn) else f
    g: Callable[..., Any] = f
    if isinstance(fn, Fn):
        if isinstance(f, BoundFn):
            args = (f.obj, *args)
        try:
            bound = fn._sig.bind(*args, **kwargs)
        except TypeError:
            g = lambda *a, **k: fn._run(a, k)  # noqa: E731
        else:
            static = {n: bound.arguments[n] for n in fn.static_names if n in bound.arguments}
            if isinstance(f, BoundFn):
                static[next(iter(fn.params))] = f.obj
            names = list(bound.arguments)
            args, kwargs = ({n: v for n, v in bound.arguments.items() if n not in static},), {}

            def with_static(dyn: dict[str, Any]) -> Any:
                ba = inspect.BoundArguments(fn._sig, {n: (static[n] if n in static else dyn[n]) for n in names})  # type: ignore[arg-type]
                return fn._run(ba.args, ba.kwargs)

            g = with_static

    def run(key: Any, *a: Any, **k: Any) -> Any:
        if key is None:
            return g(*a, **k)
        with keys.seed(key):
            return g(*a, **k)

    return run, args, kwargs


def with_key[T](trace: Callable[[Any], T], f: Callable[..., Any], key: Any = None) -> T:
    """``trace(key)``, or ``trace(None)`` (no key scope) unless ``f`` draws random numbers."""
    g = unwrap(f)
    g = g.fn if isinstance(g, BoundFn) else g
    key = jr.key(0) if key is None else key
    if isinstance(g, Fn) and g.random:
        return trace(key)
    try:
        return trace(None)
    except StageError as e:
        if "needs a key" not in str(e):
            raise
    return trace(key)


def make_jaxpr(f: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, list[Any]]:
    """Trace ``f`` on its arguments: the closed jaxpr and the flat list of traced inputs."""
    run, args, kwargs = keyed(f, args, kwargs)
    key = keys.current().next() if keys.current() else None  # type: ignore[union-attr]
    trace = lambda key: jax.make_jaxpr(lambda *a, **k: run(key, *a, **k))(*args, **kwargs)  # noqa: E731
    return with_key(trace, f, key), jax.tree.leaves((args, kwargs))


# ------------------------------------------------------------------ jaxprs


def sub_jaxprs(params: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    """Yield ``(param_name, jaxpr)`` for every jaxpr nested in an equation's params."""
    for k, v in params.items():
        for i, j in enumerate(_as_jaxprs(v)):
            yield (k if i == 0 else f"{k}[{i}]"), j


def _as_jaxprs(v: Any) -> list[Any]:
    if hasattr(v, "eqns"):
        return [v]
    if hasattr(v, "jaxpr") and hasattr(v.jaxpr, "eqns"):
        return [v.jaxpr]
    if isinstance(v, (tuple, list, dict)):
        out: list[Any] = []
        for x in v.values() if isinstance(v, dict) else v:
            out.extend(_as_jaxprs(x))
        return out
    return []


def iter_eqns(jaxpr: Any) -> Iterator[Any]:
    """All equations of a jaxpr, including those in nested jaxprs."""
    jaxpr = getattr(jaxpr, "jaxpr", jaxpr)
    for eqn in jaxpr.eqns:
        yield eqn
        for _, sub in sub_jaxprs(eqn.params):
            yield from iter_eqns(sub)


def _user_frame(eqn: Any) -> Any:
    """The innermost frame of user code (not expex's) that created an equation, or None."""
    tb = eqn.source_info.traceback
    for frame in source_info_util.user_frames(tb) if tb is not None else ():
        if not os.path.abspath(frame.file_name).startswith(_HERE):
            return frame
    return None


def source_of(eqn: Any) -> str:
    """``file:line (function)`` of the user code that created an equation."""
    try:
        if (frame := _user_frame(eqn)) is not None:
            return f"{frame.file_name}:{frame.start_line} ({user_function(frame.function_name)})"
        return str(source_info_util.summarize(eqn.source_info))
    except Exception:
        return "<unknown>"


_GENERATED = re.compile(r"(?:\.<locals>)?\.?__bn_\w+?__")


def user_function(name: str) -> str:
    """A function's name as its user wrote it: the converter's helpers (``__bn_body_3__``) left out."""
    if "__bn_" not in name:
        return name
    return _GENERATED.sub("", name).strip(".") or name


def source_key(eqn: Any) -> tuple[str, int, str]:
    """``(file, line, function)`` for grouping equations by source line."""
    try:
        if (frame := _user_frame(eqn)) is not None:
            return frame.file_name, frame.start_line, user_function(frame.function_name)
    except Exception:
        pass
    return "<unknown>", 0, ""
