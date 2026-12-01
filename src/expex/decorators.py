"""The decorators and their options: ``@fn``, ``@random``, ``@remat``."""

import ast
import copy
import functools
import inspect
import linecache
import sys
import weakref
from collections.abc import Iterator, Mapping
from typing import Any, Callable, overload

import jax
import numpy as np

from . import keys, precision
from .annotations.errors import coded
from .annotations.spec import StaticSpec
from .function import REGISTRY, BoundCompiled, Fn, P, Param, R, config, unwrap


@overload
def fn(f: Callable[P, R], /) -> Fn[P, R]: ...
@overload
def fn(
    *,
    jit: bool | None = None,
    vectorize: bool | None = None,
    random: bool = False,
    remat: Any = False,
    donate: str | tuple[str, ...] = "auto",
    examples: dict[str, Any] | None = None,
    in_prover: bool = True,
    rewrite_control_flow: bool | None = None,
    compute_dtype: Any = None,
    **sizes: int,
) -> Callable[[Callable[P, R]], Fn[P, R]]: ...
def fn(
    f: Any = None,
    /,
    *,
    jit: bool | None = None,
    vectorize: bool | None = None,
    random: bool = False,
    remat: Any = False,
    donate: str | tuple[str, ...] = "auto",
    examples: dict[str, Any] | None = None,
    in_prover: bool = True,
    rewrite_control_flow: bool | None = None,
    compute_dtype: Any = None,
    **sizes: int,
) -> Any:
    """Make a function's shape annotations real."""
    def wrap(raw: Callable[..., Any]) -> Fn[Any, Any]:
        flags: dict[str, Any] = {}
        own = compute_dtype
        fixed = sizes
        if isinstance(raw, Fn):
            flags = {"random": raw.random, "auto_vectorize": raw.auto_vectorize, "jit": raw.jit, "donate": raw.donate}
            own = raw.compute_dtype if own is None else own
            fixed = {**{k: d.size for k, d in raw.fixed.items()}, **sizes}
            REGISTRY.discard(raw)
            raw = raw.raw
        out = Fn(raw, in_prover=in_prover, rewrite_control_flow=rewrite_control_flow, examples=examples, sizes=fixed)
        vars(out).update(flags)
        if own is not None:
            precision.install(out, own)
        if random:
            out.random = True
        if vectorize is not None:
            out.auto_vectorize = vectorize
        result: Any = out
        if remat:
            result = _remat(out, remat)
        if jit is not None:
            out.jit = jit
        if donate != "auto":
            out.donate = donate
        if out.jit is False and out.donate not in ("auto", ()):
            raise coded("EX801", TypeError("@expex.fn(donate=...) does not apply with jit=False"))
        if remat and (out.jit if out.jit is not None else config.jit):
            result = _jit(result, donate_argnames=out.donate if out.donate == "auto" else _names(out.donate))
        return result

    if f is not None:
        return wrap(f)
    return wrap


def _flagged(f: Any, flag: str) -> Any:
    if isinstance(f, (staticmethod, classmethod)):
        return type(f)(_flagged(f.__func__, flag))
    if not isinstance(f, Fn) and hasattr(f, "__wrapped__"):
        raise coded("EX802", TypeError(
            "@expex.random must go under @jax.jit / @jax.checkpoint (inside it would be "
            "compiled once and repeat): put it directly on the @expex.fn function, or use "
            "@expex.fn(jit=True, random=True)."
        ))
    if isinstance(f, Fn):
        g = copy.copy(f)
        g.params = {k: Param(p.name, p.spec, p.kind, p.default) for k, p in f.params.items()}
        g._declared = set(f._declared)
        g.examples = dict(f.examples)
        g._jitted = None
        if g.compute_dtype is not None:  # the cast wraps the body of this copy, not of f
            precision.install(g, g.compute_dtype)
        REGISTRY.discard(f)
    else:
        g = fn(f)
    setattr(g, flag, True)
    REGISTRY.add(g)
    return g


def _jit(f: Any, /, **options: Any) -> Any:
    """``jax.jit`` of a rematerialised ``Fn``, with the static arguments read from the signature."""
    g: Any = unwrap(f)
    static = static_argnames(g)
    given = options.pop("static_argnames", ())
    static += [given] if isinstance(given, str) else list(given)
    static_names = tuple(dict.fromkeys(static))
    if options.get("donate_argnames") == "auto":
        options.pop("donate_argnames")
        compiled: Any = _AutoDonate(f, g, static_names, options)
    else:
        compiled = jax.jit(f, static_argnames=static_names, **options)
    vectorized = jax.jit(_vectorizer(g), static_argnames=static_names, **{k: v for k, v in options.items() if k != "donate_argnames"})
    if g.random:
        compiled, vectorized = _fresh_key(compiled, g), _fresh_key(vectorized, g)
    # the Fn's API on the compiled function: f.vectorize(...) compiled too, f.flow, f.info(), f.check()
    compiled.vectorize, compiled.flow, compiled.info, compiled.check = vectorized, _Flow(g), g.info, g.check
    return compiled


def _vectorizer(g: Fn[Any, Any]) -> Callable[..., Any]:
    """``g.vectorize``, as a function with ``g``'s signature (for ``jax.jit``)."""

    def vectorize(*args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        return g.vectorize(*args, **kwargs)

    vectorize.__signature__ = g._sig  # type: ignore[attr-defined]
    vectorize.__qualname__ = f"{g.name}.vectorize"
    return vectorize


def _names(donate: str | tuple[str, ...]) -> tuple[str, ...]:
    return (donate,) if isinstance(donate, str) else tuple(donate)


class JitCalls:
    """The compiled calls of an ``@fn`` under ``jit`` (``expex.config.jit``, on by default)."""

    def __init__(self, g: Fn[Any, Any]):
        self.owner = weakref.ref(g)
        self.jits: dict[Any, Any] = {}
        self.off = False

    def __call__(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        __tracebackhide__ = True
        g = self.owner()
        assert g is not None
        if self.off or (not g.jit and self._numbers(g, args, kwargs)):
            return g._direct(args, kwargs)
        settings = (tuple(vars(config).values()), type(config)._vectorize_set)
        try:
            compiled = self.jits.get(settings) or self._build(g, settings)
        except TypeError:  # a setting that cannot be a cache key
            return g._direct(args, kwargs)
        try:
            return compiled(*args, **kwargs)
        except Exception as e:
            code = getattr(e, "code", None) or ""
            if g.jit or (code and not code.startswith("EX2")):  # asked for jit, or an error eager calls raise too
                notes = getattr(e, "__notes__", [])
                notes[:] = [n for n in notes if "JAX has removed its internal frames" not in n]
                raise
        out = g._direct(args, kwargs)
        self.off = True
        self.jits.clear()
        return out

    def _numbers(self, g: Fn[Any, Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        """Python or NumPy numbers in traced parameters: jit would make them JAX arrays, so run eagerly."""
        try:
            bound = g._sig.bind(*args, **kwargs).arguments
        except TypeError:
            return True  # let the eager call raise Python's error
        static = set(static_argnames(g))
        return any(
            isinstance(leaf, (int, float, complex, np.ndarray, np.generic))
            for name, value in bound.items() if name not in static
            for leaf in jax.tree.leaves(value)
        )  # fmt: skip

    def _build(self, g: Fn[Any, Any], settings: Any) -> Any:
        def body(*args: Any, **kwargs: Any) -> Any:
            __tracebackhide__ = True
            return g._direct(args, kwargs)

        body.__signature__ = g._sig  # type: ignore[attr-defined]
        body.__qualname__ = body.__name__ = g.name
        static = tuple(static_argnames(g))
        if g.donate == "auto":
            out: Any = _AutoDonate(body, g, static, {}, via_fn=True)
        else:
            out = jax.jit(body, static_argnames=static, donate_argnames=_names(g.donate))
        out = _fresh_key(out, g) if g.random else out
        self.jits[settings] = out
        return out


def _fresh_key(compiled: Any, g: Fn[Any, Any]) -> Any:
    """A compiled random function that draws a fresh key outside the compiled code, unless given one."""

    @functools.wraps(compiled)
    def call(*args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        if "key" not in kwargs and "key" not in g.params:
            kwargs["key"] = keys.fresh(f"{g.name}()")
        return compiled(*args, **kwargs)

    return call


class _Flow(Mapping[int, str]):
    """``f.flow`` of a compiled ``f``: read from the ``Fn`` whenever it is used."""

    def __init__(self, g: Fn[Any, Any]):
        self.g = g

    def __getitem__(self, line: int) -> str:
        return self.g.flow[line]

    def __iter__(self) -> Iterator[int]:
        return iter(self.g.flow)

    def __len__(self) -> int:
        return len(self.g.flow)

    def __repr__(self) -> str:
        return repr(self.g.flow)


class CompiledMethod:
    """A compiled method of a struct: ``model.step(...)`` and ``model.step.vectorize(...)`` bound alike."""

    def __init__(self, compiled: Any):
        self.compiled = self.__wrapped__ = compiled
        self.__doc__ = compiled.__doc__

    def __get__(self, obj: Any, cls: Any = None) -> Any:
        return self.compiled if obj is None else BoundCompiled(self.compiled, obj)


def static_argnames(g: Any) -> list[str]:
    """Parameters that must be static: plain Python types and Static[...], not float/complex."""
    return [
        n for n, p in g.params.items()
        if isinstance(p.spec, StaticSpec) and (p.spec.explicit or p.spec.inner not in (float, complex))
    ]  # fmt: skip


_POLICIES = {
    "nothing": jax.checkpoint_policies.nothing_saveable,
    "everything": jax.checkpoint_policies.everything_saveable,
    "dots": jax.checkpoint_policies.dots_saveable,
    "dots_no_batch": jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
}


def remat(f: Any = None, /, *, policy: Any = None) -> Any:
    """Gradient checkpointing (``jax.checkpoint``) that knows the static arguments."""
    if f is None:
        return lambda g: remat(g, policy=policy)
    if isinstance(f, (staticmethod, classmethod)):
        return type(f)(remat(f.__func__, policy=policy))
    return _remat(f if isinstance(unwrap(f), Fn) else fn(f), True if policy is None else policy)


def _remat(f: Any, how: Any) -> Any:
    g: Any = unwrap(f)
    if isinstance(how, str) and how not in _POLICIES:
        raise coded("EX801", ValueError(f"remat must be True, a JAX policy or one of {sorted(_POLICIES)}, not {how!r}"))
    policy = None if how is True else _POLICIES.get(how, how) if isinstance(how, str) else how
    static = set(static_argnames(g))
    sig = g._sig

    @functools.wraps(f)
    def call(*args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        ba = sig.bind(*args, **kwargs)
        fixed = {n: v for n, v in ba.arguments.items() if n in static}
        dyn = {n: v for n, v in ba.arguments.items() if n not in static}

        def body(dyn: dict[str, Any]) -> Any:
            b = inspect.BoundArguments(sig, {n: fixed[n] if n in fixed else dyn[n] for n in ba.arguments})  # type: ignore[arg-type]
            return f(*b.args, **b.kwargs)

        return jax.checkpoint(body, policy=policy)(dyn)

    call.__signature__ = sig  # type: ignore[attr-defined]
    return call


class _Probe:
    def __call__(self, *args: Any, **kwargs: Any) -> int:
        return sys.getrefcount(args[0] if args else kwargs["a"])


class _ProbeViaFn:
    """The path of an ``@fn`` call to its ``_AutoDonate``: ``Fn.__call__`` -> ``JitCalls`` -> it."""

    def __call__(self, *args: Any, **kwargs: Any) -> int:
        return self.calls(args, kwargs)

    def calls(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> int:
        return _Probe()(*args, **kwargs)


def _held_once(via_fn: bool = False) -> tuple[int, int, int]:
    """Reference counts of an argument nothing else holds, seen from ``_AutoDonate.__call__``."""
    value, probe = object(), (_ProbeViaFn() if via_fn else _Probe())
    return probe(value), probe(value, k=1), probe(a=value)


class _AutoDonate:
    """``jax.jit`` that donates the arguments a call site reassigns: ``state = step(state, x)``."""

    def __init__(self, f: Any, g: Any, static: tuple[str, ...], options: dict[str, Any], via_fn: bool = False):
        self.f, self.static, self.options = f, static, options
        self.names = [n for n in g._sig.parameters]
        self.compiled: dict[tuple[str, ...], Any] = {}
        self.plain = self._variant(())
        self.sites: dict[tuple[Any, int], Any] = {}  # call site -> its plan (see _plan)
        self.base = _held_once(via_fn)
        functools.update_wrapper(self, f)

    def _variant(self, donate: tuple[str, ...]) -> Any:
        if donate not in self.compiled:
            self.compiled[donate] = jax.jit(
                self.f, static_argnames=self.static, donate_argnames=donate, **self.options
            )
        return self.compiled[donate]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        frame: Any = sys._getframe(1)
        while frame.f_globals.get("__name__", "").startswith("expex"):
            frame = frame.f_back  # through expex's own wrappers, to the user's call
        plan = self.sites.get((frame.f_code, frame.f_lasti), _UNSEEN)
        if plan is _UNSEEN:
            plan = self.sites[(frame.f_code, frame.f_lasti)] = self._plan(frame)
        if plan is None:  # this call site reassigns none of the arguments
            return self.plain(*args, **kwargs)
        positions, keywords, extra = plan
        plain, mixed, by_name = self.base
        base = (mixed if kwargs else plain) + extra
        donate = tuple(
            [n for i, n in positions if i < len(args) and sys.getrefcount(args[i]) <= base]
            + [k for k in keywords if k in kwargs and sys.getrefcount(kwargs[k]) <= by_name + extra]
        )
        return (self.compiled.get(donate) or self._variant(donate))(*args, **kwargs)

    def _plan(self, frame: Any) -> Any:
        """For a call site: the arguments it may donate (by position and keyword), or None."""
        positions, keywords = _reassigned(frame)
        named = tuple(
            (i, self.names[i]) for i in positions
            if i < len(self.names) and self.names[i] not in self.static
        )  # fmt: skip
        keywords = tuple(k for k in keywords if k in self.names and k not in self.static)
        if not named and not keywords:
            return None
        # module-level code reads its variables as globals, which holds one more reference
        return named, keywords, 0 if frame.f_code.co_flags & inspect.CO_OPTIMIZED else 1


_UNSEEN = object()
_SOURCES: dict[str, Any] = {}


def _reassigned(frame: Any) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Which arguments of the call running in ``frame`` its statement assigns back to."""
    code = frame.f_code
    try:
        line, _, col, _ = list(code.co_positions())[frame.f_lasti // 2]
        name = code.co_filename
        if name not in _SOURCES:
            _SOURCES[name] = ast.parse("".join(linecache.getlines(name)))
        tree = _SOURCES[name]
    except Exception:
        return (), ()
    for stmt in ast.walk(tree):
        if not isinstance(stmt, ast.Assign) or not (stmt.lineno <= (line or 0) <= (stmt.end_lineno or 0)):
            continue
        call = next(
            (n for n in ast.walk(stmt.value) if isinstance(n, ast.Call) and n.lineno == line and n.col_offset == col),
            None,
        )
        if call is None:
            continue
        targets = {n.id for t in stmt.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        positions = tuple(i for i, a in enumerate(call.args) if isinstance(a, ast.Name) and a.id in targets)
        keywords = tuple(
            k.arg for k in call.keywords if k.arg and isinstance(k.value, ast.Name) and k.value.id in targets
        )
        return positions, keywords
    return (), ()


def random(f: Callable[P, R], /) -> Fn[P, R]:
    """Give a function an implicit PRNG key: ``expex.key()`` inside it is fresh on every call."""
    return _flagged(f, "random")
