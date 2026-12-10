"""The decorator and its options: ``@fn``; compiled calls (``JitCalls``), ``remat`` (``wrap``)."""

import functools
import inspect
import weakref
from typing import Any, Callable, overload

import jax
import numpy as np

from .. import lowering
from . import batching, keys, precision
from .annotations.errors import coded
from .function import REGISTRY, BoundCompiled, Fn, P, R, config, returns_random, static_argnames, unwrap


@overload
def fn(f: Callable[P, R], /) -> Fn[P, R]: ...
@overload
def fn(
    *,
    jit: bool | None = None,
    vectorize: bool | str | None = None,
    remat: Any = False,
    donate: str | tuple[str, ...] = (),
    examples: dict[str, Any] | None = None,
    in_prover: bool = True,
    rewrite_control_flow: bool | None = None,
    compute_dtype: Any = None,
    passes: dict[str, Any] | None = None,
    **sizes: int,
) -> Callable[[Callable[P, R]], Fn[P, R]]: ...
def fn(
    f: Any = None,
    /,
    *,
    jit: bool | None = None,
    vectorize: bool | str | None = None,
    remat: Any = False,
    donate: str | tuple[str, ...] = (),
    examples: dict[str, Any] | None = None,
    in_prover: bool = True,
    rewrite_control_flow: bool | None = None,
    compute_dtype: Any = None,
    passes: dict[str, Any] | None = None,
    **sizes: int,
) -> Any:
    """Make a function's shape annotations real."""
    if isinstance(remat, str) and remat not in _POLICIES:
        raise coded("EX801", ValueError(f"remat must be True, a JAX policy or one of {sorted(_POLICIES)}, not {remat!r}"))
    own_passes = lowering.normalize(passes, "@expex.fn(passes=...)") if passes is not None else None

    def make(raw: Callable[..., Any]) -> Any:
        flags: dict[str, Any] = {}
        own = compute_dtype
        fixed = sizes
        if isinstance(raw, Fn):
            flags = {"auto_vectorize": raw.auto_vectorize, "jit": raw.jit, "donate": raw.donate, "passes": raw.passes}
            own = raw.compute_dtype if own is None else own
            fixed = {**{k: d.size for k, d in raw.fixed.items()}, **sizes}
            REGISTRY.discard(raw)
            raw = raw.raw
        elif (inner := getattr(raw, "__wrapped__", None)) is not None and (vectorize or returns_random(raw) or getattr(inner, "random", False)):
            what = "@expex.fn(vectorize=True)" if vectorize else "@expex.fn on a random function (-> Random[...])"
            raise coded("EX802", TypeError(
                f"{what} must go under @jax.jit / @jax.checkpoint (inside it would be "
                f"compiled once and repeat): put @expex.fn directly on the function, with "
                f"remat=..., which handles random functions, and let it compile."
            ))
        out = Fn(raw, in_prover=in_prover, rewrite_control_flow=rewrite_control_flow, examples=examples, sizes=fixed)
        vars(out).update(flags)
        if own is not None:
            precision.install(out, own)
        if vectorize is not None:
            out.auto_vectorize = vectorize
        if own_passes is not None:
            out.passes = {**(out.passes or {}), **own_passes} or None
        if jit is not None:
            out.jit = jit
        if donate:
            out.donate = donated(out, donate, "@expex.fn")
        if out.jit is False and out.donate:
            raise coded("EX801", TypeError("@expex.fn(donate=...) does not apply with jit=False"))
        out.remat = remat
        if not remat:
            return out
        return wrap(out, jit=out.jit if out.jit is not None else config.jit, remat=remat, donate=out.donate)

    if f is not None:
        return make(f)
    return make


def wrap(g: Fn[Any, Any], *, jit: bool, remat: Any = False, donate: tuple[str, ...] = ()) -> Any:
    """``g`` (and ``g.vectorize``) in ``jax.checkpoint`` and ``jax.jit``, with the static arguments of the signature.

    The result's ``.vectorize`` is ``g.vectorize`` wrapped the same way (never
    donated). A random ``g`` gets a fresh key per call, drawn outside the
    wrappers (``keys.draw``), unless ``key=`` is given.
    """
    static = tuple(static_argnames(g))
    call: Any = g
    vec: Any = _vectorizer(g)
    if remat:
        policy = None if remat is True else _POLICIES.get(remat, remat) if isinstance(remat, str) else remat
        call, vec = _remat(call, g, static, policy), _remat(vec, g, static, policy)
    if jit:
        call = jax.jit(call, static_argnames=static, donate_argnames=donate)
        vec = jax.jit(vec, static_argnames=static)
    if g.random:
        call, vec = _fresh_key(call, g), _fresh_key(vec, g)
    call.vectorize = vec  # f.vectorize(...) wrapped too
    return call


def _vectorizer(g: Fn[Any, Any]) -> Callable[..., Any]:
    """``g.vectorize``, as a function with ``g``'s signature (for ``jax.jit``)."""

    def vectorize(*args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        return g.vectorize(*args, **kwargs)

    vectorize.__signature__ = g._sig  # type: ignore[attr-defined]
    vectorize.__qualname__ = f"{g.name}.vectorize"
    return vectorize


def donated(g: Fn[Any, Any], donate: Any, who: str) -> tuple[str, ...]:
    """``donate=``: the names of parameters of ``g`` (a string, or a tuple or list of them)."""
    names = (donate,) if isinstance(donate, str) else donate
    if not isinstance(names, (tuple, list)) or not all(isinstance(n, str) for n in names):
        raise coded("EX801", TypeError(f"{who}(donate=...) takes parameter names, a string or a tuple of them, not {donate!r}."))
    for n in names:
        if n not in g.params:
            raise coded("EX801", ValueError(
                f"{who}(donate={donate!r}): {g.name}() has no parameter {n!r}; its parameters are "
                f"{', '.join(g.params)}. Name the parameters whose buffers the call may reuse, "
                f"e.g. donate=('state',) for state = step(state, batch)."
            ))
    return tuple(names)


def _stateful(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    """A Flax NNX object among the arguments: its state updates in place, which a compiled call would lose."""
    for v in args:
        t = type(v)
        if (hit := _NNX.get(t)) is None:
            hit = _NNX[t] = any(c.__module__.startswith("flax.nnx") for c in t.__mro__)
        if hit:
            return True
    return bool(kwargs) and _stateful(tuple(kwargs.values()), {})


_NNX: dict[type, bool] = {}


class JitCalls:
    """The compiled calls of an ``@fn`` under ``jit`` (``expex.config.jit``, on by default)."""

    def __init__(self, g: Fn[Any, Any]):
        self.owner = weakref.ref(g)
        self.jits: dict[Any, Any] = {}
        self.off = False
        self.epoch, self.last = -1, None  # the settings' epoch (``Config._epoch``) and the compiled call for it

    def __call__(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        __tracebackhide__ = True
        g = self.owner()
        assert g is not None
        if self.off or _stateful(args, kwargs) or (not g.jit and self._numbers(g, args, kwargs)):
            return g._direct(args, kwargs)
        compiled = self.last
        if self.epoch != type(config)._epoch or compiled is None:
            settings = (tuple(v for k, v in vars(config).items() if k != "passes"), type(config)._vectorize_set)
            try:
                compiled = self.jits.get(settings) or self._build(g, settings)
            except TypeError:  # a setting that cannot be a cache key
                return g._direct(args, kwargs)
            self.epoch, self.last = type(config)._epoch, compiled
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
        self.last = None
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
        out: Any = jax.jit(body, static_argnames=static, donate_argnames=g.donate)
        out = _fresh_key(out, g) if g.random else out
        self.jits[settings] = out
        return out


def _fresh_key(compiled: Any, g: Fn[Any, Any]) -> Any:
    """A compiled random function that draws a fresh key outside the compiled code, unless given one."""

    @functools.wraps(compiled)
    def call(*args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        args, kwargs = keys.own(g, args, keys.draw(g, kwargs))
        return compiled(*args, **kwargs)

    return call


class CompiledMethod:
    """A compiled method of a struct: ``model.step(...)`` and ``model.step.vectorize(...)`` bound alike."""

    def __init__(self, compiled: Any):
        self.compiled = self.__wrapped__ = compiled
        self.__doc__ = compiled.__doc__

    def __get__(self, obj: Any, cls: Any = None) -> Any:
        return self.compiled if obj is None else BoundCompiled(self.compiled, obj)


_POLICIES = {
    "nothing": jax.checkpoint_policies.nothing_saveable,
    "everything": jax.checkpoint_policies.everything_saveable,
    "dots": jax.checkpoint_policies.dots_saveable,
    "dots_no_batch": jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
}


def _remat(f: Any, g: Fn[Any, Any], static: tuple[str, ...], policy: Any) -> Any:
    """``jax.checkpoint`` of ``f`` (with ``g``'s signature), its static arguments kept as Python values."""
    sig = g._sig

    @functools.wraps(f)
    def call(*args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        extra = {"key": kwargs.pop("key")} if g.loose_key and "key" in kwargs else {}
        ba = sig.bind(*args, **kwargs)
        fixed = {n: v for n, v in ba.arguments.items() if n in static}
        dyn = {n: v for n, v in ba.arguments.items() if n not in static}

        def body(dyn: dict[str, Any], extra: dict[str, Any]) -> Any:
            b = inspect.BoundArguments(sig, {n: fixed[n] if n in fixed else dyn[n] for n in ba.arguments})  # type: ignore[arg-type]
            return f(*b.args, **b.kwargs, **extra)

        return jax.checkpoint(body, policy=policy)(dyn, extra)

    call.__signature__ = sig  # type: ignore[attr-defined]
    return call
