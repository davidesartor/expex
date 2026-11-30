"""The decorators and their options: ``@fn``, ``@random``."""

import copy
from typing import Any, Callable, overload

from .annotations.errors import coded
from .annotations.spec import StaticSpec
from .function import REGISTRY, Fn, P, Param, R


@overload
def fn(f: Callable[P, R], /) -> Fn[P, R]: ...
@overload
def fn(
    *,
    vectorize: bool | None = None,
    random: bool = False,
    examples: dict[str, Any] | None = None,
    in_prover: bool = True,
    rewrite_control_flow: bool | None = None,
) -> Callable[[Callable[P, R]], Fn[P, R]]: ...
def fn(
    f: Any = None,
    /,
    *,
    vectorize: bool | None = None,
    random: bool = False,
    examples: dict[str, Any] | None = None,
    in_prover: bool = True,
    rewrite_control_flow: bool | None = None,
) -> Any:
    """Make a function's shape annotations real."""
    def wrap(raw: Callable[..., Any]) -> Fn[Any, Any]:
        flags: dict[str, bool | None] = {}
        if isinstance(raw, Fn):
            flags = {"random": raw.random, "auto_vectorize": raw.auto_vectorize}
            REGISTRY.discard(raw)
            raw = raw.raw
        out = Fn(raw, in_prover=in_prover, rewrite_control_flow=rewrite_control_flow, examples=examples)
        vars(out).update(flags)
        if random:
            out.random = True
        if vectorize is not None:
            out.auto_vectorize = vectorize
        return out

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
        REGISTRY.discard(f)
    else:
        g = fn(f)
    setattr(g, flag, True)
    REGISTRY.add(g)
    return g



def static_argnames(g: Any) -> list[str]:
    """Parameters that must be static: plain Python types and Static[...], not float/complex."""
    return [
        n for n, p in g.params.items()
        if isinstance(p.spec, StaticSpec) and (p.spec.explicit or p.spec.inner not in (float, complex))
    ]  # fmt: skip


def random(f: Callable[P, R], /) -> Fn[P, R]:
    """Give a function an implicit PRNG key: ``expex.key()`` inside it is fresh on every call."""
    return _flagged(f, "random")
