"""``compile_eager_maps``: an eager mapped call runs compiled from its second call with the same shapes.

Python side effects in the body then happen only on the first two calls with a signature. See ``docs/performance.md``.
"""

import weakref
from typing import TYPE_CHECKING, Any

import jax
import numpy as np
from jax.core import Tracer

from . import Pass, fired, key, register

if TYPE_CHECKING:
    from ..core.function import Fn

# Eager mapped calls were compiled this way before the pass layer.
PASS = register(Pass(
    name="compile_eager_maps",
    description="an eager mapped call (outside jax.jit) runs as one compiled jax.jit of the mapped call "
                "from its second call with the same shapes",
))  # fmt: skip

#: Returned by :meth:`Compiled.call` when the call is not run compiled: the core runs it.
UNCACHED = object()
#: How many abstract signatures a function is compiled for before it stops caching.
MAX_SIGNATURES = 32


def call(f: "Fn[Any, Any]", auto: bool, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Run an eager mapped call compiled, if it has been seen before with this signature; else :data:`UNCACHED`."""
    return Compiled.of(f, auto).call(args, kwargs)


class Compiled:
    """The compiled eager calls of one function: ``jax.jit`` of its mapped call.

    The first call with an abstract signature runs as before (traced op by op
    under ``vmap``); later ones run the compiled function. Nothing is cached
    while a call hook (a diagram, ``watch``) is installed, or when an argument
    cannot be part of a cache key. If the function turns out not to trace under
    ``jit`` (it reads a mapped-over argument's value, or draws a key from a scope
    opened outside), it is never compiled again.
    """

    def __init__(self, f: "Fn[Any, Any]", auto: bool):
        self.owner = weakref.ref(f)
        self.auto = auto
        self.seen: set[Any] = set()
        self.jits: dict[Any, Any] = {}
        self.off = False

    @staticmethod
    def of(f: "Fn[Any, Any]", auto: bool) -> "Compiled":
        slot = "_compiled_auto" if auto else "_compiled"
        c = vars(f).get(slot)
        if c is None or c.owner() is not f:  # absent, or copied along with the Fn
            c = Compiled(f, auto)
            vars(f)[slot] = c
        return c

    def call(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        __tracebackhide__ = True
        from ..core import keys
        from ..core.annotations.errors import ShapeError, StageError
        from ..core.function import CALL_HOOK, config

        if self.off or CALL_HOOK.get() is not None:
            return UNCACHED
        f = self.owner()
        assert f is not None
        settings = (config.checked, config.lower_loops, config.notes, config.vectorize, key())
        sig = _signature(args, kwargs, settings)
        if sig is None:
            return UNCACHED
        if sig not in self.seen:
            if len(self.seen) >= MAX_SIGNATURES:
                self.off = True
            self.seen.add(sig)
            return UNCACHED
        kwargs = keys.draw(f, kwargs)  # drawn outside the compiled code, as with jit=True
        compiled = self.jits.get(settings) or self._build(f, settings)
        try:
            return compiled(*args, **kwargs)
        except (StageError, ShapeError, TypeError):
            # raised while tracing for jit (an argument jit cannot take, a value read
            # in Python, a key from outside): nothing ran, so run it as before, always
            self.off = True
            self.jits.clear()
            return UNCACHED

    def _build(self, f: "Fn[Any, Any]", settings: Any) -> Any:
        from ..core.batching import mapped
        from ..core.function import static_argnames

        fired("compile_eager_maps", f)
        compiled = jax.jit(mapped(f, self.auto), static_argnames=tuple(static_argnames(f)))
        self.jits[settings] = compiled
        return compiled


def _signature(args: tuple[Any, ...], kwargs: dict[str, Any], settings: Any) -> Any:
    """A hashable abstract signature of a call (shapes and dtypes, static values), or None."""
    try:
        leaves, tree = jax.tree.flatten((args, kwargs))
        out: list[Any] = [tree, settings]
        for x in leaves:
            if isinstance(x, Tracer):
                return None
            if isinstance(x, (jax.Array, np.ndarray, np.generic)):
                out.append((x.shape, x.dtype, getattr(x, "weak_type", False)))
            elif isinstance(x, (float, complex)):
                out.append(type(x))
            else:
                hash(x)
                out.append((type(x), x))
        sig = tuple(out)
        hash(sig)
        return sig
    except Exception:
        return None
