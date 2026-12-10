"""Implicit PRNG keys."""

import contextlib
import threading
from typing import Any, Iterator

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.core import Tracer

from . import stream
from .annotations.errors import StageError, coded
from .jax_private import trace_state_clean as _clean


def tracing() -> bool:
    """True inside any JAX transformation (jit, vmap, grad, scan, ...)."""
    return not _clean()


class KeyCtx:
    """A stream key plus a counter: draw ``n`` costs no hash. The key is derived lazily from ``(base, salt)``."""

    __slots__ = ("_base", "_salt", "_key", "n", "outside")

    def __init__(self, base: Any, salt: Any = None):
        self._base = base
        self._salt = salt
        self._key: Any = None
        self.n = 0
        #: Opened outside any JAX transformation (its key is a plain value).
        self.outside = not tracing()

    @property
    def key(self) -> Any:
        if self._key is None:
            base = self._base if self._salt is None else jr.fold_in(self._base, self._salt)
            self._key = stream.base(base)
        return self._key

    def next(self) -> Any:
        self.n += 1
        return stream.draw(self.key, self.n)


class _State(threading.local):
    def __init__(self) -> None:
        self.stack: list[KeyCtx] = []
        self.root: KeyCtx | None = None


_state = _State()


def _as_key(k: Any) -> Any:
    if isinstance(k, int):
        return jr.key(k)
    return k


def current() -> KeyCtx | None:
    """The innermost active key context, if any."""
    return _state.stack[-1] if _state.stack else None


def fresh(what: str = "expex.random.key()") -> Any:
    """A new key from the active context, or from the global key at top level."""
    ctx = current()
    if ctx is not None:
        if ctx.outside and tracing() and not isinstance(ctx._base, Tracer):
            raise coded("EX222", StageError(
                f"{what} needs a key, but the key in scope was set outside this "
                f"jit/vmap/grad, so inside it would be a constant: a compiled function "
                f"would draw the same numbers on every call.\n"
                f"    - pass the key to a random function (-> Random[...]):   f(x, key=key)\n"
                f"    - or open the scope inside the transformed function:   with expex.seed(key): ..."
            ))
        return ctx.next()
    if tracing():
        raise coded("EX221", StageError(
            f"{what} needs a key, but it is being traced (jit/vmap/grad/scan) with no key "
            f"in scope.\n"
            f"    The global key lives in Python, so inside a compiled function it would be "
            f"frozen into a constant and every call would draw the same numbers.\n"
            f"    - pass the key to a random function (-> Random[...]):   f(x, key=key)\n"
            f"    - or open a key scope inside the jitted function:   with expex.seed(key): ..."
        ))
    if _state.root is None:
        _state.root = KeyCtx(jr.key(0))
    return _state.root.next()


class seed:
    """Reset the global key; or, as ``with expex.seed(k):``, use ``k`` inside the block only.

    ``k`` is an int seed or a PRNG key. Called on its own, every later draw
    (``expex.random.normal(...)``, a ``-> Random[...]`` function called without ``key=``)
    comes from it. As a ``with`` block, the global key is left as it was and the
    block draws from ``k``; inside ``jax.jit``, give it a traced key.
    """

    __slots__ = ("_ctx", "_saved")

    def __init__(self, k: int | Any = 0) -> None:
        self._ctx = KeyCtx(_as_key(k))
        self._saved = _state.root
        _state.root = self._ctx

    def __enter__(self) -> None:
        _state.root = self._saved  # a block: the global key is not changed after all
        _state.stack.append(self._ctx)

    def __exit__(self, *exc: Any) -> None:
        _state.stack.pop()


def draw(f: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """``kwargs`` with a fresh key for a compiled call of a random function, unless one is given.

    The key is drawn here, outside the compiled code, so each call gets a new one.
    """
    if f.loose_key and "key" not in kwargs:
        return {**kwargs, "key": fresh(f"{f.name}()")}
    return kwargs


def own(f: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """The call with a fresh key for a random function's own ``key`` parameter, when it leaves the key out."""
    if not f.random or (i := f._key_at) is None:
        return args, kwargs
    if 0 <= i < len(args) and _is_key(args[i]):  # given positionally
        return args, kwargs
    if "key" in kwargs and not 0 <= i < len(args):
        return args, kwargs
    rest = {k: v for k, v in kwargs.items() if k != "key"}
    k = kwargs["key"] if "key" in kwargs else fresh(f"{f.name}()")
    if i < 0 or len(args) < i:
        return args, {**rest, "key": k}
    return (*args[:i], k, *args[i:]), rest


def _is_key(x: Any) -> bool:
    dtype = getattr(x, "dtype", None)
    return dtype is not None and jnp.issubdtype(dtype, jax.dtypes.prng_key)


@contextlib.contextmanager
def child(base: Any, salt: Any = None) -> Iterator[None]:
    """Internal: run a block in a context derived from ``(base, salt)``."""
    if base is None:
        yield
        return
    _state.stack.append(KeyCtx(base, salt))
    try:
        yield
    finally:
        _state.stack.pop()


def sub() -> Any:
    """Internal: a key for a nested construct, or None when no context is active."""
    ctx = current()
    return None if ctx is None else ctx.next()
