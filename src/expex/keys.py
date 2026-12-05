"""Implicit PRNG keys.

A *key context* holds a key and a counter. ``key()`` returns
``fold_in(context key, counter)`` and bumps the counter, so every draw gets a
distinct key without the user threading and splitting keys by hand.

Contexts nest: a ``@expex.fn(random=True)`` function, each branch of a converted
``if`` and each iteration of a converted loop gets a child context derived
from its parent, so results are the same whether the code runs eagerly, under
``jit``, as a ``scan`` or as a ``vmap``.

The root of the chain is either a ``with seed(key):`` block or the global
key (``seed(n)`` called on its own). The global key is Python state, so it may only be
consumed outside of JAX transformations; inside ``jit`` it would be baked into
the compiled function as a constant.
"""

import contextlib
import threading
from typing import Any, Iterator

import jax.random as jr
from jax.core import Tracer

from .annotations.errors import StageError, coded

try:  # private, but there is no public equivalent
    from jax._src.core import trace_state_clean as _clean
except Exception:  # pragma: no cover

    def _clean() -> bool:
        return True


def tracing() -> bool:
    """True inside any JAX transformation (jit, vmap, grad, scan, ...)."""
    return not _clean()


class KeyCtx:
    """A key plus a counter. The key is derived lazily from ``(base, salt)``."""

    __slots__ = ("_base", "_salt", "_key", "n", "outside")

    def __init__(self, base: Any, salt: Any = None):
        self._base = base
        self._salt = salt
        self._key = base if salt is None else None
        self.n = 0
        #: Opened outside any JAX transformation (its key is a plain value).
        self.outside = not tracing()

    @property
    def key(self) -> Any:
        if self._key is None:
            self._key = jr.fold_in(self._base, self._salt)
        return self._key

    def next(self) -> Any:
        k = jr.fold_in(self.key, self.n)
        self.n += 1
        return k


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


def fresh(what: str = "expex.key()") -> Any:
    """A new key from the active context, or from the global key at top level."""
    ctx = current()
    if ctx is not None:
        if ctx.outside and tracing() and not isinstance(ctx.key, Tracer):
            raise coded("EX222", StageError(
                f"{what} needs a key, but the key in scope was set outside this "
                f"jit/vmap/grad, so inside it would be a constant: a compiled function "
                f"would draw the same numbers on every call.\n"
                f"    - pass the key to a random=True function:   f(x, key=key)\n"
                f"    - or open the scope inside the transformed function:   with expex.seed(key): ..."
            ))
        return ctx.next()
    if tracing():
        raise coded("EX221", StageError(
            f"{what} needs a key, but it is being traced (jit/vmap/grad/scan) with no key "
            f"in scope.\n"
            f"    The global key lives in Python, so inside a compiled function it would be "
            f"frozen into a constant and every call would draw the same numbers.\n"
            f"    - pass the key to a random=True function:   f(x, key=key)\n"
            f"    - or open a key scope inside the jitted function:   with expex.seed(key): ..."
        ))
    if _state.root is None:
        _state.root = KeyCtx(jr.key(0))
    return _state.root.next()


def key() -> Any:
    """A fresh PRNG key. Each call returns a different one."""
    return fresh()


class seed:
    """Reset the global key; or, as ``with expex.seed(k):``, use ``k`` inside the block only.

    ``k`` is an int seed or a PRNG key. Called on its own, every later
    ``expex.key()`` (and every ``random=True`` function called without ``key=``)
    draws from it. As a ``with`` block, the global key is left as it was and the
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
    if f.random and "key" not in kwargs and "key" not in f.params:
        return {**kwargs, "key": fresh(f"{f.name}()")}
    return kwargs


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
