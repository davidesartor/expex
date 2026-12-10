"""The keyless `jax.random` samplers that `expex.random` re-exports."""

import functools
import inspect
from typing import Any

import jax.random as jr

from . import keys

#: jax.random functions that make or handle keys rather than draw numbers.
_KEY_TOOLS = {"key", "PRNGKey", "split", "fold_in", "clone", "key_data", "key_impl", "wrap_key_data", "key_dtype"}


def key(seed: Any = None) -> Any:
    """``jax.random.key(seed)``; with no seed, a fresh key from the stream in scope."""
    return keys.fresh("expex.random.key()") if seed is None else jr.key(seed)


def _keyless(name: str, sample: Any) -> Any:
    @functools.wraps(sample)
    def draw(*args: Any, key: Any = None, **kwargs: Any) -> Any:
        return sample(keys.fresh(f"expex.random.{name}()") if key is None else key, *args, **kwargs)

    params = list(inspect.signature(sample).parameters.values())
    draw.__signature__ = inspect.Signature([*params[1:], params[0].replace(kind=inspect.Parameter.KEYWORD_ONLY, default=None)])  # type: ignore[attr-defined]
    return draw


def _samplers() -> dict[str, Any]:
    out = {}
    for name in getattr(jr, "__all__", None) or dir(jr):
        f = getattr(jr, name, None)
        if name.startswith("_") or name in _KEY_TOOLS or not callable(f):
            continue
        try:
            first = next(iter(inspect.signature(f).parameters), None)
        except (TypeError, ValueError):
            continue
        if first == "key":
            out[name] = _keyless(name, f)
    return out


_SAMPLERS = _samplers()
globals().update(_SAMPLERS)
__all__ = ["key", *sorted(_SAMPLERS)]  # pyright: ignore[reportUnsupportedDunderAll]
