"""``jax.random`` without the key: each call draws a fresh key from the stream in scope."""

from typing import TYPE_CHECKING, Any

from .core.sampling import *  # noqa: F403
from .core.sampling import __all__  # noqa: F401

if TYPE_CHECKING:

    def __getattr__(name: str) -> Any: ...  # the samplers are made from jax.random at import
