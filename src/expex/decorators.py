"""The ``@fn`` decorator."""

from typing import Any, Callable, overload

from .function import Fn, P, R


@overload
def fn(f: Callable[P, R], /) -> Fn[P, R]: ...
@overload
def fn() -> Callable[[Callable[P, R]], Fn[P, R]]: ...
def fn(f: Any = None, /) -> Any:
    """Make a function's shape annotations real."""
    def wrap(raw: Callable[..., Any]) -> Fn[Any, Any]:
        return Fn(raw.raw if isinstance(raw, Fn) else raw)

    if f is not None:
        return wrap(f)
    return wrap
