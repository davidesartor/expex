"""Sizes by name inside an ``@fn``: ``jnp.zeros((B, T))``, ``H = heads``."""

import typing
from typing import Any

from ..annotations.errors import ShapeError, coded
from ..annotations.sym import fixed_param
from ..annotations.types import Dim


def axis_name(v: Any) -> str | None:
    """The axis a value names, or None if it is not an axis name."""
    if isinstance(v, typing.TypeVar):
        return v.__name__
    if isinstance(v, typing.TypeVarTuple):
        return "*" + v.__name__
    if isinstance(v, type) and issubclass(v, Dim) and v is not Dim:
        return v.__name__
    return None


def _size_of(name: str, env: Any, fn: Any) -> Any:
    """The size ``name`` has in this call: bound by the arguments, or defined (H = heads)."""
    if env is None:
        return None
    if name in env.dims:
        return env.dims[name]
    expr = getattr(fn, "defs", {}).get(name)
    if expr is None:
        return None
    values = {n: _size_of(n, env, fn) for n in expr.names}  # R = H // G, with G = groups
    return None if any(v is None for v in values.values()) else expr(values)


def dim_(name: str) -> Any:
    """A size defined in the body (``H = heads``): a name for it, like a type parameter."""
    return typing.TypeVar(name)  # type: ignore[misc]  # pyright: ignore[reportGeneralTypeIssues]


def lifted_(i: int) -> bool:
    """Is the body's ``i``-th leading assert checked as a constraint (so the body skips it)?"""
    from .ops import CALLS

    return bool(CALLS.stack) and i in getattr(CALLS.stack[-1][1], "_lifted", ())


def call_() -> Any:
    """The running ``@fn`` call, for the functions defined in its body to see its sizes."""
    from .ops import CALLS

    return CALLS.stack[-1] if CALLS.stack else None


def size_(name: Any, call: Any = None) -> Any:
    """``T`` used as a value inside an ``@fn``: its size in the current call."""
    from .ops import CALLS

    n = axis_name(name)
    if n is None:
        return name  # not a size name after all (e.g. rebound in an enclosing scope)
    if call is None and not CALLS.stack:
        raise coded("EX407", ShapeError(
            f"the size {n} is only known inside an @fn call."
        ))
    env, fn = call or CALLS.stack[-1]
    if n.startswith("*"):
        if n[1:] in env.vars:
            return tuple(env.vars[n[1:]])
    else:
        v = _size_of(n, env, fn)
        if v is not None:
            return v
        if isinstance(name, type) and issubclass(name, Dim) and name.size is not None:
            return name.size  # a fixed size (class Rows(Dim, size=6)) is known everywhere
        if isinstance(name, typing.TypeVar) and (size := _fixed_size(name)) is not None:
            return size  # def f[R = 6]: R is 6 everywhere
    raise coded("EX407", ShapeError(
        f"{getattr(fn, 'name', '?')}(): the size {n.lstrip('*')} is not known in this call: only sizes that appear in "
        f"the arguments, or are computed from them in an annotation, are known inside "
        f"the body."
    ))


def _fixed_size(v: Any) -> int | None:
    """The size of a fixed axis name: ``class Rows(Dim, size=6)``, or ``def f[R = 6]``'s R."""
    if isinstance(v, typing.TypeVar):
        dim = fixed_param(v)
        return None if dim is None else getattr(dim, "size")
    return getattr(v, "size", None)
