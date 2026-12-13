"""Matching values against specs: dtypes, shapes, and the sizes they bind."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._errors import Mismatch
from ._sizes import Expr, Size, Unpacked
from ._spec import ANY, ArraySpec, Spec
from ._types import KeyDType, is_key, short_dtype


def describe(value: Any) -> str:
    """A value as it would be annotated: ``f32[3, 4]``, ``int``, ``dict``."""
    shape = getattr(value, "shape", None)
    dtype = getattr(value, "dtype", None)
    if shape is not None and dtype is not None:
        try:
            return f"{short_dtype(dtype)}[{', '.join(str(d) for d in shape)}]"
        except TypeError:
            pass
    if isinstance(value, (bool, int, float, complex)):
        return f"{type(value).__name__} {value!r}"
    return type(value).__qualname__


class Env:
    """The sizes bound so far in one call, with where each was bound."""

    def __init__(self, preset: dict[Size, Any] | None = None):
        self.values: dict[Size, Any] = dict(preset or {})
        self.origin: dict[Size, str] = {}

    # -- sizes

    def value(self, s: Size) -> Any:
        if s.fixed is not None:
            return s.fixed
        return self.values.get(s)

    def where(self, s: Size) -> str:
        if s.fixed is not None:
            return "fixed"
        o = self.origin.get(s)
        return f"from {o}" if o else "bound earlier"

    def evaluate(self, e: Any) -> Any:
        if isinstance(e, int):
            return e
        if isinstance(e, Size):
            return self.value(e)
        l, r = self.evaluate(e.left), self.evaluate(e.right)
        if l is None or r is None:
            return None
        if e.op in ("//", "%") and r == 0:
            return None
        return Expr.OPS[e.op](l, r)

    def unknown(self, e: Any) -> list[Size]:
        if isinstance(e, Size):
            return [] if self.value(e) is not None else [e]
        if isinstance(e, Expr):
            out: list[Size] = []
            for n in e.names():
                if self.value(n) is None and n not in out:
                    out.append(n)
            return out
        return []

    def bind(self, s: Size, v: Any, origin: str) -> None:
        self.values[s] = v
        self.origin[s] = origin

    def size(self, d: Any, actual: int, origin: str, spec: Any, value: Any, path: str) -> None:
        """One axis: ``d`` (a number, a size or an expression) against its actual length."""
        if d is ANY:
            return
        if isinstance(d, int):
            if actual != d:
                raise Mismatch(f"{origin} should be {d}, but is {actual}.", path, spec, value)
            return
        if isinstance(d, Size):
            known = self.value(d)
            if known is None:
                self.bind(d, actual, f"{_arg(path)} {origin}")
            elif known != actual:
                raise Mismatch(f"{origin} should be {d.name} = {known} ({self.where(d)}), but is {actual}.", path, spec, value)
            return
        # an expression
        v = self.evaluate(d)
        if v is not None:
            if v != actual:
                raise Mismatch(f"{origin} should be {d!r} = {v} ({self._with(d)}), but is {actual}.", path, spec, value)
            return
        names = ", ".join(n.name for n in self.unknown(d))
        raise Mismatch(f"{origin} is {actual}, as {d!r}, but {names} is not known here.", path, spec, value)

    def _with(self, e: Expr) -> str:
        seen: list[Size] = []
        for n in e.names():
            if n not in seen:
                seen.append(n)
        return "with " + ", ".join(f"{n.name}={self.value(n)}" for n in seen)

# ---------------------------------------------------------------------------
# Matching


def _shape_dtype(value: Any) -> tuple[tuple[int, ...], Any] | None:
    try:
        shape, dtype = value.shape, value.dtype
    except AttributeError:
        return None
    try:
        return tuple(shape), dtype
    except TypeError:
        return None


def match(spec: Spec, value: Any, env: Env, path: str) -> None:
    if not spec.checks:
        return
    if isinstance(spec, ArraySpec):
        _match_array(spec, value, env, path)


def _match_array(spec: ArraySpec, value: Any, env: Env, path: str) -> None:
    sd = _shape_dtype(value)
    if sd is None:
        scalars = spec.dtype.scalars
        if scalars and not spec.dims and isinstance(value, scalars):
            if bool in scalars or not isinstance(value, bool):
                return
        raise Mismatch(f"expected an array {spec.written}, got {describe(value)}.", path, spec, value)
    shape, dtype = sd
    kind = spec.dtype
    if kind.dtype is not None:  # an exact dtype: the common case
        if dtype != kind.dtype:
            raise Mismatch(f"the dtype should be {kind.name}, but is {short_dtype(dtype)}.", path, spec, value)
    elif not kind.accepts(dtype):
        if isinstance(kind, KeyDType) and not is_key(dtype) and np.dtype(dtype) == np.uint32 and shape and shape[-1] == 2:
            shape = shape[:-1]  # a raw uint32[..., 2] key
        elif isinstance(kind, KeyDType):
            raise Mismatch(f"expected a key array, got {describe(value)}.", path, spec, value)
        else:
            raise Mismatch(f"the dtype should be {kind.name}, but is {short_dtype(dtype)}.", path, spec, value)
    dims = spec.dims
    var = spec.var
    if var is None:
        if len(shape) != len(dims):
            raise Mismatch(_rank_reason(len(dims), len(shape)), path, spec, value)
        for i, d in enumerate(dims):
            if d.__class__ is int:
                if shape[i] != d:
                    raise Mismatch(f"axis {i} should be {d}, but is {shape[i]}.", path, spec, value)
            else:
                env.size(d, shape[i], f"axis {i}", spec, value, path)
        return
    fixed = len(dims) - 1
    if len(shape) < fixed:
        raise Mismatch(_rank_reason(fixed, len(shape), at_least=True), path, spec, value)
    tail = len(dims) - var - 1
    middle = tuple(shape[var : len(shape) - tail])
    d = dims[var]
    if isinstance(d, Unpacked):
        known = env.value(d.size)
        where = f"axes {var}..{var + len(middle) - 1}" if middle else f"no axes at {var}"
        if known is None:
            env.bind(d.size, middle, f"{_arg(path)} {where}")
        elif tuple(known) != middle:
            raise Mismatch(
                f"*{d.size.name} should be {_tuple(known)} ({_arg_origin(env, d.size)}), but is {_tuple(middle)}.",
                path,
                spec,
                value,
            )
    for i in range(var):
        env.size(dims[i], shape[i], f"axis {i}", spec, value, path)
    for j in range(tail):
        i = len(shape) - tail + j
        env.size(dims[var + 1 + j], shape[i], f"axis {i}", spec, value, path)


def _rank_reason(want: int, got: int, at_least: bool = False) -> str:
    axes = lambda n: f"{n} ax{'i' if n == 1 else 'e'}s"  # noqa: E731
    return f"expected {'at least ' if at_least else ''}{axes(want)}, got {axes(got)}."


def _arg(path: str) -> str:
    return f"`{path}`" if path else "the value"


def _arg_origin(env: Env, s: Size) -> str:
    o = env.origin.get(s)
    return f"from {o}" if o else "bound earlier"


def _tuple(t: Any) -> str:
    return "(" + ", ".join(map(str, t)) + ("," if len(t) == 1 else "") + ")"
