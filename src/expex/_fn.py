"""``expex.check``: a value against an annotation."""

from __future__ import annotations

from typing import Any

from ._check import Env, describe, match
from ._errors import AnnotationError, Mismatch, ShapeError
from ._sizes import Size
from ._spec import Parser, axis_sizes, written


def check(value: Any, annotation: Any, **sizes: int | tuple[int, ...]) -> dict[str, Any]:
    """Check ``value`` against ``annotation`` and return the sizes it binds.

    >>> check(x, f32[Any, 3])
    >>> check(x, f32[N, 3], N=4)   # N = TypeVar("N"); a size given in advance must match
    """
    table: dict[Any, Any] = {}
    try:
        spec = Parser(table).parse(annotation)
    except AnnotationError as e:
        raise AnnotationError(f"check(): {e}") from None
    env = Env()
    names: dict[str, list[Size]] = {}
    for s in axis_sizes(spec, set()):
        names.setdefault(s.name, []).append(s)
    for k, v in sizes.items():
        for s in names.get(k, []):
            env.bind(s, v if isinstance(v, tuple) else int(v), "given")
    try:
        match(spec, value, env, "")
        env.resolve(final=True)
    except Mismatch as m:
        where = f" at `{m.path}`" if m.path else ""
        raise ShapeError(
            f"the value does not match {written(annotation)}{where}.\n\n"
            f"    received  {describe(m.value)}\n\n    {m.reason}"
        ) from None
    return {s.name: v for s, v in env.values.items()}
