"""Sizes: the stand-ins for type parameters while annotations are read.

In ``def f[T](x: f32[T + 1])``, expex evaluates the annotation with ``T`` replaced by a
:class:`Size`, so ``T + 1`` builds an :class:`Expr` it can inspect instead of failing.
"""

from __future__ import annotations

import operator
from typing import Any

from ._errors import AnnotationError


def _not_a_type(self: Any, *args: Any, **kwargs: Any) -> Any:
    raise TypeError(f"{self!r} is an annotation, not a callable")


class _SizeOps:
    """Arithmetic on sizes: ``+ - * // %`` build an :class:`Expr`; anything else is refused."""

    __slots__ = ()

    def _op(self, op: str, other: Any, swap: bool = False) -> Expr:
        other = _size_operand(other, op)
        return Expr(op, other, self) if swap else Expr(op, self, other)

    def __add__(self, o: Any) -> Expr:
        return self._op("+", o)

    def __radd__(self, o: Any) -> Expr:
        return self._op("+", o, True)

    def __sub__(self, o: Any) -> Expr:
        return self._op("-", o)

    def __rsub__(self, o: Any) -> Expr:
        return self._op("-", o, True)

    def __mul__(self, o: Any) -> Expr:
        return self._op("*", o)

    def __rmul__(self, o: Any) -> Expr:
        return self._op("*", o, True)

    def __floordiv__(self, o: Any) -> Expr:
        return self._op("//", o)

    def __rfloordiv__(self, o: Any) -> Expr:
        return self._op("//", o, True)

    def __mod__(self, o: Any) -> Expr:
        return self._op("%", o)

    def __rmod__(self, o: Any) -> Expr:
        return self._op("%", o, True)

    def _refuse(self, what: str) -> Any:
        raise AnnotationError(
            f"`{what}` is not size arithmetic: a size is an integer, and an annotation may use "
            "+, -, *, // and % on sizes (`f32[T + 1]`, `f32[H * K]`)"
        )

    def __truediv__(self, o: Any) -> Any:
        return self._refuse(f"{self} / {o}")

    def __rtruediv__(self, o: Any) -> Any:
        return self._refuse(f"{o} / {self}")

    def __pow__(self, o: Any) -> Any:
        return self._refuse(f"{self} ** {o}")

    def __rpow__(self, o: Any) -> Any:
        return self._refuse(f"{o} ** {self}")

    def __neg__(self) -> Any:
        return self._refuse(f"-{self}")

    def __lt__(self, o: Any) -> Any:
        return self._refuse(f"{self} < {o}")

    def __le__(self, o: Any) -> Any:
        return self._refuse(f"{self} <= {o}")

    def __gt__(self, o: Any) -> Any:
        return self._refuse(f"{self} > {o}")

    def __ge__(self, o: Any) -> Any:
        return self._refuse(f"{self} >= {o}")

    def __bool__(self) -> bool:
        raise AnnotationError(
            f"`{self}` was used as a truth value (`and`, `or`, `not` or `if` in an annotation): "
            "Python decides those before expex reads the annotation, so they cannot describe a size"
        )

    __call__ = _not_a_type


def _size_operand(x: Any, op: str) -> Any:
    if isinstance(x, (Size, Expr)):
        return x
    if isinstance(x, int) and not isinstance(x, bool):
        return x
    raise AnnotationError(f"`{op} {x!r}`: size arithmetic takes sizes and integers")


class Size(_SizeOps):
    """A named size: the stand-in for a type parameter while annotations are read.

    ``fixed`` is the size a parameter is pinned to (``def f[R: Literal[6]]``); ``variadic``
    marks a ``*Rest`` parameter, which stands for any number of axes.
    """

    __slots__ = ("name", "fixed", "variadic", "param")

    def __init__(self, name: str, fixed: int | None = None, variadic: bool = False, param: Any = None):
        self.name = name
        self.fixed = fixed
        self.variadic = variadic
        self.param = param  # the TypeVar / TypeVarTuple this stands for, if any

    def __iter__(self) -> Any:
        if not self.variadic:
            raise AnnotationError(f"`*{self.name}`: only a variadic parameter (`*{self.name}`) unpacks")
        yield Unpacked(self)

    def __repr__(self) -> str:
        return self.name

    __hash__ = object.__hash__


class Expr(_SizeOps):
    """Arithmetic on sizes, such as ``T + 1`` or ``H * K``."""

    __slots__ = ("op", "left", "right")

    OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "//": operator.floordiv, "%": operator.mod}
    PREC = {"+": 1, "-": 1, "*": 2, "//": 2, "%": 2}

    def __init__(self, op: str, left: Any, right: Any):
        self.op = op
        self.left = left
        self.right = right

    def names(self) -> list[Size]:
        out: list[Size] = []
        for side in (self.left, self.right):
            if isinstance(side, Size):
                out.append(side)
            elif isinstance(side, Expr):
                out.extend(side.names())
        return out

    def __repr__(self) -> str:
        def side(x: Any, right: bool) -> str:
            if isinstance(x, Expr):
                p, q = Expr.PREC[x.op], Expr.PREC[self.op]
                if p < q or (right and p == q):
                    return f"({x!r})"
            return repr(x)

        return f"{side(self.left, False)} {self.op} {side(self.right, True)}"

    __hash__ = object.__hash__


class Unpacked:
    """``*Rest`` inside ``f32[*Rest, D]``."""

    __slots__ = ("size",)

    def __init__(self, size: Size):
        self.size = size

    def __repr__(self) -> str:
        return f"*{self.size.name}"
