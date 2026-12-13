"""Sizes and size arithmetic as objects, and what is refused."""

import pytest

from expex import AnnotationError
from expex._sizes import Expr, Size, Unpacked

T, H, K = Size("T"), Size("H"), Size("K")


def test_arithmetic_builds_expressions():
    e = H * K
    assert isinstance(e, Expr) and e.op == "*" and e.left is H and e.right is K
    assert repr(T + 1) == "T + 1"
    assert repr(2 * T + 1) == "2 * T + 1"
    assert repr((T - 1) // 2) == "(T - 1) // 2"
    assert repr(T - (H - K)) == "T - (H - K)"
    assert repr(T % 3) == "T % 3"
    assert (H * K + T).names() == [H, K, T]


def test_variadic_unpacks():
    rest = Size("Rest", variadic=True)
    (u,) = [*rest]
    assert isinstance(u, Unpacked) and u.size is rest and repr(u) == "*Rest"
    with pytest.raises(AnnotationError, match="only a variadic"):
        [*T]


@pytest.mark.parametrize(
    "make, msg",
    [
        (lambda: T / 2, "T / 2"),
        (lambda: 2 / T, "2 / T"),
        (lambda: T**2, "T \\*\\* 2"),
        (lambda: -T, "-T"),
        (lambda: T < H, "T < H"),
        (lambda: T >= 2, "T >= 2"),
        (lambda: bool(T), "truth value"),
        (lambda: T and H, "truth value"),
        (lambda: T + 1.5, "sizes and integers"),
        (lambda: T + True, "sizes and integers"),
    ],
)
def test_refused(make, msg):
    with pytest.raises(AnnotationError, match=msg):
        make()


def test_sizes_are_not_callable():
    with pytest.raises(TypeError, match="is an annotation"):
        T()
