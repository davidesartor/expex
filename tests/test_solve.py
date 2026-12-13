"""Size arithmetic at a call: checked when it can be, solved for one unknown size when it must be."""

import jax.numpy as jnp
import pytest

from expex import ShapeError, check, f32
from expex._sizes import Size

# Arithmetic needs sizes as expex reads them (a function's type parameters); here they are built directly.
T, S, H, K = Size("T"), Size("S"), Size("H"), Size("K")


def test_checked():
    assert check(jnp.ones((3, 7)), f32[T, 2 * T + 1]) == {"T": 3}
    with pytest.raises(ShapeError, match=r"axis 1 should be T // 2 = 3 \(with T=7\), but is 4"):
        check(jnp.ones((7, 4)), f32[T, T // 2])
    check(jnp.ones((7, 1)), f32[T, T % 3])


def test_solved():
    assert check(jnp.ones(6), f32[H * K], H=2) == {"H": 2, "K": 3}
    assert check(jnp.ones(5), f32[T + S], T=2) == {"T": 2, "S": 3}
    assert check(jnp.ones(5), f32[T - S], T=7) == {"T": 7, "S": 2}
    assert check(jnp.ones(9), f32[2 * T + 1]) == {"T": 4}


def test_solved_in_any_order():
    # K appears before H is bound, and is solved once it is
    assert check(jnp.ones((6, 2)), f32[H * K, H]) == {"H": 2, "K": 3}


def test_no_solution():
    with pytest.raises(ShapeError, match="axis 0 is 7, which is not H \\* K for any K with H=3"):
        check(jnp.ones(7), f32[H * K], H=3)
    with pytest.raises(ShapeError, match="is 8, which is not 2 \\* T \\+ 1 for any T"):
        check(jnp.ones(8), f32[2 * T + 1])


def test_undecidable():
    with pytest.raises(ShapeError, match="H, K cannot be decided"):
        check(jnp.ones(6), f32[H * K])
    with pytest.raises(ShapeError, match="T cannot be decided"):
        check(jnp.ones(3), f32[T // 2])
