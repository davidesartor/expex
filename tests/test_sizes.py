"""Sizes in a checked function: bound across arguments, checked in the result, ints in the body."""

from typing import Literal

import jax.numpy as jnp
import pytest

import expex
from expex import AnnotationError, ShapeError, f32, i32


def test_bound_consistently_across_arguments():
    @expex.fn
    def f[B, T, D](x: f32[B, T, D], m: i32[B, T]) -> f32[B, D]:
        return x.sum(1)

    f(jnp.ones((2, 3, 4)), jnp.ones((2, 3), jnp.int32))
    with pytest.raises(ShapeError, match=r"axis 1 should be T = 3 \(from `x` axis 1\), but is 5"):
        f(jnp.ones((2, 3, 4)), jnp.ones((2, 5), jnp.int32))


def test_result_checked():
    @expex.fn
    def f[N](x: f32[N]) -> f32[N]:
        return jnp.ones(N + 1)

    with pytest.raises(ShapeError, match="the result does not match"):
        f(jnp.ones(3))


def test_result_binds_a_new_size():
    @expex.fn
    def f[N, M](x: f32[N]) -> f32[M, M]:
        return jnp.ones((2, 2))

    f(jnp.ones(5))

    @expex.fn
    def g[N, M](x: f32[N]) -> f32[M, M]:
        return jnp.ones((2, 3))

    with pytest.raises(ShapeError, match="axis 1 should be M = 2"):
        g(jnp.ones(5))


def test_arithmetic():
    @expex.fn
    def f[T](x: f32[T]) -> f32[2 * T + 1]:
        return jnp.zeros(2 * T + 1)

    assert f(jnp.ones(3)).shape == (7,)

    @expex.fn
    def g[T, S](x: f32[T], y: f32[T + S]) -> f32[S]:
        return y[T:]

    assert g(jnp.ones(2), jnp.ones(5)).shape == (3,)

    @expex.fn
    def h[H, K](x: f32[H * K], y: f32[H]) -> f32[K]:
        return x.reshape(H, K).sum(0)

    assert h(jnp.ones(6), jnp.ones(2)).shape == (3,)


def test_variadic():
    @expex.fn
    def f[*B, D](x: f32[*B, D]) -> f32[*B]:
        return x.sum(-1)

    assert f(jnp.ones(4)).shape == ()
    assert f(jnp.ones((2, 3, 4))).shape == (2, 3)

    @expex.fn
    def g[*B, D](x: f32[*B, D]) -> f32[*B, D]:
        return x[0]

    with pytest.raises(ShapeError, match=r"\*B should be \(2, 3\)"):
        g(jnp.ones((2, 3, 4)))


def test_literal_sizes():
    @expex.fn
    def bound[R: Literal[6], C = Literal[7]](x: f32[R, C]) -> f32[R]:
        assert (R, C) == (6, 7)
        return x.sum(-1)

    bound(jnp.ones((6, 7)))
    with pytest.raises(ShapeError, match=r"axis 1 should be C = 7 \(fixed\)"):
        bound(jnp.ones((6, 8)))


def test_sizes_are_ints_in_the_body():
    seen = {}

    @expex.fn
    def f[*S, B, D](x: f32[*S, B, D]) -> f32[D]:
        seen.update(S=S, B=B, D=D)

        def helper():
            return jnp.zeros(D)

        assert D % 1 == 0
        return x.reshape(-1, D).sum(0) + helper()

    f(jnp.ones((2, 5)))
    assert seen == {"S": (), "B": 2, "D": 5}
    assert type(seen["B"]) is int and type(seen["D"]) is int
    f(jnp.ones((7, 3, 4)))
    assert seen == {"S": (7,), "B": 3, "D": 4}


def test_annotation_errors_when_defined():
    ns: dict = {"expex": expex, "f32": f32}
    with pytest.raises(AnnotationError, match="T / 2"):
        exec("@expex.fn\ndef f[T](x: f32[T / 2]): return x", ns)


# -- size arguments


def test_size_arguments():
    @expex.fn
    def f[N](n: N, x: f32[N]) -> f32[N]:
        return x

    f(3, jnp.ones(3))
    with pytest.raises(ShapeError, match="argument `x`"):
        f(3, jnp.ones(4))
    with pytest.raises(ShapeError, match="expected an int"):
        f("3", jnp.ones(3))
    with pytest.raises(ShapeError, match="expected an int"):
        f(True, jnp.ones(1))


def test_products_are_solved_from_a_size_argument():
    @expex.fn
    def f[T, H, K](x: f32[T, H * K], heads: H) -> f32[T, H, K]:
        return x.reshape(T, H, K)

    assert f(jnp.ones((2, 6)), 3).shape == (2, 3, 2)
    with pytest.raises(ShapeError, match="axis 1 is 7, which is not H \\* K for any K with H=3"):
        f(jnp.ones((2, 7)), 3)


def test_a_type_parameter_that_is_not_a_size():
    @expex.fn
    def first[T, N](x: f32[N], y: T) -> T:
        return y

    assert first(jnp.ones(2), "a") == "a"
