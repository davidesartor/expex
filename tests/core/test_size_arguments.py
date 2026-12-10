"""An int argument annotated with a size sets it: ``heads: H`` with ``x: f32[T, H * K]``."""

from typing import Literal

import jax
import jax.numpy as jnp
import pytest

import expex
from expex import ShapeError, f32, fn


@fn
def split[T, H, K](x: f32[T, H * K], heads: H) -> f32[H, T, K]:
    return x.reshape(x.shape[0], heads, -1).transpose(1, 0, 2)


@fn
def zeros[N](n: N) -> f32[N]:
    return jnp.zeros(n)


@fn
def grid[H, W](shape: tuple[H, W]) -> f32[H, W]:
    return jnp.zeros(shape)


def test_the_argument_sets_the_size_and_the_other_factor_is_solved():
    x = jnp.arange(40.0).reshape(5, 8)
    assert jnp.array_equal(split(x, 2), x.reshape(5, 2, 4).transpose(1, 0, 2))
    assert split(x, heads=8).shape == (8, 5, 1)
    assert zeros(3).shape == (3,)


def test_a_size_that_does_not_divide():
    with pytest.raises(ShapeError, match=r"axis 1 is 8, but no size of K makes `H \* K` equal 8 \(with H=3\)") as e:
        split(jnp.ones((5, 8)), 3)
    assert e.value.code == "EX101"


def test_the_argument_is_checked_like_any_size():
    @fn
    def rows[T, H](x: f32[T, H], heads: H = 4) -> f32[T]:
        return x.sum(1)

    assert rows(jnp.ones((3, 4))).shape == (3,)
    assert rows(jnp.ones((3, 5)), 5).shape == (3,)
    with pytest.raises(ShapeError, match=r"H is 4 \(from the argument `heads`\), but axis 1 of `x` is 5"):
        rows(jnp.ones((3, 5)), 4)
    with pytest.raises(ShapeError, match="expected int, got float"):
        rows(jnp.ones((3, 4)), 4.0)

    @fn
    def after[T, H](x: f32[T, H], *, heads: H) -> f32[T]:
        return x.sum(1)

    with pytest.raises(ShapeError, match="H is 4"):
        after(jnp.ones((3, 5)), heads=4)

    @fn
    def fixed[T, H: Literal[4]](x: f32[T, H], heads: H) -> f32[T]:
        return x.sum(1)

    assert fixed(jnp.ones((3, 4)), 4).shape == (3,)
    with pytest.raises(ShapeError, match="H is fixed at 4, but `heads` is 5"):
        fixed(jnp.ones((3, 4)), 5)


def test_a_tuple_of_sizes():
    @fn
    def tiles[H, W, C](x: f32[H * 2, W * 2, C], grid: tuple[H, W]) -> f32[H, W, C]:
        return x[::2, ::2]

    assert grid((2, 3)).shape == (2, 3)
    assert tiles(jnp.ones((4, 6, 3)), (2, 3)).shape == (2, 3, 3)
    for bad in ((2, 3, 4), [2, 3]):
        with pytest.raises(ShapeError, match="expected a tuple of 2 ints"):
            grid(bad)
    with pytest.raises(ShapeError, match=r"axis 0 should be H \* 2 = 4 \(with H=2\), but is 6"):
        tiles(jnp.ones((6, 6, 3)), (2, 3))


def test_size_arguments_are_proved():
    assert expex.tools.prove(split).ok and expex.tools.prove(zeros).ok and expex.tools.prove(grid).ok


def test_size_arguments_vectorize_and_jit():
    x = jnp.arange(40.0).reshape(5, 8)
    assert jax.jit(split, static_argnames="heads")(x, heads=4).shape == (4, 5, 2)
    assert split.vectorize(jnp.ones((3, 5, 8)), 2).shape == (3, 2, 5, 4)


def test_size_arguments_in_the_signature():
    assert str(split) == "<fn split[T, H, K](x: f32[T, H * K], heads: H) -> f32[H, T, K]>"
    assert str(grid) == "<fn grid[H, W](shape: tuple[H, W]) -> f32[H, W]>"


def test_a_tuple_of_sizes_names_the_axes():
    @fn
    def patches[H, W, P, Q, C](x: f32[H * P, W * Q, C], grid: tuple[H, W]) -> f32[H * W, P * Q * C]:
        y = expex.rearrange(x, to=(H, P, W, Q, C))
        return expex.rearrange(y, to=(H * W, P * Q * C))

    assert patches(jnp.ones((4, 6, 3)), (2, 3)).shape == (6, 12)
    assert expex.tools.prove(patches).ok


def test_a_leading_assert_gives_the_size_it_determines():
    @fn
    def heads_of[T, D, H, K](x: f32[T, D], heads: H) -> f32[H, T, K]:
        assert D == H * K
        return expex.rearrange(x, to=(H, T, K))

    @fn
    def half[T, K](x: f32[T]) -> f32[K]:
        assert T == 2 * K
        return x[:K]

    assert heads_of(jnp.ones((3, 8)), 2).shape == (2, 3, 4)
    assert half(jnp.ones(8)).shape == (4,)
    with pytest.raises(ShapeError, match=r"no size of K makes the constraint `D == H \* K` hold \(D=7, H=2\)") as e:
        heads_of(jnp.ones((3, 7)), 2)
    assert e.value.code == "EX104"
    with pytest.raises(ShapeError, match=r"`T == 2 \* K` hold \(T=7\)"):
        half(jnp.ones(7))
    assert expex.tools.prove(heads_of).ok and expex.tools.prove(half).ok


def test_axis_names_pass_through_elementwise_calls():
    @fn
    def squash[T, H, K](x: f32[T, H * K], heads: H) -> f32[H, T, K]:
        return expex.rearrange(jnp.tanh(x * 2), to=(H, T, K))

    @fn
    def flip[T, D](x: f32[T, D]) -> f32[D, T]:
        return expex.rearrange(jax.nn.relu(-x), to=(D, T))

    assert squash(jnp.ones((3, 8)), 2).shape == (2, 3, 4)
    assert flip(jnp.ones((3, 3))).shape == (3, 3)
    assert expex.tools.prove(squash).ok and expex.tools.prove(flip).ok


def test_scalar_int_arrays_bind_sizes():
    @fn
    def split[D](x: f32[D], heads: int) -> f32:
        assert D % heads == 0
        return x.sum()

    with pytest.raises(expex.ShapeError, match="D % heads == 0"):
        split(jnp.ones(4), jnp.array(3))
