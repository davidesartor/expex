"""Sizes by name inside an ``@fn``: as values, and defined in the body."""

import jax
import jax.numpy as jnp
import pytest

import expex
from expex import Dim, ShapeError, f32, fn


class Vocab(Dim): ...


def test_names_that_are_not_axes_are_left_alone():
    @fn
    def f[N](x: f32[N], axis: int) -> f32:
        k = 0
        return x.sum(axis) + k

    assert f(jnp.ones(3), 0) == 3.0


def test_size_names_are_sizes_as_values():
    @fn
    def init[*B, T](x: f32[*B, T]) -> f32[*B, T]:
        return jnp.zeros((*B, T))

    @fn
    def pad[T](x: f32[T]) -> f32[T + 1]:
        return jnp.zeros(T + 1).at[:T].set(x)

    @fn
    def split[T, D](x: f32[T, D], heads: int) -> f32[heads, T, D // heads]:
        assert D % heads == 0
        h: f32[T, heads, D // heads] = x.reshape(T, heads, D // heads)  # sizes in the reshape and annotation
        return h.transpose(1, 0, 2)

    @fn
    def mean[N, D](x: f32[N, D]) -> f32[D]:
        acc = jnp.zeros(D)
        for i in range(N):
            acc = acc + x[i]
        return acc / N

    assert init(jnp.ones((2, 5, 3))).shape == (2, 5, 3) and expex.prove(init).ok
    assert jax.jit(init)(jnp.ones((4, 3))).shape == (4, 3)
    assert pad(jnp.ones(3)).tolist() == [1, 1, 1, 0] and expex.prove(pad).ok
    x = jnp.arange(40.0).reshape(5, 8)
    assert jnp.array_equal(split(x, 2), x.reshape(5, 2, 4).transpose(1, 0, 2)) and expex.prove(split).ok
    assert jnp.allclose(mean(x), x.mean(0)) and expex.prove(mean).ok
    with expex.config(checked=False):  # the sizes are still known
        assert pad(jnp.ones(2)).tolist() == [1, 1, 0]


def test_unknown_sizes_are_explained():
    @fn
    def onehot[T](tokens: expex.Int[T]) -> f32[T, Vocab]:
        return jax.nn.one_hot(tokens, Vocab)

    with pytest.raises(ShapeError, match="onehot.*the size Vocab is not known"):
        onehot(jnp.arange(3))


def test_sizes_defined_in_the_body():
    @fn
    def split[T, D](x: f32[T, D], heads: int) -> f32[H, T, K]:
        H, K = heads, D // heads
        assert D % heads == 0
        h: f32[T, H, K] = x.reshape(T, H, K)
        return h.transpose(1, 0, 2)

    x = jnp.arange(40.0).reshape(5, 8)
    assert jnp.array_equal(split(x, 2), x.reshape(5, 2, 4).transpose(1, 0, 2))
    assert expex.prove(split).ok
    with pytest.raises(ShapeError, match="D % heads == 0"):
        split(x, 3)

    @fn
    def wrong[T, D](x: f32[T, D], heads: int) -> f32[H, T, K]:
        H, K = heads, D // heads
        return x.reshape(T, H, K)

    with pytest.raises(ShapeError):
        wrong(x, 2)

    @fn
    def ordinary[N](x: f32[N]) -> f32[N]:
        m = N * 2  # not in the signature: an ordinary local variable
        return x * m

    assert ordinary(jnp.ones(3)).tolist() == [6.0, 6.0, 6.0]
