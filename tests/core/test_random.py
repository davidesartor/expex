"""Implicit PRNG keys (``random=True``)."""

import pytest

import jax
import jax.numpy as jnp
import jax.random as jr

import expex
from expex import Key, StageError, Static, f32, fn


@expex.random
@fn
def noise[D](x: f32[D]) -> f32[D]:
    return x + jr.normal(expex.key(), x.shape)


def test_fresh_key_each_call_and_reproducible_with_seed():
    expex.seed(0)
    a, b = noise(jnp.zeros(3)), noise(jnp.zeros(3))
    assert not jnp.allclose(a, b)
    expex.seed(0)
    a2, b2 = noise(jnp.zeros(3)), noise(jnp.zeros(3))
    assert jnp.allclose(a, a2) and jnp.allclose(b, b2)


def test_several_draws_inside_one_call_differ():
    @expex.random
    @fn
    def two() -> tuple[f32, f32]:
        return jr.normal(expex.key()), jr.normal(expex.key())

    a, b = two()
    assert a != b


def test_explicit_key_scope():
    with expex.rng(42):
        a = noise(jnp.zeros(3))
    with expex.rng(jr.key(42)):
        b = noise(jnp.zeros(3))
    assert jnp.allclose(a, b)


def test_nested_random_functions_get_distinct_keys():
    @expex.random
    @fn
    def outer[D](x: f32[D]) -> tuple[f32[D], f32[D]]:
        return noise(x), noise(x)

    a, b = outer(jnp.zeros(3))
    assert not jnp.allclose(a, b)


def test_plain_jit_without_a_key_is_refused():
    with pytest.raises(StageError, match="frozen into a constant"):
        jax.jit(noise)(jnp.zeros(3))


def test_plain_jit_with_explicit_key_scope():
    @jax.jit
    def step(x, key):
        with expex.rng(key):
            return noise(x)

    a = step(jnp.zeros(3), jr.key(0))
    b = step(jnp.zeros(3), jr.key(1))
    assert not jnp.allclose(a, b)
    with expex.rng(jr.key(0)):
        assert jnp.allclose(a, noise(jnp.zeros(3)))  # same result eagerly


def test_jax_jit_takes_the_key_as_an_argument():
    @expex.random
    @fn
    def noise[D](x: f32[D]) -> f32[D]:
        return x + jr.normal(expex.key(), x.shape)

    jnoise = jax.jit(noise)
    outs = [jnoise(jnp.zeros(3), key=jr.key(i)) for i in range(4)]
    assert len({tuple(o.tolist()) for o in outs}) == 4
    assert jnoise._cache_size() == 1
    assert jnp.allclose(jnoise(jnp.zeros(3), key=jr.key(1)), noise(jnp.zeros(3), key=jr.key(1)))
    with pytest.raises(expex.StageError, match="key=key"):
        jnoise(jnp.zeros(3))


def test_random_functions_are_provable():
    assert expex.prove(noise).status == "proved"

    @fn
    def caller[D](x: f32[D]) -> f32[D]:
        return noise(x)  # not itself random, but calls one

    assert expex.prove(caller).status == "proved"
