"""Implicit PRNG keys (``random=True``)."""

import pytest

import jax
import jax.numpy as jnp
import jax.random as jr

import expex
from expex import Key, StageError, Static, f32, fn


@fn(random=True)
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
    @fn(random=True)
    def two() -> tuple[f32, f32]:
        return jr.normal(expex.key()), jr.normal(expex.key())

    a, b = two()
    assert a != b


def test_explicit_key_scope():
    with expex.seed(42):
        a = noise(jnp.zeros(3))
    with expex.seed(jr.key(42)):
        b = noise(jnp.zeros(3))
    assert jnp.allclose(a, b)


def test_nested_random_functions_get_distinct_keys():
    @fn(random=True)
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
        with expex.seed(key):
            return noise(x)

    a = step(jnp.zeros(3), jr.key(0))
    b = step(jnp.zeros(3), jr.key(1))
    assert not jnp.allclose(a, b)
    with expex.seed(jr.key(0)):
        assert jnp.allclose(a, noise(jnp.zeros(3)))  # same result eagerly


def test_jax_jit_takes_the_key_as_an_argument():
    @fn(random=True)
    def noise[D](x: f32[D]) -> f32[D]:
        return x + jr.normal(expex.key(), x.shape)

    jnoise = jax.jit(noise)
    outs = [jnoise(jnp.zeros(3), key=jr.key(i)) for i in range(4)]
    assert len({tuple(o.tolist()) for o in outs}) == 4
    assert jnoise._cache_size() == 1
    assert jnp.allclose(jnoise(jnp.zeros(3), key=jr.key(1)), noise(jnp.zeros(3), key=jr.key(1)))
    with pytest.raises(expex.StageError, match="key=key"):
        jnoise(jnp.zeros(3))


def test_lift_gives_each_example_its_own_key():
    out = noise.vectorize(jnp.zeros((5, 3)))
    assert out.shape == (5, 3)
    assert len({tuple(r.tolist()) for r in out}) == 5


def test_random_functions_are_provable():
    assert expex.prove(noise).status == "proved"

    @fn
    def caller[D](x: f32[D]) -> f32[D]:
        return noise(x)  # not itself random, but calls one

    assert expex.prove(caller).status == "proved"


def test_keys_agree_between_eager_and_staged_control_flow():
    @fn(random=True)
    def walk[T](steps: f32[T]) -> f32[T]:
        pos = 0.0
        out = []
        for s in steps:
            if s > 0:
                pos = pos + s * jr.normal(expex.key())
            else:
                pos = pos - jr.uniform(expex.key())
            out.append(pos)
        return jnp.asarray(out)

    steps = jnp.array([1.0, -1.0, 2.0, 0.5, -3.0])
    with expex.seed(3):
        eager = walk(steps)

    @jax.jit
    def run(steps, key):
        with expex.seed(key):
            return walk(steps)

    staged = run(steps, jr.key(3))
    assert jnp.allclose(eager, staged, atol=1e-6)
    assert "scan" in "".join(expex.explain(walk).flow.values())
    assert len(set(eager.tolist())) == 5


def test_independent_random_loop_uses_vmap_with_distinct_keys():
    @fn(random=True)
    def samples[T](x: f32[T]) -> f32[T]:
        out = []
        for v in x:
            out.append(v + jr.normal(expex.key()))
        return jnp.asarray(out)

    x = jnp.zeros(6)
    with expex.seed(1):
        eager = samples(x)
    staged = jax.jit(lambda x, k: _scoped(samples, k, x))(x, jr.key(1))
    assert jnp.allclose(eager, staged, atol=1e-6)
    assert len(set(staged.tolist())) == 6
    assert "vmap" in "".join(expex.explain(samples).flow.values())


def _scoped(f, key, *args):
    with expex.seed(key):
        return f(*args)


def test_seed_as_a_block_leaves_the_global_key_alone():
    expex.seed(5)
    a = noise(jnp.zeros(3))
    expex.seed(5)
    with expex.seed(7):
        inner = noise(jnp.zeros(3))
    assert jnp.allclose(noise(jnp.zeros(3)), a)  # the global key went on from seed(5)
    with expex.seed(7):
        assert jnp.allclose(noise(jnp.zeros(3)), inner)


def test_jit_option_with_remat_and_random():
    @fn(jit=True, remat=True, random=True)
    def drop[D](x: f32[D]) -> f32[D]:
        return jnp.where(jr.bernoulli(expex.key(), 0.5, x.shape), x, 0.0)

    assert not jnp.array_equal(drop(jnp.ones(64)), drop(jnp.ones(64)))  # a fresh key per call
    assert jnp.array_equal(drop(jnp.ones(64), key=jr.key(0)), drop(jnp.ones(64), key=jr.key(0)))
    assert drop.vectorize(jnp.ones((3, 64))).shape == (3, 64)
    g = jax.grad(lambda x: drop(x, key=jr.key(0)).sum())(jnp.ones(64))
    assert g.shape == (64,)
    assert expex.explain(drop).options == {
        "jit": True, "vectorize": True, "random": True, "remat": True, "donate": (), "compute": None,
    }
