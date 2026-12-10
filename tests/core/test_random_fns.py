"""Random functions: ``-> Random[...]``, ``expex.random`` samplers and stream keys."""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import expex
import expex.random as xr
from expex import Key, Random, f32, fn, i32


@fn
def dropout[D](x: f32[D], rate: float = 0.5) -> Random[f32[D]]:
    keep = xr.bernoulli(1 - rate, x.shape)
    return jnp.where(keep, x / (1 - rate), 0.0)


@fn
def sample_action[A](key: Key, logits: f32[A]) -> Random[i32]:
    return jr.categorical(key, logits)


def test_random_annotation_marks_the_function():
    assert dropout.random and sample_action.random
    assert not fn(lambda x: x).random


def test_fresh_draws_each_call_and_reproducible():
    expex.seed(0)
    a, b = dropout(jnp.ones(64)), dropout(jnp.ones(64))
    assert not jnp.array_equal(a, b)
    expex.seed(0)
    assert jnp.array_equal(dropout(jnp.ones(64)), a)


def test_explicit_key_still_accepted():
    k = jr.key(3)
    assert jnp.array_equal(dropout(jnp.ones(64), key=k), dropout(jnp.ones(64), key=k))


def test_own_key_parameter_is_filled_in():
    logits = jnp.zeros(1000)
    expex.seed(1)
    acts = {int(sample_action(logits)) for _ in range(8)}
    assert len(acts) > 1
    k = jr.key(2)
    assert (
        sample_action(logits, key=k)
        == sample_action(k, logits)
        == jr.categorical(k, logits)
    )


def test_each_mapped_element_draws_its_own():
    out = dropout(jnp.ones((5, 64)))
    assert len({tuple(r.tolist()) for r in out}) == 5
    acts = sample_action.vectorize(jnp.zeros((6, 1000)))
    assert acts.shape == (6,) and len(set(acts.tolist())) > 1


def test_eager_and_jit_agree():
    with expex.seed(4):
        eager = dropout(jnp.ones(64))

    @jax.jit
    def run(k):
        with expex.seed(k):
            return dropout(jnp.ones(64))

    assert jnp.array_equal(run(jr.key(4)), eager)


def test_helpers_inside_a_random_function_draw_from_its_stream():
    def jitter(x):
        return x + xr.normal(x.shape)

    @fn
    def two[D](x: f32[D]) -> Random[tuple[f32[D], f32[D]]]:
        return jitter(x), jitter(x)

    a, b = two(jnp.zeros(3))
    assert not jnp.array_equal(a, b)


def test_samplers_mirror_jax_random():
    assert {"uniform", "normal", "bernoulli", "categorical", "gamma", "choice"} <= set(
        xr.__all__
    )
    assert "split" not in xr.__all__
    with expex.seed(5):
        u = xr.uniform((3,), minval=-1.0, maxval=1.0)
    assert u.shape == (3,) and bool(((u >= -1) & (u < 1)).all())
    k = jr.key(0)
    assert jnp.array_equal(xr.normal((4,), key=k), jr.normal(k, (4,)))


def test_key_with_and_without_seed():
    assert jnp.array_equal(jr.key_data(xr.key(3)), jr.key_data(jr.key(3)))
    with expex.seed(0):
        a, b = xr.key(), xr.key()
    assert not jnp.array_equal(jr.uniform(a), jr.uniform(b))


def test_traced_without_a_key_in_scope_is_refused():
    with pytest.raises(expex.StageError, match="no key"):
        jax.jit(lambda: xr.uniform())()


def test_stream_keys_give_independent_draws():
    with expex.seed(6):
        u = jnp.stack([xr.uniform() for _ in range(2000)])
    assert len(set(u.tolist())) == 2000
    assert abs(float(u.mean()) - 0.5) < 0.03
