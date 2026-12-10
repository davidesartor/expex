"""Implicit PRNG keys: random functions under seed scopes, jit, vmap and staged control flow."""

import typing

import pytest

import jax
import jax.numpy as jnp
import jax.random as jr

import expex
import expex.random as xr
from expex import Key, Random, StageError, f32, fn


@fn
def noise[D](x: f32[D]) -> Random[f32[D]]:
    return x + jr.normal(xr.key(), x.shape)


def test_fresh_key_each_call_and_reproducible_with_seed():
    expex.seed(0)
    a, b = noise(jnp.zeros(3)), noise(jnp.zeros(3))
    assert not jnp.allclose(a, b)
    expex.seed(0)
    a2, b2 = noise(jnp.zeros(3)), noise(jnp.zeros(3))
    assert jnp.allclose(a, a2) and jnp.allclose(b, b2)


def test_several_draws_inside_one_call_differ():
    @fn
    def two() -> Random[tuple[f32, f32]]:
        return jr.normal(xr.key()), jr.normal(xr.key())

    a, b = two()
    assert a != b


def test_explicit_key_scope():
    with expex.seed(42):
        a = noise(jnp.zeros(3))
    with expex.seed(jr.key(42)):
        b = noise(jnp.zeros(3))
    assert jnp.allclose(a, b)


def test_nested_random_functions_get_distinct_keys():
    @fn
    def outer[D](x: f32[D]) -> Random[tuple[f32[D], f32[D]]]:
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
    @fn
    def noise[D](x: f32[D]) -> Random[f32[D]]:
        return x + jr.normal(xr.key(), x.shape)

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
    assert expex.tools.prove(noise).status == "proved"

    @fn
    def caller[D](x: f32[D]) -> f32[D]:
        return noise(x)  # not itself random, but calls one

    assert expex.tools.prove(caller).status == "proved"


def test_keys_agree_between_eager_and_staged_control_flow():
    @fn
    def walk[T](steps: f32[T]) -> Random[f32[T]]:
        pos = 0.0
        out = []
        for s in steps:
            if s > 0:
                pos = pos + s * jr.normal(xr.key())
            else:
                pos = pos - jr.uniform(xr.key())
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
    assert "scan" in "".join(expex.tools.explain(walk).flow.values())
    assert len(set(eager.tolist())) == 5


def test_independent_random_loop_uses_vmap_with_distinct_keys():
    @fn
    def samples[T](x: f32[T]) -> Random[f32[T]]:
        out = []
        for v in x:
            out.append(v + jr.normal(xr.key()))
        return jnp.asarray(out)

    x = jnp.zeros(6)
    with expex.seed(1):
        eager = samples(x)
    staged = jax.jit(lambda x, k: _scoped(samples, k, x))(x, jr.key(1))
    assert jnp.allclose(eager, staged, atol=1e-6)
    assert len(set(staged.tolist())) == 6
    assert "vmap" in "".join(expex.tools.explain(samples).flow.values())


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
    @fn(jit=True, remat=True)
    def drop[D](x: f32[D]) -> Random[f32[D]]:
        return jnp.where(jr.bernoulli(xr.key(), 0.5, x.shape), x, 0.0)

    assert not jnp.array_equal(drop(jnp.ones(64)), drop(jnp.ones(64)))  # a fresh key per call
    assert jnp.array_equal(drop(jnp.ones(64), key=jr.key(0)), drop(jnp.ones(64), key=jr.key(0)))
    assert drop.vectorize(jnp.ones((3, 64))).shape == (3, 64)
    g = jax.grad(lambda x: drop(x, key=jr.key(0)).sum())(jnp.ones(64))
    assert g.shape == (64,)
    assert expex.tools.explain(drop).options == {
        "jit": True, "vectorize": True, "random": True, "remat": True, "donate": (), "compute_dtype": None,
    }


def scoped(f, key, *args):
    with expex.seed(key):
        return f(*args)


def test_keys_agree_in_ternaries_and_boolean_operators():
    @fn
    def f(x) -> Random[typing.Any]:
        a = jr.uniform(xr.key()) if x > 0 else -jr.uniform(xr.key())
        b = (x > 100) or (jr.uniform(xr.key()) > 2)
        return a, jr.uniform(xr.key()), b

    k = jr.key(7)
    eager = scoped(f, k, jnp.float32(1.0))
    staged = jax.jit(lambda k, x: scoped(f, k, x))(k, jnp.float32(1.0))
    assert jnp.allclose(eager[0], staged[0]) and jnp.allclose(eager[1], staged[1])


def test_while_test_and_body_draw_different_numbers():
    seen = []

    def draw():
        v = float(jr.uniform(xr.key()))
        seen.append(v)
        return v

    @fn
    def f() -> Random[typing.Any]:
        n = 0
        while draw() < 2.0 and n < 3:
            draw()
            n += 1
        return n

    expex.seed(0)
    f()
    assert len(seen) == 7 and len(set(seen)) == 7


@fn
def scalar_noise(x: f32) -> Random[f32]:
    return x + jr.uniform(xr.key())


def test_vmap_with_a_shared_key_is_refused():
    with expex.seed(0):
        assert len(set(scalar_noise.vectorize(jnp.zeros(4)).tolist())) == 4
        with pytest.raises(StageError, match="shared by the whole batch"):
            jax.vmap(scalar_noise)(jnp.zeros(4))


def test_random_above_a_jax_wrapper_is_refused():
    # inside jax.jit the key would be traced once and repeat on every call
    for wrap in (jax.jit, jax.checkpoint):
        with pytest.raises(TypeError, match="must go under @jax.jit"):
            fn(wrap(noise))


def test_seed_scope_opened_outside_jit_is_not_frozen_into_it():
    j = jax.jit(noise)
    with expex.seed(0), pytest.raises(expex.StageError, match="set outside this jit"):
        j(jnp.zeros(2))

    @jax.jit
    def inside(x, key):
        with expex.seed(key):  # the supported pattern: the scope's key is traced
            return noise(x)

    assert not jnp.allclose(inside(jnp.zeros(2), jr.key(0)), inside(jnp.zeros(2), jr.key(1)))


def test_random_function_with_its_own_key_parameter_runs_under_jit():
    @fn
    def own(x: f32[2], key: Key) -> Random[f32[2]]:
        return x + jr.normal(xr.key(), x.shape) + jr.normal(key, x.shape)

    a = jax.jit(own)(jnp.zeros(2), key=jr.key(0))
    assert not jnp.allclose(a, jax.jit(own)(jnp.zeros(2), key=jr.key(1)))
    assert jnp.allclose(own(jnp.zeros(2), jr.key(0)), a)  # deterministic in its key
    assert own.vectorize(jnp.zeros((3, 2)), jr.key(0)).shape == (3, 2)


def test_lift_takes_one_key_per_example():
    ks = jr.split(jr.key(0), 4)
    out = noise.vectorize(jnp.zeros((4, 2)), key=ks)
    assert jnp.allclose(out[1], noise(jnp.zeros(2), key=ks[1]))
