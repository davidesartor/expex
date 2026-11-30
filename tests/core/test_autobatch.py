"""Automatic batching: a call whose arguments have extra leading axes maps over them by itself.

And eager mapped calls (``f.vectorize``, or mapped by themselves) run compiled
from the second call with the same shapes on.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import expex
from expex import Key, ShapeError, f32, fn
from expex import batching


@fn
def add[D](x: f32[D], y: f32[D]) -> f32[D]:
    return x + y


# ------------------------------------------------------------------ mapping


def test_function_maps_like_vectorize():
    x, y = jr.normal(jr.key(1), (5, 3)), jr.normal(jr.key(2), (3,))
    assert jnp.array_equal(add(x, y), add.vectorize(x, y))
    assert jnp.array_equal(add(x, y), x + y)
    assert add(jnp.ones((2, 1, 3)), jnp.ones((4, 3))).shape == (2, 4, 3)  # batch axes broadcast
    assert add(jnp.ones((2, 5, 3)), jnp.ones((2, 5, 3))).shape == (2, 5, 3)


def test_inconsistent_extra_axes_are_named():
    with pytest.raises(ShapeError) as e:
        add(jnp.ones((5, 3)), jnp.ones((4, 3)))
    assert str(e.value) == (
        "add(): the arguments have extra leading axes that do not broadcast against each other, "
        "so they cannot be mapped over.\n\n"
        "    x: f32[5, 3]  = batch [5] + f32[D]\n"
        "    y: f32[4, 3]  = batch [4] + f32[D]\n\n"
        "    add[D](x: f32[D], y: f32[D]) -> f32[D]\n"
        "  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex105"
    )


def test_dtype_mismatch_is_not_mapped():
    with pytest.raises(ShapeError, match="expected dtype f32, got i32"):
        add(jnp.ones((5, 3), jnp.int32), jnp.ones(3))


def test_variadic_annotations_are_not_mapped():
    @fn
    def shift[*B, D](x: f32[*B, D], b: f32[D]) -> f32[*B, D]:
        return x + b

    assert shift(jnp.ones((2, 3)), jnp.ones(3)).shape == (2, 3)  # the variadic takes any axes
    out = shift(jnp.ones((7, 3)), jnp.ones((2, 3)))  # `b` mapped, `x` passed whole to each element
    assert out.shape == (2, 7, 3)


# ------------------------------------------------------------------ options


def test_opt_out_per_function_and_globally():
    @fn(vectorize=False)
    def strict[D](x: f32[D]) -> f32[D]:
        return x

    with pytest.raises(ShapeError, match=r"(?s)expected 1 axis, got 2.*Hint: `x` has 1 extra leading axis. To map over it, call .*strict.vectorize"):
        strict(jnp.ones((2, 3)))
    assert strict.vectorize(jnp.ones((2, 3))).shape == (2, 3)
    assert "vectorize=False" in strict.info()

    with expex.config(vectorize=False):
        with pytest.raises(ShapeError, match="expected 1 axis, got 2"):
            add(jnp.ones((2, 3)), jnp.ones(3))
        assert add.vectorize(jnp.ones((2, 3)), jnp.ones(3)).shape == (2, 3)

        @fn(vectorize=True)  # on for this function, whatever the global setting
        def kept[D](x: f32[D]) -> f32[D]:
            return x

        assert kept(jnp.ones((2, 3))).shape == (2, 3)
    assert add(jnp.ones((2, 3)), jnp.ones(3)).shape == (2, 3)


def test_unchecked_calls_still_map():
    with expex.config(checked=False):
        assert add(jnp.ones((2, 3)), jnp.ones(3)).shape == (2, 3)


def test_happy_path_does_not_batch(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("a correctly shaped call went through batching")

    monkeypatch.setattr(batching, "vectorize", fail)
    monkeypatch.setattr(batching, "extra_axes", fail)
    assert add(jnp.ones(3), jnp.ones(3)).shape == (3,)


# ------------------------------------------------------------------ random


def test_random_elements_and_calls_get_their_own_keys():
    @expex.random
    @fn
    def noise[D](x: f32[D]) -> f32[D]:
        return x + jr.normal(expex.key(), x.shape)

    for _ in range(3):  # also once compiled
        a, b = noise(jnp.zeros((4, 2))), noise(jnp.zeros((4, 2)))
        assert len({float(v) for v in a[:, 0]}) == 4  # one key per element
        assert not jnp.array_equal(a, b)  # and per call
    k = jr.key(3)
    assert jnp.array_equal(noise(jnp.zeros((4, 2)), key=k), noise.vectorize(jnp.zeros((4, 2)), key=k))

    @fn
    def draw[D](x: f32[D], key: Key) -> f32[D]:
        return x + jr.normal(key, x.shape)

    out = draw(jnp.zeros((4, 2)), jr.key(0))  # a single key: split per element, as .vectorize does
    assert len({float(v) for v in out[:, 0]}) == 4


# ------------------------------------------------------- compiled eager calls


def test_eager_mapped_calls_compile_after_the_first():
    traced = []

    @fn(jit=False)  # with jit (the default) the whole call compiles from the first
    def f[D](x: f32[D]) -> f32[D]:
        traced.append(1)  # runs whenever the body is traced
        return x * 2

    x = jnp.ones((8, 3))
    for _ in range(4):
        assert jnp.array_equal(f(x), 2 * x)
    assert len(traced) == 2  # the first call (under vmap), then once for jit
    f.vectorize(x)
    f.vectorize(x)
    f.vectorize(x)
    assert len(traced) == 4  # .vectorize: its own cache, same rule
    f(jnp.ones((5, 3)))
    assert len(traced) == 5  # new shapes: the first call runs as before
    with expex.config(compile_vectorized=False):
        f(x)
        f(x)
    assert len(traced) == 7


def test_tools_bypass_the_compiled_calls():
    seen = []

    @fn
    def f[D](x: f32[D]) -> f32[D]:
        seen.append(1)
        return x * 2

    x = jnp.ones((8, 3))
    f(x), f(x), f(x)
    n = len(seen)
    jax.make_jaxpr(lambda x: f(x))(x)
    assert len(seen) == n + 1  # traced: never cached


def test_compiled_calls_fall_back_when_jit_cannot_trace():
    @fn
    def scaled[D](x: f32[D], s: f32) -> f32[D]:
        return x * float(s)  # reads a value in Python: fine eagerly, not under jit

    x = jnp.ones((4, 3))
    for _ in range(3):
        assert jnp.array_equal(scaled(x, jnp.float32(2.0)), 2 * x)

    assert batching._Compiled.of(scaled, auto=True).off  # never tried again
