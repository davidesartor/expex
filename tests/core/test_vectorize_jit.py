"""``.vectorize`` / ``@fn(vectorize=True)`` (vectorising from the signature) and ``jax.jit`` on typed functions."""

import warnings
from typing import NamedTuple

import pytest

import functools

import jax
import jax.numpy as jnp
import jax.random as jr

import expex
from expex import Key, ShapeError, Static, f32, fn


@fn
def score[T, D](x: f32[T, D], w: f32[D]) -> f32[T]:
    return x @ w


def test_lift_matches_vmap():
    xs = jr.normal(jr.key(0), (32, 5, 3))
    w = jnp.arange(3.0)
    out = score.vectorize(xs, w)
    assert out.shape == (32, 5)
    assert jnp.allclose(out, jax.vmap(score, in_axes=(0, None))(xs, w))


def test_lift_without_batch_is_a_plain_call():
    assert score.vectorize(jnp.ones((5, 3)), jnp.ones(3)).shape == (5,)


def test_lift_broadcasts_batch_axes():
    xs = jr.normal(jr.key(0), (8, 1, 5, 3))
    ws = jr.normal(jr.key(1), (7, 3))
    out = score.vectorize(xs, ws)
    assert out.shape == (8, 7, 5)
    assert jnp.allclose(out, jnp.einsum("bitd,jd->bjt", xs, ws), atol=1e-5)
    assert score.vectorize(jnp.ones((1, 5, 3)), jnp.ones(3)).shape == (1, 5)
    assert score.vectorize(jnp.ones((1, 5, 3)), jnp.ones((1, 3))).shape == (1, 5)


def test_lift_keyword_arguments():
    assert score.vectorize(w=jnp.ones((4, 3)), x=jnp.ones((5, 3))).shape == (4, 5)


def test_lift_errors():
    with pytest.raises(ShapeError, match="batch axes of the arguments do not broadcast"):
        score.vectorize(jnp.ones((4, 5, 3)), jnp.ones((6, 3)))
    # the per-example check still runs
    with pytest.raises(ShapeError, match="D is 3"):
        score.vectorize(jnp.ones((4, 5, 3)), jnp.ones((4, 2)))

    @fn
    def v[*Batch](x: f32[*Batch]) -> f32[*Batch]:
        return x

    with pytest.raises(TypeError, match="variadic shape"):
        v.vectorize(jnp.ones(3))


def test_lift_splits_a_single_key():
    @fn
    def noise[D](x: f32[D], key: Key) -> f32[D]:
        return x + jr.normal(key, x.shape)

    out = noise.vectorize(jnp.zeros((4, 3)), jr.key(0))
    assert out.shape == (4, 3)
    assert len({tuple(r.tolist()) for r in out}) == 4  # no shared randomness
    # legacy keys work too
    assert noise.vectorize(jnp.zeros((4, 3)), jr.PRNGKey(0)).shape == (4, 3)
    # a batch of keys is mapped over, not split
    keys = jr.split(jr.key(1), 4)
    out2 = noise.vectorize(jnp.zeros((4, 3)), keys)
    assert jnp.allclose(out2[2], noise(jnp.zeros(3), keys[2]))
    # a batch of keys alone defines the batch
    assert noise.vectorize(jnp.zeros(3), keys).shape == (4, 3)


def test_lift_static_and_structs():
    class P[D](NamedTuple):
        w: f32[D]
        b: f32

    @fn
    def f[D](p: P[D], x: f32[D], n: Static[int]) -> tuple[f32, f32[D]]:
        return (p.w * x).sum() * n + p.b, x

    a, b = f.vectorize(P(jnp.ones((6, 3)), jnp.float32(1.0)), jnp.ones((6, 3)), 2)
    assert a.shape == (6,) and b.shape == (6, 3)
    assert jnp.allclose(a, 7.0)


def test_lift_composes_with_jit_and_grad():
    xs, w = jnp.ones((4, 5, 3)), jnp.ones(3)
    assert jax.jit(score.vectorize)(xs, w).shape == (4, 5)
    g = jax.grad(lambda w: score.vectorize(xs, w).sum())(w)
    assert jnp.allclose(g, 20.0)


def test_checks_run_once_per_trace_under_jax_jit():
    calls = []

    @functools.partial(jax.jit, static_argnames="n")
    @fn
    def step[B](x: f32[B], lr: f32, n: Static[int]) -> f32[B]:
        calls.append(1)
        return x * lr * n

    for _ in range(3):
        assert jnp.allclose(step(jnp.ones(3), 0.5, 2), 1.0)
    assert len(calls) == 1
    with pytest.raises(ShapeError):
        step(jnp.ones(3, jnp.int32), 0.5, 2)


def test_fn_options():
    @fn(random=True, vectorize=True)
    def noise[D](x: f32[D]) -> f32[D]:
        return x + jr.normal(expex.key(), x.shape)

    a = noise(jnp.zeros((2, 3)))
    assert a.shape == (2, 3) and not jnp.allclose(a[0], a[1])
    assert not jnp.allclose(a, noise(jnp.zeros((2, 3))))


def test_print_works_under_jit(capfd):
    @jax.jit
    @fn
    def show[N](x: f32[N]) -> f32[N]:
        print("x =", x)
        return x * 2

    show(jnp.arange(3.0))
    jax.effects_barrier()
    assert "x = [0. 1. 2.]" in capfd.readouterr().out


def test_nested_lift_traces_each_function_once_per_example_shape():
    calls = {"inner": 0, "outer": 0}

    @fn
    def inner[D](x: f32[D]) -> f32:
        calls["inner"] += 1
        return x.sum()

    @fn
    def outer[N, D](xs: f32[N, D]) -> f32:
        calls["outer"] += 1
        return inner.vectorize(xs).max()

    out = jax.jit(outer.vectorize)(jnp.ones((32, 16, 3)))
    assert out.shape == (32,)
    # tracing and checking see one example at each level, never the batch
    assert calls == {"inner": 1, "outer": 1}


def test_rows_chunk_runs_like_lax_map():
    @fn
    def f[N, D](xs: f32[N, D], chunk: Static[int]) -> f32[N]:
        out = []
        for x in expex.rows(xs, chunk=chunk):
            out.append(jnp.tanh(x).sum())
        return jnp.asarray(out)

    xs = jr.normal(jr.key(0), (7, 3))
    ref = jnp.tanh(xs).sum(-1)
    assert jnp.allclose(f(xs, 1), ref)
    assert jnp.allclose(jax.jit(lambda v: f(v, 1))(xs), ref)
    assert "lax.map in chunks of 1" in "".join(f.flow.values())
    assert jnp.allclose(jax.jit(lambda v: f(v, 3))(xs), ref, atol=1e-6)
    assert "lax.map in chunks of 3" in "".join(f.flow.values())


def test_lift_option_and_forward_references():
    from typing import NamedTuple

    @fn(vectorize=True)
    def safe_sqrt(x: f32) -> f32:
        if x > 0:
            return jnp.sqrt(x)
        return 0.0

    assert safe_sqrt(4.0) == 2.0
    assert safe_sqrt(jnp.array([[4.0, -1.0], [0.0, 9.0]])).tolist() == [[2.0, 0.0], [0.0, 3.0]]
    g = jax.grad(lambda v: safe_sqrt(v).sum())(jnp.array([4.0, 0.0, -1.0]))
    assert g.tolist() == [0.25, 0.0, 0.0]

    @fn(vectorize=True)
    def dot[D](a: f32[D], b: f32[D]) -> f32:
        return a @ b

    assert dot(jnp.ones((5, 1, 3)), jnp.ones((4, 3))).shape == (5, 4)
    assert expex.prove(dot).status == "proved"


class Poly[*B, K](__import__("typing").NamedTuple):
    c: "f32[*B, K]"

    @fn
    def pad_to(self, m: Static[int]) -> "Poly[*B, m]":
        extra = jnp.zeros(self.c.shape[:-1] + (m - self.c.shape[-1],))
        return Poly(jnp.concatenate([self.c, extra], -1))

    @staticmethod
    @fn
    def zeros[N](like: f32[N]) -> "Poly[N]":
        return Poly(jnp.zeros_like(like))

    @fn
    def bad(self) -> "Poly[*B, K]":
        return Poly(self.c[..., 1:])


def test_methods_can_name_their_own_class():
    p = Poly(jnp.ones((2, 3)))
    assert p.pad_to(5).c.shape == (2, 5)
    assert "-> Poly[*B, m]" in repr(Poly.pad_to)
    assert str(Poly.pad_to.ret.fields["c"]) == "f32[*B, m]"  # the size is the argument
    assert Poly.zeros(jnp.ones(4)).c.shape == (4,)
    with pytest.raises(ShapeError, match=r"declared  return.c: f32\[\*B, K\]"):
        p.bad()
    assert expex.prove(Poly.zeros).status == "proved"
