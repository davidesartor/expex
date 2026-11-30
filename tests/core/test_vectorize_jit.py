"""``jax.jit`` on typed functions."""

import warnings
from typing import NamedTuple

import pytest

import functools

import jax
import jax.numpy as jnp

import expex
from expex import ShapeError, Static, f32, fn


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
