"""Type-checked by pyright, mypy and pyrefly in tests/typing/test_typing.py; never executed.

A line marked with an E comment must be reported as an error; every other line must pass.
"""

from typing import Literal

import jax
import jax.numpy as jnp

import expex
from expex import Float, Key, f32, i32


@expex.fn
def attend[B, T, D](q: f32[B, T, D], k: f32[B, T, D]) -> f32[B, T, T]:
    return jnp.einsum("btd,bsd->bts", q, k)


@expex.fn
def misc[*Batch, R: Literal[6]](x: f32[*Batch, R], idx: i32[*Batch], key: Key, s: Float) -> tuple[f32[*Batch], i32]:
    return x.sum(-1), jnp.int32(0)


@expex.fn
def size_arg[N](n: N, x: f32[N] | None = None) -> f32[N]:
    return jnp.zeros(3)


y: jax.Array = attend(jnp.ones((1, 2, 3)), jnp.ones((1, 2, 3)))
sizes: dict[str, object] = expex.check(y, f32[Literal[1], Literal[2], Literal[2]])

attend(jnp.ones(3))  # E: a missing argument is still caught
s: str = attend(jnp.ones(3), jnp.ones(3))  # E: the result is an array
attend({"q": 1}, jnp.ones(3))  # E: a dict is not an array
