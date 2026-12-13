"""Matching arrays: dtypes, ranks, axes, sizes. Through `expex.check`."""

from typing import Any, Literal, TypeVar

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from expex import Bool, Float, Int, Key, ShapeError, check, f32, i32

N = TypeVar("N")
M = TypeVar("M")


def bad(value, ann, match, **sizes):
    with pytest.raises(ShapeError, match=match):
        check(value, ann, **sizes)


def test_dtype():
    check(jnp.ones(3), f32[3])
    bad(jnp.ones(3, jnp.int32), f32[3], "the dtype should be f32, but is i32")
    bad(jnp.ones(3, jnp.bfloat16), f32[3], "is bf16")
    bad(np.ones(3), f32[3], "is f64")  # NumPy's default float64 is not an f32
    check(jnp.ones(3, jnp.bfloat16), Float[3])
    bad(jnp.ones(3), Int[3], "should be Int, but is f32")


def test_rank():
    bad(jnp.ones((2, 3, 1)), f32[2, 3], "expected 2 axes, got 3 axes")
    bad(jnp.ones(2), f32[2, 3], "expected 2 axes, got 1 axis")


def test_scalars():
    check(jnp.float32(1.0), f32)
    check(1.0, f32)
    check(2, f32)
    check(2, i32)
    check(True, Bool)
    check(jnp.ones(()), f32[()])
    bad(jnp.ones(3), f32, "expected 0 axes, got 1 axis")
    bad(True, i32, "expected an array i32, got bool True")
    bad(1.5, i32, "expected an array i32, got float 1.5")
    bad("a", f32, "expected an array f32, got str")


def test_axes():
    check(jnp.ones((2, 3, 9)), f32[Literal[2], 3, Any])
    bad(jnp.ones((3, 3, 9)), f32[Literal[2], 3, Any], "axis 0 should be 2, but is 3")
    check(jnp.ones(()), f32[...])
    check(jnp.ones((2, 3, 4)), f32[...])


def test_sizes():
    assert check(jnp.ones((2, 2)), f32[N, N]) == {"N": 2}
    bad(jnp.ones((2, 3)), f32[N, N], r"axis 1 should be N = 2 \(from the value axis 0\), but is 3")
    assert check(jnp.ones((2, 3)), f32[N, M], N=2) == {"N": 2, "M": 3}
    bad(jnp.ones((2, 3)), f32[N, M], r"should be N = 4 \(from given\)", N=4)


def test_variadic():
    from typing import TypeVarTuple

    R = TypeVarTuple("R")
    assert check(jnp.ones((2, 3, 4)), f32[*R, 4]) == {"R": (2, 3)}
    assert check(jnp.ones(4), f32[*R, 4]) == {"R": ()}
    assert check(jnp.ones((2, 5, 6, 3)), f32[2, *R, 3]) == {"R": (5, 6)}
    bad(jnp.ones(()), f32[*R, 4], "expected at least 1 axis, got 0 axes")
    check(jnp.ones((7, 2, 3)), f32[..., 2, 3])


def test_numpy_and_shape_dtype_struct():
    check(np.ones((4, 2), np.float32), f32[N, 2])
    check(jax.ShapeDtypeStruct((5, 2), jnp.float32), f32[N, 2])


def test_keys():
    check(jr.key(0), Key)
    check(jr.split(jr.key(0), 3), Key[3])
    check(jr.PRNGKey(0), Key)  # a raw uint32[2] key: the last axis is not part of the shape
    check(jr.split(jr.PRNGKey(0), 3), Key[3])
    bad(jnp.ones(2), Key, "expected a key array")
    bad(jr.split(jr.key(0), 2), Key[3], "axis 0 should be 3")
