"""Array annotations as objects: what `f32[B, T]` is at runtime."""

from typing import Any, Literal, TypeVar

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from expex import Array, Bool, Float, Int, Key, UInt, bf16, f32, i32
from expex._types import ArrayAnn, is_key, short_dtype

B = TypeVar("B")


def test_indexing_builds_an_annotation():
    a = f32[B, 3]
    assert isinstance(a, ArrayAnn)
    assert a.dtype is f32 and a.items == (B, 3)
    assert repr(a) == "f32[B, 3]"
    assert repr(f32[..., Any, Literal[2]]) == "f32[..., Any, Literal[2]]"
    assert f32[()].items == () and repr(f32[()]) == "f32[()]"


def test_unions():
    u = f32[3] | None
    assert isinstance(u.__args__[0], ArrayAnn) and u.__args__[1] is type(None)
    assert (None | f32).__args__ == (type(None), f32)


@pytest.mark.parametrize(
    "ann, ok, bad",
    [
        (f32, [jnp.float32], [jnp.float64, jnp.bfloat16, jnp.int32]),
        (bf16, [jnp.bfloat16], [jnp.float32]),
        (Float, [jnp.float32, jnp.bfloat16, jnp.float16], [jnp.int32, jnp.bool_]),
        (Int, [jnp.int32, jnp.int8, jnp.uint8], [jnp.float32]),
        (UInt, [jnp.uint8, jnp.uint32], [jnp.int32]),
        (Bool, [jnp.bool_], [jnp.int32]),
        (Array, [jnp.float32, jnp.int32, jnp.bool_], []),
    ],
)
def test_accepts(ann, ok, bad):
    for d in ok:
        assert ann.accepts(np.dtype(d)), d
    for d in bad:
        assert not ann.accepts(np.dtype(d)), d


def test_keys():
    k = jr.key(0)
    assert is_key(k.dtype) and Key.accepts(k.dtype)
    assert not is_key(np.dtype(np.uint32)) and not Key.accepts(np.dtype(np.uint32))
    assert not Float.accepts(k.dtype)
    assert short_dtype(k.dtype) == "Key"


def test_short_names():
    assert short_dtype(np.dtype(np.float32)) == "f32"
    assert short_dtype(jnp.bfloat16) == "bf16"
    assert short_dtype(np.dtype(np.bool_)) == "bool"


def test_annotations_are_not_constructors():
    with pytest.raises(TypeError, match="is an annotation"):
        f32(1.0)
    with pytest.raises(TypeError, match="is an annotation"):
        i32[3](1)
