"""Containers of arrays: tuples, lists, dicts, unions."""

from typing import Any, TypeVar

import jax.numpy as jnp
import pytest

import expex
from expex import ShapeError, f32, i32


def test_containers():
    @expex.fn
    def f[N](pair: tuple[f32[N], i32[N]], xs: list[f32[N]], d: dict[str, f32[N]]) -> tuple[f32[N], ...]:
        return tuple(xs)

    ok = (jnp.ones(2), jnp.ones(2, jnp.int32))
    f(ok, [jnp.ones(2)] * 3, {"a": jnp.ones(2)})
    with pytest.raises(ShapeError, match=r"at `xs\[1\]`"):
        f(ok, [jnp.ones(2), jnp.ones(3)], {})
    with pytest.raises(ShapeError, match=r"at `d\['a'\]`"):
        f(ok, [], {"a": jnp.ones(3)})
    with pytest.raises(ShapeError, match="expected a tuple of 2, got one of 1"):
        f(ok[:1], [], {})
    with pytest.raises(ShapeError, match="expected a list, got dict"):
        f(ok, {}, {})


def test_result_container():
    @expex.fn
    def f[N](x: f32[N]) -> tuple[f32[N], i32[N]]:
        return x, x

    with pytest.raises(ShapeError, match=r"the result does not match its annotation at `result\[1\]`"):
        f(jnp.ones(2))


def test_union_restores_sizes():
    @expex.fn
    def f[N](x: tuple[f32[N], f32[N]] | f32[N], y: f32[N]):
        return y

    f(jnp.ones(3), jnp.ones(3))
    f((jnp.ones(2), jnp.ones(2)), jnp.ones(2))
    with pytest.raises(ShapeError):
        f((jnp.ones(2), jnp.ones(3)), jnp.ones(3))


def test_optional_array():
    @expex.fn
    def f(x: f32[3] | None = None):
        return x

    f()
    f(None)
    f(jnp.ones(3))
    with pytest.raises(ShapeError, match="matches none of f32\\[3\\] \\| None"):
        f(jnp.ones(4))


def test_sizes_in_a_tuple():
    @expex.fn
    def grid[H, W](shape: tuple[H, W]) -> f32[H, W]:
        return jnp.zeros((H, W))

    assert grid((2, 3)).shape == (2, 3)

    @expex.fn
    def pair[N, M](x: f32[N]) -> tuple[f32[M], f32[M]]:
        return x[:2], x[:3]

    with pytest.raises(ShapeError, match="axis 0 should be M = 2"):
        pair(jnp.ones(5))


def test_other_annotations_are_not_checked():
    class Config:
        pass

    @expex.fn
    def f[N](x: f32[N], cfg: Config, name: str, n: int) -> f32[N]:
        return x

    f(jnp.ones(2), "not a config", 3, "not an int")


def test_check():
    N = TypeVar("N")
    assert expex.check(jnp.ones((2, 3)), f32[Any, 3]) == {}
    assert expex.check((jnp.ones(3), jnp.ones(3)), tuple[f32[N], f32[N]]) == {"N": 3}
    assert expex.check([jnp.ones(3)], list[f32[N]], N=3) == {"N": 3}
    with pytest.raises(ShapeError, match=r"at `\[1\]`"):
        expex.check((jnp.ones(3), jnp.ones(4)), tuple[f32[N], f32[N]])
    with pytest.raises(ShapeError, match="should be N = 4"):
        expex.check(jnp.ones(3), f32[N], N=4)
    with pytest.raises(ShapeError, match="dtype"):
        expex.check(jnp.ones(3, jnp.int32), f32[3])
