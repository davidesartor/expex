"""Fixed sizes given to the decorator: ``@fn(Rows=6)`` instantiates a const generic."""

import jax
import jax.numpy as jnp
import pytest

import expex
from expex import ShapeError, f32, fn

Rows = 3  # a global of the same name: the decorator's Rows wins


@fn(Rows=6, Cols=7)
def board[B](x: f32[B, Rows, Cols]) -> f32[B, Cols]:
    empty = jnp.zeros((Rows, Cols))  # sizes
    return (x + empty).sum(Rows)  # an axis


@fn(Rows=6)
def pad(x: f32[Rows]) -> f32[Rows + 1]:
    return jnp.concatenate([x, jnp.zeros(1)])


@fn(Rows=6)
def last_row(x: f32[Rows, 7]) -> f32[7]:
    return x[Rows - 1]


def test_sizes_are_checked_used_in_the_body_and_as_axes():
    assert board(jnp.ones((2, 6, 7))).shape == (2, 7)
    assert last_row(jnp.arange(42.0).reshape(6, 7))[0] == 35
    with pytest.raises(ShapeError) as e:
        board(jnp.ones((2, 5, 7)))
    assert "should be Rows, which is fixed at 6, but is 5" in str(e.value)


def test_arithmetic_on_a_fixed_size():
    assert pad(jnp.ones(6)).shape == (7,)
    with pytest.raises(ShapeError):
        pad(jnp.ones(5))


def test_jit_and_the_prover():
    assert jax.jit(board)(jnp.ones((3, 6, 7))).shape == (3, 7)
    assert expex.tools.prove(board).ok and expex.tools.prove(pad).ok

    @fn(Rows=6)
    def wrong(x: f32[Rows, 7]) -> f32[Rows]:
        return x[1:].sum(1)

    report = expex.tools.prove(wrong)
    assert not report.ok and "should be Rows, which is fixed at 6, but is 5" in str(
        report
    )


def test_the_global_of_the_same_name_is_not_used():
    assert Rows == 3 and last_row(jnp.ones((6, 7))).shape == (7,)


def test_redecorating_keeps_the_sizes():
    again = fn(jit=True)(last_row)
    assert again(jnp.ones((6, 7))).shape == (7,)


@pytest.mark.parametrize("size", [6.0, -1, True])
def test_a_size_must_be_a_non_negative_int(size):
    with pytest.raises(TypeError, match="a fixed size is a non-negative int") as e:
        fn(Rows=size)(lambda x: x)
    assert e.value.code == "EX404"  # type: ignore[attr-defined]


def test_a_fixed_size_is_not_also_a_type_parameter():
    def f[Rows](x: f32[Rows]) -> f32[Rows]:
        return x

    with pytest.raises(TypeError, match="Drop it from the type parameters"):
        fn(Rows=6)(f)


def test_an_unconverted_body_cannot_see_a_fixed_size():
    def f(x: f32[Rows]) -> f32[Rows]:
        return x * Rows

    with pytest.raises(TypeError, match="only a converted body can see"):
        fn(Rows=6, rewrite_control_flow=False)(f)


def test_an_unused_fixed_size_raises():
    with pytest.raises(TypeError, match="the size Rows is declared"):
        fn(Rows=6, Cols=7)(lambda x: x)  # both unused: the first is named


def test_a_size_used_only_in_the_body_counts():
    @fn
    def zeros[N](x: f32[3]) -> f32[3]:
        assert N >= 0
        return x

    @fn(Rows=6)
    def make() -> f32[6]:
        return jnp.zeros(Rows)

    assert make().shape == (6,)
