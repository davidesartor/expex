"""The messages: mismatches, errors inside the body, annotations that cannot be read."""

import jax
import jax.numpy as jnp
import pytest

import expex
from expex import AnnotationError, ShapeError, f32


@expex.fn
def project[B, D, E](x: f32[B, D], w: f32[D, E]) -> f32[B, E]:
    return x @ w.T  # a bug: w is (D, E)


def expex_notes(e: BaseException) -> list[str]:
    return [n for n in getattr(e, "__notes__", []) if n.startswith("in ")]


def test_mismatch_message():
    @expex.fn
    def f[T, D](x: f32[T, D], y: f32[T, D]):
        return x

    with pytest.raises(ShapeError) as e:
        f(jnp.ones((2, 3)), jnp.ones((2, 4)))
    msg = str(e.value)
    assert msg.startswith("test_mismatch_message.<locals>.f(): argument `y` does not match its annotation.")
    assert "    declared  y: f32[T, D]\n    received  f32[2, 4]" in msg
    assert "axis 1 should be D = 3 (from `x` axis 1), but is 4." in msg
    assert "is defined at tests/test_errors.py:" in msg


def test_error_inside_the_body_gets_the_sizes():
    with pytest.raises(TypeError, match="dot_general") as e:
        project(jnp.ones((2, 3)), jnp.ones((3, 4)))
    (note,) = expex_notes(e.value)
    assert note.startswith("in project() (tests/test_errors.py:")
    assert "with B=2, D=3, E=4:" in note
    assert "    x: f32[B, D]  received f32[2, 3]" in note
    assert "    w: f32[D, E]  received f32[3, 4]" in note


def test_error_under_jit_gets_the_sizes():
    with pytest.raises(TypeError) as e:
        jax.jit(project)(jnp.ones((2, 3)), jnp.ones((3, 4)))
    assert any("with B=2, D=3, E=4" in n for n in e.value.__notes__)


def test_only_the_innermost_function_adds_a_note():
    @expex.fn
    def outer[B, D](x: f32[B, D]) -> f32[B, D]:
        return project(x, jnp.ones((D, 5)))

    with pytest.raises(TypeError) as e:
        outer(jnp.ones((2, 3)))
    (note,) = expex_notes(e.value)
    assert note.startswith("in project()")


def test_annotation_error_names_the_function():
    with pytest.raises(AnnotationError, match=r"^f\(\) at <string>:2: f32\[T / 2\]|`T / 2`"):
        ns: dict = {"expex": expex, "f32": f32}
        exec("@expex.fn\ndef f[T](x: f32[T / 2]): return x", ns)


def test_mismatch_names_the_call_site():
    @expex.fn
    def f[N](x: f32[N], y: f32[N]):
        return x

    def caller():
        return f(jnp.ones(2), jnp.ones(3))  # the line the message points at

    with pytest.raises(ShapeError) as e:
        caller()
    import inspect

    line = inspect.getsourcelines(caller)[1] + 1
    assert f"  called at tests/test_errors.py:{line}\n" in str(e.value)


def test_call_site_under_jit_is_the_users_code():
    with pytest.raises(ShapeError) as e:
        jax.jit(project)(jnp.ones((2, 3)), jnp.ones((4, 4)))
    assert "called at tests/test_errors.py:" in str(e.value)
