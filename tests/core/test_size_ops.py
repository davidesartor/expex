"""`/`, `**` and what Python decides (`and`, `if`) in a size annotation are refused, not silently left unchecked."""

import pathlib
import tempfile

import jax.numpy as jnp
import pytest

import expex
from expex import f32
from expex.core.annotations.expr import ExprError


@pytest.mark.parametrize("op, fix", [("**", "T \\* T"), ("/", "//")])
def test_unsupported_size_arithmetic_is_refused(op, fix):
    ns: dict = {}
    src = f"""
import jax.numpy as jnp, expex
from expex import f32
@expex.fn
def f[T](x: f32[T]) -> f32[T {op} 2]:
    return jnp.zeros(5)
"""
    with pytest.raises(ExprError, match=fix) as e:
        exec(src, ns)
        ns["f"](jnp.ones(4))
    assert e.value.code == "EX403"


def test_supported_size_arithmetic_still_checks():
    @expex.fn
    def f[T](x: f32[T]) -> f32[T // 2]:
        return jnp.zeros(5)

    with pytest.raises(expex.ShapeError):
        f(jnp.ones(4))


def test_a_size_python_decides_is_refused():
    with pytest.raises(ExprError, match=r"`T and D` in the annotation `f32\[T and D\]`") as e:

        @expex.fn
        def f[T, D](x: f32[T, D]) -> f32[T and D]:
            return x[0]

    assert e.value.code == "EX403"


@pytest.mark.parametrize("size", ["T if True else D", "T or D", "not T", "T == D"])
def test_quoted_and_local_annotations_are_read_too(size):
    with pytest.raises(ExprError, match="is not size arithmetic"):

        @expex.fn
        def quoted[T, D](x: f32[T, D]) -> "f32[T if True else D]":
            return x[0]

    ns: dict = {"expex": expex, "f32": f32}
    src = f"@expex.fn\ndef local[T, D](x: f32[T, D]) -> f32[D]:\n    h: f32[{size}] = x[0]\n    return h\n"
    path = pathlib.Path(tempfile.mkdtemp()) / "local_annotation.py"
    path.write_text(src)
    with pytest.raises(ExprError, match="is not size arithmetic"):
        exec(compile(src, str(path), "exec"), ns)


def test_a_field_python_decides_is_refused():
    with pytest.raises(ExprError, match=r"Layer: `D or K` in the annotation `f32\[D or K\]`"):

        class Layer[D, K](expex.Struct):
            w: f32[D or K]


def test_without_source_a_quoted_size_refuses_its_own_truth_value():
    ns: dict = {"expex": expex, "f32": f32}
    src = """
@expex.fn
def f[T](x: f32[T], n: int) -> "f32[n and T]":
    return x
"""
    with pytest.raises(ExprError, match="`and`, `or`, `not` or `if` in a size annotation") as e:
        exec(src, ns)
        ns["f"](jnp.ones(4), 2)
    assert e.value.code == "EX403"


def test_decisions_outside_array_annotations_are_left_alone():
    @expex.fn
    def f[T](x: f32[T], keep: bool = 1 < 2) -> f32[T]:
        ok: bool = T > 0
        return x if ok and keep else -x

    assert f(jnp.ones(3)).shape == (3,)
