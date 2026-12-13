"""Reading a function's annotations: type parameters become sizes, and bad annotations are refused."""

from typing import Any, Literal, TypeVar

import pytest

from expex import AnnotationError, f32
from expex._sizes import Expr, Size, Unpacked
from expex._spec import ArraySpec, Parser, function_annotations

N = TypeVar("N")


def read(f):
    sizes: dict = {}
    anns = function_annotations(f, sizes)
    parser = Parser(sizes)
    return {k: parser.parse(v) for k, v in anns.items()}, sizes


def test_type_parameters_are_sizes():
    def f[B, T](x: f32[B, T + 1]) -> f32[B]: ...

    specs, sizes = read(f)
    x = specs["x"]
    assert isinstance(x, ArraySpec) and x.written == "f32[B, T + 1]"
    b, t1 = x.dims
    assert isinstance(b, Size) and b.name == "B" and isinstance(t1, Expr)
    assert specs["return"].dims[0] is b  # one Size per type parameter
    assert {p.__name__ for p in sizes} == {"B", "T"}


def test_axes():
    def f[*R](x: f32[*R, Literal[3], 4, Any], y: f32[...], z: f32, w: f32[()]): ...

    specs, _ = read(f)
    r, three, four, anything = specs["x"].dims
    assert isinstance(r, Unpacked) and r.size.variadic
    assert (three, four, anything) == (3, 4, Any)
    assert specs["y"].dims == (...,) and specs["x"].var == 0 and specs["y"].var == 0
    assert specs["z"].dims == () and specs["w"].dims == ()


def test_fixed_sizes():
    def f[R: Literal[6], C = Literal[7]](x: f32[R, C]): ...

    specs, _ = read(f)
    assert [d.fixed for d in specs["x"].dims] == [6, 7]


def test_module_level_typevar():
    def f(x: f32[N, N]): ...

    specs, _ = read(f)
    a, b = specs["x"].dims
    assert a is b and a.name == "N"


def test_future_annotations():
    ns: dict = {"f32": f32}
    exec("from __future__ import annotations\ndef f[T](x: f32[T + 1]): ...", ns)
    specs, _ = read(ns["f"])
    assert specs["x"].written == "f32[T + 1]"


def test_other_annotations_are_unchecked():
    class C: ...

    def f(a: int, b: str, c: C, d: "C"): ...

    specs, _ = read(f)
    assert not any(s.checks for s in specs.values())


@pytest.mark.parametrize(
    "ann, params, msg",
    [
        ("f32[T / 2]", "T", "T / 2"),
        ("f32[T and T]", "T", "truth value"),
        ("f32[T == T]", "T", "a bool"),
        ("f32['b t']", "T", "string"),
        ("f32[1.5]", "T", "not an axis"),
        ("f32[-1]", "T", "cannot be -1"),
        ("f32[..., ...]", "T", "at most one"),
        ("f32[*R, *R]", "*R", "at most one"),
        ("f32[R]", "*R", "write `\\*R`"),
    ],
)
def test_refused(ann, params, msg):
    ns: dict = {"f32": f32}
    with pytest.raises(AnnotationError, match=msg):
        exec(f"def f[{params}](x: {ann}): ...", ns)
        read(ns["f"])
