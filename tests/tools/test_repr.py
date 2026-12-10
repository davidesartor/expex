"""Rich display in notebooks: structs, shape errors, proofs and cost estimates, computed only when displayed."""

import sys
from typing import Callable

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import expex
from expex import f32


class Block[D](expex.Module):
    w: f32[D, D] = jax.nn.initializers.normal(0.1)
    b: f32[D] = 0.0
    act: Callable = jax.nn.gelu

    def __call__[B](self, x: f32[B, D]) -> f32[B, D]:
        return x + self.act(x @ self.w + self.b)


class Stack[D](expex.Module):
    blocks: list[Block[D]]

    def __call__[B](self, x: f32[B, D]) -> f32[B, D]:
        for block in self.blocks:
            x = block(x)
        return x


class Probe[D](expex.Module):
    stack: Stack[D]
    w: f32[D] = 1.0

    def __call__[B](self, x: f32[B, D]) -> f32[B]:
        return self.stack(x[:, 1:]) @ self.w  # loses a feature


class Pretty:
    """IPython's printer, as far as ``_repr_pretty_`` uses it."""

    def __init__(self) -> None:
        self.out: list[str] = []

    def text(self, s: str) -> None:
        self.out.append(s)


def pretty(x) -> str:
    if not hasattr(x, "_repr_pretty_"):
        return repr(x)
    p = Pretty()
    x._repr_pretty_(p, False)
    return "".join(p.out)


@pytest.fixture(scope="module")
def stack():
    return Stack.build(jr.key(0), D=16, blocks=24)


def test_struct_html_is_a_tree_of_fields(stack):
    html = stack._repr_html_()
    assert html.startswith('<div class="txs" id="txt')
    assert "Stack[D=16]" in html and "6,528 parameters" in html and "26.1 kB" in html
    assert "f32[D=16, D=16]" in html  # the shape, with the sizes named by the annotation
    assert "24 × Block[D=16]" in html and "⋯ 20 more" in html  # identical layers: one row, then the first three and the last
    assert 'class="shut"' in html and " hidden>" in html  # the layers start folded
    assert "&lt;function gelu&gt;" in html and "0x" not in html
    assert '<svg class="h"' in html  # a histogram of each array's values


def test_big_arrays_are_not_printed_small_ones_are():
    big = Block(jnp.ones((16, 16)), jnp.arange(16.0))
    small = Block(jnp.eye(2), jnp.array([1.5, -2.0]))
    assert "15." not in repr(big) and "15." not in big._repr_html_()  # no values of b (16 elements)
    assert "[ 1.5, -2. ]" in repr(small) and "[ 1.5, -2. ]" in small._repr_html_()


def test_struct_print(stack):
    text = repr(stack)
    assert str(stack) == text
    assert text.splitlines() == [
        "Stack[D=16]                 6,528  26.1 kB",
        "  blocks: 24 × Block[D=16]  6,528  26.1 kB",
        "    w: f32[D=16, D=16]        256  1.02 kB",
        "    b: f32[D=16]               16     64 B",
        "    act: <function gelu>",
    ]
    assert pretty(stack) == text  # IPython's printer falls back to the same text


def test_printing_keeps_equality_and_hashing():
    class Cfg(expex.Struct):
        n: int = 3
        name: str = "a"

    a, b = Cfg(), Cfg()
    assert a == b and hash(a) == hash(b) and {a: 1}[b] == 1 and a != Cfg(4)
    assert repr(a) == "Cfg\n  n: 3\n  name: 'a'"


def test_struct_display_under_eval_shape():
    shapes = jax.eval_shape(lambda: Stack.build(jr.key(0), D=8, blocks=2))
    assert "f32[D=8, D=8]" in shapes._repr_html_() and "Stack[D=8]" in repr(shapes)


def test_user_repr_html_is_kept():
    class Own(expex.Struct):
        x: f32[3]

        def _repr_html_(self) -> str:
            return "mine"

    assert Own(jnp.ones(3))._repr_html_() == "mine"


def test_shape_error_display_draws_its_diagram_when_shown():
    probe = Probe.build(jr.key(1), D=16, blocks=2)
    with pytest.raises(expex.ShapeError) as info:
        probe(jnp.ones((4, 16)))
    e = info.value
    assert "_todo" in vars(e.diagram)  # not traced when raised
    html = e._repr_html_()
    assert "_todo" not in vars(e.diagram)  # traced now
    assert html.startswith('<div class="txe"') and "<svg" in html and "does not match its annotation" in html
    assert "e.diagram" not in html  # the note that points at it is left out: it is drawn
    text = pretty(e)
    assert text.startswith("ShapeError: ") and "e.diagram" not in text


def test_prove_reports(tmp_path):
    (tmp_path / "repr_shapes.py").write_text(
        "import expex\nfrom expex import f32\n\n"
        "@expex.fn\ndef ok[N](x: f32[N]) -> f32[N]:\n    return 2 * x\n\n"
        "@expex.fn\ndef short[T](x: f32[T]) -> f32[T]:\n    return x[1:]\n"
    )
    sys.path.insert(0, str(tmp_path))
    try:
        import repr_shapes  # type: ignore[import-not-found]

        reports = expex.tools.prove(repr_shapes)
    finally:
        sys.path.remove(str(tmp_path))
    html = reports._repr_html_()
    assert "2 functions: 1 proved, 1 failed" in html
    assert '<span class="b ok">ok</span>' in html and '<span class="b bad">fail</span>' in html
    assert "<details><summary>" in html and "should be T, but is T - 1" in html  # the failure opens
    assert pretty(reports) == str(reports)
    one = expex.tools.prove(Stack.__call__)
    assert "proved for all sizes" in one._repr_html_() and pretty(one) == str(one)


def test_cost_and_summary_html(stack):
    c = expex.tools.cost(Stack.__call__, B=64, D=1024, blocks=24)
    html = c._repr_html_()
    assert html.startswith('<div class="txc"') and "3.24 GFLOP" in html and "25.2 M" in html
    sym = expex.tools.cost(Stack.__call__)._repr_html_()
    assert "2·B·D²·L + 10·B·D·L" in sym
    assert 'data-path="blocks[*]"' in expex.tools.summary(stack, B=4)._repr_html_()


def test_fragments_follow_the_theme_switch(stack):
    html = stack._repr_html_()
    assert "prefers-color-scheme:dark" in html and ":root[data-theme=dark] #txt" in html


def test_nothing_is_built_on_normal_calls():
    """Building, calling and erring never run the display code: it runs when something is shown."""
    import subprocess

    code = (
        "import sys, importlib, jax, jax.numpy as jnp, jax.random as jr, expex\n"
        "from expex import f32\n"
        "d = importlib.import_module('expex.tools.display'); calls = []; tree = d.tree\n"
        "d.tree = lambda *a, **k: (calls.append(1), tree(*a, **k))[1]\n"
        "class L[D](expex.Module):\n    w: f32[D, D] = 0.0\n"
        "    def __call__[B](self, x: f32[B, D]) -> f32[B, D]:\n        return x @ self.w\n"
        "m = L.build(jr.key(0), D=4)\nm(jnp.ones((2, 4)))\n"
        "try:\n    m(jnp.ones((2, 3)))\nexcept expex.ShapeError as e:\n    str(e)\n"
        "print(bool(calls))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().endswith("False"), out.stdout + out.stderr
