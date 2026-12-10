"""``expex.tools.display(x)``: any pytree as a tree, with sizes, annotations, statistics and problems."""

import importlib
import sys
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import expex
from expex import f32, i32

d = importlib.import_module("expex.tools.display")


class Block[D, F](expex.Module):
    w1: f32[D, F] = jax.nn.initializers.normal(0.1)
    w2: f32[F, D] = jax.nn.initializers.normal(0.1)
    b: f32[D] = 0.0
    act: Callable = jax.nn.gelu


class Net[D, F](expex.Module):
    blocks: list[Block[D, F]]
    scale: f32[D] = 1.0
    heads: int = 4


class Opt(NamedTuple):
    count: i32
    mu: Net


@pytest.fixture(scope="module")
def net():
    return Net.build(jr.key(0), D=8, F=16, blocks=3)


def test_text_form(net, capsys):
    out = expex.tools.display(net, text=True)
    lines = out.splitlines()
    assert lines[0].split() == ["Net[D=8,", "F=16]", "800", "3.2", "kB"]
    assert lines[1].startswith("  blocks: 3 × Block[D=8, F=16]")
    assert "w1: f32[D=8, F=16]" in out and "heads: 4" in out and "act: <function gelu>" in out
    w1 = next(x for x in lines if "w1:" in x)
    assert "128" in w1 and "mean" in w1 and "std" in w1  # one layer's numbers, statistics over all three
    scale = next(x for x in lines if "scale:" in x)
    assert "mean 1  std 0  [1, 1]" in scale
    assert expex.tools.display(net) is None and capsys.readouterr().out.strip() == out  # no notebook: printed


def test_parameters_match_the_summary(net):
    root = d.tree(net)
    assert root.params == jax.tree.reduce(lambda n, x: n + x.size, net, 0)
    assert f"{root.params:,}" in str(expex.tools.summary(net))


def test_nan_inf_and_mismatches_are_flagged(net):
    bad = net.replace(scale=jnp.array([1.0, jnp.nan, jnp.inf, 1.0, 1.0]))
    out = expex.tools.display(bad, text=True)
    line = next(x for x in out.splitlines() if "scale:" in x)
    assert "1 NaN, 1 inf" in line
    assert "f32[D=5]" in line and "declared f32[D]: D is 8" in line
    html = d.View(bad)._repr_html_()
    assert 'class="err"' in html and '<span class="bad">1 NaN, 1 inf</span>' in html
    assert "D is 8 (from" in html


def test_any_pytree(net):
    state = {"model": net, "opt": Opt(jnp.int32(7), net), "step": 3, "lr": 1e-3, "key": jr.key(1)}
    out = expex.tools.display(state, text=True)
    assert out.splitlines()[0].startswith("dict[5]")
    assert "'opt': Opt" in out and "count: i32[()]" in out and "= 7" in out and "mu: Net[D=8, F=16]" in out
    assert "'step': 3" in out and "'lr': 0.001" in out and "'key': Key[()]" in out
    assert d.tree(state).params == 2 * 800 + 1  # the key is not a parameter
    big = expex.tools.display([jnp.zeros((300, 300)), jnp.arange(3)], text=True)
    assert "f32[300, 300]" in big and "[0, 1, 2]" in big and "0., 0., 0." not in big


def test_traced_and_abstract_values_show_shapes_only(net):
    seen = []
    jax.jit(lambda m: seen.append(expex.tools.display(m, text=True)) or 0)(net)
    assert "w1: f32[D=8, F=16]" in seen[0] and "mean" not in seen[0]
    shapes = expex.tools.display(jax.eval_shape(lambda: net), text=True)
    assert "Net[D=8, F=16]" in shapes and "mean" not in shapes


def test_large_models_are_summarized_on_device(net, monkeypatch):
    monkeypatch.setattr(d, "ON_HOST", 0)
    on_device = expex.tools.display(net, text=True)
    monkeypatch.setattr(d, "ON_HOST", 1 << 24)
    assert on_device == expex.tools.display(net, text=True)


def test_notebook_view(net):
    view = d.View(net)
    html = view._repr_html_()
    assert view.tree is view.tree  # computed once for the text and the HTML
    assert html.startswith('<div class="txs"') and "prefers-color-scheme:dark" in html
    assert "3 × Block[D=8, F=16]" in html and "values</td>" in html  # an array opens on its first values
    assert str(view).splitlines()[0].startswith("Net[D=8, F=16]")


def test_shown_with_ipython_when_running(net, monkeypatch):
    shown = []

    class Shell: ...

    ipython = type(sys)("IPython")
    ipython.get_ipython = lambda: Shell()  # type: ignore[attr-defined]
    ipd = type(sys)("IPython.display")
    ipd.display = shown.append  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "IPython", ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", ipd)
    assert expex.tools.display(net) is None and isinstance(shown[0], d.View)


def test_treescope_shows_the_sizes(net):
    treescope = pytest.importorskip("treescope")
    out = treescope.render_to_text(net)
    assert "Block[D=8, F=16]" in out and "Net[D=8, F=16]" in out


def test_printing_is_lazy_and_never_imports_treescope():
    import subprocess

    code = (
        "import sys, jax.random as jr, expex\nfrom expex import f32\n"
        "class L[D](expex.Module):\n    w: f32[D, D] = 0.0\n"
        "m = L.build(jr.key(0), D=4)\n"
        "print(m)\nexpex.tools.display(m)\nprint('treescope' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().endswith("False"), out.stdout + out.stderr
