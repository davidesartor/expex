"""Sizes as text: the symbols the prover traces sizes under never reach a user, and diagram labels do not overlap.

To use ``assert D % 4 == 0`` the prover traces ``D`` as ``4*D_div4``; a ``*Rest`` as
``Rest_0, Rest_1``; an ``Any`` axis as ``_a1``. Messages, reports, diagrams, ``explain``,
``cost`` and the command line's JSON print them as the user's sizes.
"""

import importlib.util
import json
import pathlib
import re
import sys
import textwrap
import xml.etree.ElementTree as ET
from typing import Any

import pytest

import expex
from expex import Static, f32
from expex.core.annotations.dims import TRACED_AS, fmt_dim, user_sizes
from expex.tools.diagram import explain_traced
from expex.tools.diagram.svg import FONTS, _tw

ROOT = pathlib.Path(__file__).resolve().parents[2]
INTERNAL = re.compile(r"_div|\b_a\d+\b|\bRest_\d\b")

# A struct whose D the prover traces as 4*D_div4 (a field's method asserts D % heads == 0),
# fed one feature too few: the case from the VS Code panel.
SOURCE = '''
import expex
from expex import f32


class Heads[D](expex.Struct):
    scale: f32[D]
    heads: int = 4

    def __call__[T](self, x: f32[T, D]) -> f32[T, D]:
        assert D % self.heads == 0
        return x * self.scale


class Outer[D](expex.Struct):
    norm1: Heads[D]

    def __call__[T](self, x: f32[T, D]) -> f32[T, D]:
        return self.norm1(x[:, 1:])
'''


@pytest.fixture(scope="module")
def model_file(tmp_path_factory: Any) -> pathlib.Path:
    path = tmp_path_factory.mktemp("sizes") / "size_text_model.py"
    path.write_text(textwrap.dedent(SOURCE))
    return path


@pytest.fixture(scope="module")
def outer(model_file: pathlib.Path) -> Any:
    spec = importlib.util.spec_from_file_location("size_text_model", model_file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.Outer


@expex.fn
def by_heads[T, D, H](x: f32[T, D], h: f32[H]) -> f32[T, D]:
    assert D % H == 0
    return x[:, 1:]


@expex.fn
def by_four[T, D](x: f32[T, D], heads: Static[int] = 4) -> f32[T, D]:
    assert D % heads == 0
    return x[:, 1:]


def test_a_struct_constrained_through_a_field_reads_in_its_sizes(outer: Any) -> None:
    r = expex.tools.prove(outer.__call__)
    text = str(r)
    assert r.status == "failed"
    assert any(m[0] == "div" for m in TRACED_AS.values())  # the prover did substitute D
    assert not INTERNAL.search(text), text
    assert "received     f32[T, D - 1]" in text
    assert "axis 1 of `x` should be D, but is D - 1." in text  # not the tautological "D is D (from ...)"
    assert "expex: in Outer.__call__(self: Outer, x: f32[T, D])" in text
    assert "[D=" not in text


@pytest.mark.parametrize("f", [by_heads, by_four])
def test_a_size_divisible_by_a_size_or_a_number(f: Any) -> None:
    text = str(expex.tools.prove(f))
    assert not INTERNAL.search(text), text
    assert "returned     f32[T, D - 1]" in text
    assert "axis 1 of `return` should be D, but is D - 1." in text


def test_explain(outer: Any) -> None:
    for f in (outer.__call__, by_heads, by_four):
        text = str(expex.tools.explain(f))
        assert "D - 1" in text and not INTERNAL.search(text), text


def test_diagram_text_and_svg(outer: Any) -> None:
    for f in (outer.__call__, by_heads):
        d = explain_traced(f, 1)
        assert d is not None
        for text in (d.text, d.svg, d.error or ""):
            assert not INTERNAL.search(text), text


def test_cli_diagram_json(model_file: pathlib.Path) -> None:
    from expex.dev.cli.diagram import build

    out = build(f"{model_file}:Outer.__call__")
    assert out["status"] == "failed"
    text = json.dumps(out)
    assert "D - 1" in out["error"]["message"]
    assert not INTERNAL.search(text), out["error"]["message"]


def test_the_mapping() -> None:
    from jax import export

    from expex.core.annotations.dims import traced_as

    traced_as("D_div4", ("div", "D", 4))
    traced_as("H_divP", ("div", "H", "P"))
    D, H, P, T = export.symbolic_shape("D_div4, H_divP, P, T")
    assert fmt_dim(4 * D - 1) == "D - 1"
    assert fmt_dim(16 * D * D) == "D^2"
    assert fmt_dim(D) == "D // 4"
    assert fmt_dim(2 * D + 1) == "D // 2 + 1"
    assert fmt_dim(4 * D * T) == "D*T"
    assert fmt_dim((4 * D) // 3) == "D // 3"
    assert fmt_dim(H * P - 1) == "H - 1"
    assert fmt_dim(H) == "H // P"
    assert fmt_dim(T * (H * P - 1)) == "H*T - T"
    assert user_sizes("f32[T, 4*D_div4]; f32[4*D_div4 - 1]") == "f32[T, D]; f32[D - 1]"
    assert user_sizes("D_div40 and xD_div4") == "D_div40 and xD_div4"  # other names are left alone


def test_variadic_any_and_pinned_sizes() -> None:
    import sys

    P = sys.modules["expex.tools.prove"]

    @expex.fn
    def var[*Rest, D](x: f32[*Rest, D]) -> f32[*Rest, D]:
        return x[..., 1:]

    r = P._prove_case(var, {}, ["x"], {"Rest": 2}, [], {})
    assert "returned     f32[*Rest, D - 1]" in r.detail
    assert "*Rest=(" in r.notes[0] and "Rest_" not in str(r)

    @expex.fn
    def anyd[D](x: f32[Any, D], w: f32[D, D]) -> f32[D]:
        return (x @ w).sum(0)

    c = str(expex.tools.cost(anyd))
    assert "Any" in c and not INTERNAL.search(c), c

    @expex.fn
    def pin[V, W](x: f32[V, W], deg: Static[int] = 4) -> f32[V]:
        assert V == 3 * (1 + 2 * deg)
        return x[1:, 0]

    text = str(expex.tools.prove(pin))
    assert "V is 27 (from `V == 3 * (1 + 2 * deg)`), but axis 0 of `return` is 26." in text
    assert "confirmed at sizes V=27" in text


# ------------------------------------------------------------------ diagram labels


def _load(name: str, path: pathlib.Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _text_boxes(svg: str) -> list[tuple[str, float, float, float, float]]:
    """Each ``<text>`` of the SVG as (text, left, top, right, bottom), its width from Inter's metrics."""
    out = []
    for el in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}text"):
        style = lambda e: e.get("class", "").split()[0]  # noqa: E731  # "tlab halo k-bg": the style is the first
        runs = [(el.text or "", style(el))] + [(t.text or "", style(t)) for t in el]
        runs = [(t, c) for t, c in runs if t]
        if not runs:
            continue
        w = sum(_tw(t, c) for t, c in runs)
        size = max(FONTS[c][0] for _, c in runs)
        x, y, anchor = float(el.get("x", 0)), float(el.get("y", 0)), el.get("text-anchor", "start")
        x0 = x - w if anchor == "end" else x - w / 2 if anchor == "middle" else x
        out.append(("".join(t for t, _ in runs), x0, y - 0.75 * size, x0 + w, y + 0.22 * size))
    return out


def _overlaps(svg: str) -> list[tuple[str, str]]:
    b = _text_boxes(svg)
    return [
        (p[0], q[0])
        for i, p in enumerate(b)
        for q in b[i + 1 :]
        if min(p[3], q[3]) - max(p[1], q[1]) > 0.5 and min(p[4], q[4]) - max(p[2], q[2]) > 0.5
    ]


def _diagrams(outer: Any) -> list[tuple[str, Any]]:
    t = _load("labels_transformer", ROOT / "examples" / "transformer.py")
    m = _load("labels_mamba", ROOT / "examples" / "mamba" / "mamba.py")
    return [
        ("transformer depth 1", expex.tools.diagram(t.Transformer.__call__, depth=1)),
        ("transformer depth 2", expex.tools.diagram(t.Transformer.__call__, depth=2)),
        ("mamba Mixer depth 2", expex.tools.diagram(m.Mixer.__call__, depth=2)),
        ("an error: x sliced into a call", explain_traced(outer.__call__, 1)),
        ("an error, depth 2", explain_traced(outer.__call__, 2)),
    ]


def test_no_two_texts_overlap(outer: Any) -> None:
    for name, d in _diagrams(outer):
        assert _text_boxes(d.svg), name
        assert _overlaps(d.svg) == [], name


def test_an_edge_label_clears_the_input_name(outer: Any) -> None:
    svg = explain_traced(outer.__call__, 1).svg
    boxes = {b[0]: b for b in _text_boxes(svg)}
    assert "T × D - 1" in boxes and "x" in boxes
    assert boxes["T × D - 1"][1] > boxes["x"][3]  # the label starts right of the name
