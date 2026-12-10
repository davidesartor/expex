"""Architecture diagrams: calls as boxes, loops as panels, shapes under the boxes, drawn as SVG."""

import importlib.util
import json
import pathlib
import re
import sys
import typing
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import expex
from expex import f32
from expex.core import function as _fn
from expex.tools.diagram import Diagram, diagram, png
from expex.tools.diagram import timed as timing
from expex.tools.diagram.view import heat

_diagram = importlib.import_module("expex.tools.diagram")

ROOT = pathlib.Path(__file__).resolve().parents[2]
NS = "{http://www.w3.org/2000/svg}"


def load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def transformer():
    return load("diagram_transformer", ROOT / "examples" / "transformer.py")


@pytest.fixture(scope="module")
def mamba():
    return load("diagram_mamba", ROOT / "examples" / "mamba" / "mamba.py")


def labels(d: Diagram, kind: str | None = None) -> list[str]:
    return [label for _, k, label, _ in d.nodes if kind in (None, k)]


def node(d: Diagram, prefix: str) -> tuple[str, str, str, int]:
    (n,) = [n for n in d.nodes if n[2].startswith(prefix)]
    return n


def edge(d: Diagram, a: str, b: str) -> str:
    """The type on the edge from the node labelled ``a...`` to ``b...``."""
    src, dst = node(d, a)[0], node(d, b)[0]
    (t,) = [t for u, v, t in d.edges if (u, v) == (src, dst)]
    return t


def box_of(d: Diagram, prefix: str) -> str:
    return d.boxes[f"b{node(d, prefix)[3]}"]


def text(el: ET.Element) -> list[str]:
    return ["".join(t.itertext()) for t in el.iter(NS + "text")]


def check_svg(d: Diagram) -> ET.Element:
    """The SVG parses; every node is a group with a box and its label; every edge has a path and an arrow head."""
    root = ET.fromstring(d.svg)
    assert root.tag == NS + "svg" and root.get("viewBox").startswith("0 0 ")
    groups = {g.get("data-id"): g for g in root.iter(NS + "g") if g.get("class", "").startswith("nd")}
    assert set(groups) == {n[0] for n in d.nodes}
    for n in d.nodes:
        g = groups[n[0]]
        assert (g.find(NS + "rect") is not None or n[1] in ("in", "out")) and (text(g) or n[2] == "+")
    top = [el.tag for el in root]  # the edges are drawn at the top level, the internals' arrows in their stacks
    assert top.count(NS + "polygon") == top.count(NS + "path") == len(d.edges)
    assert "cdn" not in d.svg and "mermaid" not in d.svg.lower()
    return root


def drawn(d: Diagram, prefix: str) -> tuple[list[str], str | None]:
    """A node as drawn: its texts, and its box's colour classes (None for an input or output)."""
    root = ET.fromstring(d.svg)
    (g,) = [g for g in root.iter(NS + "g") if g.get("data-id") == node(d, prefix)[0]]
    rects = g.findall(NS + "rect")
    return text(g), rects[-1].get("class") if rects else None


def titles(d: Diagram) -> list[str]:
    root = ET.fromstring(d.svg)
    return [text(g)[0] for g in root.iter(NS + "g") if g.get("class") == "pt"]


def test_transformer_depth_1(transformer):
    d = diagram(transformer.Transformer.__call__)
    assert labels(d, "in") == ["tokens: i32[T]"]
    assert labels(d, "out") == ["return f32[T, Vocab]"]
    assert sorted(labels(d, "op")) == ["index", "matmul"]
    assert node(d, "Block.__call__")[2] == "Block.__call__\nf32[T, D] → f32[T, D]"
    assert node(d, "LayerNorm")[2] == "LayerNorm.__call__ · vectorized\nf32[D] → f32[D]"
    assert box_of(d, "Block.__call__") == "× L"  # the loop over self.blocks: one scan
    assert list(d.boxes.values()) == ["× L"]
    assert edge(d, "tokens", "index") == "i32[T]"
    assert edge(d, "index", "Block") == "f32[T, D]"
    assert edge(d, "Block", "LayerNorm") == "f32[T, D]"
    assert edge(d, "matmul", "return") == "f32[T, Vocab]"
    assert len(d.edges) == 5
    assert str(d) == d.text and not hasattr(d, "mermaid")
    check_svg(d)
    assert drawn(d, "matmul") == (["matmul", "T × Vocab"], "f-s0f k-s0")  # a bold name, then its shape in grey
    assert drawn(d, "tokens") == (["tokens", "T (i32)"], None) and drawn(d, "return") == (["return", "T × Vocab"], None)
    assert drawn(d, "Block")[0] == ["Block  × L", "T × D"]  # one block, drawn as a stack of layers
    assert drawn(d, "LayerNorm")[0] == ["LayerNorm", "per element · T × D"]
    assert text(ET.fromstring(d.svg))[0] == "Transformer.__call__   sizes T · D · Vocab · L = len(blocks)"
    assert "prefers-color-scheme: dark" in d.svg  # light or dark with the viewer
    assert _fn.CALL_HOOK.get() is None


def test_transformer_depth_2(transformer):
    d = diagram(transformer.Transformer.__call__, depth=2)
    assert {"Block.__call__", "× L", "LayerNorm.__call__"} <= set(d.boxes.values())
    assert box_of(d, "Attention.__call__") == "Block.__call__"
    assert box_of(d, "MLP.__call__") == "Block.__call__"
    assert [label.split("\n")[0] for label in labels(d, "call")] == [
        "LayerNorm.__call__ · vectorized", "Attention.__call__", "LayerNorm.__call__ · vectorized", "MLP.__call__ · vectorized",
    ]  # fmt: skip
    attn, mlp = node(d, "Attention")[0], node(d, "MLP")[0]
    assert any(u == attn for u, _, _ in d.edges) and any(v == mlp for _, v, _ in d.edges)
    assert labels(d, "op").count("+") == 2  # the residual connections
    plus = [n[0] for n in d.nodes if n[2] == "+"]
    assert {(u, v) for u, v, _ in d.edges if v == plus[0]} == {(node(d, "index")[0], plus[0]), (attn, plus[0])}
    assert titles(d) == ["Block  × L", "LayerNorm  per element"]  # the loop and the call in it: one panel
    root = check_svg(d)
    panels = [g for g in root.iter(NS + "g") if g.get("class", "").startswith("pn")]
    assert len(panels) == 2 and all(g.find(NS + "rect").get("class") == "f-bg k-axis" for g in panels)
    loops = [el for el in root if el.tag == NS + "path" and el.get("class") == "k-s0"]
    assert len(loops) == 2  # the residuals: thin lines in the stream's colour, looping over the row
    assert drawn(d, "Attention")[1] == "f-s0c k-s0"  # inside a panel, boxes are paler
    # the final LayerNorm, opened: its elementwise arithmetic is one node, so the dataflow stays whole
    (ln,) = [int(b[1:]) for b, label in d.boxes.items() if label == "LayerNorm.__call__"]
    inner = {n[0]: n[2] for n in d.nodes if n[3] == ln}
    assert sorted(inner.values()) == ["elementwise\nsub · div · mul · add", "elementwise\nsub · square", "mean", "mean", "var"]
    leaving = {u for u, v, _ in d.edges if u in inner and v not in inner}
    assert [inner[u] for u in leaving] == ["elementwise\nsub · div · mul · add"]  # one value leaves the panel
    entering = {u for u, v, _ in d.edges if v in inner and u not in inner}
    assert len(entering) == 1  # and one enters it


def test_attention(transformer):
    d = diagram(transformer.Attention.__call__)
    calls = labels(d, "call")
    assert sum(c.startswith("Attention.split\nf32[T, D] → f32[4, T, D // 4]") for c in calls) == 3
    assert any(c.startswith("Attention.causal · vectorized") for c in calls)
    assert labels(d, "op") == ["matmul"] * 4  # q, k, v and the output projection
    causal = [n[0] for n in d.nodes if n[2].startswith("Attention.causal")][0]
    into = [t for _, v, t in d.edges if v == causal]
    assert into == ["f32[4, T, D // 4]"] * 3
    small = transformer.Attention.build(jr.key(0), D=8, heads=2)  # sizes from the instance
    assert labels(diagram(small.__call__), "call")[0] == "Attention.split\nf32[T, 8] → f32[2, T, 4]"


def test_sizes_and_bound_methods(transformer):
    d = diagram(transformer.Transformer.__call__, T=128, blocks=6)
    assert labels(d, "in") == ["tokens: i32[128]"] and "× 6" in d.boxes.values()
    model = transformer.Transformer.build(jr.key(0), Vocab=50, D=32, F=64, blocks=4, heads=4)
    d = diagram(model.__call__)
    assert labels(d, "out") == ["return f32[T, 50]"] and "× 4" in d.boxes.values()
    with pytest.raises(TypeError, match="unknown size or parameter `Q`"):
        diagram(transformer.Transformer.__call__, Q=3)


def test_mamba(mamba):
    d = diagram(mamba.Mamba.__call__)
    assert box_of(d, "Block.__call__") == "× L"
    assert labels(d, "out") == ["return f32[T, V]"]
    assert node(d, "RMSNorm")[2] == "RMSNorm.__call__ · vectorized\nf32[D] → f32[D]"
    check_svg(d)
    assert drawn(d, "RMSNorm")[1] == "f-s0f k-s0"  # in the colour of the tokens' stream


def test_mixer_time_loop(mamba):
    d = diagram(mamba.Mixer.__call__)
    scan = node(d, "selective_scan")
    assert scan[2].endswith("→ f32[T, E]") and node(d, "Mixer.conv")[2] == "Mixer.conv\nf32[T, E] → f32[T, E]"
    conv = node(d, "Mixer.conv")[0]
    assert [t for _, v, t in d.edges if v == conv] == ["f32[T, E]"]  # the slice xz[:, :E] is passed through
    assert edge(d, "Mixer.conv", "selective_scan") == "f32[T, E]"
    d2 = diagram(mamba.Mixer.__call__, depth=2)
    loop = [b for b, label in d2.boxes.items() if label == "× T"]
    assert loop and "selective_scan" in d2.boxes.values()
    inside = sorted(n[2] for n in d2.nodes if f"b{n[3]}" == loop[0])
    assert inside == ["elementwise\nmul · add", "matmul"]  # h = exp(dt A) h + dt u B, then h @ C[t]
    assert titles(d2) == ["Mixer.conv", "selective_scan", "loop  × T"]
    check_svg(d2)
    texts = text(ET.fromstring(d.svg))
    assert "T × E" in texts  # the slice xz[:, :E] enters Mixer.conv: written by the arrow
    assert labels(d, "op").count("+") == 1  # selective_scan(...) + u * skip
    check_svg(d)


@expex.fn
def unit[T, D](x: f32[T, D]) -> f32[T, D]:
    return x / jnp.linalg.norm(x)


@expex.fn
def gate[T, D](x: f32[T, D], w: f32[D, D]) -> f32[T, D]:
    if x.sum() > 0:
        y = unit(x @ w)
    else:
        y = x * 2.0
    while y.max() > 1.0:
        y = y / 2
    return y


@expex.fn
def norm[D](x: f32[D]) -> f32[D]:
    return (x - x.mean()) / jnp.sqrt(((x - x.mean()) ** 2).sum() / 4.0)


def test_elementwise_and_mean():
    d = diagram(norm)
    ops = labels(d, "op")
    assert ops.count("mean") == 2 and "sum" in ops  # a sum divided by its count is a mean; by 4.0 it is not
    (last,) = [n for n in d.nodes if n[2].startswith("elementwise") and "div" in n[2]]
    assert edge(d, last[2], "return") == "f32[D]"  # the arithmetic that joins x and the means feeds the result
    assert {u for u, v, _ in d.edges if v == node(d, "return")[0]} == {last[0]}
    check_svg(d)


def test_branches_and_while():
    d = diagram(gate)
    assert labels(d, "in") == ["x: f32[T, D]", "w: f32[D, D]"]
    assert box_of(d, "unit") == "then" and {"if", "then", "while"} <= set(d.boxes.values())
    assert edge(d, "w", "matmul") == "f32[D, D]"
    assert edge(d, "unit", "return") == "f32[T, D]"
    assert edge(d, "x", "return") == "f32[T, D]"  # the else branch passes x through
    check_svg(d)
    assert {"if", "then", "while"} <= {t.split("  ")[0] for t in titles(d)}  # the else branch has nothing to draw


@expex.fn
def count_run[N](xs: expex.i32[N], i: expex.i32) -> expex.i32:
    n = 1
    for step in (1, -1):
        j = i + step
        while 0 <= j < N and xs[j] == xs[i]:  # n only counts: it depends on xs through the test
            n += 1
            j = j + step
    return n


def test_a_value_a_while_loop_only_counts_feeds_the_return():
    # connect_four's line_length: `return` was drawn on the left, with no edge into it
    d = diagram(count_run)
    (ret,) = [n[0] for n in d.nodes if n[1] == "out"]
    tests = [n[0] for n in d.nodes if n[2] == "test"]
    assert len(tests) == 2 and {u for u, v, _ in d.edges if v == ret} == set(tests)
    check_svg(d)


class Pair(typing.NamedTuple):
    lo: jax.Array
    hi: jax.Array


class Span[T](expex.Struct):
    lo: f32[T]
    hi: f32[T]
    width: f32[T]
    mid: f32[T]
    size: f32[T]


@expex.fn
def spans[T](x: f32[T]) -> tuple[Span[T], f32[T]]:
    return Span(x, x + 1, x * 0 + 1, x + 0.5, x), x


@expex.fn
def pair[T](x: f32[T]) -> Pair:
    return Pair(x - 1, x + 1)


def test_a_struct_result_is_labelled_by_its_class():
    # was one long flattened list of every field's type: `return T T T T T T`
    assert labels(diagram(pair), "out") == ["return Pair(lo, hi)"]
    assert labels(diagram(spans), "out") == ["return (Span(5 fields), f32[T])"]
    assert labels(diagram(gate), "out") == ["return f32[T, D]"]  # arrays: their types, as before
    check_svg(diagram(pair))


def test_page(transformer, tmp_path):
    d = diagram(transformer.Transformer.__call__)
    path = d.save(tmp_path / "t.html")
    page = path.read_text()
    assert "<script src" not in page and "cdn" not in page.lower()  # everything is inline
    blob = re.search(r"const M = (.*);\n", page).group(1)
    data = json.loads(blob)
    assert "</script" not in blob and data["name"] == "Transformer.__call__"
    calls = [b for b in data["boxes"] if b["k"] == "call"]
    assert {b["name"] for b in calls} >= {"Block.__call__", "Attention.__call__", "Attention.causal", "MLP.__call__"}
    attn = next(i for i, b in enumerate(data["boxes"]) if b["name"] == "Attention.__call__")
    assert data["boxes"][attn]["o"] and data["boxes"][attn]["loc"].endswith("transformer.py:50")
    assert "def __call__" in data["sources"][data["boxes"][attn]["src"]]
    assert data["start"] == data["depths"][0] and len(data["depths"]) >= 3  # a view per depth
    assert data["svgs"][data["start"]] == d.svg
    block = next(i for i, b in enumerate(data["boxes"]) if b["name"] == "Block.__call__")
    opened = data["clicks"][data["start"]][str(block)]  # a click on Block opens it in place
    assert f'data-box="{attn}"' in data["svgs"][opened] and f'data-box="{attn}"' not in d.svg.split("Component internals")[0]
    assert data["clicks"][opened][str(block)] == data["start"]  # and a click on its title folds it
    assert d._repr_html_().startswith("<iframe srcdoc=")


def test_save(transformer, tmp_path):
    d = diagram(transformer.Transformer.__call__)
    assert d.save(tmp_path / "t.svg").read_text() == d.svg
    png = d.save(tmp_path / "t.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert d.save(tmp_path / "dark.png", theme="dark").read_bytes() != png
    with pytest.raises(ValueError, match="theme is 'light' or 'dark'"):
        d.save(tmp_path / "t.png", theme="sepia")
    with pytest.raises(ValueError, match="cannot save a diagram as '.pdf'"):
        d.save(tmp_path / "t.pdf")


def test_png_fallbacks(transformer, tmp_path, monkeypatch):
    d = diagram(transformer.Transformer.__call__)
    monkeypatch.setattr(png, "_chrome", lambda: None)
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    if importlib.util.find_spec("matplotlib") is not None:  # drawn again by matplotlib
        assert d.save(tmp_path / "m.png").read_bytes()[:4] == b"\x89PNG"
        assert d.save(tmp_path / "m_dark.png", theme="dark").read_bytes()[:4] == b"\x89PNG"
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(RuntimeError, match="needs a browser"):
        d.save(tmp_path / "none.png")


# ---------------------------------------------------------------- measured time


@pytest.fixture(scope="module")
def timed(transformer):
    model = transformer.Transformer.build(jr.key(0), Vocab=64, D=32, F=64, blocks=2, heads=4)
    return expex.tools.diagram.timed(model.__call__, jr.randint(jr.key(1), (16,), 0, 64))


def test_timed(timed):
    d, t = timed, timed.model["timing"]
    assert t["how"] == "profiler"  # the CPU profiler's events are matched to scopes through the compiled HLO
    assert labels(d, "in") == ["tokens: i32[16]"] and "× 2" in d.boxes.values()
    assert node(d, "Block.__call__")[2].startswith("Block.__call__\nf32[16, 32] → f32[16, 32]\n")
    loop = next(i for i, b in enumerate(d.model["boxes"]) if b["l"] == "× 2")
    block = next(i for i, b in enumerate(d.model["boxes"]) if b["l"] == "Block.__call__")
    secs, share = d.timings[f"b{block}"]
    assert 0 < secs and 0 < share <= d.timings[f"b{loop}"][1] <= 1
    top = [b["t"] for b in d.model["boxes"] if b["p"] < 0]
    assert sum(top) + t["outside"] == pytest.approx(t["total"])
    assert re.search(r"\n[\d.]+ (ms|µs|s) · [\d.]+%$", node(d, "Block.__call__")[2])
    texts, classes = drawn(d, "Block.__call__")
    assert re.fullmatch(r"[\d.]+ (ms|µs|s) · [\d.]+%", texts[-1])  # the time in the box
    check_svg(d)
    assert classes == f"f-h{heat(d.model['boxes'][block]['s'])} k-s0"
    assert "measured with jax.profiler" in d.svg and "≥ 40%" in d.svg  # the header and the heat legend
    d2 = d.at(2)
    check_svg(d2)
    assert re.fullmatch(r"Block  × 2  [\d.]+ (ms|µs|s) · [\d.]+%", titles(d2)[0])
    assert "measured with jax.profiler" in d.text and "Block.__call__" in d.text and "(outside the calls)" in d.text
    assert _fn.CALL_HOOK.get() is None


def test_timed_loops_add_up_iterations(transformer):
    """A staged loop's body is one box, timed over all its iterations."""
    runs = {}
    for n in (2, 4):
        model = transformer.Transformer.build(jr.key(0), Vocab=64, D=32, F=64, blocks=n, heads=4)
        d = expex.tools.diagram.timed(model.__call__, jr.randint(jr.key(1), (16,), 0, 64))
        (block,) = [b for b in d.model["boxes"] if b["l"] == "Block.__call__"]
        runs[n] = block["n"]  # XLA instructions run per call, in the block
    assert runs[4] == pytest.approx(2 * runs[2], abs=2)


def test_timed_estimate(transformer, monkeypatch):
    def no_profiler(*a, **k):
        raise RuntimeError("no profiler here")

    monkeypatch.setattr(timing, "_profile", no_profiler)
    model = transformer.Transformer.build(jr.key(0), Vocab=64, D=32, F=64, blocks=2, heads=4)
    d = expex.tools.diagram.timed(model.__call__, jr.randint(jr.key(1), (16,), 0, 64))
    t = d.model["timing"]
    assert t["how"] == "estimate" and "no profiler here" in t["why"]
    assert "ESTIMATED from FLOPs" in d.text and "FLOP" in node(d, "Block.__call__")[2]
    block = node(d, "Block.__call__")[0]
    assert d.timings[block][1] > 0.5  # 2 blocks of 32×32 and 32×64 matmuls dominate
    check_svg(d)
    assert "ESTIMATED from FLOPs" in d.svg


def test_timed_page(timed, tmp_path):
    page = timed.save(tmp_path / "t.html").read_text()
    data = json.loads(re.search(r"const M = (.*);\n", page).group(1))
    assert data["timing"]["how"] == "profiler" and all("f-h" in svg for svg in data["svgs"].values())


# ---------------------------------------------------------------- shape errors


@expex.fn
def proj[T, D, E](x: f32[T, D], w: f32[D, E]) -> f32[T, E]:
    return x @ w


@expex.fn
def broken[T, D](x: f32[T, D], w: f32[D, D]) -> f32[T, D]:
    h = unit(proj(x, w))
    return proj(h, w[:-1])  # w loses a row: proj's D does not match


@pytest.fixture(scope="module")
def buggy(tmp_path_factory):
    """The example transformer with a bug: the keys are not split into heads (the README's error diagram)."""
    src = (ROOT / "examples" / "transformer.py").read_text()
    assert src.count("self.split(x @ self.wk)") == 1
    src = src.replace("self.split(x @ self.wk)", "x @ self.wk")
    path = tmp_path_factory.mktemp("buggy") / "buggy_transformer.py"
    path.write_text(src)
    return load("diagram_buggy", path)


def test_error_diagram(buggy):
    model = buggy.Transformer.build(jr.key(0), Vocab=50, D=32, F=64, blocks=3, heads=4)
    with pytest.raises(expex.ShapeError, match=r"Attention.causal\(\): argument `k`") as e:
        model(jr.randint(jr.key(1), (24,), 0, 50))
    assert "e.diagram" not in str(e.value)  # the message is unchanged; the hint is a note
    assert e.value.__notes__[-1] == '(see e.diagram.save("error.html"))'
    d = e.value.diagram
    assert isinstance(d, Diagram) and "_todo" in vars(d)  # built only when used
    fail = "✗ Attention.causal"
    assert d.failed == node(d, fail)[0]
    assert node(d, fail)[2] == "✗ Attention.causal · vectorized\nreceived f32[24, 32]\ndeclared k: f32[T, K]"
    assert box_of(d, fail) == "Attention.__call__"  # opened, inside the opened Block, to show the failing call
    names = {n[0]: n[2].split("\n")[0] for n in d.nodes}
    assert sorted(names[n] for n in d.feeds) == [
        "Attention.split", "Attention.split", "LayerNorm.__call__ · vectorized", "index",
        "matmul", "matmul", "matmul", "tokens: i32[24]",
    ]  # q and v split into heads, k not  # fmt: skip
    assert labels(d, "out") == []  # the trace stopped: nothing returned
    root = check_svg(d)
    assert drawn(d, fail) == (["✗ Attention.causal", "received 24 × 32", "declared k: f32[T, K]"], "f-errf k-err")
    red = [el for el in root if el.tag == NS + "path" and el.get("class") == "k-err"]
    assert len(red) == sum(1 for u, v, _ in d.edges if u in d.feeds and (v in d.feeds or v == d.failed))
    assert titles(d) == ["Block  ✗ fails inside", "Attention  ✗ fails inside"]
    assert "✗ received f32[24, 32], declared k: f32[T, K]" in d.text
    assert expex.tools.diagram.explain(e.value) is d
    assert _fn.CALL_HOOK.get() is None


def test_explain_function():
    x, w = jnp.ones((5, 3)), jnp.ones((3, 3))
    d = expex.tools.diagram.explain(broken, x, w)
    fail = node(d, "✗ proj")
    assert fail[2] == "✗ proj\nreceived f32[2, 3]\ndeclared w: f32[D, E]"
    assert d.failed == fail[0] and "argument `w` does not match" in d.error
    assert edge(d, "unit", "✗ proj") == "f32[5, 3]"  # the arguments it received
    assert edge(d, "w", "✗ proj") == "f32[2, 3]"  # w[:-1] is passed through: the type it enters with
    assert {n[2].split("\n")[0] for n in d.nodes if n[0] in d.feeds} == {"x: f32[5, 3]", "w: f32[3, 3]", "proj", "unit"}
    root = check_svg(d)
    assert "2 × 3" in text(root)  # w[:-1] enters the failing call: written by its arrow
    with pytest.raises(expex.ShapeError) as e:
        broken(x, w)
    assert e.value.diagram.nodes == d.nodes
    ok = expex.tools.diagram.explain(gate, x, w)  # nothing fails: the plain diagram on these shapes
    assert ok.error is None and ok.failed is None and labels(ok, "out") == ["return f32[5, 3]"]
    with pytest.raises(ValueError, match="no diagram"):
        expex.tools.diagram.explain(ValueError("x"))


def test_explain_root_fails():
    d = expex.tools.diagram.explain(proj, jnp.ones((5, 3)), jnp.ones((4, 3)))
    assert labels(d, "op") == ["✗ ShapeError"] and d.failed == node(d, "✗ ShapeError")[0]
    assert "proj(): argument `w`" in d.error
    check_svg(d)


def test_no_cost_on_success(monkeypatch):
    calls = []
    monkeypatch.setattr(_diagram, "attach", lambda *a: calls.append(a))
    gate(jnp.ones((5, 3)), jnp.ones((3, 3)))
    jax.jit(gate)(jnp.ones((5, 3)), jnp.ones((3, 3)))
    assert calls == []
    with pytest.raises(expex.ShapeError):
        broken(jnp.ones((5, 3)), jnp.ones((3, 3)))
    assert len(calls) == 1  # once, by the outermost call


def test_error_page(tmp_path):
    with pytest.raises(expex.ShapeError) as e:
        jax.jit(broken)(jnp.ones((5, 3)), jnp.ones((3, 3)))
    page = e.value.diagram.save(tmp_path / "e.html").read_text()
    data = json.loads(re.search(r"const M = (.*);\n", page).group(1))
    assert data["error"]["declared"] == "w: f32[D, E]" and data["error"]["got"] == "f32[2, 3]"
    assert [b["err"] for b in data["boxes"] if b["err"]] == [2]
    assert data["error"]["message"].startswith("proj(): argument `w`")
