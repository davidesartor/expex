"""`python -m expex edit`: the source edits behind the graph editor, without a browser.

Each edit's diff on a sample module, the edits it refuses (with the reason), the
prover's veto, and the refusal to write a file that changed since it was read.
"""

import json
import textwrap
import urllib.request

import pytest

from expex.tools import edit

SAMPLE = '''\
import jax
import jax.numpy as jnp

import expex
from expex import f32


@expex.struct
class Norm[D]:
    scale: f32[D] = 1.0

    def __call__(self, x: f32[D]) -> f32[D]:
        return x / jnp.sqrt((x * x).mean() + 1e-6) * self.scale


@expex.struct
class Gate[D]:
    w: f32[D] = 1.0

    def __call__(self, x: f32[D]) -> f32[D]:
        return x * jax.nn.sigmoid(self.w)


@expex.struct
class Up[D, F]:
    w: f32[D, F] = jax.nn.initializers.normal(0.1)

    def __call__(self, x: f32[D]) -> f32[F]:
        return x @ self.w


@expex.struct
class Liar[D]:
    """Declares f32[D] -> f32[D] but doubles its input's length."""

    w: f32[D] = 1.0

    def __call__(self, x: f32[D]) -> f32[D]:
        return jnp.concatenate([x, x])


@expex.struct
class Bare[D]:
    """Nothing to build from a key."""

    def __call__(self, x: f32[D]) -> f32[D]:
        return x


@expex.struct
class Block[D, F]:
    norm1: Norm[D]
    up: Up[D, F]
    down: Up[F, D]

    def __call__[T](self, x: f32[T, D]) -> f32[T, D]:
        h = self.up(self.norm1(x))  # the hidden layer
        return x + self.down(h)


@expex.struct
class Stack[D, F]:
    blocks: list[Block[D, F]]
    norm: Norm[D]

    def __call__[T](self, x: f32[T, D]) -> f32[T, D]:
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


if __name__ == "__main__":
    Block(jax.random.key(0), D=16, F=24)
'''


@pytest.fixture
def path(tmp_path):
    p = tmp_path / "model.py"
    p.write_text(SAMPLE)
    return p


@pytest.fixture
def session(path):
    return edit.Session(path, "Block", {"D": 16, "F": 24})


def changed(p: edit.Proposal) -> list[str]:
    """The diff's changed lines, without the file names."""
    return [ln for ln in p.diff.splitlines() if ln[:1] in "+-" and ln[:3] not in ("+++", "---")]


def test_graph_is_read_from_the_source(session):
    g = session.graph
    kinds = [(n.kind, n.label, n.type) for n in g.nodes.values()]
    assert kinds == [
        ("in", "x", "f32[T, D]"),
        ("call", "norm1 · Norm", "f32[T, D]"),
        ("call", "up · Up", "f32[T, F]"),
        ("call", "down · Up", "f32[T, D]"),
        ("op", "+", "f32[T, D]"),
        ("out", "return", "f32[T, D]"),
    ]
    up, down = g.find(field="up"), g.find(field="down")
    assert g.src(g.slots[g.edge(up, down)].expr) == "h"  # down takes `h`, which up computed
    palette = {e.ref: e.sig for e in session.current().palette}
    assert palette["Norm"] == "Norm[D]: f32[D] -> f32[D]"
    assert palette["Up"] == "Up[D, F]: f32[D] -> f32[F]"


def test_insert(session, path):
    g = session.graph
    n, up = g.find(field="norm1"), g.find(field="up")
    p = session.propose("insert", edge=f"{n}>{g.edge(n, up)}", entry="Gate")
    assert p.ok, p.reason
    assert changed(p) == [
        "+    gate: Gate[D]",
        "-        h = self.up(self.norm1(x))  # the hidden layer",
        "+        h = self.up(self.gate(self.norm1(x)))  # the hidden layer",
    ]
    assert "maps over T" in p.notes[0]
    assert p.before["count"] == 16 + 2 * 16 * 24 and p.after["count"] == p.before["count"] + 16
    assert path.read_text() == SAMPLE  # nothing is written before apply
    r = session.apply(p.token)
    assert r["ok"] and path.read_text() == p.new
    assert session.graph.find(field="gate")  # the graph is read again from the file


def test_insert_a_second_module_of_a_class_numbers_it(session):
    g = session.graph
    x, n = g.find(kind="in"), g.find(field="norm1")
    p = session.propose("insert", edge=f"{x}>{g.edge(x, n)}", entry="Norm")
    assert p.ok, p.reason
    assert changed(p)[0] == "+    norm2: Norm[D]"


def test_delete(session):
    p = session.propose("delete", node=session.graph.find(field="norm1"))
    assert p.ok, p.reason
    assert changed(p) == [
        "-    norm1: Norm[D]",
        "-        h = self.up(self.norm1(x))  # the hidden layer",
        "+        h = self.up(x)  # the hidden layer",
    ]
    assert p.after["count"] == p.before["count"] - 16


def test_delete_a_residual_add(session):
    p = session.propose("delete", node=session.graph.find(label="+"))
    assert p.ok, p.reason
    assert changed(p) == ["-        return x + self.down(h)", "+        return self.down(h)"]


def test_swap(session):
    p = session.propose("swap", node=session.graph.find(field="norm1"), entry="Gate")
    assert p.ok, p.reason
    assert changed(p) == ["-    norm1: Norm[D]", "+    norm1: Gate[D]"]


def test_residual(session):
    p = session.propose("residual", node=session.graph.find(field="norm1"))
    assert p.ok, p.reason
    assert changed(p) == [
        "-        h = self.up(self.norm1(x))  # the hidden layer",
        "+        h = self.up(x + self.norm1(x))  # the hidden layer",
    ]


def test_residual_names_a_computed_input_once(path):
    path.write_text(SAMPLE.replace("        h = self.up(self.norm1(x))", "        h = self.up(self.norm1(x * 2.0))"))
    s = edit.Session(path, "Block", {"D": 16, "F": 24})
    g = s.graph
    p = s.propose("residual", node=g.find(field="norm1"))
    assert p.ok, p.reason
    assert changed(p) == [
        "-        h = self.up(self.norm1(x * 2.0))  # the hidden layer",
        "+        h1 = x * 2.0",  # `h` is taken
        "+        h = self.up(h1 + self.norm1(h1))  # the hidden layer",
    ]


def test_rename(session):
    p = session.propose("rename", field="norm1", name="pre")
    assert p.ok, p.reason
    assert changed(p) == [
        "-    norm1: Norm[D]",
        "+    pre: Norm[D]",
        "-        h = self.up(self.norm1(x))  # the hidden layer",
        "+        h = self.up(self.pre(x))  # the hidden layer",
    ]


def test_rewire(session):
    g = session.graph
    x, up = g.find(kind="in"), g.find(field="up")
    p = session.propose("rewire", source=x, slot=g.nodes[up].slots[0])
    assert p.ok, p.reason
    assert changed(p) == [
        "-        h = self.up(self.norm1(x))  # the hidden layer",
        "+        h = self.up(x)  # the hidden layer",
    ]


@pytest.mark.parametrize(
    "op, args, reason",
    [
        ("insert", lambda g: dict(edge=f"{g.find(field='norm1')}>{g.edge(g.find(field='norm1'), g.find(field='up'))}", entry="Up"),
         "Up returns f32[T, F] here, but f32[T, D] goes on to the next block"),
        ("delete", lambda g: dict(node=g.find(field="up")), "turns f32[T, D] into f32[T, F]"),
        ("residual", lambda g: dict(node=g.find(field="up")), "x + up · Up(x) needs one type"),
        ("swap", lambda g: dict(node=g.find(field="norm1"), entry="Up"), "returns f32[T, F] here"),
        ("rewire", lambda g: dict(source=g.find(field="up"), slot=g.nodes[g.find(kind="out")].slots[0]),
         "the return is declared f32[T, D]: D is 16, but this is F = 24"),
        ("rewire", lambda g: dict(source=g.find(field="down"), slot=g.nodes[g.find(field="up")].slots[0]),
         "is computed after"),
        ("insert", lambda g: dict(edge=f"{g.find(field='norm1')}>{g.edge(g.find(field='norm1'), g.find(field='up'))}", entry="Bare"),
         "Bare(key, ...) cannot be"),
        ("rename", lambda g: dict(field="norm1", name="up"), "already has 'up'"),
        ("rename", lambda g: dict(field="norm1", name="class"), "not a valid name"),
    ],
)
def test_refused(session, path, op, args, reason):
    p = session.propose(op, **args(session.graph))
    assert not p.ok
    assert reason in p.reason
    assert not p.token and path.read_text() == SAMPLE


def test_refused_inside_a_loop(path):
    s = edit.Session(path, "Stack", {"D": 16, "F": 24})
    g = s.graph
    block = g.find(label="Block")
    assert not g.nodes[block].editable and "read-only" in g.nodes[block].why
    p = s.propose("delete", node=block)
    assert not p.ok and "inside a `for`" in p.reason
    assert s.check({"kind": "insert", "entry": "Norm"})["edges"][f"{g.find(kind='in')}>{g.nodes[block].slots[0]}"]["status"] == "bad"


def test_the_prover_has_the_last_word(session, path):
    """Liar's signature fits, so the live check passes; its body does not, so the edited Block fails to prove."""
    g = session.graph
    n, up = g.find(field="norm1"), g.find(field="up")
    fits = session.check({"kind": "insert", "entry": "Liar"})["edges"][f"{n}>{g.edge(n, up)}"]
    assert fits["status"] == "maps"
    p = session.propose("insert", edge=f"{n}>{g.edge(n, up)}", entry="Liar")
    assert not p.ok and "does not prove" in p.reason
    assert not p.token and path.read_text() == SAMPLE


def test_live_checks(session):
    g = session.graph
    up = g.find(field="up")
    wires = session.check({"kind": "wire", "from": up})["slots"]
    assert wires[g.nodes[g.find(field="down")].slots[0]]["status"] == "same"
    assert "D is 16, but this is F = 24" in wires[g.nodes[g.find(kind="out")].slots[0]]["text"]
    swaps = session.check({"kind": "swap", "node": g.find(field="norm1")})["entries"]
    assert swaps["Gate"]["status"] == "maps" and swaps["Up"]["status"] == "bad"


def test_apply_refuses_a_file_changed_on_disk(session, path):
    p = session.propose("delete", node=session.graph.find(field="norm1"))
    assert p.ok
    path.write_text(SAMPLE + "# edited elsewhere\n")
    r = session.apply(p.token)
    assert not r["ok"] and "changed since" in r["reason"]
    assert path.read_text() == SAMPLE + "# edited elsewhere\n"
    assert not session.apply(p.token)["ok"]  # the proposal is gone


def test_page_and_server(session):
    page = edit.page_html()
    assert 'id="palette"' in page and "window.expexEdit" in page and 'id="stage"' in page
    server = edit.serve(session, open_browser=False)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(url + "/api/state") as r:
            st = json.load(r)
        assert st["target"] == "Block" and st["metrics"]["proved"] and "<svg" in st["M"]["svgs"][""]
        assert all(e["pts"] for e in st["edges"])
        req = urllib.request.Request(url + "/api/propose", json.dumps({"op": "rename", "field": "norm1", "name": "pre"}).encode(),
                                     {"Content-Type": "application/json"})  # fmt: skip
        with urllib.request.urlopen(req) as r:
            p = json.load(r)
        assert p["ok"] and p["token"] and "+    pre: Norm[D]" in p["diff"]
    finally:
        server.shutdown()


def test_cli_usage(capsys):
    assert edit.main(["--help"]) == 0
    assert "FILE:TARGET" in capsys.readouterr().out
    assert edit.main(["nope.py"]) == 2


def test_function_target(tmp_path):
    p = tmp_path / "fns.py"
    p.write_text(textwrap.dedent('''\
        import jax
        import expex
        from expex import f32


        @expex.fn
        def act[D](x: f32[D]) -> f32[D]:
            return jax.nn.gelu(x)


        @expex.fn
        def body[T, D](x: f32[T, D]) -> f32[T, D]:
            return x + act(x)
    '''))
    s = edit.Session(p, "body", {"D": 8})
    g = s.graph
    a = g.find(label="act")
    assert s.propose("residual", node=a).ok
    x = g.find(kind="in")
    ins = s.propose("insert", edge=f"{x}>{g.edge(x, a)}", entry="act")
    assert ins.ok and changed(ins)[-1] == "+    return x + act(act(x))"
