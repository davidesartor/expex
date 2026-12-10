"""`python -m expex edit`: the source edits behind the graph editor, without a browser.

Each edit's diff on a sample module (and inside loops), the edits it refuses (with
the reason), the prover's veto, the refusal to write a file that changed since it
was read, undo and redo, the preview, and the cache that proves only what an edit
touches.
"""

import json
import textwrap
import urllib.request

import pytest

from expex.dev import edit

SAMPLE = '''\
import jax
import jax.numpy as jnp

import expex
from expex import f32


class Norm[D](expex.Module):
    scale: f32[D] = 1.0

    def __call__(self, x: f32[D]) -> f32[D]:
        return x / jnp.sqrt((x * x).mean() + 1e-6) * self.scale


class Gate[D](expex.Module):
    w: f32[D] = 1.0

    def __call__(self, x: f32[D]) -> f32[D]:
        return x * jax.nn.sigmoid(self.w)


class Up[D, F](expex.Module):
    w: f32[D, F] = jax.nn.initializers.normal(0.1)

    def __call__(self, x: f32[D]) -> f32[F]:
        return x @ self.w


class Liar[D](expex.Module):
    """Declares f32[D] -> f32[D] but doubles its input's length."""

    w: f32[D] = 1.0

    def __call__(self, x: f32[D]) -> f32[D]:
        return jnp.concatenate([x, x])


class Bare[D](expex.Module):
    """Nothing to build from a key."""

    def __call__(self, x: f32[D]) -> f32[D]:
        return x


class Block[D, F](expex.Module):
    norm1: Norm[D]
    up: Up[D, F]
    down: Up[F, D]

    def __call__[T](self, x: f32[T, D]) -> f32[T, D]:
        h = self.up(self.norm1(x))  # the hidden layer
        return x + self.down(h)


class Stack[D, F](expex.Module):
    blocks: list[Block[D, F]]
    norm: Norm[D]

    def __call__[T](self, x: f32[T, D]) -> f32[T, D]:
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


if __name__ == "__main__":
    Block.build(jax.random.key(0), D=16, F=24)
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
         "Bare.build(key, ...) cannot be"),
        ("rename", lambda g: dict(field="norm1", name="up"), "already has 'up'"),
        ("rename", lambda g: dict(field="norm1", name="class"), "not a valid name"),
    ],
)
def test_refused(session, path, op, args, reason):
    p = session.propose(op, **args(session.graph))
    assert not p.ok
    assert reason in p.reason
    assert not p.token and path.read_text() == SAMPLE


LOOPS = SAMPLE.split("if __name__")[0] + '''
@expex.fn
def act[D](x: f32[D]) -> f32[D]:
    return jax.nn.gelu(x)


@expex.fn
def rnn[T, D](xs: f32[T, D], h: f32[D]) -> f32[D]:
    for x in xs:  # over time: a lax.scan carrying h
        h = jnp.tanh(h + x)
    return h


class Deep[D, F](expex.Struct):
    blocks: list[Block[D, F]]
    norm: Norm[D]

    def __call__[T](self, x: f32[T, D]) -> f32[T, D]:
        for block in self.blocks:  # over layers
            y = block(x)
            x = self.norm(y)
        return x
'''


@pytest.fixture
def loops(tmp_path):
    p = tmp_path / "loops.py"
    p.write_text(LOOPS)
    return p


def test_loop_over_layers_is_editable(loops):
    s = edit.Session(loops, "Deep", {"D": 16, "F": 24})
    g = s.graph
    block, norm = g.find(label="Block"), g.find(field="norm")
    assert g.nodes[block].editable and g.nodes[norm].editable and g.regions[0].editable
    assert g.slots[g.nodes[block].slots[0]].carried  # x: the loop's carry after the first iteration
    p = s.propose("insert", edge=f"{block}>{g.edge(block, norm)}", entry="Gate")
    assert p.ok, p.reason
    assert changed(p) == [
        "+    gate: Gate[D]",
        "-            x = self.norm(y)",
        "+            x = self.norm(self.gate(y))",
    ]
    assert any("shared by all of them" in n for n in p.notes)
    p = s.propose("residual", node=norm)
    assert p.ok, p.reason
    assert changed(p) == ["-            x = self.norm(y)", "+            x = y + self.norm(y)"]
    p = s.propose("residual", node=block)
    assert p.ok and p.what == "add a residual around block: x + block(x)"
    assert changed(p) == ["-            y = block(x)", "+            y = x + block(x)"]
    p = s.propose("delete", node=norm)
    assert p.ok, p.reason
    assert changed(p) == ["-    norm: Norm[D]", "-            x = self.norm(y)", "+            x = y"]
    p = s.propose("swap", node=norm, entry="Gate")
    assert p.ok and changed(p) == ["-    norm: Norm[D]", "+    norm: Gate[D]"]


def test_rewire_inside_a_loop(loops):
    """The parameter x is the loop's carry inside the loop: wiring the input itself in names it first."""
    s = edit.Session(loops, "Deep", {"D": 16, "F": 24})
    g = s.graph
    x, norm, block = g.find(kind="in"), g.find(field="norm"), g.find(label="Block")
    p = s.propose("rewire", source=x, slot=g.nodes[norm].slots[0])
    assert p.ok, p.reason
    assert changed(p) == [
        "+        x0 = x",
        "-            x = self.norm(y)",
        "+            x = self.norm(x0)",
    ]
    out = g.nodes[g.find(kind="out")].slots[0]
    p = s.propose("rewire", source=block, slot=out)
    assert not p.ok and "inside a loop that return is not in" in p.reason
    assert s.check({"kind": "wire", "from": block})["slots"][out]["status"] == "bad"


def test_loop_over_time_is_editable(loops):
    s = edit.Session(loops, "rnn", {"D": 16})
    g = s.graph
    xs, add = g.find(label="xs"), g.find(label="+")
    p = s.propose("insert", edge=f"{xs}>{g.edge(xs, add)}", entry="act")
    assert p.ok, p.reason
    assert changed(p) == ["-        h = jnp.tanh(h + x)", "+        h = jnp.tanh(h + act(x))"]
    assert "inside the loop: act runs on every iteration" in p.notes


@pytest.mark.parametrize(
    "op, args, reason",
    [
        ("delete", lambda g: dict(node=g.find(label="Block")), "what the loop over self.blocks runs"),
        ("swap", lambda g: dict(node=g.find(label="Block"), entry="Norm"), "a list of modules is swapped in the source"),
        ("rewire", lambda g: dict(source=g.find(kind="in"), slot=g.nodes[g.find(label="Block")].slots[0]), "already connected"),
    ],
)
def test_refused_inside_a_loop(loops, op, args, reason):
    s = edit.Session(loops, "Deep", {"D": 16, "F": 24})
    p = s.propose(op, **args(s.graph))
    assert not p.ok and reason in p.reason
    assert loops.read_text() == LOOPS


def test_branches_and_other_loops_stay_read_only():
    text = textwrap.dedent('''\
        class Net:
            def __call__(self, x, flag):
                for layer in self.layers:
                    if flag:
                        x = layer(x)
                if flag:
                    x = self.norm(x)
                return x
    ''')
    g = edit.Graph(text, "Net", None)
    loop, branch = g.regions[0], g.regions[2]
    assert not loop.editable and "whose body has a `if` statement" in loop.why
    assert branch.kind == "if" and not branch.editable and "only one branch runs" in branch.why
    assert all(not n.editable for n in g.nodes.values() if n.region >= 0)


def test_preview_marks_new_and_changed_blocks(session):
    g = session.graph
    n, up = g.find(field="norm1"), g.find(field="up")
    p = session.propose("insert", edge=f"{n}>{g.edge(n, up)}", entry="Gate")
    pv = p.preview
    assert "<svg" in pv["svg"]
    assert [pv["labels"][i] for i in pv["new"]] == ["gate · Gate"]
    assert [pv["labels"][i] for i in pv["changed"]] == ["up · Up"]
    p = session.propose("residual", node=n)  # a new +, which up now takes; the old + (x + down(h)) is unchanged
    pv = p.preview
    assert [pv["labels"][i] for i in pv["new"]] == ["+"] and [pv["labels"][i] for i in pv["changed"]] == ["up · Up"]
    p = session.propose("delete", node=n)
    assert p.preview["removed"] == ["norm1 · Norm"] and [p.preview["labels"][i] for i in p.preview["changed"]] == ["up · Up"]


# ------------------------------------------------------------------ undo and redo


def test_undo_and_redo(session, path):
    g = session.graph
    n, up = g.find(field="norm1"), g.find(field="up")
    p = session.propose("insert", edge=f"{n}>{g.edge(n, up)}", entry="Gate")
    assert session.apply(p.token)["ok"]
    edited = path.read_text()
    h = session.state()["history"]
    assert [x["what"] for x in h["steps"]] == [p.what] and h["position"] == 1 and h["undo"] and not h["redo"]
    r = session.undo()
    assert r["ok"] and path.read_text() == SAMPLE
    assert [ln for ln in r["diff"].splitlines() if ln[:1] in "+-" and ln[:3] not in ("+++", "---")] == [
        "-    gate: Gate[D]",
        "-        h = self.up(self.gate(self.norm1(x)))  # the hidden layer",
        "+        h = self.up(self.norm1(x))  # the hidden layer",
    ]
    assert any(c["name"] == "expex.tools.prove(Block)" and c["ok"] for c in r["checks"])
    assert r["history"]["position"] == 0 and r["history"]["redo"] and not r["history"]["undo"]
    assert not session.undo()["ok"]  # nothing left to undo
    r = session.redo()
    assert r["ok"] and path.read_text() == edited
    # a new edit after an undo drops what could be redone
    assert session.undo()["ok"]
    p = session.propose("rename", field="norm1", name="pre")
    assert session.apply(p.token)["ok"]
    h = session.state()["history"]
    assert [x["what"] for x in h["steps"]] == ["rename norm1 to pre (1 uses)"] and not h["redo"]


def test_undo_refused_when_the_file_changed(session, path):
    p = session.propose("delete", node=session.graph.find(field="norm1"))
    assert session.apply(p.token)["ok"]
    outside = p.new + "# edited elsewhere\n"
    path.write_text(outside)
    assert session.state()["history"]["changed"]
    r = session.undo()
    assert not r["ok"] and "changed outside the editor" in r["reason"]
    assert path.read_text() == outside and r["history"]["position"] == 1
    path.write_text(p.new)  # back as the editor left it: undo works again
    assert session.undo()["ok"] and path.read_text() == SAMPLE
    path.write_text(SAMPLE + "# again\n")
    r = session.redo()
    assert not r["ok"] and "changed outside the editor" in r["reason"] and path.read_text() == SAMPLE + "# again\n"


def test_undo_to_a_state_that_already_failed(path):
    """Renaming norm1 to pre fixes Block.extra (it called self.pre); undoing it breaks it again: allowed, and said."""
    path.write_text(SAMPLE.replace(
        "        return x + self.down(h)\n",
        "        return x + self.down(h)\n\n    def extra[T](self, x: f32[T, D]) -> f32[T, D]:\n        return self.pre(x)\n"))  # fmt: skip
    s = edit.Session(path, "Block", {"D": 16, "F": 24})
    assert not s.current().reports["Block.extra"][0]
    p = s.propose("rename", field="norm1", name="pre")
    assert p.ok, p.reason
    assert s.apply(p.token)["ok"] and s.current().reports["Block.extra"][0]
    r = s.undo()
    assert r["ok"], r["reason"]
    assert any("already failed" in n and "Block.extra" in n for n in r["notes"])
    assert any(c["name"] == "expex.tools.prove(Block.extra)" and not c["ok"] for c in r["checks"])


# ------------------------------------------------------------------ speed: proofs are cached by the code they depend on


def test_only_what_an_edit_touches_is_proved_again(session):
    w = session.worker
    assert {"Norm.__call__", "Block.__call__", "Stack.__call__", "Liar.__call__"} <= set(w.proved)  # the first version
    g = session.graph
    n, up = g.find(field="norm1"), g.find(field="up")
    edge = f"{n}>{g.edge(n, up)}"
    k = len(w.proved)
    p = session.propose("insert", edge=edge, entry="Gate")
    assert w.proved[k:] == ["Block.__call__", "Stack.__call__"]  # Block, and Stack, whose blocks are Blocks
    k = len(w.proved)
    assert session.propose("rename", field="norm1", name="pre").ok
    assert sorted(w.proved[k:]) == ["Block.__call__", "Stack.__call__"]
    k = len(w.proved)
    assert session.propose("insert", edge=edge, entry="Gate").ok  # proposed again: nothing to prove
    assert session.apply(p.token)["ok"] and session.state()["metrics"]["proved"]  # the proposal's version is reused
    assert session.undo()["ok"] and session.redo()["ok"]
    assert w.proved[k:] == []
    assert session.check({"kind": "insert", "entry": "Norm"})["edges"] and w.proved[k:] == []  # checks never prove


def test_cache_keys_follow_the_code():
    keys = edit._unit_keys(SAMPLE)
    up = edit._unit_keys(SAMPLE.replace("return x @ self.w", "return (x @ self.w) * 1.0"))
    assert {k for k in keys if keys[k] != up[k]} == {"Up", "Block", "Stack"}  # Up, and what uses it
    assert edit._unit_keys(SAMPLE.replace("# the hidden layer", "# a comment")) == keys  # comments do not count
    moved = edit._unit_keys(SAMPLE.replace("class Norm", "\n\nclass Norm"))
    assert moved == keys  # nor positions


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
        assert p["ok"] and p["token"] and "+    pre: Norm[D]" in p["diff"] and p["preview"]["svg"].startswith("<svg")

        def post(route, body):
            req = urllib.request.Request(url + route, json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as r:
                return json.load(r)

        assert post("/api/apply", {"token": p["token"]})["ok"]
        assert post("/api/undo", {})["ok"] and post("/api/redo", {})["ok"]
        with urllib.request.urlopen(url + "/api/state") as r:
            assert json.load(r)["history"]["position"] == 1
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
