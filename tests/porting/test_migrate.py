"""``python -m expex migrate jaxtyping``: jaxtyping annotations rewritten in expex's style (``porting/migrate.py``)."""

import importlib.util
import pathlib
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import pytest

import expex
from expex.core.annotations.errors import code_of


def raises(code: str, f, *args):
    with pytest.raises(Exception) as e:
        f(*args)
    assert code_of(e.value) == code, e.value
    return str(e.value)


ones = jnp.ones

MODEL = '''\
"""A model."""
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from jaxtyping import Array, Float, Int, PRNGKeyArray

D = 64


class Linear:
    weight: Float[Array, "out in"]

    def __init__(self, key: PRNGKeyArray, d_in: int, d_out: int):
        self.weight = jax.random.normal(key, (d_out, d_in))

    def __call__(self, x: Float[Array, "in"]) -> Float[Array, "out"]:
        return self.weight @ x


def attend(q: Float[Array, "batch seq_len d"], k: Float[Array, "batch s d"]) -> Float[Array, "batch seq_len s"]:
    return jnp.einsum("btd,bsd->bts", q, k) / D


def shift(x: Float[Array, "*batch t"], i: Int[Array, ""]) -> Float[Array, "*batch t+1"]:
    y: Float[Array, "*batch 1"] = jnp.zeros(x.shape[:-1] + (1,))
    return jnp.concatenate([y, x], -1)
'''


def test_migrate(tmp_path, monkeypatch, capsys):
    from expex.dev.cli import main

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "model.py"
    path.write_text(MODEL)
    assert main(["migrate", "jaxtyping", "model.py"]) == 0
    diff = capsys.readouterr().out
    assert diff.startswith("--- a/model.py\n+++ b/model.py\n")
    assert path.read_text() == MODEL  # a diff only
    assert "+def attend[Batch, SeqLen, d, S](q: Float[Batch, SeqLen, d], k: Float[Batch, S, d]) -> Float[Batch, SeqLen, S]:" in diff
    assert main(["migrate", "jaxtyping", "model.py", "--write"]) == 0
    assert "1 file rewritten" in capsys.readouterr().out
    new = path.read_text()
    for line in [
        "    pass\n",  # the TYPE_CHECKING block had only jaxtyping's imports
        "import expex\nfrom expex import Int, Float, Key\n",
        "class Linear[Out, In]:\n    weight: Float[Out, In]\n",
        "    def __init__(self, key: Key, d_in: int, d_out: int):\n",  # a constructor is not decorated
        "    @expex.fn\n    def __call__(self, x: Float[In]) -> Float[Out]:\n",
        # D is a global the body reads: the size d keeps its name
        "@expex.fn\ndef attend[Batch, SeqLen, d, S](",
        "@expex.fn\ndef shift[*Batch, T](x: Float[*Batch, T], i: Int) -> Float[*Batch, T + 1]:\n",
        "    y: Float[*Batch, 1] = ",
    ]:
        assert line in new, (line, new)
    assert "jaxtyping" not in new
    m = load_file(path)
    assert m.attend(ones((2, 3, 4)), ones((2, 5, 4))).shape == (2, 3, 5)
    assert m.shift(ones((2, 3)), jnp.int32(0)).shape == (2, 4)
    lin = m.Linear(jax.random.key(0), 4, 3)
    assert lin(ones(4)).shape == (3,)
    assert all(expex.tools.prove(f).ok for f in (m.attend, m.shift, m.Linear.__call__))


def load_file(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(path.stem + "_migrated", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_migrate_keeps_what_expex_cannot_write(tmp_path):
    from expex.porting.migrate import migrate

    path = tmp_path / "kept.py"
    path.write_text(textwrap.dedent('''\
        from typing import TYPE_CHECKING
        from jaxtyping import Array, Float, jaxtyped
        from beartype import beartype

        @jaxtyped(typechecker=beartype)
        def add(x: Float[Array, "b d"], y: Float[Array, "b d"]) -> Float[Array, "b d"]:
            return x + y

        def broadcast(x: Float[Array, "#b d"], y: Float[Array, "b d"]) -> Float[Array, "b d"]:
            return x + y

        def odd(x: Float[Array, "?b"]):
            return x

        Image = Float[Array, "h w 3"]
    '''))
    m = migrate(path, float_as="f32")
    new = m.new
    # `#b` stays jaxtyping's (expex reads it), so jaxtyping's Float stays and expex's is qualified
    assert "from jaxtyping import Array, Float\n" in new
    assert "@expex.fn\ndef add[B, D](x: expex.f32[B, D], y: expex.f32[B, D]) -> expex.f32[B, D]:" not in new
    assert "@expex.fn\ndef add[B, D](x: f32[B, D], y: f32[B, D]) -> f32[B, D]:" in new  # --float f32
    assert "jaxtyped" not in new.split("def add")[1].split("def broadcast")[0]
    assert "@expex.fn\ndef broadcast(x: Float[Array, \"#b d\"]" in new  # kept, and checked by expex as is
    assert "\ndef odd(" in new and "@expex.fn\ndef odd" not in new  # `?b`: expex cannot read it
    assert [k.split(":")[0] for k in m.kept] == ["broadcast", "odd", "Image"]
    assert "decorated with @expex.fn" in m.kept[0]
    assert m.diff().count("\n+") >= 3 and str(m).endswith(m.kept[-1])


def test_migrate_names_float_qualified_when_jaxtyping_float_stays(tmp_path):
    from expex.porting.migrate import migrate

    path = tmp_path / "q.py"
    path.write_text(textwrap.dedent('''\
        from jaxtyping import Array, Float

        def f(x: Float[Array, "n"]) -> Float[Array, "n"]:
            return x

        def g(x: Float[Array, "#n"]) -> Float[Array, "n"]:
            return x
    '''))
    new = migrate(path).new
    assert "def f[N](x: expex.Float[N]) -> expex.Float[N]:" in new
    assert "from jaxtyping import Array, Float\nimport expex\n" in new


def test_migrate_passes_sizes_through_classes(tmp_path):
    """jaxtyping's names mean one size throughout: a struct of structs, and the functions taking it, say so."""
    from expex.porting.migrate import migrate

    path = tmp_path / "params.py"
    path.write_text(textwrap.dedent('''\
        from typing import NamedTuple
        from jaxtyping import Array, Float

        class Initial(NamedTuple):
            mean: Float[Array, "state"]

        class Dynamics(NamedTuple):
            weights: Float[Array, "state state"]

        class Params(NamedTuple):
            initial: Initial
            dynamics: Dynamics
            history: list[Initial]  # each element may have its own sizes: left as it is

        def step(params: Params, x: Float[Array, "state"]) -> Float[Array, "state"]:
            return params.dynamics.weights @ x + params.initial.mean
    '''))
    new = migrate(path).new
    assert "class Initial[State](NamedTuple):\n    mean: Float[State]" in new
    assert "class Params[State](NamedTuple):\n    initial: Initial[State]\n    dynamics: Dynamics[State]\n    history: list[Initial]" in new
    assert "def step[State](params: Params[State], x: Float[State]) -> Float[State]:" in new
    path.write_text(new)
    m = load_file(path)
    p = m.Params(m.Initial(ones(3)), m.Dynamics(ones((3, 3))), [])
    assert m.step(p, ones(3)).shape == (3,)
    assert "State is 3" in raises("EX101", m.step, p, ones(4))  # the struct's size is the function's
    assert expex.tools.prove(m.step).ok


def test_migrate_refuses_a_file_changed_since(tmp_path):
    from expex.porting.migrate import migrate

    path = tmp_path / "c.py"
    path.write_text('from jaxtyping import Array, Float\n\ndef f(x: Float[Array, "n"]):\n    return x\n')
    m = migrate(path)
    path.write_text(path.read_text() + "\n# edited\n")
    with pytest.raises(RuntimeError) as e:
        m.apply()
    assert code_of(e.value) == "EX707"


def test_migrate_command_line(tmp_path):
    path = tmp_path / "cli.py"
    path.write_text('from jaxtyping import Array, Float\n\ndef f(x: Float[Array, "n"]):\n    return x\n')
    r = subprocess.run([sys.executable, "-m", "expex", "migrate", "jaxtyping", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "+def f[N](x: Float[N]):" in r.stdout
    r = subprocess.run([sys.executable, "-m", "expex", "migrate", "nothing"], capture_output=True, text=True)
    assert r.returncode == 2 and "usage" in r.stderr
