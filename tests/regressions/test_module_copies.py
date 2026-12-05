"""The same file imported under two module names gives two independent sets of functions."""

import importlib.util
import textwrap

import jax.numpy as jnp

SOURCE = textwrap.dedent('''
    import jax.numpy as jnp
    import expex
    from expex import f32

    @expex.struct
    class Pair[N]:
        a: f32[N]
        b: f32[N]

    @expex.fn
    def build[N](x: f32[N]) -> Pair[N]:
        p: Pair[N] = Pair(x, x + 1)   # an annotated local naming this module's class
        return p
''')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_annotated_locals_follow_their_own_module(tmp_path):
    path = tmp_path / "model.py"
    path.write_text(SOURCE)
    first, second = load(path, "copy_one"), load(path, "copy_two")
    assert first.Pair is not second.Pair
    assert isinstance(first.build(jnp.ones(3)), first.Pair)
    # the local's annotation must resolve to the second module's class, not the first's
    assert isinstance(second.build(jnp.ones(3)), second.Pair)
