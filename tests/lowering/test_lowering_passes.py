"""The lowering passes: each is a value-preserving rewrite, so a program gives the same results with it off.

For each pass, programs that exercise it (it fires) are run with the pass on and
off, eagerly and jitted, and their results and gradients compared: equal, or
within float rounding where the order of a sum changes. Off, the program is the
plain lowering. Then the settings (``expex.config.passes``, ``EXPEX_PASSES``,
``@expex.fn(passes=...)``), what ``expex.tools.explain`` shows, and ``expex.tools.tune``.
"""

import itertools
import os
import subprocess
import sys

import jax
import jax.extend.core
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import expex
from expex import f32, fn, i32, lowering


_NONCE = itertools.count()


def fired_in(f, *args) -> set[str]:
    """The passes that act while ``f(*args)`` is traced.

    Traced afresh: JAX reuses traces (of ``f``, of ``jnp.matmul`` batched, ...) made
    under the same settings, and a pass records only what it does while tracing.
    """
    token = lowering.enter({"_nonce": next(_NONCE)})  # another key for JAX's tracing caches
    try:
        with lowering.record() as events:
            jax.make_jaxpr(f)(*args)
    finally:
        lowering.leave(token)
    return {name for name, _ in events}


def primitives(f, *args) -> list[tuple[str, tuple]]:
    """Every equation of the program, nested ones too: (primitive, first output shape)."""
    out = []

    def walk(j):
        for e in j.eqns:
            out.append((e.primitive.name, tuple(getattr(e.outvars[0].aval, "shape", ())) if e.outvars else ()))
            for p in e.params.values():
                for sub in p if isinstance(p, (tuple, list)) else (p,):
                    if isinstance(sub, jax.extend.core.ClosedJaxpr):
                        walk(sub.jaxpr)
                    elif isinstance(sub, jax.extend.core.Jaxpr):
                        walk(sub)

    walk(jax.make_jaxpr(f)(*args).jaxpr)
    return out


def same(a, b, exact: bool):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        if exact:
            np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_allclose(x, y, rtol=2e-6, atol=2e-6)


def on_and_off(name: str, f, *args, exact: bool, others=None):
    """``f(*args)`` with the pass on and off, eagerly and jitted: the pass fires on, not off, and the results agree."""
    others = others or {}
    with expex.config(passes={**others, name: True}):
        assert name in fired_in(f, *args)
        eager_on, jit_on = f(*args), jax.jit(f)(*args)
    with expex.config(passes={**others, name: False}):
        assert name not in fired_in(f, *args)
        eager_off, jit_off = f(*args), jax.jit(f)(*args)
    same(eager_on, eager_off, exact)
    same(jit_on, jit_off, exact)
    same(eager_on, jit_off, exact=False)
    return eager_on, eager_off


# --------------------------------------------------------------- flat_dots


class Dense[I, O](expex.Module):
    kernel: f32[I, O] = jax.nn.initializers.glorot_uniform()
    bias: f32[O] = jax.nn.initializers.normal(1.0)

    def __call__(self, x: f32[I]) -> f32[O]:
        return jax.nn.relu(x @ self.kernel + self.bias)


@fn
def per_ray[T](d: Dense[16, 16], points: f32[T, 16]) -> f32:
    return d(d(points)).sum()  # per point: mapped over the T points


D = Dense.build(jr.key(0), I=16, O=16)
X = jr.normal(jr.key(1), (6, 5, 16))  # 6 rays of 5 points
NO_MERGE = {"merge_nested_maps": False}  # merged calls leave no nested dots to flatten


def test_flat_dots_nested_mapped_calls():
    on_and_off("flat_dots", per_ray, D, X, exact=False, others=NO_MERGE)
    grad = jax.grad(lambda d, x: per_ray(d, x).sum(), argnums=(0, 1))
    on_and_off("flat_dots", grad, D, X, exact=False, others=NO_MERGE)


def test_flat_dots_one_call_with_two_extra_axes():
    on, _ = on_and_off("flat_dots", lambda x: D(x), X, exact=False)
    np.testing.assert_allclose(on, jax.nn.relu(X @ D.kernel + D.bias), rtol=1e-6, atol=1e-6)
    on_and_off("flat_dots", jax.grad(lambda d, x: d(x).sum(), argnums=(0, 1)), D, X, exact=False)


def test_flat_dots_mapped_operand_on_the_right():
    @fn
    def left(w: f32[4, 16], x: f32[5, 16]) -> f32[4, 5]:
        return w @ x.T

    w, x = jr.normal(jr.key(2), (4, 16)), jr.normal(jr.key(3), (3, 2, 5, 16))
    on_and_off("flat_dots", left, w, x, exact=False)
    on_and_off("flat_dots", jax.grad(lambda w, x: left(w, x).sum(), argnums=(0, 1)), w, x, exact=False)


def test_flat_dots_off_is_jax_rule():
    with expex.config(passes={"flat_dots": False, **NO_MERGE}):
        dots = [shape for p, shape in primitives(per_ray, D, X) if p == "dot_general"]
        assert dots and all(len(s) == 3 for s in dots)  # [rays, points, 16]: one more free axis per mapped axis
    with expex.config(passes={"flat_dots": True, **NO_MERGE}):
        dots = [shape for p, shape in primitives(per_ray, D, X) if p == "dot_general"]
        assert dots and all(len(s) == 2 for s in dots)  # [rays * points, 16]


# ------------------------------------------------------- merge_nested_maps


class Layer[I, O](expex.Module):
    kernel: f32[I + 4, O] = jax.nn.initializers.glorot_uniform()
    bias: f32[O] = jax.nn.initializers.normal(1.0)

    def __call__(self, x: f32[I], view: f32[4]) -> f32[O]:
        return jax.nn.relu(jnp.concatenate([x, view]) @ self.kernel + self.bias)


@fn
def shade[T](layer: Layer[12, 16], points: f32[T, 12], view: f32[4]) -> f32[T, 16]:
    return layer(points, view)


LAYER = Layer.build(jr.key(0), I=12, O=16)
POINTS, VIEWS = jr.normal(jr.key(1), (6, 5, 12)), jr.normal(jr.key(2), (6, 4))


def test_merge_nested_maps_forward_is_bit_identical():
    on_and_off("merge_nested_maps", shade, LAYER, POINTS, VIEWS, exact=True)


def test_merge_nested_maps_gradients():
    loss = jax.grad(lambda l, p, v: (shade(l, p, v) ** 2).sum(), argnums=(0, 1, 2))
    on_and_off("merge_nested_maps", loss, LAYER, POINTS, VIEWS, exact=False)  # summed in another order


def test_merge_nested_maps_off_nests():
    with expex.config(passes={"merge_nested_maps": False}):
        assert (6, 5, 16) in [s for p, s in primitives(shade, LAYER, POINTS, VIEWS) if p == "max"]
    assert {s for p, s in primitives(shade, LAYER, POINTS, VIEWS) if p == "max"} == {(30, 16)}


# -------------------------------------------------------------- scan_layers


class Block[W](expex.Module):
    w: f32[W, W] = jax.nn.initializers.normal(0.3)

    def __call__(self, x: f32[W]) -> f32[W]:
        return x + jnp.tanh(x @ self.w)


class Stack[W](expex.Module):
    blocks: list[Block[W]]

    def __call__(self, x: f32[W]) -> f32[W]:
        for block in self.blocks:  # identical layers: one lax.scan with the pass, unrolled without
            x = block(x)
        return x


MODEL, XS = Stack.build(jr.key(0), W=8, blocks=4), jr.normal(jr.key(1), (3, 8))


def scans(f, *args):
    return [e for e in jax.make_jaxpr(f)(*args).jaxpr.eqns if e.primitive.name == "scan"]


def test_scan_layers_forward_and_gradients():
    on_and_off("scan_layers", lambda m, x: m(x), MODEL, XS, exact=False)
    on_and_off("scan_layers", jax.grad(lambda m, x: m(x).sum(), argnums=(0, 1)), MODEL, XS, exact=False)
    for unroll_max in (0, 4):  # rolled and unrolled scans agree with the plain unrolled loop
        with expex.config(passes={"scan_layers": {"unroll_max": unroll_max}}):
            on = jax.grad(lambda m, x: m(x).sum(), argnums=(0, 1))(MODEL, XS[0])
        with expex.config(passes={"scan_layers": False}):
            off = jax.grad(lambda m, x: m(x).sum(), argnums=(0, 1))(MODEL, XS[0])
        same(on, off, exact=False)


def test_scan_layers_knob():
    def unroll(**knobs):
        with expex.config(passes={"scan_layers": knobs or True}):
            (scan,) = scans(lambda m, x: m(x), MODEL, XS[0])
            return scan.params["unroll"], "optimization_barrier" in str(scan.params["jaxpr"])

    assert unroll() == (4, True) and unroll(unroll_max=4) == (4, True)
    assert unroll(unroll_max=3) == (1, False) and unroll(unroll_max=0) == (1, False)


def test_scan_layers_off_is_the_loop_as_written():
    with expex.config(passes={"scan_layers": False}):
        assert scans(lambda m, x: m(x), MODEL, XS[0]) == []  # one copy of the body per layer
        dots = [p for p, _ in primitives(lambda m, x: m(x), MODEL, XS[0]) if p == "dot_general"]
        assert len(dots) == 4
        assert "for -> unrolled (iterating over a list)" in expex.tools.explain(Stack.__call__).flow.values()


def test_stacked_lists_behave_as_lists_in_both_settings():
    """What reads a list of layers works whether the loop over it was scanned or not."""
    for setting in (True, False):
        with expex.config(passes={"scan_layers": setting}):
            out = jax.jit(lambda m, x: m(x))(MODEL, XS[0])
            np.testing.assert_allclose(out, MODEL(XS[0]), rtol=1e-6)
            assert MODEL.blocks[2] is MODEL.blocks[2] and len(MODEL.blocks) == 4
            zeroed = MODEL.blocks[1].replace(w=jnp.zeros((8, 8)))
            changed = MODEL.replace(blocks=[zeroed if i == 1 else b for i, b in enumerate(MODEL.blocks)])
            assert float(jnp.abs(changed.blocks[1].w).sum()) == 0 and isinstance(changed.blocks, list)
            assert MODEL.sizes["blocks"] == 4
            assert expex.tools.cost(Stack.__call__).flops.format().count("L") >= 1  # L = len(blocks), either way
            assert "L" in expex.tools.diagram(Stack.__call__).model["lists"]


def test_scan_layers_declines_where_the_loop_as_written_sees_python_values():
    """With the pass on, a program works exactly where it works with the pass off."""

    @fn
    def indexed[N](x: f32[N], y: f32[N], n: int) -> f32[N]:
        for i, v in enumerate((x, y)):  # i is a Python int in the loop as written
            if i > n:
                x = x + v
        return x

    @fn
    def stops[N](x: f32[N], y: f32[N]) -> f32[N]:
        for v in [x, y, x]:  # a `break` flag carried: a Python bool as written
            if v.shape[0] > 2:
                break
            x = x + v
        return x

    @fn
    def under_if[N](x: f32[N], s: f32) -> f32:
        total = s
        if s > 0:  # a list collected by the (scanned) loop, carried through a traced if
            out = []
            for v in [x, x * 2.0]:
                out.append(v.sum())
            total = jnp.asarray(out).sum()
        return total

    x, y = jnp.arange(3.0), jnp.ones(3)
    for setting in (True, False):
        with expex.config(passes={"scan_layers": setting}):
            same(jax.jit(indexed, static_argnames="n")(x, y, 0), x + y, exact=True)
            same(jax.jit(stops)(x, y), x, exact=True)
            same(jax.jit(under_if)(x, jnp.float32(1.0)), jnp.float32(9.0), exact=True)
            g = jax.grad(lambda x: stops(x, y).sum())(x)  # eager grad: values known, iterated as written
            same(g, jnp.ones(3), exact=True)
    with expex.config(passes={"scan_layers": True}):
        assert "scan_layers" not in fired_in(lambda x, y: indexed(x, y, 0), x, y)


# --------------------------------------------------------------- vmap_loops


@fn
def squares[T](xs: f32[T, 3]) -> tuple[f32[T], f32]:
    out = []
    for x in xs:
        y = (x**2).sum()
        out.append(y)
    return jnp.asarray(out), y  # the appended values, in order, and the last iteration's value


@fn
def running[T](xs: f32[T, 3]) -> f32[3]:
    total = jnp.zeros(3)
    for x in xs:
        total = total + jnp.sin(x)  # carried: never mapped
    return total


def test_vmap_loops_values_and_gradients():
    xs = jr.normal(jr.key(4), (7, 3))
    on_and_off("vmap_loops", squares, xs, exact=False)  # a sum per element vs batched: float rounding
    on_and_off("vmap_loops", jax.grad(lambda xs: squares(xs)[0].sum() + squares(xs)[1]), xs, exact=False)
    on_and_off("vmap_loops", squares, jr.normal(jr.key(5), (2, 7, 3)), exact=False)  # mapped by expex too
    with expex.config(passes={"vmap_loops": True}):
        assert "vmap_loops" not in fired_in(running, xs)


def test_vmap_loops_off_is_a_scan():
    xs = jnp.ones((7, 3))
    with expex.config(passes={"vmap_loops": False}):
        assert len(scans(squares, xs)) == 1
        assert "for -> lax.scan (carries nothing)" in expex.tools.explain(squares).flow.values()
    assert scans(squares, xs) == []


def test_vmap_loops_long_static_loop_compiles_either_way():
    @fn
    def table(xs: f32[1000]) -> f32[1000]:
        ys = []
        for i in range(1000):
            ys.append(jnp.sin(xs[i]) * i)
        return jnp.asarray(ys)

    xs = jnp.linspace(0, 1, 1000)
    on_and_off("vmap_loops", table, xs, exact=False)


# ------------------------------------------------------- compile_eager_maps


def test_compile_eager_maps_values():
    out = D(X)
    with expex.config(jit=False, passes={"compile_eager_maps": True}):  # eager calls: not compiled by @fn
        D(X), D(X)
        compiled = lowering.compile_eager_maps.Compiled.of(Dense.__call__, auto=True)
        assert compiled.jits and not compiled.off
        np.testing.assert_allclose(D(X), out, rtol=1e-6, atol=1e-6)
    with expex.config(jit=False, passes={"compile_eager_maps": False}):
        jits = dict(compiled.jits)
        compiled.jits.clear()
        for _ in range(3):
            np.testing.assert_allclose(D(X), out, rtol=1e-6, atol=1e-6)
        assert not compiled.jits  # the core's plain vmap, every call
        compiled.jits.update(jits)


# ------------------------------------------------------------ cheap_selects


@fn
def run_length(board: i32[6, 7], row: i32, col: i32) -> i32:
    n, r = 1, row + 1
    while 0 <= r < 6 and 0 <= col < 7 and board[r, col] == board[row, col]:
        n += 1
        r += 1
    return n


@fn
def safe_sqrt(x: f32) -> f32:
    if x > 0:
        return jnp.sqrt(x)
    return 0.0


@fn
def step(board: i32[6, 7], done: bool, score: f32) -> tuple[i32[6, 7], f32]:
    if done:
        return board, score
    return board.at[0, 0].set(1), score + 1.0


BOARD = jnp.array([[0] * 7] * 3 + [[1] * 7] * 3, jnp.int32)


def test_cheap_selects_small_integer_branches():
    for row in range(6):
        on_and_off("cheap_selects", run_length, BOARD, jnp.int32(row), jnp.int32(2), exact=True)
    with expex.config(passes={"cheap_selects": False}):
        assert "cond" in {p for p, _ in primitives(run_length, BOARD, jnp.int32(3), jnp.int32(2))}


def test_cheap_selects_mapped_condition_values_and_gradients():
    xs = jnp.array([4.0, 0.0, -1.0, 2.5])
    on_and_off("cheap_selects", jax.vmap(safe_sqrt), xs, exact=True)
    on_and_off("cheap_selects", safe_sqrt, xs, exact=True)  # mapped by expex
    for g in (jax.vmap(jax.grad(safe_sqrt)), lambda v: jax.grad(lambda v: jax.vmap(safe_sqrt)(v).sum())(v)):
        on, _ = on_and_off("cheap_selects", g, xs, exact=True)
        np.testing.assert_allclose(on, [0.25, 0.0, 0.0, 0.5 / 2.5**0.5], rtol=1e-6)  # no NaN from the untaken sqrt
    boards, done = jnp.zeros((4, 6, 7), jnp.int32), jnp.array([True, False, True, False])
    on_and_off("cheap_selects", jax.vmap(step), boards, done, jnp.zeros(4), exact=True)


def test_cheap_selects_knobs():
    with expex.config(passes={"cheap_selects": {"eqns": 0}}):  # no branch is that small: conds
        assert "cheap_selects" not in fired_in(run_length, BOARD, jnp.int32(3), jnp.int32(2))
    assert int(run_length(BOARD, jnp.int32(3), jnp.int32(2))) == 3


# --------------------------------------------------------------- settings


def test_registry_declares_each_pass():
    assert list(lowering.PASSES) == [
        "flat_dots", "merge_nested_maps", "scan_layers", "vmap_loops", "cheap_selects", "compile_eager_maps",
    ]  # fmt: skip
    assert all(p.description for p in lowering.PASSES.values()) and all(map(lowering.enabled, lowering.PASSES))
    assert lowering.PASSES["scan_layers"].knobs == {"unroll_max": 32}
    assert lowering.PASSES["scan_layers"].search == {"unroll_max": (0, 4, 16, 32, 64)}


def test_config_passes_scope_merges_and_restores():
    assert expex.config.passes == {}
    with expex.config(passes={"merge_nested_maps": False}):
        with expex.config(passes={"scan_layers": {"unroll_max": 4}}):
            assert expex.config.passes == {"merge_nested_maps": False, "scan_layers": {"unroll_max": 4}}
            assert lowering.settings("scan_layers") == {"unroll_max": 4} and not lowering.enabled("merge_nested_maps")
        assert expex.config.passes == {"merge_nested_maps": False}
    assert expex.config.passes == {} and lowering.key() is None
    with pytest.raises(TypeError) as e:
        expex.config.passes["flat_dots"] = False  # type: ignore[index]
    assert e.value.code == "EX805"  # type: ignore[attr-defined]


def test_config_passes_assignment(monkeypatch):
    try:
        expex.config.passes = {"cheap_selects": False}
        assert not lowering.enabled("cheap_selects") and lowering.key() is not None
    finally:
        expex.config.passes = {}
    assert lowering.enabled("cheap_selects") and lowering.key() is None


@pytest.mark.parametrize("bad", [
    {"nope": True}, {"unroll_layers": True}, {"scan_layers": {"depth": 3}}, {"scan_layers": 3},
    {"scan_layers": {"unroll_max": "8"}},
])  # fmt: skip
def test_unknown_passes_and_knobs_are_refused(bad):
    with pytest.raises((ValueError, TypeError)) as e:
        expex.config(passes=bad)
    assert e.value.code == "EX805"
    with pytest.raises((ValueError, TypeError)):
        fn(passes=bad)


def test_env_var():
    assert lowering.parse_env("-scan_layers, +flat_dots,cheap_selects.eqns=8") == {
        "scan_layers": False, "flat_dots": True, "cheap_selects": {"eqns": 8},
    }  # fmt: skip
    assert lowering.parse_env("none,+flat_dots") == {**{n: False for n in lowering.PASSES}, "flat_dots": True}
    assert lowering.parse_env("") == {}
    with pytest.raises(ValueError):
        lowering.parse_env("-flat_dot")
    code = "import expex; print(sorted(expex.config.passes.items()), expex.lowering.enabled('scan_layers'))"
    env = {**os.environ, "EXPEX_PASSES": "-scan_layers,merge_nested_maps"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[('merge_nested_maps', True), ('scan_layers', False)] False"


def test_settings_are_part_of_the_jit_cache_key():
    traces = []

    @jax.jit
    def f(m, x):
        traces.append(1)
        return m(x)

    f(MODEL, XS[0])
    f(MODEL, XS[0])
    assert len(traces) == 1
    with expex.config(passes={"scan_layers": False}):
        f(MODEL, XS[0])  # retraced: the other setting gives another program
    assert len(traces) == 2
    f(MODEL, XS[0])
    assert len(traces) == 2


def test_compiled_eager_mapped_calls_key_on_the_settings():
    out = D(X)
    D(X)  # compiled from the second call
    with expex.config(passes={"flat_dots": False}):
        assert "flat_dots" not in fired_in(lambda x: D(x), X)
        np.testing.assert_allclose(D(X), out, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(D(X), out, rtol=1e-6, atol=1e-6)


def test_function_own_passes():
    off = fn(passes={"merge_nested_maps": False})(shade.raw)
    assert off.passes == {"merge_nested_maps": False}
    assert (6, 5, 16) in [s for p, s in primitives(off, LAYER, POINTS, VIEWS) if p == "max"]  # nested
    np.testing.assert_array_equal(off(LAYER, POINTS, VIEWS), shade(LAYER, POINTS, VIEWS))
    with expex.config(passes={"merge_nested_maps": True}):  # its own setting wins
        assert "merge_nested_maps" not in fired_in(off, LAYER, POINTS, VIEWS)
    # on an existing function, keeping its options: jit=True stays
    compiled = fn(jit=True)(shade.raw)
    again = fn(compiled, passes={"merge_nested_maps": False})
    assert again.jit and again.passes == {"merge_nested_maps": False}
    np.testing.assert_array_equal(again(LAYER, POINTS, VIEWS), compiled(LAYER, POINTS, VIEWS))
    # a struct method with settings of its own
    vec = fn(passes={"flat_dots": False})(Dense.__call__.raw)
    assert "flat_dots" not in fired_in(lambda x: vec.vectorize(D, x), X)


# ------------------------------------------------------------------ explain


def test_explain_shows_enabled_and_fired_passes():
    @fn
    def tower[W](m: Stack[W], x: f32[W]) -> f32[W]:
        return m(x)

    text = str(expex.tools.explain(tower))
    assert (
        "passes on: flat_dots, merge_nested_maps, scan_layers (unroll_max=32), vmap_loops, "
        "cheap_selects (eqns=32, elements=4096), compile_eager_maps\n"
    ) in text
    assert "passes fired when last traced: none" in text
    jax.jit(tower)(MODEL, XS[0])
    e = expex.tools.explain(tower)
    assert e.passes["scan_layers"] == {"on": True, "knobs": {"unroll_max": 32}, "fired": 1}
    assert "passes fired when last traced: scan_layers x1, lists of up to 4 layers" in str(e)
    assert "scan_layers x1" in str(e)  # still: proving traced it, but records nothing
    with expex.config(passes={"scan_layers": False}):
        jax.jit(tower)(MODEL, XS[0])
        assert "; off: scan_layers\n" in str(expex.tools.explain(tower))
        assert expex.tools.explain(tower).passes["scan_layers"]["fired"] == 1  # the last trace that fired
    own = fn(passes={"cheap_selects": False})(tower.raw)
    assert "; off: cheap_selects\n" in str(expex.tools.explain(own))


# --------------------------------------------------------------------- tune


@fn
def render[T, W](m: Stack[W], points: f32[T, W]) -> f32[W]:
    return m(points).sum(T)


def test_tune():
    pts = jr.normal(jr.key(3), (4, 8))
    result = expex.tools.tune(render, MODEL, pts, rounds=2, warmup=1)
    labels = [v.label for v in result.variants]
    assert labels[0] == "default" and "-scan_layers" in labels and len(labels) <= 32
    assert len(set(labels)) == len(labels)
    assert all(v.status == "ok" and v.compile_s > 0 and v.run_s > 0 for v in result.variants)
    assert result.default == {
        "flat_dots": True, "merge_nested_maps": True, "scan_layers": {"unroll_max": 32}, "vmap_loops": True,
        "cheap_selects": True, "compile_eager_maps": True,
    }  # fmt: skip
    assert set(result.best) == set(lowering.PASSES)
    text = str(result)
    assert text.startswith(f"expex.tools.tune: render on {jax.default_backend()}") and "speedup" in text and "best:" in text
    # applying it: the same results
    tuned = fn(render, passes=result.best)
    np.testing.assert_allclose(tuned(MODEL, pts), render(MODEL, pts), rtol=1e-6)


def test_tune_discards_a_variant_that_changes_results(monkeypatch):
    import importlib

    tuning = importlib.import_module("expex.lowering.tune")

    real, calls = tuning._differs, []

    def first_differs(a, b, rtol):  # the first variant compared with the default pretends to differ
        calls.append(1)
        return "pretend" if len(calls) == 1 else real(a, b, rtol)

    monkeypatch.setattr(tuning, "_differs", first_differs)
    result = expex.tools.tune(render, MODEL, jr.normal(jr.key(3), (4, 8)), rounds=1, warmup=0)
    bad = [v for v in result.variants if v.status != "ok"]
    assert len(bad) == 1 and "results differ (pretend)" in bad[0].status and bad[0].label != result.chosen
    assert "discarded" in str(result)


def test_tune_prunes_passes_that_do_nothing():
    @fn
    def plain[N](x: f32[N]) -> f32[N]:
        return jnp.sin(x) * 2

    result = expex.tools.tune(plain, jnp.ones(8), rounds=1, warmup=0)
    assert [v.label for v in result.variants] == ["default"]


def test_tune_errors():
    with pytest.raises(ValueError) as e:
        expex.tools.tune(render, MODEL, jnp.ones((4, 8)), rounds=0)
    assert e.value.code == "EX806"
    with pytest.raises(TypeError) as e2:
        expex.tools.tune(lambda x: x, jnp.ones(3))
    assert e2.value.code == "EX705"
