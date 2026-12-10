"""What mapped calls lower to: checked on the emitted program, not on timings.

A layer written for one element and mapped over several axes (a per-point
layer in a per-ray function, each mapped over its batch, or one call with two
extra leading axes) must give XLA dots with one free axis per operand: their
gradients then contract over one axis, and XLA:CPU does not transpose whole
activations to compute them (about twice the time of the flattened dot). Such
a layer called in a mapped call's body is one call over both axes, so that its
element-wise work has the dots' shape and XLA:CPU updates it in place.
"""

import re

import jax
import jax.extend.core
import jax.numpy as jnp
import jax.random as jr
import numpy as np

import expex
import expex.random as xr
from expex import Random, f32, fn


class Dense[I, O](expex.Module):
    kernel: f32[I, O] = jax.nn.initializers.glorot_uniform()
    bias: f32[O] = 0.0

    def __call__(self, x: f32[I]) -> f32[O]:
        return jax.nn.relu(x @ self.kernel + self.bias)


@fn
def per_ray[T](d: Dense, points: f32[T, 16]) -> f32:
    return d(d(points)).sum()  # per point: mapped over the T points


def plain(d: Dense, x: jax.Array) -> jax.Array:
    flat = x.reshape(-1, 16)
    return jax.nn.relu(jax.nn.relu(flat @ d.kernel + d.bias) @ d.kernel + d.bias).sum()


D = Dense.build(jr.key(0), I=16, O=16)
X = jr.normal(jr.key(1), (6, 5, 16))  # 6 rays of 5 points


def dots(f, *args) -> list:
    """Each dot_general of the program: (lhs shape, rhs shape, dimension numbers)."""
    jaxpr = jax.make_jaxpr(f)(*args)
    out = []

    def walk(j):
        for e in j.eqns:
            if e.primitive.name == "dot_general":
                out.append((e.invars[0].aval.shape, e.invars[1].aval.shape, e.params["dimension_numbers"]))
            for p in e.params.values():
                for sub in p if isinstance(p, (tuple, list)) else (p,):
                    if isinstance(sub, jax.extend.core.ClosedJaxpr):
                        walk(sub.jaxpr)
                    elif isinstance(sub, jax.extend.core.Jaxpr):
                        walk(sub)

    walk(jaxpr.jaxpr)
    return out


def compiled_ops(f, *args) -> list[str]:
    """The ops of the optimized XLA program, with their result types."""
    text = jax.jit(f).lower(*args).compile().as_text()
    return re.findall(r"= (\S+) (transpose|dot)\(", text)


def test_nested_mapped_calls_give_dots_with_one_free_axis():
    grad = jax.grad(lambda d, x: per_ray(d, x).sum())
    for lhs, rhs, ((lc, rc), (lb, rb)) in dots(grad, D, X):
        assert not lb and not rb
        assert len(lhs) == 2 and len(rhs) == 2, (lhs, rhs)  # [rays * points, 16], never [rays, points, 16]
    np.testing.assert_allclose(grad(D, X).kernel, jax.grad(plain)(D, X).kernel, rtol=1e-5)


def test_nested_mapped_gradient_has_no_transposes():
    ops = compiled_ops(jax.grad(lambda d, x: per_ray(d, x).sum()), D, X)
    assert [t for t, op in ops if op == "transpose"] == []
    assert [t for t, op in ops if op == "dot"]  # the dots are there, on [30, 16]


def test_one_call_with_two_extra_axes_maps_over_one():
    out = D(X)
    assert out.shape == (6, 5, 16)
    np.testing.assert_array_equal(out, jax.nn.relu(X @ D.kernel + D.bias))
    assert [(lhs, rhs) for lhs, rhs, _ in dots(lambda x: D(x), X)] == [((30, 16), (16, 16))]
    np.testing.assert_array_equal(D.vectorize(X), out)


def test_two_extra_axes_with_a_key_per_element():
    @fn
    def noisy(x: f32[3]) -> Random[f32[3]]:
        return x + jr.normal(xr.key(), (3,))

    x = jnp.zeros((4, 2, 3))
    a, b = noisy(x, key=jr.key(7)), noisy(x, key=jr.key(7))
    np.testing.assert_array_equal(a, b)
    assert len({tuple(np.asarray(r)) for r in a.reshape(-1, 3)}) == 8  # each element its own key
    keys = jr.split(jr.key(7), (4, 2))  # the keys the elements get: one per element, in order
    np.testing.assert_array_equal(a[1, 0], noisy(x[1, 0], key=keys[1, 0]))


def test_arguments_with_some_of_the_axes_still_broadcast():
    @fn
    def add(x: f32[3], y: f32[3]) -> f32[3]:
        return x + y

    x, y = jnp.ones((4, 1, 3)), jnp.arange(6.0).reshape(2, 3)
    np.testing.assert_array_equal(add(x, y), x + y)


def test_rhs_mapped_dot_and_a_mapped_axis_not_next_to_the_free_ones():
    @fn
    def left(w: f32[4, 16], x: f32[5, 16]) -> f32[4, 5]:
        return w @ x.T  # the mapped operand on the right

    w, x = jr.normal(jr.key(2), (4, 16)), jr.normal(jr.key(3), (3, 5, 16))
    np.testing.assert_allclose(left(w, x), jnp.einsum("ad,bcd->bac", w, x), rtol=1e-5)

    @fn
    def inner(x: f32[16, 5], k: f32[16, 7]) -> f32[5, 7]:
        return x.T @ k  # contracts the leading axis: the free axis is not next to the mapped one

    xs = jr.normal(jr.key(4), (3, 16, 5))
    k = jr.normal(jr.key(5), (16, 7))
    np.testing.assert_allclose(inner(xs, k), jnp.einsum("bdc,de->bce", xs, k), rtol=1e-5)
    grads = jax.grad(lambda k: inner(xs, k).sum())(k)
    np.testing.assert_allclose(grads, jax.grad(lambda k: jnp.einsum("bdc,de->bce", xs, k).sum())(k), rtol=1e-5, atol=1e-5)


def test_plain_vmap_outside_expex_keeps_jax_rule():
    def f(x, w):
        return jax.lax.dot_general(x, w, (((0,), (0,)), ((), ())))

    w = jnp.ones((16, 16))
    nested = jax.vmap(jax.vmap(f, in_axes=(0, None)), in_axes=(0, None))
    assert [len(lhs) for lhs, _, _ in dots(nested, X, w)] == [3]  # JAX's own rule: [6, 5, 16]
    # (`x @ w` is a jitted jnp function, whose batched form JAX caches: it may be the one built in a mapped call)


# --------------------------------------- a mapped call inside a mapped call


class Layer[I, O](expex.Module):
    kernel: f32[I + 4, O] = jax.nn.initializers.glorot_uniform()
    bias: f32[O] = jax.nn.initializers.normal(1.0)

    def __call__(self, x: f32[I], view: f32[4]) -> f32[O]:
        return jax.nn.relu(jnp.concatenate([x, view]) @ self.kernel + self.bias)


@fn
def shade[T](layer: Layer, points: f32[T, 12], view: f32[4]) -> f32[T, 16]:
    return layer(points, view)  # per point: mapped over the T points, with the ray's view direction


@fn
def encode[T](points: f32[T, 12]) -> f32[T, 24]:
    return enc(points)  # per point, no weights


@fn
def enc(x: f32[12]) -> f32[24]:
    return jnp.concatenate([x, jnp.sin(x)])


LAYER = Layer.build(jr.key(0), I=12, O=16)
POINTS, VIEWS = jr.normal(jr.key(1), (6, 5, 12)), jr.normal(jr.key(2), (6, 4))  # 6 rays of 5 points


def by_hand(layer, points, views):  # what the original projects write: [rays * points, features]
    flat = points.reshape(-1, 12)
    tiled = jnp.repeat(views, 5, axis=0)
    out = jax.nn.relu(jnp.concatenate([flat, tiled], -1) @ layer.kernel + layer.bias)
    return out.reshape(6, 5, 16)


def shapes_of(f, *args, ops=("add", "max", "concatenate")) -> list[tuple]:
    """Output shapes of the program's ops named ``ops``, in nested jaxprs too."""
    out = []

    def walk(j):
        for e in j.eqns:
            if e.primitive.name in ops:
                out.append(e.outvars[0].aval.shape)
            for p in e.params.values():
                for sub in p if isinstance(p, (tuple, list)) else (p,):
                    if isinstance(sub, jax.extend.core.ClosedJaxpr):
                        walk(sub.jaxpr)
                    elif isinstance(sub, jax.extend.core.Jaxpr):
                        walk(sub)

    walk(jax.make_jaxpr(f)(*args).jaxpr)
    return out


def test_layer_called_per_point_in_a_per_ray_call_is_one_call_over_rays_and_points():
    out = shade(LAYER, POINTS, VIEWS)  # mapped over the rays, then over their points
    np.testing.assert_array_equal(jax.jit(shade)(LAYER, POINTS, VIEWS), jax.jit(by_hand)(LAYER, POINTS, VIEWS))
    np.testing.assert_allclose(out, by_hand(LAYER, POINTS, VIEWS), rtol=1e-6)
    # the bias, the activation and the concatenation on [30, ...], as the dot: never [6, 5, ...]
    assert set(shapes_of(shade, LAYER, POINTS, VIEWS)) == {(30, 16)}
    assert [(lhs, rhs) for lhs, rhs, _ in dots(shade, LAYER, POINTS, VIEWS)] == [((30, 16), (16, 16))]
    # and so in the compiled program, where XLA can then update in place (nested, they were f32[6,5,16])
    text = hlo(shade, LAYER, POINTS, VIEWS)
    assert set(re.findall(r"= (f32\[[\d,]+\])\S* (?:add|maximum)\(", text)) == {"f32[30,16]"}


def test_gradient_of_the_merged_call_matches_the_flat_one():
    loss = lambda layer, p, v: (shade(layer, p, v) ** 2).sum()  # noqa: E731
    ref = lambda layer, p, v: (by_hand(layer, p, v) ** 2).sum()  # noqa: E731
    g, r = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(LAYER, POINTS, VIEWS), jax.grad(ref, argnums=(0, 1, 2))(LAYER, POINTS, VIEWS)
    for a, b in zip(jax.tree.leaves(g), jax.tree.leaves(r)):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
    assert [t for t, op in compiled_ops(jax.grad(loss), LAYER, POINTS, VIEWS) if op == "transpose"] == []


def test_calls_without_weights_and_other_traces_stay_nested():
    # no array shared by every point: nested as before, element-wise code keeps its shapes (and rounding)
    assert (6, 5, 24) in shapes_of(encode, POINTS, ops=("concatenate",))
    np.testing.assert_array_equal(encode(POINTS), jnp.concatenate([POINTS, jnp.sin(POINTS)], -1))

    @fn
    def under_vmap[T](layer: Layer, points: f32[T, 12], view: f32[4]) -> f32[T, 16]:
        return jax.vmap(lambda p: layer(p, view))(points)  # a plain vmap in between: not merged

    out = under_vmap(LAYER, POINTS, VIEWS)
    np.testing.assert_allclose(out, by_hand(LAYER, POINTS, VIEWS), rtol=1e-6)
    assert (6, 5, 16) in shapes_of(under_vmap, LAYER, POINTS, VIEWS, ops=("max",))
    # a plain jax.vmap outside: untouched
    plain = jax.vmap(lambda p, v: shade(LAYER, p, v))
    np.testing.assert_allclose(plain(POINTS, VIEWS), by_hand(LAYER, POINTS, VIEWS), rtol=1e-6)
    assert (6, 5, 16) in shapes_of(plain, POINTS, VIEWS, ops=("max",))


def test_per_ray_arguments_bigger_than_a_point_are_not_copied_to_every_point():
    class Big(expex.Module):
        w: f32[12, 16] = jax.nn.initializers.normal(1.0)

        def __call__(self, x: f32[12], table: f32[64]) -> f32[16]:
            return x @ self.w + table[:16]

    @fn
    def per_ray[T](m: Big, points: f32[T, 12], table: f32[64]) -> f32[T, 16]:
        return m(points, table)

    m, tables = Big.build(jr.key(3)), jr.normal(jr.key(4), (6, 64))
    out = per_ray(m, POINTS, tables)
    np.testing.assert_allclose(out, POINTS @ m.w + tables[:, None, :16], rtol=1e-5, atol=1e-6)
    assert (6, 5, 16) in shapes_of(per_ray, m, POINTS, tables, ops=("add",))  # nested: 64 > 12 per point


# ------------------------------------------------- loops over identical layers


class Block[W](expex.Module):
    w: f32[W, W] = jax.nn.initializers.normal(0.3)

    def __call__(self, x: f32[W]) -> f32[W]:
        return x + jnp.tanh(x @ self.w)


class Stack[W](expex.Module):
    blocks: list[Block[W]]

    def __call__(self, x: f32[W]) -> f32[W]:
        for block in self.blocks:  # identical layers: traced once, as one lax.scan
            x = block(x)
        return x


def scans(f, *args) -> list[dict]:
    return [e.params for e in jax.make_jaxpr(f)(*args).jaxpr.eqns if e.primitive.name == "scan"]


def hlo(f, *args) -> str:
    return jax.jit(f).lower(*args).compile().as_text()


def test_short_list_of_layers_is_one_scan_unrolled_when_compiled():
    model, x = Stack.build(jr.key(0), W=8, blocks=4), jr.normal(jr.key(1), (8,))
    (params,) = scans(lambda m, x: m(x), model, x)
    assert params["length"] == 4 and params["unroll"] == 4  # traced once, unrolled by XLA
    grad = jax.grad(lambda m, x: m(x).sum())
    text = hlo(grad, model, x)
    assert " while(" not in text and "dynamic-update-slice" not in text  # no activations stacked in a loop
    assert "unrolled when compiled (4 identical layers)" in next(iter(expex.tools.explain(Stack.__call__).flow.values()))

    def plain(m, x):
        for b in m.blocks:
            x = x + jnp.tanh(x @ b.w)
        return x

    np.testing.assert_allclose(model(x), plain(model, x), rtol=1e-6)
    g, ref = grad(model, x), jax.grad(lambda m, x: plain(m, x).sum())(model, x)
    for a, b in zip(jax.tree.leaves(g), jax.tree.leaves(ref)):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_stacks_of_up_to_32_layers_unroll_by_default(monkeypatch):
    # benchmarks/unroll.py: with the barrier between layers,
    # unrolled gradients compile and run faster than the rolled loop from 2 to 64 layers.
    assert expex.lowering.PASSES["scan_layers"].knobs == {"unroll_max": 32}
    monkeypatch.delenv("EXPEX_PASSES", raising=False)
    assert expex.core.function.Config().passes == {}
    x = jr.normal(jr.key(1), (8,))
    with expex.config(passes={"scan_layers": {"unroll_max": 32}}):
        (params,) = scans(lambda m, x: m(x), Stack.build(jr.key(0), W=8, blocks=32), x)
        assert params["unroll"] == 32
        (params,) = scans(lambda m, x: m(x), Stack.build(jr.key(0), W=8, blocks=33), x)
        assert params["unroll"] == 1


def test_long_lists_and_other_loops_stay_rolled():
    model, x = Stack.build(jr.key(0), W=8, blocks=4), jr.normal(jr.key(1), (8,))
    with expex.config(passes={"scan_layers": {"unroll_max": 3}}):
        (params,) = scans(lambda m, x: m(x), model, x)
        assert params["unroll"] == 1
        assert " while(" in hlo(lambda m, x: m(x), model, x)

    @fn
    def cumulative[T](xs: f32[T]) -> f32:
        total = jnp.float32(0.0)
        for v in xs:  # an array, not a list of layers: rolled whatever its length
            total = total * 0.5 + v
        return total

    (params,) = scans(cumulative, jnp.ones(4))
    assert params["unroll"] == 1
