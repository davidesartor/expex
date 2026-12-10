"""@expex.struct: typed, immutable modules that JAX can trace."""

import collections.abc
import dataclasses
from typing import Callable

import pytest

import jax
import jax.numpy as jnp
import jax.random as jr

import expex
from expex import ShapeError, StageError, f32, fn
from expex.core.staging.convert import convert


@expex.module
class Linear[I, O]:
    w: f32[O, I]
    b: f32[O]
    act: Callable = jnp.tanh
    name: str = "linear"

    def __call__[B](self, x: f32[B, I]) -> f32[B, O]:
        return self.act(x @ self.w.T + self.b)

    def wrong[B](self, x: f32[B, I]) -> f32[B, I]:
        return x @ self.w.T

    @staticmethod
    def init(key, i: int, o: int) -> "Linear":
        return Linear(jr.normal(key, (o, i)), jnp.zeros(o))


@expex.module
class MLP[I, H, O]:
    layers: tuple[Linear[I, H], Linear[H, O]]
    depth: int = 2

    def __call__[B](self, x: f32[B, I]) -> f32[B, O]:
        for layer in self.layers:
            x = layer(x)
        return x


def test_struct_is_a_checked_pytree():
    lin = Linear.init(jr.key(0), 3, 5)
    assert lin(jnp.ones((2, 3))).shape == (2, 5)
    leaves, tree = jax.tree.flatten(lin)
    assert len(leaves) == 2  # w and b; act and name are static
    assert jax.tree.unflatten(tree, leaves).name == "linear"
    with pytest.raises(ShapeError, match="I is 3 \\(from `self.w: f32\\[5, 3\\]`\\)"):
        lin(jnp.ones((2, 4)))
    with pytest.raises(ShapeError, match="declared  self.b: f32\\[O\\]"):
        Linear(jnp.ones((5, 3)), jnp.zeros(4))(jnp.ones((2, 3)))


def test_struct_is_immutable_with_replace():
    lin = Linear.init(jr.key(0), 3, 5)
    with pytest.raises(Exception):
        lin.w = jnp.zeros((5, 3))  # type: ignore[misc]
    lin2 = lin.replace(b=jnp.ones(5))
    assert float(lin2.b[0]) == 1.0 and float(lin.b[0]) == 0.0


def test_struct_through_jit_grad_and_vmap():
    lin = Linear.init(jr.key(0), 3, 5)
    x = jnp.ones((2, 3))
    assert jnp.allclose(jax.jit(lambda m, x: m(x))(lin, x), lin(x))
    g = jax.grad(lambda m: m(x).sum())(lin)
    assert isinstance(g, Linear) and g.w.shape == (5, 3) and g.name == "linear"
    stacked = jax.vmap(lambda k: Linear.init(k, 3, 5))(jr.split(jr.key(1), 4))
    assert stacked.w.shape == (4, 5, 3)
    assert jax.vmap(lambda m: m(x))(stacked).shape == (4, 2, 5)


def test_nested_structs_and_proofs():
    k1, k2 = jr.split(jr.key(0))
    mlp = MLP((Linear.init(k1, 3, 8), Linear.init(k2, 8, 2)))
    assert mlp(jnp.ones((4, 3))).shape == (4, 2)
    with pytest.raises(ShapeError, match="H is 8"):
        MLP((Linear.init(k1, 3, 8), Linear.init(k2, 7, 2)))(jnp.ones((4, 3)))
    assert expex.tools.prove(Linear.__call__).status == "proved"
    assert expex.tools.prove(Linear.wrong).status == "failed"
    assert expex.tools.prove(MLP.__call__).status == "proved"


def test_methods_keep_their_own_decorators():
    @expex.struct
    class Scaled:
        k: float
        v: f32[3]  # type: ignore[valid-type]

        @jax.jit
        @fn
        def apply(self, x: f32[3]) -> f32[3]:  # type: ignore[valid-type]
            return x * self.k + self.v

        @expex.fn(vectorize=True)
        def norm(self, x: f32[3]) -> f32:  # type: ignore[valid-type]
            return jnp.linalg.norm(x * self.k)

    s = Scaled(2.0, jnp.ones(3))
    assert s.apply(jnp.ones(3)).tolist() == [3.0, 3.0, 3.0]
    assert s.replace(v=jnp.zeros(3)).apply(jnp.ones(3)).tolist() == [2.0, 2.0, 2.0]
    assert s.replace(k=3.0).apply(jnp.ones(3)).tolist() == [4.0, 4.0, 4.0]  # k is static
    with pytest.raises(expex.ShapeError):
        s.apply(jnp.ones(4))
    assert s.norm(jnp.ones((5, 3))).shape == (5,)

    with pytest.raises(TypeError, match="Put @expex.fn under @jax.jit"):

        @expex.struct
        class Bare:
            @jax.jit
            def f(self, x):
                return x


@expex.module
class Block[D]:
    w: f32[D, D]
    b: f32[D]

    def __call__(self, x: f32[D]) -> f32[D]:
        return x + jnp.tanh(self.w @ x + self.b)


@expex.module
class Deep[D]:
    blocks: list[Block[D]]

    def __call__(self, x: f32[D]) -> f32[D]:
        for block in self.blocks:
            x = block(x)
        return x


def test_loops_over_identical_layers_are_scanned():
    keys = jr.split(jr.key(0), 24)
    deep = Deep([Block(0.3 * jr.normal(k, (8, 8)), jnp.zeros(8)) for k in keys])
    x = jnp.ones(8)

    def unrolled(m, x):
        for block in m.blocks:
            x = block(x)
        return x

    assert jnp.allclose(jax.jit(lambda m, x: m(x))(deep, x), unrolled(deep, x), atol=1e-5)
    assert any("lax.scan" in how for how in expex.tools.explain(Deep.__call__).flow.values())
    staged = expex.debug.profile(lambda m, x: m(x), deep, x, repeat=1).count
    plain = expex.debug.profile(unrolled, deep, x, repeat=1).count
    assert staged * 5 < plain
    g = jax.grad(lambda m: m(x).sum())(deep)
    g_ref = jax.grad(lambda m: unrolled(m, x).sum())(deep)
    for a, b in zip(jax.tree.leaves(g), jax.tree.leaves(g_ref)):
        assert jnp.allclose(a, b, atol=1e-5)
    assert isinstance(g.blocks, list) and len(g.blocks) == 24


def test_lists_of_different_layers_still_unroll():
    k1, k2 = jr.split(jr.key(0))
    mlp = MLP((Linear.init(k1, 3, 8), Linear.init(k2, 8, 2)))
    assert jax.jit(lambda m, x: m(x))(mlp, jnp.ones((4, 3))).shape == (4, 2)


@expex.module
class Heads[D]:
    w: f32[D, D]
    heads: int = 2

    @fn
    def split[T](self, x: f32[T, D]) -> f32[self.heads, T, D // self.heads]:
        assert D % self.heads == 0
        t, d = x.shape
        return x.reshape(t, self.heads, d // self.heads).transpose(1, 0, 2)

    def __call__(self, x: f32[D]) -> f32[D]:
        return self.w @ x


@expex.module
class UsesHeads[D]:
    inner: Heads[D]

    def __call__[T](self, x: f32[T, D]) -> f32[T, D]:
        h = self.inner.split(x)
        return h.transpose(1, 0, 2).reshape(x.shape)


def test_invariants_are_checked_and_assumed():
    good = Heads(jnp.eye(4), heads=2)
    assert good.split(jnp.ones((3, 4))).shape == (2, 3, 2)
    with pytest.raises(ShapeError, match="Heads requires `D % heads == 0`, which does not hold \\(D=5, heads=2\\)"):
        Heads(jnp.eye(5), heads=2).split(jnp.ones((3, 5)))
    with pytest.raises(ShapeError, match="requires `D % heads == 0`"):
        UsesHeads(Heads(jnp.eye(5), heads=2))(jnp.ones((3, 5)))
    # the caller never states the constraint: it is assumed from the struct
    assert expex.tools.prove(UsesHeads.__call__).status == "proved"
    assert expex.tools.prove(Heads.split).status == "proved"
    # field values can be used by name in a method's derived sizes
    assert "-> f32[heads, T, D // heads]" in repr(Heads.split)


def test_module_vectorize():
    m = Heads(jnp.eye(4) * 2, heads=2)
    assert m.vectorize(jnp.ones((5, 4))).shape == (5, 4)
    assert jnp.allclose(m.vectorize(jnp.ones((5, 4))), 2.0)


@expex.module
class Attn[D]:
    wq: f32[D, D]
    wo: f32[D, D]
    heads: int = 2

    def __init__(self, key, d: int, heads: int = 2):
        kq, ko = jr.split(key)
        self.wq = jr.normal(kq, (d, d))
        self.wo = jr.normal(ko, (d, d))
        self.heads = heads

    def __call__[T](self, x: f32[T, D]) -> f32[T, D]:
        assert D % self.heads == 0
        return x @ self.wq @ self.wo


def test_custom_init():
    a = Attn(jr.key(0), 4)
    assert a.heads == 2 and a(jnp.ones((3, 4))).shape == (3, 4)
    with pytest.raises(Exception):
        a.wq = jnp.zeros((4, 4))  # frozen after __init__
    # rebuilt by JAX without calling __init__
    doubled = jax.tree.map(lambda w: 2 * w, a)
    assert isinstance(doubled, Attn) and jnp.allclose(doubled.wq, 2 * a.wq)
    g = jax.grad(lambda m: m(jnp.ones((3, 4))).sum())(a)
    assert isinstance(g, Attn) and g.heads == 2
    assert jnp.allclose(a.replace(heads=4).wq, a.wq)
    stacked = jax.vmap(lambda k: Attn(k, 4))(jr.split(jr.key(1), 3))
    assert stacked.wq.shape == (3, 4, 4)
    # the finished object is checked against its annotations and invariants
    with pytest.raises(ShapeError, match="Attn requires `D % heads == 0`, which does not hold \\(D=5, heads=2\\)"):
        Attn(jr.key(0), 5)
    assert jax.tree_util.keystr(jax.tree_util.tree_flatten_with_path(a)[0][0][0]) == ".wq"

    @expex.struct
    class Incomplete:
        w: f32[2]  # type: ignore[valid-type]

        def __init__(self):
            pass

    with pytest.raises(TypeError, match="did not set w"):
        Incomplete()


def test_an_int_field_annotated_with_a_size_is_that_size():
    @expex.module
    class Attention[H, K]:
        wq: f32[H * K, H * K] = 0.0
        heads: H = 2

        def __call__[T](self, x: f32[T, H * K]) -> f32[H, T, K]:
            y: f32[T, H * K] = x @ self.wq
            return expex.rearrange(y, to=(H, T, K))

    for given, heads, k in (({"K": 4}, 2, 4), ({"heads": 4, "K": 2}, 4, 2), ({"H": 4, "K": 2}, 4, 2)):
        m = Attention(jr.key(0), **given)
        assert (m.heads, m.sizes) == (heads, {"H": heads, "K": k})
        assert m(jnp.ones((3, 8))).shape == (heads, 3, k)
    assert dataclasses.replace(m, heads=2)(jnp.ones((3, 8))).shape == (2, 3, 4)  # K follows


def test_a_field_size_and_an_assert_give_the_remaining_size():
    @expex.module
    class Attention[D, H, K]:
        wq: f32[D, D] = 0.0
        heads: H = 2

        def __call__[T](self, x: f32[T, D]) -> f32[H, T, K]:
            assert D == H * K
            y: f32[T, D] = x @ self.wq
            return expex.rearrange(y, to=(H, T, K))

    m = Attention(jr.key(0), D=8)
    assert m(jnp.ones((3, 8))).shape == (2, 3, 4)
    assert Attention(jr.key(0), D=8, heads=4)(jnp.ones((3, 8))).shape == (4, 3, 2)
    with pytest.raises(ShapeError, match=r"no size of K makes the constraint `D == H \* K` hold \(D=7, H=2\)"):
        Attention(jr.key(0), D=7)(jnp.ones((3, 7)))
    assert expex.tools.prove(m.__call__).ok


def test_assigning_into_a_model_inside_fn_gives_a_new_model():
    @expex.module
    class Layer[D]:
        w: f32[D, D] = jax.nn.initializers.normal(1.0)
        b: f32[D] = 0.0

    @expex.module
    class Net[D]:
        layers: list[Layer[D]]
        scale: f32 = 1.0

    @fn
    def edit[D](net: Net[D], w: f32[D, D]) -> Net[D]:
        net.layers[0].w = w
        net.layers[0].w[0, 0] = 5.0
        net.layers[1].b += 1.0
        net.scale *= 2.0
        return net

    net = Net(jr.key(0), D=3, layers=2)
    for f in (edit, jax.jit(edit)):
        new = f(net, jnp.zeros((3, 3)))
        assert jnp.array_equal(new.layers[0].w, jnp.zeros((3, 3)).at[0, 0].set(5.0))
        assert jnp.array_equal(new.layers[1].b, jnp.ones(3)) and new.scale == 2.0
        assert jnp.array_equal(new.layers[1].w, net.layers[1].w)
    assert net.layers[0].w.any() and not net.layers[1].b.any() and net.scale == 1.0  # the original is untouched

    @fn
    def misfit[D](net: Net[D]) -> Net[D]:
        net.layers[0].w = jnp.zeros((2, 2))
        return net

    with pytest.raises(ShapeError):
        misfit(net)


def test_a_struct_is_a_record_and_a_module_adds_construction():
    @expex.struct
    class State[D]:
        h: f32[D]
        steps: int = 0

        def advance(self, x: f32[D]) -> f32[D]:
            return self.h + x

    @expex.module
    class Cell[D]:
        w: f32[D, D] = jax.nn.initializers.normal(1.0)

        def __call__(self, state: State[D]) -> State[D]:
            return state.replace(h=self.w @ state.h, steps=state.steps + 1)

    state = State(jnp.ones(3))
    cell = Cell(jr.key(0), D=3)
    assert jax.jit(lambda c, s: c(s))(cell, state).steps == 1 and state.advance(jnp.ones(3)).shape == (3,)
    assert jax.tree.leaves(state)[0].shape == (3,) and hasattr(cell, "vectorize") and not hasattr(state, "vectorize")
    with pytest.raises(ShapeError):
        state.advance(jnp.ones(4))
    with pytest.raises(TypeError):
        State(jr.key(0), D=3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.h = jnp.zeros(3)


def test_assigning_into_self_returns_the_new_module():
    @expex.module
    class Cell[D]:
        w: f32[D, D] = jax.nn.initializers.normal(1.0)
        h: f32[D] = 0.0

        def __call__(self, x: f32[D]) -> f32[D]:
            self.h = jnp.tanh(self.w @ self.h + x)
            return self.h

        def reset(self):
            self.h = jnp.zeros_like(self.h)

        def explicit(self, x: f32[D]):
            self.h = x
            return self

    cell, x = Cell(jr.key(0), D=3), jnp.ones(3)
    for call in (lambda c, x: c(x), jax.jit(lambda c, x: c(x))):
        new, y = call(cell, x)
        assert type(new) is Cell and jnp.array_equal(new.h, y) and y.any() and not cell.h.any()
    assert not new.reset().h.any() and jnp.array_equal(cell.explicit(x).h, x)

    @fn
    def run[T, D](cell: Cell[D], xs: f32[T, D]) -> f32[T, D]:
        ys = []
        for x in xs:
            y = cell(x)
            ys.append(y)
        return jnp.asarray(ys)

    for f in (run, jax.jit(run)):
        ys = f(cell, jnp.ones((4, 3)))
        assert ys.shape == (4, 3) and not jnp.array_equal(ys[0], ys[1])
    with pytest.raises(ShapeError):
        cell(jnp.ones(4))

    class Counter:
        n = 0

        def bump(self, k):
            self.n += k
            return self.n

    counter = Counter()
    assert convert(Counter.bump)(counter, 2) == 2 and counter.n == 2  # a plain object changes in place


def test_calling_a_stateful_module_rebinds_it():
    @expex.module
    class Cell[D]:
        w: f32[D, D] = jax.nn.initializers.normal(1.0)
        h: f32[D] = 0.0

        def __call__(self, x: f32[D]) -> f32[D]:
            self.h = jnp.tanh(self.w @ self.h + x)
            return self.h

        def reset(self):
            self.h = jnp.zeros_like(self.h)

    @expex.module
    class Net[D]:
        cell: Cell[D]

        def __call__(self, x: f32[D]) -> f32[D]:
            y = self.cell(x)
            return y + 1.0

    @fn
    def unroll[T, D](cell: Cell[D], xs: f32[T, D]):
        ys = []
        for x in xs:
            y = cell(x)
            ys.append(y)
        return cell, jnp.stack(ys)

    @fn
    def twice[D](net: Net[D], x: f32[D]):
        a = net(x)
        b = net.cell(x)
        net.cell.reset()
        return net, a, b

    cell, xs = Cell(jr.key(0), D=3), jnp.ones((4, 3))
    h, want = cell.h, []
    for x in xs:
        h = jnp.tanh(cell.w @ h + x)
        want.append(h)
    for call in (unroll, jax.jit(unroll)):
        new, ys = call(cell, xs)
        assert jnp.allclose(ys, jnp.stack(want)) and jnp.allclose(new.h, want[-1])
    assert not cell.h.any()

    net = Net(cell)
    for call in (twice, jax.jit(twice)):
        new, a, b = call(net, xs[0])
        assert jnp.allclose(a, want[0] + 1.0) and jnp.allclose(b, want[1]) and not new.cell.h.any()
    new, y = net(xs[0])  # the outermost call still returns the pair
    assert jnp.allclose(new.cell.h, want[0]) and jnp.allclose(y, want[0] + 1.0)


def test_a_method_named_like_a_container_method_rebinds_its_struct():
    @expex.module
    class Stats[D]:
        mean: f32[D] = 0.0
        n: f32 = 0.0

        def update(self, x: f32[D]):
            self.n = self.n + 1.0
            self.mean = self.mean + (x - self.mean) / self.n

        def append(self, x: f32[D]):
            self.update(x)

    @fn
    def run[T, D](stats: Stats[D], xs: f32[T, D]):
        for x in xs:
            stats.update(x)
        stats.append(xs[0])
        seen = {"a": 1}
        seen.update(b=2)  # a dict's own update is left alone
        return stats, len(seen)

    xs = jnp.arange(6.0).reshape(3, 2)
    for call in (run, jax.jit(run)):
        new, k = call(Stats(jnp.zeros(2), jnp.float32(0.0)), xs)
        assert new.n == 4.0 and k == 2
        assert jnp.allclose(new.mean, jnp.concatenate([xs, xs[:1]]).mean(0))


def test_a_dropped_module_update_is_an_error():
    @expex.module
    class Cell[D]:
        h: f32[D] = 0.0

        def __call__(self, x: f32[D]) -> f32[D]:
            self.h = self.h + x
            return self.h

    @fn
    def loss[D](cell: Cell[D], x: f32[D]):
        y = cell(x)
        return y.sum()

    @fn
    def step[D](cell: Cell[D], x: f32[D]):
        step_inner(cell, x)
        return cell

    @fn
    def step_inner[D](cell: Cell[D], x: f32[D]):
        y = cell(x)

    with pytest.raises(StageError, match=r"update made by `cell\(x\)` at .* is lost") as e:
        loss(Cell(jnp.zeros(2)), jnp.ones(2))
    assert e.value.code == "EX214"
    assert step(Cell(jnp.zeros(2)), jnp.ones(2)).h.tolist() == [1.0, 1.0]


def test_struct_subclasses_keep_their_fields_and_vectorize():
    @expex.module
    class Base[D]:
        w: f32[D]

        def __call__(self, x: f32[D]) -> f32[D]:
            return x * self.w

    @expex.struct
    class Child(Base):
        b: f32[3]  # type: ignore[valid-type]

    c = Child(jnp.ones(3), jnp.zeros(3))
    assert c.b.shape == (3,)
    assert c.vectorize(jnp.ones((4, 3))).shape == (4, 3)


def test_string_sizes_in_struct_fields_are_reported():
    @expex.module
    class Q[D]:
        w: f32[D]
        v: f32["D"]  # type: ignore  # noqa: F821

        def __call__(self) -> f32[D]:
            return self.w

    with pytest.raises(TypeError, match="Q.v.*type parameters"):
        Q(jnp.ones(3), jnp.ones(5))()


def test_traced_values_in_static_fields_are_refused():
    @expex.struct
    class M[D]:
        w: f32[D]
        k: int

    with pytest.raises(expex.StageError, match="M.k is a static field"):
        jax.jit(lambda k: M(jnp.ones(3), k))(2)


@expex.struct
class Node[D]:
    w: f32[D]

    def grow[T](self, x: f32[T, D]) -> Node[D]:  # the class itself, in its own method
        return Node(self.w + x.sum(0))


def test_a_method_naming_its_own_class_keeps_its_annotations():
    # the annotations could not be evaluated while the class was being defined;
    # once it was, all of them were dropped, so nothing was checked or proved
    node = Node(jnp.ones(3))
    with pytest.raises(expex.ShapeError, match="`x`"):
        node.grow(jnp.ones((2, 4)))
    assert expex.tools.prove(Node.grow).status == "proved"


@expex.struct
class Act[D]:
    w: f32[D]
    act: collections.abc.Callable = jax.nn.relu  # collections.abc.Callable, unsubscripted


def test_a_bare_collections_abc_callable_field_is_static():
    # it was traced as data, so jax.jit of a function taking the struct failed
    out = jax.jit(lambda m: m.act(m.w))(Act(-jnp.ones(3)))
    assert out.tolist() == [0.0, 0.0, 0.0]
