"""Axes by name: ``x.sum(T)`` and ``axis=T`` inside an ``@fn``."""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import expex
from expex import Bool, Dim, ShapeError, f32, fn, i32


class Vocab(Dim): ...


@fn
def pool[B, T, D](x: f32[B, T, D]) -> f32[B, D]:
    return x.mean(T)


def test_annotated_parameters_resolve_exactly():
    assert pool(jnp.ones((2, 3, 4))).shape == (2, 4)
    assert pool(jnp.ones((3, 3, 3))).shape == (3, 3)  # sizes coincide: the annotation decides
    x = jnp.arange(24.0).reshape(2, 3, 4)
    assert jnp.allclose(pool(x), x.mean(1))
    assert expex.tools.prove(pool).ok
    assert jax.jit(pool)(x).shape == (2, 4) and pool.vectorize(jnp.ones((5, 2, 3, 4))).shape == (5, 2, 4)


def test_intermediates_resolve_by_size_and_locals_by_annotation():
    @fn
    def norm[B, T, D](x: f32[B, T, D]) -> f32[B, D]:
        y = jnp.tanh(x)
        return y.sum(T)

    assert jnp.allclose(norm(jnp.ones((2, 3, 4))), jnp.tanh(1.0) * 3)
    assert expex.tools.prove(norm).ok

    @fn
    def square[B, T](x: f32[B, T]) -> f32[B]:
        y: f32[B, T] = x * 2
        return y.sum(T)

    assert jnp.allclose(square(jnp.ones((3, 3))), 6.0)  # B == T: the local annotation decides


def test_keywords_tuples_transpose_and_dim_classes():
    @fn
    def logits[T](x: f32[T, Vocab]) -> f32[T]:
        return jax.nn.logsumexp(x, axis=Vocab)

    @fn
    def perm[B, T, D](x: f32[B, T, D]) -> f32[B, D, T]:
        return x.transpose(B, D, T)

    @fn
    def total[B, T, D](x: f32[B, T, D]) -> f32[D]:
        return x.sum((B, T))

    x = jnp.arange(24.0).reshape(2, 3, 4)
    assert logits(jnp.ones((5, 7))).shape == (5,)
    assert jnp.array_equal(perm(x), x.transpose(0, 2, 1)) and expex.tools.prove(perm).ok
    assert jnp.allclose(total(x), x.sum((0, 1)))


def test_struct_dimensions_and_variadics():
    @expex.module
    class Pool[D]:
        w: f32[D]

        def __call__[T](self, x: f32[T, D]) -> f32[T]:
            return (x * self.w).sum(D)

    @fn
    def flat[*B, D](x: f32[*B, D]) -> f32[D]:
        return x.sum(B)

    assert Pool(jnp.ones(4))(jnp.ones((3, 4))).shape == (3,) and expex.tools.prove(Pool.__call__).ok
    assert flat(jnp.ones((2, 3, 4))).shape == (4,)


def test_ambiguity_is_an_error_that_says_what_to_do():
    @fn
    def attn[T, D](q: f32[T, D], k: f32[T, D]) -> f32[T, T]:
        scores = q @ k.T
        return jax.nn.softmax(scores, axis=T)

    with pytest.raises(ShapeError, match="several axes of size T"):
        attn(jnp.ones((3, 4)), jnp.ones((3, 4)))

    @fn
    def twice[T](x: f32[T, T]) -> f32[T]:
        return x.sum(T)

    with pytest.raises(ShapeError, match="more than one axis"):
        twice(jnp.ones((3, 3)))


def test_names_that_are_not_axes_are_left_alone():
    @fn
    def f[N](x: f32[N], axis: int) -> f32:
        k = 0
        return x.sum(axis) + k

    assert f(jnp.ones(3), 0) == 3.0


def test_size_names_are_sizes_as_values():
    @fn
    def init[*B, T](x: f32[*B, T]) -> f32[*B, T]:
        return jnp.zeros((*B, T))

    @fn
    def pad[T](x: f32[T]) -> f32[T + 1]:
        return jnp.zeros(T + 1).at[:T].set(x)

    @fn
    def split[T, D](x: f32[T, D], heads: int) -> f32[heads, T, D // heads]:
        assert D % heads == 0
        h: f32[T, heads, D // heads] = x.reshape(T, heads, D // heads)  # sizes in the reshape and annotation
        return h.transpose(1, 0, 2)

    @fn
    def mean[N, D](x: f32[N, D]) -> f32[D]:
        acc = jnp.zeros(D)
        for i in range(N):
            acc = acc + x[i]
        return acc / N

    assert init(jnp.ones((2, 5, 3))).shape == (2, 5, 3) and expex.tools.prove(init).ok
    assert jax.jit(init)(jnp.ones((4, 3))).shape == (4, 3)
    assert pad(jnp.ones(3)).tolist() == [1, 1, 1, 0] and expex.tools.prove(pad).ok
    x = jnp.arange(40.0).reshape(5, 8)
    assert jnp.array_equal(split(x, 2), x.reshape(5, 2, 4).transpose(1, 0, 2)) and expex.tools.prove(split).ok
    assert jnp.allclose(mean(x), x.mean(0)) and expex.tools.prove(mean).ok
    with expex.config(checked=False):  # the sizes are still known
        assert pad(jnp.ones(2)).tolist() == [1, 1, 0]


def test_unknown_sizes_are_explained():
    @fn
    def onehot[T](tokens: expex.Int[T]) -> f32[T, Vocab]:
        return jax.nn.one_hot(tokens, Vocab)

    with pytest.raises(ShapeError, match="onehot.*the size Vocab is not known"):
        onehot(jnp.arange(3))


def test_sizes_defined_in_the_body():
    @fn
    def split[T, D](x: f32[T, D], heads: int) -> f32[H, T, K]:
        H, K = heads, D // heads
        assert D % heads == 0
        h: f32[T, H, K] = x.reshape(T, H, K)
        return h.transpose(H, T, K)

    x = jnp.arange(40.0).reshape(5, 8)
    assert jnp.array_equal(split(x, 2), x.reshape(5, 2, 4).transpose(1, 0, 2))
    assert expex.tools.prove(split).ok
    with pytest.raises(ShapeError, match="D % heads == 0"):
        split(x, 3)

    @fn
    def wrong[T, D](x: f32[T, D], heads: int) -> f32[H, T, K]:
        H, K = heads, D // heads
        return x.reshape(T, H, K)

    with pytest.raises(ShapeError):
        wrong(x, 2)

    @expex.struct
    class Att[D]:
        w: f32[D, D]
        heads: int = 2

        def split[T](self, x: f32[T, D]) -> f32[H, T, K]:
            H, K = self.heads, D // self.heads
            assert D % self.heads == 0
            return x.reshape(T, H, K).transpose(H, T, K)

    assert Att(jnp.eye(8)).split(jnp.ones((3, 8))).shape == (2, 3, 4) and expex.tools.prove(Att.split).ok

    @fn
    def ordinary[N](x: f32[N]) -> f32[N]:
        m = N * 2  # not in the signature: an ordinary local variable
        return x * m

    assert ordinary(jnp.ones(3)).tolist() == [6.0, 6.0, 6.0]


def test_einsum_by_names():
    @fn
    def attention[B, T, S, D](q: f32[B, T, D], k: f32[B, S, D]) -> f32[B, T, S]:
        return expex.einsum(q, k, to=(B, T, S))

    q, k = jnp.ones((2, 3, 4)), jnp.arange(40.0).reshape(2, 5, 4)
    assert jnp.allclose(attention(q, k), jnp.einsum("btd,bsd->bts", q, k)) and expex.tools.prove(attention).ok

    @fn
    def self_attention[B, T, D, S](x: f32[B, T, D]) -> f32[B, T, T]:
        keys: f32[B, S, D] = x  # a second name for the same axis
        return expex.einsum(x, keys, to=(B, T, S))

    assert jnp.allclose(self_attention(k), jnp.einsum("btd,bsd->bts", k, k)) and expex.tools.prove(self_attention).ok

    @fn
    def outer[T, E, N](dt: f32[T, E], b: f32[T, N], u: f32[T, E]) -> f32[T, E, N]:
        return expex.einsum(dt, b, u, to=(T, E, N))

    dt, b, u = jnp.arange(21.0).reshape(7, 3), jnp.ones((7, 5)), jnp.ones((7, 3))
    assert jnp.allclose(outer(dt, b, u), jnp.einsum("te,tn,te->ten", dt, b, u)) and expex.tools.prove(outer).ok

    @fn
    def summed[T, D](x: f32[T, D]) -> f32[D]:
        h = jnp.tanh(x)  # unannotated: its names come from its sizes
        return expex.einsum(h, to=(D,))

    assert jnp.allclose(summed(jnp.ones((3, 4))), jnp.tanh(1.0) * 3)

    @fn
    def gram[T, D](x: f32[T, D]) -> f32[D, D]:
        return expex.einsum(x, x, to=(D, D))

    with pytest.raises(ShapeError, match="appears more than once in `to`"):
        gram(jnp.ones((3, 4)))


def test_rearrange_by_names():
    @fn
    def split[T, D](x: f32[T, D], heads: int) -> f32[H, T, K]:
        H, K = heads, D // heads
        assert D % heads == 0
        return expex.rearrange(x, to=(H, T, K))

    @fn
    def merge[H, T, K](h: f32[H, T, K]) -> f32[T, D]:
        D = H * K
        return expex.rearrange(h, to=(T, D))

    @fn
    def swap[B, T](x: f32[B, T]) -> f32[T, B]:
        return expex.rearrange(x, to=(T, B))

    x = jnp.arange(40.0).reshape(5, 8)
    assert jnp.array_equal(split(x, 2), x.reshape(5, 2, 4).transpose(1, 0, 2)) and expex.tools.prove(split).ok
    assert jnp.array_equal(merge(split(x, 2)), x) and expex.tools.prove(merge).ok
    assert jnp.array_equal(swap(x), x.T)


def test_rearrange_under_jit_and_of_an_einsum_result():
    @fn
    def swap[B, T](x: f32[B, T]) -> f32[T, B]:
        return expex.rearrange(x, to=(T, B))

    @fn
    def split[T, D](x: f32[T, D], heads: int) -> f32[H, T, K]:
        H, K = heads, D // heads
        assert D % heads == 0
        return expex.rearrange(x, to=(H, T, K))

    @fn
    def gram[T, S, D](q: f32[T, D], k: f32[S, D]) -> f32[S, T]:
        return expex.rearrange(expex.einsum(q, k, to=(T, S)), to=(S, T))  # the names of the einsum result

    x = jnp.arange(40.0).reshape(5, 8)
    assert jnp.array_equal(swap(x), x.T) and expex.tools.prove(swap).ok
    assert jax.jit(swap)(x).shape == (8, 5) and swap.vectorize(jnp.ones((3, 5, 8))).shape == (3, 8, 5)
    assert jnp.array_equal(split(x, 2), x.reshape(5, 2, 4).transpose(1, 0, 2)) and expex.tools.prove(split).ok
    assert jnp.allclose(gram(x, x[:3]), x[:3] @ x.T) and expex.tools.prove(gram).ok


def test_rearrange_product_axes():
    @fn
    def split[T, H, K](x: f32[T, H * K], heads: H) -> f32[H, T, K]:
        return expex.rearrange(x, to=(H, T, K))

    @fn
    def merge[H, T, K](h: f32[H, T, K]) -> f32[T, H * K]:
        return expex.rearrange(h, to=(T, H * K))

    @fn
    def regroup[T, H, K](x: f32[T, H * K], heads: H) -> f32[T * H, K]:
        y = expex.rearrange(x, to=(K, T * H))  # a product in the result keeps its names
        return expex.rearrange(y, to=(T * H, K))

    @fn
    def no_size[T, D](x: f32[T, D]) -> f32[T, D]:
        return expex.rearrange(x, to=(T, H, K))

    x = jnp.arange(40.0).reshape(5, 8)
    assert jnp.array_equal(split(x, 2), x.reshape(5, 2, 4).transpose(1, 0, 2)) and expex.tools.prove(split).ok
    assert jnp.array_equal(merge(split(x, 2)), x) and expex.tools.prove(merge).ok
    assert jnp.array_equal(regroup(x, 2), x.reshape(10, 4)) and expex.tools.prove(regroup).ok
    assert jax.jit(split, static_argnames="heads")(x, heads=4).shape == (4, 5, 2)
    with pytest.raises(NameError, match="H"):
        no_size(x)


@expex.module
class Heads[D, H, K]:
    wq: f32[D, H, K]

    def __call__[T](self, x: f32[T, D]) -> f32[H, T, K]:
        return expex.einsum(x, self.wq, to=(H, T, K))


def test_einsum_reads_a_fields_annotation():
    # the operand's axes came from its sizes, and H == K was ambiguous
    out = Heads(jnp.ones((5, 4, 4)))(jnp.ones((3, 5)))
    assert out.shape == (4, 3, 4)


@fn
def regroup[H, T, K](q: f32[H, T, K], groups: int) -> f32[H, T, K]:
    G = groups
    R = H // G
    assert H % groups == 0
    return expex.rearrange(q, to=(G, R, T, K)).reshape(H, T, K)


def test_body_size_used_as_a_name():
    assert regroup(jnp.ones((4, 3, 2)), 2).shape == (4, 3, 2)
    assert expex.tools.prove(regroup).ok


@fn
def masked[G, R, T, S, K](q: f32[G, R, T, K], k: f32[G, S, K], m: Bool[T, S]) -> f32[G, R, T, S]:
    return jax.nn.softmax(jnp.where(m, expex.einsum(q, k, to=(G, R, T, S)), -jnp.inf), axis=S)


@fn
def pooled[G, R, T, S, K](q: f32[G, R, T, K], k: f32[G, S, K]) -> f32[G, R, T]:
    scores = expex.einsum(q, k, to=(G, R, T, S))
    return scores.sum(S)


def test_einsum_result_names_when_sizes_are_equal():
    q, k = jr.normal(jr.key(0), (2, 3, 4, 5)), jr.normal(jr.key(1), (2, 4, 5))  # T == S
    m = jnp.tril(jnp.ones((4, 4), bool))
    out = masked(q, k, m)
    assert jnp.allclose(out.sum(-1), 1.0) and float(out[0, 0, 0, 1]) == 0.0
    assert jnp.allclose(pooled(q, k), jnp.einsum("grtk,gsk->grt", q, k), atol=1e-5)


class Rows(Dim, size=6): ...
class Cols(Dim, size=7): ...


@expex.fn
def empty_board() -> i32[Rows, Cols]:
    # a fixed-size Dim is a known size in any body, even when no argument has it
    return jnp.full((Rows, Cols), -1, jnp.int32)


@expex.fn
def filled(board: i32[Rows, Cols]) -> i32[Cols]:
    # ... and an axis, by the name in the annotation
    return (board >= 0).sum(Rows)


def test_fixed_size_dims_are_sizes_and_axes_in_the_body():
    board = empty_board()
    assert board.shape == (6, 7)
    assert filled(board.at[5, 2].set(0)).tolist() == [0, 0, 1, 0, 0, 0, 0]
    local = jnp.zeros((6, 7)).at[:, 0].set(1)

    @expex.fn
    def by_size(x: i32[Rows, Cols]) -> i32[Cols]:
        y = x * 2  # not annotated: found by its size
        return y.sum(Rows)

    assert by_size(local.astype(jnp.int32)).tolist() == [12, 0, 0, 0, 0, 0, 0]
