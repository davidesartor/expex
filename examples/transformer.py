"""A small decoder-only transformer written with expex modules.

    python -m expex examples/transformer.py     # prove every shape
    python examples/transformer.py              # train a few steps
"""

import jax
import jax.numpy as jnp
import jax.random as jr

import expex
from expex import Dim, Int, f32


class Vocab(Dim): ...


# weights are used as x @ w: variance 1 / (input size)
dense = jax.nn.initializers.variance_scaling(1.0, "fan_in", "normal")


class LayerNorm[D](expex.Module):
    scale: f32[D] = 1.0
    bias: f32[D] = 0.0

    def __call__(self, x: f32[D]) -> f32[D]:
        return (x - x.mean()) / (x.std() + 1e-5) * self.scale + self.bias


class Attention[D](expex.Module):
    wq: f32[D, D] = dense
    wk: f32[D, D] = dense
    wv: f32[D, D] = dense
    wo: f32[D, D] = dense
    heads: int = 4

    def split[T](self, x: f32[T, D]) -> f32[H, T, K]:
        H, K = self.heads, D // self.heads
        assert D % self.heads == 0
        return expex.rearrange(x, to=(H, T, K))  # D is split into H, K

    @staticmethod
    @expex.fn
    def causal[T, K](q: f32[T, K], k: f32[T, K], v: f32[T, K]) -> f32[T, K]:
        scores = q @ k.T / jnp.sqrt(q.shape[-1])
        mask = jnp.tril(jnp.ones((q.shape[0], q.shape[0]), bool))
        weights = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
        return weights @ v

    def __call__[T, H, K](self, x: f32[T, D]) -> f32[T, D]:
        q, k, v = self.split(x @ self.wq), self.split(x @ self.wk), self.split(x @ self.wv)
        out: f32[H, T, K] = Attention.causal(q, k, v)  # mapped over heads
        return expex.rearrange(out, to=(T, D)) @ self.wo  # H, K are merged back into D


class MLP[D, F](expex.Module):
    w1: f32[D, F] = dense
    w2: f32[F, D] = dense

    def __call__(self, x: f32[D]) -> f32[D]:
        return jax.nn.gelu(x @ self.w1) @ self.w2


class Block[D, F](expex.Module):
    norm1: LayerNorm[D]
    attn: Attention[D]
    norm2: LayerNorm[D]
    mlp: MLP[D, F]

    def __call__[T](self, x: f32[T, D]) -> f32[T, D]:
        x = x + self.attn(self.norm1(x))  # norm1 per token: mapped over T
        return x + self.mlp(self.norm2(x))


class Transformer[D, F](expex.Module):
    embed: f32[Vocab, D] = dense
    blocks: list[Block[D, F]]
    norm: LayerNorm[D]
    unembed: f32[D, Vocab] = dense

    def __call__[T](self, tokens: Int[T]) -> f32[T, Vocab]:
        x = self.embed[tokens]
        for block in self.blocks:  # identical blocks: one lax.scan
            x = block(x)
        return self.norm(x) @ self.unembed

    def loss[T](self, tokens: Int[T]) -> f32:
        assert T >= 2
        logp = jax.nn.log_softmax(self(tokens[:-1]))
        return -jnp.take_along_axis(logp, tokens[1:, None], axis=1).mean()


if __name__ == "__main__":
    model = Transformer.build(jr.key(0), Vocab=50, D=32, F=64, blocks=4, heads=4)
    data = jr.randint(jr.key(1), (16, 24), 0, 50)

    @jax.jit
    def step(m: Transformer, batch):
        # batch is [16, 24]: loss takes one sequence, so the call maps over the rows
        value, grads = jax.value_and_grad(lambda m: m.loss(batch).mean())(m)
        return value, jax.tree.map(lambda p, g: p - 0.1 * g, m, grads)

    for i in range(5):
        value, model = step(model, data)
        print(f"step {i}: loss {value:.4f}")
    print()
    print(expex.tools.prove(__import__("__main__")))
    print()
    print(expex.debug.shapes(Attention.__call__))
