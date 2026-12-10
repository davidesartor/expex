"""The Llama 2 port in examples/llama/llama.py reproduces ayaka14732/llama-2-jax.

``tests/data/llama_reference.npz`` holds the parameters of a small model built
by the unmodified original, its logits, the gradients of a loss and the tokens
its own generation loop picks greedily with the KV cache (see
examples/llama/run_original.py).
"""

import jax.numpy as jnp
import jax.random as jr
from port import load

llama = load("llama", "llama")


def test_cached_steps_match_the_full_pass():
    model = llama.Llama.build(jr.key(0), V=50, D=32, F=48, G=2, R=3, K=8, layers=2)
    tokens = jr.randint(jr.key(1), (10,), 0, 50)
    full = model(tokens)
    h, caches = model.extend(tokens[:4], 0, model.empty(10))  # a prompt, then one token at a time
    steps = [h]
    for t in range(4, 10):
        h, caches = model.extend(tokens[t : t + 1], t, caches)
        steps.append(h)
    assert jnp.abs(jnp.concatenate(steps) @ model.unembed - full).max() < 1e-5
