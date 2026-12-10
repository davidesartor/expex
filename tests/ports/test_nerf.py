"""The NeRF port in examples/nerf/nerf.py reproduces google-research's JaxNeRF.

``tests/data/nerf_reference.npz`` holds the parameters of a small model built
by the unmodified original, its coarse and fine renders of 64 camera rays
(randomized and not), and the gradients of its training loss (see
examples/nerf/run_original.py).
"""

import jax
import jax.numpy as jnp
import jax.random as jr
from port import load

nerf = load("nerf", "nerf")


def test_the_default_model_has_the_originals_layers():
    model = jax.eval_shape(lambda: nerf.NeRF.create(jr.key(0)))  # depth 8, width 256, skip after layer 4
    mlp = model.coarse
    assert mlp.first.kernel.shape == (63, 256) and mlp.skip.kernel.shape == (256 + 63, 256)
    assert len(mlp.before_skip) == 4 and len(mlp.after_skip) == 2
    assert mlp.condition.kernel.shape == (256 + 27, 128) and mlp.rgb.kernel.shape == (128, 3)


def test_sample_pdf_puts_samples_where_the_weight_is():
    bins = jnp.linspace(0.0, 4.0, 5)
    weights = jnp.array([0.0, 1.0, 0.0, 0.0])  # all weight in [1, 2]
    z = nerf.sample_pdf(bins, weights, jnp.linspace(0.0, 0.999, 16))
    assert bool(((z >= 1.0) & (z <= 2.0)).all())
