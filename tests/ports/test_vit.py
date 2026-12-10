"""The ViT port in examples/vit/vit.py reproduces google-research/vision_transformer.

``tests/data/vit_reference.npz`` holds the parameters of a small
`vit_jax.models_vit.VisionTransformer` built by the unmodified original, its
logits on two 32 x 24 images in 4 x 2 patches, and a loss with its gradients
(see examples/vit/run_original.py).
"""

import jax.numpy as jnp
import jax.random as jr
import pytest
from port import load

import expex

vit = load("vit", "vit")


def test_images_of_another_size_are_refused():
    model = vit.ViT.build(jr.key(0), GH=2, GW=3, P=4, Q=2, C=3, D=16, H=2, K=8, F=32, Classes=5, layers=2)
    assert model(jnp.ones((8, 6, 3))).shape == (5,)
    with pytest.raises(expex.ShapeError, match="GW \\* Q"):
        model(jnp.ones((8, 8, 3)))
    with pytest.raises(expex.ShapeError, match="Wpx % Q == 0"):
        model.embed(jnp.ones((8, 7, 3)))  # the patch embedding alone takes any grid, of whole patches
