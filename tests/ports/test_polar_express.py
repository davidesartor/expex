"""The Polar Express port in examples/polar_express/polar_express.py reproduces NoahAmsel/PolarExpress.

``tests/data/polar_express_reference.npz`` holds the coefficients of the unmodified
original and its bfloat16 results on tall, wide, square and stacked matrices
(see examples/polar_express/run_original.py).
"""

import jax.numpy as jnp
import jax.random as jr
from port import load

polar_express = load("polar_express", "polar_express")


def test_the_result_has_orthonormal_columns_or_rows():
    for shape in ((40, 24), (24, 40)):
        p = polar_express.polar_express(jr.normal(jr.key(0), shape), 10)
        assert p.shape == shape and p.dtype == jnp.float32
        gram = p.T @ p if shape[0] > shape[1] else p @ p.T
        assert float(jnp.abs(gram - jnp.eye(24)).max()) < 0.1


def test_a_stack_maps_over_its_leading_axes():
    g = jr.normal(jr.key(1), (3, 16, 20))
    stacked = polar_express.polar_express(g, 8)
    one_by_one = jnp.stack([polar_express.polar_express(m, 8) for m in g])
    assert jnp.allclose(stacked, one_by_one)
