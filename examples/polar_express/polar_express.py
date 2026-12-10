"""Polar Express (Amsel, Persson, Musco & Gower, 2025) written with expex.

A port of `polar_express.py` from github.com/NoahAmsel/PolarExpress (PyTorch),
checked against it in tests/ports/test_ports.py. The method is the same;
what changes is how it is written:

- the matrix sizes are in the signature (`f32[M, N]`), so shapes are checked
  on every call and proved for all sizes: `python -m expex examples/polar_express/polar_express.py`
- a tall matrix is turned wide by a branch on its sizes (`if M > N`), not on `G.size(-2)`
- written for one matrix: called on a stack of them, it maps over the leading axes
- bfloat16 is `compute_dtype=`, not a cast in the body: the result comes back
  as the f32 its annotation declares

    python examples/polar_express/polar_express.py            # orthogonalise random matrices
    python -m expex examples/polar_express/polar_express.py   # prove the shapes
"""

from math import inf, sqrt

import jax.numpy as jnp
import jax.random as jr
import numpy as np
from numpy.polynomial import Polynomial

import expex
from expex import f32, fn


def optimal_cubic(l: float, u: float) -> tuple[float, float]:
    """The odd cubic a x + b x^3 closest to 1 on [l, u] in the max norm."""
    alpha = sqrt(3 / (u**2 + l * u + l**2))
    beta = 4 / (2 + l * u * (l + u) * alpha**3)
    return 1.5 * alpha * beta, -0.5 * alpha**3 * beta


def optimal_quintic(l: float, u: float) -> tuple[float, float, float]:
    """The odd quintic a x + b x^3 + c x^5 closest to 1 on [l, u] in the max norm, by the Remez algorithm."""
    assert 0 <= l <= u
    if 1 - 5e-6 <= l / u:
        return (15 / 8) / u, (-10 / 8) / u**3, (3 / 8) / u**5
    q, r = (3 * l + u) / 4, (l + 3 * u) / 4
    error, previous = inf, None
    while not previous or abs(previous - error) > 1e-15:
        previous = error
        system = np.array(
            [
                [l, l**3, l**5, 1],
                [q, q**3, q**5, -1],
                [r, r**3, r**5, 1],
                [u, u**3, u**5, -1],
            ]
        )
        a, b, c, error = np.linalg.solve(system, np.ones(4))
        q, r = np.sqrt(
            (-3 * b + np.array([-1, 1]) * sqrt(9 * b**2 - 20 * a * c)) / (10 * c)
        )
    return float(a), float(b), float(c)


OPTIMAL = {3: optimal_cubic, 5: optimal_quintic}


def optimal_composition(
    l: float,
    num_iters: int,
    degree: int = 5,
    safety_factor_eps: float = 0,
    cushion: float = 0,
) -> list[np.ndarray]:
    """The odd coefficients of each polynomial, chosen greedily to map [l, 1] closest to 1."""
    u = 1
    assert 0 <= l <= u
    if degree not in OPTIMAL:
        raise ValueError(
            f"Degree {degree} not supported. Must be one of {list(OPTIMAL)}."
        )
    x = Polynomial.identity()
    coefficients = []
    for i in range(num_iters):
        p = x * Polynomial(OPTIMAL[degree](max(l, cushion * u), u))(x**2)
        if cushion * u > l:
            p *= 2 / (p(l) + p(u))
        if i < num_iters - 1:
            p = p(x / (1 + safety_factor_eps))
        coefficients.append(p.coef[1::2])
        l = p(l)
        u = 2 - l
    return coefficients


COEFFICIENTS = optimal_composition(
    l=1e-3, num_iters=10, degree=5, safety_factor_eps=1e-2, cushion=0.02
)


def schedule(steps: int) -> list[tuple[float, float, float]]:
    """The quintics of `steps` iterations: the last one repeats past the end of the list."""
    chosen = COEFFICIENTS[:steps] + [COEFFICIENTS[-1]] * (steps - len(COEFFICIENTS))
    return [(float(a), float(b), float(c)) for a, b, c in chosen]


@fn
def orthogonalize_wide[R, C](x: f32[R, C], steps: int) -> f32[R, C]:
    """`polar_express` of a matrix with no more rows than columns: its Gram matrix is the smaller one."""
    assert R <= C
    x = x / (jnp.linalg.norm(x) * 1.01 + 1e-7)
    for a, b, c in schedule(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x


@fn(compute_dtype=jnp.bfloat16)
def polar_express[M, N](g: f32[M, N], steps: int) -> f32[M, N]:
    """The polar factor U V^T of g = U S V^T, approximately: each step maps every singular value nearer to 1."""
    if M > N:
        return orthogonalize_wide(g.T, steps).T
    return orthogonalize_wide(g, steps)


if __name__ == "__main__":
    for shape in ((100, 50), (50, 100), (4, 64, 64)):
        g = jr.normal(jr.key(0), shape)
        p = polar_express(g, steps=8)
        small = min(shape[-2:])
        gram = p.mT @ p if shape[-2] >= shape[-1] else p @ p.mT
        print(
            shape,
            "-> |P^T P - I| =",
            float(jnp.linalg.norm(gram - jnp.eye(small), axis=(-2, -1)).max()),
        )
    print()
    print(expex.tools.prove(__import__("__main__")))
