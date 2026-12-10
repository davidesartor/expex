"""Compare the port with the original Polar Express, from its saved outputs.

    python examples/polar_express/compare.py tests/data/polar_express_reference.npz

The reference file is written by run_original.py: the original's coefficients and
its bfloat16 results on a few matrices for several numbers of steps.
"""

import sys

import jax.numpy as jnp
import numpy as np

from polar_express import COEFFICIENTS, polar_express


def exact_polar(g: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(g.astype(np.float64), full_matrices=False)
    return u @ vt


def compare(ref: dict) -> dict[str, float]:
    """The port against the original: coefficients, results, and each one's error from the exact polar factor.

    Both run in bfloat16, so results differ by rounding: the ratios measure that against the original's own error.
    """
    out = {"coefficients": float(np.abs(np.asarray(COEFFICIENTS) - ref["coefficients"]).max())}
    results, vs_its_error, error_ratio = 0.0, 0.0, 0.0
    for key in (k for k in ref if k.startswith("output.")):
        _, name, steps = key.split(".")
        g = ref[f"input.{name}"]
        mine = np.asarray(polar_express(jnp.asarray(g), int(steps)))
        exact = exact_polar(g)
        original_error = float(np.abs(ref[key] - exact).max())
        results = max(results, float(np.abs(mine - ref[key]).max()))
        vs_its_error = max(vs_its_error, float(np.abs(mine - ref[key]).max()) / original_error)
        error_ratio = max(error_ratio, float(np.abs(mine - exact).max()) / original_error)
    return out | {"results": results, "results / original's error": vs_its_error, "port's error / original's": error_ratio}


if __name__ == "__main__":
    ref = dict(np.load(sys.argv[1]))
    for name, diff in compare(ref).items():
        print(f"{name:28s} {diff:.3g}")
