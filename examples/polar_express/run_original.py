"""Run the original Polar Express (github.com/NoahAmsel/PolarExpress) and save reference outputs.

    git clone https://github.com/NoahAmsel/PolarExpress /tmp/pe        # f717e2c, October 2026
    pip install torch numpy
    python examples/polar_express/run_original.py /tmp/pe tests/data/polar_express_reference.npz

Saves the original's coefficients and its results, in bfloat16 as it computes them,
on a tall, a wide and a square matrix and on a stack of three, with 5, 8 and 12 steps
(12 is past the end of its 10 coefficients), for tests/ports/test_ports.py.
"""

import importlib.util
import pathlib
import sys

import numpy as np
import torch

INPUTS = {"tall": (48, 32), "wide": (24, 40), "square": (32, 32), "stack": (3, 16, 20)}
STEPS = (5, 8, 12)


def load_original(repo: str):
    """The original's module, by path: this folder's polar_express.py is the port."""
    spec = importlib.util.spec_from_file_location("original_polar_express", pathlib.Path(repo) / "polar_express.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(repo: str, out: str) -> None:
    original = load_original(repo)
    PolarExpress, coeffs_list = original.PolarExpress, original.coeffs_list
    rng = np.random.default_rng(0)
    arrays = {"coefficients": np.asarray(coeffs_list)}
    for name, shape in INPUTS.items():
        g = rng.standard_normal(shape).astype(np.float32)
        arrays[f"input.{name}"] = g
        for steps in STEPS:
            arrays[f"output.{name}.{steps}"] = PolarExpress(torch.from_numpy(g), steps).float().numpy()
    np.savez_compressed(out, **arrays)
    print(f"saved {len(arrays)} arrays to {out}; torch {torch.__version__}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
