"""Every port in examples/ matches the outputs its original saved and has every shape proved.

One row per port; what is particular to a port is tested in its own file.
"""

from typing import NamedTuple

import pytest
from port import load, reference

import expex


class Port(NamedTuple):
    folder: str
    proved: dict[str, int]  # functions proved, by module
    reference: str = ""
    bounds: dict[str, float] = {}  # each difference from the original stays below its bound; 0 is exact
    needs: str = ""


COMMON = {"loss": 1e-5, "gradients (relative)": 1e-4}
NERF_RENDERS = ("rgb_c", "disp_c", "acc_c", "rgb", "disp", "acc")

PORTS = [
    Port(
        "mamba",
        {"mamba": 12},
        "mamba_reference.npz",
        COMMON | {"logits": 1e-5, "logits (associative scan)": 1e-5, "sampled tokens differing": 0},
    ),
    Port("vit", {"vit": 8}, "vit_reference.npz", COMMON | {"logits": 1e-5, "key-bias gradients (zero)": 1e-6}),
    Port("llama", {"llama": 11}, "llama_reference.npz", COMMON | {"logits": 1e-5, "generated tokens differing": 0}),
    Port(
        "nerf",
        {"nerf": 12},
        "nerf_reference.npz",
        {f"{name} ({mode})": 1e-5 for mode in ("random", "fixed") for name in NERF_RENDERS}
        | {"loss": 1e-6, "gradients (relative)": 1e-4, "camera rays": 1e-6},
    ),
    Port(
        "polar_express",
        {"polar_express": 2},
        "polar_express_reference.npz",
        {"coefficients": 1e-12, "results / original's error": 3, "port's error / original's": 2},
    ),
    Port("ppo", {"ppo": 12}, needs="optax"),
    Port("pgx", {"connect_four": 6, "othello": 9}),
    Port("mctx", {"search": 26}),
]


@pytest.mark.parametrize("port", [p for p in PORTS if p.bounds], ids=lambda p: p.folder)
def test_matches_the_original(port: Port):
    diffs = load(port.folder, "compare").compare(reference(port.reference))
    for name, bound in port.bounds.items():
        assert diffs[name] < bound or diffs[name] == bound == 0, (name, diffs[name])


@pytest.mark.parametrize("port", PORTS, ids=lambda p: p.folder)
def test_every_shape_is_proved(port: Port):
    if port.needs:
        pytest.importorskip(port.needs)
    for module, count in port.proved.items():
        reports = expex.tools.prove(load(port.folder, module))
        assert all(r.status == "proved" for r in reports), str(reports)
        assert len(reports) == count, module
