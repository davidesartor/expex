"""Loads a port from examples/ and the outputs its original saved under tests/data."""

import importlib
import importlib.util
import pathlib
import sys
from types import ModuleType

import numpy as np

ROOT = pathlib.Path(__file__).parent.parent.parent


def load(folder: str, name: str) -> ModuleType:
    """examples/<folder>/<name>.py; every port has a compare.py, so that one loads as ``<folder>_compare``."""
    path = ROOT / "examples" / folder
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    if name != "compare":
        return importlib.import_module(name)
    own_name = f"{folder}_compare"
    if own_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(own_name, path / "compare.py")
        assert spec is not None and spec.loader is not None
        sys.modules[own_name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[own_name])
    return sys.modules[own_name]


def reference(file: str) -> dict[str, np.ndarray]:
    return dict(np.load(ROOT / "tests" / "data" / file))
