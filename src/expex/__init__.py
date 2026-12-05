"""expex: shape-typed functions for JAX.

Annotate with ``f32[B, T]`` and decorate with ``@fn``; the annotations are then
checked on every call, provable for all sizes, and usable for vectorising.
The classes the functions and tools return are in ``expex.types``.
"""

from . import debug, types
from ._diagram import diagram
from .annotations.errors import ShapeError, StageError
from .annotations.types import (
    Batch,
    Bool,
    Dim,
    Float,
    Int,
    Key,
    Static,
    c64,
    c128,
    f16,
    f32,
    f64,
    i8,
    i16,
    i32,
    i64,
    u8,
    u16,
    u32,
    u64,
)  # fmt: skip
from .consts import eps, huge, tiny
from .decorators import fn
from .function import config
from .io import load, save
from .keys import key, seed
from .masking import mask
from .modules import build, display, struct
from .sharding import shard, shardings
from .staging.axes import einsum, rearrange
from .staging.loops import stack
from .tools.annotate import annotate
from .tools.cost import cost
from .tools.diff import diff
from .tools.explain import explain
from .tools.inspect import inspect
from .tools.prove import prove
from .tools.summary import summary

__all__ = [
    # decorate
    "fn", "struct", "build", "display",
    # annotate
    "f16", "f32", "f64", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "c64", "c128",
    "Float", "Int", "Bool", "Key", "Static", "Batch", "Dim",
    # inside functions
    "key", "seed", "stack", "einsum", "rearrange", "eps", "tiny", "huge",
    # tools
    "explain", "prove", "cost", "summary", "diagram", "inspect", "diff", "annotate", "debug",
    "save", "load", "mask", "shard", "shardings", "config",
    # errors and types
    "ShapeError", "StageError", "types",
]  # fmt: skip

__version__ = "0.1.0"
