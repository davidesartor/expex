"""expex: shape-typed functions for JAX."""

from .annotations.errors import ShapeError, StageError
from .annotations.types import (
    Arr,
    Batch,
    Bool,
    Complex,
    Dim,
    Float,
    Inexact,
    Int,
    Key,
    Num,
    Static,
    UInt,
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
from .decorators import fn, random, remat
from .function import Fn, compile_cache, config
from .io import load, save
from .keys import key, rng, seed
from .masking import mask
from .modules import ConfigWarning, build, module, struct
from .sharding import device_put, shard, shardings
from .staging.axes import einsum, rearrange
from .staging.flow import Padded, bounded
from .staging.loops import rows, stack
from .tools.prove import Report, prove
from . import debug, tools  # isort: skip

__all__ = [
    # decorate
    "fn", "random", "remat", "struct", "module", "build", "prove",
    "save", "load", "mask", "shard", "shardings", "device_put", "eps", "tiny", "huge",
    # annotate
    "f16", "f32", "f64", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "c64", "c128",
    "Arr", "Bool", "Int", "UInt", "Float", "Complex", "Inexact", "Num",
    "Key", "Static", "Batch", "Dim",
    # inside functions
    "key", "rng", "seed", "rows", "stack", "einsum", "rearrange", "bounded", "Padded",
    # tools
    "tools", "debug", "config", "compile_cache",
    # types and errors
    "Fn", "Report", "ShapeError", "StageError", "ConfigWarning",
]  # fmt: skip

__version__ = "0.3.0"
