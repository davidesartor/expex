"""expex: shape-typed functions for JAX."""

from .core import __version__ as __version__
from .core import consts
from .core.annotations.errors import ShapeError, StageError
from .core.annotations.types import (
    Batch,
    Bool,
    Dim,
    Float,
    Int,
    Key,
    Random,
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
from .core.decorators import fn
from .core.function import config
from .core.keys import seed
from .core.modules import build, module, struct
from .core.staging.axes import einsum, rearrange
from .core.staging.flow import Padded
from .core.staging.loops import stack
from .state import sharding
from .state.io import load, save
from .state.masking import mask
from .state.sharding import shard
from . import random, tools, types  # isort: skip
from .porting.annotate import annotate as _annotate
from .tools import debug

tools.annotate = _annotate  # expex.tools.annotate: the porting layer sits above tools/

__all__ = [
    # decorate
    "fn", "struct", "module", "build",
    # annotate
    "f16", "f32", "f64", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "c64", "c128",
    "Float", "Int", "Bool", "Key", "Random", "Static", "Batch", "Dim",
    # inside functions
    "random", "seed", "stack", "einsum", "rearrange", "Padded",
    # state
    "save", "load", "mask", "shard",
    # tools
    "tools", "debug", "consts", "sharding", "config",
    # errors and types
    "ShapeError", "StageError", "types",
]  # fmt: skip
