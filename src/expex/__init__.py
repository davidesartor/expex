"""expex: type hints for JAX arrays, with their shapes, checked on every call."""

from ._errors import AnnotationError, ShapeError
from ._fn import check, fn, unchecked
from ._hook import install_import_hook
from ._types import (
    Array,
    Bool,
    Complex,
    Float,
    Int,
    Key,
    Num,
    UInt,
    bf16,
    bool_,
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

__version__ = "0.1.0"

__all__ = [
    # check
    "fn", "check", "install_import_hook", "unchecked",
    # annotate
    "Array", "Bool", "Int", "UInt", "Float", "Complex", "Num", "Key",
    "bool_", "bf16", "f16", "f32", "f64", "i8", "i16", "i32", "i64",
    "u8", "u16", "u32", "u64", "c64", "c128",
    # errors
    "ShapeError", "AnnotationError",
]  # fmt: skip
