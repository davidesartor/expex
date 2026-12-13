"""Array annotations: ``f32[B, T]``, ``Float[...]``, ``Key[...]``.

At runtime ``f32[B, T]`` is an :class:`ArrayAnn` that expex reads when a function is defined;
to a static type checker every array annotation is ``jax.Array``.
"""

from __future__ import annotations

import typing
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "Array", "Bool", "Int", "UInt", "Float", "Complex", "Num", "Key",
    "bool_", "bf16", "f16", "f32", "f64", "i8", "i16", "i32", "i64",
    "u8", "u16", "u32", "u64", "c64", "c128",
]  # fmt: skip


def _not_a_type(self: Any, *args: Any, **kwargs: Any) -> Any:
    raise TypeError(f"{self!r} is an annotation, not a callable")


def _union(a: Any, b: Any) -> Any:
    return typing.Union[a, b]


class DType:
    """A dtype (``f32``) or a kind of dtype (``Float``); index it with a shape: ``f32[B, T]``."""

    __slots__ = ("name", "dtype", "kinds", "scalars", "_seen")

    def __init__(self, name: str, dtype: Any = None, kinds: tuple[Any, ...] = (), scalars: tuple[type, ...] = ()):
        self.name = name
        self.dtype = None if dtype is None else np.dtype(dtype)
        self.kinds = kinds  # numpy abstract dtypes, for Float, Int, ...; () with no dtype: any dtype
        self.scalars = scalars  # the Python scalar types a rank-0 annotation accepts
        self._seen: dict[Any, bool] = {}

    def accepts(self, dtype: Any) -> bool:
        if self.dtype is not None:
            return dtype == self.dtype
        if not self.kinds:
            return True
        try:
            return self._seen[dtype]
        except KeyError:
            ok = self._seen[dtype] = self._test(dtype)
            return ok
        except TypeError:  # an unhashable dtype
            return self._test(dtype)

    def _test(self, dtype: Any) -> bool:
        return not is_key(dtype) and any(jnp.issubdtype(dtype, k) for k in self.kinds)

    def __getitem__(self, items: Any) -> ArrayAnn:
        if not isinstance(items, tuple):
            items = (items,)
        return ArrayAnn(self, items)

    def __or__(self, other: Any) -> Any:
        return _union(self, other)

    def __ror__(self, other: Any) -> Any:
        return _union(other, self)

    def __repr__(self) -> str:
        return self.name

    __call__ = _not_a_type


class KeyDType(DType):
    """``Key[...]``: a typed key array (``jax.random.key``) or a raw ``uint32[..., 2]`` key."""

    __slots__ = ()

    def _test(self, dtype: Any) -> bool:
        return is_key(dtype)


class ArrayAnn:
    """``f32[B, T]``: a dtype and the axes as written, read by expex when a function is defined."""

    __slots__ = ("dtype", "items")

    def __init__(self, dtype: DType, items: tuple[Any, ...]):
        self.dtype = dtype
        self.items = items

    def __or__(self, other: Any) -> Any:
        return _union(self, other)

    def __ror__(self, other: Any) -> Any:
        return _union(other, self)

    def __repr__(self) -> str:
        return f"{self.dtype.name}[{', '.join(axis_repr(i) for i in self.items) or '()'}]"

    __call__ = _not_a_type


def axis_repr(item: Any) -> str:
    """An axis as it would be written: ``3``, ``T``, ``T + 1``, ``*Rest``, ``...``, ``Any``."""
    if item is Ellipsis:
        return "..."
    if item is typing.Any:
        return "Any"
    if typing.get_origin(item) is typing.Literal:
        return repr(item).replace("typing.", "")
    name = getattr(item, "__name__", None)  # a TypeVar
    return name if isinstance(name, str) else repr(item)


_keys: dict[Any, bool] = {}


def is_key(dtype: Any) -> bool:
    """Whether ``dtype`` is a typed key dtype (``key<fry>``)."""
    try:
        return _keys[dtype]
    except KeyError:
        pass
    except TypeError:
        return _key_test(dtype)
    ok = _keys[dtype] = _key_test(dtype)
    return ok


def _key_test(dtype: Any) -> bool:
    try:
        return bool(jnp.issubdtype(dtype, jax.dtypes.prng_key))
    except TypeError:
        return False


_float = (bool, int, float)
_runtime: dict[str, DType] = {
    "Array": DType("Array"),
    "Bool": DType("Bool", kinds=(jnp.bool_,), scalars=(bool,)),
    "Int": DType("Int", kinds=(jnp.integer,), scalars=(int,)),
    "UInt": DType("UInt", kinds=(jnp.unsignedinteger,), scalars=(int,)),
    "Float": DType("Float", kinds=(jnp.floating,), scalars=_float),
    "Complex": DType("Complex", kinds=(jnp.complexfloating,), scalars=(*_float, complex)),
    "Num": DType("Num", kinds=(jnp.number,), scalars=(int, float, complex)),
    "Key": KeyDType("Key", kinds=(jax.dtypes.prng_key,)),
    "bool_": DType("bool", jnp.bool_, scalars=(bool,)),
    "bf16": DType("bf16", jnp.bfloat16, scalars=_float),
    "f16": DType("f16", jnp.float16, scalars=_float),
    "f32": DType("f32", jnp.float32, scalars=_float),
    "f64": DType("f64", jnp.float64, scalars=_float),
    "i8": DType("i8", jnp.int8, scalars=(int,)),
    "i16": DType("i16", jnp.int16, scalars=(int,)),
    "i32": DType("i32", jnp.int32, scalars=(int,)),
    "i64": DType("i64", jnp.int64, scalars=(int,)),
    "u8": DType("u8", jnp.uint8, scalars=(int,)),
    "u16": DType("u16", jnp.uint16, scalars=(int,)),
    "u32": DType("u32", jnp.uint32, scalars=(int,)),
    "u64": DType("u64", jnp.uint64, scalars=(int,)),
    "c64": DType("c64", jnp.complex64, scalars=(*_float, complex)),
    "c128": DType("c128", jnp.complex128, scalars=(*_float, complex)),
}

# Short names for dtypes in messages.
_short = {d.dtype: d.name for d in _runtime.values() if d.dtype is not None}


def short_dtype(dtype: Any) -> str:
    if is_key(dtype):
        return "Key"
    try:
        return _short.get(np.dtype(dtype), str(dtype))
    except TypeError:
        return str(dtype)


if TYPE_CHECKING:
    # What a static type checker sees: every array annotation is a jax.Array, whatever its shape.
    type Array[*Shape] = jax.Array
    type Bool[*Shape] = jax.Array
    type Int[*Shape] = jax.Array
    type UInt[*Shape] = jax.Array
    type Float[*Shape] = jax.Array
    type Complex[*Shape] = jax.Array
    type Num[*Shape] = jax.Array
    type Key[*Shape] = jax.Array
    type bool_[*Shape] = jax.Array
    type bf16[*Shape] = jax.Array
    type f16[*Shape] = jax.Array
    type f32[*Shape] = jax.Array
    type f64[*Shape] = jax.Array
    type i8[*Shape] = jax.Array
    type i16[*Shape] = jax.Array
    type i32[*Shape] = jax.Array
    type i64[*Shape] = jax.Array
    type u8[*Shape] = jax.Array
    type u16[*Shape] = jax.Array
    type u32[*Shape] = jax.Array
    type u64[*Shape] = jax.Array
    type c64[*Shape] = jax.Array
    type c128[*Shape] = jax.Array
else:
    globals().update(_runtime)
