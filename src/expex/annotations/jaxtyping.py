"""jaxtyping annotations, read as expex ones: ``Float[Array, "b t d"]`` is ``Float[b, t, d]``.

The names in the shape strings are the function's sizes, kept as written. With jaxtyping
installed, its classes are read (:func:`from_class`); without it (imported for type checkers
only), the annotation's text is evaluated with stand-ins for its names (:func:`stand_ins`) that
build the same :class:`JtArray`. Only parsing happens here, at decoration time: calls are
checked by the same specs as ``f32[B, T]``.
"""

import ast
import builtins
import re
import types
import typing
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .dims import _ANY, _ELLIPSIS, DBroad, DBroadConst, DConst, DExpr, DimError, DName, DVar, DVarBroad
from .errors import coded
from .expr import Expr
from .types import DType, KeyAnn, _runtime

# --------------------------------------------------------------------------
# dtypes
# --------------------------------------------------------------------------

_INT, _FLT = (int,), (int, float)


#: jaxtyping dtype class name -> expex dtype. ``"key"`` is a PRNG key (``Key[Array, ""]``).
DTYPES: dict[str, Any] = {
    "Shaped": _runtime["Arr"], "Bool": _runtime["Bool"], "Float": _runtime["Float"], "Complex": _runtime["Complex"],
    "Inexact": _runtime["Inexact"], "Num": _runtime["Num"], "UInt": _runtime["UInt"],
    "Integer": _runtime["Int"],  # signed and unsigned, as expex's Int
    "Int": DType("Int", category=(jnp.signedinteger,), example=np.int32, weak=_INT),  # jaxtyping's Int is signed only
    "Real": DType("Real", category=(jnp.floating, jnp.integer), example=np.float32, weak=_FLT),
    "Key": "key",
}  # fmt: skip
for _jt, _ex in [
    ("Float16", "f16"), ("Float32", "f32"), ("Float64", "f64"),
    ("Int8", "i8"), ("Int16", "i16"), ("Int32", "i32"), ("Int64", "i64"),
    ("UInt8", "u8"), ("UInt16", "u16"), ("UInt32", "u32"), ("UInt64", "u64"),
    ("Complex64", "c64"), ("Complex128", "c128"),
]:  # fmt: skip
    DTYPES[_jt] = _runtime[_ex]
for _jt, _np, _w in [
    ("BFloat16", "bfloat16", _FLT), ("Int2", "int2", _INT), ("Int4", "int4", _INT),
    ("UInt2", "uint2", _INT), ("UInt4", "uint4", _INT), ("Float4e2m1fn", "float4_e2m1fn", _FLT),
    ("Float8e4m3b11fnuz", "float8_e4m3b11fnuz", _FLT), ("Float8e4m3fn", "float8_e4m3fn", _FLT),
    ("Float8e4m3fnuz", "float8_e4m3fnuz", _FLT), ("Float8e5m2", "float8_e5m2", _FLT),
    ("Float8e5m2fnuz", "float8_e5m2fnuz", _FLT),
]:  # fmt: skip
    try:
        DTYPES[_jt] = DType("bf16" if _jt == "BFloat16" else _jt, dtype=jnp.dtype(_np), weak=_w)
    except TypeError:  # a dtype this ml_dtypes does not have
        pass


# --------------------------------------------------------------------------
# What a jaxtyping annotation becomes before it is a spec
# --------------------------------------------------------------------------


class _Jt:
    written: str

    def __repr__(self) -> str:
        return self.written

    def __or__(self, other: Any) -> Any:
        return typing.Union[self, other]

    def __ror__(self, other: Any) -> Any:
        return typing.Union[other, self]

    def __call__(self, *a: Any, **k: Any) -> Any:  # typing wants callables in unions
        raise coded("EX410", TypeError(f"{self.written} is an annotation, not a constructor"))


class JtArray(_Jt):
    """``Float[Array, "b t"]``: an expex dtype (or ``"key"``) and jaxtyping's shape string."""

    def __init__(self, dtype: Any, dim_str: str, array_type: Any = None, written: str = ""):
        self.dtype, self.dim_str, self.array_type = dtype, dim_str, array_type
        #: As written: ``Float[Array, 'b t']``, for messages.
        self.written = written or f"{getattr(dtype, 'name', dtype)}[..., {dim_str!r}]"


class JtPyTree(_Jt):
    """``PyTree[...]``: expex has no "any pytree of X" annotation, so it is not checked."""

    def __init__(self, written: str = "PyTree"):
        self.written = written

    def __getitem__(self, item: Any) -> "JtPyTree":
        return JtPyTree(f"PyTree[{', '.join(map(repr, item)) if isinstance(item, tuple) else repr(item)}]")


def _written(dtype_name: str, array_type: Any, dim_str: str) -> str:
    return f"{dtype_name}[{getattr(array_type, '__name__', None) or repr(array_type)}, {dim_str!r}]"


class _StandIn:
    """``Float`` and friends when jaxtyping is not imported: ``Float[Array, "b"]`` is a :class:`JtArray`."""

    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return self.name

    def __getitem__(self, item: Any) -> Any:
        name = self.name
        if not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[1], str):
            raise coded("EX401", DimError(
                f"{name}[...] takes an array type and a shape string, as in jaxtyping: "
                f"{name}[Array, \"b t\"] (\"...\" for any shape, \"\" for a scalar)"
            ))  # fmt: skip
        array_type, dim_str = item[0], item[1].strip()
        if array_type in (bool, int, float, complex):  # Float[float, ""] is `float`, as jaxtyping has it
            if dim_str:
                t = array_type.__name__
                raise coded("EX401", DimError(
                    f"{name}[{t}, {dim_str!r}]: a Python {t} has no axes; write {name}[{t}, \"\"] or use an array type"
                ))  # fmt: skip
            return array_type
        return JtArray(DTYPES[name], dim_str, array_type, _written(name, array_type, dim_str))


def bare_stand_in(ann: Any) -> str | None:
    """The name of a stand-in used without its subscript (``x: Int`` with nothing imported), or None: neither
    jaxtyping's annotation (``Int[Array, "..."]``) nor expex's (``Int`` not imported), it must not be skipped."""
    if isinstance(ann, _StandIn):
        return ann.name
    return next((n for a in typing.get_args(ann) if (n := bare_stand_in(a)) is not None), None)


STAND_INS: dict[str, Any] = {
    **{name: _StandIn(name) for name in DTYPES},
    "Array": jax.Array,
    "ArrayLike": jax.Array,
    "PRNGKeyArray": KeyAnn(),
    "Scalar": JtArray(_runtime["Arr"], "", jax.Array, "Scalar"),
    "ScalarLike": JtArray(_runtime["Arr"], "", jax.Array, "ScalarLike"),
    "PyTree": JtPyTree(),
}  # fmt: skip
#: Names a module is commonly imported as; it stands in for ``jaxtyping.Float[jaxtyping.Array, "b"]``.
MODULES = ("jaxtyping", "jt", "jtyping")
_MODULE = types.SimpleNamespace(**STAND_INS)


def stand_ins(text: str, glb: dict[str, Any], scope: dict[str, Any]) -> dict[str, Any]:
    """Stand-ins for the jaxtyping names ``text`` uses that are not defined: ``{"Float": ..., "Array": ...}``.

    Empty if ``text`` uses no such name, so that other annotations are left alone.
    """
    out: dict[str, Any] = {}
    for name in set(re.findall(r"(?<![\w.])([A-Za-z_]\w*)", text)):
        if not (name in scope or name in glb or hasattr(builtins, name)) and (name in STAND_INS or name in MODULES):
            out[name] = STAND_INS[name] if name in STAND_INS else _MODULE
    return out


# --------------------------------------------------------------------------
# From annotation objects
# --------------------------------------------------------------------------


def from_class(cls: Any) -> Any:
    """A jaxtyping class (``jaxtyping.Float[Array, "b"]``) as a :class:`JtArray` or :class:`JtPyTree`; else None."""
    meta = type(cls)
    if not isinstance(cls, type) or not meta.__module__.startswith("jaxtyping"):
        return None
    if meta.__name__ == "_MetaPyTree":
        return JtPyTree(cls.__name__.removeprefix("jaxtyping."))
    if meta.__name__ != "_MetaAbstractArray":
        return None
    dtype = DTYPES.get(getattr(cls.dtype, "__name__", "Shaped"), _runtime["Arr"])  # type: ignore[attr-defined]  # a custom AbstractDtype: any
    return JtArray(dtype, cls.dim_str, cls.array_type, cls.__name__.removeprefix("jaxtyping."))  # type: ignore[attr-defined]


def from_expex(dtype: Any, items: tuple[Any, ...]) -> JtArray | None:
    """expex's own ``Float`` / ``Key`` written jaxtyping's way: ``Float[Array, "b t"]``; else None."""
    if len(items) != 2 or not isinstance(items[1], str):
        return None
    if not (isinstance(items[0], type) or typing.get_origin(items[0]) is not None or items[0] is typing.Any):
        return None
    name = dtype.name if isinstance(dtype, DType) else "Key"
    return JtArray(dtype if isinstance(dtype, DType) else "key", items[1].strip(), items[0], _written(name, items[0], items[1]))


def union(args: tuple[Any, ...]) -> JtArray | None:
    """A union jaxtyping builds, as one annotation; else None.

    ``PRNGKeyArray`` (``Key[Array, ""] | UInt32[Array, "2"] | ...``) is a key;
    ``Float[Array | np.ndarray, "b"]`` and ``ScalarLike`` (array types and Python
    scalars with one shape) are that shape: expex does not check the array type.
    """
    jts = [from_class(a) for a in args]
    arrays = [j for j in jts if isinstance(j, JtArray)]
    scalars = (bool, int, float, complex, np.bool_, np.number, np.generic)
    if not arrays or any(j is None and a not in scalars for j, a in zip(jts, args)):
        return None
    keys = [j for j in arrays if j.dtype == "key"]
    if len(keys) == 1:
        k = keys[0]
        return JtArray("key", k.dim_str, k.array_type, "PRNGKeyArray" if not k.dim_str else k.written)
    return arrays[0] if len({(id(j.dtype), " ".join(j.dim_str.split())) for j in arrays}) == 1 else None


def uses(ann: Any) -> bool:
    """Does the annotation ``ann`` (a field's, say) contain a jaxtyping one?"""
    from .types import ArrayAnn

    if isinstance(ann, _Jt) or from_class(ann) is not None:
        return True
    if isinstance(ann, (ArrayAnn, KeyAnn)) and len(ann.items) == 2 and isinstance(ann.items[1], str):
        return True
    return any(uses(a) for a in typing.get_args(ann))


# --------------------------------------------------------------------------
# Shape strings
# --------------------------------------------------------------------------


def parse_shape(dim_str: str, written: str = "") -> tuple[tuple[Any, ...], int | None]:
    """jaxtyping's shape string as expex dimensions, and the index of the variadic one.

    ``"b t"`` -> ``b, t``; ``"*batch d"`` -> ``*batch, d``; ``"..."`` -> ``...``;
    ``"3"`` -> ``3``; ``"t=1"`` -> ``1``; ``"t+1"`` -> the expression ``t + 1``;
    ``"_"`` / ``"_t"`` -> one unchecked axis; ``"#b"`` -> ``b``, or 1.
    """
    written = written or repr(dim_str)

    def bad(raw: str, why: str, code: str = "EX401") -> TypeError:
        return coded(code, DimError(f"{written}: `{raw}`{':' * (code == 'EX401')} {why}"))

    dims: list[Any] = []
    var: int | None = None
    for index, raw in enumerate(dim_str.split()):
        if "," in raw and "(" not in raw:
            raise coded("EX401", DimError(f"{written}: separate axes with spaces, not commas"))
        elem, mods = ("", {"*", "_"}) if raw == "..." else (raw, set())
        while elem:
            if elem[0] in "#*_?" and elem[0] not in mods:  # each once: `_t` is unchecked, the name for the reader
                mods.add(elem[0])
                elem = elem[1:]
            elif elem.count("=") == 1:  # `rows=3` is `3`, a name for the reader only
                elem = elem.split("=")[1]
            else:
                break
        broad, star, anon = "#" in mods, "*" in mods, "_" in mods
        if "?" in mods:
            raise bad(raw, "depends on the position in a PyTree, and expex has no PyTree[...] annotation. "
                      "Give the axis a plain name, or `_` to leave it unchecked.", "EX411")  # fmt: skip
        if star:
            if var is not None:
                raise coded("EX401", DimError(f"{written}: at most one variadic (`*name` or `...`)"))
            var = index
        if not elem or elem.isidentifier():
            if anon and broad:
                raise bad(raw, "an unchecked axis cannot also broadcast")
            if anon:
                dims.append(_ELLIPSIS if star else _ANY)
            else:
                dims.append(((DVarBroad if broad else DVar) if star else (DBroad if broad else DName))(elem))
        elif elem.isdecimal():
            if star or anon:
                raise bad(raw, "a fixed size cannot be `*` or `_`")
            dims.append((DBroadConst if broad else DConst)(int(elem)))
        elif star or anon:
            raise bad(raw, "an expression cannot be `*` or `_`")
        elif broad:
            raise bad(raw, "is an expression that may broadcast; expex's sizes computed from others are exact. "
                      "Drop the `#`, or name the axis and leave it unchecked with `_`.", "EX411")  # fmt: skip
        else:  # an f-string too: "{n}" is the int parameter n, "{self.heads}" the int field heads
            plain = re.sub(r"\{\s*(?:self\s*\.\s*)?([A-Za-z_]\w*)\s*\}", r"(\1)", elem)
            if "{" in elem and ("{" in plain or "}" in plain):
                raise bad(raw, "uses an f-string expression; only `{n}` of an int parameter and `{self.n}` of an int field are read.", "EX411")
            try:
                plain = ast.unparse(ast.parse(plain, mode="eval"))
            except SyntaxError:
                pass  # Expr reports it, with its code
            dims.append(DExpr(Expr(plain)))
    return tuple(dims), var
