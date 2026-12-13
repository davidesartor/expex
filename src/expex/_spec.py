"""Reading annotations into specs: what each argument and the result must be.

Annotations are evaluated with every type parameter replaced by a :class:`Size` (the type
parameters are closure cells of the compiler-generated ``__annotate__`` function, so they can
be swapped), which makes ``f32[T + 1]`` a value expex can read.
"""

from __future__ import annotations

import annotationlib
import collections.abc as cabc
import dataclasses
import types
import typing
from typing import Any, Literal

from ._errors import AnnotationError
from ._sizes import Expr, Size, Unpacked
from ._types import ArrayAnn, DType

# ---------------------------------------------------------------------------
# Specs


class Spec:
    """What a value must be. ``checks`` is False for a spec that accepts anything."""

    checks = True


class Unchecked(Spec):
    checks = False

    def __repr__(self) -> str:
        return "Unchecked"


UNCHECKED = Unchecked()
ANY = typing.Any


@dataclasses.dataclass(eq=False)
class ArraySpec(Spec):
    dtype: DType
    dims: tuple[Any, ...]  # int | Size | Expr | ANY | Unpacked | Ellipsis
    written: str
    var: int | None = dataclasses.field(init=False)  # where the `*Rest` or `...` is, if any

    def __post_init__(self) -> None:
        self.var = next((i for i, d in enumerate(self.dims) if isinstance(d, Unpacked) or d is Ellipsis), None)


@dataclasses.dataclass(eq=False)
class SizeSpec(Spec):
    """An int that is a size: ``heads: H``."""

    size: Size | Expr


@dataclasses.dataclass(eq=False)
class NoneSpec(Spec):
    pass


@dataclasses.dataclass(eq=False)
class TupleSpec(Spec):
    items: tuple[Spec, ...]
    rest: Spec | None = None  # tuple[X, ...]: any length, every item X


@dataclasses.dataclass(eq=False)
class SeqSpec(Spec):
    kind: Any
    item: Spec


@dataclasses.dataclass(eq=False)
class DictSpec(Spec):
    value: Spec


@dataclasses.dataclass(eq=False)
class UnionSpec(Spec):
    options: tuple[Spec, ...]
    written: str


def written(ann: Any) -> str:
    """An annotation as it would be written in source."""
    if isinstance(ann, (ArrayAnn, DType, Size, Expr)):
        return repr(ann)
    if ann is None or ann is type(None):
        return "None"
    origin = typing.get_origin(ann)
    if origin in (typing.Union, types.UnionType):
        return " | ".join(written(a) for a in typing.get_args(ann))
    if origin is not None:
        args = typing.get_args(ann)
        name = getattr(origin, "__name__", None) or repr(origin)
        if origin is Literal:
            return f"Literal[{', '.join(map(repr, args))}]"
        if args == ():
            return f"{name}[()]"
        return f"{name}[{', '.join('...' if a is Ellipsis else written(a) for a in args)}]"
    if isinstance(ann, typing.TypeVar):
        return ann.__name__
    return getattr(ann, "__qualname__", None) or getattr(ann, "__name__", None) or repr(ann)


# ---------------------------------------------------------------------------
# Evaluating annotations with sizes in place of type parameters

_PARAM_TYPES = (typing.TypeVar, typing.TypeVarTuple)


def size_for(param: Any, sizes: dict[Any, Any]) -> Size:
    """The stand-in for a type parameter, made once per parameter and kept in ``sizes``."""
    if param in sizes:
        return sizes[param]
    fixed = None
    for attr in ("__bound__", "__default__"):
        try:
            v = getattr(param, attr, None)
        except Exception:  # a lazily evaluated bound that fails
            v = None
        fixed = _literal_int(v)
        if fixed is not None:
            break
    s = sizes[param] = Size(param.__name__, fixed, isinstance(param, typing.TypeVarTuple), param)
    return s


def _literal_int(v: Any) -> int | None:
    if typing.get_origin(v) is Literal:
        args = typing.get_args(v)
        if len(args) == 1 and isinstance(args[0], int) and not isinstance(args[0], bool):
            return args[0]
    return None


def _swap_cells(fn: Any, sizes: dict[Any, Any]) -> Any:
    """A copy of ``fn`` whose closure cells holding type parameters hold their stand-ins."""
    code = getattr(fn, "__code__", None)
    closure = getattr(fn, "__closure__", None)
    if code is None or not closure:
        return fn
    cells = []
    changed = False
    for cell in closure:
        try:
            v = cell.cell_contents
        except ValueError:  # an empty cell
            cells.append(cell)
            continue
        if isinstance(v, _PARAM_TYPES):
            cells.append(types.CellType(size_for(v, sizes)))
            changed = True
        else:
            cells.append(cell)
    if not changed:
        return fn
    return types.FunctionType(code, fn.__globals__, fn.__name__, fn.__defaults__, tuple(cells))


def function_annotations(f: Any, sizes: dict[Any, Any], strict: bool = False) -> dict[str, Any]:
    """A function's annotations, evaluated with its type parameters as sizes.

    A string annotation naming something not defined is left as a string (unchecked), or with
    ``strict``, raises NameError: ``@expex.fn`` reads again on the first call, when names
    defined later in the module exist.
    """
    annotate = getattr(f, "__annotate__", None)
    if annotate is not None:
        anns = dict(_swap_cells(annotate, sizes)(annotationlib.Format.VALUE))
    else:
        anns = dict(getattr(f, "__annotations__", None) or {})
    if any(isinstance(a, str) for a in anns.values()):
        # a module with `from __future__ import annotations`: the annotations are strings
        local = {p.__name__: size_for(p, sizes) for p in getattr(f, "__type_params__", ())}
        for k, v in anns.items():
            if isinstance(v, str):
                try:
                    anns[k] = eval(v, f.__globals__, local)  # noqa: S307 - annotations are code
                except NameError:
                    if strict:
                        raise
    return anns


# ---------------------------------------------------------------------------
# Parsing


class Parser:
    """Turns evaluated annotations into specs; ``sizes`` maps type parameters to their Size."""

    def __init__(self, sizes: dict[Any, Any]):
        self.sizes = sizes

    def _axis(self, item: Any, where: str) -> Any:
        if isinstance(item, _PARAM_TYPES):  # a TypeVar defined with `T = TypeVar("T")`
            return self._axis(size_for(item, self.sizes), where)
        if typing.get_origin(item) is typing.Unpack:
            (inner,) = typing.get_args(item)
            if isinstance(inner, typing.TypeVarTuple):
                return Unpacked(size_for(inner, self.sizes))
            raise AnnotationError(f"{where}: cannot unpack {inner!r} in an array annotation")
        if isinstance(item, Size) and item.variadic:
            raise AnnotationError(f"{where}: `{item.name}` stands for several axes: write `*{item.name}`")
        if isinstance(item, (Size, Expr, Unpacked)) or item is Ellipsis or item is ANY:
            return item
        if isinstance(item, bool):
            raise AnnotationError(
                f"{where}: an axis is `{item}`, a bool. A comparison (`T == D`), `and`, `or` or `not` "
                "is decided by Python before expex reads the annotation; write a size or a number"
            )
        if isinstance(item, int):
            if item < 0:
                raise AnnotationError(f"{where}: an axis cannot be {item}")
            return item
        lit = _literal_int(item)
        if lit is not None:
            return lit
        if isinstance(item, str):
            raise AnnotationError(
                f"{where}: the axis {item!r} is a string; sizes are type parameters "
                "(`def f[B, T](x: f32[B, T])`), not strings"
            )
        raise AnnotationError(f"{where}: {item!r} is not an axis (a size, an integer, `*Rest`, `...` or `Any`)")

    def array(self, dtype: DType, items: tuple[Any, ...] | None) -> ArraySpec:
        """``f32[B, T]``; ``items`` is None for a bare ``f32``, a scalar."""
        where = dtype.name if items is None else repr(ArrayAnn(dtype, items))
        dims = tuple(self._axis(i, where) for i in items or ())
        if sum(1 for d in dims if isinstance(d, Unpacked) or d is Ellipsis) > 1:
            raise AnnotationError(f"{where}: at most one `*Rest` or `...` per array, so each axis has one meaning")
        return ArraySpec(dtype, dims, dtype.name if items is None else repr(ArrayAnn(dtype, dims)))

    def parse(self, ann: Any) -> Spec:
        if isinstance(ann, ArrayAnn):
            return self.array(ann.dtype, ann.items)
        if isinstance(ann, DType):
            return self.array(ann, None)
        if isinstance(ann, (Size, Expr)):
            return SizeSpec(ann)
        if ann is None or ann is type(None):
            return NoneSpec()
        if isinstance(ann, typing.TypeAliasType) and not ann.__type_params__:
            return self.parse(ann.__value__)
        origin = typing.get_origin(ann)
        args = typing.get_args(ann)
        if origin is typing.Annotated:
            return self.parse(args[0])
        if origin in (typing.Union, types.UnionType):
            options = tuple(self.parse(a) for a in args)
            if not any(o.checks for o in options if not isinstance(o, NoneSpec)):
                return UNCHECKED
            return UnionSpec(options, written(ann))
        if origin is tuple:
            if args == ():
                return TupleSpec(())
            if len(args) == 2 and args[1] is Ellipsis:
                item = self.parse(args[0])
                return TupleSpec((), item) if item.checks else UNCHECKED
            return TupleSpec(tuple(self.parse(a) for a in args))
        if origin in (list, cabc.Sequence, cabc.MutableSequence):
            item = self.parse(args[0]) if args else UNCHECKED
            return SeqSpec(origin, item) if item.checks else UNCHECKED
        if origin in (dict, cabc.Mapping, cabc.MutableMapping):
            value = self.parse(args[1]) if len(args) == 2 else UNCHECKED
            return DictSpec(value) if value.checks else UNCHECKED
        # anything else (int, str, a class, a TypeVar used as a type) is left to type checkers
        return UNCHECKED


# ---------------------------------------------------------------------------
# Which type parameters are sizes


def axis_sizes(spec: Spec, into: set[Size]) -> set[Size]:
    """The sizes a spec uses as array axes."""
    if isinstance(spec, ArraySpec):
        for d in spec.dims:
            if isinstance(d, Size):
                into.add(d)
            elif isinstance(d, Expr):
                into.update(d.names())
            elif isinstance(d, Unpacked):
                into.add(d.size)
    elif isinstance(spec, TupleSpec):
        for s in spec.items:
            axis_sizes(s, into)
        if spec.rest is not None:
            axis_sizes(spec.rest, into)
    elif isinstance(spec, SeqSpec):
        axis_sizes(spec.item, into)
    elif isinstance(spec, DictSpec):
        axis_sizes(spec.value, into)
    elif isinstance(spec, UnionSpec):
        for s in spec.options:
            axis_sizes(s, into)
    return into


def only_sizes(spec: Spec, sizes: set[Size]) -> Spec:
    """Drop ``SizeSpec``s of type parameters that are never an axis: in ``def f[T](x: T)``, T is a type."""
    if isinstance(spec, SizeSpec):
        s = spec.size
        names = [s] if isinstance(s, Size) else s.names()
        return spec if all(n in sizes or n.fixed is not None for n in names) else UNCHECKED
    if isinstance(spec, TupleSpec):
        items = tuple(only_sizes(s, sizes) for s in spec.items)
        rest = None if spec.rest is None else only_sizes(spec.rest, sizes)
        if not any(s.checks for s in items) and (rest is None or not rest.checks):
            return UNCHECKED if spec.items or spec.rest is not None else spec
        return TupleSpec(items, rest)
    if isinstance(spec, SeqSpec):
        item = only_sizes(spec.item, sizes)
        return SeqSpec(spec.kind, item) if item.checks else UNCHECKED
    if isinstance(spec, DictSpec):
        value = only_sizes(spec.value, sizes)
        return DictSpec(value) if value.checks else UNCHECKED
    if isinstance(spec, UnionSpec):
        options = tuple(only_sizes(s, sizes) for s in spec.options)
        if not any(o.checks for o in options if not isinstance(o, NoneSpec)):
            return UNCHECKED
        return UnionSpec(options, spec.written)
    return spec
