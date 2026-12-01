"""``@expex.struct``: a typed, immutable record; ``@expex.module``: one built from a key, with parameters."""

import copy
import dataclasses
import functools
import inspect
import re
from typing import Any, Callable, TypeVar, dataclass_transform, overload

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax.core import Tracer

from .annotations import sym
from .annotations.dims import DConst, DExpr, DName, Env, describe, resolve
from .annotations.errors import Mismatch, ShapeError, StageError, coded
from .annotations.spec import (
    ArraySpec, DictSpec, KeySpec, NoneSpec, SeqSpec, SizeSpec, Spec, StaticSpec, StructSpec, TupleSpec,
    UnionSpec, _class_annotations, join, parse, parse_owner, rebuild, static_type,
)  # fmt: skip
from . import precision
from .decorators import CompiledMethod, fn
from .function import BoundFn, Fn, unwrap

T = TypeVar("T", bound=type)

_SKIP = {"__init__", "__post_init__", "__repr__", "__eq__", "__hash__", "__init_subclass__"}


@dataclass_transform(frozen_default=True)
def struct(cls: T, /) -> T:
    """A typed, immutable record that JAX can trace: fields are given, methods are checked."""
    return _decorate(None, False, sym.caller_locals())(cls)


@overload
def module(cls: T, /) -> T: ...
@overload
def module(*, compute_dtype: Any = None) -> Callable[[T], T]: ...
@dataclass_transform(frozen_default=True)
def module(cls: Any = None, /, *, compute_dtype: Any = None) -> Any:
    """A struct with parameters: ``Cls(key, D=64)`` builds its arrays from their annotations."""
    build = _decorate(precision.dtype_of(compute_dtype, "compute_dtype"), True, sym.caller_locals())
    return build(cls) if cls is not None else build


def _decorate(compute: Any, is_module: bool, localns: dict[str, Any]) -> Callable[[Any], Any]:
    def build(original: Any) -> Any:
        cls: Any = original
        sym.fixed_params(cls)  # class Board[Rows = 6]: a default or bound that is not a size raises here
        own = vars(cls).get("__init__")  # dataclass() keeps a hand-written __init__
        custom_init = own is not None and not getattr(own, "__expex_generated__", False)
        if localns:
            cls.__expex_localns__ = localns
        params = vars(cls).get("__dataclass_params__")  # not a parent's
        if not (isinstance(cls, type) and params is not None and params.frozen):
            if is_module:
                mark(cls, _class_annotations(cls))  # array defaults are initializers
            cls = dataclasses.dataclass(frozen=True)(cls)
        anns = _class_annotations(cls)
        data: list[str] = []
        meta: list[str] = []
        for f in dataclasses.fields(cls):
            (meta if static_type(anns.get(f.name, Any)) else data).append(f.name)
        _register(cls, tuple(data), tuple(meta))
        if custom_init:
            _wrap_init(cls)

        fields = {f.name for f in dataclasses.fields(cls)}
        for name, value in list(vars(cls).items()):
            if name in _SKIP or name in fields or (name.startswith("__") and name != "__call__"):
                continue
            wrapper = None
            if isinstance(value, (staticmethod, classmethod)):
                wrapper, value = type(value), value.__func__
            inner = unwrap(value)
            if inner is not value and isinstance(inner, Fn):  # e.g. @jax.jit over @expex.fn
                inner.__set_name__(cls, name)
                if compute is not None and inner.compute_dtype is None:
                    precision.install(inner, compute)
                if hasattr(value, "vectorize") and wrapper is None:  # a compiled Fn: bind .vectorize too
                    setattr(cls, name, CompiledMethod(value))
                continue
            if inspect.isfunction(getattr(value, "__wrapped__", None)) and hasattr(value, "lower"):
                raise coded("EX306", TypeError(
                    f"{cls.__name__}.{name} is jitted but not checked. Put @expex.fn under "
                    f"@jax.jit:\n\n    @jax.jit\n    @expex.fn\n    def {name}(self, ...): ..."
                ))
            if not inspect.isfunction(value) and not isinstance(value, Fn):
                continue
            method = value if isinstance(value, Fn) else fn(value)
            method.__set_name__(cls, name)
            if compute is not None and method.compute_dtype is None:
                precision.install(method, compute)
            setattr(cls, name, wrapper(method) if wrapper else method)
        if compute is not None:
            _inherit_compute(cls, compute)

        if is_module and isinstance(unwrap(getattr(cls, "__call__", None)), Fn) and "vectorize" not in vars(cls):

            def vectorize(self: Any, *args: Any, **kwargs: Any) -> Any:
                """Call the module on inputs with extra leading batch axes."""
                method: Any = unwrap(type(self).__call__)
                return method.__get__(self).vectorize(*args, **kwargs)

            cls.vectorize = vectorize
        if "replace" not in vars(cls):

            def replace(self: Any, **changes: Any) -> Any:
                """A copy with some fields changed (``__init__`` is not called)."""
                return rebuild(self, **changes)

            cls.replace = replace
        if not hasattr(cls, "sizes") and "sizes" not in fields:
            cls.sizes = _SIZES
        if "_repr_html_" not in vars(cls):  # notebooks: a tree of the fields, built when displayed
            cls._repr_html_, cls._repr_pretty_ = _repr_html, _repr_pretty
        cls.__expex_struct__ = True
        cls.__expex_module__ = is_module
        cls.__expex_compute__ = compute
        cls.__expex_where__ = _invariants(cls)
        if is_module and not custom_init and not getattr(vars(cls).get("__init__"), "__expex_generated__", False):
            _constructor(cls)  # last: it reads the annotations of the finished class
        return cls

    return build


def _repr_html(self: Any) -> str:
    from .tools.display import struct_html

    return struct_html(self)


def _repr_pretty(self: Any, p: Any, cycle: bool) -> None:
    from .tools.display import struct_text

    p.text(f"{type(self).__name__}(...)" if cycle else struct_text(self))


def _inherit_compute(cls: Any, compute: Any) -> None:
    """``@expex.module(compute_dtype=...)`` on a subclass: its inherited methods compute in it too."""
    for base in cls.__mro__[1:]:
        if not getattr(base, "__expex_struct__", False):
            continue
        for name, value in vars(base).items():
            if name in vars(cls) or name in _SKIP or (name.startswith("__") and name != "__call__"):
                continue
            wrapper = type(value) if isinstance(value, (staticmethod, classmethod)) else None
            method = value.__func__ if wrapper else value
            if not isinstance(method, Fn) or method.compute_dtype is not None:
                continue
            if method._lazy:
                method._resolve_owner()
            own = copy.copy(method)
            precision.install(own, compute)
            setattr(cls, name, wrapper(own) if wrapper else own)


def _invariants(cls: Any) -> tuple[Any, ...]:
    """Leading asserts of the methods that only involve the class's sizes and fields."""
    names = {p.__name__ for p in getattr(cls, "__type_params__", ())}
    names |= {f.name for f in dataclasses.fields(cls)}
    out: list[Any] = []
    for base in reversed(cls.__mro__[1:]):
        out += [e for e in getattr(base, "__expex_where__", ()) if e not in out]
    for value in vars(cls).values():
        method = unwrap(getattr(value, "__func__", value))
        for e in getattr(method, "_asserted", ()):
            if e.names <= names and e not in out:
                out.append(e)
    return tuple(out)


def _register(cls: Any, data: tuple[str, ...], meta: tuple[str, ...]) -> None:
    """Register ``cls`` as a pytree that is rebuilt without calling ``__init__``."""
    from jax.tree_util import GetAttrKey

    def static(obj: Any) -> tuple[Any, ...]:
        out = tuple(getattr(obj, n) for n in meta)
        for n, v in zip(meta, out):
            if any(isinstance(x, Tracer) for x in jax.tree.leaves(v)):
                raise coded("EX202", StageError(
                    f"{cls.__name__}.{n} is a static field (its annotation is a plain Python "
                    f"type), but it holds a traced value. Pass a Python value, or annotate "
                    f"the field with a dtype (f32, i32, ...) to make it an array."
                ))
        return out

    def flatten_with_keys(obj: Any) -> Any:
        children = [(GetAttrKey(n), getattr(obj, n)) for n in data]
        return children, static(obj)

    def flatten(obj: Any) -> Any:
        return [getattr(obj, n) for n in data], static(obj)

    def unflatten(aux: tuple[Any, ...], children: Any) -> Any:
        obj = object.__new__(cls)
        for n, v in zip(data, children):
            object.__setattr__(obj, n, v)
        for n, v in zip(meta, aux):
            object.__setattr__(obj, n, v)
        return obj

    jax.tree_util.register_pytree_with_keys(cls, flatten_with_keys, unflatten, flatten)


def _wrap_init(cls: Any) -> None:
    """Let a hand-written ``__init__`` assign fields, then freeze and check the object."""
    user_init = cls.__init__
    frozen_setattr = cls.__setattr__

    @functools.wraps(user_init)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        object.__setattr__(self, "__expex_building__", True)
        try:
            user_init(self, *args, **kwargs)
        finally:
            object.__delattr__(self, "__expex_building__")
        missing = []
        for f in dataclasses.fields(cls):
            if f.name in self.__dict__:
                continue
            if f.default is not dataclasses.MISSING:
                object.__setattr__(self, f.name, f.default)
            elif f.default_factory is not dataclasses.MISSING:
                object.__setattr__(self, f.name, f.default_factory())
            else:
                missing.append(f.name)
        if missing:
            raise coded("EX302", TypeError(f"{cls.__name__}.__init__ did not set {', '.join(missing)}"))
        unbuilt(cls, self)
        _check_new(cls, self)

    def __setattr__(self: Any, name: str, value: Any) -> None:
        if self.__dict__.get("__expex_building__"):
            object.__setattr__(self, name, value)
        else:
            frozen_setattr(self, name, value)

    cls.__init__ = __init__
    cls.__setattr__ = __setattr__


def _check_new(cls: Any, obj: Any) -> None:
    """Check a freshly built object against its own annotations and invariants."""
    from .function import config

    if not config.checked:
        return
    spec = parse_owner(cls)
    if not spec.leafy:
        return
    env = Env()
    try:
        spec.match(obj, "self", env)
        if env.deferred:
            resolve(env)
    except Mismatch as m:
        from .annotations.dims import describe

        raise coded("EX305", ShapeError(
            f"{cls.__name__}(): the constructed object does not match its annotations.\n\n"
            f"    declared  {m.path}: {m.spec}\n"
            f"    got       {describe(m.value)}\n\n"
            f"    {m.reason}"
        )) from None


# ------------------------------------------------------------------ init


class Initializer:
    """How to make an array field: the default it was given in the class."""

    __slots__ = ("make",)

    def __init__(self, make: Any):
        self.make = make

    def __call__(self, key: Any, shape: tuple[int, ...], dtype: Any) -> Any:
        if callable(self.make):
            return self.make(key, shape, dtype)
        return jnp.full(shape, self.make, dtype)

    def __repr__(self) -> str:
        return f"<initializer {getattr(self.make, '__name__', self.make)!r}>"


class _Required:
    """Default of a field without one that comes after a field with one."""

    def __repr__(self) -> str:
        return "<required>"


REQUIRED = _Required()


def mark(cls: Any, anns: dict[str, Any]) -> None:
    """Turn the defaults of array fields into :class:`Initializer`s (before ``dataclass``)."""
    own = list(sym.texts(cls))  # names in order; the values may not evaluate (f32[2 * E, D])
    seen_default = False
    for name in own:
        default = vars(cls).get(name, dataclasses.MISSING)
        if default is dataclasses.MISSING:
            if seen_default:
                setattr(cls, name, REQUIRED)
            continue
        seen_default = True
        if default is dataclasses.MISSING or isinstance(default, (Initializer, jax.Array, np.ndarray)):
            continue
        if not (callable(default) or (isinstance(default, (int, float)) and not isinstance(default, bool))):
            continue
        try:
            spec = parse(anns.get(name))
        except Exception:
            continue
        if isinstance(spec, (ArraySpec, KeySpec)):
            setattr(cls, name, Initializer(default))


class _NotGiven:
    __slots__ = ()

    def __repr__(self) -> str:
        return "<not given>"


_NOT_GIVEN = _NotGiven()
_U32 = np.dtype("uint32")
_ArrayImpl: Any
try:
    from jax._src.array import ArrayImpl as _ArrayImpl
except ImportError:  # pragma: no cover - every array then takes the longer look
    _ArrayImpl = type("_NoArrayImpl", (), {})
#: Types whose values are never keys: the first argument of a constructor is not looked at closer.
_PLAIN: set[type] = {list, tuple, dict, int, float, bool, str, type(None)}


def is_key(x: Any) -> bool:
    """A single PRNG key: a typed key (``jr.key``) or a raw ``uint32[2]`` (``jr.PRNGKey``)."""
    dtype = getattr(x, "dtype", None)
    if dtype is None:
        return False
    shape = getattr(x, "shape", None)
    if isinstance(dtype, np.dtype):
        return dtype == _U32 and tuple(shape or ()) == (2,)
    try:
        return bool(jnp.issubdtype(dtype, jax.dtypes.prng_key)) and tuple(shape or ()) == ()
    except TypeError:
        return False


def _accepts(cls: Any, name: str, value: Any) -> bool:
    """Does the annotation of field ``name`` accept ``value`` (a key given first)?"""
    spec = parse_owner(cls)
    s = spec.fields.get(name) if isinstance(spec, StructSpec) else None
    if s is None:
        return False
    try:
        s.match(value, name, Env())
    except Exception:
        return False
    return True


def _unbuilt_default(f: Any) -> bool:
    """A field the constructor cannot fill in by itself."""
    if f.default_factory is not dataclasses.MISSING:
        return False
    return f.default is dataclasses.MISSING or isinstance(f.default, (Initializer, _Required))


def _constructor(cls: Any) -> None:
    """``Cls(key, D=16, blocks=4)`` builds from the annotations; ``Cls(w, b)`` takes values."""
    fields = dataclasses.fields(cls)
    names = [f.name for f in fields]
    accepts: dict[bool, bool] = {}  # does the first field take a (typed / raw) key as its value?

    def keyed(x: Any) -> bool:
        """Is ``x``, given first, a key that means "build" rather than the first field?"""
        if not is_key(x):
            if getattr(x, "dtype", None) is None and not isinstance(x, (jax.Array, np.ndarray)):
                _PLAIN.add(type(x))  # e.g. a struct: never a key, not looked at again
            return False
        typed = not isinstance(x.dtype, np.dtype)
        if typed not in accepts:
            accepts[typed] = bool(names) and _accepts(cls, names[0], x)
        return not accepts[typed]

    def slow(self: Any, values: tuple[Any, ...], kw: dict[str, Any], positional: bool = False) -> None:
        """``values``: the fields in order (``_NOT_GIVEN`` where not given); ``kw``: the rest."""
        kw = {k: v for k, v in kw.items() if v is not _NOT_GIVEN}
        first = values[0] if values else _NOT_GIVEN
        if first is not _NOT_GIVEN and keyed(first):
            who = f"{cls.__name__}(key, ...)"
            config: Any = _NOT_GIVEN
            if positional and len(values) == 2 and config_entries(values[1]) is not None:
                config, values = values[1], values[:1]  # Cls(key, cfg)
            if positional and len(values) > 1:
                raise coded("EX303", TypeError(
                    f"{cls.__name__}(key, ...): after the key, give sizes and fields by name, "
                    f"e.g. {cls.__name__}(key, D=64), or a config: {cls.__name__}(key, cfg)."
                ))
            kw.update({n: v for n, v in zip(names[1:], values[1:]) if v is not _NOT_GIVEN})
            if config is _NOT_GIVEN and names:
                config = _config_slot(cls, names, kw)
            if config is not _NOT_GIVEN:
                kw = {**_from_config(cls, config, who), **kw}  # keywords override the config
            _build_root(cls, first, kw, who, self)
            return
        given = {n: v for n, v in zip(names, values) if v is not _NOT_GIVEN}
        unknown = []
        for k, v in kw.items():
            if k in given:
                raise coded("EX303", TypeError(f"{cls.__name__}() got two values for field `{k}`."))
            if k in names:
                given[k] = v
            else:
                unknown.append(k)
        if unknown:
            raise coded("EX303", TypeError(_unexpected(cls, unknown)))
        missing = []
        for f in fields:
            if f.name in given:
                continue
            if f.default_factory is not dataclasses.MISSING:
                given[f.name] = f.default_factory()
            elif _unbuilt_default(f):
                missing.append(f.name)
            else:
                given[f.name] = f.default
        if missing:
            raise coded("EX302", TypeError(_not_given(cls, missing)))
        for n in names:
            object.__setattr__(self, n, given[n])

    simple = bool(fields) and all(f.init and not f.kw_only for f in fields)
    simple = simple and not hasattr(cls, "__post_init__") and all(_free(n) for n in names)
    buildable = _buildable(cls, fields)
    settings: list[str] | None
    try:
        sizes, nested, _ = _sizes_and_fields(cls)
        settings = sorted((sizes | nested) - set(names))
    except Exception:  # annotations not resolvable yet (a forward reference)
        settings = None
    marked = any(isinstance(f.default, (Initializer, _Required)) for f in fields)
    if settings is None or not all(_free(n) for n in settings):
        simple = False
    elif not buildable and not marked and not settings:
        # Nothing to build and no sizes (a record such as a game state): the dataclass's own
        # constructor, at its speed. expex.build(Cls, key, ...) still explains what cannot be
        # built. With sizes, the generated one takes them, so that `Embed(key, V=10, D=4)`
        # says which field has no initializer rather than "unexpected keyword 'V'".
        cls.__init__.__expex_generated__ = True
        return
    if simple:
        assert settings is not None
        __init__ = _generate(cls, fields, slow, keyed, settings, buildable)
    else:  # init=False / kw_only fields, __post_init__, unknown sizes: around the dataclass constructor
        generated = cls.__init__
        check = any(isinstance(f.default, (Initializer, _Required)) for f in fields)

        @functools.wraps(generated)
        def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
            if args and keyed(args[0]):
                return slow(self, args, kwargs, positional=True)
            try:
                generated(self, *args, **kwargs)
            except TypeError:
                if any(k not in names for k in kwargs):
                    slow(self, args, kwargs, positional=True)  # its message: sizes without a key
                raise
            if check:
                unbuilt(cls, self)

    __init__.__expex_generated__ = True  # type: ignore[attr-defined]
    cls.__init__ = __init__


def _expected(cls: Any, name: str) -> Any:
    """The class a value of field ``name`` has, if its annotation says (and it is not an array)."""
    spec = parse_owner(cls)
    s = spec.fields.get(name) if isinstance(spec, StructSpec) else None
    if isinstance(s, SeqSpec):
        return s.kind
    if isinstance(s, StructSpec):
        return s.cls
    if isinstance(s, TupleSpec):
        return tuple
    if isinstance(s, DictSpec):
        return dict
    return _NotGiven  # matches nothing given


def _free(name: str) -> bool:
    """Can ``name`` be a parameter of a generated constructor?"""
    import keyword

    return name.isidentifier() and not keyword.iskeyword(name) and name != "self" and not name.startswith("_expex")


def _buildable(cls: Any, fields: Any) -> bool:
    """Can a key given first build anything: an array with an initializer, or a nested module?"""
    anns = _class_annotations(cls)
    for f in fields:
        if isinstance(f.default, Initializer):
            return True
        if not _unbuilt_default(f):
            continue  # a plain default
        try:
            spec = parse(anns.get(f.name))
        except Exception:
            return True  # not known yet (a forward reference): it may be a module
        if not isinstance(spec, (ArraySpec, KeySpec, StaticSpec, NoneSpec)):
            return True  # a nested module, a list of them, ...
    return False


def _generate(cls: Any, fields: Any, slow: Any, keyed: Any, settings: list[str], build: bool) -> Any:
    """A constructor taking field values, with a way out to ``slow``."""
    names = [f.name for f in fields]
    ns: dict[str, Any] = {
        "_expex_N": _NOT_GIVEN, "_expex_slow": slow, "_expex_keyed": keyed,
        "_expex_set": object.__setattr__, "_expex_U32": _U32, "_expex_Array": _ArrayImpl,
        "_expex_plain": _PLAIN, "_expex_expected": _expected(cls, names[0]),
    }  # fmt: skip
    first = "_expex_0" if build else names[0]
    values = "(" + "".join(f"{n}, " for n in [first, *names[1:]]) + ")"
    extra = ([names[0]] if build else []) + settings
    kw = "{" + ", ".join(f"{n!r}: {n}" for n in extra) + "}"
    out = f"return _expex_slow(self, {values}, {kw})"

    def fill(f: Any, var: str) -> str:
        if f.default_factory is not dataclasses.MISSING:
            ns[f"_expex_F_{f.name}"] = f.default_factory
            return f"{var} = _expex_F_{f.name}()"
        if _unbuilt_default(f):
            return out
        ns[f"_expex_D_{f.name}"] = f.default
        return f"{var} = _expex_D_{f.name}"

    params = [f"{first}=_expex_N"] + (["/"] if build else []) + [f"{n}=_expex_N" for n in names[1:]]
    if extra and not build:
        params.append("*")  # nothing to build: sizes by name only, the fields by position as in a dataclass
    params += [f"{n}=_expex_N" for n in extra]
    lines = [f"def __init__(self, {', '.join(params)}):"]
    if settings:  # sizes or nested fields: building (or a mistake)
        lines += [f"    if {' or '.join(f'{n} is not _expex_N' for n in settings)}:", f"        {out}"]
    if build:
        f0 = names[0]
        lines += [
            "    if _expex_0 is _expex_N:",
            f"        _expex_0 = {f0}",  # the first field by name
            "        if _expex_0 is _expex_N:",
            f"            {fill(fields[0], '_expex_0')}",
            f"    elif {f0} is not _expex_N:",
            f"        {out}",
            # a PRNG key first: build. The class the annotation expects (a list of
            # modules, a module) is never a key; a jax array is looked at closer if uint32.
            "    elif (_expex_c := _expex_0.__class__) is _expex_expected:",
            "        pass",
            "    elif _expex_c is _expex_Array:",
            "        if _expex_0.aval.dtype is _expex_U32 and _expex_keyed(_expex_0):",
            f"            {out}",
            "    elif _expex_c not in _expex_plain and _expex_keyed(_expex_0):",
            f"        {out}",
        ]
    else:
        lines += [f"    if {first} is _expex_N: {fill(fields[0], first)}"]
    lines += [f"    if {f.name} is _expex_N: {fill(f, f.name)}" for f in fields[1:]]
    lines += [f"    _expex_set(self, {n!r}, {v})" for n, v in zip(names, [first, *names[1:]])]
    exec("\n".join(lines), ns)
    init = ns["__init__"]
    init.__qualname__ = f"{cls.__qualname__}.__init__"
    init.__module__ = cls.__module__
    init.__doc__ = (
        f"{cls.__name__}(<field values>), or {cls.__name__}(key, <sizes and fields by name>) "
        f"to build the arrays from their annotations."
    )
    params_shown = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    for f in fields:
        default = inspect.Parameter.empty if _unbuilt_default(f) else f.default
        if f.default_factory is not dataclasses.MISSING:
            default = inspect.Parameter.empty
        params_shown.append(inspect.Parameter(f.name, inspect.Parameter.POSITIONAL_OR_KEYWORD, default=default))
    if settings:
        params_shown.append(inspect.Parameter("sizes", inspect.Parameter.VAR_KEYWORD))
    try:
        init.__signature__ = inspect.Signature(params_shown)
    except ValueError:  # a default before a field without one (REQUIRED): show the code's own
        pass
    return init


def _not_given(cls: Any, missing: list[str]) -> str:
    how = (
        f"{cls.__name__}(key, <sizes>)"
        if getattr(cls.__init__, "__expex_generated__", False)
        else f"expex.build({cls.__name__}, key, <sizes>)"
    )
    return (
        f"{cls.__name__}(): {', '.join(missing)} not given. Pass them, or build every "
        f"array from its annotation with {how}."
    )


def _sizes_and_fields(cls: Any) -> tuple[set[str], set[str], Spec]:
    """The sizes a class (and the modules in it) uses, and the field names, nested ones too."""
    spec = parse_owner(cls)
    named: set[str] = set()
    spec.names(named)  # sizes in the annotations, Dim classes included
    fixed = sym.fixed_params(cls)  # class Board[Rows = 6]: Rows is not given, like a Dim class
    sizes = {p.__name__ for p in getattr(cls, "__type_params__", ()) if p.__name__ not in fixed}
    sizes |= {n for n in named if not n.startswith("*") and "." not in n}
    fields = _all_fields(spec) | {f.name for f in dataclasses.fields(cls)}
    return sizes - fields, fields, spec  # `heads` in f32[self.heads, D] is a field


def _unexpected(cls: Any, unknown: list[str]) -> str:
    sizes, _, _ = _sizes_and_fields(cls)
    names = ", ".join(f"{k}=..." for k in unknown)
    if all(k in sizes or k in _all_fields(parse_owner(cls)) for k in unknown):
        return (
            f"{cls.__name__}() got {names}: sizes and the fields of nested modules are taken "
            f"only when building from a key, {cls.__name__}(key, {names}). Given values, "
            f"pass the fields of {cls.__name__} ({', '.join(f.name for f in dataclasses.fields(cls))})."
        )
    return (
        f"{cls.__name__}() got an unexpected keyword argument {unknown[0]!r}. Its fields are "
        f"{', '.join(f.name for f in dataclasses.fields(cls))}."
    )


def unbuilt(cls: Any, obj: Any) -> None:
    """Refuse an object some of whose arrays were never made (constructed without them)."""
    left = [
        f.name for f in dataclasses.fields(cls)
        if isinstance(getattr(obj, f.name, None), (Initializer, _Required))
    ]  # fmt: skip
    if left:
        raise coded("EX302", TypeError(_not_given(cls, left)))


def build[C](cls: type[C], key: Any, config: Any = None, /, **given: Any) -> C:
    """Build ``cls`` from its annotations: ``expex.build(Stack, key, D=64, blocks=12)``."""
    if not dataclasses.is_dataclass(cls):
        raise coded("EX306", TypeError(f"expex.build: {getattr(cls, '__name__', cls)!r} is not an @expex.module class."))
    who = f"expex.build({cls.__name__}, key, ...)"
    if config is not None:
        given = {**_from_config(cls, config, who), **given}
    return _build_root(cls, key, given, who, None)


# ------------------------------------------------------------------ configs


class ConfigWarning(UserWarning):
    """A config entry that is ignored but looks like a misspelt size or field (``haeds`` for ``heads``)."""


def config_entries(config: Any) -> dict[str, Any] | None:
    """The entries of a config object as a dict, or None if ``config`` is not one."""
    import argparse
    import types
    from collections.abc import Mapping

    if isinstance(config, Mapping):
        return dict(config)
    if isinstance(config, type):
        if getattr(config, "__expex_struct__", False):
            return None
        out: dict[str, Any] = {}
        for base in reversed(config.__mro__[:-1]):  # not object's
            for name, v in vars(base).items():
                if name.startswith("_") or isinstance(v, (staticmethod, classmethod, property)) or inspect.isfunction(v):
                    continue
                out[name] = v
        if dataclasses.is_dataclass(config):  # fields with a default_factory are not class attributes
            for f in dataclasses.fields(config):
                if f.name not in out and f.default_factory is not dataclasses.MISSING:
                    out[f.name] = f.default_factory()
        return out
    if getattr(type(config), "__expex_struct__", False):
        return None
    if dataclasses.is_dataclass(config):
        return {f.name: getattr(config, f.name) for f in dataclasses.fields(config)}
    if isinstance(config, tuple) and hasattr(config, "_asdict"):
        return dict(getattr(config, "_asdict")())
    if isinstance(config, (argparse.Namespace, types.SimpleNamespace)):
        return dict(vars(config))
    for method in ("model_dump", "to_dict"):
        if callable(dump := getattr(config, method, None)):
            try:
                dumped = dump()
            except Exception:
                continue
            if isinstance(dumped, Mapping):
                return dict(dumped)
    return None


def _from_config(cls: Any, config: Any, who: str, also: set[str] = frozenset()) -> dict[str, Any]:  # type: ignore[assignment]
    """The entries of ``config`` that build ``cls``: its sizes and fields (``also``: more names to keep)."""
    entries = config_entries(config)
    if entries is None:
        raise coded("EX303", TypeError(
            f"{who}: expected a config (a dict, a dataclass, a NamedTuple, a class with the "
            f"settings as attributes, ...), got {describe(config)}."
        ))
    sizes, fields, _ = _sizes_and_fields(cls)
    known = sizes | fields | set(also)
    _misspelt(entries, known, who)
    return {k: v for k, v in entries.items() if k in known}


def _misspelt(entries: dict[str, Any], known: set[str], who: str) -> None:
    """Warn about ignored config entries named almost like a size or field (``haeds`` for ``heads``)."""
    import warnings

    for k in entries:
        if not isinstance(k, str) or k in known:
            continue
        near = _near(k, known)
        if near is not None and near not in entries:
            warnings.warn(
                f"{who}: the config's `{k}` is not a size or field, so it is ignored; did you mean "
                f"`{near}`?",
                ConfigWarning,
                stacklevel=_user_level(),
            )


def _user_level() -> int:
    """The ``stacklevel`` of the first caller outside expex (and its generated constructors)."""
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    frame: Any = sys._getframe(1)
    level = 1
    while frame is not None and (frame.f_code.co_filename.startswith(here) or frame.f_code.co_filename == "<string>"):
        frame, level = frame.f_back, level + 1
    return level


def _near(name: str, known: set[str]) -> str | None:
    """A name in ``known`` that ``name`` looks like a misspelling of, if any."""
    low = name.lower()
    for k in sorted(known):
        if k.lower() == low:
            return k
    if len(name) < 3:
        return None
    best: tuple[int, str] | None = None
    for k in sorted(known):
        if len(k) < 3:
            continue
        d = _distance(low, k.lower())
        if d <= (1 if max(len(name), len(k)) <= 5 else 2) and (best is None or d < best[0]):
            best = (d, k)
    return None if best is None else best[1]


def _distance(a: str, b: str) -> int:
    """Edit distance with swaps of neighbouring letters (optimal string alignment)."""
    if abs(len(a) - len(b)) > 2:
        return 3
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[-1]


def _config_slot(cls: Any, names: list[str], kw: dict[str, Any]) -> Any:
    """``Cls(key, cfg)``: the config given after the key, taken out of ``kw``; else ``_NOT_GIVEN``."""
    slot = names[1] if len(names) > 1 else names[0]
    v = kw.get(slot, _NOT_GIVEN)
    if v is _NOT_GIVEN or (entries := config_entries(v)) is None:
        return _NOT_GIVEN
    if _accepts(cls, slot, v):
        sizes, fields, _ = _sizes_and_fields(cls)
        if not set(entries) & (sizes | fields):
            return _NOT_GIVEN
    return kw.pop(slot)


def _entries(config: Any, who: str) -> dict[str, Any]:
    entries = config_entries(config)
    if entries is None:
        raise coded("EX705", TypeError(
            f"{who}: expected a config (a dict, a dataclass, a NamedTuple, a class with the "
            f"settings as attributes, ...) after the target, got {describe(config)}."
        ))
    return entries


def _list_fields(spec: Any) -> set[str]:
    """Names of the fields that are lists of modules, in a struct and the structs inside it."""
    out: set[str] = set()
    todo = [spec]
    while todo:
        s = todo.pop()
        if isinstance(s, (SeqSpec, TupleSpec, UnionSpec)):
            todo += [getattr(s, "elem", None)] if isinstance(s, SeqSpec) else list(getattr(s, "elems", getattr(s, "options", ())))
        elif isinstance(s, StructSpec):
            for name, f in s.fields.items():
                if isinstance(f, SeqSpec) and isinstance(f.elem, StructSpec):
                    out.add(name)
                todo.append(f)
    return out


def _defaults(spec: Any) -> dict[str, list[Any]]:
    """The defaults of the plain fields of a struct and the structs inside it, by field name."""
    out: dict[str, list[Any]] = {}
    seen: set[type] = set()
    todo = [spec]
    while todo:
        s = todo.pop()
        if isinstance(s, SeqSpec):
            todo.append(s.elem)
        elif isinstance(s, (TupleSpec, UnionSpec)):
            todo += list(getattr(s, "elems", getattr(s, "options", ())))
        elif isinstance(s, StructSpec) and s.cls not in seen:
            seen.add(s.cls)
            for f in dataclasses.fields(s.cls):
                sub = s.fields.get(f.name)
                if sub is not None and sub.leafy and not isinstance(sub, StaticSpec):
                    todo.append(sub)
                elif f.default is not dataclasses.MISSING and not isinstance(f.default, (Initializer, _Required)):
                    out.setdefault(f.name, []).append(f.default)
                else:
                    out.setdefault(f.name, []).append(_NOT_GIVEN)
    return out


def call_config(target: Any, config: Any, sizes: dict[str, Any], who: str) -> tuple[Any, dict[str, Any]]:
    """For ``expex.tools.cost(f, cfg, T=128)`` and ``expex.tools.diagram(f, cfg)``: the target and keywords to use."""
    if config is None:
        return target, sizes
    entries = _entries(config, who)
    t = unwrap(target)
    f = t.fn if isinstance(t, BoundFn) else t
    if not isinstance(f, Fn):
        return target, {**entries, **sizes}  # the tool says what it cannot inspect
    if f._lazy:
        f._resolve_owner()
    owner = getattr(f, "_owner_cls", None)
    first = next(iter(f.params), None) if owner is not None else None
    call = (set(f.params) | {n for n in f._declared if n.isidentifier()}) - {first}
    model: set[str] = set()
    takes = call | {"L"}
    if getattr(owner, "__expex_struct__", False):
        model_sizes, model_fields, spec = _sizes_and_fields(owner)
        model = model_sizes | model_fields
        if isinstance(t, BoundFn):
            takes = call - model
        else:
            takes |= model_sizes | _list_fields(spec)
            defaults = _defaults(spec)
            changed = sorted(
                k for k in entries
                if k in model_fields and k not in takes and k in defaults
                and any(d is _NOT_GIVEN or d != entries[k] for d in defaults[k])
            )  # fmt: skip
            if changed:
                import warnings

                try:
                    cls: Any = owner
                    built = jax.eval_shape(lambda: build(cls, jr.key(0), {k: v for k, v in entries.items() if k in model}))
                except Exception as e:
                    warnings.warn(
                        f"{who}: the config sets {', '.join(changed)}, fields that only a model "
                        f"has; building one from the config failed ({type(e).__name__}: {e}), so "
                        f"the class defaults are used.",
                        ConfigWarning,
                        stacklevel=_user_level(),
                    )
                else:
                    _misspelt(entries, takes | model, who)
                    return f.__get__(built), {**{k: v for k, v in entries.items() if k in call - model}, **sizes}
    _misspelt(entries, takes | model, who)
    return target, {**{k: v for k, v in entries.items() if k in takes}, **sizes}


def model_config(model: Any, config: Any, sizes: dict[str, Any], who: str) -> dict[str, Any]:
    """For ``expex.tools.summary(Cls, cfg, T=128)``: the keywords to use, keywords given overriding the config."""
    if config is None:
        return sizes
    entries = _entries(config, who)
    cls = model if isinstance(model, type) else type(model)
    call = unwrap(getattr(cls, "__call__", None))
    names: set[str] = set()
    if isinstance(call, Fn):
        if call._lazy:
            call._resolve_owner()
        names = (set(call.params) | {n for n in call._declared if n.isidentifier()}) - {next(iter(call.params), None)}
    try:
        model_sizes, model_fields, _ = _sizes_and_fields(cls)
    except Exception:
        model_sizes, model_fields = set(), set()
    takes = names | model_sizes | model_fields if isinstance(model, type) else names - model_sizes - model_fields
    _misspelt(entries, names | model_sizes | model_fields, who)
    return {**{k: v for k, v in entries.items() if k in takes}, **sizes}


def sizes_of(model: Any) -> dict[str, int]:
    """``model.sizes``: the sizes a model was built with, read from its arrays."""
    cls = type(model)
    spec = parse_owner(cls)
    env = Env()
    try:
        spec.match(model, "", env)
        if env.deferred:
            resolve(env)
    except Mismatch as m:
        raise coded("EX305", ShapeError(
            f"{cls.__name__}.sizes: `{m.path or cls.__name__}` is {describe(m.value)}, but is declared "
            f"{m.spec}.\n\n    {m.reason}"
        )) from None
    sizes, _, _ = _sizes_and_fields(cls)
    order = [p.__name__ for p in getattr(cls, "__type_params__", ())] + sorted(sizes)
    out = {
        n: int(env.dims[n]) for n in dict.fromkeys(order)
        if n in sizes and isinstance(env.dims.get(n), (int, np.integer))
    }  # fmt: skip
    _counts(model, out)
    return out


def _counts(obj: Any, out: dict[str, int]) -> None:
    """Lengths of lists of modules and int fields, by field name, in ``obj`` and the modules in it."""
    if not (dataclasses.is_dataclass(obj) and getattr(type(obj), "__expex_struct__", False)):
        return
    spec = parse_owner(type(obj))
    specs = getattr(spec, "fields", {})
    for f in dataclasses.fields(obj):
        v: Any = getattr(obj, f.name, None)
        s = specs.get(f.name)
        if isinstance(v, int) and not isinstance(v, bool) and (s is None or not s.leafy):
            out.setdefault(f.name, v)
        elif isinstance(s, SeqSpec) and isinstance(s.elem, StructSpec):
            seq: Any = getattr(obj, f.name)
            try:
                n = len(seq)  # a list, or Stacked rows
            except TypeError:
                continue
            out.setdefault(f.name, n)
            if n:
                _counts(seq[0], out)
        elif isinstance(v, (list, tuple)):
            for x in v:
                _counts(x, out)
        else:
            _counts(v, out)


class _SizesProperty:
    """``model.sizes``: see :func:`sizes_of`."""

    def __get__(self, obj: Any, owner: Any = None) -> Any:
        if obj is None:
            return self
        return sizes_of(obj)


_SIZES = _SizesProperty()


class _Ctx:
    """What error messages from building need: who was called, and how to call it."""

    __slots__ = ("who", "call")

    def __init__(self, who: str, call: str):
        self.who = who
        self.call = call  # e.g. "Stack(key, {})", filled with a keyword

    def example(self, kw: str) -> str:
        return self.call.format(kw)


def _star(path: str) -> str:
    """``blocks[3].w`` -> ``blocks[*].w``: the field of every element of a list of modules."""
    return re.sub(r"\[\d+\]", "[*]", path)


def _build_root(cls: Any, key: Any, given: dict[str, Any], who: str, into: Any) -> Any:
    if who.startswith("expex.build"):
        ctx = _Ctx(who, f"expex.build({cls.__name__}, key, {{}}, ...)")
    else:
        ctx = _Ctx(who, f"{cls.__name__}(key, {{}}, ...)")
    if not is_key(key):
        raise coded("EX303", TypeError(f"{who}: the key must be a PRNG key such as jax.random.key(0), got {describe(key)}."))
    sizes, fields, spec = _sizes_and_fields(cls)
    unknown = sorted(set(given) - sizes - fields)
    if unknown:
        raise coded("EX303", TypeError(
            f"{who} got {', '.join(f'{k}=...' for k in unknown)}: not a size "
            f"({', '.join(sorted(sizes)) or 'none'}) or a field ({', '.join(sorted(fields))}) of "
            f"{cls.__name__} or of the modules in it."
        ))
    env = Env()
    for n in sizes & set(given):
        env.dims[n] = int(given[n])
        env.origin[n] = f"{n}={given[n]} passed to {who}"
    rest = {k: v for k, v in given.items() if k not in sizes}
    obj = _build(cls, spec, key, env, rest, "", ctx, into)
    try:  # the whole object against its annotations, sizes shared
        spec.match(obj, "", env)
        if env.deferred:
            resolve(env)
    except Mismatch as m:
        raise coded("EX305", ShapeError(
            f"{who}: `{m.path or cls.__name__}` is {describe(m.value)}, but is declared "
            f"{m.spec}.\n\n    {m.reason}"
        )) from None
    return obj


def _build(
    cls: Any, spec: Any, key: Any, env: Env, given: dict[str, Any], path: str, ctx: _Ctx, into: Any = None
) -> Any:
    fields = dataclasses.fields(cls)
    fields_here = {f.name for f in fields}
    specs: dict[str, Spec] = getattr(spec, "fields", {})
    obj = object.__new__(cls) if into is None else into
    values: dict[str, Any] = {}
    # plain fields first: their int values may be sizes of the arrays (f32[heads, D])
    for f in fields:
        s = specs.get(f.name)
        if f.name in given and not (isinstance(s, SeqSpec) and isinstance(given[f.name], int)):
            values[f.name] = given[f.name]
            if s is not None and s.leafy:
                try:
                    s.match(given[f.name], join(path, f.name), env)  # binds sizes from it
                except Mismatch as m:
                    raise coded("EX305", ShapeError(
                        f"{ctx.who}: `{m.path}` is {describe(m.value)}, but is declared "
                        f"{m.spec}.\n\n    {m.reason}"
                    )) from None
        elif isinstance(s, SizeSpec) and s.name in env.dims:
            values[f.name] = int(env.dims[s.name])  # `heads: H`, built with H=4
        elif s is None or not s.leafy or isinstance(s, StaticSpec):
            values[f.name] = _plain(f, join(path, f.name), ctx)
            if isinstance(s, SizeSpec) and isinstance(values[f.name], int):
                env.dims[s.name] = values[f.name]
                env.origin[s.name] = f"`{join(path, f.name)}`"
        if f.name in values and isinstance(values[f.name], (int, np.integer)) and not isinstance(values[f.name], bool):
            env.dims.setdefault(f.name, int(values[f.name]))
    keys = jr.split(key, max(len(fields), 1))
    for k, f in zip(keys, fields):
        if f.name not in values:
            deeper = {n: v for n, v in given.items() if n not in fields_here}
            values[f.name] = _make(specs[f.name], f, k, env, given.get(f.name), join(path, f.name), deeper, ctx)
    for name, v in values.items():
        object.__setattr__(obj, name, v)
    return obj


def _all_fields(spec: Any) -> set[str]:
    """Field names of a struct and of every struct inside it."""
    out: set[str] = set()
    todo = [spec]
    while todo:
        s = todo.pop()
        if isinstance(s, SeqSpec):
            todo.append(s.elem)
        elif isinstance(s, TupleSpec):
            todo += list(s.elems)
        elif isinstance(s, UnionSpec):
            todo += list(s.options)
        elif isinstance(s, StructSpec):
            out |= set(s.fields)
            todo += list(s.fields.values())
    return out


def _plain(f: Any, path: str, ctx: _Ctx) -> Any:
    if f.default is not dataclasses.MISSING and not isinstance(f.default, (Initializer, _Required)):
        return f.default
    if f.default_factory is not dataclasses.MISSING:
        return f.default_factory()
    raise coded("EX302", TypeError(
        f"{ctx.who} needs {f.name}: `{_star(path)}` has no default. Pass it by name, "
        f"e.g. {ctx.example(f'{f.name}=...')}."
    ))


def _make(
    spec: Spec, f: Any, key: Any, env: Env, count: Any, path: str, deeper: dict[str, Any], ctx: _Ctx
) -> Any:
    """Build one field. ``deeper``: the settings given, for nested structs."""
    if isinstance(spec, UnionSpec):  # `X | None`: None unless there is a way to build X
        if f.default is None:
            return None
        spec = next(s for s in spec.options if not isinstance(s, NoneSpec))
    if isinstance(spec, (ArraySpec, KeySpec)):
        how = f.default if isinstance(f.default, Initializer) else None
        if how is None:
            raise coded("EX304", TypeError(
                f"{ctx.who} cannot build `{_star(path)}`: {spec} has no initializer. Give the "
                f"field a default (a JAX initializer such as jax.nn.initializers.normal(), or a "
                f"number), or pass it by name, e.g. {ctx.example(f'{f.name}=...')}."
            ))
        if isinstance(spec, KeySpec):
            return jr.split(key, _shape(spec.dims, env, path, spec, ctx)) if spec.dims else key
        dtype = spec.dtype.dtype if spec.dtype.dtype is not None else spec.dtype.example
        return how(key, _shape(spec.dims, env, path, spec, ctx), dtype)
    if isinstance(spec, StructSpec):
        return _build(spec.cls, spec, key, env, deeper, path, ctx)
    if isinstance(spec, SeqSpec) and isinstance(spec.elem, StructSpec):
        if not isinstance(count, int) or isinstance(count, bool):
            raise coded("EX302", TypeError(
                f"{ctx.who} needs {f.name}: the length of the list `{_star(path)}` of "
                f"{spec.elem}. Pass it by name, e.g. {ctx.example(f'{f.name}=4')}."
            ))
        items = [
            _build(spec.elem.cls, spec.elem, k, env, deeper, f"{path}[{i}]", ctx)
            for i, k in enumerate(jr.split(key, count))
        ]  # fmt: skip
        return items if spec.kind is list else tuple(items)
    if isinstance(spec, TupleSpec) and spec.elems and all(isinstance(s, StructSpec) for s in spec.elems):
        ks = jr.split(key, len(spec.elems))
        return tuple(
            _build(s.cls, s, k, env, deeper, f"{path}[{i}]", ctx)  # type: ignore[attr-defined]
            for i, (s, k) in enumerate(zip(spec.elems, ks))
        )
    raise coded("EX304", TypeError(
        f"{ctx.who} cannot build `{_star(path)}` ({spec}) from its annotation. Pass it by name, "
        f"e.g. {ctx.example(f'{f.name}=...')}."
    ))


def _shape(dims: tuple[Any, ...], env: Env, path: str, spec: Any, ctx: _Ctx) -> tuple[int, ...]:
    out = []
    for d in dims:
        if isinstance(d, DConst):
            out.append(d.value)
        elif isinstance(d, DName) and d.name in env.dims:
            out.append(int(env.dims[d.name]))
        elif isinstance(d, DExpr) and d.expr.names <= env.dims.keys():
            out.append(int(d.expr(env.dims)))
        else:
            if isinstance(d, DName):
                names = [d.name]
            else:
                names = sorted(set(getattr(getattr(d, "expr", None), "names", ())) - env.dims.keys())
            what = ", ".join(names) or str(d)
            raise coded("EX301", TypeError(
                f"{ctx.who} needs {what}: the size of `{_star(path)}` ({spec}). Pass it by "
                f"name, e.g. {ctx.example(f'{names[0] if names else what}=64')}."
            ))
    return tuple(out)
