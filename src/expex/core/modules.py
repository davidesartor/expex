"""``expex.Struct``: a typed, immutable record; ``expex.Module``: one built from a key, with parameters."""

import copy
import dataclasses
import difflib
import functools
import inspect
import os
import re
import warnings
from typing import TYPE_CHECKING, Any, Callable, Self, dataclass_transform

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
from . import precision, show
from .jax_private import ArrayImpl as _ArrayImpl
from .decorators import CompiledMethod, fn
from .function import BoundFn, Fn, unwrap

MISSING: Any = dataclasses.MISSING

_SKIP = {"__init__", "__post_init__", "__repr__", "__eq__", "__hash__", "__init_subclass__"}


@dataclass_transform(frozen_default=True)
class Struct:
    """A typed, immutable record that JAX can trace: fields are given, methods are checked.

    ``class X(expex.Struct, compute_dtype=jnp.bfloat16)`` is mixed precision for the
    methods defined in the class that do not set their own
    (``@expex.fn(compute_dtype=...)``), and on a subclass for the inherited ones:
    see ``@expex.fn``. Modules called from them compute in the same dtype unless they set another.
    """

    if TYPE_CHECKING:  # set on each subclass, where a field of the same name wins

        @property
        def sizes(self) -> dict[str, int]: ...
        def replace(self, **changes: Any) -> Self: ...

    def __init_subclass__(cls, *, compute_dtype: Any = None, _root: bool = False, **rest: Any) -> None:
        super().__init_subclass__(**rest)
        if not _root:
            _decorate(precision.dtype_of(compute_dtype, "compute_dtype"), issubclass(cls, Module), sym.caller_locals())(cls)


class Module(Struct, _root=True):
    """A struct with parameters: ``Cls(key, D=64)`` builds its arrays from their annotations."""

    if TYPE_CHECKING:  # set on each subclass that has a ``__call__``

        def vectorize(self, *args: Any, **kwargs: Any) -> Any: ...


def _decorate(compute: Any, is_module: bool, localns: dict[str, Any]) -> Callable[[Any], Any]:
    def build(cls: Any) -> Any:
        sym.fixed_params(cls)  # class Board[Rows: Literal[6]]: a default or bound that is not a size raises here
        own = vars(cls).get("__init__")  # dataclass() keeps a hand-written __init__
        custom_init = own is not None and not getattr(own, "__expex_generated__", False)
        own_repr = vars(cls).get("__repr__")
        if localns:
            cls.__expex_localns__ = localns
        params = vars(cls).get("__dataclass_params__")  # not a parent's
        if params is None or not params.frozen:
            if is_module:
                _mark(cls)  # array defaults are initializers
            cls = dataclasses.dataclass(frozen=True, repr=False)(cls)
        anns = _class_annotations(cls)
        fields = {f.name: static_type(anns.get(f.name, Any)) for f in dataclasses.fields(cls)}
        _register(cls, tuple(n for n, s in fields.items() if not s), tuple(n for n, s in fields.items() if s))
        if custom_init:
            _wrap_init(cls)

        for name, value in list(vars(cls).items()):
            if name in _SKIP or name in fields or (name.startswith("__") and name != "__call__"):
                continue
            wrapper = None
            if isinstance(value, (staticmethod, classmethod)):
                wrapper, value = type(value), value.__func__
            inner = unwrap(value)
            jitted = inner is not value and isinstance(inner, Fn)  # e.g. @jax.jit over @expex.fn
            if not jitted and inspect.isfunction(getattr(value, "__wrapped__", None)) and hasattr(value, "lower"):
                raise coded("EX306", TypeError(
                    f"{cls.__name__}.{name} is jitted but not checked. Put @expex.fn under "
                    f"@jax.jit:\n\n    @jax.jit\n    @expex.fn\n    def {name}(self, ...): ..."
                ))
            if not jitted and not inspect.isfunction(value) and not isinstance(value, Fn):
                continue
            method = inner if jitted else value if isinstance(value, Fn) else fn(value)
            method.__set_name__(cls, name)
            if compute is not None and method.compute_dtype is None:
                precision.install(method, compute)
            if not jitted:
                setattr(cls, name, wrapper(method) if wrapper else method)
            elif hasattr(value, "vectorize") and wrapper is None:  # a compiled Fn: bind .vectorize too
                setattr(cls, name, CompiledMethod(value))
        if compute is not None:
            _inherit_compute(cls, compute)

        if is_module and isinstance(unwrap(getattr(cls, "__call__", None)), Fn) and "vectorize" not in vars(cls):
            cls.vectorize = _vectorize
        for name, value in [("sizes", property(sizes_of)), ("replace", _replace),
                            ("_repr_html_", _shown("html_")), ("__treescope_repr__", _shown("treescope_repr"))]:  # fmt: skip
            if name not in fields and name not in vars(cls) and not (name == "sizes" and hasattr(cls, name)):
                setattr(cls, name, value)
        if own_repr is None or hasattr(own_repr, "__wrapped__"):  # not written by hand (the dataclass's is wrapped)
            cls.__repr__ = _shown("text")  # print(model): its sizes, then one line per field
        cls.__expex_struct__ = True
        cls.__expex_module__ = is_module
        cls.__expex_compute__ = compute
        cls.__expex_where__ = _invariants(cls)
        if is_module and not custom_init and not getattr(vars(cls).get("__init__"), "__expex_generated__", False):
            _constructor(cls)  # last: it reads the annotations of the finished class
        return cls

    return build


def _vectorize(self: Any, *args: Any, **kwargs: Any) -> Any:
    """Call the module on inputs with extra leading batch axes."""
    return unwrap(type(self).__call__).__get__(self).vectorize(*args, **kwargs)


def _replace(self: Any, **changes: Any) -> Any:
    """A copy with some fields changed (``__init__`` is not called)."""
    return rebuild(self, **changes)


def _shown(name: str) -> Callable[..., Any]:
    """A method that shows the struct with ``tools/display.py``'s ``name`` (``show.view``), imported when first shown."""

    def method(self: Any, *args: Any) -> Any:
        return show.view(name)(self, *args)

    return method


def _inherit_compute(cls: Any, compute: Any) -> None:
    """``class Model16(Model, compute_dtype=...)``: its inherited methods compute in it too."""
    for base in cls.__mro__[1:]:
        for name, value in vars(base).items() if getattr(base, "__expex_struct__", False) else ():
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

    keys = [GetAttrKey(n) for n in data]

    def flatten(obj: Any) -> Any:
        out = tuple(getattr(obj, n) for n in meta)
        for n, v in zip(meta, out):
            if type(v) not in _ATOMS and any(isinstance(x, Tracer) for x in jax.tree.leaves(v)):
                raise coded("EX202", StageError(
                    f"{cls.__name__}.{n} is a static field (its annotation is a plain Python "
                    f"type), but it holds a traced value. Pass a Python value, or annotate "
                    f"the field with a dtype (f32, i32, ...) to make it an array."
                ))
        return [getattr(obj, n) for n in data], out

    def unflatten(aux: tuple[Any, ...], children: Any) -> Any:
        obj = object.__new__(cls)
        for n, v in zip(data, children):
            object.__setattr__(obj, n, v)
        for n, v in zip(meta, aux):
            object.__setattr__(obj, n, v)
        return obj

    def flatten_with_keys(obj: Any) -> Any:
        children, aux = flatten(obj)
        return list(zip(keys, children)), aux

    jax.tree_util.register_pytree_with_keys(cls, flatten_with_keys, unflatten, flatten)


_ATOMS = {int, float, bool, str, type(None)}  # static values that cannot hold a traced value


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
            if f.name not in self.__dict__:
                if (v := _default(f)) is MISSING:
                    missing.append(f.name)
                object.__setattr__(self, f.name, v)
        if missing:
            raise coded("EX302", TypeError(f"{cls.__name__}.__init__ did not set {', '.join(missing)}"))
        from .function import config

        if config.checked:
            _check(parse_owner(cls), self, f"{cls.__name__}()")

    def __setattr__(self: Any, name: str, value: Any) -> None:
        if self.__dict__.get("__expex_building__"):
            object.__setattr__(self, name, value)
        else:
            frozen_setattr(self, name, value)

    cls.__init__ = __init__
    cls.__setattr__ = __setattr__


def _check(spec: Spec, obj: Any, who: str, env: Env | None = None, code: str = "EX305") -> Env:
    """Match ``obj`` against ``spec`` (deferred sizes too); a mismatch is a ShapeError from ``who``."""
    env = Env() if env is None else env
    try:
        spec.match(obj, "", env)
        if env.deferred:
            resolve(env)
    except Mismatch as m:
        raise _mismatch(code, who, m, type(obj).__name__) from None
    return env


def _mismatch(code: str, who: str, m: Mismatch, root: str) -> Exception:
    if isinstance(m.spec, StructSpec) and isinstance(m.value, m.spec.cls):  # an invariant
        return coded(code, ShapeError(f"{who}: at `{m.path or root}`, {m.reason}"))
    return coded(code, ShapeError(
        f"{who}: `{m.path or root}` is {describe(m.value)}, but is declared {m.spec}.\n\n    {m.reason}"
    ))


# ------------------------------------------------------------------ building


class Initializer:
    """How to make an array field: the default it was given in the class (a function, or a number).

    :data:`REQUIRED` is the default of a field without one that comes after a
    field with one (dataclasses need a default there): never built, never left in place.
    """

    __slots__ = ("make",)

    def __init__(self, make: Any):
        self.make = make

    def __repr__(self) -> str:
        return "<required>" if self.make is None else f"<initializer {getattr(self.make, '__name__', self.make)!r}>"


REQUIRED = Initializer(None)


def _mark(cls: Any) -> None:
    """Turn the defaults of array fields into :class:`Initializer`\\ s (before ``dataclass``)."""
    anns = _class_annotations(cls)
    seen_default = False
    for name in sym.texts(cls):  # names in order; the values may not evaluate (f32[2 * E, D])
        default = vars(cls).get(name, MISSING)
        if default is MISSING:
            if seen_default:
                setattr(cls, name, REQUIRED)
            continue
        seen_default = True
        if callable(default) or (isinstance(default, (int, float)) and not isinstance(default, bool)):
            try:
                if isinstance(parse(anns.get(name)), ArraySpec):
                    setattr(cls, name, Initializer(default))
            except Exception:
                pass


def _default(f: Any) -> Any:
    """A field's default value; ``MISSING`` if it has none (or an initializer)."""
    if f.default_factory is not MISSING:
        return f.default_factory()
    return MISSING if isinstance(f.default, Initializer) else f.default


_NOT_GIVEN = MISSING  # a parameter of the generated constructor that was not given
_U32 = np.dtype("uint32")
#: Types whose values are never keys: the first argument of a constructor is not looked at closer.
_PLAIN: set[type] = {list, tuple, dict, int, float, bool, str, type(None)}


def is_key(x: Any) -> bool:
    """A single PRNG key: a typed key (``jr.key``) or a raw ``uint32[2]`` (``jr.PRNGKey``)."""
    dtype = getattr(x, "dtype", None)
    try:
        if isinstance(dtype, np.dtype):
            return dtype == _U32 and tuple(x.shape) == (2,)
        return dtype is not None and bool(jnp.issubdtype(dtype, jax.dtypes.prng_key)) and tuple(x.shape) == ()
    except TypeError:
        return False


def _field_spec(cls: Any, name: str) -> Any:
    spec = parse_owner(cls)
    return spec.fields.get(name) if isinstance(spec, StructSpec) else None


def _accepts(cls: Any, name: str, value: Any) -> bool:
    """Does the annotation of field ``name`` accept ``value`` (a key given first)?"""
    try:
        _field_spec(cls, name).match(value, name, Env())
    except Exception:
        return False
    return True


def _constructor(cls: Any) -> None:
    """``Cls(key, D=16, blocks=4)`` builds from the annotations; ``Cls(w, b)`` takes values."""
    fields = dataclasses.fields(cls)  # all of them, by position or name (kw_only and init=False too)
    names = [f.name for f in fields]
    post_init = getattr(cls, "__post_init__", None)
    try:
        sizes, nested, _ = _sizes_and_fields(cls)
        settings = sorted((sizes | nested) - set(names))
    except Exception:  # annotations not resolvable yet (a forward reference): no sizes by name
        settings = []
    build = _buildable(cls, fields)
    if not fields or (not build and not settings and not any(f.default is REQUIRED for f in fields)):
        cls.__init__.__expex_generated__ = True  # the dataclass's own, at its speed
        return
    accepts: dict[bool, bool] = {}  # does the first field take a (typed / raw) key as its value?

    def keyed(x: Any) -> bool:
        """Is ``x``, given first, a key that means "build" rather than the first field?"""
        if not is_key(x):
            if getattr(x, "dtype", None) is None and not isinstance(x, (jax.Array, np.ndarray)):
                _PLAIN.add(type(x))  # e.g. a struct: never a key, not looked at again
            return False
        typed = not isinstance(x.dtype, np.dtype)
        if typed not in accepts:
            accepts[typed] = _accepts(cls, names[0], x)
        return not accepts[typed]

    def slow(self: Any, values: tuple[Any, ...], kw: dict[str, Any]) -> None:
        """``values``: the fields in order (``_NOT_GIVEN`` where not given); ``kw``: the rest."""
        kw = {k: v for k, v in kw.items() if v is not _NOT_GIVEN}
        if values[0] is not _NOT_GIVEN and keyed(values[0]):  # a field after the key, by name or position
            kw.update({n: v for n, v in zip(names[1:], values[1:]) if v is not _NOT_GIVEN})
            _build_root(cls, values[0], kw, f"{cls.__name__}(key, ...)", _config_slot(cls, names, kw), self)
            return
        given = {n: v for n, v in zip(names, values) if v is not _NOT_GIVEN}
        if unknown := [k for k in kw if k not in names]:  # sizes, or fields of nested modules
            shown = ", ".join(f"{k}=..." for k in unknown)
            raise coded("EX303", TypeError(
                f"{cls.__name__}() got {shown}: sizes and the fields of nested modules are taken "
                f"only when building from a key, {cls.__name__}(key, {shown}). Given values, "
                f"pass the fields of {cls.__name__} ({', '.join(names)})."
            ))
        if k := next((k for k in kw if k in given), None):
            raise coded("EX303", TypeError(f"{cls.__name__}() got two values for field `{k}`."))
        given |= kw
        for f in fields:
            if f.name not in given and (v := _default(f)) is not MISSING:
                given[f.name] = v
        if missing := [n for n in names if n not in given]:
            raise coded("EX302", TypeError(_not_given(cls, missing)))
        for n in names:
            object.__setattr__(self, n, given[n])
        if post_init is not None:
            post_init(self)

    cls.__init__ = _generate(cls, fields, slow, keyed, settings, build, post_init)


def _expected(cls: Any, name: str) -> Any:
    """The class a value of field ``name`` has, if its annotation says (and it is not an array)."""
    try:
        s = _field_spec(cls, name)
    except Exception:  # an annotation that does not parse: its methods say so when called
        return None
    if isinstance(s, (SeqSpec, StructSpec, TupleSpec, DictSpec)):
        return getattr(s, "kind", None) or getattr(s, "cls", None) or (tuple if isinstance(s, TupleSpec) else dict)
    return None  # matches nothing given


def _unbuilt_default(f: Any) -> bool:
    """A field the constructor cannot fill in by itself."""
    return f.default_factory is MISSING and (f.default is MISSING or isinstance(f.default, Initializer))


def _buildable(cls: Any, fields: Any) -> bool:
    """Can a key given first build anything: an array with an initializer, or a nested module?"""
    anns = _class_annotations(cls)
    for f in fields:
        if isinstance(f.default, Initializer) and f.default is not REQUIRED:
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


def _generate(cls: Any, fields: Any, slow: Any, keyed: Any, settings: list[str], build: bool, post_init: Any) -> Any:
    """The constructor's code (see :func:`_constructor`), compiled."""
    names = [f.name for f in fields]
    ns: dict[str, Any] = {
        "_expex_N": _NOT_GIVEN, "_expex_slow": slow, "_expex_keyed": keyed, "_expex_post": post_init,
        "_expex_set": object.__setattr__, "_expex_U32": _U32, "_expex_Array": _ArrayImpl,
        "_expex_plain": _PLAIN, "_expex_expected": _expected(cls, names[0]),
    }  # fmt: skip
    first = "_expex_0" if build else names[0]
    extra = ([names[0]] if build else []) + settings
    values = "(" + "".join(f"{n}, " for n in [first, *names[1:]]) + ")"
    out = f"return _expex_slow(_expex_self, {values}, {{{', '.join(f'{n!r}: {n}' for n in extra)}}})"

    def fill(f: Any, var: str) -> str:
        if _unbuilt_default(f):
            return out
        ns[f"_expex_D_{f.name}"] = f.default_factory if f.default_factory is not MISSING else f.default
        return f"{var} = _expex_D_{f.name}" + ("()" if f.default_factory is not MISSING else "")

    params = [f"{first}=_expex_N"] + (["/"] if build else []) + [f"{n}=_expex_N" for n in names[1:]]
    params += (["*"] if extra and not build else []) + [f"{n}=_expex_N" for n in extra]
    lines = [f"def __init__(_expex_self, {', '.join(params)}):"]
    if settings:  # sizes or nested fields: building (or a mistake)
        lines += [f"    if {' or '.join(f'{n} is not _expex_N' for n in settings)}:", f"        {out}"]
    if build:
        lines += [
            "    if _expex_0 is _expex_N:",
            f"        _expex_0 = {names[0]}",  # the first field by name
            "        if _expex_0 is _expex_N:",
            f"            {fill(fields[0], '_expex_0')}",
            f"    elif {names[0]} is not _expex_N:",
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
    lines += [f"    _expex_set(_expex_self, {n!r}, {v})" for n, v in zip(names, [first, *names[1:]])]
    lines += ["    _expex_post(_expex_self)"] if post_init else []
    exec("\n".join(lines), ns)
    init = ns["__init__"]
    init.__qualname__, init.__module__ = f"{cls.__qualname__}.__init__", cls.__module__
    init.__doc__ = (
        f"{cls.__name__}(<field values>), or {cls.__name__}(key, <sizes and fields by name>) "
        f"to build the arrays from their annotations."
    )
    init.__expex_generated__ = True
    P = inspect.Parameter
    shown = [P("self", P.POSITIONAL_OR_KEYWORD)]
    shown += [P(f.name, P.POSITIONAL_OR_KEYWORD, default=P.empty if f.default_factory is not MISSING
                or _unbuilt_default(f) else f.default) for f in fields]  # fmt: skip
    try:
        init.__signature__ = inspect.Signature(shown + ([P("sizes", P.VAR_KEYWORD)] if settings else []))
    except ValueError:  # a default before a field without one (REQUIRED): show the code's own
        pass
    return init


def _not_given(cls: Any, missing: list[str]) -> str:
    generated = getattr(cls.__init__, "__expex_generated__", False)
    how = f"{cls.__name__}(key, <sizes>)" if generated else f"expex.build({cls.__name__}, key, <sizes>)"
    return (
        f"{cls.__name__}(): {', '.join(missing)} not given. Pass them, or build every "
        f"array from its annotation with {how}."
    )


def _sizes_and_fields(cls: Any) -> tuple[set[str], set[str], Spec]:
    """The sizes a class (and the modules in it) uses, and the field names, nested ones too."""
    spec = parse_owner(cls)
    named: set[str] = set()
    spec.names(named)  # sizes in the annotations, Dim classes included
    fixed = sym.fixed_params(cls)  # class Board[Rows: Literal[6]]: Rows is not given, like a Dim class
    sizes = {p.__name__ for p in getattr(cls, "__type_params__", ()) if p.__name__ not in fixed}
    sizes |= {n for n in named if not n.startswith("*") and "." not in n}
    fields = _all_fields(spec) | {f.name for f in dataclasses.fields(cls)}
    return sizes - fields, fields, spec  # `heads` in f32[self.heads, D] is a field


def build[C](cls: type[C], key: Any, config: Any = None, /, **given: Any) -> C:
    """Build ``cls`` from its annotations: ``expex.build(Stack, key, D=64, blocks=12)``."""
    if not dataclasses.is_dataclass(cls):
        raise coded("EX306", TypeError(f"expex.build: {getattr(cls, '__name__', cls)!r} is not an expex.Module class."))
    return _build_root(cls, key, given, f"expex.build({cls.__name__}, key, ...)", config)


def _build_root(cls: Any, key: Any, given: dict[str, Any], who: str, config: Any = None, into: Any = None) -> Any:
    """Build ``cls`` (into ``into``, from the constructor) from ``key``, the keywords and ``config``."""
    if not is_key(key):
        raise coded("EX303", TypeError(f"{who}: the key must be a PRNG key such as jax.random.key(0), got {describe(key)}."))
    sizes, fields, spec = _sizes_and_fields(cls)
    if config is not None:
        given = {**_from_config(config, sizes | fields, who), **given}  # keywords override the config
    if unknown := sorted(set(given) - sizes - fields):
        raise coded("EX303", TypeError(
            f"{who} got {', '.join(f'{k}=...' for k in unknown)}: not a size "
            f"({', '.join(sorted(sizes)) or 'none'}) or a field ({', '.join(sorted(fields))}) of "
            f"{cls.__name__} or of the modules in it."
        ))
    env = Env()
    for n in sizes & set(given):
        env.dims[n] = int(given[n])
        env.origin[n] = f"{n}={given[n]} passed to {who}"
    obj = _build(cls, spec, key, env, {k: v for k, v in given.items() if k not in sizes}, "", who, into)
    _check(spec, obj, who, env)  # the whole object against its annotations, sizes shared
    return obj


def _star(path: str) -> str:
    """``blocks[3].w`` -> ``blocks[*].w``: the field of every element of a list of modules."""
    return re.sub(r"\[\d+\]", "[*]", path)


def _eg(who: str, kw: str) -> str:
    """``Stack(key, ...)`` -> ``Stack(key, D=64, ...)``: how to call ``who`` with ``kw``."""
    return who.replace("...", f"{kw}, ...")


def _build(cls: Any, spec: Any, key: Any, env: Env, given: dict[str, Any], path: str, who: str, into: Any = None) -> Any:
    fields = dataclasses.fields(cls)
    specs: dict[str, Spec] = getattr(spec, "fields", {})
    values: dict[str, Any] = {}
    # plain fields first: their int values may be sizes of the arrays (f32[heads, D])
    for f in fields:
        s, here = specs.get(f.name), join(path, f.name)
        if f.name in given and not (isinstance(s, SeqSpec) and isinstance(given[f.name], int)):
            values[f.name] = given[f.name]
            if s is not None and s.leafy:
                try:
                    s.match(given[f.name], here, env)  # binds sizes from it
                except Mismatch as m:
                    raise _mismatch("EX305", who, m, cls.__name__) from None
        elif isinstance(s, SizeSpec) and s.name in env.dims:
            values[f.name] = int(env.dims[s.name])  # `heads: H`, built with H=4
        elif s is None or not s.leafy or isinstance(s, StaticSpec):
            values[f.name] = _default(f)
            if values[f.name] is MISSING:
                raise coded("EX302", TypeError(
                    f"{who} needs {f.name}: `{_star(here)}` has no default. Pass it by name, e.g. {_eg(who, f'{f.name}=...')}."
                ))
            if isinstance(s, SizeSpec) and isinstance(values[f.name], int):
                env.dims[s.name] = values[f.name]
                env.origin[s.name] = f"`{here}`"
        v = values.get(f.name)
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            env.dims.setdefault(f.name, int(v))
    deeper = {n: v for n, v in given.items() if n not in {f.name for f in fields}}
    for k, f in zip(jr.split(key, max(len(fields), 1)), fields):
        if f.name not in values:
            values[f.name] = _make(specs[f.name], f, k, env, given.get(f.name), join(path, f.name), deeper, who)
    obj = object.__new__(cls) if into is None else into
    for name, v in values.items():
        object.__setattr__(obj, name, v)
    return obj


def _make(spec: Spec, f: Any, key: Any, env: Env, count: Any, path: str, deeper: dict[str, Any], who: str) -> Any:
    """Build one field. ``deeper``: the settings given, for nested structs."""
    if isinstance(spec, UnionSpec):  # `X | None`: None unless there is a way to build X
        if f.default is None:
            return None
        spec = next(s for s in spec.options if not isinstance(s, NoneSpec))
    if isinstance(spec, ArraySpec):
        how = getattr(f.default, "make", None)
        if not isinstance(f.default, Initializer) or how is None:
            raise coded("EX304", TypeError(
                f"{who} cannot build `{_star(path)}`: {spec} has no initializer. Give the "
                f"field a default (a JAX initializer such as jax.nn.initializers.normal(), or a "
                f"number), or pass it by name, e.g. {_eg(who, f'{f.name}=...')}."
            ))
        shape = _shape(spec.dims, env, path, spec, who)
        dtype = spec.dtype.dtype if spec.dtype.dtype is not None else spec.dtype.example
        return how(key, shape, dtype) if callable(how) else jnp.full(shape, how, dtype)
    if isinstance(spec, StructSpec):
        return _build(spec.cls, spec, key, env, deeper, path, who)
    if isinstance(spec, SeqSpec) and isinstance(spec.elem, StructSpec):
        if not isinstance(count, int) or isinstance(count, bool):
            raise coded("EX302", TypeError(
                f"{who} needs {f.name}: the length of the list `{_star(path)}` of "
                f"{spec.elem}. Pass it by name, e.g. {_eg(who, f'{f.name}=4')}."
            ))
        elems: list[Any] = [spec.elem] * count
    elif isinstance(spec, TupleSpec) and spec.elems and all(isinstance(s, StructSpec) for s in spec.elems):
        elems = list(spec.elems)
    else:
        raise coded("EX304", TypeError(
            f"{who} cannot build `{_star(path)}` ({spec}) from its annotation. Pass it by name, "
            f"e.g. {_eg(who, f'{f.name}=...')}."
        ))
    items = [_build(s.cls, s, k, env, deeper, f"{path}[{i}]", who) for i, (s, k) in enumerate(zip(elems, jr.split(key, len(elems))))]  # type: ignore[attr-defined]
    return items if getattr(spec, "kind", tuple) is list else tuple(items)


def _shape(dims: tuple[Any, ...], env: Env, path: str, spec: Any, who: str) -> tuple[int, ...]:
    out = []
    for d in dims:
        if isinstance(d, DConst):
            out.append(d.value)
        elif isinstance(d, DName) and d.name in env.dims:
            out.append(int(env.dims[d.name]))
        elif isinstance(d, DExpr) and d.expr.names <= env.dims.keys():
            out.append(int(d.expr(env.dims)))
        else:
            names = [d.name] if isinstance(d, DName) else sorted(set(getattr(getattr(d, "expr", None), "names", ())) - env.dims.keys())
            what = ", ".join(names) or str(d)
            raise coded("EX301", TypeError(
                f"{who} needs {what}: the size of `{_star(path)}` ({spec}). Pass it by "
                f"name, e.g. {_eg(who, f'{names[0] if names else what}=64')}."
            ))
    return tuple(out)


def _structs(spec: Any) -> list[StructSpec]:
    """The struct specs in ``spec``: itself, and those in its fields, lists, tuples and unions (each class once)."""
    out: list[StructSpec] = []
    todo: list[Any] = [spec]
    while todo:
        s = todo.pop()
        if isinstance(s, StructSpec):
            if all(s.cls is not o.cls for o in out):
                out.append(s)
                todo += s.fields.values()
        elif isinstance(s, (SeqSpec, TupleSpec, UnionSpec)):
            todo += [s.elem] if isinstance(s, SeqSpec) else list(getattr(s, "elems", getattr(s, "options", ())))
    return out


def _all_fields(spec: Any) -> set[str]:
    """Field names of a struct and of every struct inside it."""
    return {n for s in _structs(spec) for n in s.fields}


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
    if getattr(config, "__expex_struct__", False):
        return None
    if isinstance(config, type):
        out = {name: v for base in reversed(config.__mro__[:-1]) for name, v in vars(base).items()
               if not name.startswith("_") and not isinstance(v, (staticmethod, classmethod, property))
               and not inspect.isfunction(v)}  # fmt: skip
        return out
    if dataclasses.is_dataclass(config):
        return {f.name: getattr(config, f.name) for f in dataclasses.fields(config)}
    if isinstance(config, tuple) and hasattr(config, "_asdict"):
        return dict(getattr(config, "_asdict")())
    if isinstance(config, (argparse.Namespace, types.SimpleNamespace)):
        return dict(vars(config))
    for method in ("model_dump", "to_dict"):
        try:
            dumped = getattr(config, method)()
        except Exception:
            continue
        if isinstance(dumped, Mapping):
            return dict(dumped)
    return None


def _entries(config: Any, who: str, code: str = "EX705") -> dict[str, Any]:
    if (entries := config_entries(config)) is None:
        raise coded(code, TypeError(
            f"{who}: expected a config (a dict, a dataclass, a NamedTuple, a class with the "
            f"settings as attributes, ...){' after the target' if code == 'EX705' else ''}, got {describe(config)}."
        ))
    return entries


def _from_config(config: Any, known: set[str], who: str) -> dict[str, Any]:
    """The entries of ``config`` named in ``known`` (a class's sizes and fields)."""
    entries = _entries(config, who, "EX303")
    _misspelt(entries, known, who)
    return {k: v for k, v in entries.items() if k in known}


#: Files whose frames a ConfigWarning skips, to point at the user's line.
_HERE = (os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "<string>")  # the expex package


def _misspelt(entries: dict[str, Any], known: set[str], who: str) -> None:
    """Warn about ignored config entries named almost like a size or field (``haeds`` for ``heads``).

    The same but for case (``vocab``, ``Vocab``), or close in spelling, for names
    of three letters or more: short names such as ``lr`` are too close to everything to tell.
    """
    for k in entries:
        if not isinstance(k, str) or k in known:
            continue
        near = [n for n in sorted(known) if n.lower() == k.lower()]
        if not near and len(k) >= 3:
            near = difflib.get_close_matches(k, [n for n in sorted(known) if len(n) >= 3], 1, 0.75)
        if near and near[0] not in entries:
            warnings.warn(
                f"{who}: the config's `{k}` is not a size or field, so it is ignored; did you mean `{near[0]}`?",
                ConfigWarning,
                skip_file_prefixes=_HERE,
            )


def _config_slot(cls: Any, names: list[str], kw: dict[str, Any]) -> Any:
    """``Cls(key, cfg)``: the config given after the key, taken out of ``kw``; else None."""
    slot = names[1] if len(names) > 1 else names[0]
    v = kw.get(slot, _NOT_GIVEN)
    if v is _NOT_GIVEN or (entries := config_entries(v)) is None:
        return None
    if _accepts(cls, slot, v):
        sizes, fields, _ = _sizes_and_fields(cls)
        if not set(entries) & (sizes | fields):
            return None
    return kw.pop(slot)


def _call_names(f: Fn) -> set[str]:
    """The sizes and static parameters of a call (not ``self``)."""
    if f._lazy:
        f._resolve_owner()
    first = next(iter(f.params), None) if getattr(f, "_owner_cls", None) is not None else None
    return (set(f.params) | {n for n in f._declared if n.isidentifier()}) - {first}


def call_config(target: Any, config: Any, sizes: dict[str, Any], who: str) -> tuple[Any, dict[str, Any]]:
    """For ``expex.tools.cost(f, cfg, T=128)`` and ``expex.tools.diagram(f, cfg)``: the target and keywords to use."""
    if config is None:
        return target, sizes
    entries = _entries(config, who)
    t = unwrap(target)
    f = t.fn if isinstance(t, BoundFn) else t
    if not isinstance(f, Fn):
        return target, {**entries, **sizes}  # the tool says what it cannot inspect
    call = _call_names(f)
    owner = getattr(f, "_owner_cls", None)
    model: set[str] = set()
    takes = call | {"L"}
    if getattr(owner, "__expex_struct__", False):
        model_sizes, model_fields, spec = _sizes_and_fields(owner)
        model = model_sizes | model_fields
        if isinstance(t, BoundFn):
            takes = call - model
        else:
            structs = _structs(spec)
            takes |= model_sizes | {n for s in structs for n, x in s.fields.items() if isinstance(x, SeqSpec) and isinstance(x.elem, StructSpec)}
            defaults: dict[str, list[Any]] = {}  # the defaults of the plain fields, by name
            for s in structs:
                for fl in dataclasses.fields(s.cls):
                    sub = s.fields.get(fl.name)
                    if sub is None or not sub.leafy or isinstance(sub, StaticSpec):
                        defaults.setdefault(fl.name, []).append(_default(fl))
            changed = sorted(k for k in entries if k in model_fields and k not in takes and k in defaults
                             and any(d is MISSING or d != entries[k] for d in defaults[k]))  # fmt: skip
            if changed:
                try:
                    cls: Any = owner
                    built = jax.eval_shape(lambda: build(cls, jr.key(0), {k: v for k, v in entries.items() if k in model}))
                except Exception as e:
                    warnings.warn(
                        f"{who}: the config sets {', '.join(changed)}, fields that only a model "
                        f"has; building one from the config failed ({type(e).__name__}: {e}), so "
                        f"the class defaults are used.",
                        ConfigWarning,
                        skip_file_prefixes=_HERE,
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
    names = _call_names(call) if isinstance(call, Fn) else set()
    try:
        own = _sizes_and_fields(cls)[0] | _sizes_and_fields(cls)[1]
    except Exception:
        own = set()
    takes = names | own if isinstance(model, type) else names - own
    _misspelt(entries, names | own, who)
    return {**{k: v for k, v in entries.items() if k in takes}, **sizes}


def sizes_of(model: Any) -> dict[str, int]:
    """``model.sizes``: the sizes a model was built with, read from its arrays."""
    cls = type(model)
    sizes, _, spec = _sizes_and_fields(cls)
    env = _check(spec, model, f"{cls.__name__}.sizes")
    order = [p.__name__ for p in getattr(cls, "__type_params__", ())] + sorted(sizes)
    out = {n: int(env.dims[n]) for n in dict.fromkeys(order) if n in sizes and isinstance(env.dims.get(n), (int, np.integer))}

    def counts(obj: Any) -> None:  # lengths of lists of modules and int fields, by field name
        if not getattr(type(obj), "__expex_struct__", False):
            for x in obj if isinstance(obj, (list, tuple)) else ():
                counts(x)
            return
        specs = getattr(parse_owner(type(obj)), "fields", {})
        for f in dataclasses.fields(obj):
            v: Any = getattr(obj, f.name, None)
            s = specs.get(f.name)
            if isinstance(v, int) and not isinstance(v, bool) and (s is None or not s.leafy):
                out.setdefault(f.name, v)
            elif isinstance(s, SeqSpec) and isinstance(s.elem, StructSpec) and hasattr(v, "__len__"):
                seq: Any = v  # a list, or Stacked rows
                out.setdefault(f.name, len(seq))
                if len(seq):
                    counts(seq[0])
            else:
                counts(v)

    counts(model)
    return out
