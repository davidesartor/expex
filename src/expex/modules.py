"""``@expex.struct``: a typed, immutable module class that JAX can trace.

::

    @expex.struct
    class Linear[I, O]:
        w: f32[O, I] = jax.nn.initializers.lecun_normal(in_axis=-1, out_axis=-2)
        b: f32[O] = 0.0
        act: Callable = jnp.tanh          # a plain Python type: static

        def __call__[B](self, x: f32[B, I]) -> f32[B, O]:
            return self.act(x @ self.w.T + self.b)

    Linear(key, I=3, O=4)                     # built: a PRNG key first, sizes by name
    Linear(jnp.ones((4, 3)), jnp.zeros(4))    # field by field, as for any dataclass

The class becomes a frozen dataclass registered as a JAX pytree: fields with
array annotations are traced leaves, fields with plain Python types are static.
Every method is an ``@fn`` sharing the class's sizes.

An array field's default says how to build it from a key: a JAX initializer
(any function of ``(key, shape, dtype)``) or a number to fill it with. Its
shape comes from the annotation, with the sizes given by name (and the int
fields). Nested structs are built the same way; a list of them needs its
length (``blocks=4``). Any field can be passed instead of built, and a config
object can stand for the keywords (``Cls(key, cfg)``). A class with its own
``__init__`` keeps it, and is built with ``expex.build(Cls, key, D=64)``.

``model.at.blocks[5].w.set(v)`` returns a copy with one part changed, checked
against the annotations; ``model.sizes`` reads the sizes back;
``print(model)`` shows a tree of the fields (``tools/display.py``).
"""

import copy
import dataclasses
import difflib
import functools
import inspect
import operator
import os
import re
import warnings
from typing import Any, Callable, Generic, Literal, TypeVar, dataclass_transform, overload

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax.core import Tracer

from .annotations import sym
from .annotations.dims import DConst, DExpr, DName, Env, describe, resolve
from .annotations.errors import Mismatch, ShapeError, StageError, coded
from .annotations.spec import (
    ArraySpec, DictSpec, KeySpec, NoneSpec, SeqSpec, Spec, StaticSpec, StructSpec, TupleSpec,
    UnionSpec, _class_annotations, join, parse, parse_owner, rebuild, static_type,
)  # fmt: skip
from . import precision
from .decorators import CompiledMethod, fn
from .function import BoundFn, Fn, unwrap

T = TypeVar("T", bound=type)
M = TypeVar("M")
MISSING: Any = dataclasses.MISSING

_SKIP = {"__init__", "__post_init__", "__repr__", "__eq__", "__hash__", "__init_subclass__"}


@overload
def struct(cls: T, /) -> T: ...
@overload
def struct(*, compute: Any = None, **moved: Any) -> Callable[[T], T]: ...
@dataclass_transform(frozen_default=True)
def struct(cls: Any = None, /, *, compute: Any = None, **moved: Any) -> Any:
    """Turn a class into a typed module. See the module docstring.

    Methods are wrapped with ``@expex.fn``; one already decorated (``@expex.fn(...)``,
    ``@expex.vectorize``, ``@expex.random``, ``@expex.jit``) keeps its own options.

    ``compute`` (``jnp.bfloat16``) is mixed precision for the methods defined in
    the class that do not set their own (``@expex.fn(compute=...)``): see
    ``@expex.fn``. Modules called from them compute in the same dtype unless
    they set another.

    A method's leading ``assert`` that only involves the class's sizes and
    fields, such as ``assert D % self.heads == 0``, is an invariant of the
    class: checked whenever an instance is passed to an ``@fn`` (or built by a hand-written ``__init__``), and
    assumed by every function that receives one (the prover does).
    """
    for k in moved:
        raise coded("EX306", TypeError(
            f"@expex.struct got {k}=...: write invariants as an `assert` at the top of a "
            f"method instead, e.g. assert D % self.heads == 0."
        ))
    compute = precision.dtype_of(compute)
    localns = sym.caller_locals()

    def build(cls: Any) -> Any:
        sym.fixed_params(cls)  # class Board[Rows = 6]: a default or bound that is not a size raises here
        own = vars(cls).get("__init__")  # dataclass() keeps a hand-written __init__
        custom_init = own is not None and not getattr(own, "__expex_generated__", False)
        own_repr = vars(cls).get("__repr__")
        if localns:
            cls.__expex_localns__ = localns
        params = vars(cls).get("__dataclass_params__")  # not a parent's
        if params is None or not params.frozen:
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
            if compute is not None and method.compute is None:
                precision.install(method, compute)
            if not jitted:
                setattr(cls, name, wrapper(method) if wrapper else method)
            elif hasattr(value, "vectorize") and wrapper is None:  # @expex.jit: bind .vectorize too
                setattr(cls, name, CompiledMethod(value))
        if compute is not None:
            _inherit_compute(cls, compute)

        if isinstance(unwrap(getattr(cls, "__call__", None)), Fn) and "vectorize" not in vars(cls):
            cls.vectorize = _vectorize
        for name, value in [("at", property(At)), ("sizes", property(sizes_of)), ("replace", _replace),
                            ("_repr_html_", _shown("html_")), ("__treescope_repr__", _shown("treescope_repr"))]:  # fmt: skip
            if name not in fields and name not in vars(cls) and not (name == "sizes" and hasattr(cls, name)):
                setattr(cls, name, value)
        if own_repr is None or hasattr(own_repr, "__wrapped__"):  # not written by hand (the dataclass's is wrapped)
            cls.__repr__ = _shown("text")  # print(model): its sizes, then one line per field
        cls.__expex_struct__ = True
        cls.__expex_compute__ = compute
        cls.__expex_where__ = _invariants(cls)
        if not custom_init and not getattr(vars(cls).get("__init__"), "__expex_generated__", False):
            _constructor(cls)  # last: it reads the annotations of the finished class
        return cls

    return build(cls) if cls is not None else build


def _vectorize(self: Any, *args: Any, **kwargs: Any) -> Any:
    """Call the module on inputs with extra leading batch axes."""
    return unwrap(type(self).__call__).__get__(self).vectorize(*args, **kwargs)


def _replace(self: Any, **changes: Any) -> Any:
    """A copy with some fields changed (``__init__`` is not called)."""
    return rebuild(self, **changes)


def _shown(name: str) -> Callable[..., Any]:
    """A method that shows the struct with ``tools/display.py``'s ``name``, imported when first shown."""

    def method(self: Any, *args: Any) -> Any:
        from .tools import display

        return getattr(display, name)(self, *args)

    return method


@overload
def display(x: Any, *, text: Literal[False] = False) -> None: ...
@overload
def display(x: Any, *, text: Literal[True]) -> str: ...
def display(x: Any, *, text: bool = False) -> str | None:
    """Show any pytree (a model, an optimizer state, a dict of them) as a tree of its parts.

    Each struct with its sizes (``Block[D=16]``), each array with its annotated
    shape (``f32[D=16, F=64]``, in red with the reason when it does not match) and
    its values' mean, standard deviation, range, NaN and inf counts and histogram;
    parameters and bytes per subtree. In a notebook, a collapsible table; elsewhere,
    printed as text. ``text=True`` returns the text instead of showing it.
    """
    from .tools.display import display as show

    return show(x, text=text)


def _inherit_compute(cls: Any, compute: Any) -> None:
    """``@expex.struct(compute=...)`` on a subclass: its inherited methods compute in it too.

    Each inherited ``@fn`` method without a setting of its own is copied onto
    the subclass with the setting (the parent's method is left as it is).
    Methods wrapped in ``jax.jit`` are not copied: decorate them in the subclass.
    """
    for base in cls.__mro__[1:]:
        for name, value in vars(base).items() if getattr(base, "__expex_struct__", False) else ():
            if name in vars(cls) or name in _SKIP or (name.startswith("__") and name != "__call__"):
                continue
            wrapper = type(value) if isinstance(value, (staticmethod, classmethod)) else None
            method = value.__func__ if wrapper else value
            if not isinstance(method, Fn) or method.compute is not None:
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


#: Static values that cannot hold a traced value.
_ATOMS = {int, float, bool, str, type(None)}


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
    """``Cls(key, D=16, blocks=4)`` builds from the annotations; ``Cls(w, b)`` takes values.

    The constructor is generated for each class, like the dataclass one it
    replaces, and like it takes no ``*args`` or ``**kwargs``, so that CPython
    still specializes ``Cls(w, b)``: construction from values costs what a
    dataclass's does, plus an identity test per field and, for classes that can
    be built, a look at the first value (is it a PRNG key?). The sizes and
    nested fields that building takes are parameters too, after the fields.
    Anything unusual (a key, missing fields, settings) goes to ``slow``, which
    also writes the error messages. For ``Block(w, b, act)`` with sizes ``D``::

        def __init__(_expex_self, _expex_0=N, /, b=N, act=N, w=N, D=N): ...

    The first field is positional-only, and also a keyword parameter after the
    others, so that ``Block(key, w=...)`` binds. A class that cannot be built
    (no initializers, no nested modules) takes its fields as a dataclass does,
    without a look at the first, and its sizes by name only, so that
    ``Cls(key, D=3)`` explains what is missing; without sizes either (a record
    such as a game state), it keeps the dataclass's own constructor.
    """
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
    s = _field_spec(cls, name)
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
    fixed = sym.fixed_params(cls)  # class Board[Rows = 6]: Rows is not given, like a Dim class
    sizes = {p.__name__ for p in getattr(cls, "__type_params__", ()) if p.__name__ not in fixed}
    sizes |= {n for n in named if not n.startswith("*") and "." not in n}
    fields = _all_fields(spec) | {f.name for f in dataclasses.fields(cls)}
    return sizes - fields, fields, spec  # `heads` in f32[self.heads, D] is a field


def build[C](cls: type[C], key: Any, config: Any = None, /, **given: Any) -> C:
    """Build ``cls`` from its annotations: ``expex.build(Stack, key, D=64, blocks=12)``.

    The same as ``Stack(key, D=64, blocks=12)``; for a class with its own
    ``__init__``, the way to build it from its annotations. ``given``: sizes
    (``D=64``, any size the class or a module in it uses), lengths of lists of
    modules by field name (``blocks=12``), and values of fields at any depth
    (``heads=4``, ``w=...``), which are taken instead of built.

    ``config``: the same settings in a config object (a dict, a dataclass, a
    class with annotated attributes, ...: see :func:`config_entries`); its other
    entries (a learning rate, ...) are ignored. Keywords override it.
    """
    if not dataclasses.is_dataclass(cls):
        raise coded("EX306", TypeError(f"expex.build: {getattr(cls, '__name__', cls)!r} is not an @expex.struct class."))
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
        elif s is None or not s.leafy or isinstance(s, StaticSpec):
            values[f.name] = _default(f)
            if values[f.name] is MISSING:
                raise coded("EX302", TypeError(
                    f"{who} needs {f.name}: `{_star(here)}` has no default. Pass it by name, e.g. {_eg(who, f'{f.name}=...')}."
                ))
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
    """The entries of a config object as a dict, or None if ``config`` is not one.

    A config is a mapping (``dict``), a dataclass or ``NamedTuple`` instance, a
    class whose attributes are the settings (``class Small: D: int = 64``),
    an ``argparse.Namespace`` / ``SimpleNamespace``, or an object with
    ``model_dump()`` (pydantic) or ``to_dict()`` (ml_collections).
    """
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
_HERE = (os.path.dirname(os.path.abspath(__file__)), "<string>")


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
    """``Cls(key, cfg)``: the config given after the key, taken out of ``kw``; else None.

    The generated constructor binds the value after the key to a field
    parameter (by position or by name, it cannot tell), so a value there counts
    as a config if it is one (:func:`config_entries`) and the field's annotation does
    not take it, or it holds sizes or fields of the class.
    """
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
    """For ``expex.cost(f, cfg, T=128)`` and ``expex.diagram(f, cfg)``: the target and keywords to use.

    The config's entries that the tool takes for ``target`` become keywords
    (keywords given override them): the call's sizes and static parameters
    and, for an unbound method, the class's sizes and lengths of lists of
    modules. A bound method's instance fixes its own sizes, so those entries
    are left out. Fields of the modules that the tool cannot vary (``heads``),
    when the config gives them values other than the class defaults, are
    applied by building the model from the config (abstractly: nothing is
    allocated) and using its bound method. Other entries are ignored.
    """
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
    """For ``expex.summary(Cls, cfg, T=128)``: the keywords to use, keywords given overriding the config.

    For a class, the entries that build it and the sizes of its ``__call__``;
    for a model, only the latter (the model fixes the rest).
    """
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
    """``model.sizes``: the sizes a model was built with, read from its arrays.

    Sizes (``D``, ``Vocab``), then the lengths of lists of modules and the int
    fields of the model and the modules in it, by field name (``blocks``,
    ``heads``), as ``Cls(key, ...)`` takes them, so that
    ``Cls(key, model.sizes)`` builds a model of the same shape.
    """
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


# ------------------------------------------------------------------ at

_ATTR, _ITEM = "attr", "item"
Steps = tuple[tuple[str, Any], ...]


class At(Generic[M]):
    """A path into a struct, for out-of-place updates: ``model.at.blocks[5].w.set(v)``.

    ``.set(v)``, ``.add(v)``, ``.multiply(v)`` and ``.apply(f)`` return a copy of
    the model with that part changed, ``.get()`` returns the part. Fields are
    reached with ``.name`` (or ``["name"]``, for a field called ``set``, ``get``,
    ...), elements of lists, tuples and dicts with ``[i]``, and arrays are indexed
    as with ``x.at[...]``: ``model.at.w[0, :3].set(0.0)``. A list of modules
    stored stacked (one array per field with a leading layer axis, as a loop over
    layers makes them) is indexed by row: ``[5]`` is row 5 of every array.

    The new value is checked against the annotations, with the sizes that the
    rest of the model fixes; a mismatch is a :class:`ShapeError` naming the path.
    ``add`` and ``multiply`` on a module (or a list of them) apply to each of its
    arrays.
    """

    __slots__ = ("_root", "_steps")

    def __init__(self, root: M, steps: Steps = ()) -> None:
        self._root = root
        self._steps = steps

    def __getattr__(self, name: str) -> "At[M]":
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return At(self._root, self._steps + ((_ATTR, name),))

    def __getitem__(self, index: Any) -> "At[M]":
        return At(self._root, self._steps + ((_ITEM, index),))

    def __repr__(self) -> str:
        return f"{type(self._root).__name__}.at{_fmt_steps(self._steps)}"

    def get(self) -> Any:
        """The part of the model at this path."""
        if not self._steps:
            return self._root
        got: list[Any] = []

        def keep(part: Any) -> Any:
            got.append(part)
            return part

        _update(self, "get", keep, lambda a, i: keep(a[i]) is None or a, check=False)
        return got[0]

    def set(self, value: Any) -> M:
        """A copy of the model with this part replaced by ``value`` (checked)."""
        return _update(self, "set", lambda old: value, lambda a, i: a.at[i].set(value))

    def add(self, value: Any) -> M:
        """A copy of the model with ``value`` added to this part."""
        return _update(self, "add", lambda old: _combine(old, value, operator.add), lambda a, i: a.at[i].add(value))

    def multiply(self, value: Any) -> M:
        """A copy of the model with this part multiplied by ``value``."""
        return _update(self, "multiply", lambda old: _combine(old, value, operator.mul), lambda a, i: a.at[i].multiply(value))

    def apply(self, f: Callable[[Any], Any]) -> M:
        """A copy of the model with this part replaced by ``f(part)`` (checked)."""
        return _update(self, "apply", f, lambda a, i: a.at[i].set(f(a[i])))


def _fmt_index(key: Any) -> str:
    if isinstance(key, tuple):
        return ", ".join(_fmt_index(k) for k in key)
    if isinstance(key, slice):
        parts = ["" if key.start is None else str(key.start), "" if key.stop is None else str(key.stop)]
        return ":".join(parts + ([str(key.step)] if key.step is not None else []))
    if key is Ellipsis:
        return "..."
    if isinstance(key, (int, np.integer)) or key is None:
        return str(key)
    if isinstance(key, str):
        return repr(key)
    return describe(key) if hasattr(key, "shape") else type(key).__name__


def _fmt_steps(steps: Steps) -> str:
    return "".join(f".{k}" if kind is _ATTR else f"[{_fmt_index(k)}]" for kind, k in steps)


def _is_array(x: Any) -> bool:
    return isinstance(x, (jax.Array, np.ndarray, np.generic))


def _record_fields(x: Any) -> tuple[str, ...] | None:
    """Field names of a dataclass or NamedTuple instance, else None."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return tuple(f.name for f in dataclasses.fields(x))
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        return tuple(getattr(x, "_fields"))
    return None


def _no_field(node: Any, name: str, path: str, label: str) -> AttributeError:
    names = _record_fields(node)
    where = f"`{path}`" if path else "the model"
    if names is None:
        return AttributeError(f"{label}: {where} is {describe(node)}, which has no fields (no `.{name}`).")
    return AttributeError(f"{label}: {where} ({type(node).__name__}) has no field `{name}`; its fields are {', '.join(names)}.")


def _list_index(node: Any, key: Any, path: str, label: str) -> int:
    try:
        i = operator.index(key)
    except TypeError:
        raise coded("EX307", TypeError(
            f"{label}: `{path}` is a Python {type(node).__name__}: index it with a Python int, "
            f"not {describe(key) if hasattr(key, 'shape') else type(key).__name__}."
        )) from None
    if not -len(node) <= i < len(node):
        raise coded("EX307", IndexError(f"{label}: `{path}` has {len(node)} elements, so [{i}] is out of range."))
    return i % len(node)


def _combine(old: Any, value: Any, op: Callable[[Any, Any], Any]) -> Any:
    """``old + value`` for an array or number; for a module, on each of its arrays."""
    if _is_array(old) or isinstance(old, (int, float, complex)):
        return op(old, value)
    if isinstance(value, (int, float, complex)) or (_is_array(value) and np.ndim(value) == 0):
        return jax.tree.map(lambda a: op(a, value), old)
    return jax.tree.map(op, old, value)


def _update(at: At[Any], name: str, whole: Callable[[Any], Any], indexed: Callable[[Any, Any], Any], check: bool = True) -> Any:
    from .function import config

    root, steps = at._root, at._steps
    label = f"{at!r}.{name}(...)"
    if not steps:
        raise coded("EX307", TypeError(f"{label}: give the part to change first, e.g. model.at.w.{name}(...)."))
    spec = parse_owner(type(root)) if check and config.checked else None
    env = Env()
    try:
        new = _put(root, spec, steps, "", env, whole, indexed, label)
        if env.deferred:
            resolve(env)
    except Mismatch as m:
        raise _mismatch("EX308", label, m, type(root).__name__) from None
    return new


def _put(
    node: Any, spec: Any, steps: Steps, path: str, env: Env,
    whole: Callable[[Any], Any], indexed: Callable[[Any, Any], Any], label: str,
) -> Any:  # fmt: skip
    """``node`` with the part at ``steps`` changed.

    On the way down, the parts left alone are matched against their specs
    first, so that ``env`` holds the sizes the rest of the model fixes; the
    changed part is then matched with those sizes.
    """
    from .staging.flow import Stacked

    kind, key = steps[0]
    rest = steps[1:]
    if isinstance(spec, UnionSpec):
        spec = spec.option(node)

    def down(child: Any, cspec: Any, p: str) -> Any:
        new = _put(child, cspec, rest, p, env, whole, indexed, label) if rest else whole(child)
        if isinstance(cspec, SeqSpec) and not isinstance(new, (list, tuple)):
            return new  # a list held stacked: its rows were checked one by one
        if cspec is not None and (cspec.leafy or isinstance(cspec, StaticSpec)):
            cspec.match(new, p, env)
        return new

    if _is_array(node):
        if kind is _ATTR:
            raise coded("EX307", _no_field(node, key, path, label))
        arr = jnp.asarray(node) if not isinstance(node, jax.Array) else node
        if rest:
            return arr.at[key].set(_put(arr[key], None, rest, f"{path}[{_fmt_index(key)}]", env, whole, indexed, label))
        return indexed(arr, key)

    fields = _record_fields(node)
    if kind is _ATTR or (isinstance(key, str) and fields is not None):
        if fields is None or key not in fields:
            raise coded("EX307", _no_field(node, key, path, label))
        specs = spec.fields if isinstance(spec, StructSpec) and isinstance(node, spec.cls) else {}
        for n, s in specs.items():  # the sizes the rest of the struct fixes
            if n != key and s.leafy:
                s.match(getattr(node, n), join(path, n), env)
        out = rebuild(node, **{key: down(getattr(node, key), specs.get(key), join(path, key))})
        if specs and spec.invariants:  # e.g. `assert D % self.heads == 0` after heads changed
            spec.match(out, path, Env())
        return out

    p = f"{path}[{_fmt_index(key)}]"
    if isinstance(node, dict) or (isinstance(node, (list, tuple)) and fields is None):
        i: Any
        subs: dict[Any, Spec]
        if isinstance(node, dict):
            if key not in node:
                raise coded("EX307", KeyError(f"{label}: `{path}` has no key {key!r}; its keys are {', '.join(map(repr, node))}."))
            i, subs = key, {k: spec.value for k in node} if isinstance(spec, DictSpec) else {}
        else:
            i, size = _list_index(node, key, path, label), len(node)
            elems = [spec.elem] * size if isinstance(spec, SeqSpec) else spec.elems if isinstance(spec, TupleSpec) else ()
            subs = dict(enumerate(elems)) if len(elems) == size else {}
        for k, v in node.items() if isinstance(node, dict) else enumerate(node):  # the sizes the others fix
            if k != i and k in subs and subs[k].leafy:
                subs[k].match(v, f"{path}[{k!r}]", env)
        copied: Any = dict(node) if isinstance(node, dict) else list(node)
        copied[i] = down(node[i], subs.get(i), f"{path}[{i!r}]")
        return type(node)(copied)

    if isinstance(node, Stacked) or fields is not None:  # a stacked list of modules: by row
        arrays = node.array if isinstance(node, Stacked) else node
        old = jax.tree.map(lambda a: a[key], arrays)
        new = down(old, spec.elem if isinstance(spec, SeqSpec) else None, p)
        old_leaves, old_tree = jax.tree_util.tree_flatten_with_path(old)
        new_leaves, new_tree = jax.tree_util.tree_flatten_with_path(new)
        if str(old_tree) != str(new_tree):
            raise coded("EX308", ShapeError(f"{label}: `{p}` is a row of a stacked list, and the new value has another structure."))
        for (kp, a), (_, b) in zip(old_leaves, new_leaves):
            if np.shape(a) != np.shape(b) or jnp.result_type(a) != jnp.result_type(b):
                raise coded("EX308", ShapeError(
                    f"{label}: `{p}{jax.tree_util.keystr(kp)}` is {describe(b)}, but the rows of "
                    f"this stacked list are {describe(a)}."
                ))
        merged = jax.tree.map(lambda a, b: a.at[key].set(b), arrays, new)
        return Stacked(merged) if isinstance(node, Stacked) else merged

    raise coded("EX307", TypeError(f"{label}: `{path}` is {describe(node)}; it cannot be indexed with [{_fmt_index(key)}]."))
