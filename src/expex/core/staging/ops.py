"""Converted operators and statements other than control flow."""

import operator
import os
import sys
import threading
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from .. import keys
from ..annotations.errors import StageError, coded
from ..jax_private import InconclusiveDimensionOperation
from .flow import (
    _NUM,
    _PATH,
    _STAGE,
    _EDITS,
    _CannotLower,
    _Collector,
    Edited,
    Padded,
    Stacked,
    _lowest,
    Updated,
    _is_arr,
    _select_expr,
    compact,
)
from .flow import append_ as _append


class _Calls(threading.local):
    def __init__(self) -> None:
        self.stack: list[tuple[Any, Any]] = []  # (Env, Fn) of the running @fn calls


CALLS = _Calls()


_MISSING: Any = object()


def local_(value: Any, ann: Callable[[], Any], name: str, site: str, text: str | None = None) -> Any:
    """Check ``name: <annotation> = value`` against the enclosing call's dimensions."""
    if not CALLS.stack:
        return value
    env, fn = CALLS.stack[-1]
    # cached per function, not per source line: the same file imported under two module
    # names gives two functions whose annotations name different classes
    cache: dict[str, Any] | None = getattr(fn, "__dict__", None)
    specs: dict[str, Any] = cache.setdefault("_local_specs", {}) if cache is not None else {}
    spec = specs.get(site, _MISSING)
    if spec is _MISSING:
        from ..annotations.spec import parse

        try:
            spec = parse(ann())
            if not spec.leafy:
                spec = None
        except Exception:  # size arithmetic, a name not defined: read from the text below
            spec = None
        if spec is None and text is not None and hasattr(fn, "_local_spec"):
            # `h: f32[B, T + 1]`, `h: "f32[T]"`: evaluated from the text as the signature's
            # annotations are; one that cannot be checked is an error, not skipped
            spec = fn._local_spec(name, text)
        specs[site] = spec
    if spec is None:
        return value
    env.locals[name] = spec
    from ..function import config

    if config.checked:
        fn._check_local(spec, value, name, site, env)
    return value


def and_(a: Callable[[], Any], b: Callable[[], Any]) -> Any:
    x = a()
    if isinstance(x, Tracer):
        if x.shape != ():  # an extension: elementwise on boolean arrays
            return jnp.logical_and(x, b())
        # Python's `x and y` is `y if x else x`; y is only evaluated inside its branch
        return _select_expr(x, b, lambda: x, "an `and` expression")
    k = keys.sub()
    if not x:
        return x
    with keys.child(k):
        return b()


def or_(a: Callable[[], Any], b: Callable[[], Any]) -> Any:
    x = a()
    if isinstance(x, Tracer):
        if x.shape != ():
            return jnp.logical_or(x, b())
        return _select_expr(x, lambda: x, b, "an `or` expression")
    k = keys.sub()
    if x:
        return x
    with keys.child(k):
        return b()


_CMP = {
    "Lt": operator.lt, "LtE": operator.le, "Gt": operator.gt, "GtE": operator.ge,
    "Eq": operator.eq, "NotEq": operator.ne, "Is": operator.is_, "IsNot": operator.is_not,
    "In": lambda a, b: a in b, "NotIn": lambda a, b: a not in b,
}  # fmt: skip


def _sym_eq(a: Any, b: Any, op: str) -> bool:
    """``a == b`` (``op`` "Eq") or ``a != b`` on symbolic sizes, decided soundly."""
    def decide(f: Callable[[], Any]) -> bool | None:
        try:
            return bool(f())
        except InconclusiveDimensionOperation:
            return None

    ge, le = decide(lambda: a >= b), decide(lambda: a <= b)
    if ge is False or le is False:
        eq = False
    elif ge and le:
        eq = True
    else:
        sign = "==" if op == "Eq" else "!="
        raise InconclusiveDimensionOperation(f"Symbolic dimension comparison '{a}' {sign} '{b}' is inconclusive.")
    return eq if op == "Eq" else not eq


def _symbolic(v: Any) -> bool:
    """A symbolic size, or a shape (a tuple or list) with one."""
    t = type(v)
    if t is int or t is bool or t is float or t is str or v is None:
        return False
    if t is tuple or t is list:  # a shape, or a few sizes (`n in (4, 5)`)
        return len(v) <= 16 and any(type(x) not in (int, bool) and _symbolic(x) for x in v)
    return not isinstance(v, (Tracer, jax.Array, np.ndarray)) and jax.export.is_symbolic_dim(v)


def _sym_cmp(a: Any, b: Any, op: str) -> bool:
    """``==`` / ``!=`` / ``in`` / ``not in`` with a symbolic size on either side, decided soundly."""
    if op == "NotEq":
        return not _sym_cmp(a, b, "Eq")
    if op == "NotIn":
        return not _sym_cmp(a, b, "In")
    if op == "In":
        if not isinstance(b, (tuple, list)):
            return a in b
        unsure: BaseException | None = None
        for x in b:
            try:
                if _sym_cmp(a, x, "Eq"):
                    return True
            except InconclusiveDimensionOperation as e:
                unsure = e
        if unsure is not None:
            raise unsure
        return False
    seq = (tuple, list)
    if isinstance(a, seq) or isinstance(b, seq):  # shapes
        if not (isinstance(a, seq) and isinstance(b, seq)) or type(a) is not type(b) or len(a) != len(b):
            return a == b
        unsure = None
        for x, y in zip(a, b):
            try:
                if not _sym_cmp(x, y, "Eq"):
                    return False  # one axis differs for sure: decided, even if another is unsure
            except InconclusiveDimensionOperation as e:
                unsure = e
        if unsure is not None:
            raise unsure
        return True
    if not (_symbolic(a) or _symbolic(b)):
        return a == b
    return _sym_eq(a, b, "Eq")


def cmp_(left: Any, ops: tuple[str, ...], *rights: Callable[[], Any]) -> Any:
    """A comparison ``a < b`` or ``a < b < c``: each operand is evaluated once."""
    if len(ops) == 1:  # exactly Python's `a op b` (no truth test of the result)
        op, right = ops[0], rights[0]()
        if op in ("Eq", "NotEq", "In", "NotIn") and (_symbolic(left) or _symbolic(right)):
            return _sym_cmp(left, right, op)
        return _CMP[op](left, right)
    acc: Any = None
    r: Any = True
    for op, thunk in zip(ops, rights):
        right = thunk()
        if op in ("Eq", "NotEq", "In", "NotIn") and (_symbolic(left) or _symbolic(right)):
            r = _sym_cmp(left, right, op)
        else:
            r = _CMP[op](left, right)
        if acc is not None:
            r = jnp.logical_and(acc, r)
        if isinstance(r, Tracer) or jnp.ndim(r) > 0:
            acc = r  # cannot short-circuit on a traced value, or elementwise on arrays
        elif not r:
            return r
        left = right
    return r if acc is None else acc


def not_(x: Any) -> Any:
    if isinstance(x, Tracer):
        return jnp.logical_not(x)
    return not x


def _leaf(v: Any) -> bool:
    return _is_arr(v) or type(v) in _NUM


def _no_mutation(obj: Any, what: str) -> None:
    if _STAGE.depth:
        raise coded("EX209", _CannotLower(
            f"{what} on a {type(obj).__name__} inside traced control flow: the update "
            f"would happen once while tracing, not once per iteration or branch. "
            f"Use a JAX array (updated functionally) or move it out of the traced code"
        ))


def _own(obj: Any, what: str) -> Any:
    """The object an item assignment changes: in traced control flow a list is copied, as an array is."""
    if type(obj) is Stacked or (type(obj) is list and _STAGE.depth):
        return list(obj)
    if type(obj) is dict and _STAGE.depth:
        return dict(obj)
    _no_mutation(obj, what)
    return obj


def _list(lst: Any, what: str) -> Any:
    """The list ``what`` changes: copied in traced control flow; a loop's collector only takes appends."""
    if type(lst) is _Collector:
        raise coded("EX205", _CannotLower(f"`{what}` on the list the loop appends to"))
    return list(lst) if type(lst) is Stacked or (type(lst) is list and _STAGE.depth) else lst


def _struct(obj: Any, name: str, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
    """``obj.name(...)`` on a struct with such a method: a call like any other, as the struct it made and the result."""
    return io_(getattr(obj, name), (obj,), ((None, ((True, name),)),), None, *args, **kwargs)


def append_(lst: Any, item: Any) -> Any:
    """``lst.append(item)``, returning the list (so that loops can collect)."""
    return _struct(lst, "append", item)[0] if _replaceable(lst) else _append(lst, item)


def extend_(lst: Any, items: Any) -> Any:
    """``lst.extend(items)``, returning the list."""
    if _replaceable(lst):
        return _struct(lst, "extend", items)[0]
    lst = _list(lst, ".extend(...)")
    lst.extend(items)
    return lst


def insert_(lst: Any, index: Any, item: Any) -> Any:
    """``lst.insert(index, item)``, returning the list."""
    if _replaceable(lst):
        return _struct(lst, "insert", index, item)[0]
    lst = _list(lst, ".insert(...)")
    lst.insert(index, item)
    return lst


def pop_(lst: Any, *index: Any) -> tuple[Any, Any]:
    """``lst.pop(...)`` as the list and the item."""
    if _replaceable(lst):
        return _struct(lst, "pop", *index)
    lst = _list(lst, ".pop(...)")
    item = lst.pop(*index)
    return lst, item


def delitem_(obj: Any, index: Any) -> Any:
    """``del obj[index]``, returning the object; a JAX array without those rows."""
    if isinstance(obj, jax.Array):
        return jnp.delete(obj, index, axis=0)
    obj = _list(obj, "del")
    del obj[index]
    return obj


def unused_(old: Any, new: Any, name: str, target: str, site: str, lost: Any = None, call: bool = False) -> Any:
    """An edit of a variable nothing reads afterwards: lost if it made a new object."""
    if new is not old:
        kind = "an array" if isinstance(old, jax.Array) else f"a `{type(old).__name__}`"
        if call:
            msg = (
                f"the update made by `{target}` at {site} is lost: {kind} is not changed "
                f"in place, the call makes a new one, and `{name}` is never used after it.\n"
                f"    Return it (`return {name}`), or call through the variable that owns it, not a copy of it."
            )
        else:
            msg = (
                f"the assignment to `{target}` at {site} is lost: {kind} is not changed "
                f"in place, the assignment makes a new one, and `{name}` is never used after it.\n"
                f"    Return it (`return {name}`), and have the caller keep the result."
            )
        if lost is None:
            raise coded("EX214", StageError(msg))
        if msg not in lost:  # an error only if the caller does not take the edit
            lost.append(msg)
    return new


class _Lost(list):  # type: ignore[type-arg]
    raw = False  # the caller takes this call's edits of its arguments


def lost_() -> _Lost:
    """The edits this call loses, for its caller to take or to report."""
    lost = _Lost()
    lost.raw = _EDITS.get() == "raw"
    _EDITS.set(None)  # for this call only: not for the calls its body makes
    return lost


def edits_(value: Any, lost: _Lost, names: tuple[str, ...], index: tuple[int, ...], olds: tuple[Any, ...], news: tuple[Any, ...]) -> Any:
    """What a function that edited its parameters returns: the result, with the new arguments."""
    if not lost.raw:
        if lost:
            raise coded("EX214", StageError(lost[0]))
        return value
    changed = [k for k, (a, b) in enumerate(zip(olds, news)) if a is not b]
    if not changed:
        return value
    base = value.result if type(value) is Updated else value
    items = base if type(base) is tuple else ()
    # an edited argument that is also returned is one value, not two
    refs = tuple(
        -1 if news[k] is base else next((j for j, v in enumerate(items) if v is news[k]), None)
        for k in changed
    )  # fmt: skip
    values = tuple(None if r is not None else news[k] for k, r in zip(changed, refs))
    return Edited(value, values, tuple(names[k] for k in changed), tuple(index[k] for k in changed), refs, tuple(lost))


def selfsoft_(old: Any, obj: Any, value: Any, only: bool) -> Any:
    """What a method whose calls may have replaced ``self`` returns: as ``self_`` if one did."""
    if obj is old:
        return value
    return self_(obj) if only else self_(obj, value)


def _callee(f: Any) -> Any:
    """The ``@fn`` a call of ``f`` runs: ``f`` itself, or its class's ``__call__``."""
    return f if isinstance(getattr(f, "_returns_self", None), bool) else getattr(type(f), "__call__", None)


def _receiver(f: Any, g: Any, out: Any, root: Any, steps: tuple[tuple[bool, Any], ...]) -> tuple[Any, bool]:
    """``root`` with the object the call replaced (the one called, or a method's owner) put back."""
    if type(out) is Updated:
        new = out.obj
    elif getattr(g, "_returns_self", None) is True and out is not None:
        new = out
    else:
        return root, False
    if type(f).__name__ == "BoundFn":  # `x.cell.step(...)`: the owner is one step up
        if not steps or not steps[-1][0]:
            return root, False
        steps = steps[:-1]
    if not steps:
        return new, True
    cur = root
    for step in steps:
        cur = _get(cur, step)
    return (root if cur is new else setpath_(new, root, steps)), True


def _argument(edited: Edited | None, bound: bool, root: Any, where: Any, steps: tuple[tuple[bool, Any], ...]) -> Any:
    """``root`` with the argument passed from it replaced by what the call made of it."""
    if edited is None:
        return root
    for k, (name, idx) in enumerate(zip(edited.names, edited.index)):
        if name == where if isinstance(where, str) else idx == where + bound:
            value = edited.value(k)
            return setpath_(value, root, steps) if steps else value
    return root


def io_(f: Any, roots: tuple[Any, ...], specs: tuple[Any, ...], checks: Any, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
    """Call ``f``; give back the variables it replaced (its receiver, its arguments), then its result."""
    __tracebackhide__ = True
    g = _callee(f)
    bound = g is not f or type(f).__name__ == "BoundFn"
    takes = None
    if any(where is not None for where, _ in specs):
        if getattr(g, "_inout", False) is True:
            takes = "accept"
        elif getattr(f, "__expex_inout__", False) is True:
            takes = "raw"
    token = _EDITS.set(takes)
    try:
        out = f(*args, **kwargs)
    finally:
        _EDITS.reset(token)
    edited = out if type(out) is Edited else None
    if edited is not None:
        out = edited.result
    news, taken = [], False
    for k, (root, (where, steps)) in enumerate(zip(roots, specs)):
        if where is None:
            new, took = _receiver(f, g, out, root, steps)
            taken = taken or took
        else:
            new = _argument(edited, bound, root, where, steps)
        if checks is not None and checks[k] is not None and new is not root:
            unused_(root, new, *checks[k], call=True)  # type: ignore
        news.append(new)
    if taken and type(out) is Updated:
        out = out.result
    return (*news, out)


def self_(obj: Any, *result: Any) -> Any:
    """What a method that assigned into ``self`` returns: the new ``self`` first, if it was replaced."""
    if not _replaceable(obj):
        return result[0] if result else None
    return Updated(obj, result[0]) if result else obj


_IOP = {
    "Add": operator.iadd, "Sub": operator.isub, "Mult": operator.imul, "Div": operator.itruediv,
    "FloorDiv": operator.ifloordiv, "Mod": operator.imod, "Pow": operator.ipow,
    "MatMult": operator.imatmul, "BitAnd": operator.iand, "BitOr": operator.ior,
    "BitXor": operator.ixor, "LShift": operator.ilshift, "RShift": operator.irshift,
}  # fmt: skip


slice_ = slice  # the builtin, reachable even where the name `slice` is shadowed


def _mask(obj: Any, index: Any) -> Any:
    """``index`` as a mask broadcastable against ``obj`` if it is a boolean array, else None."""
    if isinstance(index, (jax.Array, np.ndarray)) and index.dtype == np.bool_ and index.ndim:
        return index.reshape(index.shape + (1,) * (obj.ndim - index.ndim))
    return None


def setitem_(value: Any, obj: Any, index: Any) -> Any:
    """``obj[index] = value``; for a JAX array, ``obj.at[index].set(value)``."""
    if isinstance(obj, jax.Array):
        mask = _mask(obj, index)
        if mask is not None:  # a boolean mask keeps the shape fixed, so it can be traced
            return jnp.where(mask, value, obj).astype(obj.dtype)
        return obj.at[index].set(value)
    obj = _own(obj, "item assignment")
    obj[index] = value
    return obj


def augitem_(obj: Any, index: Any, value: Callable[[], Any], op: str) -> Any:
    """``obj[index] op= value``; for a JAX array a functional update with NumPy's semantics."""
    if isinstance(obj, jax.Array):
        mask = _mask(obj, index)
        if mask is not None:
            return jnp.where(mask, _IOP[op](obj, value()), obj).astype(obj.dtype)
        return obj.at[index].set(_IOP[op](obj[index], value()))
    obj = _own(obj, "item assignment")
    old = obj[index]
    obj[index] = _IOP[op](old, value())
    return obj


def _replaceable(obj: Any) -> bool:
    if isinstance(obj, tuple) and hasattr(obj, "_replace"):
        return True
    params = getattr(type(obj), "__dataclass_params__", None)
    return bool(params is not None and params.frozen)


def _replace(obj: Any, name: str, value: Any) -> Any:
    from ..annotations.spec import rebuild

    return rebuild(obj, **{name: value})


def setattr_(value: Any, obj: Any, name: str) -> Any:
    """``obj.name = value``; NamedTuples and frozen dataclasses are replaced instead."""
    if _replaceable(obj):
        return _replace(obj, name, value)
    _no_mutation(obj, "attribute assignment")
    setattr(obj, name, value)
    return obj


def augattr_(obj: Any, name: str, value: Callable[[], Any], op: str) -> Any:
    new = _IOP[op](getattr(obj, name), value())
    if _replaceable(obj):
        return _replace(obj, name, new)
    _no_mutation(obj, "attribute assignment")
    setattr(obj, name, new)
    return obj


def _put(value: Any, obj: Any, step: tuple[bool, Any], inner: bool) -> Any:
    """One step of a path assignment; a list or tuple held by another object is copied, not mutated."""
    is_attr, key = step
    if is_attr:
        return setattr_(value, obj, key)
    if inner and isinstance(obj, (list, tuple)) and not hasattr(obj, "_replace"):
        items = list(obj)
        items[key] = value
        return type(obj)(items)
    return setitem_(value, obj, key)


def _get(obj: Any, step: tuple[bool, Any]) -> Any:
    return getattr(obj, step[1]) if step[0] else obj[step[1]]


def setpath_(value: Any, obj: Any, steps: tuple[tuple[bool, Any], ...], inner: bool = False) -> Any:
    """``obj.a[i].b = value``: every object on the way is replaced, as ``setattr_`` does for one."""
    if len(steps) > 1:
        value = setpath_(value, _get(obj, steps[0]), steps[1:], True)
    return _put(value, obj, steps[0], inner)  # type: ignore


def augpath_(obj: Any, steps: tuple[tuple[bool, Any], ...], value: Callable[[], Any], op: str) -> Any:
    """``obj.a[i].b op= value``."""
    parents = [obj]
    for step in steps[:-1]:
        parents.append(_get(parents[-1], step))
    is_attr, key = steps[-1]
    new = (augattr_ if is_attr else augitem_)(parents[-1], key, value, op)
    for parent, step in zip(parents[-2::-1], steps[-2::-1]):
        new = _put(new, parent, step, parent is not obj)
    return new


def method_(obj: Any, name: str, *args: Any, **kwargs: Any) -> Any:
    """``obj.sort()`` and the like, in place as NumPy has it: a JAX array gives a new array."""
    if _replaceable(obj):
        return _struct(obj, name, *args, **kwargs)[0]
    if isinstance(obj, jax.Array):
        if name == "fill":
            return jnp.full_like(obj, *args, **kwargs)
        if name in ("sort", "partition"):
            return getattr(jnp, name)(obj, *args, **kwargs)
    else:
        obj = _own(obj, f".{name}()")
    getattr(obj, name)(*args, **kwargs)
    return obj


def getitem_(obj: Any, index: Any) -> Any:
    """``obj[index]``; a traced boolean mask keeps its rows first, in a ``Padded`` (a traced count of them)."""
    if isinstance(index, Tracer) and index.dtype == bool and index.ndim and hasattr(obj, "shape"):
        obj = jnp.asarray(obj)
        if obj.shape[: index.ndim] == index.shape:
            return compact(obj.reshape((index.size, *obj.shape[index.ndim :])), index.reshape(index.size))
    return obj[index]


def keep_(cond: Any) -> bool:
    """Whether a comprehension's item may be kept: unless Python can tell that its `if` fails."""
    return isinstance(cond, Tracer) or bool(cond)


def filter_(pairs: list[tuple[Any, Any]]) -> Any:
    """``[item for ... if cond]``: a list, or a ``Padded`` when a traced condition decides what stays."""
    items = [item for _, item in pairs]
    if not any(isinstance(cond, Tracer) for cond, _ in pairs):
        return items
    mask = jnp.stack([jnp.reshape(jnp.asarray(cond) != 0, ()) for cond, _ in pairs])
    return compact(jax.tree.map(lambda *xs: jnp.stack(xs), *items), mask)


class Lazy(str):
    """An f-string with traced values in it: its text while tracing, formatted again when the code runs."""

    parts: tuple[Any, ...]
    values: tuple[Any, ...]


_CONVERSIONS = {115: str, 114: repr, 97: ascii}


def _render(parts: tuple[Any, ...], values: Any) -> str:
    out, rest = [], iter(values)
    for p in parts:
        if isinstance(p, str):
            out.append(p)
            continue
        conversion, spec = p
        v = next(rest)
        if isinstance(v, Tracer):
            out.append("<traced>")
            continue
        if isinstance(v, np.ndarray) and v.ndim == 0:
            v = v[()]
        out.append(format(_CONVERSIONS[conversion](v) if conversion in _CONVERSIONS else v, spec))  # type: ignore
    return "".join(out)


def fstr_(parts: tuple[Any, ...], *values: Any) -> str:
    """An f-string: with a traced value in it, text that `print`, `raise` and `assert` format at run time."""
    text = _render(parts, values)
    if not any(isinstance(v, Tracer) for v in values):
        return text
    lazy = Lazy(text)
    lazy.parts, lazy.values = parts, values
    return lazy


def _late(args: tuple[Any, ...]) -> tuple[list[Any], Callable[[tuple[Any, ...]], list[Any]]]:
    """The traced values in ``args`` (also inside f-strings), and how to put their run-time values back."""
    traced: list[Any] = []

    def slot(v: Any) -> int | None:
        if not isinstance(v, Tracer):
            return None
        traced.append(v)
        return len(traced) - 1

    plan = [(a, [slot(v) for v in a.values] if type(a) is Lazy else slot(a)) for a in args]

    def fill(values: tuple[Any, ...]) -> list[Any]:
        out = []
        for a, where in plan:
            if type(a) is Lazy:
                out.append(_render(a.parts, [v if i is None else values[i] for v, i in zip(a.values, where)]))  # type: ignore
            else:
                out.append(a if where is None else values[where])  # type: ignore
        return out

    return traced, fill


def print_(*args: Any, **kwargs: Any) -> None:
    """``print`` that also works on traced values (prints when the code runs)."""
    traced, fill = _late(args)
    if not traced:
        print(*args, **kwargs)
        return
    jax.debug.callback(lambda *values: print(*fill(values), **kwargs), *traced)


def breakpoint_(*args: Any, **kwargs: Any) -> None:
    """``breakpoint()``: while tracing it stops when the code runs, with the values of the caller's variables."""
    if keys.tracing():
        jax.debug.breakpoint()
    elif sys.breakpointhook is sys.__breakpointhook__ and not os.environ.get("PYTHONBREAKPOINT"):
        import pdb

        pdb.Pdb().set_trace(sys._getframe(1))
    else:
        sys.breakpointhook(*args, **kwargs)


def raise_(exc: Callable[[], Any], cause: Callable[[], Any] | None, site: str) -> None:
    """``raise exc() from cause()``."""
    if not _PATH.preds:
        e = exc()
        if cause is None:
            raise e
        raise e from cause()
    e = exc()
    if isinstance(e, type):
        e = e()
    reached = jnp.asarray(True)
    for pred in _PATH.preds:
        reached = jnp.logical_and(reached, pred())

    traced, fill = _late(e.args)

    def check(hit: Any, *values: Any) -> None:
        if np.any(hit):
            if traced:
                e.args = tuple(fill(values))
            raise e

    jax.debug.callback(check, reached, *traced)


def sum_(iterable: Any, /, start: Any = 0) -> Any:
    """``sum``; of a ``Padded`` (a filtered comprehension, ``x[mask]``), the sum of its kept items.

    The items it did not keep are zeros, so this is the masked sum ``start + sum(where(keep, item, 0))``
    over the items, one item's shape (Python's ``sum`` adds the items, it does not flatten them)."""
    if type(iterable) is not Padded:
        return sum(iterable, start)
    if iterable.values is None:  # an `expex.bounded` list nothing was appended to
        return start
    return start + jax.tree.map(lambda a: jnp.sum(a, axis=0), iterable.values)


def any_(iterable: Any, /) -> Any:
    """``any``; of a ``Padded``, whether one of its kept items is true."""
    if type(iterable) is not Padded:
        return any(iterable)
    return jnp.zeros((), bool) if iterable.values is None else iterable.any()


def all_(iterable: Any, /) -> Any:
    """``all``; of a ``Padded``, whether all its kept items are true."""
    if type(iterable) is not Padded:
        return all(iterable)
    return jnp.ones((), bool) if iterable.values is None else iterable.all()


def _extreme_of(p: Padded, kwargs: dict[str, Any], builtin: Any) -> Any:
    """``max(xs)`` / ``min(xs)`` of a ``Padded``: over its kept items; ``default`` when it keeps none."""
    if p.values is None:
        return kwargs["default"] if "default" in kwargs else builtin([])  # Python's own error
    key = kwargs.get("key")
    if key is None:
        out = p.max() if builtin is max else p.min()
    else:  # the first kept item whose key is largest (smallest), as Python picks it
        keys = jax.vmap(key)(p.values)
        keys = keys if builtin is max else -keys
        kept = jnp.arange(p.capacity) < p.count
        out = p.values[jnp.argmax(jnp.where(kept, keys, _lowest(keys.dtype)))]
    if "default" in kwargs:
        out = jnp.where(p.count > 0, out, kwargs["default"])
    return out


def _extreme(args: tuple[Any, ...], kwargs: dict[str, Any], builtin: Any, pair: Any) -> Any:
    """``max`` / ``min`` as plain Python means them, wherever Python can answer."""
    if len(args) == 1 and type(args[0]) is Padded:
        return _extreme_of(args[0], kwargs, builtin)
    if kwargs or len(args) < 2:
        return builtin(*args, **kwargs)
    traced = [a for a in args if isinstance(a, Tracer)]
    if not traced:
        return builtin(*args)
    try:  # traced, but with values Python can compare (under jax.grad, outside jit)
        return builtin(*args)
    except (jax.errors.ConcretizationTypeError, ValueError):  # ValueError: several elements
        pass
    out = traced[0]
    for a in traced[1:]:
        out = pair(out, a)
    rest = [a for a in args if not isinstance(a, Tracer)]
    if rest:
        try:
            concrete = builtin(*rest) if len(rest) > 1 else rest[0]
        except (TypeError, ValueError):  # arrays with several elements: compared element-wise
            concrete = rest[0]
            for a in rest[1:]:
                concrete = pair(concrete, a)
        out = pair(out, concrete)
    return out


def max_(*args: Any, **kwargs: Any) -> Any:
    return _extreme(args, kwargs, max, jnp.maximum)


def min_(*args: Any, **kwargs: Any) -> Any:
    return _extreme(args, kwargs, min, jnp.minimum)


def assert_(test: Any, msg: Callable[[], Any] | None, site: str) -> None:
    """``assert``; a traced condition is checked when the compiled code runs."""
    if not isinstance(test, Tracer):
        if not test:
            raise AssertionError(*(() if msg is None else (msg(),)))
        return
    import linecache

    fname, _, line = site.rpartition(":")
    text = linecache.getline(fname, int(line)).strip() if line.isdigit() else ""
    said = () if msg is None else (msg(),)
    traced, fill = _late(said)

    def check(ok: Any, *values: Any) -> None:
        if not np.all(ok):
            detail = "".join(f": {m}" for m in fill(values))
            raise AssertionError(f"assertion failed at {site}{detail}" + (f"\n    > {text}" if text else ""))

    # Under vmap both branches of a traced `if` run for every element, so the
    # assertion only counts where the code around it was really reached.
    ok = jnp.all(test)
    for reached in _PATH.preds:
        ok = jnp.logical_or(ok, jnp.logical_not(reached()))
    jax.debug.callback(check, ok, *traced)
