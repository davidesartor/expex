"""Axes by name: ``x.sum(T)``, ``jax.nn.softmax(x, axis=T)`` inside an ``@fn``."""

import ast
import math
import typing
from typing import Any

import jax.numpy as jnp

from ..annotations.dims import DConst, DExpr, DName, DVar, _same, describe
from ..annotations.errors import ShapeError, coded
from ..annotations.sym import fixed_param
from ..annotations.types import Dim

#: Keyword arguments that take axes.
AXIS_KEYWORDS = frozenset({"axis", "axes", "source", "destination", "axis1", "axis2"})
#: Array methods whose positional arguments are axes.
AXIS_METHODS = frozenset({
    "sum", "mean", "max", "min", "prod", "std", "var", "any", "all", "argmax", "argmin",
    "cumsum", "cumprod", "squeeze", "swapaxes", "transpose", "ptp", "nansum", "nanmean",
})  # fmt: skip

_SEEN: dict[tuple[str, str, int], Any] = {}


def axis_name(v: Any) -> str | None:
    """The axis a value names, or None if it is not an axis name."""
    if isinstance(v, typing.TypeVar):
        return v.__name__
    if isinstance(v, typing.TypeVarTuple):
        return "*" + v.__name__
    if typing.get_origin(v) is typing.Unpack:  # `*B` in a call or a tuple
        return axis_name(typing.get_args(v)[0])
    if isinstance(v, type) and issubclass(v, Dim) and v is not Dim:
        return v.__name__
    return None


def _size_of(name: str, env: Any, fn: Any) -> Any:
    """The size ``name`` has in this call: bound by the arguments, or defined (H = heads)."""
    if env is None:
        return None
    if name in env.dims:
        return env.dims[name]
    expr = getattr(fn, "defs", {}).get(name)
    if expr is None:
        return None
    values = {n: _size_of(n, env, fn) for n in expr.names}  # R = H // G, with G = groups
    return None if any(v is None for v in values.values()) else expr(values)


def dim_(name: str) -> Any:
    """A size defined in the body (``H = heads``): a name for it, like a type parameter."""
    return typing.TypeVar(name)  # type: ignore[misc]  # pyright: ignore[reportGeneralTypeIssues]


def lifted_(i: int) -> bool:
    """Is the body's ``i``-th leading assert checked as a constraint (so the body skips it)?"""
    from .ops import CALLS

    return bool(CALLS.stack) and i in getattr(CALLS.stack[-1][1], "_lifted", ())


def call_() -> Any:
    """The running ``@fn`` call, for the functions defined in its body to see its sizes."""
    from .ops import CALLS

    return CALLS.stack[-1] if CALLS.stack else None


def size_(name: Any, call: Any = None) -> Any:
    """``T`` used as a value inside an ``@fn``: its size in the current call."""
    from .ops import CALLS

    n = axis_name(name)
    if n is None:
        return name  # not a size name after all (e.g. rebound in an enclosing scope)
    if call is None and not CALLS.stack:
        raise coded("EX407", ShapeError(
            f"the size {n} is only known inside an @fn call."
        ))
    env, fn = call or CALLS.stack[-1]
    if n.startswith("*"):
        if n[1:] in env.vars:
            return tuple(env.vars[n[1:]])
    else:
        v = _size_of(n, env, fn)
        if v is not None:
            return v
        if isinstance(name, type) and issubclass(name, Dim) and name.size is not None:
            return name.size  # a fixed size (class Rows(Dim, size=6)) is known everywhere
        if isinstance(name, typing.TypeVar) and (size := _fixed_size(name)) is not None:
            return size  # def f[R: Literal[6]]: R is 6 everywhere
    raise coded("EX407", ShapeError(
        f"{getattr(fn, 'name', '?')}(): the size {n.lstrip('*')} is not known in this call: only sizes that appear in "
        f"the arguments, or are computed from them in an annotation, are known inside "
        f"the body."
    ))


def named_(
    target: Any, attr: str | None, args: tuple[Any, ...], kwargs: dict[str, Any], site: str, var: str | None,
    call: Any = None,
) -> Any:
    """Call ``target.attr(*args, **kwargs)`` (or ``target(...)``) with axis names resolved."""
    __tracebackhide__ = True
    if attr is not None:
        f, arr = getattr(target, attr), target
        args = tuple(_axes(a, arr, site, var, call) for a in args)
    else:
        f, arr = target, args[0] if args else None
        if isinstance(arr, (list, tuple)) and arr:
            arr = arr[0]
    kwargs = {k: _axes(v, arr, site, var, call) if k in AXIS_KEYWORDS else v for k, v in kwargs.items()}
    return f(*args, **kwargs)


def _axes(v: Any, arr: Any, site: str, var: str | None, call: Any = None) -> Any:
    if isinstance(v, (tuple, list)) and any(axis_name(x) for x in v):
        out: list[int] = []
        for x in v:
            r = _axes(x, arr, site, var, call)
            out.extend(r if isinstance(r, tuple) else (r,))
        return tuple(out)
    name = axis_name(v)
    return v if name is None else resolve(name, arr, site, var, _fixed_size(v), call)


def _fixed_size(v: Any) -> int | None:
    """The size of a fixed axis name: ``class Rows(Dim, size=6)``, or ``def f[R: Literal[6]]``'s R."""
    if isinstance(v, typing.TypeVar):
        dim = fixed_param(v)
        return None if dim is None else getattr(dim, "size")
    return getattr(v, "size", None)


def resolve(name: str, arr: Any, site: str, var: str | None, fixed: int | None = None, call: Any = None) -> Any:
    """The position of axis ``name`` in ``arr`` (a tuple for a variadic name)."""
    from .ops import CALLS

    shape = tuple(jnp.shape(arr))
    env, fn = call or (CALLS.stack[-1] if CALLS.stack else (None, None))

    # 1. the variable's annotation
    spec = None
    if isinstance(var, str) and env is not None:
        spec = env.locals.get(var)
        if spec is None and fn is not None and var in fn.params:
            spec = fn.params[var].spec
    dims = getattr(spec, "dims", None)
    if dims is not None:
        pos = _from_dims(name, dims, getattr(spec, "var_index", None), len(shape), env)
        if pos is not None:
            return pos
    names = _given_names(arr, var, env)
    if names is not None and len(names) == len(shape) and names.count(name) == 1:
        return names.index(name)
    var = var if isinstance(var, str) else None

    # 2. the sizes
    where = f"{var or 'the array'}: {describe(arr)}"
    if name.startswith("*"):
        raise coded("EX408", ShapeError(
            f"{site}: cannot tell where {name} is in `{where}`. Annotate it "
            f"(`{var or 'y'}: f32[{name}, ...] = ...`)."
        ))
    size = _size_of(name, env, fn)
    if size is None:
        size = fixed  # class Rows(Dim, size=6)
    if size is None:
        raise coded("EX408", ShapeError(
            f"{site}: axis {name} is not bound in this call, so `{where}` cannot be "
            f"searched for it. Is {name} a dimension of the signature?"
        ))
    found = [i for i, s in enumerate(shape) if s is size or _same(s, size)]
    key = (site, name, len(shape))
    if len(found) == 1:
        _SEEN[key] = found[0]
        return found[0]
    seen = _SEEN.get(key)
    if seen is not None and len(found) > 1 and seen in found:
        return seen
    if not found:
        raise coded("EX408", ShapeError(f"{site}: `{where}` has no axis of size {name} = {size}."))
    raise coded("EX408", ShapeError(
        f"{site}: `{where}` has several axes of size {name} = {size} "
        f"(axes {', '.join(map(str, found))}), so the name does not say which one. "
        f"Annotate the value (`{var or 'y'}: f32[...] = ...`), with a different name "
        f"for each axis."
    ))


def fmt(dims: tuple[Any, ...]) -> str:
    return "[" + ", ".join(map(str, dims)) + "]"


def _from_dims(name: str, dims: tuple[Any, ...], var_index: int | None, rank: int, env: Any) -> Any:
    star = name.startswith("*")
    base = name[1:] if star else name
    if sum(isinstance(d, DName) and d.name == base for d in dims) > 1:
        raise coded("EX408", ShapeError(
            f"{name} names more than one axis of `{fmt(dims)}`, so it cannot pick one. "
            f"Give the axes different names, e.g. f32[T, S] with S for the second."
        ))
    for i, d in enumerate(dims):
        if star and isinstance(d, DVar) and d.name == base:
            n = len(env.vars.get(base, ())) if env is not None else rank - (len(dims) - 1)
            return tuple(range(i, i + n))
        if not star and (isinstance(d, DName) and d.name == base or isinstance(d, DConst) and d.label == base):
            if var_index is not None and i > var_index:
                return i - len(dims)  # counted from the end, past the variadic
            return i
    return None


def einsum(*operands: Any, to: Any) -> Any:
    """Contract arrays by their axis names: ``expex.einsum(q, k, to=(B, T, S))``."""
    return einsum_(operands, (None,) * len(operands), to, "expex.einsum")


def einsum_(operands: tuple[Any, ...], variables: tuple[str | None, ...], to: Any, site: str, call: Any = None) -> Any:
    """``expex.einsum`` with the operands' variable names (passed by the converter)."""
    __tracebackhide__ = True
    from .ops import CALLS

    if call is None and not CALLS.stack:
        raise coded("EX409", ShapeError("expex.einsum() finds axes by name, so it only works inside an @fn."))
    env, fn = call or CALLS.stack[-1]
    out_groups = _target_groups(to, env)
    outs = [" * ".join(g) for g in out_groups]
    twice = sorted({n for n in outs if outs.count(n) > 1})
    if twice:
        raise coded("EX409", ShapeError(
            f"{site}: {', '.join(twice)} appears more than once in `to`. Two axes need two "
            f"names: annotate a copy of the operand with another one, e.g. "
            f"`h2: f32[T, E] = h` for `to=(D, E)`."
        ))
    letters: dict[str, str] = {}
    sizes: dict[str, Any] = {}
    specs = []
    for x, var in zip(operands, variables):
        names = [" * ".join(g) for g in _operand_groups(x, var, env, fn, site)]  # a product axis is one axis
        for n, s in zip(names, jnp.shape(x)):
            if n in sizes and not (sizes[n] is s or _same(sizes[n], s)):
                raise coded("EX409", ShapeError(
                    f"{site}: axis {n} has size {sizes[n]} in one operand and {s} in "
                    f"`{var or 'another'}: {describe(x)}`."
                ))
            sizes.setdefault(n, s)
            letters.setdefault(n, chr(ord("a") + len(letters)))
        specs.append("".join(letters[n] for n in names))
    missing = [n for n in outs if n not in letters]
    if missing:
        raise coded("EX409", ShapeError(f"{site}: `to` names {', '.join(missing)}, which no operand has."))
    out = jnp.einsum(",".join(specs) + "->" + "".join(letters[n] for n in outs), *operands)
    return _named_result(out, out_groups, env)


def _named_result(out: Any, groups: list[list[str]], env: Any) -> Any:
    """Remember the axis names of an ``einsum`` / ``rearrange`` result, as if it were annotated."""
    env.locals[id(out)] = (out, [g[0] if len(g) == 1 else tuple(g) for g in groups])
    return out


def _given_names(x: Any, var: Any, env: Any) -> list[str] | None:
    """Names the converter read off the expression (``to=`` of a nested einsum), or that ``x`` was made with."""
    groups = _given_groups(x, var, env)
    return None if groups is None or any(len(g) > 1 for g in groups) else [g[0] for g in groups]


def _given_groups(x: Any, var: Any, env: Any) -> list[list[str]] | None:
    """Like ``_given_names``, with a product axis (a rearrange to ``H * K``) as its factors."""
    if isinstance(var, tuple):
        return [[n] for n in var]
    hit = env.locals.get(id(x)) if env is not None else None
    if hit is None or hit[0] is not x:
        return None
    return [list(n) if isinstance(n, tuple) else [n] for n in hit[1]]


def _target_groups(to: Any, env: Any) -> list[list[str]]:
    """The names of each axis in ``to``: several for a product axis, ``(T, (H, K))``."""
    groups: list[list[str]] = []
    for v in to if isinstance(to, (tuple, list)) else (to,):
        groups += [_names(v, env)] if isinstance(v, (tuple, list)) else [[n] for n in _names((v,), env)]
    return groups


def _names(items: Any, env: Any) -> list[str]:
    out: list[str] = []
    for v in items:
        n = axis_name(v)
        if n is None:
            raise coded("EX409", TypeError(f"expex.einsum(to=...) takes size names (B, T, ...), not {v!r}"))
        if n.startswith("*"):
            out += [f"{n}{i}" for i in range(len(env.vars.get(n[1:], ())))]
        else:
            out.append(n)
    return out


def _annotated_dims(var: str | None, env: Any, fn: Any) -> tuple[Any, ...] | None:
    """The dims a variable (or ``self.w``, a field) is annotated with."""
    if var is None:
        return None
    head, _, field = var.partition(".")
    spec = env.locals.get(head)
    if spec is None and fn is not None and head in getattr(fn, "params", {}):
        spec = fn.params[head].spec
    if field:
        spec = getattr(spec, "fields", {}).get(field)
    return getattr(spec, "dims", None)


def _factors(d: Any) -> list[str] | None:
    """The names of a product axis, ``H * K``: [H, K]. None for any other dim."""

    def names(node: ast.AST) -> list[str] | None:
        if isinstance(node, ast.Name):
            return [node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            left, right = names(node.left), names(node.right)
            return None if left is None or right is None else left + right
        return None

    return names(d.expr._tree) if isinstance(d, DExpr) else None


def _operand_groups(x: Any, var: Any, env: Any, fn: Any, site: str) -> list[list[str]]:
    """The names of each axis of an operand: several for a product axis (``f32[T, H * K]``)."""
    given = _given_groups(x, var, env)
    if given is not None and len(given) == jnp.ndim(x):
        return given
    dims = _annotated_dims(var, env, fn) if isinstance(var, str) else None
    if dims is not None and any(_factors(d) for d in dims):
        groups: list[Any] = []
        for d in dims:
            if isinstance(d, DVar):
                groups += [[f"*{d.name}{i}"] for i in range(len(env.vars.get(d.name, ())))]
            else:
                groups.append([d.name] if type(d) is DName else _factors(d))
        if all(groups) and len(groups) == jnp.ndim(x):
            return groups
    return [[n] for n in _operand_names(x, var, env, fn, site)]


def _operand_names(x: Any, var: str | None, env: Any, fn: Any, site: str) -> list[str]:
    """The axis names of one operand: from its annotation, else from its sizes."""
    shape = tuple(jnp.shape(x))
    names = _given_names(x, var, env)
    if names is not None and len(names) == len(shape):
        return names
    var = var if isinstance(var, str) else None
    dims = _annotated_dims(var, env, fn)
    if dims is not None:
        out: list[str] = []
        for d in dims:
            if isinstance(d, DVar):
                out += [f"*{d.name}{i}" for i in range(len(env.vars.get(d.name, ())))]
            elif isinstance(d, DName):
                out.append(d.name)
            else:
                break  # a literal or computed size: fall back to the sizes
        else:
            if len(out) == len(shape):
                return out
    # by size: each axis must match exactly one size of the call
    known = {n: s for n, s in env.dims.items() if not n.startswith("_")}
    for n, e in getattr(fn, "defs", {}).items():
        v = _size_of(n, env, fn)
        if v is not None:
            known[n] = v
    out = []
    for i, s in enumerate(shape):
        hits = [n for n, v in known.items() if v is s or _same(v, s)]
        if len(hits) != 1:
            what = "no size of this call" if not hits else f"{' and '.join(hits)} alike"
            raise coded("EX408", ShapeError(
                f"{site}: axis {i} of `{var or 'an operand'}: {describe(x)}` has size {s}, "
                f"which matches {what}. Annotate the operand to name its axes: "
                f"`{var or 'y'}: f32[...] = ...`."
            ))
        out.append(hits[0])
    return out


def rearrange(x: Any, *, to: Any) -> Any:
    """Move, split and merge axes by name: ``x.rearrange(H, T, K)`` in an ``@fn``, or with ``to=``."""
    return rearrange_(x, None, to, "expex.rearrange")


def rearrange_(x: Any, var: str | None, to: Any, site: str, call: Any = None) -> Any:
    """``expex.rearrange`` with the operand's variable name (passed by the converter)."""
    __tracebackhide__ = True
    from .ops import CALLS

    if call is None and not CALLS.stack:
        raise coded("EX409", ShapeError("expex.rearrange() finds axes by name, so it only works inside an @fn."))
    env, fn = call or CALLS.stack[-1]
    # each axis is a group of names: one, or the factors of a product axis (H * K)
    src_groups = _operand_groups(x, var, env, fn, site)
    tgt_groups = _target_groups(to, env)
    src, tgt = [n for g in src_groups for n in g], [n for g in tgt_groups for n in g]
    size = {g[0]: s for g, s in zip(src_groups, jnp.shape(x)) if len(g) == 1}
    for n in src + tgt:
        if n not in size:
            v = _size_of(n, env, fn)
            if v is None:
                raise coded("EX407", ShapeError(f"{site}: the size {n} is not known in this call."))
            size[n] = v
    new, gone = [n for n in tgt if n not in src], [n for n in src if n not in tgt]
    # the finest axes: source axes, with the one(s) being split replaced by their parts
    if len(gone) == 1 and len(new) > 1 and all(n not in src for n in new):
        fine = [m for n in src for m in (new if n == gone[0] else [n])]
        target = tgt  # a split
    elif len(new) == 1 and len(gone) > 1:
        fine = src
        target = [m for n in tgt for m in (gone if n == new[0] else [n])]  # a merge
    elif not new and not gone:
        fine, target = src, tgt  # a transpose
    else:
        raise coded("EX409", ShapeError(
            f"{site}: cannot rearrange [{', '.join(src)}] to [{', '.join(tgt)}]: one axis may be "
            f"split into several new ones, or several merged into one new one, per call."
        ))
    y = jnp.reshape(x, tuple(size[n] for n in fine))
    y = jnp.transpose(y, tuple(fine.index(n) for n in target))
    out = jnp.reshape(y, tuple(math.prod(size[n] for n in g) for g in tgt_groups))
    return _named_result(out, tgt_groups, env)
