"""Mapping an ``@fn`` over extra leading axes: ``f.vectorize(...)``, and plain calls that need it."""

import contextvars
import inspect
import os
import re
import warnings
from typing import TYPE_CHECKING, Any, Callable

import jax
import jax.numpy as jnp
import jax.random as jr

from .. import lowering
from . import keys
from .annotations.dims import describe
from .annotations.errors import ShapeError, coded, strip_see
from .annotations.spec import KeySpec, Spec

if TYPE_CHECKING:
    from .function import Fn


class Rebatch(Exception):
    """Internal: a call's argument check failed on extra leading axes it may map over."""


class BatchWarning(UserWarning):
    """A call was mapped over extra leading axes by itself, with ``vectorize="warn"``."""


#: Files whose frames a BatchWarning skips, to point at the call that was mapped.
_SKIPPED = (os.path.dirname(os.path.dirname(__file__)), os.path.dirname(jax.__file__))


_RANK = re.compile(r"expected \d+ ax(is|es), got \d+\.")


def extra_axes(f: Fn[Any, Any], m: Any) -> bool:
    """Whether a failed argument match (a ``Mismatch``) is extra leading axes to map over."""
    rank = getattr(m.spec, "core_rank", None)
    if rank is None or not _RANK.fullmatch(m.reason):
        return False
    if isinstance(m.spec, KeySpec):
        shape = KeySpec.batch_shape(m.value)
    else:
        shape = getattr(m.value, "shape", None)
    if shape is None or len(shape) <= rank:
        return False
    return not _on_self(f, m.path)


def _on_self(f: Fn[Any, Any], path: str) -> bool:
    return path.split(".")[0].split("[")[0] == "self" and next(iter(f.params), None) == "self"


def vectorize(f: Fn[Any, Any], args: tuple[Any, ...], kwargs: dict[str, Any], auto: bool = False) -> Any:
    """Call the function with extra leading batch axes on any array argument."""
    __tracebackhide__ = True
    key = None
    original = kwargs
    if f.loose_key and "key" in kwargs:
        kwargs = dict(kwargs)
        key = kwargs.pop("key")
    try:
        ba = f._sig.bind(*args, **kwargs)
    except TypeError:
        return f._direct(args, original)  # let Python raise its own error
    what = "" if auto else ".vectorize"
    leaves, batches, bshape = batch_plan(f, ba.arguments, what, auto)
    if not bshape:
        return f._direct(args, original)
    if auto:
        f.mapped = _mapped(leaves, batches)
        if f._auto() == "warn":
            said = f"{f.name}() was mapped over extra leading axes: " + "; ".join(f.mapped) + "."
            warnings.warn(said, BatchWarning, skip_file_prefixes=_SKIPPED)

    if not keys.tracing() and lowering.enabled("compile_eager_maps"):  # run compiled, if seen before
        out = lowering.compile_eager_maps.call(f, auto, args, original)
        if out is not lowering.compile_eager_maps.UNCACHED:
            return out

    n = len(bshape)
    prepared: list[Any] = []
    levels: list[set[int]] = []
    if f.loose_key:  # one key per example
        if key is None:
            key = keys.fresh(f"{f.name}.vectorize()")
        if KeySpec.batch_shape(key):  # already one key per example
            prepared.append(jnp.broadcast_to(key, bshape))
        else:
            prepared.append(jr.split(key, bshape))
        levels.append(set(range(n)))
    for (spec, v, path), b in zip(leaves, batches):
        if isinstance(spec, KeySpec) and not b and spec.core_rank is not None and not (auto and _on_self(f, path)):
            split: Callable[[Any], Any] = lambda k: jr.split(k, bshape)  # noqa: E731
            for _ in range(spec.core_rank or 0):
                split = jax.vmap(split, out_axes=n)
            prepared.append(split(v))
            levels.append(set(range(n)))
            continue
        off = n - len(b)
        ones = tuple(i for i, s in enumerate(b) if _is_one(s))
        if ones:
            v = jnp.squeeze(jnp.asarray(v), axis=ones)
        prepared.append(v)
        levels.append({off + i for i in range(len(b)) if i not in ones})

    def core_fn(*lv: Any) -> Any:
        it = iter(lv)
        k = next(it) if f.loose_key else None
        new = f._walk(ba.arguments, lambda s, x, p: next(it))
        b2 = inspect.BoundArguments(f._sig, new)  # type: ignore[arg-type]
        return f._run(b2.args, b2.kwargs, key=k)

    g: Callable[..., Any] = core_fn
    one_call = None
    if lowering.enabled("merge_nested_maps"):
        g = lowering.merge_nested_maps.entered(core_fn)  # calls in this body may merge with this one
        one_call = lowering.merge_nested_maps.merged(g, prepared, levels, bshape, f)
    if one_call is not None:  # inside another mapped call's body: one call over both calls' axes
        g = one_call
    elif lowering.enabled("flat_dots") and lowering.flat_dots.collapsible(levels, n):
        g = lowering.flat_dots.collapsed(g, bshape, levels, f)  # all the batch axes as one
    else:
        for level in reversed(range(n)):
            in_axes = tuple(0 if level in lv else None for lv in levels)
            if any(a is not None for a in in_axes):
                g = jax.vmap(g, in_axes=in_axes)
            else:
                g = jax.vmap(g, in_axes=in_axes, axis_size=bshape[level])
    token = MAPPING.set(True)
    try:
        return g(*prepared)
    except ShapeError as e:
        if not auto:
            raise
        failed = getattr(e, "_expex_arguments", None)
        if failed is None or failed[0] is not f:
            raise
        raise _per_element(f, e, failed[1], leaves, batches) from None
    finally:
        MAPPING.reset(token)


#: Whether an expex mapped call is being traced (``lowering.flat_dots`` acts only inside one).
MAPPING: contextvars.ContextVar[bool] = contextvars.ContextVar("expex_mapping", default=False)


def batch_plan(
    f: Fn[Any, Any], arguments: Any, what: str, auto: bool = False
) -> tuple[list[tuple[Spec, Any, str]], list[tuple[Any, ...]], tuple[Any, ...]]:
    """Split each array argument's shape into batch axes + declared axes."""
    if f._lazy:
        f._resolve_owner()
    leaves: list[tuple[Spec, Any, str]] = []

    def collect(spec: Spec, v: Any, path: str) -> Any:
        leaves.append((spec, v, path))
        return v

    f._walk(arguments, collect)
    batches: list[tuple[Any, ...]] = []
    for spec, v, path in leaves:
        core = spec.core_rank  # type: ignore[attr-defined]
        if core is None or (auto and _on_self(f, path)):
            if auto:
                batches.append(())
                continue
            raise coded("EX106", TypeError(
                f"{f.name}{what}(): `{path}: {spec}` has a variadic shape, so its "
                f"batch axes cannot be told apart from its own axes."
            ))
        if isinstance(spec, KeySpec):
            shape = KeySpec.batch_shape(v) or ()
        else:
            shape = tuple(jnp.shape(v))
        nb = len(shape) - core
        batches.append(shape[:nb] if nb > 0 else ())
    try:
        bshape = tuple(jnp.broadcast_shapes(*batches)) if batches else ()
    except ValueError:
        listing = "\n".join(
            f"    {path}: {describe(v)}  = batch {_axes(b)} + {spec}"
            for (spec, v, path), b in zip(leaves, batches)
            if b
        )
        head = (
            f"{f.name}(): the arguments have extra leading axes that do not broadcast "
            f"against each other, so they cannot be mapped over."
            if auto
            else f"{f.name}{what}(): the batch axes of the arguments do not broadcast."
        )
        from .annotations.messages import verbose

        raise coded("EX105", ShapeError(f"{head}\n\n{listing}" + verbose(f))) from None
    return leaves, batches, bshape


def _axes(b: tuple[Any, ...]) -> str:
    return "[" + ", ".join(map(str, b)) + "]"


def _mapped(leaves: list[tuple[Spec, Any, str]], batches: list[tuple[Any, ...]]) -> tuple[str, ...]:
    """Each argument a call maps over: ``"`x: f32[32, 5, 8]` is a batch [32] of f32[T, D]"``."""
    return tuple(
        f"`{path}: {describe(v)}` is a batch {_axes(b)} of {spec}"
        for (spec, v, path), b in zip(leaves, batches)
        if b
    )


def _per_element(
    f: Fn[Any, Any], e: ShapeError, path: str, leaves: list[tuple[Spec, Any, str]], batches: list[tuple[Any, ...]]
) -> ShapeError:
    """The error of an automatically mapped call whose elements do not match: says what was mapped."""
    lines = strip_see(str(e)).split("\n")
    lines[0] = lines[0].removesuffix(".") + ", even with the extra leading axes mapped over."
    if len(lines) > 3 and lines[3].startswith("    received") and any(p == path and b for (_, _, p), b in zip(leaves, batches)):
        lines[3] += "  (one element)"
    note = "    Extra leading axes are mapped over automatically: " + "; ".join(_mapped(leaves, batches)) + "."
    at = 5  # after the reason (see messages.error): head, "", declared, received, "", reason
    while at < len(lines) and lines[at] != "":
        at += 1
    lines[at:at] = ["", note]
    out = coded(e.code or "EX101", ShapeError("\n".join(lines)))
    out.__notes__ = list(getattr(e, "__notes__", ()))
    return out


def _is_one(s: Any) -> bool:
    try:
        return bool(s == 1)
    except Exception:
        return False


def mapped(f: Fn[Any, Any], auto: bool = False) -> Callable[..., Any]:
    """``f.vectorize`` (or, with ``auto``, a plain call that maps), as a function with ``f``'s signature.

    For the wrappers that need a signature to find the static arguments: ``jax.jit``,
    ``jax.checkpoint`` (``@expex.fn(jit=True)``, ``remat=``, and the ``compile_eager_maps`` pass).
    """

    def vectorize_(*args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        return vectorize(f, args, kwargs, auto=auto)

    vectorize_.__signature__ = f._sig  # type: ignore[attr-defined]
    vectorize_.__name__, vectorize_.__qualname__ = "vectorize", f"{f.name}.vectorize"
    return vectorize_
