"""``flat_dots``: inside expex mapped calls, dots get one batch axis.

:func:`collapsed` maps several batch axes as one flattened axis; :func:`_rule` replaces JAX's batching rule of
``dot_general`` while an expex mapped call is traced. Trace time only. See ``docs/performance.md``.
"""

import math
from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax.interpreters import batching as batching_rules

from . import Pass, fired, register, settings

# Tuned on XLA:CPU (ViT and NeRF gradients); no GPU or TPU data yet.
PASS = register(Pass(
    name="flat_dots",
    description="inside expex mapped calls, a dot whose mapped axes sit next to its free axes gets one batch axis",
))  # fmt: skip


def collapsible(levels: list[set[int]], n: int) -> bool:
    """Whether a call mapped over ``n`` batch axes can be mapped over them as one axis.

    Every argument has all of them or none (a broadcast axis keeps the nested maps).
    """
    return n > 1 and any(levels) and all(not lv or len(lv) == n for lv in levels)


def collapsed(core_fn: Callable[..., Any], bshape: tuple[Any, ...], levels: list[set[int]], fn: Any = None) -> Callable[..., Any]:
    """``core_fn`` mapped over the leading axes ``bshape`` of the batched arguments, as one flattened axis."""
    n, size = len(bshape), math.prod(bshape)
    batched = [bool(lv) for lv in levels]
    mapped = jax.vmap(core_fn, in_axes=tuple(0 if b else None for b in batched))

    def g(*lv: Any) -> Any:
        fired("flat_dots", fn, axes=n)
        flat = [jnp.reshape(v, (size, *jnp.shape(v)[n:])) if b else v for v, b in zip(lv, batched)]
        return jax.tree.map(lambda y: jnp.reshape(y, (*bshape, *jnp.shape(y)[1:])), mapped(*flat))

    return g


def _rule(axis_data: Any, args: Any, dims: Any, **params: Any) -> Any:
    """JAX's batching rule of ``dot_general``, merging the mapped axis into the free axes next to it (see above)."""
    from ..core.batching import MAPPING

    if MAPPING.get() and settings("flat_dots") is not None:
        out = _flat_dot_general(args, dims, **params)
        if out is not None:
            fired("flat_dots")
            return out
    return _jax_rule(axis_data, args, dims, **params)


def _flat_dot_general(args: Any, dims: Any, *, dimension_numbers: Any, **params: Any) -> Any:
    (lc, rc), (lb, rb) = dimension_numbers
    if lb or rb or (dims[0] is None) == (dims[1] is None):
        return None  # dot batch axes, or both operands mapped: JAX's rule makes the axis a batch axis
    if params.get("out_sharding") is not None or params.get("reduction_order") is not None:
        return None
    side = 0 if dims[0] is not None else 1
    x, bd = args[side], dims[side]
    if type(bd) is not int:
        return None
    contract = lc if side == 0 else rc
    rank = jnp.ndim(x) - 1  # without the mapped axis
    free = [d for d in range(rank) if d not in contract]
    if not free:
        return None  # one free axis after mapping already
    # the mapped axis and the free axes, in x's own axis order: they must be adjacent
    group = sorted([bd] + [d + (d >= bd) for d in free])
    start = group[0]
    if group != list(range(start, start + len(group))):
        return None
    shape = jnp.shape(x)
    sizes = shape[start : start + len(group)]
    merged = jnp.reshape(x, (*shape[:start], math.prod(sizes), *shape[start + len(group) :]))
    k = len(group) - 1
    new_contract = tuple(c + (c >= bd) for c in contract)
    new_contract = tuple(c if c < start else c - k for c in new_contract)
    if side == 0:
        numbers = ((new_contract, rc), ((), ()))
        out = jax.lax.dot_general(merged, args[1], numbers, precision=params.get("precision"),
                                  preferred_element_type=params.get("preferred_element_type"))  # fmt: skip
        at = 0  # the lhs's one free axis comes first
    else:
        numbers = ((lc, new_contract), ((), ()))
        out = jax.lax.dot_general(args[0], merged, numbers, precision=params.get("precision"),
                                  preferred_element_type=params.get("preferred_element_type"))  # fmt: skip
        at = jnp.ndim(out) - 1  # after the lhs's free axes
    oshape = jnp.shape(out)
    out = jnp.reshape(out, (*oshape[:at], *sizes, *oshape[at + 1 :]))
    return out, at + group.index(bd)


_jax_rule = batching_rules.fancy_primitive_batchers[jax.lax.dot_general_p]
batching_rules.fancy_primitive_batchers[jax.lax.dot_general_p] = _rule
