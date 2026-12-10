"""``cheap_selects``: a traced two-way choice computed outright and selected, instead of a ``lax.cond``.

``"masked"`` when the condition is mapped (JAX's own NaN-safe select, built here), ``"plain"`` when both branches
are small and give only booleans or integers; never with effects in a branch. See ``docs/performance.md``.
"""

import math
from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax import lax
from jax.core import Tracer

from ..core.jax_private import BatchTracer as _BatchTracer
from . import Pass, fired, register

# Tuned on XLA:CPU (Connect Four's `and` chains, mapped `if`s in mctx);
# no GPU or TPU data yet.
PASS = register(Pass(
    name="cheap_selects",
    description="a traced if / and / or whose branches are small and int/bool-valued, or whose condition is mapped, "
                "becomes a select instead of lax.cond",
    knobs={"eqns": 32, "elements": 4096},
))  # fmt: skip

#: Primitives that make a branch worth skipping at run time (or that ``_cheap`` cannot see into).
_COSTLY = {"while", "scan", "cond", "dot_general", "conv_general_dilated", "custom_jvp_call", "custom_vjp_call"}


def selectable(pred: Any, jaxprs: list[Any], eqns: int, elements: int) -> str | None:
    """How a traced choice can be a ``select`` of both branches (``"masked"`` or ``"plain"``), or None."""
    kind = getattr(getattr(pred, "dtype", None), "kind", None)
    if kind not in ("b", "i", "u") or any(closed.effects for closed in jaxprs):
        return None
    if isinstance(pred, _BatchTracer) and getattr(pred, "batch_dim", None) is not None:
        return "masked"
    for closed in jaxprs:
        if any(getattr(a, "dtype", None) is None or a.dtype.kind not in "biu" for a in closed.out_avals):
            return None
    budget = [eqns, elements]
    return "plain" if all(_cheap(closed.jaxpr, budget) for closed in jaxprs) else None


def _cheap(jaxpr: Any, budget: list[int]) -> bool:
    """Whether ``jaxpr`` fits in ``budget`` (equations, output elements), which it uses up."""
    for e in jaxpr.eqns:
        if e.primitive.name in _COSTLY:
            return False
        budget[0] -= 1
        budget[1] -= sum(math.prod(getattr(v.aval, "shape", ())) for v in e.outvars)
        if budget[0] < 0 or budget[1] < 0:
            return False
        for p in e.params.values():
            sub = getattr(p, "jaxpr", p)
            if hasattr(sub, "eqns") and not _cheap(sub, budget):
                return False
    return True


def select(
    pred: Any,
    jaxprs: list[Any],
    replay: Callable[..., Callable[[], tuple[Any, ...]]],
    eqns: int,
    elements: int,
) -> tuple[Any, ...] | None:
    """Both branches' values and a ``select`` between them; None where the pass does not apply.

    ``jaxprs`` are the two branches, traced; ``replay(k, consts=None)`` replays branch ``k``.
    """
    how = selectable(pred, jaxprs, eqns, elements)
    if how is None:
        return None
    out = _select(pred, jaxprs, replay, masked=how == "masked")
    if out is not None:
        fired("cheap_selects")
    return out


def _select(
    pred: Any, jaxprs: list[Any], replay: Callable[..., Callable[[], tuple[Any, ...]]], masked: bool
) -> tuple[Any, ...] | None:
    """Both branches' values and a ``select`` between them; None if their types differ."""
    from ..core.staging.flow import _truth, _weak

    taken = _truth(pred)
    if masked:  # as JAX's batching rule of `cond`: a branch's inputs carry no gradient where it is not taken
        branches = []
        for k, on in ((0, lambda: taken), (1, lambda: ~taken)):
            consts = list(jaxprs[k].consts)
            masks = [i for i, c in enumerate(consts) if isinstance(c, Tracer) and jnp.issubdtype(c.dtype, jnp.inexact)]
            if masks:
                where = on()
                for i in masks:
                    consts[i] = lax.select(where, consts[i], lax.stop_gradient(consts[i]))
            branches.append(replay(k, consts)())
    else:
        branches = [replay(0)(), replay(1)()]
    out: list[Any] = []
    ta: Any
    tb: Any
    for a, b in zip(*branches):
        la, ta = jax.tree.flatten(a)
        lb, tb = jax.tree.flatten(b)
        if ta != tb:
            return None
        xs: list[Any] = []
        for x, y in zip(la, lb):
            if x is y and isinstance(x, Tracer):  # the same traced value either way: as lax.cond forwards it
                xs.append(x)
                continue
            x, y = _array(x), _array(y)
            if jnp.shape(x) != jnp.shape(y) or x.dtype != y.dtype or _weak(x) != _weak(y):
                return None
            xs.append(lax.select(taken, x, y))
        out.append(jax.tree.unflatten(ta, xs))
    return tuple(out)


def _array(x: Any) -> Any:
    """A value replayed from a jaxpr as an array: a literal comes back as a Python or NumPy scalar."""
    return x if isinstance(x, (jax.Array, Tracer)) else jnp.asarray(x)
