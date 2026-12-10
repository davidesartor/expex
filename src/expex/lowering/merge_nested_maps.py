"""``merge_nested_maps``: a mapped call made directly in another's body, with shared weights, as one mapped call.

:func:`entered` records the trace a mapped call's body runs in; :func:`merged` makes a call in that body one
call over both calls' axes. Gradients summed over both axes may differ in the last bits. See ``docs/performance.md``.
"""

import contextvars
import math
from typing import Any, Callable

import jax
import jax.numpy as jnp

from ..core import jax_private
from . import Pass, fired, register

# Tuned on XLA:CPU (the NeRF render); no GPU or TPU data yet.
PASS = register(Pass(
    name="merge_nested_maps",
    description="a mapped call made directly in another's body with shared weights runs as one mapped call over both sets of axes",
))  # fmt: skip

#: The trace of the innermost expex mapped call whose body is being traced (see ``merged``).
_OUTER: contextvars.ContextVar[Any] = contextvars.ContextVar("expex_outer_map", default=None)


def entered(core_fn: Callable[..., Any]) -> Callable[..., Any]:
    """``core_fn``, recording the trace it runs in as the innermost expex mapped call's."""

    def body(*lv: Any) -> Any:
        token = _OUTER.set(jax_private.unsafe_get_current_trace())
        try:
            return core_fn(*lv)
        finally:
            _OUTER.reset(token)

    return body


def merged(
    g: Callable[..., Any], prepared: list[Any], levels: list[set[int]], bshape: tuple[Any, ...], fn: Any = None
) -> Callable[..., Any] | None:
    """A mapped call made in another mapped call's body, as one call over both calls' axes; or None.

    Only when:

    * the call is made in the outer call's body itself, not inside a loop, a
      ``grad``, a ``vmap`` or another transformation started there;
    * every argument mapped here is mapped over the outer axis too;
    * some array is passed whole to every element (a layer's weights): without
      one there is no dot to merge, and the call nests, so that element-wise code
      keeps the shapes, and with them the exact rounding, it had (XLA:CPU may
      contract ``a * b + c`` differently on differently shaped fusions);
    * the arguments mapped over the outer axis only, which are copied to every
      element (a ray's view direction for each of its points, as the original
      tiles it), are no bigger per element than the mapped ones.

    Otherwise None, and the calls nest.
    """
    if not prepared:
        return None
    trace = _OUTER.get()
    if not isinstance(trace, jax_private.BatchTrace) or jax_private.unsafe_get_current_trace() is not trace:
        return None
    n, size, outer = len(bshape), math.prod(bshape), trace.axis_data.size
    if not isinstance(size, int) or not isinstance(outer, int):
        return None
    plan: list[tuple[str, Any, int]] = []  # (kind, value at the outer call's parent trace, its outer axis)
    mapped_size, copied_size, shared = 0, 0, False
    for v, lv in zip(prepared, levels):
        if lv and len(lv) != n:
            return None
        ours = isinstance(v, jax_private.BatchTracer) and v._trace.tag is trace.tag
        if ours and type(v.batch_dim) is int:
            per = math.prod(jnp.shape(v.val)) // outer
            if lv:
                plan.append(("mapped", v.val, v.batch_dim))
                mapped_size += per // size
            else:
                plan.append(("copied", v.val, v.batch_dim))
                copied_size = max(copied_size, per)
        elif lv:
            return None  # mapped here, but the same for every element of the outer call
        else:
            whole = v.val if ours else v
            plan.append(("whole", whole, 0))
            shared = shared or jnp.ndim(whole) > 0
    if not shared or not mapped_size or copied_size > mapped_size:
        return None

    def one_call(*_: Any) -> Any:
        fired("merge_nested_maps", fn)
        with jax_private.set_current_trace(trace.parent_trace):
            args: list[Any] = []
            axes: list[int | None] = []
            for kind, val, axis in plan:
                if kind == "whole":
                    args.append(val)
                    axes.append(None)
                    continue
                val = jnp.moveaxis(val, axis, 0)
                if kind == "copied":
                    val = jnp.broadcast_to(val[:, None], (outer, size, *jnp.shape(val)[1:]))
                    args.append(jnp.reshape(val, (outer * size, *jnp.shape(val)[2:])))
                else:
                    args.append(jnp.reshape(val, (outer * size, *jnp.shape(val)[1 + n :])))
                axes.append(0)
            out = jax.vmap(g, in_axes=tuple(axes))(*args)
            out = jax.tree.map(lambda y: jnp.reshape(y, (outer, *bshape, *jnp.shape(y)[1:])), out)
        src = jax_private.source_info_util.current()
        return jax.tree.map(lambda y: jax_private.BatchTracer(trace, y, 0, src), out)

    return one_call
