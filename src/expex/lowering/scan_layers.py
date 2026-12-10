"""``scan_layers``: a loop over a list of identical layers is one ``lax.scan``, unrolled when short.

:func:`stack` gives the layers a leading axis; :func:`scan` unrolls up to ``unroll_max`` layers with an
``optimization_barrier`` between them. See ``docs/performance.md``.
"""

from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax import lax
from jax.core import Tracer

from ..core.jax_private import is_concrete
from . import Pass, fired, register, settings

# Unrolled up to 32 layers: tuned on XLA:CPU
# (benchmarks/results/compile-cpu-2026-11-23.md, as of commit 2891a76, and benchmarks/unroll.py);
# no GPU or TPU data yet.
PASS = register(Pass(
    name="scan_layers",
    description="a loop over a list of identical layers is one lax.scan over them stacked; "
                "stacks of up to `unroll_max` layers are unrolled when compiled, with a barrier between layers",
    knobs={"unroll_max": 32},
    search={"unroll_max": (0, 4, 16, 32, 64)},
))  # fmt: skip


def stack(items: Any) -> Any:
    """A list of pytrees with identical structure, shapes and dtypes, stacked into one pytree; or None.

    Only lists of arrays: a list holding Python numbers, strings or functions is
    iterated as it is, and so is one whose values are known while tracing (under
    an eager ``jax.grad``, say), which the loop as written may use in Python.
    """
    first_tree: Any
    first_leaves, first_tree = jax.tree.flatten(items[0])
    if not first_leaves or not all(isinstance(x, jax.Array) for x in first_leaves):
        return None
    if known(items):
        return None
    sig = [(x.shape, x.dtype) for x in first_leaves]
    for item in items[1:]:
        leaves, tree = jax.tree.flatten(item)
        if tree != first_tree or len(leaves) != len(sig):
            return None
        if any(not isinstance(x, jax.Array) or (x.shape, x.dtype) != s for x, s in zip(leaves, sig)):
            return None
    fired("scan_layers", layers=len(items))
    return jax.tree.map(lambda *xs: jnp.stack(xs), *items)


def known(tree: Any) -> bool:
    """Whether some traced value in ``tree`` has a value known while tracing (under an eager ``jax.grad``)."""
    return any(isinstance(x, Tracer) and is_concrete(x) for x in jax.tree.leaves(tree))


def scan(step: Callable[..., Any], init: Any, xs: Any, n: Any) -> tuple[Any, str]:
    """``lax.scan(step, init, xs)`` over ``n`` stacked layers, unrolled up to ``unroll_max``; and a note for ``explain``.

    Unrolled, ``step`` gets an ``optimization_barrier`` on what one layer passes to
    the next (:func:`between_layers`). With a barrier between the layers, the
    unrolled program also compiles faster than the rolled one, for gradients of
    stacks up to at least 32 layers; a forward pass alone compiles a little slower
    (0.86 s against 0.62 s for 32 ViT-Ti blocks).
    """
    knobs = settings("scan_layers")
    if knobs is not None and isinstance(n, int) and n <= knobs["unroll_max"]:
        return lax.scan(between_layers(step), init, xs, unroll=True), f", unrolled when compiled ({n} identical layers)"
    return lax.scan(step, init, xs), f" ({n} identical layers)"


def between_layers(step: Callable[..., Any]) -> Callable[..., Any]:
    """``step`` with an ``optimization_barrier`` on what one layer passes to the next.

    For a scan unrolled over layers: the values are unchanged, but XLA keeps each
    layer's output as it is instead of fusing the layers' element-wise work into
    one another. Without it, the backward pass of a deep stack (ViT-Ti's 12
    blocks) has XLA:CPU recompute the residual stream's gradient inside every
    layer's fusions, which grows with the square of the depth: twice the
    compile time of the rolled loop, for no gain at run time. With it, the
    unrolled stack compiles faster than the rolled loop up to at least 64 layers
    and runs as fast as without it (benchmarks/results/compile-cpu-2026-11-23.md as of
    commit 2891a76).
    """

    def barred(carry: tuple[Any, ...], xi: Any) -> Any:
        new, out = step(carry, xi)
        leaves, tree = jax.tree.flatten(new)
        arrays = [k for k, v in enumerate(leaves) if isinstance(v, (jax.Array, Tracer))]
        for k, v in zip(arrays, lax.optimization_barrier([leaves[k] for k in arrays])):
            leaves[k] = v
        return jax.tree.unflatten(tree, leaves), out

    return barred
