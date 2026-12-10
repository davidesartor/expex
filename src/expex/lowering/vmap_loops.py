"""``vmap_loops``: a staged ``for`` whose iterations are independent runs as one ``vmap``.

Independent: the converter carries no variable from one iteration to the next. See ``docs/performance.md``.
"""

from typing import Any, Callable

import jax

from . import Pass, fired, register

# What expex did before the pass layer, on XLA:CPU; no GPU or TPU data yet.
PASS = register(Pass(
    name="vmap_loops",
    description="a staged for loop whose iterations carry nothing from one to the next runs as one vmap, not a lax.scan",
))  # fmt: skip


def mapped(step: Callable[..., Any], xs: Any, idx: Any) -> Any:
    """``step((), (x, i))`` on every element of ``xs`` (and index of ``idx``) at once: what a scan's ``ys`` would be."""
    fired("vmap_loops")
    _, ys = jax.vmap(lambda x, i: step((), (x, i)))(xs, idx)
    return ys
