"""``expex.mask``: a pytree of booleans chosen by the annotations, for optax and Equinox."""

from typing import Any, Callable

import jax

from ..core.annotations.spec import ArraySpec, fields, struct_spec


def mask(tree: Any, where: Callable[[str, ArraySpec], bool]) -> Any:
    """A pytree of the structure of ``tree``: ``where(path, spec)`` for each annotated array."""

    def one(x: Any) -> Any:
        spec = struct_spec(type(x))
        parts = [] if spec is None else fields(spec, x)  # arrays matched by identity: nothing is rebuilt
        chosen = {id(v): bool(where(p, s)) for p, s, v in parts if isinstance(s, ArraySpec)}
        return jax.tree.map(lambda v: chosen.get(id(v), False), x)

    return jax.tree.map(one, tree, is_leaf=lambda x: struct_spec(type(x)) is not None)
