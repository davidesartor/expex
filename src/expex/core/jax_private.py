"""Every private JAX name expex uses: a JAX release that moves one fails here, at import, by name."""

import jax

try:
    from jax._src import config, core, source_info_util
    from jax._src.array import ArrayImpl
    from jax._src.export.shape_poly import InconclusiveDimensionOperation
    from jax._src.interpreters.batching import BatchTrace, BatchTracer
    from jax._src.lax.lax import _convert_element_type as convert_element_type
    from jax._src.random import prng
    from jax._src.random.threefry2x32 import threefry2x32_p, threefry_fold_in, threefry_seed, threefry_split

    is_concrete = core.is_concrete
    trace_state_clean = core.trace_state_clean
    unsafe_get_current_trace = core.unsafe_get_current_trace
    set_current_trace = core.set_current_trace
    string_or_object_state = config.string_or_object_state
except (ImportError, AttributeError) as e:  # pragma: no cover
    raise ImportError(
        f"expex uses a private JAX name that jax {jax.__version__} does not have: {e}"
    ) from e

__all__ = [
    "ArrayImpl", "BatchTrace", "BatchTracer", "InconclusiveDimensionOperation", "convert_element_type",
    "is_concrete", "prng", "set_current_trace", "source_info_util", "string_or_object_state",
    "threefry2x32_p", "threefry_fold_in", "threefry_seed", "threefry_split", "trace_state_clean",
    "unsafe_get_current_trace",
]  # fmt: skip
