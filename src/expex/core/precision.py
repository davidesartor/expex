"""Mixed precision: compute in one dtype, store in another."""

import contextvars
import copy
import functools
import weakref
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from .annotations.errors import coded
from .annotations.spec import ArraySpec

#: The compute dtype of the mixed-precision body being run, if any.
REGION: contextvars.ContextVar[np.dtype | None] = contextvars.ContextVar("expex_compute", default=None)

_FLOATING: dict[Any, bool] = {}


def _floating(dtype: Any) -> bool:
    try:
        return _FLOATING[dtype]
    except (KeyError, TypeError):
        pass
    try:
        ok = bool(jnp.issubdtype(dtype, jnp.floating))
    except TypeError:
        ok = False
    try:
        _FLOATING[dtype] = ok
    except TypeError:
        pass
    return ok


def dtype_of(compute: Any, who: str = "compute_dtype") -> np.dtype | None:
    """``compute_dtype=`` as a NumPy dtype (``jnp.bfloat16``, ``"bfloat16"``, ...); None stays None."""
    if compute is None:
        return None
    try:
        dtype = np.dtype(jnp.dtype(compute))
    except TypeError:
        raise coded("EX801", TypeError(f"{who}={compute!r}: expected a float dtype such as jnp.bfloat16.")) from None
    if not _floating(dtype):
        raise coded("EX801", TypeError(f"{who}={compute!r}: the compute dtype must be a float dtype, such as jnp.bfloat16."))
    return dtype


def accepts(dtype: Any, declared: Any) -> bool:
    """Whether a value of ``dtype`` passes for an annotation of dtype ``declared`` after all."""
    region = REGION.get()
    if region is None or dtype != region:
        return False
    return _floating(declared.dtype if declared.dtype is not None else declared.example)


def _cast(x: Any, dtype: Any) -> Any:
    dt = getattr(x, "dtype", None)
    if dt is None or dt == dtype or not _floating(dt):
        return x
    return jax.lax.convert_element_type(x, dtype)


def install(f: Any, compute: Any) -> None:
    """Make the ``Fn`` ``f`` compute in ``compute_dtype``: its body is wrapped to cast in and out."""
    dtype = dtype_of(compute)
    body = getattr(f._impl, "__expex_body__", f._impl)
    f.compute_dtype = dtype
    f._impl = body if dtype is None else _wrap(f, body, dtype)


def _wrap(f: Any, body: Callable[..., Any], dtype: np.dtype) -> Callable[..., Any]:
    def mixed(*args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        outer = REGION.get()
        args, kwargs = jax.tree.map(lambda x: _cast(x, dtype), (args, kwargs))
        token = REGION.set(dtype)
        try:
            out = body(*args, **kwargs)
        finally:
            REGION.reset(token)
        return _restore(f, out, outer)

    functools.update_wrapper(mixed, body)  # keeps what the converter attached (__expex_sizes__, ...)
    mixed.__expex_body__ = body  # type: ignore[attr-defined]
    return mixed


def _restore(f: Any, out: Any, outer: np.dtype | None) -> Any:
    """Float results in the caller's compute dtype, or else in the dtype their annotation declares."""
    if f.converted:
        from .staging.flow import Edited, Updated, unstack

        out = unstack(out)
        if type(out) is Edited:  # edited arguments stay as the body computed them
            return out.with_result(_restore(f, out.result, outer))
        if type(out) is Updated:  # the annotation describes the result, not the new `self` before it
            obj = out.obj if outer is None else jax.tree.map(lambda x: _cast(x, outer), out.obj)
            return Updated(obj, _restore(f, out.result, outer))
    if f._lazy:
        f._resolve_owner()
    if f.ret.leafy:

        def visit(spec: Any, x: Any, path: str) -> Any:
            if not isinstance(spec, ArraySpec):
                return x
            target = outer if outer is not None else spec.dtype.dtype
            return x if target is None or not _floating(target) else _cast(x, target)

        try:
            return f.ret.walk(out, "return", visit)
        except Exception:  # the wrong structure: the result check says so
            return out
    if outer is not None:
        return jax.tree.map(lambda x: _cast(x, outer), out)
    return out


_GLOBAL: "weakref.WeakKeyDictionary[Any, dict[np.dtype, Any]]" = weakref.WeakKeyDictionary()
_NAMES: dict[Any, np.dtype | None] = {}


def under_config(f: Any) -> Any:
    """The ``Fn`` to run while ``expex.config.compute_dtype`` is set: ``f`` itself inside a
    mixed-precision body (it inherits the caller's dtype), else a copy of ``f`` that
    computes in the configured dtype."""
    if REGION.get() is not None:
        return f
    from .function import config

    raw = config.compute_dtype
    try:
        dtype = _NAMES[raw]
    except (KeyError, TypeError):
        dtype = dtype_of(raw, "expex.config.compute_dtype")
        try:
            _NAMES[raw] = dtype
        except TypeError:
            pass
    if dtype is None:
        return f
    variants = _GLOBAL.setdefault(f, {})
    g = variants.get(dtype)
    if g is None:
        if f._lazy:
            f._resolve_owner()
        g = variants[dtype] = copy.copy(f)
        install(g, dtype)
    return g
