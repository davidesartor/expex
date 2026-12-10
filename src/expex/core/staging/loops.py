"""Staged loops: `for` over arrays, ranges and pytrees, as `vmap`, `scan` or `while_loop`."""

import warnings
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.core import Tracer

from ... import lowering
from .. import keys
from ..annotations.errors import StageError, coded, strip_see
from .flow import (
    LOG,
    UNDEF,
    Stacked,
    _CannotLower,
    _check_carry,
    _Collector,
    _sized,
    _desc,
    _dyn,
    _is_arr,
    _probe,
    _Promote,
    _promoting,
    _same_static,
    _staged,
    _weaken,
)


class _Iter:
    """An iterable the loop lowering understands: ``n`` items built by ``make(x, i)``."""

    def __init__(
        self,
        n: Any,
        xs: Any,
        make: Callable[[Any, Any], Any],
        py: Callable[[], Any],
        layers: bool = False,
    ):
        self.n = n
        self.xs = xs
        self.make = make
        self.py = py
        self.layers = layers  # over a list of identical layers stacked by the scan_layers pass

    def __iter__(self) -> Any:
        return iter(self.py())


def _as_iter(it: Any, layers: bool = True) -> _Iter | None:
    """``it`` as an iterable the loop lowering understands, or None (Python iterates it).

    ``layers=False``: a list or tuple is never stacked (``enumerate`` would give a
    traced index where the loop as written gives Python ints).
    """
    if isinstance(it, _Iter):
        return it
    if isinstance(it, range):
        start, step = it.start, it.step
        return _Iter(len(it), (), lambda x, i: start + _weaken(i) * step, lambda: it)
    if _is_arr(it) and getattr(it, "ndim", 0) >= 1:
        return _Iter(it.shape[0], it, lambda x, i: x, lambda: it)
    if isinstance(it, Stacked):
        return _Iter(len(it), it.array, lambda x, i: x, lambda: it)
    if isinstance(it, _Rows):
        return _Iter(it.n, it.tree, lambda x, i: x, lambda: it)
    # A list or tuple is iterated as it is (the loop unrolled), unless the
    # scan_layers pass stacks a list of identical layers into one scanned pytree.
    if layers and isinstance(it, (list, tuple)) and len(it) >= 2 and lowering.enabled("scan_layers"):
        stacked = lowering.scan_layers.stack(it)
        if stacked is not None:
            return _Iter(len(it), stacked, lambda x, i: x, lambda: it, layers=True)
    return None


class _Rows:
    """The rows of a batched pytree (a struct whose arrays share a leading axis): ``for t in traj``."""

    def __init__(self, tree: Any, n: Any):
        self.tree, self.n = tree, n

    def __len__(self) -> int:
        return int(self.n)

    def __getitem__(self, i: int) -> Any:
        if not -self.n <= i < self.n:
            raise IndexError(i)
        return jax.tree.map(lambda a: a[i], self.tree)


def rows_of(it: Any) -> Any:
    """``it``, or its rows if it is a pytree that Python cannot iterate and whose arrays share a leading axis.

    Lists, tuples, dicts, arrays and anything else Python iterates keep their meaning.
    """
    if hasattr(type(it), "__iter__") or hasattr(type(it), "__getitem__"):
        return it
    leaves = jax.tree.leaves(it)
    if not leaves or not all(isinstance(x, (jax.Array, Tracer, np.ndarray)) and x.ndim >= 1 for x in leaves):
        return it
    sizes = [x.shape[0] for x in leaves]
    try:
        if not all(n == sizes[0] for n in sizes):
            return it
    except Exception:  # symbolic sizes that cannot be compared
        return it
    return _Rows(it, sizes[0])


def stack(seq: Any) -> Any:
    """Stack a list of pytrees collected in a loop into one pytree of arrays."""
    if isinstance(seq, Stacked):
        return seq.array
    seq = list(seq)
    if not seq:
        raise coded("EX211", ValueError("stack() of an empty list"))
    return jax.tree.map(lambda *xs: jnp.stack(xs), *seq)


def reversed_(it: Any) -> Any:
    it = rows_of(it)
    inner = _as_iter(it) if keys.tracing() else None
    if inner is None:
        return reversed(it)
    n = inner.n
    if isinstance(n, Tracer) and jax.tree.leaves(inner.xs):
        return reversed(it)
    return _Iter(
        n,
        jax.tree.map(lambda a: a[::-1], inner.xs),
        lambda x, i: inner.make(x, n - 1 - i),
        lambda: reversed(list(inner.py())),
        inner.layers,
    )


def range_(*args: Any) -> Any:
    lo, hi, step = (0, args[0], 1) if len(args) == 1 else (*args, 1) if len(args) == 2 else args
    if not any(isinstance(a, Tracer) for a in args):
        try:
            return range(*args)
        except TypeError:
            if not keys.tracing() or type(step) is not int:
                raise
        # a symbolic size (the prover's `T`): a loop of statically unknown but fixed length
        n = (hi - lo) if step == 1 else -(-(hi - lo) // step)
        return _Iter(n, (), lambda x, i: lo + _weaken(i) * step, lambda: range(lo, hi, step))
    if isinstance(step, Tracer):
        raise coded("EX208", StageError("range() with a traced step is not supported; make the step a Python int."))
    n = jnp.maximum(0, -(-(jnp.asarray(hi) - lo) // step))
    return _Iter(n, (), lambda x, i: lo + _weaken(i) * step, lambda: range(lo, hi, step))


def enumerate_(iterable: Any, start: int = 0) -> Any:
    it = rows_of(iterable)
    inner = _as_iter(it, layers=False) if keys.tracing() else None
    if inner is None:
        return enumerate(it, start)
    return _Iter(
        inner.n,
        inner.xs,
        lambda x, i: (_weaken(i) + start, inner.make(x, i)),
        lambda: enumerate(inner.py(), start),
        inner.layers,
    )


def zip_(*its: Any, **kw: Any) -> Any:
    its = tuple(rows_of(it) for it in its)
    # layers are stacked only where no other part gives Python ints as written (a range, enumerate's index)
    lists = not any(isinstance(it, (range, _Iter)) for it in its)
    lists = lists and not any(lowering.scan_layers.known(it) for it in its if not isinstance(it, (list, tuple)))
    inners = [_as_iter(it, layers=lists) for it in its] if keys.tracing() and not kw else [None]
    if not inners or any(i is None or isinstance(i.n, Tracer) for i in inners):
        return zip(*its, **kw)
    n = min(i.n for i in inners)  # type: ignore[union-attr]
    xs = tuple(jax.tree.map(lambda a: a[:n], i.xs) for i in inners)  # type: ignore[union-attr]
    return _Iter(
        n, xs,
        lambda x, i: tuple(inn.make(xi, i) for inn, xi in zip(inners, x)),  # type: ignore[union-attr]
        lambda: zip(*[inn.py() for inn in inners]),  # type: ignore[union-attr]
        layers=any(inn.layers for inn in inners),  # type: ignore[union-attr]
    )  # fmt: skip


def for_(
    iterable: Any,
    body_fn: Callable[..., tuple[Any, ...]],
    state: tuple[Any, ...],
    names: tuple[str, ...],
    carried: tuple[str, ...],
    live: tuple[str, ...],
    site: str,
    brk: str | None = None,
    soft: tuple[str, ...] = (),
) -> tuple[Any, ...]:
    """Run a ``for`` loop: in Python, or as ``vmap`` / ``scan`` when tracing."""
    k = keys.sub()
    brk_i = names.index(brk) if brk is not None else None
    iterable = rows_of(iterable)
    it = _as_iter(iterable) if keys.tracing() else None
    if it is not None and not isinstance(it.n, Tracer) and it.n == 0:
        return state
    if it is not None:
        if isinstance(it.n, Tracer):
            return _promoting(lambda held: _fori(it, body_fn, state, names, live, site, k, held), soft)  # type: ignore
        from ..function import config

        if not config.lower_loops:
            it = None
            LOG[site] = "for -> unrolled (config.lower_loops is off)"
    elif keys.tracing():
        LOG[site] = f"for -> unrolled (iterating over a {type(iterable).__name__})"
    if it is not None:
        try:
            return _promoting(lambda held: _lower_for(it, body_fn, state, names, carried, live, site, k, held), soft)
        except _CannotLower as e:
            LOG[site] = f"for -> unrolled ({strip_see(str(e))})"
        except StageError as e:
            if not isinstance(it.n, int):
                raise
            # A body that cannot be staged runs as written: in Python, values that the staged
            # loop would trace may be concrete (a closed-over value under eager jax.grad), and
            # an error the body really has is raised there again.
            LOG[site] = f"for -> unrolled ({strip_see(str(e)).splitlines()[0][:120]})"
        except Exception as e:  # e.g. the loop index is used as a Python int
            first = (str(e).strip().splitlines() or [""])[0]
            LOG[site] = f"for -> unrolled ({type(e).__name__}: {first[:120]})"
            if not isinstance(it.n, int):  # a symbolic length (proving) cannot be unrolled either
                raise
        _warn_unrolled(site, it.n)
    for i, item in enumerate(iterable):
        if k is None:
            state = body_fn(item, *state)
        else:
            with keys.child(k, i):
                state = body_fn(item, *state)
        if brk_i is not None and state[brk_i] is True:
            break  # a real `break`; a traced flag masks the remaining iterations instead
    return state


#: Loops longer than this that cannot be staged are unrolled with a warning (once per site).
UNROLL_QUIETLY = 16
_WARNED: set[str] = set()


def _warn_unrolled(site: str, n: Any) -> None:
    if n > UNROLL_QUIETLY and site not in _WARNED:
        _WARNED.add(site)
        why = LOG[site].removeprefix("for -> unrolled (").removesuffix(")")
        warnings.warn(
            f"the `for` loop at {site} is unrolled into {n} copies of its body: {why}. "
            f"Tracing and compiling grow with the length (expex.tools.explain(f) shows how each loop ran).",
            stacklevel=2,
        )


def _lower_for(
    it: _Iter,
    body_fn: Callable[..., tuple[Any, ...]],
    state: tuple[Any, ...],
    names: tuple[str, ...],
    carried: tuple[str, ...],
    live: tuple[str, ...],
    site: str,
    k: Any,
    held: set[str] = frozenset(),  # type: ignore[assignment]
) -> tuple[Any, ...]:
    n = it.n
    # held fixed: only calls rebind them, and only if one replaces its receiver or an argument
    pin = {i for i, name in enumerate(names) if name in held}
    # An empty list collects `append`ed values; a list of arrays that the loop
    # replaces (states = step(states)) is ordinary state, carried like an array.
    coll = [
        i for i, v in enumerate(state)
        if i not in pin and (isinstance(v, Stacked) or (isinstance(v, list) and not (v and _dyn(v))))
    ]  # fmt: skip
    for i in coll:
        if len(state[i]) != 0:
            raise _CannotLower(f"the list `{names[i]}` is not empty when the loop starts")
    last_idx = [
        i for i in range(len(state))
        if i not in coll and i not in pin and names[i] not in carried and names[i] in live
    ]
    need = [
        i for i, v in enumerate(state)
        if i not in coll and i not in pin and names[i] in carried and v is UNDEF and names[i] in live
    ]  # fmt: skip

    def first_iteration(*args: Any) -> tuple[Any, ...]:
        full = [_Collector() if j in coll else v for j, v in enumerate(args)]
        x0 = jax.tree.map(lambda a: a[0], it.xs)
        return body_fn(it.make(x0, jnp.zeros((), jnp.int32)), *full)

    if need:
        zeros = _probe(first_iteration, state, need)
        if set(zeros) != set(need):
            missing = next(i for i in need if i not in zeros)
            raise _CannotLower(f"`{names[missing]}` may be undefined after the loop")
        state = tuple(zeros.get(i, v) for i, v in enumerate(state))
    state = _sized(first_iteration, state)
    carry_idx = [
        i for i, v in enumerate(state) if i not in coll and i not in pin and names[i] in carried and _dyn(v)
    ]
    if it.layers and any(_python(state[j]) for j in carry_idx):
        # the loop as written keeps these Python values (a counter, a `break` flag): a scan would trace them
        raise _CannotLower(f"`{next(names[j] for j in carry_idx if _python(state[j]))}` is a Python value")

    info: dict[str, Any] = {}

    def step(carry: tuple[Any, ...], xi: Any) -> Any:
        x, i = xi
        args = list(state)
        for j, v in zip(carry_idx, carry):
            args[j] = v
        cs = {}
        for j in coll:
            cs[j] = args[j] = _Collector()
        for j in last_idx:
            args[j] = UNDEF
        with keys.child(k, i), _staged():
            out = body_fn(it.make(x, i), *args)
        for j, v in enumerate(out):
            if j in pin:
                if v is not state[j]:
                    raise _Promote(names[j])
            elif j in coll:
                if v is not cs[j]:
                    raise _CannotLower(f"the list `{names[j]}` is replaced inside the loop")
            elif j in carry_idx:
                if not _dyn(v):
                    raise _CannotLower(f"`{names[j]}` stops being an array inside the loop")
            elif j in last_idx:
                if not _dyn(v):
                    raise _CannotLower(f"`{names[j]}` is {_desc(v)} after an iteration")
            elif names[j] in carried and state[j] is not UNDEF and not _same_static(v, state[j]):
                raise _CannotLower(f"`{names[j]}` ({_desc(state[j])}) changes inside the loop")
        if it.layers and (any(_python(v) for j in coll for v in cs[j].items) or any(_python(out[j]) for j in last_idx)):
            raise _CannotLower("the loop collects Python values")  # the loop as written keeps them Python
        info["counts"] = {j: len(cs[j].items) for j in coll}
        ys = tuple(tuple(cs[j].items) for j in coll)
        return tuple(out[j] for j in carry_idx), (ys, tuple(out[j] for j in last_idx))

    idx = jnp.arange(n)
    init = tuple(state[j] for j in carry_idx)
    final: tuple[Any, ...] = ()
    carries = ", ".join(names[j] for j in carry_idx) or "nothing"
    if not carry_idx and lowering.enabled("vmap_loops"):
        LOG[site] = "for -> vmap (iterations are independent)"
        ys, lasts = lowering.vmap_loops.mapped(step, it.xs, idx)
    elif it.layers:  # stacked by the scan_layers pass, which also lowers the scan
        (final, (ys, lasts)), note = lowering.scan_layers.scan(step, init, (it.xs, idx), n)
        LOG[site] = f"for -> lax.scan (carries {carries}){note}"
    else:
        LOG[site] = f"for -> lax.scan (carries {carries})"
        final, (ys, lasts) = lax.scan(step, init, (it.xs, idx))

    out = list(state)
    for j, v in zip(carry_idx, final):
        out[j] = v
    for j, v in zip(last_idx, lasts):
        out[j] = jax.tree.map(lambda a: a[-1], v)
    for j, items in zip(coll, ys):
        if len(items) == 1:
            out[j] = Stacked(items[0])
        elif len(items) > 1:
            try:
                both = jax.tree.map(lambda *a: jnp.stack(a, axis=1), *items)
                out[j] = Stacked(jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:]), both))
            except Exception:
                raise _CannotLower(
                    f"`{names[j]}` receives values of different shapes in one iteration"
                ) from None
    return tuple(out)


def _python(v: Any) -> bool:
    """Whether ``v`` holds a Python number (which a staged loop would turn into an array)."""
    return any(type(x) in (bool, int, float, complex) for x in jax.tree.leaves(v))


def _fori(
    it: _Iter,
    body_fn: Callable[..., tuple[Any, ...]],
    state: tuple[Any, ...],
    names: tuple[str, ...],
    live: tuple[str, ...],
    site: str,
    k: Any,
    held: set[str] = frozenset(),  # type: ignore[assignment]
) -> tuple[Any, ...]:
    """A loop whose trip count is traced: ``lax.while_loop`` with a counter."""
    pin = {i for i, name in enumerate(names) if name in held}
    for i, v in enumerate(state):
        if isinstance(v, (list, Stacked)):
            raise coded("EX205", StageError(
                f"`{names[i]}.append(...)` runs in the `for` at {site}, whose number of "
                f"iterations is traced, so the list's length would depend on data.\n"
                f"    Preallocate an array and fill it with {names[i]}.at[i].set(...), or "
                f"make the trip count Static."
            ))
    need = [i for i, v in enumerate(state) if v is UNDEF and names[i] in live]
    if need:
        zeros = _probe(
            lambda *args: body_fn(it.make((), jnp.zeros((), jnp.int32)), *args), state, need
        )
        state = tuple(zeros.get(i, v) for i, v in enumerate(state))
    state = _sized(lambda *args: body_fn(it.make((), jnp.zeros((), jnp.int32)), *args), state)
    dyn = [i for i, v in enumerate(state) if _dyn(v) and i not in pin]

    def merge(carry: tuple[Any, ...]) -> list[Any]:
        full = list(state)
        for i, v in zip(dyn, carry):
            full[i] = v
        return full

    def body_f(c: Any) -> Any:
        i, carry = c
        with keys.child(k, i), _staged():
            out = body_fn(it.make((), i), *merge(carry))
        for j, v in enumerate(out):
            if j in dyn:
                continue
            if j in pin:
                if v is not state[j]:
                    raise _Promote(names[j])
            elif state[j] is UNDEF:
                if names[j] in live and v is not UNDEF:
                    raise coded("EX206", StageError(
                        f"`{names[j]}` is first assigned inside the `for` at {site}, whose "
                        f"number of iterations is traced, and used after it. Give it a value "
                        f"before the loop."
                    ))
            elif not _same_static(v, state[j]):
                raise coded("EX207", StageError(
                    f"`{names[j]}` ({_desc(state[j])}) changes inside the traced-length `for` "
                    f"at {site}; only arrays can change in a traced loop."
                ))
        new = tuple(out[j] for j in dyn)
        _check_carry([names[j] for j in dyn], carry, new, "for", site)
        return i + 1, new

    LOG[site] = "for -> lax.while_loop (traced number of iterations)"
    try:
        _, final = lax.while_loop(
            lambda c: c[0] < it.n, body_f, (jnp.zeros((), jnp.int32), tuple(state[i] for i in dyn))
        )
    except TypeError as e:
        e.add_note(
            f"expex: in the `for` at {site}; carried variables, in order: "
            f"{', '.join(names[i] for i in dyn)}.\n"
            f"    Each must keep the same shape and dtype on every iteration."
        )
        raise
    return tuple(merge(final))
