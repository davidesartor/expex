"""``expex.tools.tune``: try the lowering passes' switches and knobs on the real device, report the fastest.

Each pass on or off, and the knob values a pass lists (``Pass.search``), pruned
before anything is compiled: a pass that does not act on the function is not
varied, and settings that give the same program are one variant. Each variant is
compiled, checked against the default's results and timed in interleaved rounds.
"""

import copy
import dataclasses
import inspect
import itertools
import statistics
import time
from typing import Any, Callable

import jax
import jax.random as jr
import numpy as np

from .. import lowering
from ..core.annotations.errors import coded
from ..core.function import BoundFn, Fn, static_argnames, unwrap


@dataclasses.dataclass
class Variant:
    """One setting of the passes that ``expex.tools.tune`` tried."""

    #: How it differs from the default settings: ``"default"``, ``"-flat_dots scan_layers.unroll_max=4"``.
    label: str
    #: The settings, explicit for every pass, as ``@expex.fn(passes=...)`` takes them.
    passes: dict[str, Any]
    #: Seconds to trace, lower and compile it.
    compile_s: float = float("nan")
    #: Seconds per call: the best round, and the median.
    run_s: float = float("nan")
    median_s: float = float("nan")
    #: The default variant's best time over this one's (above 1: faster).
    speedup: float = float("nan")
    #: ``"ok"``, or why it was discarded (results differ, or it failed).
    status: str = "ok"
    #: Its traced program (while tuning only).
    traced: Any = dataclasses.field(default=None, repr=False, compare=False)


@dataclasses.dataclass
class Tuning:
    """What ``expex.tools.tune`` returns: ``print`` it for the table, ``.best`` for the settings it chose."""

    #: The function's name.
    name: str
    #: ``jax.default_backend()`` and the device it timed on.
    backend: str
    device: str
    #: Every variant tried, the default first.
    variants: list[Variant]
    #: The settings chosen: the fastest variant's, or the default's unless another beats it by ``min_speedup``.
    best: dict[str, Any]
    #: The label of the chosen variant.
    chosen: str
    #: Rounds timed per variant.
    rounds: int

    @property
    def default(self) -> dict[str, Any]:
        """The settings of the default variant (the passes' defaults, and ``expex.config.passes``)."""
        return self.variants[0].passes

    def __str__(self) -> str:
        head = (
            f"expex.tools.tune: {self.name} on {self.backend} ({self.device}), "
            f"{len(self.variants)} variants, best of {self.rounds} rounds"
        )
        width = max(len("variant"), *(len(v.label) for v in self.variants))
        lines = [head, f"  {'variant':{width}}  {'compile':>9}  {'run (best)':>10}  {'median':>10}  {'speedup':>7}"]
        for v in self.variants:
            mark = "  <- best" if v.label == self.chosen else ""
            if v.status != "ok":
                lines.append(f"  {v.label:{width}}  {_secs(v.compile_s):>9}  {'-':>10}  {'-':>10}  {'-':>7}  {v.status}")
                continue
            lines.append(
                f"  {v.label:{width}}  {_secs(v.compile_s):>9}  {_secs(v.run_s):>10}  {_secs(v.median_s):>10}  {v.speedup:>6.2f}x{mark}"
            )
        lines.append(f"  best: {self.chosen}")
        return "\n".join(lines)

    __repr__ = __str__

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:
        p.text(str(self))


def _secs(s: float) -> str:
    if s != s:  # NaN
        return "-"
    if s >= 1:
        return f"{s:.2f} s"
    if s >= 1e-3:
        return f"{s * 1e3:.2f} ms"
    return f"{s * 1e6:.1f} us"


def tune(
    f: Any,
    *args: Any,
    kwargs: dict[str, Any] | None = None,
    rounds: int = 10,
    warmup: int = 2,
    max_variants: int = 32,
    rtol: float = 1e-4,
    min_speedup: float = 1.03,
) -> Tuning:
    """Try the lowering passes on ``f(*args)`` on this device, and pick the fastest.

    ::

        result = expex.tools.tune(model.__call__, model, x)
        print(result)                                   # compile and run time of each variant
        fast = expex.fn(Model.__call__, passes=result.best)

    ``f`` is an ``@expex.fn`` function (a method, bound or not, or one wrapped by
    ``jit=True``), called on ``args`` (and ``kwargs``) as it will be in use. Each
    variant is compiled, checked against the default settings' results (the
    largest difference of each output, relative to its largest value, at most
    ``rtol``; integers and booleans exactly), warmed up ``warmup`` times and timed
    over ``rounds`` interleaved rounds. ``.best`` is the fastest variant's
    settings, unless it beats the default by less than ``min_speedup``.
    """
    target = unwrap(f)
    if isinstance(target, BoundFn):
        g: Fn[Any, Any] = target.fn
        args = (target.obj, *args)
    elif isinstance(target, Fn):
        g = target
    else:
        raise coded("EX705", TypeError(
            f"expex.tools.tune needs an @expex.fn function, not {type(f).__name__}: decorate it with @expex.fn first."
        ))
    if rounds < 1 or warmup < 0 or max_variants < 1:
        raise coded("EX806", ValueError(
            f"expex.tools.tune(rounds={rounds}, warmup={warmup}, max_variants={max_variants}): "
            f"rounds and max_variants must be at least 1, warmup at least 0."
        ))
    kwargs = dict(kwargs or {})
    if g.loose_key:
        kwargs.setdefault("key", jr.key(0))  # the same draws in every variant
    if g._lazy:
        g._resolve_owner()
    try:
        bound = g._sig.bind(*args, **{k: v for k, v in kwargs.items() if k != "key" or not g.loose_key})
    except TypeError as e:
        raise coded("EX806", TypeError(f"expex.tools.tune({g.name}, ...): the arguments do not fit its signature: {e}")) from None
    key_arg = kwargs.get("key") if g.loose_key else None
    static = set(static_argnames(g))
    fixed = {n: v for n, v in bound.arguments.items() if n in static}
    dyn = {n: v for n, v in bound.arguments.items() if n not in static}
    order = list(bound.arguments)

    def runner(h: Fn[Any, Any]) -> Callable[..., Any]:
        def run(dyn: dict[str, Any], key: Any) -> Any:
            b = inspect.BoundArguments(g._sig, {n: fixed[n] if n in fixed else dyn[n] for n in order})  # type: ignore[arg-type]
            extra = {"key": key} if key is not None else {}
            return h(*b.args, **b.kwargs, **extra)

        return run

    def with_passes(passes: dict[str, Any] | None) -> Fn[Any, Any]:
        h = copy.copy(g)
        vars(h).pop("_passes_fired", None)
        h.passes = passes
        return h

    variants = _variants(g, runner, with_passes, dyn, key_arg, max_variants)
    default = variants[0]
    compiled: dict[str, Any] = {}
    reference = None
    for v in variants:
        try:
            t = time.perf_counter()
            c = v.traced.lower().compile()
            v.compile_s += time.perf_counter() - t  # traced (in _variants), lowered and compiled
            v.traced = None
            out = jax.block_until_ready(c(dyn, key_arg))
        except Exception as e:  # noqa: BLE001 - reported in the table
            if v is default:
                raise
            v.status = f"discarded: failed ({type(e).__name__}: {str(e).splitlines()[0][:80] if str(e) else ''})"
            continue
        if reference is None:
            reference = out
        else:
            diff = _differs(reference, out, rtol)
            if diff:
                v.status = f"discarded: results differ ({diff})"
                continue
        compiled[v.label] = c
    live = [v for v in variants if v.label in compiled]
    for _ in range(warmup):
        for v in live:
            jax.block_until_ready(compiled[v.label](dyn, key_arg))
    times: dict[str, list[float]] = {v.label: [] for v in live}
    for r in range(rounds):
        for v in live[r % len(live) :] + live[: r % len(live)]:  # each round starts with another variant
            c = compiled[v.label]
            t = time.perf_counter()
            jax.block_until_ready(c(dyn, key_arg))
            times[v.label].append(time.perf_counter() - t)
    for v in live:
        v.run_s, v.median_s = min(times[v.label]), statistics.median(times[v.label])
    for v in live:
        v.speedup = default.run_s / v.run_s
    # faster at the best round by min_speedup, and at the median too: not a winner by noise alone
    better = [v for v in live if v.speedup >= min_speedup and v.median_s < default.median_s]
    chosen = min(better, key=lambda v: v.run_s) if better else default
    device = jax.devices()[0].device_kind
    return Tuning(g.name, jax.default_backend(), device, variants, dict(chosen.passes), chosen.label, rounds)


# ------------------------------------------------------------------ variants


def _explicit(resolved: dict[str, dict[str, Any] | None]) -> dict[str, Any]:
    """Resolved knobs (None: off) as settings for ``passes=``: every pass named, tuned knobs spelt out."""
    out: dict[str, Any] = {}
    for name, knobs in resolved.items():
        p = lowering.PASSES[name]
        if knobs is None:
            out[name] = False
        elif p.search or knobs != dict(p.knobs):
            out[name] = dict(knobs)
        else:
            out[name] = True
    return out


def _variants(
    g: Fn[Any, Any],
    runner: Callable[[Fn[Any, Any]], Callable[..., Any]],
    with_passes: Callable[[dict[str, Any] | None], Fn[Any, Any]],
    dyn: dict[str, Any],
    key: Any,
    max_variants: int,
) -> list[Variant]:
    """The variants to try: the default settings first, then by how many passes differ from them."""
    default = lowering.resolved(g.passes)
    # one trace with every pass on (each knob at its most permissive tuned value): what acts on this function
    probe: dict[str, Any] = {}
    for name, p in lowering.PASSES.items():
        probe[name] = {k: max(vals) for k, vals in p.search.items()} or True

    def trace(settings: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        with lowering.record() as events:  # a fresh key: nothing cached from an earlier trace is reused
            jax.jit(runner(with_passes({**settings, "_probe": next(_PROBES)}))).trace(dyn, key)
        return events

    events = trace(probe)
    acting = {name for name, _ in events}
    for name in sorted(acting):  # one pass can hide another (merged calls leave no dots to flatten)
        events += trace({**probe, name: False})
    acting = {name for name, _ in events}
    layers = sorted({info["layers"] for name, info in events if name == "scan_layers" and "layers" in info})

    choices: list[list[tuple[str, dict[str, Any] | None]]] = []
    for name, p in lowering.PASSES.items():
        here = default[name]
        if name not in acting:
            choices.append([(name, here)])  # it does nothing here: not varied
            continue
        options: list[dict[str, Any] | None] = [here, None]
        if p.search:
            for knob, values in p.search.items():
                for value in values:
                    options.append({**p.knobs, **(here or {}), knob: value})
        seen: dict[Any, dict[str, Any] | None] = {}
        for o in options:
            behaviour = _behaviour(name, o, layers)
            if behaviour not in seen:
                seen[behaviour] = o
        choices.append([(name, o) for o in seen.values()])
    combos = [dict(c) for c in itertools.product(*choices)]
    combos.sort(key=lambda c: sum(c[n] != default[n] for n in c))  # stable: the default first
    out: list[Variant] = []
    programs: set[str] = set()
    for c in combos:  # settings that give the same program are one variant (the one closest to the default)
        if len(out) == max_variants:
            break
        v = Variant(_label(c, default), _explicit(c))
        t = time.perf_counter()
        v.traced = jax.jit(runner(with_passes(v.passes))).trace(dyn, key)
        v.compile_s = time.perf_counter() - t
        program = str(v.traced.jaxpr)
        if program not in programs:
            programs.add(program)
            out.append(v)
    return out


_PROBES = itertools.count()


def _behaviour(name: str, knobs: dict[str, Any] | None, layers: list[int]) -> Any:
    """What a setting does to this function: settings that act on the same things are one variant."""
    if knobs is None:
        return None
    if name == "scan_layers":  # the stacks it unrolls
        return tuple(n for n in layers if n <= knobs["unroll_max"])
    return tuple(sorted(knobs.items()))


def _label(c: dict[str, dict[str, Any] | None], default: dict[str, dict[str, Any] | None]) -> str:
    parts = []
    for name, knobs in c.items():
        was = default[name]
        if knobs == was:
            continue
        if knobs is None:
            parts.append(f"-{name}")
        elif was is None and knobs == lowering.PASSES[name].knobs:
            parts.append(f"+{name}")
        else:
            changed = {k: v for k, v in knobs.items() if (was or {}).get(k) != v} or knobs
            parts.append(" ".join(f"{name}.{k}={v}" for k, v in changed.items()))
    return " ".join(parts) or "default"


def _differs(a: Any, b: Any, rtol: float) -> str:
    """Why two results differ ("" if they agree): structure, shape or dtype, or values beyond ``rtol``."""
    ta: Any
    tb: Any
    la, ta = jax.tree.flatten(a)
    lb, tb = jax.tree.flatten(b)
    if ta != tb:
        return "a different structure"
    worst = 0.0
    for x, y in zip(la, lb):
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape or x.dtype != y.dtype:
            return f"{x.dtype}{list(x.shape)} vs {y.dtype}{list(y.shape)}"
        if not np.issubdtype(x.dtype, np.inexact):
            if not np.array_equal(x, y):
                return "integer or boolean values"
            continue
        if np.array_equal(x, y, equal_nan=True):
            continue
        if not np.array_equal(np.isfinite(x), np.isfinite(y)):
            return "NaN or inf in other places"
        fin = np.isfinite(x)
        scale = float(np.max(np.abs(x[fin]))) if fin.any() else 0.0
        err = float(np.max(np.abs(x[fin].astype(np.float64) - y[fin]))) / (scale or 1.0)
        worst = max(worst, err)
    return f"largest difference {worst:.1e} of the largest value" if worst > rtol else ""


__all__ = ["Tuning", "Variant", "tune"]
