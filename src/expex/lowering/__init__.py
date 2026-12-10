"""Lowering passes: value-preserving rewrites that make the program XLA gets faster.

The core asks :func:`settings` whether a pass is on where it could act; the settings are part of ``jax.jit``'s
cache key. This registry is all of ``lowering`` the core imports (``tests/test_layering.py``).
"""

import contextlib
import contextvars
import dataclasses
from collections.abc import Iterator, Mapping
from typing import Any

from ..core.annotations.errors import coded
from ..core.jax_private import string_or_object_state


@dataclasses.dataclass(frozen=True)
class Pass:
    """What a lowering pass declares about itself."""

    #: The name used in ``expex.config.passes``, ``@expex.fn(passes=...)`` and ``EXPEX_PASSES``.
    name: str
    #: One line: what it does.
    description: str
    #: Its knobs, with their default values.
    knobs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    #: Knob values ``expex.tools.tune`` tries (besides the pass off), by knob.
    search: Mapping[str, tuple[Any, ...]] = dataclasses.field(default_factory=dict)


#: Every pass, by name, in the order they were registered.
PASSES: dict[str, Pass] = {}


def register(p: Pass) -> Pass:
    PASSES[p.name] = p
    return p


# ---------------------------------------------------------------- settings


class Settings:
    """Explicit pass settings: name -> ``False`` (off), ``True`` (on, default knobs) or a dict of knobs.

    Hashable and compared by value: it is the value of a JAX configuration
    state that is part of the jit cache key.
    """

    __slots__ = ("items", "_hash")

    def __init__(self, items: Mapping[str, Any]):
        self.items: dict[str, Any] = dict(items)
        self._hash = hash(_frozen(self.items))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Settings) and _frozen(self.items) == _frozen(other.items)

    def __repr__(self) -> str:
        return f"Settings({self.items!r})"


def _frozen(items: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(sorted((k, tuple(sorted(v.items())) if isinstance(v, dict) else v) for k, v in items.items()))


class PassSettings(dict):  # type: ignore[type-arg]
    """``expex.config.passes``: read-only, so that every change goes through the setter."""

    def _refuse(self, *a: Any, **k: Any) -> Any:
        raise coded("EX805", TypeError(
            "expex.config.passes cannot be changed in place: assign a new mapping "
            "(expex.config.passes = {**expex.config.passes, 'flat_dots': False}) or use "
            "`with expex.config(passes={...}):`."
        ))

    __setitem__ = __delitem__ = update = pop = popitem = clear = setdefault = __ior__ = _refuse  # type: ignore[assignment]


def normalize(passes: Any, who: str = "passes") -> dict[str, Any]:
    """Pass settings checked: names known, values ``True`` / ``False`` / a dict of known knobs."""
    if passes is None:
        return {}
    if isinstance(passes, Settings):
        return dict(passes.items)
    if not isinstance(passes, Mapping):
        raise coded("EX805", TypeError(
            f"{who} must be a mapping of pass name to True, False or a dict of knobs, not {type(passes).__name__}."
        ))
    out: dict[str, Any] = {}
    for name, value in passes.items():
        p = PASSES.get(name)
        if p is None:
            raise coded("EX805", ValueError(f"{who}: there is no pass {name!r}; the passes are {', '.join(PASSES)}."))
        if value is True or value is False:
            out[name] = value
        elif isinstance(value, Mapping):
            knobs = {}
            for k, v in value.items():
                if k not in p.knobs:
                    have = ", ".join(p.knobs) or "none"
                    raise coded("EX805", ValueError(f"{who}: the pass {name!r} has no knob {k!r} (its knobs: {have})."))
                default = p.knobs[k]
                if isinstance(default, int) and not isinstance(default, bool):
                    if isinstance(v, bool) or not isinstance(v, int):
                        raise coded("EX805", TypeError(f"{who}: {name}.{k} must be an int, not {v!r}."))
                knobs[k] = v
            out[name] = knobs if knobs else True
        else:
            raise coded("EX805", TypeError(
                f"{who}: {name!r} must be True, False or a dict of knobs, not {value!r}."
            ))
    return out


def parse_env(text: str) -> dict[str, Any]:
    """``EXPEX_PASSES``: comma-separated ``-name`` (off), ``+name`` or ``name`` (on), ``name.knob=value``, ``none``."""
    out: dict[str, Any] = {}
    for raw in text.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if tok in ("none", "-all"):
            out.update({n: False for n in PASSES})
        elif tok in ("all", "+all"):
            out.update({n: True for n in PASSES})
        elif "=" in tok:
            lhs, value = tok.split("=", 1)
            name, _, knob = lhs.partition(".")
            if not knob:
                raise coded("EX805", ValueError(f"EXPEX_PASSES: {tok!r} should be name.knob=value, e.g. scan_layers.unroll_max=16."))
            prev = out.get(name)
            knobs = dict(prev) if isinstance(prev, dict) else {}
            knobs[knob] = _number(value.strip())
            out[name] = knobs
        elif tok[0] == "-":
            out[tok[1:]] = False
        else:
            out[tok.lstrip("+")] = True
    return normalize(out, "EXPEX_PASSES")


def _number(text: str) -> Any:
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(text.lower(), text)


# A configuration value that jax.jit and JAX's tracing caches key on.
_STATE: Any = string_or_object_state(
    "expex_passes_in_effect",
    None,
    "expex: the lowering passes set explicitly (expex.config.passes, @expex.fn(passes=...)).",
    include_in_jit_key=True,
    include_in_trace_context=True,
)

#: ``expex.config.passes``, normalized (set by ``Config``, through :func:`set_config`).
_CONFIG: dict[str, Any] = {}


def set_config(passes: Any) -> PassSettings:
    """``expex.config.passes = passes``: checked, and made the settings in effect outside any function's own."""
    global _CONFIG
    items = normalize(passes, "expex.config.passes")
    _CONFIG = items
    _STATE.set_global(Settings(items) if items else None)
    return PassSettings(items)


def current() -> dict[str, Any]:
    """The explicit settings in effect here: a function's own over ``expex.config.passes``."""
    v = _STATE.value
    return v.items if isinstance(v, Settings) else {}


def key() -> Any:
    """A hashable value for cache keys: the explicit settings in effect (None when there are none)."""
    return _STATE.value


def enter(own: Mapping[str, Any]) -> Any:
    """Make ``own`` settings (normalized) the ones in effect, over those in effect now; :func:`leave` undoes it."""
    return _STATE.swap_local(Settings({**current(), **own}))


def leave(token: Any) -> None:
    _STATE.set_local(token)


@contextlib.contextmanager
def scope(own: Mapping[str, Any] | None) -> Iterator[None]:
    """While tracing code with settings of its own (``@expex.fn(passes=...)``, ``expex.tools.tune``)."""
    if not own:
        yield
        return
    token = enter(own)
    try:
        yield
    finally:
        leave(token)


def settings(name: str) -> dict[str, Any] | None:
    """The knobs of pass ``name`` if it is on here (for the code being traced), else None."""
    p = PASSES[name]
    v = current().get(name, True)
    if v is False:
        return None
    if v is True:
        return dict(p.knobs)
    return {**p.knobs, **v}


def enabled(name: str) -> bool:
    return settings(name) is not None


def resolved(own: Mapping[str, Any] | None = None) -> dict[str, dict[str, Any] | None]:
    """Every pass's knobs (None when off), with ``own`` settings over those in effect here."""
    with scope(normalize(own) if own else None):
        return {name: settings(name) for name in PASSES}


# ------------------------------------------------------------ what fired

#: While tracing with :func:`record`: where each firing is also collected.
_SINK: contextvars.ContextVar[list[tuple[str, dict[str, Any]]] | None] = contextvars.ContextVar("expex_passes_sink", default=None)
#: False while a tool traces a function on abstract sizes (the prover): nothing is recorded.
_RECORDING: contextvars.ContextVar[bool] = contextvars.ContextVar("expex_passes_recording", default=True)


def fired(name: str, fn: Any = None, **info: Any) -> None:
    """Pass ``name`` acted, while tracing. Trace time only.

    Recorded on every ``@expex.fn`` call being traced (and on ``fn``, the function a
    mapped call maps), for ``expex.tools.explain``: a count per pass, and for numbers in
    ``info`` the largest seen. A new trace of a function replaces what its last one
    recorded.
    """
    sink = _SINK.get()
    if sink is not None:
        sink.append((name, info))
    if not _RECORDING.get():
        return
    from ..core.staging.ops import CALLS

    stack = CALLS.stack
    trace = stack[0] if stack else None  # the outermost call: one per trace
    fns = [f for _, f in stack]
    if fn is not None:
        fns.append(fn)
    for f in fns:
        d = getattr(f, "__dict__", None)
        if d is None:
            continue
        rec = d.get("_passes_fired")
        if rec is None or (trace is not None and rec[0] is not None and rec[0] is not trace):
            rec = d["_passes_fired"] = [trace, {}]
        elif rec[0] is None:
            rec[0] = trace
        entry = rec[1].setdefault(name, {"count": 0})
        entry["count"] += 1
        for k, v in info.items():
            entry[k] = max(entry.get(k, v), v)


def last_fired(fn: Any) -> dict[str, dict[str, Any]]:
    """What :func:`fired` recorded for ``fn`` the last time it was traced: pass name -> counts."""
    rec = getattr(fn, "__dict__", {}).get("_passes_fired")
    return {k: dict(v) for k, v in rec[1].items()} if rec else {}


@contextlib.contextmanager
def record() -> Iterator[list[tuple[str, dict[str, Any]]]]:
    """Collect every pass that fires inside the block, as ``(name, info)``."""
    sink: list[tuple[str, dict[str, Any]]] = []
    token = _SINK.set(sink)
    try:
        yield sink
    finally:
        _SINK.reset(token)


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """Record nothing on the functions traced inside (the prover's symbolic traces)."""
    token = _RECORDING.set(False)
    try:
        yield
    finally:
        _RECORDING.reset(token)


# The passes, in the order explain and tune list them. Each module registers itself.
from . import flat_dots  # noqa: E402
from . import merge_nested_maps  # noqa: E402
from . import scan_layers  # noqa: E402
from . import vmap_loops  # noqa: E402
from . import cheap_selects  # noqa: E402
from . import compile_eager_maps  # noqa: E402  # fmt: skip

__all__ = [
    "PASSES", "Pass", "PassSettings", "Settings", "cheap_selects", "compile_eager_maps", "current", "enabled",
    "enter", "fired", "flat_dots", "leave", "key", "last_fired", "merge_nested_maps", "normalize", "parse_env",
    "quiet", "record", "register", "resolved", "scan_layers", "scope", "set_config", "settings", "vmap_loops",
]  # fmt: skip
