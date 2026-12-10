"""``expex.tools.explain(f)``: what expex made of a function, and what it did with it.

One printable object with the signature as expex reads it (sizes, derived
sizes, constraints), the options in effect, how each converted statement ran
(``if -> lax.cond``, ``for -> lax.scan (carries h)``, read from
``staging.flow.LOG``), the lowering passes (on for this backend, and fired when
last traced: ``lowering.last_fired``) and the prover's verdict. The parts stay
available as attributes: ``.signature``, ``.options``, ``.flow``, ``.passes``,
``.check``, ``.mapped`` (what the last call mapped by itself mapped over), and ``.source``, the
code that runs once the control flow is converted.
"""

import functools
import inspect
import linecache
import textwrap
import typing
from typing import Any

from ..core.annotations import sym
from ..core.annotations.errors import coded
from ..core.function import BoundFn, Fn, config, unwrap
from .prove import Report


class Explain:
    """What ``expex.tools.explain(f)`` returns: ``print`` it, or read its parts."""

    def __init__(self, target: Any):
        self.target = target
        self.fn: Fn[Any, Any] = target.fn if isinstance(target, BoundFn) else target
        if self.fn._lazy:
            self.fn._resolve_owner()

    @property
    def signature(self) -> str:
        """The signature as expex reads it: ``attend[B, T, D](q: f32[B, T, D], ...) -> f32[B, T, T]``."""
        return self.fn.signature

    @property
    def shapes(self) -> dict[str, str]:
        """Each checked parameter, and ``"return"``, as expex reads its annotation: ``{"q": "f32[B, T, D]"}``."""
        f = self.fn
        out = {name: str(p.spec) for name, p in f.params.items() if p.spec.leafy}
        if f.ret.leafy:
            out["return"] = str(f.ret)
        return out

    @property
    def sizes(self) -> dict[str, int | str | None]:
        """Each size declared: its value if fixed (``R: Literal[6]``), its expression if the body defines it (``K = D // H``), else None.

        A method lists its class's sizes first; ``*B`` is any number of axes.
        """
        f = self.fn
        owner = getattr(f, "_owner_cls", None)
        out: dict[str, int | str | None] = {}
        for tp in (*getattr(owner, "__type_params__", ()), *getattr(f.raw, "__type_params__", ())):
            star = "*" if isinstance(tp, typing.TypeVarTuple) else ""
            out[star + tp.__name__] = getattr(sym.fixed_param(tp), "size", None)
        return {**out, **{name: e.src for name, e in f.defs.items()}}

    @property
    def constraints(self) -> tuple[str, ...]:
        """The leading asserts on sizes, as written: ``("T >= 2",)``."""
        return tuple(w.src for w in self.fn.where)

    @property
    def location(self) -> str:
        """Where the function is defined, as ``file:line``."""
        return self.fn.location

    @property
    def options(self) -> dict[str, Any]:
        """The options in effect: those of ``@expex.fn``, with the settings they default to resolved."""
        f = self.fn
        compute = f.compute_dtype if f.compute_dtype is not None else config.compute_dtype
        return {
            "jit": config.jit if f.jit is None else f.jit,
            "vectorize": f._auto(),
            "random": f.random,
            "remat": f.remat,
            "donate": f.donate,
            "compute_dtype": getattr(compute, "__name__", compute),
        }

    @property
    def mapped(self) -> tuple[str, ...]:
        """What the last call mapped by itself mapped over, one line per argument (empty: none was)."""
        return self.fn.mapped

    @property
    def flow(self) -> dict[int, str]:
        """How each converted ``if`` / ``while`` / ``for`` last ran, by line number.

        For example ``{12: "for -> lax.scan (carries h)", 15: "if -> lax.cond"}``.
        Statements that have only run as plain Python (not traced) are not listed.
        """
        from ..core.staging.flow import LOG

        raw = self.fn.raw
        try:
            code = raw.__code__  # type: ignore[attr-defined]
            lines, start = inspect.getsourcelines(raw)
        except (OSError, TypeError, AttributeError):
            return {}
        out = {}
        prefix = code.co_filename + ":"
        for site, how in LOG.items():
            if site.startswith(prefix):
                try:
                    line = int(site[len(prefix) :])
                except ValueError:
                    continue
                if start <= line < start + len(lines):
                    out[line] = how
        return dict(sorted(out.items()))

    @property
    def source(self) -> str:
        """The code that runs: the function with its control flow converted, or as written if it was not."""
        if self.fn.converted:
            return self.fn.converted_source
        return textwrap.dedent(inspect.getsource(self.fn.raw))

    @property
    def passes(self) -> dict[str, dict[str, Any]]:
        """The lowering passes: whether each is on for this function, and if it fired.

        ``{name: {"on": bool, "knobs": {...}, "fired": n}}``: ``on`` and ``knobs`` as they
        would be resolved now (the function's own ``passes=``, then ``expex.config.passes``,
        else on with its default knobs), ``fired`` how many times the pass
        acted while the function was last traced (0 if it did not, or was never traced).
        """
        from .. import lowering

        fired = lowering.last_fired(self.fn)
        out = {}
        for name, knobs in lowering.resolved(self.fn.passes).items():
            out[name] = {"on": knobs is not None, "knobs": knobs or {}, "fired": fired.get(name, {}).get("count", 0)}
        return out

    @functools.cached_property
    def check(self) -> Report:
        """The prover's report (``expex.tools.prove(f)``), computed when first asked for."""
        from .prove import prove

        return prove(self.target)

    def __str__(self) -> str:
        f = self.fn
        passes = self.passes  # before proving, whose traces record nothing for the passes
        mapped = self.mapped
        check = self.check  # first: proving traces the function, which records how it stages
        out = [self.signature, f"  defined at {self.location}"]
        for k, e in f.defs.items():
            out.append(f"  {k} = {e}")
        for w in f.where:
            out.append(f"  where {w}")
        opts = self.options
        out.append("  options: " + ", ".join(f"{k}={v!r}" for k, v in opts.items()))
        if f.converted:
            flow = self.flow
            out.append("  control flow: converted" + ("" if flow else " (nothing traced yet)"))
            path = getattr(getattr(f.raw, "__code__", None), "co_filename", "")
            for line, how in flow.items():
                src = linecache.getline(path, line).strip()
                out.append(f"    line {line}: {src}" if src else f"    line {line}")
                out.append(f"      {how}")
        else:
            out.append(f"  control flow: not converted ({f.convert_note})")
        for i, what in enumerate(mapped):
            out.append(("  mapped by itself when last traced: " if i == 0 else "    ") + what)
        out.extend(_passes_lines(passes, lowering_fired(f)))
        out.append("  check: " + "\n    ".join(str(check).splitlines()))
        return "\n".join(out)

    __repr__ = __str__

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:
        p.text(str(self))


def lowering_fired(f: Fn[Any, Any]) -> dict[str, dict[str, Any]]:
    from .. import lowering

    return lowering.last_fired(f)


def _passes_lines(passes: dict[str, dict[str, Any]], fired: dict[str, dict[str, Any]]) -> list[str]:
    """``passes on: ...`` and ``passes fired ...``, for ``Explain.__str__``."""
    from .. import lowering

    def knobs(k: dict[str, Any]) -> str:
        return f" ({', '.join(f'{a}={b}' for a, b in k.items())})" if k else ""

    on = [name + knobs(p["knobs"]) for name, p in passes.items() if p["on"]]
    off = [name for name, p in passes.items() if not p["on"]]
    line = "  passes on: " + (", ".join(on) or "none")
    if off:
        line += "; off: " + ", ".join(off)
    done = []
    for name, rec in fired.items():
        extra = f", lists of up to {rec['layers']} layers" if "layers" in rec else ""
        done.append(f"{name} x{rec['count']}{extra}")
    return [line, "  passes fired when last traced: " + (", ".join(done) or "none")]


def explain(f: Any) -> Explain:
    """What expex made of ``f``, and what it did with it.

    ``print(expex.tools.explain(f))`` shows the signature with its sizes (and the sizes
    defined and constrained in the body), the options in effect (``jit``,
    ``vectorize``, ``random``, ``remat``, ``donate``, ``compute_dtype``), how each
    converted statement was staged, the lowering passes on for it on this
    backend and those that fired when it was last traced, and the prover's result. ``f`` is an
    ``@expex.fn`` function, a method of a struct (bound or not), or one wrapped
    by ``remat=`` or ``jax.jit``.
    """
    g = unwrap(f)
    if not isinstance(g, (Fn, BoundFn)):
        raise coded("EX705", TypeError(
            f"expex.tools.explain needs an @expex.fn function, not {type(f).__name__}: decorate it with @expex.fn first."
        ))
    return Explain(g)
