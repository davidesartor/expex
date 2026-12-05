"""``expex.explain(f)``: what expex made of a function, and what it did with it.

One printable object with the signature as expex reads it (sizes, derived
sizes, constraints), the options in effect, how each converted statement ran
(``if -> lax.cond``, ``for -> lax.scan (carries h)``, read from
``staging.flow.LOG``) and the prover's verdict. The parts stay available as
attributes: ``.signature``, ``.options``, ``.flow``, ``.check``.
"""

import functools
import inspect
import linecache
from typing import Any

from ..annotations.errors import coded
from ..function import BoundFn, Fn, config, unwrap
from .prove import Report


class Explain:
    """What ``expex.explain(f)`` returns: ``print`` it, or read its parts."""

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
    def location(self) -> str:
        """Where the function is defined, as ``file:line``."""
        return self.fn.location

    @property
    def options(self) -> dict[str, Any]:
        """The options in effect: those of ``@expex.fn``, with the settings they default to resolved."""
        f = self.fn
        compute = f.compute if f.compute is not None else config.compute
        return {
            "jit": f.jit,
            "vectorize": f._auto(),
            "random": f.random,
            "remat": f.remat,
            "donate": f.donate,
            "compute": getattr(compute, "__name__", compute),
        }

    @property
    def flow(self) -> dict[int, str]:
        """How each converted ``if`` / ``while`` / ``for`` last ran, by line number.

        For example ``{12: "for -> lax.scan (carries h)", 15: "if -> lax.cond"}``.
        Statements that have only run as plain Python (not traced) are not listed.
        """
        from ..staging.flow import LOG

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

    @functools.cached_property
    def check(self) -> Report:
        """The prover's report (``expex.prove(f)``), computed when first asked for."""
        from .prove import prove

        return prove(self.target)

    def __str__(self) -> str:
        f = self.fn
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
        out.append("  check: " + "\n    ".join(str(check).splitlines()))
        return "\n".join(out)

    __repr__ = __str__

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:
        p.text(str(self))


def explain(f: Any) -> Explain:
    """What expex made of ``f``, and what it did with it.

    ``print(expex.explain(f))`` shows the signature with its sizes (and the sizes
    defined and constrained in the body), the options in effect (``jit``,
    ``vectorize``, ``random``, ``remat``, ``donate``, ``compute``), how each
    converted statement was staged, and the prover's result. ``f`` is an
    ``@expex.fn`` function, a method of a struct (bound or not), or one wrapped
    by ``jit=True`` / ``remat=`` / ``jax.jit``.
    """
    g = unwrap(f)
    if not isinstance(g, (Fn, BoundFn)):
        raise coded("EX705", TypeError(
            f"expex.explain needs an @expex.fn function, not {type(f).__name__}: decorate it with @expex.fn first."
        ))
    return Explain(g)
