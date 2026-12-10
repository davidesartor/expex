"""The classes behind expex's functions and tools, for ``isinstance`` checks and type hints.

::

    from expex.types import Fn, Report

    def check_all(fs: list[Fn]) -> list[Report]:
        return [expex.tools.prove(f) for f in fs]

``Fn``, ``BoundFn``
    What ``@expex.fn`` makes (``remat=`` wraps it: ``f.__wrapped__``),
    and an ``@fn`` method bound to an instance.
``Explain``, ``Report``, ``Reports``, ``Cost``, ``Summary``, ``Diff``, ``Diagram``, ``Inspect``, ``Watch``, ``Tuning``
    What ``expex.tools.explain``, ``expex.tools.prove`` (of a function; of a module),
    ``expex.tools.cost``, ``expex.tools.summary``, ``expex.tools.diff``,
    ``expex.tools.diagram``, ``expex.tools.inspect``, ``expex.debug.watch`` and
    ``expex.tools.tune`` return.
``Padded``
    What a data-dependent length gives (``x[mask]``, ``expex.Padded(n)``): ``values``,
    ``count`` and masked reductions.
``ConfigWarning``
    The warning for a config entry that looks like a misspelt size or field.
``Arr``, ``Num``, ``Inexact``, ``Complex``, ``UInt``
    Dtype categories for annotations, less common than ``expex.Float``, ``Int``
    and ``Bool``: any dtype, any number, float or complex, complex, unsigned.
    jaxtyping's ``Shaped``, ``Num``, ``Inexact`` read as these.
"""

from .core.annotations.types import Arr, Complex, Inexact, Num, UInt
from .core.function import BoundFn, Fn
from .core.modules import ConfigWarning
from .core.staging.flow import Padded
from .tools.cost import Cost
from .tools.debug.watch import Watch
from .tools.diagram import Diagram
from .tools.diff import Diff
from .tools.explain import Explain
from .tools.inspect import Inspect
from .tools.prove import Report, Reports
from .tools.summary import Summary
from .lowering.tune import Tuning

__all__ = [
    "Fn", "BoundFn",
    "Explain", "Report", "Reports", "Cost", "Summary", "Diff", "Diagram", "Inspect", "Watch", "Tuning",
    "ConfigWarning", "Padded",
    "Arr", "Num", "Inexact", "Complex", "UInt",
]  # fmt: skip
