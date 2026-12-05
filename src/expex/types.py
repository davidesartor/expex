"""The classes behind expex's functions and tools, for ``isinstance`` checks and type hints.

::

    from expex.types import Fn, Report

    def check_all(fs: list[Fn]) -> list[Report]:
        return [expex.prove(f) for f in fs]

``Fn``, ``BoundFn``
    What ``@expex.fn`` makes (``jit=True`` / ``remat=`` wrap it: ``f.__wrapped__``),
    and an ``@fn`` method bound to an instance.
``Explain``, ``Report``, ``Reports``, ``Cost``, ``Summary``, ``Diff``, ``Diagram``, ``Inspect``, ``Watch``
    What ``expex.explain``, ``expex.prove`` (of a function; of a module), ``expex.cost``,
    ``expex.summary``, ``expex.diff``, ``expex.diagram``, ``expex.inspect`` and
    ``expex.debug.watch`` return.
``ConfigWarning``
    The warning for a config entry that looks like a misspelt size or field.
``Arr``, ``Num``, ``Inexact``, ``Complex``, ``UInt``
    Dtype categories for annotations, less common than ``expex.Float``, ``Int``
    and ``Bool``: any dtype, any number, float or complex, complex, unsigned.
    jaxtyping's ``Shaped``, ``Num``, ``Inexact`` read as these.
"""

from ._diagram import Diagram
from .annotations.types import Arr, Complex, Inexact, Num, UInt
from .function import BoundFn, Fn
from .modules import ConfigWarning
from .tools.cost import Cost
from .tools.diff import Diff
from .tools.explain import Explain
from .tools.inspect import Inspect
from .tools.prove import Report, Reports
from .tools.summary import Summary
from .tools.watch import Watch

__all__ = [
    "Fn", "BoundFn",
    "Explain", "Report", "Reports", "Cost", "Summary", "Diff", "Diagram", "Inspect", "Watch",
    "ConfigWarning",
    "Arr", "Num", "Inexact", "Complex", "UInt",
]  # fmt: skip
