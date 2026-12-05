"""Debugging tools that work on the traced program rather than on guesses.

``find_nan(f, *args)``
    Runs the function one operation at a time and reports the first operation
    that produces a NaN from NaN-free inputs: the source line, the operation,
    which loop iteration / branch it was in, and statistics of its inputs.

``shapes(f, *args)``
    The function's source annotated with the shape of every variable assigned
    on each line (symbolic sizes when called without arguments).

``profile(f, **sizes)`` / ``profile(f, *args)``
    FLOPs, bytes and operations per source line, as formulas in the sizes (no
    data needed); on real arguments, also the measured time and memory.

``watch(loss_fn, *args)``
    Statistics of every typed call's output and gradient in one training step.

Each lives in ``expex/tools/``; this module is where they are found.
"""

from .tools.nan import NanReport, find_nan
from .tools.profile import Profile, profile
from .tools.shapes import ShapeTrace, shapes
from .tools.watch import watch

__all__ = ["find_nan", "shapes", "profile", "watch", "NanReport", "ShapeTrace", "Profile"]
