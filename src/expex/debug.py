"""Debugging tools that work on the traced program rather than on guesses."""

from .tools.nan import NanReport, find_nan
from .tools.profile import profile
from .tools.program import Memory, Ops, Timing, memory, ops, timing
from .tools.shapes import ShapeTrace, shapes
from .tools.watch import watch

__all__ = [
    "find_nan", "shapes", "ops", "timing", "memory",
    "NanReport", "ShapeTrace", "Ops", "Timing", "Memory",
    "profile", "watch",
]  # fmt: skip
