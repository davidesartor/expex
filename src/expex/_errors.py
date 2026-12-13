"""The errors expex raises."""

from __future__ import annotations

from typing import Any


class AnnotationError(TypeError):
    """An annotation expex cannot read: raised where the function is defined."""


class ShapeError(TypeError):
    """A value does not match its annotation: a wrong dtype, rank, axis or structure."""


class Mismatch(Exception):
    """Raised while matching; turned into a ShapeError with the context of the call."""

    def __init__(self, reason: str, path: str = "", spec: Any = None, value: Any = None):
        super().__init__(reason)
        self.reason = reason
        self.path = path
        self.spec = spec
        self.value = value
