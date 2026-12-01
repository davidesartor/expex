"""The tools: they read a function or a model and leave it unchanged."""

from ..annotations.dims import show
from .diff import Diff, diff

__all__ = ["diff", "show", "Diff"]
