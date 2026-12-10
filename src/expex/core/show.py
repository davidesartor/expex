"""How the core's objects show themselves, drawn by the tools layer.

A struct's ``repr``, its notebook and treescope views, ``expex.tools.display``, and a
``ShapeError`` in a notebook (with ``e.diagram`` below its message) are drawn by
``expex.tools.display`` and ``expex.tools.diagram``, which the core does not
import (``tests/test_layering.py``). ``expex.tools`` sets the two functions here
when it is imported, as ``import expex`` does before any core object exists;
neither imports its module until an object is shown or an error raised.
"""

from typing import Any, Callable


def _view(name: str) -> Callable[..., Any]:
    raise RuntimeError(f"expex.tools is not imported, so nothing can show {name}: import expex")


def _attach(fn: Any, e: BaseException, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    pass  # no tools, no e.diagram: the error itself is raised as it is


#: ``view(name)``: the function of ``expex.tools.display`` called ``name`` (``text``,
#: ``html_``, ``treescope_repr``, ``display``, ``error_html``, ``error_text``).
view: Callable[[str], Callable[..., Any]] = _view

#: ``attach(fn, e, args, kwargs)``: gives a ``ShapeError`` leaving the outermost ``@fn``
#: call its ``e.diagram``, built when used (``expex.tools.diagram.attach``).
attach: Callable[[Any, BaseException, tuple[Any, ...], dict[str, Any]], None] = _attach
