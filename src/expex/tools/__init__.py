"""The tools: they read a function, a model or a value and leave it unchanged.

``expex.tools`` is this package: ``explain``, ``display``, ``cost``, ``summary``,
``diagram``, ``inspect``, ``diff``, and, from the layers above and beside it,
``annotate`` (``porting/``) and ``tune`` (``lowering/``); ``debug/`` is ``expex.debug``.
The classes they return are in ``expex.types``.

Importing this package also installs how the core's objects show themselves
(``core/show.py``): a struct's ``repr`` and notebook view by ``display.py``, a
``ShapeError``'s ``e.diagram`` by ``diagram/``, each imported when first used.
"""

import importlib
from typing import Any, Callable

from ..core import show


def _view(name: str) -> Callable[..., Any]:
    return getattr(importlib.import_module(".display", __name__), name)  # the module: `display` here is the function


def _attach(fn: Any, e: BaseException, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    importlib.import_module(".diagram", __name__).attach(fn, e, args, kwargs)


show.view, show.attach = _view, _attach

from ..lowering.tune import tune  # noqa: E402
from .cost import cost  # noqa: E402
from .diagram import diagram  # noqa: E402
from .diff import diff  # noqa: E402
from .display import display  # noqa: E402
from .explain import explain  # noqa: E402
from .prove import prove  # noqa: E402
from .inspect import inspect  # noqa: E402
from .summary import summary  # noqa: E402
from . import debug  # noqa: E402

#: ``expex.tools.annotate`` (``porting/annotate.py``): the porting layer sits above this one, so
#: ``import expex`` puts it here rather than this package importing it.
annotate: Callable[..., Any]

__all__ = ["explain", "display", "cost", "summary", "diagram", "inspect", "diff", "prove", "annotate", "tune"]

