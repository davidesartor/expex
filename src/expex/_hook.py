"""Checking a whole package without decorators: ``expex.install_import_hook("mypkg")``."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
import types
from typing import Any

from ._fn import _Signature, disabled, fn


def _wants(f: Any, file: str | None) -> bool:
    """A function written in this module's source whose annotations expex would check."""
    if getattr(f, "__expex__", False) or getattr(f, "__expex_unchecked__", False):
        return False
    if not isinstance(f, types.FunctionType) or f.__name__ in ("__init__", "__new__"):
        return False
    if file is None or f.__code__.co_filename != file:
        return False  # generated (a dataclass's __init__, a NamedTuple's __new__) or imported
    try:
        return _Signature(f, strict=True).checks
    except NameError:
        return True  # a forward reference: decide on the first call
    except Exception:
        return False


def _wrap_class(cls: type, module: str, file: str | None) -> None:
    if getattr(cls, "__expex_unchecked__", False):
        return
    for name, attr in list(vars(cls).items()):
        if isinstance(attr, (staticmethod, classmethod)):
            if _wants(attr.__func__, file):
                setattr(cls, name, type(attr)(fn(attr.__func__)))
        elif isinstance(attr, types.FunctionType):
            if _wants(attr, file):
                setattr(cls, name, fn(attr))
        elif isinstance(attr, type) and attr.__module__ == module:
            _wrap_class(attr, module, file)


def instrument(module: types.ModuleType) -> None:
    """Wrap every function and method defined in ``module`` that has annotations to check."""
    name = module.__name__
    file = getattr(module, "__file__", None)
    for key, obj in list(vars(module).items()):
        if isinstance(obj, types.FunctionType) and obj.__module__ == name:
            if _wants(obj, file):
                setattr(module, key, fn(obj))
        elif isinstance(obj, type) and obj.__module__ == name:
            _wrap_class(obj, name, file)


def _matches(name: str, packages: tuple[str, ...]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in packages)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner: Any):
        self.inner = inner

    def create_module(self, spec: Any) -> Any:
        return self.inner.create_module(spec)

    def exec_module(self, module: types.ModuleType) -> None:
        self.inner.exec_module(module)
        instrument(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, packages: tuple[str, ...]):
        self.packages = packages

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if not _matches(fullname, self.packages):
            return None
        for finder in sys.meta_path:
            if finder is self or isinstance(finder, _Finder):
                continue
            find = getattr(finder, "find_spec", None)
            if find is None:
                continue
            spec = find(fullname, path, target)
            if spec is not None:
                if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _Loader(spec.loader)
                return spec
        return None


def install_import_hook(*packages: str) -> None:
    """Check every annotated function of these packages, without ``@expex.fn``.

    Call it before the packages are imported (at the top of a script, or in ``conftest.py``);
    modules already imported are instrumented in place. ``@expex.unchecked`` opts a function
    or class out, and ``EXPEX_DISABLE=1`` turns the hook off.
    """
    if not packages:
        raise TypeError("install_import_hook() takes the names of the packages to check")
    if disabled():
        return
    sys.meta_path.insert(0, _Finder(tuple(packages)))
    for name, module in list(sys.modules.items()):
        if module is not None and _matches(name, packages):
            instrument(module)
