"""Loading user files as modules, unloading them, and reading which of them import which."""

import ast
import importlib
import importlib.util
import os
import re
import sys
import types
from pathlib import Path
from typing import Any


def is_path_target(target: str) -> bool:
    """Whether a CLI target names a file or folder rather than a module."""
    return target.endswith(".py") or os.sep in target or os.path.isdir(target)


def split_target(target: str) -> tuple[str, str]:
    """``model.py:Block.__call__`` -> (``model.py``, ``Block.__call__``); a Windows drive's colon is kept."""
    m = re.match(r"^(.*\.pyw?):([\w.]*)$", target)
    if m:
        return m.group(1), m.group(2)
    return target, ""


def import_target(target: str) -> types.ModuleType:
    """Import a module/package name, or a path to a .py file or package folder."""
    if not is_path_target(target):
        return importlib.import_module(target)
    # a file or folder: find the top of its package, so relative imports work
    path = os.path.abspath(target)
    parts = [] if os.path.isdir(path) else [os.path.splitext(os.path.basename(path))[0]]
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    while os.path.exists(os.path.join(folder, "__init__.py")):
        parts.insert(0, os.path.basename(folder))
        folder = os.path.dirname(folder)
    if parts and parts[-1] == "__init__":
        parts.pop()
    sys.path.insert(0, folder)
    return importlib.import_module(".".join(parts))


def load_file(name: str, file: Path | str, extra: dict[str, Any] | None = None) -> types.ModuleType:
    """Execute ``file`` as a new module ``name`` (with ``extra`` bound first) and register it in ``sys.modules``."""
    spec = importlib.util.spec_from_file_location(name, file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__dict__.update(extra or {})
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def unload_file(module: types.ModuleType) -> None:
    """Forget a module made from a temporary file: its entry in ``sys.modules`` and the file."""
    sys.modules.pop(module.__name__, None)
    try:
        Path(module.__file__ or "").unlink(missing_ok=True)
    except OSError:
        pass


def import_folder(folder: str) -> list[tuple[str, types.ModuleType | BaseException]]:
    """Each ``.py`` file under a folder that is not a package, imported: ``(path, module or the error)``."""
    out: list[tuple[str, types.ModuleType | BaseException]] = []
    for entry in sorted(os.scandir(folder), key=lambda e: e.name):
        if entry.name.startswith((".", "_")) and entry.name != "__init__.py" or entry.name == "__pycache__":
            continue
        path = entry.path
        try:
            if entry.is_dir():
                if os.path.exists(os.path.join(path, "__init__.py")):
                    out.append((path, import_target(path)))
                else:
                    out += import_folder(path)
                continue
            if not entry.name.endswith(".py"):
                continue
            here = os.path.dirname(os.path.abspath(path))
            if here not in sys.path:
                sys.path.insert(0, here)
            name = entry.name[:-3]
            have = sys.modules.get(name)
            if have is not None and os.path.abspath(getattr(have, "__file__", "") or "") != os.path.abspath(path):
                name = f"{os.path.basename(here)}_{name}"
            if name in sys.modules:
                out.append((path, sys.modules[name]))
                continue
            out.append((path, load_file(name, path)))
        except (Exception, SystemExit) as e:
            out.append((path, e))
    return out


def absolute_module(package: str, node: ast.ImportFrom) -> str:
    """The dotted module a ``from ... import`` names, with relative levels resolved against ``package``."""
    if not node.level:
        return node.module or ""
    base = package.split(".") if package else []
    base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
    return ".".join([*base, *([node.module] if node.module else [])])


def imports_in_source(name: str, source: str, known: set[str], is_package: bool = False) -> set[str]:
    """The modules in ``known`` that module ``name`` (with this ``source``) imports, read from its syntax tree."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    package = name if is_package else name.rpartition(".")[0]
    found: set[str] = set()

    def add(dotted: str) -> None:
        parts = dotted.split(".")
        for i in range(len(parts), 0, -1):  # `import a.b.c` imports a, a.b and a.b.c
            cand = ".".join(parts[:i])
            if cand in known:
                found.add(cand)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = absolute_module(package, node)
            if mod:
                add(mod)
            for alias in node.names:  # `from pkg import sub` imports pkg.sub
                if f"{mod}.{alias.name}" in known:
                    found.add(f"{mod}.{alias.name}")
    found.discard(name)
    return found


def imports_in_file(name: str, path: Path, known: set[str]) -> set[str]:
    """:func:`imports_in_source` of a file on disk; unreadable files import nothing."""
    try:
        source = path.read_text()
    except (OSError, ValueError):
        return set()
    return imports_in_source(name, source, known, is_package=path.name == "__init__.py")


def import_graph(files: dict[str, Path]) -> dict[str, set[str]]:
    """Module name -> the modules among ``files`` (name -> path) that it imports, read from its syntax tree."""
    known = set(files)
    return {n: imports_in_file(n, p, known) for n, p in files.items()}


def dependents(changed: set[str], graph: dict[str, set[str]]) -> set[str]:
    """``changed`` and every module that imports one of them, directly or not."""
    affected = set(changed)
    grew = True
    while grew:
        more = {n for n, deps in graph.items() if deps & affected} - affected
        affected |= more
        grew = bool(more)
    return affected
