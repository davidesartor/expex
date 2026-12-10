"""``python -m expex serve``: one long-lived process answering editors' requests, as JSON lines.

Each request is one line on stdin, each answer one line on stdout, in order (``docs/tools.md``).
Before a request the user's modules whose files changed are imported again, with their importers
(``reloaded``); proofs, listings and diagrams are kept per function, keyed by the source of the
function and of what it uses (``cached``). The file's own prints go to stderr.
"""

import ast
import builtins
import collections
import hashlib
import inspect
import io
import json
import linecache
import os
import re
import sys
import sysconfig
import textwrap
import time
import traceback
import types
import typing
from pathlib import Path
from typing import Any, Callable

from ..loading import absolute_module, dependents, import_graph

#: Protocol version, in the ``ready`` line.
VERSION = 1


class Modules:
    """The user's modules (not the standard library, site-packages or expex), their files and what they hold."""

    def __init__(self) -> None:
        import expex

        prefixes = {sysconfig.get_paths()[k] for k in ("stdlib", "platstdlib", "purelib", "platlib")}
        prefixes |= {sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.dirname(os.path.abspath(expex.__file__))}
        self.skip = tuple(os.path.join(os.path.abspath(p), "") for p in prefixes)
        # module name -> (file, mtime and size when imported, hash of the text)
        self.seen: dict[str, tuple[str, tuple[int, int], str]] = {}

    def mine(self, file: str | None) -> bool:
        """Is ``file`` the user's (a ``.py`` file outside the installation and expex)?"""
        if not file:
            return False
        file = os.path.abspath(file)
        return file.endswith(".py") and not file.startswith(self.skip) and "site-packages" not in file

    def record(self) -> None:
        """Note the user's modules imported now, with their files' state."""
        for name, mod in list(sys.modules.items()):
            file = getattr(mod, "__file__", None)
            if name in self.seen or not file or not self.mine(file):
                continue
            if (state := _state(file)) is not None:
                self.seen[name] = (file, *state)

    def refresh(self) -> list[str]:
        """Drop the modules whose files changed, and the modules that import them; their names.

        A file saved without a change (the same text) is not a change.
        """

        changed: set[str] = set()
        for name, (file, stamp, digest) in list(self.seen.items()):
            try:
                st = os.stat(file)
            except OSError:
                changed.add(name)
                continue
            if (st.st_mtime_ns, st.st_size) == stamp:
                continue
            now = _state(file)
            if now is not None and now[1] == digest:
                self.seen[name] = (file, *now)  # touched, not changed
            else:
                changed.add(name)
        if not changed:
            return []
        graph = import_graph({n: Path(f) for n, (f, _, _) in self.seen.items()})
        names = sorted(dependents(changed, graph))
        for name in names:
            sys.modules.pop(name, None)
            self.seen.pop(name, None)
        linecache.checkcache()  # sources read for the cache's keys must be today's
        return names


def _state(file: str) -> tuple[tuple[int, int], str] | None:
    try:
        st = os.stat(file)
        with open(file, "rb") as fh:
            digest = hashlib.sha1(fh.read()).hexdigest()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size), digest


# -- what a function's results depend on ----------------------------------------------------------------

#: Values whose ``repr`` is their whole content.
_SIMPLE = (int, float, complex, str, bytes, bool, type(None))
#: A line number in a message ("model.py:42", "line 42"): such a result is kept only while the lines stay.
_LINE_REF = re.compile(r"\.pyw?\"?(?::|, line )\s*\d+|\bline \d+")


class _Uncacheable(Exception):
    """A function uses a value that its source does not describe (an object made at import time)."""


class Fingerprint:
    """Hashes of what an ``@fn``'s proof, shapes and diagram depend on.

    ``code`` covers the text: the function's source (with its decorators), its class's,
    and those of the user's functions, classes and constants it names, transitively;
    ``where`` adds the files and first lines of all of them (for results that hold line
    numbers). Library objects (JAX, expex) do not change while the process runs.
    """

    def __init__(self, modules: Modules) -> None:
        self.modules = modules
        self._names: dict[str, set[tuple[str, ...]]] = {}  # source -> the dotted names it reads
        self._imported: dict[str, dict[str, str | None]] = {}  # module -> name -> module it came from (None: assigned)

    def of(self, f: Any) -> tuple[str, str] | None:
        """``(code, where)`` hashes for ``f`` (an ``@fn`` or a function), or None if it cannot be cached."""
        raw = getattr(f, "raw", f)
        code, where = hashlib.sha1(), hashlib.sha1()
        seen: set[int] = set()
        try:
            co = raw.__code__
            code.update(f"{co.co_filename}\0{raw.__qualname__}\0".encode())
            owner = self._owner(raw)
            self._visit(owner if owner is not None else raw, code, where, seen)
            self._visit(raw, code, where, seen)
            for name, cell in zip(co.co_freevars, raw.__closure__ or ()):
                v = cell.cell_contents
                if name == "__classdict__" or isinstance(v, (typing.TypeVar, typing.ParamSpec, typing.TypeVarTuple)):
                    continue  # a class's namespace, or type parameters (`def f[T]`): in the source already
                self._value(v, None, (name,), code, where, seen)
        except (_Uncacheable, OSError, TypeError, ValueError, SyntaxError, AttributeError):
            return None
        return code.hexdigest(), where.hexdigest()

    def _owner(self, raw: Any) -> Any:
        """The class a method is defined in (``Block`` for ``Block.__call__``), if it is one."""
        parts = raw.__qualname__.split(".")
        if len(parts) < 2 or "<locals>" in parts:
            return None
        obj: Any = sys.modules.get(raw.__module__)
        for p in parts[:-1]:
            obj = getattr(obj, p, None)
        return obj if isinstance(obj, type) else None

    def _visit(self, obj: Any, code: Any, where: Any, seen: set[int]) -> None:
        """Add a user function or class: its source and position, then what it names."""
        obj = getattr(obj, "raw", obj)
        obj = inspect.unwrap(obj) if callable(obj) and not isinstance(obj, type) else obj
        if id(obj) in seen:
            return
        seen.add(id(obj))
        file = inspect.getsourcefile(obj)
        if not self.modules.mine(file):
            return
        lines, first = inspect.getsourcelines(obj)
        src = "".join(lines)
        code.update(src.encode() + b"\0")
        where.update(f"{file}:{first}\0".encode())
        mod = sys.modules.get(obj.__module__)
        if mod is None:
            raise _Uncacheable(obj.__module__)
        if isinstance(obj, type):
            for base in obj.__mro__[1:]:
                self._value(base, mod, None, code, where, seen)
        for dotted in sorted(self._read(src)):
            head = dotted[0]
            if head in mod.__dict__:
                self._value(mod.__dict__[head], mod, dotted, code, where, seen)

    def _value(self, v: Any, mod: Any, dotted: tuple[str, ...] | None, code: Any, where: Any, seen: set[int]) -> None:
        """Add a value a user function names (``dotted``: the name and the attributes read from it)."""
        if isinstance(v, types.ModuleType):
            if not self.modules.mine(getattr(v, "__file__", None)):
                return
            if dotted is not None and len(dotted) > 1 and hasattr(v, dotted[1]):  # `layers.Block`
                return self._value(getattr(v, dotted[1]), v, dotted[1:], code, where, seen)
            return self._file(v, code)
        if isinstance(v, _SIMPLE):
            code.update(f"{dotted and dotted[0]}={v!r}\0".encode())
            return
        if isinstance(v, (tuple, frozenset)) and all(isinstance(x, _SIMPLE) for x in v):
            code.update(f"{dotted and dotted[0]}={sorted(map(repr, v)) if isinstance(v, frozenset) else v!r}\0".encode())
            return
        if isinstance(v, type) or isinstance(v, (types.FunctionType, types.MethodType)) or hasattr(v, "raw"):
            target: Any = getattr(v, "raw", v)
            target = getattr(target, "__func__", target)
            try:
                file = inspect.getsourcefile(inspect.unwrap(target) if not isinstance(target, type) else target)
            except TypeError:  # a builtin, or a class made in C
                return
            if self.modules.mine(file):
                self._visit(target, code, where, seen)
            return
        # any other object: the user's if it was made in their module (not imported from a library)
        if mod is None or dotted is None:
            raise _Uncacheable(repr(type(v)))
        source = self._imports(mod).get(dotted[0], None)
        if source is not None and not self._user_module(source):
            return  # imported from a library: the same object for the life of the process
        if source is not None:
            src_mod = sys.modules.get(source)
            if src_mod is None:
                raise _Uncacheable(source)
            return self._file(src_mod, code)
        self._file(mod, code)  # made by the module's code: all of it

    def _file(self, mod: Any, code: Any) -> None:
        """Add a whole module's text."""
        file = getattr(mod, "__file__", None)
        seen = self.modules.seen.get(mod.__name__)
        state = (file, *seen[1:]) if seen else (_state(file) if file else None)
        if state is None:
            raise _Uncacheable(mod.__name__)
        code.update(f"{file}#{state[-1]}\0".encode())

    def _user_module(self, name: str) -> bool:
        m = sys.modules.get(name)
        return m is not None and self.modules.mine(getattr(m, "__file__", None))

    def _read(self, src: str) -> set[tuple[str, ...]]:
        """The names (and attribute chains on them: ``mod.f``) that the source reads."""
        if src in self._names:
            return self._names[src]
        tree = ast.parse(textwrap.dedent(src))
        out: set[tuple[str, ...]] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                chain: list[str] = []
                at: ast.expr = node
                while isinstance(at, ast.Attribute):
                    chain.insert(0, at.attr)
                    at = at.value
                if isinstance(at, ast.Name):
                    out.add((at.id, *chain))
            elif isinstance(node, ast.Name) and not hasattr(builtins, node.id):
                out.add((node.id,))
        self._names[src] = out
        return out

    def _imports(self, mod: Any) -> dict[str, str | None]:
        """Names a module binds by importing them -> the module they come from."""
        state = self.modules.seen.get(mod.__name__)
        key = f"{mod.__name__}#{state[2] if state else id(mod)}"
        if key in self._imported:
            return self._imported[key]
        out: dict[str, str | None] = {}
        try:
            tree = ast.parse(Path(mod.__file__).read_text())
        except (OSError, SyntaxError, ValueError, TypeError):
            tree = ast.Module(body=[], type_ignores=[])
        package = mod.__name__ if hasattr(mod, "__path__") else mod.__name__.rpartition(".")[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    out[a.asname or a.name.partition(".")[0]] = a.name if a.asname else a.name.partition(".")[0]
            elif isinstance(node, ast.ImportFrom):
                base = absolute_module(package, node)
                for a in node.names:
                    out[a.asname or a.name] = base
        self._imported[key] = out
        return out


class Cache:
    """Results per function, keyed by its :class:`Fingerprint`, the least recently used dropped first.

    A result that holds line numbers of the file in its text is kept only while the
    functions it depends on start on the same lines; the others are moved with
    the function by the caller (``shapes``' hints are relative to the ``def``).
    """

    #: Results kept per kind: a diagram (its page) is about half a megabyte, a proof a few kilobytes.
    SIZES = {"diagram": 32, "prove": 4096, "shapes": 4096}

    def __init__(self, modules: Modules) -> None:
        self.prints = Fingerprint(modules)
        self.store: dict[str, collections.OrderedDict[Any, tuple[str | None, Any]]] = {
            k: collections.OrderedDict() for k in self.SIZES}
        self.hits = 0
        self._fp: dict[int, tuple[Any, tuple[str, str] | None]] = {}  # per request: id(f) -> (f, fingerprint)

    def begin(self) -> None:
        """A new request: the functions' fingerprints are computed again."""
        self._fp.clear()
        self.hits = 0

    def fingerprint(self, f: Any) -> tuple[str, str] | None:
        got = self._fp.get(id(f))
        if got is None or got[0] is not f:
            got = (f, self.prints.of(f))
            self._fp[id(f)] = got
        return got[1]

    def get(self, kind: str | tuple[Any, ...], f: Any, compute: Callable[[], Any], text: Callable[[Any], str] = str,
            where: bool = False) -> Any:  # fmt: skip
        """``compute()``, or its result kept for ``f`` as it is now. ``text``: the result's message, to look
        for line numbers in; ``where``: the result depends on lines anyway (a diagram's source map)."""
        fp = self.fingerprint(f)
        if fp is None:
            return compute()
        name = kind[0] if isinstance(kind, tuple) else kind
        store, key = self.store[name], (kind, fp[0])
        if key in store:
            pinned, value = store[key]
            if pinned is None or pinned == fp[1]:
                store.move_to_end(key)
                self.hits += 1
                return value
        value = compute()
        pinned = fp[1] if where or _LINE_REF.search(text(value) or "") else None
        store[key] = (pinned, value)
        while len(store) > self.SIZES[name]:
            store.popitem(last=False)
        return value


def handle(req: dict[str, Any], cache: Cache | None = None) -> Any:
    command = req.get("command")
    if command == "shapes":
        from .shapes import analyse

        r = analyse(req["file"], cache)
        return {"hints": r.hints, "diagnostics": r.diagnostics}
    if command == "diagram":
        from .diagram import build

        return build(req["target"], int(req.get("depth", 1)), page=bool(req.get("page")), cache=cache,
                     flow="down" if req.get("flow") == "down" else "right")
    return {}  # "ping"; other commands are answered with an error in main()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--x64" in argv:
        import jax

        jax.config.update("jax_enable_x64", True)
    # stdout is the protocol's: anything else printed (the files' own prints, even from C) goes to stderr
    out = io.TextIOWrapper(os.fdopen(os.dup(1), "wb"), encoding="utf-8", line_buffering=True)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    import expex  # noqa: F401  (imported before saying ready, so the first request is not the slow one)

    modules = Modules()
    modules.record()
    cache = None if "--no-cache" in argv else Cache(modules)
    out.write(json.dumps({"ready": True, "version": VERSION, "commands": ["shapes", "diagram"]}) + "\n")
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
        except ValueError as e:
            out.write(json.dumps({"id": None, "error": f"not JSON: {e}"}) + "\n")
            continue
        started = time.perf_counter()
        if req.get("command") not in ("shapes", "diagram", "ping"):
            out.write(json.dumps({"id": req.get("id"), "error": f"unknown command {req.get('command')!r}"}) + "\n")
            continue
        reloaded = modules.refresh()
        modules.record()
        if cache is not None:
            cache.begin()
        try:
            answer: dict[str, Any] = {"id": req.get("id"), "result": handle(req, cache)}
        except Exception as e:
            traceback.print_exc()
            answer = {"id": req.get("id"), "error": f"{type(e).__name__}: {e}"}
        modules.record()
        answer["seconds"] = round(time.perf_counter() - started, 3)
        answer["reloaded"] = len(reloaded)
        answer["cached"] = cache.hits if cache is not None else 0
        out.write(json.dumps(answer) + "\n")
    return 0
