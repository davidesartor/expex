"""The editor's worker thread, the source-unit keys its caches use, and temporary modules."""

import ast
import concurrent.futures
import hashlib
import itertools
import queue
import re
import sys
import tempfile
import threading
import types
from pathlib import Path
from typing import Any

from ..loading import load_file
from .source import _docstring


class Worker:
    """A session's long-lived worker: one thread that does all of the session's imports, traces and proofs, in
    order, and keeps what they found, keyed by the source each result depends on (:func:`_unit_keys`).

    JAX, expex and the file's imports stay loaded between edits, and a new version of the file proves only the
    functions whose code, or the code they use, changed. ``proved`` lists every function proved (not taken from
    the cache), for tests and timings."""

    def __init__(self, name: str = "", start: bool = True):
        self.proofs: dict[tuple[str, str], tuple[bool, str, int]] = {}  # (function, key) -> (proved, report, line)
        self.metrics: dict[Any, dict[str, Any]] = {}  # (target, key, sizes) -> cost, parameters, builds
        self.types: dict[Any, tuple[dict[str, str | None], str | None]] = {}  # (target, key) -> probes, error
        self.buildable: dict[Any, str | None] = {}  # (entry, key, sizes) -> why it cannot be built (None: it can)
        self.proved: list[str] = []
        self._jobs: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        if start:
            self._thread = threading.Thread(target=self._loop, name=f"expex edit {name}".strip(), daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while True:
            job, done = self._jobs.get()
            if job is None:
                return
            if done.set_running_or_notify_cancel():
                try:
                    with _LOCK:
                        done.set_result(job())
                except BaseException as e:
                    done.set_exception(e)

    def run(self, job: Any) -> Any:
        """``job()`` on the worker's thread (or here, if this is it or it has none); its result or its exception."""
        if self._thread is None or threading.current_thread() is self._thread:
            with _LOCK:
                return job()
        done: concurrent.futures.Future[Any] = concurrent.futures.Future()
        self._jobs.put((job, done))
        return done.result()

    def stop(self) -> None:
        if self._thread is not None:
            self._jobs.put((None, None))
            self._thread = None


def _binds(st: ast.stmt) -> set[str]:
    """The top-level names a statement defines."""
    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {st.name}
    if isinstance(st, ast.Import):
        return {a.asname or a.name.split(".")[0] for a in st.names}
    if isinstance(st, ast.ImportFrom):
        return {a.asname or a.name for a in st.names if a.name != "*"}
    out = set()
    for n in ast.walk(st):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
    return out


def _main_guard(st: ast.stmt) -> bool:
    """``if __name__ == "__main__":`` (it does not run when the editor imports the file)."""
    return isinstance(st, ast.If) and "__name__" in ast.unparse(st.test) and "__main__" in ast.unparse(st.test)


def _unit_keys(text: str, extra: str = "") -> dict[str, str]:
    """For each top-level name of ``text``, a hash of the code it runs: its definition and those of the top-level
    names it uses, transitively, without positions or comments (``ast.dump``), with the statements that define no
    name (``jax.config.update(...)``) and ``extra`` (the local modules' stamp). Equal keys: equal proofs.

    A method's key is its class's: an edit of ``Block`` proves again every method of ``Block`` and everything
    that uses ``Block`` (``Transformer``, through its field ``blocks: list[Block[D, F]]``), and nothing else."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return {}
    units: dict[str, list[str]] = {}
    refs: dict[str, set[str]] = {}
    common = [extra]
    for st in tree.body:
        if _docstring(st) or _main_guard(st):
            continue
        dump, names = ast.dump(st), _binds(st)
        if not names:
            common.append(dump)
            continue
        used = {n.id for n in ast.walk(st) if isinstance(n, ast.Name)}
        used |= {w for n in ast.walk(st) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                 for w in re.findall(r"[A-Za-z_]\w*", n.value)}  # string annotations: "Block"  # fmt: skip
        for name in names:
            units.setdefault(name, []).append(dump)
            refs.setdefault(name, set()).update(used)
    base = "\0".join(common)
    out = {}
    for name in units:
        seen, todo = set(), [name]
        while todo:
            n = todo.pop()
            if n in units and n not in seen:
                seen.add(n)
                todo.extend(refs[n])
        h = hashlib.sha256(base.encode())
        for n in sorted(seen):
            h.update(f"\0{n}\0".encode() + "\0".join(units[n]).encode())
        out[name] = h.hexdigest()[:24]
    return out


_LOCK = threading.RLock()
_counter = itertools.count()


_FOLDER: Path | None = None


def _load(path: Path, text: str, tag: str, extra: dict[str, Any] | None = None) -> types.ModuleType:
    """``text`` imported as a new module next to nothing (a temporary file), with ``path``'s folder importable."""
    global _FOLDER
    if _FOLDER is None:  # one per process: two editors (or test workers) never share a module file
        _FOLDER = Path(tempfile.mkdtemp(prefix="expex-edit-"))
    folder = _FOLDER
    name = f"_expex_edit_{tag}{next(_counter)}_{re.sub(r'\W', '_', path.stem)}"
    file = folder / f"{name}.py"
    file.write_text(text, encoding="utf-8")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    return load_file(name, file, extra)
