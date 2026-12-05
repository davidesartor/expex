"""``python -m expex serve``: one long-lived process answering editors' requests, as JSON lines.

JAX and expex are imported once. Each request is one line on stdin, each answer
one line on stdout, in order; the first line out is ``{"ready": true, ...}``::

    {"id": 1, "command": "shapes", "file": "/abs/model.py"}
    {"id": 2, "command": "diagram", "target": "/abs/model.py:Block.__call__"}   # or FILE:LINE
    {"id": 1, "result": {"hints": [...], "diagnostics": [...]}, "seconds": 0.41}
    {"id": 2, "result": {"svg": ..., "html": ..., "sources": ..., "error": ...}, "seconds": 0.62}
    {"id": 3, "error": "unknown command 'x'"}

``shapes`` answers what ``python -m expex shapes FILE --json`` prints, ``diagram``
what ``python -m expex diagram TARGET --json`` prints (``depth`` optional).

Before each request, if a source file of the user's modules changed (any module
imported from outside the Python installation and expex itself), all of those
modules are dropped from ``sys.modules`` so the request imports them again, as
``prove --watch`` does: about 0.5 s against 2 s for a new process. The file's
own prints go to stderr. The process ends at the end of stdin.
"""

import io
import json
import os
import sys
import sysconfig
import time
import traceback
from typing import Any

#: Protocol version, in the ``ready`` line.
VERSION = 1


class Modules:
    """The user's modules (not the standard library, site-packages or expex) and their files' mtimes."""

    def __init__(self) -> None:
        import expex

        prefixes = {sysconfig.get_paths()[k] for k in ("stdlib", "platstdlib", "purelib", "platlib")}
        prefixes |= {sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.dirname(os.path.abspath(expex.__file__))}
        self.skip = tuple(os.path.join(os.path.abspath(p), "") for p in prefixes)
        self.seen: dict[str, tuple[str, float]] = {}  # module name -> (file, mtime when imported)

    def _mine(self, file: str) -> bool:
        file = os.path.abspath(file)
        return file.endswith(".py") and not file.startswith(self.skip) and "site-packages" not in file

    def record(self) -> None:
        """Note the user's modules imported now, with their files' mtimes."""
        for name, mod in list(sys.modules.items()):
            file = getattr(mod, "__file__", None)
            if name in self.seen or not file or not self._mine(file):
                continue
            try:
                self.seen[name] = (file, os.stat(file).st_mtime)
            except OSError:
                pass

    def refresh(self) -> list[str]:
        """If a file of the user's modules changed, drop all of them (to be imported again); their names."""
        changed = False
        for file, mtime in self.seen.values():
            try:
                changed = os.stat(file).st_mtime != mtime
            except OSError:
                changed = True
            if changed:
                break
        if not changed:
            return []
        names = list(self.seen)
        for name in names:
            sys.modules.pop(name, None)
        self.seen.clear()
        return names


def handle(req: dict[str, Any]) -> Any:
    command = req.get("command")
    if command == "shapes":
        from .shapes import analyse

        r = analyse(req["file"])
        return {"hints": r.hints, "diagnostics": r.diagnostics}
    if command == "diagram":
        from .diagram import build

        return build(req["target"], int(req.get("depth", 1)))
    if command == "ping":
        return {}
    raise ValueError(f"unknown command {command!r}")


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
        reloaded = modules.refresh()
        try:
            answer: dict[str, Any] = {"id": req.get("id"), "result": handle(req)}
        except Exception as e:
            traceback.print_exc()
            answer = {"id": req.get("id"), "error": f"{type(e).__name__}: {e}"}
        modules.record()
        answer["seconds"] = round(time.perf_counter() - started, 3)
        answer["reloaded"] = len(reloaded)
        out.write(json.dumps(answer) + "\n")
    return 0
