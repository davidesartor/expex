"""The session: the file being edited, its versions, proposals, writes and history (undo, redo)."""

import ast
import dataclasses
import hashlib
import sys
import time
from pathlib import Path
from typing import Any

from ..loading import imports_in_file, imports_in_source, unload_file
from .edits import _Edits
from .graph import Graph
from .page import _page_state, _preview
from .source import Refused, _apply, _dotted, _hash, _hunks, _rewrite
from .version import Version
from .worker import Worker, _LOCK


@dataclasses.dataclass
class Proposal:
    ok: bool
    op: str
    what: str = ""
    reason: str = ""
    diff: str = ""
    old: str = ""
    new: str = ""
    token: str = ""
    checks: list[tuple[str, bool, str]] = dataclasses.field(default_factory=list)  # (name, ok, detail)
    before: dict[str, Any] = dataclasses.field(default_factory=dict)
    after: dict[str, Any] = dataclasses.field(default_factory=dict)
    notes: list[str] = dataclasses.field(default_factory=list)
    preview: dict[str, Any] | None = None  # the edited graph: its SVG, and the nodes new or changed
    seconds: float = 0.0
    fails: tuple[frozenset[str], frozenset[str]] = (frozenset(), frozenset())  # what failed before, after

    def json(self) -> dict[str, Any]:
        d = {f.name: getattr(self, f.name) for f in dataclasses.fields(self) if f.name not in ("old", "new", "fails")}
        d["checks"] = [dict(name=n, ok=o, detail=t) for n, o, t in self.checks]
        return d


@dataclasses.dataclass
class Step:
    """An applied edit, kept as a source diff: ``hunks`` turn the text before into the text after, ``inverse`` back."""

    id: int
    what: str
    diff: str
    hunks: list[tuple[int, int, str]]
    inverse: list[tuple[int, int, str]]
    before: str  # hashes of the file's text before and after
    after: str
    fails: tuple[frozenset[str], frozenset[str]]  # what failed before and after: an undo or redo may return there
    at: float = dataclasses.field(default_factory=time.time)

    def json(self) -> dict[str, Any]:
        lines = self.diff.splitlines()
        return dict(id=self.id, what=self.what, diff=self.diff, at=self.at,
                    added=sum(1 for x in lines if x[:1] == "+" and not x.startswith("+++")),
                    removed=sum(1 for x in lines if x[:1] == "-" and not x.startswith("---")))  # fmt: skip


class Session(_Edits):
    """The file being edited: its current version, proposals, writes, and the history of the edits applied here
    (undo, redo). The work runs on the session's :class:`Worker`; every method is thread-safe."""

    def __init__(self, path: str | Path, target: str, sizes: dict[str, int] | None = None):
        self.path = Path(path).resolve()
        self.target = target
        self.given = dict(sizes or {})
        self.proposals: dict[str, Proposal] = {}
        self.history: list[Step] = []
        self.position = 0  # history[:position] is applied; history[position:] can be redone
        self.flow = "right"  # the page's: "down" in a tall view
        self._versions: dict[tuple[str, str, str], Version] = {}
        self._imports: dict[str, list[str]] = {}  # text hash -> the local modules it imports
        self._stamps: dict[str, str] = {}
        self.worker = Worker(self.path.name)
        self.worker.run(self.current)

    def close(self) -> None:
        """Stop the worker (the server's session lives as long as the server)."""
        self.worker.stop()

    def _sizes(self, text: str) -> dict[str, int]:
        """The command line's sizes, then those the file builds its models with: ``Transformer.build(key, D=32)``."""
        out: dict[str, int] = {}
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return dict(self.given)
        classes = {c.name for c in tree.body if isinstance(c, ast.ClassDef)} | {"build", "summary", "cost", "diagram"}
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and (_dotted(n.func) or "").rsplit(".", 1)[-1] in classes:
                for k in n.keywords:
                    if k.arg and isinstance(k.value, ast.Constant) and type(k.value.value) is int:
                        out.setdefault(k.arg, k.value.value)
        return {**out, **self.given}

    def _stamp(self, text: str) -> str:
        """A stamp of the local modules ``text`` imports (next to the file, found as ``prove --watch`` finds them);
        when one changed on disk, it is dropped from ``sys.modules`` so that the next import reads it again."""
        folder = self.path.parent
        h = _hash(text)
        if h not in self._imports:
            known = {f.stem for f in folder.glob("*.py")} | {d.name for d in folder.iterdir() if (d / "__init__.py").is_file()}
            known.discard(self.path.stem)
            todo, seen = imports_in_source(self.path.stem, text, known), set()
            while todo:
                n = todo.pop()
                if n not in seen:
                    seen.add(n)
                    if (folder / f"{n}.py").is_file():
                        todo |= imports_in_file(n, folder / f"{n}.py", known)
            self._imports[h] = sorted(seen)
        stamps = []
        for n in self._imports[h]:
            files = [folder / f"{n}.py"] if (folder / f"{n}.py").is_file() else sorted((folder / n).rglob("*.py"))
            for f in files:
                try:
                    st = f.stat()
                    stamps.append(f"{f}:{st.st_mtime_ns}:{st.st_size}")
                except OSError:
                    pass
            stamp = _hash("\n".join(stamps))
            if self._stamps.setdefault(n, stamp) != stamp:
                self._stamps[n] = stamp
                for m in [m for m in sys.modules if m == n or m.startswith(n + ".")]:
                    sys.modules.pop(m, None)
        return _hash("\n".join(stamps))[:16] if stamps else ""

    def version(self, text: str, target: str | None = None) -> Version:
        with _LOCK:
            stamp = self._stamp(text)
            key = (_hash(text), target or self.target, stamp)
            if key not in self._versions:
                if len(self._versions) > 12:
                    old = self._versions.pop(next(iter(self._versions)))
                    if old.module is not None:
                        unload_file(old.module)
                self._versions[key] = Version(self.path, text, key[1], self._sizes(text), worker=self.worker, stamp=stamp)
            else:
                self._versions[key] = self._versions.pop(key)  # most recently used last
            return self._versions[key]

    def current(self) -> Version:
        return self.version(self.path.read_text(encoding="utf-8"))

    @property
    def graph(self) -> Graph:
        return self.worker.run(self.current).graph

    def targets(self, v: Version) -> list[str]:
        out = []
        for node in v.graph.tree.body:
            if isinstance(node, ast.ClassDef) and any(isinstance(i, ast.FunctionDef) and i.name == "__call__" for i in node.body):
                out.append(node.name)
            elif isinstance(node, ast.FunctionDef) and any(_dotted(d.func if isinstance(d, ast.Call) else d) in ("expex.fn", "fn") for d in node.decorator_list):
                out.append(node.name)
        return out

    # -- live checks

    def check(self, req: dict[str, Any]) -> dict[str, Any]:
        """Compatibility while dragging: of a palette entry with every edge (insert) and node (swap),
        or of a node's output with every slot (rewire). From the types the version recorded: nothing is traced."""
        return self.worker.run(lambda: self._check(req))

    def _check(self, req: dict[str, Any]) -> dict[str, Any]:
        v = self.current()
        if req.get("kind") == "wire":
            return dict(slots={s: self._wire_fit(v, req["from"], s).json() for s in v.graph.slots})
        if req.get("kind") == "swap":
            n = v.graph.nodes[req["node"]]
            out = {}
            for e in v.palette:
                try:
                    out[e.id] = self._swap_fit(v, e, n)[0].json()
                except Refused as r:
                    out[e.id] = dict(status="bad", text=str(r))
            return dict(entries=out)
        e = self._entry(v, req["entry"])
        edges = {}
        for u, w, s in v.graph.edges():
            try:
                edges[f"{u}>{s}"] = self._insert_fit(v, e, u, s)[0].json()
            except Refused as r:
                edges[f"{u}>{s}"] = dict(status="bad", text=str(r))
        nodes = {}
        for n in v.graph.nodes.values():
            if n.kind in ("call", "fn"):
                try:
                    nodes[n.id] = self._swap_fit(v, e, n)[0].json()
                except Refused as r:
                    nodes[n.id] = dict(status="bad", text=str(r))
        return dict(edges=edges, nodes=nodes)

    def propose(self, op: str, **args: Any) -> Proposal:
        """An edit of the file, checked; ``apply(p.token)`` writes it. A refused edit has ``ok`` False and the reason."""
        return self.worker.run(lambda: self._propose(op, args))

    def _propose(self, op: str, args: dict[str, Any]) -> Proposal:
        t0 = time.perf_counter()
        v = self.current()
        try:
            edits, what, notes = self._edits(v, op, args)
            new = _apply(v.text, edits)
        except Refused as r:
            return Proposal(False, op, reason=str(r))
        p = Proposal(True, op, what=what, notes=notes, old=v.text, new=new,
                     diff=_rewrite(self.path, v.text, new).diff())  # fmt: skip
        self._verify(v, p)
        if p.ok:
            p.token = hashlib.sha256((v.hash + new).encode()).hexdigest()[:20]
            self.proposals[p.token] = p
        p.seconds = round(time.perf_counter() - t0, 3)
        return p

    def _verify(self, v: Version, p: Proposal, known: frozenset[str] = frozenset()) -> None:
        """Check the edited file with expex itself; refuse (``p.ok = False``) whatever it gets wrong, except what
        ``known`` lists: the failures of a state an undo or redo returns to, which it says."""
        try:
            ast.parse(p.new)
        except SyntaxError as e:
            p.ok, p.reason = False, f"internal: the edit would not parse ({e}); nothing is written"
            return
        nv = self.version(p.new)
        if nv.error and "(import)" not in known:
            p.ok, p.reason = False, nv.error
            p.checks.append(("imports", False, nv.error))
            return
        p.checks.append(("imports", not nv.error, nv.error or ""))
        why: list[str] = []
        ok, report = nv.proved()
        p.checks.append((f"expex.tools.prove({self.target})", bool(ok), report))
        if not ok and nv.target_name() not in known:
            why.append(f"the edited {self.target} does not prove:\n{report}")
        worse = [k for k, (o, _) in nv.reports.items() if not o and v.reports.get(k, (False, ""))[0]]
        for k in worse:
            p.checks.append((f"expex.tools.prove({k})", False, nv.reports[k][1]))
        if [k for k in worse if k not in known]:
            bad = [k for k in worse if k not in known]
            why.append(f"{', '.join(bad)} proved before this edit and no longer does:\n{nv.reports[bad[0]][1]}")
        others = sum(1 for k, (o, _) in nv.reports.items() if o)
        p.checks.append((f"every function in the file ({len(nv.reports)})", not worse, f"{others} proved"))
        if v.metrics.get("builds") and not nv.metrics.get("builds") and "(build)" not in known:
            why.append(f"{self.target} no longer builds from a key: {nv.metrics.get('build_error')}")
        if why:
            p.ok, p.reason = False, "\n\n".join(why)
        if v.metrics.get("builds") is not None:
            p.checks.append((f"{self.target}.build(key, ...) builds", bool(nv.metrics.get("builds")), nv.metrics.get("build_error") or ""))
        again = sorted(nv.failing() & known)
        if again and p.ok:
            p.notes.append(f"This returns to a state that already failed when the edit was made: "
                           f"{', '.join(again)} did not pass then either. Allowed, since it is where the file was.")  # fmt: skip
        p.before, p.after = self._metrics(v), self._metrics(nv)
        p.fails = (v.failing(), nv.failing())
        if nv.module is not None:
            try:
                p.preview = _preview(v, nv, self.flow)
            except Exception as e:  # the preview is a picture: never a reason to refuse
                p.notes.append(f"no preview: {type(e).__name__}: {e}")

    def _metrics(self, v: Version) -> dict[str, Any]:
        ok, report = v.proved()
        m = dict(v.metrics)
        m["proved"], m["report"] = ok, report
        m["sizes"] = {k: x for k, x in v.sizes.values.items()}
        return m

    def apply(self, token: str) -> dict[str, Any]:
        """Write a proposal, unless the file changed since it was read; it goes into the history."""
        return self.worker.run(lambda: self._apply_token(token))

    def _apply_token(self, token: str) -> dict[str, Any]:
        p = self.proposals.pop(token, None)
        if p is None:
            return dict(ok=False, reason="no such proposal (it was applied, or the file changed): propose it again")
        try:
            _rewrite(self.path, p.old, p.new).apply()
        except RuntimeError as e:
            self.proposals.clear()
            return dict(ok=False, reason=str(e))
        self.proposals.clear()
        step = Step(len(self.history) and self.history[-1].id + 1, p.what, p.diff, _hunks(p.old, p.new), _hunks(p.new, p.old),
                    _hash(p.old), _hash(p.new), p.fails)  # fmt: skip
        del self.history[self.position :]  # a new edit drops what could be redone
        self.history.append(step)
        self.position = len(self.history)
        return dict(ok=True, what=p.what, before=p.before, after=p.after, history=self._history())

    # -- undo and redo

    def undo(self) -> dict[str, Any]:
        """Apply the inverse of the last edit applied here: refused if the file changed outside the editor since,
        and checked as an edit is (it must import and prove, unless it returns to a state that already failed)."""
        return self.worker.run(lambda: self._step(back=True))

    def redo(self) -> dict[str, Any]:
        """Apply again the last edit undone, on the same terms as :meth:`undo`."""
        return self.worker.run(lambda: self._step(back=False))

    def _step(self, back: bool) -> dict[str, Any]:
        verb = "undo" if back else "redo"
        k = self.position - 1 if back else self.position
        if not 0 <= k < len(self.history):
            return dict(ok=False, op=verb, reason=f"nothing to {verb}", history=self._history())
        st = self.history[k]
        text = self.path.read_text(encoding="utf-8")
        if _hash(text) != (st.after if back else st.before):
            return dict(ok=False, op=verb, what=f"{verb} {st.what}", history=self._history(),
                        reason=f"{self.path.name} changed outside the editor since this edit was {'applied' if back else 'undone'}: "
                               f"{verb}ing it would overwrite that change, so nothing was written. Put the file back as "
                               f"the editor left it to {verb}, or carry on editing the file as it is.")  # fmt: skip
        new = _apply(text, st.inverse if back else st.hunks)
        if _hash(new) != (st.before if back else st.after):
            return dict(ok=False, op=verb, reason="internal: the diff does not apply; nothing was written", history=self._history())
        v = self.version(text)
        p = Proposal(True, verb, what=f"{verb} {st.what}", old=text, new=new, diff=_rewrite(self.path, text, new).diff())
        self._verify(v, p, st.fails[0] if back else st.fails[1])
        if p.ok:
            try:
                _rewrite(self.path, text, new).apply()
            except RuntimeError as e:
                p.ok, p.reason = False, str(e)
        if p.ok:
            self.proposals.clear()
            self.position += -1 if back else 1
        return {**p.json(), "history": self._history()}

    def _history(self) -> dict[str, Any]:
        """The edits applied in this session, oldest first; whether the file is as the editor left it."""
        try:
            now = _hash(self.path.read_text(encoding="utf-8"))
        except OSError:
            now = ""
        last = self.history[self.position - 1].after if self.position else None
        nxt = self.history[self.position].before if self.position < len(self.history) else None
        return dict(steps=[x.json() for x in self.history], position=self.position,
                    undo=self.position > 0 and now == last, redo=nxt is not None and now == nxt,
                    changed=(last is not None and now != last) or (last is None and nxt is not None and now != nxt))  # fmt: skip

    # -- the edits

    def state(self, target: str | None = None, flow: str | None = None) -> dict[str, Any]:
        """Everything the page shows, read from the file now; ``flow`` "down" draws it top to bottom from now on."""
        if flow in ("down", "right"):
            self.flow = flow
        return self.worker.run(lambda: self._state(target))

    def _state(self, target: str | None) -> dict[str, Any]:
        if target and target != self.target:
            self.target = target
            self.proposals.clear()
        v = self.current()
        return _page_state(self, v)
