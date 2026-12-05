"""Line-by-line profile: FLOPs, bytes, shapes and operations per source line.

``profile(f, **sizes)`` traces ``f`` like ``expex.cost`` (symbolic sizes, no
data), counts each equation with the same rules, and attributes it to the
source line that created it. ``profile(f, *args)`` traces it on real arguments
instead, then compiles and runs it, and adds the measured time and memory::

    >>> print(profile(Transformer.__call__, T=1024, D=512, F=2048, Vocab=32000, blocks=12))
    >>> print(profile(loss, params, x, y))       # also .time and .memory

- Every function the trace passes through gets its own section (``f`` first,
  then the others by cost). An operation counts once, as *self* cost, on the
  innermost line that made it; the lines that called into it show it as
  *calls*. Self costs add up to ``expex.cost(f).flops``.
- Lines in a staged loop are multiplied by its trip count, and say so
  (``×L`` for a loop over a list of modules, ``×T`` for ``range(T)``). Like
  ``expex.cost``, a ``while`` body counts once and a ``cond`` its costliest branch.
- *bytes* is the size of every value a line's operations produce (times the
  trip count): data written, not peak memory (``.memory``, given arguments).
- *ops* counts the line's operations in the traced program (once, not per
  trip): a line with thousands is a Python loop unrolled while tracing.
- ``str()`` is annotated source; ``_repr_html_()`` / ``save(path)`` give a
  self-contained page with a heat map (FLOPs or bytes) and the formulas on hover.
"""

import inspect
import linecache
import os
import re
import statistics
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import jax
import numpy as np

from ..function import BoundFn, Fn, unwrap
from . import pages
from .cost import Poly, _numel, cost, flops, si
from .trace import _HERE, keyed, resolve, sub_jaxprs, user_function, with_key

type Key = tuple[str, str, int]  # (file, qualified name, first line): one section


@dataclass
class Line:
    """One source line: its self cost, the cost of what it calls, and what it produces."""

    number: int
    text: str
    flops: Poly = field(default_factory=Poly)
    bytes: Poly = field(default_factory=Poly)
    calls: Poly = field(default_factory=Poly)  # FLOPs of the functions called from here
    loops: list[str] = field(default_factory=list)  # trip counts it is multiplied by
    shapes: list[str] = field(default_factory=list)  # values produced, last one last
    ops: int = 0  # operations in the traced program, inner loops counted once


@dataclass
class Section:
    """A function's source, line by line."""

    name: str
    file: str
    lines: list[Line]

    @property
    def flops(self) -> Poly:
        return sum((ln.flops for ln in self.lines), Poly())


@dataclass
class Profile:
    """Per-line costs of a function and the ones it calls. ``str()`` / ``save()`` show it."""

    name: str
    sizes: list[str]  # size names, display order
    given: dict[str, int]  # sizes given as keywords (a list's length as ``L``)
    flops: Poly  # total, as ``expex.cost`` (formulas here are in all sizes: see ``number``)
    sections: list[Section]
    other: Poly  # FLOPs not on any line of these functions (argument checks, ...)
    notes: list[str] = field(default_factory=list)
    count: int = 0  # operations in the traced program
    time: dict[str, float] = field(default_factory=dict)  # seconds (trace, compile, first_run, run): given arguments
    memory: dict[str, int] = field(default_factory=dict)  # XLA's bytes (arguments, outputs, temporaries, total): same

    @property
    def bytes(self) -> Poly:
        return sum((ln.bytes for s in self.sections for ln in s.lines), Poly())

    def number(self, p: Poly) -> Poly:
        """``p`` with the given sizes put in: a number once every size is given."""
        return p.subs(self.given)

    def share(self, p: Poly, of: Poly) -> float:
        """``p / of`` at the given sizes (every other size at 1000)."""
        return self.number(p).sample() / t if (t := self.number(of).sample()) else 0.0

    def _cell(self, p: Poly, unit: str) -> tuple[str, str]:
        return p.format(self.sizes), "" if (v := self.number(p).value) is None else si(v, unit)

    def _total(self, p: Poly, unit: str, clip: bool = False) -> str:
        f, n = self._cell(p, unit)
        return n if not p.names() else (_clip(f) if clip else f) + (f"  = {n}" if n else "")

    def _sizes(self) -> str:
        if self.time:
            return f"on the given arguments, {self.count} operations"
        sizes = [n for n in self.sizes if n not in self.given] + [f"{k}={v}" for k, v in self.given.items()]
        return f"sizes: {', '.join(sizes) or 'none'}, {self.count} operations"

    def _measured(self) -> list[str]:
        t, m = self.time, self.memory
        return ([f"time   trace {_secs(t['trace'])} · compile {_secs(t['compile'])} · run {_secs(t['run'])} (first run {_secs(t['first_run'])})"] if t else []) + (
            [f"memory {si(m['total'], 'B')} = arguments {si(m['arguments'], 'B')} + outputs {si(m['outputs'], 'B')} + temporaries {si(m['temporaries'], 'B')} (XLA's)"] if m else [])  # fmt: skip

    def __str__(self) -> str:
        shares = "   (shares: every size at 1000)" if self.number(self.flops).value is None else ""
        out = [f"{self.name}   ({self._sizes()})", f"  flops  {self._total(self.flops, 'FLOP')}",
               f"  bytes  {self._total(self.bytes, 'B', True)}{shares}", *("  " + m for m in self._measured())]  # fmt: skip
        cut = {id(s): _indent(s) for s in self.sections}
        width = min(max((len(ln.text.rstrip()) - cut[id(s)] for s in self.sections for ln in s.lines), default=20), 56)
        for s in self.sections:
            pct = 100 * self.share(s.flops, self.flops)
            out += ["", f"── {s.name}   {_short(s.file)}:{s.lines[0].number}   self {pct:.1f}%"]
            for ln in s.lines:
                src = ln.text.rstrip()[cut[id(s)] :]
                src = src if len(src) <= width else src[: width - 1] + "…"
                row = f"{ln.number:5d} | {src:<{width}}"
                if ln.flops.terms or ln.bytes.terms or ln.calls.terms or ln.ops:
                    share = self.share(ln.flops, self.flops)
                    f, n = self._cell(ln.flops, "FLOP") if ln.flops.terms else ("-", "")
                    loop = "×" + "·".join(ln.loops) + " " if ln.loops else ""
                    f = _clip(f) if ln.flops.names() or not n else n
                    num = f" {n:>11}" if self.given else ""
                    b, bn = self._cell(ln.bytes, "B")
                    row += f"  {(ln.shapes or [''])[-1]:<14} {loop + f:<28}{num} {100 * share:5.1f}% {_bar(share):<10}"
                    row += f" {(bn or _clip(b) + ' B') if ln.bytes.terms else '':>9} {ln.ops:4d} ops"
                    if (cs := self.share(ln.calls, self.flops)) >= 5e-4:
                        row += f"  calls {100 * cs:.1f}%"
                out.append(row.rstrip())
        if self.other.terms:
            out.append(f"\n(not on a source line: {self._cell(self.other, 'FLOP')[1] or self.other.format(self.sizes)})")
        return "\n".join(out + [f"note: {n}" for n in dict.fromkeys(self.notes)])

    __repr__ = __str__

    def _repr_html_(self) -> str:
        data: dict[str, Any] = {"title": self.name, "sizes": self._sizes(), "extra": self._measured() + [f"note: {n}" for n in dict.fromkeys(self.notes)],
                "total": self._cell(self.flops, "FLOP"), "bytes": self._cell(self.bytes, "B"), "sections": []}  # fmt: skip
        for s in self.sections:
            rows = [{"n": ln.number, "src": ln.text.rstrip()[_indent(s) :], "f": self._cell(ln.flops, "FLOP"),
                     "b": self._cell(ln.bytes, "B"), "c": self._cell(ln.calls, "FLOP") if ln.calls.terms else None,
                     "fs": self.share(ln.flops, self.flops), "bs": self.share(ln.bytes, self.bytes),
                     "cs": self.share(ln.calls, self.flops), "loops": ln.loops, "shapes": ln.shapes[-4:], "o": ln.ops,
                     "hot": bool(ln.flops.terms or ln.bytes.terms or ln.calls.terms or ln.ops)} for ln in s.lines]  # fmt: skip
            data["sections"].append({"name": s.name, "file": f"{_short(s.file)}:{s.lines[0].number}", "share": self.share(s.flops, self.flops), "bshare": self.share(sum((ln.bytes for ln in s.lines), Poly()), self.bytes), "rows": rows})  # fmt: skip
        uid = pages.uid("txp")
        css = (pages.tokens("#ID", _LIGHT, _DARK) + _CSS).replace("#ID", "#" + uid)
        script = _JS.replace("ID", pages.data(uid)).replace("%DATA%", pages.data(data))  # the id first: data may say ID
        return f'<div class="txp" id="{uid}"><style>{css}</style>{_BODY}<script>{script}</script></div>'

    def html(self) -> str:
        """The page ``save`` writes: :meth:`_repr_html_` as a standalone document."""
        return pages.document(f"{self.name} profile", self._repr_html_(), "body{padding:0}")

    def save(self, path: str) -> str:
        """Write the HTML page to ``path``; returns the path."""
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.html())
        return path


def _indent(s: Section) -> int:
    return min((len(t) - len(t.lstrip()) for ln in s.lines if (t := ln.text.rstrip())), default=0)


def _clip(formula: str) -> str:
    return formula if len(formula) <= 24 else formula.split(" + ")[0].split(" - ")[0] + " + …"


def _secs(s: float) -> str:
    return f"{s * 1e6:.0f} us" if s < 1e-3 else f"{s * 1e3:.1f} ms" if s < 1 else f"{s:.2f} s"


def _bar(share: float) -> str:
    return "█" * round(10 * share) if share >= 0.01 else ""


def _short(file: str) -> str:
    rel = os.path.relpath(file)
    return os.path.basename(file) if rel.startswith("..") else rel


def _stack(eqn: Any) -> list[tuple[Key, int]] | None:
    """The user's frames that made ``eqn``, innermost first, as (section, line).

    expex's own frames are skipped, and so are the helper functions its
    rewriting creates (``__bn_body_1__``): their lines belong to the enclosing function.
    """
    from jax._src import source_info_util as su

    tb = eqn.source_info.traceback
    if tb is None:
        return None
    out: list[tuple[Key, int]] = []
    pending: int | None = None
    for code, lasti in zip(*tb.raw_frames()):
        if not su.is_user_filename(code.co_filename) or os.path.abspath(code.co_filename).startswith(_HERE):
            continue
        line = su.raw_frame_to_frame(code, lasti).start_line
        if code.co_name.startswith("__bn_"):
            pending = line if pending is None else pending
            continue
        key = (code.co_filename, code.co_qualname, code.co_firstlineno)
        line, pending = (pending if pending is not None else line), None
        if not out or out[-1][0] != key:
            out.append((key, line))
    return out or None


class _Walk:
    """One trace's per-line costs: ``lines[(section, line)]``."""

    def __init__(self, root: tuple[str, str], n: int, lists: bool):
        self.root, self.n, self.lists = root, n, lists
        self.lines: dict[tuple[Key, int], Line] = {}
        self.other, self.other_ops = Poly(), 0

    def line(self, at: tuple[Key, int]) -> Line:
        return self.lines.setdefault(at, Line(at[1], ""))

    def cut(self, stack: list[tuple[Key, int]] | None) -> list[tuple[Key, int]]:
        """``stack`` up to the profiled function; [] if it is not in it."""
        for i in range(len(stack or []) - 1, -1, -1):
            if stack[i][0][:2] == self.root:  # type: ignore[index]
                return stack[: i + 1]  # type: ignore[index]
        return []

    def run(self, jaxpr: Any, mult: Poly, loops: list[tuple[int, str]], outer: list[tuple[Key, int]]) -> None:
        for eqn in getattr(jaxpr, "jaxpr", jaxpr).eqns:
            stack = self.cut(st := _stack(eqn) or [])
            if not stack and outer:  # a body traced apart from its caller: continue the caller's stack
                stack = [*st, *outer[st[-1][0] == outer[0][0] :]] if st else outer
            name, p = eqn.primitive.name, eqn.params
            if name == "optimization_barrier" and "expex-" not in str(eqn.source_info.name_stack):
                continue  # between unrolled layers (staging/loops.py): writes nothing
            subs = [j for _, j in sub_jaxprs(p)]
            if name == "scan":
                n = p["length"]
                label = "L" if self.lists and isinstance(n, int) and n == self.n else Poly.of(n).format()
                for j in subs:
                    self.run(j, mult * Poly.of(n), loops + [(len(stack), label)], stack)
            elif name == "cond":  # the costliest branch counts; the others only for their operations
                costs = [flops(j, []) for j in subs]
                best = costs.index(max(costs, key=Poly.sample))
                for i, j in enumerate(subs):
                    self.run(j, mult if i == best else Poly(), loops, stack)
            else:
                for j in subs:
                    self.run(j, mult, loops, stack)
            fl = Poly() if subs else flops(SimpleNamespace(eqns=[eqn]), []) * mult
            avals = [v.aval for v in eqn.outvars if hasattr(getattr(v, "aval", None), "shape")]
            by = sum((_numel(a.shape) * _itemsize(a.dtype) for a in avals), Poly()) * mult if not subs else Poly()
            if not stack:
                self.other, self.other_ops = self.other + fl, self.other_ops + 1
                continue
            shapes = [_pretty(a.str_short(short_dtypes=True)) for a in avals if _itemsize(a.dtype)]
            for i, at in enumerate(stack):
                ln = self.line(at)
                if i == 0:
                    ln.flops, ln.bytes, ln.ops = ln.flops + fl, ln.bytes + by, ln.ops + 1
                elif not mult.terms:  # a branch that does not count
                    break
                else:
                    ln.calls += fl
                if fl.terms or by.terms or (subs and shapes) or i:
                    ln.shapes = [s for s in ln.shapes if s not in shapes[-1:]] + shapes[-1:]
                for k, label in loops:
                    if i <= len(stack) - k and label not in ln.loops and (fl.terms or by.terms or i):
                        ln.loops.append(label)


def _itemsize(dtype: Any) -> int:
    try:
        return np.dtype(dtype).itemsize
    except TypeError:
        return 0  # random keys and other extended dtypes


def _pretty(shape: str) -> str:
    return re.sub(r"floordiv\((\w+), (\d+)\)", r"\1//\2", shape)


def _source(key: Key) -> tuple[str, list[str], int]:
    file, qual, first = key
    lines = linecache.getlines(file)
    block = inspect.getblock(lines[first - 1 :]) if 0 < first <= len(lines) else []
    return qual, list(block), first


def profile(target: Any, /, *args: Any, repeat: int = 5, **sizes: Any) -> Profile:
    """Cost of every source line of ``target`` and of the functions it calls.

    ``target`` and the keywords are as for ``expex.cost``: an ``@fn`` or a struct
    method (unbound: sizes stay symbolic; bound: the instance's sizes), static
    parameters (``heads=4``), list lengths (``blocks=12``) and sizes (``T=1024``).

    Given arguments, ``profile(f, *args, **kwargs)`` traces any function on them
    instead, compiles it, runs it ``repeat`` times and adds ``.time`` (seconds
    to trace, compile, run first and run: the median) and ``.memory`` (XLA's
    bytes of the compiled call). Pass ``jax.grad(f)`` to see a backward pass.
    """
    if args:
        return _measure(target, args, sizes, repeat)
    total = cost(target, **sizes)
    s = resolve(target, sizes, "profile")
    raw = getattr(s.f.raw, "__func__", s.f.raw)
    root = (raw.__code__.co_filename, raw.__code__.co_qualname)
    walks: list[_Walk] = []
    consts: list[Any] = []
    for n in (1, 2):
        jaxpr, _, lists = s.trace(n)
        w = _Walk(root, n, bool(lists))
        w.run(jaxpr, Poly.of(1), [], [])
        walks.append(w)
        consts = consts or list(getattr(jaxpr, "consts", []))
        if not lists:
            break
    if len(walks) == 2:  # linear in the list length: extrapolate from 1 and 2, as expex.cost does
        (w1, w), L = walks, Poly.of("L") - 1  # operations: those of the 1-element trace
        for at, a in w1.lines.items():
            w.lines.setdefault(at, Line(a.number, "", loops=a.loops, shapes=a.shapes))
        for at, b in w.lines.items():
            a = w1.lines.get(at, Line(b.number, ""))
            b.flops, b.bytes = a.flops + L * (b.flops - a.flops), a.bytes + L * (b.bytes - a.bytes)
            b.calls, b.ops = a.calls + L * (b.calls - a.calls), a.ops
        w.other, w.other_ops = w1.other + L * (w.other - w1.other), w1.other_ops
    return _build(total.name, [*total.sizes, *total.given], total.given, walks[-1], total.notes, consts)


def _measure(f: Any, args: tuple[Any, ...], kwargs: dict[str, Any], repeat: int) -> Profile:
    """``profile`` on real arguments: one trace, walked for the lines, compiled, timed and measured."""
    run, args, kwargs = keyed(f, args, kwargs)
    jf, t = jax.jit(run), [time.perf_counter()]
    key, traced = with_key(lambda k: (k, jf.trace(k, *args, **kwargs)), f)
    t.append(time.perf_counter())
    compiled = traced.lower().compile()
    t.append(time.perf_counter())
    for _ in range(1 + max(1, repeat)):
        jax.block_until_ready(compiled(key, *args, **kwargs))
        t.append(time.perf_counter())
    g, code = f, None
    while g is not None:  # through jit, grad, @fn, methods: the user's own function
        g = unwrap(g)
        g = g.fn if isinstance(g, BoundFn) else g
        g = g.raw if isinstance(g, Fn) else g
        g = getattr(g, "__func__", g)
        g, code = getattr(g, "__wrapped__", None), getattr(g, "__code__", None)
    w = _Walk((code.co_filename, code.co_qualname) if code else ("", ""), 0, False)
    w.run(traced.jaxpr, Poly.of(1), [], [])
    name = user_function(code.co_qualname).rpartition("<locals>.")[2] if code else repr(f)
    p = _build(name, [], {}, w, [], list(traced.jaxpr.consts))
    stats, steps = compiled.memory_analysis(), np.diff(t).tolist()
    p.time = {"trace": steps[0], "compile": steps[1], "first_run": steps[2], "run": statistics.median(steps[3:])}
    p.memory = {k: int(getattr(stats, f"{a}_size_in_bytes", 0) or 0) for k, a in (("arguments", "argument"), ("outputs", "output"), ("temporaries", "temp"))}  # fmt: skip
    p.memory["total"] = sum(p.memory.values())
    return p


def _build(name: str, sizes: list[str], given: dict[str, int], w: _Walk, notes: list[str], consts: list[Any]) -> Profile:
    """The profile of a walked trace: each section's source with the walk's lines on it, and lints."""
    sections: dict[Key, Section] = {}
    for key in dict.fromkeys(k for k, _ in w.lines):
        qual, src, first = _source(key)
        rows = [Line(first + i, t) for i, t in enumerate(src)] or [Line(0, "<source unavailable>")]
        sections[key] = Section(qual, key[0], rows)
    for (key, num), ln in w.lines.items():
        rows = sections[key].lines
        row = next((r for r in rows if r.number == num), None)
        if row is None:  # a line outside the function's block: append it
            rows.append(row := Line(num, linecache.getline(key[0], num)))
        row.flops, row.bytes, row.calls, row.loops, row.shapes, row.ops = ln.flops, ln.bytes, ln.calls, ln.loops, ln.shapes, ln.ops  # fmt: skip
    main = [k for k in sections if k[:2] == w.root]
    rest = sorted((k for k in sections if k not in main), key=lambda k: -sections[k].flops.subs(given).sample())
    total = sum((ln.flops for ln in w.lines.values()), w.other)  # = expex.cost's total, before the sizes are put in
    count = w.other_ops + sum(ln.ops for ln in w.lines.values())
    notes = list(notes)
    (at, top) = max(w.lines.items(), key=lambda kv: kv[1].ops, default=(None, Line(0, "")))
    if at and top.ops >= 50 and top.ops >= 0.2 * count:
        notes.append(f"{top.ops} of {count} operations come from line {top.number} ({at[0][1]}): probably a Python loop "
                     "unrolled while tracing. Inside @fn a loop over an array or range becomes lax.scan: check `expex.explain(f)`.")  # fmt: skip
    if big := sorted((int(c.nbytes) for c in consts if getattr(c, "nbytes", 0) >= 1e6), reverse=True):
        notes.append(f"{len(big)} array(s) captured as constants, the largest {si(big[0], 'B')}: they are embedded "
                     "in the compiled program; pass large arrays as arguments instead.")  # fmt: skip
    return Profile(name, sizes, given, total, [sections[k] for k in main + rest], w.other, notes, count)


_LIGHT = "--heat:255,110,40;--mem:40,120,255"
_DARK = "--heat:255,120,60;--mem:90,150,255"
_CSS = """#ID{background:var(--hd);color:var(--fg);font:14px/1.45 system-ui,sans-serif;border-radius:8px}#ID *{box-sizing:border-box}
#ID .pm{max-width:1180px;margin:0 auto;padding:20px 16px 48px}#ID h1{font-size:18px;margin:0 0 4px;overflow-wrap:anywhere}
#ID .meta{color:var(--mu);margin-bottom:14px;overflow-wrap:anywhere}#ID .meta b{color:var(--fg)}
#ID .bar{display:flex;gap:8px;align-items:center;margin-bottom:16px;flex-wrap:wrap}
#ID button{font:inherit;border:1px solid var(--ln);background:var(--bg);color:var(--fg);padding:4px 12px;border-radius:6px;cursor:pointer}
#ID button[aria-pressed=true]{border-color:currentColor;font-weight:600}
#ID details{background:var(--bg);border:1px solid var(--ln);border-radius:8px;margin-bottom:12px;overflow:hidden}
#ID summary{padding:8px 12px;cursor:pointer;display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}
#ID summary .nm{font-weight:600;font-family:ui-monospace,monospace}#ID summary .fl{color:var(--mu);font-size:12px}#ID summary .pc{margin-left:auto;font-variant-numeric:tabular-nums}
#ID .code{overflow-x:auto;border-top:1px solid var(--ln)}
#ID .row{display:grid;grid-template-columns:3.2em minmax(28em,1fr) 17em;font:12.5px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;min-width:min-content}
#ID .row>*{padding:0 8px;white-space:pre}#ID .no{color:var(--mu);text-align:right;user-select:none}
#ID .src{background:rgba(var(--heat),var(--a,0))}#ID .mem .src{background:rgba(var(--mem),var(--b,0))}
#ID .s:not(.mem) .vb,#ID .mem .vf{display:none}#ID .cost b{font-weight:500}#ID .cost{color:var(--mu);text-align:right;font-variant-numeric:tabular-nums;overflow:hidden;text-overflow:ellipsis}#ID .hot .cost{color:var(--fg)}
#ID .loop{font-size:11px;border:1px solid var(--ln);border-radius:4px;padding:0 4px;margin-right:6px;color:var(--mu)}
#ID .tip{position:fixed;pointer-events:none;background:var(--tip);color:var(--tipfg);padding:8px 10px;border-radius:6px;font:12px/1.5 ui-monospace,monospace;max-width:min(520px,calc(100vw - 24px));white-space:pre-wrap;display:none;z-index:9}
@media (max-width:700px){#ID .row{grid-template-columns:2.6em minmax(24em,1fr) 10em}#ID .cost .f{display:none}
#ID .cost{position:sticky;right:0;background:var(--bg);box-shadow:-6px 0 8px -6px rgba(0,0,0,.25)}}"""
_BODY = """<div class="pm"><h1 class="t"></h1><div class="meta"></div>
<div class="bar"><span>Heat by</span><button class="bf" aria-pressed="true">FLOPs</button><button class="bm" aria-pressed="false">bytes written</button></div>
<div class="s"></div></div><div class="tip"></div>"""
_JS = """(()=>{const D=%DATA%,R=document.getElementById(ID),$=c=>R.querySelector("."+c),pct=x=>(100*x).toFixed(x<0.001?2:1)+"%";
$("t").textContent=D.title;$("meta").append(D.sizes+" · total ",Object.assign(document.createElement("b"),{textContent:D.total[1]||D.total[0]})," · "+(D.bytes[1]||D.bytes[0])+" written · ↳ = in the functions called from the line");D.extra.forEach(t=>$("meta").append(Object.assign(document.createElement("div"),{textContent:t})));
const tip=$("tip"),root=$("s");let mf=Math.max(...D.sections.flatMap(s=>s.rows.map(r=>r.fs)),1e-9),mb=Math.max(...D.sections.flatMap(s=>s.rows.map(r=>r.bs)),1e-9);
D.sections.forEach((s,i)=>{const d=document.createElement("details");d.open=i<4;d.dataset.name=s.name;const sm=document.createElement("summary");
 sm.innerHTML='<span class="nm"></span><span class="fl"></span><span class="pc"></span>';sm.children[0].textContent=s.name;sm.children[1].textContent=s.file;sm.children[2].innerHTML='<span class="vf"></span><span class="vb"></span>';sm.children[2].children[0].textContent=pct(s.share)+" of FLOPs";sm.children[2].children[1].textContent=pct(s.bshare)+" of bytes";
 const c=document.createElement("div");c.className="code";d.append(sm,c);
 s.rows.forEach(r=>{const e=document.createElement("div");e.className="row"+(r.hot?" hot":"");
  e.style.setProperty("--a",Math.sqrt(r.fs/mf)*0.55);e.style.setProperty("--b",Math.sqrt(r.bs/mb)*0.55);
  const n=document.createElement("span");n.className="no";n.textContent=r.n;const t=document.createElement("span");t.className="src";t.textContent=r.src||" ";
  const k=document.createElement("span");k.className="cost";
  if(r.hot){if(r.loops.length){const l=document.createElement("span");l.className="loop";l.textContent="×"+r.loops.join("·");k.append(l)}
   const cell=(cls,num,txt)=>{const v=document.createElement("span");v.className=cls;const f=document.createElement("span");f.className="f";f.textContent=num?num+"  ":"";
    const q=document.createElement("b");q.textContent=txt;v.append(f,q);k.append(v)};
   cell("vf",r.fs?r.f[1]:"",r.fs>=5e-4?pct(r.fs):r.cs>=5e-4?"↳ "+pct(r.cs):"");cell("vb",r.bs?r.b[1]:"",r.bs>=5e-4?pct(r.bs):"");
   e.dataset.tip=[r.shapes.length?"produces  "+r.shapes.join(", "):"","FLOPs     "+r.f[0]+(r.f[1]?"  = "+r.f[1]:"")+"  ("+pct(r.fs)+")",r.c?"calls     "+r.c[0]+(r.c[1]?"  = "+r.c[1]:"")+"  ("+pct(r.cs)+")":"","bytes     "+r.b[0]+(r.b[1]?"  = "+r.b[1]:""),"ops       "+r.o,r.loops.length?"in a loop: ×"+r.loops.join(" × "):""].filter(Boolean).join("\\n")}
  e.append(n,t,k);c.append(e)});root.append(d)});
const show=(e,x,y)=>{tip.textContent=e.dataset.tip;tip.style.display="block";const w=tip.offsetWidth,h=tip.offsetHeight;tip.style.left=Math.max(8,Math.min(x+14,innerWidth-w-8))+"px";tip.style.top=(y+h+20>innerHeight?y-h-10:y+16)+"px"};
root.addEventListener("pointermove",ev=>{const e=ev.target.closest(".row[data-tip]");e?show(e,ev.clientX,ev.clientY):tip.style.display="none"});
root.addEventListener("pointerdown",ev=>{const e=ev.target.closest(".row[data-tip]");e&&show(e,ev.clientX,ev.clientY)});
root.addEventListener("pointerleave",()=>tip.style.display="none");
const mode=m=>{root.classList.toggle("mem",m);$("bf").setAttribute("aria-pressed",!m);$("bm").setAttribute("aria-pressed",m)};
$("bf").onclick=()=>mode(false);$("bm").onclick=()=>mode(true)})();"""
