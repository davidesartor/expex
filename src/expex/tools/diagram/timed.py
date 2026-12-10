"""Measured time, ``diagram.timed(f, *args)``: the model of a run on real arguments, with each box's time.

The trace is compiled under ``jax.jit`` and run under ``jax.profiler``. The profiler's
events name XLA instructions (``fusion.12``), not scopes, so each is looked up in the
compiled HLO, whose ``op_name`` metadata carries the ``Name#uid`` scopes of the calls it
came from. A fusion is split between the calls of its instructions; a staged loop's body
runs once per iteration and each run is an event, so ``× L`` boxes add up their
iterations. Without a profiler, shares are estimated from FLOPs per box (as
``expex.tools.cost`` counts them) and labelled so.
"""

import gzip
import json
import re
import statistics
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import jax

from ...core import function as _fn
from ...core.annotations.dims import fmt_dim
from .model import _TOKEN, _Builder, _Hook, _name, _split

#: XLA instructions whose events contain the events of the instructions they run.
_CONTROL = {"while", "conditional", "call", "async-start", "async-update", "async-done"}


_PLUMBING = {"parameter", "constant", "bitcast", "get-tuple-element", "tuple"}


def _hlo(text: str) -> tuple[dict[str, tuple[str, str, str | None]], dict[str, list[str]]]:
    """From compiled HLO text: instruction -> (opcode, op_name, called computation), computation -> instructions."""
    instrs: dict[str, tuple[str, str, str | None]] = {}
    comps: dict[str, list[str]] = {}
    cur: str | None = None
    for line in text.splitlines():
        if line and not line[0].isspace() and line.rstrip().endswith("{"):
            words = line.split()
            cur = (words[1] if words[0] == "ENTRY" else words[0]).lstrip("%")
            comps[cur] = []
        elif cur is not None and " = " in line:
            lhs, rhs = line.split(" = ", 1)
            name = lhs.split()[-1].lstrip("%")
            rest = rhs
            if rest.startswith("("):  # a tuple type
                level = 0
                for j, c in enumerate(rest):
                    level += (c == "(") - (c == ")")
                    if level == 0:
                        rest = rest[j + 1 :]
                        break
            else:
                rest = rest.split(" ", 1)[1] if " " in rest else ""
            op = re.match(r"\s*([\w\-]+)", rest)
            calls = re.search(r"calls=%?([\w.\-]+)", rhs)
            meta = re.search(r'op_name="([^"]*)"', rhs)
            instrs[name] = (op.group(1) if op else "", meta.group(1) if meta else "", calls.group(1) if calls else None)
            comps[cur].append(name)
    return instrs, comps


def _profile(compiled: Any, arrays: list[Any], module: str, runs: int) -> tuple[dict[str, float], dict[str, float], float]:  # fmt: skip
    """Run ``compiled`` under ``jax.profiler``: (seconds and executions per instruction per run, wall time)."""
    jax.block_until_ready(compiled(*arrays))  # warm up
    walls = []
    for _ in range(runs):
        t0 = time.perf_counter()
        jax.block_until_ready(compiled(*arrays))
        walls.append(time.perf_counter() - t0)
    secs: dict[str, float] = defaultdict(float)
    count: dict[str, float] = defaultdict(float)
    with tempfile.TemporaryDirectory(prefix="expex-profile-") as tmp:
        jax.profiler.start_trace(tmp)
        try:
            for _ in range(runs):
                jax.block_until_ready(compiled(*arrays))
        finally:
            jax.profiler.stop_trace()
        files = sorted(Path(tmp).rglob("*.trace.json.gz"))
        if not files:
            raise RuntimeError("the profiler wrote no trace")
        events = json.loads(gzip.decompress(files[-1].read_bytes()))["traceEvents"]
    for e in events:
        a = e.get("args") or {}
        if e.get("ph") == "X" and a.get("hlo_module") == module and "hlo_op" in a:
            secs[a["hlo_op"]] += float(e.get("dur", 0)) * 1e-6 / runs
            count[a["hlo_op"]] += 1 / runs
    return secs, count, statistics.median(walls)


class _Credit:
    """Adds time to boxes: to a call's box and those around it, from an ``op_name`` scope."""

    def __init__(self, b: _Builder):
        self.b = b
        self.t = [0.0] * len(b.boxes)
        self.n = [0.0] * len(b.boxes)
        self.total = self.outside = 0.0
        # the loops directly in each call (-1: the root), for time spent in a loop outside its calls
        self.loops: dict[int, list[int]] = defaultdict(list)
        for i, box in enumerate(b.boxes):
            if box["k"] == "loop" and (box["p"] < 0 or b.boxes[box["p"]]["k"] == "call"):
                self.loops[box["p"]].append(i)

    def add(self, boxes: set[int], t: float, n: float) -> None:
        self.total += t
        if not boxes:
            self.outside += t
        for i in boxes:
            self.t[i] += t
            self.n[i] += n

    def boxes(self, op_name: str) -> set[int]:
        """The boxes an instruction with this ``op_name`` belongs to (each with its ancestors)."""
        found: set[int] = set()
        last, end = -1, 0
        for m in _TOKEN.finditer(op_name):
            uid = int(m.group(3))
            box = -1 if uid == self.b.hook.root else self.b.by_uid.get(uid)
            if box is None:
                continue
            last, end = box, m.end()
        rest = op_name[end:]
        if (rest.startswith("/while/") or rest.startswith("/cond/")) and len(self.loops.get(last, [])) == 1:
            last = self.loops[last][0]  # in the only loop of the call, outside its calls
        while last >= 0:
            found.add(last)
            last = self.b.boxes[last]["p"]
        return found


def _measured(b: _Builder, compiled: Any, arrays: list[Any], runs: int) -> dict[str, Any]:
    text = compiled.as_text()
    module = text.split()[1].rstrip(",") if text.startswith("HloModule") else ""
    instrs, comps = _hlo(text)
    secs, count, wall = _profile(compiled, arrays, module, runs)
    c = _Credit(b)
    for name, t in secs.items():
        op, op_name, calls = instrs.get(name, ("", "", None))
        if op in _CONTROL:
            continue  # its events contain those of the instructions it runs
        names = [instrs[x][1] for x in comps.get(calls or "", []) if instrs[x][0] not in _PLUMBING and "/" in instrs[x][1]]
        names = names if op == "fusion" and names else [op_name]
        for nm in names:  # a fusion's time is split between the calls of its instructions
            c.add(c.boxes(nm), t / len(names), count[name] / len(names))
    if c.total <= 0:
        raise RuntimeError("the profile has no events for the compiled function")
    for i, box in enumerate(b.boxes):
        box.update(t=c.t[i], s=c.t[i] / c.total, n=round(c.n[i], 2))
    backend = jax.default_backend().upper()
    return dict(unit="s", total=c.total, outside=c.outside, wall=wall, runs=runs, backend=backend, how="profiler")


def _estimated(b: _Builder, why: str) -> dict[str, Any]:
    flops = b.flops or []
    t = [0.0] * len(b.boxes)
    outside = 0.0
    for (box, *_), x in zip(b.atoms, flops):
        if box < 0:
            outside += x
        while box >= 0:
            t[box] += x
            box = b.boxes[box]["p"]
    total = sum(flops) or 1.0
    for i, box in enumerate(b.boxes):
        box.update(t=t[i], s=t[i] / total)
    return dict(unit="flop", total=total, outside=outside, how="estimate", why=why)


def _timed(target: Any, args: tuple[Any, ...], kwargs: dict[str, Any], runs: int = 5) -> dict[str, Any]:
    """The model of ``target(*args, **kwargs)`` with each box's measured (or estimated) time: ``diagram.timed``."""
    arrays, put = _split(args, kwargs)

    def _expex_timed(*xs: Any) -> Any:
        a, k = put(xs)
        return target(*a, **k)

    hook = _Hook()
    token = _fn.CALL_HOOK.set(hook)
    try:
        traced = jax.jit(_expex_timed).trace(*arrays)
        lowered = traced.lower()
    finally:
        _fn.CALL_HOOK.reset(token)
    compiled = lowered.compile()
    b = _Builder(hook, fmt_dim)
    b.walk(traced.jaxpr.jaxpr, -1, {})
    model = b.model(_name(target, hook), 1)
    try:
        model["timing"] = _measured(b, compiled, arrays, runs)
    except Exception as e:  # no profiler (or one running already): estimate from FLOPs
        why = f"the profiler failed: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}".rstrip(": ")
        b = _Builder(hook, fmt_dim, flops=True)
        b.walk(traced.jaxpr.jaxpr, -1, {})
        model = b.model(_name(target, hook), 1)
        model["timing"] = _estimated(b, why)
    return model
