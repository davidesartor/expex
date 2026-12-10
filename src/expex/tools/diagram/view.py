"""One view of the model: which boxes are open at a depth, the nodes and edges drawn, labels and the outline."""

import re
from collections import defaultdict
from typing import Any

#: Share of the measured time from which a box is drawn one step hotter (5 steps).
HEAT = (0.02, 0.08, 0.2, 0.4)


def _amount(x: float, unit: str) -> str:
    """``1.23 ms`` for seconds, ``4.5 GFLOP`` for FLOPs."""
    if unit == "s":
        for scale, name in ((1.0, "s"), (1e-3, "ms"), (1e-6, "µs")):
            if x >= scale:
                return f"{x / scale:.3g} {name}"
        return f"{x * 1e9:.3g} ns"
    for scale, name in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if x >= scale:
            return f"{x / scale:.3g} {name}FLOP"
    return f"{x:.3g} FLOP"


def heat(share: float) -> int:
    """0 (cold) to 4 (hottest): the step of ``HEAT`` a share of the total time reaches."""
    return sum(share >= h for h in HEAT)


def _timing(m: dict[str, Any], b: dict[str, Any]) -> str:
    """`` · 1.23 ms · 45.6%`` for a timed box, else ''."""
    t = m.get("timing")
    if not t or "t" not in b:
        return ""
    return f"{_amount(b['t'], t['unit'])} · {b['s']:.1%}"


def _label(m: dict[str, Any], b: dict[str, Any]) -> str:
    """A closed call's node: name, types, and its time or what failed in it."""
    lines = [("✗ " if b.get("err") else "") + b["l"] + (" · vectorized" if b["vectorize"] else "")]
    err = m.get("error")
    if b.get("err") == 2 and err and err["got"]:  # argument (or local) received vs declared, or the result
        arg = "return value" not in err["head"]
        lines.append(f"received {err['got']}" if arg else f"{b['ins']} → {err['got']}")
        lines.append(f"declared {err['declared']}")
    else:
        lines.append(f"{b['ins']} → {b['outs'] or '?'}")
        if b.get("err") == 1:
            lines.append("fails inside")
    if t := _timing(m, b):
        lines.append(t)
    return "\n".join(lines)


def _view(m: dict[str, Any], expanded: set[int], full: bool = False) -> tuple[list[tuple[str, str, str, int]], list[Any], list[int], str | None]:  # fmt: skip
    """The visible graph: nodes (id, kind, label, parent box), edges (from, to, type), drawn boxes,
    and the node that failed (for ``explain``), if any.

    Atoms inside a closed call become that call's node; unlabelled atoms elsewhere
    are passed through. An edge is labelled with the type of the array as it
    leaves its source, or as it enters its target if that is a call (whose
    label says what it takes). With ``full``, edges also carry both types.
    """
    boxes, atoms = m["boxes"], m["atoms"]
    rep: list[int | None] = []  # the closed call that swallows each box
    for i, b in enumerate(boxes):
        up = rep[b["p"]] if b["p"] >= 0 else None
        rep.append(up if up is not None else i if b["k"] == "call" and not (b["o"] and i in expanded) else None)
    nodes: dict[str, tuple[str, str, str, int]] = {}
    key: list[str] = []
    for i, (box, label, kind, *_) in enumerate(atoms):
        r = rep[box] if box >= 0 else None
        if r is not None:
            key.append(f"b{r}")
            nodes.setdefault(key[-1], (key[-1], "call", _label(m, boxes[r]), boxes[r]["p"]))
        elif label:
            key.append(f"n{i}")
            nodes[key[-1]] = (key[-1], kind, label, box)
        else:
            key.append(f"h{i}")
    _elementwise(m, key, nodes)
    succ: dict[str, list[tuple[str, int]]] = {}
    for a, b, t in m["edges"]:
        if key[a] != key[b]:
            succ.setdefault(key[a], []).append((key[b], t))
    edges: dict[tuple[str, str], tuple[str, str, str]] = {}  # (shown, leaving u, reaching v)
    for u in nodes:
        seen, todo = {u}, [(v, t, t) for v, t in reversed(succ.get(u, []))]
        while todo:  # (node, type leaving u, type reaching the node)
            v, t0, t = todo.pop()
            if v in seen:
                continue
            seen.add(v)
            if v in nodes:
                edges.setdefault((u, v), (m["types"][t if nodes[v][1] == "call" else t0], m["types"][t0], m["types"][t]))
            else:
                todo.extend((w, t0, tw) for w, tw in reversed(succ.get(v, [])))
    drawn: set[int] = set()
    for _, _, _, box in nodes.values():
        while box >= 0 and box not in drawn:
            drawn.add(box)
            box = boxes[box]["p"]
    fail = key[m["error"]["atom"]] if m.get("error") else None
    if full:  # (from, to, type, type leaving the source, type entering the target)
        return list(nodes.values()), [(u, v, *t) for (u, v), t in edges.items()], sorted(drawn), fail
    return list(nodes.values()), [(u, v, t[0]) for (u, v), t in edges.items()], sorted(drawn), fail


#: Short names for the operations an ``elementwise`` node stands for; others (reshapes, ...) go unnamed.
_MATH = {"sub": "sub", "div": "div", "mul": "mul", "add": "add", "neg": "neg", "abs": "abs", "max": "max",
         "min": "min", "integer_pow": "pow", "pow": "pow", "square": "square", "sqrt": "sqrt", "rsqrt": "rsqrt",
         "exp": "exp", "log": "log", "log1p": "log1p", "tanh": "tanh", "logistic": "sigmoid", "erf": "erf",
         "select_n": "where", "sign": "sign", "exp2": "exp2", "sin": "sin", "cos": "cos"}  # fmt: skip


def _elementwise(m: dict[str, Any], key: list[str], nodes: dict[str, tuple[str, str, str, int]]) -> None:
    """Make the hidden operations that join values from different nodes visible, as ``elementwise`` nodes."""
    atoms = m["atoms"]
    preds: dict[int, list[int]] = defaultdict(list)
    for a, b, _ in m["edges"]:
        preds[b].append(a)
    hidden = lambda i: key[i][0] == "h"
    seen: list[frozenset[str]] = []  # the nodes each atom's value comes from (itself if it is one)
    joins = []
    for i in range(len(atoms)):
        sets = [seen[a] for a in preds[i] if a < i]  # (the graph editor's models carry loop values backwards)
        seen.append(frozenset({key[i]}) if not hidden(i) else frozenset().union(*sets))
        if hidden(i) and len(set(sets)) >= 2 and len(seen[i]) >= 2:
            joins.append(i)
    if not joins:
        return
    succ: dict[int, list[int]] = defaultdict(list)
    for a, b, _ in m["edges"]:
        succ[a].append(b)
    parent = {j: j for j in joins}

    def find(j: int) -> int:
        while parent[j] != j:
            parent[j] = parent[parent[j]]
            j = parent[j]
        return j

    owner: dict[int, int] = {}  # hidden atom -> a join whose run it is in
    for j in joins:
        todo = [j]
        while todo:
            a = todo.pop()
            if a in owner:
                if find(owner[a]) != find(j):
                    parent[find(owner[a])] = find(j)
                continue
            owner[a] = j
            todo += [b for b in succ[a] if hidden(b) and atoms[b][0] == atoms[j][0]]
    runs: dict[int, list[int]] = defaultdict(list)
    for a, j in owner.items():
        runs[find(j)].append(a)
    for root, members in runs.items():
        members.sort()
        names = list(dict.fromkeys(_MATH[atoms[a][3]] for a in members if len(atoms[a]) > 3 and atoms[a][3] in _MATH))
        text = " · ".join(names[:4]) + (" …" if len(names) > 4 else "")
        nid = f"e{members[0]}"
        for a in members:
            key[a] = nid
        nodes[nid] = (nid, "op", "elementwise" + (f"\n{text}" if text else ""), atoms[members[0]][0])
    order: dict[str, int] = {}  # nodes in the order their first atom comes
    for i, k in enumerate(key):
        order.setdefault(k, i)
    items = sorted(nodes.items(), key=lambda kv: order.get(kv[0], 0))
    nodes.clear()
    nodes.update(items)


def _feeds(edges: list[tuple[str, str, str]], node: str | None) -> tuple[set[str], set[int]]:
    """The nodes from which ``node`` is reached, and the indices of the edges between them."""
    if node is None:
        return set(), set()
    seen, todo = {node}, [node]
    while todo:
        v = todo.pop()
        for u, w, _ in edges:
            if w == v and u not in seen:
                seen.add(u)
                todo.append(u)
    return seen - {node}, {i for i, (u, w, _) in enumerate(edges) if w in seen and u in seen}


def _opened(m: dict[str, Any]) -> set[int]:
    """The calls open at the model's depth: those shallower, and those around a failing call."""
    return {i for i, b in enumerate(m["boxes"]) if b["k"] == "call" and (b["d"] < m["depth"] or b.get("err") == 1)}


def outline(m: dict[str, Any]) -> str:
    """The calls and loops as an indented outline, with times or the failure."""
    boxes, t, err = m["boxes"], m.get("timing"), m.get("error")
    kids: dict[int, list[int]] = {}
    for i, b in enumerate(boxes):
        kids.setdefault(b["p"], []).append(i)
    rows: list[tuple[str, str, str]] = []

    def walk(box: int, ind: str) -> None:
        for i in kids.get(box, []):
            b = boxes[i]
            if b["k"] == "loop" and b["l"] in ("then", "else") and not kids.get(i):
                continue
            name = ind + b["l"] + (" · vectorized" if b.get("vectorize") else "")
            if b["k"] == "call":
                what = f"{b['ins']} → {b['outs'] or '?'}"
            else:
                what = ""
            if t and "t" in b:
                bar = "█" * round(b["s"] * 20)
                what = f"{_amount(b['t'], t['unit']):>10}  {b['s']:6.1%}  {bar}"
            if b.get("err") == 2 and err:
                verb = "returned" if "return value" in err["head"] else "received"
                what = f"✗ {verb} {err['got']}, declared {err['declared']}" if err["got"] else f"✗ {err['head']}"
            elif b.get("err") == 1:
                what += "   ✗ fails inside"
            rows.append((name, what, ""))
            walk(i, ind + "  ")

    walk(-1, "  ")
    head = m["name"]
    if t:
        if t["unit"] == "s":
            head += (f"   measured with jax.profiler ({t['backend']}): {_amount(t['total'], 's')} of XLA op time"
                     f" per call (summed over threads), {_amount(t['wall'], 's')} wall, median of {t['runs']} runs")  # fmt: skip
        else:
            head += f"   ESTIMATED from FLOPs, not measured ({t['why']}): {_amount(t['total'], 'flop')} per call"
    elif err:
        head += "   ShapeError: traced up to the failing call"
    if m.get("fixed"):  # def f[R: Literal[6]]: R is shown as 6 in the types, so say which sizes are fixed
        types = [e[2] for e in _view(m, _opened(m))[1]]
        head += "   sizes " + " · ".join(
            [n for n in _names(types) if n not in m["fixed"]] + [f"{k} (= {v})" for k, v in m["fixed"].items()]
        )
    width = max([len(r[0]) for r in rows] + [len("  (outside the calls)") if t else 0]) + 2
    lines = [head] + [f"{name:<{width}}{what}".rstrip() for name, what, _ in rows]
    if t and t.get("outside"):
        lines.append(f"{'  (outside the calls)':<{width}}{_amount(t['outside'], t['unit']):>10}  {t['outside'] / t['total']:6.1%}")  # fmt: skip  # noqa: E501
    if err:
        nodes, edges, _, fail = _view(m, _opened(m))
        feeds, _ = _feeds(edges, fail)
        names = {n[0]: n[2].split("\n")[0] for n in nodes}
        order = [n[0] for n in nodes if n[0] in feeds or n[0] == fail]
        lines += ["", "  path:  " + " → ".join(names[n] for n in order), ""]
        lines += ["  " + ln if ln else "" for ln in err["message"].splitlines()]
    return "\n".join(lines)


_DIMS = re.compile(r"\[([^\]]*)\]")


def _names(types: list[str]) -> list[str]:
    """The size names in array types, in order: ``['T', 'D']`` from ``f32[T, D // 4]``."""
    out: list[str] = []
    for t in types:
        for inside in _DIMS.findall(t):
            out += [n for n in re.findall(r"[A-Za-z_]\w*", inside) if n not in out and n != "Any"]  # Any: any size
    return out
