"""The figure's layout: :class:`_Scene` places one view's nodes, boxes and edges (columns by
dependency depth, streams by input, loops as containers) and paints them on a :class:`_Canvas`;
:class:`_Figure` adds the header (name, sizes, timing, error) above the scene.

The layout and the SVG are computed here, in Python, so a figure needs no browser and the
page no CDN (an earlier version drew Mermaid text with Mermaid loaded from a CDN, which
offline pages and sandboxes cannot reach). The style is a paper's architecture figure: the
flow runs left to right (top to bottom with ``model["flow"] == "down"``) in columns by dependency depth, each input a stream with its own
colour (pale boxes, inner ones paler), a box's name in bold over what it produces in grey,
residuals as ``⊕`` with the skip looping over the row, a loop over layers as a
``Block × L`` container, side inputs as dashed orange lines.
"""

import math
from collections import defaultdict
from typing import Any

from .svg import Run, _Canvas, _shape, _tw
from .view import HEAT, _amount, _feeds, _names, _timing, _view, heat


def _display(name: str) -> str:
    """``Block`` for ``Block.__call__``; other names as they are."""
    return name[: -len(".__call__")] if name.endswith(".__call__") else name


class _Scene:
    """One view of a diagram (the calls in ``expanded`` open), laid out and painted."""

    PAD, TOP, GAP, LANE, LANES = 12.0, 36.0, 26.0, 5.0, 24.0

    def __init__(self, m: dict[str, Any], expanded: set[int]):
        self.m, self.expanded = m, set(expanded)
        self.down = m.get("flow") == "down"  # drawn top to bottom, as laid out; else transposed, left to right
        self.B = m["boxes"]
        nodes, edges, drawn, fail = _view(m, self.expanded, full=True)
        self.nodes = {n[0]: n for n in nodes}
        self.order = [n[0] for n in nodes]
        self.edges = edges
        self.fail = fail
        self.feeds, path = _feeds([(u, v, t) for u, v, t, *_ in edges], fail)
        self.path = {(edges[i][0], edges[i][1]) for i in path}
        self._containers(drawn)
        self._roles()

    # -- structure

    def _containers(self, drawn: list[int]) -> None:
        B = self.B
        members: dict[int, list[str]] = {i: [] for i in drawn}  # what each drawn box directly holds
        for n in self.order:
            if self.nodes[n][3] >= 0:
                members[self.nodes[n][3]].append(n)
        for i in drawn:
            if B[i]["p"] >= 0:
                members[B[i]["p"]].append(f"c{i}")
        self.card: dict[str, int] = {}  # a closed call alone in a loop: drawn as a stack of cards
        self.alias: dict[int, int] = {}  # an open call alone in a loop: one panel, "Name × L"
        for i in drawn:
            if B[i]["k"] == "loop" and B[i]["l"].startswith("×") and len(members[i]) == 1:
                (only,) = members[i]
                if only[0] == "b":
                    self.card[only] = i
                elif only[0] == "c" and B[int(only[1:])]["k"] == "call":
                    self.alias[int(only[1:])] = i
        self.conts = [i for i in drawn if i not in self.card.values() and i not in self.alias]
        self.cparent: dict[int, int] = {}
        for i in self.conts:
            self.cparent[i] = self._up(self._raw_parent(i))
        self.ncont = {n: self._up(self.nodes[n][3]) for n in self.order}

    def _raw_parent(self, i: int) -> int:
        p = self.B[i]["p"]
        if p in self.alias.values():  # the loop merged into this call: skip it
            p = self.B[p]["p"]
        return p

    def _up(self, b: int) -> int:
        """The container drawn for box ``b``: itself, or the nearest enclosing one (-1: the root)."""
        while b >= 0:
            if b in self.alias:
                return self.alias[b]
            if b in self.conts or (b not in self.card.values() and b in self.cparent):
                return b
            b = self.B[b]["p"]
        return -1

    def chain(self, c: int) -> list[int]:
        out = [c]
        while c != -1:
            c = self.cparent[c]
            out.append(c)
        return out

    # -- roles and labels

    def _roles(self) -> None:
        """Each node's colour: the input stream that reaches it, ``mix`` if several do, ``side`` for side inputs."""
        kinds = {n: self.nodes[n][1] for n in self.order}
        succ: dict[str, list[str]] = defaultdict(list)
        for u, v, *_ in self.edges:
            succ[u].append(v)

        def reach(n: str) -> set[str]:
            seen, todo = {n}, [n]
            while todo:
                for w in succ[todo.pop()]:
                    if w not in seen:
                        seen.add(w)
                        todo.append(w)
            return seen

        ins = [n for n in self.order if kinds[n] == "in"]
        reached = {n: reach(n) for n in ins}
        primary = max(ins, key=lambda n: len(reached[n])) if ins else None
        self.side = {n for n in ins if n != primary and len(succ[n]) >= 2}
        streams = [n for n in ins if n not in self.side]
        self.stream = {n: f"s{min(k, 3)}" for k, n in enumerate(streams)}
        self.role: dict[str, str] = {}
        for n in self.order:
            by = {s for s in streams if n in reached[s]}
            if n in self.side or (not by and any(n in reached[s] for s in self.side)):
                role = "side"
            elif len(by) == 1:
                role = self.stream[next(iter(by))]
            else:
                role = "mix"
            self.role[n] = role
        self.sidenodes = {n for n in self.order if self.role[n] == "side"}

    def outtypes(self, n: str) -> list[str]:
        """The types of the values a node produces, as its outgoing edges carry them."""
        out = []
        for u, _, _, t0, _ in self.edges:
            if u == n and t0 not in out:
                out.append(t0)
        if not out:
            kind, label = self.nodes[n][1], self.nodes[n][2]
            if kind == "out":
                out = [label.removeprefix("return ")]
            elif kind in ("in", "param"):
                out = [label.split(": ", 1)[-1]]
            elif kind == "call":
                b = self.B[int(n[1:])]
                out = [b["outs"]] if b["outs"] and b.get("err") != 2 else []
        return out

    def heat_of(self, i: int) -> str | None:
        b = self.B[i]
        return f"h{heat(b['s'])}" if self.m.get("timing") and "s" in b else None

    # -- node and container sizes

    def lines(self, n: str) -> list[list[Run]]:
        """A node's text: a bold title, then grey lines (what it produces, how long it took, what failed)."""
        kind, label = self.nodes[n][1], self.nodes[n][2]
        shape = _shape(", ".join(self.outtypes(n)))
        if kind == "in":
            return [[(label.split(": ", 1)[0], "ti")], [(shape, "tsh")]]
        if kind == "out":
            return [[("return", "ti")], [(shape, "tsh")]]
        if kind == "param":
            return [[(label.split(": ", 1)[0], "tpm")], [(shape, "ts")]]
        if kind == "op":
            if n == self.fail:
                return [[(label, "te")]]
            if label.startswith("elementwise"):
                ops = label.split("\n", 1)[1:] or [shape]
                return [[("elementwise", "tb")], [(ops[0], "ts")]]
            return [[(label, "tb")]] + ([[(shape, "ts")]] if shape else [])
        i = int(n[1:])
        b, err = self.B[i], self.m.get("error")
        name = _display(b["l"])
        if b.get("err") == 2 and err:
            out = [[("✗ " + name, "te")]]
            if err["got"]:
                arg = "return value" not in err["head"]
                out += [[(f"received {_shape(err['got'])}" if arg else f"returned {_shape(err['got'])}", "tem")],
                        [(f"declared {err['declared']}", "tem")]]  # fmt: skip
            return out
        first: list[Run] = [(name, "tb")]
        if n in self.card:
            first.append(("  " + self.B[self.card[n]]["l"], "tpm"))
        out = [first]
        sub = ("per element · " if b.get("vectorize") else "") + shape
        if sub:
            out.append([(sub, "ts")])
        if t := _timing(self.m, b):
            out.append([(t, "ts")])
        return out

    @staticmethod
    def _lh(line: list[Run]) -> float:
        return 16.0 if line[0][1] in ("tb", "te", "ti") else 14.0

    def node_size(self, n: str) -> tuple[float, float, float]:
        """(across, along, 0): (height, width) left to right, (width, height) top to bottom (see ``place``)."""
        kind = self.nodes[n][1]
        if kind == "op" and self.nodes[n][2] == "+" and n != self.fail:
            return 17.0, 17.0, 0.0
        lines = self.lines(n)
        w = max(sum(_tw(t, c) for t, c in line) for line in lines)
        h = sum(self._lh(line) for line in lines)
        if kind in ("in", "out"):
            return (w + 4, h + 2, 0.0) if self.down else (h + 2, w + 4, 0.0)
        w, h = (max(w + 14, 40.0), max(h + 8, 30.0)) if kind == "param" else (max(w + 18, 52.0), max(h + 12, 34.0))
        if n in self.card:
            w, h = w + 4, h + 4
        return (w, h, 0.0) if self.down else (h, w, 0.0)

    def title(self, c: int) -> list[Run]:
        b = self.B[c]
        if c in self.alias.values():
            inner = next(k for k, v in self.alias.items() if v == c)
            runs = [(_display(self.B[inner]["l"]) + "  " + b["l"], "tp")]
            b = self.B[inner]
        elif b["k"] == "call":
            runs = [(_display(b["l"]), "tp")]
        else:
            runs = [(("loop  " if b["l"].startswith("×") else "") + b["l"], "tp")]
        if b.get("vectorize"):
            runs.append(("  per element", "tpm"))
        if self.m.get("timing") and "s" in self.B[c]:
            runs.append(("  " + _timing(self.m, self.B[c]), "tpm"))
        if self.B[c].get("err") == 1:
            runs.append(("  ✗ fails inside", "tred"))
        return runs

    # -- layout

    def layout(self) -> None:
        self.size: dict[str, tuple[float, float, float]] = {}
        self.at: dict[int, dict[str, tuple[float, float]]] = {}
        self.items: dict[int, list[str]] = defaultdict(list)
        self.E: dict[int, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
        self.segs: dict[int, dict[tuple[str, str], list[tuple[float, float]]]] = {}
        self.layer: dict[int, dict[str, int]] = {}
        self.skipped: set[tuple[str, str]] = set()
        for n in self.order:
            self.items[self.ncont[n]].append(n)
            self.size[n] = self.node_size(n)
        seen: set[int] = set()
        for n in self.order:  # containers in the order their first node appears
            ch = self.chain(self.ncont[n])
            for a, b in zip(ch, ch[1:]):
                if a not in seen:
                    seen.add(a)
                    self.items[b].append(f"c{a}")
        for i in self.conts:  # containers without nodes (an empty branch) are left out
            self.items.setdefault(i, [])
        for u, v, label, t0, t in self.edges:
            cu, cv = self.chain(self.ncont[u]), self.chain(self.ncont[v])
            lca = next(c for c in cu if c in cv)
            info = dict(label=t if (t != t0 and t) else None, path=(u, v) in self.path, side=u in self.sidenodes)
            for c in cu[: cu.index(lca)]:
                self._add(c, (u, "o:" + u), info, v)
            self._add(lca, (u, self.item_of(v, lca)), info, v)
            for c in cv[: cv.index(lca)]:
                self._add(c, (u, self.item_of(v, c)), info, v)
        self.origin: dict[int, tuple[float, float]] = {}
        self.hints: dict[int, dict[str, float]] = {}
        self.place(-1)
        self.absolute(-1, 0.0, 0.0)
        if any(p.startswith("i:") for c in self.conts for p in self.at.get(c, {})):
            # again, with each container's entry ports in the order their values arrive from outside
            for c in self.conts:
                self.hints[c] = {p: self._centre(p[2:]) for p in self.at.get(c, {}) if p.startswith("i:")}
            self.skipped.clear()
            self.place(-1)
            self.absolute(-1, 0.0, 0.0)

    def _add(self, c: int, key: tuple[str, str], info: dict[str, Any], v: str) -> None:
        e = self.E[c].setdefault(key, dict(label=None, path=False, side=True, final=False))
        e["path"] |= info["path"]
        e["side"] &= info["side"]
        if key[1] == v:
            e["final"] = True
            e["label"] = info["label"]

    def item_of(self, n: str, c: int) -> str:
        """The item of container ``c`` that holds node ``n``: the node itself or a child container."""
        ch = self.chain(self.ncont[n])
        if ch[0] == c:
            return n
        return f"c{ch[ch.index(c) - 1]}"

    def src_of(self, u: str, c: int) -> str:
        ch = self.chain(self.ncont[u])
        return self.item_of(u, c) if c in ch else "i:" + u

    def place(self, c: int) -> tuple[float, float]:
        """Lay out container ``c`` (after its children): positions relative to its top left, and its size."""
        for it in self.items[c]:
            if it[0] == "c":
                self.size[it] = (*self.place(int(it[1:])), 0.0)
        panel = c >= 0
        items = list(self.items[c])
        edges = self.E[c]
        src = {key: self.src_of(key[0], c) for key in edges}
        ins = list(dict.fromkeys(s for s in src.values() if s.startswith("i:")))
        outs = list(dict.fromkeys(t for _, t in edges if t.startswith("o:")))
        for p in ins + outs:
            self.size[p] = (0.0, 0.0, 0.0)
        # layers: longest path from the top, inputs pinned to it, sources without inputs pulled down
        pos = {it: k for k, it in enumerate(items)}
        succ: dict[str, set[str]] = defaultdict(set)
        pred: dict[str, set[str]] = defaultdict(set)
        state: dict[str, int] = {}

        def dfs(a: str) -> None:  # drops the edges that close a cycle
            state[a] = 1
            for key in edges:
                if src[key] == a and key[1] in pos and key[1] != a:
                    b = key[1]
                    if state.get(b) == 1:
                        continue
                    succ[a].add(b)
                    pred[b].add(a)
                    if b not in state:
                        dfs(b)
            state[a] = 2

        for it in items:
            if it not in state:
                dfs(it)
        L: dict[str, int] = {}
        base = 1 if panel else 0
        for it in self._topo(items, pred):
            L[it] = max([L[p] + 1 for p in pred[it]] + [base])
        topo = self._topo(items, pred)
        for it in reversed(topo):  # what only needs the inputs is computed as late as it can be
            kind = self.nodes[it][1] if it in self.nodes else ""
            if not pred[it] and succ[it] and kind != "in":
                L[it] = max(base, min(L[s] for s in succ[it]) - 1)
        last = max(L.values(), default=base - 1) + 1
        for p in ins:
            L[p] = 0
        for p in outs:
            L[p] = last
        # one dummy per layer per value that skips layers: edges from one value share them
        hops: list[tuple[str, str, str]] = []  # (from, to, value) between consecutive layers
        dummies: set[str] = set()
        by_value: dict[str, list[str]] = defaultdict(list)
        skips = self._skips(c, src, L)
        for (u, t), s in src.items():
            if (u, t) not in skips:
                by_value[u].append(t)
        for u, targets in by_value.items():
            s = src[(u, targets[0])]
            for t in targets:
                prev = s
                for layer in range(L[s] + 1, L[t]):
                    d = f"d:{u}:{layer}:{c}"
                    L[d] = layer
                    if d not in dummies:
                        dummies.add(d)
                        self.size[d] = (0.0, 0.0, 0.0)
                    if (prev, d, u) not in hops:
                        hops.append((prev, d, u))
                    prev = d
                hops.append((prev, t, u))
        nl = max(L.values(), default=0) + 1
        layers: list[list[str]] = [[] for _ in range(nl)]
        rank: dict[str, float] = {it: k for k, it in enumerate(items)}
        for k, p in enumerate(ins):
            rank[p] = min([rank[t] for key, t in ((key, key[1]) for key in edges) if src[key] == p and t in rank] + [k]) - 0.5
        for k, p in enumerate(outs):
            rank[p] = len(items) + k
        for d in dummies:
            u = d.split(":")[1]
            rank[d] = rank.get(src[(u, by_value[u][0])], 0) + 0.5
        for (u, t) in skips:  # a skip keeps its source in the order, without dummies
            by_value.setdefault(u, [])
        for it in sorted(L, key=lambda x: rank.get(x, 0)):
            layers[L[it]].append(it)
        hint = self.hints.get(c)
        if hint:
            layers[0].sort(key=lambda p: hint.get(p, 0.0))
        self._order(layers, hops, fixed=bool(hint))
        xs = self._xs(c, layers, hops)
        ys, H, gaps = self._ys(c, layers, hops, xs, panel)
        self.layer[c] = L
        # the layout's x runs across the streams and y along the flow: left to right, drawn transposed;
        # top to bottom, as it is, the panel's title over its first row (``_ys``) instead of beside it
        side = (self.PAD if self.down else self.TOP) if panel else 0.0
        at = {it: (xs[it] + side, ys[L[it]]) for it in L}
        width = max([xs[it] + self.size[it][0] for it in L] + [0.0]) + (side + self.PAD if panel else 0.0)
        if panel and self.down:
            need = sum(_tw(t, s) for t, s in self.title(c)) + 2 * self.PAD + 12
            if width < need:  # a wide title: a wider panel, the flow centred in it
                shift = (need - width) / 2
                at = {it: (x + shift, y) for it, (x, y) in at.items()}
                width = need
        elif panel:
            need = sum(_tw(t, s) for t, s in self.title(c)) + 2 * self.PAD + 12
            if H < need:  # a wide title: a longer panel, the flow centred in it
                shift = (need - H) / 2
                at = {it: (x, y + (shift if not it.startswith("i:") else 0.0)) for it, (x, y) in at.items()}
                at.update({it: (x, need) for it, (x, y) in at.items() if it.startswith("o:")})
                ys = [y + shift for y in ys]
                gaps = [(g + shift, {k: v + shift for k, v in d.items()}) for g, d in gaps]
                H = need
        self.at[c] = at
        self._route(c, layers, hops, L, at, gaps)
        self._skip_routes(c, skips, src, L, layers, at)
        return width, H

    @staticmethod
    def _topo(items: list[str], pred: dict[str, set[str]]) -> list[str]:
        out, seen = [], set()

        def visit(a: str) -> None:
            if a in seen:
                return
            seen.add(a)
            for p in sorted(pred[a], key=items.index):
                visit(p)
            out.append(a)

        for it in items:
            visit(it)
        return out

    @staticmethod
    def _crossings(layers: list[list[str]], hops: list[tuple[str, str, str]]) -> int:
        idx = {it: k for layer in layers for k, it in enumerate(layer)}
        lay = {it: n for n, layer in enumerate(layers) for it in layer}
        by: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for a, b, _ in hops:
            if lay[b] == lay[a] + 1:
                by[lay[a]].append((idx[a], idx[b]))
        n = 0
        for es in by.values():
            es = sorted(set(es))
            n += sum(1 for i in range(len(es)) for j in range(i + 1, len(es)) if es[i][0] < es[j][0] and es[i][1] > es[j][1])
        return n

    def _order(self, layers: list[list[str]], hops: list[tuple[str, str, str]], fixed: bool = False) -> None:
        """Barycentre sweeps (down, then up), keeping the order with the fewest crossings."""
        up: dict[str, list[str]] = defaultdict(list)
        down: dict[str, list[str]] = defaultdict(list)
        for a, b, _ in hops:
            down[a].append(b)
            up[b].append(a)
        best, best_n = [list(x) for x in layers], self._crossings(layers, hops)
        for sweep in range(8):
            rng = range(1, len(layers)) if sweep % 2 == 0 else range(len(layers) - 2, 0 if fixed else -1, -1)
            for k in rng:  # with ``fixed``, the entry ports (layer 0) keep their order
                ref = layers[k - 1] if sweep % 2 == 0 else layers[k + 1]
                where = {it: j for j, it in enumerate(ref)}
                nb = up if sweep % 2 == 0 else down
                cur = {it: j for j, it in enumerate(layers[k])}

                def key(it: str) -> float:
                    ps = [where[p] for p in nb[it] if p in where]
                    return sum(ps) / len(ps) if ps else cur[it]

                layers[k].sort(key=lambda it: (key(it), cur[it]))
            n = self._crossings(layers, hops)
            if n < best_n:
                best, best_n = [list(x) for x in layers], n
        layers[:] = best

    def attach(self, c: int, it: str, value: str, top: bool) -> float:
        """Where an edge carrying ``value`` meets item ``it`` of container ``c``, from its left edge."""
        if it[0] == "c":
            inner = int(it[1:])
            return self.at[inner][("i:" if top else "o:") + value][0]
        return self.size[it][0] / 2

    def _xs(self, c: int, layers: list[list[str]], hops: list[tuple[str, str, str]]) -> dict[str, float]:
        """x of each item: packed, then moved towards its neighbours' edge ends (order kept) a few times."""
        gap = lambda a, b: self.LANES if a[1] != ":" and b[1] != ":" else 10.0  # boxes apart, dummies and ports closer
        xs: dict[str, float] = {}
        for layer in layers:
            x = 0.0
            for k, it in enumerate(layer):
                xs[it] = x
                x += self.size[it][0] + (gap(it, layer[k + 1]) if k + 1 < len(layer) else 0)
        up: dict[str, list[tuple[str, str]]] = defaultdict(list)
        down: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for a, b, u in hops:
            down[a].append((b, u))
            up[b].append((a, u))

        def fit(layer: list[str], want: dict[str, float]) -> None:
            # least squares under x[k+1] >= x[k] + w[k] + gap (pool adjacent violators)
            off, o = [], 0.0
            for k, it in enumerate(layer):
                off.append(o)
                o += self.size[it][0] + (gap(it, layer[k + 1]) if k + 1 < len(layer) else 0)
            blocks: list[list[float]] = []  # [mean, weight, count]
            for k, it in enumerate(layer):
                w = 1.0 if it in want else 0.05
                blocks.append([want.get(it, xs[it]) - off[k], w, 1])
                while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
                    m2, w2, n2 = blocks.pop()
                    m1, w1, n1 = blocks.pop()
                    blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
            k = 0
            for mean, _, n in blocks:
                for _ in range(int(n)):
                    xs[layer[k]] = mean + off[k]
                    k += 1

        for sweep in range(10):
            downward = sweep % 2 == 0
            rng = range(1, len(layers)) if downward else range(len(layers) - 2, -1, -1)
            for k in rng:
                want = {}
                for it in layers[k]:
                    nb = up[it] if downward else down[it]
                    if nb:
                        if downward:
                            ends = [xs[a] + self.attach(c, a, u, False) - self.attach(c, it, u, True) for a, u in nb]
                        else:
                            ends = [xs[b] + self.attach(c, b, u, True) - self.attach(c, it, u, False) for b, u in nb]
                        want[it] = sum(ends) / len(ends)
                fit(layers[k], want)
            if sweep == 0:  # the first layer follows the second
                want = {}
                for it in layers[0]:
                    if down[it]:
                        ends = [xs[b] + self.attach(c, b, u, True) - self.attach(c, it, u, False) for b, u in down[it]]
                        want[it] = sum(ends) / len(ends)
                fit(layers[0], want)
        lo = min([x for x in xs.values()] + [0.0]) if xs else 0.0
        return {it: x - lo for it, x in xs.items()}

    def _ys(self, c: int, layers: list[list[str]], hops: list[tuple[str, str, str]], xs: dict[str, float],
            panel: bool) -> tuple[list[float], float, list[tuple[float, dict[tuple[str, int], float]]]]:  # fmt: skip
        """y of each layer, the container's height, and for each gap its top and the y of each jog."""
        lay = {it: k for k, layer in enumerate(layers) for it in layer}
        heights = [max([self.size[it][1] + self.size[it][2] for it in layer] + [0.0]) for layer in layers]
        jogs: dict[int, dict[str, list[float]]] = defaultdict(dict)  # gap -> value -> x interval
        labelled: dict[int, float] = {}  # gap -> the widest type label drawn over an edge in it
        for a, b, u in hops:
            k = lay[a]
            xa = xs[a] + self.attach(c, a, u, False)
            xb = xs[b] + self.attach(c, b, u, True)
            if abs(xa - xb) > 0.5:
                lo, hi = jogs[k].get(u, [min(xa, xb), max(xa, xb)])
                jogs[k][u] = [min(lo, xa, xb), max(hi, xa, xb)]
            if label := self.E[c].get((u, b), {}).get("label"):  # drawn only into a call (``_edge``)
                drawn = b in self.nodes and self.nodes[b][1] == "call"
                labelled[k] = max(labelled.get(k, 0.0), _tw(_shape(label), "tlab") if drawn else 0.0)
        ys, gaps, y = [], [], 0.0
        for k, layer in enumerate(layers):
            ys.append(y)
            if k == len(layers) - 1:
                break
            # tracks: values whose jogs overlap get different heights
            tracks: list[float] = []
            slot: dict[tuple[str, int], float] = {}
            for u, (lo, hi) in sorted(jogs[k].items(), key=lambda kv: kv[1][0]):
                t = next((j for j, end in enumerate(tracks) if end < lo - 4), None)
                if t is None:
                    tracks.append(hi)
                    t = len(tracks) - 1
                else:
                    tracks[t] = hi
                slot[(u, k)] = t
            top = y + heights[k]
            lead = (self.PAD + (self.TOP - 12 if self.down else 0.0)) if (panel and k == 0) else 9.0
            # a label ends at the arrow head (see ``_edge``) and must clear the node the edge leaves;
            # top to bottom, it is beside the arrow, one line high
            tail = (24.0 if self.down else max(30.0, labelled[k] + 15.0)) if k in labelled else 13.0
            span = lead + max(len(tracks) - 1, 0) * self.LANE + tail
            if not jogs[k] and not (panel and k == 0):
                span = max(span, self.GAP - 6)
            gaps.append((top, {key: top + lead + j * self.LANE for key, j in slot.items()}))
            y = top + span
        height = ys[-1] + heights[-1] if ys else 0.0
        has_out = panel and any(it.startswith("o:") for it in layers[-1]) if layers else False
        if panel and not has_out:
            height += self.PAD
        return ys, height, gaps

    def _route(self, c: int, layers: list[list[str]], hops: list[tuple[str, str, str]], L: dict[str, int],
               at: dict[str, tuple[float, float]], gaps: list[Any]) -> None:  # fmt: skip
        """The polyline of each edge (value, target) inside ``c``, relative to its top left."""
        def bottom(it: str, u: str) -> tuple[float, float]:
            x, y = at[it]
            if it.startswith("i:"):
                return x, y
            if it.startswith("d:"):
                return x, y + max([self.size[o][1] + self.size[o][2] for o in layers[L[it]]] + [0.0])
            w, h, below = self.size[it]
            return x + self.attach(c, it, u, False), y + h + below

        # spread the arrows into a node across its top, ordered by where they come from
        into: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for a, b, u in hops:
            if b[1] != ":" and b[0] != "c":
                into[b].append((bottom(a, u)[0], u))
        spread: dict[tuple[str, str], float] = {}
        for b, srcs in into.items():
            srcs = sorted(set(srcs))
            w = self.size[b][0]
            for k, (_, u) in enumerate(srcs):
                spread[(b, u)] = w / 2 if len(srcs) == 1 else min(max(w * (k + 1) / (len(srcs) + 1), 10), w - 10)

        def top(it: str, u: str) -> tuple[float, float]:
            x, y = at[it]
            if it.startswith("o:") or it.startswith("d:"):
                return x, y
            if it[0] == "c":
                return x + self.attach(c, it, u, True), y
            return x + spread.get((it, u), self.size[it][0] / 2), y

        nxt: dict[tuple[str, str], str] = {}  # (value, from) -> next hop towards each target
        hop_of: dict[tuple[str, str], list[str]] = defaultdict(list)
        for a, b, u in hops:
            hop_of[(u, a)].append(b)
        segs: dict[tuple[str, str], list[tuple[float, float]]] = {}
        for (u, t) in self.E[c]:
            s = self.src_of(u, c)
            path, cur = [s], s
            while cur != t:
                options = hop_of[(u, cur)]
                cur = t if t in options else next((o for o in options if o.startswith("d:")), t)
                path.append(cur)
                if len(path) > len(layers) + 2:
                    break
            pts = [bottom(s, u)]
            for a, b in zip(path, path[1:]):
                x0, y0 = pts[-1]
                xb, yb = top(b, u)
                ka = L.get(a, 0)
                if abs(x0 - xb) > 0.5 and ka < len(gaps):
                    yj = gaps[ka][1].get((u, ka), gaps[ka][0] + 12)
                    pts += [(x0, yj), (xb, yj)]
                pts.append((xb, yb))
                if b.startswith("d:"):
                    pts.append(bottom(b, u))
            segs[(u, t)] = pts
        self.segs[c] = segs
        nxt.clear()

    def _skips(self, c: int, src: dict[tuple[str, str], str], L: dict[str, int]) -> set[tuple[str, str]]:
        """Edges into a ``+`` from further back than its other input: residual connections, drawn as loops."""
        into: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for (u, t), s in src.items():
            if t in self.nodes and self.nodes[t][2] == "+" and s in L:
                into[t].append((u, s))
        out = set()
        for t, srcs in into.items():
            if len(srcs) >= 2:
                last = max(L[s] for _, s in srcs)
                out |= {(u, t) for u, s in srcs if L[s] < last and L[s] < L[t]}
        return out

    def _skip_routes(self, c: int, skips: set[tuple[str, str]], src: dict[tuple[str, str], str], L: dict[str, int],
                     layers: list[list[str]], at: dict[str, tuple[float, float]]) -> None:  # fmt: skip
        """A residual leaves its source's arrow just after it, runs above the row, and drops into the ``+``."""
        for u, t in skips:
            s = src[(u, t)]
            sx, sy = at[s]
            if not s.startswith("i:"):
                sx += self.attach(c, s, u, False)
                sy += self.size[s][1]
            tx, ty = at[t]
            mid = ty + self.size[t][1] / 2
            between = [it for k in range(L[s] + 1, L[t]) for it in layers[k] if it[1] != ":"]
            lo, hi = min(sx, tx), max(sx, tx + self.size[t][0])
            over = [at[it][0] for it in between if at[it][0] < hi and at[it][0] + self.size[it][0] > lo]
            above = min(over + [min(sx, tx)]) - 9
            branch = sy + (4 if s.startswith("i:") else 5)
            self.segs[c][(u, t)] = [(sx, sy), (sx, branch), (above, branch), (above, mid), (tx, mid)]
            self.skipped.add((u, t))

    def _centre(self, n: str) -> float:
        """Where node ``n`` sits across the flow (absolute), from the previous layout."""
        c = self.ncont[n]
        o = self.origin[c][0] + self.at[c][n][0]
        return o + self.size[n][0] / 2

    def absolute(self, c: int, x0: float, y0: float) -> None:
        self.origin[c] = (x0, y0)
        for it, (x, y) in self.at[c].items():
            if it[0] == "c":
                self.absolute(int(it[1:]), x0 + x, y0 + y)

    def box_at(self, it: str) -> tuple[float, float, float, float]:
        """The absolute rectangle of a node or container item."""
        c = self.ncont[it] if it in self.nodes else self.cparent[int(it[1:])]
        ox, oy = self.origin[c]
        x, y = self.at[c][it]
        w, h, _ = self.size[it]
        return ox + x, oy + y, w, h

    def edge_path(self, u: str, v: str) -> list[tuple[float, float]]:
        cu, cv = self.chain(self.ncont[u]), self.chain(self.ncont[v])
        lca = next(c for c in cu if c in cv)
        parts = [(c, (u, "o:" + u)) for c in cu[: cu.index(lca)]] + [(lca, (u, self.item_of(v, lca)))]
        parts += [(c, (u, self.item_of(v, c))) for c in reversed(cv[: cv.index(lca)])]
        pts: list[tuple[float, float]] = []
        for c, key in parts:
            ox, oy = self.origin[c]
            for x, y in self.segs[c].get(key, []):
                p = (ox + x, oy + y)
                if not pts or math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 0.01:
                    pts.append(p)
        # drop points in the middle of straight runs
        out = pts[:1]
        for k in range(1, len(pts) - 1):
            (ax, ay), (bx, by), (cx, cy) = out[-1], pts[k], pts[k + 1]
            if abs((bx - ax) * (cy - by) - (by - ay) * (cx - bx)) > 0.01:
                out.append(pts[k])
        return out + pts[-1:] if len(pts) > 1 else pts

    # -- painting (the layout's (x, y) is drawn as (y, x): left to right; as it is top to bottom)

    def rect_of(self, it: str) -> tuple[float, float, float, float]:
        """The drawn rectangle (x, y, w, h) of a node or container item."""
        o, a, wo, ha = self.box_at(it)
        if self.down:
            return o + self.x0, a + self.y0, wo, ha
        return a + self.x0, o + self.y0, ha, wo

    def paint(self, cv: _Canvas, x0: float, y0: float) -> None:
        """Draw the main flow with its top left at (x0, y0)."""
        self.x0, self.y0 = x0, y0
        self.titles: list[Any] = []
        self.fills: dict[int, str] = {-1: "bg"}
        self._panels(cv, -1, 0)
        rank = lambda e: ((e[0], e[1]) not in self.skipped, (e[0], e[1]) in self.path, e[0] in self.sidenodes)
        self.labels: list[Any] = []
        for u, v, *_ in sorted(self.edges, key=rank):
            self._edge(cv, u, v)
        for x, y, runs, fill, anchor in self.labels:  # the types arrays enter calls with, over the edges
            cv.text(x, y, runs, anchor=anchor, halo=fill)
        for x, y, runs, anchor, fill, inner, i in self.titles:  # over the edges that enter the panel
            cv.group(class_="pt", data_box=inner, data_loop=i)
            cv.text(x, y, runs, anchor=anchor, halo=fill)
            cv.end()
        for n in self.order:
            self._node(cv, n)

    def _panels(self, cv: _Canvas, c: int, depth: int) -> None:
        for it in self.items[c]:
            if it[0] != "c":
                continue
            i = int(it[1:])
            x, y, w, h = self.rect_of(it)
            b = self.B[i]
            inner = next((k for k, v in self.alias.items() if v == i), i)
            fill = "bg" if depth % 2 == 0 else "panel2"
            stroke, sw, dash = "axis", 1.0, None
            if (hk := self.heat_of(i)) is not None:
                fill = "p" + hk[1:]
            if b.get("err") == 1 or self.B[inner].get("err") == 1:
                stroke, sw = "err", 1.2
            if b["k"] != "call" and i not in self.alias.values():
                dash = "4 2.5"  # a loop or branch around its contents
            self.fills[i] = fill
            cv.group(class_="pn", data_box=inner, data_loop=i)
            cv.rect(x, y, w, h, fill, stroke, sw, r=6, dash=dash)
            cv.end()
            right = b["k"] == "loop" and b["l"].startswith("×")  # "block × N" goes top right, as in a paper
            tx = x + w - self.PAD + 4 if right else x + self.PAD - 4
            self.titles.append((tx, y + 16, self.title(i), "end" if right else "start", fill, inner, i))
            self._panels(cv, i, depth + 1)

    def _edge(self, cv: _Canvas, u: str, v: str) -> None:
        pts = [(o + self.x0, a + self.y0) if self.down else (a + self.x0, o + self.y0) for o, a in self.edge_path(u, v)]
        if len(pts) < 2:
            return
        red, side, skip = (u, v) in self.path, u in self.sidenodes, (u, v) in self.skipped
        color = "err" if red else "side" if side else self.role.get(v, "mix") if skip else "ink2"
        if skip and color == "mix":
            color = "mix"
        (xa, ya), (xb, yb) = pts[-2], pts[-1]
        n = math.hypot(xb - xa, yb - ya) or 1.0
        tip = pts[-1]
        pts[-1] = (xb - (xb - xa) / n * 3.5, yb - (yb - ya) / n * 3.5)
        width = 1.5 if red else 0.9 if skip else 1.0
        cv.line(pts, color, width, "4 2.4" if side and not red else None)
        cv.head(tip[0], tip[1], xb - xa, yb - ya, color, 5.5 if red else 5.0)
        info = next((e for e in self.edges if e[0] == u and e[1] == v), None)
        if info and info[4] and info[4] != info[3] and self.nodes[v][1] == "call":
            fill = self.fills[self.ncont[v]]
            if self.down and abs(xb - xa) < 0.5:  # beside the arrow, just above its head
                self.labels.append((xb + 5, yb - 7, [(_shape(info[4]), "tlab")], fill, "start"))
            elif not self.down and abs(yb - ya) < 0.5:
                self.labels.append((xb - 7, yb - 4, [(_shape(info[4]), "tlab")], fill, "end"))

    def _node(self, cv: _Canvas, n: str) -> None:
        x, y, w, h = self.rect_of(n)
        kind, label = self.nodes[n][1], self.nodes[n][2]
        role = self.role[n]
        inside = self.ncont[n] >= 0
        fill, stroke, sw = role + ("c" if inside else "f"), role, 0.9 if inside else 1.1
        box = int(n[1:]) if kind == "call" else -1
        if box >= 0 and (hk := self.heat_of(box)) is not None:
            fill = hk
        if kind == "param":  # a parameter: grey, the source of what reads it
            fill, stroke, sw = "wash", "axis", 0.9
        if n == self.fail:
            fill, stroke, sw = "errf", "err", 1.8
        elif n in self.feeds:
            stroke, sw = "err", 1.4
        cv.group(class_="nd" + (" open" if box >= 0 and self.B[box]["o"] and n != self.fail else ""),
                 data_id=n, data_box=box)  # fmt: skip
        lines = self.lines(n)
        if kind in ("in", "out"):  # a symbol and its shape, no box
            ax = x + w / 2 if self.down else x + w if kind == "in" else x
            anchor = "middle" if self.down else "end" if kind == "in" else "start"
            ty = y + 12
            for line in lines:
                cv.text(ax, ty, line, anchor=anchor)
                ty += self._lh(line)
        elif kind == "op" and label == "+" and n != self.fail:
            cv.rect(x, y, w, h, "bg", stroke, sw, r=w / 2)
            cx, cy, k = x + w / 2, y + h / 2, w * 0.27
            cv.line([(cx - k, cy), (cx + k, cy)], "ink", 0.9, radius=0)
            cv.line([(cx, cy - k), (cx, cy + k)], "ink", 0.9, radius=0)
        else:
            r = 3.0 if inside else 4.0
            if n in self.card:  # a stack of layers
                cv.rect(x + 4, y, w - 4, h - 4, fill, stroke, sw, r=r)
                y, w, h = y + 4, w - 4, h - 4
            cv.rect(x, y, w, h, fill, stroke, sw, r=r)
            total = sum(self._lh(line) for line in lines)
            ty = y + (h - total) / 2
            for line in lines:
                ty += self._lh(line)
                cv.text(x + w / 2, ty - 4, line)
        cv.end()


class _Figure:
    """A whole figure: a one-line header (bold name, grey words) above the flow, as a display list."""

    M = 16.0

    def __init__(self, m: dict[str, Any], expanded: set[int]):
        self.m, self.expanded = m, expanded
        self.scene = _Scene(m, expanded)
        self.scene.layout()
        self.cv = _Canvas()
        self.paint()

    def sizes(self) -> str:
        """``T · D · Vocab · L = len(blocks)``: the sizes in the drawn types, list lengths, given sizes."""
        sc, m = self.scene, self.m
        types = [n[2] for n in sc.nodes.values()] + [t for e in sc.edges for t in e[2:]]
        loops = [b["l"][2:] for b in m["boxes"] if b["k"] == "loop" and b["l"].startswith("× ")]
        parts: list[str] = []
        for name in _names(types) + [n for n in loops if n.isidentifier()]:
            if any(p.split(" ")[0] == name for p in parts):
                continue
            parts.append(f"{name} = len({m['lists'][name]})" if name in m.get("lists", {}) else name)
        parts += [f"{k} = {v}" for k, v in m.get("given", {}).items()]
        parts += [f"{k} (= {v})" for k, v in m.get("fixed", {}).items()]  # def f[R: Literal[6]]: drawn as 6
        where = f"   drawn where {', '.join(m['assumed'])}" if m.get("assumed") else ""
        return " · ".join(parts) + where

    def paint(self) -> None:
        cv, m, sc, M = self.cv, self.m, self.scene, self.M
        heading: list[Run] = [(m["name"], "th")]
        if sizes := self.sizes():
            heading.append(("   sizes " + sizes, "tl"))
        rows = [heading]
        t, err = m.get("timing"), m.get("error")
        if t and t["unit"] == "s":
            rows.append([(f"measured with jax.profiler ({t['backend']}): {_amount(t['total'], 's')} of XLA op time per call, "
                          f"{_amount(t['wall'], 's')} wall, median of {t['runs']} runs", "tl")])  # fmt: skip
        elif t:
            rows.append([(f"ESTIMATED from FLOPs, not measured ({t['why']}): {_amount(t['total'], 'flop')} per call", "tred")])
        if err:
            rows.append([("✗ " + err["head"], "tred")])
        y = M + 12
        widths = []
        for k, runs in enumerate(rows):
            cv.text(M, y, runs, anchor="start")
            widths.append(sum(_tw(a, b) for a, b in runs))
            y += 17
        if t:  # the heat scale, in the header's grey words
            x = M
            lo, hi = [0.0, *HEAT], [*HEAT, 1.0]
            cv.text(x, y, [("share of the time", "tl")], anchor="start")
            x += _tw("share of the time", "tl") + 10
            for k in range(len(HEAT) + 1):
                label = f"< {hi[0]:.0%}" if k == 0 else f"≥ {lo[k]:.0%}" if k == len(HEAT) else f"{lo[k]:.0%}–{hi[k]:.0%}"
                cv.rect(x, y - 9, 16, 10, f"h{k}", "ink2", 0.8, r=2)
                cv.text(x + 21, y, [(label, "tl")], anchor="start")
                x += 21 + _tw(label, "tl") + 12
            widths.append(x - M)
            y += 17
        top = y + 4
        sc.paint(cv, M, top)
        at = sc.at[-1]
        across = max([sc.size[it][0] + at[it][0] for it in at] + [0.0])
        along = max([sc.size[it][1] + at[it][1] for it in at] + [0.0])
        main_w, main_h = (across, along) if sc.down else (along, across)
        main_w, main_h = max(main_w, 100.0), max(main_h, 30.0)
        self.w = M + max([main_w] + widths) + M
        self.h = top + main_h + M
