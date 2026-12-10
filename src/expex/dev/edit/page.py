"""The page: the graph as a diagram model drawn by ``tools/diagram``, the preview of a proposal, and the page's state."""

import ast
import inspect
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...tools.diagram.page import draw_model, render_page
from ...tools.diagram.view import outline
from .graph import _OPS, Graph, Node
from .source import Refused, _fn_of, _is_struct, _resolve
from .version import Version

if TYPE_CHECKING:
    from .session import Session

_HERE = Path(__file__).with_name("_edit.html")


def _model(v: Version) -> tuple[dict[str, Any], dict[str, str]]:
    """The graph as a diagram model (``tools/diagram/model.py``) (boxes, atoms, edges, types), and each node's id in the SVG."""
    g = v.graph
    boxes: list[dict[str, Any]] = []
    atoms: list[list[Any]] = []
    rbox: dict[int, int] = {}
    for r in g.regions:
        rbox[r.id] = len(boxes)
        boxes.append(dict(k="loop", l=r.label, p=rbox.get(r.parent, -1), d=0, o=False))
    svg: dict[str, str] = {}
    atom_of: dict[str, int] = {}
    sources: dict[str, str] = {}
    for n in sorted(g.nodes.values(), key=lambda n: n.order):
        parent = rbox.get(n.region, -1)
        if n.kind in ("call", "fn"):
            ins = ", ".join(g.slots[s].type or "?" for s in n.slots)
            f = g.fields.get(n.field or "")
            obj = _resolve(vars(v.module), n.cls) if v.module and n.cls and not n.cls.startswith(f"{g.self_name}.") else None
            src = n.cls or n.label
            if obj is not None and src not in sources:
                try:
                    sources[src] = inspect.getsource(obj)
                except (OSError, TypeError):
                    pass
            fn = _fn_of(vars(obj).get("__call__")) if _is_struct(obj) else _fn_of(obj)
            boxes.append(dict(k="call", l=n.label, p=parent, d=1, o=False, vectorize=False, ins=ins,
                              outs=n.type or "?", sig=(f"{n.field}: {f.ann}  ·  " if f else "") + (fn.signature if fn else ""),
                              loc=f"line {n.expr.lineno}" if n.expr is not None else "", src=src, path=n.field))  # type: ignore[attr-defined]  # fmt: skip
            svg[n.id] = f"b{len(boxes) - 1}"
            atom_of[n.id] = len(atoms)
            atoms.append([len(boxes) - 1, "call", "op", ""])
        else:
            label = {"in": f"{n.label}: {n.type or '?'}", "param": f"{n.label}: {n.type or '?'}",
                     "out": f"return {n.type or '?'}"}.get(n.kind, n.label)  # fmt: skip
            if n.kind == "op" and n.label not in ("+", "matmul", "index"):
                label = f"elementwise\n{n.label}" if n.label in _OPS.values() else n.label
            svg[n.id] = f"n{len(atoms)}"
            atom_of[n.id] = len(atoms)
            atoms.append([parent, label, n.kind, ""])
    types: dict[str, int] = {}
    edges = []
    for u, w, s in g.edges():
        t = g.slots[s].type or "?"
        edges.append((atom_of[u], atom_of[w], types.setdefault(t, len(types))))
    m = dict(name=f"{v.target}" + (".__call__" if g.cls is not None and "." not in v.target else ""), depth=1,
             boxes=boxes, atoms=atoms, edges=edges, types=list(types), sources=sources, timing=None, error=None)  # fmt: skip
    if any(r.label == "× L" for r in g.regions):
        m["lists"] = {"L": ", ".join(g.loopvars.values())}
    return m, svg


def _match(a: Graph, b: Graph) -> tuple[dict[str, str], set[str]]:
    """``b``'s nodes matched to ``a``'s (b id -> a id), and those of ``b`` that changed: other inputs, another
    class or name, or another type. Unmatched nodes of ``b`` are new; of ``a``, removed.

    Inputs, the return and calls are matched by what they are (field, class, label), in evaluation order; then
    operations (``+``, ``matmul``) pairwise by label and the most inputs and users they share, best pair first,
    so that a new ``+`` in front of an old one is the new one."""
    out: dict[str, str] = {}
    loose: set[str] = set()
    order = lambda g: sorted(g.nodes.values(), key=lambda n: n.order)  # noqa: E731
    keys = [lambda n: (n.kind, n.label, n.field, n.cls), lambda n: (n.kind, n.field) if n.field else None,
            lambda n: (n.kind, n.cls) if n.cls else None]  # fmt: skip
    for k, key in enumerate(keys):
        pool: dict[Any, list[str]] = {}
        taken = set(out.values())
        for n in order(a):
            if n.kind != "op" and n.id not in taken and (x := key(n)) is not None:
                pool.setdefault(x, []).append(n.id)
        for n in order(b):
            if n.kind != "op" and n.id not in out and (x := key(n)) is not None and pool.get(x):
                out[n.id] = pool[x].pop(0)
                if k:
                    loose.add(n.id)

    def ins(g: Graph, n: Node) -> set[str]:
        return {u for s in n.slots for u in g.slots[s].producers}

    def users(g: Graph, n: Node) -> set[str]:
        return {s.node for s in g.slots.values() if n.id in s.producers}

    while True:
        taken = set(out.values())
        best = None
        for nb in b.nodes.values():
            if nb.kind != "op" or nb.id in out:
                continue
            near = {out[u] for u in ins(b, nb) | users(b, nb) if u in out}
            for na in a.nodes.values():
                if na.kind == "op" and na.label == nb.label and na.id not in taken:
                    score = len(near & (ins(a, na) | users(a, na)))
                    if score and (best is None or score > best[0]):
                        best = (score, nb.id, na.id)
        if best is None:
            break
        out[best[1]] = best[2]
    for bid, aid in out.items():
        was, now = a.nodes[aid], b.nodes[bid]
        if [sorted(out.get(u, "?") for u in b.slots[s].producers) for s in now.slots] != [sorted(a.slots[s].producers) for s in was.slots]:
            loose.add(bid)
        if was.type and now.type and was.type != now.type:
            loose.add(bid)
    return out, loose


def _render(v: Version, flow: str = "right") -> tuple[Any, str, dict[str, str], dict[str, Any]]:
    """The version's graph drawn by ``tools/diagram``: the scene, its SVG, each node's id in the SVG, and the model."""
    m, svgid = _model(v)
    m["flow"] = flow
    scene, svg = draw_model(m)
    return scene, svg, svgid, m


def _preview(v: Version, nv: Version, flow: str = "right") -> dict[str, Any]:
    """The edited graph, for the page to draw while the proposal is open: its SVG, and the SVG ids of its nodes
    that are new or changed, and the labels of the nodes the edit removes."""
    _, svg, svgid, _ = _render(nv, flow)
    match, changed = _match(v.graph, nv.graph)
    kept = set(match.values())
    return dict(svg=svg, target=nv.target,
                new=[svgid[n] for n in nv.graph.nodes if n not in match],
                changed=[svgid[n] for n in nv.graph.nodes if n in changed],
                removed=[n.label for n in v.graph.nodes.values() if n.id not in kept],
                labels={svgid[n.id]: n.label for n in nv.graph.nodes.values()})  # fmt: skip


def _page_state(session: "Session", v: Version) -> dict[str, Any]:
    g = v.graph
    sc, svg, svgid, m = _render(v, session.flow)
    page = dict(name=m["name"], start="", depths=[""], svgs={"": svg}, clicks={},
                boxes=[dict(name=b["l"], k=b["k"], sig=b.get("sig", ""), loc=b.get("loc", ""), ins=b.get("ins", ""),
                            outs=b.get("outs", ""), src=b.get("src", ""), vectorize=False, err=0, t=None, s=None, n=None,
                            o=False, p=b["p"], path=b.get("path")) for b in m["boxes"]],
                sources=m["sources"], timing=None, error=None, text=outline(m))  # fmt: skip
    rect = {}
    for nid, sid in svgid.items():
        if sid in sc.nodes:
            x, y, w, h = sc.rect_of(sid)
            rect[nid] = [round(x, 1), round(y, 1), round(w, 1), round(h, 1)]
    paths = {}
    for u, w, *_ in sc.edges:
        pts = [(o, a) if sc.down else (a, o) for o, a in sc.edge_path(u, w)]
        paths[(u, w)] = [[round(x + sc.x0, 1), round(y + sc.y0, 1)] for x, y in pts]
    nodes = {}
    for n in g.nodes.values():
        nodes[n.id] = dict(id=n.id, svg=svgid[n.id], kind=n.kind, label=n.label, field=n.field, cls=n.cls, type=n.type,
                           editable=n.editable, why=n.why, slots=n.slots, rect=rect.get(n.id),
                           line=getattr(n.expr, "lineno", None), code=g.src(n.expr) if isinstance(n.expr, ast.expr) else None)  # fmt: skip
    slots = {s.id: dict(id=s.id, node=s.node, name=s.name, type=s.type, producers=sorted(s.producers), code=g.src(s.expr),
                        carried=s.carried) for s in g.slots.values()}  # fmt: skip
    edges = [dict(id=f"{u}>{s}", u=u, v=w, slot=s, type=g.slots[s].type, pts=paths.get((svgid[u], svgid[w]), []))
             for u, w, s in g.edges()]  # fmt: skip
    metrics = session._metrics(v)
    return dict(file=str(session.path), target=v.target, targets=session.targets(v), version=v.hash, M=page,
                nodes=nodes, slots=slots, edges=edges, palette=[e.json() for e in v.palette], metrics=metrics,
                sizes=v.sizes.values, notes=g.notes + ([f"types unknown: {v.types_error}"] if v.types_error else []),
                error=v.error, regions=[dict(kind=r.kind, label=r.label, editable=r.editable, why=r.why) for r in g.regions],
                source=v.text, history=session._history())  # fmt: skip


def page_html() -> str:
    """The diagram's page with the editor (``_edit.html``: palette, edit layer, proposals) added; data comes from the server."""
    extra = _HERE.read_text(encoding="utf-8")
    style, rest = extra.split("<!--BODY-->", 1)
    nav, script = rest.split("<!--SCRIPT-->", 1)
    boot = "<script>\nwindow.EXPEX_EDIT_M = " + "{name: '', start: '', depths: [''], svgs: {'': '<svg viewBox=\"0 0 10 10\"></svg>'}, clicks: {}, boxes: [], sources: {}, text: ''};\n</script>\n"
    try:
        return render_page("expex edit", "window.EXPEX_EDIT_M", style=style, nav=nav, boot=boot, script=script)
    except ValueError:
        raise Refused("the diagram's _page.html changed: the editor cannot find where to attach to it") from None
