"""The interactive page (``_page.html``): an SVG per view, each depth and the views clicks reach
from them, up to a budget (a click past it shows the nearest depth), with the boxes' details."""

import html
import json
from pathlib import Path
from typing import Any

from .layout import _Figure
from .svg import _svg
from .view import _opened, outline

_PAGE = Path(__file__).with_name("_page.html")


def _states(m: dict[str, Any], budget: int = 40) -> tuple[dict[str, str], dict[str, dict[str, str]], list[str]]:
    """SVGs for the views the page can show: each depth, and what clicks reach from them (up to ``budget``)."""
    calls = [i for i, b in enumerate(m["boxes"]) if b["k"] == "call" and b["o"]]
    deepest = max([m["boxes"][i]["d"] for i in calls] + [0]) + 1
    key = lambda s: ",".join(map(str, sorted(s)))
    depths = []
    states: dict[str, set[int]] = {}
    for d in range(1, max(deepest, m["depth"]) + 1):
        s = _opened({**m, "depth": d})
        depths.append(key(s))
        states.setdefault(key(s), s)
    svgs: dict[str, str] = {}
    clicks: dict[str, dict[str, str]] = {}

    def below(i: int) -> set[int]:
        out = {i}
        for j, b in enumerate(m["boxes"]):
            p = b["p"]
            while p >= 0 and p not in out:
                p = m["boxes"][p]["p"]
            if p in out:
                out.add(j)
        return out

    todo = list(states)
    while todo:
        k = todo.pop(0)
        fig = _Figure(m, states[k])
        svgs[k] = _svg(fig.cv, fig.w, fig.h)
        nodes = [n for n in fig.scene.order if fig.scene.nodes[n][1] == "call"]
        clickable = {int(n[1:]) for n in nodes if m["boxes"][int(n[1:])]["o"]} | {i for i in states[k] if i in calls}
        for i in sorted(clickable):
            s = states[k] - below(i) if i in states[k] else states[k] | {i}
            if key(s) not in states and len(states) < budget:
                states[key(s)] = s
                todo.append(key(s))
            clicks.setdefault(k, {})[str(i)] = key(s)
    for targets in clicks.values():  # a click past the budget goes to the nearest depth view
        for box, t in targets.items():
            if t not in svgs:
                want = states.get(t) or {int(x) for x in t.split(",") if x}
                fits = [d for d in depths if want <= states[d]]
                targets[box] = fits[0] if fits else depths[-1]
    return svgs, clicks, depths


def render_page(title: str, data: str, *, style: str = "", nav: str = "", boot: str = "", script: str = "") -> str:
    """The page with ``data`` (a JavaScript expression) as its ``M``; the extras are attached where the page expects them.

    ``style`` goes in the head, ``nav`` above the stage, ``boot`` before the page's script, ``script`` at the end.
    Raises ``ValueError`` when the page no longer has the places the extras attach to.
    """
    page = _PAGE.read_text(encoding="utf-8").replace("__TITLE__", title).replace("/*DATA*/null", data)
    if not (style or nav or boot or script):
        return page
    anchor_main, anchor_script = '<main>\n  <div id="stage"></div>', "<script>\nconst M ="
    if anchor_main not in page or anchor_script not in page or "</head>" not in page:
        raise ValueError("the page's anchors changed")
    page = page.replace("</head>", style + "</head>", 1)
    page = page.replace(anchor_main, "<main>\n" + nav + '  <div id="stage"></div>', 1)
    page = page.replace(anchor_script, boot + anchor_script, 1)
    return page.replace("</body>", script + "</body>", 1)


def build_page(m: dict[str, Any], budget: int = 40, data: dict[str, Any] | None = None) -> str:
    """The interactive page: every view's SVG (up to ``budget`` views), and the boxes' details, in one HTML file."""
    data = data if data is not None else page_data(m, budget)
    return render_page(html.escape(m["name"]), json.dumps(data).replace("</", "<\\/"))


def draw_model(m: dict[str, Any], opened: set[int] | None = None) -> tuple[Any, str]:
    """A diagram model laid out and painted: the scene (``nodes``, ``rect_of``, ``edge_path``...) and its SVG."""
    fig = _Figure(m, opened or set())
    return fig.scene, _svg(fig.cv, fig.w, fig.h)


def page_data(m: dict[str, Any], budget: int = 40) -> dict[str, Any]:
    """What the page shows (its ``M``): also what an editor gives the page's ``reload`` to update it in place."""
    svgs, clicks, depths = _states(m, budget)
    start = ",".join(map(str, sorted(_opened(m))))
    boxes = [dict(name=b["l"], k=b["k"], sig=b.get("sig", ""), loc=b.get("loc", ""), ins=b.get("ins", ""),
                  outs=b.get("outs", ""), src=b.get("src", ""), vectorize=b.get("vectorize", False),
                  err=b.get("err", 0), t=b.get("t"), s=b.get("s"), n=b.get("n"), o=b.get("o", False),
                  p=b["p"], path=b.get("path"))
             for b in m["boxes"]]  # fmt: skip
    data = dict(name=m["name"], start=start, depths=depths, svgs=svgs, clicks=clicks, boxes=boxes, sources=m["sources"],
                timing=m.get("timing"), error=m.get("error"),
                text=outline(m))  # fmt: skip
    return data
