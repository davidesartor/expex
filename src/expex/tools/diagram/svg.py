"""Drawing primitives: the palette (light and dark), fonts and text widths, the display list
(:class:`_Canvas`) and its SVG."""

import html
import math
import re
from typing import Any


def _mix(color: str, p: float, base: str) -> str:
    """``color`` at ``p`` over ``base`` (TikZ's ``color!p``), as hex."""
    a, b = (tuple(int(c[i : i + 2], 16) for i in (1, 3, 5)) for c in (color, base))
    return "#" + "".join(f"{round(x * p + y * (1 - p)):02X}" for x, y in zip(a, b))


_INK = {"bg": ("#FFFFFF", "#151519"), "ink": ("#16161A", "#ECECEF"), "ink2": ("#55555C", "#A4A4AC"),
        "axis": ("#B8B8BF", "#4C4C55"), "wash": ("#F2F2F4", "#232329"), "panel2": ("#FAFAFB", "#1A1A1F")}  # fmt: skip


#: The streams' hues (light; dark mode lightens them): blue, violet, green, magenta; muted for a box
#: several streams reach, orange for side inputs (conditioning), red for errors, amber for time.
_HUES = {"s0": "#2A78D6", "s1": "#6250D6", "s2": "#1BAF7A", "s3": "#C2418F", "mix": "#909098",
         "side": "#EB6834", "err": "#D43A3A"}  # fmt: skip


_AMBER = "#F29D0C"


def _palette() -> dict[str, tuple[str, str]]:
    """Colour tokens, light then dark: each hue as a stroke, a box fill (12%) and a chip fill (6%)."""
    out = dict(_INK)
    white, dark = _INK["bg"]
    for k, hue in _HUES.items():
        lit = _mix(hue, 0.78, "#FFFFFF")  # lighter on a dark background
        out[k] = (hue, lit)
        out[k + "f"] = (_mix(hue, 0.12, white), _mix(lit, 0.2, dark))
        out[k + "c"] = (_mix(hue, 0.06, white), _mix(lit, 0.12, dark))
    out["mixf"], out["mixc"] = out["wash"], (white, _mix("#FFFFFF", 0.04, dark))
    for j, (p, q) in enumerate([(0.0, 0.0), (0.12, 0.16), (0.28, 0.3), (0.5, 0.48), (0.78, 0.7)]):
        out[f"h{j}"] = (_mix(_AMBER, p, white), _mix(_AMBER, q, dark))  # boxes by their share of the time
        out[f"p{j}"] = (_mix(_AMBER, p / 8, white), _mix(_AMBER, q / 6, dark))  # panels, fainter
    return out


COLORS = _palette()


_SANS = "Inter, 'Helvetica Neue', Helvetica, Arial, sans-serif"


_MONO = "'JetBrains Mono', 'DejaVu Sans Mono', Menlo, Consolas, monospace"


#: Text styles: size (px), weight, italic, monospace, colour token.
FONTS = {
    "tb": (13, 600, False, False, "ink"), "ts": (11.5, 400, False, False, "ink2"),
    "ti": (13.5, 400, True, False, "ink"), "tsh": (11.5, 400, False, False, "ink2"),
    "tp": (12, 600, False, False, "ink"), "tpm": (12, 400, False, False, "ink2"),
    "th": (13, 600, False, False, "ink"), "tl": (12, 400, False, False, "ink2"),
    "te": (12, 600, False, False, "err"), "tem": (10.5, 400, False, False, "err"),
    "tred": (12, 400, False, False, "err"), "tlab": (10, 400, False, False, "ink2"),
    "tplus": (12, 400, False, False, "ink"),
}  # fmt: skip


# Inter's advance widths (1/100 em) for ' ' to '~', regular and semi-bold: boxes are sized to their text.
_W = [int(w) / 100 for w in (
    "28 28 46 63 64 98 64 30 36 36 50 66 28 45 28 36 63 40 60 61 64 60 62 56 62 62 28 30 66 66 66 51 96 69 65 73 "
    "72 60 59 74 74 26 57 67 56 90 75 76 63 76 64 64 64 74 69 98 68 67 63 36 36 36 47 45 32 56 61 57 61 58 37 61 "
    "59 24 24 54 24 87 59 60 61 61 37 52 32 59 56 81 54 56 55 42 33 42 66").split()]


_WB = [int(w) / 100 for w in (
    "25 32 52 64 64 100 66 32 37 37 54 67 31 46 31 37 65 42 62 63 66 62 63 57 64 63 31 32 67 67 67 54 99 72 65 "
    "73 72 60 58 74 74 27 58 70 56 92 75 76 64 77 65 64 66 73 72 102 72 71 65 37 37 37 48 46 35 57 62 58 62 59 38 "
    "62 61 26 26 56 26 89 61 60 62 62 39 54 35 61 58 83 56 58 56 45 35 45 67").split()]


_WIDE = {"→": 0.96, "×": 0.67, "·": 0.32, "✗": 0.88, "‖": 0.5, "…": 0.7, "≤": 0.67, "≥": 0.67, "µ": 0.6, "⊕": 0.9}


def _tw(text: str, cls: str) -> float:
    """The width of ``text`` in the text style ``cls`` (estimated from Inter's metrics, 0.6 em when monospace)."""
    size, weight, _, mono, _ = FONTS[cls]
    if mono:
        return 0.6 * size * len(text)
    table = _WB if weight >= 600 else _W
    return size * sum(table[ord(c) - 32] if 32 <= ord(c) < 127 else _WIDE.get(c, 0.75) for c in text)


Run = tuple[str, str]  # (text, style)


class _Canvas:
    """A display list: rectangles, text, polylines and arrow heads in one coordinate system."""

    def __init__(self) -> None:
        self.ops: list[tuple[Any, ...]] = []

    def rect(self, x: float, y: float, w: float, h: float, fill: str, stroke: str | None = "ink2",
             sw: float = 1.0, r: float = 3.0, dash: str | None = None) -> None:  # fmt: skip
        self.ops.append(("rect", x, y, w, h, fill, stroke, sw, r, dash))

    def text(self, x: float, y: float, runs: list[Run], anchor: str = "middle", halo: str | None = None) -> None:
        self.ops.append(("text", x, y, runs, anchor, halo))

    def line(self, pts: list[tuple[float, float]], stroke: str = "ink2", sw: float = 1.0, dash: str | None = None,
             radius: float = 4.0) -> None:  # fmt: skip
        self.ops.append(("line", pts, stroke, sw, dash, radius))

    def head(self, x: float, y: float, dx: float, dy: float, color: str = "ink2", size: float = 5.0) -> None:
        """A filled arrow head with its tip at (x, y), pointing along (dx, dy)."""
        self.ops.append(("head", x, y, dx, dy, color, size))

    def group(self, **attrs: Any) -> None:
        self.ops.append(("g", attrs))

    def end(self) -> None:
        self.ops.append(("/g",))


def _num(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".")


def _rounded(pts: list[tuple[float, float]], r: float) -> str:
    """An SVG path through ``pts`` with its corners rounded by up to ``r``."""
    d = f"M{_num(pts[0][0])},{_num(pts[0][1])}"
    for i in range(1, len(pts) - 1):
        (x0, y0), (x1, y1), (x2, y2) = pts[i - 1], pts[i], pts[i + 1]
        a, b = math.hypot(x1 - x0, y1 - y0), math.hypot(x2 - x1, y2 - y1)
        k = min(r, a / 2, b / 2)
        if k < 0.5:
            d += f"L{_num(x1)},{_num(y1)}"
            continue
        p = (x1 - (x1 - x0) / a * k, y1 - (y1 - y0) / a * k)
        q = (x1 + (x2 - x1) / b * k, y1 + (y2 - y1) / b * k)
        d += f"L{_num(p[0])},{_num(p[1])}Q{_num(x1)},{_num(y1)} {_num(q[0])},{_num(q[1])}"
    return d + f"L{_num(pts[-1][0])},{_num(pts[-1][1])}"


def _css() -> str:
    """The SVG's style sheet: the colour variables for light and dark, colour classes over them, text styles."""
    light = ";".join(f"--xd-{k}:{v[0]}" for k, v in COLORS.items())
    dark = ";".join(f"--xd-{k}:{v[1]}" for k, v in COLORS.items())
    out = [f"svg.expex-diagram{{{light}}}",
           f"@media (prefers-color-scheme: dark){{svg.expex-diagram{{{dark}}}}}",
           f"[data-theme=light] svg.expex-diagram,svg.expex-diagram[data-theme=light]{{{light}}}",
           f"[data-theme=dark] svg.expex-diagram,svg.expex-diagram[data-theme=dark]{{{dark}}}"]  # fmt: skip
    out += [f".f-{k}{{fill:var(--xd-{k})}}.k-{k}{{stroke:var(--xd-{k})}}" for k in COLORS]
    for cls, (size, weight, italic, mono, color) in FONTS.items():
        out.append(f".{cls}{{font-family:{_MONO if mono else _SANS};font-size:{size}px;font-weight:{weight};"
                   f"{'font-style:italic;' if italic else ''}fill:var(--xd-{color})}}")  # fmt: skip
    out.append("text{white-space:pre}.halo{paint-order:stroke;stroke-width:4px;stroke-linejoin:round}")
    return "".join(out)


def _svg(c: _Canvas, w: float, h: float) -> str:
    """The display list as a standalone SVG document (light or dark with the viewer's colour scheme)."""
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_num(w)} {_num(h)}" width="{_num(w)}" '
           f'height="{_num(h)}" class="expex-diagram"><style>{_css()}</style>',
           f'<rect class="f-bg" x="0" y="0" width="{_num(w)}" height="{_num(h)}"/>']  # fmt: skip
    esc = lambda s: html.escape(s, quote=False)
    for op in c.ops:
        kind = op[0]
        if kind == "rect":
            _, x, y, rw, rh, fill, stroke, sw, r, dash = op
            cls = f"f-{fill}" + (f" k-{stroke}" if stroke else "")
            extra = (f' stroke-width="{sw}"' if stroke else "") + (f' stroke-dasharray="{dash}"' if dash else "")
            out.append(f'<rect class="{cls}" x="{_num(x)}" y="{_num(y)}" width="{_num(rw)}" height="{_num(rh)}" '
                       f'rx="{_num(r)}"{extra}/>')  # fmt: skip
        elif kind == "text":
            _, x, y, runs, anchor, halo = op
            cls = runs[0][1] + (f" halo k-{halo}" if halo else "")
            body = esc(runs[0][0]) + "".join(f'<tspan class="{c2}">{esc(t)}</tspan>' for t, c2 in runs[1:])
            out.append(f'<text class="{cls}" x="{_num(x)}" y="{_num(y)}" text-anchor="{anchor}">{body}</text>')
        elif kind == "line":
            _, pts, stroke, sw, dash, radius = op
            extra = f' stroke-dasharray="{dash}"' if dash else ""
            out.append(f'<path class="k-{stroke}" fill="none" stroke-width="{sw}"{extra} d="{_rounded(pts, radius)}"/>')
        elif kind == "head":
            out.append(f'<polygon class="f-{op[5]}" points="{" ".join(f"{_num(x)},{_num(y)}" for x, y in _head(op))}"/>')
        elif kind == "g":
            attrs = "".join(f' {k.rstrip("_").replace("_", "-")}="{html.escape(str(v))}"' for k, v in op[1].items())
            out.append(f"<g{attrs}>")
        else:
            out.append("</g>")
    out.append("</svg>")
    return "\n".join(out)


def _head(op: tuple[Any, ...]) -> list[tuple[float, float]]:
    """The points of an arrow head: a small stealth shape, tip first."""
    _, x, y, dx, dy, _, size = op
    n = math.hypot(dx, dy) or 1.0
    ux, uy = dx / n, dy / n
    bx, by = x - ux * size, y - uy * size
    px, py = -uy * size * 0.45, ux * size * 0.45
    ix, iy = x - ux * size * 0.72, y - uy * size * 0.72  # the notch
    return [(x, y), (bx + px, by + py), (ix, iy), (bx - px, by - py)]


_DTYPE = re.compile(r"\b(f16|bf16|f32|f64|i8|i16|i32|i64|u8|u32|bool|c64|c128)(?:\[([^\]]*)\])?")


def _shape(t: str) -> str:
    """``T × D`` for ``f32[T, D]``; other dtypes are named (``T (i32)``), a 0-d array is ``scalar``."""
    def one(m: re.Match[str]) -> str:
        dims = " × ".join(d.strip() for d in m.group(2).split(",")) if m.group(2) else "scalar"
        return dims if m.group(1) == "f32" else f"{dims} ({m.group(1)})"

    return _DTYPE.sub(one, t)
