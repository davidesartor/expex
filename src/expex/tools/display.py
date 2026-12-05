"""How expex objects show themselves: pytrees as trees, shape errors, proofs and cost estimates.

Nothing here is imported, traced or computed until an object is shown:

- :func:`tree`, rendered by :func:`text` and :func:`html`: any pytree (a struct,
  an optimizer state, a dict of models) as a tree of its parts. A struct is its
  class with the sizes it binds (``Block[D=16]``), an array its annotation with
  the sizes (``f32[D=16, F=64]``, red with the reason when it does not match),
  a list of identical modules one row (``blocks: 24 × Block[D=16]``), every
  subtree its parameters and bytes. Arrays are never printed in full: small ones
  show their values. ``repr(model)`` is :func:`text` without statistics;
  ``expex.display(x)`` (:func:`display`) and a struct's notebook display add
  each array's mean, standard deviation, range, NaN and inf counts and a
  histogram, computed on device and copied to the host once per display.
- :func:`error_html`: a ``ShapeError``'s message and, below it, its diagram
  (``e.diagram``: traced when displayed, not when raised).
- :func:`reports_html`: ``expex.prove`` reports as a table, failures expandable.
- :func:`cost_html`: an ``expex.cost`` estimate, formulas and numbers.

The fragments share the palette and the light / dark switch of :mod:`.pages`.
"""

import dataclasses
import functools
import html
import math
import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import pages

#: Lists longer than this show their first three elements and their last.
LONG = 8
#: Arrays with at most this many elements show their values.
SMALL = 8
BINS = 16


@dataclass(eq=False)
class _Node:
    """One part of a pytree, for display."""

    name: str  # a field, [i] or a dict key; "" for the root
    kind: str  # struct, layers, list, array, static, more
    type: str  # Block[D=16], f32[D=16, D=16], 24 × Block[D=16], dict[2], or a value's repr
    path: str = ""
    params: int = 0
    nbytes: int = 0
    value: str = ""  # a small array's values
    error: str = ""  # why an array does not match its annotation
    leaves: list[Any] = field(default_factory=list)  # the concrete arrays its statistics are of
    stats: tuple[float, ...] | None = None  # (count, NaN, inf, min, max, mean, std)
    bad: tuple[int, int] = (0, 0)  # NaN and inf in the subtree
    hist: list[float] | None = None
    preview: str = ""  # the first values of a big array
    children: list["_Node"] = field(default_factory=list)
    items: list["_Node"] = field(default_factory=list)  # the layers of a list of identical modules


def _array(x: Any) -> bool:
    return hasattr(x, "shape") and hasattr(x, "dtype") and not isinstance(x, type)


def _is_key(x: Any) -> bool:
    try:
        import jax
        import jax.numpy as jnp

        return bool(jnp.issubdtype(x.dtype, jax.dtypes.prng_key))
    except Exception:
        return False


def _concrete(x: Any) -> bool:
    """Holds values (not a tracer or a ``ShapeDtypeStruct``)."""
    import jax
    from jax.core import Tracer

    return not isinstance(x, (Tracer, jax.ShapeDtypeStruct))


def _values(x: Any) -> str:
    try:
        return " ".join(np.array2string(np.asarray(x), precision=4, separator=", ", threshold=SMALL, max_line_width=10_000).split())
    except Exception:
        return ""


def _short(v: Any, n: int = 60) -> str:
    if callable(v) and hasattr(v, "__qualname__"):  # <function gelu>, not its address
        return f"<{'class' if isinstance(v, type) else 'function'} {v.__qualname__}>"
    try:
        text = repr(v)
    except Exception:
        text = f"<{type(v).__name__}>"
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _record(v: Any) -> list[str] | None:
    """Field names of a dataclass or NamedTuple instance."""
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return [f.name for f in dataclasses.fields(v)]
    if isinstance(v, tuple) and hasattr(v, "_fields"):
        return list(getattr(v, "_fields"))
    return None


def _spec(cls: type) -> Any:
    try:
        from ..annotations.spec import parse_owner

        return parse_owner(cls)
    except Exception:
        return None


def _sizes(obj: Any) -> dict[str, int]:
    """The sizes the struct's arrays fix (``D=16``), named by its class."""
    from ..annotations.dims import Env

    env, spec = Env(), _spec(type(obj))
    try:
        spec.match(obj, "", env)
    except Exception:
        pass  # what bound before the mismatch, which the tree shows
    own = [p.__name__ for p in getattr(type(obj), "__type_params__", ())]
    return {k: int(env.dims[k]) for k in own if isinstance(env.dims.get(k), (int, np.integer))}


def _struct_type(obj: Any) -> str:
    sizes = _sizes(obj) if getattr(obj, "__expex_struct__", False) else {}
    return type(obj).__name__ + ("[" + ", ".join(f"{k}={v}" for k, v in sizes.items()) + "]" if sizes else "")


def _label(x: Any, spec: Any) -> str:
    """``f32[D=16, 3]``: the dtype, and each axis's size with its name when the annotation has one."""
    from ..annotations.dims import DConst, DExpr, DName, describe, short_dtype
    from ..annotations.spec import ArraySpec

    shape = tuple(x.shape)
    if not (isinstance(spec, ArraySpec) and spec.var_index is None and len(spec.dims) == len(shape) and shape):
        return describe(x)
    named = (isinstance(d, (DName, DExpr)) or (isinstance(d, DConst) and d.label) for d in spec.dims)
    return f"{short_dtype(x.dtype)}[{', '.join(f'{d}={n}' if k else str(n) for d, n, k in zip(spec.dims, shape, named))}]"


def tree(x: Any, stats: bool = False) -> _Node:
    """``x`` as a tree of :class:`_Node`; with ``stats``, the statistics of its arrays too."""
    from ..annotations.dims import Env
    from ..annotations.errors import Mismatch
    from ..annotations.spec import ArraySpec, DictSpec, KeySpec, SeqSpec, StructSpec, TupleSpec, UnionSpec, join

    def walk(name: str, v: Any, spec: Any, env: Any, path: str) -> _Node:
        if isinstance(spec, UnionSpec):
            try:
                spec = spec.option(v)
            except Exception:
                spec = None
        if _array(v):
            n = _Node(name, "array", _label(v, spec), path)
            if isinstance(spec, (ArraySpec, KeySpec)):
                try:
                    spec.match(v, path, env)
                except Mismatch as m:
                    n.error = f"declared {m.spec}: {m.reason}"
            size, concrete = math.prod(v.shape), _concrete(v)
            if not _is_key(v):
                n.params, n.nbytes = size, size * np.dtype(v.dtype).itemsize
                if concrete and size <= SMALL:
                    n.value = _values(v)
                if stats and concrete and size and v.dtype.kind in "iuf":
                    n.leaves = [v]
        elif (names := _record(v)) is not None:
            if not (isinstance(spec, StructSpec) and isinstance(v, spec.cls)):
                spec, env = _spec(type(v)), Env()  # sizes of its own (in a dict, an optimizer state, ...)
            specs = spec.fields if isinstance(spec, StructSpec) else {}
            kids = [walk(k, getattr(v, k, None), specs.get(k), env, join(path, k)) for k in names]
            n = _Node(name, "struct", _struct_type(v), path, children=kids)
        elif isinstance(v, (list, tuple, dict)) and any(_array(a) or _record(a) is not None or isinstance(a, (list, tuple, dict))
                                                        for a in (v.values() if isinstance(v, dict) else v)):  # fmt: skip
            if isinstance(v, dict):
                sub = spec.value if isinstance(spec, DictSpec) else None
                kids = [walk(repr(k), a, sub, env, f"{path}[{k!r}]") for k, a in v.items()]
            else:
                elems = (list(spec.elems) if isinstance(spec, TupleSpec) and len(spec.elems) == len(v)
                         else [spec.elem] * len(v) if isinstance(spec, SeqSpec) else [None] * len(v))  # fmt: skip
                kids = [walk(f"[{i}]", a, s, env, f"{path}[{i}]") for i, (a, s) in enumerate(zip(v, elems))]
            n = _Node(name, "list", f"{type(v).__name__}[{len(v)}]", path, children=kids)
            if len(v) > 1 and not isinstance(v, dict) and _identical(v):
                n.kind, n.type, n.items = "layers", f"{len(v)} × {kids[0].type}", kids
                n.children = _merge(kids).children
        else:
            n = _Node(name, "static", _short(v), path)
        if n.kind != "array":
            n.params = sum(k.params for k in n.items or n.children)
            n.nbytes = sum(k.nbytes for k in n.items or n.children)
        return n

    root = walk("", x, None, Env(), "")
    if stats:
        _statistics(root)
        _count_bad(root)
    return root


def _identical(v: Any) -> bool:
    """Modules of one class, structure, shapes and dtypes: shown as one row ``n × Block``."""
    import jax

    if _record(v[0]) is None:
        return False
    sig = lambda m: (type(m), jax.tree.structure(m), [(np.shape(a), getattr(a, "dtype", None)) for a in jax.tree.leaves(m)])  # noqa: E731
    first = sig(v[0])
    return all(sig(m) == first for m in v[1:])


def _merge(nodes: list[_Node]) -> _Node:
    """The same part of identical modules as one row: its arrays' statistics are over all of them."""
    a = nodes[0]
    error = next((f"{n.path}: {n.error}" for n in nodes if n.error), "")
    kids = [_merge(list(k)) for k in zip(*(n.children for n in nodes))]
    return dataclasses.replace(a, value=a.value if len(nodes) == 1 else "", error=error, children=kids, items=[],
                               leaves=[x for n in nodes for x in n.leaves])  # fmt: skip


#: Up to this many elements in all, statistics are computed by NumPy on a copy; beyond, on device.
ON_HOST = 1 << 24


def _summary(x: Any, xp: Any) -> Any:
    """An array's (count, NaN, inf), (min, max, mean, sum of squares) of its finite values, and a histogram."""
    x = x.astype(xp.float32).ravel()
    ok = xp.isfinite(x)
    n = ok.sum()
    lo, hi = xp.where(ok, x, xp.inf).min(), xp.where(ok, x, -xp.inf).max()
    mean = xp.where(ok, x, 0).sum() / xp.maximum(n, 1)
    m2 = xp.where(ok, (x - mean) ** 2, 0).sum()
    with np.errstate(invalid="ignore"):
        i = xp.clip(xp.nan_to_num((x - lo) / xp.maximum(hi - lo, 1e-30) * BINS), 0, BINS - 1).astype(xp.int32)
    w = ok.astype(xp.float32)
    hist = np.bincount(i, w, BINS) if xp is np else xp.bincount(i, w, length=BINS)
    return xp.stack([n, xp.isnan(x).sum(), xp.isinf(x).sum()]), xp.stack([lo, hi, mean, m2]), hist


@functools.cache
def _on_device() -> Any:
    import jax
    import jax.numpy as jnp

    return jax.jit(lambda xs: [_summary(x, jnp) for x in xs])


def _corner(x: Any) -> Any:
    """The first values of an array: its first 8, or the top left 4 × 6 of its last two axes."""
    if x.ndim < 2:
        return x[:SMALL] if x.ndim else x
    return x[(0,) * (x.ndim - 2) + (slice(0, 4), slice(0, 6))]


def _statistics(root: _Node) -> None:
    """Fill in ``stats``, ``hist`` and ``preview``, copying to the host once.

    Small models are copied whole and summarized by NumPy (nothing to compile);
    larger ones are summarized on device by one compiled function, and only the
    summaries are copied.
    """
    import jax

    rows: list[_Node] = []
    todo = [root]
    while todo:
        n = todo.pop()
        rows += [n] if n.leaves else []
        todo += n.children + n.items
    arrays = list({id(x): x for n in rows for x in n.leaves}.values())
    try:
        if sum(math.prod(x.shape) for x in arrays) <= ON_HOST:
            got = [(_summary(x, np), _corner(x)) for x in jax.device_get(arrays)]
        else:
            got = list(zip(*jax.device_get((_on_device()(arrays), [_corner(x) for x in arrays]))))
    except Exception:  # deleted or donated buffers, ...: shapes only
        return
    by = {id(x): g for x, g in zip(arrays, got)}
    for n in rows:
        parts = [by[id(x)] for x in n.leaves]
        counts = np.sum([c for (c, _, _), _ in parts], axis=0)
        k = max(counts[0], 1)
        mean = sum(c[0] * f[2] for (c, f, _), _ in parts) / k
        m2 = sum(f[3] + c[0] * (f[2] - mean) ** 2 for (c, f, _), _ in parts)
        lo, hi = min(f[0] for (_, f, _), _ in parts), max(f[1] for (_, f, _), _ in parts)
        n.stats = (float(counts[0]), float(counts[1]), float(counts[2]), float(lo), float(hi), float(mean), math.sqrt(m2 / k))
        if len(parts) == 1:
            (_, _, hist), corner = parts[0]
            n.hist = [float(h) for h in hist] if hi > lo else None
            if not n.value and np.size(corner):
                n.preview = _values(corner)


def _num(x: float) -> str:
    return "" if not math.isfinite(x) else f"{x:.3g}"


def _spark(hist: list[float] | None) -> str:
    if not hist or not max(hist):
        return ""
    top = max(hist)
    return "".join(" ▁▂▃▄▅▆▇█"[0 if not h else max(1, round(8 * h / top))] for h in hist)


def _bad(n: _Node) -> str:
    """``2 NaN, 1 inf`` in the subtree, or empty."""
    return ", ".join(f"{c:,} {w}" for c, w in zip(n.bad, ("NaN", "inf")) if c)


def _count_bad(n: _Node) -> tuple[int, int]:
    """NaN and inf counts of each subtree (a layers row's children are already over all the layers)."""
    kids = [_count_bad(k) for k in n.children + [k for k in n.items if not n.children]]
    if n.stats:
        n.bad = (int(n.stats[1]), int(n.stats[2]))
    elif kids:
        n.bad = (sum(k[0] for k in kids), sum(k[1] for k in kids))
    for k in n.items if n.children else ():
        _count_bad(k)
    return n.bad


def _shown(items: list[_Node]) -> list[_Node]:
    """A long list's first three elements, a row saying how many are left out, and its last."""
    if len(items) <= LONG:
        return items
    return [*items[:3], _Node(f"⋯ {len(items) - 4} more", "more", ""), items[-1]]


def _bytes(n: int) -> str:
    from .cost import si

    return si(n, "B")


def text(x: Any, stats: bool = False) -> str:
    """``x`` as an indented tree: one line per part, with its parameters and bytes; :func:`tree`."""
    root = x if isinstance(x, _Node) else tree(x, stats)
    rows: list[tuple[str, str, str, str]] = []

    def walk(n: _Node, depth: int) -> None:
        head = "  " * depth + (f"{n.name}: " if n.name else "") + n.type
        nums = n.kind != "static" and n.kind != "more" and (n.params or n.kind == "array")
        info = []
        if n.stats:
            if n.stats[0]:
                info.append(f"mean {_num(n.stats[5])}  std {_num(n.stats[6])}  [{_num(n.stats[3])}, {_num(n.stats[4])}]")
            info += [_spark(n.hist)] if n.hist and not n.value else []
        info += [f"!! {_bad(n)}"] if _bad(n) else []
        if n.value:
            info.append("= " + n.value)
        if n.error:
            info.append("!! " + n.error)
        rows.append((head, f"{n.params:,}" if nums else "", _bytes(n.nbytes) if nums and n.nbytes else "", "  ".join(info)))
        for k in _shown(n.children):
            walk(k, depth + 1)

    walk(root, 0)
    w = [max(len(r[i]) for r in rows) for i in range(3)]
    return "\n".join(f"{r[0].ljust(w[0])}  {r[1].rjust(w[1])}  {r[2].rjust(w[2])}  {r[3]}".rstrip() for r in rows)


def html_(x: Any) -> str:
    """``x`` as a collapsible tree table, with statistics; :func:`tree`."""
    root = x if isinstance(x, _Node) else tree(x, stats=True)
    body: list[str] = []

    def row(n: _Node, depth: int, parent: int, shut: bool, hidden: bool) -> None:
        i = len(body)
        kids = _shown(n.children) + _shown(n.items)
        closed = shut or bool(n.preview) or (n.kind == "list" and len(kids) > 3)
        tog = pages.toggle(bool(kids) or bool(n.preview))
        if closed:
            tog = tog.replace('aria-expanded="true"', 'aria-expanded="false"')
        s = n.stats
        cells = ["", "", "", "", "", ""]
        if s:
            cells[:4] = [_num(s[5]), _num(s[6]), _num(s[3]), _num(s[4])] if s[0] else ["", "", "", ""]
            cells[5] = _bars(n.hist)
        cells[4] = f'<span class="bad">{html.escape(_bad(n))}</span>' if _bad(n) else ""
        typ = html.escape(n.type) + (f'<div class="why">{html.escape(n.error)}</div>' if n.error else "")
        value = f'<div class="v">{html.escape(n.value)}</div>' if n.value else ""
        nums = n.kind in ("array", "struct", "layers", "list")
        cls = " ".join(c for c in ("shut" if closed else "", "more" if n.kind == "more" else "", "err" if n.error else "") if c)
        body.append(
            f'<tr data-i="{i}" data-p="{"" if parent < 0 else parent}" data-params="{n.params}" data-bytes="{n.nbytes}"'
            + (f' class="{cls}"' if cls else "") + (" hidden" if hidden else "") + ">"
            f'<td class="m" style="--d:{depth}">{tog}{html.escape(n.name or n.type)}</td>'
            f'<td class="c k-{n.kind}">{typ if n.name else ""}{value}</td>'
            f'<td class="n">{f"{n.params:,}" if nums and n.params else ""}</td><td class="n">{_bytes(n.nbytes) if nums and n.nbytes else ""}</td>'
            + "".join(f'<td class="n s">{c}</td>' for c in cells[:4]) + f'<td class="n">{cells[4]}</td><td>{cells[5]}</td></tr>'
        )  # fmt: skip
        if n.preview:
            body.append(f'<tr data-i="{len(body)}" data-p="{i}" class="pv" hidden><td class="m" style="--d:{depth + 1}">'
                        f'<span class="tg"></span>values</td><td class="c v" colspan="9">{html.escape(n.preview)}'
                        f'{" …" if len(n.leaves) == 1 and math.prod(n.leaves[0].shape) > SMALL else ""}</td></tr>')  # fmt: skip
        for k in kids:
            row(k, depth + 1, i, k in n.items, hidden or closed)

    for k in _shown(root.children) + _shown(root.items):
        row(k, 0, -1, k in root.items, False)
    if root.kind not in ("struct", "list", "layers"):  # a single array or value
        row(root, 0, -1, False, False)
    head = (f'<div class="hd"><b>{html.escape(root.type)}</b><span>{root.params:,} parameters</span>'
            f'<span>{_bytes(root.nbytes)}</span>' + (f'<span class="bad">{html.escape(_bad(root))}</span>' if _bad(root) else "") + "</div>")  # fmt: skip
    table = (f'{head}<div class="sc"><table><thead><tr><th>field</th><th>type</th><th data-k="params" class="n">params</th>'
             '<th data-k="bytes" class="n">bytes</th><th class="n s">mean</th><th class="n s">std</th><th class="n s">min</th>'
             f'<th class="n s">max</th><th class="n">NaN · inf</th><th>distribution</th></tr></thead><tbody>{"".join(body)}</tbody></table></div>')  # fmt: skip
    return pages.table(pages.uid("txt"), _STRUCT_CSS, table, _ERR_LIGHT, _ERR_DARK)


def _bars(hist: list[float] | None) -> str:
    """A histogram as a tiny inline SVG."""
    if not hist or not max(hist):
        return ""
    top = max(hist)
    bars = "".join(f'<rect x="{i}" y="{1 - h / top:.3f}" width=".85" height="{h / top:.3f}"/>' for i, h in enumerate(hist) if h)
    return f'<svg class="h" viewBox="0 0 {len(hist)} 1" preserveAspectRatio="none" aria-label="histogram">{bars}</svg>'


_STRUCT_CSS = """#ID .k-struct,#ID .k-layers{font-weight:600}#ID .k-static{color:var(--mu)}#ID .v{color:var(--mu);white-space:pre;font-weight:400}
#ID tr.more td{color:var(--mu);font-style:italic}#ID .s{color:var(--mu)}#ID .bad,#ID .hd .bad,#ID tr.err .c{color:var(--bad);font-weight:600}
#ID .why{font-weight:400;white-space:normal;max-width:60ch}#ID .h{width:64px;height:14px;fill:var(--ac);vertical-align:middle}
#ID tr.pv td.v{white-space:pre;overflow-x:auto;max-width:0}@container (max-width:640px){#ID .s{display:none}}"""


def treescope_repr(obj: Any, path: str | None, subtree_renderer: Any) -> Any:
    """``__treescope_repr__`` of a struct: as treescope shows a dataclass, named with its sizes (``Block[D=16]``)."""
    import importlib

    repr_lib = importlib.import_module("treescope.repr_lib")  # imported by the caller already

    label = _struct_type(obj)
    named = type(label, (), {"__module__": type(obj).__module__, "__qualname__": label})
    fields = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    return repr_lib.render_object_constructor(named, fields, path, subtree_renderer)


class View:
    """What :func:`display` shows: ``str()`` is the text, ``_repr_html_()`` the notebook's tree (computed once)."""

    def __init__(self, x: Any):
        self._x = x

    @functools.cached_property
    def tree(self) -> _Node:
        return tree(self._x, stats=True)

    def __str__(self) -> str:
        return text(self.tree)

    __repr__ = __str__

    def _repr_html_(self) -> str:
        return html_(self.tree)


def display(x: Any, *, text: bool = False) -> str | None:
    """See :func:`expex.display`."""
    view = View(x)
    if text:
        return str(view)
    ipython = sys.modules.get("IPython")
    if ipython is not None and ipython.get_ipython() is not None:
        sys.modules["IPython.display"].display(view)
    else:
        print(view)
    return None


# ------------------------------------------------------------------ shape errors


def error_text(e: BaseException) -> str:
    notes = [n for n in getattr(e, "__notes__", ()) if "e.diagram" not in n]
    return "\n".join([f"{type(e).__name__}: {e}", *notes])


def error_html(e: BaseException) -> str:
    """The error's message and its diagram, which is traced now (once), not when the error was raised."""
    from .._diagram import Diagram

    uid = pages.uid("txe")
    notes = [n for n in getattr(e, "__notes__", ()) if "e.diagram" not in n]
    figure = ""
    d = getattr(e, "diagram", None)
    if isinstance(d, Diagram):
        try:
            figure = (f'<div class="dg">{d.svg}</div><details><summary>the trace, as text</summary>'
                      f"<pre>{html.escape(d.text)}</pre></details>")  # fmt: skip
        except Exception as x:  # the error is the point: a diagram that fails to draw is a footnote
            figure = f'<p class="mu">(no diagram: {html.escape(type(x).__name__)}: {html.escape(str(x))})</p>'
    css = (pages.tokens("#ID", _ERR_LIGHT, _ERR_DARK) + _ERR_CSS).replace("#ID", "#" + uid)
    return (f'<div class="txe" id="{uid}"><style>{css}</style><div class="hd"><b>{html.escape(type(e).__name__)}</b></div>'
            f'<pre class="msg">{html.escape(str(e))}</pre>'
            + "".join(f'<p class="mu">{html.escape(n)}</p>' for n in notes) + figure + "</div>")  # fmt: skip


_ERR_LIGHT, _ERR_DARK = "--bad:#b42318", "--bad:#ff7b72"
_ERR_CSS = f"""#ID{{color:var(--fg);background:var(--bg);font:13px/1.45 {pages.SANS};border:1px solid var(--ln);border-left:4px solid var(--bad);border-radius:8px;padding:10px 12px;max-width:100%}}
#ID .hd b{{color:var(--bad)}}#ID pre{{font:12px/1.45 {pages.MONO};white-space:pre-wrap;margin:6px 0;overflow-wrap:anywhere}}
#ID .mu{{color:var(--mu);margin:4px 0;font-size:12px}}#ID .dg{{overflow:auto;max-height:520px;margin-top:8px;border:1px solid var(--ln);border-radius:6px}}
#ID .dg svg{{display:block;max-width:none}}#ID summary{{cursor:pointer;color:var(--mu);font-size:12px;margin-top:6px}}"""


# ------------------------------------------------------------------ proofs


_MARK = {"proved": ("ok", "ok"), "spot-checked": ("spot", "spot"), "unchecked": ("skip", "skip"),
         "error": ("error", "bad"), "failed": ("fail", "bad")}  # fmt: skip


def reports_html(reports: list[Any]) -> str:
    """``expex.prove`` reports: one row per function, with what failed in a row that opens."""
    uid = pages.uid("txr")
    counts: dict[str, int] = {}
    rows = []
    for r in reports:
        counts[r.status] = counts.get(r.status, 0) + 1
        word, cls = _MARK.get(r.status, (r.status, "skip"))
        body = "\n".join(x for x in [r.detail, *r.notes] if x).strip()
        what = r.status + (f" for all sizes ({r.cases} cases)" if r.status == "proved" and r.cases > 1 else
                           " for all sizes" if r.status == "proved" else "")  # fmt: skip
        name = f"<code>{html.escape(r.name)}</code>"
        if body:
            first = html.escape(body.splitlines()[0])
            cell = (f"<details{' open' if cls == 'bad' and len(reports) == 1 else ''}><summary>{name} <span class=\"mu\">{first}</span>"
                    f"</summary><pre>{html.escape(body)}</pre></details>")  # fmt: skip
        else:
            cell = f'{name} <span class="mu">{html.escape(what)}</span>'
        rows.append(f'<tr class="{cls}"><td><span class="b {cls}">{word}</span></td><td>{cell}</td></tr>')
    total = f"{len(reports)} function{'s' if len(reports) != 1 else ''}: " + ", ".join(f"{n} {s}" for s, n in counts.items())
    css = (pages.tokens("#ID", _ERR_LIGHT + ";--good:#1a7f37", _ERR_DARK + ";--good:#3fb950") + _REP_CSS).replace("#ID", "#" + uid)
    return (f'<div class="txr" id="{uid}"><style>{css}</style><div class="hd"><b>expex.prove</b> <span class="mu">{html.escape(total)}</span></div>'
            f'<table><tbody>{"".join(rows)}</tbody></table></div>')  # fmt: skip


_REP_CSS = f"""#ID{{color:var(--fg);background:var(--bg);font:13px/1.45 {pages.SANS};border:1px solid var(--ln);border-radius:8px;padding:10px 12px;max-width:100%}}
#ID .hd{{margin-bottom:6px}}#ID .mu{{color:var(--mu)}}#ID table{{border-collapse:collapse;width:100%}}#ID td{{padding:3px 8px;border-bottom:1px solid var(--ln);vertical-align:top}}
#ID td:first-child{{width:1%}}#ID code{{font:12px {pages.MONO}}}#ID .b{{display:inline-block;min-width:3.4em;text-align:center;border-radius:9px;padding:0 6px;font-size:11px;font-weight:600;border:1px solid}}
#ID .b.ok{{color:var(--good)}}#ID .b.spot{{color:var(--ac)}}#ID .b.skip{{color:var(--mu)}}#ID .b.bad{{color:var(--bad)}}
#ID summary{{cursor:pointer}}#ID pre{{font:12px/1.45 {pages.MONO};white-space:pre-wrap;margin:6px 0 2px;color:var(--fg);overflow-wrap:anywhere}}"""


# ------------------------------------------------------------------ cost estimates


def cost_html(c: Any, at: Any = None, values: dict[str, int] | None = None) -> str:
    """An ``expex.cost`` estimate: FLOPs, parameters and the largest value, as formulas and numbers.

    ``at`` is the same estimate at given sizes (``values``), for the numbers next to ``c``'s formulas.
    """
    from .cost import si

    uid = pages.uid("txc")
    values = values or {}
    sizes = [*(f"{n}={values[n]}" if n in values else n for n in c.sizes), *(f"{k}={v}" for k, v in c.given.items()),
             *(f"{k} (= {v})" for k, v in c.fixed.items())]  # fmt: skip
    num = lambda p, q: (q if at is not None and q is not None else p).value  # noqa: E731

    def row(what: str, p: Any, q: Any, unit: str) -> str:
        v = num(p, q)
        return (f'<tr><th>{what}</th><td class="f">{html.escape(p.format(c.sizes))}</td>'
                f'<td class="n">{"" if v is None else html.escape(si(v, unit))}</td></tr>')  # fmt: skip

    rows = [row("FLOPs", c.flops, getattr(at, "flops", None), "FLOP")]
    if c.parameters is not None:
        rows.append(row("parameters", c.parameters, getattr(at, "parameters", None), ""))
    if c.largest is not None:
        t, n = c.largest
        v = num(n, at.largest[1] if at is not None and at.largest is not None else None)
        rows.append(f'<tr><th>largest value</th><td class="f">{html.escape(t)} <span class="mu">({html.escape(n.format(c.sizes))} elements)</span></td>'
                    f'<td class="n">{"" if v is None else html.escape(si(v))}</td></tr>')  # fmt: skip
    notes = "".join(f"<li>{html.escape(n)}</li>" for n in dict.fromkeys(c.notes))
    css = (pages.tokens("#ID") + _COST_CSS).replace("#ID", "#" + uid)
    chips = "".join(f"<span>{html.escape(s)}</span>" for s in sizes)
    return (f'<div class="txc" id="{uid}"><style>{css}</style><div class="hd"><b>{html.escape(c.name)}</b>{chips}</div>'
            f'<table><tbody>{"".join(rows)}</tbody></table><ul>{notes}</ul></div>')  # fmt: skip


_COST_CSS = f"""#ID{{color:var(--fg);background:var(--bg);font:13px/1.45 {pages.SANS};border:1px solid var(--ln);border-radius:8px;padding:10px 12px;max-width:100%}}
#ID .hd{{display:flex;flex-wrap:wrap;gap:4px 10px;align-items:baseline;margin-bottom:6px}}#ID .hd span{{color:var(--mu);font:12px {pages.MONO}}}
#ID table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}#ID th,#ID td{{padding:3px 10px;border-bottom:1px solid var(--ln);text-align:left;vertical-align:baseline}}
#ID th{{color:var(--mu);font-weight:600;font-size:12px;white-space:nowrap;width:1%}}#ID .f{{font:12px {pages.MONO};overflow-wrap:anywhere}}#ID .n{{text-align:right;white-space:nowrap;font-weight:600}}
#ID .mu{{color:var(--mu)}}#ID ul{{margin:6px 0 0;padding-left:18px;color:var(--mu);font-size:12px}}#ID ul:empty{{display:none}}"""
