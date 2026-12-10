"""Architecture diagrams: an ``@fn`` or a module drawn as an SVG figure, like a paper's schematic.

``diagram(f)`` traces ``f`` with symbolic sizes and no data, every typed call inside a
``jax.named_scope``: the scopes become boxes, the operations worth drawing nodes, the data flow edges.
``diagram.explain(f, *args)`` and ``error.diagram`` redo the trace on the arguments' shapes and stop at
the call that raises. What is drawn: ``docs/cost-and-diagrams.md``; the modules: ``docs/architecture.md``.
"""

import html
import re
import inspect
from pathlib import Path
from typing import Any

import jax

from ...core import function as _fn
from ...core.annotations.dims import fmt_dim
from ...core.annotations.errors import ShapeError, coded
from ...core.annotations.spec import fn_fixed_sizes
from .. import trace as _trace
from .layout import _Figure
from .model import _Builder, _Hook, _name, _split, _Stop, _type
from .page import build_page
from .png import _png
from .svg import _svg
from .timed import _timed
from .view import _feeds, _opened, outline, _view


class Diagram:
    """A traced function's structure, drawn as a figure."""

    def __init__(self, model: dict[str, Any]):
        self.model = model
        self.depth: int = model["depth"]
        opened = _opened(model)
        nodes, edges, drawn, fail = _view(model, opened)
        #: (id, kind, label, parent box): kind is "call", "op", "in" or "out".
        self.nodes = nodes
        #: (from id, to id, array type)
        self.edges = edges
        #: box id -> label, for the boxes drawn (open calls, loops, branches)
        self.boxes = {f"b{i}": model["boxes"][i]["l"] for i in drawn}
        #: The id of the node that failed (``explain``), and the ids of the nodes that feed it.
        self.failed = fail
        self.feeds = _feeds(edges, fail)[0]
        self._figure: _Figure | None = None

    def _fig(self) -> "_Figure":
        if self._figure is None:
            self._figure = _Figure(self.model, _opened(self.model))
        return self._figure

    @property
    def svg(self) -> str:
        """The figure as SVG text (a light figure, sized in px)."""
        f = self._fig()
        return _svg(f.cv, f.w, f.h)

    @property
    def timings(self) -> dict[str, tuple[float, float]]:
        """For a timed diagram: box id -> (seconds per call, or FLOPs if estimated; share of the total)."""
        return {f"b{i}": (b["t"], b["s"]) for i, b in enumerate(self.model["boxes"]) if "t" in b}

    @property
    def error(self) -> str | None:
        """For ``explain``: the message of the ``ShapeError`` the diagram stops at."""
        return self.model["error"]["message"] if self.model.get("error") else None

    @property
    def text(self) -> str:
        """Every call and loop as an indented outline, with its time or failure."""
        return outline(self.model)

    def at(self, depth: int) -> "Diagram":
        """The same diagram, opened ``depth`` levels."""
        return Diagram({**self.model, "depth": depth})

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f"<Diagram of {self.model['name']}: {len(self.nodes)} nodes, depth {self.depth}>"

    def html(self) -> str:
        """The interactive page: pan and zoom, click a call to open or fold it, hover for details."""
        return build_page(self.model)

    def save(self, path: str | Path, theme: str = "light") -> Path:
        """Write the figure: ``.svg``, ``.png`` (2x, needs a browser or matplotlib) or ``.html`` (interactive)."""
        path = Path(path)
        suffix = path.suffix.lower()
        if theme not in ("light", "dark"):
            raise coded("EX708", ValueError(f"theme is 'light' or 'dark', not {theme!r}"))
        if suffix == ".svg":
            path.write_text(self.svg, encoding="utf-8")
        elif suffix == ".png":
            _png(self._fig(), path, theme)
        elif suffix in (".html", ".htm", ""):
            path.write_text(self.html(), encoding="utf-8")
        else:
            raise coded("EX708", ValueError(f"cannot save a diagram as {suffix!r}: use .svg, .png or .html"))
        return path

    def _repr_html_(self) -> str:
        return f'<iframe srcdoc="{html.escape(self.html())}" style="width:100%;height:640px;border:0"></iframe>'


def _draw(target: Any, depth: int, sizes: dict[str, Any]) -> Diagram:
    """``diagram(target, depth, **sizes)``: see ``DiagramFn.__call__``."""
    s = _trace.resolve(target, dict(sizes), "draw")
    f, owner = s.f, getattr(s.f, "_owner_cls", None)
    known = set(f.params) | f.input_names | {"L"}
    known |= {t.__name__ for src in (f.raw, owner) for t in getattr(src, "__type_params__", ())}
    field = lambda path: path.rsplit(".", 1)[-1].split("[")[0]  # self.blocks[0] -> blocks

    def trace(n: int, aliases: set[str]) -> tuple[Any, list[str], _Hook]:
        preset = {k: int(v) for k, v in s.sizes.items() if k not in s.static_kw.keys() | aliases | {"L"}}
        hook = _Hook()
        token = _fn.CALL_HOOK.set(hook)
        try:
            jaxpr, _, lists = s.trace(n, preset)
        finally:
            _fn.CALL_HOOK.reset(token)
        return jaxpr, lists, hook

    jaxpr, lists, hook = trace(3, set())  # lists get an unusual length, read back as L
    aliases = {field(p) for p in lists} | {"L"}
    given = [int(v) for k, v in s.sizes.items() if k in aliases]
    if lists and given:
        jaxpr, lists, hook = trace(given[0], aliases)
    for k in sizes:
        if k not in known | aliases:
            raise coded("EX706", TypeError(f"{f.name}: unknown size or parameter `{k}`"))
    length = lambda x: "L" if lists and not given and x == 3 else fmt_dim(x)
    b = _Builder(hook, length)
    b.walk(jaxpr.jaxpr, -1, {})
    model = b.model(getattr(f.raw, "__qualname__", f.name), depth)
    if lists and not given:  # for the figure's line of sizes: L = len(blocks)
        model["lists"] = {"L": ", ".join(dict.fromkeys(field(p) for p in lists))}
    model["given"] = {k: int(v) for k, v in sizes.items() if k not in f.params and isinstance(v, int)}
    model["fixed"] = fn_fixed_sizes(f)  # def f[R: Literal[6]]: R is drawn as 6
    model["assumed"] = [re.sub(r"(\S+) >= (\S+) \+ 1$", r"\1 > \2", c) for c in s.assumed]  # `if M > N`: the branch drawn
    return Diagram(model)


def _explain(target: Any, args: tuple[Any, ...], kwargs: dict[str, Any], depth: int = 1, catch: Any = ShapeError) -> Diagram:  # fmt: skip
    arrays, put = _split(args, kwargs)
    shapes = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in arrays]
    hook = _Hook(stop=True, catch=catch)

    def _expex_explain(*xs: Any) -> Any:
        a, k = put(xs)
        try:
            return target(*a, **k)
        except _Stop as s:
            return s.payload or []

    token = _fn.CALL_HOOK.set(hook)
    try:
        with _fn.config(lower_loops=False):  # unrolled, the failing call is traced at the top level
            jaxpr = jax.make_jaxpr(_expex_explain)(*shapes)
    finally:
        _fn.CALL_HOOK.reset(token)
    b = _Builder(hook, fmt_dim)
    env: dict[Any, list[int]] = {}
    b.walk(jaxpr.jaxpr, -1, env)
    b.stopped(jaxpr.jaxpr.outvars, env)
    return Diagram(b.model(_name(target, hook), depth))


def explain_traced(target: Any, depth: int = 1, **sizes: Any) -> Diagram | None:
    """Where ``target`` fails on the symbolic sizes ``diagram(target)`` traces with: ``explain`` on the
    prover's abstract arguments, stopped at the call that raises (any exception, not only a
    ``ShapeError``). None when it traces without an error. For ``python -m expex diagram``."""
    from jax import export

    s = _trace.resolve(target, dict(sizes), "draw")
    var_rank = {v[1:]: 1 for v in s.f.input_names if v.startswith("*")}
    preset = {k: int(v) for k, v in s.sizes.items() if k not in s.static_kw}
    new = lambda: _trace.Sizes(export.SymbolicScope(s.scope), None, var_rank, {**preset, **s.statics}, 3)  # noqa: E731
    _, ctx, err = _trace.attempt(s.f, s.fixed, s.abstract, new)
    if err is None:
        return None
    ordered = {n: ctx.arguments[n] for n in s.f.params if n in ctx.arguments}
    ba = inspect.BoundArguments(s.f._sig, ordered)  # type: ignore[arg-type]
    return _explain(s.f, ba.args, ba.kwargs, depth, catch=Exception)


class _LazyDiagram(Diagram):
    """``error.diagram``: built from the arguments' shapes the first time it is used."""

    def __init__(self, target: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):  # noqa: D107
        object.__setattr__(self, "_todo", (target, args, kwargs))

    def __getattr__(self, name: str) -> Any:
        todo = self.__dict__.pop("_todo", None)
        if todo is None:
            raise AttributeError(name)
        self.__dict__.update(vars(_explain(*todo)))
        return getattr(self, name)


def attach(fn: Any, e: BaseException, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    """Give a ``ShapeError`` leaving the outermost ``@fn`` call an ``e.diagram`` (built when used)."""
    try:
        if hasattr(e, "diagram"):
            return
        abstract = lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype) if _type(x) is not None or (
            hasattr(x, "shape") and hasattr(x, "dtype")) else x  # fmt: skip
        args, kwargs = jax.tree.map(abstract, (args, kwargs))  # keep no arrays alive
        setattr(e, "diagram", _LazyDiagram(fn, args, kwargs))
        e.add_note('(see e.diagram.save("error.html"))')
    except Exception:
        pass


class DiagramFn:
    """``expex.tools.diagram``: draw a function from a symbolic trace; ``.timed`` and ``.explain`` use arguments."""

    def __call__(self, target: Any, config: Any = None, /, depth: int = 1, **sizes: Any) -> Diagram:
        """Draw an ``@fn``, an unbound struct method or a bound one, without data."""
        if config is not None:
            from ...core.modules import call_config

            target, sizes = call_config(target, config, sizes, "expex.tools.diagram")
        return _draw(target, depth, sizes)

    def timed(self, target: Any, /, *args: Any, **kwargs: Any) -> Diagram:
        """``target(*args, **kwargs)`` under ``jax.jit`` and ``jax.profiler``: each box coloured by its share."""
        return Diagram(_timed(target, args, kwargs))

    def explain(self, target: Any, /, *args: Any, **kwargs: Any) -> Diagram:
        """Where ``target(*args, **kwargs)`` fails its shapes: the diagram up to the failing call."""
        if isinstance(target, BaseException):
            d = getattr(target, "diagram", None)
            if not isinstance(d, Diagram):
                raise coded("EX708", ValueError("this error has no diagram: only a ShapeError leaving a typed call has one"))
            return d
        return _explain(target, args, kwargs)

    def __repr__(self) -> str:
        return "<function expex.tools.diagram>"


diagram = DiagramFn()
