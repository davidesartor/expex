"""``@expex.fn``, ``expex.check`` and ``@expex.unchecked``."""

from __future__ import annotations

import annotationlib
import functools
import inspect
import os
import sys
import types
import typing
from typing import Any, Callable, overload

from ._check import Env, describe, match
from ._errors import AnnotationError, Mismatch, ShapeError
from ._sizes import Size
from ._spec import UNCHECKED, Parser, Spec, axis_sizes, function_annotations, only_sizes, size_for, written

_PARAM_TYPES = (typing.TypeVar, typing.TypeVarTuple)
_POSITIONAL = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)


def unchecked[F](f: F) -> F:
    """Leave a function unchecked by :func:`install_import_hook` and ``pytest --expex``."""
    try:
        f.__expex_unchecked__ = True  # type: ignore[attr-defined]
    except AttributeError:
        pass
    return f


def disabled() -> bool:
    """``EXPEX_DISABLE=1``: ``@expex.fn`` returns functions unchanged, and the import hook does nothing."""
    return os.environ.get("EXPEX_DISABLE", "").lower() in ("1", "true", "yes")


_HERE = os.path.dirname(os.path.abspath(__file__))
_JAX = os.sep + "jax" + os.sep


def _call_site() -> str:
    """Where the checked function was called from: the first frame outside expex and JAX."""
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_filename
        if not name.startswith(_HERE) and _JAX not in name and not name.startswith("<frozen"):
            return f"{_relative(name)}:{frame.f_lineno}"
        frame = frame.f_back  # type: ignore[assignment]
    return ""


def _relative(path: str) -> str:
    try:
        rel = os.path.relpath(path)
    except ValueError:
        return path
    return path if rel.startswith("..") else rel


def _location(f: Any) -> str:
    code = getattr(f, "__code__", None)
    if code is None:
        return ""
    return f"{_relative(code.co_filename)}:{code.co_firstlineno}"


class _Signature:
    """What expex read from one function's annotations."""

    def __init__(self, f: Callable[..., Any], strict: bool = False):
        self.f = f
        src = inspect.unwrap(f)  # `@expex.fn @jax.jit def ...`: the annotations are the inner function's
        self.name = getattr(src, "__qualname__", getattr(src, "__name__", "function"))
        self.where = _location(src)
        self.sizes: dict[Any, Any] = {}  # TypeVar -> Size
        self.sig = inspect.signature(src, annotation_format=annotationlib.Format.FORWARDREF)
        try:
            self.anns = function_annotations(src, self.sizes, strict)
            parser = Parser(self.sizes)
            specs: dict[str, Spec] = {name: parser.parse(ann) for name, ann in self.anns.items()}
        except AnnotationError as e:
            raise AnnotationError(f"{self.name}() at {self.where}: {e}") from None
        used: set[Size] = set()
        for s in specs.values():
            axis_sizes(s, used)
        specs = {k: only_sizes(s, used) for k, s in specs.items()}
        self.ret = specs.pop("return", UNCHECKED)
        self.params = [
            (p.name, p.kind, specs[p.name]) for p in self.sig.parameters.values() if specs.get(p.name, UNCHECKED).checks
        ]
        self.checks = bool(self.params) or self.ret.checks
        # a call with positional arguments only binds them by position, without inspect
        kinds = [p.kind for p in self.sig.parameters.values()]
        self.positional = [p.name for p in self.sig.parameters.values() if p.kind in _POSITIONAL]
        self.fast = all(k in _POSITIONAL or k is inspect.Parameter.KEYWORD_ONLY for k in kinds)
        self.by_name = {name: (kind, spec) for name, kind, spec in self.params}
        # type parameters the body reads, as closure cells: they hold the sizes during a call
        self.body_cells: list[tuple[int, Size]] = []
        if isinstance(f, types.FunctionType) and f.__closure__:
            for i, cell in enumerate(f.__closure__):
                try:
                    v = cell.cell_contents
                except ValueError:
                    continue
                if isinstance(v, _PARAM_TYPES):
                    self.body_cells.append((i, size_for(v, self.sizes)))
        self._bodies: dict[tuple[Any, ...], Callable[..., Any]] = {}

    def written(self, name: str) -> str:
        return written(self.anns.get(name))

    def body(self, env: Env) -> Callable[..., Any]:
        """The function with its sizes in place of its type parameters, made once per set of sizes."""
        f = self.f
        if not self.body_cells:
            return f
        values = tuple(env.value(s) for _, s in self.body_cells)
        try:
            return self._bodies[values]
        except KeyError:
            pass
        assert isinstance(f, types.FunctionType)
        cells = list(f.__closure__ or ())
        for (i, _), v in zip(self.body_cells, values):
            if v is not None:
                cells[i] = types.CellType(v)
        g = types.FunctionType(f.__code__, f.__globals__, f.__name__, f.__defaults__, tuple(cells), f.__kwdefaults__)
        g.__dict__.update(f.__dict__)
        g.__qualname__ = f.__qualname__
        if len(self._bodies) < 256:
            self._bodies[values] = g
        return g

    # -- messages

    def arguments(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any] | None:
        """The arguments by name, or None for a call Python itself would refuse."""
        if self.fast and not kwargs and len(args) <= len(self.positional):
            return dict(zip(self.positional, args))
        try:
            return dict(self.sig.bind(*args, **kwargs).arguments)
        except TypeError:
            return None

    def mismatch(self, m: Mismatch, role: str, site: str) -> ShapeError:
        name, _, rest = m.path.partition(".")
        name, bracket, index = name.partition("[")
        inner = bracket + index + ("." + rest if rest else "")
        if role == "result":
            head = f"{self.name}(): the result does not match its annotation"
            declared = f"-> {self.written('return')}"
            if m.path:
                head += f" at `result{m.path}`"
        else:
            head = f"{self.name}(): argument `{name}` does not match its annotation"
            declared = f"{name}: {self.written(name)}"
            if inner:
                head += f" at `{name}{inner}`"
        lines = [head + ".", "", f"    declared  {declared}", f"    received  {describe(m.value)}", "", f"    {m.reason}"]
        if site or self.where:
            lines.append("")
        if site:
            lines.append(f"  called at {site}")
        if self.where:
            lines.append(f"  {self.name}() is defined at {self.where}")
        return ShapeError("\n".join(lines))

    def context(self, env: Env, arguments: dict[str, Any]) -> str:
        """A note for an error raised inside the body: the sizes, and what each argument was."""
        sizes = ", ".join(
            f"{'*' if s.variadic else ''}{s.name}={tuple(v) if s.variadic else v}" for s, v in env.values.items()
        )
        head = f"in {self.name}()" + (f" ({self.where})" if self.where else "")
        lines = [head + (f", with {sizes}:" if sizes else ":")]
        for name, _, _ in self.params:
            if name in arguments:
                lines.append(f"    {name}: {self.written(name)}  received {describe(arguments[name])}")
        return "\n".join(lines)


def _wrap(f: Callable[..., Any]) -> Callable[..., Any]:
    state: dict[str, Any] = {}

    def signature() -> _Signature:
        sig = state.get("sig")
        if sig is None:
            sig = state["sig"] = _Signature(f)
        return sig

    try:
        state["sig"] = _Signature(f, strict=True)
    except NameError:
        pass  # a forward reference to something defined later: read on the first call

    @functools.wraps(f)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        sig = signature()
        if not sig.checks:
            return f(*args, **kwargs)
        arguments = sig.arguments(args, kwargs)
        if arguments is None:
            return f(*args, **kwargs)  # let Python report the wrong call
        env = Env()
        try:
            for name, v in arguments.items():  # a default is not checked
                if name not in sig.by_name:
                    continue
                kind, spec = sig.by_name[name]
                if kind is inspect.Parameter.VAR_POSITIONAL:
                    for i, item in enumerate(v):
                        match(spec, item, env, f"{name}[{i}]")
                elif kind is inspect.Parameter.VAR_KEYWORD:
                    for k, item in v.items():
                        match(spec, item, env, f"{name}[{k!r}]")
                else:
                    match(spec, v, env, name)
            env.resolve(final=not sig.ret.checks)
        except Mismatch as m:
            raise sig.mismatch(m, "argument", _call_site()) from None
        try:
            out = sig.body(env)(*args, **kwargs)
        except Exception as e:
            # an error inside the body (JAX's shape errors, mostly): say which sizes it ran with
            if not isinstance(e, (ShapeError, AnnotationError)) and not getattr(e, "__expex_noted__", False):
                try:
                    e.add_note(sig.context(env, arguments))
                    e.__expex_noted__ = True  # type: ignore[attr-defined]
                except Exception:
                    pass
            raise
        if sig.ret.checks:
            try:
                match(sig.ret, out, env, "")
                env.resolve(final=True)
            except Mismatch as m:
                raise sig.mismatch(m, "result", _call_site()) from None
        return out

    wrapper.__expex__ = True  # type: ignore[attr-defined]
    sig = state.get("sig")
    if sig is not None:
        # what `inspect.signature` and `annotationlib` show: the annotations as expex read them
        try:
            params = [p.replace(annotation=sig.anns.get(p.name, p.annotation)) for p in sig.sig.parameters.values()]
            ret = sig.anns.get("return", sig.sig.return_annotation)
            wrapper.__signature__ = sig.sig.replace(parameters=params, return_annotation=ret)  # type: ignore[attr-defined]
            anns = dict(sig.anns)
            wrapper.__annotate__ = lambda format, anns=anns: dict(anns)  # type: ignore[attr-defined]
        except (TypeError, ValueError):
            pass
    return wrapper


@overload
def fn[F: Callable[..., Any]](f: F, /) -> F: ...
@overload
def fn[F: Callable[..., Any]](f: None = None, /) -> Callable[[F], F]: ...
def fn(f: Any = None, /) -> Any:
    """Check every call of ``f`` against its annotations: dtypes and shapes.

    Sizes are type parameters (``def f[B, T](x: f32[B, T]) -> f32[B]``); in the body each is the
    int it was bound to. Under ``jax.jit`` the checks run once, while tracing.
    """
    if f is None:
        return fn
    if disabled():
        return f
    if isinstance(f, staticmethod):
        return staticmethod(fn(f.__func__))
    if isinstance(f, classmethod):
        return classmethod(fn(f.__func__))
    if getattr(f, "__expex__", False):
        return f
    if not callable(f) or not hasattr(inspect.unwrap(f), "__code__"):
        raise TypeError(f"@expex.fn decorates a function, not {type(f).__name__}")
    return _wrap(f)


def check(value: Any, annotation: Any, **sizes: int | tuple[int, ...]) -> dict[str, Any]:
    """Check ``value`` against ``annotation`` and return the sizes it binds.

    >>> check(x, f32[Any, 3])
    >>> check((x, y), tuple[f32[N], f32[N]], N=3)   # N = TypeVar("N"); a size given in advance must match
    """
    table: dict[Any, Any] = {}
    try:
        spec = Parser(table).parse(annotation)
    except AnnotationError as e:
        raise AnnotationError(f"check(): {e}") from None
    env = Env()
    names: dict[str, list[Size]] = {}
    for s in axis_sizes(spec, set()):
        names.setdefault(s.name, []).append(s)
    for k, v in sizes.items():
        for s in names.get(k, []):
            env.bind(s, v if isinstance(v, tuple) else int(v), "given")
    try:
        match(spec, value, env, "")
        env.resolve(final=True)
    except Mismatch as m:
        where = f" at `{m.path}`" if m.path else ""
        raise ShapeError(
            f"the value does not match {written(annotation)}{where}.\n\n"
            f"    received  {describe(m.value)}\n\n    {m.reason}"
        ) from None
    return {s.name: v for s, v in env.values.items()}
