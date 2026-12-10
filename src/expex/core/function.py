"""``Fn``: a function whose signature is read, checked on every call and put to work."""

import ast
import contextvars
import functools
import inspect
import os
import re
import sys
import textwrap
import types
import typing
import weakref
from typing import Any, Callable, Concatenate, Generic, ParamSpec, TypeVar, overload

import jax
import numpy as np
from jax.core import Tracer

from . import batching, keys, show, stream
from .. import lowering
from .annotations import jaxtyping as jt
from .annotations import messages, sym
from .annotations.dims import DExpr, DName, Env, _solve, _solve_symbolic, is_symbolic, resolve
from .annotations.errors import Mismatch, ShapeError, StageError, code_of, coded
from .annotations.expr import Expr
from .annotations.spec import ArraySpec, KeySpec, OpaqueSpec, SizeSpec, Spec, StaticSpec, _assumptions_of, _class_annotations, _struct_fields, parse, parse_owner, size_param, static_type
from .jax_private import BatchTracer as _BatchTracer
from .staging import flow, ops
from .staging.convert import NotConverted
from .staging.convert import convert as _convert


#: Set by ``expex.tools.diagram`` while it traces: ``hook(fn, args, kwargs, run)`` wraps every
#: checked call (``run(args, kwargs)`` runs it), to put it in a ``jax.named_scope``.
CALL_HOOK: contextvars.ContextVar[Callable[..., Any] | None] = contextvars.ContextVar(
    "expex_call_hook", default=None
)

P = ParamSpec("P")
Q = ParamSpec("Q")
R = TypeVar("R")
S = TypeVar("S")


class Config:
    """Global switches. Also settable through ``EXPEX_*`` environment variables."""

    def __init__(self) -> None:
        #: Check arguments and return values on every (traced or eager) call.
        self.checked: bool = os.environ.get("EXPEX_CHECKED", "1") not in ("0", "false", "")
        #: Attach "in f(x: f32[3, 4])" notes to exceptions passing through ``@fn``.
        self.notes: bool = os.environ.get("EXPEX_NOTES", "1") not in ("0", "false", "")
        #: Turn ``for`` loops into ``lax.scan`` when tracing. With False, loops over
        #: arrays and ranges are unrolled, as in plain JAX.
        self.lower_loops: bool = os.environ.get("EXPEX_LOWER_LOOPS", "1") not in ("0", "false", "")
        #: The lowering passes (``expex.lowering``): pass name -> True, False or a dict of
        #: knobs; a pass not named is on. ``EXPEX_PASSES`` sets it as
        #: ``-scan_layers,+flat_dots,scan_layers.unroll_max=16`` (``none``: every pass off).
        #: Read when a function is traced; part of the compiled calls' cache keys.
        self.passes: dict[str, Any] = lowering.parse_env(os.environ.get("EXPEX_PASSES", ""))
        #: Map a call over extra leading axes of its arguments, when that is all that
        #: keeps them from matching (``@expex.fn(vectorize=False)`` opts one function out).
        #: Functions annotated jaxtyping's way (``Float[Array, "b t"]``) are left out
        #: unless this is set explicitly (here, by ``expex.config(vectorize=...)`` or by
        #: ``EXPEX_VECTORIZE``), or the function says ``vectorize=True``. ``"warn"`` maps
        #: and says so, with a ``BatchWarning`` naming the arguments and the axes.
        mapping = os.environ.get("EXPEX_VECTORIZE", "1")
        self.vectorize: bool | str = "warn" if mapping == "warn" else mapping not in ("0", "false", "")
        #: Mixed precision for every ``@fn`` without a setting of its own (``jnp.bfloat16``,
        #: or a name): float inputs cast to it, float results back to their declared dtype.
        self.compute_dtype: Any = os.environ.get("EXPEX_COMPUTE_DTYPE") or None
        #: Compile every ``@fn`` call made outside a trace (``@expex.fn(jit=False)``
        #: opts one function out). Off: calls run eagerly, op by op.
        self.jit: bool = os.environ.get("EXPEX_JIT", "1") not in ("0", "false", "")
        #: Rewrite ``if`` / ``while`` / ``for`` on traced values into ``lax`` control
        #: flow, and sizes used by name in the body, when a function is decorated.
        self.rewrite_control_flow: bool = os.environ.get("EXPEX_REWRITE_CONTROL_FLOW", "1") not in ("0", "false", "")
        #: Shape errors also show the function's full signature and where it was defined.
        self.verbose: bool = os.environ.get("EXPEX_VERBOSE", "0") not in ("0", "false", "")
        #: A directory where compiled programs are kept across runs (JAX's persistent
        #: compilation cache), applied when set; None leaves JAX's setting alone.
        self.compile_cache: str | None = os.environ.get("EXPEX_COMPILE_CACHE") or None

    #: Whether ``vectorize`` was set explicitly (see ``Fn._auto``): kept off the
    #: instance, so it is not a setting.
    _vectorize_set: bool = "EXPEX_VECTORIZE" in os.environ
    #: Bumped whenever a setting changes: compiled calls key their cache on it (``decorators.JitCalls``).
    _epoch: int = 0

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "vectorize" and "vectorize" in vars(self):  # set after __init__: explicit
            Config._vectorize_set = True
        Config._epoch += 1
        if name == "compile_cache":
            _use_compile_cache(value)
        if name == "passes":
            value = lowering.set_config(value)
        object.__setattr__(self, name, value)

    def __call__(self, **changes: Any) -> "_Scoped":
        """``with expex.config(checked=False): ...`` changes settings inside the block."""
        for k in changes:
            if k not in vars(self):
                raise coded("EX803", AttributeError(f"expex.config has no setting {k!r}"))
        if "passes" in changes:  # over the passes set already: only those named change
            changes = {**changes, "passes": {**self.passes, **lowering.normalize(changes["passes"], "expex.config(passes=...)")}}
        return _Scoped(self, changes)

    def __repr__(self) -> str:
        return "expex.config(" + ", ".join(f"{k}={v!r}" for k, v in vars(self).items()) + ")"


class _Scoped:
    def __init__(self, cfg: Config, changes: dict[str, Any]):
        self.cfg, self.changes = cfg, changes
        self.saved: dict[str, Any] = {}
        self.was_set = False

    def __enter__(self) -> Config:
        self.saved = {k: getattr(self.cfg, k) for k in self.changes}
        self.was_set = Config._vectorize_set
        vars(self.cfg).update(self.changes)
        Config._epoch += 1
        if "vectorize" in self.changes:
            Config._vectorize_set = True
        if "compile_cache" in self.changes:
            _use_compile_cache(self.changes["compile_cache"])
        if "passes" in self.changes:
            vars(self.cfg)["passes"] = lowering.set_config(self.changes["passes"])
        return self.cfg

    def __exit__(self, *exc: Any) -> None:
        vars(self.cfg).update(self.saved)
        Config._vectorize_set = self.was_set
        Config._epoch += 1
        if "compile_cache" in self.changes:
            _use_compile_cache(self.saved["compile_cache"])
        if "passes" in self.changes:
            lowering.set_config(self.saved["passes"])


def _use_compile_cache(path: Any) -> None:
    """``config.compile_cache = path``: JAX's persistent compilation cache, in ``path``.

    Programs that took at least JAX's ``jax_persistent_cache_min_compile_time_secs``
    (1 s by default) to compile are kept. None turns it off.
    """
    if path is not None:
        path = os.path.abspath(os.path.expanduser(os.fspath(path)))
        os.makedirs(path, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", path)


config = Config()
if config.compile_cache is not None:  # EXPEX_COMPILE_CACHE
    _use_compile_cache(config.compile_cache)


#: Every live ``Fn``; used by the prover to find functions to check.
REGISTRY: "weakref.WeakSet[Fn[Any, Any]]" = weakref.WeakSet()


class Param:
    __slots__ = ("name", "spec", "kind", "default")

    def __init__(self, name: str, spec: Spec, kind: Any, default: Any):
        self.name = name
        self.spec = spec
        self.kind = kind
        self.default = default


def _enclosing_class(raw: Callable[..., Any]) -> type | None:
    """The class a function was defined in, found through its qualified name."""
    parts = getattr(raw, "__qualname__", "").split(".")[:-1]
    if not parts or "<locals>" in parts:
        return None
    obj: Any = getattr(raw, "__globals__", {}).get(parts[0])
    for name in parts[1:]:
        obj = getattr(obj, name, None)
    return obj if isinstance(obj, type) else None


def _scope(raw: Callable[..., Any], localns: dict[str, Any], owner: type | None = None) -> dict[str, Any]:
    """The names annotations are evaluated with: where ``raw`` was defined, its (and its class's) type parameters."""
    out = {**localns, **{p.__name__: p for p in getattr(raw, "__type_params__", ())}}
    if owner is not None:
        out.update({p.__name__: p for p in getattr(owner, "__type_params__", ())})
        out[owner.__name__] = owner
    return out


def _fixed_dims(raw: Callable[..., Any], sizes: dict[str, int]) -> dict[str, Any]:
    """``@expex.fn(Rows=6)``'s sizes as ``Dim`` classes; EX404 for a bad one."""
    owner = getattr(raw, "__qualname__", raw)
    params = {tp.__name__ for tp in getattr(raw, "__type_params__", ())}
    out: dict[str, Any] = {}
    for name, size in sizes.items():
        if name in params:
            raise coded("EX404", TypeError(
                f"{owner}: {name} is fixed by @expex.fn({name}={size!r}) and is also a type parameter. "
                f"Drop it from the type parameters: a fixed size is not taken from the arguments."
            ))
        if type(size) is not int or size < 0:
            raise coded("EX404", TypeError(
                f"@expex.fn got {name}={size!r}: a fixed size is a non-negative int, e.g. {name}=6."
            ))
        out[name] = sym.fixed(name, size)
    return out


def _settled(out: Any) -> Any:
    """A call's result for a caller that does not rebind the arguments the call edited."""
    return out.settled() if type(out) is flow.Edited else out


def returns_random(raw: Any) -> bool:
    """Whether the result is annotated ``Random[...]``: a random function."""
    return str(sym.texts(raw).get("return", "")).startswith(("Random[", "expex.Random["))


def _key_position(sig: inspect.Signature) -> int | None:
    names = list(sig.parameters)
    if "key" not in names:
        return None
    kind = sig.parameters["key"].kind
    return names.index("key") if kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) else -1


def _traced(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    """Whether a call is made while tracing: then it runs inline, not compiled on its own."""
    if keys.tracing():
        return True
    if not kwargs and all(type(a) in _CONCRETE for a in args):  # the common case, without flattening
        return False
    return any(isinstance(leaf, Tracer) for leaf in jax.tree.leaves((args, kwargs)))


#: Argument types that are never traced values nor hold any (JAX's concrete arrays, Python scalars).
_CONCRETE: set[type] = {type(jax.numpy.zeros(())), int, float, bool, complex, str, type(None)}


def _names_in_code(code: Any) -> set[str]:
    """Every name a code object and the functions nested in it refer to."""
    out = set(code.co_names) | set(code.co_freevars) | set(code.co_cellvars) | set(code.co_varnames)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            out |= _names_in_code(c)
    return out


def _reject_unused_sizes(raw: Callable[..., Any], fixed: dict[str, Any]) -> None:
    """EX412: a type parameter or fixed size used neither in the signature nor in the body."""
    declared = [tp.__name__ for tp in getattr(raw, "__type_params__", ())] + list(fixed)
    code = getattr(raw, "__code__", None)
    if not declared or code is None:
        return
    import annotationlib  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]

    try:
        texts = annotationlib.get_annotations(raw, format=annotationlib.Format.STRING)
    except Exception:
        return
    used = _names_in_code(code) | set(re.findall(r"[A-Za-z_]\w*", " ".join(map(str, texts.values()))))
    if any(n not in used for n in declared):  # annotations of locals are not in the code: read the source
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(raw)))
        except Exception:
            return
        used |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    if unused := [n for n in declared if n not in used]:
        how = "a type parameter" if unused[0] not in fixed else f"fixed by @expex.fn({unused[0]}=...)"
        raise coded("EX412", TypeError(
            f"{getattr(raw, '__qualname__', raw)}: the size {unused[0]} is declared ({how}) but never used, "
            f"neither in the signature nor in the body. Remove it, or use it."
        ))


def _annotations(raw: Callable[..., Any], localns: dict[str, Any], fast: bool = True) -> dict[str, Any]:
    try:
        anns = inspect.get_annotations(raw, eval_str=True) if fast else {}
        if fast and not any(isinstance(v, str) for v in anns.values()):  # e.g. quoted twice
            return anns
    except Exception:
        pass
    # Some annotation could not be evaluated (e.g. a TYPE_CHECKING-only import).
    # Evaluate them one by one and ignore the ones that fail.
    # Or it does arithmetic on sizes, f32[T + 1], which is evaluated symbolically.
    out: dict[str, Any] = {}
    glb = getattr(raw, "__globals__", {})
    loc = _scope(raw, localns)
    params = list(sym.signature(raw).parameters)
    for k, v in sym.texts(raw, as_text=not fast).items():  # fixed sizes shadow globals: read the text
        if isinstance(v, str):
            try:
                v = sym.evaluate(v, glb, loc, params)
            except Exception:
                v = inspect.Parameter.empty
        out[k] = v
    return out


class Fn(Generic[P, R]):
    """A function whose shape annotations are checked, provable and usable."""

    #: ``@expex.fn(compute_dtype=...)``: the dtype the body computes in (see ``precision.py``).
    compute_dtype: Any = None
    #: ``@expex.fn(passes=...)``: lowering pass settings of its own, normalized (see ``lowering``):
    #: in effect while a call to it is traced, over ``expex.config.passes``.
    passes: dict[str, Any] | None = None
    #: What the last call mapped by itself mapped over, one line per argument (empty: none was):
    #: ``"`x: f32[32, 5, 8]` is a batch [32] of f32[T, D]"``. Set when the call is traced.
    mapped: tuple[str, ...] = ()

    def __init__(
        self,
        raw: Callable[P, R],
        *,
        in_prover: bool = True,
        rewrite_control_flow: bool | None = None,
        examples: dict[str, Any] | None = None,
        sizes: dict[str, int] | None = None,
    ):
        functools.update_wrapper(self, raw)
        self.raw = raw
        #: ``@expex.fn(Rows=6)``: sizes fixed by the decorator, as ``Dim`` classes.
        self.fixed = _fixed_dims(raw, sizes or {})
        if self.fixed:
            raw.__expex_fixed__ = self.fixed  # type: ignore[attr-defined]  # read by the converter
        _reject_unused_sizes(raw, self.fixed)
        #: ``-> Random[...]``: the function draws from a key stream, its own or the caller's.
        self.random = returns_random(raw)
        #: ``@expex.fn(vectorize=...)``: whether a call maps over extra leading axes of its
        #: arguments by itself. None follows ``expex.config.vectorize`` (on by default),
        #: except for jaxtyping-annotated functions (``_jaxtyping``): off unless set.
        #: ``"warn"`` maps and raises a ``BatchWarning``.
        self.auto_vectorize: bool | str | None = None
        #: ``@expex.fn(jit=...)``: None follows ``expex.config.jit``.
        self.jit: bool | None = None
        #: ``@expex.fn(donate=...)``: the names of the parameters a compiled call may donate.
        self.donate: tuple[str, ...] = ()
        #: ``@expex.fn(remat=...)``, as given (the ``Fn`` is then wrapped in ``jax.checkpoint``).
        self.remat: Any = False
        self._jitted: Any = None
        #: The function that actually runs: ``raw`` with its control flow converted.
        self._impl: Callable[..., Any] = raw
        #: Why the control flow was not converted ("" if it was).
        rewrite = config.rewrite_control_flow if rewrite_control_flow is None else rewrite_control_flow
        self.convert_note = "" if rewrite else "rewrite_control_flow=False"
        if rewrite:
            try:
                self._impl = _convert(raw)
            except NotConverted as e:
                self.convert_note = str(e)
            except Exception as e:  # never let conversion break a working function
                self.convert_note = f"conversion failed: {type(e).__name__}: {e}"
        self.converted = self._impl is not raw
        #: A method that assigns into `self` and returns nothing else: its result is the new `self`.
        self._returns_self = str(getattr(self._impl, "__expex_self__", None)).startswith("only")
        #: It edits its parameters: a converted caller that passes variables rebinds them.
        self._inout = bool(getattr(self._impl, "__expex_inout__", False))
        if not self.converted and (used := sorted(set(self.fixed) & set(getattr(getattr(raw, "__code__", None), "co_names", ())))):
            raise coded("EX404", TypeError(
                f"{getattr(raw, '__qualname__', raw)}: the body uses the fixed size {used[0]}, which only a "
                f"converted body can see ({self.convert_note}). Use a module-level size instead: "
                f"class {used[0]}(Dim, size={self.fixed[used[0]].size})."
            ))
        #: The body uses sizes by name (or annotated locals): it needs this call's sizes.
        self._needs_sizes = bool(getattr(self._impl, "__expex_sizes__", 0))
        self.name: str = getattr(raw, "__qualname__", getattr(raw, "__name__", repr(raw)))
        self.in_prover = in_prover
        self.examples = dict(examples or {})
        self._sig = sym.signature(raw)
        # what inspect.signature (and so jax.jit) sees: evaluating the raw
        # annotations would fail on size arithmetic such as f32[n] or f32[T + 1]
        self.__signature__ = self._sig
        #: Where a ``key`` parameter goes in a call: its position, -1 for keyword-only, None without one.
        self._key_at = _key_position(self._sig)
        #: A random function without a ``key`` parameter: compiled calls pass its key as a loose ``key=``.
        self.loose_key = self.random and self._key_at is None

        #: Sizes defined in the body: ``H = heads``.
        self.defs = {k: Expr(v) for k, v in getattr(self._impl, "__expex_defs__", {}).items()}
        #: Leading `assert`s on sizes in the body: constraints.
        self._groups: list[list[Expr]] = []
        for group in getattr(self._impl, "__expex_where__", ()):
            try:
                self._groups.append([Expr(w, constraint=True) for w in group])
            except Exception:
                self._groups.append([])
        #: Which leading asserts are constraints (the body skips those).
        self._lifted = {i for i, g in enumerate(self._groups) if g}
        self._asserted = [e for g in self._groups for e in g]
        self.where = list(self._asserted)

        derived = self.defs

        def derive(d: Any) -> Any:
            if isinstance(d, DName) and d.name in derived:
                return DExpr(derived[d.name], d.name)
            return d

        #: Where the function was defined (for annotations written as text).
        self._localns = sym.caller_locals()
        # sizes defined in the body (H = heads) are names in the annotations
        defined = getattr(self._impl, "__expex_defs__", {})
        self._localns.update({n: typing.TypeVar(n) for n in defined})  # type: ignore[misc]  # pyright: ignore[reportGeneralTypeIssues]
        self._localns.update(self.fixed)
        sym.fixed_params(raw)  # def f[R = 6]: a default or bound that is not a size raises here
        anns = _annotations(raw, self._localns, fast=not self.fixed)
        # Annotations that could not be evaluated yet (a forward reference to the
        # class being defined, say) are retried at the first call.
        self._pending = {
            k for k, v in sym.texts(raw).items()
            if isinstance(v, str) and anns.get(k, inspect.Parameter.empty) is inspect.Parameter.empty
        }  # fmt: skip
        self._lazy = bool(self._pending)
        names = list(self._sig.parameters)
        if self._pending and not (names and names[0] in ("self", "cls")):
            # not a method, so no class sizes to wait for: report a misspelt size now
            glb = getattr(raw, "__globals__", {})
            scope = _scope(raw, self._localns)
            raw_texts = sym.texts(raw)
            for k in self._pending:
                self._unknown_in(k, raw_texts.get(k), glb, scope, names)
        #: Annotated jaxtyping's way: such annotations were often never enforced, so a
        #: call does not map over extra leading axes unless asked to (``_auto``).
        self._jaxtyping = any(jt.uses(v) for v in anns.values())
        for k, v in anns.items():
            if (bare := jt.bare_stand_in(v)) is not None:
                # `x: Int` with nothing imported: read as jaxtyping's, which needs a subscript
                what = "the result" if k == "return" else f"`{k}`"
                raise coded("EX402", TypeError(
                    f"{self.name}: the annotation of {what} uses {bare}, which is not defined, "
                    f"so it could not be checked. Import it{sym.import_hint({bare})}."
                ))
        self._derive = derive
        self.params: dict[str, Param] = {}
        for name, p in self._sig.parameters.items():
            ann = anns.get(name, inspect.Parameter.empty)
            try:
                spec = parse(ann)
            except TypeError as e:
                raise coded(code_of(e) or "EX401", TypeError(f"{self.name}: bad annotation for `{name}`: {e}")) from None
            if not spec.leafy and ann is not inspect.Parameter.empty and static_type(ann):
                # `n: int`, `mode: str`, `cfg: Config`: configuration, not data
                spec = StaticSpec(ann)
            spec = size_param(ann, raw) or spec  # `heads: H`: the argument is the size H
            if self.defs:
                spec = spec.replace_dims(derive)
            self.params[name] = Param(name, spec, p.kind, p.default)
        try:
            ret = parse(anns.get("return", inspect.Parameter.empty))
        except TypeError as e:
            raise coded(code_of(e) or "EX401", TypeError(f"{self.name}: bad return annotation: {e}")) from None
        self.ret: Spec = ret.replace_dims(derive) if self.defs else ret

        # Names in the raw signature (before derivation), for validation.
        declared: set[str] = set()
        for name in self._sig.parameters:
            parse(anns.get(name, inspect.Parameter.empty)).names(declared)
        parse(anns.get("return", inspect.Parameter.empty)).names(declared)

        self._owner: type | None = None  # set by __set_name__ when defined in a class
        self.static_names = [n for n, p in self.params.items() if isinstance(p.spec, StaticSpec)]
        #: Int parameters that set a size, `heads: H`: the parameter's name to the size's.
        self.size_params = {n: p.spec.name for n, p in self.params.items() if isinstance(p.spec, SizeSpec)}
        self._declared = declared
        self._index()

        REGISTRY.add(self)

    def _index(self) -> None:
        """Derive lookup tables from ``self.params`` (re-run if a spec changes)."""
        declared = self._declared
        self.input_names: set[str] = set()
        for prm in self.params.values():
            prm.spec.names(self.input_names)
        # Int parameters may be used by name in sizes and constraints:
        # -> f32[heads, D // heads], assert D % heads == 0
        used: set[str] = set()
        for expr in [*self.defs.values(), *self.where]:
            used |= expr.names
        # ... and so may sizes written in the annotations, f32[D // heads]
        dims: set[str] = set()

        def visit(d: Any) -> Any:
            if isinstance(d, DExpr) and d.label is None:
                used.update(d.expr.names)
            elif isinstance(d, DName):
                dims.add(d.name)
            return d

        for spec in [*(p.spec for p in self.params.values()), self.ret]:
            spec.replace_dims(visit)
        # ... and in annotated locals, h: f32[n + T]: bound for every call, so that they are checked
        local = getattr(self._impl, "__expex_local_names__", ())
        self.static_refs = [n for n in self.static_names if n in used or n in local or n in self.size_params]
        # ... and so may a method's int fields of `self`: @fn(H="heads") for self.heads
        owner = getattr(self, "_owner_cls", None)
        # (of a class that is not a dataclass, such as a Flax NNX module: its annotated attributes)
        fields = set(_struct_fields(owner) or _class_annotations(owner)) if owner is not None else set()
        self.field_refs = sorted((used - dims - set(self.static_names)) & fields)
        # a size of the signature that only a constraint mentions: `assert D == H * K` gives K
        declared = declared | {p.__name__ for p in getattr(self.raw, "__type_params__", ())}
        known = declared | set(self.defs) | set(self.static_names) | set(self.field_refs)
        first = next(iter(self.params), None)
        pending_owner = first in ("self", "cls") and not getattr(self, "_resolved", False)
        if self._asserted and not pending_owner:
            # an assert that is not about sizes after all stays an ordinary assert
            # (e.g. `assert flag == 1` on a non-int parameter): the body checks it
            bad = {i for i, g in enumerate(self._groups) if any(not e.names <= known for e in g)}
            self._lifted -= bad
            drop = [e for i in bad for e in self._groups[i]]
            self.where = [w for w in self.where if w not in drop]
            self._asserted = [e for e in self._asserted if e not in drop]
            used = set().union(*(e.names for e in [*self.defs.values(), *self.where]))
            if used:
                self.static_refs = [n for n in self.static_names if n in used or n in self.static_refs]
        unknown = used - declared - set(self.defs) - set(self.static_names) - set(self.field_refs)
        maybe_method = self._owner is None and first in ("self", "cls")
        if unknown and not (maybe_method and not getattr(self, "_resolved", False)):
            raise coded("EX402", TypeError(
                f"{self.name}: {', '.join(sorted(unknown))} used in a size or a constraint is "
                f"neither a size of the signature, nor an int parameter, nor a field of self."
            ))
        self.input_names -= set(self.static_refs) | set(self.field_refs)
        self._avail = self.input_names | set(self.static_refs) | set(self.field_refs)
        #: Equality constraints, each side as an expression: a size they leave open is solved.
        self._equalities = [(w, sides) for w in self.where if (sides := _sides(w))]
        #: Invariants of the structs among the inputs: the prover may assume them.
        self.assumed: list[Any] = []
        for prm in self.params.values():
            for e in _assumptions_of(prm.spec):
                if e.names <= self.input_names and e not in self.assumed:
                    self.assumed.append(e)
        self._check_inputs = [
            (n, p.spec) for n, p in self.params.items() if p.spec.leafy
        ]
        self._check_ret = self.ret.leafy
        #: Plain array parameters: (position or None, name, rank, is a key), for the
        #: unchecked fast path to see extra leading axes (see ``_extra_rank``).
        kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        self._ranked = [
            (i if p.kind in kinds else None, n, p.spec.core_rank, isinstance(p.spec, KeySpec))
            for i, (n, p) in enumerate(self.params.items())
            if isinstance(p.spec, (ArraySpec, KeySpec)) and p.spec.core_rank is not None and n != "self"
            and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        ]  # fmt: skip
        self._var_kinds = {
            n: p.kind
            for n, p in self.params.items()
            if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        }

    def __set_name__(self, owner: type, name: str) -> None:
        self._owner = owner
        self._lazy = True

    def _resolve_owner(self) -> None:
        """For a method: check ``self``'s annotated fields, binding the class's dims."""
        owner, self._owner = self._owner, None
        self._lazy = False
        if owner is None:
            owner = _enclosing_class(self.raw)
        self._owner_cls = owner
        if self._pending:
            scope = _scope(self.raw, self._localns, owner)
            glb = getattr(self.raw, "__globals__", {})
            for k, text in sym.texts(self.raw, as_text=bool(self.fixed)).items():
                if k not in self._pending:
                    continue
                try:
                    ann = sym.evaluate(text, glb, scope, self.params)
                    spec = parse(ann)
                    self._jaxtyping = self._jaxtyping or jt.uses(ann)
                except Exception:
                    self._unknown_in(k, text, glb, scope, self.params)
                    continue
                spec.names(self._declared)
                if self.defs:
                    spec = spec.replace_dims(self._derive)
                if k == "return":
                    self.ret = spec
                elif k in self.params:
                    self.params[k].spec = spec
            self._pending = set()
        first = next(iter(self.params.values()), None)
        if (
            owner is not None
            and first is not None
            and first.name == "self"
            and isinstance(first.spec, OpaqueSpec)
            and first.spec.ann is inspect.Parameter.empty
        ):
            spec = parse_owner(owner)
            if spec.leafy:
                first.spec = spec
                spec.names(self._declared)
        self._resolved = True
        self._index()

    # ------------------------------------------------------------------ call

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        __tracebackhide__ = True
        args, kwargs = keys.own(self, args, kwargs)  # type: ignore[assignment]
        if not self._inout:
            return self._call(args, kwargs)
        taken = flow._EDITS.get() == "accept"
        token = flow._EDITS.set(None)
        try:
            out = self._call(args, kwargs)
        finally:
            flow._EDITS.reset(token)
        return out if taken else _settled(out)

    def _body(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        __tracebackhide__ = True
        if not self._inout:
            return self._impl(*args, **kwargs)
        token = flow._EDITS.set("raw")  # hand the edited parameters back: `__call__` passes them on or drops them
        try:
            return self._impl(*args, **kwargs)
        finally:
            flow._EDITS.reset(token)

    def _call(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        __tracebackhide__ = True
        if (config.jit if self.jit is None else self.jit) and CALL_HOOK.get() is None and not _traced(args, kwargs):
            if self._jitted is None or self._jitted.owner() is not self:  # absent, or copied with the Fn
                from .decorators import JitCalls

                self._jitted = JitCalls(self)
            return self._jitted(args, kwargs)
        return self._direct(args, kwargs)

    def _direct(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        __tracebackhide__ = True
        key = None
        if self.loose_key and "key" in kwargs:
            kwargs = dict(kwargs)
            key = kwargs.pop("key")
        return self._run(args, kwargs, key=key)

    def _run(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        env: Env | None = None,
        force: bool = False,
        key: Any = None,
    ) -> Any:
        __tracebackhide__ = True
        if config.compute_dtype is not None and self.compute_dtype is None:  # mixed precision, globally
            from .precision import under_config

            self = under_config(self)
        own = lowering.enter(self.passes) if self.passes is not None else None  # @expex.fn(passes=...)
        try:
            try:
                if self.random:
                    if key is None and "key" in self.params:
                        key = self._own_key(args, kwargs)
                    if not isinstance(key, _BatchTracer) and any(
                        isinstance(x, _BatchTracer) for x in jax.tree.leaves((args, kwargs))
                    ):
                        raise coded("EX223", StageError(
                            f"{self.name}() is being mapped with jax.vmap, but its random key is "
                            f"shared by the whole batch: every element would draw the same numbers.\n"
                            f"    - use {self.name}.vectorize(...), which gives each element its own key\n"
                            f"    - or split a key yourself and pass the keys: {self.name}(..., key=keys)"
                        ))
                    if key is None:
                        key = keys.fresh(f"{self.name}()")
                    with keys.child(key):
                        return self._run_checked(args, kwargs, env, force)
                return self._run_checked(args, kwargs, env, force)
            except batching.Rebatch:
                # the arguments have extra leading axes: map over them (a key is split per element)
                if key is not None and self.loose_key:
                    kwargs = {**kwargs, "key": key}
                return batching.vectorize(self, args, kwargs, auto=True)
        finally:
            if own is not None:
                lowering.leave(own)

    def _auto(self) -> bool | str:
        """Whether calls map over extra leading axes by themselves (``"warn"``: yes, with a warning)."""
        if self.auto_vectorize is not None:
            return self.auto_vectorize
        if self._jaxtyping and not Config._vectorize_set:
            return False
        return config.vectorize

    def _extra_rank(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        """Unchecked calls: whether a plain array parameter has more axes than declared."""
        for i, name, rank, is_key in self._ranked:
            v = args[i] if i is not None and i < len(args) else kwargs.get(name)
            shape = KeySpec.batch_shape(v) if is_key else getattr(v, "shape", None)
            if shape is not None and len(shape) > rank:
                return True
        return False

    def _wants_batch(self, args: tuple[Any, ...], kwargs: dict[str, Any], force: bool) -> bool:
        """Whether the argument check would ask to map over extra leading axes."""
        if not self._auto():
            return False
        if not force and not config.checked and not self._needs_sizes:
            return bool(self._ranked) and self._extra_rank(args, kwargs)
        if self._lazy:
            self._resolve_owner()
        try:
            self._match_args(self._sig.bind(*args, **kwargs).arguments, Env())
        except Mismatch as m:
            return batching.extra_axes(self, m)
        except Exception:
            return False
        return False

    def _unknown_in(
        self, where: str, text: Any, glb: dict[str, Any], scope: dict[str, Any], params: Any
    ) -> None:
        """Raise if an array annotation names something undefined (a misspelt size, say)."""
        if not isinstance(text, str):
            return
        from .annotations.expr import ExprError

        try:
            value, missing = sym.unknown_names(text, glb, scope, params)
            leafy = parse(value).leafy
        except ExprError:
            raise  # size arithmetic that is not supported (T / 2, T ** 2): say so, don't skip the check
        except Exception:
            missing, leafy = set(), False
        # `f32[T]` without `f32` imported, `f32[*B]` without `B` declared: array
        # annotations all the same, not ones to skip like a TYPE_CHECKING-only class
        if not leafy and (names := sym.dropped(text, glb, scope, params)):
            what = "the result" if where == "return" else f"`{where}`"
            raise coded("EX402", TypeError(
                f"{self.name}: the annotation of {what} ({text}) uses "
                f"{', '.join(sorted(names))}, which is not defined, so it could not be "
                f"checked. " + (
                    f"Import it{sym.import_hint(names)}." if names & sym.ANNOTATION_NAMES or any(sym.DTYPE_LIKE.fullmatch(n) for n in names)
                    else "Sizes are type parameters (def f[*B, T](...)), int parameters, or fields of self."
                )
            ))
        if missing and leafy:
            what = "the result" if where == "return" else f"`{where}`"
            raise coded("EX402", TypeError(
                f"{self.name}: the annotation of {what} ({text}) uses "
                f"{', '.join(sorted(missing))}, which is not defined. Sizes are type "
                f"parameters (def f[T, D](...)), int parameters, or fields of self."
            ))

    def _own_key(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """For a random function with its own ``key`` parameter: derive the implicit keys from it."""
        try:
            k = self._sig.bind(*args, **kwargs).arguments.get("key")
        except TypeError:
            return None
        if k is None:
            return None
        return jax.random.fold_in(stream.typed(k), 0x7478)

    def _run_checked(
        self, args: tuple[Any, ...], kwargs: dict[str, Any], env: Env | None, force: bool
    ) -> Any:
        __tracebackhide__ = True
        if (hook := CALL_HOOK.get()) is not None:
            if self._wants_batch(args, kwargs, force):
                raise batching.Rebatch
            return hook(self, args, kwargs, lambda a, k: self._checked(a, k, env, force))
        return self._checked(args, kwargs, env, force)

    def _checked(
        self, args: tuple[Any, ...], kwargs: dict[str, Any], env: Env | None, force: bool
    ) -> Any:
        __tracebackhide__ = True
        if not force and not config.checked and not self._needs_sizes:
            if self._ranked and self._auto() and self._extra_rank(args, kwargs):
                raise batching.Rebatch
            out = self._body(args, kwargs)
            return flow.unstack(out) if self.converted else out
        if self._lazy:
            self._resolve_owner()
        if env is None:
            env = Env()
        try:
            bound = self._sig.bind(*args, **kwargs).arguments
        except TypeError:
            return self._body(args, kwargs)  # let Python raise its own error
        try:
            self._match_args(bound, env)
        except Mismatch as m:
            if self._auto() and batching.extra_axes(self, m):
                raise batching.Rebatch from None
            err = messages.error(self, m, "argument", env)
            setattr(err, "_expex_arguments", (self, m.path))  # for a mapped call to say it was mapped
            raise err from None
        if self.where:
            self._solve_where(env)
            self._check_where(env, final=False)
        # Objects this call creates are its own: updating them in place is fine
        # even when the call itself sits inside a traced branch of the caller.
        depth, flow._STAGE.depth = flow._STAGE.depth, 0
        try:
            ops.CALLS.stack.append((env, self))  # for checked locals, axis names, expex.size
            try:
                out = self._body(args, kwargs)
            finally:
                ops.CALLS.stack.pop()
        except Exception as e:
            flow._STAGE.depth = depth
            if config.notes and not getattr(e, "_expex_local", None) is self:
                messages.annotate(self, e, bound, env)
            if isinstance(e, ShapeError) and not ops.CALLS.stack and CALL_HOOK.get() is None:
                show.attach(self, e, args, kwargs)  # the outermost call: e.diagram, built only if used
            raise
        flow._STAGE.depth = depth
        if self.converted:
            out = flow.unstack(out)  # lists collected by a staged loop
        res = out.result if type(out) is flow.Edited else out
        if self._check_ret and not (self._returns_self and res is not None):
            try:
                self.ret.match(res.result if type(res) is flow.Updated else res, "return", env)
                if env.deferred:
                    resolve(env)
            except Mismatch as m:
                raise messages.error(self, m, "return", env) from None
            if self.where:
                self._check_where(env, final=True)
        return out

    def _match_args(self, bound: dict[str, Any], env: Env) -> None:
        """Bind this call's sizes in ``env`` and match the arguments (raises ``Mismatch``)."""
        for name in self.static_refs:
            v = bound[name] if name in bound else self.params[name].default
            v = _concrete_int(v)
            if isinstance(v, Tracer):
                raise coded("EX202", StageError(
                    f"{self.name}(): `{name}` sets a size, so it must be known when the "
                    f"function is traced, but it is traced. Under jax.jit, mark it static: "
                    f"jax.jit(f, static_argnames=\"{name}\")."
                ))
            size = self.size_params.get(name, name)
            if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                env.dims[size] = int(v)
                env.origin[size] = f"the argument `{name}`"
            elif jax.export.is_symbolic_dim(v):  # a size passed on under the prover: `self.empty(T)`
                env.dims[size] = v
                env.origin[size] = f"the argument `{name}`"
        if self.field_refs:
            obj = bound.get(next(iter(self.params)))
            for name in self.field_refs:
                v = _concrete_int(getattr(obj, name, None))
                if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                    env.dims[name] = int(v)
                    env.origin[name] = f"`self.{name}`"
        for name, spec in self._check_inputs:
            if name in bound:
                kind = self._var_kinds.get(name)
                if kind is None:
                    spec.match(bound[name], name, env)
                elif kind is inspect.Parameter.VAR_POSITIONAL:
                    for i, v in enumerate(bound[name]):
                        spec.match(v, f"{name}[{i}]", env)
                else:
                    for k, v in bound[name].items():
                        spec.match(v, k, env)
        if env.deferred:
            resolve(env)

    def _solve_where(self, env: Env) -> None:
        """Bind the one size an equality still leaves open: `assert D == H * K` gives K."""
        for w, sides in self._equalities:
            unbound = [n for n in w.names if n not in env.dims]
            if len(unbound) != 1:
                continue
            name = unbound[0]
            for side, other in sides:
                if name not in side.names or name in other.names:
                    continue
                try:
                    target = other(env.dims)
                except Exception:
                    continue
                solve = _solve_symbolic if is_symbolic(target) else _solve
                solved = solve(side, name, target, env.dims)
                if solved is None and not is_symbolic(target) and _linear(side, name, env.dims):
                    binds = ", ".join(f"{n}={env.dims[n]}" for n in sorted(w.names - {name}))
                    raise coded("EX104", ShapeError(
                        f"{self.name}(): no size of {name} makes the constraint `{w}` hold ({binds}).\n\n"
                        f"    {self.signature}\n    defined at {self.location}"
                    ))
                if solved is not None:
                    env.dims[name] = solved
                    env.origin[name] = f"the constraint `{w}`"
                break

    def _check_where(self, env: Env, final: bool) -> None:
        for w in self.where:
            if not w.names <= env.dims.keys():
                continue
            if final == (w.names <= self._avail):
                continue  # input-only constraints are checked before the call
            try:
                ok = bool(w(env.dims))
            except Exception:
                continue  # inconclusive for symbolic sizes
            if not ok and any(is_symbolic(env.dims[n]) for n in w.names):
                continue  # cannot be refuted for symbolic sizes
            if not ok:
                binds = ", ".join(f"{n}={env.dims[n]}" for n in sorted(w.names))
                raise coded("EX104", ShapeError(
                    f"{self.name}(): constraint `{w}` is violated ({binds})." + messages.verbose(self)
                ))

    # ---------------------------------------------------------------- errors

    @property
    def signature(self) -> str:
        """The signature as expex understands it."""
        if self._lazy:
            self._resolve_owner()
        tps = getattr(self.raw, "__type_params__", ())
        head = getattr(self.raw, "__name__", self.name)
        if tps:
            head += "[" + ", ".join(sym.param_head(t) for t in tps) + "]"  # B, *B, R = 6
        parts = []
        for n, p in self.params.items():
            star = {inspect.Parameter.VAR_POSITIONAL: "*", inspect.Parameter.VAR_KEYWORD: "**"}.get(p.kind, "")
            parts.append(f"{star}{n}: {p.spec}" if p.spec.leafy or not isinstance(p.spec, OpaqueSpec) else f"{star}{n}")
        s = f"{head}({', '.join(parts)})"
        if self.ret.leafy:
            s += f" -> {self.ret}"
        return s

    @property
    def __globals__(self) -> dict[str, Any]:
        """The function's module globals: decorators that read them (jaxtyping's ``@jaxtyped``) accept an ``Fn``."""
        return getattr(self.raw, "__globals__", {})

    @property
    def location(self) -> str:
        try:
            code = self.raw.__code__  # type: ignore[attr-defined]
            return f"{code.co_filename}:{code.co_firstlineno}"
        except AttributeError:
            return "<unknown>"

    def _local_spec(self, name: str, text: str) -> Spec | None:
        """The spec of the annotated local ``name: <text> = ...`` that Python could not evaluate."""
        from .annotations.expr import ExprError

        glb = getattr(self.raw, "__globals__", {})
        owner = getattr(self, "_owner_cls", None) or _enclosing_class(self.raw)  # a method: the class's sizes
        scope = {**_scope(self.raw, self._localns, owner), **{k: typing.TypeVar(k) for k in self.defs}}  # type: ignore[misc]  # pyright: ignore[reportGeneralTypeIssues]
        try:
            spec = parse(sym.evaluate(text, glb, scope, list(self.params)))
        except ExprError:
            raise
        except Exception:
            spec = None
        if spec is not None and spec.leafy:
            return spec.replace_dims(self._derive) if self.defs else spec
        if names := sym.dropped(text, glb, scope, list(self.params)):
            raise coded("EX402", TypeError(
                f"{self.name}: the annotation of the local variable `{name}` ({text}) uses "
                f"{', '.join(sorted(names))}, which is not defined, so it could not be checked."
            ))
        return None

    def _check_local(self, spec: Spec, value: Any, name: str, site: str, env: Env) -> None:
        """Match an annotated local variable against this call's dimensions."""
        __tracebackhide__ = True
        try:
            spec.match(value, name, env)
            if env.deferred:
                resolve(env)
        except Mismatch as m:
            e = messages.error(self, m, "local", env, site)
            setattr(e, "_expex_local", self)
            raise e from None


    # ------------------------------------------------------------------ vectorize

    def vectorize(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Call the function with extra leading batch axes on any array argument."""
        __tracebackhide__ = True
        args, kwargs = keys.own(self, args, kwargs)  # type: ignore[assignment]
        if self.passes is not None:
            with lowering.scope(self.passes):
                return _settled(batching.vectorize(self, args, kwargs))
        return _settled(batching.vectorize(self, args, kwargs))

    def _walk(self, arguments: Any, visit: Callable[[Spec, Any, str], Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, v in arguments.items():
            spec = self.params[name].spec
            kind = self._var_kinds.get(name)
            if kind is None:
                out[name] = spec.walk(v, name, visit)
            elif kind is inspect.Parameter.VAR_POSITIONAL:
                out[name] = tuple(spec.walk(x, f"{name}[{i}]", visit) for i, x in enumerate(v))
            else:
                out[name] = {k: spec.walk(x, k, visit) for k, x in v.items()}
        return out

    # ------------------------------------------------------------------ source

    @property
    def converted_source(self) -> str:
        """The control-flow-converted source, for inspection."""
        from .staging.convert import source

        return source(self.raw)

    # ------------------------------------------------------------------ misc

    @overload
    def __get__(self, obj: None, cls: Any = None) -> "Fn[P, R]": ...
    @overload
    def __get__(self: "Fn[Concatenate[S, Q], R]", obj: S, cls: Any = None) -> "BoundFn[Q, R]": ...
    def __get__(self, obj: Any, cls: Any = None) -> Any:
        if obj is None:
            return self
        return BoundFn(self, obj)

    def __reduce_ex__(self, protocol: typing.SupportsIndex, /) -> str | tuple[Any, ...]:
        """Pickled by name, as a function is, when the name leads back to this object."""
        found: Any = sys.modules.get(getattr(self.raw, "__module__", ""))
        for part in self.name.split("."):
            found = getattr(found, part, None)
        return self.name if found is self else super().__reduce_ex__(protocol)

    def __copy__(self) -> "Fn[P, R]":
        """A separate ``Fn`` of the same function, whose options can change apart."""
        out = object.__new__(type(self))
        vars(out).update(vars(self))
        return out

    def __repr__(self) -> str:
        return f"<fn {self.signature}>"


class BoundFn(Generic[P, R]):
    """An ``@fn`` method bound to an instance."""

    __slots__ = ("fn", "obj", "__weakref__")

    def __init__(self, fn: Fn[Any, R], obj: Any):
        self.fn = fn
        self.obj = obj

    @property
    def __wrapped__(self) -> Any:
        return self.fn.raw.__get__(self.obj)  # type: ignore[attr-defined]

    @property
    def __signature__(self) -> inspect.Signature:
        return self.fn._sig.replace(parameters=list(self.fn._sig.parameters.values())[1:])

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        __tracebackhide__ = True
        return self.fn(self.obj, *args, **kwargs)

    def vectorize(self, *args: P.args, **kwargs: P.kwargs) -> R:
        __tracebackhide__ = True
        return self.fn.vectorize(self.obj, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.fn, name)

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickled as the instance and the method's name when that leads back here, else as its two parts."""
        method = self.fn.name.rpartition(".")[2]
        if getattr(type(self.obj), method, None) is self.fn:
            return getattr, (self.obj, method)
        return BoundFn, (self.fn, self.obj)

    def __repr__(self) -> str:
        return f"<bound {self.fn!r} of {type(self.obj).__name__}>"


# A pytree, as Equinox's bound methods are: `eqx.filter_jit(model.f)` traces the instance's
# arrays instead of freezing them in as constants, and `filter_grad` reaches them.
jax.tree_util.register_pytree_node(BoundFn, lambda b: ((b.obj,), b.fn), lambda fn, ch: BoundFn(fn, ch[0]))


class BoundCompiled(functools.partial):  # type: ignore[type-arg]
    """A compiled method bound to an instance: called as directly as ``jax.jit``'s own, ``.vectorize`` bound too."""

    @property
    def __func__(self) -> Any:
        return self.func

    @property
    def __self__(self) -> Any:
        return self.args[0]

    def vectorize(self, *args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        return getattr(self.func, "vectorize")(self.args[0], *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.func, name)


def static_argnames(g: Any) -> list[str]:
    """The parameters ``jax.jit`` must treat as static: plain Python types and ``Static[...]``, not float/complex."""
    return [
        n for n, p in g.params.items()
        if isinstance(p.spec, StaticSpec) and (p.spec.explicit or p.spec.inner not in (float, complex))
    ]  # fmt: skip


def unwrap(f: Any) -> Any:
    """The ``Fn`` (or ``BoundFn``) under wrappers such as ``jax.jit``, else ``f`` itself."""
    if isinstance(f, (types.MethodType, BoundCompiled)):  # e.g. a jitted method, bound to an instance
        inner = unwrap(f.__func__)
        return inner.__get__(f.__self__) if isinstance(inner, Fn) else f
    g = f
    for _ in range(16):
        if isinstance(g, (Fn, BoundFn)):
            return g
        g = getattr(g, "__wrapped__", None)
        if g is None:
            break
    return f


def _sides(w: Expr) -> list[tuple[Expr, Expr]]:
    """Both readings of an equality, `D == H * K`: (the side to solve, the side that gives its value)."""
    t = w._tree
    if not (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)):
        return []
    a, b = Expr(ast.unparse(t.left)), Expr(ast.unparse(t.comparators[0]))
    return [(a, b), (b, a)]


def _linear(expr: Expr, name: str, dims: dict[str, Any]) -> bool:
    try:
        f0, f1, f2 = (expr({**dims, name: i}) for i in range(3))
        return bool(f2 - f1 == f1 - f0 != 0)
    except Exception:
        return False


def _concrete_int(v: Any) -> Any:
    """A concrete 0-d integer array as a Python int; anything else unchanged."""
    if not isinstance(v, Tracer) and getattr(v, "shape", None) == () and hasattr(v, "dtype"):
        if np.dtype(v.dtype).kind in "iu":
            return int(v)
    return v
