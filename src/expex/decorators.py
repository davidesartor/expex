"""``@expex.fn`` and its options.

``fn`` makes an :class:`~expex.function.Fn`. ``vectorize`` and ``random`` are
flags the ``Fn`` reads on every call, ``compute`` wraps its body
(``precision.py``); ``remat`` and ``jit`` wrap it, in that order, in
``jax.checkpoint`` and ``jax.jit`` with the static arguments read from the
signature (:func:`wrap`, which ``f.vectorize`` goes through too, and
``expex.shard`` reuses). ``jit=True, donate="auto"`` donates what each call site
reassigns (:class:`_AutoDonate`).
"""

import ast
import functools
import inspect
import linecache
import sys
from typing import Any, Callable, overload

import jax

from . import batching, keys, precision
from .annotations.errors import coded
from .function import REGISTRY, BoundCompiled, Fn, P, R, static_argnames


@overload
def fn(f: Callable[P, R], /) -> Fn[P, R]: ...
@overload
def fn(
    *,
    jit: bool = False,
    vectorize: bool | None = None,
    random: bool = False,
    remat: Any = False,
    donate: str | tuple[str, ...] = (),
    examples: dict[str, Any] | None = None,
    prove: bool = True,
    convert: bool = True,
    compute: Any = None,
    **moved: Any,
) -> Callable[[Callable[P, R]], Fn[P, R]]: ...
def fn(
    f: Any = None,
    /,
    *,
    jit: bool = False,
    vectorize: bool | None = None,
    random: bool = False,
    remat: Any = False,
    donate: str | tuple[str, ...] = (),
    examples: dict[str, Any] | None = None,
    prove: bool = True,
    convert: bool = True,
    compute: Any = None,
    **moved: Any,
) -> Any:
    """Make a function's shape annotations real.

    ::

        @expex.fn
        def split_heads[T, D](x: f32[T, D], heads: int) -> f32[heads, T, D // heads]:
            assert D % heads == 0
            return x.reshape(T, heads, D // heads).transpose(1, 0, 2)

    Arguments and the result are checked on every call (once per trace under
    ``jax.jit``), the prover checks the shapes for all sizes, and plain
    ``if`` / ``while`` / ``for`` work on traced values. Sizes can be computed in
    the annotations from other sizes, int parameters and fields of ``self``.
    ``assert``s on sizes at the top of the body are constraints: checked before
    the body runs, and assumed by the prover.

    ``jit``
        Compile with ``jax.jit``. Parameters annotated with plain Python types
        (``int``, ``bool``, ``str``, tuples, callables, enums, ...) and
        ``Static[...]`` are static; arrays and ``float`` / ``complex`` numbers are
        traced, so a new learning rate does not recompile.
    ``vectorize``
        Whether a call whose arguments have extra leading axes (beyond their
        annotations) maps over them, as ``f.vectorize(...)`` does. On by default
        (``expex.config.vectorize``), except for jaxtyping-annotated functions,
        which map only with ``True`` or an explicitly set ``expex.config.vectorize``;
        ``False`` makes such a call a ``ShapeError``.
    ``random``
        An implicit PRNG key: ``expex.key()`` inside is fresh on every call,
        drawn from the global key (``expex.seed``) or the enclosing
        ``with expex.seed(key):`` block. ``key=`` chooses it, and is needed under
        plain ``jax.jit``; with ``jit=True`` a fresh key is drawn outside the
        compiled code on every call. Under ``f.vectorize`` (or a mapped call)
        each element gets its own key.
    ``remat``
        Gradient checkpointing (``jax.checkpoint``, static arguments as for
        ``jit``): ``True``, or a policy (``"dots"``, ``"dots_no_batch"``,
        ``"everything"``, ``"nothing"`` or a ``jax.checkpoint_policies`` one).
    ``donate``
        With ``jit``: parameters whose buffers the call may reuse, e.g. the
        state of a training step. ``"auto"`` donates what each call site
        reassigns: ``state = step(state, batch)`` donates ``state``.
    ``examples``
        Values the prover should try for parameters it cannot guess,
        as ``{"name": [value, ...]}``.
    ``prove``
        ``False`` leaves the function out of ``expex.prove`` and ``pytest --expex``.
    ``convert``
        ``False`` keeps Python control flow as it is (no rewriting).
    ``compute``
        Mixed precision: a float dtype (``jnp.bfloat16``) the body computes in.
        Float arguments, struct fields included, are cast to it after they are
        checked; float results are cast back to the dtype their annotation
        declares, so annotations keep meaning the storage dtype. Integer and
        bool arrays and keys are left alone. Overrides the struct's setting
        (``@expex.struct(compute=...)``) and ``expex.config.compute``.

    With ``jit`` or ``remat`` the result is the wrapped function, whose
    ``__wrapped__`` is the ``Fn`` and whose ``.vectorize`` is wrapped alike.
    ``expex.explain(f)`` shows the options in effect. JAX's own
    transformations work on the result too.
    """
    hints = {
        "checked": "use `with expex.config(checked=False):`",
        "lift": "the option is now called vectorize=True",
        "where": "write the constraint as an `assert` at the top of the body: assert T >= 2",
    }
    for k, v in moved.items():
        hint = hints.get(
            k, f"write the size in the annotation instead, e.g. -> f32[{v}] in place of {k}"
        )
        raise coded("EX801", TypeError(f"@expex.fn got {k}={v!r}: {hint}."))
    if donate and not jit:
        raise coded("EX801", TypeError("@expex.fn(donate=...) only applies with jit=True"))
    if isinstance(remat, str) and remat not in _POLICIES:
        raise coded("EX801", ValueError(f"remat must be True, a JAX policy or one of {sorted(_POLICIES)}, not {remat!r}"))

    def make(raw: Callable[..., Any]) -> Any:
        flags: dict[str, bool | None] = {}
        own = compute
        if isinstance(raw, Fn):  # @fn(...) over @fn: a new Fn with the options of both
            flags = {"random": raw.random, "auto_vectorize": raw.auto_vectorize}
            own = raw.compute if own is None else own
            REGISTRY.discard(raw)
            raw = raw.raw
        elif (random or vectorize) and hasattr(raw, "__wrapped__"):
            option = "random=True" if random else "vectorize=True"
            raise coded("EX802", TypeError(
                f"@expex.fn({option}) must go under @jax.jit / @jax.checkpoint (inside it would be "
                f"compiled once and repeat): put @expex.fn directly on the function, with "
                f"jit=True or remat=..., which handle random functions."
            ))
        out = Fn(raw, prove=prove, convert=convert, examples=examples)
        vars(out).update(flags)
        if own is not None:
            precision.install(out, own)
        if random:
            out.random = True
        if vectorize is not None:
            out.auto_vectorize = vectorize
        if not (jit or remat):
            return out
        out.jit, out.remat, out.donate = jit, remat, donate
        return wrap(out, jit=jit, remat=remat, donate=donate)

    if f is not None:
        return make(f)
    return make


def wrap(g: Fn[Any, Any], *, jit: bool, remat: Any = False, donate: str | tuple[str, ...] = ()) -> Any:
    """``g`` (and ``g.vectorize``) in ``jax.checkpoint`` and ``jax.jit``, with the static arguments of the signature.

    The result's ``.vectorize`` is ``g.vectorize`` wrapped the same way (never
    donated). A random ``g`` gets a fresh key per call, drawn outside the
    wrappers (``keys.draw``), unless ``key=`` is given.
    """
    static = tuple(static_argnames(g))
    call: Any = g
    vec: Any = batching.mapped(g)
    if remat:
        policy = None if remat is True else _POLICIES.get(remat, remat) if isinstance(remat, str) else remat
        call, vec = _remat(call, g, static, policy), _remat(vec, g, static, policy)
    if jit:
        if donate == "auto":
            call = _AutoDonate(call, g, static)
        else:
            names = (donate,) if isinstance(donate, str) else tuple(donate)
            call = jax.jit(call, static_argnames=static, donate_argnames=names)
        vec = jax.jit(vec, static_argnames=static)
    if g.random:
        call, vec = _fresh_key(call, g), _fresh_key(vec, g)
    call.vectorize = vec
    return call


def _fresh_key(compiled: Any, g: Fn[Any, Any]) -> Any:
    """A wrapped random function that draws a fresh key outside the wrappers, unless given one."""

    @functools.wraps(compiled)
    def call(*args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        return compiled(*args, **keys.draw(g, kwargs))

    return call


class CompiledMethod:
    """A wrapped method of a struct: ``model.step(...)`` and ``model.step.vectorize(...)`` bound alike."""

    def __init__(self, compiled: Any):
        self.compiled = self.__wrapped__ = compiled
        self.__doc__ = compiled.__doc__

    def __get__(self, obj: Any, cls: Any = None) -> Any:
        return self.compiled if obj is None else BoundCompiled(self.compiled, obj)


_POLICIES = {
    "nothing": jax.checkpoint_policies.nothing_saveable,
    "everything": jax.checkpoint_policies.everything_saveable,
    "dots": jax.checkpoint_policies.dots_saveable,
    "dots_no_batch": jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
}


def _remat(f: Any, g: Fn[Any, Any], static: tuple[str, ...], policy: Any) -> Any:
    """``jax.checkpoint`` of ``f`` (with ``g``'s signature), its static arguments kept as Python values."""
    sig = g._sig
    loose_key = g.random and "key" not in g.params

    @functools.wraps(f)
    def call(*args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        extra = {"key": kwargs.pop("key")} if loose_key and "key" in kwargs else {}
        ba = sig.bind(*args, **kwargs)
        fixed = {n: v for n, v in ba.arguments.items() if n in static}
        dyn = {n: v for n, v in ba.arguments.items() if n not in static}

        def body(dyn: dict[str, Any], extra: dict[str, Any]) -> Any:
            b = inspect.BoundArguments(sig, {n: fixed[n] if n in fixed else dyn[n] for n in ba.arguments})  # type: ignore[arg-type]
            return f(*b.args, **b.kwargs, **extra)

        return jax.checkpoint(body, policy=policy)(dyn, extra)

    call.__signature__ = sig  # type: ignore[attr-defined]
    return call


class _Probe:
    def __call__(self, *args: Any, **kwargs: Any) -> int:
        return sys.getrefcount(args[0] if args else kwargs["a"])


def _held_once() -> tuple[int, int, int]:
    """Reference counts of an argument nothing else holds, seen from ``_AutoDonate.__call__``.

    Measured the same way (a call to an instance, the argument held by one
    local variable), since the count depends on how the interpreter passes
    arguments: (positional, positional when keywords are given too, keyword).
    """
    value, probe = object(), _Probe()
    return probe(value), probe(value, k=1), probe(a=value)


class _AutoDonate:
    """``jax.jit`` that donates the arguments a call site reassigns: ``state = step(state, x)``.

    The calling line is read once per call site (from the source, through the
    frame's instruction position). An argument passed as a name that the same
    statement assigns to is donated, unless something else also holds it (its
    reference count says so). Arrays inside it that are held elsewhere are not
    detected; reusing a donated array afterwards raises JAX's "deleted" error.
    """

    def __init__(self, f: Any, g: Any, static: tuple[str, ...]):
        self.f, self.static = f, static
        self.names = [n for n in g._sig.parameters]
        self.compiled: dict[tuple[str, ...], Any] = {}
        self.plain = self._variant(())
        self.sites: dict[tuple[Any, int], Any] = {}  # call site -> its plan (see _plan)
        self.base = _held_once()
        functools.update_wrapper(self, f)

    def _variant(self, donate: tuple[str, ...]) -> Any:
        if donate not in self.compiled:
            self.compiled[donate] = jax.jit(self.f, static_argnames=self.static, donate_argnames=donate)
        return self.compiled[donate]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        __tracebackhide__ = True
        frame: Any = sys._getframe(1)
        while frame.f_globals.get("__name__", "").startswith("expex"):
            frame = frame.f_back  # through expex's own wrappers, to the user's call
        plan = self.sites.get((frame.f_code, frame.f_lasti), _UNSEEN)
        if plan is _UNSEEN:
            plan = self.sites[(frame.f_code, frame.f_lasti)] = self._plan(frame)
        if plan is None:  # this call site reassigns none of the arguments
            return self.plain(*args, **kwargs)
        positions, keywords, extra = plan
        plain, mixed, by_name = self.base
        base = (mixed if kwargs else plain) + extra
        donate = tuple(
            [n for i, n in positions if i < len(args) and sys.getrefcount(args[i]) <= base]
            + [k for k in keywords if k in kwargs and sys.getrefcount(kwargs[k]) <= by_name + extra]
        )
        return (self.compiled.get(donate) or self._variant(donate))(*args, **kwargs)

    def _plan(self, frame: Any) -> Any:
        """For a call site: the arguments it may donate (by position and keyword), or None."""
        positions, keywords = _reassigned(frame)
        named = tuple(
            (i, self.names[i]) for i in positions
            if i < len(self.names) and self.names[i] not in self.static
        )  # fmt: skip
        keywords = tuple(k for k in keywords if k in self.names and k not in self.static)
        if not named and not keywords:
            return None
        # module-level code reads its variables as globals, which holds one more reference
        return named, keywords, 0 if frame.f_code.co_flags & inspect.CO_OPTIMIZED else 1


_UNSEEN = object()
_SOURCES: dict[str, Any] = {}


def _reassigned(frame: Any) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Which arguments of the call running in ``frame`` its statement assigns back to."""
    code = frame.f_code
    try:
        line, _, col, _ = list(code.co_positions())[frame.f_lasti // 2]
        name = code.co_filename
        if name not in _SOURCES:
            _SOURCES[name] = ast.parse("".join(linecache.getlines(name)))
        tree = _SOURCES[name]
    except Exception:
        return (), ()
    for stmt in ast.walk(tree):
        if not isinstance(stmt, ast.Assign) or not (stmt.lineno <= (line or 0) <= (stmt.end_lineno or 0)):
            continue
        call = next(
            (n for n in ast.walk(stmt.value) if isinstance(n, ast.Call) and n.lineno == line and n.col_offset == col),
            None,
        )
        if call is None:
            continue
        targets = {n.id for t in stmt.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        positions = tuple(i for i, a in enumerate(call.args) if isinstance(a, ast.Name) and a.id in targets)
        keywords = tuple(
            k.arg for k in call.keywords if k.arg and isinstance(k.value, ast.Name) and k.value.id in targets
        )
        return positions, keywords
    return (), ()
