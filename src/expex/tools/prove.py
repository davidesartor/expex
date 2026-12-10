"""The prover: check a function's declared shapes for *all* sizes."""

import ast
import importlib
import itertools
import linecache
import math
import os
import pkgutil
import random
import re
import sys
import types
from dataclasses import dataclass, field
from typing import Any, Iterable, overload

import jax
from jax import export

from ..core.annotations.dims import TRACED_AS, fmt_dim, user_sizes
from ..core.annotations.errors import ShapeError, StageError, code_of, coded, see
from ..core.annotations.expr import Expr
from ..core.annotations.spec import Unsynthesizable
from ..core.annotations.dims import _solve
from ..core.function import REGISTRY, BoundFn, Fn, _linear, _sides, unwrap
from . import trace
from .trace import PRIMES, iter_eqns, source_of

PROVED = "proved"
SPOT = "spot-checked"
FAILED = "failed"
ERROR = "error"
UNCHECKED = "unchecked"

_RANK = {PROVED: 0, SPOT: 1, UNCHECKED: 2, ERROR: 3, FAILED: 4}
_MAX_CASES = 24


@dataclass
class Report:
    """Outcome of proving one function."""

    fn: Fn[Any, Any]
    status: str
    detail: str = ""
    cases: int = 0
    notes: list[str] = field(default_factory=list)
    #: The code of what went wrong (``EX102``, ``EX702``), the section of ``docs/errors.md`` on it.
    code: str | None = None
    #: Sizes that were numbers in the proof, with the values tried: ``{"H": (2,)}`` for ``heads: H = 2``.
    specialised: dict[str, tuple[int, ...]] = field(default_factory=dict)
    #: Why the function does not hold when every size is 0 ("" if it does, or its asserts exclude that).
    empty: str = ""

    @property
    def verdict(self) -> str:
        """The status and what it covers: ``proved for all sizes >= 1, with H=2 (3 cases)``."""
        if self.status != PROVED:
            return self.status
        out = "proved for all sizes" + (" >= 1" if self.empty else "")
        if self.specialised:
            out += ", with " + ", ".join(f"{k}={' or '.join(map(str, v))}" for k, v in self.specialised.items())
        return out + (f" ({self.cases} cases)" if self.cases > 1 else "")

    @property
    def ok(self) -> bool:
        """True if nothing is wrong (proved or spot-checked)."""
        return self.status in (PROVED, SPOT)

    @property
    def name(self) -> str:
        mod = getattr(self.fn.raw, "__module__", None)
        return f"{mod}.{self.fn.name}" if mod else self.fn.name

    def _repr_html_(self) -> str:
        from .display import reports_html

        return reports_html([self])

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:
        p.text(str(self))

    def raise_if_failed(self) -> None:
        if self.status in (FAILED, ERROR):
            err = AssertionError(str(self))
            err.code = self.code  # type: ignore[attr-defined]
            raise err

    def __str__(self) -> str:
        out = [f"{self.name}: {self.verdict}"]
        if self.detail:
            out.append(_indent(self.detail))
        for note in self.notes:
            out.append(_indent(note))
        if self.code and self.status != PROVED and see(self.code) not in self.detail:
            out.append(_indent(see(self.code).strip()))
        return "\n".join(out)


def _indent(s: str, by: str = "    ") -> str:
    return "\n".join(by + line if line else line for line in s.splitlines())


def _unproven_reshapes(jaxpr: Any) -> list[str]:
    """Reshapes whose element count is not provably preserved."""
    out = []
    for eqn in iter_eqns(jaxpr):
        if eqn.primitive.name != "reshape":
            continue
        src = tuple(eqn.invars[0].aval.shape)
        dst = tuple(eqn.outvars[0].aval.shape)
        try:
            same = bool(math.prod(src) == math.prod(dst))
        except Exception:
            same = False
        if not same:
            out.append(
                f"reshape {_fmt(src)} -> {_fmt(dst)} at {source_of(eqn)}: cannot show that "
                f"{fmt_dim(math.prod(src))} == {fmt_dim(math.prod(dst))}"
            )
    return out


def _fmt(shape: tuple[Any, ...]) -> str:
    return "[" + ", ".join(map(fmt_dim, shape)) + "]"


def _hold(f: Fn[Any, Any], sizes: dict[str, int]) -> bool:
    """Do the constraints hold at these sizes? An equality that gives a size (`D == H * K`) must have a solution."""
    env = dict(sizes)
    for w in [*f.where, *f.assumed]:
        missing = w.names - env.keys()
        if not missing:
            if not bool(w(env)):
                return False
        elif len(missing) == 1:
            (name,) = missing
            for side, other in _sides(w):
                if name in side.names and name not in other.names and _linear(side, name, env):
                    solved = _solve(side, name, other(env), env)
                    if solved is None:
                        return False
                    env[name] = solved
                    break
    return True


def _concrete_sizes(
    f: Fn[Any, Any], attempt: int, statics: dict[str, int]
) -> dict[str, int] | None:
    names = sorted(n for n in f.input_names if not n.startswith("*"))
    rng = random.Random(attempt)
    for tries in range(400):
        if attempt in (1, 2):  # every size 2, then 1: equal sizes take the square paths, 1 catches squeeze()
            if tries:
                return None
            sizes = {n: 3 - attempt for n in names}
        elif tries == 0:
            off = 4 if attempt == 3 else attempt  # attempt 3: larger sizes (11, 13, ...)
            sizes = {n: PRIMES[(i + off) % len(PRIMES)] for i, n in enumerate(names)}
        else:
            sizes = {n: rng.randint(1, 12) for n in names}
        try:
            env = {**sizes, **statics}
            if _hold(f, env):
                return sizes
        except Exception:
            continue
    return None


def _summ(e: BaseException, limit: int = 6) -> str:
    lines = user_sizes(str(e)).strip().splitlines() or [""]  # JAX's messages too: in the user's sizes
    text = "\n".join(lines[:limit]) + ("\n..." if len(lines) > limit else "")
    return f"{type(e).__name__}: {text}"


def _full(e: BaseException) -> str:
    notes = [n for n in getattr(e, "__notes__", ()) if n.startswith("expex:")]
    return user_sizes("\n".join([str(e).strip(), *notes]))


@overload
def prove(target: "Fn[Any, Any] | BoundFn[Any, Any]", examples: dict[str, Any] | None = None) -> Report: ...
@overload
def prove(target: "str | types.ModuleType", examples: None = None) -> "Reports": ...
def prove(target: Any, examples: dict[str, Any] | None = None) -> Any:
    """Prove the shape annotations of an ``@fn`` function for all sizes."""
    target = unwrap(target)
    if isinstance(target, BoundFn):
        f = target.fn
        if f._lazy:
            f._resolve_owner()
        first = next(iter(f.params))
        obj = trace.Template(target.obj) if f.params[first].spec.leafy else target.obj
        return _prove_fn(f, {first: [obj], **(examples or {})})
    if isinstance(target, Fn):
        return _prove_fn(target, examples)
    return Reports(_prove_fn(f, None) for f in collect(target))


def collect(target: Any) -> list[Fn[Any, Any]]:
    """All provable ``@fn`` functions defined in a module/package (by name or object)."""
    if isinstance(target, str):
        target = importlib.import_module(target)
    if not isinstance(target, types.ModuleType):
        raise coded("EX705", TypeError(f"cannot prove {target!r}: expected an @fn function, a module or a name"))
    prefix = target.__name__
    if hasattr(target, "__path__"):
        for info in pkgutil.walk_packages(target.__path__, prefix + "."):
            if not info.name.endswith("__main__"):
                importlib.import_module(info.name)
    out = []
    for f in list(REGISTRY):
        m = getattr(f.raw, "__module__", None) or ""
        if not f.in_prover or not (m == prefix or m.startswith(prefix + ".")):
            continue
        # Skip functions from a stale copy of the module (e.g. after a reload).
        live = sys.modules.get(m)
        if live is None or getattr(f.raw, "__globals__", None) is not vars(live):
            continue
        out.append(f)
    out.sort(key=lambda f: (getattr(f.raw, "__module__", ""), _lineno(f), f.name))
    return out


def _lineno(f: Fn[Any, Any]) -> int:
    try:
        return f.raw.__code__.co_firstlineno  # type: ignore[attr-defined]
    except AttributeError:
        return 0


def _prove_fn(f: Fn[Any, Any], examples: dict[str, Any] | None) -> Report:
    if f._lazy:
        f._resolve_owner()
    ex = {**f.examples, **(examples or {})}
    try:
        choices = trace.choices(f, ex)
    except trace.Unchecked as u:
        return Report(f, UNCHECKED, str(u), code="EX701")

    abstract = [n for n, c in choices.items() if c == [trace.ABSTRACT]]
    fixed_names = [n for n in choices if n not in abstract]
    var_names = sorted(n[1:] for n in f.input_names if n.startswith("*"))
    ranks: Iterable[tuple[int, ...]] = itertools.product(*[(0, 1, 2)] * len(var_names))
    combos = itertools.product(*[choices[n] for n in fixed_names])
    cases = list(itertools.islice(itertools.product(combos, ranks), _MAX_CASES))
    dropped: list[str] = []

    worst = Report(f, PROVED, cases=len(cases))
    skipped = 0
    tried: dict[str, set[int]] = {}
    empty = ""
    for combo, rank in cases:
        fixed = dict(zip(fixed_names, combo))
        var_rank = dict(zip(var_names, rank))
        numbers = trace.statics(f, fixed)
        found = {**numbers, **_pinned(f, numbers)}
        if not _admissible(f, found):  # e.g. min_deg=2, max_deg=1 against `assert min_deg <= max_deg`
            skipped += 1
            continue
        for name, value in numbers.items():
            tried.setdefault(name, set()).add(value)
        scope, dropped = trace.constraints(f, found)
        r = _prove_case(f, fixed, abstract, var_rank, scope, found)
        empty = empty or r.empty
        label = _case_label(fixed, var_rank)
        if label and r.status != PROVED:
            r.detail = f"with {label}:\n{r.detail}"
        if _RANK[r.status] > _RANK[worst.status]:
            r.cases = len(cases)
            worst = r
            if r.status == FAILED:
                break
    if skipped == len(cases):
        return Report(f, UNCHECKED, "no combination of the values tried satisfies the leading asserts.", code="EX703")
    worst.cases = len(cases) - skipped
    if worst.status == PROVED:
        worst.specialised = {name: tuple(sorted(values)) for name, values in sorted(tried.items())}
        worst.empty = empty
    if dropped and worst.status == PROVED:
        worst.notes.append(
            "constraints not expressible symbolically were only checked at run time: "
            + ", ".join(f"`{d}`" for d in dropped)
        )
    return worst


def _pinned(f: Fn[Any, Any], statics: dict[str, int]) -> dict[str, int]:
    """Sizes a leading assert fixes from static ints: ``{"P": 63}`` for ``assert P == 3 * (1 + 2 * self.deg)``."""
    out: dict[str, int] = {}
    for w in [*f.where, *f.assumed]:
        tree = w._tree
        if not (isinstance(tree, ast.Compare) and isinstance(tree.ops[0], ast.Eq)):
            continue
        for name, other in ((tree.left, tree.comparators[0]), (tree.comparators[0], tree.left)):
            if isinstance(name, ast.Name) and name.id not in statics and name.id not in out:
                value = Expr(ast.unparse(other))
                try:
                    if value.names <= statics.keys():
                        out[name.id] = int(value(statics))
                        break
                except ArithmeticError:  # e.g. a division by zero: the trace reports it
                    pass
    return out


def _admissible(f: Fn[Any, Any], statics: dict[str, int]) -> bool:
    """Do the static ints satisfy the leading asserts that mention only them?"""
    try:
        return all(bool(w(statics)) for w in [*f.where, *f.assumed] if w.names <= statics.keys())
    except Exception:
        return True  # cannot tell here: the trace will


def _case_label(fixed: dict[str, Any], var_rank: dict[str, int]) -> str:
    parts = [f"{k}={v!r}"[:60] for k, v in fixed.items()]
    parts += [f"*{k} of rank {v}" for k, v in var_rank.items()]
    return ", ".join(parts)


def _at(sizes: dict[str, int]) -> str:
    """``T=5, D=8, *Rest=(3, 5)``: the axes of a variadic ``*Rest`` (traced as ``Rest_0``, ...) together."""
    parts: dict[str, Any] = {}
    for k, v in sizes.items():
        m = TRACED_AS.get(k)
        if m is not None and m[0] == "var":
            parts.setdefault("*" + m[1], []).append(v)
        elif not k.startswith("_"):
            parts[k] = v
    show = lambda v: f"({', '.join(map(str, v))}{',' if len(v) == 1 else ''})" if isinstance(v, list) else v  # noqa: E731
    return ", ".join(f"{k}={show(v)}" for k, v in parts.items()) or "no free sizes"


def _expex_notes(e: BaseException) -> str:
    return "".join(
        "\n" + _indent(n) for n in getattr(e, "__notes__", ()) if n.startswith("expex:")
    )


def _prove_case(
    f: Fn[Any, Any],
    fixed: dict[str, Any],
    abstract: list[str],
    var_rank: dict[str, int],
    constraints: list[str],
    statics: dict[str, int],
) -> Report:
    # 1. Symbolic sizes: a proof of the declared output, for all sizes at once.
    try:
        jaxprs, sym_err, witness = _symbolic(f, fixed, abstract, var_rank, constraints, statics)
    except Unsynthesizable as u:
        return Report(
            f, UNCHECKED,
            f"the prover cannot invent a value for `{u}`. "
            f"Add @fn(examples={{...}}) for that parameter.", code="EX701",
        )  # fmt: skip
    unproven = list(dict.fromkeys(u for j in jaxprs for u in _unproven_reshapes(j)))

    # 2. Concrete sizes: confirms failures, and validates what symbolic tracing
    #    cannot (JAX defers some checks when sizes are symbolic).
    used: list[dict[str, int]] = []
    for attempt in range(5):
        sizes = _concrete_sizes(f, attempt, statics) if attempt < 4 else _witness_sizes(f, witness, statics)
        if sizes is None:
            continue
        try:
            _, ctx, err = trace.attempt(
                f, fixed, abstract, lambda s=sizes: trace.Sizes(None, dict(s), var_rank, statics)
            )
        except (trace.BadSizes, Unsynthesizable):
            continue
        assert ctx.sizes is not None
        tried = {k: statics.get(k, v) for k, v in ctx.sizes.items()}  # a size a constraint fixes was traced as that
        if err is None:
            used.append(tried)
            continue
        at = _at(tried)
        if isinstance(err, (ShapeError, StageError)):
            shown = sym_err if isinstance(sym_err, ShapeError) else err
            return Report(f, FAILED, _full(shown), notes=[f"confirmed at sizes {at}."], code=code_of(shown))
        hint = ""
        if sym_err is None:
            hint = (
                "\nThe function is fine for symbolic sizes but not for these. If it is not "
                "meant to support them, say so with an `assert` at the top of the body."
            )
        return Report(
            f, ERROR,
            f"the function raised while being traced on abstract inputs ({at}):\n"
            + _indent(_summ(err, 12)) + _expex_notes(err) + hint, code=code_of(err) or "EX704",
        )  # fmt: skip

    if not used:
        why = f"\nsymbolic trace failed with: {_summ(sym_err)}" if sym_err else ""
        return Report(
            f, UNCHECKED, "could not find sizes satisfying the `where` constraints." + why, code="EX703"
        )
    if sym_err is None and not unproven:
        return Report(f, PROVED, empty=_empty(f, fixed, abstract, var_rank, statics))
    at = "; ".join(dict.fromkeys(map(_at, used)))
    reason = (_undecided(f, sym_err) or _summ(sym_err)) if sym_err is not None else "\n".join(unproven)
    return Report(
        f, SPOT,
        f"holds at sizes {at}, but could not be proved for all sizes:\n" + _indent(reason),
        code=code_of(sym_err) or "EX702",  # the reason's own code, when it has one
    )  # fmt: skip


def _empty(
    f: Fn[Any, Any], fixed: dict[str, Any], abstract: list[str], var_rank: dict[str, int], statics: dict[str, int]
) -> str:
    """What the function raises with every size 0, which no symbolic proof covers (JAX's symbols are >= 1)."""
    sizes = {n: 0 for n in f.input_names if not n.startswith("*") and n not in statics}
    try:
        if not sizes or not _hold(f, {**sizes, **statics}):
            return ""
        _, ctx, err = trace.attempt(f, fixed, abstract, lambda: trace.Sizes(None, dict(sizes), var_rank, statics))
    except Exception:  # sizes the annotations or the asserts do not admit
        return ""
    if err is None:
        return ""
    assert ctx.sizes is not None
    return f"at sizes {_at({k: statics.get(k, v) for k, v in ctx.sizes.items()})}: {_summ(err, 2)}"


def _undecided(f: Fn[Any, Any], err: BaseException) -> str | None:
    """The comparison of sizes JAX could not decide, and its line; None for any other error."""
    m = trace.INCONCLUSIVE.search(str(err))
    if m is None:
        return None
    a, op, b = m.groups()
    where = _line_of(f, err)
    return user_sizes(
        f"the comparison `{a} {op} {b}` holds for some sizes and not for others, "
        "and no constraint JAX takes tells them apart"
    ) + (f"\nat {where}" if where else "")


def _line_of(f: Fn[Any, Any], err: BaseException) -> str:
    """``file.py:12: `if T + 1 == 7:```: the last line of the function's file that ``err`` passed through."""
    path = getattr(getattr(f.raw, "__code__", None), "co_filename", None)
    line, tb = None, err.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == path:
            line = tb.tb_lineno
        tb = tb.tb_next
    if path is None or line is None:
        return ""
    source = linecache.getline(path, line).strip()
    return f"{os.path.basename(path)}:{line}" + (f": `{source}`" if source else "")


def _symbolic(
    f: Fn[Any, Any],
    fixed: dict[str, Any],
    abstract: list[str],
    var_rank: dict[str, int],
    constraints: list[str],
    statics: dict[str, int],
) -> tuple[list[Any], BaseException | None, dict[str, int]]:
    """Trace on symbolic sizes: (jaxprs, error)."""
    jaxprs: list[Any] = []
    todo = [list(constraints)]
    splits = 0
    while todo:
        cs = todo.pop()
        jaxpr, _, err = trace.attempt(
            f, fixed, abstract,
            lambda cs=cs: trace.Sizes(export.SymbolicScope(cs), None, var_rank, statics, multiples=trace.multiples(f, statics)),
        )  # fmt: skip
        if err is None:
            jaxprs.append(jaxpr)
            continue
        if isinstance(err, ValueError) and "Unsatisfiable constraint" in str(err):
            continue  # no sizes in this region
        narrowed = trace.regions(cs, err) if splits < trace.MAX_SPLITS else None
        if narrowed is None:
            return jaxprs, err, _pins(cs) if isinstance(err, ShapeError) else {}
        if None in narrowed:
            return jaxprs, err, {}  # a region that cannot be written as a constraint
        splits += 1
        todo += [r for r in narrowed if r is not None]
    return jaxprs, None, {}


_PIN = re.compile(r"\s*([A-Za-z_]\w*)\s*==\s*(-?\d+)\s*$|\s*(-?\d+)\s*==\s*([A-Za-z_]\w*)\s*$")


def _pins(constraints: list[str]) -> dict[str, int]:
    """The sizes a region's constraints fix (``T == 6``): where a symbolic failure can be confirmed."""
    out: dict[str, int] = {}
    for c in constraints:
        if m := _PIN.match(c):
            name, value = (m[1], m[2]) if m[1] else (m[4], m[3])
            out[name] = int(value)
    return out


def _witness_sizes(f: Fn[Any, Any], pins: dict[str, int], statics: dict[str, int]) -> dict[str, int] | None:
    """The sizes of the first attempt, with those a failing region fixes; None if there are none."""
    if not pins:
        return None
    base = _concrete_sizes(f, 0, statics) or {}
    sizes = {**base, **{k: v for k, v in pins.items() if k in base or k in f.input_names}}
    try:
        env = {**sizes, **statics}
        if not _hold(f, env):
            return None
    except Exception:
        return None
    return sizes


class Reports(list):  # type: ignore[type-arg]
    """The reports for a whole module or package; prints as a summary."""

    @property
    def ok(self) -> bool:
        return all(r.ok or r.status == UNCHECKED for r in self)

    def __str__(self) -> str:
        return format_reports(self)

    __repr__ = __str__

    def _repr_html_(self) -> str:
        from .display import reports_html

        return reports_html(self)

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:
        p.text(str(self))


def format_reports(reports: list[Report], verbose: bool = False) -> str:
    """A human-readable summary of many reports."""
    mark = {PROVED: "ok  ", SPOT: "spot", UNCHECKED: "skip", ERROR: "ERR ", FAILED: "FAIL"}
    lines = []
    for r in reports:
        lines.append(f"{mark[r.status]}  {r.name}")
        if r.status in (FAILED, ERROR) or (verbose and (r.detail or r.notes)) or r.status == UNCHECKED:
            body = "\n".join([r.detail, *r.notes]).strip()
            if body:
                lines.append(_indent(body, "        "))
    counts = {s: sum(r.status == s for r in reports) for s in mark}
    lines.append("")
    lines.append(
        f"{len(reports)} functions: "
        + ", ".join(f"{n} {s}" for s, n in counts.items() if n)
    )
    return "\n".join(lines)
