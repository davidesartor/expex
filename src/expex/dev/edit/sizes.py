"""Types and sizes: parsing ``f32[B, D]``, the sizes the live checks use, and whether a value fits a parameter."""

import ast
import dataclasses
import re
from typing import Any

from ...core.annotations.errors import Mismatch


#: Sizes given to names nothing else sets, distinct so that a size names itself back.
_DEFAULTS = [16, 24, 40, 56, 72, 88, 104, 120, 136, 152, 168, 184]


class _Unknown(Exception):
    """Internal: a size expression with a name no size is given for (caught where it is raised)."""



_TYPE = re.compile(r"^([a-z]+\d*)(?:\[(.*)\])?$")


def _parse_type(t: str | None) -> tuple[str, list[str]] | None:
    if not t:
        return None
    m = _TYPE.match(t.strip())
    if not m:
        return None
    dims = [d.strip() for d in m.group(2).split(",")] if m.group(2) else []
    return m.group(1), dims


def _eval_dim(text: str, sizes: dict[str, int]) -> int | None:
    try:
        tree = ast.parse(text, mode="eval").body
    except SyntaxError:
        return None

    def ev(e: ast.expr) -> int:
        if isinstance(e, ast.Constant) and isinstance(e.value, int):
            return e.value
        if isinstance(e, ast.Name):
            return sizes[e.id]
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub):
            return -ev(e.operand)
        if isinstance(e, ast.BinOp):
            a, b = ev(e.left), ev(e.right)
            ops = {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}
            if type(e.op) in ops:
                return ops[type(e.op)]
            if isinstance(e.op, ast.FloorDiv) and b:
                return a // b
        raise _Unknown(text)

    try:
        return ev(tree)
    except (_Unknown, KeyError, ZeroDivisionError):
        return None


_DTYPES = {"f16": "float16", "bf16": "bfloat16", "f32": "float32", "f64": "float64", "i8": "int8", "i16": "int16",
           "i32": "int32", "i64": "int64", "u8": "uint8", "u32": "uint32", "bool": "bool", "c64": "complex64"}  # fmt: skip


class Sizes:
    """Concrete sizes for the checks: a number for each size name, distinct so that numbers name sizes back."""

    def __init__(self, given: dict[str, int]):
        self.values = dict(given)

    def need(self, names: list[str]) -> None:
        used = set(self.values.values())
        pool = (v for v in _DEFAULTS if v not in used)
        for n in names:
            if n not in self.values:
                self.values[n] = next(pool, 200 + len(self.values))

    def name(self, v: Any) -> str:
        """``D`` for the number D is (several names: the first); the number itself if none."""
        v = int(v)
        hits = [k for k, x in self.values.items() if x == v]
        return hits[0] if hits else str(v)

    def concrete(self, t: str | None) -> Any:
        import jax
        import numpy as np

        p = _parse_type(t)
        if p is None or p[0] not in _DTYPES:
            return None
        dims = [_eval_dim(d, self.values) for d in p[1]]
        if any(d is None for d in dims):
            return None
        return jax.ShapeDtypeStruct(tuple(dims), np.dtype(_DTYPES[p[0]]) if p[0] != "bf16" else jax.numpy.bfloat16)

    def named(self, dtype: str, shape: tuple[int, ...]) -> str:
        return f"{dtype}[{', '.join(self.name(d) for d in shape)}]" if shape else dtype


def _short_dtype(dt: Any) -> str:
    from ...core.annotations.dims import short_dtype

    return short_dtype(dt)


@dataclasses.dataclass
class Fit:
    status: str  # ok | maps | bad | unknown
    text: str
    env: dict[str, Any] = dataclasses.field(default_factory=dict)
    lead: tuple[int, ...] = ()

    def json(self) -> dict[str, str]:
        return dict(status=self.status, text=self.text)


def _fit(fn: Any, pname: str, spec: Any, t: str | None, sizes: Sizes, bound: dict[str, int], what: str) -> Fit:
    """Whether a value of type ``t`` fits ``fn``'s parameter ``pname`` with the sizes ``bound`` set, by expex's own matching."""
    from ...core.annotations.dims import DName, Env
    from ...core.batching import extra_axes

    value = sizes.concrete(t)
    if value is None:
        return Fit("unknown", f"{t or 'this value'}: its type is not known, so only the prover can check it")

    def env() -> Env:
        e = Env()
        for k, v in bound.items():
            e.dims[k], e.origin[k] = v, "the field's annotation"
        return e

    def explain(m: Mismatch, val: Any, e: Env) -> str:
        head = f"{what} takes {pname}: {spec}"
        if "dtype" in m.reason:
            return f"{head}; this is {sizes.named(_short_dtype(val.dtype), val.shape)}: {m.reason[0].lower() + m.reason[1:]}"
        dims = list(spec.dims)
        if spec.var_index is None and len(dims) == len(val.shape):
            for d, size in zip(dims, val.shape):
                if isinstance(d, DName) and d.name in e.dims and int(e.dims[d.name]) != int(size):
                    return f"{head}: {d.name} is {int(e.dims[d.name])}, but this is {sizes.name(size)} = {int(size)}"
        return f"{head}; this is {sizes.named(_short_dtype(val.dtype), val.shape)}: {m.reason}"

    e = env()
    try:
        spec.match(value, pname, e)
        return Fit("ok", f"fits {pname}: {spec}", dict(e.dims))
    except Mismatch as m:
        rank = getattr(spec, "core_rank", None)
        if extra_axes(fn, m) and rank is not None:
            import jax

            lead = tuple(value.shape[: len(value.shape) - rank])
            core = jax.ShapeDtypeStruct(tuple(value.shape[len(lead) :]), value.dtype)
            e2 = env()
            try:
                spec.match(core, pname, e2)
                over = ", ".join(sizes.name(d) for d in lead)
                return Fit("maps", f"maps over {over}: {pname}: {spec} per element", dict(e2.dims), lead)
            except Mismatch as m2:
                return Fit("bad", explain(m2, core, e2))
        return Fit("bad", explain(m, value, e))


def _out_type(fn: Any, env: dict[str, Any], lead: tuple[int, ...], sizes: Sizes) -> str | None:
    """The type ``fn`` returns with these sizes (and mapped over ``lead``), in size names; None if unknown."""
    from ...core.annotations.dims import DConst, DExpr, DName
    from ...core.annotations.spec import ArraySpec

    r = fn.ret
    if not isinstance(r, ArraySpec) or r.var_index is not None:
        return None
    shape: list[int] = list(lead)
    for d in r.dims:
        if isinstance(d, DName) and d.name in env:
            shape.append(int(env[d.name]))
        elif isinstance(d, DConst):
            shape.append(int(d.value))
        elif isinstance(d, DExpr) and all(n in env for n in d.expr.names):
            shape.append(int(d.expr({n: env[n] for n in d.expr.names})))
        else:
            return None
    dt = r.dtype.name
    return sizes.named(dt if dt in _DTYPES else "f32", tuple(shape)) if dt in _DTYPES or dt == "Float" else None


def _same_type(a: str | None, b: str | None, sizes: Sizes) -> bool:
    ca, cb = sizes.concrete(a), sizes.concrete(b)
    if ca is None or cb is None:
        return a == b
    return tuple(ca.shape) == tuple(cb.shape) and ca.dtype == cb.dtype
