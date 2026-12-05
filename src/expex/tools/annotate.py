"""``expex.annotate``: annotations for plain JAX code, read off a run on example inputs.

The function is traced to a jaxpr, and every axis followed through it: axes the
program joins are one size; others are derived from those (a pad adds, a reshape
splits) or matched by value. Also the file-edit helpers ``migrate.py`` shares.
Nothing here runs when an annotated function is called.
"""

import ast
import dataclasses
import difflib
import functools
import inspect
import io
import itertools
import keyword
import math
import pathlib
import re
import tokenize
from collections import Counter, defaultdict
from typing import Any, Callable, Iterator, Mapping, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..annotations.errors import coded

__all__ = ["annotate", "Annotation"]

# ------------------------------------------------------------------ edits of a file (shared with migrate.py)


class Rewrite:
    """A rewrite of one source file: :meth:`diff` shows it, :meth:`apply` writes it."""

    path: pathlib.Path
    text: str  # the file as read
    new: str  # the file as rewritten
    tool = ""

    def source(self) -> str:
        """The file as it would be after :meth:`apply`."""
        return self.new

    def diff(self) -> str:
        """The rewrite as a unified diff, the file named relative to the working directory."""
        new, path, cwd = self.source(), self.path.resolve(), pathlib.Path.cwd()
        name = path.relative_to(cwd) if path.is_relative_to(cwd) else path.name
        old_lines, new_lines = self.text.splitlines(keepends=True), new.splitlines(keepends=True)
        return "".join(difflib.unified_diff(old_lines, new_lines, f"a/{name}", f"b/{name}"))

    def apply(self) -> pathlib.Path:
        """Write the rewrite into the file (refused if the file changed since it was read)."""
        new = self.source()
        if self.path.read_text() != self.text:
            raise coded("EX707", RuntimeError(f"{self.path} changed since {self.tool} read it; run {self.tool} again"))
        self.path.write_text(new)
        self.text = new
        return self.path


def offset(lines: Sequence[str], line: int, col: int) -> int:
    """Character offset of an ast (line, byte column) position in the file of ``lines`` (kept ends)."""
    return sum(map(len, lines[: line - 1])) + len(lines[line - 1].encode()[:col].decode(errors="ignore"))


def span(lines: Sequence[str], node: Any) -> tuple[int, int]:
    """Character offsets of an ast node."""
    return offset(lines, node.lineno, node.col_offset), offset(lines, node.end_lineno, node.end_col_offset)


def defined(tree: ast.Module) -> set[str]:
    """Names a module defines or imports at the top level."""
    out: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, ast.Assign):
            out |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return out


#: Names of ``expex`` that edits may use, and import when they do.
EXPEX_NAMES = (
    "f16", "f32", "f64", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "c64", "c128",
    "Int", "UInt", "Float", "Complex", "Inexact", "Num", "Bool", "Key", "Arr",
)  # fmt: skip
#: Those of them that are imported from ``expex.types``.
TYPES_NAMES = frozenset({"UInt", "Complex", "Inexact", "Num", "Arr"})


def find_name(code: str, name: str) -> int:
    """Where ``code`` first uses ``name`` (as a name, not an attribute), or -1."""
    m = re.search(rf"(?<![\w.]){re.escape(name)}(?!\w)", code)
    return m.start() if m else -1


def import_edits(tree: ast.Module, text: str, code: str, module: bool, have: set[str] | None = None) -> list[tuple[int, int, str]]:
    """Edits importing what the new ``code`` uses and the module lacks (``have``, by default what it
    defines): ``import expex`` if ``module``, expex's names (added to a one-line ``from expex import``
    if there is one) and those of ``expex.types``, and ``typing.Any``."""
    lines = text.splitlines(keepends=True)
    have = defined(tree) if have is None else have
    names = [w for w in EXPEX_NAMES if w not in have and find_name(code, w) >= 0]
    typed, names = [n for n in names if n in TYPES_NAMES], [n for n in names if n not in TYPES_NAMES]
    edits: list[tuple[int, int, str]] = []
    for node in tree.body:
        if names and isinstance(node, ast.ImportFrom) and node.module == "expex" and not node.level:
            if node.lineno == node.end_lineno and "(" not in lines[node.lineno - 1]:
                old = [a.name if a.asname is None else f"{a.name} as {a.asname}" for a in node.names]
                edits.append((*span(lines, node), f"from expex import {', '.join(old + names)}"))
                names = []
    new = "from typing import Any\n" if find_name(code, "Any") >= 0 and "Any" not in have else ""
    new += "import expex\n" if module and "expex" not in have else ""
    new += f"from expex import {', '.join(names)}\n" if names else ""
    new += f"from expex.types import {', '.join(typed)}\n" if typed else ""
    if not new:
        return edits
    last = None  # after the imports at the top (and the docstring)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            last = node
        elif last is not None or not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            break
    at = offset(lines, last.end_lineno + 1, 0) if last is not None else 0  # type: ignore[operator]
    return edits + [(at, at, new)]


def apply_edits(text: str, edits: Sequence[tuple[int, int, str]]) -> str:
    """``text`` with each ``(start, end, replacement)`` applied (offsets into the original)."""
    for st, en, new in sorted(edits, key=lambda x: (x[0], x[1]), reverse=True):
        text = text[:st] + new + text[en:]
    return text


def own_nodes(fn: Any) -> Iterator[Any]:
    """The nodes of a function's own body, breadth first (not those of a nested function or class)."""
    queue = list(fn.body)
    for n in queue:
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            queue.extend(ast.iter_child_nodes(n))


def camel(name: str) -> str:
    """``b`` -> ``B``, ``seq_len`` -> ``SeqLen``, ``params`` -> ``Params``."""
    return "".join(p[:1].upper() + p[1:] for p in re.split(r"[_\W]+", name) if p)


# ------------------------------------------------------------------ sizes as polynomials


@dataclasses.dataclass(frozen=True)
class Div:
    """``num // den``, kept whole when it does not divide out."""

    num: "Size"
    den: "Size"

    def __str__(self) -> str:
        return f"{self.num.text(paren=True)} // {self.den.text(paren=True)}"


def _key(atom: Any) -> tuple[int, str]:
    return (0, atom) if isinstance(atom, str) else (1, str(atom))


@dataclasses.dataclass(frozen=True)
class Size:
    """A sum of integer multiples of products of atoms (names and ``Div``): ``2 * T + 1``, ``H * K``, ``D // heads``."""

    terms: tuple[tuple[tuple[Any, ...], int], ...] = ()

    @staticmethod
    def make(d: Mapping[tuple[Any, ...], int]) -> "Size":
        items = sorted(((m, c) for m, c in d.items() if c), key=lambda mc: (-len(mc[0]), [_key(a) for a in mc[0]]))
        return Size(tuple(items))

    @staticmethod
    def of(x: "Size | int | str") -> "Size":
        return x if isinstance(x, Size) else Size((((x,), 1),)) if isinstance(x, str) else Size.make({(): int(x)})

    @property
    def value(self) -> int | None:
        """The number, if constant."""
        return dict(self.terms).get((), 0) if all(not m for m, _ in self.terms) else None

    def __add__(self, o: "Size | int") -> "Size":
        d: dict[tuple[Any, ...], int] = defaultdict(int)
        for m, c in self.terms + Size.of(o).terms:
            d[m] += c
        return Size.make(d)

    def __mul__(self, o: "Size | int") -> "Size":
        d: dict[tuple[Any, ...], int] = defaultdict(int)
        for (m1, c1), (m2, c2) in itertools.product(self.terms, Size.of(o).terms):
            d[tuple(sorted(m1 + m2, key=_key))] += c1 * c2
        return Size.make(d)

    def __floordiv__(self, o: "Size | int") -> "Size":
        o = Size.of(o)
        c = o.value
        if c:
            if all(k % c == 0 for _, k in self.terms):
                return Size.make({m: k // c for m, k in self.terms})
            if (v := self.value) is not None:
                return Size.of(v // c)
        elif len(o.terms) == 1 and o.terms[0][1] == 1:  # a product of atoms: cancel it from every term
            den = Counter(o.terms[0][0])
            if all(not den - Counter(m) for m, _ in self.terms):
                return Size.make({tuple((Counter(m) - den).elements()): k for m, k in self.terms})
        return Size.make({(Div(self, o),): 1})

    def eval(self, env: Mapping[str, int]) -> int:
        total = 0
        for m, c in self.terms:
            for a in m:
                c *= env[a] if isinstance(a, str) else a.num.eval(env) // a.den.eval(env)
            total += c
        return total

    def divs(self) -> Iterator[Div]:
        for m, _ in self.terms:
            for a in m:
                if isinstance(a, Div):
                    yield from a.num.divs()
                    yield a

    def text(self, paren: bool = False) -> str:
        (m, c), *more = self.terms or [((), 0)]
        single = not more and ((not m and c >= 0) or (len(m) == 1 and c == 1))
        return str(self) if single or not paren else f"({self})"

    def __str__(self) -> str:
        out = ""
        for i, (m, c) in enumerate(self.terms):
            parts = [f"({a})" if isinstance(a, Div) and (len(m) > 1 or abs(c) != 1) else str(a) for a in m]
            s = " * ".join([str(abs(c))] * (abs(c) != 1 or not m) + parts)
            out = ("-" + s if c < 0 else s) if i == 0 else out + (" - " if c < 0 else " + ") + s
        return out or "0"


def _prod(parts: Sequence[Size]) -> Size:
    return math.prod(parts, start=Size.of(1))  # type: ignore[arg-type, return-value]


# ------------------------------------------------------------------ dataflow over a jaxpr


def _sub_jaxprs(v: Any) -> Iterator[Any]:
    """The jaxprs in an equation's parameters."""
    if hasattr(v, "eqns") or hasattr(getattr(v, "jaxpr", None), "eqns"):
        yield v if hasattr(v, "eqns") else v.jaxpr
    elif isinstance(v, (tuple, list, dict)):
        for x in v.values() if isinstance(v, dict) else v:
            yield from _sub_jaxprs(x)


class Flow:
    """The axes (nodes) of a jaxpr's values, joined where the program says they are one size; ``facts``
    say what it does with an axis (for naming), ``rels`` the sizes derived from others: ``("sum", out, parts)``
    (a part may be ``("const", n)``), ``("prod", out, parts)``, ``("div", out, src, n)``, ``("split", src, outs)``.
    Primitives without a rule here are elementwise: axes of equal rank and size join."""

    def __init__(self, closed: Any):
        self.parent: list[int] = []
        self.size: list[int] = []
        self.index: dict[tuple[tuple[int, ...], int], list[int]] = {}
        self.ctx: tuple[int, ...] = ()
        self._keep: list[Any] = []  # the values indexed by id, kept alive
        self.facts: dict[int, set[str]] = defaultdict(set)
        self.rels: list[tuple[Any, ...]] = []
        self.walk(closed.jaxpr)

    def new(self, size: int) -> int:
        self.parent.append(len(self.parent))
        self.size.append(int(size))
        return len(self.parent) - 1

    def axes(self, v: Any, ctx: tuple[int, ...] | None = None) -> list[int]:
        """The nodes of a value's axes. A jaxpr called from two places gets nodes per call (``ctx``)."""
        shape = getattr(getattr(v, "aval", None), "shape", None)
        if shape is None:
            return []
        key = (self.ctx if ctx is None else ctx, id(v))
        if key not in self.index:
            self._keep.append(v)
            self.index[key] = [self.new(int(s)) for s in shape]
        return self.index[key]

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = a = self.parent[self.parent[a]]
        return a

    def union(self, a: int, b: int) -> None:
        if self.size[a] == self.size[b] != 1:
            ra, rb = self.find(a), self.find(b)
            self.parent[max(ra, rb)] = min(ra, rb)

    def unions(self, xs: Sequence[int], ys: Sequence[int]) -> None:
        for a, b in zip(xs, ys):
            self.union(a, b)

    def link(self, a: Any, b: Any, sub: tuple[int, ...] | None = None) -> None:
        """All axes of two values of the same shape (``b`` in the jaxpr ``sub``, if given)."""
        xa, xb = self.axes(a), self.axes(b, sub)
        if len(xa) == len(xb):
            self.unions(xa, xb)

    def mark(self, fact: str, *nodes: int) -> None:
        for n in nodes:
            self.facts[n].add(fact)

    def walk(self, jaxpr: Any, ctx: tuple[int, ...] | None = None) -> None:
        outer, self.ctx = self.ctx, self.ctx if ctx is None else ctx
        for eqn in jaxpr.eqns:
            name, p = eqn.primitive.name, eqn.params
            if (rule := getattr(self, "_" + name.replace("-", "_"), None)) is not None:
                rule(eqn, p)
            elif name.startswith("reduce_") or name in ("argmax", "argmin", "reduce"):
                self._reduce(eqn, p)
            elif name.startswith("scatter"):
                self._scatter(eqn, p)
            elif any(True for _ in _sub_jaxprs(p)):
                self._call(eqn, p)
            else:
                self._elementwise(eqn)
        self.ctx = outer

    def io(self, eqn: Any) -> tuple[list[int], list[int]]:
        return self.axes(eqn.invars[0]), self.axes(eqn.outvars[0])

    def _elementwise(self, eqn: Any, p: Any = None) -> None:
        outs = [v for v in eqn.outvars if getattr(getattr(v, "aval", None), "shape", ())]
        if outs:
            out = self.axes(outs[0])
            for v in [*eqn.invars, *outs[1:]]:
                if len(getattr(getattr(v, "aval", None), "shape", None) or ()) == len(out):
                    self.unions(self.axes(v), out)  # equal sizes only: a size-1 axis broadcasts

    def _call(self, eqn: Any, p: Mapping[str, Any]) -> None:
        """Sub-jaxprs that compute the call's results (a call, a cond's branches, a while's body) take its last inputs."""
        for k, sub in enumerate(_sub_jaxprs(p)):
            ctx = self.ctx + (id(eqn), k)
            if [v.aval.shape for v in sub.outvars] == [v.aval.shape for v in eqn.outvars] and len(sub.invars) <= len(eqn.invars):
                for a, b in [*zip(eqn.invars[len(eqn.invars) - len(sub.invars) :], sub.invars), *zip(eqn.outvars, sub.outvars)]:
                    self.link(a, b, ctx)
            self.walk(sub, ctx)

    def _transpose(self, eqn: Any, p: Mapping[str, Any]) -> None:
        x, out = self.io(eqn)
        self.unions(out, [x[i] for i in p["permutation"]])

    def _broadcast_in_dim(self, eqn: Any, p: Mapping[str, Any]) -> None:
        x, out = self.io(eqn)
        self.unions(x, [out[d] for d in p["broadcast_dimensions"]])

    def _squeeze(self, eqn: Any, p: Mapping[str, Any]) -> None:
        x, out = self.io(eqn)
        self.unions([a for i, a in enumerate(x) if i not in p["dimensions"]], out)

    def _reduce(self, eqn: Any, p: Mapping[str, Any]) -> None:
        axes = p.get("axes", p.get("dimensions"))
        if axes is None:
            return self._elementwise(eqn)
        for v in eqn.invars[: len(eqn.outvars)]:
            x = self.axes(v)
            self.mark("reduced", *(x[i] for i in axes if i < len(x)))
            kept = [a for i, a in enumerate(x) if i not in axes]
            for o in eqn.outvars:
                if len(self.axes(o)) == len(kept):
                    self.unions(kept, self.axes(o))

    def _dot_general(self, eqn: Any, p: Mapping[str, Any]) -> None:
        (lc, rc), (lb, rb) = p["dimension_numbers"]
        lhs, rhs, out = self.axes(eqn.invars[0]), self.axes(eqn.invars[1]), self.axes(eqn.outvars[0])
        for fact, ls, rs in (("contracted", lc, rc), ("dot_batch", lb, rb)):
            for a, b in zip(ls, rs):
                self.union(lhs[a], rhs[b])
                self.mark(fact, lhs[a], rhs[b])
        free_l = [n for i, n in enumerate(lhs) if i not in lc and i not in lb]
        free_r = [n for i, n in enumerate(rhs) if i not in rc and i not in rb]
        self.unions([lhs[i] for i in lb] + free_l + free_r, out)

    def _reshape(self, eqn: Any, p: Mapping[str, Any]) -> None:
        """Runs of axes whose sizes multiply to the same: one to one joins, one to many splits, many to one merges."""
        if p.get("dimensions") not in (None, ()):
            return
        x, out = ([n for n in nodes if self.size[n] != 1] for nodes in self.io(eqn))
        cx, co = ({math.prod(self.size[n] for n in nodes[: k + 1]): k + 1 for k in range(len(nodes))} for nodes in (x, out))
        i = j = 0
        for c in sorted(cx.keys() & co.keys()):
            ins, outs, (i, j) = x[i : cx[c]], out[j : co[c]], (cx[c], co[c])
            if len(ins) == 1 and len(outs) == 1:
                self.union(ins[0], outs[0])
            elif len(ins) == 1 or len(outs) == 1:
                one, many = (ins[0], outs) if len(ins) == 1 else (outs[0], ins)
                self.rels.append(("split", one, many) if len(ins) == 1 else ("prod", one, many))
                self.mark("split_src", one)
                self.mark("split_head", many[0])
                self.mark("split_rest", *many[1:])

    def _concatenate(self, eqn: Any, p: Mapping[str, Any]) -> None:
        d, out = p["dimension"], self.axes(eqn.outvars[0])
        parts = []
        for v in eqn.invars:
            x = self.axes(v)
            self.unions(x[:d] + x[d + 1 :], out[:d] + out[d + 1 :])
            parts.append(x[d])
            self.mark("seq", x[d])
        self.rels.append(("sum", out[d], parts))

    def _resized(self, x: list[int], out: list[int], i: int, delta: int) -> None:
        if delta == 0:
            self.union(x[i], out[i])
        else:
            self.rels.append(("sum", out[i], [x[i], ("const", delta)]))
            self.mark("seq", x[i])

    def _pad(self, eqn: Any, p: Mapping[str, Any]) -> None:
        x, out = self.io(eqn)
        for i, (lo, hi, interior) in enumerate(p["padding_config"]):
            if interior == 0:
                self._resized(x, out, i, int(lo) + int(hi))

    def _slice(self, eqn: Any, p: Mapping[str, Any]) -> None:
        x, out = self.io(eqn)
        for i, (s, e, st) in enumerate(zip(p["start_indices"], p["limit_indices"], p.get("strides") or (1,) * len(x))):
            if st in (None, 1):
                self._resized(x, out, i, int(e) - int(s) - self.size[x[i]])

    def _split(self, eqn: Any, p: Mapping[str, Any]) -> None:
        d, x = p["axis"], self.axes(eqn.invars[0])
        outs = [self.axes(o) for o in eqn.outvars]
        for out in outs:
            self.unions(x[:d] + x[d + 1 :], out[:d] + out[d + 1 :])
            if len({self.size[o[d]] for o in outs}) == 1 < len(outs):
                self.rels.append(("div", out[d], x[d], len(outs)))

    def _gather(self, eqn: Any, p: Mapping[str, Any]) -> None:
        dn, sizes = p["dimension_numbers"], p["slice_sizes"]
        x, idx, out = self.axes(eqn.invars[0]), self.axes(eqn.invars[1]), self.axes(eqn.outvars[0])
        skip = set(dn.collapsed_slice_dims) | set(dn.operand_batching_dims)
        for pos, d in zip(dn.offset_dims, [d for d in range(len(x)) if d not in skip]):
            if sizes[d] == self.size[x[d]]:
                self.union(out[pos], x[d])
        self.unions([out[i] for i in range(len(out)) if i not in dn.offset_dims], idx[:-1])
        self.unions([x[a] for a in dn.operand_batching_dims], [idx[b] for b in dn.start_indices_batching_dims])
        self.mark("gathered", *(x[d] for d in dn.collapsed_slice_dims if d in dn.start_index_map))

    def _scatter(self, eqn: Any, p: Mapping[str, Any]) -> None:
        dn = p.get("dimension_numbers")
        self.link(eqn.invars[0], eqn.outvars[0])
        if dn is None or len(eqn.invars) < 3:
            return
        x, idx, upd = (self.axes(v) for v in eqn.invars[:3])
        skip = set(dn.inserted_window_dims) | set(dn.operand_batching_dims)
        self.unions([upd[i] for i in dn.update_window_dims], [x[d] for d in range(len(x)) if d not in skip])
        self.unions([upd[i] for i in range(len(upd)) if i not in dn.update_window_dims], idx[:-1])

    def _conv_general_dilated(self, eqn: Any, p: Mapping[str, Any]) -> None:
        dn = p["dimension_numbers"]
        lhs, rhs, out = self.axes(eqn.invars[0]), self.axes(eqn.invars[1]), self.axes(eqn.outvars[0])
        ls, rs, os_ = dn.lhs_spec, dn.rhs_spec, dn.out_spec
        self.union(lhs[ls[0]], out[os_[0]])
        self.union(rhs[rs[0]], out[os_[1]])
        if p.get("feature_group_count", 1) == 1 and p.get("batch_group_count", 1) == 1:
            self.union(lhs[ls[1]], rhs[rs[1]])
            self.mark("contracted", lhs[ls[1]])
        strides = p.get("window_strides") or (1,) * (len(ls) - 2)
        pads = p.get("padding") or ((0, 0),) * (len(ls) - 2)
        for k, (a, b, c) in enumerate(zip(ls[2:], rs[2:], os_[2:])):
            if self.size[lhs[a]] == self.size[out[c]]:
                self.union(lhs[a], out[c])
            elif strides[k] == self.size[rhs[b]] and tuple(pads[k]) == (0, 0):
                self.rels.append(("div", out[c], lhs[a], int(strides[k])))

    def _while(self, eqn: Any, p: Mapping[str, Any]) -> None:
        for a, b in zip(eqn.invars[len(eqn.invars) - len(eqn.outvars) :], eqn.outvars):
            self.link(a, b)  # the carry
        self._call(eqn, p)

    def _scan(self, eqn: Any, p: Mapping[str, Any]) -> None:
        """The leading axis of the xs and ys is the length; the rest, the consts and the carry are as the body has them."""
        sub, ctx = next(_sub_jaxprs(p)), self.ctx + (id(eqn), 0)
        ft: Any = p.get("ft_in")  # JAX's newer scan: the tree of (consts, carry, xs)
        ft = ft.unflatten() if hasattr(ft, "unflatten") else ft
        nc, ncarry = (p["num_consts"], p["num_carry"]) if "num_consts" in p else (len(ft[0] or ()), len(ft[1] or ()))  # type: ignore[index]
        for i in range(ncarry):
            self.link(eqn.invars[nc + i], eqn.outvars[i])
        length = self.new(int(p["length"]))
        self.mark("scanned", length)
        for outer, inner in [*zip(eqn.invars, sub.invars), *zip(eqn.outvars, sub.outvars)]:
            xs, ins = self.axes(outer), self.axes(inner, ctx)
            if len(xs) == len(ins) + 1:
                self.union(xs[0], length)
            self.unions(xs[len(xs) - len(ins) :], ins)
        self.walk(sub, ctx)


# ------------------------------------------------------------------ running the function


class _Run(NamedTuple):
    jaxpr: Any
    out: Any  # pytree of ShapeDtypeStruct
    out_leaves: list[tuple[str, Any]]  # (path, ShapeDtypeStruct)
    locals: dict[tuple[int, str], Any]  # (line, name) -> the jaxpr variable assigned


def _is_array(v: Any) -> bool:
    return isinstance(v, (jax.Array, np.ndarray, jax.ShapeDtypeStruct))


def _has_arrays(v: Any) -> bool:
    if isinstance(v, (str, bytes, int, float, complex, type(None))) or callable(v) and not isinstance(v, (tuple, list, dict)):
        return False
    try:
        return any(_is_array(x) for x in jax.tree.leaves(v))
    except Exception:
        return False


def _array_ann(dtype: Any, dims: Sequence[Size]) -> str:
    if jnp.issubdtype(dtype, jax.dtypes.prng_key):
        name = "Key"
    else:
        dt = np.dtype(dtype)
        kind, bits = dt.kind, dt.itemsize * 8
        name = {"b": "Bool", "i": "Int", "u": f"u{bits}", "c": f"c{bits}"}.get(kind, "Arr")
        if kind == "f":
            name = f"f{bits}" if bits in (16, 32, 64) and dt.name.startswith("float") else "Float"
    return f"{name}[{', '.join(map(str, dims))}]" if dims else name


# ------------------------------------------------------------------ the result


class Local(NamedTuple):
    """A proposed annotation for an assignment in the body."""

    line: int
    name: str
    annotation: str
    source: str  # the line, annotated


class Struct(NamedTuple):
    """A class proposed for a dict, NamedTuple or dataclass of arrays: ``.source()`` is its code."""

    name: str
    params: list[str]
    fields: list[tuple[str, str]]
    kind: str  # "struct" (a new @expex.struct), "namedtuple" or "dataclass" (an existing class, made generic)

    def ref(self) -> str:
        return f"{self.name}[{', '.join(self.params)}]" if self.params else self.name

    def source(self) -> str:
        tp = f"[{', '.join(self.params)}]" if self.params else ""
        head = {"struct": "@expex.struct\n", "dataclass": "@dataclasses.dataclass\n"}.get(self.kind, "")
        body = "".join(f"\n    {n}: {a}" for n, a in self.fields) or "\n    pass"
        return f"{head}class {self.name}{tp}{'(NamedTuple)' * (self.kind == 'namedtuple')}:{body}"


class Annotation(Rewrite):
    """Annotations proposed for a plain JAX function by :func:`annotate`.

    ``str(a)`` is the annotated ``def`` (with any struct classes it needs, the
    constraints and the locals); ``a.diff()`` the edit to the source file as a
    unified diff; ``a.apply()`` writes it. ``a.sizes`` maps each size to its
    value in the example; ``a.warnings`` says what could not be told apart.
    """

    tool = "annotate"

    def __init__(self, name: str) -> None:
        self.name = name
        self.type_params: list[str] = []
        self.params: dict[str, str | None] = {}
        self.returns: str | None = None
        self.asserts: list[str] = []
        self.structs: list[Struct] = []
        self.locals: list[Local] = []
        self.sizes: dict[str, int] = {}
        self.warnings: list[str] = []
        self.notes: list[str] = []
        self.header = ""
        self.path: pathlib.Path | None = None  # type: ignore[assignment]

    @property
    def signature(self) -> str:
        """The annotated ``def`` line(s), with the leading ``assert``s."""
        return "\n".join([self.header] + [f"    assert {a}" for a in self.asserts])

    def __str__(self) -> str:
        sig = self.signature
        if self.locals:
            width = max(len(str(loc.line)) for loc in self.locals)
            sig += "\n    ..." + "".join(f"\n{loc.line:>{width}} | {loc.source}" for loc in self.locals)
        tail = ["sizes in the example: " + ", ".join(f"{k}={v}" for k, v in self.sizes.items())] if self.sizes else []
        tail += [f"warning: {w}" for w in self.warnings] + [f"note: {n}" for n in self.notes]
        return "\n\n".join([s.source() for s in self.structs] + [sig]) + ("\n\n" + "\n".join(tail) if tail else "")

    def __repr__(self) -> str:
        return f"<expex.annotate of {self.name}: {self.header!r}>"

    def _repr_markdown_(self) -> str:
        return f"```python\n{self}\n```"

    def source(self) -> str:
        """The function's file as it would be after :meth:`apply`."""
        if self.path is None:
            raise coded("EX707", ValueError(f"no source file for {self.name}: annotate can only print its proposal"))
        return self.new


# ------------------------------------------------------------------ the source


def _first_line(n: Any) -> int:
    return min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])])


class _Source:
    """The file and syntax tree of the function being annotated."""

    def __init__(self, f: Any):
        file = inspect.getsourcefile(f)
        if file is None or not pathlib.Path(file).is_file():
            raise OSError("no source file")
        self.path = pathlib.Path(file)
        self.text = self.path.read_text()
        self.lines = self.text.splitlines(keepends=True)
        self.tree = ast.parse(self.text)
        code = f.__code__
        found = [
            (n, top) for top in self.tree.body for n in ast.walk(top)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == code.co_name
        ]  # fmt: skip
        exact = [x for x in found if code.co_firstlineno in (x[0].lineno, _first_line(x[0]))]
        if not exact and len(found) != 1:  # by name if the file changed since it was imported, if only one
            raise OSError(f"cannot find `def {code.co_name}` in {file}")
        self.node, self.top = (exact or found)[0]
        self.shift = _first_line(self.node) - code.co_firstlineno  # file line = line while running + shift

    def seg(self, node: Any) -> str:
        return ast.get_source_segment(self.text, node) or ast.unparse(node)

    def stmts(self) -> dict[int, tuple[int, str, bool]]:
        """Line -> (first line, name, in a loop) of the single-name assignments of the function's own body,
        in lines of the running code (the file may have moved since it was imported)."""
        out, nodes = {}, list(own_nodes(self.node))
        loops = {ln for n in nodes if isinstance(n, (ast.For, ast.While)) for b in n.body for ln in range(b.lineno, b.end_lineno + 1)}  # type: ignore[operator]
        for s in nodes:
            if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
                target = s.targets[0].id
            elif isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and s.value is not None:
                target = s.target.id
            else:
                continue
            first = (s.lineno - self.shift, target, s.lineno in loops)
            out.update({ln - self.shift: first for ln in range(s.lineno, s.end_lineno + 1)})  # type: ignore[operator]
        return out

    def edited(self, a: Annotation, rewrites: Sequence[str], return_struct: Struct | None) -> str:
        n, lines = self.node, self.lines
        start = offset(lines, n.lineno, n.col_offset)
        rest, depth, end = self.text[start:], 0, start  # the def line ends at the first `:` outside brackets
        for tok in tokenize.generate_tokens(io.StringIO(rest).readline):
            if tok.type == tokenize.OP:
                depth += (tok.string in "([{") - (tok.string in ")]}")
                if tok.string == ":" and depth == 0:
                    end = start + sum(map(len, rest.splitlines(keepends=True)[: tok.end[0] - 1])) + tok.end[1]
                    break
        edits = [(start, end, a.header.replace("\n", "\n" + " " * n.col_offset))]
        first = n.body[0]
        if a.asserts and first.lineno != n.lineno:
            doc = isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)
            at = offset(lines, first.end_lineno + 1 if doc else first.lineno, 0)  # type: ignore[operator]
            edits.append((at, at, "".join(f"{' ' * first.col_offset}assert {x}\n" for x in a.asserts)))
        nodes = list(own_nodes(self.node))
        for loc in a.locals:
            for s in nodes:
                if isinstance(s, ast.Assign) and s.lineno == loc.line and len(s.targets) == 1:
                    t = s.targets[0]
                    if isinstance(t, ast.Name) and t.id == loc.name:
                        p = offset(lines, t.lineno, t.end_col_offset)  # type: ignore[arg-type]
                        edits.append((p, p, f": {loc.annotation}"))
        for name in rewrites:
            edits += [(*span(lines, top), name + "".join("." + k for k in keys)) for _, top, keys in _reads(n, name)]
        if return_struct is not None:
            for r in nodes:
                if isinstance(r, ast.Return) and isinstance(r.value, ast.Dict):
                    args = ", ".join(f"{k.value!s}={self.seg(v)}" for k, v in zip(r.value.keys, r.value.values) if isinstance(k, ast.Constant))
                    edits.append((*span(lines, r.value), f"{return_struct.name}({args})"))
        at = offset(lines, _first_line(self.top), 0)
        edits.append((at, at, "".join(c.source() + "\n\n\n" for c in a.structs if c.kind == "struct")))
        for c in a.structs:  # an existing NamedTuple or dataclass of this file: type parameters and fields
            cls = [x for x in self.tree.body if isinstance(x, ast.ClassDef) and x.name == c.name][-1:]
            if c.kind != "struct" and cls:
                name_at = self.text.index(c.name, offset(lines, cls[0].lineno, cls[0].col_offset)) + len(c.name)
                if c.params and not cls[0].type_params:
                    edits.append((name_at, name_at, f"[{', '.join(c.params)}]"))
                fields = dict(c.fields)
                for s in cls[0].body:
                    if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and s.target.id in fields:
                        edits.append((*span(lines, s.annotation), fields[s.target.id]))
        code = a.signature + "".join(s.source() for s in a.structs) + "".join(loc.annotation for loc in a.locals)
        edits += import_edits(self.tree, self.text, code, module=any(s.kind == "struct" for s in a.structs))
        return apply_edits(self.text, edits)


def _reads(fn: Any, name: str) -> Iterator[tuple[Any, Any, list[str]]]:
    """Each use of ``name`` in ``fn``: (the Name node, the outermost ``name["a"]["b"]`` around it, its keys)."""
    parents = {id(c): p for p in ast.walk(fn) for c in ast.iter_child_nodes(p)}
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and node.id == name:
            top: Any = node
            keys: list[str] = []
            while isinstance(p := parents.get(id(top)), ast.Subscript) and p.value is top:
                if not (isinstance(p.slice, ast.Constant) and isinstance(p.slice.value, str)):
                    keys = []  # indexed by something else (`name["layers"][0]`): not a plain read
                    break
                keys.append(p.slice.value)
                top = p
            yield node, top, keys


def _dict_reads_only(fn: Any, name: str, value: Any) -> str | None:
    """None if ``name`` is only read as ``name["a"]["b"]`` down to its arrays; else where it is not."""
    for node, top, keys in _reads(fn, name):
        v = value
        for k in keys:
            v = v.get(k) if isinstance(v, dict) else None
        if not keys or not isinstance(getattr(top, "ctx", None), ast.Load) or v is None or isinstance(v, dict):
            return f"line {node.lineno}"
    return None


# ------------------------------------------------------------------ annotate


def annotate(
    f: Callable[..., Any],
    *args: Any,
    vary: bool = False,
    locals: bool | str = False,
    names: Mapping[str, str | Sequence[str]] | None = None,
    **kwargs: Any,
) -> Annotation:
    """Propose expex annotations for a plain JAX function, from a run on example inputs.

    ``f`` is traced (not changed) on ``args`` / ``kwargs``: arrays (or
    ``jax.ShapeDtypeStruct``) become annotated arrays, dicts, tuples and
    NamedTuples of them become structs, Python numbers ``int`` / ``float``,
    anything else keeps its annotation. Sizes are grouped by the program's
    dataflow, not by their values, and named by their role where it is clear
    (``B`` batch, ``T`` / ``S`` sequence, ``D`` features, ``V`` vocabulary,
    ``H`` heads, ``K`` head size); ``names={"q": "B T D"}`` fixes some.

    Args:
        vary: trace again with every size changed, to tell apart sizes that
            coincide in the example and to check the derived ones.
        locals: also propose annotations for assignments in the body: ``True``
            for those with the same size on two axes (the ones expex needs to
            tell axes apart by name), ``"all"`` for every one.
        names: sizes to use, by argument (``"q"``, or a leaf: ``"params.w"``),
            as a string (``"B T D"``, ``_`` to leave one out) or a sequence.
    """
    return _Annotator(f, args, kwargs, vary, locals, names or {}).run()


_LETTERS = "ACEFGJLMNPQRUWXYZ"
_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43)


_norm_path = functools.partial(re.sub, r"\[['\"]?([^'\"\]]+)['\"]?\]", r".\1")  # params['w'] -> params.w


class _Annotator:
    def __init__(self, f: Any, args: tuple[Any, ...], kwargs: dict[str, Any], vary: bool, locals: bool | str, names: Mapping[str, Any]):
        if not hasattr(f, "__code__"):
            f = inspect.unwrap(f)
        if hasattr(getattr(f, "fn", None), "__code__"):  # an expex Fn: annotate the function inside
            f = f.fn
        if not hasattr(f, "__code__"):
            raise coded("EX705", TypeError(f"annotate needs a Python function, got {f!r}"))
        self.f, self.vary, self.want_locals = f, vary, locals
        self.sig = inspect.signature(f)
        self.bound = self.sig.bind(*args, **kwargs)
        self.names = {_norm_path(k): v for k, v in names.items()}
        self.unannotated: set[str] = set()
        self.rewrites: list[str] = []  # dict parameters read as struct fields
        self.return_struct: Struct | None = None
        self.memo: dict[tuple[int, bool], Size | None] = {}
        self.extra_names: list[str] = []
        self.out = Annotation(f.__name__)
        try:
            self.src: _Source | None = _Source(f)
        except (OSError, TypeError, SyntaxError):
            self.src = None

    # -- tracing
    def trace(self, shapes: Sequence[tuple[int, ...]]) -> _Run:
        def g(*vals: Any) -> Any:
            it = iter(vals)
            new = {n: next(it) if _is_array(v) else jax.tree.map(lambda x: next(it) if _is_array(x) else x, v) if _has_arrays(v) else v
                   for n, v in self.bound.arguments.items()}  # fmt: skip
            ba = inspect.BoundArguments(self.sig, new)  # type: ignore[arg-type]
            return self.f(*ba.args, **ba.kwargs)

        specs = [jax.ShapeDtypeStruct(s, leaf.dtype) for s, (_, _, leaf) in zip(shapes, self.leaves)]
        closed, out = jax.make_jaxpr(g, return_shape=True)(*specs)
        leaves = [(jax.tree_util.keystr(p), x) for p, x in jax.tree_util.tree_flatten_with_path(out)[0]]
        # the value of a single-name assignment: the last result computed on its lines; in a loop, if all have one shape
        stmts, code = self.src.stmts() if self.src is not None else {}, self.f.__code__
        assigned: dict[tuple[int, str], Any] = {}
        seen: dict[tuple[int, str], set[Any]] = defaultdict(set)
        for eqn in closed.jaxpr.eqns:
            tb = eqn.source_info.traceback
            frames: list[Any] = [fr for fr in tb.frames if fr.file_name == code.co_filename and fr.function_name == code.co_qualname] if tb else []
            if frames and len(eqn.outvars) == 1 and (stmt := stmts.get(frames[0].line_num)):
                assigned[stmt[:2]] = var = eqn.outvars[0]
                seen[stmt[:2]] |= {getattr(var.aval, "shape", None)} if stmt[2] else set()
        return _Run(closed, out, leaves, {k: v for k, v in assigned.items() if len(seen[k]) <= 1})

    def run(self) -> Annotation:
        self.leaves: list[tuple[str, str, Any]] = []  # (parameter, path, value)
        self.static: dict[str, Any] = {}  # Python numbers by parameter
        for name, v in self.bound.arguments.items():
            if isinstance(v, (bool, int, float)) and not isinstance(v, np.generic):
                self.static[name] = v
            elif _is_array(v) or _has_arrays(v):
                for p, leaf in jax.tree_util.tree_flatten_with_path(v)[0]:
                    if _is_array(leaf):
                        self.leaves.append((name, name + jax.tree_util.keystr(p), leaf))
        self.ints = {k: v for k, v in self.static.items() if isinstance(v, int) and not isinstance(v, bool)}
        shapes = [tuple(map(int, leaf.shape)) for _, _, leaf in self.leaves]
        self.run0 = self.trace(shapes)
        self.flow = Flow(self.run0.jaxpr)
        self.inputs = [self.flow.axes(v) for v in self.run0.jaxpr.jaxpr.invars]  # nodes of each leaf's axes
        units = [(li, ax) for li, nodes in enumerate(self.inputs) for ax, n in enumerate(nodes) if self.flow.size[n] == 1]
        where = ", ".join(f"axis {ax} of `{self.leaves[li][1]}`" for li, ax in units[:3])
        self.out.notes += [f"{where} {'has' if len(units) == 1 else 'have'} size 1, annotated as a literal 1; "
                           "use sizes above 1 in the example if they vary"] * bool(units)  # fmt: skip
        self.name_groups()
        self.runs, self.varied_sizes = [self.run0], [dict[int, int]()]
        if self.vary:
            self.varied(shapes)
        self.envs = [{**{self.gname[g]: s for g, s in enumerate(self.gsize)}, **{self.gname[g]: s for g, s in v.items()}, **self.ints}
                     for v in self.varied_sizes]  # fmt: skip
        self.resolve()
        self.render()
        if self.src is not None:
            self.out.path, self.out.text = self.src.path, self.src.text
            self.out.new = self.src.edited(self.out, self.rewrites, self.return_struct)
        return self.out

    def groups(self) -> None:
        """The sizes of the inputs: the classes of their axes (other than size 1), in order of appearance."""
        self.group_of: dict[int, int] = {}  # root -> group
        self.members: list[list[tuple[int, int]]] = []  # (leaf, axis)
        for li, nodes in enumerate(self.inputs):
            for ax, n in enumerate(nodes):
                if self.flow.size[n] != 1:
                    g = self.group_of.setdefault(self.flow.find(n), len(self.members))
                    if g == len(self.members):
                        self.members.append([])
                    self.members[g].append((li, ax))
        self.facts: list[set[str]] = [set() for _ in self.members]
        for n, fs in self.flow.facts.items():
            if (k := self.group_of.get(self.flow.find(n))) is not None:
                self.facts[k] |= fs
        self.gsize = [self.flow.size[self.inputs[m[0][0]][m[0][1]]] for m in self.members]

    def group_at(self, li: int, ax: int) -> int | None:
        return self.group_of.get(self.flow.find(self.inputs[li][ax]))

    # -- naming
    def user_names(self) -> dict[int, str]:
        """Group -> the name ``names=`` gives it; axes given one name are one size."""
        given = []
        for li, (param, path, leaf) in enumerate(self.leaves):
            items = self.names.get(_norm_path(path), self.names.get(param) if path == param else None)
            if items is None:
                continue
            items = items.replace(",", " ").split() if isinstance(items, str) else list(items)
            if len(items) != len(leaf.shape):
                raise coded("EX707", ValueError(f"names for `{path}`: {len(items)} names for {len(leaf.shape)} axes {tuple(leaf.shape)}"))
            for ax, nm in enumerate(items):
                if nm in ("_", "...", "", None):
                    continue
                if not (nm := str(nm)).isidentifier() or keyword.iskeyword(nm):
                    raise coded("EX707", ValueError(f"names for `{path}`: `{nm}` is not a name"))
                if self.flow.size[self.inputs[li][ax]] != 1:
                    given.append((self.inputs[li][ax], nm, path, ax))
        first: dict[str, int] = {}
        for n, nm, _, _ in given:
            if self.flow.size[n] != self.flow.size[first.setdefault(nm, n)]:
                raise coded("EX707", ValueError(f"names: {nm} is both {self.flow.size[first[nm]]} and {self.flow.size[n]} in the example"))
            self.flow.union(first[nm], n)
        self.groups()
        assigned: dict[int, str] = {}
        for n, nm, path, ax in given:
            if assigned.setdefault(self.group_of[self.flow.find(n)], nm) != nm:
                raise coded("EX707", ValueError(
                    f"names for `{path}`: axis {ax} is the same size as {assigned[self.group_of[self.flow.find(n)]]} (the dataflow joins them), not {nm}"
                ))  # fmt: skip
        return assigned

    def name_groups(self) -> None:
        """Names by role: V a table's indexed axis, B the leading axis carried along, H heads, T and S
        sequences, K the head size, D features; the names the body unpacks; then letters."""
        given = self.user_names()
        G, F = range(len(self.members)), self.facts
        names: list[str | None] = [given.get(g) for g in G]
        used = set(self.sig.parameters) | set(self.static) | set(given.values())
        ndim = [len(leaf.shape) for _, _, leaf in self.leaves]
        is_int = [jnp.issubdtype(leaf.dtype, jnp.integer) for _, _, leaf in self.leaves]

        def take(g: int | None, nm: str) -> bool:
            if g is None or names[g] is not None or nm in used:
                return False
            names[g] = nm
            used.add(nm)
            return True

        for (li, ax), nm in self.author_names().items():
            take(self.group_at(li, ax), nm)
        any("gathered" in F[g] and take(g, "V") for g in G)
        busy = {"contracted", "scanned", "seq", "gathered", "split_src", "split_head", "split_rest"}
        lead: dict[int, int] = defaultdict(int)
        for li in range(len(self.leaves)):
            if ndim[li] >= 2 and (g := self.group_at(li, 0)) is not None and not F[g] & busy:
                lead[g] += 1
        b = max(lead, key=lambda g: (lead[g], -g)) if lead else None
        take(b, "B")
        any(((g != b and "dot_batch" in F[g]) or "split_head" in F[g]) and take(g, "H") for g in G)
        h = names.index("H") if "H" in names else None

        def middle_or_tokens(li: int, ax: int) -> bool:
            first = self.group_at(li, 0)
            middle = 1 <= ax < ndim[li] - 1 and first is not None and first in (b, h) and ndim[li] >= 3
            return middle or (is_int[li] and (ax >= 1 or b is None))

        seq = [g for g in G if g != b and F[g] & {"scanned", "seq"} and "gathered" not in F[g]]
        seq += [g for g in G if g not in (b, h, *seq) and "gathered" not in F[g] and any(middle_or_tokens(*m) for m in self.members[g])]
        for g, nm in zip(seq, "TS"):
            take(g, nm)
        self.rank = {g: 0 if g == b else 1 + seq[:2].index(g) if g in seq[:2] else 3 for g in G}

        def last(g: int, leaves: Any = None) -> bool:
            return any(ax == ndim[li] - 1 and (leaves is None or li in leaves) for li, ax in self.members[g])

        def with_h(g: int) -> bool:
            return h is not None and any(ax == ndim[li] - 1 and any(self.group_at(li, a) == h for a in range(ndim[li])) for li, ax in self.members[g])

        any((("contracted" in F[g] and with_h(g)) or "split_rest" in F[g]) and take(g, "K") for g in G)
        cands = [g for g in G if names[g] is None and F[g] & {"contracted", "split_src", "reduced"}]
        top = {li for li, (param, path, _) in enumerate(self.leaves) if param == path}  # arrays, not leaves of a dict
        if cands:
            take(min(cands, key=lambda g: (not last(g, top), not last(g), g)), "D")
        if "D" not in names:  # the last axis of the first float input with two or more axes
            take(next((g for g in G if names[g] is None and any(
                ax == ndim[li] - 1 and ndim[li] >= 2 and not is_int[li] for li, ax in self.members[g])), None), "D")  # fmt: skip
        pool = (n for n in [*_LETTERS, *(f"N{i}" for i in range(1, 100))] if n not in used)
        for g in G:
            while names[g] is None:
                take(g, next(pool))
        self.gname: list[str] = names  # type: ignore[assignment]

    def author_names(self) -> dict[tuple[int, int], str]:
        """(leaf, axis) -> a size name the body unpacks from ``param.shape``: ``T, D = x.shape``, ``N = x.shape[0]``."""
        out: dict[tuple[int, int], str] = {}
        leaf_of = {path: li for li, (param, path, _) in enumerate(self.leaves) if param == path}

        def shape_of(v: Any) -> int | None:
            if isinstance(v, ast.Attribute) and v.attr == "shape" and isinstance(v.value, ast.Name):
                return leaf_of.get(v.value.id)
            return None

        for node in own_nodes(self.src.node) if self.src is not None else ():
            if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
                continue
            t, v = node.targets[0], node.value
            if isinstance(t, ast.Tuple) and (li := shape_of(v)) is not None and len(t.elts) == len(self.leaves[li][2].shape):
                pairs = [(ax, e) for ax, e in enumerate(t.elts)]
            elif isinstance(t, ast.Name) and isinstance(v, ast.Subscript) and (li := shape_of(v.value)) is not None and (
                isinstance(v.slice, ast.Constant) and isinstance(v.slice.value, int)
            ):
                pairs = [(v.slice.value % max(1, len(self.leaves[li][2].shape)), t)]
            else:
                continue
            for ax, e in pairs:
                if isinstance(e, ast.Name) and (e.id.isupper() or len(e.id) == 1):
                    out.setdefault((li, ax), e.id)
        return out

    # -- varied runs
    def varied(self, shapes: list[tuple[int, ...]]) -> None:
        """Trace again with every size multiplied by a prime."""
        used = set(self.gsize) | set(self.ints.values())
        new: dict[int, int] = {}
        for g, s in enumerate(self.gsize):
            new[g] = next(s * p for p in _PRIMES if s * p not in used)
            used.add(new[g])

        try:
            r = self.trace([tuple(new.get(self.group_at(li, ax), d) for ax, d in enumerate(sh)) for li, sh in enumerate(shapes)])  # type: ignore[arg-type]
        except Exception as e:
            self.out.notes.append(f"vary: the function fails with other sizes ({type(e).__name__}), so it was only tried at the example's")
            return
        if [(p, len(x.shape)) for p, x in r.out_leaves] == [(p, len(x.shape)) for p, x in self.run0.out_leaves]:
            self.runs.append(r)
            self.varied_sizes.append(new)

    # -- the size of every axis
    def expr(self, r: int, visiting: frozenset[int] = frozenset(), splits: bool = True) -> Size | None:
        """The size of the axes of the root ``r``, from the dataflow, if it can be said in the input sizes."""
        if (r, splits) in self.memo and not visiting:
            return self.memo[(r, splits)]
        if r in visiting:
            return None
        flow, inner = self.flow, visiting | {r}
        out: Size | None = None
        if (g := self.group_of.get(r)) is not None:
            out = Size.of(self.gname[g])
        elif flow.size[r] == 1:
            out = Size.of(1)
        for kind, a, b, *n in flow.rels if out is None else ():
            parts: list[Size | None] = []
            if kind == "div" and flow.find(a) == r:
                e = self.expr(flow.find(b), inner)
                out = None if e is None else e // n[0]
            elif kind in ("sum", "prod") and flow.find(a) == r:
                parts = [Size.of(p[1]) if isinstance(p, tuple) else self.expr(flow.find(p), inner) for p in b]
                if None not in parts:
                    out = sum(parts[1:], parts[0]) if kind == "sum" else _prod(parts)  # type: ignore[arg-type, type-var]
            elif kind == "split" and flow.find(a) == r:
                parts = [self.expr(flow.find(o), inner, splits) for o in b]
                out = None if None in parts else _prod(parts)  # type: ignore[arg-type]
            elif kind == "split" and splits and any(flow.find(o) == r for o in b):
                out = self.split_parts(a, b, inner).get(r)
            if out is not None:
                break
        if out is not None and out.eval(self.envs[0]) != flow.size[r]:
            out = None
        if not visiting:
            self.memo[(r, splits)] = out
        return out

    def split_parts(self, src: int, outs: list[int], visiting: frozenset[int]) -> dict[int, Size]:
        """Sizes of a reshape's split axes: those known, a static argument or a number, then the rest by division."""
        whole = self.expr(self.flow.find(src), visiting)
        roots = [self.flow.find(o) for o in outs]
        es = [self.expr(o, visiting, splits=False) for o in roots]
        if whole is None:
            return {}
        missing = [i for i, e in enumerate(es) if e is None]
        for i in missing[:-1]:
            v = self.flow.size[roots[i]]
            hits = [k for k, x in self.ints.items() if x == v]
            es[i] = Size.of(hits[0] if len(hits) == 1 else v)
        if missing:
            es[missing[-1]] = whole // _prod([e for i, e in enumerate(es) if i != missing[-1]])  # type: ignore[misc]
        return dict(zip(roots, es))  # type: ignore[arg-type]

    def site(self, node: int | None, values: list[int | None], where: str) -> Size:
        """The size of one axis: from the dataflow, checked against every run, else by value."""
        e = self.expr(self.flow.find(node)) if node is not None else None
        ok = lambda x: all(v is None or x.eval(env) == v for env, v in zip(self.envs, values))  # noqa: E731
        if e is not None and ok(e):
            for d in e.divs():
                self.constraint(f"{d.num.text(paren=True)} % {d.den.text(paren=True)} == 0")
            return e
        v0, one = values[0], len(self.runs) == 1
        if v0 == 1:
            return Size.of(1)
        atoms = [Size.of(n) for n, x in self.envs[0].items() if x != 1]
        levels = [atoms]
        if not one:
            pairs = list(itertools.combinations(atoms, 2))
            levels.append([a + c for a in atoms for c in (1, -1, 2, -2)] + [a * 2 for a in atoms] + [a // 2 for a in atoms])
            levels.append([a * b for a, b in pairs] + [a + b for a, b in pairs] + [a // b for a, b in itertools.permutations(atoms, 2)])
        for level in levels:
            hits = list(dict.fromkeys(x for x in level if ok(x)))
            if len(hits) > 1:
                self.out.warnings.append(
                    f"{where} is {v0}, which could be {' or '.join(map(str, hits))}: these sizes coincide in the example and "
                    f"the dataflow does not say which; guessed {hits[0]}. Use distinct sizes" + " or vary=True" * one
                )
            elif hits and one:
                self.out.notes.append(f"{where} is {hits[0]} by value only (no operation joins it to an input)")
            if hits:
                return hits[0]
        if all(v == v0 for v in values):
            return Size.of(v0)  # type: ignore[arg-type]
        nm = next(c for c in _LETTERS if c not in {*self.gname, *self.sig.parameters, *self.extra_names})
        self.extra_names.append(nm)
        self.out.warnings.append(f"{where} depends on the inputs in a way annotate could not express; called it {nm}")
        return Size.of(nm)

    def constraint(self, c: str) -> None:
        if c not in self.out.asserts:
            self.out.asserts.append(c)

    def resolve(self) -> None:
        """Constraints of splits, and the sizes of the results and the locals."""
        flow = self.flow
        for kind, src, outs, *_ in flow.rels:
            if kind == "split" and self.group_of.get(flow.find(src)) is not None:
                whole = self.expr(flow.find(src), splits=False)
                parts = [self.expr(flow.find(o), splits=False) for o in outs]
                if whole is not None and None not in parts and _prod(parts) != whole:  # type: ignore[arg-type]
                    self.constraint(f"{whole} == {_prod(parts)}")  # type: ignore[arg-type]

        def dims(var: Any, shapes: list[tuple[int, ...] | None], where: str) -> list[Size]:
            nodes = flow.index.get(((), id(var)))
            return [self.site(nodes[ax] if nodes else None, [None if s is None else s[ax] for s in shapes], f"axis {ax} of {where}")
                    for ax in range(len(shapes[0]))]  # type: ignore[arg-type]  # fmt: skip

        self.out_ann = {
            path: _array_ann(leaf.dtype, dims(var, [r.out_leaves[i][1].shape for r in self.runs], f"the result{path}"))
            for i, ((path, leaf), var) in enumerate(zip(self.run0.out_leaves, self.run0.jaxpr.jaxpr.outvars))
        }
        self.local_ann: list[tuple[int, str, list[Size], Any]] = []
        for (line, name), var in sorted(self.run0.locals.items()) if self.want_locals else ():
            got = [r.locals.get((line, name)) for r in self.runs]
            shapes = [x.aval.shape if x is not None and len(x.aval.shape) == len(var.aval.shape) else None for x in got]
            self.local_ann.append((line, name, dims(var, shapes, f"`{name}` (line {line})"), var.aval))

    # -- rendering
    def render(self) -> None:
        out = self.out
        leaf_ann = {}
        for li, (_, path, leaf) in enumerate(self.leaves):
            groups = [self.group_at(li, ax) for ax in range(len(leaf.shape))]
            leaf_ann[path] = _array_ann(leaf.dtype, [Size.of(1 if g is None else self.gname[g]) for g in groups])
        for name, p in self.sig.parameters.items():
            v = self.bound.arguments.get(name)
            out.params[name] = None
            if name not in self.bound.arguments:
                continue
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                if _has_arrays(v):
                    out.warnings.append(f"`{'*' if p.kind == p.VAR_POSITIONAL else '**'}{name}` holds arrays; annotate it by hand")
            elif name in self.static:
                out.params[name] = type(v).__name__
            elif _has_arrays(v):
                out.params[name] = self.container(v, name, leaf_ann, param=name)
        ret = self.run0.out
        out.returns = "None" if ret is None else self.container(ret, "", self.out_ann, param=None)
        for line, name, dims, v in self.local_ann:
            texts, sizes = [str(d) for d in dims], [int(s) for s in v.shape if s != 1]
            if self.want_locals == "all" or len(set(texts)) < len(texts) or len(set(sizes)) < len(sizes):
                ann = _array_ann(v.dtype, dims)
                line += self.src.shift if self.src else 0
                shown = self.src.lines[line - 1].rstrip("\n") if self.src else f"{name} = ..."
                shown = re.sub(rf"^(\s*){re.escape(name)}(\s*)=", rf"\g<1>{name}: {ann}\g<2>=", shown, count=1)
                out.locals.append(Local(line, name, ann, shown))
        # type parameters, batch and sequences first, then in order of appearance
        text = " ".join(a or "" for n, a in out.params.items() if n not in self.unannotated) + " " + out.returns
        rank = {self.gname[g]: r for g, r in self.rank.items()}
        found = [n for n in self.gname + self.extra_names if find_name(text, n) >= 0 and n not in self.static]
        out.type_params = sorted(found, key=lambda n: (rank.get(n, 3), find_name(text, n)))
        out.sizes = {n: self.envs[0][n] for n in out.type_params if n in self.envs[0]}
        out.asserts = [a for a in out.asserts if set(re.findall(r"[A-Za-z_]\w*", a)) <= {*out.type_params, *self.static}]
        if not (self.vary and len(self.runs) > 1):
            by_value: dict[int, list[str]] = defaultdict(list)
            for n in out.type_params:
                if n in self.envs[0]:
                    by_value[self.envs[0][n]].append(n)
            for n, v in self.ints.items():
                if v in by_value and v != 1:
                    by_value[v].append(n)
            for v, ns in by_value.items():
                if len(ns) > 1:
                    out.notes.append(
                        f"{', '.join(ns[:-1])} and {ns[-1]} are {'both' if len(ns) == 2 else 'all'} {v} in the example; "
                        "they are kept apart because no operation joins them. Use distinct sizes, or vary=True, to be sure"
                    )
        if out.asserts and self.src is not None and self.src.node.body[0].lineno == self.src.node.lineno:
            out.notes.append("the body starts on the def line, so apply() does not write the constraints; add them by hand")
        out.header = self.header()

    def container(self, v: Any, path: str, leaf_ann: Mapping[str, str], param: str | None) -> str:
        """The annotation of a pytree of arrays: a struct, NamedTuple, tuple, list or dict."""
        out = self.out
        sub = lambda x, p: self.container(x, path + p, leaf_ann, None)  # noqa: E731
        if v is None or _is_array(v):
            return "None" if v is None else leaf_ann.get(path, "Arr")
        if isinstance(v, (bool, int, float)):
            return type(v).__name__
        if isinstance(v, tuple) and hasattr(v, "_fields") or dataclasses.is_dataclass(v) and not isinstance(v, type):
            kind = "namedtuple" if isinstance(v, tuple) else "dataclass"
            names = getattr(v, "_fields") if isinstance(v, tuple) else [f.name for f in dataclasses.fields(v)]
            n = len(out.structs)
            st = self.add_struct(type(v).__name__, [(f, sub(getattr(v, f), f".{f}")) for f in names], kind)
            try:
                here = self.src is not None and pathlib.Path(inspect.getsourcefile(type(v)) or "") == self.src.path
            except TypeError:
                here = False
            out.notes += [
                f"{st.name} is a {'NamedTuple' if kind == 'namedtuple' else 'dataclass'}: make it generic with field annotations "
                "as shown" + ("" if here else " (it is defined in another file, so apply() does not edit it)")
            ] * (len(out.structs) > n)
            return st.ref()
        if isinstance(v, (tuple, list)):
            elems = [sub(x, f"[{i}]") for i, x in enumerate(v)]
            if isinstance(v, tuple):
                return f"tuple[{', '.join(elems)}]"
            if elems and len(set(elems)) == 1:
                return f"list[{elems[0]}]"
            out.warnings.append(f"`{path or 'the result'}` is a list whose elements differ; left as `list`")
            return "list"
        if not isinstance(v, dict):
            out.warnings.append(f"`{path or 'the result'}` is a {type(v).__name__}, which annotate does not look inside")
            return type(v).__name__
        vals = {k: sub(x, f"[{k!r}]") for k, x in v.items()}
        if not all(isinstance(k, str) and k.isidentifier() and not keyword.iskeyword(k) for k in v):
            out.warnings.append(f"`{path or 'the result'}` is a dict whose keys are not all names; left unannotated")
            return "dict"
        st = self.add_struct(self.struct_name(path, param), list(vals.items()), "struct")
        if param is not None:
            where = _dict_reads_only(self.src.node, param, v) if self.src is not None else "no source"
            if where is None:
                self.rewrites.append(param)
                out.notes.append(
                    f"`{param}` is a dict: it becomes the struct {st.name} (the body reads `{param}.{next(iter(v))}`); "
                    f"callers pass {st.name}({', '.join(f'{k}=...' for k in v)})"
                )
            else:
                out.warnings.append(
                    f"`{param}` is a dict used other than as `{param}[\"key\"]` ({where}), so it cannot become the "
                    f"struct {st.name} automatically: it is left unannotated, and expex.prove cannot check this "
                    "function until it is"
                )
                self.unannotated.add(param)
        elif path == "":
            rets = [n for n in own_nodes(self.src.node) if isinstance(n, ast.Return)] if self.src is not None else []
            if rets and all(isinstance(r.value, ast.Dict) and all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in r.value.keys) for r in rets):
                self.return_struct = st
                out.notes.append(f"the result is a dict: it becomes the struct {st.name}, built by the return statements")
            else:
                out.warnings.append(f"the result is a dict built elsewhere than in `return {{...}}`; make it a {st.name} by hand")
        return st.ref()

    def struct_name(self, path: str, param: str | None) -> str:
        """``Params`` for a parameter ``params``, ``Layer`` for ``params['layers'][0]``, ``FOutput`` for f's result."""
        if param is not None or not path:
            name = camel(param) if param is not None else camel(self.f.__name__) + "Output"
        else:
            parts = re.findall(r"\['([^']+)'\]|\.(\w+)|\[(\d+)\]", path)
            named = [(i, a or b) for i, (a, b, _) in enumerate(parts) if a or b]
            word = named[-1][1] if named else path.split("[")[0].split(".")[0]
            if named and named[-1][0] < len(parts) - 1 and word.endswith("s"):  # an element of `layers`: a Layer
                word = word[:-1]
            name = camel(word)
        return name if name.isidentifier() else "Struct"

    def add_struct(self, name: str, fields: list[tuple[str, str]], kind: str) -> Struct:
        text = " ".join(a for _, a in fields)
        params = sorted((n for n in self.gname + self.extra_names if find_name(text, n) >= 0), key=lambda n: find_name(text, n))
        for st in self.out.structs:
            if st.name == name:
                if st.fields == fields:
                    return st
                name = name + str(sum(s.name.startswith(name) for s in self.out.structs) + 1)
        self.out.structs.append(st := Struct(name, params, fields, kind))
        return st

    def header(self) -> str:
        """The ``def`` line: the signature with the new annotations (the old ones where there is none),
        the defaults as written, the type parameters; on several lines if longer than 100 characters."""
        node = self.src.node if self.src is not None else None
        old: dict[str, ast.expr | None] = {}
        if node is not None:
            a = node.args
            pos = a.posonlyargs + a.args
            for arg, d in [*zip(pos[len(pos) - len(a.defaults) :], a.defaults), *zip(a.kwonlyargs, a.kw_defaults)]:
                old[arg.arg + "="] = d
            for arg in pos + a.kwonlyargs + [x for x in (a.vararg, a.kwarg) if x is not None]:
                old[arg.arg] = arg.annotation
        written = lambda n: _Raw(self.src.seg(old[n])) if old.get(n) is not None else None  # type: ignore[union-attr]  # noqa: E731
        params = []
        for p in self.sig.parameters.values():
            ann = None if p.name in self.unannotated else self.out.params.get(p.name)
            params.append(p.replace(annotation=ann or written(p.name) or p.empty, default=written(p.name + "=") or p.default))
        ret = self.out.returns if not (self.out.returns == "None" and node is not None and node.returns is None) else None
        sig = self.sig.replace(parameters=params, return_annotation=ret or inspect.Signature.empty)
        tps = list(dict.fromkeys([self.src.seg(t) for t in getattr(node, "type_params", [])] + self.out.type_params))  # type: ignore[union-attr]
        tp = f"[{', '.join(tps)}]" if tps else ""
        head = f"{'async def' if isinstance(node, ast.AsyncFunctionDef) else 'def'} {self.f.__name__}{tp}"
        one = f"{head}{sig.format(quote_annotation_strings=False)}:"
        if len(one) + (node.col_offset if node is not None else 0) <= 100:
            return one
        return f"{head}{sig.format(quote_annotation_strings=False, max_width=0).replace(chr(10) + ')', ',' + chr(10) + ')', 1)}:"


_Raw = type("_Raw", (str,), {"__repr__": str.__str__})  # source text, shown as it is in a signature
