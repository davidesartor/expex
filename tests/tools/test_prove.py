"""The prover: shape proofs from annotations alone."""

from collections.abc import Callable
from typing import Any, NamedTuple

import pytest

import functools

import jax
import jax.numpy as jnp
import jax.random as jr

import expex
from expex.core.annotations.spec import StaticSpec
from expex import Dim, Int, Key, Static, f32, f64, fn, i32
from expex.core.annotations.expr import Expr, divisibility
from expex.tools import prove, trace
from expex.tools.prove import format_reports


def status(f, **ex):
    return prove(f, ex or None).status


def test_proved():
    @fn
    def attend[B, T, D](q: f32[B, T, D], k: f32[B, T, D]) -> f32[B, T, T]:
        return jnp.einsum("btd,bsd->bts", q, k)

    r = prove(attend)
    assert r.status == "proved" and r.ok
    assert "proved for all sizes" in str(r)
    assert expex.tools.explain(attend).check.status == "proved"


def test_off_by_one_is_reported_symbolically():
    @fn
    def bad[B, T](x: f32[B, T]) -> f32[B, T]:
        return x[:, 1:]

    r = prove(bad)
    assert r.status == "failed" and not r.ok
    assert "returned     f32[B, T - 1]" in r.detail
    assert "axis 1 of `return` should be T, but is T - 1." in r.detail
    with pytest.raises(AssertionError):
        r.raise_if_failed()


def test_catches_bugs_invisible_at_square_sizes():
    @fn
    def transposed[B, T](x: f32[B, T]) -> f32[B, T]:
        return x.T

    transposed(jnp.ones((3, 3)))  # a concrete test with B == T passes
    assert status(transposed) == "failed"


def test_dtype_mismatch():
    @fn
    def f[D](x: f32[D]) -> i32[D]:
        return x * 2

    r = prove(f)
    assert r.status == "failed" and "expected dtype i32, got f32" in r.detail


def test_derived_dims():
    @fn
    def pad[B, T](x: f32[B, T]) -> f32[B, T + 1]:
        return jnp.pad(x, ((0, 0), (0, 1)))

    @fn
    def half[T](x: f32[2 * T]) -> f32[T]:
        return x[::2]

    @fn
    def wrong[B, T](x: f32[B, T]) -> f32[B, T + 2]:
        return jnp.pad(x, ((0, 0), (0, 1)))

    assert status(pad) == "proved"
    assert status(half) == "proved"
    r = prove(wrong)
    assert r.status == "failed" and "T + 1" in r.detail


def test_where_is_assumed():
    @fn
    def pairs[T, P](x: f32[T]) -> f32[P]:
        assert T >= 2
        return x[1:] - x[:-1]

    assert status(pairs) == "proved"


def test_call_sites_are_proved_too():
    @fn
    def inner[N](a: f32[N], b: f32[N]) -> f32[N]:
        return a + b

    @fn
    def outer[B](x: f32[B]) -> f32[B]:
        return inner(x, x[:-1])

    r = prove(outer)
    assert r.status == "failed"
    assert "inner(): argument `b`" in r.detail
    assert "received     f32[B - 1]" in r.detail


def test_static_needs_default_or_examples():
    @fn
    def a[B, D](x: f32[B, D], n: str) -> f32[B, D]:
        return x if n == "a" else -x

    @fn
    def b[B, D](x: f32[B, D], n: Static[int] = 2) -> f32[B, D]:
        return x * n

    @fn(examples={"n": [1, 3]})
    def c[B, D](x: f32[B, D], n: Static[int]) -> f32[B, D]:
        return x * n

    r = prove(a)
    assert r.status == "unchecked" and 'examples={"n": [...]}' in r.detail
    assert status(b) == "proved"
    assert prove(c).cases == 2 and status(c) == "proved"
    assert status(a, n=["b"]) == "proved"
    assert expex.tools.prove(a, examples={"n": ["a"]}).status == "proved"


def test_plain_python_parameters_are_static_and_get_automatic_examples():
    import enum
    from typing import Literal, NamedTuple

    class Mode(enum.Enum):
        SUM = "sum"
        MEAN = "mean"

    class Cfg(NamedTuple):
        heads: int = 2
        scale: float = 1.0

    @fn
    def split[T, D](x: f32[T, D], heads: int, flip: bool, how: Literal["a", "b"], mode: Mode, cfg: Cfg) -> f32[heads, T]:
        assert D % heads == 0
        y = x.reshape(x.shape[0], heads, x.shape[1] // heads).sum(-1).T
        return -y if flip else y * cfg.scale

    for name in ("heads", "flip", "how", "mode", "cfg"):
        assert isinstance(split.params[name].spec, StaticSpec), name
    r = prove(split)
    assert r.status == "proved" and r.cases == 2 * 2 * 2 * 2 * 1


def test_failure_names_the_static_case():
    @fn(examples={"n": [1, 2]})
    def rep[T](x: f32[T], n: Static[int]) -> f32[2 * T]:
        return jnp.tile(x, n)

    r = prove(rep)
    assert r.status == "failed" and "with n=1:" in r.detail


def test_reshape_needs_its_constraint():
    def heads[B, D](x: f32[B, D], n: Static[int] = 2) -> f32[B, D]:
        b, d = x.shape
        return x.reshape(b, n, d // n).reshape(b, d)

    # Without the constraint the function is wrong for odd D, and the prover says so.
    r = prove(fn(heads))
    assert r.status == "error" and "assert" in r.detail
    # With it, the reshape is provably size-preserving.
    def heads_even[B, D](x: f32[B, D], n: Static[int] = 2) -> f32[B, D]:
        assert D % 2 == 0
        b, d = x.shape
        return x.reshape(b, n, d // n).reshape(b, d)

    assert status(fn(heads_even)) == "proved"


def test_reshape_is_validated_symbolically():
    # JAX itself accepts this for symbolic sizes; the prover must not.
    @fn
    def grow[B, D, E](x: f32[B, D]) -> f32[B, E]:
        b, d = x.shape
        return x.reshape(b, d + 1)

    assert status(grow) in ("error", "failed")


def test_spot_check_when_symbolic_trace_is_inconclusive():
    @fn
    def branchy[T](x: f32[T]) -> f32[T]:
        if x.shape[0] + 1 == 7:  # no constraint JAX takes says when this holds
            return x * 2
        return x

    r = prove(branchy)
    assert r.status == "spot-checked" and r.ok
    assert "could not be proved for all sizes" in r.detail
    assert "the comparison `T + 1 == 7` holds for some sizes and not for others" in r.detail
    assert "test_prove.py:" in r.detail and "`if x.shape[0] + 1 == 7:" in r.detail


def test_a_comparison_of_sizes_is_proved_region_by_region():
    @fn
    def branchy[T](x: f32[T]) -> f32[T]:
        if x.shape[0] > 4:  # shape-dependent Python control flow: T >= 5, and 4 >= T
            return x * 2
        return x

    assert prove(branchy).status == "proved"


def test_spot_check_still_finds_failures():
    @fn
    def branchy[T](x: f32[T]) -> f32[T]:
        if x.shape[0] > 4:
            return x[1:]
        return x

    assert status(branchy) == "failed"


def test_size_one_is_tried():
    @fn
    def squeezed[B, T](x: f32[B, T]) -> f32[B, T]:
        return x.squeeze() + 0  # drops axes of size 1

    r = prove(squeezed)
    assert r.status == "failed" and "B=1, T=1" in "".join(r.notes)

    @fn
    def diff_max[T](x: f32[T]) -> f32:
        return jnp.max(x[1:] - x[:-1])  # empty for T == 1

    assert status(diff_max) == "error"

    @fn
    def diff_max2[T](x: f32[T]) -> f32:
        assert T >= 2
        return jnp.max(x[1:] - x[:-1])

    assert status(diff_max2) == "proved"


def test_untraceable_function_is_an_error_with_hint():
    @fn(rewrite_control_flow=False)
    def relu[B](x: f32[B]) -> f32[B]:
        if x.sum() > 0:
            return x
        return -x

    r = prove(relu)
    assert r.status == "error"
    assert "TracerBoolConversionError" in r.detail and "jnp.where" in r.detail


def test_variadic_ranks():
    @fn
    def ok[*Batch, T](x: f32[*Batch, T], y: f32[*Batch]) -> f32[*Batch]:
        return x.sum(-1) + y

    @fn
    def bad[*Batch, T](x: f32[*Batch, T]) -> f32[*Batch]:
        return x.sum(0)

    assert prove(ok).cases == 3 and status(ok) == "proved"
    r = prove(bad)
    assert r.status == "failed" and "*Batch of rank 1" in r.detail


class Params[D](NamedTuple):
    w: f32[D, D]
    b: f32[D]


class RGB(Dim, size=3): ...


def test_structs_keys_containers_and_64_bit():
    @fn
    def dense[B, D](p: Params[D], x: f32[B, D]) -> tuple[f32[B, D], f32]:
        return x @ p.w + p.b, jnp.sum(x)

    @fn
    def noise[D](x: f32[D], key: Key) -> f32[D]:
        return x + jr.normal(key, x.shape)

    @fn
    def legacy[D](x: f32[D], key: Key) -> f32[D]:
        assert key.shape == (2,)
        return x

    @fn
    def dbl[D](x: f64[D]) -> f64[D]:
        return x * 2

    @fn
    def gray[H, W](img: f32[H, W, RGB]) -> f32[H, W]:
        return img.mean(-1)

    @fn
    def opt[D](x: f32[D], m: f32[D] | None = None) -> f32[D]:
        return x if m is None else x * m

    @fn
    def lst[*R, D](xs: list[f32[D]], d: dict[str, f32[D]], e: f32[*R, D]) -> f32[D]:
        return sum(xs)  # type: ignore[return-value]

    for f in (dense, noise, legacy, dbl, gray, opt, lst):
        assert status(f) == "proved", prove(f)


def test_output_only_dim_is_free():
    @fn
    def f[B, K](x: f32[B]) -> tuple[f32[B, K], f32[K]]:
        return jnp.stack([x, x], -1), jnp.ones(2)

    @fn
    def g[B, K](x: f32[B]) -> tuple[f32[B, K], f32[K]]:
        return jnp.stack([x, x], -1), jnp.ones(3)

    assert status(f) == "proved"
    assert status(g) == "failed"


def test_methods():
    class M:
        @fn
        def call[D](self, x: f32[D]) -> f32[D]:
            return x

        @fn
        def bad[D](self, x: f32[D]) -> f32[D]:
            return x[1:]

    r = prove(M.call)
    assert r.status == "unchecked" and "prove(instance.method)" in r.detail
    assert prove(M().call).status == "proved"
    assert prove(M().bad).status == "failed"


def test_unannotated_parameter():
    @fn
    def f[D](x: f32[D], scale) -> f32[D]:
        return x * scale

    assert status(f) == "unchecked"
    assert status(f, scale=[2.0]) == "proved"
    with pytest.raises(TypeError, match="unknown parameter"):
        prove(f, {"nope": [1]})


def test_checked_false_is_still_proved():
    @fn
    def bad[T](x: f32[T]) -> f32[T]:
        return x[1:]

    assert status(bad) == "failed"


def test_jit_functions_are_proved_without_compiling():
    calls = []

    @functools.partial(jax.jit, static_argnames="n")
    @fn
    def f[T](x: f32[T], n: Static[int] = 2) -> f32[T]:
        calls.append(n)
        return x * n

    assert status(f) == "proved"
    assert f._cache_size() == 0


def test_format_reports():
    @fn
    def good[T](x: f32[T]) -> f32[T]:
        return x

    @fn
    def bad[T](x: f32[T]) -> f32[T]:
        return x[1:]

    text = format_reports([prove(good), prove(bad)])
    assert "ok  " in text and "FAIL" in text
    assert "2 functions: 1 proved, 1 failed" in text


def test_sizes_can_refer_to_static_arguments():
    @fn(examples={"heads": [1, 2, 4]})
    def split[T, D](x: f32[T, D], heads: Static[int]) -> f32[heads, T, D // heads]:
        assert D % heads == 0
        t, d = x.shape
        return x.reshape(t, heads, d // heads).transpose(1, 0, 2)

    assert split(jnp.ones((5, 8)), 4).shape == (4, 5, 2)
    with pytest.raises(expex.ShapeError, match=r"constraint `D % heads == 0` is violated \(D=8, heads=3\)"):
        split(jnp.ones((5, 8)), 3)
    r = prove(split)
    assert r.status == "proved" and r.cases == 3, r

    @fn(examples={"n": [3]})
    def wrong[T](x: f32[T], n: Static[int]) -> f32[n, T]:
        return jnp.stack([x] * (n + 1))

    with pytest.raises(expex.ShapeError, match=r"axis 0 should be n = 3 \(with n=3\), but is 4"):
        wrong(jnp.ones(2), 3)
    assert status(wrong) == "failed"

    @fn
    def default[T](x: f32[T], n: Static[int] = 2) -> f32[n, T]:
        return jnp.stack([x] * n)

    assert default(jnp.ones(3)).shape == (2, 3)
    assert status(default) == "proved"


def test_unknown_name_in_expression_is_rejected():
    with pytest.raises(TypeError, match="uses Q, which is not defined"):

        @fn
        def f[T](x: f32[T]) -> f32[Q + 1]: ...


def test_ellipsis_is_proved_at_several_ranks():
    @fn
    def first[D](x: f32[..., D]) -> f32[D]:
        return x[0]

    assert not expex.tools.prove(first).ok


@fn
def zeros(n: int) -> f32[n]:
    return jnp.zeros(n)


@fn
def at(x: f32[...], start: Int) -> f32:
    return jax.lax.dynamic_index_in_dim(x, start, keepdims=False)


@fn
def padded[T](x: f32[T]) -> f32[T]:
    return x + zeros(T) + at(x, T - 1)


def test_sizes_passed_on_as_values_are_proved():
    # under the prover T is symbolic: it failed the `int` and `Int` checks
    assert expex.tools.prove(padded).status == "proved", str(expex.tools.prove(padded))


@expex.struct
class Out[A]:
    logits: f32[A]
    value: f32


@expex.fn
def evaluate[A, E](model: Callable[..., tuple[Out[A], f32[E]]], params: Any, x: f32[E], prior: f32[A]) -> f32[A]:
    out, y = model(params, x)
    return out.logits + prior * out.value + y.sum()


type Pick = Callable[..., i32]


@expex.fn
def pick_twice[N](choose: Pick, x: f32[N]) -> f32:
    return x[choose(x)] + x[choose(x)]


@expex.fn
def draw[N](make_key: Callable[..., Key], x: f32[N]) -> f32[N]:
    return x + jr.uniform(make_key(), (N,))


def test_a_callable_with_a_declared_result_is_proved_for_any_such_function():
    # a Static callable without a default was skipped ("the prover cannot invent
    # a value"); now the prover stands in a function returning the declared result
    report = expex.tools.prove(evaluate, examples={"params": None})
    assert report.status == "proved", report
    assert expex.tools.prove(pick_twice).status == "proved"  # through a type alias
    assert expex.tools.prove(draw).status == "proved"  # a function returning a key


@expex.fn
def wrong[A, E](model: Callable[..., f32[E]], x: f32[E], prior: f32[A]) -> f32[A]:
    return model(x) + prior  # E + A: not the same size


def test_the_stand_in_keeps_the_declared_sizes():
    report = expex.tools.prove(wrong)
    assert report.status != "proved" and "incompatible shapes" in str(report)


@expex.fn
def running[T](x: f32[T]) -> f32[T]:
    total, out = 0.0, []
    for t in range(T):
        if T + 1 == 7:  # a Python comparison of a size: inconclusive while proving
            total = total + x[t]
        out.append(total)
    return jnp.asarray(out)


@expex.fn
def running_split[T](x: f32[T]) -> f32[T]:
    total, out = 0.0, []
    for t in range(T):
        if T > 1:  # proved region by region: T >= 2, and 1 >= T
            total = total + x[t]
        out.append(total)
    return jnp.asarray(out)


def test_a_loop_of_symbolic_length_reports_the_error_inside_it():
    # staging the loop failed on the comparison; the fallback to unrolling then
    # failed on its own warning, `'T' > '16'`, and the report named that instead
    report = str(expex.tools.prove(running))
    assert "`T + 1 == 7`" in report and "> 16" not in report and "'16'" not in report
    assert "`if T + 1 == 7:" in report
    assert expex.tools.prove(running_split).status == "proved"


@fn
def encode[X](x: f32[X], lo: int, hi: int) -> f32[X * (1 + hi - lo)]:
    assert lo <= hi
    return jnp.concatenate([x, *[x * 2.0**i for i in range(lo, hi)]])


def test_the_prover_skips_static_values_the_asserts_rule_out():
    # lo=2, hi=1 violates `lo <= hi`: that combination made the whole report "unchecked"
    report = expex.tools.prove(encode)
    assert report.status == "proved", str(report)
    assert report.cases == 3


@expex.struct
class Lin[I, O]:
    w: f32[I, O]


@expex.module
class Encoded[P, W]:
    first: Lin[P, W]
    skip: Lin[W + P, W]
    deg: int = 2

    def __call__(self, x: f32[3]) -> f32[W]:
        assert P == 3 * (1 + 2 * self.deg)  # P is fixed by a static field
        e = jnp.concatenate([x, *[f(2.0**i * x) for i in range(self.deg) for f in (jnp.sin, jnp.cos)]])
        return jnp.concatenate([e @ self.first.w, e]) @ self.skip.w


def test_a_size_an_assert_fixes_from_static_fields_is_proved():
    # the prover kept P symbolic (and tried random concrete sizes, none of them 15)
    model = Encoded(Lin(jnp.ones((15, 4))), Lin(jnp.ones((19, 4))))
    assert model(jnp.ones(3)).shape == (4,)
    report = expex.tools.prove(Encoded.__call__)
    assert report.status == "proved", str(report)


@expex.module
class Viewed[W, V]:
    w: f32[W, W]
    condition: Lin[W + V, W]  # V only in a sum
    deg: int = 2

    def __call__(self, h: f32[W]) -> f32[W]:
        assert V == 3 * self.deg
        return jnp.concatenate([h @ self.w, jnp.ones(V)]) @ self.condition.w

    def twice(self, h: f32[W]) -> f32[W]:
        return self(self(h))  # no argument has V on its own


def test_a_size_in_a_sum_is_solved_when_the_rest_is_symbolic():
    # `twice` passes self on: its `W + V` axis is `W + 6` with W symbolic, and
    # V could not be solved for ("cannot determine V from `W + V`")
    assert Viewed(jnp.ones((4, 4)), Lin(jnp.ones((10, 4)))).twice(jnp.ones(4)).shape == (4,)
    report = expex.tools.prove(Viewed.twice)
    assert report.status == "proved", str(report)


@expex.fn
def patches[H, W, P](image: f32[H, W], patch: f32[P]) -> f32[G, P, W]:
    G = H // P
    assert H % P == 0
    return expex.rearrange(image, to=(G, P, W))


def test_a_size_divisible_by_another_size_is_proved():
    # `H % P == 0` was only used when P was a number, so splitting H into
    # (H // P, P) was spot-checked instead of proved
    assert patches(jnp.ones((6, 5)), jnp.ones(3)).shape == (2, 3, 5)
    assert expex.tools.prove(patches).status == "proved", str(expex.tools.prove(patches))


@expex.fn
def both[H, P, Q](x: f32[H], p: f32[P], q: f32[Q]) -> f32[H]:
    assert H % P == 0 and H % Q == 0
    return x


@expex.fn
def cycle[H, P](x: f32[H], p: f32[P]) -> f32[H]:
    assert H % P == 0 and P % H == 0
    return x


def test_only_one_divisor_size_per_name_and_no_cycles():
    # tracing H as P·Q·n, or H as P·n with P as H·m, would prove the function
    # for fewer sizes than the constraints allow
    assert list(trace.multiples(both, {}).items()) == [("H", "P")]
    assert len(trace.multiples(cycle, {})) == 1
    assert trace.multiples(patches, {}) == {"H": "P"}
    assert expex.tools.prove(both).status == "proved" and expex.tools.prove(cycle).status == "proved"


def test_divisibility_by_a_number_or_a_size():
    assert divisibility(Expr("K % n == 0", constraint=True), {"n": 4}, {"K", "n"}) == ("K", 4)
    assert divisibility(Expr("K % P == 0", constraint=True), {}, {"K", "P"}) == ("K", "P")
    assert divisibility(Expr("K % P == 0", constraint=True), {}, {"K"}) is None


def test_a_divisor_size_not_built_in_stays_a_constraint():
    # the second divisor of `both` is not built into the traced sizes, so it is
    # passed on to JAX as a constraint, as before
    assert trace.constraints(both, {}) == (["mod(H, Q) == 0"], [])


@fn
def half_angles[T, K](x: f32[T, K]) -> f32[T, K]:
    assert K % 2 == 0
    angles = jnp.arange(T)[:, None] * jnp.sin(jnp.arange(0, K, 2) / K)[None, :]
    return x * jnp.tile(jnp.sin(angles), 2)


def test_divisibility_is_proved():
    assert expex.tools.prove(half_angles).status == "proved"


def test_a_proof_names_the_sizes_that_were_numbers():
    @fn
    def split[T, H, K](x: f32[T, H * K], heads: H = 2) -> f32[H, T, K]:
        return x.reshape(x.shape[0], heads, -1).transpose(1, 0, 2)

    @fn
    def rows[T](x: f32[T], n: int) -> f32[n, T]:
        return jnp.tile(x, (n, 1))

    r = prove(split)
    assert r.status == "proved" and r.specialised == {"H": (2,)}
    assert str(r).endswith("proved for all sizes >= 1, with H=2")  # a reshape to -1 has no answer at size 0
    r = prove(rows)
    assert r.specialised == {"n": (1, 2)} and r.verdict == "proved for all sizes, with n=1 or 2 (2 cases)"
    assert prove(half_angles).specialised == {}


def test_a_proof_says_when_it_starts_at_size_one():
    @fn
    def peak[T](x: f32[T]) -> f32:
        return x.max()

    @fn
    def double[T](x: f32[T]) -> f32[T]:
        return x * 2

    @fn
    def step[T](x: f32[T]) -> f32[T - 1]:
        assert T >= 2
        return x[1:] - x[:-1]

    r = prove(peak)
    assert r.status == "proved" and r.empty.startswith("at sizes T=0: ") and "zero-size" in r.empty
    assert str(r).endswith("proved for all sizes >= 1")
    assert prove(double).empty == "" and str(prove(double)).endswith("proved for all sizes")
    assert prove(step).empty == ""  # its assert leaves size 0 out
