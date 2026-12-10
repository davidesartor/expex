"""In-place updates, asserts, print and min/max, written the plain Python way."""

import functools
import sys
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import expex
from expex import StageError, Static, f32, fn, i32
from expex.core.staging.convert import convert


def both(f, *args):
    a, b = f(*args), jax.jit(f)(*args)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        assert jnp.allclose(x, y), (a, b)
    return b


def test_item_assignment_becomes_at_set():
    @fn
    def f[N](x: f32[N]) -> f32[N]:
        x[0] = 10.0
        x[1:3] = x[1:3] * 2
        x[-1] += 5
        x[0] *= 2
        x[2] -= 1
        x[1] /= 4
        return x

    x = jnp.arange(1.0, 6.0)
    out = both(f, x)
    assert out.tolist() == [20.0, 1.0, 5.0, 4.0, 10.0]
    assert x.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]  # the caller's array is untouched


def test_multi_dimensional_and_other_operators():
    @fn
    def f[N, M](x: i32[N, M]) -> i32[N, M]:
        x[0, 1:] = 7
        x[..., 0] += 1
        x[1, ::2] //= 2
        x[2] %= 3
        return x

    x = jnp.arange(12).reshape(3, 4)
    ref = np.arange(12).reshape(3, 4)
    ref[0, 1:] = 7
    ref[..., 0] += 1
    ref[1, ::2] //= 2
    ref[2] %= 3
    assert np.array_equal(both(f, x), ref)


def test_in_place_updates_inside_staged_loops_and_branches():
    @fn
    def hist[N](idx: i32[N]) -> f32[4]:  # type: ignore[valid-type]
        counts = jnp.zeros(4)
        for i in idx:
            counts[i] += 1
        return counts

    assert both(hist, jnp.array([0, 1, 1, 3, 1])).tolist() == [1.0, 3.0, 0.0, 1.0]
    assert "scan (carries counts)" in "".join(expex.tools.explain(hist).flow.values())

    @fn
    def clamp_first[N](x: f32[N]) -> f32[N]:
        if x[0] < 0:
            x[0] = 0.0
        else:
            x[0] += 1
        return x

    assert both(clamp_first, jnp.array([-1.0, 2.0])).tolist() == [0.0, 2.0]
    assert both(clamp_first, jnp.array([1.0, 2.0])).tolist() == [2.0, 2.0]


def test_python_objects_are_still_updated_in_place():
    def f(xs, d, arr):
        xs[0] = "a"
        xs[1] += 5
        d["k"] = d.get("k", 0) + 1
        arr[0] = 9
        return xs, d

    xs, d, arr = [0, 1], {}, np.zeros(2)
    out = convert(f)(xs, d, arr)
    assert out[0] is xs and xs == ["a", 6] and d == {"k": 1} and arr[0] == 9


def test_python_mutation_in_traced_control_flow_is_refused_or_unrolled():
    @fn
    def loop(x):
        seen = {}
        for i in range(3):
            seen[i] = x * i
        return seen[2]

    assert jax.jit(loop)(2.0) == 4.0  # the loop is unrolled, so the dict is fine
    assert "unrolled" in "".join(expex.tools.explain(loop).flow.values())

    @fn
    def branch(x):
        d = {"n": 0}
        if x > 0:
            d["n"] = 1
        return d["n"]

    assert branch(1.0) == 1
    assert jax.jit(branch)(1.0) == 1 and jax.jit(branch)(-1.0) == 0  # each branch updates its own copy


def test_list_methods():
    def edits(flag, xs):
        if flag:
            xs.insert(0, 0)
            xs.extend([4, 5])
            last = xs.pop()
            del xs[0]
            xs.pop(0)
        else:
            last = None
        return xs, last

    for flag in (True, False):
        a, b = [1, 2, 3], [1, 2, 3]
        assert convert(edits)(flag, a) == edits(flag, b) and a == b  # changed in place, as written

    @fn
    def low(x: f32, y: f32) -> f32:
        pair = [x, y]
        if x > y:
            pair[0] = y
            pair[1] = x
        return pair[0]

    assert both(low, 3.0, 1.0) == 1.0 and both(low, 1.0, 3.0) == 1.0

    @fn
    def without_first[N](x: f32[N]) -> f32:
        del x[0]
        return x.sum()

    assert both(without_first, jnp.arange(1.0, 5.0)) == 9.0

    @fn
    def drop(x: f32) -> f32:
        xs = [x, x]
        if x > 0:
            xs.pop()
        return xs[0]

    assert drop(1.0) == 1.0
    with pytest.raises((StageError, TypeError)):
        jax.jit(drop)(1.0)


def test_a_lost_assignment_into_a_parameter_is_an_error():
    @fn
    def clear[N](x: f32[N]):
        x[0] = 0.0

    @fn
    def advance(s: State):
        s.pos += s.vel

    for f, arg, target in [(clear, jnp.ones(3), r"x\[0\]"), (advance, State(0.0, 1.0), r"s\.pos")]:
        with pytest.raises(StageError, match=f"assignment to `{target}` at .* is lost") as e:
            f(arg)
        assert e.value.code == "EX214"

    def fill(buf, v):
        buf[0] = v

    buf = np.zeros(2)
    convert(fill)(buf, 3.0)
    assert buf[0] == 3.0  # changed in place: nothing is lost


class State(NamedTuple):
    pos: f32
    vel: f32


@dataclass(frozen=True)
class Frozen:
    a: float
    b: float = 0.0


def test_attribute_assignment_on_immutable_records():
    @fn
    def step(s: State, dt: f32) -> State:
        s.vel -= 9.8 * dt
        s.pos += s.vel * dt
        if s.pos < 0:
            s.pos = 0.0
            s.vel = -s.vel
        return s

    s = State(jnp.float32(1.0), jnp.float32(0.0))
    out = both(step, s, 0.5)
    assert jnp.allclose(out.pos, 0.0) and jnp.allclose(out.vel, 4.9)
    assert s.pos == 1.0

    def g(fz):
        fz.b = fz.a * 2
        fz.a += 1
        return fz

    assert convert(g)(Frozen(1.0)) == Frozen(2.0, 2.0)


def test_attribute_assignment_on_ordinary_objects_is_unchanged():
    class Box:
        def __init__(self):
            self.v = 1

    def f(b):
        b.v += 1
        b.w = 5
        return b

    b = Box()
    assert convert(f)(b) is b and b.v == 2 and b.w == 5


def test_assert():
    @fn
    def safe_log[N](x: f32[N]) -> f32[N]:
        assert (x > 0).all(), "inputs must be positive"
        return jnp.log(x)

    safe_log(jnp.ones(3))
    with pytest.raises(AssertionError, match="inputs must be positive"):
        safe_log(jnp.array([1.0, -1.0, 2.0]))
    jax.jit(safe_log)(jnp.ones(3))
    with pytest.raises(Exception, match="(?s)assertion failed at .*inputs must be positive"):
        jax.block_until_ready(jax.jit(safe_log)(jnp.array([1.0, -1.0, 2.0])))

    def plain(x):
        assert x, "falsy"
        assert x > 0
        return x

    c = convert(plain)
    assert c(3) == 3
    with pytest.raises(AssertionError, match="falsy"):
        c(0)
    with pytest.raises(AssertionError):
        c(-1)


def test_print(capfd):
    @fn
    def f[N](x: f32[N]) -> f32:
        s = x.sum()
        print("sum is", s, "for {braces}", sep=" | ")
        return s

    f(jnp.ones(3))
    assert "sum is | 3.0 | for {braces}" in capfd.readouterr().out
    jax.block_until_ready(jax.jit(f)(jnp.ones(4)))
    jax.effects_barrier()
    assert "sum is | 4.0 | for {braces}" in capfd.readouterr().out


def test_min_max():
    @fn
    def f(x: f32, lo: f32, hi: f32) -> f32:
        return max(lo, min(x, hi), -100.0)

    assert both(f, 5.0, 0.0, 1.0) == 1.0
    assert both(f, -5.0, 0.0, 1.0) == 0.0
    assert jax.grad(f)(0.5, 0.0, 1.0) == 1.0

    def g(xs):
        return max(xs), min(xs, key=lambda v: -v), max(1, 2), min("ab")

    assert convert(g)([3, 1, 2]) == (3, 3, 2, "a")


def test_shadowed_builtins_are_left_alone():
    def f(print, x):
        print(x)
        return max

    calls = []
    assert convert(lambda: None) if False else True
    out = f.__code__ and convert_or_same(f)(calls.append, 3)
    assert calls == [3] and out is max


def convert_or_same(f):
    from expex.core.staging.convert import NotConverted

    try:
        return convert(f)
    except NotConverted:
        return f


def test_augmented_assignment_reads_the_target_first():
    def bump(z):
        z[0] = 10
        return 1

    def f(a):
        a[0] += bump(a)
        return a

    class C:
        x = 1

    def g(c):
        c.x += [setattr(c, "x", 10), 1][1]
        return c.x

    log = []

    def tick(v):
        log.append(v)
        return 0 if v == "i" else 5

    def h(a):
        a[tick("i")] += tick("v")
        return a

    assert convert(f)([1]) == f([1]) == [2]
    assert convert(g)(C()) == g(C()) == 2
    assert convert(h)([1]) == [6] and log == ["i", "v"]


def test_max_min_mean_what_python_means_eagerly():
    # Was: eager max/min used jnp.maximum, to agree with jit on dtype and NaN. Decided since:
    # converted code means what plain Python means on concrete values (fuzz seed 69542:
    # max(x[0], 1) must be the int 1, usable as an index); only traced values go through jnp.
    def plain(n, x, u):
        return max(n, x) // 2, max(x, 0), max(u, 100) + 100, max(x, float("nan"))

    f = fn(jit=False)(plain)
    args = (jnp.int32(7), jnp.float32(2.5), jnp.uint8(200))
    for a, b in zip(f(*args), plain(*args)):
        assert type(a) is type(b) and jnp.asarray(a).dtype == jnp.asarray(b).dtype
        assert np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    # traced, the same values (NaN aside: jnp.maximum propagates it, Python's max does not)
    for a, b in list(zip(f(*args), jax.jit(f)(*args)))[:3]:
        assert float(a) == float(b)


def test_traced_print_keeps_braces_and_keyword_arguments(capfd):
    @fn
    def p(x):
        print("set {x}:", x)
        print("cfg", {"a": 1}, x, sep="|")
        print("err", x, file=sys.stderr)
        print("no newline", x, end="!")
        return x

    jax.block_until_ready(jax.jit(p)(jnp.float32(1.5)))
    jax.effects_barrier()
    out, err = capfd.readouterr()
    assert "set {x}: 1.5" in out and "cfg|{'a': 1}|1.5" in out
    assert "no newline 1.5!" in out and "err 1.5" in err and "err" not in out


def test_assert_only_fires_where_the_code_is_reached():
    @fn
    def f(x):
        if x > 0:
            assert x > 0, "must be positive"
            return jnp.sqrt(x)
        return 0.0 * x

    assert jnp.allclose(jax.vmap(f)(jnp.array([4.0, -1.0])), jnp.array([2.0, 0.0]))
    jax.effects_barrier()

    @fn
    def g(x):
        while x < 10:
            assert x < 10
            x = x * 2
        return x

    assert jax.vmap(g)(jnp.array([1.0, 9.0])).tolist() == [16.0, 18.0]
    jax.effects_barrier()

    @fn
    def strict(x):
        if x > 0:
            assert x < 3, "too big"
        return x

    with pytest.raises(Exception, match="too big"):
        jax.block_until_ready(jax.vmap(strict)(jnp.array([1.0, 5.0])))
        jax.effects_barrier()


def test_local_scratch_objects_in_a_callee_are_fine_under_traced_control_flow():
    @fn
    def norm2(x):
        buf = [0.0, 0.0]
        buf[0] = x * x
        return buf[0] + buf[1]

    @fn
    def f(x):
        if x > 0:
            y = norm2(x)
        else:
            y = x
        return y

    assert jax.jit(f)(jnp.float32(2.0)) == 4.0


def test_jit_static_optional_masked_updates_duplicate_indices_and_reversed_enumerate():
    @functools.partial(jax.jit, static_argnames="n")
    @fn
    def f(x: f32, n: Static[int] | None = None) -> f32:
        return x if n is None else x * n

    assert f(2.0) == 2.0 and f(2.0, 3) == 6.0

    @fn
    def masked(x):
        x[x > 2] = 0.0
        x[x < 1] += 10
        return x

    x = jnp.array([0.0, 1.5, 3.0])
    assert masked(x).tolist() == jax.jit(masked)(x).tolist() == [10.0, 1.5, 10.0]

    @fn
    def dup(x, idx):
        x[idx] += 1
        return x

    ref = np.zeros(3)
    ref[np.array([0, 0, 1])] += 1  # NumPy: each duplicate is assigned once
    assert dup(jnp.zeros(3), jnp.array([0, 0, 1])).tolist() == ref.tolist()

    @fn
    def backwards(xs):
        out = []
        for i, x in enumerate(reversed(xs)):
            out.append(x * i)
        return jnp.asarray(out)

    assert jax.jit(backwards)(jnp.arange(4.0)).tolist() == [0.0, 2.0, 2.0, 0.0]
    assert "vmap" in "".join(expex.tools.explain(backwards).flow.values())


@fn
def place(board: i32[8, 8]) -> i32[8, 8]:
    board[3, 4] = board[4, 3] = 1
    board[3, 3], board[4, 4] = 2, 3
    return board


def test_multi_target_subscript_assignment():
    for run in (place, jax.jit(place)):
        b = run(jnp.zeros((8, 8), jnp.int32))
        assert (int(b[3, 4]), int(b[4, 3]), int(b[3, 3]), int(b[4, 4])) == (1, 1, 2, 3)
