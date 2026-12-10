"""More plain Python on traced values: breakpoints, f-strings, dicts, match, try, in-place methods."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import expex
from expex import StageError, fn
from expex.core.staging.convert import convert


def both(f, *args, **static):
    """The converted function, eager and jitted: the two must agree."""
    g = convert(f)
    a, b = g(*args, **static), jax.jit(lambda *xs: g(*xs, **static))(*args)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        assert jnp.allclose(x, y), (a, b)
    return b


# ---- breakpoint ------------------------------------------------------------


def test_breakpoint_on_traced_values_stops_at_run_time(monkeypatch):
    hits = []
    monkeypatch.setattr(jax.debug, "breakpoint", lambda *a, **k: hits.append("traced"))
    monkeypatch.setattr("sys.breakpointhook", lambda *a, **k: hits.append("eager"))

    def f(x):
        if x > 0:
            x = x * 2
        breakpoint()
        return x

    g = convert(f)
    assert g(jnp.float32(1.0)) == 2.0
    assert jax.jit(g)(jnp.float32(1.0)) == 2.0
    assert hits == ["eager", "traced"]


# ---- f-strings -------------------------------------------------------------


def test_fstrings_with_traced_values_are_formatted_at_run_time(capfd):
    def f(x, name):
        if x > 0:
            x = x + 1
        print(f"{name}: loss={x:.3f} {x!r:>8} done")
        return x

    g = convert(f)
    g(jnp.float32(1.0), "eager")
    assert (
        capfd.readouterr().out
        == f"eager: loss={2.0:.3f} {jnp.float32(2.0)!r:>8} done\n"
    )
    jax.jit(lambda x: g(x, "jit"))(jnp.float32(1.0))
    jax.effects_barrier()
    assert capfd.readouterr().out == f"jit: loss=2.000 {jnp.float32(2.0)!r:>8} done\n"


def test_fstrings_in_raise_and_assert_messages():
    def check(x):
        if x < 0:
            raise ValueError(f"negative: {x:.1f}")
        assert x < 10, f"too large: {x}"
        return x

    g = jax.jit(convert(check))
    assert g(1.0) == 1.0
    with pytest.raises(Exception, match="negative: -2.0"):
        g(-2.0)
        jax.effects_barrier()
    with pytest.raises(Exception, match="too large: 11.0"):
        g(11.0)
        jax.effects_barrier()
    with pytest.raises(ValueError, match="negative: -2.0"):
        convert(check)(-2.0)


def test_fstrings_without_traced_values_are_plain_strings():
    def f(n, x):
        label = f"{n:03d}|{x!r}|{n=}"
        if x:
            label += "!"
        return label

    assert convert(f)(7, "a") == "007|'a'|n=7!"
    assert type(convert(f)(7, "")) is str


# ---- dicts -----------------------------------------------------------------


def test_dict_items_are_updated_in_traced_flow():
    def f(x):
        stats = {"sum": jnp.zeros(()), "max": jnp.zeros(())}
        for v in x:
            stats["sum"] += v
            if v > stats["max"]:
                stats["max"] = v
        return stats

    out = both(f, jnp.array([1.0, 5.0, 2.0]))
    assert out["sum"] == 8.0 and out["max"] == 5.0


def test_a_dict_from_outside_is_not_changed_by_a_traced_branch():
    def f(d, x):
        if x > 0:
            d["a"] = x
        return d

    d = {"a": jnp.zeros(())}
    out = jax.jit(convert(f))(d, 3.0)
    assert out["a"] == 3.0 and d["a"] == 0.0


# ---- return inside try / with ----------------------------------------------


class Scope:
    def __init__(self):
        self.closed = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed += 1
        return False


def test_return_inside_with_is_converted():
    def f(x, scope):
        with scope:
            if x > 0:
                return x * 2
            x = x - 1
        return x

    for v in (3.0, -3.0):
        assert both(f, jnp.float32(v), scope=Scope()) == f(v, Scope())
    scope = Scope()
    assert convert(f)(1.0, scope) == 2.0 and scope.closed == 1


def test_return_inside_try_is_converted():
    def f(x):
        try:
            if x > 0:
                return x * 2
            y = x - 1
        finally:
            pass
        return y

    for v in (3.0, -3.0):
        assert both(f, jnp.float32(v)) == f(v)


def test_return_inside_with_inside_a_loop():
    def f(xs, scope):
        for x in xs:
            with scope:
                if x > 2:
                    return x
        return -1.0

    assert both(f, jnp.array([1.0, 3.0, 5.0]), scope=Scope()) == 3.0
    assert both(f, jnp.array([1.0, 2.0]), scope=Scope()) == -1.0


# ---- list lengths ----------------------------------------------------------


def test_a_list_of_two_lengths_after_a_traced_if_is_explained():
    def f(x):
        out = []
        if x > 0:
            out.append(x)
        else:
            out.append(x)
            out.append(-x)
        return out

    assert len(convert(f)(1.0)) == 1
    with pytest.raises(
        StageError, match="1 item in one branch .* and 2 in the other"
    ) as e:
        jax.jit(convert(f))(1.0)
    assert e.value.code == "EX205"


def test_both_branches_of_a_traced_if_may_append():
    def f(x):
        out = [x]
        if x > 0:
            out.append(x * 2)
        else:
            out.append(-x)
        return out

    assert [float(v) for v in both(f, jnp.float32(3.0))] == [3.0, 6.0]
    assert [float(v) for v in both(f, jnp.float32(-3.0))] == [-3.0, 3.0]


# ---- in-place methods -----------------------------------------------------


def test_inplace_array_methods():
    def f(x, y):
        x.sort()
        if x[0] < 0:
            y.fill(2.0)
        return x, y

    x, y = np.array([3.0, -1.0, 2.0]), np.zeros(2)
    want = f(x.copy(), y.copy())
    got = both(f, jnp.asarray(x), jnp.asarray(y))
    assert np.allclose(got[0], want[0]) and np.allclose(got[1], want[1])
    got = convert(f)(x.copy(), y.copy())
    assert np.allclose(got[0], want[0]) and np.allclose(got[1], want[1])


def test_list_methods_in_a_traced_branch():
    def f(x):
        xs = [x, x + 1, x + 2]
        if x > 0:
            xs.reverse()
        return xs

    assert [float(v) for v in both(f, jnp.float32(1.0))] == [3.0, 2.0, 1.0]
    assert [float(v) for v in both(f, jnp.float32(-1.0))] == [-1.0, 0.0, 1.0]


# ---- match -----------------------------------------------------------------


def kind(x, mode):
    match mode:
        case 0:
            y = x
        case 1 | 2:
            y = x * 2
        case other if other > 10:
            y = x * 0
        case _:
            y = -x
    return y


def kind_simple(x, mode):
    match mode:
        case 0:
            return x
        case 1 | 2:
            return x * 2
        case _:
            return -x


def test_match_on_python_values_is_unchanged():
    for mode in (0, 1, 2, 3, 11):
        assert convert(kind)(2.0, mode) == kind(2.0, mode)
        assert convert(kind_simple)(2.0, mode) == kind_simple(2.0, mode)


def test_match_on_traced_values():
    for mode in (0, 1, 2, 3):
        assert both(kind_simple, jnp.float32(2.0), jnp.int32(mode)) == kind_simple(
            2.0, mode
        )

    def named(x, mode):
        match mode:
            case 0:
                y = x
            case n:
                y = x * n
        return y

    assert both(named, jnp.float32(2.0), jnp.int32(3)) == 6.0
    assert both(named, jnp.float32(2.0), jnp.int32(0)) == 2.0


# ---- try / except of a traced raise ----------------------------------------


def test_a_traced_raise_is_caught_by_its_handler():
    def f(x):
        try:
            if x < 0:
                raise ValueError("negative")
            y = jnp.sqrt(x)
        except ValueError:
            y = jnp.zeros(())
        return y

    assert both(f, jnp.float32(4.0)) == 2.0
    assert both(f, jnp.float32(-4.0)) == 0.0
    assert convert(f)(-4.0) == 0.0


def test_handlers_are_matched_by_class():
    def f(x):
        try:
            if x < 0:
                raise KeyError("negative")
            if x > 10:
                raise OverflowError
            y = x
        except LookupError:
            y = x * 0 - 1
        except ArithmeticError:
            y = x * 0 + 1
        return y

    for v in (-4.0, 4.0, 40.0):
        assert both(f, jnp.float32(v)) == f(v)


def test_an_exception_at_trace_time_is_still_caught():
    def f(x, table):
        try:
            if x < 0:
                raise KeyError
            y = x * table["scale"]
        except KeyError:
            y = x * 0
        return y

    assert both(f, jnp.float32(2.0), {}) == 0.0
    assert both(f, jnp.float32(2.0), {"scale": 3.0}) == 6.0


# ---- boolean masks and filtered comprehensions -----------------------------


def test_a_traced_mask_gives_a_padded_array_and_a_count():
    def positives(x):
        if x.sum() > 100:
            x = x * 0
        return x[x > 0]

    x = jnp.array([1.0, -2.0, 3.0, -4.0, 5.0])
    assert np.allclose(convert(positives)(x), [1.0, 3.0, 5.0])  # as numpy, outside jit
    out = jax.jit(convert(positives))(x)
    assert isinstance(out, expex.types.Padded) and out.count == 3
    assert np.allclose(out.values, [1.0, 3.0, 5.0, 0.0, 0.0])
    values, count = out
    assert count == 3 and values.shape == (5,)


def test_reductions_after_a_mask_agree_with_numpy():
    def stats(x, lo):
        kept = x[(x > lo) & ~(x > 4)]
        return kept.sum(), kept.mean(), kept.max(), kept.min()

    x = jnp.array([1.0, -2.0, 3.0, -4.0, 5.0])
    assert np.allclose(both(stats, x, jnp.float32(0.0)), [4.0, 2.0, 3.0, 1.0])

    def rows(m, mask):
        return m[mask].sum()

    m = jnp.arange(6.0).reshape(3, 2)
    assert both(rows, m, jnp.array([True, False, True])) == 10.0


def test_a_filtered_comprehension():
    def squares(xs):
        return [x * x for x in xs if x > 0 if x < 10]

    xs = jnp.array([1.0, -2.0, 3.0, 20.0])
    assert [float(v) for v in convert(squares)(xs)] == [1.0, 9.0]
    out = jax.jit(convert(squares))(xs)
    assert out.count == 2 and np.allclose(out.values, [1.0, 9.0, 0.0, 0.0])
    assert convert(squares)([1, -2, 3]) == [1, 9]  # plain Python stays plain Python

    def safe(xs):
        return [1 / x for x in xs if x != 0]

    assert convert(safe)([1, 0, 2]) == [1.0, 0.5]


# ---- bounded lists ---------------------------------------------------------


def test_append_in_a_traced_while_with_a_declared_bound():
    def halvings(x):
        steps = expex.Padded(8)
        while x > 1:
            steps.append(x)
            x = x / 2
        return steps

    out = both(halvings, jnp.float32(8.0))
    assert out.count == 3 and np.allclose(out.values[:3], [8.0, 4.0, 2.0])
    assert np.allclose(out.values[3:], 0.0) and out.values.shape == (8,)
    assert jax.jit(convert(halvings))(jnp.float32(0.5)).count == 0


def test_append_under_a_traced_if_with_a_declared_bound():
    def positives(xs):
        kept = expex.Padded(4)
        for x in xs:
            if x > 0:
                kept.append(x * 2)
        return kept

    out = both(positives, jnp.array([1.0, -1.0, 3.0]))
    assert out.count == 2 and np.allclose(out.values, [2.0, 6.0, 0.0, 0.0])
    assert out.sum() == 8.0 and out.mean() == 4.0


def test_a_bounded_list_drops_what_does_not_fit():
    def count_up(n):
        seen = expex.Padded(3)
        i = jnp.zeros((), jnp.int32)
        while i < n:
            seen.append(i)
            i += 1
        return seen

    out = jax.jit(convert(count_up))(jnp.int32(5))
    assert out.count == 5 and np.allclose(out.values, [0, 1, 2])  # count says two were dropped
    with pytest.raises(IndexError, match="more than 3 items"):
        count_up(5)


# ---- in-out parameters -----------------------------------------------------


def test_a_call_statement_rebinds_the_arguments_it_edits():
    @fn
    def clear(x, i):
        x[i] = 0.0

    @fn
    def scale(x, k):
        x = x * k  # a plain rebinding: the caller's `x` is untouched

    @fn
    def run(x, i):
        clear(x, i)
        scale(x, 3.0)
        return x

    x = jnp.ones(3)
    for call in (run, jax.jit(run)):
        assert call(x, 1).tolist() == [1.0, 0.0, 1.0]
    assert x.tolist() == [1.0, 1.0, 1.0]
    buf = np.ones(3)
    assert run(buf, 1) is buf and buf.tolist() == [1.0, 0.0, 1.0]


def test_in_out_arguments_through_paths_keywords_loops_and_branches():
    @fn
    def bump(x, by=1.0):
        x[0] += by

    @fn
    def run(xs, n, flag):
        for _ in range(n):
            bump(xs["a"], by=2.0)
        if flag > 0:
            bump(x=xs["b"])
        return xs

    for call in (run, jax.jit(run, static_argnums=1)):
        out = call({"a": jnp.zeros(2), "b": jnp.zeros(2)}, 3, 1.0)
        assert out["a"].tolist() == [6.0, 0.0] and out["b"].tolist() == [1.0, 0.0]


def test_a_lost_in_out_edit_is_an_error_only_at_the_outermost_call():
    @fn
    def clear(x):
        x[0] = 0.0

    @fn
    def dropped(x):
        y = x + 1.0
        clear(y)
        return x

    @fn
    def nested(x):
        clear(x)

    @fn
    def outer(x):
        nested(x)
        return x

    assert outer(jnp.ones(2)).tolist() == [0.0, 1.0]
    for f, text in [(clear, r"x\[0\]"), (nested, r"clear\(x\)")]:
        with pytest.raises(StageError, match=text) as e:
            f(jnp.ones(2))
        assert e.value.code == "EX214"
    assert dropped(jnp.ones(2)).tolist() == [1.0, 1.0]  # `y` is this function's own


def test_wrapped_functions_are_not_replaced_by_their_inner_function():
    def doubled(f):
        @functools.wraps(f)
        def w(*a):
            return 2 * f(*a)

        return w

    @fn
    @doubled
    def g(x):
        if x > 0:
            return x
        return -x

    assert g(jnp.float32(3.0)) == 6.0
    assert not g.converted and "wraps another function" in g.convert_note


def agree(f, *args):
    a, b = f(*args), jax.jit(f)(*args)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        assert jnp.allclose(x, y), (a, b)
        assert jnp.asarray(x).dtype == jnp.asarray(y).dtype, (x, y)
    return b


def test_or_and_return_operands_not_booleans():
    @fn
    def f(x, d):
        y = x or d
        z = x and d
        return y * 2.0 + z

    assert agree(f, jnp.float32(3.0), jnp.float32(7.0)) == 13.0
    assert agree(f, jnp.float32(0.0), jnp.float32(7.0)) == 14.0
    assert jax.grad(f)(1.5, 2.0) == 2.0
    assert jax.vmap(f)(jnp.array([3.0, 0.0]), jnp.array([7.0, 7.0])).tolist() == [13.0, 14.0]


def test_variable_read_in_loop_else():
    @fn
    def f(x):
        t = jnp.float32(0.0)
        for a in (1, 2):
            for v in x:
                t = v * a
        else:
            r = t
        return r

    assert agree(f, jnp.arange(1.0, 6.0)) == 10.0


def test_in_place_container_updates_in_loops():
    @fn
    def mean(x):
        stats = {"n": 0}
        tot = jnp.float32(0.0)
        for v in x:
            stats["n"] = stats["n"] + 1
            tot = tot + v
        return tot / stats["n"]

    @fn
    def ema(x):
        st = {"h": jnp.float32(0.0)}
        for v in x:
            st["h"] = st["h"] * 0.5 + v
        return st["h"]

    X = jnp.arange(1.0, 6.0)
    assert agree(mean, X) == 3.0
    agree(ema, X)

    @fn
    def cond_mutation(x):
        d = {"n": 0}
        if x > 0:
            d["n"] += 1
        return d["n"]

    assert cond_mutation(1.0) == 1 and jax.jit(cond_mutation)(1.0) == 1 and jax.jit(cond_mutation)(-1.0) == 0


def test_reusing_names_across_traced_loops():
    @fn
    def f(n, x):
        acc = 0.0
        for i in range(n):
            acc = acc + x[i]
        for i in range(n):
            acc = acc * x[i]
        return acc

    assert agree(f, jnp.int32(3), jnp.arange(1.0, 6.0)) == 36.0

    @fn
    def g(x):
        while x > 10:
            t = x / 2
            x = t
        while x < 1:
            t = x * 2
            x = t
        return x

    assert agree(g, jnp.float32(100.0)) == 6.25
    assert agree(g, jnp.float32(0.1)) == 1.6


def test_collected_lists_can_be_returned_and_combined():
    @fn
    def f(x):
        ys = []
        for v in x:
            ys.append(v * 2)
        return ys

    out = jax.jit(f)(jnp.arange(3.0))
    assert isinstance(out, list) and [float(v) for v in out] == [0.0, 2.0, 4.0]

    @fn
    def g(x):
        ys = []
        for v in x:
            ys.append(v * 2)
        both = ys + [x[0]]
        return {"all": ys, "n": len(both)}, jnp.stack(both)

    (d, stacked) = jax.jit(g)(jnp.arange(3.0))
    assert isinstance(d["all"], list) and int(d["n"]) == 4 and stacked.shape == (4,)


def test_dtypes_match_between_eager_and_jit():
    @fn
    def idx(x):
        ys = []
        for i in range(3):
            ys.append(x * i)
        return jnp.stack(ys)

    @fn
    def enum(x):
        t = x[0] * 0
        for i, v in enumerate(x):
            t = t + v * i
        return t

    @fn
    def branch(c, x):
        if c:
            k = 1
        else:
            k = 2.5
        return x * k

    for dt in (jnp.int8, jnp.float16, jnp.float32):
        agree(idx, jnp.ones(2, dt))
        agree(enum, jnp.ones(3, dt))
    agree(branch, jnp.bool_(True), jnp.ones(2, jnp.float16))


def test_jit_only_crashes():
    @fn
    def chained(x):
        if 0.0 < x < 10.0:
            return x
        return -x

    assert agree(chained, jnp.float32(5.0)) == 5.0
    assert agree(chained, jnp.float32(50.0)) == -50.0

    @fn
    def countdown(n):
        s = 0
        while n:
            s = s + n
            n = n - 1
        return s

    assert agree(countdown, jnp.int32(4)) == 10

    @fn
    def pair(x):
        if x > 0:
            return x, 1
        return x, 2.5

    a, b = jax.jit(pair)(jnp.float32(-1.0))
    assert a == -1.0 and b == 2.5


def test_nested_function_parameters_do_not_block_conversion():
    # `v` is a parameter of the nested function, not a captured variable
    @fn
    def f(xs):
        def double(v):
            return v * 2

        out = []
        for v in xs:
            out.append(double(v) + (lambda t: t + 1)(v))
        return jnp.asarray(out)

    x = jnp.arange(4.0)
    assert jnp.allclose(jax.jit(f)(x), 3 * x + 1)
    assert "vmap" in "".join(expex.tools.explain(f).flow.values())
