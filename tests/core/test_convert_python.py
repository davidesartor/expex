"""Conversion must not change what ordinary Python code does.

Each function below is run both as written and after conversion, on plain
Python values, and the results (or exceptions) must be identical.
"""

import contextlib

import pytest

from expex.core.staging.convert import NotConverted, convert

G = 10


def early_returns(a, b):
    if a > 5:
        return "big"
    if a > 2:
        if b:
            return "mid-b"
        x = a * 2
    else:
        x = -a
    return x


def falls_through(a):
    if a > 0:
        return a
    # implicit None


def one_branch_only(a):
    if a:
        y = 1
    if a:
        return y
    return 0


def uses_maybe_undefined(a):
    if a:
        y = 1
    return y  # NameError when a is falsy


def loops(n):
    total, i = 0, 0
    while i < n:
        j = 0
        for j in range(i):
            if j % 2:
                total += j
            else:
                total -= 1
        i += 1
    return total, i, j


def loop_with_break_and_else(xs):
    for x in xs:
        if x < 0:
            found = x
            break
    else:
        found = None
    k = 0
    while True:
        k += 1
        if k > 3:
            break
        if k == 2:
            continue
    return found, k


def return_inside_loop(xs):
    for i, x in enumerate(xs):
        if x == 3:
            return i
    return -1


def collects(xs):
    out = []
    seen = {}
    for i, x in enumerate(xs):
        out.append(x * 2)
        if x in seen:
            out.append("dup")
        seen[x] = i
    out.append("end")
    return out, seen


def iterables(d, s):
    acc = []
    for k in d:
        acc.append(k)
    for ch in s:
        acc.append(ch.upper())
    for a, b in zip([1, 2, 3], "ab"):
        acc.append((a, b))
    for x in (y * y for y in range(3)):
        acc.append(x)
    return acc


def boolean_values(a, b, c):
    r1 = a and b
    r2 = a or b or c
    r3 = not a
    r4 = (a or []) and (b if c else "x")
    return r1, r2, r3, r4


def short_circuit(xs):
    log = []

    def note(v):
        log.append(v)
        return v

    r = note(0) and note(1)
    s = note(2) or note(3)
    t = note(4) if note(0) else note(5)
    return r, s, t, log


def nested_defs(n):
    if n > 1:

        def helper(v):
            if v:
                return "t"
            return "f"

        r = helper(n - 2)
    else:
        helper = None
        r = "none"
    fs = []
    for i in range(3):
        fs.append(lambda i=i: i * n)
    return r, [f() for f in fs], helper is None


def try_with(a):
    out = []
    try:
        if a == 0:
            raise ValueError("zero")
        with contextlib.suppress(KeyError):
            if a == 1:
                out.append("one")
                raise KeyError
            out.append("not one")
        if a == 2:
            return "two", out
    except ValueError as e:
        out.append(str(e))
    finally:
        if a:
            out.append("finally")
    return "end", out


def mutation(d, flag):
    if flag:
        d["a"] = d.get("a", 0) + 1
        d.setdefault("l", []).append(1)
    else:
        d["b"] = 2
    for k in list(d):
        if k == "a":
            d[k] += 10
    return d


def uses_global(a):
    global G
    if a:
        G = G + 1
    else:
        G = 10
    return G


def walrus(xs):
    out = []
    i = 0
    while (v := i * 2) < 6:
        if (w := v + 1) % 3 == 0:
            out.append(w)
        i += 1
    return out, v


def chained(a):
    x = y = 0
    if a:
        x = y = a
        x += 1
    z = [q for q in range(3) if q != a]
    return x, y, z


def swap_and_unpack(pairs):
    a, b = 0, 1
    for p, (q, *rest) in pairs:
        if p:
            a, b = b, a + q
        else:
            (a, b), c = (q, p), rest
    return a, b


def kwargs_fn(a, *args, k=3, **kw):
    if args:
        a += sum(args)
    if kw:
        k = k + len(kw)
    return a, k


def matching(v):
    match v:
        case [x, y]:
            if x > y:
                return "desc"
            r = "asc"
        case int():
            r = "int" if v else "zero"
        case _:
            r = "other"
    return r


def deletes(a):
    x = 1
    if a:
        del x
        x = 2
    return x


def loop_else_returns(xs):
    for x in xs:
        if x < 0:
            continue
        if x > 9:
            break
    else:
        return "done"
    while xs:
        xs = xs[1:]
        if len(xs) == 1:
            break
    else:
        return "emptied"
    return xs


def list_methods(xs, flag):
    out = list(xs)
    if flag:
        out.insert(0, "a")
        out.extend("bc")
        last = out.pop()
        del out[0]
    else:
        last = out.pop(0) if out else None
    return out, last


def flow_in_try(a):
    log = []
    n = 0
    try:
        if a > 1:
            n = 1
            log.append("big")
            n = 10 // (a - 2)
        else:
            n = -1
        for i in range(a):
            if i == 3:
                break
            n += i
        else:
            log.append("all")
    except ZeroDivisionError:
        log.append(("zero", n))
    finally:
        log.append("end")
    with contextlib.suppress(KeyError):
        if a:
            n += 100
            {}[a]
        log.append("no error")
    return n, log


def shared_with_closures(n):
    total = 0
    seen = []

    def add(k):
        nonlocal total
        total += k
        return total

    for i in range(n):
        if i % 2:
            total += 10
            seen.append(add(i))
        else:
            total -= 1
    return total, seen, add(0)


def global_in_loop(n):
    global G
    for i in range(n):
        if i > 1:
            G += i
    else:
        G -= 1
    return G


def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)


CASES = [
    (early_returns, [(6, 0), (3, 1), (3, 0), (1, 0), (-4, 1)]),
    (falls_through, [(1,), (0,)]),
    (one_branch_only, [(1,), (0,)]),
    (uses_maybe_undefined, [(1,), (0,)]),
    (loops, [(0,), (1,), (5,)]),
    (loop_with_break_and_else, [([1, -2, 3],), ([1, 2],), ([],)]),
    (return_inside_loop, [([1, 3],), ([],)]),
    (collects, [([1, 2, 1],), ([],)]),
    (iterables, [({"a": 1, "b": 2}, "xy")]),
    (boolean_values, [(0, 1, 2), ([], "", None), (1, 0, 0), ("a", "b", "")]),
    (short_circuit, [([],)]),
    (nested_defs, [(0,), (2,), (5,)]),
    (try_with, [(0,), (1,), (2,), (3,)]),
    (mutation, [({}, True), ({"a": 1}, True), ({"a": 1}, False)]),
    (uses_global, [(1,), (1,), (0,)]),
    (walrus, [([],)]),
    (chained, [(0,), (2,)]),
    (swap_and_unpack, [([(1, (2, 9)), (0, (3,)), (1, (4, 5, 6))],), ([],)]),
    (kwargs_fn, [(1,), (1, 2, 3)]),
    (matching, [([2, 1],), ([1, 2],), (0,), (5,), ("s",)]),
    (deletes, [(0,), (1,)]),
    (loop_else_returns, [([1, 2],), ([1, 20, 3],), ([-1],), ([],)]),
    (list_methods, [([1, 2, 3], True), ([1, 2, 3], False), ([], False)]),
    (flow_in_try, [(0,), (1,), (2,), (3,), (5,)]),
    (shared_with_closures, [(0,), (1,), (4,)]),
    (global_in_loop, [(0,), (4,)]),
    (fib, [(10,)]),
]


def outcome(f, args, kwargs=None):
    import copy

    try:
        return ("ok", f(*copy.deepcopy(args), **(kwargs or {})))
    except Exception as e:  # noqa: BLE001
        return ("raised", type(e).__name__)


@pytest.mark.parametrize("func,arglists", CASES, ids=[c[0].__name__ for c in CASES])
def test_same_behaviour(func, arglists):
    converted = convert(func)
    assert converted is not func
    for args in arglists:
        global G
        G = 10
        expected = outcome(func, args)
        G = 10
        got = outcome(converted, args)
        if func is nested_defs:  # contains function objects; compare the rest
            assert got[1][:2] == expected[1][:2]
        else:
            assert got == expected, (func.__name__, args)


def test_kwargs_and_defaults_survive():
    c = convert(kwargs_fn)
    assert c(1, 2, k=5, z=1) == kwargs_fn(1, 2, k=5, z=1) == (3, 6)
    assert c.__defaults__ == kwargs_fn.__defaults__
    assert c.__kwdefaults__ == kwargs_fn.__kwdefaults__
    assert c.__name__ == "kwargs_fn"


def test_not_converted_reasons():
    def gen(n):
        for i in range(n):
            yield i

    async def co(n):
        if n:
            return 1

    def plain(x):
        return x + 1

    for f, why in [(gen, "generators"), (co, "async"), (plain, "no control flow")]:
        with pytest.raises(NotConverted, match=why):
            convert(f)
    with pytest.raises(NotConverted):
        convert(len)


def test_private_names_in_methods_are_left_alone():
    class A:
        def __init__(self):
            self.__secret = 3

        def get(self, flag):
            if flag:
                return self.__secret
            return 0

    with pytest.raises(NotConverted, match="name-mangled"):
        convert(A.get)


def test_super_and_class_cell():
    class Base:
        def f(self, x):
            return x + 1

    class Child(Base):
        def f(self, x):
            if x > 0:
                return super().f(x) * 2
            return super().f(x)

    c = convert(Child.f)
    assert c(Child(), 1) == 4 and c(Child(), -1) == 0


def test_nonlocal_is_written_through():
    def counter():
        count = 0

        def bump(k):
            nonlocal count
            for _ in range(k):
                if count < 3:
                    count += 1
            return count

        return bump, lambda: count

    bump, read = counter()
    assert convert(bump)(2) == 2 and read() == 2 and bump(5) == 3


def same(f, *args):
    """Converted and original agree on plain Python values (result or exception type)."""

    def run(g):
        try:
            return ("ok", g(*args))
        except Exception as e:  # noqa: BLE001
            return ("raised", type(e).__name__)

    try:
        c = convert(f)
    except NotConverted:
        return
    assert run(c) == run(f)


def test_assignments_before_a_caught_exception_survive():
    def loop(xs):
        total = 0
        try:
            for x in xs:
                total += x
        except TypeError:
            pass
        return total

    def branch(flag):
        a = 0
        try:
            if flag:
                a = 1
                raise ValueError
        except ValueError:
            pass
        return a

    same(loop, [1, 2, "a"])
    same(branch, True)


def a2_shared(n):
    x = 0
    get = lambda: x  # noqa: E731
    out = []
    for i in range(n):
        x = i
        out.append(get())
    return out


def a2_late(n):
    fs = []
    for i in range(n):
        fs.append(lambda: i)
    return [f() for f in fs]


def a2_nonlocal(flag):
    n = 0
    if flag:
        n = 1

        def inc():
            nonlocal n
            n += 1

    inc()
    return n


def test_closures_keep_sharing_variables():
    same(a2_shared, 3)
    same(a2_late, 3)
    same(a2_nonlocal, True)
    assert convert(a2_shared)(3) == [0, 1, 2]


def test_walrus_in_boolean_and_ternary():
    def f(v):
        if (y := v) and y > 3:
            return y
        return -y

    def g(v):
        r = 1 if v else (z := 7)
        return r

    same(f, 5)
    same(f, 1)
    same(g, 0)


def test_match_captures():
    def f(vs):
        for v in vs:
            match v:
                case [k, *rest]:
                    pass
        return k, rest

    same(f, [[1, 2, 3]])


def test_unbound_variables_raise_as_in_python():
    def f(flag):
        if flag:
            seen = [x]  # noqa: F821 - x is not bound yet
            x = 1
        return seen

    def g(vs):
        for v in vs:
            try:
                acc = acc + v
            except NameError:
                acc = v
        return acc

    def h(flag):
        if flag:
            y = 1
        try:
            return y
        except UnboundLocalError:
            return "unbound"

    same(f, True)
    same(g, [1, 2, 3])
    same(h, False)
    same(h, True)


def test_shadowed_builtins_from_an_enclosing_scope():
    def outer():
        range = lambda n: [7]  # noqa: A001, E731

        def f(n):
            out = []
            for i in range(n):
                out.append(i)
            return out

        return f

    same(outer(), 3)


def test_enumerate_keyword():
    def f(xs):
        out = []
        for i, x in enumerate(iterable=xs, start=1):
            out.append(i * x)
        return out

    same(f, [1, 2, 3])


def test_chained_comparison_evaluates_operands_once():
    calls = []

    def mid():
        calls.append(1)
        return 5

    def f(a, b):
        if a < mid() < b:
            return "in"
        return "out"

    c = convert(f)
    assert c(0, 10) == "in" and c(7, 10) == "out" and c(0, 3) == "out"
    assert len(calls) == 3


def test_a_variable_named_slice():
    def f(x, slice):
        x[1:3] = [slice]
        return x

    assert convert(f)([0, 1, 2, 3], 7) == [0, 7, 3]
