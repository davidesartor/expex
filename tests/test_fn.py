"""@expex.fn as a function: transformations, methods, signatures, pickling."""

import inspect
import pickle

import jax
import jax.numpy as jnp
import pytest

import expex
from expex import ShapeError, f32


@expex.fn
def double[B, D](x: f32[B, D]) -> f32[B, D]:
    return 2 * x


def test_jit_checks_once_while_tracing():
    calls = []

    @expex.fn
    def f[N](x: f32[N]) -> f32[N]:
        calls.append(N)
        return x + 1

    g = jax.jit(f)
    g(jnp.ones(3))
    g(jnp.ones(3))
    assert calls == [3]
    with pytest.raises(ShapeError):
        g(jnp.ones((3, 1)))


def test_vmap_and_grad():
    @expex.fn
    def f[D](x: f32[D]) -> f32:
        return (x**2).sum()

    assert jax.vmap(f)(jnp.ones((4, 3))).shape == (4,)
    assert jax.grad(f)(jnp.ones(3)).shape == (3,)
    with pytest.raises(ShapeError):
        jax.vmap(f)(jnp.ones(4))


def test_jit_inside():
    @expex.fn
    @jax.jit
    def f(x: f32[3]) -> f32[3]:
        return x

    f(jnp.ones(3))


def test_methods():
    class Model:
        def __init__(self, n):
            self.n = n

        @expex.fn
        def __call__[D](self, x: f32[D]) -> f32[D]:
            return x * self.n

        @expex.fn
        @staticmethod
        def s[D](x: f32[D]) -> f32[D]:
            return x

        @expex.fn
        @classmethod
        def c[D](cls, x: f32[D]) -> f32[D]:
            return x

    m = Model(2)
    m(jnp.ones(3))
    Model.s(jnp.ones(3))
    Model.c(jnp.ones(3))
    with pytest.raises(ShapeError, match=r"Bad.__call__\(\): the result"):

        class Bad(Model):
            @expex.fn
            def __call__[D](self, x: f32[D]) -> f32[D]:
                return x[:1]

        Bad(1)(jnp.ones(3))


def test_signature_and_metadata():
    assert double.__name__ == "double"
    assert str(inspect.signature(double)) == "(x: f32[B, D]) -> f32[B, D]"

    @expex.fn
    def pad[T](x: f32[T]) -> f32[T + 1]:
        return x

    assert str(inspect.signature(pad)) == "(x: f32[T]) -> f32[T + 1]"
    import annotationlib

    assert set(annotationlib.get_annotations(pad)) == {"x", "return"}


def test_pickle():
    assert pickle.loads(pickle.dumps(double)) is double


def test_defaults_are_not_checked_and_varargs_are():
    @expex.fn
    def f[N](*xs: f32[N], scale: f32 = 1, **named: f32[N]):
        return xs

    f(jnp.ones(2), jnp.ones(2), a=jnp.ones(2))
    with pytest.raises(ShapeError, match=r"argument `xs` does not match its annotation at `xs\[1\]`"):
        f(jnp.ones(2), jnp.ones(3))
    with pytest.raises(ShapeError, match=r"at `named\['a'\]`"):
        f(jnp.ones(2), a=jnp.ones(3))


def test_wrong_call_is_reported_by_python():
    with pytest.raises(TypeError, match="missing"):
        double()


def test_unannotated_function_runs_unwrapped_logic():
    @expex.fn
    def f(x, y: int):
        return x + y

    assert f(1, 2) == 3


def test_forward_reference():
    @expex.fn
    def f[N](p: "Later[N]") -> f32[N]:  # noqa: F821
        return p.x

    global Later

    class Later[N]:
        x: f32[N]

        def __init__(self, x):
            self.x = x

    assert f(Later(jnp.ones(2))).shape == (2,)
    del Later


def test_decorating_twice_and_with_parens():
    assert expex.fn(double) is double

    @expex.fn()
    def f(x: f32[2]):
        return x

    with pytest.raises(ShapeError):
        f(jnp.ones(3))


def test_fast_and_keyword_calls_agree():
    @expex.fn
    def f[N](x: f32[N], y: f32[N], *, scale: f32 = 1.0) -> f32[N]:
        return x * scale

    f(jnp.ones(2), jnp.ones(2))
    f(jnp.ones(2), y=jnp.ones(2), scale=2.0)
    for call in (lambda: f(jnp.ones(2), jnp.ones(3)), lambda: f(x=jnp.ones(2), y=jnp.ones(3))):
        with pytest.raises(ShapeError, match="argument `y`"):
            call()
    with pytest.raises(ShapeError, match="argument `scale`"):
        f(jnp.ones(2), jnp.ones(2), scale=jnp.ones(2))


def test_disabled(monkeypatch):
    monkeypatch.setenv("EXPEX_DISABLE", "1")

    def f(x: f32[3]) -> f32[3]:
        return x

    assert expex.fn(f) is f
    import sys

    before = list(sys.meta_path)
    expex.install_import_hook("nothing_to_hook")
    assert sys.meta_path == before
