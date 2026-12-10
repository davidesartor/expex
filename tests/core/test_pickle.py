"""Pickling and copying: an ``@fn`` goes by name, as a function does; a bound method with its instance."""

import copy
import pickle

import jax.numpy as jnp

import expex
from expex import f32, fn


@fn
def double[T](x: f32[T]) -> f32[T]:
    return x * 2


class Scale[D](expex.Module):
    w: f32[D]

    def __call__(self, x: f32[D]) -> f32[D]:
        return x * self.w


def test_a_function_pickles_by_name():
    assert pickle.loads(pickle.dumps(double)) is double
    assert copy.deepcopy(double) is double
    assert pickle.loads(pickle.dumps(Scale.__call__)) is Scale.__call__


def test_a_copy_is_a_separate_function():
    other = copy.copy(double)
    assert other is not double and other.raw is double.raw
    other.jit = False
    assert double.jit is None
    assert jnp.array_equal(other(jnp.ones(3)), double(jnp.ones(3)))


def test_a_bound_method_pickles_with_its_instance():
    model = Scale(w=jnp.arange(3.0))
    call = pickle.loads(pickle.dumps(model.__call__))
    assert isinstance(call, expex.types.BoundFn) and call.fn is Scale.__call__
    assert jnp.array_equal(call(jnp.ones(3)), model(jnp.ones(3)))
