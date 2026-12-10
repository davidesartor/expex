"""Stream keys: a key plus a draw counter, so a fresh key costs no hash."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import lax

from .jax_private import prng, threefry2x32_p, threefry_fold_in, threefry_seed, threefry_split


def _materialize(key: jax.Array) -> jax.Array:
    """The plain threefry key behind ``(K, n)``: ``fold_in(K, n)``, counters ``(0, n)``."""
    return threefry_fold_in(key[:2], key[2])


def _with_counter(base: jax.Array, n) -> jax.Array:
    return jnp.concatenate([base, jnp.asarray(n, jnp.uint32)[None]])


def _seed(seed: jax.Array) -> jax.Array:
    return _with_counter(threefry_seed(seed), 0)


def _split(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    words = threefry_split(_materialize(key), shape)
    return jnp.concatenate([words, jnp.zeros((*shape, 1), jnp.uint32)], axis=-1)


def _fold_in(key: jax.Array, data: jax.Array) -> jax.Array:
    return _with_counter(threefry_fold_in(_materialize(key), data), 0)


def _raw_bits(
    key: jax.Array, shape: tuple[int, ...], out_sharding=None
) -> tuple[jax.Array, jax.Array]:
    """Draw ``n`` hashes counters ``(n, i)``; a plain key's own uses all have high word 0."""
    size = int(np.prod(shape, dtype=np.int64))
    if size >= 2**32:
        raise NotImplementedError("a single draw of 2**32 numbers or more")
    hi = jnp.full(shape, key[2], jnp.uint32)
    lo = lax.iota(jnp.uint32, size).reshape(shape)
    return tuple(threefry2x32_p.bind(key[0], key[1], hi, lo))


def _random_bits(
    key: jax.Array, bit_width: int, shape: tuple[int, ...], out_sharding=None
) -> jax.Array:
    return prng._raw_bits_to_random_bits(stream_impl, key, bit_width, shape)[0]


stream_impl = prng.PRNGImpl(
    key_shape=(3,),
    seed=_seed,
    split=_split,
    random_bits=_random_bits,
    fold_in=_fold_in,
    name="expex_stream",
    tag="xs",
    raw_bits=_raw_bits,
    num_streams=2,
    raw_dtype=np.dtype("uint32"),
)
prng.register_prng(stream_impl)


def typed(key: jax.Array) -> jax.Array:
    """A typed key from a key or its raw data: three words are a stream key, two the default."""
    if jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
        return key
    return jr.wrap_key_data(key, impl=stream_impl) if key.shape[-1:] == (3,) else jr.wrap_key_data(key)


def base(key: jax.Array) -> jax.Array:
    """A stream key at counter 0 from any key (stream, typed threefry or raw uint32)."""
    data = jr.key_data(key) if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else key
    return _restart(data)


@jax.jit
def _restart(data: jax.Array) -> jax.Array:
    data = _materialize(data) if data.shape[-1:] == (3,) else data
    return jr.wrap_key_data(_with_counter(data, 0), impl=stream_impl)


#: The jitted helpers that handle stream keys: tools draw them as nothing.
INTERNAL = {"_restart", "_draw"}


def draw(base_key: jax.Array, n: int) -> jax.Array:
    """Draw ``n`` (from 1) of the stream at ``base_key``: no hash until its bits are made."""
    return _draw(base_key, n)


@jax.jit
def _draw(base_key: jax.Array, n: jax.Array) -> jax.Array:
    return jr.wrap_key_data(_with_counter(jr.key_data(base_key)[:2], n.astype(jnp.uint32)), impl=stream_impl)
