# Keys and compiling

[← Modules](modules.md) · [Contents](README.md)

## Random keys

```python
@expex.random
@expex.fn
def dropout[D](x: f32[D], rate: float = 0.5) -> f32[D]:
    keep = jr.bernoulli(expex.key(), 1 - rate, x.shape)
    return jnp.where(keep, x / (1 - rate), 0.0)

expex.seed(0)
dropout(jnp.ones(6))                        # different on every call
dropout(jnp.ones(6), key=jr.key(1))         # or choose the key
dropout(jnp.ones((4, 6)))                   # mapped over the rows: each gets its own key
```

Every `expex.key()` is a new key. Nested calls, branches and loop iterations
derive their own, so eager, `jit`, `scan` and `vmap` runs draw the same
numbers. Under `jax.jit`, pass the key: the global key is Python state and
would be frozen into the compiled function.

## Compiling and gradients

An `@expex.fn` is compiled on its first call (`expex.config.jit`, on by default;
`expex.config.jit = False` or `EXPEX_JIT=0` turns it off), with the static
arguments read from the signature. Two kinds of calls still run eagerly: one
that passes Python or NumPy numbers where arrays are declared (checking them
needs the Python type; pass JAX arrays to compile it), and one whose body
cannot be traced (it reads a value in Python), which runs eagerly from then on.
`jit=True` compiles every call and raises instead, `jit=False` never compiles.

The other transformations are options of `@expex.fn` too, in any combination:

```python
@expex.fn(jit=True, remat="dots")
def repeat[N](x: f32[N], n: int, scale: float) -> f32[N * n]:
    return jnp.tile(x, n) * scale

repeat(jnp.ones(3), 4, 0.5).shape                       # (12,)
```

| Option | |
|---|---|
| `jit=True` | always compile (the default compiles when it can); `False`: never |
| `vectorize=False` | extra leading axes are an error instead of being [mapped over](functions.md#vectorising) (`True`, the default, keeps them mapped even with `expex.config(vectorize=False)`) |
| `random=True` | `expex.key()` inside gives a fresh key on every call |
| `remat=True` | recompute in the backward pass (`jax.checkpoint`); or a policy: `"dots"`, `"dots_no_batch"`, `"everything"` |
| `donate=("state",)` | with `jit`: reuse these arguments' buffers |

`random` and `remat` are also decorators of their own (`@expex.random`,
`@expex.remat`). Static arguments are the ones with plain Python types (`int`,
`str`, tuples, callables, enums) and `Static[...]`; arrays and `float`
numbers are traced, so a new learning rate does not recompile. A compiled
random function draws a fresh key on every call, or takes `key=`.

JAX's own transformations work on any `@expex.fn` too: `jax.jit(f,
static_argnames=...)`, `jax.grad`, `jax.vmap`, `jax.checkpoint`.

`expex.compile_cache(path)` keeps compiled programs on disk across runs.
