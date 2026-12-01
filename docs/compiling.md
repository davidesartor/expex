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
| `compute_dtype=jnp.bfloat16` | [mixed precision](#mixed-precision): the body computes in bf16, the annotations keep the storage dtype |

`random` and `remat` are also decorators of their own (`@expex.random`,
`@expex.remat`). Static arguments are the ones with plain Python types (`int`,
`str`, tuples, callables, enums) and `Static[...]`; arrays and `float`
numbers are traced, so a new learning rate does not recompile. A compiled
random function draws a fresh key on every call, or takes `key=`.

JAX's own transformations work on any `@expex.fn` too: `jax.jit(f,
static_argnames=...)`, `jax.grad`, `jax.vmap`, `jax.checkpoint`.

`expex.compile_cache(path)` keeps compiled programs on disk across runs.

## Mixed precision

`compute_dtype=` makes a function, or every method of a module, compute in another
float dtype than the one its arrays are stored in:

```python
import re

@expex.module(compute_dtype=jnp.bfloat16)
class Stack16(Stack):          # the same model and annotations, computing in bfloat16
    pass

model16 = Stack16(jr.key(0), D=16, blocks=4)
inputs = jnp.ones((8, 16))
print(model16(inputs).dtype, model16.blocks[0].w.dtype)       # stored and returned as annotated
grads16 = jax.grad(lambda m: m(inputs).sum())(model16)
print(grads16.blocks[0].w.dtype)                             # gradients of f32 parameters: f32
program = jax.jit(Stack16.__call__).lower(model16, inputs).as_text()
print(re.findall(r"dot_general .*-> (tensor<\S+>)", program))  # the matmuls XLA is given

@expex.fn(compute_dtype=jnp.bfloat16)
def mlp[D, F](x: f32[D], w1: f32[D, F], w2: f32[F, D]) -> f32[D]:
    return jax.nn.gelu(x @ w1) @ w2        # x, w1 and w2 are bf16 here

with expex.config(compute_dtype=jnp.bfloat16):   # every @fn without a setting of its own
    assert Stack(jr.key(0), D=16, blocks=4)(inputs).dtype == jnp.float32
```

```
float32 float32
float32
['tensor<8x16xbf16>', 'tensor<8x16xbf16>', 'tensor<8x16xbf16>', 'tensor<8x16xbf16>']
```

- The annotations keep meaning the storage dtype. The arguments are checked
  as they are passed (`f32`, with their shapes), then the float arrays among
  them, struct fields such as parameters included, are cast to the compute
  dtype. Float results are cast back to the dtype their annotation declares:
  `-> f32[D]` returns f32. Integer and bool arrays, keys and Python numbers are
  left alone, and `expex.eps` / `expex.tiny` follow the dtype they meet.
- Modules and functions called from a bf16 body get bf16 values and compute
  in bf16; there, an annotation that declares a float dtype accepts the
  compute dtype too, so `Block.__call__(x: f32[B, D])` takes them unchanged.
- The setting comes from, innermost first: the function
  (`@expex.fn(compute_dtype=...)`), its module (`@expex.module(compute_dtype=...)`, for the
  methods it defines or, on a subclass, inherits), the body it is called from,
  and `expex.config.compute_dtype` (or `EXPEX_COMPUTE_DTYPE=bfloat16`). A setting of its
  own wins: a `@expex.module(compute_dtype=jnp.float32)` layer norm inside a bf16
  model computes in f32, and its results come back in bf16 for the caller.
- It composes with `jit`, `vectorize` and automatic batching, `remat` and
  `jax.grad`: the casts are ordinary JAX operations, so the gradients of f32
  parameters are f32. (XLA's CPU backend
  may still run batched bf16 products in f32 internally; GPUs and TPUs run
  them in bf16.)
- Nothing changes for functions without a setting: no wrapper, no cost. With
  `jit`, the setting is read when the function is traced.
