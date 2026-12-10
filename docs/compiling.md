# Keys, compiling and sharding

[← Modules](modules.md) · [Contents](README.md) · [Performance →](performance.md)

## Random functions

`expex.random` is `jax.random` without the key: each call draws a fresh key
from the stream in scope. A function whose result is annotated `Random[...]`
is a random function: it opens its own stream on every call.

```python
import expex.random as xr
from expex import Key, Random

@expex.fn
def dropout[D](x: f32[D], rate: float = 0.5) -> Random[f32[D]]:
    keep = xr.bernoulli(1 - rate, x.shape)
    return jnp.where(keep, x / (1 - rate), 0.0)

expex.seed(0)
dropout(jnp.ones(6))                        # different on every call
dropout(jnp.ones(6), key=jr.key(1))         # or choose the key
dropout(jnp.ones((4, 6)))                   # mapped over the rows: each gets its own key
```

A random function with its own `key` parameter gets it filled in when a call
leaves it out, so plain `jax.random` code works unchanged:

```python
@expex.fn
def sample_action[A](key: Key, logits: f32[A]) -> Random[i32]:
    return jr.categorical(key, logits)

logits = jnp.zeros(4)
sample_action(logits)                       # a fresh key from the stream in scope
sample_action(logits, key=jr.key(2))        # or the one given
```

Nested calls, branches, loop iterations and the elements of a mapped call each
draw their own keys, so eager, `jit`, `scan` and `vmap` runs draw the same
numbers. Only the outermost function needs `Random[...]`: helpers it calls draw
from its stream. `xr.key()` is a fresh key from the stream, for code that wants
one; `xr.key(seed)` is `jr.key(seed)`.

`expex.seed(k)` resets the global key; `with expex.seed(k):` uses `k` inside
the block only, and leaves the global key as it was:

```python
with expex.seed(1):
    a = dropout(jnp.ones(6))
with expex.seed(1):
    assert jnp.array_equal(dropout(jnp.ones(6)), a)   # the same draws
```

Under `jax.jit`, pass the key (or open `with expex.seed(key):` inside the
jitted function): the global key is Python state and would be frozen into the
compiled function. A random `@expex.fn` that compiles itself draws a fresh key
outside the compiled code on every call.

A stream key is a key plus a counter: draw `n` hashes the counters `(n, i)`,
so a fresh key costs no hash of its own. Several draws in one function run as
fast as one draw split by hand ([benchmark](../benchmarks/rng_stream.py)).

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
| `vectorize=False` | extra leading axes are an error instead of being [mapped over](functions.md#vectorising) (`True`, the default, keeps them mapped even with `expex.config(vectorize=False)`; `"warn"` maps them and raises a `BatchWarning`) |
| `remat=True` | recompute in the backward pass (`jax.checkpoint`); or a policy: `"dots"`, `"dots_no_batch"`, `"everything"` |
| `donate=("state",)` | compiled: reuse these arguments' buffers (parameter names; a donated argument cannot be used after the call) |
| `compute_dtype=jnp.bfloat16` | [mixed precision](#mixed-precision): the body computes in bf16, the annotations keep the storage dtype |
| `passes={"scan_layers": {"unroll_max": 16}}` | [lowering passes](performance.md) of its own, over `expex.config.passes` |

An `@expex.fn` pickles by name, as a plain function does (`pickle`,
`copy.deepcopy`, `multiprocessing`), and a bound method with its instance.

Static arguments (for `jit` and `remat`) are the ones with plain Python types
(`int`, `str`, tuples, callables, enums) and `Static[...]`; arrays and `float`
numbers are traced, so a new learning rate does not recompile. A compiled
random function draws a fresh key on every call, or takes `key=`. With `remat`,
`f.vectorize` is rematerialised (and compiled) too, and `f.__wrapped__` is the
`Fn`. `print(expex.tools.explain(f))` shows the options in
effect, how each statement was staged, the lowering passes on and fired, and
whether the shapes are proved.

JAX's own transformations work on any `@expex.fn` too: `jax.jit(f,
static_argnames=...)` (for `jax.jit`'s other options), `jax.grad`, `jax.vmap`,
`jax.checkpoint`.

`expex.config.compile_cache = "~/.cache/expex"` (or `EXPEX_COMPILE_CACHE`) keeps
compiled programs on disk across runs: JAX's persistent compilation cache, for
programs that took at least `jax_persistent_cache_min_compile_time_secs` (1 s)
to compile.

How a program is handed to XLA (flattened dots, merged nested maps, unrolled
layers, selects for small branches) is up to the [lowering passes](performance.md),
which `expex.config(passes=...)` and `@expex.fn(passes=...)` switch, and which
are part of the compiled programs' cache keys.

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
  left alone, and `expex.consts.eps` / `expex.consts.tiny` follow the dtype they meet.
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
  parameters are f32. [`examples/transformer_bf16.py`](../examples/transformer_bf16.py)
  trains the transformer both ways: the losses agree to 0.2%, and every
  `dot_general` of the bf16 program takes and returns bf16. (XLA's CPU backend
  may still run batched bf16 products in f32 internally; GPUs and TPUs run
  them in bf16.)
- Nothing changes for functions without a setting: no wrapper, no cost. With
  `jit`, the setting is read when the function is traced.

## Sharding

Every array's axes are named in its annotation, so say once which sizes are
split over which mesh axes, and every array gets its sharding: no
`PartitionSpec`s by hand.

```python
from jax.sharding import AxisType

n = jax.device_count()                    # e.g. 8 devices: make_mesh((2, 4), ...)
mesh = jax.make_mesh((n, 1), ("data", "model"), axis_types=(AxisType.Auto,) * 2)
names = dict(B="data", D="model")

print(expex.sharding.shardings(model, mesh, **names).blocks[0].w.spec)   # P('model',): w is f32[D, D]

model = jax.device_put(model, expex.sharding.shardings(model, mesh, **names))
forward = expex.shard(Stack.__call__, mesh, **names)
out = forward(model, jnp.ones((8 * n, 16))) # x: f32[B, D], and the result, split as B, D
```

- `expex.sharding.shardings(tree, mesh, **names)` gives the `NamedSharding`s of a model
  (or of `jax.eval_shape(...)` of one, before any memory is used), with lists
  of layers and nested modules; `jax.device_put(tree, expex.sharding.shardings(...))`
  places a tree by them.
- `expex.shard(f, mesh, **names)` is `@expex.fn(jit=True)` with the arguments placed and
  the result constrained by their annotations. Intermediates need nothing:
  XLA propagates on `Auto` mesh axes. (`jax.make_mesh` makes `Explicit` ones
  by default, where JAX asks for an `out_sharding` at contractions over a
  split axis.)
- Sizes not named are replicated, and so is a repeated one after its first
  axis (`f32[D, D]` is `P("model", None)`). A mapping is a mesh axis, a tuple
  of them, or `None`.
- A size that its mesh axis cannot split evenly is an error naming the array:
  `Stack.blocks[0].w: f32[D, D] has D = 6 on axis 0, which mesh axis 'model'
  cannot split evenly (4 devices do not divide 6).`
- Extra leading axes, which a call [maps over](functions.md#vectorising),
  have no name, so they are replicated: annotate the batch (`x: f32[B, D]`) on
  the function you shard to split it.

### Training on a mesh

A training step with an optax optimizer, whose state holds the model's moments,
sharded like the model:

```python optax
import optax
from typing import Any

opt = optax.adam(1e-3)

@expex.fn
def train_step[B, D](model: Stack, opt_state, x: f32[B, D]) -> tuple[Stack, Any, f32]:
    loss, grads = jax.value_and_grad(lambda m: (m(x) ** 2).mean())(model)
    updates, opt_state = opt.update(grads, opt_state)
    return optax.apply_updates(model, updates), opt_state, loss

step = expex.shard(train_step, mesh, donate=("model", "opt_state"), **names)
opt_state = opt.init(model)
for _ in range(3):
    model, opt_state, loss = step(model, opt_state, jnp.ones((8 * n, 16)))  # both donated

expex.save((model, opt_state), "state.npz")
template = jax.eval_shape(lambda: (model, opt_state))       # in a new process: from the config
model, opt_state = expex.load(template, "state.npz", mesh=mesh, names=names)
print(opt_state[0].mu.blocks[0].w.sharding.spec)            # as the model's w
```

```
P('model',)
```

- Unannotated parameters and results (`opt_state`, `Any`) are searched for
  structs, which are placed and constrained by their own annotations; their
  other arrays (the step count) keep their placement.
- `donate=` is as for `@expex.fn(jit=True)`: the names of the parameters whose
  buffers a call may reuse. Only donate what the caller replaces
  (`model, opt_state, loss = step(model, opt_state, x)`): a donated array is
  deleted, and reading it afterwards raises JAX's error.
- `expex.save` and `expex.load` take the whole training state
  ([Saving and loading](modules.md#saving-and-loading)); with `mesh=` and
  `names=`, each array goes straight from the file to its devices.

[`examples/multidevice/train.py`](../examples/multidevice/train.py) trains the
transformer of `examples/` on a 4 × 2 data × model mesh of 8 simulated CPU
devices with `names = dict(B="data", D="model")`: it prints each array's
per-device shape, resumes from a checkpoint in a new process, and checks the
losses against a 1-device run:

```
  array                      shape          spec                       per device
  blocks[0].attn.wq [D,D]    (64, 64)       P('model',)                (32, 64)
  opt mu.blocks[0].attn.wq   (64, 64)       P('model',)                (32, 64)
  tokens  Int[B, T]          (32, 33)       P('data',)                 (8, 33)
  hidden  f32[B, T, D]       (32, 33, 64)   P('data', None, 'model')   (8, 33, 32)

step   8 devices   resumed (new process)    1 device   |8 - 1|
   9    3.264118                            3.264118   2.4e-07
  10    3.219189         3.219189  exact    3.219189   2.4e-07
  11    3.016314         3.016314  exact    3.016314   0.0e+00
```

---

[← Modules](modules.md) · [Contents](README.md) · [Performance →](performance.md)
