# The design of expex

[← Equinox, Flax, Optax and Orbax](interop.md) · [Contents](README.md) · [Architecture →](architecture.md)

Research code in JAX carries a second program that nobody runs: the comments
that say what shape each array has. `# q: [B, T, D]` above a function is the
most useful line in it, and the only one the computer ignores.

expex starts from one bet, in the words of its author: *"we want to be
explicit about arrays shapes and collections of arrays shapes. if we are, we
get superpowers from metaprogramming."* The goal is *"clean, pythonic code
that reads clearly for performant research code that is easy to write and
maintain."*
This page explains the bet, how the library is built on it, what it measured
on seven ported projects, what it got wrong, and where it stands among
similar tools.

Every `python` block on this page runs as part of the test suite, and the
output under it is what it printed. Blocks marked `py` are excerpts from the
ports or from the projects they were ported from, and are not run here.

## 1. The idea: the signature is the single source of truth

Here is a residual MLP block, written once:

```python
import re
import annotationlib
import jax, jax.numpy as jnp, jax.random as jr
import expex
from expex import f32

class MLP[D, F](expex.Module):
    up: f32[D, F] = jax.nn.initializers.lecun_normal()
    bias: f32[F] = 0.0
    down: f32[F, D] = jax.nn.initializers.lecun_normal()

    def __call__(self, x: f32[D]) -> f32[D]:
        return x + jax.nn.gelu(x @ self.up + self.bias) @ self.down

mlp = MLP.build(jr.key(0), D=8, F=32)          # every array built from its annotation
print(mlp(jnp.ones(8)).shape)            # written for one vector
print(mlp(jnp.ones((4, 16, 8))).shape)   # called on a batch of sequences
```

```
(8,)
(4, 16, 8)
```

The class says what the block computes, and which sizes each array has. The
library reads those annotations and gets the following from them, with no
other description of the model.

**Checks**, with the size's origin:

```python
try:
    mlp(jnp.ones(5))
except expex.ShapeError as e:
    print("\n".join(str(e).splitlines()[:6]))
```

```
MLP.__call__(): argument `x` does not match its annotation.

    declared  x: f32[D]
    received     f32[5]

    D is 8 (from `self.up: f32[8, 32]`), but axis 0 of `x` is 5.
```

**A proof for every size**, a **cost formula**, and a **summary**, none of
which needs data:

```python
print(expex.tools.prove(MLP.__call__).ok)
print(expex.tools.cost(MLP.__call__))
print(expex.tools.summary(mlp))
```

```
True
MLP.__call__   (sizes: D, F)
  flops        4·D·F + 9·F + D
  parameters   2·D·F + F
  largest      f32[F] (F elements)
MLP   (D=8, F=32)
module  class        params  formula      bytes   flops  flops formula
──────────────────────────────────────────────────────────────────────
up      f32[D, F]       256  D·F        1.02 kB
bias    f32[F]           32  F            128 B
down    f32[F, D]       256  D·F        1.02 kB
──────────────────────────────────────────────────────────────────────
total   MLP             544  2·D·F + F  2.18 kB  1.32 k  4·D·F + 9·F + D
```

**Shardings** from axis names, an **optimizer mask** from the annotations, and
**checkpoints** checked against them:

```python
mesh = jax.make_mesh((jax.device_count(), 1), ("data", "model"),
                     axis_types=(jax.sharding.AxisType.Auto,) * 2)
specs = expex.sharding.shardings(mlp, mesh, F="model")       # split the hidden width
print(specs.up.spec, specs.bias.spec, specs.down.spec)
print(expex.mask(mlp, lambda path, spec: spec.ndim == 2))   # weight decay on matrices

expex.save(mlp, "mlp.npz")
try:
    expex.load(MLP, "mlp.npz", F=64)                 # the file has F = 32
except expex.ShapeError as e:
    print(str(e).splitlines()[4].strip())
```

```
P(None, 'model') P('model',) P('model',)
MLP
  up: True
  bias: False
  down: True
F is 64 (from F=64 passed to expex.load), but axis 1 of `up` is 32.
```

**Migration** works the other way: `expex.tools.annotate` runs plain JAX code on
examples and proposes the annotations, grouping sizes by how data flows
between them rather than by coincidence of value:

```python
def ffn(params, x):
    h = jax.nn.gelu(x @ params["up"] + params["bias"])
    return x + h @ params["down"]

example = {"up": jnp.ones((8, 32)), "bias": jnp.ones(32), "down": jnp.ones((32, 8))}
print(expex.tools.annotate(ffn, example, jnp.ones((4, 8))).signature)
```

```
def ffn[B, D, A](params: Params[D, A], x: f32[B, D]) -> f32[B, D]:
```

The same signatures also drive the architecture diagrams
(`expex.tools.diagram(Transformer.__call__)`, drawn from the code of
[`examples/transformer.py`](../examples/transformer.py)), the line-by-line
profiles, the NaN finder and the editor hints described in the rest of the
guide:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/transformer_dark.png">
  <img src="images/transformer.png" alt="The transformer of examples/ drawn from its code: tokens, an embedding, a Block × L container holding LayerNorm, Attention, MLP and residual adds, then the final norm and unembedding">
</picture>

The point is not any one of these tools. Each exists elsewhere in some form.
The point is that none of them needs its own description of the model. In a
typical JAX codebase, the shapes are stated in a docstring, again in an `assert`,
again in the `in_axes` of a `vmap`, again in a `PartitionSpec`, again in an
optimizer's mask function, and again in the checkpoint loader. These copies
drift apart. In expex they are one annotation, and the tools read it.

## 2. How it works

expex is a thin layer over JAX. It does not wrap arrays or replace `jax.jit`,
`jax.grad` or `jax.vmap`: an `@expex.fn` is a Python callable that JAX
transforms like any other. Six mechanisms do the work.

### Annotations are read as text (Python 3.14)

`f32[T + 1]` is not a valid annotation in older Pythons: `T` is a type
parameter, and adding 1 to it raises. Python 3.14 evaluates annotations
lazily (PEP 649), and its `annotationlib` module can return them as the text
that was written. expex reads that text and evaluates it again, with each
size replaced by a symbol that records arithmetic:

```python
def grow[T](x: f32[T]) -> f32[T + 1]:
    return jnp.pad(x, (0, 1))

try:
    grow.__annotations__
except TypeError as e:
    print("TypeError:", e)
print(annotationlib.get_annotations(grow, format=annotationlib.Format.STRING))
print(expex.fn(grow)(jnp.ones(3)).shape)
```

```
TypeError: unsupported operand type(s) for +: 'typing.TypeVar' and 'int'
{'x': 'f32[T]', 'return': 'f32[T + 1]'}
(4,)
```

Each signature is parsed into specs once. Sizes can be computed
(`f32[heads, D // heads]`), constrained by a leading `assert D % heads == 0`,
fixed by a type parameter's bound (`def f[B, Rows: Literal[6]]`), or variadic
(`f32[*Batch, D]`). Annotations can be nested in containers, NamedTuples,
dataclasses and structs, so *collections* of arrays have shapes too:
`params: Params[D, A]` binds `D` from whichever field shows it first.

### Sizes are type parameters, and the body uses them by name

PEP 695 syntax (`def f[B, T, D](...)`, `class MLP[D, F]`) declares the sizes
where a reader looks for them. expex rewrites the body so that these names
mean something there too: as a value, `D` is its size in this call
(`jnp.zeros(D)`, `range(T)`, `xz[:, :E]`); as an axis argument, it is that
axis (`x.mean(T)`, `axis=T`). Contractions and reshapes name only their
result: `expex.einsum(q, k, to=(B, T, S))`, `expex.rearrange(x, to=(H, T, K))`.
The sizes are bound when the arguments are checked, so under the prover the
same names are symbols, and code built from them is proved for all sizes.

### Plain control flow, converted from source

JAX asks for `lax.scan`, `lax.cond` and `lax.while_loop` wherever control flow
depends on traced values. expex reads the function's source, rewrites each
`if`, `while` and `for` into a call to a small runtime, and compiles the result
in the original's globals and closure. At run time, the runtime looks at what
it got: on Python values each statement runs exactly as written; on traced
values `if` becomes `lax.cond`, `while` becomes `lax.while_loop`, and `for`
becomes `lax.scan` (a `for` over a list runs as written). Where another
lowering is faster, a [lowering pass](performance.md) chooses it: a `for` whose
iterations carry nothing becomes `vmap`, a loop over identical layers one scan
over them stacked. `x[i] = v` becomes `x.at[i].set(v)`, and `break`, `continue`
and `return` inside loops are lowered to flags. `expex.tools.explain(f)` says what happened:

```python
@expex.fn
def smooth[T, D](xs: f32[T, D], decay: f32) -> f32[T, D]:
    h, out = jnp.zeros(D), []
    for t in range(T):
        if decay > 0:
            h = decay * h + (1 - decay) * xs[t]
        else:
            h = xs[t]
        out.append(h)
    return jnp.asarray(out)

jax.jit(smooth)(jnp.ones((5, 3)), 0.9)
print(list(expex.tools.explain(smooth).flow.values()))
print(expex.tools.prove(smooth).ok)
```

```
['for -> lax.scan (carries h)', 'if -> lax.cond']
True
```

The conversion stops where Python semantics cannot be kept on traced values,
and says so rather than guessing. A list that grows inside a traced `if` would
have a data-dependent length; a non-array value changing inside a traced loop
cannot be carried by `lax.while_loop`; a plain object's attribute assigned in a
traced branch would be assigned once, at trace time. Each is a `StageError` with a code
([EX204–EX211](errors.md#ex204)) and a fix:

```python
@expex.fn(jit=True)
def positives(x: f32) -> f32:
    ys = []
    if x > 0:
        ys.append(x)
    return jnp.asarray(ys).sum()

try:
    positives(1.0)
except expex.StageError as e:
    print(e.code, str(e).splitlines()[0].split(", ")[-1])
```

```
EX205 so the list's length would depend on data.
```

Updates of what a function does not own (a global, a closure's variable) are
left as plain Python ([Limits](#5-limits-and-trade-offs)).

### Proofs from JAX's shape polymorphism

`jax.export` can trace a function with *symbolic* sizes, for exporting a
program that works for any batch size. Its symbolic dimensions support
arithmetic and comparisons, so the shapes they produce are expressions:

```python
from jax import export

T, D = export.symbolic_shape("T, D")
spec = jax.ShapeDtypeStruct((T, D), jnp.float32)
print(jax.eval_shape(lambda x: x[1:] - x[:-1], spec).shape)
```

```
(T - 1, D)
```

`expex.tools.prove` builds abstract inputs from the annotations, one symbolic
dimension per size, with the leading `assert`s as constraints, and traces
the function with `jax.eval_shape`. If the traced result has the declared
shape, the annotation holds for every size, without data and without
compiling. Parameters such as `heads: int` are tried at a few values; a struct
argument is invented from its class; a callable argument is replaced by a
stand-in that returns its declared result. When a shape operation is
inconclusive on symbols, the prover falls back to a few concrete sizes and
reports `spot-checked`, not `proved`. `expex.tools.cost`, the summaries, the
profiles and the diagrams run on the same symbolic trace, which is why their
outputs are formulas.

### Batching from annotated core ranks

An annotation says how many axes are the function's own. A call whose
arguments have more leading axes than that is mapped over the extra ones,
like `jnp.vectorize` with its core dimensions read from the signature. This
is the feature that removes the most code in the ports: norms, MLPs, losses,
game rules and ray renderers are written for one element and called on
batches, with no `vmap` and no `in_axes`. A call is mapped only when extra
leading axes are all that keep it from matching, so a correctly shaped call
runs exactly as before; `vectorize=False` turns it off.

Nested mapping has a cost that the ports exposed (section 3): `vmap` of a
per-point layer inside a per-ray function gives XLA dots with several free
axes, and element-wise work between them that XLA:CPU cannot update in place.
How a mapped call is handed to XLA is not part of what it means, so expex
lowers it through [lowering passes](performance.md): value-preserving rewrites,
each switchable, that merge those axes as a hand-written
`reshape(rays * samples, features)` would ([`flat_dots`](performance.md#flat_dots-one-batch-axis-per-dot),
[`merge_nested_maps`](performance.md#merge_nested_maps-the-element-wise-work-flat-too)).

### What runs per call, and what only at trace time

Everything above happens in Python, before XLA sees the program. Under
`jax.jit`, the checks, the size bindings and the control-flow decisions run
once, while tracing, and leave nothing in the compiled program. The jaxpr of a
typed function is the jaxpr of the same plain function:

```python
@expex.fn
def mix[B, T, D](x: f32[B, T, D], w: f32[D, D]) -> f32[B, T, D]:
    return jnp.tanh(x @ w)

def mix_jax(x, w):
    return jnp.tanh(x @ w)

args = jnp.ones((2, 3, 4)), jnp.ones((4, 4))
print(str(jax.make_jaxpr(mix)(*args)) == str(jax.make_jaxpr(mix_jax)(*args)))
```

```
True
```

What remains per call is Python dispatch. `benchmarks/` measures it against
the same thing written in plain JAX, on a 4-core CPU (best of 40 rounds
of 100 calls each;
[`results/overhead-cpu-2026-12-06-v0.4.md`](../benchmarks/results/overhead-cpu-2026-12-06-v0.4.md)):

| Case | Plain JAX | expex | Difference |
|---|---|---|---|
| jitted call (`x @ w`, 4 × 8) | 4.5 µs | 6.2 µs | +1.6 µs |
| jitted method on a struct | 6.4 µs | 10.6 µs | +4.3 µs |
| `donate=("state",)` step, against `donate_argnums=0` | 5.0 µs | 7.2 µs | +2.2 µs |
| typed call (checks; compiled from its first call) | — | 11.4 µs | +11.4 µs |

A compiled `@expex.fn` stays an `Fn`: each call looks for traced arguments (a
call made while tracing runs inline) and at the settings in effect, then calls
one `jax.jit`. That costs a couple of microseconds, more for a method, whose
struct argument is flattened to look for tracers; it is the price of compiling
every function by default rather than only those marked `jit=True`. An eager
*mapped* call is compiled from its second call on, so it ran in 22.8 µs where an
uncompiled `jax.vmap` took 323 µs; that compares compiled with uncompiled code,
and says only that eager batching is not a trap.

## 3. Evidence: seven ports

To test the idea on code that people use, seven JAX projects were rewritten in
this style and checked against the originals, with the original's parameters
loaded into the port ([each port in detail](#the-seven-ports-in-detail)).

| Project | Lines of code, port vs original | Matches the original | Functions proved |
|---|---|---|---|
| PureJaxRL PPO | not counted | first 55–64 of 976 updates identical (depends on the CPU), then float32 drift | all |
| mamba-jax | not counted | logits to 6e-7, sampled tokens exact | 12 |
| llama-2-jax | 101 in 1 file vs 478 in 15 | logits to 8e-7, greedy tokens exact | 11 |
| Pgx Connect Four, Othello | 81 vs 161; 107 vs 204 | every field of every state, 1,024 games | 15 |
| Vision Transformer | 85 vs 183 (157 without the ResNet stem) | logits to 5e-7, gradients to 9e-7 | 8 |
| mctx MuZero, Gumbel MuZero | 340 in 1 file vs 691 in 7 | every array of every tree bit-identical | 26 |
| JaxNeRF | 138 vs 334 | pixels to 2.4e-7, training loss exact | 12 |

Lines count code only, no blanks, comments or docstrings, and the originals
often do more (ViT has more classifier options; the port writes out the
attention, dense and norm layers that the original takes from Flax). The
counts are detailed [below](#the-seven-ports-in-detail); the PPO
and Mamba ports were not counted the same way.

**Readability** is the harder claim to measure. The clearest case is mctx's
tree search, which the original writes for a batch of trees with
`lax.while_loop`, `lax.cond` and `vmap`. Its backward pass:

```py
# mctx (excerpt)
def body_fun(loop_state):
    tree, leaf_value, index = loop_state
    parent = tree.parents[index]
    count = tree.node_visits[parent]
    action = tree.action_from_parent[index]
    reward = tree.children_rewards[parent, action]
    leaf_value = reward + tree.children_discounts[parent, action] * leaf_value
    parent_value = (tree.node_values[parent] * count + leaf_value) / (count + 1.0)
    children_values = tree.node_values[index]
    children_counts = tree.children_visits[parent, action] + 1
    tree = tree.replace(
        node_values=update(tree.node_values, parent_value, parent),
        node_visits=update(tree.node_visits, count + 1, parent),
        children_values=update(tree.children_values, children_values, parent, action),
        children_visits=update(tree.children_visits, children_counts, parent, action))
    return tree, leaf_value, parent

tree, _, _ = jax.lax.while_loop(cond_fun, body_fun, loop_state)
```

The port (`examples/mctx/search.py`), written for one tree, `Tree[N, A, E]`:

```py
while node != ROOT:
    parent, action = self.parents[node], self.action_from_parent[node]
    value = self.children_rewards[parent, action] + self.children_discounts[parent, action] * value
    child_values[parent, action] = values[node]
    child_visits[parent, action] += 1
    values[parent] = (values[parent] * visits[parent] + value) / (visits[parent] + 1.0)
    visits[parent] += 1
    node = parent
```

Both compile to a `lax.while_loop`, and the trees they build are
bit-identical.

**Speed.** `benchmarks/` runs each original and its port on the same inputs,
jit-compiled, in interleaved rounds, and reports the best round, the median,
and an interquartile range that pairs the original's quartiles with the
port's opposite ones. The numbers below are from one run of every port at its
default CPU config, on the final pre-release code, 25 rounds per measure, on a
4-core VM (load average 2.0 at the start, 1.2–3.6 during the run;
[`results/cpu-2026-12-06-v0.1.md`](../benchmarks/results/cpu-2026-12-06-v0.1.md)).
No GPU results exist yet. Above 1x the port is faster, below 1x slower:

| Measure | Best (median; IQR range) |
|---|---|
| PPO, full training run | 1.02x (1.00x; 0.96–1.07) |
| Mamba forward, T = 2,048 | 5.51x (6.05x; 5.15–6.90) |
| Mamba gradient | 4.43x (4.93x; 4.40–5.31) |
| Mamba generation | 0.95x (0.98x; 0.87–1.11) |
| Llama forward | 1.27x (1.15x; 1.03–1.50) |
| Llama gradient | 1.63x (1.63x; 1.40–1.82) |
| Llama generation | 1.47x (1.49x; 1.29–1.65) |
| Connect Four, 1,024 games | 1.50x (1.38x; 1.20–1.61) |
| Othello, 1,024 games | 0.89x (1.09x; 0.98–1.18) |
| ViT-Ti/16 forward | 0.97x (0.97x; 0.82–1.10) |
| ViT-Ti/16 gradient | 1.01x (1.03x; 0.95–1.12) |
| mctx MuZero | 0.81x (0.95x; 0.83–1.10) |
| mctx Gumbel MuZero | 1.18x (1.09x; 0.95–1.26) |
| NeRF render | 0.97x (1.04x; 0.94–1.12) † |
| NeRF gradient | 1.00x (1.01x; 0.95–1.07) † |

† Re-run after the nested-mapping fix described below, 20 rounds, `benchmarks/results/nerf-cpu-2026-12-06-v0.1.md`; the run above had 0.89x (0.89x; 0.82–0.97) and 0.95x (0.94x; 0.87–1.05).

Mamba is clearly faster, and that is not the library's doing: the original
materialises the full `T × E × N` decay tensor before scanning and
recomputes it under `jax.checkpoint`, while the port's plain `for` loop over
time computes one step's decay at a time. Writing the loop plainly made the
cheap version the obvious one, but the same loop can be written in plain JAX
with `lax.scan`. Connect Four and all three Llama measures are faster too,
with ranges above 1. Gumbel MuZero (1.18x, 1.09x median), the ViT gradient
(1.01x, 1.03x median) and PPO (1.02x, 1.00x median) are at or above 1 at both
the best round and the median, but their ranges cross 1: about the same speed,
not a clear win. Othello's best round is slower and its median faster (0.89x,
1.09x median; 0.98–1.18): about the same. Three are below 1 at both the best
round and the median, with ranges that cross 1, so they are about the same
speed or slightly slower: Mamba generation (0.95x, 0.98x median), MuZero (0.81x
at the best round, 0.95x median) and the ViT forward pass (0.97x, 0.97x
median). The NeRF render was the one clear slowdown in this run (0.89x at both
the best round and the median; 0.82–0.97); the nested-mapping fix below brought
it to 0.97x (1.04x median; 0.94–1.12) and its gradient to 1.00x (1.01x).

An A/B run of the previous release candidate's code against this code (NeRF
and Mamba, alternating, on the same machine) showed the ports' own times
unchanged, so the differences from the previous v0.1 run, taken on a quieter
VM, are run-to-run variation, mostly on the originals' side, not a regression.
Earlier runs on a heavily loaded machine gave much wider ranges, and a larger
Mamba speedup (14x forward) that later runs do not reproduce; they are no
longer quoted (their files are in the history at commit `2891a76`).

**The gaps, and how they were closed or narrowed.** Earlier runs, before the fixes below
and under a load average of 9 to 17, showed four gaps whose ranges stayed
below 1, or nearly: ViT gradients at 0.78x (0.73x median; 0.58–0.94), NeRF
gradients at 0.62x (0.93x median; 0.73–1.06), Mamba generation at 0.47x
(0.64x median; 0.38–0.92), and Othello at 0.71x (0.75x median; 0.57–1.08).
Reading the compiled HLO explained three of them:

- *Dot batching.* ViT and NeRF write layers for one token or one point and
  call them on batches, so their matmuls were nested `vmap`s. XLA:CPU got dots
  with several free axes, and transposes and copies around them. expex now
  merges those batch axes while mapping, which is what the originals' reshapes
  do by hand (the [`flat_dots`](performance.md#flat_dots-one-batch-axis-per-dot) pass).
- *Layer unrolling.* A loop over identical layers is one `lax.scan`, which
  stacks its activations and does not fuse across layers. Stacks of up to 32
  layers are now given to XLA unrolled, with a barrier between layers (the
  [`scan_layers`](performance.md#scan_layers-a-stack-of-identical-layers-as-one-scan) pass).
  This brought Mamba's generation, whose original unrolls its layers, to about
  the original's speed.

In the run above, those three measures are at 1.01x (ViT gradient, 1.03x
median), 0.95x (NeRF gradient, 0.94x median) and 0.95x (Mamba generation, 0.98x
median): about the same speed, though the NeRF gradient and Mamba generation
are still slightly below 1 at both the best round and the median.

**The NeRF render: element-wise work between flat matmuls.** That run left
the NeRF render at 0.89x. Profiling showed sampling, compositing and the
positional encoding cost the same in both programs; the whole gap was the
MLP's element-wise work, which stayed on `[rays, samples, width]` between
flattened matmuls, where XLA:CPU could not update it in place. expex now runs
a per-point layer called in a per-ray function as one mapped call over rays ×
points (the [`merge_nested_maps`](performance.md#merge_nested_maps-the-element-wise-work-flat-too)
pass). The outputs are bit-identical; the render went to 0.97x (1.04x median)
and the gradient to 1.00x (1.01x), with `benchmarks/results/nerf-cpu-2026-12-06-v0.1.md`.

**Othello, a lesson about XLA:CPU.** The fourth gap was in the port's code,
not the library. Pgx's Othello shifts the board with precomputed mask tables.
The port instead computed each direction's edge mask from the row and column
of each square, in the shift itself, which reads better and needs no table.
It was correct, but XLA:CPU recomputed those masks for every game in the
batch, which made the run about 10% slower. With the masks computed once,
outside the shifts, Othello runs at about Pgx's speed (0.89x best, 1.09x
median, 0.98–1.18 in the run above), with every state still identical. A related fact decided the board's layout:
XLA:CPU runs the shifts of a `[games, 64]` board about three times faster
than those of a `[games, 8, 8]` one, so the port keeps it flat, as Pgx does.
Neither fact is about expex, and both are the kind of thing a port only finds
by profiling.

### The seven ports in detail

What each port changed, how it was checked against its original, and what it
measured. Speeds are from the run above
([`benchmarks/results/cpu-2026-12-06-v0.1.md`](../benchmarks/results/cpu-2026-12-06-v0.1.md)):
the best of 25 interleaved rounds, then the median; above 1x the port is
faster, below 1x slower.

- **[PureJaxRL](https://github.com/luchris429/purejaxrl) PPO** (`examples/ppo/`):
  plain loops instead of four nested `lax.scan`s, `if done:` for the
  auto-reset, and the network and advantage estimate written for one
  environment and called on all of them. Identical to the original for the
  first 55 to 64 of 976 updates, depending on the CPU, then drifting as
  float32 programs do; the same speed (1.02x best, 1.00x median for the full
  training run); all shapes proved.
- **[mamba-jax](https://github.com/vvvm23/mamba-jax) Mamba** (`examples/mamba/`):
  the selective scan is a plain `for` loop over time, sizes are used by name
  (`xz[:, :E]`, `jnp.zeros((E, N))`), and generation is a loop carrying the
  layers' states. Logits match the original to 6e-7, gradients to 8e-7
  (relative) and sampled tokens exactly; all 12 functions are proved. On a
  2048-token sequence on CPU it runs 5.51x faster forward (6.05x median) and
  4.43x faster for gradients (4.93x median): the original materialises the full
  `T x E x N` decay before scanning, and recomputes it under `jax.checkpoint`
  to save memory. Generation, one token at a time, runs at about the
  original's speed, slightly slower at the best round (0.95x best, 0.98x
  median; range 0.87–1.11), with the layers unrolled when compiled as the
  original's are.
- **[llama-2-jax](https://github.com/ayaka14732/llama-2-jax) Llama 2** (`examples/llama/`):
  grouped-query attention contracted by axis name (`expex.einsum(q, cache.k,
  to=(G, R, T, S))`) with the head layout in the weights' annotations
  (`wq: f32[D, G, R, K]`), norms and the SwiGLU MLP written for one token and
  called on the sequence, and one code path for training and generation: a
  forward pass runs over an empty KV cache, and greedy decoding is a plain
  loop carrying the layers' caches. Logits match the original to 8e-7,
  gradients to 7e-7 (relative) and the tokens from its own KV-cache
  generation loop exactly; all 11 functions are proved. 101 lines of code in
  one file, against 478 in 15 (the model with its shape checks and
  initialisers, and the generation loop). On CPU (4 layers, width 256, 8
  query and 2 key/value heads, batch 4) the forward pass over 256 tokens runs
  at 1.27x (1.15x median), gradients at 1.63x (1.63x median) and greedy
  generation at 1.47x (1.49x median).
- **[Pgx](https://github.com/sotetsuk/pgx) Connect Four and Othello** (`examples/pgx/`):
  one game per `expex.Struct`, with the rules as plain `if` / `for` / `while`.
  A Connect Four win is found by a `while` walk from the new stone, and a move
  is `board[row, col] = self.color`. Othello's eight directions are one `for`
  loop, staged as a `lax.scan`. A batch of games is `Othello.new(keys)`,
  mapped over the keys, and `state.step.vectorize(actions)` steps it (a
  plain call never maps over `self`). Over 1,024 random games of each,
  illegal moves and passes included, every field of every state is identical
  to Pgx's: observation, rewards, termination, legal-action mask and board.
  The shapes of all 15 functions are proved. On CPU with 1,024 parallel
  games, Connect Four steps 1.50x faster than Pgx (1.38x median) but takes
  about 0.9 s longer to compile (1.80 s against 0.94 s); Othello runs at about
  Pgx's speed, 0.89x at the best round and 1.09x median, with its edge masks
  computed once rather than per shift. The rules take half the lines:
  81 vs 161 for Connect Four, 107 vs 204 for Othello.
- **[Vision Transformer](https://github.com/google-research/vision_transformer) ViT** (`examples/vit/`):
  the image size is in the model's signature (`image: f32[GH * P, GW * Q, C]`:
  a grid of GH x GW patches of P x Q pixels), and the image is cut into patches
  by naming the axes it splits into (`expex.rearrange(image, to=(GH, P, Wpx, C))`,
  then `to=(GH, GW, P, Q, C)`) and contracted with the patch kernel by name,
  with no convolution, reshape chain or einops string. A leading `assert Hpx % P
  == 0 and Wpx % Q == 0` states that patches are whole. Heads are contracted by
  axis name (`expex.einsum(q, k, to=(H, T, S))`), the norms and MLP are
  written for one token and the model for one image, the loop over layers is
  a plain `for` (one `lax.scan`), and a batch of images is `model(images)`.
  On non-square images in non-square patches (32 x 24 in 4 x 2), logits match
  the original to 5e-7 and gradients to 9e-7 (relative); all 8 functions are
  proved. 85 lines of code against 183 for `vit_jax/models_vit.py`, or 157
  without its ResNet stem (lines of code only, no blank lines, comments or
  docstrings; the original still has more classifier options, a pre-logits
  layer and dropout, and uses Flax's attention, dense and norm layers, which
  the port writes out). On CPU (ViT-Ti/16, 224 x 224, batch 8, jit-compiled)
  the port runs at about the original's speed: the forward pass at 0.97x
  (0.97x median), slightly slower but within the noise (range 0.82–1.10), and
  gradients at 1.01x (1.03x median). Gradients were 0.7x until expex merged
  the batch axes of mapped matmuls and unrolled short layer lists when
  compiling, after which the compiled programs match the original's
  operation counts.
- **[mctx](https://github.com/google-deepmind/mctx) MuZero and Gumbel MuZero** (`examples/mctx/search.py`):
  tree search, the hard case for plain control flow. mctx writes the search for
  a batch of trees with `lax.fori_loop`, `jax.vmap`ped `lax.while_loop`s and
  `lax.cond`. The port writes it for one tree, `Tree[N, A, E]`, as plain Python:
  `simulate` takes the root step and then descends `while` the child is
  expanded; `backward` is `while node != ROOT:` with `visits[parent] += 1`;
  `search` is `for sim in range(S):` with `if child == UNVISITED:`. Called on a
  batch of roots, `search` maps over the trees, and the per-tree key split of
  a mapped call reproduces mctx's `split(key, B)`. The recurrent function is
  written for one state and returns a `Step[A]`.
  Over four batched searches of 8 trees with 32 simulations (both policies,
  with and without an invalid-action mask and `max_depth`), every array of
  every tree is bit-identical to mctx's, and so are the action weights, actions
  and root values. One tree searched eagerly in plain Python (no `vmap`, no
  `jit`) matches to one float32 ulp. All 26 functions are proved, including
  the search and both policies: their model and selection callables are typed
  by what they return (`Callable[..., tuple[Step[A], f32[E]]]`). The ported
  parts take 340 lines of code in one file, against 691 in 7 files. That
  counts code lines only (no blanks, comments or docstrings) of `tree`,
  `search`, `action_selection`, `qtransforms` (without `qtransform_by_min_max`),
  `seq_halving`, the two policies with their helpers, and their types in
  `base`. On CPU (batch 64 x 64 simulations, jit-compiled) the port runs at
  about mctx's speed. MuZero is slower at the best round, 0.81x, and 0.95x at
  the median, with a range of 0.83–1.10; Gumbel MuZero runs at 1.18x (1.09x
  median), with a range of 0.95–1.26, so not a clear win.
- **[JaxNeRF](https://github.com/google-research/google-research/tree/master/jaxnerf) NeRF** (`examples/nerf/`):
  everything written for one ray and called on a batch of rays: stratified
  sampling, alpha compositing (`weights @ rgb`), the piecewise-constant PDF
  (a `jnp.cumsum` and a `jnp.searchsorted` in place of the original's
  `[..., None, :]` mask trick), with no batch axis and no `[..., None, :]`
  anywhere. The MLP is written for one point, with its sizes in the class
  (`MLP[P, V, W, C]`), and the skip connection is in the structure
  (`before_skip`, `skip`, `after_skip`) rather than an `i % skip_layer` test.
  Random numbers are drawn per batch, as the original draws them, so the
  samples are the same for the same keys. On 64 camera rays (64 coarse + 128
  fine samples, randomized and not), rgb, disparity and opacity match the
  original to 2.4e-7, the training loss exactly, and gradients to 1.6e-6
  (relative); all 12 functions are proved. 138 lines of code in one file,
  against 334 (`model_utils.py` without the noise helper, `models.py` without
  the model-zoo helper, and the dataset's ray generation; 317 against 138
  when both are formatted alike). On CPU (1,024 rays, width 256, depth 8),
  the port runs at about the original's speed: the render at 0.97x (1.04x
  median; range 0.94–1.12) and the gradients at 1.00x (1.01x median; range
  0.95–1.07), after the nested-mapping fix (`benchmarks/results/nerf-cpu-2026-12-06-v0.1.md`; before it, 0.89x
  and 0.95x). Written per ray, the per-point MLP is run by expex as one mapped
  call over rays × points, as the original's `[rays * samples, features]`
  reshape does by hand.

## 4. What the checks found

**In dynamax.** dynamax, a library of state-space models, is annotated
throughout with jaxtyping. jaxtyping checks annotations only under
`@jaxtyped` or its import hook, and dynamax's tests run without either. Since
expex reads jaxtyping annotations directly ([Porting](porting.md#coming-from-jaxtyping)),
the experiment was to wrap all 167 annotated functions and methods in
`@expex.fn` and run dynamax's own tests (at commit `ffc626b`), with automatic
batching off. Without expex, 104 tests pass and one fails on a float
tolerance. With it, 54 fail and one test module fails to collect, all but one
of them on `ShapeError`s from the annotations of nine functions. They are
mistakes in the annotations: the code is right, and the annotations, read as
documentation, are wrong:

- `dynamics_input_weights` is `"state_dim input_dim"` in one file and
  `"input_dim state_dim"` in another; the arrays are the former.
- `_predict(probs: Float[Array, " num states"])`: a space where an
  underscore was meant, so the annotation declares two axes, `num` and
  `states`, for a vector.
- Parameters annotated `"state_dim state_dim"` are passed with a leading time
  axis, which the code supports and the annotation does not say.
- `None` and scalars passed where `inputs: Float[Array, "input_dim"]` is
  declared.

This was recorded in the commit that added jaxtyping support (`0fe5818`). The
run's logs are not in the repository.

**In expex itself.** The ports were also the library's hardest tests, and
each one found bugs, now regression tests beside the feature they broke. Pgx found
that `0 <= r < 8` was not converted when nothing else in the function was, so
under `jit` Python asked for a tracer's truth value. Llama found that a
method whose annotations named its own class lost all of them, silently, so
nothing in it was checked or proved. ViT found that the prover used
`H % P == 0` only when `P` was a number, so a patch grid was spot-checked
rather than proved, and mctx that a callable argument with a declared result
was skipped by the prover instead of proved for any such function. A traced
`if` traced each branch more than once. Another silent failure:
`f32[T ** 2]` and `f32[T / 2]` evaluated to nothing usable, so the annotation
was dropped and a wrong shape passed. They are now an error when the function is defined
([EX403](errors.md#ex403)), and so is `f32[T and D]`, which Python reads as `f32[D]`.

## 5. Limits and trade-offs

- **Python 3.14 only.** Size arithmetic in annotations depends on lazy
  annotations and `annotationlib`, so expex does not run on older versions.
- **Conversion needs source.** Functions defined with `exec` or at a bare
  interactive prompt run unconverted, and `expex.tools.explain(f)` says why. Wrapping
  another decorator (jaxtyping's `@jaxtyped`) also leaves the body
  unconverted.
- **Some constructs are refused.** Lists that grow under a traced condition,
  non-array values changing in a traced loop, `range` with a traced step,
  in-place updates of Python objects in traced code. A variable assigned on
  only one traced path reads as zeros on the other. The errors are specific,
  but they are constraints on how you write.
- **Some constructs are left as plain Python:** in-place updates of a global or
  a closure's variable, and a state-changing call inside a larger expression
  (`y = cell(x)` rebinds `cell`; `y = 2 * cell(x)` does not). A traced
  `if` or loop that assigns a variable shared with a nested function writes
  it once per traced branch, not once per branch taken.
- **No views, no traced recursion.** `row = x[i]` is a copy, as in JAX:
  `row[j] = v` rebinds `row` and leaves `x` alone. A function that calls
  itself under a traced condition never stops tracing; write the loop.
- **A method that assigns into `self` returns more than its annotation says**
  to a plain-Python caller: `cell, y = cell(x)` for a method annotated
  `-> f32[D]` (inside `@expex.fn`, `y = cell(x)` rebinds `cell`). The annotation is
  checked against `y`; static type checkers see only `y`.
- **Type checkers do not understand it all.** Under mypy, `f32[T + 1]` needs
  `# type: ignore[valid-type]` and a leading `assert T >= 2` needs
  `# type: ignore[misc]`. Fixed sizes (`Rows: Literal[6]`,
  `class Rows(Dim, size=6)`) type-check unchanged. pyright, mypy and pyrefly
  check the arguments and fields as arrays; none of them checks a shape:
  pyrefly's own shape checking reads `Array[[B, T]]` with `B: IntVar`, and
  refuses such a `B` in `f32[B, T]`.
- **Automatic batching can hide mismatches.** In code whose annotations were
  never enforced, an array with an extra axis is mapped over instead of
  rejected. In the dynamax run with batching on, the 26 `ShapeError`s from
  `make_lgssm_params` did not occur: the time-varying weights were silently
  mapped over. Run such code with `expex.config.vectorize = False` first.
  Mapping over extra axes (by itself or with `.vectorize`) needs them in
  front, and never maps an argument annotated with a `*Rest` shape; a plain
  call never maps over `self`.
- **Compile time.** Some ports compile slower than their originals (one cold
  compile per measure, in the run above,
  [`results/cpu-2026-12-06-v0.1.md`](../benchmarks/results/cpu-2026-12-06-v0.1.md)):
  Connect Four 0.94 s → 1.80 s, Llama's forward pass 0.42 s → 0.55 s, MuZero
  2.38 s → 2.90 s, NeRF's gradient 2.14 s → 2.48 s, Mamba's forward pass
  0.33 s → 0.37 s and its gradient 1.02 s → 1.13 s. Others compile faster: PPO
  3.38 s → 1.92 s, Llama's gradient 1.46 s → 0.98 s, ViT's forward pass
  0.58 s → 0.38 s, Mamba's generation 1.23 s → 1.04 s, and Llama's generation
  about 1.63 s → 1.27 s (the original's is estimated from its first call); the
  rest are within 6%. Unrolling short layer stacks trades compile time for run
  time again. Scanning long Python loops instead of unrolling them is the
  other side: a 1,000-step loop compiles in 0.06 s rather than 8 s
  ([Functions](functions.md#plain-python-on-traced-values)). Compile time is
  being worked on.
- **Stateful Flax NNX modules.** Automatic mapping and loops over identical
  layers run the body under `vmap` or `lax.scan`, where NNX refuses to update
  its variables. A method that updates state (dropout drawing from
  `nnx.Rngs`, batch-norm statistics) must be written for the batch, with
  `vectorize=False` ([Interop](interop.md)).
- **It leans on JAX internals.** `debug.find_nan` and parts of the prover
  read jaxpr details, and the merged dots replace one of JAX's batching rules;
  all are tested on JAX 0.12 and may need work on later versions. A
  `spot-checked` verdict is evidence, not proof.

## 6. Related work

**jaxtyping** (and its PyTorch predecessor **torchtyping**) annotate arrays
with dtype and shape as strings: `Float[Array, "batch seq"]`. Checks run at
call time with a runtime type checker under `@jaxtyped`, which also makes
sizes consistent across one call. The annotations are compatible with static
type checkers as plain array types. expex adopts the same idea and reads
jaxtyping's annotations unchanged. It differs in what it does with them: the
sizes are type parameters usable in the body, annotations are proved for all
sizes, and they drive batching, conversion and the tools.

**Runtime shape checkers** came before. tsanley labels local variables with
shape strings (`y: 'b,d' = ...`) and checks them by tracing execution with
`sys.settrace`; it can also annotate code from a logged run, as
`expex.tools.annotate` does. tensorcheck is a decorator that checks NumPy and
PyTorch arguments against dicts of shape, dtype and value range. **chex**
gives JAX explicit assertions (`chex.assert_shape`, `assert_rank`,
`assert_equal_shape`) and testing utilities. All of these check values at run
time; none proves shapes for all sizes or uses them for anything else.

**Equinox** and **Flax** are module systems. Equinox modules are frozen
dataclasses registered as pytrees, with filtered transformations; Flax linen
separates module definitions from parameter dicts (`init` / `apply`), and NNX
uses mutable Python objects. `expex.Module` is closest to Equinox's design,
with construction from annotations added. expex also runs inside both: its
methods can be decorated with `@expex.fn` ([Interop](interop.md)).

**Named tensors** put axis names on the values: PyTorch's named tensors (a
prototype feature), xarray's labelled dimensions and coordinates, Haliax's
named axes for JAX, and Dex, a research language whose array types are
indexed by typed index sets. Operations then align and reduce by name. expex
puts the names on the signature instead. Arrays stay plain `jax.Array`s with
positional axes, so every JAX function works on them unchanged and naming
costs nothing at run time. In exchange, names do not travel with arrays
through arbitrary operations: they come from annotations, annotated locals,
the `to=` of `expex.einsum`, and the axes given to `x.rearrange`.

**Shape polymorphism in `jax.export`** is the machinery the prover is built
on. JAX uses it to export a program that works for any batch size. expex uses
it to check that a function's declared output shape follows from its declared
input shapes.

**AutoGraph**, the converter behind `tf.function`, rewrites Python `if`,
`while` and `for` on tensors into TensorFlow graph operations by
source-to-source transformation. expex's converter follows the same approach
for JAX's `lax` primitives, and adds the shape annotations: sizes used by
name, loops proved for symbolic lengths, and lowering passes that choose
between `vmap` and `lax.scan` for a `for` loop.

## 7. Summary

The library rests on one decision: shapes are written once, in the signature,
in a form that can be read as symbols. Everything else follows from reading
them. The ports give evidence that this produces shorter code (in the five
that were counted) that computes the same numbers at about the same speed on
CPU: from 0.81x (MuZero, 0.95x median) to 1.63x at the best round, except
Mamba's 4.43x to 5.51x, which comes from writing its scan differently. The
NeRF render, the last clear slowdown, went from 0.89x to 0.97x (1.04x median)
with a general fix to nested mapping. The gaps the
ports found were closed or narrowed in the library or, in Othello's case, in
the port. The dynamax experiment shows the checks find
real annotation errors in code that already had annotations. The costs are
Python 3.14, source-based conversion with its refusals, some friction with
static type checkers, and compile times that are still being worked on.

---

[← Equinox, Flax, Optax and Orbax](interop.md) · [Contents](README.md) · [Architecture →](architecture.md)
