# Changelog

## 0.2.0 · Batching, compiling and models

- A typed call given extra leading axes maps over them, so a layer written for one
  token takes a sequence and a model written for one example takes a batch;
  `vectorize=False` (or `expex.config.vectorize = False`) opts out.
- `f.vectorize(...)` maps explicitly; eager mapped calls are compiled from their
  second call; batch axes of mapped matmuls are merged so XLA sees one dot.
- An `@expex.fn` is compiled on its first call (`expex.config.jit`), with the static
  arguments read from the signature; `jit=`, `remat=`, `donate="auto"` and
  `expex.compile_cache(path)`.
- A compiled call costs what `jax.jit` costs: 4.9 µs against 4.8 µs for a small jitted
  call, 5.3 µs against 5.1 µs for a jitted method; an eager typed call adds 4.6 µs of
  checks; `donate="auto"` adds 1.1 µs per step.
- Sizes fixed by the decorator: `@expex.fn(Rows=6)`.
- `@expex.struct` classes are typed, immutable records: pytrees whose methods are typed
  calls. `@expex.module` adds parameters to a struct: modules build from
  their annotations (`Stack(key, D=64, blocks=12)`), from a config
  (`Stack(key, cfg)`), or from values; `model.sizes` reads the sizes back. An int
  field annotated with a size is that size (`heads: H = 8`).
- A loop over a list of identical layers is one `lax.scan` (unrolled for XLA up to
  `expex.config.unroll_layers`, 32 by default, with a barrier between layers, which
  keeps compile time linear in the depth).
- Inside `@expex.fn`, `model.blocks[5].w = v` (any path of fields, elements and indices,
  also `+=`, `*=`, ...) gives a new model with that part changed. A method that assigns
  into `self` changes the model for its caller: inside `@expex.fn`, `y = cell(x)`
  rebinds `cell` (also `self.cell(x)`, `net.blocks[i](x)`, in loops and branches);
  a plain-Python caller gets the new model in front of the result
  (`cell, y = cell(x)`). An update nothing reads again is an error (EX214).
- Mixed precision: `@expex.fn(compute_dtype=jnp.bfloat16)`,
  `@expex.module(compute_dtype=...)`; `expex.eps`, `expex.tiny`, `expex.huge` follow
  the dtype they meet.
- `expex.save` / `expex.load` (checked on load, onto a mesh too), `expex.tools.diff`.
- `expex.shard(f, mesh, B="data", D="model")` with shardings from axis names.

## 0.1.0 · The language core

The first release. expex is a thin layer over JAX: arrays are annotated with their
sizes in function signatures, and the library checks every call against them.
Requires Python 3.14 and JAX 0.12.

- `@expex.fn` checks every argument and the result against annotations such as
  `f32[B, T, D]`; a mismatch raises `ShapeError` naming the axis and where its size
  was bound.
- Under `jax.jit` the checks run once, while tracing: the compiled program is the one
  plain JAX gives.
- Sizes are type parameters (`def f[B, T, D]`). Derived sizes (`f32[T + 1]`,
  `f32[heads, D // heads]`), fixed sizes (`def f[Rows = 6]`), `*Rest`, `Literal`,
  `Dim` classes; `/` and `**` on sizes are refused.
- An int argument annotated with a size is that size (`heads: H`, `grid: tuple[H, W]`),
  and a product (`f32[T, H * K]`) is solved for the factor still unknown.
- Methods read sizes from annotated fields of `self` (`f32[self.heads]`).
- Every error has a code (`EX101`), `e.code`, and a link to its section of
  `docs/errors.md`.
- `@expex.random` gives a function an implicit PRNG key: `expex.key()` inside it is
  fresh on every call; `expex.rng(key)` and `expex.seed(n)` set the source.
- `expex.prove` checks that the declared result shape follows from the declared
  inputs for every size, using JAX's shape polymorphism; also `pytest --expex pkg`.
- `if` / `else`, ternaries, `and` / `or`, `while`, `for`, `break` / `continue` /
  `return` on traced values are converted from source to `lax.cond` / `select`,
  `lax.while_loop` and `lax.scan`; `for t in range(T)` with `.append` becomes a scan.
- In-place updates of locals (`board[r, c] = v`, `visits[i] += 1`, `del x[i]`, list
  `pop` / `insert` / `extend`), `assert`, `print`, `min` / `max` work on traced values;
  an assignment into a parameter that is never used again is an error (EX214),
  unless a converted caller made the call as a statement: `normalize(x)` rebinds
  its `x`. Dict items and in-place array methods (`x.sort()`, `x.fill(v)`) are updated
  the same way.
- `match`, `try` / `except` around a traced `raise`, `return` inside `try` / `with`,
  `breakpoint()` and f-strings in `print` / `raise` / `assert` work on traced values.
- Data-dependent lengths with a declared bound: `x[mask]`, a filtered comprehension
  and `ys = expex.bounded(n)` appended to under a traced `if` or `while` give a
  `Padded` (`values`, `count`, masked reductions).
- A loop's `else` and the code inside `try` / `with` are converted too; variables
  shared with a nested function (`nonlocal`, `global`, closures) are written through.
- Sizes are usable by name in the body (`jnp.zeros(D)`, `x.sum(T)`, `axis=T`);
  helpers and lambdas defined inside a call see its sizes.
- Constraints on sizes are leading `assert`s (`assert D % heads == 0`), checked
  before the body runs and assumed by the prover; an equality gives the size it
  determines (`assert D == H * K`); annotated locals
  (`h: f32[B, D] = ...`) are checked too.
- Undecidable size comparisons split a proof into regions; a `spot-checked` verdict
  is evidence, not proof.
- `expex.einsum(q, k, to=(B, T, S))` and `x.rearrange(H, T, K)` by axis name; a product
  axis (`f32[T, H * K]`) is split into its factors and merged back (`x.rearrange(T, H * K)`).
  Axis names pass through elementwise calls (`jnp.tanh(x).rearrange(H, T, K)`).
