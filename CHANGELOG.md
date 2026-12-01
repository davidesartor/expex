# Changelog

## 0.3.0 · Tools, ecosystem and ports

- `expex.tools.cost`: FLOPs, parameters and the largest array as formulas in the sizes, or
  numbers for given sizes; `expex.debug.profile` per source line.
- `expex.tools.summary`: parameters, bytes and FLOPs per module.
- `expex.tools.diagram`: architecture diagrams drawn from the code, as SVG, PNG or an
  interactive HTML page; `expex.tools.diagram.timed` colours them by measured time, and a
  `ShapeError` carries `e.diagram` with the failing call in red.
- `expex.tools.inspect`: summary, diagram, cost, activations and line profile on one page.
- `expex.debug`: `shapes` (line by line), `find_nan`, `watch` (activations and
  gradients per layer), `ops`, `timing`, `memory`.
- Notebook displays for structs, errors, proofs and costs.
- `@expex.fn` on Equinox and Flax NNX methods (sizes from annotated fields), and
  inside Flax linen; structs and Equinox modules nest both ways.
- Optax optimizes structs as they are; `expex.mask` builds optimizer masks and
  Equinox partitions from paths and annotations. Orbax checkpoints structs.
- jaxtyping annotations (`Float[Array, "b t"]`) are read as they are;
  `python -m expex migrate jaxtyping` rewrites them in expex's style.
- `expex.tools.annotate(f, *examples)` proposes annotations for plain JAX code from one
  run, with `.diff()` and `.apply()`.
- `python -m expex pkg/` proves a package from the terminal, with `--watch` on save;
  `python -m expex shapes file.py --json` for editors, and a VS Code extension in
  `editors/vscode/` (not published).
- Seven projects ported as examples, each checked against the original and with
  every shape proved: PureJaxRL PPO, mamba-jax, llama-2-jax, Pgx (Connect Four,
  Othello), Vision Transformer, mctx (MuZero, Gumbel MuZero), JaxNeRF; a multi-device
  training example; notebooks for each.
- The ports against their originals on a quiet 4-core CPU, best of 25 rounds (median):
  Mamba 5.2x forward (5.8x) and 5.4x gradients (6.0x), from writing the scan one step
  at a time; Llama 1.08x forward, 1.61x gradients, 1.48x generation; Connect Four
  1.50x, Othello 1.07x; PPO, mctx and Mamba generation the same; ViT slightly slower
  (0.92x forward, 0.93x gradients) and NeRF's render slightly slower (0.96x).
  Source: `benchmarks/results/cpu-2026-11-25-v0.1.md`.
- Control-flow conversion is checked with a differential fuzzer (about 26,000
  generated programs run as plain Python, eagerly, jitted, batched, under `vmap` and
  `grad`).
- The design essay (`docs/design.md`) and an architecture page for contributors.

### Known limits

- Python 3.14 only (annotations are read as text, PEP 649 / 749); Colab's hosted
  runtimes do not have it yet.
- Conversion needs the function's source. A call that changes its receiver or an
  argument rebinds the caller's variable only as a statement of its own
  (`y = cell(x)`, `normalize(x)`), not inside a larger expression.
- Generators and recursion on traced values are not converted; views are copies
  (after `row = x[i]`, write `x[i, j] = v`).
- Automatic batching needs the extra axes in front, never maps over `self`, and can
  hide mismatches in code whose annotations were never enforced.
- Stateful Flax NNX modules cannot update state inside a mapped call or a loop over
  layers.
- `debug.find_nan`, parts of the prover and the merged dots read JAX internals; they
  are tested on JAX 0.12.1 only.
- Static type checkers need some `# type: ignore`s (see `docs/design.md`).
- No GPU benchmarks yet; compile times are often longer than the originals'.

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
