# Changelog

## 0.4.0 (unreleased) · The first release

expex is a thin layer over JAX: arrays are annotated with their sizes in function
signatures, and the library checks every call against them. Requires Python 3.14 and
JAX 0.12.

### Typed functions

- `@expex.fn` checks every argument and the result against annotations such as
  `f32[B, T, D]`; a mismatch raises `ShapeError` with the declared and received
  annotations and the reason (`expex.config.verbose = True` adds the full signature and
  where the function is defined).
- Under `jax.jit` the checks run once, while tracing: the compiled program is the one
  plain JAX gives.
- Sizes are type parameters (`def f[B, T, D]`). Derived sizes (`f32[T + 1]`,
  `f32[heads, D // heads]`), fixed sizes (`def f[Rows: Literal[6]]`, `Rows = Literal[6]`),
  `*Rest`, `Literal`, `Dim` classes; `/` and `**` on sizes are refused, and so is a size
  Python would decide before the annotation is read (`f32[T and D]`, `f32[T if c else S]`).
- An int argument annotated with a size is that size (`heads: H`, `grid: tuple[H, W]`),
  and a product (`f32[T, H * K]`) is solved for the factor still unknown.
- Methods read sizes from annotated fields of `self` (`f32[self.heads]`).
- Sizes are usable by name in the body (`jnp.zeros(D)`, `x.sum(T)`, `axis=T`);
  helpers and lambdas defined inside a call see its sizes.
- Constraints on sizes are leading `assert`s (`assert D % heads == 0`), checked
  before the body runs and assumed by the prover; an equality gives the size it
  determines (`assert D == H * K`); annotated locals (`h: f32[B, D] = ...`) are checked
  too.
- `expex.einsum(q, k, to=(B, T, S))` and `expex.rearrange(x, to=(H, T, K))` by axis name;
  a product axis (`f32[T, H * K]`) is split into its factors and merged back
  (`to=(T, H * K)`). Axis names pass through elementwise calls
  (`expex.rearrange(jnp.tanh(x), to=(H, T, K))`).
- Every error has a code (`EX101`), `e.code`, and a link to its section of
  `docs/errors.md`.
- jaxtyping annotations (`Float[Array, "b t"]`) are read as they are.

### Control flow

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
  and `ys = expex.Padded(n)` appended to under a traced `if` or `while` give a
  `Padded` (`values`, `count`, masked reductions; `sum`, `any`, `all`, `max` and `min`
  reduce over its kept items).
- A loop's `else` and the code inside `try` / `with` are converted too; variables
  shared with a nested function (`nonlocal`, `global`, closures) are written through.
- The conversion is checked with a differential fuzzer (about 26,000 generated programs
  run as plain Python, eagerly, jitted, batched, under `vmap` and `grad`).

### Batching and compiling

- A typed call given extra leading axes maps over them, so a layer written for one
  token takes a sequence and a model written for one example takes a batch;
  `vectorize=False` (or `expex.config.vectorize = False`) opts out, and
  `f.vectorize(...)` maps explicitly. `@expex.fn(vectorize=True)` above `@jax.jit` is
  refused (EX802).
- What a call mapped by itself is on record: `expex.tools.explain(f).mapped`, and
  `vectorize="warn"` (the decorator, `expex.config.vectorize`, `EXPEX_VECTORIZE=warn`)
  raises a `BatchWarning` naming each argument and its batch axes.
- An `@expex.fn` pickles by name, as a function does, and a bound method with its
  instance; `copy.copy(f)` is a separate function with the same options.
- An `@expex.fn` is compiled on its first call (`expex.config.jit`), with the static
  arguments read from the signature; `jit=`, `remat=`, `donate=("state",)` (parameter
  names) and `expex.config.compile_cache = path`.
- A compiled call adds 1.6 µs to `jax.jit`'s 4.5 µs for a small jitted call, and an
  eager typed call costs 11.4 µs of checks. Source:
  `benchmarks/results/overhead-cpu-2026-12-06-v0.4.md`.
- Mixed precision: `@expex.fn(compute_dtype=jnp.bfloat16)`,
  `class M(expex.Module, compute_dtype=...)`; `expex.consts.eps`, `expex.consts.tiny`,
  `expex.consts.huge` follow the dtype they meet.

### Structs and modules

- `expex.Struct` subclasses are typed, immutable records: pytrees whose methods are typed
  calls, and that iterate over their batch axis (`for t in traj:`). `expex.Module` adds
  parameters to a struct: modules build from their annotations
  (`Stack.build(key, D=64, blocks=12)`) or from a config (`Stack.build(key, cfg)`); the
  constructor takes values (`Block(w, b)`);
  `model.sizes` reads the sizes back. An int field annotated with a size is that size
  (`heads: H = 8`).
- Inside `@expex.fn`, `model.blocks[5].w = v` (any path of fields, elements and indices,
  also `+=`, `*=`, ...) gives a new model with that part changed. A method that assigns
  into `self` changes the model for its caller: inside `@expex.fn`, `y = cell(x)`
  rebinds `cell` (also `self.cell(x)`, `net.blocks[i](x)`, in loops and branches);
  a plain-Python caller gets the new model in front of the result
  (`cell, y = cell(x)`). An update nothing reads again is an error (EX214).
- `print(model)` is a compact tree of sizes, shapes, parameters and bytes.
- `expex.save` / `expex.load` (checked on load, onto a mesh too);
  `expex.shard(f, mesh, B="data", D="model")` with shardings from axis names
  (`expex.sharding.shardings(tree, mesh, **names)` for `jax.device_put`); `expex.mask`
  builds optimizer masks and Equinox partitions from paths and annotations.

### Random functions

- `expex.random` (`import expex.random as xr`) is `jax.random` without the key:
  `xr.normal(x.shape)` draws a fresh key from the stream in scope, `key=` still pins
  one, and `xr.key()` is a fresh key (`xr.key(0)` is `jax.random.key(0)`). A function
  annotated `-> Random[f32[D]]` takes `key=` and draws from its own stream; one with a
  `key` parameter of its own gets it filled when left out. Helpers it calls need no
  mark. `expex.seed(key)`, as a call or as `with expex.seed(key):`, sets the source.
- The n-th draw of a scope is the scope key with counter n, with no hash per draw.

### Performance: lowering passes

- The performance choices are **lowering passes** (`expex.lowering`), separate from
  what a program means. The core lowers each construct the simplest correct way (a
  `for` over a list as written, a staged `for` as one `lax.scan`, a traced `if` as a
  `lax.cond`, a mapped call as nested `vmap`s); a pass is a value-preserving rewrite
  that makes another choice, in its own module, declaring its name and its knobs
  ([docs/performance.md](docs/performance.md)):
  - `flat_dots`: mapped matmuls are given to XLA with one batch axis;
  - `merge_nested_maps`: a mapped call made inside another mapped call's body, given
    shared weights, runs as one mapped call over both sets of axes, so the element-wise
    work between layers stays in place;
  - `scan_layers`: a loop over a list of identical layers is one `lax.scan`, unrolled
    with a barrier between layers up to 32 layers;
  - `vmap_loops`: a staged `for` that carries nothing is one `vmap`;
  - `cheap_selects`: small int/bool branches, and branches on a mapped condition, are
    a `select` rather than a `lax.cond`;
  - `compile_eager_maps`: eager mapped calls run compiled from their second call.

  All are on by default and were tuned on XLA:CPU; there is no GPU or TPU data yet. Each
  is tested for equivalence (outputs and gradients on and off, eager and jitted), and
  the fuzzer and the ports' parity tests pass with every pass off.
- `expex.config.passes` (`with expex.config(passes={"merge_nested_maps": False})`,
  `EXPEX_PASSES=-scan_layers,+flat_dots`, `EXPEX_PASSES=none`) and
  `@expex.fn(passes=...)` switch them and set their knobs; the settings are part of
  `jax.jit`'s cache key.
- `expex.tools.tune(f, *args)` tries the pass settings on the device (at most 32
  variants, pruned by tracing; each compiled, checked against the default's results and
  timed in interleaved rounds); it prints a table and returns `.best` (an
  `expex.types.Tuning`).

### Tools

- `expex.tools.prove` checks that the declared result shape follows from the declared
  inputs for every size, using JAX's shape polymorphism; also `pytest --expex pkg`.
  Undecidable size comparisons split a proof into regions; a `spot-checked` verdict is
  evidence, not proof, and names the comparison that could not be decided and its line.
- A proof says what it covers: `proved for all sizes >= 1` when the function raises with
  every size 0 (`report.empty`), and `, with heads=1 or 2` for sizes that were numbers in
  the proof (`report.specialised`).
- `expex.tools.explain(f)`: the signature with its sizes (and the sizes defined and
  constrained in the body), the options in effect, how each statement was staged, the
  passes on and those that fired, and the prover's result; `.source` is the code that
  runs once the control flow is converted. What expex read from the annotations is
  data: `.shapes` (`{"q": "f32[B, T, D]"}`), `.sizes` (free, fixed or derived) and
  `.constraints`; the grammar of an annotation is written down in `docs/functions.md`.
- `expex.tools.display(x)` shows any pytree with statistics, NaN counts and annotation
  mismatches, in a notebook or as text; structs show their sizes in treescope, and
  errors, proofs and costs have notebook displays.
- `expex.tools.cost`: FLOPs, parameters and the largest array as formulas in the sizes,
  or numbers for given sizes. `expex.tools.summary`: parameters, bytes and FLOPs per
  module. `expex.tools.diff` compares two trees.
- `expex.tools.diagram`: architecture diagrams drawn from the code, as SVG, PNG or an
  interactive HTML page, left to right or top to bottom; `expex.tools.diagram.timed`
  colours them by measured time, and a `ShapeError` carries `e.diagram` with the failing
  call in red. A function that branches on its sizes (`if M > N`) is drawn in its first
  branch, and the title says which.
- `expex.tools.inspect`: summary, diagram, cost, activations and line profile on one
  page.
- `expex.debug`: `shapes` (line by line), `find_nan`, `watch` (activations and gradients
  per layer) and `profile` (time, memory and operations per source line).
- Size names in messages: the prover's substituted sizes (`4*D_div4`, `Rest_0`) are
  mapped back to the user's names in every message, report, diagram and cost formula.

### Ecosystem and ports

- `@expex.fn` on Equinox and Flax NNX methods (sizes from annotated fields), and inside
  Flax linen; structs and Equinox modules nest both ways. Optax optimizes structs as
  they are; Orbax checkpoints them.
- `expex.tools.annotate(f, *examples)` proposes annotations for plain JAX code from one
  run, with `.diff()` and `.apply()`; `python -m expex migrate jaxtyping` rewrites
  jaxtyping annotations in expex's style.
- Eight projects ported as examples, each checked against the original and with every
  shape proved: PureJaxRL PPO, mamba-jax, llama-2-jax, Pgx (Connect Four, Othello),
  Vision Transformer, mctx (MuZero, Gumbel MuZero), JaxNeRF and Polar Express (from
  PyTorch, also checked against the exact polar factor); a multi-device training
  example; notebooks for each.
- The ports against their originals on a 4-core CPU (load average about 2), best of 25
  rounds (median): Mamba 5.51x forward (6.05x) and 4.43x gradients (4.93x); Llama 1.27x
  forward (1.15x), 1.63x gradients (1.63x), 1.47x generation (1.49x); Connect Four
  1.50x (1.38x). About the same: PPO 1.02x (1.00x), ViT 0.97x forward (0.97x) and 1.01x
  gradients (1.03x), Gumbel MuZero 1.18x (1.09x), Othello 0.89x (1.09x), Mamba
  generation 0.95x (0.98x), MuZero 0.81x (0.95x), NeRF render 0.97x (1.04x) and
  gradients 1.00x (1.01x). Source: `benchmarks/results/cpu-2026-12-06-v0.1.md`, NeRF
  from `nerf-cpu-2026-12-06-v0.1.md`.

### Command line and editors

- `python -m expex pkg/` proves a package from the terminal, with `--watch` on save.
- `python -m expex shapes file.py --json` and `python -m expex diagram file.py:Model
  --json` for editors, served by one long-lived `python -m expex serve` that re-imports
  only what changed and caches results per function.
- The VS Code extension (`editors/vscode/`, not published) has a Diagram view in the
  activity bar for the function under the cursor that updates on save, keeps its view,
  shows failures in red and opens a node's source; **Diagram** and **Edit graph** lenses
  above each struct and function; and a status bar item with a menu of every command.
- `python -m expex edit file.py:Model` (experimental): the diagram as an editor. Insert,
  delete, swap, rewire, add residuals and rename, including inside straight-line loop
  bodies; each edit is shape-checked while dragging, proved, previewed on the graph and
  applied as a diff to the source, with undo and redo.

### Layout

- `src/expex/` is six layers, each a package: `core/` (what a program means:
  annotations, staging, checked calls, batching, modules, keys, precision), `lowering/`
  (the passes and `tune`), `state/` (`save`, `load`, `shard`, `mask`), `tools/` (which
  is `expex.tools`, with `debug/` and `diagram/`), `porting/` (`annotate`, `migrate`)
  and `dev/` (the command line, the editor and the pytest plugin).
  `tests/test_layering.py` checks that each imports only the layers below it.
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
  layers; calls on them run eagerly under `expex.config.jit`, so their in-place state
  updates are kept.
- `debug.find_nan`, parts of the prover and the merged dots read JAX internals
  (`core/jax_private.py`); they are tested on JAX 0.12.1 only.
- Static type checkers (pyright, mypy and pyrefly are tested) need some `# type: ignore`s and
  check no shapes (see `docs/design.md`).
- No GPU benchmarks yet; compile times are often longer than the originals'.

### Check this release

```sh
uv run --extra test pytest -q -n 4
uv run examples/tour.py
```

To read: `README.md`, the guide in `docs/README.md`, and one port (`examples/mamba/` is
the shortest).
