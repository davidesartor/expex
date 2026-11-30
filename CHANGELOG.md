# Changelog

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
