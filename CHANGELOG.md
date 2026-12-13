# Changelog

## 0.1.0 (unreleased) · The first release

Type hints for JAX arrays, with their shapes, checked on every call. Requires Python 3.14,
JAX 0.12 and NumPy 2.2.

### Annotations

- Arrays: `f32[B, T]` and the other dtypes (`bool_`, `bf16`, `f16`, `f32`, `f64`, `i8`–`i64`,
  `u8`–`u64`, `c64`, `c128`). The kinds `Float`, `Int`, `UInt`, `Complex`, `Bool`, `Num`, and
  `Array` for any dtype. `Key` for typed and raw key arrays.
- Sizes are type parameters (`def f[B, T]`), with arithmetic (`f32[T + 1]`, `f32[H * K]`),
  `*Rest`, `...`, `Any`, and fixed sizes (`def f[R: Literal[6]]`, `f32[Literal[3]]`). An int
  argument annotated with a size is that size (`heads: H`).
- Containers of arrays: tuples, lists, dicts, unions.
- To static type checkers every array annotation is `jax.Array`. pyright, mypy and pyrefly
  are tested.

### Checks

- `@expex.fn` checks the arguments and the result of every call. In the body, each size is
  the int it was bound to. Under `jax.jit` the checks run once, while tracing.
- `expex.check(value, annotation, **sizes)` checks any value and returns the sizes it binds.
- `expex.install_import_hook("pkg")` and `pytest --expex pkg` check every annotated function
  of a package without decorators. `@expex.unchecked` opts out.
- An eager call costs about 4 µs more with three arrays checked (`scripts/overhead.py`); a
  jitted call costs nothing more. `EXPEX_DISABLE=1` turns the checks off: `@expex.fn` then
  returns each function unchanged.

### Errors

- `ShapeError` names the argument and the item inside it, shows the declared and received
  annotations, says where each size was bound, where the function was called, and where it
  is defined.
- An error raised inside a checked function (a JAX shape error, say) gets a note with the
  sizes and what each argument received.
- `AnnotationError` reports an annotation that cannot be read (`f32[T / 2]`, `f32[T and D]`)
  where the function is defined.

The earlier prototype (control-flow conversion, automatic batching, modules, the prover,
diagrams, cost and the editor tools) stays on `main` until this release replaces it.
