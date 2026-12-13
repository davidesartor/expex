# expex

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.14+](https://img.shields.io/badge/python-3.14%2B-blue.svg)](https://www.python.org/downloads/)
· [Guide](docs/guide.md) · [Changelog](CHANGELOG.md)

**Type hints for JAX arrays, with their shapes, checked on every call.**

Sizes are type parameters, and arrays are annotated with them. expex checks dtypes and
shapes against those annotations on every call, and says which sizes were in play when
something inside the function fails. To pyright, mypy and pyrefly an annotated array is a
`jax.Array`, so the same code type-checks.

```sh
pip install expex     # Python 3.14+, JAX 0.12+
```

## Annotate

```python
import jax.numpy as jnp
import expex
from expex import f32

@expex.fn
def attend[T, S, H, K](q: f32[T, H * K], k: f32[S, H * K], v: f32[S, H * K], heads: H) -> f32[T, H * K]:
    qh = q.reshape(T, H, K)  # in the body, each size is the int it was bound to
    kh = k.reshape(S, H, K)
    vh = v.reshape(S, H, K)
    w = jnp.einsum("thk,shk->hts", qh, kh) / jnp.sqrt(K)
    return jnp.einsum("hts,shk->thk", w, vh).reshape(T, H * K)
```

`heads: H` makes the argument the size `H`, and `K` is solved from `H * K`.

## Errors

A wrong call, with `q: f32[3, 4]`, `k: f32[5, 6]` and `heads=2`:

```
ShapeError: attend(): argument `k` does not match its annotation.

    declared  k: f32[S, H * K]
    received  f32[5, 6]

    axis 1 should be H * K = 4 (with H=2, K=2), but is 6.

  called at example.py:17
  attend() is defined at example.py:5
```

When the arguments match but the body fails, JAX's error gets a note with the sizes and
the arguments:

```python
@expex.fn
def project[B, D, E](x: f32[B, D], w: f32[D, E]) -> f32[B, E]:
    return x @ w.T   # the bug: w is already (D, E)
```

```
TypeError: dot_general requires contracting dimensions to have the same shape, got (3,) and (4,).
in project() (example.py:13), with B=2, D=3, E=4:
    x: f32[B, D]  received f32[2, 3]
    w: f32[D, E]  received f32[3, 4]
```

## Check a package without decorators

```python
expex.install_import_hook("mypkg")   # before importing mypkg: every annotated function is checked
```

```sh
pytest --expex mypkg                 # the same, for the test run
```

## What it costs

The checks run in Python on every eager call: about 4 µs for a call with three arrays
(`scripts/overhead.py`). Under `jax.jit` they run once, while tracing, so the compiled
function is the one plain JAX gives. `jax.vmap` and `jax.grad` work as usual. Set
`EXPEX_DISABLE=1` to turn the checks off entirely.

## More

[The guide](docs/guide.md) lists every annotation, the rules for sizes, and the limits.
