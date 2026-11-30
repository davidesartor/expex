# Functions

[Contents](README.md)

The pages build on each other: these imports, and what earlier pages define.

```python
import jax
import jax.numpy as jnp
import jax.random as jr
import expex
from expex import f32, i32

@expex.fn
def attend[B, T, D](q: f32[B, T, D], k: f32[B, T, D]) -> f32[B, T, T]:
    return jnp.einsum("btd,bsd->bts", q, k)
```

## Checked calls

```python
try:
    attend(jnp.ones((2, 3, 4)), jnp.ones((5, 3, 4)))
except expex.ShapeError as e:
    print(e)
```

```
attend(): argument `k` does not match its annotation.

    declared  k: f32[B, T, D]
    received     f32[5, 3, 4]

    B is 2 (from `q: f32[2, 3, 4]`), but axis 0 of `k` is 5.

    attend[B, T, D](q: f32[B, T, D], k: f32[B, T, D]) -> f32[B, T, T]
    defined at model.py:7
```

The result is checked too. Under `jax.jit` the checks run once, while tracing.

Sizes can be computed from other sizes and from int parameters, right in the
annotation:

```python
@expex.fn
def pad[B, T](x: f32[B, T]) -> f32[B, T + 1]:
    return jnp.pad(x, ((0, 0), (0, 1)))

@expex.fn
def split_heads[T, D](x: f32[T, D], heads: int) -> f32[heads, T, D // heads]:
    t, d = x.shape
    return x.reshape(t, heads, d // heads).transpose(1, 0, 2)

split_heads(jnp.ones((5, 8)), heads=2).shape     # (2, 5, 4)
```

An int argument annotated with a size is that size, and a product of sizes
is solved for the factor that is still unknown:

```python
@expex.fn
def heads_first[T, H, K](x: f32[T, H * K], heads: H) -> f32[H, T, K]:
    return x.reshape(x.shape[0], heads, -1).transpose(1, 0, 2)

heads_first(jnp.ones((5, 8)), heads=2).shape     # (2, 5, 4): K is 4
```

```
>>> heads_first(jnp.ones((5, 8)), heads=3)
ShapeError: ... axis 1 is 8, but no size of K makes `H * K` equal 8 (with H=3).
```

(Arithmetic in annotations works because Python 3.14
evaluates annotations lazily: expex reads them as written.)

## Proofs without data

`expex.prove` traces a function with symbolic sizes, so a passing proof holds for
every size:

```python
@expex.fn
def diff[T, D](xs: f32[T, D]) -> f32[T, D]:
    return xs[1:] - xs[:-1]

print(expex.prove(diff))
```

```
diff: failed
    diff(): the return value does not match its annotation.

        declared  -> f32[T, D]
        returned     f32[T - 1, D]

        axis 0 of `return` should be T, but is T - 1.
    ...
```

Parameters such as `heads: int` are tried at a few values
(ints at 1 and 2, bools both ways, every `Literal` and enum value); others take
`@expex.fn(examples={"name": [...]})`. Prove a whole package with `pytest --expex pkg`.

## Annotation syntax

Every kind of annotation, in one signature:

```python
from typing import Literal, NamedTuple
from expex import Dim, Int, Key

class RGB(Dim, size=3): ...          # a named fixed size

class Params[D](NamedTuple):         # dataclasses work too
    w: f32[D, D]
    b: f32[D]

@expex.fn
def example[*Batch, H, W, Rows = 6, Cols = 7](   # Rows, Cols: sizes fixed at 6 and 7
    img: f32[*Batch, H, W, RGB],     # *Batch: any number of axes
    idx: Int[*Batch],                # any integer dtype
    p: Params[W],                    # fields are checked, D is bound to W
    pair: f32[Literal[2], ...],      # a literal size, then any axes
    grid: f32[Rows, Cols],           # fixed sizes: 6 x 7, checked as Rows, Cols
    scale: f32,                      # a scalar array or a Python number
    steps: int = 1,                  # a plain Python value
    key: Key | None = None,
) -> f32[*Batch, H]:
    return img.mean((-1, -2)) * scale * steps
```

| Kind | Annotations |
|---|---|
| Arrays | `f16 f32 f64 i8 … i64 u8 … u64 c64 c128`, any of a kind: `Float Int UInt Bool Complex Num Arr` |
| Sizes | type parameters (`def f[B, T]`), `Literal[3]`, `class RGB(Dim, size=3)`, a type parameter fixed at a size (`def f[R = 3]`, `R = Literal[3]` or `R: Literal[3]`, then plain `R`), `*Rest` (any number of axes, the same everywhere), `...` (any number, unchecked), `Any` (one, unchecked) |
| Derived sizes | `f32[T + 1]`, `f32[heads, D // heads]`, `f32[self.heads]` |
| Containers | `tuple[...]`, `list[X]`, `dict[str, X]`, `X \| None`, NamedTuples and dataclasses, generic ones too |
| Stacked | `Batch[Transition, T, N]`: a `Transition` whose arrays all have leading axes `T, N` |
| Plain values | `int`, `float`, `bool`, `str`, `Literal`, enums, callables, config classes |

---

[Contents](README.md)
