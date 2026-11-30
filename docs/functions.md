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

The result is checked too, and so are annotated local variables
(`h: f32[B, D] = ...`). Under `jax.jit` the checks run once, while tracing.

Sizes can be computed from other sizes and from int parameters, right in the
annotation, and constraints are `assert`s at the top of the body:

```python
@expex.fn
def pad[B, T](x: f32[B, T]) -> f32[B, T + 1]:
    return jnp.pad(x, ((0, 0), (0, 1)))

@expex.fn
def split_heads[T, D](x: f32[T, D], heads: int) -> f32[heads, T, D // heads]:
    assert D % heads == 0
    return x.reshape(T, heads, D // heads).transpose(1, 0, 2)

split_heads(jnp.ones((5, 8)), heads=2).shape     # (2, 5, 4)
```

```
>>> split_heads(jnp.ones((5, 8)), heads=3)
ShapeError: split_heads(): constraint `D % heads == 0` is violated (D=8, heads=3).
```

A leading `assert` on sizes is checked before the body runs, and the prover
assumes it. A leading assignment names a size for the signature and the body:

```python
@expex.fn
def heads_first[T, D](x: f32[T, D], heads: int) -> f32[H, T, K]:
    H, K = heads, D // heads
    assert D % heads == 0
    h: f32[T, H, K] = x.reshape(T, H, K)
    return h.transpose(H, T, K)
```

An int argument annotated with a size is that size, and a product of sizes
is solved for the factor that is still unknown:

```python
@expex.fn
def heads_first[T, H, K](x: f32[T, H * K], heads: H) -> f32[H, T, K]:
    return x.reshape(T, H, K).transpose(1, 0, 2)

heads_first(jnp.ones((5, 8)), heads=2).shape     # (2, 5, 4): K is 4
```

```
>>> heads_first(jnp.ones((5, 8)), heads=3)
ShapeError: ... axis 1 is 8, but no size of K makes `H * K` equal 8 (with H=3).
```

Only names used in the signature are definitions; other assignments are
ordinary local variables. (Arithmetic in annotations works because Python 3.14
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

`expex.prove(split_heads)` proves it for every `D` and `heads` with
`D % heads == 0`. Parameters such as `heads: int` are tried at a few values
(ints at 1 and 2, bools both ways, every `Literal` and enum value); others take
`@expex.fn(examples={"name": [...]})`. Prove a whole package with `pytest --expex pkg`.

Python control flow on a size (`if T > 1:`, `if T == 6:`, `x.shape[0] in (4, 5)`)
is proved one region of sizes at a time: `T >= 2`, then `1 >= T`. Where no
constraint can describe a region (`T + 1 == 7`), the report is `spot-checked`
([EX702](errors.md#ex702)), never `proved`.

## Plain Python on traced values

```python
@expex.fn
def collatz(n: i32) -> i32:
    steps = 0
    while n != 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        steps += 1
    return steps

print(jax.vmap(collatz)(jnp.array([6, 7, 27])))     # [  8  16 111]
```

```python
@expex.fn
def rnn[T, D](xs: f32[T, D], w: f32[D, D]) -> f32[T, D]:
    h = jnp.zeros(xs.shape[1])
    hs = []
    for x in xs:
        h = jnp.tanh(w @ h + x)
        hs.append(h)
    return jnp.asarray(hs)

jax.jit(rnn)(jnp.ones((100, 3)), jnp.eye(3))
print(rnn.flow)        # {<line>: 'for -> lax.scan (carries h)'}
```

In plain JAX, the same loop is a `lax.scan` with its step function written out,
and the shapes live in a comment:

```python
def rnn_jax(xs, w):  # xs: [T, D], w: [D, D] -> [T, D]
    def step(h, x):
        h = jnp.tanh(w @ h + x)
        return h, h
    _, hs = jax.lax.scan(step, jnp.zeros(xs.shape[1]), xs)
    return hs
```

On Python values every statement runs exactly as written. On traced values:

- `if` becomes `lax.cond`, and `while` becomes `lax.while_loop`, with `break`,
  `continue` and `return` inside.
- A `for` over an array or a `range` becomes `vmap` when the iterations are
  independent, `lax.scan` otherwise. A 1000-step loop compiles in 0.06 s
  instead of 8 s unrolled.
- `x[i] = v` and `x[i] += v` become `x.at[i].set(v)` / `.add(v)`, and `del x[i]`
  drops a row; dict items, `x.sort()` and `x.fill(v)` work the same way. A
  slice is a copy, not a view: after `row = x[i]`, write `x[i, j] = v`, not
  `row[j] = v`. An assignment into a
  parameter that nothing uses afterwards would be lost, and is an error
  ([EX214](errors.md#ex214)), unless the caller is converted too: there the call
  statement `clear(board)` rebinds its `board`.
- Lists take `xs[i] = v`, `append`, `extend`, `insert`, `pop` and `del xs[i]`,
  as long as their length does not depend on a traced value. Where it does,
  declare a bound: `ys = expex.bounded(n)` takes `append` under a traced `if` or
  `while`, and `x[mask]` or a filtered comprehension keep the matching rows in
  front; each gives a `Padded` with `values`, `count` and masked reductions.
- A loop's `else`, and the code inside `try` and `with`, are converted like the
  rest. Variables a nested function shares (`nonlocal`, `global`, or read by a
  closure) are updated as the code runs.
- `assert`, `raise`, `print` (f-strings included) and `breakpoint()` fire when the
  compiled code reaches them; `try` / `except` catches a traced `raise`, and
  `match` on a traced value becomes a chain of `if`.
- Not converted: generators, and recursion on traced values (a function may
  call itself where Python values decide the depth).
- Gradients through a traced `if` are NaN-free where a branch is not taken,
  so the `jnp.where`-with-sanitised-inputs trick becomes a plain `if`.

`f.flow` says how each statement ran; `@expex.fn(rewrite_control_flow=False)` opts out.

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
| Derived sizes | `f32[T + 1]`, `f32[heads, D // heads]`, `f32[self.heads]`; constraints: a leading `assert T >= 2` |
| Containers | `tuple[...]`, `list[X]`, `dict[str, X]`, `X \| None`, NamedTuples and dataclasses, generic ones too |
| Stacked | `Batch[Transition, T, N]`: a `Transition` whose arrays all have leading axes `T, N` |
| Plain values | `int`, `float`, `bool`, `str`, `Literal`, enums, callables, config classes |

---

[Contents](README.md)
