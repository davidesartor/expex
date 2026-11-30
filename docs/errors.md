# Errors

Every error expex raises has a short code, `EX` and three digits, and its
message ends with a link to the section of this page that explains it:

```
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex101
```

The code is also `e.code` on the exception and `report.code` on a failed
[`expex.prove`](functions.md) report. Some errors are JAX's or Python's own
(`TracerBoolConversionError`, `NameError`): expex adds a note to them, ending
with the link, and sets `e.code` too.

Each section says what triggers the error, shows a minimal example that
raises it and the message it prints (file paths shortened to `example.py`,
lines counted from the start of the example), and how to fix it. The examples
run as one program, after these imports:

```python
import jax, jax.numpy as jnp, jax.random as jr
import expex
from expex import f32, i32, Static
```

**1xx · Checked calls**

| Code | Error |
|---|---|
| [EX101](#ex101) | An argument does not match its annotation |
| [EX102](#ex102) | The return value does not match its annotation |

**2xx · Traced values, control flow and keys**

| Code | Error |
|---|---|
| [EX201](#ex201) | A traced value where Python needs a concrete one |
| [EX202](#ex202) | A static parameter or a size is traced |
| [EX221](#ex221) | A key is needed while tracing, with no key in scope |
| [EX222](#ex222) | The key in scope was set outside jit/vmap/grad |
| [EX223](#ex223) | A random function under `jax.vmap` shares one key |

**4xx · Sizes and annotations**

| Code | Error |
|---|---|
| [EX401](#ex401) | A malformed annotation |
| [EX402](#ex402) | An annotation uses an undefined name |
| [EX404](#ex404) | A fixed size is declared wrongly |
| [EX410](#ex410) | An annotation used as a value |
| [EX412](#ex412) | A declared size is never used |

**7xx · The prover and the tools**

| Code | Error |
|---|---|
| [EX701](#ex701) | The prover cannot invent a value |
| [EX704](#ex704) | The function raised while traced on abstract inputs |
| [EX705](#ex705) | A tool was given something it cannot inspect |

**8xx · Decorators and settings**

| Code | Error |
|---|---|
| [EX802](#ex802) | `@expex.random` above `@jax.jit` |
| [EX803](#ex803) | `expex.config` has no such setting |

## 1xx · Checked calls

<a id="ex101"></a>

### EX101 · An argument does not match its annotation

A call's argument does not have the shape or dtype its annotation declares. The
message names the size that disagrees and where its value came from.

```python
@expex.fn
def scale[N](x: f32[N], w: f32[N]) -> f32[N]:
    return x * w

try:
    scale(jnp.ones(3), jnp.ones(4))
except expex.ShapeError as e:
    print(e.code, e)
```

```
EX101 scale(): argument `w` does not match its annotation.

    declared  w: f32[N]
    received     f32[4]

    N is 3 (from `x: f32[3]`), but axis 0 of `w` is 4.

    scale[N](x: f32[N], w: f32[N]) -> f32[N]
    defined at example.py:1
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex101
```

**Fix.** Pass arrays whose sizes agree, or fix the annotation if it is the annotation
that is wrong. The hint under the message covers the usual causes: an extra
leading axis, permuted axes, or a 64-bit
NumPy array where `f32` is declared (`jnp.asarray(x, jnp.float32)`).

<a id="ex102"></a>

### EX102 · The return value does not match its annotation

The value a function returns does not match its return annotation.

```python
@expex.fn
def shift[T](x: f32[T]) -> f32[T]:
    return x[1:]

try:
    shift(jnp.ones(5))
except expex.ShapeError as e:
    print(e.code, e)
```

```
EX102 shift(): the return value does not match its annotation.

    declared  -> f32[T]
    returned     f32[4]

    T is 5 (from `x: f32[5]`), but axis 0 of `return` is 4.
    Bound so far: T=5.

    shift[T](x: f32[T]) -> f32[T]
    defined at example.py:1
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex102
```

**Fix.** Either the body or the annotation is wrong: here the result has `T - 1` rows, so
declare `-> f32[T - 1]`, or pad the result back to `T`. `expex.prove(shift)`
finds these without running the function.

## 2xx · Traced values, control flow and keys

<a id="ex201"></a>

### EX201 · A traced value where Python needs a concrete one

Inside `jax.jit`, `jax.vmap` or `jax.grad` arrays have no values, only shapes,
and the code asks Python for one: an `if` in a plain helper function, `int(x)`,
`np.asarray(x)`, a boolean mask that changes a shape. JAX raises its own error
(here a `TracerBoolConversionError`); expex adds a note saying what needs the
value, with the code.

```python
def clip(v):  # a plain helper: its `if` is Python's
    if v > 1:
        return 1.0
    return v

@jax.jit
@expex.fn
def squash(x: f32) -> f32:
    return clip(x)

try:
    squash(3.0)
except jax.errors.TracerBoolConversionError as e:
    print(e.code, e.__notes__[0])
```

```
EX201 expex: `if v > 1:`  (example.py:2) needs a concrete Python bool (for `if`, `while`, `and`/`or`, `assert`),
    but the value is traced: inside jit/vmap/grad, array arguments have no values, only shapes.
    - to choose between two values:        jnp.where(cond, a, b)
    - to choose between two computations:  jax.lax.cond(cond, f, g, *operands)
    - to loop until a condition:           jax.lax.while_loop(cond_fn, body_fn, init)
    - if the value is configuration rather than data, declare the parameter Static[...] (array parameters of squash: x)
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex201
```

**Fix.** Keep the computation in JAX: `jnp.where(cond, a, b)` to choose
a value, `jax.lax.cond` / `jax.lax.while_loop` for control flow, `x[i]` with a
traced `i` to index an array. If the value is configuration
rather than data, declare the parameter `Static[...]` (or `int`), so it stays
a Python value.

<a id="ex202"></a>

### EX202 · A static parameter or a size is traced

A parameter that must be known when the function is traced (a `Static[...]`
parameter, an `int` that sets a size) receives a traced value, usually because
the function is called under `jax.jit` without marking it static.

```python
@expex.fn
def tile[N](x: f32[N], times: int) -> f32[N * times]:
    return jnp.tile(x, times)

try:
    jax.jit(tile)(jnp.ones(3), 2)
except expex.StageError as e:
    print(e.code, e)
```

```
EX202 tile(): `times` sets a size, so it must be known when the function is traced, but it is traced. Under jax.jit, mark it static: jax.jit(f, static_argnames="times").
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex202
```

**Fix.** Mark the parameter static: `jax.jit(tile, static_argnames="times")`.

<a id="ex221"></a>

### EX221 · A key is needed while tracing, with no key in scope

Code that draws random numbers with `expex.key()` is traced (by `jax.jit`,
`jax.vmap`, `jax.grad`, `lax.scan`) with no key in scope. The global key lives
in Python: inside a compiled function it would be a constant, and every call
would draw the same numbers.

```python
@jax.jit
def noisy(x):
    return x + jr.normal(expex.key(), x.shape)

try:
    noisy(jnp.ones(3))
except expex.StageError as e:
    print(e.code, e)
```

```
EX221 expex.key() needs a key, but it is being traced (jit/vmap/grad/scan) with no key in scope.
    The global key lives in Python, so inside a compiled function it would be frozen into a constant and every call would draw the same numbers.
    - pass the key to a @expex.random function:   f(x, key=key)
    - or open a key scope inside the jitted function:   with expex.rng(key): ...
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex221
```

**Fix.** Make the function `@expex.fn(random=True)` (or `@expex.random`) and call it with
`key=`, or open a scope inside the traced function: `with expex.rng(key): ...`.
`@expex.fn(jit=True, random=True)` handles the key itself.

<a id="ex222"></a>

### EX222 · The key in scope was set outside jit/vmap/grad

A key scope (`with expex.rng(key):`) is open outside a `jax.jit` / `jax.vmap` /
`jax.grad`, and code inside the transformation draws from it: the key would be
a constant of the compiled function.

```python
@jax.jit
def noisy(x):
    return x + jr.normal(expex.key(), x.shape)

try:
    with expex.rng(jr.key(0)):
        noisy(jnp.ones(3))
except expex.StageError as e:
    print(e.code, e)
```

```
EX222 expex.key() needs a key, but the key in scope was set outside this jit/vmap/grad, so inside it would be a constant: a compiled function would draw the same numbers on every call.
    - pass the key to a @expex.random function:   f(x, key=key)
    - or open the scope inside the transformed function:   with expex.rng(key): ...
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex222
```

**Fix.** Pass the key into the transformed function (`f(x, key=key)` for an
`@expex.random` function), or open the scope inside it.

<a id="ex223"></a>

### EX223 · A random function under `jax.vmap` shares one key

A random `@expex.fn` is mapped with `jax.vmap` but its key is not: every element
of the batch would draw the same numbers.

```python
@expex.fn(random=True)
def drop[N](x: f32[N]) -> f32[N]:
    return x * jr.bernoulli(expex.key(), 0.5, x.shape)

try:
    jax.vmap(drop)(jnp.ones((4, 3)))
except expex.StageError as e:
    print(e.code, e)
```

```
EX223 drop() is being mapped with jax.vmap, but its random key is shared by the whole batch: every element would draw the same numbers.
    - split a key yourself and pass the keys: drop(..., key=keys)
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex223
```

**Fix.** Split a key yourself and map over the keys too: `jax.vmap(drop)(xs, key=jr.split(key, 4))`.

## 4xx · Sizes and annotations

<a id="ex401"></a>

### EX401 · A malformed annotation

An annotation cannot be read: a dimension that is not a size (a string, a float),
or two variadics in one shape.

```python
try:
    @expex.fn
    def first(x: f32["T"]) -> f32:
        return x[0]
except TypeError as e:
    print(e.code, e)
```

```
EX401 first: bad annotation for `x`: 'T': sizes are type parameters, not strings. Declare them in the signature (def f[T](...)) and compute with them directly: f32[T + 1] (annotations are evaluated lazily, so this works as written).
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex401
```

**Fix.** Sizes are type parameters: `def first[T](x: f32[T])`. Compute with them directly
(`f32[T + 1]`); a fixed size is `Literal[3]`, `3`, or a named one `def f[R = 3]`.

<a id="ex402"></a>

### EX402 · An annotation uses an undefined name

An annotation uses a name that is not defined: not a type parameter, not an
`int` parameter, not a field of `self`. Usually a misspelt size, or a size
missing from the type parameters.

```python
try:
    @expex.fn
    def last[T](x: f32[T]) -> f32[S]:
        return x[-1:]
except TypeError as e:
    print(e.code, e)
```

```
EX402 last: the annotation of the result (f32[S]) uses S, which is not defined. Sizes are type parameters (def f[T, D](...)), int parameters, or fields of self.
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex402
```

The same goes for an array annotation whose dtype is not defined, such as
`f32[T]` without `from expex import f32`, or `f32[*B]` without `*B` among the type
parameters. Such an annotation is never skipped as an unknown class would be (a
`TYPE_CHECKING`-only import): the argument would go unchecked.

**Fix.** Declare the size (`def last[T, S](...)`) or correct its name; import
the dtype.

<a id="ex404"></a>

### EX404 · A fixed size is declared wrongly

A type parameter with a default or a bound is a fixed size: `R = 6`,
`R = Literal[6]` or `R: Literal[6]` fix `R` at 6. Any other default or bound
(`R = "x"`, `R = 6.0`, `R: int`, `R = Literal[6, 7]`, a bound and a default that
disagree) is an error when the function is defined. So is
`f32[R:6]`, the way fixed sizes used to be declared.

```python
try:
    @expex.fn
    def board[R = 6.0](x: f32[R, 7]) -> f32[R]:
        return x[:, 0]
except TypeError as e:
    print(e.code, e)
```

```
EX404 board: the type parameter R has the default 6.0, but a default fixes a size, so it must be an int (a literal, not negative): write R = 6, or R = Literal[6] for type checkers. A size taken from the arguments has no default.
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex404
```

Written the old way, `def board(x: f32[R:6, 7])` says:

```text
EX404 board: `R:6` in `x: f32[R:6, 7]` declares a size in the annotation, which expex no longer reads. Declare the fixed size with the type parameters, def board[R = 6](...) (or R = Literal[6] for type checkers), and write plain R in the annotations.
```

**Fix.** Fix the size with an int, `def board[R = 6]`, or with `R = Literal[6]` or
`R: Literal[6]`, which type checkers accept. Drop the default and the bound for a
size taken from the arguments.

<a id="ex410"></a>

### EX410 · An annotation used as a value

An annotation (`f32`, `Static[...]`, `Key`, `Batch[...]`) or a size is used as
a value: called to convert or construct.

```python
try:
    f32(jnp.ones(3))
except TypeError as e:
    print(e.code, e)
```

```
EX410 f32 is an annotation; use jnp.float32 to convert
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex410
```

**Fix.** Annotations describe values; to convert, use JAX: `jnp.asarray(x, jnp.float32)`
or `x.astype(jnp.float32)`; for a key, `jax.random.key(seed)`.

<a id="ex412"></a>

### EX412 · A declared size is never used

A type parameter, or a size fixed by the decorator, that appears neither in the
signature nor in the body is a typo or a leftover.

```python
try:
    @expex.fn
    def total[N, M](x: f32[N]) -> f32[()]:
        return x.sum()
except TypeError as e:
    print(e.code, e)
```

```
EX412 total: the size M is declared (a type parameter) but never used, neither in the signature nor in the body. Remove it, or use it.
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex412
```

**Fix.** Remove it, or use it in an annotation or in the body.

## 7xx · The prover and the tools

<a id="ex701"></a>

### EX701 · The prover cannot invent a value

The prover needs an example value for a parameter and cannot invent one: a
`Static` or plain parameter with no default, a method proved without an
instance. The report is `unchecked`.

```python
@expex.fn
def act[N](x: f32[N], kind: Static[str]) -> f32[N]:
    return jnp.tanh(x) if kind == "tanh" else x

report = expex.prove(act)
print(report.code, report)
```

```
EX701 example.act: unchecked
    Static parameter `kind` has no default, so the prover cannot invent a value for it. Add @fn(examples={"kind": [...]}).
    see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex701
```

**Fix.** Give the parameter values to try, `@expex.fn(examples={"kind": ["tanh", "id"]})`,
or a default; prove a method on an instance, `expex.prove(model.method)`.

<a id="ex704"></a>

### EX704 · The function raised while traced on abstract inputs

The function raised an error that is not a shape error while the prover traced
it on abstract inputs: usually JAX rejecting the shapes of an operation (a
matmul of mismatched sizes). The report is `error`, with JAX's message.

```python
@expex.fn
def pool[T, D](x: f32[T, D]) -> f32[D]:
    weights = jax.nn.softmax(x.sum(-1))
    return weights @ x[1:]

report = expex.prove(pool)
print(report.code, report)
```

```
EX704 example.pool: error
    the function raised while being traced on abstract inputs (D=2, T=3):
        TypeError: dot_general requires contracting dimensions to have the same shape, got (3,) and (2,).
        expex: in pool(x: f32[3, 2])  [T=3, D=2]
    see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex704
```

**Fix.** The message says at which sizes it failed and what JAX objected to: here
`weights` has `T` elements and `x[1:]` has `T - 1` rows.

<a id="ex705"></a>

### EX705 · A tool was given something it cannot inspect

A tool (`expex.prove`) is given something it cannot inspect: not an
`@expex.fn`, or a function without source.

```python
try:
    expex.prove(42)
except TypeError as e:
    print(e.code, e)
```

```
EX705 cannot prove 42: expected an @fn function, a module or a name
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex705
```

**Fix.** Pass an `@expex.fn` function, a struct method (`Model.__call__`, or
`model.__call__` bound to an instance), a module, or the name of one.

## 8xx · Decorators and settings

<a id="ex802"></a>

### EX802 · `@expex.random` above `@jax.jit`

`@expex.random` is applied on top of `@jax.jit` (or
`@jax.checkpoint`): inside it, the key would be compiled in once.

```python
try:
    @expex.random
    @jax.jit
    @expex.fn
    def noise[N](x: f32[N]) -> f32[N]:
        return x + jr.normal(expex.key(), x.shape)
except TypeError as e:
    print(e.code, e)
```

```
EX802 @expex.random must go under @jax.jit / @jax.checkpoint (inside it would be compiled once and repeat): put it directly on the @expex.fn function.
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex802
```

**Fix.** Put it directly on the `@expex.fn` function, under `@jax.jit`.

<a id="ex803"></a>

### EX803 · `expex.config` has no such setting

`expex.config(...)` is given a setting it does not have.

```python
try:
    expex.config(fast=True)
except AttributeError as e:
    print(e.code, e)
```

```
EX803 expex.config has no setting 'fast'
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex803
```

**Fix.** `print(expex.config)` lists the settings.
