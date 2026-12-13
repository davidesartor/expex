# Guide

expex reads the type annotations of JAX functions and checks every call against them: dtypes
and shapes. This page is the whole language.

```python
from typing import Any, Literal, TypeVar
import jax, jax.numpy as jnp
import expex
from expex import f32, i32, Float, Key
```

## Array annotations

```text
array  = dtype | dtype "[" "()" "]" | dtype "[" axis ("," axis)* "]"
axis   = size | "*" NAME | "..." | "Any"
size   = NAME | INT | "Literal[" INT "]" | size OP size | "(" size ")"
OP     = "+" | "-" | "*" | "//" | "%"
```

| Annotation | Means |
|---|---|
| `f32[B, T]` | float32 with two axes, of sizes `B` and `T` |
| `f32` or `f32[()]` | a float32 scalar: a 0-d array or a Python number |
| `f32[...]` | float32 of any shape |
| `f32[*Batch, D]` | any number of axes, the same wherever `*Batch` appears, then `D` |
| `f32[Any, D]` | one axis of any size, then `D` |
| `f32[Literal[3], D]` | an axis of size 3 (a plain `3` works too, but type checkers refuse it) |
| `f32[T + 1]`, `f32[H * K]`, `f32[(T - 1) // 2]` | sizes computed from other sizes |

An array has at most one `*Rest` or `...`, which may stand anywhere: `f32[2, *S, 3]`.

**Dtypes.** `bool_ bf16 f16 f32 f64 i8 i16 i32 i64 u8 u16 u32 u64 c64 c128` match exactly:
an `f64` NumPy array is not an `f32`. The kinds `Float Int UInt Complex Bool Num` match any
dtype of the kind, and `Array` matches any dtype. `Key[...]` is a key array from
`jax.random.key`, or a raw `uint32[..., 2]` key from `jax.random.PRNGKey` (its last axis is
not part of the shape).

A value matches an array annotation if it has a `.shape` and a `.dtype`: JAX arrays (and
tracers), NumPy arrays and `jax.ShapeDtypeStruct`. A rank-0 annotation also takes a Python
number of the kind (`float` or `int` for `f32`, `int` for `i32`, `bool` for `Bool`).

## Sizes

A size is a type parameter of the function: `def f[B, T, D]`. A `TypeVar` defined at module
level works too.

- **Binding.** The first axis that uses a size binds it, and every later use must agree.
- **Size arguments.** An argument annotated with a size is that size: `heads: H`, or
  `shape: tuple[H, W]`.
- **Arithmetic.** An expression whose sizes are all bound is checked. One with exactly one
  unbound size is solved for it when the answer is unique (through `+`, `-` and `*`):
  `x: f32[H * K]` with `H` bound gives `K`. An expression that can never be decided (`f32[H * K]`
  with neither bound by anything else) is an error at the call.
- **Fixed sizes.** A type parameter with a `Literal` bound or default is that size:
  `def f[R: Literal[6]]` or `def f[R = Literal[6]]`. Both pass type checkers.
- **In the body**, each size is the plain `int` it was bound to (a `*Rest` size is a tuple):
  `jnp.zeros(D)`, `x.reshape(T, H, K)`, `assert D % H == 0`. Functions defined inside the body
  see the same values.
- **In the result.** The result is checked with the sizes the arguments bound, and may bind
  new ones: `-> tuple[f32[M], f32[M]]`.
- A type parameter no array uses is an ordinary type variable and is not checked:
  `def first[T](xs: list[T]) -> T`.

## Containers

`tuple[f32[N], i32[N]]`, `tuple[f32[N], ...]`, `list[f32[N]]`, `Sequence[f32[N]]`,
`dict[str, f32[N]]`, `Mapping[str, f32[N]]`, `X | None` and other unions, `Annotated[X, ...]`,
and `type` aliases without parameters are checked item by item. A union tries each option in
turn. Other annotations (`int`, `str`, classes, callables) are not checked: they are left to
your type checker.

## Checking

### `@expex.fn`

On each call, `@expex.fn` checks every argument that was given (defaults are not checked),
binds the sizes, runs the body with the sizes as ints, and checks the result. `*args` and
`**kwargs` are checked item by item. Under `jax.jit` this happens while tracing, once per
compilation. Put `@expex.fn` under `@jax.jit`, so the sizes are ints in the body. It works on
methods, `staticmethod`s and `classmethod`s, and a checked function keeps its name and
signature, and pickles by name.

### `expex.check`

```python
N = TypeVar("N")
assert expex.check(jnp.ones((2, 3)), f32[Any, 3]) == {}
assert expex.check((jnp.ones(3), jnp.ones(3)), tuple[f32[N], f32[N]]) == {"N": 3}
assert expex.check(jnp.ones(3), f32[N], N=3) == {"N": 3}   # a size given in advance must match
```

### Packages, without decorators

`expex.install_import_hook("mypkg")` checks every function and method written in `mypkg`
(and its submodules) whose annotations have something to check. Call it before the package
is imported: at the top of a script, or in `conftest.py`. `pytest --expex mypkg` does the same
for a test run. `@expex.unchecked` leaves a function or class out.

The hook wraps the module's functions after the module runs. A reference taken while the
module ran keeps the unchecked function: `step = jax.jit(step)` at module level, or a function
stored in a dict.

## Errors

**`expex.ShapeError`** (a `TypeError`): a value does not match its annotation. The message
names the argument and the item inside it (`xs[1]`), shows the declared and received
annotations, says where each size was bound, and ends with where the function was called
and where it is defined:

```
f(): argument `y` does not match its annotation.

    declared  y: f32[T, D]
    received  f32[2, 4]

    axis 1 should be D = 3 (from `x` axis 1), but is 4.

  called at train.py:40
  f() is defined at model.py:12
```

**Errors inside the body.** When the arguments match and the body raises, the exception is
not changed, but it gets a note with the sizes and what each argument received. Only the
innermost checked function adds one:

```
TypeError: dot_general requires contracting dimensions to have the same shape, got (3,) and (4,).
in project() (model.py:20), with B=2, D=3, E=4:
    x: f32[B, D]  received f32[2, 3]
    w: f32[D, E]  received f32[3, 4]
```

**`expex.AnnotationError`** (a `TypeError`): an annotation expex cannot read, raised where the
function is defined, with its name and location. These are refused:

| Written | Why |
|---|---|
| `f32[T / 2]`, `f32[T ** 2]`, `f32[-T]` | not integer size arithmetic |
| `f32[T < D]`, `f32[T == D]`, `f32[T and D]`, `f32[T if c else D]` | Python decides these before expex reads the annotation |
| `f32["b t"]`, `f32[1.5]`, `f32[-1]` | not a size |
| `f32[..., ...]`, `f32[*A, *B]` | two variadic axes: each axis must have one meaning |
| `f32[Rest]` with `def f[*Rest]` | a variadic size needs its star |

### Turning checks off

With the environment variable `EXPEX_DISABLE=1` set when your code is imported, `@expex.fn`
returns each function unchanged and `install_import_hook` does nothing, so checked code runs
exactly as plain code. `expex.check` still checks, since it is called explicitly.

## Type checkers

To pyright, mypy and pyrefly, every array annotation is `jax.Array`. Passing a dict where an
array goes, or using the result as a string, is still a type error. Type checkers do not check
shapes. Two forms are runtime-only:

- arithmetic in an annotation (`f32[T + 1]`) needs `# type: ignore`;
- a plain integer axis (`f32[3]`) is refused by type checkers: write `f32[Literal[3]]`.

## Limits

- Python 3.14 only: expex reads annotations lazily (PEP 649 and 749), which is what lets
  `f32[T + 1]` mean something.
- Only arrays, sizes and containers of them are checked.
- An argument left at its default is not checked.
- In a module with `from __future__ import annotations`, the annotations are strings. expex
  evaluates them in the module's globals, so names local to an enclosing function are not
  visible to them.
