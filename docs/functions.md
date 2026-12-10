# Functions

[Contents](README.md) · [Modules →](modules.md)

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
  see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex101
```

The message says what is wrong, where the size came from and where the guide
explains it; Python's traceback shows the line of the call.
`expex.config.verbose = True` (or `EXPEX_VERBOSE=1`) adds the function's full
signature and where it is defined:

```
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

## Sizes and axes by name

The sizes in the signature are names, and the body can use them. As a value,
a name is its size in this call; as an axis argument, it is that axis:

```python
@expex.fn
def pool[B, T, D](x: f32[B, T, D]) -> f32[B, D]:
    return x.mean(T)                     # an axis

@expex.fn
def swap[B, T, D](x: f32[B, T, D]) -> f32[T, B, D]:
    y = jnp.tanh(x).reshape(B, T, D)     # sizes
    return y.transpose(T, B, D)          # axes

@expex.fn
def running_mean[N, D](xs: f32[N, D]) -> f32[N, D]:
    total = jnp.zeros(D)
    out = []
    for i in range(N):
        total = total + xs[i]
        out.append(total / (i + 1))
    return jnp.asarray(out)

pool(jnp.ones((2, 3, 4))).shape                  # (2, 4)
swap(jnp.ones((2, 3, 4))).shape                  # (3, 2, 4)
print(expex.tools.prove(running_mean))                    # proved for all sizes
```

- **Axes**: positional arguments of array methods (`sum`, `mean`, `max`,
  `argmax`, `transpose`, `swapaxes`, ...) and `axis=` / `axes=` of any function
  (`jax.nn.softmax(x, axis=T)`). The position comes from the array's annotation
  (a parameter, or an annotated local `h: f32[B, T, D] = ...`), else from its sizes.
  When two axes have the same size and nothing says which is which, the call
  is an error asking for an annotation.
- **Sizes**: everywhere else: shapes, `range(N)`, arithmetic, slices. Under the
  prover the sizes are symbolic, so code built from them is proved for all sizes.
- `Dim` classes and variadics (`*B`, a tuple of sizes) work the same way.

A size can also be fixed in the signature, as a const generic: the bound
`Rows: Literal[6]` makes `Rows` 6 in the annotations and the body, and no
argument chooses it:

```python
from typing import Literal

@expex.fn
def drop[B, Rows: Literal[6], Cols: Literal[7]](board: i32[B, Rows, Cols], col: i32[B]) -> i32[B, Rows, Cols]:
    def one(b, c):
        row = Rows - 1 - (b != 0).sum(Rows)[c]       # a size, and an axis
        return b.at[row, c].set(1)
    return jax.vmap(one)(board, col)

drop(jnp.zeros((2, 6, 7), jnp.int32), jnp.array([3, 0])).sum()   # 2
```

```
>>> drop(jnp.zeros((2, 5, 7), jnp.int32), jnp.array([3, 0]))
ShapeError: drop(): argument `board` does not match its annotation.
    ...
    axis 1 should be Rows, which is fixed at 6, but is 5.
```

The prover treats `Rows` as the constant 6, and `expex.tools.cost` and the diagrams
list it as `Rows (= 6)`. A default fixes a size too, `Rows = Literal[6]`, and
then a class's subscript may leave it out: with `class Board[B, Rows = Literal[6]]`,
`Board[N]` is a board of N by 6. A class's fixed sizes are fixed in its fields
and its methods; building one from a key takes only its other sizes. Python
wants parameters with defaults last; a bound can go anywhere. Any other default
or bound is an error when the function is defined ([EX404](errors.md#ex404)).
A `Dim` class, `class Rows(Dim, size=6)`, fixes a size shared by many functions.

Functions defined in the body see the sizes of the call they are made in, as
values and as axes, like `one` above. So do lambdas and comprehensions,
even when they run later or are passed to another `@fn`. A helper defined
outside the function does not see them: calling one that uses `D` is a
`NameError`, with a note suggesting to define it inside, or to make it an
`@expex.fn` of its own.

Contractions and reshapes need only the names of the result:

```python
@expex.fn
def attention[B, T, S, D](q: f32[B, T, D], k: f32[B, S, D]) -> f32[B, T, S]:
    return expex.einsum(q, k, to=(B, T, S))      # D is not in `to`: summed over

@expex.fn
def heads[T, D](x: f32[T, D], n: int) -> f32[H, T, K]:
    H, K = n, D // n
    assert D % n == 0
    return expex.rearrange(x, to=(H, T, K))      # D split into H, K; T moved
```

Each operand's names come from its annotation, or from its sizes when they
are unambiguous; repeated names are matched, as in `jnp.einsum`. To give an
axis a second name (self-attention: keys along `S`), annotate a copy:
`keys: f32[B, S, D] = x`. `expex.rearrange` moves axes, splits one into several
new ones, or merges several into one new one. A product axis is split into its
factors and merged back by writing the product: with `x: f32[T, H * K]`,
`to=(H, T, K)` and then `to=(T, H * K)`. Like `expex.einsum`, it finds axes by
name, so it works only inside an `@expex.fn`.

A size argument may have a default (`heads: H = 2`), and a tuple of ints sets
several sizes at once:

```python
@expex.fn
def patches[H, W, P, Q, C](x: f32[H * P, W * Q, C], grid: tuple[H, W]) -> f32[H * W, P * Q * C]:
    cells = expex.rearrange(x, to=(H, P, W, Q, C))
    return expex.rearrange(cells, to=(H * W, P * Q * C))

patches(jnp.ones((4, 6, 3)), (2, 3)).shape       # (6, 12)
```

A leading `assert` with `==` gives the one size it determines, so the product
need not be in the signature:

```python
@expex.fn
def heads_of[T, D, H, K](x: f32[T, D], heads: H) -> f32[H, T, K]:
    assert D == H * K                # K is D // H, or an error if H does not divide D
    return expex.rearrange(x, to=(H, T, K))
```

## Proofs without data

`expex.tools.prove` traces a function with symbolic sizes, so a passing proof holds for
every size:

```python
@expex.fn
def diff[T, D](xs: f32[T, D]) -> f32[T, D]:
    return xs[1:] - xs[:-1]

print(expex.tools.prove(diff))
```

```
diff: failed
    diff(): the return value does not match its annotation.

        declared  -> f32[T, D]
        returned     f32[T - 1, D]

        axis 0 of `return` should be T, but is T - 1.
    ...
```

`expex.tools.prove(split_heads)` proves it for every `D` and `heads` with
`D % heads == 0`. Parameters such as `heads: int` are tried at a few values
(ints at 1 and 2, bools both ways, every `Literal` and enum value); others take
`@expex.fn(examples={"name": [...]})`. Prove a whole package with `python -m expex pkg`
or `pytest --expex pkg`.

The first line of a report (`report.verdict`) says what the proof covers:

- `proved for all sizes`: every size the leading asserts admit. The symbolic
  sizes of a proof are 1 or more, so the function is also traced with every
  size 0.
- `proved for all sizes >= 1`: with every size 0 the function raises, and
  `report.empty` says what (`x.max()` of an empty array). An `assert T >= 1` at
  the top makes that part of the signature.
- `proved for all sizes, with heads=1 or 2`: a size that is a number in the
  proof (an int parameter, `heads: H = 2`, an int field of `self`) was tried at
  those values only; `report.specialised` holds them.

Python control flow on a size (`if T > 1:`, `if T == 6:`, `x.shape[0] in (4, 5)`)
is proved one region of sizes at a time: `T >= 2`, then `1 >= T`. Where no
constraint can describe a region (`T + 1 == 7`), the report is `spot-checked`
([EX702](errors.md#ex702)), never `proved`, and names the comparison and its line.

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
print(expex.tools.explain(rnn).flow)   # {<line>: 'for -> lax.scan (carries h)'}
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
- A `for` over an array or a `range` becomes one `lax.scan`, carrying the
  variables one iteration passes to the next; `.append`ed values come out
  stacked. A 1000-step loop compiles in 0.06 s instead of 8 s unrolled. So does
  a loop over a batched struct, such as `traj: Batch[Transition, T]`
  (`for t in traj:` gives one `Transition` per step), alone or in `zip`,
  `enumerate` and `reversed`. A traced number of iterations gives a
  `lax.while_loop`.
- A `for` over a list or a tuple runs as written: one copy of the body per
  element. So does a `for` whose body cannot be staged (it uses the index
  as a Python int, or grows a list under a traced `if`), with a warning
  beyond 16 iterations; `expex.tools.explain(f)` says why.
- `x[i] = v` and `x[i] += v` become `x.at[i].set(v)` / `.add(v)`, and `del x[i]`
  drops a row; dict items, `x.sort()` and `x.fill(v)` work the same way. A
  slice is a copy, not a view: after `row = x[i]`, write `x[i, j] = v`, not
  `row[j] = v`. An assignment into a
  parameter that nothing uses afterwards would be lost, and is an error
  ([EX214](errors.md#ex214)), unless the caller is converted too: there the call
  statement `clear(board)` rebinds its `board`.
- Lists take `xs[i] = v`, `append`, `extend`, `insert`, `pop` and `del xs[i]`,
  as long as their length does not depend on a traced value. Where it does,
  declare a bound: `ys = expex.Padded(n)` takes `append` under a traced `if` or
  `while`, and `x[mask]` or a filtered comprehension keep the matching rows in
  front; each gives a `Padded` with `values`, `count` and masked reductions.
  `sum`, `any`, `all`, `max` and `min` of a `Padded` reduce over its kept items,
  as Python's builtins do over a list: `sum([w for w in x if w > 0], 0.0)` is a
  masked sum, one item's shape.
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

That is the core's lowering, the simplest one that is correct. Where another
lowering gives the same values faster, a [lowering pass](performance.md)
makes the choice; each is on by default and can be switched off:

- `vmap_loops`: a staged `for` whose iterations carry nothing from one to the
  next (each reads only its own element, and what it appends) runs as one
  `vmap` instead of a `lax.scan`. To run independent iterations a few at a
  time instead of all at once, use `jax.lax.map(body, xs, batch_size=k)`.
- `scan_layers`: a `for` over a list of identical layers
  (`for block in self.blocks: x = block(x)`) stacks them and runs one
  `lax.scan`, so a deep model traces in the time one layer takes; stacks of
  up to 32 layers are unrolled when compiled, with a barrier between layers.
- `cheap_selects`: a traced `if`, `and` or `or` whose branches are small and
  integer-valued, or whose condition is mapped, is a `select` of both
  branches instead of a `lax.cond`.

`print(expex.tools.explain(f))` says how each statement ran (and
`expex.tools.explain(f).flow` gives it as a dict), and `expex.tools.explain(f).source`
is the converted code that runs; `@expex.fn(rewrite_control_flow=False)` opts out.

## Vectorising

A function's annotations say which axes are its own, so a call whose
arguments have extra leading axes is mapped over them, with no `vmap` and no
`in_axes`:

```python
@expex.fn
def score[T, D](x: f32[T, D], w: f32[D]) -> f32[T]:
    return jnp.tanh(x @ w)

score(jnp.ones((32, 5, 3)), jnp.ones(3)).shape                # (32, 5)
score(jnp.ones((8, 1, 5, 3)), jnp.ones((7, 3))).shape         # (8, 7, 5)
```

Batch axes broadcast like NumPy, and an argument without them is passed whole
to every element. So a function written for one element takes batches, and a
per-token layer takes a sequence (`self.norm(h)` with `norm: f32[D] -> f32[D]`
and `h: f32[T, D]` is `f32[T, D]`):

```python
@expex.fn
def safe_log(x: f32) -> f32:
    if x > 0:
        return jnp.log(x)
    return -jnp.inf

safe_log(jnp.array([[1.0, -1.0], [jnp.e, 0.0]]))     # [[0, -inf], [1, -inf]]
```

In plain JAX, the same function takes two `jnp.where`s, the inner one to keep
the branch not taken from making the gradient NaN. Called on an array, the
`if` above runs as one select per element:

```python
@jax.jit
def safe_log_jax(x):
    ok = x > 0
    safe = jnp.where(ok, x, 1.0)
    return jnp.where(ok, jnp.log(safe), -jnp.inf)
```

A call is mapped only when extra leading axes are all that keep its arguments
from matching, so a call with the declared shapes runs exactly as before. If
each element still does not match, the error says what was mapped:

```python
@expex.fn
def normalize[D](x: f32[D], scale: f32[D]) -> f32[D]:
    return (x - x.mean()) / (x.std() + 1e-5) * scale

normalize(jnp.ones((32, 8)), jnp.ones(8)).shape     # (32, 8)
```

```
>>> normalize(jnp.ones((32, 8)), jnp.ones(4))
ShapeError: normalize(): argument `scale` does not match its annotation, even with the extra leading axes mapped over.

    declared  scale: f32[D]
    received         f32[4]

    D is 8 (from `x: f32[8]`), but axis 0 of `scale` is 4.

    Extra leading axes are mapped over automatically: `x: f32[32, 8]` is a batch [32] of f32[D].
```

- Only an argument whose annotation has a fixed number of axes is mapped over;
  one annotated with a variadic (`f32[*B, D]`) is passed whole. Extra axes
  that do not broadcast against each other are an error that lists them.
- `self` is never mapped over: a struct holding a stack of weights, called
  directly, is an error. `model.vectorize(x)` and `f.vectorize(...)` map
  explicitly, over `self` too (`state.step.vectorize(action)` steps a batch of
  game states). That, and functions whose automatic mapping is off (below),
  are the only cases that need `.vectorize`.
- Each element of a random function gets its own key, and so does each
  element when a single `key: Key` argument is passed.
- It works the same under `jax.jit`, `jax.grad` and `jax.vmap`, and the
  prover proves such calls for all sizes. Compile time does not depend on the
  batch size: one element is traced.
- `@expex.fn(vectorize=False)` turns it off for one function (extra axes are
  then a `ShapeError`, whose hint names `f.vectorize`), and
  `expex.config(vectorize=False)` (or `EXPEX_VECTORIZE=0`) for all of them.
  `@expex.fn(vectorize=True)` keeps it on for one
  function regardless.
- To see what was mapped, `expex.tools.explain(f)` lists it (`.mapped`, one line
  per argument, as in the error above). `vectorize="warn"` (on the decorator, as
  `expex.config.vectorize = "warn"`, or `EXPEX_VECTORIZE=warn`) maps and raises
  a `BatchWarning` (`expex.types`) that names each argument and its batch axes,
  once for each shape a compiled function is traced with.
- Functions annotated jaxtyping's way (`Float[Array, "b d"]`) are not mapped
  by themselves: they behave as `vectorize=False` unless the function says
  `vectorize=True` or `expex.config.vectorize` is set explicitly (by
  `expex.config(vectorize=True)`, by assigning it, or by `EXPEX_VECTORIZE`).
  Their annotations were often never enforced, and mapping would turn a real
  mismatch into a confusing error later on
  ([Coming from jaxtyping](porting.md#coming-from-jaxtyping)).

A mapped call is a `vmap` (nested, one per batch axis). Outside `jax.jit`,
that `vmap` would be traced again and run operation by operation on every
call. So from the second call with the same shapes, dtypes and static
arguments, it runs compiled instead: one `jax.jit` of the mapped call per
function (the `compile_eager_maps` [lowering pass](performance.md)). A game
step that took a second per call eagerly takes a millisecond from the third
call on. This changes what you see in Python:

- Python side effects in the body (`print`, appending to a list, a counter)
  happen while the body is traced: on the first call, on the second (traced
  for `jax.jit`), and not on later calls with the same shapes. `print` on an
  array inside a converted body prints from the compiled code, every call.
- While a tool watches calls (`expex.tools.diagram`, `expex.debug.watch`, ...) and
  inside any JAX transformation, nothing is compiled this way: tools see every
  call.
- A body that works only outside `jax.jit` (one that reads an array's value
  with `float(x)`, say) runs uncompiled, and is not compiled again.
- `expex.config(passes={"compile_eager_maps": False})` (or
  `EXPEX_PASSES=-compile_eager_maps`) turns it off: every eager mapped call
  is then a plain `vmap`.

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
def example[*Batch, H, W, Rows: Literal[6], Cols: Literal[7]](   # Rows, Cols: sizes fixed at 6 and 7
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
| Arrays | `f16 f32 f64 i8 … i64 u8 … u64 c64 c128`, any of a kind: `Float Int Bool`, and from `expex.types`: `UInt Complex Inexact Num Arr` (any dtype) |
| Sizes | type parameters (`def f[B, T]`), `Literal[3]`, `class RGB(Dim, size=3)`, a type parameter fixed at a size (`def f[R: Literal[3]]` or `R = Literal[3]`, then plain `R`), `*Rest` (any number of axes, the same everywhere), `...` (any number, unchecked), `Any` (one, unchecked) |
| Derived sizes | `f32[T + 1]`, `f32[heads, D // heads]`, `f32[self.heads]`; constraints: a leading `assert T >= 2` |
| Containers | `tuple[...]`, `list[X]`, `dict[str, X]`, `X \| None`, NamedTuples and dataclasses, generic ones too |
| Stacked | `Batch[Transition, T, N]`: a `Transition` whose arrays all have leading axes `T, N` |
| Plain values | `int`, `float`, `bool`, `str`, `Literal`, enums, callables, config classes |

The grammar of an array annotation:

```text
array = dtype | dtype "[" axis ("," axis)* "]"
axis  = size | "*" NAME | "..." | "Any"
size  = NAME | INT | "Literal[" INT "]" | "self." NAME
      | size ("+" | "-" | "*" | "//" | "%") size | "(" size ")"
```

A `NAME` is a type parameter, a `Dim` class, an int parameter of the function
or a size the body defines. Nothing else is size arithmetic: `/`, `**`, `and`,
`or`, `not`, a comparison or a conditional in an array annotation is an error
when the function is defined ([EX403](errors.md#ex403)), because Python would
evaluate it before expex reads the annotation. A size defined in the body's
leading assignments (`K = D // H`) also takes `**`, `max(a, b)`, `min(a, b)`
and a unary minus, and a leading `assert` is one comparison of two sizes
(`== != >= <= > <`), or several joined by `and`.

What expex read is available as data, for tools built on the annotations:

```python
e = expex.tools.explain(example)
print(e.shapes["img"], "->", e.shapes["return"])   # f32[*Batch, H, W, RGB] -> f32[*Batch, H]
print(e.sizes)         # {'*Batch': None, 'H': None, 'W': None, 'Rows': 6, 'Cols': 7}
print(e.constraints)   # (): no leading assert
```

`sizes` gives None for a size a call binds, the value of a fixed one and the
expression of one the body defines (`{"K": "D // H"}`).

---

[Contents](README.md) · [Modules →](modules.md)
