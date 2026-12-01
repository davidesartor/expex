# Modules

[← Functions](functions.md) · [Contents](README.md) · [Keys and compiling →](compiling.md)

```python
from typing import Callable

@expex.module
class Block[D]:
    w: f32[D, D] = jax.nn.initializers.normal(0.1)   # how to make it
    b: f32[D] = 0.0
    act: Callable = jax.nn.gelu          # plain Python types are static fields

    def __call__[B](self, x: f32[B, D]) -> f32[B, D]:
        return x + self.act(x @ self.w + self.b)

@expex.module
class Stack[D]:
    blocks: list[Block[D]]

    def __call__[B](self, x: f32[B, D]) -> f32[B, D]:
        for block in self.blocks:      # identical blocks: one lax.scan, not 24 copies
            x = block(x)
        return x

model = Stack(jr.key(0), D=16, blocks=24)  # a key first: every array built from its annotation
y = jax.jit(lambda m, x: m(x))(model, jnp.ones((4, 16)))
grads = jax.grad(lambda m: m(jnp.ones((4, 16))).sum())(model)   # a Stack too
```

- A module is a frozen dataclass and a pytree. Fields with array annotations
  are traced, fields with plain Python types are static.
- `Stack(key, <sizes>)`, with a PRNG key first (`jr.key(0)`, or a raw
  `jr.PRNGKey(0)`), builds every array from its annotation. An array field's
  default says how: a JAX initializer (any function of `(key, shape, dtype)`)
  or a number to fill it with. The rest is by name: the sizes (`D=16`, any size
  the class or a module in it uses), the length of a list of modules by its
  field name (`blocks=24`), and fields, of the class or of nested modules
  (`heads=8`), which are taken instead of built. Nested modules are built the
  same way.
- An int field annotated with a size is that size: with `heads: H = 8` and
  `wq: f32[H * K, H * K]`, `Attention(key, K=16)` builds 8 heads, and
  `heads=4` or `H=4` changes it.
- Without a key first, the constructor takes the values themselves, as any
  dataclass does: `Block(w, b)` or `Block(w=w, b=b)`. (If the first field is
  itself annotated as a key, a key first is its value. A class with nothing to
  build, no initializers and no nested modules, such as a game state, keeps the
  plain dataclass constructor.)
- A hand-written `__init__` also works: assign the fields as usual, and the
  result is checked against the annotations. It replaces both forms above;
  `expex.build(Stack, key, D=16, blocks=24)` still builds from the annotations.
  JAX and `.replace(...)` rebuild objects without calling `__init__`.
- Every method is an `@expex.fn` sharing the class's sizes, so
  `expex.prove(Block.__call__)` works without an instance.
- A loop over identical layers is one `lax.scan`, so a deep model traces in
  the time one layer takes. Up to 32 layers (`expex.config(unroll_layers=...)`,
  or `EXPEX_UNROLL_LAYERS`; 0 for never), XLA gets the scan unrolled, which
  runs faster (activations are not stacked) and compiles about as fast, faster
  for gradients; deeper stacks stay one loop.
- A method called with extra leading axes on its arguments maps over them, so
  a per-token layer takes a sequence: `self.norm(h)`. `model.vectorize(x)`
  says so explicitly, and also maps over a batch of models (fields with extra
  axes), which a plain call never does. Other decorators go on the methods
  themselves.

```
>>> Stack(jr.key(0), blocks=24)
TypeError: Stack(key, ...) needs D: the size of `blocks[*].w` (f32[D, D]). Pass it by name, e.g. Stack(key, D=64, ...).
```

`@expex.struct` is the record under a module: the same frozen dataclass,
pytree and checked methods, without the parts that make a module a parametric
function. It takes its values (`Heads(w)`), has no constructor from a key, no
initializer defaults, no `compute_dtype` and no `.vectorize`. Use it for
states, configs and results; `@expex.module` for anything with parameters to
build.

Annotations can use the fields through `self`, and a method's
leading `assert` on the class's sizes and fields is an invariant of the class:
checked whenever an instance is passed in, and assumed by every function that
receives one, including the prover:

```python
@expex.struct
class Heads[D]:
    w: f32[D, D]
    heads: int = 4

    def split[T](self, x: f32[T, D]) -> f32[self.heads, T, D // self.heads]:
        assert D % self.heads == 0
        return (x @ self.w).reshape(T, self.heads, D // self.heads).transpose(1, 0, 2)

Heads(jnp.eye(8)).split(jnp.ones((5, 8))).shape      # (4, 5, 2)
print(expex.prove(Heads.split).ok)                      # True
```

**Type checkers** (pyright, mypy) see `@expex.module` and `@expex.struct` as a frozen
dataclass (`typing.dataclass_transform`): they know the fields, their types,
the value constructor `Block(w, b)`, and that assigning a field is an
error. They do not know the constructor that builds from a key:
`Stack(key, D=64)` is flagged (no parameter `D`, a key where a field is
expected), and an initializer default (`w: f32[D, D] = normal(0.1)`) counts
as a default, so a field without one after it is flagged too. Silence those
lines with `# type: ignore[call-arg]` / `# pyright: ignore`, or build with
`expex.build(Stack, key, D=64)`. Shapes are not checked statically: every
array annotation is `jax.Array` to them.

## Changing part of a model

Inside an `@expex.fn`, assigning to a part of a model gives a new model with
that part changed, as assigning to an index of an array does:

```python
@expex.fn
def edit[D](model: Stack[D]) -> Stack[D]:
    model.blocks[5].w *= 1e3               # one block's weights
    model.blocks[0].b = jnp.ones(D)        # a field
    model.blocks[0].w[0, :3] = 0.0         # part of an array
    model.blocks[2].act = jax.nn.relu      # static fields too
    return model

@expex.fn
def misfit[D](model: Stack[D]) -> Stack[D]:
    model.blocks[5].w = jnp.zeros((8, 8))
    return model

edited = edit(model)
assert edited.blocks[0].b.tolist() == [1.0] * 16 and model.blocks[0].b.sum() == 0
try:
    misfit(model)
except expex.ShapeError as e:
    print(e)
```

- The path is any mix of fields, list and dict elements and array indices;
  `=` and the augmented forms (`+=`, `*=`, ...) work. The function is rewritten
  to build the new model, so the caller's model is untouched and the function
  also runs under `jax.jit`.
- The result is checked where the annotations say what it should be, here at
  the return, so a value that does not fit names its path (the `try` above):

```
misfit(): the return value does not match its annotation.

    declared  return.blocks[5].w: f32[D, D]
    returned                      f32[8, 8]

    D is 16 (from `model.blocks[0].w: f32[16, 16]`), but axis 0 of `return.blocks[5].w` is 8.
```

- A list of identical modules held stacked, one array per field with a
  leading layer axis (as a loop collects them, or `jax.vmap` builds them:
  `jax.vmap(lambda k: Block(k, D=16))(keys)`), is indexed by row: `[5]` changes
  row 5 of every array, as it changes the sixth module of a list.

A method that assigns into `self` changes the model for its caller. Inside an
`@expex.fn`, `y = cell(x)` rebinds `cell` to the new model, as it would change in
place in plain Python. Called from plain Python, the method hands the new model
back, in front of what it returns (or alone, when it returns nothing):

```python
@expex.module
class Cell[D]:
    w: f32[D, D] = jax.nn.initializers.orthogonal()
    h: f32[D] = 0.0

    def __call__(self, x: f32[D]) -> f32[D]:
        self.h = jnp.tanh(self.w @ self.h + x)
        return self.h

    def reset(self):
        self.h = jnp.zeros(D)

@expex.fn
def unroll[T, D](cell: Cell[D], xs: f32[T, D]) -> f32[T, D]:
    ys = []
    for x in xs:
        y = cell(x)
        ys.append(y)
    return jnp.asarray(ys)

cell = Cell(jr.key(0), D=4)
cell, out = cell(jnp.ones(4))
assert jnp.array_equal(cell.h, out) and not cell.reset().h.any()
assert unroll(cell, jnp.ones((10, 4))).shape == (10, 4)
```

The return annotation describes what the method's `return` gives (`y`); a method
that returns `self` itself is left as written.
