# Modules

[← Functions](functions.md) · [Contents](README.md) · [Keys, compiling and sharding →](compiling.md)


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
        for block in self.blocks:      # identical blocks: one lax.scan, not 24 copies (scan_layers)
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
  `expex.tools.prove(Block.__call__)` works without an instance.
- A loop over identical layers is one `lax.scan` over them stacked, so a deep
  model traces in the time one layer takes. Up to 32 layers, XLA gets the scan
  unrolled, which runs faster (activations are not stacked) and compiles about
  as fast, faster for gradients; deeper stacks stay one loop. That is the
  [`scan_layers` pass](performance.md#scan_layers-a-stack-of-identical-layers-as-one-scan):
  `expex.config(passes={"scan_layers": {"unroll_max": 8}})`, `{"unroll_max": 0}`
  to never unroll, or `False` to run the loop as written, one copy of the body
  per layer. `model.blocks` is a list either way.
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
print(expex.tools.prove(Heads.split).ok)                      # True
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

- Outside `@expex.fn` a model is frozen, as any frozen dataclass:
  `model.replace(blocks=model.blocks[:12])` returns a copy with fields replaced.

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


## Model summary

```python
print(expex.tools.summary(model, B=64))     # B: a size the call needs that the model does not have
```

```
Stack   (B=64, D=16, L=24)
module     class              params  formula       bytes   flops  flops formula
────────────────────────────────────────────────────────────────────────────────
blocks[*]  Block[D=16]  × 24     272  D² + D      1.09 kB    43 k  2·B·D² + 10·B·D
  w        f32[D, D]             256  D²          1.02 kB
  b        f32[D]                 16  D              64 B
────────────────────────────────────────────────────────────────────────────────
total      Stack               6,528  D²·L + D·L  26.1 kB  1.03 M  2·B·D²·L + 10·B·D·L
```

One row per module, a list of identical layers as one row; parameters and
FLOPs of a call, as formulas in the sizes and as numbers. `expex.tools.summary(Stack,
D=16, blocks=24)` gives the same without building the model. In a notebook,
or with `.save("summary.html")`, it is a collapsible, sortable table.

### One page for a model

`expex.tools.inspect` puts the summary, the diagram, the cost of each module, the
activations and the line profile in one page, with a tab each:

```python
x = jnp.ones((8, 16))
page = expex.tools.inspect(model, x)                                    # x: example inputs of model(x)
page = expex.tools.inspect(model, x, loss=lambda m, x: (m(x) ** 2).mean())   # gradients too
page.save("model.html")                                           # in a notebook, it shows itself
print(page)
```

```
<expex.tools.inspect Stack: summary, diagram, cost, activations, profile>
```

- The inputs fix the call's sizes (`B=8` here) and give the **Activations**
  tab: `expex.debug.watch` of `loss(model, *args)`, or of the forward call
  alone (no gradients) without a loss. Without inputs, sizes go by keyword
  (`expex.tools.inspect(model, B=64)`), and `expex.tools.inspect(Stack, D=16, blocks=24,
  B=64)` builds nothing, as `expex.tools.summary` does.
- Each tab is the tool's own view: `summary`, `diagram`, `cost` (one card per
  module, formula and number; modules with the same estimate share one),
  `debug.watch`, `debug.profile`. Clicking a module in any of them selects it
  everywhere: its summary row is highlighted, the diagram opens and centres
  it, and the cost cards, activation rows and profile sections are filtered
  to it and the modules inside it (Esc shows everything again).
- One self-contained file, light or dark with the system or a toggle; the
  diagram's page is embedded gzipped. A tool that fails leaves its error
  in its tab (`page.errors`), with the diagram of a `ShapeError`.

### Printing and displaying

`print(model)` shows the class with the sizes it binds, then one line per
field with its shape, named by the annotation, and the parameters and bytes of
each subtree. Identical layers are one line; small arrays and static fields
show their values, big arrays never do:

```python
@expex.fn
def poisoned[D](model: Stack[D]) -> Stack[D]:
    model.blocks[3].b = jnp.full(D, jnp.nan)
    return model

print(model)
expex.tools.display({"model": poisoned(model), "step": 3})
```

```
Stack[D=16]                 6,528  26.1 kB
  blocks: 24 × Block[D=16]  6,528  26.1 kB
    w: f32[D=16, D=16]        256  1.02 kB
    b: f32[D=16]               16     64 B
    act: <function gelu>
dict[2]                       6,528  26.1 kB
  'model': Stack[D=16]        6,528  26.1 kB
    blocks: 24 × Block[D=16]  6,528  26.1 kB
      w: f32[D=16, D=16]        256  1.02 kB  mean 0.00078  std 0.101  [-0.407, 0.404]
      b: f32[D=16]               16     64 B  mean 0  std 0  [0, 0]  !! 16 NaN
      act: <function gelu>
  'step': 3
```

- `expex.tools.display(x)` takes any pytree: a model, an optimizer state, a dict
  or tuple of them. It adds each array's mean, standard deviation, range,
  NaN and inf counts and a histogram (those of a layers row are over all the
  layers), computed once per display and copied from the device in one go;
  traced values show their shapes only. In a notebook it is a collapsible
  table, light or dark with the page, in which a list of layers opens into
  the layers and an array into its first values; elsewhere it prints.
  `expex.tools.display(x, text=True)` returns the text instead.
- An array that does not match its annotation, with the sizes the rest of
  the model fixes, is flagged with the reason (in red in a notebook), as
  a call and `expex.load` would report it.
- A struct shows itself the same way in a notebook. With treescope (or
  `nnx.display`) installed, it is a struct named with its sizes there too.
  `==` and `hash` are the dataclass's: printing changes neither.

In a notebook, `ShapeError`s, `expex.tools.prove` reports and `expex.tools.cost`
estimates also display themselves: an error with its diagram (traced when
shown, not when raised), a proof as a table whose failures open. Nothing is
computed until then.

## Sizes from a config

One config object can drive the constructor and the tools, in place of the
same keywords written out each time. It goes right after the key (or the
target, for the tools); keywords given as well override it:

```python
from dataclasses import dataclass

@dataclass
class StackConfig:
    D: int = 16
    blocks: int = 4
    lr: float = 3e-4      # not a size or a field: building ignores it
    steps: int = 1000

config = StackConfig()
built = Stack(jr.key(0), config)                  # or expex.build(Stack, jr.key(0), config)
wide = Stack(jr.key(0), config, D=32)             # keywords override the config
print(built.sizes, wide.sizes)
print(expex.tools.cost(Stack.__call__, config, B=8))    # also expex.tools.summary(Stack, config), expex.tools.diagram(Stack.__call__, config)
assert expex.tools.cost(built.__call__, built.sizes, B=8).flops == expex.tools.cost(Stack.__call__, config, B=8).flops
```

```
{'D': 16, 'blocks': 4} {'D': 32, 'blocks': 4}
Stack.__call__   (sizes: D=16, L=4, B=8)
  flops        21504   = 21.5 kFLOP
  parameters   1088   = 1.09 k
  largest      f32[B,D] (128 elements)
  note: L = len(self.blocks)
```

- A config is a `dict`, a dataclass or `NamedTuple` instance, a class whose
  attributes are the settings (`class Small: D: int = 64`, passed as it is),
  an `argparse.Namespace`, or an object with `model_dump()` (pydantic) or
  `to_dict()` (ml_collections). Its entries are read as the keywords would be:
  sizes, lengths of lists of modules by field name, fields at any depth
  (`heads`).
- Entries that are none of those (a learning rate, a number of steps) are
  ignored, so one config can hold the whole run. One named almost like a size
  or a field (`haeds`, `Blocks`, `d` for `D`) is ignored with an
  `expex.types.ConfigWarning` that names it: `Stack(key, {"d": 16, "blocks": 4})`
  warns *the config's `d` is not a size or field, so it is ignored; did you
  mean `D`?* before failing for want of `D`. `Stack(key, **cfg)` stays strict:
  there, an unknown keyword is an error.
- `model.sizes` reads the sizes back from the model's arrays, with the lengths
  of its lists of modules and its int fields by field name, as the constructor
  takes them: `Stack(key, model.sizes)` builds a model of the same shape, and
  it is what to store next to a checkpoint.
- The tools take from a config what they use: `expex.tools.cost` and
  `expex.tools.diagram` the sizes and the call's own sizes and static parameters
  (for a bound method, the instance fixes its sizes, so only the call's are
  read); `expex.tools.summary(Stack, config)` builds from it, abstractly. A field
  that the unbound method cannot vary, such as `heads` with a value other
  than the class default, is applied by building the model abstractly from
  the config, so the counts are those of that model.
- Why after the key, and not `config=`: a key first already takes no other
  value by position, so `Stack(key, config)` cannot be mistaken for field
  values, reads like `Stack(key, **config)`, and is the same in every tool
  (`expex.tools.cost(f, config, T=128)`); a `config=` keyword would claim a name
  that models use for fields of their own.

## Saving and loading

```python
expex.save(model, "stack.npz")
model = expex.load(Stack, "stack.npz")            # no __init__ call, no key needed
model = expex.load(Stack, "stack.npz", D=16)      # and D must be 16
```

```
>>> expex.load(Mamba, "mamba.npz")
ShapeError: expex.load(Mamba, 'mamba.npz'):

    layers[2].mixer.x_proj: declared f32[R + 2 * N, E], file has f32[40, 128]

    axis 0 should be R + 2 * N = 36 (with N=16, R=4), but is 40.
```

- One `.npz` file, one array per field under a readable key
  (`layers[2].mixer.x_proj`), so other tools can read it with `np.load`.
- The structure comes from the class's annotations: nested structs, lists of
  structs, NamedTuples, `X | None`. Every array is checked against its
  annotation, with sizes shared across the whole model, as in a call.
- Static fields that are plain data (numbers, strings, `None`, tuples and
  lists of those) are saved too. Others, such as `act: Callable`, take the
  class default. Without one, load into an existing model, which supplies the
  structure and static fields: `expex.load(model, "stack.npz")`.
- Keys missing from the file are an error, and so are extra keys unless you
  pass `strict=False`.
- A training state saves too: `expex.save((model, opt_state), path)` takes
  any pytree holding structs, such as an optax state whose moments are
  models, and `expex.load(template, path)` reads it back into a template of
  the same structure (`jax.eval_shape` of one will do). `mesh=` and `names=`
  load each array straight onto its devices
  ([Sharding](compiling.md#training-on-a-mesh)).


## Comparing models and checkpoints

`expex.tools.diff(a, b)` compares two models, or files written by `expex.save`, field by
field:

```python
small = Stack(jr.key(0), D=16, blocks=3)
expex.save(small, "base.npz")
grads = jax.grad(lambda m: (m(jnp.ones((4, 16))) ** 2).mean())(small)
tuned = jax.tree.map(lambda p, g: p - 0.1 * g, small, grads)   # one SGD step
print(expex.tools.diff("base.npz", tuned))
```

```
6 changed, 0 unchanged

                                   max |a−b|  relative  changed
changed  blocks[1].b  f32[16]       2.50e-02  1.00e+00   100.0%
changed  blocks[2].b  f32[16]       2.10e-02  1.00e+00   100.0%
changed  blocks[0].b  f32[16]       1.89e-02  1.00e+00   100.0%
changed  blocks[1].w  f32[16, 16]   2.96e-02  1.15e-01   100.0%
changed  blocks[2].w  f32[16, 16]   3.45e-02  1.10e-01   100.0%
changed  blocks[0].w  f32[16, 16]   1.89e-02  1.04e-01   100.0%
```

(The biases started at zero, so their relative change is 1.)

Changes in structure come first (fields added or removed, such as a different
number of layers, changed shapes or dtypes, changed static fields), then
changed values, largest relative change ‖a−b‖ / max(‖a‖, ‖b‖) first, with the
fraction of elements beyond `atol` / `rtol`. In a notebook (or with
`.save("diff.html")`) it is a collapsible tree of the model, coloured by
change, with a filter for unchanged fields.

---

[← Functions](functions.md) · [Contents](README.md) · [Keys, compiling and sharding →](compiling.md)
