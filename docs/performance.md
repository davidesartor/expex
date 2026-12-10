# Performance: lowering passes and tuning

[← Keys, compiling and sharding](compiling.md) · [Contents](README.md) · [Cost and diagrams →](cost-and-diagrams.md)

What an `@expex.fn` means is fixed by its signature and body: the checks, the
staged control flow, what a call with extra leading axes maps over. The core
lowers that meaning the simplest correct way, one choice per construct: a
`for` over a list runs as written, a staged `for` is one `lax.scan`, a traced
`if` is a `lax.cond`, a mapped call is nested `vmap`s. Where another lowering
gives the same values faster (a nested mapping as one flattened map, a list of
identical layers as one scan, independent iterations as one `vmap`, a small
branch computed outright), the choice is a **lowering pass** (`expex.lowering`):
a rewrite that keeps the values (to the last bit, or within float rounding
where a sum changes order) and only changes the program XLA gets.

The passes were tuned on XLA:CPU, on the [ported projects](design.md#3-evidence-seven-ports).
There is no GPU or TPU data yet, so every pass is on by default everywhere.
`expex.tools.tune` measures them on your device.

## The passes

| Pass | What it does | Off: the core's lowering | Knobs |
|---|---|---|---|
| `flat_dots` | inside expex mapped calls, a dot whose mapped axes sit next to its free axes gets one batch axis | JAX's batching rule | |
| `merge_nested_maps` | a mapped call made directly in another's body, with shared weights, runs as one mapped call over both sets of axes | nested `vmap`s | |
| `scan_layers` | a loop over a list of identical layers stacks them and is one `lax.scan`; stacks of up to `unroll_max` layers are unrolled when compiled, with a barrier between layers | one copy of the body per layer | `unroll_max=32` |
| `vmap_loops` | a staged `for` whose iterations carry nothing from one to the next runs as one `vmap` | a `lax.scan` carrying nothing | |
| `cheap_selects` | a traced `if` / `and` / `or` whose branches are small and int/bool-valued, or whose condition is mapped, becomes a `select` instead of `lax.cond` | `lax.cond` | `eqns=32`, `elements=4096` |
| `compile_eager_maps` | an eager mapped call runs as one compiled `jax.jit` from its second call with the same shapes | a `vmap`, run op by op | |

```python
from expex import lowering

for p in lowering.PASSES.values():
    print(f"{p.name:18} knobs {dict(p.knobs)}")
```

```
flat_dots          knobs {}
merge_nested_maps  knobs {}
scan_layers        knobs {'unroll_max': 32}
vmap_loops         knobs {}
cheap_selects      knobs {'eqns': 32, 'elements': 4096}
compile_eager_maps knobs {}
```

Each pass is one module of `src/expex/lowering/`, with the mechanism it needs;
the core asks whether a pass is on where it could act, and with it off takes its
own lowering (the column above). Every pass is tested for equivalence: outputs
and gradients the same on and off, eagerly and jitted
(`tests/lowering/test_lowering_passes.py`), and the differential fuzzer and the
ports' parity tests run with every pass off too (`EXPEX_PASSES=none`).

### `flat_dots`: one batch axis per dot

A layer written for one point and called on the points of a ray, itself called
on a batch of rays, is a `vmap` inside a `vmap`. JAX batches its `x @ w` by
adding each mapped axis as one more free axis of the dot: XLA:CPU gets a dot
with two free axes, and a weight gradient that contracts over two axes, which
it computes by transposing the whole activation first. While it traces a mapped
call, expex instead merges the mapped axis into the free axis next to it, which
is what a hand-written `reshape(rays * samples, features)` does. It does this by
wrapping JAX's batching rule for `dot_general`, a wrapper that acts only inside
expex's own mapped calls; a call with several extra leading axes is likewise
mapped over them as one axis.

```python
import re

rays = jnp.ones((1024, 64, 3))                    # 1,024 rays of 64 points

def dots(f, *args):                               # the shapes of the dots in f's program
    jax.clear_caches()                            # (JAX reuses batched forms of jnp.matmul)
    return re.findall(r"(f32\[[\d,]+\]) = dot_general", str(jax.make_jaxpr(f)(*args)))

def ray_vmap(w, points):                          # nested jax.vmap
    return jax.vmap(lambda p: jax.nn.relu(p @ w))(points).sum(0)

print(dots(jax.grad(lambda w: jax.vmap(ray_vmap, (None, 0))(w, rays).sum()), jnp.ones((3, 8))))

class Point[D, F](expex.Module):
    w: f32[D, F] = jax.nn.initializers.normal(0.3)

    def __call__(self, p: f32[D]) -> f32[F]:
        return jax.nn.relu(p @ self.w)

@expex.fn
def ray[S, D, F](layer: Point[D, F], points: f32[S, D]) -> f32[F]:
    return layer(points).sum(S)                   # a per-point layer on S points

print(dots(jax.grad(lambda l: ray(l, rays).sum()), Point(jnp.ones((3, 8)))))
```

```
['f32[1024,64,8]', 'f32[8,3]']
['f32[65536,8]', 'f32[8,3]']
```

The values are the same; the second program's forward dot has one free axis,
and its weight gradient contracts over one axis of 65,536 rather than two. This
closed most of the ViT and NeRF gradient gaps
([the evidence](design.md#3-evidence-seven-ports)).

### `merge_nested_maps`: the element-wise work flat too

With the dots flattened, the bias, activation and concatenation between them
were still on `[rays, samples, width]`, and XLA:CPU fused a reshape into each
of those element-wise fusions, which then could not update the layer's buffer
in place: each bias-and-ReLU cost about twice as much, and the NeRF render ran
at 0.89x the original's speed. A mapped call made directly in another mapped
call's body, given weights shared by every element (a layer called per point in
a function called per ray), now runs as one mapped call over both sets of axes,
rays × points: the shape the original's `[rays * samples, features]` reshape
gives by hand. The outputs are bit-identical; gradients summed over both axes
may differ in the last bits (the order of the sum). Calls without shared
weights, or made inside a loop, a `grad` or another transformation in that
body, nest as before.

### `scan_layers`: a stack of identical layers as one scan

`for block in self.blocks: x = block(x)` says to run each block in turn, and
that is what the core does: one copy of the body per layer, each traced. With
`scan_layers` on, a list of two or more layers with the same structure, shapes
and dtypes is stacked (one array per field with a leading layer axis) and the
loop over it is staged like a loop over an array: one `lax.scan`, so a deep
model traces in the time one layer takes.

But a rolled scan keeps the activations the backward pass needs in a stacked
buffer, and does not fuse across layers. Stacks of up to `unroll_max` (32)
layers are given to XLA unrolled (`lax.scan(unroll=True)`, still traced once),
with an `optimization_barrier` between layers that keeps compile time linear in
the depth. On CPU this made a ViT-Ti gradient about 1.2x faster and Mamba's
token-by-token generation about 1.6x (both originals unroll their layers), and
the unrolled gradients also compile faster than the rolled loop from 2 to 64
layers. `unroll_max=0` keeps every stack rolled.

A scan traces what the loop as written would see as Python values, so the
pass acts only where that changes nothing a program can observe: a `for` over
the list itself (or `zip` of such lists, or `reversed`), whose values are not
known while tracing, carrying and collecting only arrays. Where the loop as
written would hand Python values to its body (`enumerate`'s index, a counter, a
`break` flag, values known under an eager `jax.grad`), or the body cannot be
staged, the pass declines and the loop runs as written.

The list stays a list: `model.blocks[3]`, `model.at.blocks[3].w.set(...)`,
`len(model.blocks)` and `model.sizes` are the same with the pass on or off,
since only the loop's program changes. The tools that read a model's structure
(`expex.tools.diagram`'s `Block × L`, `expex.tools.cost`'s `L = len(blocks)`, `summary`,
`profile` on symbolic sizes) trace with the pass on whatever the settings, so
that a loop over layers reads as one loop.

### `vmap_loops`: independent iterations at once

The core stages a `for` over an array or a `range` as one `lax.scan`, carrying
the variables the converter finds flowing from one iteration to the next (read
before they are written in the body, or written only on some paths and used
after the loop). When nothing is carried, no iteration reads what another
wrote, and `vmap_loops` runs the body on every element at once under `vmap`:
the same values (appended values in order, a variable's last value from the
last iteration), batched for XLA instead of sequenced. Sums inside the body may
round differently in the last bit.

Both trace the body once, so a long loop compiles quickly either way. On a
4-core CPU, a 1000-step loop over `range` that appends a few element-wise ops
compiled in 53 ms with the pass and 62 ms without (and ran in 23 µs and 16 µs:
for such tiny steps the scan is faster); a 1000-row loop doing a 64 × 64
matmul per row compiled in 39 ms against 101 ms and ran in 106 µs against
223 µs. A loop that carries a value is a scan either way.

### `cheap_selects`: small choices without a `cond`

`a and b` on traced values, as in Connect Four's
`while 0 <= r < R and board[r, c] == x:`, would be a `lax.cond` per `and`. When
both sides are small and give integers or booleans (no gradient flows through
the choice), computing both and selecting is no slower than branching, so expex
emits a `select`. When the condition itself is mapped over, JAX turns a `cond`
into a select of both branches anyway; expex builds that select directly, with
the same `stop_gradient` masks on the float inputs. Branches with effects
(`print`, `assert`, callbacks) always stay a `lax.cond`.

### `compile_eager_maps`: eager mapped calls compiled

Outside `jax.jit`, a mapped call is a `vmap` traced again and run operation by
operation on every call. With `compile_eager_maps`, the first call with given
shapes, dtypes and static arguments runs that way, and later ones run one
`jax.jit` of the mapped call per function: a game step that took a second per
call eagerly takes a millisecond from the third call on. What changes is when
Python runs: a body's Python side effects happen while it is traced, on the
first two calls, not later ones ([Vectorising](functions.md#vectorising)).

## Switching them

```python
class Tower[W](expex.Module):
    blocks: list[Point[W, W]]

    def __call__(self, x: f32[W]) -> f32[W]:
        for block in self.blocks:                 # identical layers: one lax.scan (scan_layers)
            x = block(x)
        return x

@expex.fn
def shade_rays[S, W](tower: Tower[W], points: f32[S, W]) -> f32[W]:
    return tower(points).sum(S)                   # per point, on S points: mapped

tower = Tower.build(jr.key(0), W=16, blocks=6)
points = jr.normal(jr.key(1), (32, 8, 16))        # 32 rays of 8 points

out = shade_rays(tower, points)
with expex.config(passes={"merge_nested_maps": False, "scan_layers": {"unroll_max": 4}}):
    print(expex.config.passes)
    assert jnp.allclose(shade_rays(tower, points), out, atol=1e-6)
with expex.config(passes={"scan_layers": False}):  # the loop as written: six copies of the body
    assert jnp.allclose(shade_rays(tower, points), out, atol=1e-6)

plain = expex.fn(shade_rays, passes={"flat_dots": False})   # settings of its own
assert jnp.allclose(plain(tower, points), out, atol=1e-6)
```

```
{'merge_nested_maps': False, 'scan_layers': {'unroll_max': 4}}
```

- `expex.config.passes` maps pass names to `True`, `False` or a dict of knobs
  (`{"scan_layers": {"unroll_max": 16}}`, which also turns the pass on). Passes not
  named stay on, with their default knobs.
- `with expex.config(passes={...}):` changes the passes it names inside the
  block; `expex.config.passes = {...}` replaces the setting.
- `EXPEX_PASSES=-vmap_loops,+flat_dots,scan_layers.unroll_max=16` sets it from the
  environment: `-name` off, `+name` (or `name`) on, `name.knob=value`, and `none`
  for every pass off (`EXPEX_PASSES=none,+flat_dots`: only that one).
- `@expex.fn(passes={...})` gives a function settings of its own, which win
  over `expex.config.passes` while it, and what it calls, is traced.
  `expex.fn(f, passes={...})` makes such a copy of an existing `@expex.fn`,
  keeping its other options (`jit=True` included).

The settings are read when a function is traced, and they are part of
`jax.jit`'s cache key: a compiled function called under other settings is
traced again rather than reusing a program lowered under the old ones (and so
are eager mapped calls compiled by `compile_eager_maps`).
Running the [ports' parity tests](design.md#the-seven-ports-in-detail) with
`EXPEX_PASSES=none` gives the same results as with the defaults.

## What `explain` shows

`expex.tools.explain(f)` lists the passes on for `f` (its own
settings, then `expex.config.passes`, then the defaults) and those that acted
when it was last traced:

```python
jax.jit(shade_rays)(tower, points)
e = expex.tools.explain(shade_rays)
print("\n".join(line for line in str(e).splitlines() if "passes" in line))
print(e.passes["scan_layers"])
```

```
  passes on: flat_dots, merge_nested_maps, scan_layers (unroll_max=32), vmap_loops, cheap_selects (eqns=32, elements=4096), compile_eager_maps
  passes fired when last traced: merge_nested_maps x1, scan_layers x1, lists of up to 6 layers
{'on': True, 'knobs': {'unroll_max': 32}, 'fired': 1}
```

What fired is recorded while tracing, nowhere else: nothing is added to a
compiled call. A part of the program that JAX reuses from an earlier trace
under the same settings is not traced again, so it does not count.

## `expex.tools.tune`

`expex.tools.tune(f, *args)` tries the passes on the real device, on the arguments
`f` will be called with, and picks the fastest:

```python
result = expex.tools.tune(shade_rays, tower, points, rounds=3)
print(len(result.variants) <= 32, result.variants[0].label)
fast = expex.fn(shade_rays, passes=result.best, jit=True)
assert jnp.allclose(fast(tower, points), out, atol=1e-5)
```

```
True default
```

`print(result)` shows each variant, its compile time, its best and median run
time and its speedup against the default settings (times vary from run to run
and machine to machine):

```
expex.tools.tune: shade_rays on cpu (cpu), 9 variants, best of 3 rounds
  variant                                                   compile  run (best)      median  speedup
  default                                                  40.60 ms     97.4 us    103.9 us    1.00x
  -scan_layers                                             21.84 ms     82.8 us     87.3 us    1.18x  <- best
  scan_layers.unroll_max=0                                 82.30 ms     93.3 us    116.4 us    1.04x
  -merge_nested_maps                                       39.95 ms     90.7 us     97.5 us    1.07x
  -merge_nested_maps -scan_layers                          22.46 ms     84.0 us    108.6 us    1.16x
  -merge_nested_maps scan_layers.unroll_max=0              82.15 ms    100.6 us    104.6 us    0.97x
  -flat_dots -merge_nested_maps                            41.21 ms     90.1 us    103.4 us    1.08x
  -flat_dots -merge_nested_maps -scan_layers               21.16 ms     82.9 us     95.2 us    1.18x
  -flat_dots -merge_nested_maps scan_layers.unroll_max=0   82.84 ms     93.4 us    106.1 us    1.04x
  best: -scan_layers
```

On this toy tower of six 16-wide layers, the loop as written (six copies of
the body, no barrier) compiles in half the time and runs fastest; on the
ports' models the defaults win ([below](#on-the-ports-cpu)), which is why
they are the defaults and why `expex.tools.tune` measures rather than guesses.

- **The search** is each pass on or off, and the knob values a pass lists for
  tuning (`scan_layers.unroll_max` in 0, 4, 16, 32, 64). It is pruned before
  anything is compiled: a pass that does not act on `f` is not varied (so
  `compile_eager_maps`, which acts outside `jax.jit` only, never is),
  settings that give the same program (a 6-layer stack unrolls under 16, 32
  and 64 alike; `flat_dots` has nothing to do once the nested calls are
  merged) are one variant, and at most `max_variants=32` are tried, nearest
  the defaults first.
- **Timing**: each variant is compiled (trace, lowering and XLA: the compile
  column), run and checked against the default's results (the largest
  difference at most `rtol=1e-4` of the largest value; integers and booleans
  exactly). A variant whose results differ is discarded and shown as such.
  Then `warmup=2` calls each, and `rounds=10` rounds in which every variant runs
  once, `block_until_ready`, the order rotating; each keeps its best.
- **The choice**, `result.best`, is the fastest variant's settings, with every
  pass named, if it beats the default by at least `min_speedup=1.03` at its best
  round and is faster at the median; otherwise the default's. Apply it with
  `expex.fn(f, passes=result.best)` or `@expex.fn(passes=...)`.

### On the ports (CPU)

`expex.tools.tune` on four ports (`python benchmarks/tune.py`), each on its default
CPU config, 10 rounds, on a 4-core VM: the speedup of each variant over the
defaults at the best round (full tables, with compile times and medians, in
[`benchmarks/results/tune-cpu-2026-12-06.md`](../benchmarks/results/tune-cpu-2026-12-06.md)):

| Port | Variants | Chosen | The passes off, one at a time |
|---|---|---|---|
| NeRF render | 6 | default | rolled layers 1.01x, `-merge_nested_maps` 0.92x, `-flat_dots -merge_nested_maps` 0.91x |
| ViT-Ti/16 gradient | 8 | default | rolled layers 0.84x, `-flat_dots` 0.91x, `-merge_nested_maps` 1.02x |
| Llama forward | 8 | default | all within 0.98–1.01x |
| Mamba generation | 2 | default | rolled layers 0.57x |

("Rolled layers" is `scan_layers.unroll_max=0`.)

On this machine the defaults are right: no variant beat them by the 3% margin,
and turning a pass off cost 8% (the NeRF render without merged maps), 16% (ViT
gradients without unrolling) and 43% (Mamba generation without unrolling).
`cheap_selects` does not act on these four, and the unroll knob was not varied
apart from on/off: each port's stacks are short enough that every tuned `max`
unrolls them all.

The defaults were tuned on CPU, where these measurements agree with them; a GPU
or TPU may prefer other settings, which is what `expex.tools.tune` is for.

---

[← Keys, compiling and sharding](compiling.md) · [Contents](README.md) · [Cost and diagrams →](cost-and-diagrams.md)
