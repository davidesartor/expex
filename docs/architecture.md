# Architecture

[← The design of expex](design.md) · [Contents](README.md)

How expex is put together, for contributors.

`src/expex/` is six layers, each a package, and the public API on top. A layer
imports only the layers below it; `tests/test_layering.py` reads every import
(those inside functions too) and checks it:

```
expex/__init__.py, types.py   the public API: re-exports only
dev/        editor and command-line integration        may import every layer
porting/    from plain JAX code to expex               core, lowering, state, tools
tools/      looking at programs                        core, lowering, state
state/      data in and out                            core
lowering/   how it runs fast                           core
core/       what a program means                       the lowering registry only
```

Two places where the lower layer needs something from above are explicit
interfaces rather than imports. The core asks the lowering registry
(`expex.lowering`, `lowering/__init__.py`) whether a pass is on where it could act,
and imports no module inside `lowering/`. A core object that a tool draws (a
struct's `repr`, a `ShapeError` with its diagram) calls `core/show.py`, which
`expex.tools` fills in when it is imported.

## The path of a call

Everything starts from `@expex.fn` (`core/decorators.py`), which makes an `Fn`
(`core/function.py`) and applies its options, each in one place: `vectorize=`,
`random=` and `jit=` are flags the `Fn` reads on every call (a call made outside a
trace runs compiled, through `decorators.JitCalls`, with the static arguments read
from the signature; `expex.config.jit`), `passes=` are lowering-pass settings it puts
in effect while its call is traced, `compute_dtype=` wraps its body
(`core/precision.py`), and `remat=` wraps it in `jax.checkpoint` and `jax.jit`
(`decorators.wrap`, which wraps `f.vectorize` the same way). Gradients are JAX's own.

A call to an `@fn` goes `Fn.__call__` → `_direct` → `_run` (opens a key scope if random) →
`_run_checked` (through `CALL_HOOK` when a tool installed one) → `_checked`, which matches
arguments with `core/annotations/spec.py`, runs the converted body (`core/staging/convert.py`
output calling `core/staging/runtime.py`), and matches the result. When arguments fail to
match only by extra leading axes, `_checked` raises `batching.Rebatch` and `_run` maps the
call over them with `batching.vectorize`. Compiled, a call made outside a trace goes
through `JitCalls` and `jax.jit` first (and, for a random function, a wrapper that draws the key outside it: `keys.draw`);
`jax.jit` calls the same `Fn` while tracing.

The tools that need no data (`prove`, `cost`, `debug.profile`, `summary`, `diagram`,
`debug.shapes`) all go through `tools/trace.py`: `resolve(target, sizes)` then
`.trace(n)`, with lists of modules given `n` elements. On real arguments, `profile`
and the other debugging tools trace with `keyed(f, args, kwargs)` and `with_key`; `profile`
walks that one trace for its lines, then compiles it once to time it and read XLA's memory.

## `core/`: what a program means

The annotations, the checked call, staged control flow, mapped calls, modules, keys and
precision: everything that decides what a program computes. It imports nothing from
the layers above it but the lowering registry (`expex.lowering`), which it asks at each
place a pass could act. `core/__init__.py` holds `__version__`.

| Module | Job |
|---|---|
| **`annotations/`** | **What users write, and what it means.** |
| `types.py` | The annotation objects: `f32[B, T]`, `Static[...]`, `Key`, `Batch[...]`, `Dim`. |
| `dims.py` | Dimensions (`B`, `T + 1`, `*Rest`), binding sizes during a call (`Env`), printing values as `f32[3, 4]`. |
| `expr.py` | Size arithmetic and constraints (`"T + 1"`, `"D % heads == 0"`). |
| `sym.py` | Size arithmetic written in annotations (`f32[T + 1]`), read from their text. |
| `jaxtyping.py` | jaxtyping's annotations (`Float[Array, "b t"]`) as expex dimensions and dtypes, from its classes or, without it, from the text; parsed once, checked by the same specs. |
| `spec.py` | Annotations parsed into specs, values matched against them, structs included; `fields()` walks a value's parts with their paths (`blocks[2].mlp.w1`). |
| `errors.py` | `ShapeError`, `StageError`; the error codes (`CODES`), and `coded`, which gives an error its code and the link to its section of `docs/errors.md`. |
| `messages.py` | Error messages (short; the full signature with `config.verbose`), hints and the notes added to exceptions. |
| **`staging/`** | **Plain Python control flow on traced values.** |
| `analysis.py` | What the converter reads off the syntax tree: names assigned and read, jumps, sizes used by name. |
| `convert.py` | Rewrites a function's source so plain Python works on traced values: the driver and the control-flow pass, on top of |
| `syntax.py` | the names and AST builders the passes share, |
| `exprs.py` | `and` / `or` / `not` / conditional expressions, |
| `mutation.py` | item, attribute and list updates rewritten as rebinding, |
| `jumps.py` | `return` / `break` / `continue` / `raise` rewritten as flags and guards. |
| `runtime.py` | The namespace the rewritten code calls into, backed by: |
| `flow.py` | `if` / `while` and the machinery they share (`Stacked`, the list that `.append` in a staged loop builds; `expex.Padded` and `Padded`, a list of data-dependent length under a declared bound); a traced choice is a `lax.cond` unless the `cheap_selects` pass (asked here) makes it a `select`, |
| `loops.py` | `for`, iterables (a batched struct by its rows), `expex.stack`; a staged `for` is one `lax.scan` (a `lax.while_loop` for a traced trip count), and a `for` over a list runs as written, unless the `vmap_loops` or `scan_layers` pass (asked here) maps it or stacks and scans the layers, |
| `ops.py` | operators, in-place updates, `assert` / `raise` / `print` / `min` / `max`, checked locals, |
| `axes.py` | axes by name: `x.sum(T)`, `axis=T`, `expex.einsum`, `x.rearrange`. |
| `function.py` | `Fn`: binds arguments, checks them and the result, runs the body; `static_argnames`; `config` (`compile_cache`, `verbose` and `passes` among the settings); a function's own `passes=` in effect while its call is traced. |
| `decorators.py` | `@fn` and its options: `JitCalls` compiles an `Fn`'s calls made outside a trace (`expex.config.jit`; `donate=` parameter names; calls on Flax NNX objects stay eager); `wrap` puts an `Fn` in `jax.checkpoint` (whose policy the `remat_policy` pass may replace, asked here) and `jax.jit`, with a fresh key per call for random functions; `CompiledMethod` binds a wrapped method. |
| `batching.py` | Mapping over extra leading axes: `f.vectorize(...)`, and plain calls that need it (not for jaxtyping-annotated functions unless asked: `Fn._auto`); nested `vmap`s, one per batch axis, unless the `merge_nested_maps` or `flat_dots` pass (asked here) lowers the call otherwise, or `compile_eager_maps` runs an eager call compiled. |
| `modules.py` | `expex.Struct`: frozen dataclasses registered as pytrees whose methods are `@fn`s; `expex.Module`: a struct that builds itself (`Module.build(key, D=64)`, or `Module.build(key, cfg)` from a config; the constructor `Module(w, b)` takes values), `model.sizes`. |
| `jax_private.py` | Every private JAX name expex uses, imported once: a JAX release that moves one fails at import, by name. |
| `keys.py` | Implicit random keys: the stream in scope, `expex.seed` (a call, or a `with` block), a `-> Random[...]` function's own `key`. |
| `stream.py` | The stream key `(K, n)`: draw n is the scope key with counter n, a JAX PRNG implementation. |
| `sampling.py` | `expex.random`: every `jax.random` sampler without its key. |
| `consts.py` | `expex.consts.eps`, `expex.consts.tiny`, `expex.consts.huge`: dtype limits resolved against the array they meet. |
| `precision.py` | Mixed precision (`compute_dtype=jnp.bfloat16`): bodies wrapped to cast float inputs in and results back to their declared dtype; the compute dtype accepted for float annotations inside such a body. |
| `show.py` | How the core's objects show themselves: `view(name)` (a struct's `repr` and notebook view, `expex.tools.display`, a `ShapeError` in a notebook) and `attach` (a `ShapeError`'s `e.diagram`), set by `expex.tools` when it is imported. |

## `lowering/`: how it runs fast

How a program is handed to XLA: value-preserving rewrites, tuned on XLA:CPU
([Performance](performance.md)). The core makes one choice per construct, the simplest
correct lowering; where several correct lowerings exist, the other choice is a pass here,
with the behaviour expex had before as its default. It imports only the core; the core
imports only its registry.

| Module | Job |
|---|---|
| `__init__.py` | The registry: `Pass` (name, description, knobs and the values `tune` tries), `PASSES`; `settings(name)`, which the core asks at each place a pass could act (a function's own `passes=`, then `config.passes`, else on); the settings in effect as a JAX configuration value in `jax.jit`'s cache key; `fired`, what acted while tracing, for `explain` and `tune`. |
| `flat_dots.py` | JAX's `dot_general` batching rule, wrapped: inside expex mapped calls, a mapped axis next to the free axes is merged into them; several batch axes of one call mapped as one. |
| `merge_nested_maps.py` | A mapped call made in another's body, with shared weights, leaves the outer `vmap` trace and maps over both calls' axes at once. |
| `scan_layers.py` | A list of identical layers stacked into one pytree, the loop over it one `lax.scan`; stacks of up to `unroll_max` layers unrolled when compiled, with an `optimization_barrier` between layers. |
| `vmap_loops.py` | A staged `for` that carries nothing from one iteration to the next run as one `vmap`. |
| `cheap_selects.py` | A traced choice whose branches are small and int/bool-valued, or whose condition is mapped, computed outright and selected. |
| `compile_eager_maps.py` | Eager mapped calls run as one compiled `jax.jit` of the mapped call from their second call with the same abstract signature (keyed on the pass settings too). |
| `tune.py` | `expex.tools.tune`: the pass settings tried on the device (pruned by tracing, compiled, checked against the default's results, timed in interleaved rounds). |

## `state/`: data in and out

Values on disk and on devices, chosen by the annotations. It imports only the core.

| Module | Job |
|---|---|
| `io.py` | `expex.save` / `expex.load`: one `.npz` per model, checked against the annotations on load. |
| `sharding.py` | `expex.shard`, `expex.sharding.shardings`: shardings from axis names mapped to mesh axes (`shard` reuses `jit`'s static arguments and `donate=` names). |
| `masking.py` | `expex.mask`: a pytree of booleans chosen by path and annotation, for optax masks and Equinox's `partition`. |

## `tools/`: looking at programs

Everything that looks at a function (or measures it) rather than runs it. It imports the
core, `lowering` (the registry: `trace` and `explain` ask it which passes are on and fired)
and `state` (`diff` compares checkpoints); never `porting` or `dev`. `tools/__init__.py` is the
`expex.tools` namespace (with `tune` from `lowering/`, and `annotate` from `porting/`, which
`expex/__init__.py` puts there), and installs `core/show.py`'s `view` and `attach`.

| Module | Job |
|---|---|
| `trace.py` | The trace engine: a function (with its examples, size keywords, list lengths) traced on symbolic sizes (those a constraint fixes, `V == 3 * (1 + 2 * self.deg_view)`, as numbers; a loop over layers as one scan, the `scan_layers` pass on), or on real arguments; walking jaxprs. |
| `prove.py` | The prover (`expex.tools.prove`). |
| `explain.py` | `expex.tools.explain`: the signature, the options in effect, how each statement was staged (`core.staging.flow.LOG`), the passes on and fired (`lowering.last_fired`) and the prover's result, for one function. |
| `cost.py` | `expex.tools.cost`: FLOPs and parameters as polynomials in the sizes. |
| `summary.py` | `expex.tools.summary`: one row per module with parameters and FLOPs. |
| `diff.py` | `expex.tools.diff`: two models or checkpoints compared field by field. |
| `inspect.py` | `expex.tools.inspect`: one page with every tool's view of a model (summary, diagram, cost, watch), over one module tree. |
| `display.py` | How objects show themselves: any pytree as a tree (`print(model)`, `expex.tools.display`, a struct in a notebook or treescope), shape errors, proofs and cost estimates as HTML and text. |
| `pages.py` | The HTML the tools write: page shell, light/dark palette, tree tables, JSON data. |
| **`debug/`** | **`expex.debug`: the debugging tools (`__init__.py` is the namespace).** |
| `nan.py` | `debug.find_nan`: the first operation that makes a NaN from NaN-free inputs, with its source line. |
| `shapes.py` | `debug.shapes`: the source with the shape of every variable on each line. |
| `watch.py` | `debug.watch`: per-call output and gradient statistics, with flags. |
| `profile.py` | `debug.profile`: FLOPs, bytes and operations per source line; on real arguments, also the measured time and memory. |
| **`diagram/`** | **`expex.tools.diagram`: a function drawn as a figure, traced through `trace.py`.** |
| `__init__.py` | `Diagram` (the figure, `.svg`, `.text`, `.save`, the notebook view), `diagram` (`DiagramFn`: draw, `.timed`, `.explain`), the shape-error diagram (`attach`, `e.diagram`). |
| `model.py` | The trace read into the diagram's model: every typed call in a named scope (`_Hook`, installed as `CALL_HOOK`), the jaxpr's scopes as boxes, drawn operations as nodes, the data flow as edges (`_Builder`). |
| `view.py` | One view of the model: the boxes open at a depth, the nodes and edges drawn, labels, the heat of a timed box, the outline that is `str(d)`. |
| `layout.py` | The view laid out and painted like a paper's figure (`_Scene`: columns by dependency, a stream per input, loops as containers), under a header (`_Figure`). |
| `svg.py` | The palette (light and dark), fonts and text widths, the display list (`_Canvas`) and its SVG. |
| `png.py` | PNG export: the SVG screenshotted by Playwright or a headless Chromium, else drawn with matplotlib. |
| `page.py`, `_page.html` | The interactive page: an SVG per view (each depth, and what clicks reach), the boxes' details; `render_page` attaches extras (the editor's) to it, `draw_model` paints a model. |
| `timed.py` | `diagram.timed`: the trace compiled and run under `jax.profiler`, each box credited with its XLA instructions' time (or estimated from FLOPs). |

## `porting/`: from plain JAX code

Getting existing JAX code into expex. It may import every layer below `dev`.

| Module | Job |
|---|---|
| `annotate.py` | `expex.tools.annotate`: annotations for plain JAX code, read off one run on example inputs. |
| `migrate.py` | `python -m expex migrate jaxtyping`: jaxtyping annotations rewritten in expex's style. |
| `source.py` | The source edit, diff and write helpers of both, and of the graph editor. |

## `dev/`: editors and the command line

The integrations around the library. It may import every layer, and the public API.

| Module | Job |
|---|---|
| **`cli/`** | **`python -m expex`** (`expex/__main__.py` calls `cli.main`): `__init__.py` dispatches the subcommands (a path or module name alone is `prove`); `prove.py` proves a module, a package, a file, or each file of a plain folder; `watch.py` re-proves on save (`prove --watch`); `shapes.py` reports every line's shapes and failures as JSON for editors (`editors/`); `diagram.py` one function's diagram (from `tools/diagram/`) with its source map and error; `serve.py` answers both in one long-lived process (JSON lines). |
| **`edit/`** | **`python -m expex edit`** (experimental): a struct's or function's body read into a graph, drawn by `tools/diagram/` on its `_page.html` with an edit layer; edits are source edits with `porting/source.py`'s helpers, checked by importing the edited file and proving it. |
| `edit/source.py`, `edit/graph.py` | The refusal and the text and name helpers; the graph of a body (`Graph`: nodes, slots, loop regions) read with `ast`. |
| `edit/sizes.py`, `edit/worker.py` | Types and sizes, and whether a value fits a parameter; the worker thread, the source-unit keys of its caches, temporary modules. |
| `edit/version.py`, `edit/edits.py` | One version of the file (imported, traced, proved, costed) and its palette; the live checks and the source edits of each operation. |
| `edit/session.py`, `edit/page.py` | The session (proposals, writes, undo/redo); the graph as a diagram model, the preview, the page state, `_edit.html`. |
| `edit/server.py` | The local HTTP server and the command line. |
| `loading.py` | Loading user files as modules (`import_target`, `import_folder`, `load_file`), `FILE:TARGET` splitting, and the import graph the watcher, `serve` and the editor read. |
| `pytest_plugin.py` | `pytest --expex pkg` (the `pytest11` entry point). |

## The public API

`expex/__init__.py` re-exports the names users write (`expex.fn`, `expex.f32`,
`expex.tools.prove`, ...), `expex.tools` (the tools that read a function, a model or a value)
and `expex.debug`; `expex/types.py` re-exports the classes
the functions and tools return (`expex.types.Fn`, `Report`, `Diagram`, ...) and
the less common dtype categories. Neither defines anything.

## Tests

The tests mirror the layers, one file per feature: `tests/core/` (checked calls,
annotations, sizes, staging, batching, modules, interop, what tracing costs),
`tests/lowering/` (`test_lowering_passes.py` runs each pass on and off and compares
outputs and gradients, eager and jitted, and tests `expex.tools.tune`; `test_lowering_perf.py`
pins what they emit), `tests/state/` (checkpoints, sharding), `tests/tools/` (the
prover, cost, summary, diagrams, display; `tests/tools/debug/` for the debugging tools),
`tests/porting/` (`annotate`, `migrate`), `tests/dev/` (the command line, the editor
and the pytest plugin), and `tests/test_layering.py` for the layers' imports. Beside
them: `tests/docs/` (every code block of the README and the guide, the notebooks,
`expex.tools.prove` on every example), `tests/typing/` (pyright and mypy on `src` and
`usage.py`, pyrefly on `usage.py`), `tests/ports/` for ports checked against their originals (with
`tests/data/`), and `tests/fuzz/` for the differential fuzzer (`test_fuzz_smoke.py` in CI,
the bugs it found in `test_fuzz_found.py`,
`python -m tests.fuzz.run` for long runs, also with `EXPEX_PASSES=none` or one pass off).

---

[← The design of expex](design.md) · [Contents](README.md)
