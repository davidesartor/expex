# Command line and editors

[← Precision and debugging](debugging.md) · [Contents](README.md) · [Porting JAX code →](porting.md)

The prover and `expex.debug.shapes` from a terminal, while you edit, and in
your editor. None of it needs example data.

## Proving

```
python -m expex pkg/                  # every @fn in a package, a module or a .py file
python -m expex prove pkg/            # the same
python -m expex scripts/              # a folder that is not a package: each .py file in it
pytest --expex pkg                    # one test per function
```

In a folder without `__init__.py`, each file is imported on its own (its
folder on `sys.path`, so its own helper modules import), subfolders too; a
file that fails to import is reported as an error and the others are still
proved.

## Watch mode

`--watch` proves everything once, then keeps watching the files. On each save
it re-imports the changed modules and the modules that import them, proves
again only the functions defined in those, and prints only what changed:
functions newly failing, with the usual report, functions newly fixed, and
one summary line.

```
python -m expex prove examples/transformer.py --watch
```

```
ok    transformer.LayerNorm.__call__
...
8 functions: 8 proved
watching 1 file for changes (Ctrl-C to stop)
ERR   transformer.Block.__call__
        the function raised while being traced on abstract inputs (D=8, F=8, T=9):
            TypeError: add got incompatible shapes for broadcasting: (9, 8), (8, 8).
            expex: in Block.__call__(self: Block, x: f32[9, 8])  [D=8, F=8, T=9]
...
[09:04:46] transformer: 8 re-proved in 0.96 s, 3 failing
fixed transformer.Block.__call__
fixed transformer.Transformer.__call__
fixed transformer.Transformer.loss
[09:04:47] transformer: 8 re-proved in 0.56 s, all clear: 8 functions
```

- It is one long-lived process: JAX is imported once, so a save of
  `examples/transformer.py` shows its result in about 0.6 s, where starting
  `python -m expex` again takes 1.5 to 2 s.
- Files are polled by modification time every 0.1 s (`--interval`), or watched
  with [watchfiles](https://pypi.org/project/watchfiles/) when it is installed
  (`--poll` to poll anyway). A cycle starts once the files have been quiet for
  0.1 s (`--debounce`), so an editor's several writes make one cycle.
- A module that fails to import (a syntax error, say) is reported and watched; the
  save that fixes it re-imports it. New files in a watched package are picked up.
- Modules are re-imported in the same process. Code that keeps a reference to an
  old module or class outside the watched folders still sees the old one: restart
  the watch if that matters.
- Ctrl-C stops it.

## Shapes of a file

`python -m expex shapes file.py` lists, for every typed function in the file,
the shape of each assignment and return (`expex.debug.shapes`, for all sizes),
and the proof of each function that is not proved. For this file:

```python
import jax
import expex
from expex import f32


@expex.fn
def attention[B, T, D](q: f32[B, T, D], k: f32[B, T, D]) -> f32[B, T, T]:
    scores = q @ k.swapaxes(-1, -2)
    return jax.nn.softmax(scores, axis=-1)


@expex.fn
def pool[T, D](x: f32[T, D]) -> f32[D]:
    weights = jax.nn.softmax(x.sum(-1))
    return weights @ x[1:]
```

```
attention[B, T, D](q: f32[B, T, D], k: f32[B, T, D]) -> f32[B, T, T]   [symbolic B, D, T]
    6 | @expex.fn
    7 | def attention[B, T, D](q: f32[B, T, D], k: f32[B, T, D]) -> f32[B, T, T]:
    8 |     scores = q @ k.swapaxes(-1, -2)          # scores: f32[B, T, T]
    9 |     return jax.nn.softmax(scores, axis=-1)   # -> f32[B, T, T]

pool: stopped by the error
   12 | @expex.fn
   13 | def pool[T, D](x: f32[T, D]) -> f32[D]:
   14 |     weights = jax.nn.softmax(x.sum(-1))   # weights: f32[T]
   15 |     return weights @ x[1:]

model.py:15: model.pool: error
    the function raised while being traced on abstract inputs (D=2, T=3):
        TypeError: dot_general requires contracting dimensions to have the same shape, got (3,) and (2,).
        expex: in pool(x: f32[3, 2])  [T=3, D=2]
    see https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex704
```

With `--json` the same is data for an editor: one hint per assigned name (its
shape) and per `return` (`-> ` and its shape), spanning the name or the returned
expression; and one diagnostic per failure, on the line where it happened (else
on the `def` line), with severity `error` for failures, `warning` for spot
checks and `information` for functions that could not be checked. Each diagnostic
has the `code` of its error ([errors](errors.md)) and `href`, the link to its section. Lines count
from 1 and columns (in characters) from 0; `file` is the absolute path. The command exits with 1
when there is an error, and the file's own output goes to stderr.

```
python -m expex shapes model.py --json
```

```
{"hints": [
  {"file": "/path/to/model.py", "line": 8, "column": 4, "end_column": 10, "text": "f32[B, T, T]"},
  {"file": "/path/to/model.py", "line": 9, "column": 11, "end_column": 42, "text": "-> f32[B, T, T]"},
  {"file": "/path/to/model.py", "line": 14, "column": 4, "end_column": 11, "text": "f32[T]"}
], "diagnostics": [
  {"file": "/path/to/model.py", "line": 15, "column": 4, "end_column": 26, "severity": "error", "message": "model.pool: error\nthe function raised while being traced on abstract inputs (D=2, T=3):\n    TypeError: dot_general requires contracting dimensions to have the same shape, got (3,) and (2,).\n    expex: in pool(x: f32[3, 2])  [T=3, D=2]", "code": "EX704", "href": "https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex704"}
]}
```

## Diagram of one function

`python -m expex diagram model.py:Block.__call__` draws one typed function or
struct method of a file, as `expex.tools.diagram(f)` draws it with no arguments, and
proves it. A struct (`model.py:Block`) is its `__call__`, and a line number
(`model.py:42`) is the function that line is in. When the function fails on those
sizes, the diagram is the trace up to the call that raised, that call and the
path into it in red, as `expex.tools.diagram.explain` draws it. `-o out.svg` or
`-o out.html` saves it.

With `--json` it is data for an editor: the SVG (`svg`), the interactive page
(`html`, the page `d.save("x.html")` writes), where each node is in the source
(`sources`, from the ids in the SVG: `b3` a call, its `def`; `n7` an operation,
the line that made it), the prover's verdict (`status`), and the error, if any,
with its code and link, the failing node and the nodes on the path into it, and
the line of the function where it failed. When there is nothing to draw (a plain
function, a line outside any function, a file that does not import), `svg` is
`null` and `reason` says why. It exits with 1 on an error.

```
python -m expex diagram model.py:Probe --json
```

```
{"file": "/path/to/model.py", "qualname": "Probe.__call__", "name": "Probe.__call__", "line": 21,
 "status": "failed", "svg": "<svg ...>", "html": "<!doctype html>...",
 "sources": {"b0": {"file": "/path/to/model.py", "line": 11}, "n0": {"file": "/path/to/model.py", "line": 21}, ...},
 "error": {"code": "EX101", "href": "https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex101",
           "message": "MLP.__call__(): argument `x` does not match its annotation. ...", "kind": "failed",
           "node": "b0", "path": ["n0"], "line": 22},
 "reason": null}
```

### One process for an editor

`python -m expex serve` answers `shapes` and `diagram` requests, one JSON object
per line on stdin, one answer per line on stdout, in order. JAX is imported once.
Before each request, the user's modules (anything not in the Python installation
or expex) whose files changed are imported again, with the modules that import
them, as in watch mode; the others keep their module objects. A function is
proved, listed and drawn again only when its source, or the source of what it uses
(its class, and the functions, classes and constants of the user's modules it
names), changed: after a save that changes `Block.__call__` in
`examples/transformer.py`, `shapes` proves 3 of its 8 functions again (about 0.5 s
against 0.9 s), and after a change to a file `Block` does not use, a diagram of
`Block` takes about 0.01 s. `python -m expex diagram` takes 1.7 to 2 s. With
`"page": true`, a diagram's answer also has `page`, the data its page's `reload`
takes, for an editor that updates the page in place.

```
{"id": 1, "command": "diagram", "target": "/path/to/model.py:Block"}
{"id": 2, "command": "shapes", "file": "/path/to/model.py"}
```

```
{"ready": true, "version": 1, "commands": ["shapes", "diagram"]}
{"id": 1, "result": {...the diagram's JSON...}, "seconds": 0.31, "reloaded": 1, "cached": 0}
{"id": 2, "result": {"hints": [...], "diagnostics": [...]}, "seconds": 0.48, "reloaded": 0, "cached": 6}
```

## Graph editor (experimental)

`python -m expex edit model.py:Block` opens a local page (a small server on
localhost; `--no-browser` prints its address) that shows the diagram of `Block`'s
`__call__` (or of an `@fn` function) as an editor. The code stays the only source
of truth: the graph is read from the file each time it is drawn, and every edit is
an edit of the file.

```
python -m expex edit examples/transformer.py:Block
python -m expex edit model.py:Block D=64 F=256 --no-browser   # sizes for the live checks
```

- **The palette** lists every `expex.Struct` with a `__call__` and every
  `@expex.fn` that the file defines or imports, with its signature
  (`LayerNorm[D]: f32[D] -> f32[D]`).
- **Edits**: drag a module onto an arrow to insert it (a new field,
  `norm3: LayerNorm[D]`, and its call); drag it onto a block to swap the block's
  module; drag from a block's output port to another input to rewire; click a
  block to delete it (its input goes to its users), wrap it in a residual
  (`x + f(x)`) or rename its field. Straight-line code is edited: assignments,
  calls, `return`.
- **Loops**: the body of a `for` is edited like the rest when it is straight-line
  code, over layers (`for block in self.blocks: x = block(x)`) or over time (a
  `for x in xs:` that expex stages as a `lax.scan`). An edit there runs on every
  iteration, and the page says so; a module inserted there is one field of the
  class, shared by every iteration. What only makes sense once per loop is
  refused with the reason: deleting or swapping the loop's own `block`, or wiring
  a value computed inside the loop to a block after it (it would hold the last
  iteration's value, and a loop may not run). Wiring the input `x` into the loop
  names it first (`x0 = x`), since inside the loop `x` is the value the loop
  carries. Branches (`if`), `while`, `with`, and loops whose body holds one of
  them stay read-only, drawn as panels with the reason on hover: only one branch
  of an `if` runs in a call, so it is not one dataflow the graph can show.
- **Live checks** while dragging: arrows and ports turn green where the shape fits,
  amber where the call would map over extra axes (`maps over T`), and red with the
  reason (`the return is declared f32[D]: D is 32, but this is F = 64`). They use
  expex's own annotation matching, with the sizes the file builds its models with
  (`Transformer.build(key, D=32, F=64)`), those on the command line, or distinct defaults,
  and the types the editor recorded when it read the file: nothing is traced again.
- **Before anything is written**, the edited file is imported as a temporary
  module and checked: `expex.tools.prove` on the target and on every other function in
  the file (an edit that makes one of them fail is refused), and the target's
  constructor from a key. The page shows the diff, the checks, the parameters and
  FLOPs before and after, and a **preview**: the edited graph, drawn from the
  edited source in place of the current one, its new blocks outlined in green and
  the changed ones (other inputs, another class or name) dashed in amber, with the
  removed ones listed. **Apply** writes the file, but not if it changed on disk
  since it was read. The page then reads the file again and redraws.
- **Undo and redo** (the buttons, or Ctrl+Z and Ctrl+Shift+Z): every applied edit
  is kept as a source diff in the session's history, listed under the palette.
  Undo applies the inverse diff, redo the diff again, each checked as an edit is:
  the result must import and prove, unless it returns to a state that already
  failed when the edit was made, which is allowed and said. Both are refused if
  the file changed outside the editor since the editor wrote it; they work again
  once it is back as the editor left it.
- The edits are text replacements at the syntax tree's positions (with
  `expex.tools.annotate`'s helpers), so the rest of the file keeps its formatting and
  comments: inserting a LayerNorm before the MLP of `examples/transformer.py`
  changes two lines.
- **Speed**: one long-lived worker per session does the imports, traces and
  proofs, and keeps their results keyed by the code they depend on: a function's
  definition and the top-level definitions it uses, transitively, without
  positions or comments, and the local modules the file imports (found as
  `prove --watch` finds them). An edit proves again only the functions whose code,
  or the code they use, changed: an edit of `Block` in `examples/transformer.py`
  proves `Block.__call__`, `Transformer.__call__` and `Transformer.loss`, not
  the other five. A proposal there takes about 0.4 to 0.5 s (it was about 1 s,
  and 2.5 s with the reload after **Apply**, which now reuses the checked version).

Limits: it edits one class or function at a time, at depth 1. Package-relative
imports in the edited file are not supported (the file is imported on its own).
Operations inside a call (`(x - mean) / std`) are not drawn as nodes the way
`expex.tools.diagram` draws them. The history lasts as long as the session (the
server). The edited file is imported in the editor's own process: a file that
hangs on import hangs the editor.

## Migrating from jaxtyping

`python -m expex migrate jaxtyping model.py` rewrites jaxtyping annotations
(`Float[Array, "b t"]`) in expex's style (`def f[B, T](x: Float[B, T])`, with
`@expex.fn`) and prints the diff; `--write` applies it, and a directory is
searched for `.py` files. expex also reads jaxtyping annotations as they are,
so the rewrite is optional: see [Coming from jaxtyping](porting.md#coming-from-jaxtyping).

## VS Code

[`editors/vscode/`](../editors/vscode/) is a small extension that checks every
saved Python file with `shapes`, with the interpreter the Python extension has
selected, and shows the shapes as inlay hints at the end of the lines and the
failures as diagnostics. **expex: Show diagram** opens a panel beside the editor
with the diagram of the function under the cursor. It follows the cursor into
other functions and is drawn again on save. It shows a failure in red with its
error, follows VS Code's light, dark or high-contrast theme, and a click on a node
opens its line. Both go through one `python -m expex serve`. The extension is not
published: its README says how to build and install it from source.

---

[← Precision and debugging](debugging.md) · [Contents](README.md) · [Porting JAX code →](porting.md)
