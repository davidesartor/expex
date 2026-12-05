# expex for VS Code

Shows what expex knows about a Python file, each time you save it:

- the shape of every assignment and return of each typed function, as an inlay
  hint at the end of its line (`f32[B, T, D]`, `-> f32[B, T]`), for all sizes;
- shape errors and proof failures as diagnostics (squiggles and the Problems panel),
  on the line where the error happened;
- with **expex: Show diagram**, a panel beside the editor with the diagram of the
  function under the cursor.

It asks expex with the interpreter the Python extension has selected for the
file, or `expex.python` when there is none, so expex has to be installed in that
environment. It is not published; install it from source.

## The diagram panel

**expex: Show diagram** (also the button in the editor's title bar on a Python
file) opens a panel beside the editor with `expex.diagram(f)` for the typed
function or `@expex.struct` method the cursor is in. With the cursor on a struct's
class, but not in one of its methods, the panel shows the struct's `__call__`. A plain
function nested in a typed one is drawn as that typed function.

- **It follows you.** When the cursor rests in another function for 300 ms
  (`expex.diagram.debounce`), the panel draws that one. When you save any Python
  file, it draws the current one again. Outside any function, it keeps the last
  diagram.
- **Sizes** are those `expex.diagram` picks without arguments: symbolic where it
  can (`T`, `D`), the prover's examples for static parameters. A function that
  cannot be drawn that way (a plain function, one that needs an example value)
  shows the reason instead.
- **Failures are red.** When the function does not prove, the panel shows the
  error with its code (a link to its section of the guide) and the line where it
  failed. When it fails on the drawn sizes, the diagram stops at the failing call
  and draws that call and the path into it in red, as `expex.diagram.explain` does.
- **Click a node to open its source.** A call opens its `def`, an operation the
  line that made it, an input its function's `def`, and a loop a line in its body. The
  panel keeps its diagram when the cursor goes there. A click also opens a call in
  place, as on the diagram's own page. Hover a node for its signature and shapes.
  Drag to pan, scroll to zoom, and use **depth** to open every call one level
  further.
- **It follows VS Code's theme**, light, dark or high contrast, and changes with it.

It is expex's interactive diagram page (`d.save("x.html")`) in a webview, from
`python -m expex diagram FILE:QUALNAME --json` (see `docs/tools.md`).

## One expex process

The extension keeps one `python -m expex serve` process per interpreter and
workspace folder, and sends it both the shape checks and the diagrams as JSON
lines. JAX is imported once. On a save, only the user's modules are imported
again. A save of `examples/transformer.py` redraws `Block.__call__` in the panel in
about 0.4 to 0.5 s, of which about 0.3 to 0.4 s is in expex. A new process for each
request takes about 2 s. The first request after VS Code starts waits about 1 s
for the process to import JAX.

- Requests run one at a time. When you save again before a check has started,
  the older check is dropped.
- A request that takes longer than `expex.timeout` stops the process, and the next
  request starts a new one. **expex: Restart the expex process** does the same, for
  instance after installing packages.
- If the interpreter's expex has no `serve` (an older version), or with
  `expex.server` off, each request runs `python -m expex shapes` or
  `python -m expex diagram` in a new process.
- Modules are imported again in the same process. Code that keeps a reference to an
  old module or class outside your files still sees the old one: restart the process
  if that matters.

## Install from source

Needs Node.js 18 or later.

```
cd editors/vscode
npm install && npm run compile
```

Then either

- package it and install the package: `npx vsce package` writes `expex-shapes-0.2.0.vsix`;
  in VS Code, run **Extensions: Install from VSIX...** and pick it
  (or `code --install-extension expex-shapes-0.2.0.vsix`); or
- run it without installing: open `editors/vscode` in VS Code and press F5
  (**Run Extension**), which starts an Extension Development Host with it loaded.

## Commands and settings

| Command | |
|---|---|
| **expex: Show shapes of this file** | check the active file now |
| **expex: Show diagram** | open the diagram panel on the function under the cursor |
| **expex: Toggle shape hints** | turn the inlay hints on or off |
| **expex: Restart the expex process** | stop the `serve` processes; the next request starts a new one |

| Setting | Default | |
|---|---|---|
| `expex.hints.enabled` | `true` | show the shapes as inlay hints |
| `expex.runOnSave` | `true` | check a Python file when it is saved |
| `expex.diagram.debounce` | `300` | milliseconds the cursor rests in another function before the panel draws it |
| `expex.server` | `true` | one long-lived `python -m expex serve`; off: one process per request |
| `expex.python` | `""` | interpreter to use when the Python extension has none selected; empty means `python` |
| `expex.timeout` | `120` | seconds before a check or a diagram is stopped |

Inlay hints also follow VS Code's own `editor.inlayHints.enabled`.

The output channel **expex** shows each request, how long it took in expex and to
the panel, and the errors of requests that failed (for example, expex not
installed in that interpreter).

## Notes

- A check imports the file, as `python -m expex` does, and proves every function in
  it: about 1 s for `examples/transformer.py` in the long-lived process.
- Hints are by line: once lines are added or removed, the file's hints are hidden
  until the next save.
- The panel's page holds up to 12 views: each depth, and what clicks reach from
  them. A click past those shows the nearest depth.
