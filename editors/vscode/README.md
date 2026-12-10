# expex for VS Code

Shows what expex knows about a Python file, each time you save it:

- **shapes**: hover a name for its shape (`f32[B, T, D]`, for all sizes); the
  function the cursor is in also shows them as inlay hints at the end of its
  lines (`expex.hints.scope`: `"file"` for every line);
- **errors**: shape errors and proof failures as squiggles and in the Problems
  panel, on the line where the error happened;
- **the Diagram view**: the expex icon in the activity bar opens a view with the
  diagram of the function under the cursor;
- **Edit graph**: expex's graph editor (`python -m expex edit`) in an editor tab.

Above each struct and decorated function of a file that imports expex, **Diagram**
and **Edit graph** open either for that function (`expex.codeLens` turns them off).
The **expex** item in the status bar spins while expex works, turns red when a
request failed, and opens a menu of everything.

It asks expex with `expex.python` if set; else the interpreter the Python
extension has selected for the file, when that is a virtual environment; else the
workspace folder's `.venv`; else the selected interpreter, or `python`. expex has
to be installed in that environment. It is not published; install it from source.

## The Diagram view

**expex: Show diagram** (Ctrl+Alt+D), the editor's title bar or context menu, and a
**Diagram** lens open it in an editor tab beside the code. While no tab is open, the
expex icon in the activity bar shows it in the side bar instead.
It shows `expex.tools.diagram(f)` for the typed function or `@expex.struct` method
the cursor is in; on a struct's class, its `__call__`.

- **It follows the cursor.** When the cursor rests in another function for 300 ms
  (`expex.diagram.debounce`), the view draws that one; outside any function, it keeps
  the last one. The pin in the view's title bar keeps the current diagram; picking a
  function from the list at the top, or a **Diagram** lens, pins it too. The pin
  turns back into **Follow the cursor**.
- **The cursor's line lights up its boxes**, and hovering a box lights up its line in
  the editor. Clicking a box opens its source (a call its `def`, an operation the
  line that made it, a loop a line of its body) and opens a call in place.
- **A save redraws it in place**, keeping zoom, pan, depth and the calls you opened.
  When the function cannot be drawn after a save, the view keeps its last diagram
  under the error.
- **Failures are red**: the error, its code (a link to its section of the guide) and
  the line it failed on are shown above the diagram, which stops at the failing call.
- The title bar also has **Fit**, **Go to function** and **Edit graph**; its `...`
  menu, **Restart expex** and **Show log**. Drag to pan, scroll to zoom, and use the
  depth list to open every call one level further. It follows VS Code's theme.
- Sizes are those `expex.tools.diagram` picks without arguments: symbolic where it can,
  the prover's examples for static parameters. A function that cannot be drawn that
  way shows the reason instead.

## Edit graph

**expex: Edit graph** (the view's title bar, the editor's context menu, an **Edit
graph** lens, or the status-bar menu) runs `python -m expex edit FILE:NAME` for the
struct or function the cursor is in and shows its page in a tab beside the editor.
Edits it applies are written to the file, which VS Code reloads; the Diagram view
and the shapes then follow. Closing the tab stops the editor.

## One expex process

The extension keeps one `python -m expex serve` process per interpreter and
workspace folder, and sends it both the shape checks and the diagrams as JSON
lines. JAX is imported once. On a save, only the modules that changed, and the
modules that import them, are imported again, and a function is proved and drawn
again only when its source, or the source of what it uses, changed. A save of
`examples/transformer.py` that changes `Block.__call__` redraws it in the view in
about 0.3 to 0.6 s, most of it in expex drawing it again; a save of another file
that `Block` does not use, in about 0.15 s. A new process for each request takes
about 2 s. The first request after VS Code starts waits about 1 s for the process
to import JAX.

- Requests run one at a time. When you save again before a check has started,
  the older check is dropped.
- A request that takes longer than `expex.timeout` stops the process, and the next
  request starts a new one. **expex: Restart expex** does the same, for
  instance after installing packages.
- If the interpreter's expex has no `serve` (an older version), or with
  `expex.server` off, each request runs `python -m expex shapes` or
  `python -m expex diagram` in a new process.
- Modules are imported again in the same process. Code that keeps a reference to an
  old module or class outside your files still sees the old one: restart the process
  if that matters. A module is imported again when its text changes; one that reads
  a file or the environment when it is imported is not: restart the process for
  that too.

## Install from source

Needs Node.js 18 or later.

```
cd editors/vscode
npm install && npm run compile
```

Then either

- package it and install the package: `npx vsce package` writes `expex-shapes-0.4.1.vsix`;
  in VS Code, run **Extensions: Install from VSIX...** and pick it
  (or `code --install-extension expex-shapes-0.4.1.vsix`); or
- run it without installing: open `editors/vscode` in VS Code and press F5
  (**Run Extension**), which starts an Extension Development Host with it loaded.

## Commands and settings

| Command | |
|---|---|
| **expex: Show diagram** | open the diagram in a tab beside the code, following the cursor |
| **expex: Edit graph** | open the graph editor on the struct or function under the cursor |
| **expex: Check this file** | check the active file now |
| **expex: Toggle shape hints** | turn the inlay hints on or off |
| **expex: Restart expex** | stop the `serve` processes; the next request starts a new one |
| **expex: Show log** | the **expex** output channel |

| Setting | Default | |
|---|---|---|
| `expex.hints.enabled` | `true` | show shapes as inlay hints (hover always shows them) |
| `expex.hints.scope` | `"function"` | inlay hints in the function under the cursor, or `"file"` |
| `expex.codeLens` | `true` | **Diagram** and **Edit graph** above structs and decorated functions |
| `expex.runOnSave` | `true` | check a Python file when it is saved |
| `expex.diagram.debounce` | `300` | milliseconds the cursor rests in another function before the view draws it |
| `expex.diagram.direction` | `auto` | `down` (top to bottom), `right` (left to right), or `auto`: down when the view is taller than wide |
| `expex.server` | `true` | one long-lived `python -m expex serve`; off: one process per request |
| `expex.python` | `""` | interpreter to use, before the Python extension's; empty: the selected virtual environment, else the folder's `.venv` |
| `expex.timeout` | `120` | seconds before a check or a diagram is stopped |

Inlay hints also follow VS Code's own `editor.inlayHints.enabled`.

The output channel **expex** shows each request, how long it took in expex and to
the view, and the errors of requests that failed (for example, expex not
installed in that interpreter).

## Notes

- A check imports the file, as `python -m expex` does, and proves every function in
  it: about 1 s for `examples/transformer.py` the first time in the long-lived
  process. After a save, only the functions whose code or dependencies changed are
  proved again: about 0.5 s when `Block.__call__` changes (it, and the two
  `Transformer` methods that use it), nothing when another file changes.
- Hints move with the lines as you type; they are computed again at the next save.
- The view's page holds up to 12 views: each depth, and what clicks reach from
  them. A click past those shows the nearest depth.
