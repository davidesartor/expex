"""The layers of ``src/expex`` and what each may import, read from the source (``ast``, nothing imported).

::

    expex/__init__.py, types.py, random.py, __main__.py   the public API: re-exports only
    dev/       editor and command-line integration   may import every layer
    porting/   from plain JAX code to expex          core, lowering, state, tools
    tools/     looking at programs                   core, lowering, state
    state/     data in and out                       core
    lowering/  how it runs fast                      core
    core/      what a program means                  the lowering registry only

The core asks the lowering registry (``expex.lowering``, ``lowering/__init__.py``)
whether a pass is on where it could act (``lowering.settings``, ``lowering.fired``);
it imports no module inside ``lowering/``. Every import counts, those inside functions too. Where the core's
objects are shown by a tool (a struct's ``repr``, a ``ShapeError``'s diagram),
the core calls ``core/show.py``, which ``expex.tools`` fills in: it does not import
the tool.
"""

import ast
import pathlib

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
PACKAGE = SRC / "expex"

LAYERS = ("core", "lowering", "state", "tools", "porting", "dev")
#: The top-level modules outside every layer: the public API and ``python -m expex``.
API = {"expex", "expex.types", "expex.random", "expex.__main__"}

#: layer -> the layers it may import from (its own included).
ALLOWED = {
    "core": {"core"},
    "lowering": {"core", "lowering"},
    "state": {"core", "state"},
    "tools": {"core", "lowering", "state", "tools"},
    "porting": {"core", "lowering", "state", "tools", "porting"},
    "dev": {"core", "lowering", "state", "tools", "porting", "dev", "api"},
    "api": {"core", "lowering", "state", "tools", "porting", "dev", "api"},
}
#: The one module of another layer the core may import: the lowering registry (the package
#: itself, ``lowering/__init__.py``; not a pass, not ``lowering.tune``).
CORE_MAY_IMPORT = {"expex.lowering"}

#: Imports kept against the rules: (importing module, imported module) -> why. None.
EXCEPTIONS: dict[tuple[str, str], str] = {}


def module_name(path: pathlib.Path) -> str:
    parts = path.relative_to(SRC).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


MODULES = {module_name(p): p for p in sorted(PACKAGE.rglob("*.py"))}


def layer(module: str) -> str | None:
    if module in API:
        return "api"
    parts = module.split(".")
    return parts[1] if len(parts) > 1 and parts[1] in LAYERS else None


def imports(module: str) -> list[tuple[int, str]]:
    """Every expex module ``module`` imports, at any depth of its code: (line, module)."""
    path = MODULES[module]
    package = module if path.name == "__init__.py" else module.rsplit(".", 1)[0]
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found += [(node.lineno, a.name) for a in node.names if a.name.split(".")[0] == "expex"]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - node.level + 1]
                target = ".".join(base + ([node.module] if node.module else []))
            else:
                target = node.module or ""
            if target.split(".")[0] != "expex":
                continue
            for a in node.names:  # `from x import submodule` imports the submodule
                found.append((node.lineno, f"{target}.{a.name}" if f"{target}.{a.name}" in MODULES else target))
    return found


def test_every_module_is_in_a_layer():
    assert [m for m in MODULES if layer(m) is None] == []


def test_each_layer_imports_only_the_layers_below_it():
    broken = []
    for module in MODULES:
        mine = layer(module)
        assert mine is not None
        for line, target in imports(module):
            theirs = layer(target)
            if theirs in ALLOWED[mine] or (mine == "core" and target in CORE_MAY_IMPORT):
                continue
            if (module, target) in EXCEPTIONS:
                continue
            broken.append(f"{MODULES[module].relative_to(SRC)}:{line}: {module} ({mine}) imports {target} ({theirs})")
    assert broken == [], "\n".join(broken)


def test_exceptions_are_still_needed():
    used = {(m, t) for m in MODULES for _, t in imports(m)}
    assert [e for e in EXCEPTIONS if e not in used] == []


def test_the_public_api_only_reexports():
    for module in ("expex", "expex.types", "expex.random"):
        tree = ast.parse(MODULES[module].read_text(encoding="utf-8"))
        defined = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        assert defined == [], f"{module} defines {defined}: it should re-export them from a layer"
