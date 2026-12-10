"""The command line (`python -m expex [prove] ... [--watch]`, `python -m expex shapes`) and the
pytest plugin (`pytest --expex pkg`)."""

import json
import os
import pathlib
import queue
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

ROOT = pathlib.Path(__file__).parents[2]


def env() -> dict[str, str]:
    path = os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])
    return {**os.environ, "PYTHONPATH": path, "PYTHONUNBUFFERED": "1"}


def write(path: pathlib.Path, src: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(src))


def expex(*args: str, cwd: pathlib.Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "expex", *args], cwd=cwd, env=env(), capture_output=True, text=True, timeout=300
    )


CORE = """\
    import expex
    from expex import f32


    @expex.fn
    def double[T](x: f32[T]) -> f32[T]:
        return x * 2
"""

USER = """\
    import expex
    from expex import f32

    from .core import double


    @expex.fn
    def quad[T](x: f32[T]) -> f32[T]:
        return double(double(x))
"""

OTHER = """\
    import expex
    from expex import f32


    @expex.fn
    def ident[T](x: f32[T]) -> f32[T]:
        return x
"""


@pytest.fixture
def package(tmp_path: pathlib.Path) -> pathlib.Path:
    write(tmp_path / "mypkg" / "__init__.py", "")
    write(tmp_path / "mypkg" / "core.py", CORE)
    write(tmp_path / "mypkg" / "user.py", USER)
    write(tmp_path / "mypkg" / "other.py", OTHER)
    return tmp_path


def test_prove_subcommand_and_the_old_form_agree(package):
    old = expex("mypkg/", cwd=package)
    new = expex("prove", "mypkg/", cwd=package)
    assert old.returncode == new.returncode == 0, old.stderr
    assert old.stdout == new.stdout
    assert "3 functions: 3 proved" in new.stdout


def test_a_folder_that_is_not_a_package_proves_each_file(tmp_path):
    # was: ValueError: Empty module name
    write(tmp_path / "scripts" / "core.py", CORE)
    write(tmp_path / "scripts" / "other.py", OTHER)
    write(tmp_path / "scripts" / "sub" / "other.py", OTHER.replace("ident", "same"))  # a second other.py
    write(tmp_path / "scripts" / "broken.py", "import not_a_module_anywhere\n")
    r = expex("scripts/", cwd=tmp_path)
    assert "3 functions: 3 proved" in r.stdout, r.stdout + r.stderr
    assert "ok    core.double" in r.stdout and "ok    sub_other.same" in r.stdout
    assert re.search(r"error: scripts/broken.py: could not import it: ModuleNotFoundError", r.stdout)
    assert r.returncode == 1  # a file that does not import is an error
    (tmp_path / "scripts" / "broken.py").unlink()
    assert expex("scripts", cwd=tmp_path).returncode == 0


def test_help_lists_the_subcommands(tmp_path):
    r = expex("--help", cwd=tmp_path)
    assert r.returncode == 0
    assert "--watch" in r.stdout and "shapes FILE [--json]" in r.stdout


class Watch:
    """`python -m expex prove pkg/ --watch` in a subprocess, read line by line."""

    def __init__(self, cwd: pathlib.Path, *args: str) -> None:
        cmd = [sys.executable, "-m", "expex", "prove", *args, "--watch", "--poll", "--interval", "0.05"]
        self.p = subprocess.Popen(
            cmd, cwd=cwd, env=env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        self.lines: "queue.Queue[str]" = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.p.stdout is not None
        for line in self.p.stdout:
            self.lines.put(line)

    def until(self, prefix: str, timeout: float = 120) -> str:
        """The output up to and including the first line starting with ``prefix``."""
        out: list[str] = []
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                line = self.lines.get(timeout=0.2)
            except queue.Empty:
                if self.p.poll() is not None and self.lines.empty():
                    break
                continue
            out.append(line)
            if line.startswith(prefix):
                return "".join(out)
        self.p.kill()
        raise AssertionError(f"no line starting with {prefix!r} within {timeout} s:\n{''.join(out)}")

    def stop(self) -> tuple[int, str]:
        self.p.send_signal(signal.SIGINT)
        code = self.p.wait(timeout=30)
        rest = []
        while not self.lines.empty():
            rest.append(self.lines.get())
        return code, "".join(rest)


def edit(path: pathlib.Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    time.sleep(0.05)  # a new modification time, even on coarse clocks
    path.write_text(text.replace(old, new))


def test_watch_reproves_what_changed(package):
    w = Watch(package, "mypkg/")
    try:
        first = w.until("watching")
        assert "3 functions: 3 proved" in first
        assert "watching 4 files for changes" in first

        # break `double`: it and `quad`, which imports it, fail; `other` is not re-proved
        edit(package / "mypkg" / "core.py", "return x * 2", "return x[1:] * 2")
        out = w.until("[")
        assert "FAIL  mypkg.core.double" in out
        assert "axis 0 of `return` should be T, but is T - 1." in out
        assert "FAIL  mypkg.user.quad" in out
        assert "mypkg.other" not in out
        assert out.splitlines()[-1].endswith("2 failing")
        assert "mypkg.core: 2 re-proved in" in out

        # a change that keeps it broken in the same way prints only the summary
        edit(package / "mypkg" / "core.py", "return x[1:] * 2", "return x[1:] * 3")
        out = w.until("[")
        assert "FAIL" not in out and out.count("\n") == 1 and "2 failing" in out

        # fix it
        edit(package / "mypkg" / "core.py", "return x[1:] * 3", "return x * 2")
        out = w.until("[")
        assert "fixed mypkg.core.double" in out and "fixed mypkg.user.quad" in out
        assert out.splitlines()[-1].endswith("all clear: 3 functions")

        # a syntax error is reported, and so is its fix; a new module is picked up
        edit(package / "mypkg" / "other.py", "return x", "return x +")
        out = w.until("[")
        assert "ERR   mypkg.other (import)" in out and "SyntaxError" in out and "1 failing" in out
        edit(package / "mypkg" / "other.py", "return x +", "return x")
        out = w.until("[")
        assert "fixed mypkg.other (import)" in out and "all clear: 3 functions" in out
        write(package / "mypkg" / "extra.py", OTHER.replace("ident", "extra").replace("return x", "return x[:-1]"))
        out = w.until("[")
        assert "FAIL  mypkg.extra.extra" in out and "1 failing" in out
    finally:
        code, rest = w.stop()
    assert code == 0
    assert "Traceback" not in rest


def test_watch_survives_a_broken_start(tmp_path):
    write(tmp_path / "single.py", OTHER.replace("return x", "return x +"))
    w = Watch(tmp_path, "single.py")
    try:
        first = w.until("watching")
        assert "ERR   single.py (import)" in first and "SyntaxError" in first
        edit(tmp_path / "single.py", "return x +", "return x")
        out = w.until("[")
        assert "fixed single.py (import)" in out and out.splitlines()[-1].endswith("all clear: 1 function")
    finally:
        code, _ = w.stop()
    assert code == 0


SAMPLE = """\
    import jax.numpy as jnp

    import expex
    from expex import f32


    @expex.fn
    def attend[B, T, D](q: f32[B, T, D], k: f32[B, T, D]) -> f32[B, T, T]:
        scores = q @ k.swapaxes(-1, -2)
        top, idx = scores.max(-1), scores.argmax(-1)
        return scores - top[..., None]


    @expex.fn
    def shift[T, D](x: f32[T, D]) -> f32[T, D]:
        y = x[1:]
        return y


    print("the module's own output goes to stderr")
"""


def test_shapes_json(tmp_path):
    write(tmp_path / "shapes_sample.py", SAMPLE)
    r = expex("shapes", "shapes_sample.py", "--json", cwd=tmp_path)
    assert r.returncode == 1, r.stderr  # there is an error
    assert "the module's own output" in r.stderr
    file = str((tmp_path / "shapes_sample.py").resolve())

    def hint(line: int, column: int, end_column: int, text: str) -> dict:
        return {"file": file, "line": line, "column": column, "end_column": end_column, "text": text}

    assert json.loads(r.stdout) == {
        "hints": [
            hint(9, 4, 10, "f32[B, T, T]"),  # scores
            hint(10, 4, 7, "f32[B, T]"),  # top
            hint(10, 9, 12, "i32[B, T]"),  # idx
            hint(11, 11, 34, "-> f32[B, T, T]"),  # the returned expression
            hint(16, 4, 5, "f32[T - 1, D]"),  # up to the error, too
            hint(17, 11, 12, "-> f32[T - 1, D]"),
        ],
        "diagnostics": [
            {
                "file": file,
                "line": 17,
                "column": 4,
                "end_column": 12,
                "severity": "error",
                "message": "shapes_sample.shift: failed\n"
                "shift(): the return value does not match its annotation.\n"
                "\n"
                "    declared  -> f32[T, D]\n"
                "    returned     f32[T - 1, D]\n"
                "\n"
                "    axis 0 of `return` should be T, but is T - 1.\n"
                "confirmed at sizes D=2, T=3.",
                "code": "EX102",
                "href": "https://github.com/davidesartor/expex/blob/main/docs/errors.md#ex102",
            }
        ],
    }


def test_shapes_text_and_errors(tmp_path):
    write(tmp_path / "shapes_text.py", SAMPLE)
    r = expex("shapes", "shapes_text.py", cwd=tmp_path)
    assert r.returncode == 1
    assert re.search(r"\n    9 \|     scores = q @ k.swapaxes\(-1, -2\) +# scores: f32\[B, T, T\]\n", r.stdout)
    assert "top: f32[B, T], idx: i32[B, T]" in r.stdout
    assert "shapes_text.py:17: shapes_text.shift: failed" in r.stdout

    # an error inside the body is reported on its line; a syntax error on its own
    write(tmp_path / "shapes_call.py", SAMPLE.replace("y = x[1:]", "y = attend(x, x)[0]"))
    r = expex("shapes", "shapes_call.py", "--json", cwd=tmp_path)
    (d,) = json.loads(r.stdout)["diagnostics"]
    assert d["line"] == 16 and "argument `q` does not match" in d["message"]
    write(tmp_path / "shapes_bad.py", "def f(:\n    pass\n")
    r = expex("shapes", "shapes_bad.py", "--json", cwd=tmp_path)
    (d,) = json.loads(r.stdout)["diagnostics"]
    assert (d["line"], d["severity"]) == (1, "error") and d["message"].startswith("SyntaxError")


def test_docs_page_shows_real_output(tmp_path):
    """The `shapes` example on docs/tools.md is what the command prints."""
    blocks = re.findall(r"```(\w*)\n(.*?)```", (ROOT / "docs" / "tools.md").read_text(), flags=re.S)
    (src,) = [b for lang, b in blocks if lang == "python"]
    (text,) = [b for _, b in blocks if b.startswith("attention[B, T, D]")]
    (data,) = [b for _, b in blocks if b.startswith('{"hints"')]
    (tmp_path / "model.py").write_text(src)
    r = expex("shapes", "model.py", cwd=tmp_path)
    assert r.stdout == text
    r = expex("shapes", "model.py", "--json", cwd=tmp_path)
    assert r.stdout.replace(str((tmp_path / "model.py").resolve()), "/path/to/model.py") == data


# The pytest plugin, and the same module proved from the command line.

MODULE = textwrap.dedent(
    """
    import jax.numpy as jnp
    from expex import fn, f32

    @fn
    def good[B, T](x: f32[B, T]) -> f32[T, B]:
        return x.T

    @fn
    def bad[B, T](x: f32[B, T]) -> f32[B, T]:
        return x[:, 1:]

    @fn
    def needs_example[B](x: f32[B], mode: str) -> f32[B]:
        return x if mode == "a" else -x

    @fn(in_prover=False)
    def opted_out[B](x: f32[B]) -> f32[B]:
        return x[1:]
    """
)


def test_plugin(pytester):
    pytester.makepyfile(shapes_mod=MODULE)
    pytester.syspathinsert()
    result = pytester.runpytest("--expex", "shapes_mod", "-rs")
    result.assert_outcomes(passed=1, failed=1, skipped=1)
    result.stdout.fnmatch_lines(
        [
            "*returned     f32?B, T - 1?*",
            "*Static parameter `mode` has no default*",
        ]
    )


def test_plugin_ini_and_off_by_default(pytester):
    pytester.makepyfile(shapes_mod=MODULE, test_x="def test_x(): pass")
    pytester.syspathinsert()
    pytester.runpytest().assert_outcomes(passed=1)
    pytester.makeini("[pytest]\nexpex = shapes_mod\n")
    pytester.runpytest().assert_outcomes(passed=2, failed=1, skipped=1)


def test_cli_proves_a_module_by_name(tmp_path):
    (tmp_path / "shapes_cli.py").write_text(MODULE)
    r = subprocess.run(
        [sys.executable, "-m", "expex", "shapes_cli"],
        cwd=tmp_path, capture_output=True, text=True,
    )  # fmt: skip
    assert r.returncode == 1
    assert "ok    shapes_cli.good" in r.stdout
    assert "FAIL  shapes_cli.bad" in r.stdout
    assert "skip  shapes_cli.needs_example" in r.stdout
    assert "opted_out" not in r.stdout
    assert "3 functions: 1 proved, 1 unchecked, 1 failed" in r.stdout


# `python -m expex diagram FILE:QUALNAME --json` and `python -m expex serve`, for editors.

DIAGRAM = """\
    import jax
    import expex
    from expex import f32


    @expex.struct
    class MLP[D, F]:
        w1: f32[D, F]
        w2: f32[F, D]

        def __call__(self, x: f32[D]) -> f32[D]:
            h = jax.nn.gelu(x @ self.w1)
            return h @ self.w2


    @expex.struct
    class Probe[D, F]:
        mlp: MLP[D, F]
        w: f32[D]

        def __call__[B](self, x: f32[B, D]) -> f32[B]:
            y = self.mlp(x)
            return y @ self.w


    def plain(x):
        return x
"""


def diagram(cwd: pathlib.Path, target: str) -> tuple[int, dict]:
    r = expex("diagram", target, "--json", cwd=cwd)
    return r.returncode, json.loads(r.stdout)


def test_diagram_json(tmp_path):
    write(tmp_path / "dmodel.py", DIAGRAM)
    file = str((tmp_path / "dmodel.py").resolve())
    code, d = diagram(tmp_path, "dmodel.py:Probe")  # a struct: its __call__
    assert code == 0
    assert set(d) == {"file", "qualname", "name", "line", "status", "svg", "html", "sources", "error", "reason"}
    assert (d["file"], d["qualname"], d["name"], d["line"]) == (file, "Probe.__call__", "Probe.__call__", 21)
    assert (d["status"], d["error"], d["reason"]) == ("proved", None, None)
    assert d["svg"].startswith("<svg") and 'class="expex-diagram"' in d["svg"]
    assert d["html"].startswith("<!doctype html>") and "Probe.__call__" in d["html"]
    # the source map: every node drawn has a line; a call is its def, an operation the line that made it
    ids = set(re.findall(r'<g class="nd[^"]*" data-id="(\w+)"', d["svg"]))
    assert ids and ids <= set(d["sources"])
    lines = {i: d["sources"][i]["line"] for i in ids}
    assert all(d["sources"][i]["file"] == file for i in ids)
    calls = re.findall(r'data-id="(b\d+)"', d["svg"])
    assert [lines[c] for c in calls] == [11]  # MLP.__call__
    assert 23 in lines.values()  # `y @ self.w`: the matmul
    assert lines["n0"] == 21  # the input x: the def

    # FILE:LINE is the function the line is in; the same diagram
    assert diagram(tmp_path, "dmodel.py:23")[1]["qualname"] == "Probe.__call__"
    assert diagram(tmp_path, "dmodel.py:6")[1]["qualname"] == "MLP.__call__"  # the decorator of a struct
    r = expex("diagram", "dmodel.py:MLP.__call__", "-o", "mlp.svg", cwd=tmp_path)
    assert r.returncode == 0 and (tmp_path / "mlp.svg").read_text().startswith("<svg")


def test_diagram_error_and_reasons(tmp_path):
    write(tmp_path / "dbad.py", DIAGRAM.replace("y = self.mlp(x)", "y = self.mlp(x[:, 1:])"))
    file = str((tmp_path / "dbad.py").resolve())
    code, d = diagram(tmp_path, "dbad.py:Probe.__call__")
    assert code == 1
    assert d["status"] == "failed" and d["svg"] is not None  # drawn up to the failing call
    e = d["error"]
    assert e["code"] == "EX101" and e["href"].endswith("errors.md#ex101")
    assert "MLP.__call__(): argument `x` does not match its annotation" in e["message"]
    assert "see https://" not in e["message"]  # the link is in href
    # the failing call, in red, and the path into it; where in Probe.__call__ it failed
    assert e["node"] in d["sources"] and e["node"] in d["svg"]
    assert re.search(rf'data-id="{e["node"]}"[^>]*>\s*<rect class="f-errf k-err"', d["svg"])
    assert e["path"] and all(p in d["sources"] for p in e["path"])
    assert e["line"] == 22 and d["sources"][e["node"]] == {"file": file, "line": 11}
    assert '"error": {' in d["html"]  # the page shows the error too

    # an error that is not a ShapeError, in the function itself: its node is the function's own
    write(tmp_path / "dpool.py", "import jax\nimport expex\nfrom expex import f32\n\n\n@expex.fn\n"
          "def pool[T, D](x: f32[T, D]) -> f32[D]:\n    w = jax.nn.softmax(x.sum(-1))\n    return w @ x[1:]\n")
    code, d = diagram(tmp_path, "dpool.py:pool")
    assert code == 1 and d["error"]["code"] == "EX704" and d["svg"] is not None
    assert "✗ TypeError" in d["svg"] and d["error"]["line"] == 9 and d["sources"][d["error"]["node"]]["line"] == 9
    assert d["error"]["path"]  # the input feeds it

    # no diagram: the reason
    for target, reason in [("dmodel.py:plain", "not a typed function"), ("dmodel.py:2", "not in a function"),
                           ("dmodel.py:Nope", "`Nope` is not defined"), ("missing.py:f", "cannot read")]:
        write(tmp_path / "dmodel.py", DIAGRAM)
        code, d = diagram(tmp_path, target)
        assert code == 1 and d["svg"] is None and reason in d["reason"], (target, d["reason"])
    write(tmp_path / "dsyntax.py", "def f(:\n")
    code, d = diagram(tmp_path, "dsyntax.py:f")
    assert d["svg"] is None and d["error"]["kind"] == "SyntaxError" and d["error"]["line"] == 1


def test_serve(tmp_path):
    """One process answers shapes and diagram requests in JSON lines, and re-imports a changed file."""
    write(tmp_path / "smodel.py", DIAGRAM + "\n    print('the module prints')\n")
    file = str((tmp_path / "smodel.py").resolve())
    p = subprocess.Popen([sys.executable, "-m", "expex", "serve"], cwd=tmp_path, env=env(), text=True,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)  # fmt: skip
    assert p.stdin is not None and p.stdout is not None

    def ask(**req: object) -> dict:
        p.stdin.write(json.dumps(req) + "\n")
        p.stdin.flush()
        return json.loads(p.stdout.readline())

    try:
        assert json.loads(p.stdout.readline())["ready"] is True
        a = ask(id=1, command="diagram", target=f"{file}:Probe")
        assert a["id"] == 1 and a["result"]["status"] == "proved" and a["seconds"] >= 0, a["result"]["reason"]
        a = ask(id=2, command="shapes", file=file)
        assert a["id"] == 2 and a["result"]["diagnostics"] == [] and a["result"]["hints"]
        assert a["reloaded"] == 0
        # a save that breaks it: the module is imported again
        edit(tmp_path / "smodel.py", "y = self.mlp(x)", "y = self.mlp(x[:, 1:])")
        a = ask(id=3, command="diagram", target=f"{file}:22")
        assert a["reloaded"] >= 1 and a["result"]["error"]["code"] == "EX101"
        a = ask(id=4, command="shapes", file=file)
        assert a["reloaded"] == 0 and a["result"]["diagnostics"][0]["code"] == "EX101"
        assert a["cached"] >= 1  # MLP.__call__ did not change: not proved again
        # the page's data, for an editor that updates the page in place
        a = ask(id=6, command="diagram", target=f"{file}:MLP", page=True)
        assert a["result"]["page"]["depths"] and a["result"]["page"]["svgs"] and a["cached"] == 1
        assert ask(id=5, command="nope")["error"] == "unknown command 'nope'"
    finally:
        p.stdin.close()
        assert p.wait(timeout=60) == 0
    assert "the module prints" in p.stderr.read()  # not on the protocol's stdout


REIMPORT = {
    "__init__.py": "",
    "core.py": "import expex\nfrom expex import f32\n\nN = 1\n\n\n@expex.fn\ndef double[T](x: f32[T]) -> f32[T]:\n"
               "    return x * 2\n",
    "user.py": "import expex\nfrom expex import f32\n\nfrom .core import N, double\n\n\n@expex.fn\n"
               "def quad[T](x: f32[T]) -> f32[T]:\n    return double(double(x))\n",
    "other.py": "import expex\nfrom expex import f32\n\n\n@expex.fn\ndef ident[T](x: f32[T]) -> f32[T]:\n    return x\n",
}


def test_serve_reimports_only_what_changed(tmp_path, monkeypatch):
    """A change re-imports the changed module and those that import it; the others keep their identity.
    The cache's keys change for the functions that use the changed code, and only for them."""
    import importlib

    from expex.dev.cli.serve import Cache, Modules

    for name, src in REIMPORT.items():
        write(tmp_path / "reimp" / name, src)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        core, user, other = (importlib.import_module(f"reimp.{m}") for m in ("core", "user", "other"))
        modules = Modules()
        modules.record()
        assert {"reimp", "reimp.core", "reimp.user", "reimp.other"} <= set(modules.seen)
        cache = Cache(modules)
        keys = {f: cache.prints.of(getattr(m, f)) for m, f in ((core, "double"), (user, "quad"), (other, "ident"))}
        assert all(keys.values())

        # saved without a change: nothing is imported again
        os.utime(tmp_path / "reimp" / "other.py", ns=(time.time_ns() + 10**9,) * 2)
        assert modules.refresh() == []

        edit(tmp_path / "reimp" / "core.py", "return x * 2", "return x * 3")
        os.utime(tmp_path / "reimp" / "core.py", ns=(time.time_ns() + 2 * 10**9,) * 2)
        assert modules.refresh() == ["reimp.core", "reimp.user"]  # the change and what imports it
        assert sys.modules["reimp.other"] is other and "reimp.core" not in sys.modules
        user2 = importlib.import_module("reimp.user")
        assert user2 is not user and user2.double is not user.double  # the dependent: reloaded, on the new core
        assert sys.modules["reimp.core"] is not core
        assert importlib.import_module("reimp.other") is other  # unchanged: the same module object
        modules.record()

        now = {f: cache.prints.of(getattr(sys.modules[m], f))
               for m, f in (("reimp.core", "double"), ("reimp.user", "quad"), ("reimp.other", "ident"))}  # fmt: skip
        assert now["double"] != keys["double"] and now["quad"] != keys["quad"]  # quad calls double
        assert now["ident"] == keys["ident"]
    finally:
        for name in [n for n in sys.modules if n == "reimp" or n.startswith("reimp.")]:
            del sys.modules[name]
