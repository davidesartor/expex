"""The code in README.md and docs/guide.md runs, and the errors shown there are the real ones."""

import pathlib
import re

import jax.numpy as jnp
import pytest

import expex

ROOT = pathlib.Path(__file__).parents[1]


def blocks(name: str, lang: str = "python") -> list[str]:
    """The fenced blocks of one language (`""` for unmarked blocks)."""
    out, current, inside = [], [], None
    for line in (ROOT / name).read_text().splitlines():
        if line.startswith("```"):
            if inside is None:
                inside, current = line[3:].strip(), []
            else:
                if inside == lang:
                    out.append("\n".join(current) + "\n")
                inside = None
        elif inside is not None:
            current.append(line)
    return out


@pytest.mark.parametrize("name", ["README.md", "docs/guide.md"])
def test_code_runs(name):
    ns: dict = {"__name__": "docs"}
    for code in blocks(name):
        if "install_import_hook" in code:
            continue
        exec(compile(code, name, "exec"), ns)


def shown(text: str) -> str:
    """An error as the docs show it: the location is the docs' example file."""
    return re.sub(r"(called at |defined at |in \w+\(\) \()[^)\n]*?:\d+", r"\1FILE", text.strip())


def test_readme_errors_are_real():
    ns: dict = {"__name__": "docs"}
    code = blocks("README.md")
    exec(code[0], ns)
    exec(code[1], ns)
    shown_errors = [shown(b) for b in blocks("README.md", "") if "Error" in b]
    with pytest.raises(expex.ShapeError) as e1:
        ns["attend"](jnp.ones((3, 4)), jnp.ones((5, 6)), jnp.ones((5, 6)), 2)
    with pytest.raises(TypeError) as e2:
        ns["project"](jnp.ones((2, 3)), jnp.ones((3, 4)))
    note = next(n for n in e2.value.__notes__ if n.startswith("in "))
    assert shown_errors == [
        shown(f"ShapeError: {e1.value}"),
        shown(f"TypeError: {str(e2.value).splitlines()[0]}\n{note}"),
    ]


def test_future_annotations(tmp_path, monkeypatch):
    (tmp_path / "futmod.py").write_text(
        "from __future__ import annotations\n"
        "import expex\nfrom expex import f32\n"
        "@expex.fn\ndef f[T](x: f32[T]) -> f32[T + 1]:\n    return x\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import futmod

    with pytest.raises(expex.ShapeError, match="T \\+ 1"):
        futmod.f(jnp.ones(2))
