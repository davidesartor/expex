"""Static checkers accept annotated code, and still catch real mistakes."""

import pathlib
import re
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).parents[2]
USAGE = pathlib.Path(__file__).parent / "usage.py"
EXPECTED = {i for i, line in enumerate(USAGE.read_text().splitlines(), 1) if "# E:" in line}


def error_lines(output: str) -> set[int]:
    return {
        int(m.group(1))
        for line in output.splitlines()
        if "error" in line.lower() and (m := re.search(r"usage\.py:(\d+)", line))
    }


def test_pyright():
    exe = shutil.which("pyright")
    if exe is None:
        pytest.skip("pyright not installed")
    r = subprocess.run([exe, "--pythonpath", sys.executable, str(USAGE)], capture_output=True, text=True, cwd=ROOT)
    assert error_lines(r.stdout) == EXPECTED, r.stdout


def test_mypy():
    pytest.importorskip("mypy")
    r = subprocess.run([sys.executable, "-m", "mypy", "--no-incremental", str(USAGE)], capture_output=True, text=True, cwd=ROOT)
    assert error_lines(r.stdout) == EXPECTED, r.stdout


def test_pyrefly():
    pytest.importorskip("pyrefly")
    cmd = [sys.executable, "-m", "pyrefly", "check", "--output-format", "min-text"]
    cmd += ["--python-interpreter-path", sys.executable, "--search-path", "src"]
    r = subprocess.run([*cmd, str(USAGE)], capture_output=True, text=True, cwd=ROOT)
    assert error_lines(r.stdout + r.stderr) == EXPECTED, r.stdout + r.stderr
