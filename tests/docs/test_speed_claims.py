"""Every speed in the README's table of ports is a number in benchmarks/results/."""

import pathlib
import re

ROOT = pathlib.Path(__file__).parents[2]
SPEEDUP = re.compile(r"(?<![\w.])\d+\.\d+x(?!\w)")


def test_the_readme_speeds_are_measured_ones():
    measured = set()
    for report in (ROOT / "benchmarks/results").glob("*.md"):
        measured.update(SPEEDUP.findall(report.read_text()))
    rows = [
        r
        for r in (ROOT / "README.md").read_text().splitlines()
        if r.startswith("| [") and "(examples/" in r
    ]
    assert len(rows) >= 8
    quoted = {
        s for r in rows for s in SPEEDUP.findall(r.rstrip("| ").rsplit("|", 1)[-1])
    }
    assert len(quoted) >= 20
    assert (
        quoted <= measured
    ), f"not in benchmarks/results/*.md: {sorted(quoted - measured)}"
