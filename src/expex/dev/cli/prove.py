"""``expex FILE_OR_MODULE ...``: prove every ``@fn`` of the targets."""

import os
import sys

import jax

from ...tools.prove import ERROR, FAILED, Report, format_reports, prove
from ..loading import import_folder, import_target


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="expex", description="Prove the shape annotations of every @fn in a package."
    )
    ap.add_argument(
        "targets", nargs="+", help="module/package names, or paths to .py files or package folders"
    )
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--x64", action="store_true", help="enable 64-bit floats before importing")
    args = ap.parse_args(argv)
    if args.x64:
        jax.config.update("jax_enable_x64", True)
    reports: list[Report] = []
    sys.path.insert(0, os.getcwd())
    failed: list[str] = []
    for t in args.targets:
        if os.path.isdir(t) and not os.path.exists(os.path.join(t, "__init__.py")):
            for path, m in import_folder(t):  # not a package: each file in it
                if isinstance(m, BaseException):
                    failed.append(f"{path}: could not import it: {type(m).__name__}: {m}")
                else:
                    reports += prove(m)
            continue
        reports += prove(import_target(t))
    print(format_reports(reports, args.verbose))
    for line in failed:
        print(f"error: {line}")
    return 1 if failed or any(r.status in (FAILED, ERROR) for r in reports) else 0
