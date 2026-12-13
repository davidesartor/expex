"""``pytest --expex mypkg``: check every annotated function of a package during the tests."""

from __future__ import annotations

from typing import Any


def pytest_addoption(parser: Any) -> None:
    parser.getgroup("expex").addoption(
        "--expex",
        action="append",
        default=[],
        metavar="PACKAGE",
        help="check the annotations of every function in PACKAGE on each call (repeatable)",
    )


def pytest_configure(config: Any) -> None:
    packages = config.getoption("expex", default=[])
    if packages:
        from ._hook import install_import_hook

        install_import_hook(*packages)
