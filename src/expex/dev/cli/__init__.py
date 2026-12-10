"""The command line: ``python -m expex``."""

import sys

USAGE = """\
usage: python -m expex [prove] TARGET [TARGET ...] [-v] [--x64] [--watch]
       python -m expex shapes FILE [--json] [--x64]
       python -m expex diagram FILE:QUALNAME|FILE:LINE [--json] [--depth N] [-o out.svg|.html]
       python -m expex serve [--x64]
       python -m expex migrate jaxtyping PATH [PATH ...] [--write] [--float f32]
       python -m expex edit FILE:TARGET [SIZE=N ...] [--port N] [--no-browser]

  prove    prove the shape annotations of every @fn in modules, packages or files
           (the default); --watch keeps proving the files that change
  shapes   the shape of every assignment and return of each typed function in FILE,
           and its shape errors and proof failures (--json: for editors)
  diagram  the diagram of one function or struct method (a struct: its __call__), its
           failure in red, and each node's source line (--json: for editors)
  serve    answer `shapes` and `diagram` requests as JSON lines on stdin/stdout, in one
           long-lived process (for editors)
  migrate  rewrite jaxtyping annotations in expex's style: prints a diff, --write applies it
  edit     a local page editing TARGET's graph; each edit is a source edit, shown as a diff and
           proved before it is written (experimental)
"""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE, end="")
        return 0 if argv else 2
    if argv[0] == "shapes":
        from .shapes import main as shapes_main

        return shapes_main(argv[1:])
    if argv[0] == "diagram":
        from .diagram import main as diagram_main

        return diagram_main(argv[1:])
    if argv[0] == "serve":
        from .serve import main as serve_main

        return serve_main(argv[1:])
    if argv[0] == "migrate":
        from ...porting.migrate import main as migrate_main

        return migrate_main(argv[1:])
    if argv[0] == "edit":
        from ..edit import main as edit_main

        return edit_main(argv[1:])
    if argv[0] == "prove":
        argv = argv[1:]
    if "-h" in argv or "--help" in argv:
        print(USAGE, end="")
        return 0
    if "--watch" in argv:
        from .watch import main as watch_main

        return watch_main([a for a in argv if a != "--watch"])
    from .prove import main as prove_main

    return prove_main(argv)
