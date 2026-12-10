"""``python -m expex edit FILE:TARGET``: the local HTTP server and the command line."""

import json
import re
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from .page import page_html
from .session import Session
from .source import Refused


def serve(session: Session, port: int = 0, open_browser: bool = True) -> Any:
    """Serve the page and its API on localhost; returns the server (``.server_address``, ``.shutdown()``)."""
    import http.server

    page = page_html().encode()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # quiet
            pass

        def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page moved on (a drag ended before its check came back)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj, default=str).encode())

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                return self._send(200, page, "text/html; charset=utf-8")
            if self.path.startswith("/api/state"):
                from urllib.parse import parse_qs, urlparse

                q = parse_qs(urlparse(self.path).query)
                try:
                    return self._json(session.state(q.get("target", [None])[0], q.get("flow", [None])[0]))
                except Refused as r:
                    return self._json(dict(fatal=str(r)), 400)
                except Exception as e:
                    return self._json(dict(fatal=f"{type(e).__name__}: {e}", trace=traceback.format_exc()), 500)
            self._send(404, b"{}")

        def do_POST(self) -> None:
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
                return self._json(dict(ok=False, reason="cross-origin request refused"), 403)
            n = int(self.headers.get("Content-Length") or 0)
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json(dict(ok=False, reason="bad request"), 400)
            try:
                if self.path == "/api/check":
                    return self._json(session.check(req))
                if self.path == "/api/propose":
                    op = req.pop("op")
                    return self._json(session.propose(op, **req).json())
                if self.path == "/api/apply":
                    return self._json(session.apply(req["token"]))
                if self.path == "/api/undo":
                    return self._json(session.undo())
                if self.path == "/api/redo":
                    return self._json(session.redo())
            except Refused as r:
                return self._json(dict(ok=False, reason=str(r)))
            except Exception as e:
                return self._json(dict(ok=False, reason=f"internal error: {type(e).__name__}: {e}", trace=traceback.format_exc()), 500)
            self._send(404, b"{}")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if open_browser:
        import webbrowser

        webbrowser.open(f"http://127.0.0.1:{server.server_address[1]}/")
    return server


USAGE = """\
usage: python -m expex edit FILE:TARGET [SIZE=N ...] [--port N] [--no-browser]

  Opens a graph editor for TARGET (a struct, for its __call__, or an @fn function) in FILE.
  Every edit is an edit of FILE's source, shown as a diff and checked with expex.tools.prove
  before it is written. SIZE=N sets the sizes the live checks use (default: those the file
  builds its models with). Experimental.
"""


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE, end="")
        return 0 if argv else 2
    port, browser, sizes, spec = 0, True, {}, None
    it = iter(argv)
    for a in it:
        if a == "--no-browser":
            browser = False
        elif a == "--port":
            port = int(next(it))
        elif re.fullmatch(r"\w+=\d+", a):
            k, x = a.split("=")
            sizes[k] = int(x)
        elif spec is None:
            spec = a
        else:
            print(f"unexpected argument {a!r}\n{USAGE}", end="", file=sys.stderr)
            return 2
    if spec is None or ":" not in spec:
        print(f"expected FILE:TARGET, e.g. model.py:Block\n{USAGE}", end="", file=sys.stderr)
        return 2
    file, target = spec.rsplit(":", 1)
    if not Path(file).is_file():
        print(f"no such file: {file}", file=sys.stderr)
        return 2
    try:
        session = Session(file, target, sizes)
    except Refused as r:
        print(f"expex edit: {r}", file=sys.stderr)
        return 1
    server = serve(session, port, browser)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"expex edit: {file}:{target} at {url}  (Ctrl-C to stop)", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.shutdown()
    return 0
