"""The loopback server core every stel-served page shares (ADR-0031, ADR-0076).

`stel concept-cloud --serve` and `stel docs serve` both put a page in a
browser from a process that is itself the operator. This module is the one
place that boundary is enforced, so a second server cannot be hardened less
than the first.

**The process is the operator.** Identity is the stdio model: whoever started
the command is the principal. That is why the bind address is `LOOPBACK_HOST`
and is not a parameter of anything here -- a `--host` would turn a tool whose
every caller is the operator into one answering for an identity it cannot
establish (the inversion `serve_network` refuses, issue #392). On top of the
bind:

- the `Host` header must name loopback (the DNS-rebinding defense: a page on
  an attacker's domain that resolves to 127.0.0.1 reaches this socket, but its
  requests carry that domain as `Host`);
- a cross-origin `Origin` is refused;
- a data endpoint can additionally require `Sec-Fetch-Site: same-origin`
  (`require_same_origin_fetch`);
- no CORS header is ever emitted, and every reply is `no-store` and `nosniff`;
- files are served only by `StaticTree`, which answers a file inside one
  directory and refuses a directory, a link and anything outside it.
"""
from __future__ import annotations

import json
import logging
import mimetypes
import os
from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import ParseResult, unquote, urlparse

from .paths import is_link

log = logging.getLogger(__name__)

# Loopback only, and not a parameter anywhere in this module.
LOOPBACK_HOST = "127.0.0.1"

_ALLOWED_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "[::1]", "::1"})

# The one value of `Sec-Fetch-Site` a data endpoint answers. A browser sends no
# `Origin` on a no-cors GET (`<img src>`, a navigation), so the `Origin` check
# alone lets another page trigger a lookup as the operator; the header is set
# by the browser and cannot be forged by page script. A missing header (a
# non-browser client, or a browser too old to send it) is refused as well: the
# endpoint fails closed (issue #868).
SAME_ORIGIN = "same-origin"

# The page a bare `/` names. Any other directory URL is refused.
_INDEX = "index.html"


class LoopbackServer(ThreadingHTTPServer):
    """A threading server on `LOOPBACK_HOST`; only the port is chosen."""

    # `SO_REUSEADDR` on Windows lets a second process bind a port that is
    # already listening, and so answer in its place. POSIX needs it for a quick
    # restart, and there it does not share a live socket.
    allow_reuse_address = os.name != "nt"


def bind_loopback(handler: type[BaseHTTPRequestHandler], port: int) -> LoopbackServer:
    """Bind `handler` on loopback. Threading, so one slow request cannot stall the page."""
    return LoopbackServer((LOOPBACK_HOST, port), handler)


def serve_until_interrupted(httpd: HTTPServer, banner: str) -> None:
    """Announce `banner`, serve until Ctrl-C, and always release the socket."""
    try:
        print(banner)
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        httpd.server_close()


class LoopbackHandler(BaseHTTPRequestHandler):
    """Request handling with the boundary above already applied.

    A subclass implements `handle_get`; `do_GET` refuses a foreign caller
    before it runs, so a route cannot forget the check.
    """

    server_version = "stel-loopback"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # The default writes every request to stderr, which would bury the one
        # line the operator needs. Kept at debug so `-vv` can still see it.
        log.debug("loopback serve: " + format, *args)

    def _own_names(self) -> tuple[frozenset[str], frozenset[str]]:
        """The `Host` values and origins that name this server.

        Read from the bound socket rather than from a port passed in, so there
        is no second copy of the port to disagree with the one the server
        actually listens on.
        """
        # `BaseRequestHandler.server` is annotated as the base class, which
        # carries no bound port; every concrete server here is an `HTTPServer`.
        port = cast(HTTPServer, self.server).server_port
        hosts = {f"{name}:{port}" for name in _ALLOWED_HOSTNAMES}
        return (
            frozenset(hosts | _ALLOWED_HOSTNAMES),
            frozenset(f"http://{name}:{port}" for name in _ALLOWED_HOSTNAMES),
        )

    def reject_foreign_caller(self) -> bool:
        """True when the request was refused.

        Two checks, for two different attacks. `Host` catches DNS rebinding,
        where a hostname an attacker controls resolves here and the browser
        treats their page as same-origin. `Origin` catches the plain
        cross-origin GET: CORS stops the attacker *reading* the reply, but the
        request would still run.
        """
        expected_hosts, expected_origins = self._own_names()
        if self.headers.get("Host", "") not in expected_hosts:
            self.refuse(HTTPStatus.FORBIDDEN, "unexpected Host header")
            return True
        origin = self.headers.get("Origin")
        if origin is not None and origin not in expected_origins:
            self.refuse(HTTPStatus.FORBIDDEN, "cross-origin request")
            return True
        return False

    def require_same_origin_fetch(self) -> bool:
        """True when the request was refused for not being labelled same-origin."""
        if self.headers.get("Sec-Fetch-Site") != SAME_ORIGIN:
            # The value is not echoed: it is untrusted request text.
            self.refuse(HTTPStatus.FORBIDDEN, "cross-site request")
            return True
        return False

    # Named for http.server's contract, not this project's.
    def do_GET(self) -> None:
        if self.reject_foreign_caller():
            return
        self.handle_get(urlparse(self.path))

    def handle_get(self, parsed: ParseResult) -> None:
        self.refuse(HTTPStatus.NOT_FOUND, "no such path")

    def send_json(self, status: HTTPStatus, payload: Mapping[str, Any]) -> None:
        self.send_body(
            status, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8")
        )

    def refuse(self, status: HTTPStatus, message: str) -> None:
        self.send_json(status, {"error": {"code": status.phrase, "message": message}})

    def send_body(
        self,
        status: HTTPStatus,
        content_type: str,
        body: bytes,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        # Deliberately no `Access-Control-Allow-Origin`: the page is
        # same-origin, and the absence is what stops any other page in the
        # browser from reading this reply.
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)


class StaticTree:
    """Files inside one stel-owned directory, and nothing else.

    A request path names a file only if every component under `root` is a
    plain entry: `..`, a separator smuggled through percent-encoding, a drive
    or stream marker, a directory, and a link (symlink or Windows junction, at
    any depth) all resolve to nothing. The caller chooses `root` through
    `paths.py`; this class refuses a root that is itself a link.
    """

    def __init__(self, root: Path) -> None:
        if is_link(root):
            raise ValueError("a served directory cannot be a link")
        if not root.is_dir():
            raise ValueError("a served directory must exist")
        self._root = root.resolve()

    def lookup(self, url_path: str) -> Path | None:
        """The file `url_path` names, or None if it names nothing servable."""
        parts = self._components(url_path)
        if parts is None:
            return None
        current = self._root
        for part in parts:
            current = current / part
            if is_link(current):
                return None
        if not current.is_file() or not current.resolve().is_relative_to(self._root):
            return None
        return current

    @staticmethod
    def _components(url_path: str) -> list[str] | None:
        decoded = unquote(url_path)
        if decoded in ("", "/"):
            return [_INDEX]
        if decoded.endswith("/") or "\x00" in decoded or "\\" in decoded:
            return None
        parts = decoded.lstrip("/").split("/")
        # `:` is a drive letter or an NTFS stream on Windows.
        if any(part in ("", ".", "..") or ":" in part for part in parts):
            return None
        return parts

    def respond(self, handler: LoopbackHandler, url_path: str) -> None:
        file = self.lookup(url_path)
        if file is None:
            handler.refuse(HTTPStatus.NOT_FOUND, "no such path")
            return
        try:
            body = file.read_bytes()
        except OSError:
            handler.refuse(HTTPStatus.NOT_FOUND, "no such path")
            return
        guessed, _ = mimetypes.guess_type(file.name)
        content_type = guessed or "application/octet-stream"
        if content_type.startswith("text/") or content_type.endswith(("json", "javascript")):
            content_type += "; charset=utf-8"
        handler.send_body(HTTPStatus.OK, content_type, body)


def static_handler(tree: StaticTree, *, name: str) -> type[LoopbackHandler]:
    """A handler that serves only `tree`; `name` is the `Server` header."""

    class _Handler(LoopbackHandler):
        server_version = name

        def handle_get(self, parsed: ParseResult) -> None:
            tree.respond(self, parsed.path)

    return _Handler
