"""`stel docs serve` and the loopback core it shares (ALE-1006, ADR-0076).

The docs pages carry the warehouse path, schema, model configuration and the
last run's errors, so the server that shows them is a security boundary. It
used to be a bare `SimpleHTTPRequestHandler`: a foreign `Host` got the site, a
directory URL got a listing, and a link inside `target/docs` was followed.

Driven over a real socket with `http.client`, because `Host` and `Origin` are
the subject and a direct handler call would not carry them.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable, Iterator
from http import HTTPStatus
from http.client import HTTPConnection, HTTPResponse
from pathlib import Path

import pytest

from stel.config import ConfigError
from stel.docs import DocsError, docs_server, serve_docs
from stel.loopback import StaticTree, bind_loopback

_SECRET = b"warehouse path: /private/secret.duckdb"
_PAGE = b"<!doctype html><title>docs</title>"


def _symlink_or_skip(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (NotImplementedError, OSError):
        pytest.skip("symlinks are unavailable on this platform")


class _Client:
    def __init__(self, port: int) -> None:
        self.port = port

    def get(
        self, path: str, *, host: str | None = None, origin: str | None = None
    ) -> tuple[HTTPResponse, bytes]:
        conn = HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
            conn.putheader("Host", host or f"127.0.0.1:{self.port}")
            if origin is not None:
                conn.putheader("Origin", origin)
            conn.putheader("Connection", "close")
            conn.endheaders()
            response = conn.getresponse()
            return response, response.read()
        finally:
            conn.close()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    docs = project / "target" / "docs"
    (docs / "sub").mkdir(parents=True)
    (project / "stel_project.yml").write_text("name: docs_serve\n", encoding="utf-8")
    (docs / "index.html").write_bytes(_PAGE)
    (docs / "sub" / "page.html").write_bytes(b"<p>sub</p>")
    # One level above the docs directory, so a single `..` reaches it.
    (project / "target" / "secret.txt").write_bytes(_SECRET)
    (tmp_path / "secret.txt").write_bytes(_SECRET)
    return project


@pytest.fixture
def serving() -> Iterator[Callable[[Path], _Client]]:
    """Start `docs_server` for a project; every server is shut down afterwards."""
    started: list[tuple[object, threading.Thread]] = []

    def start(project: Path) -> _Client:
        httpd = docs_server(project, port=0)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        started.append((httpd, thread))
        return _Client(httpd.server_port)

    yield start
    for httpd, thread in started:
        httpd.shutdown()  # type: ignore[attr-defined]
        thread.join(timeout=10)
        httpd.server_close()  # type: ignore[attr-defined]


def test_the_site_is_served_at_the_root_and_by_name(
    project: Path, serving: Callable[[Path], _Client]
) -> None:
    client = serving(project)

    for path in ("/", "/index.html", "/sub/page.html", "/index.html?refresh=1"):
        response, body = client.get(path)
        assert response.status == HTTPStatus.OK
        assert body in (_PAGE, b"<p>sub</p>")
    assert client.get("/index.html")[0].headers["Content-Type"] == "text/html; charset=utf-8"


def test_a_foreign_host_header_is_refused(
    project: Path, serving: Callable[[Path], _Client]
) -> None:
    """DNS rebinding: a hostname the attacker controls resolves to loopback and
    its requests carry that name as `Host`."""
    client = serving(project)

    for host in ("evil.example", f"evil.example:{client.port}", f"127.0.0.1:{client.port + 1}"):
        response, body = client.get("/index.html", host=host)
        assert response.status == HTTPStatus.FORBIDDEN
        assert _PAGE not in body


def test_a_cross_origin_request_is_refused(
    project: Path, serving: Callable[[Path], _Client]
) -> None:
    client = serving(project)

    response, body = client.get("/index.html", origin="https://evil.example")

    assert response.status == HTTPStatus.FORBIDDEN
    assert _PAGE not in body
    assert client.get("/index.html", origin=f"http://127.0.0.1:{client.port}")[0].status == 200


def test_a_directory_url_is_refused_not_listed(
    project: Path, serving: Callable[[Path], _Client]
) -> None:
    client = serving(project)

    for path in ("/sub", "/sub/"):
        response, body = client.get(path)
        assert response.status == HTTPStatus.NOT_FOUND
        assert b"page.html" not in body


def test_a_linked_file_is_refused(project: Path, serving: Callable[[Path], _Client]) -> None:
    _symlink_or_skip(project / "target" / "docs" / "leak.html", project.parent / "secret.txt")
    client = serving(project)

    response, body = client.get("/leak.html")

    assert response.status == HTTPStatus.NOT_FOUND
    assert _SECRET not in body


def test_a_file_under_a_linked_directory_is_refused(
    project: Path,
    serving: Callable[[Path], _Client],
    make_junction: Callable[[Path, Path], None],
) -> None:
    """A junction is not `is_symlink()` on Windows (issue #851): the walk must
    use `paths.is_link`, or a linked subdirectory serves what is outside."""
    (project.parent / "elsewhere").mkdir()
    (project.parent / "elsewhere" / "page.html").write_bytes(_SECRET)
    make_junction(project / "target" / "docs" / "linked", project.parent / "elsewhere")
    client = serving(project)

    response, body = client.get("/linked/page.html")

    assert response.status == HTTPStatus.NOT_FOUND
    assert _SECRET not in body


def test_a_docs_directory_that_is_a_link_outside_the_project_is_not_served(
    project: Path, make_junction: Callable[[Path, Path], None]
) -> None:
    """`target/docs` is stel's to write; a repository that ships it as a link
    to somewhere else must not make `docs serve` publish that place."""
    outside = project.parent / "outside_docs"
    outside.mkdir()
    (outside / "index.html").write_bytes(_SECRET)
    (project / "target" / "docs" / "sub" / "page.html").unlink()
    (project / "target" / "docs" / "sub").rmdir()
    (project / "target" / "docs" / "index.html").unlink()
    (project / "target" / "docs").rmdir()
    make_junction(project / "target" / "docs", outside)

    with pytest.raises((DocsError, ConfigError), match=r"link|outside the project"):
        docs_server(project, port=0)


def test_a_request_cannot_climb_out_of_the_docs_directory(
    project: Path, serving: Callable[[Path], _Client]
) -> None:
    """The stdlib handler normalised `..` too, so this guards the new resolver
    rather than a regression: encoded dots and separators, a backslash and a
    drive marker all name nothing."""
    client = serving(project)

    for path in (
        "/../secret.txt",
        "/%2e%2e/secret.txt",
        "/sub/..%2f..%2fsecret.txt",
        "/..%5csecret.txt",
        "/sub/%2e%2e/%2e%2e/secret.txt",
        "/C:/secret.txt",
        "/index.html%00.txt",
    ):
        response, body = client.get(path)
        assert response.status == HTTPStatus.NOT_FOUND, path
        assert _SECRET not in body


def test_no_response_carries_a_cors_header(
    project: Path, serving: Callable[[Path], _Client]
) -> None:
    client = serving(project)

    for path in ("/index.html", "/missing"):
        response, _ = client.get(path, origin=f"http://127.0.0.1:{client.port}")
        assert "Access-Control-Allow-Origin" not in response.headers
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["Cache-Control"] == "no-store"


def test_a_missing_docs_directory_says_how_to_make_it(tmp_path: Path) -> None:
    (tmp_path / "stel_project.yml").write_text("name: docs_serve\n", encoding="utf-8")

    with pytest.raises(DocsError, match="stel docs generate"):
        docs_server(tmp_path, port=0)


def test_the_bind_address_is_not_configurable() -> None:
    """Same argument as `test_concept_cloud_serve`: a `--host` would make the
    operator's process answer for an identity it cannot establish. Neither the
    shared core nor the docs entry points take one, and the socket is loopback."""
    for function in (serve_docs, docs_server, bind_loopback):
        assert "host" not in inspect.signature(function).parameters


def test_the_server_binds_loopback_only(project: Path) -> None:
    httpd = docs_server(project, port=0)
    try:
        assert httpd.server_address[0] == "127.0.0.1"
    finally:
        httpd.server_close()


def test_a_served_directory_must_exist(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exist"):
        StaticTree(tmp_path / "absent")
