"""Star maps in `target/star_map/`, shown again by `stel ui` (ALE-1010, ADR-0076).

The done-when: browsing needs no re-export, and a map written elsewhere or
reached through a link is refused. Maps are written by the real CLI with the
built-in `--demo`/`--placeholder` bundles, which read no warehouse.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

import stel.concept_cloud as concept_cloud
from stel.cli import cli
from stel.runner import RunError, clean_project
from stel.ui import ui_server

MakeJunction = Callable[[Path, Path], None]


@pytest.fixture
def project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    (project / "target").mkdir(parents=True)
    (project / "stel_project.yml").write_text("name: maps_test\n", encoding="utf-8")
    return project


def _export(project: Path, *args: str) -> str:
    result = CliRunner().invoke(cli, ["concept-cloud", "--project-dir", str(project), *args])
    assert result.exit_code == 0, result.output
    return result.output


def _maps(project: Path) -> Path:
    return project / "target" / "star_map"


class _Client:
    def __init__(self, port: int) -> None:
        self.port = port

    def get(self, path: str) -> tuple[int, dict[str, str], bytes]:
        conn = HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", path, headers={"Sec-Fetch-Site": "same-origin"})
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            conn.close()

    def json(self, path: str) -> tuple[int, Any]:
        status, _, body = self.get(path)
        return status, json.loads(body)

    def text(self, path: str) -> str:
        status, _, body = self.get(path)
        assert status == 200, body
        return body.decode("utf-8")


@pytest.fixture
def serve(project: Path) -> Iterator[_Client]:
    httpd = ui_server(project, port=0, sentences=False, previews=False, sessions=None)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield _Client(httpd.server_port)
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_a_written_map_is_listed_and_served_without_exporting_again(
    project: Path, serve: _Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    _export(project, "--demo")
    html = _maps(project) / "demo.html"
    bundle = json.loads((_maps(project) / "demo.json").read_text(encoding="utf-8"))

    def no_export(*args: object, **kwargs: object) -> None:
        raise AssertionError("the UI ran the export")

    monkeypatch.setattr(concept_cloud, "export_concept_cloud", no_export)

    assert 'href="/star_map/demo.html"' in serve.text("/star_map.html")
    status, headers, body = serve.get("/star_map/demo.html")
    assert status == 200 and body == html.read_bytes()
    # The page draws bundle text: it may load nothing from another origin.
    assert "default-src 'none'" in headers["Content-Security-Policy"]
    assert "connect-src 'self'" in headers["Content-Security-Policy"]
    status, served = serve.json("/api/star_maps/demo")
    assert status == 200 and served["concepts"] == bundle["concepts"]


def test_a_map_written_elsewhere_gets_no_bundle_and_is_not_listed(
    project: Path, serve: _Client, tmp_path: Path
) -> None:
    elsewhere = tmp_path / "cloud.html"
    mine = tmp_path / "cloud.json"
    mine.write_text("the operator's own file", encoding="utf-8")

    _export(project, "--demo", "-o", str(elsewhere))

    assert elsewhere.is_file()
    assert mine.read_text(encoding="utf-8") == "the operator's own file"
    assert serve.json("/api/star_maps") == (200, {"star_maps": []})
    assert serve.get("/star_map/cloud.html")[0] == 404


@pytest.mark.parametrize(
    "bundle",
    [
        '{"schema_version": "7", "project": "<script>x</script>"}',
        "{not json",
        "[" * 100_000,
    ],
    ids=["another-schema-version", "not-json", "too-deep"],
)
def test_a_bundle_this_build_does_not_read_is_not_served(
    project: Path, serve: _Client, bundle: str
) -> None:
    _export(project, "--demo")
    (_maps(project) / "demo.json").write_text(bundle, encoding="utf-8")

    status, body = serve.json("/star_map/demo.html")
    assert status == 500
    assert "not a star map bundle" in body["error"]["message"]
    assert "<script>" not in body["error"]["message"]
    listing = serve.text("/star_map.html")
    assert "not a star map bundle" in listing and "/star_map/demo.html" not in listing


def test_a_page_without_its_bundle_is_not_served(project: Path, serve: _Client) -> None:
    _maps(project).mkdir()
    (_maps(project) / "stray.html").write_text("<p>hi</p>", encoding="utf-8")

    assert serve.get("/star_map/stray.html")[0] == 404
    assert "no bundle beside it" in serve.text("/star_map.html")


@pytest.mark.parametrize("linked", ["demo.html", "demo.json"])
def test_a_linked_map_file_is_refused(
    project: Path, serve: _Client, monkeypatch: pytest.MonkeyPatch, linked: str
) -> None:
    """Patched rather than a real symlink, so it runs without the privilege."""
    import stel.star_map as star_map

    _export(project, "--demo")
    monkeypatch.setattr(star_map, "is_link", lambda path: path.name == linked)

    status, body = serve.json("/star_map/demo.html")
    assert status == 500 and "is a link" in body["error"]["message"]
    assert serve.get("/api/star_maps/demo")[0] == 500


def test_a_junctioned_star_map_directory_is_refused(
    project: Path, serve: _Client, make_junction: MakeJunction
) -> None:
    _export(project, "--demo")
    moved = project / "moved"
    _maps(project).rename(moved)
    make_junction(_maps(project), moved)

    assert serve.get("/star_map/demo.html")[0] == 500
    assert serve.get("/star_map.html")[0] == 500
    # The rest of the UI still answers.
    assert serve.get("/api/status")[0] == 200
    refused = CliRunner().invoke(
        cli, ["concept-cloud", "--project-dir", str(project), "--demo"]
    )
    assert refused.exit_code != 0 and "is a link" in refused.output
    with pytest.raises(RunError, match="symlinked"):
        clean_project(project)
    assert (moved / "demo.html").is_file()


@pytest.mark.parametrize(
    "path",
    [
        "/star_map/..%2Fsecret.html",
        "/star_map/..%5Csecret.html",
        "/star_map/%2E%2E.html",
    ],
)
def test_a_map_name_cannot_leave_the_directory(
    project: Path, serve: _Client, path: str
) -> None:
    _export(project, "--demo")
    target = project / "target"
    (target / "secret.html").write_text("secret", encoding="utf-8")
    (target / "secret.json").write_bytes((_maps(project) / "demo.json").read_bytes())

    status, _, body = serve.get(path)
    assert status == 404 and b"secret" not in body


def test_a_new_map_moves_the_status_token(project: Path, serve: _Client) -> None:
    before = serve.json("/api/status")[1]["token"]
    _export(project, "--placeholder")

    assert serve.json("/api/status")[1]["token"] != before


def test_clean_removes_the_maps_and_leaves_other_files(project: Path) -> None:
    _export(project, "--demo")
    _export(project, "--placeholder")
    (_maps(project) / "mine.json").write_text('{"schema_version": "8"}', encoding="utf-8")
    (_maps(project) / "mine.html").write_text("mine", encoding="utf-8")

    clean_project(project)

    assert sorted(p.name for p in _maps(project).iterdir()) == ["mine.html", "mine.json"]
    (_maps(project) / "mine.json").unlink()
    (_maps(project) / "mine.html").unlink()
    clean_project(project)
    assert not _maps(project).exists()


def test_without_a_project_the_map_is_written_to_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(cli, ["concept-cloud", "--demo"])

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in tmp_path.iterdir()) == ["demo.html"]
