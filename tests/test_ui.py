"""`stel ui`: a read-only loopback view of `target/` (ALE-1008, ADR-0076).

Driven over a real socket, since `Host`, `Origin` and `Sec-Fetch-Site` are part
of what is pinned. The project is hand-written artifacts, not a run: the UI
reads files and must work from nothing else.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http import HTTPStatus
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

import stel.adapters.registry as adapter_registry
import stel.ui as ui_module
from stel.cli import cli
from stel.ui import UiError, ui_server

_MODELS = [
    {"name": "raw_docs", "kind": "extraction", "materialization": "incremental",
     "description": "raw <b>docs</b>", "tags": [], "depends_on": [], "source": "docs",
     "code_version": "abc123"},
    {"name": "summary", "kind": "transform", "materialization": "table",
     "description": "", "tags": [], "depends_on": ["raw_docs"], "code_version": "def456"},
]
_MANIFEST = {
    "generated_at": "2026-12-15T00:00:00+00:00",
    "project": {"name": "ui_test", "version": "1.0", "duckdb_path": "w.duckdb",
                "duckdb_schema": "main", "profile": "default", "target": "dev"},
    "target": None,
    "sources": [{"name": "docs", "description": "", "path": "data", "file_pattern": "*",
                 "recursive": True, "external": False, "tags": []}],
    "models": _MODELS,
    "dag": {"execution_order": ["raw_docs", "summary"],
            "nodes": [{"name": "raw_docs", "kind": "model"}, {"name": "summary", "kind": "model"}],
            "edges": [["raw_docs", "summary"]]},
}
_RUN = {
    "metadata": {"status": "error", "invocation": "run", "generated_at": "2026-12-15T01:00:00",
                 "elapsed_seconds": 3.5, "counts": {"total": 2, "success": 1, "error": 1}},
    "results": [
        {"model_name": "raw_docs", "status": "success", "documents_processed": 4,
         "documents_skipped": 0, "rows_written": 4, "duration_seconds": 1.5, "errors": []},
        {"model_name": "summary", "status": "error", "documents_processed": 0,
         "documents_skipped": 0, "rows_written": 0, "duration_seconds": 0.1,
         "errors": ["boom happened"]},
    ],
}
_PLAN = {
    "metadata": {"generated_at": "2026-12-15T02:00:00", "counts": {"new": 1}},
    "models": [{"name": "raw_docs", "kind": "extraction", "status": "new",
                "rows_to_reprocess": 7, "estimated_cost_usd": 0.25, "reason": "plan-reason"}],
}
_PENDING = {
    "metadata": {"generated_at": "2026-12-15T03:00:00", "counts": {"pending": 1}},
    "models": [{"name": "raw_docs", "kind": "extraction", "status": "pending",
                "new_rows": 11, "deleted_rows": 2, "reason": "pending-reason"}],
}


def _write(project: Path, filename: str, payload: Any) -> None:
    (project / "target" / filename).write_text(json.dumps(payload), encoding="utf-8")


class _Client:
    def __init__(self, port: int) -> None:
        self.port = port

    def get(
        self, path: str, *, host: str | None = None, fetch_site: str | None = "same-origin"
    ) -> tuple[int, dict[str, str], bytes]:
        conn = HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
            conn.putheader("Host", host or f"127.0.0.1:{self.port}")
            if fetch_site is not None:
                conn.putheader("Sec-Fetch-Site", fetch_site)
            conn.putheader("Connection", "close")
            conn.endheaders()
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            conn.close()

    def json(self, path: str) -> tuple[int, Any]:
        status, _, body = self.get(path)
        return status, json.loads(body)

    def text(self, path: str) -> tuple[int, str]:
        status, _, body = self.get(path)
        return status, body.decode("utf-8")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    (project / "target").mkdir(parents=True)
    (project / "stel_project.yml").write_text("name: ui_test\n", encoding="utf-8")
    _write(project, "manifest.json", _MANIFEST)
    _write(project, "run_results.json", _RUN)
    _write(project, "plan.json", _PLAN)
    _write(project, "pending.json", _PENDING)
    return project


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


# --- pages ----------------------------------------------------------------


def test_index_lists_models_and_nav(serve: _Client) -> None:
    status, page = serve.text("/")
    assert status == 200
    assert "ui_test" in page and "raw_docs" in page and "summary" in page
    assert 'href="/run.html"' in page and 'href="/plan.html"' in page
    assert 'href="/history.html"' in page
    # Description is operator-controlled text; it must come out escaped.
    assert "raw &lt;b&gt;docs&lt;/b&gt;" in page


def test_lineage_page(serve: _Client) -> None:
    status, page = serve.text("/lineage.html")
    assert status == 200
    assert "raw_docs --> summary" in page


def test_model_page_carries_last_run(serve: _Client) -> None:
    status, page = serve.text("/model_summary.html")
    assert status == 200
    assert "Last run" in page and "boom happened" in page


def test_unknown_model_page_is_404(serve: _Client) -> None:
    assert serve.text("/model_nope.html")[0] == 404


def test_run_page(serve: _Client) -> None:
    status, page = serve.text("/run.html")
    assert status == 200
    assert "Last run" in page and "boom happened" in page and "/model_raw_docs.html" in page


def test_run_page_shows_why_a_command_failed_before_any_model(
    project: Path, serve: _Client
) -> None:
    """Such a result has no rows and no target (issue #1104)."""
    error = {"code": "invalid_project", "message": "why it failed", "action": "what to do"}
    _write(
        project,
        "run_results.json",
        {
            "metadata": {
                "status": "error", "outcome": "config_error", "error": error, "target": None
            },
            "results": [],
        },
    )
    status, page = serve.text("/run.html")
    assert status == 200
    assert "config_error" in page and "why it failed" in page and "what to do" in page
    assert serve.text("/model_raw_docs.html")[0] == 200


def test_plan_page(serve: _Client) -> None:
    status, page = serve.text("/plan.html")
    assert status == 200
    assert "plan-reason" in page and "0.25" in page


def test_pending_page(serve: _Client) -> None:
    status, page = serve.text("/pending.html")
    assert status == 200
    assert "pending-reason" in page and ">11<" in page


def test_pages_have_no_run_control_and_no_external_script(serve: _Client) -> None:
    """The UI never runs anything and loads nothing from another origin."""
    for path in ("/", "/live.html", "/run.html", "/history.html", "/plan.html", "/pending.html",
                 "/lineage.html"):
        page = serve.text(path)[1].lower()
        assert "<form" not in page and "<button" not in page
        assert "http://" not in page.replace("http://127.0.0.1", "")
        assert "https://" not in page.replace("https://mermaid.live", "")


def test_missing_artifact_page_names_the_command(serve: _Client, project: Path) -> None:
    (project / "target" / "plan.json").unlink()
    status, page = serve.text("/plan.html")
    assert status == 200
    assert "stel plan" in page and "does not exist yet" in page


def test_unknown_page_is_404(serve: _Client) -> None:
    assert serve.text("/nothing.html")[0] == 404


def test_poll_script_is_served_and_page_references_it(serve: _Client) -> None:
    status, headers, body = serve.get("/static/poll.js")
    assert status == 200
    assert headers["Content-Type"].startswith("text/javascript") or "javascript" in headers[
        "Content-Type"
    ]
    assert b"/api/status" in body
    assert 'src="/static/poll.js"' in serve.text("/")[1]


def test_static_does_not_climb_out_of_its_directory(serve: _Client) -> None:
    assert serve.get("/static/../base.html")[0] == 404
    assert serve.get("/static/%2e%2e/base.html")[0] == 404
    assert serve.get("/static/")[0] == 404


# --- JSON endpoints ------------------------------------------------------


def test_api_project(serve: _Client) -> None:
    status, body = serve.json("/api/project")
    assert status == 200
    assert body["project"]["name"] == "ui_test" and body["generated_at"]


def test_api_models_and_one_model(serve: _Client) -> None:
    status, body = serve.json("/api/models")
    assert status == 200 and [m["name"] for m in body["models"]] == ["raw_docs", "summary"]
    status, body = serve.json("/api/models/summary")
    assert status == 200
    assert body["model"]["name"] == "summary" and body["last_run"]["status"] == "error"
    assert serve.json("/api/models/nope")[0] == 404


def test_api_lineage(serve: _Client) -> None:
    status, body = serve.json("/api/lineage")
    assert status == 200 and body["dag"]["edges"] == [["raw_docs", "summary"]]


def test_api_run_plan_pending(serve: _Client) -> None:
    assert serve.json("/api/run")[1]["metadata"]["status"] == "error"
    assert serve.json("/api/plan")[1]["models"][0]["reason"] == "plan-reason"
    assert serve.json("/api/pending")[1]["models"][0]["new_rows"] == 11


def test_api_missing_artifact_is_404_naming_the_command(serve: _Client, project: Path) -> None:
    (project / "target" / "pending.json").unlink()
    status, body = serve.json("/api/pending")
    assert status == 404 and "stel plan --pending" in body["error"]["message"]


def test_api_unknown_path_is_404(serve: _Client) -> None:
    assert serve.json("/api/nothing")[0] == 404


def test_api_status_token_moves_when_an_artifact_changes(serve: _Client, project: Path) -> None:
    status, before = serve.json("/api/status")
    assert status == 200 and set(before["artifacts"]) == {
        "manifest.json", "run_results.json", "plan.json", "pending.json"}
    (project / "target" / "plan.json").unlink()
    after = serve.json("/api/status")[1]
    assert after["artifacts"]["plan.json"] is None
    assert after["token"] != before["token"]


def test_page_embeds_the_token_the_poll_compares(serve: _Client) -> None:
    token = serve.json("/api/status")[1]["token"]
    assert f'content="{token}"' in serve.text("/")[1]


# --- boundary ------------------------------------------------------------


@pytest.mark.parametrize(
    "path", ["/api/status", "/api/run", "/api/models", "/api/plan", "/api/runs"]
)
def test_api_requires_same_origin_fetch(serve: _Client, path: str) -> None:
    assert serve.get(path, fetch_site=None)[0] == HTTPStatus.FORBIDDEN
    assert serve.get(path, fetch_site="cross-site")[0] == HTTPStatus.FORBIDDEN


@pytest.mark.parametrize(
    "path", ["/", "/api/run", "/static/poll.js", "/run.html", "/history.html", "/api/runs"]
)
def test_foreign_host_is_refused_everywhere(serve: _Client, path: str) -> None:
    assert serve.get(path, host="evil.example")[0] == HTTPStatus.FORBIDDEN


def test_replies_are_no_store_nosniff_without_cors(serve: _Client) -> None:
    for path in ("/", "/api/run", "/static/poll.js"):
        _, headers, _ = serve.get(path)
        assert headers["Cache-Control"] == "no-store"
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert "Access-Control-Allow-Origin" not in headers


def test_a_linked_artifact_is_refused(project: Path, serve: _Client) -> None:
    target = project / "target"
    outside = project.parent / "outside.json"
    outside.write_text(json.dumps(_PLAN), encoding="utf-8")
    (target / "plan.json").unlink()
    try:
        (target / "plan.json").symlink_to(outside)
    except (NotImplementedError, OSError):
        pytest.skip("symlinks are unavailable on this platform")
    status, body = serve.json("/api/plan")
    assert status == 500 and "link" in body["error"]["message"]


def test_a_malformed_artifact_is_an_error_not_a_crash(serve: _Client, project: Path) -> None:
    (project / "target" / "run_results.json").write_text("{not json", encoding="utf-8")
    assert serve.json("/api/run")[0] == 500
    assert serve.text("/run.html")[0] == 500
    assert serve.text("/")[0] == 200


def test_a_manifest_without_its_project_is_an_error_page(
    serve: _Client, project: Path
) -> None:
    """Issue #1021 (ALE-1068): every page reads `project`, and its absence raised
    `jinja2.UndefinedError` outside the `UiError` boundary."""
    _write(project, "manifest.json", {k: v for k, v in _MANIFEST.items() if k != "project"})
    for path in ("/", "/lineage.html", "/model_raw_docs.html"):
        status, body = serve.json(path)
        assert status == 500 and "run `stel compile`" in body["error"]["message"]


def test_an_unexpected_error_answers_500_without_its_text(
    serve: _Client, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #1021 (ALE-1068): an exception no check foresaw is answered at the
    boundary, and its text, which can quote an artifact, reaches neither the reply
    nor the log."""
    def broken(*args: object) -> None:
        raise RuntimeError("secret-artifact-text")

    monkeypatch.setattr(ui_module, "_page_context", broken)
    monkeypatch.setattr(ui_module, "_api_payload", broken)
    with caplog.at_level("DEBUG"):
        for path in ("/", "/api/project"):
            status, _, body = serve.get(path)
            assert status == 500 and b"secret-artifact-text" not in body
    assert "secret-artifact-text" not in caplog.text and "RuntimeError" in caplog.text


def test_a_model_name_is_never_joined_into_a_path(serve: _Client) -> None:
    assert serve.text("/model_..%2f..%2fmanifest.html")[0] == 404
    assert serve.json("/api/models/..%2fmanifest.json")[0] == 404


# --- read-only, no warehouse --------------------------------------------


def test_no_route_accepts_a_state_changing_method(serve: _Client) -> None:
    conn = HTTPConnection("127.0.0.1", serve.port, timeout=10)
    try:
        conn.request("POST", "/run", headers={"Content-Length": "0"})
        assert conn.getresponse().status >= 400
    finally:
        conn.close()


def test_serving_opens_no_warehouse_connection(
    serve: _Client, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-0076: the UI works while a DuckDB run holds the file, so it cannot open it."""
    import duckdb

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the UI opened a warehouse connection")

    monkeypatch.setattr(duckdb, "connect", refuse)
    monkeypatch.setattr(adapter_registry, "create_adapter", refuse)
    run_id = "c" * 32
    runs = project / "target" / "runs"
    runs.mkdir()
    (runs / f"20261216T000000Z-{run_id}.jsonl").write_text(
        json.dumps({"schema_version": 1, "event": "run_finished", "ok": 1, "errored": 0,
                    "skipped": 0}) + "\n",
        encoding="utf-8",
    )
    before = {p.name for p in project.rglob("*")}
    for path in ("/", "/lineage.html", "/model_summary.html", "/run.html", "/plan.html",
                 "/pending.html", "/history.html", f"/runs/{run_id}.html", "/live.html",
                 "/api/project", "/api/models", "/api/run", "/api/status", "/api/runs",
                 f"/api/runs/{run_id}", "/api/live"):
        assert serve.get(path)[0] == 200
    assert {p.name for p in project.rglob("*")} == before


def test_ui_does_not_write_into_the_project(serve: _Client, project: Path) -> None:
    before = {p: p.stat().st_mtime_ns for p in project.rglob("*") if p.is_file()}
    serve.text("/")
    assert {p: p.stat().st_mtime_ns for p in project.rglob("*") if p.is_file()} == before


# --- startup and CLI -----------------------------------------------------


def test_refuses_to_start_without_a_target_directory(tmp_path: Path) -> None:
    project = tmp_path / "bare"
    project.mkdir()
    (project / "stel_project.yml").write_text("name: bare\n", encoding="utf-8")
    with pytest.raises(UiError, match="stel compile"):
        ui_server(project, port=0, sentences=False, previews=False, sessions=None)


def test_binds_loopback_only(project: Path) -> None:
    httpd = ui_server(project, port=0, sentences=False, previews=False, sessions=None)
    try:
        assert httpd.server_address[0] == "127.0.0.1"
    finally:
        httpd.server_close()


def test_cli_command_is_registered_with_a_port_option_only() -> None:
    result = CliRunner().invoke(cli, ["ui", "--help"])
    assert result.exit_code == 0
    assert "--port" in result.output and "--host" not in result.output


def test_missing_manifest_shows_a_notice_and_model_page_is_404(
    serve: _Client, project: Path
) -> None:
    (project / "target" / "manifest.json").unlink()
    status, page = serve.text("/")
    assert status == 200 and "stel compile" in page
    assert serve.text("/model_summary.html")[0] == 404
    assert serve.json("/api/models")[0] == 404


def test_a_link_is_refused_without_needing_a_real_symlink(
    serve: _Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same guard as the symlink test, runnable where symlinks are unavailable."""
    import stel.ui as ui_module

    monkeypatch.setattr(ui_module, "is_link", lambda path: path.name == "plan.json")
    status, body = serve.json("/api/plan")
    assert status == 500 and "link" in body["error"]["message"]
    assert serve.json("/api/run")[0] == 200
