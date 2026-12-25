"""The opt-in sentence endpoint of `stel ui` (ALE-1011, ADR-0031, ADR-0079).

The done-when: without the flag the endpoint does not exist; with it, it keeps
the ADR-0031 checks. The context service is a double that implements the real
`search_context` contract, so no warehouse is read.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

from stel.cli import cli
from stel.mcp_server.contracts import SearchContextResponse
from stel.ui import ui_server
from tests.support_concept_cloud import FakeContextService, search_result

_MODEL = "sec_context_chunks"


class _Service(FakeContextService):
    """The slice of `ContextService` the UI touches, with its lifecycle recorded."""

    def __init__(self, *, served_models: tuple[str, ...] = (_MODEL,)) -> None:
        super().__init__(SearchContextResponse(results=(search_result(),)))
        self.catalog = SimpleNamespace(
            get=lambda name: SimpleNamespace(modes=("hybrid", "text"))
            if name in served_models
            else None,
            all=lambda: [SimpleNamespace(name=name) for name in served_models],
            vocabularies={},
        )
        self.warmed = False
        self.closed = False

    def warm_up(self) -> None:
        self.warmed = True

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    (project / "target").mkdir(parents=True)
    (project / "stel_project.yml").write_text("name: sentences_test\n", encoding="utf-8")
    return project


def _write_map(project: Path, name: str, *, model: str | None = _MODEL) -> None:
    """A map written by the real CLI, then given a `source_access` like an
    export with `--context-model` would carry."""
    result = CliRunner().invoke(
        cli, ["concept-cloud", "--project-dir", str(project), "--demo", "-o",
              str(project / "target" / "star_map" / f"{name}.html")]
    )
    assert result.exit_code == 0, result.output
    path = project / "target" / "star_map" / f"{name}.json"
    bundle = json.loads(path.read_text(encoding="utf-8"))
    bundle["source_access"] = {"model": model} if model else None
    path.write_text(json.dumps(bundle), encoding="utf-8")


def _first_concept(project: Path, name: str) -> dict[str, Any]:
    path = project / "target" / "star_map" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))["concepts"][0]


class _Client:
    def __init__(self, port: int) -> None:
        self.port = port

    def get(
        self,
        path: str,
        *,
        fetch_site: str | None = "same-origin",
        host: str | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        conn = HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
            conn.putheader("Host", host or f"127.0.0.1:{self.port}")
            if fetch_site is not None:
                conn.putheader("Sec-Fetch-Site", fetch_site)
            conn.putheader("Connection", "close")
            conn.endheaders()
            response = conn.getresponse()
            body = response.read()
            return response.status, dict(response.getheaders()), json.loads(body)
        finally:
            conn.close()


Start = Callable[..., tuple[_Client, _Service]]


@pytest.fixture
def start(project: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Start]:
    running: list[Any] = []

    def begin(*, sentences: bool, service: _Service | None = None) -> tuple[_Client, _Service]:
        fake = service or _Service()
        monkeypatch.setattr(
            "stel.mcp_server.service.ContextService.from_project",
            lambda *args, **kwargs: fake,
        )
        httpd = ui_server(project, port=0, sentences=sentences, previews=False, sessions=None)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        running.append((httpd, thread))
        return _Client(httpd.server_port), fake

    yield begin
    for httpd, thread in running:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _lookup(name: str, concept: str) -> str:
    return f"/star_map/{name}/_stel/source?concept={concept}"


def test_without_the_flag_neither_endpoint_exists(project: Path, start: Start) -> None:
    """The default `stel ui` builds no context service, so there is nothing to
    answer: both paths are the same 404 as any unknown path."""
    _write_map(project, "demo")
    client, service = start(sentences=False)
    concept = _first_concept(project, "demo")["canonical_id"]

    assert client.get("/star_map/demo/_stel/source/health")[0] == 404
    assert client.get(_lookup("demo", concept))[0] == 404
    assert service.requests == [] and not service.warmed


def test_with_the_flag_a_lookup_names_its_map_by_the_page_path(
    project: Path, start: Start
) -> None:
    """A request reaches the map it came from, so two maps with different
    context models are each searched through their own."""
    _write_map(project, "one", model="model_one")
    _write_map(project, "two", model="model_two")
    client, service = start(
        sentences=True, service=_Service(served_models=("model_one", "model_two"))
    )

    for name in ("one", "two"):
        concept = _first_concept(project, name)
        status, _, body = client.get(_lookup(name, concept["canonical_id"]))
        assert status == 200 and body["sentence"]["snippet"]
        assert service.requests[-1].model == f"model_{'one' if name == 'one' else 'two'}"
        assert service.requests[-1].query == concept["display"][:200]
    assert service.warmed
    # The probe the viewer gates its button on names the same model.
    assert client.get("/star_map/two/_stel/source/health")[2] == {"ok": True, "model": "model_two"}


def test_a_concept_the_map_does_not_contain_is_refused_not_searched(
    project: Path, start: Start
) -> None:
    """ADR-0031: the closed set of ids on the map is the closed set of things
    that can be asked, so the endpoint is not a search proxy over the corpus."""
    _write_map(project, "demo")
    client, service = start(sentences=True)

    assert client.get(_lookup("demo", "not-on-the-map"))[0] == 404
    assert client.get("/star_map/demo/_stel/source")[0] == 400
    assert service.requests == []


@pytest.mark.parametrize("fetch_site", [None, "cross-site", "same-site", "none"])
def test_a_lookup_not_labelled_same_origin_runs_nothing(
    project: Path, start: Start, fetch_site: str | None
) -> None:
    """A no-cors GET or a navigation carries no `Origin`, and would still cost
    a warehouse read and a query-log row as the operator (ADR-0031, #868)."""
    _write_map(project, "demo")
    client, service = start(sentences=True)
    concept = _first_concept(project, "demo")["canonical_id"]

    assert client.get(_lookup("demo", concept), fetch_site=fetch_site)[0] == 403
    assert service.requests == []


def test_the_health_probe_loads_without_a_fetch_site_label(
    project: Path, start: Start
) -> None:
    _write_map(project, "demo")
    client, _ = start(sentences=True)

    assert client.get("/star_map/demo/_stel/source/health", fetch_site=None)[0] == 200


def test_a_foreign_host_header_is_refused_before_any_lookup(
    project: Path, start: Start
) -> None:
    """DNS rebinding: the attacker's page resolves to loopback but carries
    their name as `Host`."""
    _write_map(project, "demo")
    client, service = start(sentences=True)
    concept = _first_concept(project, "demo")["canonical_id"]

    assert client.get(_lookup("demo", concept), host="evil.example")[0] == 403
    assert service.requests == []


def test_a_map_whose_model_this_project_does_not_serve_has_no_affordance(
    project: Path, start: Start
) -> None:
    """The bundle names a model without promising it exists. A 404 probe keeps
    the viewer's button off rather than offering one that always errors."""
    _write_map(project, "demo", model="somewhere_else")
    client, service = start(sentences=True)
    concept = _first_concept(project, "demo")["canonical_id"]

    assert client.get("/star_map/demo/_stel/source/health")[0] == 404
    assert client.get(_lookup("demo", concept))[0] == 404
    assert service.requests == []


def test_a_map_exported_without_a_context_model_has_no_affordance(
    project: Path, start: Start
) -> None:
    _write_map(project, "demo", model=None)
    client, _ = start(sentences=True)

    assert client.get("/star_map/demo/_stel/source/health")[0] == 404


@pytest.mark.parametrize("name", ["missing", "..%2f..%2fsecret", "a%00b"])
def test_an_unknown_or_unsafe_map_name_is_not_found(
    project: Path, start: Start, name: str
) -> None:
    _write_map(project, "demo")
    client, service = start(sentences=True)

    assert client.get(f"/star_map/{name}/_stel/source/health")[0] == 404
    assert client.get(f"/star_map/{name}/_stel/source?concept=x")[0] == 404
    assert service.requests == []


def test_no_sentence_response_carries_a_cors_header(project: Path, start: Start) -> None:
    _write_map(project, "demo")
    client, _ = start(sentences=True)
    concept = _first_concept(project, "demo")["canonical_id"]

    for path in ("/star_map/demo/_stel/source/health", _lookup("demo", concept)):
        _, headers, _ = client.get(path)
        assert not [h for h in headers if h.lower().startswith("access-control-")]


def test_closing_the_server_closes_the_service_so_the_query_log_flushes(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #528: a click writes a query-log row, which is buffered."""
    service = _Service()
    monkeypatch.setattr(
        "stel.mcp_server.service.ContextService.from_project", lambda *a, **k: service
    )
    server = ui_server(project, port=0, sentences=True, previews=False, sessions=None)
    assert not service.closed

    server.server_close()

    assert service.closed


def test_a_service_that_fails_to_warm_up_is_closed_and_no_server_starts(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Credential errors surface at startup (#365), without leaking the
    service."""
    service = _Service()

    def refuse() -> None:
        raise RuntimeError("no credentials")

    monkeypatch.setattr(service, "warm_up", refuse)
    monkeypatch.setattr(
        "stel.mcp_server.service.ContextService.from_project", lambda *a, **k: service
    )

    with pytest.raises(RuntimeError):
        ui_server(project, port=0, sentences=True, previews=False, sessions=None)
    assert service.closed


def test_the_flag_is_off_by_default_and_there_is_no_host_option(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-0031: the bind address is not a parameter, and the endpoint is opt-in."""
    seen: dict[str, Any] = {}
    monkeypatch.setattr("stel.ui.serve_ui", lambda *a, **k: seen.update(k))
    runner = CliRunner()

    assert runner.invoke(cli, ["ui", "--project-dir", str(project)]).exit_code == 0
    assert seen["sentences"] is False
    assert runner.invoke(cli, ["ui", "--project-dir", str(project), "--sentences"]).exit_code == 0
    assert seen["sentences"] is True
    assert "--host" not in runner.invoke(cli, ["ui", "--help"]).output


def test_the_viewer_asks_the_path_of_the_page_it_was_served_at() -> None:
    """The viewer carries no map name of its own: it derives the endpoint from
    `/star_map/<name>.html`, and `--serve` (served at the root) keeps the
    original paths. An absolute path here would be a lookup that names no map."""
    html = (
        Path(__file__).parent.parent / "src/stel/templates/concept_cloud/concept_cloud.html"
    ).read_text(encoding="utf-8")

    assert 'fetch("/_stel/source' not in html
    assert "SOURCE_BASE" in html and "/star_map/" in html
