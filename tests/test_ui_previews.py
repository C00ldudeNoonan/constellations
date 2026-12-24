"""`stel ui --previews`: sample rows on a model page, opt-in (issue #1036, ALE-1057, ADR-0086).

Against a real DuckDB file the test writes itself, served over a real socket,
since `Sec-Fetch-Site` decides whether a read happens at all. No run: the UI
reads `target/` and, with the flag, one table through the adapter.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import duckdb
import polars as pl
import pytest
from click.testing import CliRunner

import stel.adapters.registry as adapter_registry
from stel.adapters.base import WarehouseAdapter, WarehouseCapability
from stel.adapters.registry import adapter_capabilities
from stel.cli import cli
from stel.config import load_project
from stel.loopback import LoopbackServer
from stel.model_preview import (
    PREVIEW_CELL_CHARS,
    PREVIEW_ROW_LIMIT,
    ModelPreview,
    PreviewReader,
    withheld_columns,
)
from stel.ui import ui_server

_PROJECT = "name: ui_preview\nduckdb:\n  path: target/w.duckdb\n"
_MODELS = """\
version: 2
models:
  - name: tickets
    depends_on: [ref('base')]
    transform:
      type: python
      module: stel.text.transforms.redact_pii
      options:
        text_field: summary
        output_field: summary_redacted
        retain_input_text: true
        entities_field: found
        include_raw_text: true
  - name: empty_table
    depends_on: [ref('base')]
    transform: {type: python, module: my.transform}
  - name: not_built
    depends_on: [ref('base')]
    transform: {type: python, module: my.transform}
"""
_RAW = "alice@example.com wrote in"
_HOSTILE = '<script>alert(1)</script>"><img src=x onerror=alert(2)>'


def _manifest(names: list[str]) -> dict[str, Any]:
    return {
        "generated_at": "2026-12-15T00:00:00+00:00",
        "project": {"name": "ui_preview"},
        "target": None,
        "sources": [],
        "models": [
            {"name": name, "kind": "transform", "materialization": "full", "description": "",
             "tags": [], "depends_on": [], "code_version": "abc"}
            for name in names
        ],
        "dag": {"execution_order": names, "nodes": [], "edges": []},
    }


@pytest.fixture
def project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    (project / "target").mkdir(parents=True)
    (project / "models").mkdir()
    (project / "stel_project.yml").write_text(_PROJECT, encoding="utf-8")
    (project / "models" / "m.yml").write_text(_MODELS, encoding="utf-8")
    (project / "target" / "manifest.json").write_text(
        json.dumps(_manifest(["tickets", "empty_table", "not_built"])), encoding="utf-8"
    )
    con = duckdb.connect(str(project / "target" / "w.duckdb"))
    try:
        con.execute("CREATE SCHEMA stel")
        con.execute(
            "CREATE TABLE stel.tickets (ticket_id INTEGER, summary VARCHAR, "
            "summary_redacted VARCHAR, found VARCHAR, note VARCHAR)"
        )
        rows: list[tuple[Any, ...]] = [
            (i, _RAW, "[EMAIL] wrote in", _RAW, f"note {i}") for i in range(50)
        ]
        rows[0] = (0, _RAW, "[EMAIL] wrote in", _RAW, _HOSTILE)
        rows[1] = (1, _RAW, "[EMAIL] wrote in", _RAW, "x" * 1000)
        rows[2] = (2, _RAW, "[EMAIL] wrote in", _RAW, None)
        con.executemany("INSERT INTO stel.tickets VALUES (?, ?, ?, ?, ?)", rows)
        con.execute("CREATE TABLE stel.empty_table (a INTEGER)")
    finally:
        con.close()
    return project


def _get(port: int, path: str, *, fetch_site: str | None = "same-origin") -> tuple[int, str]:
    conn = HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.putrequest("GET", path, skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", f"127.0.0.1:{port}")
        if fetch_site is not None:
            conn.putheader("Sec-Fetch-Site", fetch_site)
        conn.endheaders()
        response = conn.getresponse()
        return response.status, response.read().decode("utf-8")
    finally:
        conn.close()


@contextmanager
def _serving(httpd: LoopbackServer) -> Iterator[int]:
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd.server_port
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture
def serve(project: Path) -> Iterator[Callable[[bool], Any]]:
    servers: list[Any] = []

    def start(previews: bool) -> int:
        context = _serving(
            ui_server(project, port=0, sentences=False, previews=previews, sessions=None)
        )
        servers.append(context)
        return context.__enter__()

    yield start
    for context in servers:
        context.__exit__(None, None, None)


@pytest.fixture
def samples(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Each `read_table_sample` call's arguments, the call still made."""
    seen: list[dict[str, Any]] = []
    original = WarehouseAdapter.read_table_sample

    def spy(self: WarehouseAdapter, table: str, *, columns: Any, limit: int) -> pl.DataFrame:
        seen.append({"table": table, "columns": list(columns), "limit": limit})
        return original(self, table, columns=columns, limit=limit)

    monkeypatch.setattr(WarehouseAdapter, "read_table_sample", spy)
    return seen


# --- off by default --------------------------------------------------------


def test_previews_are_off_by_default_and_the_page_says_how_to_enable_them(
    project: Path, serve: Callable[[bool], int], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the UI opened a warehouse connection")

    monkeypatch.setattr(duckdb, "connect", refuse)
    monkeypatch.setattr(adapter_registry, "create_adapter", refuse)
    seen: dict[str, Any] = {}
    monkeypatch.setattr("stel.ui.serve_ui", lambda *a, **k: seen.update(k))
    assert CliRunner().invoke(cli, ["ui", "--project-dir", str(project)]).exit_code == 0
    assert seen["previews"] is False

    status, page = _get(serve(False), "/model_tickets.html")
    assert status == 200
    assert "stel ui --previews" in page
    assert "note 3" not in page


def test_the_flag_reaches_the_server() -> None:
    result = CliRunner().invoke(cli, ["ui", "--help"])
    assert "--previews" in result.output and "--host" not in result.output


# --- with the flag ---------------------------------------------------------


def test_a_model_page_shows_capped_rows_and_column_types(
    serve: Callable[[bool], int], samples: list[dict[str, Any]]
) -> None:
    status, page = _get(serve(True), "/model_tickets.html")
    assert status == 200
    assert samples == [{"table": "tickets", "columns": ["ticket_id", "summary_redacted", "note"],
                        "limit": PREVIEW_ROW_LIMIT}]
    assert "<code>ticket_id</code><br><span class=\"muted\">Int32</span>" in page
    body = page.split('<table class="preview">')[1].split("</table>")[0]
    assert body.count("<tr>") == PREVIEW_ROW_LIMIT + 1  # the header row, then the cap
    assert "x" * PREVIEW_CELL_CHARS + "…" in body and "x" * (PREVIEW_CELL_CHARS + 1) not in body
    assert '<span class="muted">null</span>' in body


def test_a_hostile_cell_is_escaped_and_no_value_is_logged(
    serve: Callable[[bool], int], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        _, page = _get(serve(True), "/model_tickets.html")
    assert "<script>alert" not in page and "<img src=x" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;&#34;&gt;&lt;img src=x" in page
    assert "note 3" in page
    assert "note 3" not in caplog.text and "alert(1)" not in caplog.text


def test_withheld_columns_are_never_read(
    serve: Callable[[bool], int], samples: list[dict[str, Any]]
) -> None:
    """`retain_input_text` keeps the raw text in the table and `include_raw_text`
    puts the raw match in `found`: neither is projected, so neither value leaves
    the warehouse. The page names them."""
    _, page = _get(serve(True), "/model_tickets.html")
    assert "summary" not in samples[0]["columns"] and "found" not in samples[0]["columns"]
    assert "alice@example.com" not in page
    assert "Withheld" in page and "<code>summary</code>" in page and "<code>found</code>" in page


def test_a_cross_site_load_reads_nothing(
    serve: Callable[[bool], int], samples: list[dict[str, Any]]
) -> None:
    port = serve(True)
    for site in ("cross-site", "same-site", None):
        status, page = _get(port, "/model_tickets.html", fetch_site=site)
        assert status == 200 and "opened from this UI" in page
    assert samples == []
    assert "note 3" in _get(port, "/model_tickets.html", fetch_site="none")[1]


def test_the_preview_is_read_again_only_when_target_changes(
    project: Path, serve: Callable[[bool], int], samples: list[dict[str, Any]]
) -> None:
    port = serve(True)
    _get(port, "/model_tickets.html")
    _get(port, "/model_tickets.html")
    assert len(samples) == 1
    (project / "target" / "plan.json").write_text(
        json.dumps({"metadata": {}, "models": []}), encoding="utf-8"
    )
    _get(port, "/model_tickets.html")
    assert len(samples) == 2


def test_the_connection_is_closed_after_the_read(
    project: Path, serve: Callable[[bool], int]
) -> None:
    """A DuckDB file the UI kept open would refuse the operator's next `stel run`."""
    assert "note 3" in _get(serve(True), "/model_tickets.html")[1]
    path = str(project / "target" / "w.duckdb")
    opened = subprocess.run(
        [sys.executable, "-c", "import duckdb, sys; duckdb.connect(sys.argv[1]).close()", path],
        capture_output=True, timeout=60, check=False,
    )
    assert opened.returncode == 0


def test_an_empty_or_missing_table_says_so(
    serve: Callable[[bool], int], samples: list[dict[str, Any]]
) -> None:
    port = serve(True)
    assert "The table has no rows." in _get(port, "/model_empty_table.html")[1]
    assert "run `stel run` to build it" in _get(port, "/model_not_built.html")[1]
    assert [call["table"] for call in samples] == ["empty_table"]


# --- the reader on its own -------------------------------------------------


def _models(project: Path) -> dict[str, Any]:
    _, _, models = load_project(project)
    return {model.name: model for model in models}


def test_an_adapter_without_table_reads_says_so_and_connects_nothing(project: Path) -> None:
    """Snowflake declares no capability yet (ADR-0075), so it has no preview."""
    assert WarehouseCapability.TABULAR_READS not in adapter_capabilities("snowflake")
    opened = MagicMock(side_effect=AssertionError("connected"))
    found = PreviewReader(
        adapter_type="snowflake", supports_reads=False, open_adapter=opened,
        models=_models(project),
    ).preview("tickets", "t")
    assert found.message is not None
    assert "not supported on warehouse.type 'snowflake'" in found.message
    opened.assert_not_called()


def test_a_native_error_is_reported_by_its_type_only(
    project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def broken() -> Any:
        raise RuntimeError("alice@example.com in a native message")

    with caplog.at_level(logging.DEBUG):
        found = PreviewReader(
            adapter_type="duckdb", supports_reads=True, open_adapter=broken,
            models=_models(project),
        ).preview("tickets", "t")
    assert found == ModelPreview.note("The preview could not be read (RuntimeError).")
    assert "alice" not in caplog.text


def test_the_ui_builds_no_sql_of_its_own() -> None:
    """The read is the adapter's: neither module may grow a dialect of its own."""
    import stel.model_preview as preview_module
    import stel.ui as ui_module

    for module in (ui_module, preview_module):
        source = Path(module.__file__ or "").read_text(encoding="utf-8")
        assert re.search(r"\bSELECT\b[^\n]*\bFROM\b", source, re.IGNORECASE) is None
        assert "query_df" not in source and "execute(" not in source


# --- which columns a model withholds ---------------------------------------


@pytest.mark.parametrize(
    ("options", "permitted", "withheld"),
    [
        ({"text_field": "body"}, ["body", "id"], []),
        ({"text_field": "body", "output_field": "clean", "retain_input_text": True},
         ["clean", "id"], ["body", "BODY"]),
        ({"text_field": "body", "entities_field": "pii", "include_raw_text": True},
         ["body"], ["pii"]),
        ({"text_field": "body", "entities_field": "pii"}, ["pii"], []),
        ({"text_field": "body", "drop_fields": ["email"]}, ["body"], ["email"]),
        ({"text_field": "body", "keep_fields": ["id", "body"]}, ["id", "ID"], ["other"]),
    ],
)
def test_withheld_columns_follow_redact_pii_options(
    options: dict[str, Any], permitted: list[str], withheld: list[str]
) -> None:
    from stel.config.model import ModelConfig

    model = ModelConfig.model_validate({
        "name": "m", "depends_on": ["ref('u')"],
        "transform": {"type": "python", "module": "stel.text.transforms.redact_pii",
                      "options": options},
    })
    rule = withheld_columns(model)
    assert all(rule.permits(name) for name in permitted)
    assert not any(rule.permits(name) for name in withheld)


def test_no_permitted_column_carries_the_raw_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """Agreement with the transform itself: whatever `redact_pii.run` keeps, the
    columns the preview may read hold no raw text."""
    from stel.adapters import parse_warehouse_config
    from stel.config.model import ModelConfig
    from stel.text import pii as pii_module
    from stel.text.transforms import redact_pii
    from stel.transforms import TransformContext

    span = MagicMock(entity_type="EMAIL_ADDRESS", start=0, end=17, score=0.9)
    analyzer = MagicMock()
    analyzer.analyze = MagicMock(return_value=[span])
    pii_module._get_analyzer.cache_clear()
    pii_module._get_anonymizer.cache_clear()
    monkeypatch.setattr(pii_module, "_get_analyzer", lambda model="en_core_web_sm": analyzer)
    for options in (
        {"text_field": "body", "output_field": "clean", "retain_input_text": True,
         "entities_field": "pii", "include_raw_text": True},
        {"text_field": "body", "output_field": "clean", "entities_field": "pii"},
        {"text_field": "body", "entities_field": "pii", "include_raw_text": True},
    ):
        ctx = TransformContext(
            project_dir=Path("."), profile_name="t", target_name="dev",
            warehouse=parse_warehouse_config({"type": "duckdb", "path": "./t.duckdb"}),
            llm=None, options=options,
        )
        out = redact_pii.run({"upstream": pl.DataFrame({"id": [1], "body": [_RAW]})}, ctx)
        rule = withheld_columns(ModelConfig.model_validate({
            "name": "m", "depends_on": ["ref('u')"],
            "transform": {"type": "python", "module": "stel.text.transforms.redact_pii",
                          "options": options},
        }))
        for column in out.columns:
            if rule.permits(column):
                assert "alice@example.com" not in str(out[column][0]), (options, column)


def test_a_foreign_host_is_refused_before_any_read(
    serve: Callable[[bool], int], samples: list[dict[str, Any]]
) -> None:
    port = serve(True)
    conn = HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.putrequest("GET", "/model_tickets.html", skip_host=True)
        conn.putheader("Host", "evil.example")
        conn.putheader("Sec-Fetch-Site", "same-origin")
        conn.endheaders()
        assert conn.getresponse().status == 403
    finally:
        conn.close()
    assert samples == []


class _WideAdapter:
    """Enough of an adapter for `read_preview`: a 60-column table with one binary cell."""

    def __init__(self) -> None:
        self.names = [f"c{i}" for i in range(60)]
        self.asked: list[str] = []

    def relation_exists(self, table: str) -> bool:
        return True

    def read_table_schema(self, table: str) -> pl.DataFrame:
        return pl.DataFrame({name: pl.Series([], dtype=pl.Binary) for name in self.names})

    def read_table_sample(self, table: str, *, columns: Any, limit: int) -> pl.DataFrame:
        self.asked = list(columns)
        return pl.DataFrame({name: [b"\x00\x01<b>"] for name in columns})


def test_columns_past_the_cap_are_counted_not_read_and_binary_is_labelled() -> None:
    from stel.model_preview import PREVIEW_COLUMN_LIMIT, ColumnWithholding, read_preview

    adapter = _WideAdapter()
    found = read_preview(
        adapter,  # ty: ignore[invalid-argument-type]
        "wide",
        ColumnWithholding(allowed=None, denied=frozenset()),
    )
    assert adapter.asked == adapter.names[:PREVIEW_COLUMN_LIMIT]
    assert found.over_cap == tuple(adapter.names[PREVIEW_COLUMN_LIMIT:])
    assert found.rows[0][0].text == "<5 bytes>"
