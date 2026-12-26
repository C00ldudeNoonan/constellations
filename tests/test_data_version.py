"""`data_version` on each result row (issue #1104, ADR-0096).

An orchestrator refreshes what reads a model when this value differs from the
one it last delivered, so the two mistakes are not equal: a version that moves
for nothing costs a refresh, and one that stays put after a change loses it.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import duckdb
import polars as pl
import pytest
from click.testing import CliRunner

from stel.adapters import (
    StateScope,
    WarehouseAdapter,
    create_adapter,
    parse_warehouse_config,
)
from stel.adapters.bigquery import BigQueryAdapter
from stel.adapters.data_version import mint_data_version, read_data_version
from stel.adapters.duckdb import DuckDBAdapter
from stel.cli import cli
from stel.execution import data_version
from stel.execution.data_version import OUTPUT_WRITES, VersionedAdapter
from stel.runner import run_project
from tests.support_retrieval import materialize_upstream, sample_rows, write_project

pytestmark = pytest.mark.e2e

_PROFILE = (
    "shop:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
    "        type: duckdb\n        path: ./target/db.duckdb\n        schema: main\n"
)
_FILES = {
    "stel_project.yml": "name: shop\nversion: '0.1.0'\nprofile: shop\n",
    "profiles.yml": _PROFILE,
    "sources/src.yml": (
        "version: 2\nsources:\n  - name: docs\n    path: data/docs\n    file_pattern: '*.json'\n"
    ),
    "models/notes.yml": (
        "version: 2\nmodels:\n  - name: notes\n    source: ref('docs')\n"
        "    materialization: incremental\n"
        "    extraction:\n      backend: json\n      options:\n        fields: [note_id, body]\n"
    ),
    "models/pieces.yml": (
        "version: 2\nmodels:\n  - name: pieces\n    depends_on: [ref('notes')]\n"
        "    materialization: incremental\n    chunk:\n      text_field: body\n"
    ),
    "models/totals.yml": (
        "version: 2\nmodels:\n  - name: totals\n    depends_on: [ref('notes')]\n"
        "    materialization: full\n"
        "    transform:\n      type: python\n      module: transforms.totals\n"
    ),
    "transforms/totals.py": "def run(deps):\n    return deps['notes'].select('note_id')\n",
    "data/docs/d0.json": json.dumps({"note_id": "n0", "body": "alpha"}),
    "data/docs/d1.json": json.dumps({"note_id": "n1", "body": "beta"}),
}

@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    for name, text in _FILES.items():
        _write(root, name, text)
    return root


def _write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _build(project: Path, *args: str, exit_code: int = 0) -> dict[str, dict[str, Any]]:
    result = CliRunner().invoke(
        cli, ["--project-dir", str(project), args[0] if args else "build", "--json", *args[1:]]
    )
    assert result.exit_code == exit_code, result.output
    return {row["model_name"]: row for row in json.loads(result.stdout)["results"]}


def _versions(rows: dict[str, dict[str, Any]]) -> dict[str, str | None]:
    return {name: row["data_version"] for name, row in rows.items()}


def _warehouse(project: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(project / "target" / "db.duckdb"))


# --- what moves it -----------------------------------------------------------


@pytest.mark.parametrize("threads", ["1", "4"])
def test_a_rebuild_with_nothing_new_keeps_the_incremental_versions(
    project: Path, threads: str
) -> None:
    first = _versions(_build(project, "build", "--threads", threads))
    second = _versions(_build(project, "build", "--threads", threads))

    assert all(first.values()) and len(set(first.values())) == 3
    assert second["notes"] == first["notes"]
    assert second["pieces"] == first["pieces"]
    # `full` replaces its table every time, so it always reports a change.
    assert second["totals"] != first["totals"]


def test_a_full_scan_that_finds_nothing_keeps_the_version(project: Path) -> None:
    """Without its sync watermark the chunk model reads every parent row and then
    publishes an empty window, which must not count as a change."""
    before = _versions(_build(project))
    with _warehouse(project) as con:
        con.execute("DROP TABLE stel_sync_watermark")
    rows = _build(project)
    assert rows["pieces"]["status"] != "unchanged"
    assert rows["pieces"]["data_version"] == before["pieces"]


@pytest.mark.parametrize("change", ["added", "edited", "removed"])
def test_a_changed_document_moves_the_version(project: Path, change: str) -> None:
    before = _versions(_build(project))
    if change == "removed":
        (project / "data/docs/d1.json").unlink()
    else:
        name = "d2" if change == "added" else "d1"
        _write(project, f"data/docs/{name}.json", json.dumps({"note_id": name, "body": "new"}))
    after = _versions(_build(project))

    assert after["notes"] != before["notes"]
    assert after["pieces"] != before["pieces"]


def test_run_reports_the_version_build_would(project: Path) -> None:
    built = _versions(_build(project))
    assert _versions(_build(project, "run"))["notes"] == built["notes"]


# --- failures ----------------------------------------------------------------


def test_a_change_published_before_a_failure_is_still_reported_by_the_retry(
    project: Path,
) -> None:
    """The case ADR-0096 gives for not reporting "rows written in this run"."""
    first = _versions(_build(project))
    _write(project, "data/docs/d2.json", json.dumps({"note_id": "n2", "body": "new"}))
    good = (project / "transforms/totals.py").read_text(encoding="utf-8")
    _write(project, "transforms/totals.py", "def run(deps):\n    raise ValueError('no')\n")
    failed = _build(project, exit_code=1)
    _write(project, "transforms/totals.py", good)
    retry = _build(project)

    assert retry["notes"]["rows_written"] == 0
    assert retry["notes"]["data_version"] == failed["notes"]["data_version"]
    assert retry["notes"]["data_version"] != first["notes"]
    # It raised before it wrote, so its table and its version are the old ones.
    assert failed["totals"]["data_version"] == first["totals"]


def test_a_write_that_dies_has_already_moved_the_version(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Minted before the write: a process killed in it leaves the new version."""
    first = _versions(_build(project))
    _write(project, "data/docs/d2.json", json.dumps({"note_id": "n2", "body": "new"}))

    def die(*_args: Any, **_kwargs: Any) -> int:
        raise KeyboardInterrupt

    with monkeypatch.context() as patched:
        patched.setattr(DuckDBAdapter, "materialize_incremental_with_state", die)
        CliRunner().invoke(cli, ["--project-dir", str(project), "build", "--json"])

    with _warehouse(project) as con:
        stored = dict(con.execute("SELECT model_name, data_version FROM stel_data_version")
                      .fetchall())
    assert stored["notes"] != first["notes"]


def test_nothing_is_written_when_the_version_cannot_be_recorded(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _build(project)
    _write(project, "data/docs/d2.json", json.dumps({"note_id": "n2", "body": "new"}))

    def refuse(_adapter: WarehouseAdapter, _model_name: str) -> str:
        raise duckdb.Error("INSERT secret-sql")

    monkeypatch.setattr(data_version, "mint_data_version", refuse)
    rows = _build(project, exit_code=1)

    assert "data version could not be recorded" in rows["notes"]["errors"][0]
    assert "secret-sql" not in json.dumps(rows)
    with _warehouse(project) as con:
        assert con.execute("SELECT count(*) FROM notes").fetchone() == (2,)


def test_a_skipped_model_has_no_version(project: Path) -> None:
    _build(project)
    _write(project, "transforms/totals.py", "def run(deps):\n    raise ValueError('no')\n")
    _write(
        project,
        "models/after.yml",
        "version: 2\nmodels:\n  - name: after\n    depends_on: [ref('totals')]\n"
        "    materialization: full\n"
        "    transform:\n      type: python\n      module: transforms.after\n",
    )
    _write(project, "transforms/after.py", "def run(deps):\n    return deps['totals']\n")
    rows = _build(project, exit_code=1)
    assert rows["after"]["status"] == "skipped"
    assert rows["after"]["data_version"] is None


def test_a_model_published_before_versions_existed_gets_one_and_keeps_it(project: Path) -> None:
    _build(project)
    with _warehouse(project) as con:
        con.execute("DROP TABLE stel_data_version")
    first = _build(project)["notes"]
    assert first["rows_written"] == 0
    assert first["data_version"]
    assert _build(project)["notes"]["data_version"] == first["data_version"]


# --- search indexes ----------------------------------------------------------


def test_a_search_index_moves_only_when_its_rows_do(tmp_path: Path) -> None:
    """An index is not written through the adapter, so its stage records the version."""
    pytest.importorskip("lancedb")
    write_project(tmp_path)

    def version(rows: pl.DataFrame) -> str | None:
        materialize_upstream(tmp_path, rows)
        return run_project(tmp_path, select="context_search")[0].data_version

    first = version(sample_rows())
    assert first
    assert version(sample_rows()) == first

    changed = version(sample_rows(version=2))
    assert changed != first
    removed = version(sample_rows(version=2).head(1))
    assert removed not in (first, changed)

    rebuilt = run_project(tmp_path, select="context_search", full_refresh=True)[0].data_version
    assert rebuilt not in (first, changed, removed)


# --- the adapter -------------------------------------------------------------


def test_every_adapter_method_that_takes_a_table_is_classified() -> None:
    """A new write method that nobody lists here would change rows and report
    nothing, so it fails this test until someone says which it is."""
    reads = {
        "read_table",
        "read_table_sample",
        "read_table_schema",
        "relation_exists",
        "row_count",
        "schema_for",
        "table_column_names",
        "table_content_fingerprint",
        "table_ref",
        "table_snapshot",
    }
    takes_table = {
        name
        for cls in (WarehouseAdapter, DuckDBAdapter, BigQueryAdapter)
        for name, member in inspect.getmembers(cls, inspect.isfunction)
        if not name.startswith("_")
        and {"table", "old"} & set(inspect.signature(member).parameters)
        and name != "rekey_state_scope"  # moves state rows, not a model's
    }
    assert takes_table == reads | set(OUTPUT_WRITES)


@pytest.mark.parametrize("name", sorted(OUTPUT_WRITES))
def test_the_version_is_recorded_once_and_before_the_write(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def mint(_adapter: WarehouseAdapter, _model_name: str) -> str:
        calls.append("mint")
        return "v"

    monkeypatch.setattr(data_version, "mint_data_version", mint)

    class Recorder:
        def __getattr__(self, method: str) -> Any:
            def call(*_args: Any, **_kwargs: Any) -> str:
                calls.append(method)
                return "v"

            return call

    adapter = VersionedAdapter(cast(WarehouseAdapter, Recorder()), "notes")
    arguments: dict[str, Any] = {}
    positional: tuple[Any, ...] = ("notes",)
    if name in ("materialize_incremental", "materialize_incremental_with_state", "append_rows"):
        positional = ("notes", pl.DataFrame({"a": [1]}))
    elif name.startswith("delete_"):
        arguments = {"keys": ["a"]}
    elif name == "replace_children":
        arguments = {"parent_ids": ["a"], "new_rows": pl.DataFrame()}
    getattr(adapter, name)(*positional, **arguments)
    getattr(adapter, name)(*positional, **arguments)

    assert calls == ["mint", name, name]


def test_a_call_with_nothing_in_it_records_no_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = MagicMock()
    mint = MagicMock()
    monkeypatch.setattr(data_version, "mint_data_version", mint)
    versioned = VersionedAdapter(adapter, "notes")
    empty = pl.DataFrame()
    versioned.materialize_incremental("notes", empty, key_col="a")
    versioned.materialize_incremental_with_state("notes", empty, key_col="a")
    versioned.append_rows("notes", empty)
    versioned.replace_children("notes", parent_ids=[], new_rows=empty)
    versioned.delete_rows("notes", key_col="a", keys=[])
    versioned.delete_rows_and_state("notes", key_col="a", keys=[], state_record_keys=["x"])
    versioned.delete_guarded_extraction_rows("notes", keys=[])

    assert len(adapter.mock_calls) == 7
    mint.assert_not_called()


def test_the_table_holds_one_hidden_row_per_model(tmp_path: Path) -> None:
    config = parse_warehouse_config({"type": "duckdb", "path": str(tmp_path / "w.duckdb")})
    with create_adapter(config, project_dir=tmp_path) as adapter:
        assert read_data_version(adapter, "notes") is None
        minted = [mint_data_version(adapter, "notes") for _ in range(3)]
        other = mint_data_version(adapter, "other")

        assert len({*minted, other}) == 4
        assert read_data_version(adapter, "notes") == minted[-1]
        assert read_data_version(adapter, "other") == other
        table = adapter.table_ref("stel_data_version")
        assert adapter.rows(f"SELECT count(*) FROM {table}") == [(2,)]
        assert adapter.list_tables() == []
        assert adapter.fetch_state(StateScope("notes")) == {}
