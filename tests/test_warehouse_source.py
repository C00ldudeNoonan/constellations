"""Warehouse-table document source (issue #322).

Rows of a relation as documents: identity from `key_column`, change detection
from a row fingerprint, `--source-filter` composition through `path_columns`.
The design's promise is that the existing incremental machinery works
unchanged — the end-to-end tests here assert exactly that (skip, re-extract,
prune) over a table instead of a directory.
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest
from click.testing import CliRunner

from stel import runner as runner_module
from stel.adapters import create_adapter, parse_warehouse_config
from stel.adapters.duckdb import DuckDBAdapter
from stel.cli import cli
from stel.config.loader import ConfigError
from stel.config.profile import WarehouseConfig
from stel.config.source import SourceConfig, validate_relation_name
from stel.freshness import check_freshness
from stel.profile import ProfileError
from stel.runner import RunError, run_project
from stel.sources import (
    DocumentRef,
    SourceError,
    SourceRootError,
    SourceRootProblem,
    get_document_source,
)
from stel.sources.warehouse import WarehouseDocumentSource

# Runs a whole project or opens a retrieval store, so it belongs to the
# `e2e` tier (issue #518). `test_test_tiers.py` fails if a file that
# does either is missing this.
pytestmark = pytest.mark.e2e

# ─── config surface ─────────────────────────────────────────────────────────


def _source(**overrides: object) -> SourceConfig:
    values: dict[str, object] = {
        "name": "reddit_rows",
        "path": "warehouse://rawdata.reddit_posts",
        "key_column": "post_id",
    }
    values.update(overrides)
    return SourceConfig.model_validate(values)


def test_warehouse_source_requires_a_key_column() -> None:
    with pytest.raises(ValueError, match="must declare `key_column:`"):
        _source(key_column=None)


def test_key_column_outside_a_warehouse_source_is_rejected() -> None:
    with pytest.raises(ValueError, match="apply only to warehouse://"):
        _source(path="data/docs")


def test_object_source_knobs_are_rejected_when_set() -> None:
    # Silently ignoring `file_pattern:` on a relation would let a filtering
    # intent pass validation while filtering nothing.
    with pytest.raises(ValueError, match="does not apply"):
        _source(file_pattern="*.json")


def test_path_columns_must_not_repeat_the_key() -> None:
    with pytest.raises(ValueError, match="must not repeat the key column"):
        _source(path_columns=["post_id"])


def test_relation_names_are_validated_per_part() -> None:
    validate_relation_name("table")
    validate_relation_name("schema.table")
    # The leading part may be a BigQuery project (dashes are legal there).
    validate_relation_name("econ-data-project-478800.dataset.table")
    for bad in ("bad-table", "schema.bad-table", "a.b.c.d", "", "sch ema.t"):
        with pytest.raises(ValueError):
            validate_relation_name(bad)


def test_dispatch_without_a_resolved_warehouse_is_a_source_error() -> None:
    with pytest.raises(SourceError, match="resolved warehouse config"):
        get_document_source("warehouse://a.b")


# ─── discovery, identity, fetch ─────────────────────────────────────────────


@pytest.fixture
def warehouse(tmp_path: Path) -> WarehouseConfig:
    db = tmp_path / "wh.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE SCHEMA rawdata")
    con.execute(
        "CREATE TABLE rawdata.reddit_posts AS SELECT * FROM (VALUES "
        "('p1','wallstreetbets','first post text'),"
        "('p2','economics','second post text'),"
        "('p3','wallstreetbets','third post text')"
        ") t(post_id, subreddit, selftext)"
    )
    con.close()
    return parse_warehouse_config(
        {"type": "duckdb", "path": str(db), "schema": "main"}
    )


def _discover(
    warehouse: WarehouseConfig, tmp_path: Path, source: SourceConfig
) -> tuple[WarehouseDocumentSource, list[DocumentRef]]:
    backend = WarehouseDocumentSource(warehouse, tmp_path)
    return backend, backend.discover(source, tmp_path)


def test_rows_become_documents_with_stable_identity(
    warehouse: WarehouseConfig, tmp_path: Path
) -> None:
    source = _source(path_columns=["subreddit"])

    _, first = _discover(warehouse, tmp_path, source)
    _, second = _discover(warehouse, tmp_path, source)

    assert [r.relative_path for r in first] == [
        "wallstreetbets/p1",
        "economics/p2",
        "wallstreetbets/p3",
    ]
    # Identity is deterministic across discoveries — the incremental contract.
    assert [(r.document_id, r.content_hash) for r in first] == [
        (r.document_id, r.content_hash) for r in second
    ]
    assert first[0].source_uri == (
        "warehouse://rawdata.reddit_posts#post_id=p1"
    )


def test_a_changed_row_changes_only_its_own_hash(
    warehouse: WarehouseConfig, tmp_path: Path
) -> None:
    source = _source()
    _, before = _discover(warehouse, tmp_path, source)

    con = duckdb.connect(str(tmp_path / "wh.duckdb"))
    con.execute(
        "UPDATE rawdata.reddit_posts SET selftext = 'edited' "
        "WHERE post_id = 'p2'"
    )
    con.close()
    _, after = _discover(warehouse, tmp_path, source)

    by_id_before = {r.document_id: r.content_hash for r in before}
    by_id_after = {r.document_id: r.content_hash for r in after}
    changed = [
        document_id
        for document_id, content_hash in by_id_after.items()
        if by_id_before[document_id] != content_hash
    ]
    assert len(changed) == 1


def test_fetch_serves_the_discovered_snapshot_as_plain_json(
    warehouse: WarehouseConfig, tmp_path: Path
) -> None:
    backend, refs = _discover(warehouse, tmp_path, _source())

    work_dir = tmp_path / "scratch"
    local = backend.fetch(refs[0], work_dir)

    payload = json.loads(local.read_text(encoding="utf-8"))
    assert payload == {
        "post_id": "p1",
        "subreddit": "wallstreetbets",
        "selftext": "first post text",
    }


def test_fetch_rejects_a_ref_from_another_discovery(
    warehouse: WarehouseConfig, tmp_path: Path
) -> None:
    # The snapshot rule: extraction consumes what discovery saw, never a
    # re-query of a table that may have moved since.
    _, refs = _discover(warehouse, tmp_path, _source())
    fresh_backend = WarehouseDocumentSource(warehouse, tmp_path)

    with pytest.raises(SourceError, match="not part of this run's discovery"):
        fresh_backend.fetch(refs[0], tmp_path / "scratch")


def test_typed_values_render_as_plain_json(tmp_path: Path) -> None:
    db = tmp_path / "typed.duckdb"
    con = duckdb.connect(str(db))
    con.execute(
        "CREATE TABLE events AS SELECT 'e1' AS event_id, "
        "TIMESTAMP '2026-03-14 09:30:00' AS at, "
        "DECIMAL '12.30' AS amount"
    )
    con.close()
    warehouse = parse_warehouse_config(
        {"type": "duckdb", "path": str(db), "schema": "main"}
    )
    source = _source(path="warehouse://events", key_column="event_id")

    backend, refs = _discover(warehouse, tmp_path, source)
    payload = json.loads(
        backend.fetch(refs[0], tmp_path / "scratch").read_text(encoding="utf-8")
    )

    assert payload["at"] == "2026-03-14T09:30:00"
    # Decimals become strings at the warehouse's declared scale (DuckDB's
    # bare DECIMAL is (18,3)): a JSON float would silently round them.
    assert payload["amount"] == "12.300"


# ─── malformed relations are loud ───────────────────────────────────────────


def test_null_keys_are_a_hard_error(
    warehouse: WarehouseConfig, tmp_path: Path
) -> None:
    con = duckdb.connect(str(tmp_path / "wh.duckdb"))
    con.execute(
        "INSERT INTO rawdata.reddit_posts VALUES (NULL, 'economics', 'x')"
    )
    con.close()

    with pytest.raises(SourceError, match="null `post_id`"):
        _discover(warehouse, tmp_path, _source())


def test_duplicate_keys_are_a_hard_error(
    warehouse: WarehouseConfig, tmp_path: Path
) -> None:
    con = duckdb.connect(str(tmp_path / "wh.duckdb"))
    con.execute(
        "INSERT INTO rawdata.reddit_posts VALUES ('p1', 'economics', 'dupe')"
    )
    con.close()

    with pytest.raises(SourceError, match="duplicate `post_id`"):
        _discover(warehouse, tmp_path, _source())


def test_missing_columns_fail_before_any_row_is_processed(
    warehouse: WarehouseConfig, tmp_path: Path
) -> None:
    with pytest.raises(SourceError, match="no column"):
        _discover(warehouse, tmp_path, _source(key_column="nonexistent"))


def test_the_row_cap_refuses_rather_than_truncates(
    warehouse: WarehouseConfig, tmp_path: Path
) -> None:
    # Truncation would silently drop documents; the object sources refuse for
    # the same reason.
    with pytest.raises(SourceError, match="more than 2 rows"):
        _discover(warehouse, tmp_path, _source(max_objects=2))


def test_freshness_scan_reports_row_count_and_no_mtime(
    warehouse: WarehouseConfig, tmp_path: Path
) -> None:
    backend = WarehouseDocumentSource(warehouse, tmp_path)

    scan = backend.scan(_source(), tmp_path)

    assert scan.file_count == 3
    assert scan.newest_epoch is None


def test_read_relation_rejects_hostile_names(tmp_path: Path) -> None:
    cfg = parse_warehouse_config(
        {"type": "duckdb", "path": str(tmp_path / "q.duckdb"), "schema": "main"}
    )
    with create_adapter(cfg) as adapter:
        with pytest.raises(ValueError, match="invalid"):
            adapter.read_relation("rawdata.posts; DROP TABLE x")


# ─── end to end: table → extraction → chunk ─────────────────────────────────


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "proj"
    (project / "models").mkdir(parents=True)
    (project / "sources").mkdir()
    (project / "target").mkdir()

    (project / "stel_project.yml").write_text(
        "name: whsrc\nversion: '0.1.0'\nprofile: whsrc\n"
    )
    (project / "profiles.yml").write_text(
        "whsrc:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
        "        type: duckdb\n        path: ./target/db.duckdb\n"
        "        schema: main\n"
    )
    (project / "sources" / "src.yml").write_text(
        "version: 2\nsources:\n  - name: reddit_rows\n"
        "    path: warehouse://rawdata.reddit_posts\n"
        "    key_column: post_id\n    path_columns: [subreddit]\n"
    )
    (project / "models" / "models.yml").write_text(
        "version: 2\nmodels:\n"
        "  - name: post_registry\n"
        "    source: ref('reddit_rows')\n"
        "    extraction:\n      backend: json\n      options:\n"
        "        fields: [post_id, subreddit, selftext]\n"
        "    materialization: incremental\n"
    )
    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    con.execute("CREATE SCHEMA rawdata")
    con.execute(
        "CREATE TABLE rawdata.reddit_posts AS SELECT * FROM (VALUES "
        "('p1','wallstreetbets','first post text'),"
        "('p2','economics','second post text'),"
        "('p3','wallstreetbets','third post text')"
        ") t(post_id, subreddit, selftext)"
    )
    con.close()
    return project


def _registry(project: Path) -> pl.DataFrame:
    con = duckdb.connect(str(project / "target" / "db.duckdb"), read_only=True)
    try:
        relation = con.sql(
            "SELECT post_id, subreddit, selftext, source_uri "
            'FROM "db".main.post_registry ORDER BY post_id'
        )
        assert relation is not None
        return relation.pl()
    finally:
        con.close()


def test_table_rows_flow_through_extraction(tmp_path: Path) -> None:
    project = _project(tmp_path)

    results = {r.model_name: r for r in run_project(project)}

    assert results["post_registry"].documents_processed == 3
    registry = _registry(project)
    assert registry.height == 3
    assert registry["source_uri"].to_list()[0].startswith(
        "warehouse://rawdata.reddit_posts#post_id="
    )


def test_memory_backend_never_stages_warehouse_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """#734: warehouse prose never crosses the local document-file boundary."""
    project = _project(tmp_path)
    sentinel = "warehouse-private-payload-734"
    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    con.execute("UPDATE rawdata.reddit_posts SET selftext = ? WHERE post_id = 'p1'", [sentinel])
    con.close()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    caplog.set_level(logging.DEBUG)
    models = project / "models" / "models.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace("backend: json", "backend: json_memory"),
        encoding="utf-8",
    )

    def forbidden_fetch(*args: object, **kwargs: object) -> None:
        raise AssertionError("warehouse rows must not be staged")

    monkeypatch.setattr(WarehouseDocumentSource, "fetch", forbidden_fetch)
    first = {r.model_name: r for r in run_project(project)}
    assert first["post_registry"].documents_processed == 3
    assert _registry(project)["selftext"].to_list() == [
        sentinel, "second post text", "third post text"
    ]
    second = {r.model_name: r for r in run_project(project)}
    assert second["post_registry"].documents_skipped == 3
    assert sentinel not in caplog.text
    for path in scratch.rglob("*"):
        if path.is_file():
            assert sentinel.encode() not in path.read_bytes()
    for path in (project / "target").rglob("*"):
        if path.is_file() and path.suffix != ".duckdb":
            assert sentinel.encode() not in path.read_bytes()


def test_memory_backend_malformed_input_is_sanitized_and_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """#734: a failed snapshot never leaks or advances its state."""
    project = _project(tmp_path)
    models = project / "models" / "models.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace("backend: json", "backend: json_memory"),
        encoding="utf-8",
    )
    original = WarehouseDocumentSource.fetch_bytes

    def malformed(self: WarehouseDocumentSource, ref: DocumentRef) -> bytes:
        if ref.relative_path.endswith("p1"):
            return b"private-malformed-sentinel {"
        return original(self, ref)

    caplog.set_level(logging.DEBUG)
    with monkeypatch.context() as patch:
        patch.setattr(WarehouseDocumentSource, "fetch_bytes", malformed)
        failed = {r.model_name: r for r in run_project(project)}["post_registry"]
    assert failed.rows_written == 2
    assert "private-malformed-sentinel" not in caplog.text
    assert "private-malformed-sentinel" not in str(failed)
    retry = {r.model_name: r for r in run_project(project)}["post_registry"]
    assert retry.documents_processed == 1
    assert retry.documents_skipped == 2


def test_memory_backend_interrupted_run_retries_and_empty_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#734: interruption does not record unpublished rows; an empty source prunes."""
    project = _project(tmp_path)
    models = project / "models" / "models.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace("backend: json", "backend: json_memory"),
        encoding="utf-8",
    )

    def interrupted(self: WarehouseDocumentSource, ref: DocumentRef) -> bytes:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(WarehouseDocumentSource, "fetch_bytes", interrupted)
        with pytest.raises(KeyboardInterrupt):
            run_project(project)
    retry = {r.model_name: r for r in run_project(project)}["post_registry"]
    assert retry.documents_processed == 3
    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    con.execute("DELETE FROM rawdata.reddit_posts")
    con.close()
    empty = {r.model_name: r for r in run_project(project)}["post_registry"]
    assert empty.documents_deleted == 3
    assert _registry(project).is_empty()


@pytest.mark.parametrize("invalid", ["local_source", "post_extract", "source_override"])
def test_memory_backend_invalid_configuration_precedes_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    """#734: invalid memory extraction cannot start warehouse work."""
    project = _project(tmp_path)
    models = project / "models" / "models.yml"
    text = models.read_text(encoding="utf-8").replace("backend: json", "backend: json_memory")
    if invalid == "post_extract":
        text = text.replace("      options:", "      post_extract: hooks.process\n      options:")
    elif invalid == "local_source":
        source = project / "sources" / "src.yml"
        source.write_text(
            "version: 2\nsources:\n  - name: reddit_rows\n    path: data\n",
            encoding="utf-8",
        )
    else:
        profile = project / "profiles.yml"
        profile.write_text(
            profile.read_text(encoding="utf-8")
            + "      source_paths:\n        reddit_rows: data\n",
            encoding="utf-8",
        )
    models.write_text(text, encoding="utf-8")

    def forbidden_adapter(*args: object, **kwargs: object) -> None:
        raise AssertionError("adapter opened before validation")

    monkeypatch.setattr("stel.runner.create_adapter", forbidden_adapter)
    with pytest.raises((ConfigError, ProfileError), match=r"source_paths|json_memory"):
        run_project(project)


@pytest.mark.parametrize("command", ["run", "build"])
def test_writer_claim_spans_discovery_and_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """#741: both runner entrypoints hold the writer before discovering any source."""
    active = False
    events: list[str] = []
    discover = runner_module._discover_sources
    publish = DuckDBAdapter.materialize_incremental_with_state

    @contextmanager
    def claim(self: DuckDBAdapter) -> Iterator[None]:
        nonlocal active
        assert not active
        active = True
        events.append("claim")
        try:
            yield
        finally:
            active = False
            events.append("release")

    def discover_claimed(*args: Any, **kwargs: Any) -> Any:
        assert active
        events.append("discover")
        return discover(*args, **kwargs)

    def publish_claimed(self: DuckDBAdapter, *args: Any, **kwargs: Any) -> int:
        assert active
        events.append("publish")
        return publish(self, *args, **kwargs)

    monkeypatch.setattr(DuckDBAdapter, "writer_claim", claim)
    monkeypatch.setattr(runner_module, "_discover_sources", discover_claimed)
    monkeypatch.setattr(DuckDBAdapter, "materialize_incremental_with_state", publish_claimed)
    result = CliRunner().invoke(cli, ["--project-dir", str(_project(tmp_path)), command])
    assert result.exit_code == 0, result.output
    assert events[0] == "claim" and events[-1] == "release"
    assert events.index("claim") < events.index("discover") < events.index("publish")
    assert not active


@pytest.mark.parametrize("backend", ["json", "json_memory"])
def test_guarded_source_deletion_refuses_before_rows_or_state_change(
    tmp_path: Path, backend: str
) -> None:
    """#741: a partial source must not silently prune a published corpus."""
    project = _project(tmp_path)
    models = project / "models" / "models.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace(
            "backend: json\n", f"backend: {backend}\n      on_source_deletion: guard\n"
        ),
        encoding="utf-8",
    )
    run_project(project)
    before = _registry(project)
    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    state_before = con.execute("SELECT * FROM main.stel_state ORDER BY record_key").fetchall()
    con.execute("DELETE FROM rawdata.reddit_posts WHERE post_id = 'p2'")
    con.execute("UPDATE rawdata.reddit_posts SET selftext = 'changed' WHERE post_id = 'p1'")
    con.close()
    with pytest.raises(RunError, match="deletion") as error:
        run_project(project)
    assert "p2" not in str(error.value)
    assert _registry(project).equals(before)
    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    assert (
        con.execute("SELECT * FROM main.stel_state ORDER BY record_key").fetchall() == state_before
    )
    con.close()
    # The same source change under the legacy policy really does delete: the
    # test above would catch the incident rather than only checking the setup.
    models.write_text(
        models.read_text(encoding="utf-8").replace(
            "on_source_deletion: guard", "on_source_deletion: delete"
        ),
        encoding="utf-8",
    )
    result = run_project(project)[0]
    assert result.documents_deleted == 1
    assert _registry(project)["post_id"].to_list() == ["p1", "p3"]


def test_guarded_deletion_approval_is_bound_to_discovered_snapshot(tmp_path: Path) -> None:
    """#741: approval for one snapshot cannot authorize a changed snapshot."""
    project = _project(tmp_path)
    models = project / "models" / "models.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace(
            "backend: json\n", "backend: json\n      on_source_deletion: guard\n"
        ),
        encoding="utf-8",
    )
    run_project(project)
    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    con.execute("DELETE FROM rawdata.reddit_posts WHERE post_id = 'p2'")
    con.close()
    with pytest.raises(RunError, match="source deletion") as refusal:
        run_project(project)
    token = re.search(r"snapshot ([0-9a-f]{64})", str(refusal.value))
    assert token is not None

    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    con.execute("INSERT INTO rawdata.reddit_posts VALUES ('p2', 'economics', 'second post text')")
    con.execute("DELETE FROM rawdata.reddit_posts WHERE post_id = 'p3'")
    con.close()
    with pytest.raises(RunError, match="source deletion"):
        run_project(project, deletion_approvals={"post_registry": token.group(1)})
    assert _registry(project).height == 3

    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    con.execute(
        "INSERT INTO rawdata.reddit_posts VALUES ('p3', 'wallstreetbets', 'third post text')"
    )
    con.execute("DELETE FROM rawdata.reddit_posts WHERE post_id = 'p2'")
    con.execute("UPDATE rawdata.reddit_posts SET selftext = 'edited' WHERE post_id = 'p1'")
    con.close()
    with pytest.raises(RunError, match="source deletion") as stale:
        run_project(project, deletion_approvals={"post_registry": token.group(1)})
    assert _registry(project).height == 3
    revised = re.search(r"snapshot ([0-9a-f]{64})", str(stale.value))
    assert revised is not None and revised.group(1) != token.group(1)
    result = run_project(project, deletion_approvals={"post_registry": revised.group(1)})[0]
    assert result.documents_deleted == 1
    assert _registry(project)["post_id"].to_list() == ["p1", "p3"]


def test_guarded_source_refuses_inconsistent_target_and_state(tmp_path: Path) -> None:
    """#741: an existing target with an incomplete baseline is not a first run."""
    project = _project(tmp_path)
    models = project / "models" / "models.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace(
            "backend: json\n", "backend: json\n      on_source_deletion: guard\n"
        ),
        encoding="utf-8",
    )
    run_project(project)
    before = _registry(project)
    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    row = con.execute("SELECT record_key FROM main.stel_state LIMIT 1").fetchone()
    assert row is not None
    key = row[0]
    con.execute("DELETE FROM main.stel_state WHERE record_key = ?", [key])
    con.close()
    with pytest.raises(RunError, match="target and state disagree"):
        run_project(project)
    assert _registry(project).equals(before)
    with pytest.raises(RunError, match="cannot run with --full-refresh"):
        run_project(project, full_refresh=True)
    assert _registry(project).equals(before)


def test_guarded_source_refuses_duplicate_target_rows(tmp_path: Path) -> None:
    """#741: identical duplicate rows must not collapse into a valid baseline."""
    project = _project(tmp_path)
    models = project / "models" / "models.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace(
            "backend: json\n", "backend: json\n      on_source_deletion: guard\n"
        ),
        encoding="utf-8",
    )
    run_project(project)
    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    con.execute("INSERT INTO main.post_registry SELECT * FROM main.post_registry LIMIT 1")
    con.close()
    before = _registry(project)
    with pytest.raises(RunError, match="duplicate target identities"):
        run_project(project)
    assert _registry(project).equals(before)


def test_guarded_delete_rechecks_duplicate_target_in_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#741: a duplicate introduced after the first baseline check blocks deletion."""
    project = _project(tmp_path)
    models = project / "models" / "models.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace(
            "backend: json\n", "backend: json\n      on_source_deletion: guard\n"
        ),
        encoding="utf-8",
    )
    run_project(project)
    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    con.execute("DELETE FROM rawdata.reddit_posts WHERE post_id = 'p2'")
    con.close()
    with pytest.raises(RunError) as refusal:
        run_project(project)
    token = re.search(r"snapshot ([0-9a-f]{64})", str(refusal.value))
    assert token is not None
    original = DuckDBAdapter.delete_guarded_extraction_rows

    def duplicate_target(self: DuckDBAdapter, table: str, **kwargs: Any) -> int:
        self.connection.execute(
            "INSERT INTO main.post_registry SELECT * FROM main.post_registry LIMIT 1"
        )
        return original(self, table, **kwargs)

    monkeypatch.setattr(DuckDBAdapter, "delete_guarded_extraction_rows", duplicate_target)
    with pytest.raises(RunError, match="could not verify"):
        run_project(project, deletion_approvals={"post_registry": token.group(1)})
    assert _registry(project).height == 4


def test_guarded_full_refresh_is_rejected_before_source_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project(tmp_path)
    models = project / "models" / "models.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace(
            "backend: json\n", "backend: json\n      on_source_deletion: guard\n"
        ),
        encoding="utf-8",
    )

    def forbidden_discovery(*args: object, **kwargs: object) -> None:
        raise AssertionError("source discovery ran before rejecting full refresh")

    monkeypatch.setattr(WarehouseDocumentSource, "discover", forbidden_discovery)
    with pytest.raises(RunError, match="cannot run with --full-refresh"):
        run_project(project, full_refresh=True)


def test_invalid_deletion_approvals_fail_before_opening_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project(tmp_path)
    models = project / "models" / "models.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace(
            "backend: json\n", "backend: json\n      on_source_deletion: guard\n"
        ),
        encoding="utf-8",
    )

    def forbidden_adapter(*args: object, **kwargs: object) -> None:
        raise AssertionError("adapter opened before validating the approval")

    monkeypatch.setattr("stel.runner.create_adapter", forbidden_adapter)
    with pytest.raises(RunError, match="Invalid source deletion approval"):
        run_project(project, deletion_approvals={"post_registry": "not-a-sha"})
    with pytest.raises(RunError, match="outside the selection"):
        run_project(project, select="reddit_rows", deletion_approvals={"post_registry": "0" * 64})


def test_guarded_approval_refuses_state_changed_before_atomic_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#741: a state change after approval must not delete the newer record."""
    project = _project(tmp_path)
    models = project / "models" / "models.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace(
            "backend: json\n", "backend: json\n      on_source_deletion: guard\n"
        ),
        encoding="utf-8",
    )
    run_project(project)
    before = _registry(project)
    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    con.execute("DELETE FROM rawdata.reddit_posts WHERE post_id = 'p2'")
    con.close()
    with pytest.raises(RunError) as refusal:
        run_project(project)
    token = re.search(r"snapshot ([0-9a-f]{64})", str(refusal.value))
    assert token is not None
    original = DuckDBAdapter.delete_guarded_extraction_rows

    def concurrent_change(self: DuckDBAdapter, table: str, **kwargs: Any) -> int:
        key = kwargs["keys"][0]
        self.connection.execute(
            "UPDATE main.stel_state SET input_fingerprint = 'newer' WHERE record_key = ?",
            [key],
        )
        return original(self, table, **kwargs)

    monkeypatch.setattr(DuckDBAdapter, "delete_guarded_extraction_rows", concurrent_change)
    with pytest.raises(RunError, match="could not verify"):
        run_project(project, deletion_approvals={"post_registry": token.group(1)})
    assert _registry(project).equals(before)


@pytest.mark.parametrize("command", ["run", "build"])
def test_guarded_deletion_requires_explicit_snapshot_approval(tmp_path: Path, command: str) -> None:
    """#741: the CLI must approve exactly the snapshot it will reconcile."""
    project = _project(tmp_path)
    models = project / "models" / "models.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace(
            "backend: json\n", "backend: json\n      on_source_deletion: guard\n"
        ),
        encoding="utf-8",
    )
    run_project(project)
    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    con.execute("DELETE FROM rawdata.reddit_posts WHERE post_id = 'p2'")
    con.close()
    runner = CliRunner()
    args = ["--project-dir", str(project), command]
    refused = runner.invoke(cli, args)
    assert refused.exit_code != 0
    match = re.search(r"snapshot ([0-9a-f]{64})", refused.output)
    assert match is not None
    assert "p2" not in refused.output
    assert _registry(project).height == 3
    approved = runner.invoke(
        cli, [*args, "--approve-source-deletions", f"post_registry={match.group(1)}"]
    )
    assert approved.exit_code == 0, approved.output
    assert _registry(project)["post_id"].to_list() == ["p1", "p3"]


@pytest.mark.parametrize("backend", ["json", "json_memory"])
def test_incremental_contract_over_rows(tmp_path: Path, backend: str) -> None:
    """The design's promise: skip, re-extract, prune — machinery unchanged."""
    project = _project(tmp_path)
    models = project / "models" / "models.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace("backend: json", f"backend: {backend}"),
        encoding="utf-8",
    )
    run_project(project)

    # Unchanged table: everything skips.
    rerun = {r.model_name: r for r in run_project(project)}
    assert rerun["post_registry"].documents_skipped == 3
    assert rerun["post_registry"].documents_processed == 0

    # One row edited, one deleted: one re-extracts, one prunes.
    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    con.execute(
        "UPDATE rawdata.reddit_posts SET selftext = 'edited' "
        "WHERE post_id = 'p2'"
    )
    con.execute("DELETE FROM rawdata.reddit_posts WHERE post_id = 'p3'")
    con.close()

    third = {r.model_name: r for r in run_project(project)}
    assert third["post_registry"].documents_processed == 1
    assert third["post_registry"].documents_skipped == 1
    assert third["post_registry"].documents_deleted == 1
    assert _registry(project).height == 2


def test_switching_to_memory_preserves_source_identity_and_reprocesses(tmp_path: Path) -> None:
    """#734: opting in changes extraction code, not warehouse row identity."""
    project = _project(tmp_path)
    run_project(project)
    db = project / "target" / "db.duckdb"
    with duckdb.connect(str(db), read_only=True) as con:
        before = con.execute(
            "SELECT post_id, document_id, content_hash FROM main.post_registry ORDER BY post_id"
        ).fetchall()
    models = project / "models" / "models.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace("backend: json", "backend: json_memory"),
        encoding="utf-8",
    )
    result = {r.model_name: r for r in run_project(project)}["post_registry"]
    with duckdb.connect(str(db), read_only=True) as con:
        after = con.execute(
            "SELECT post_id, document_id, content_hash FROM main.post_registry ORDER BY post_id"
        ).fetchall()
    assert result.documents_processed == 3
    assert result.documents_skipped == 0
    assert after == before


def test_source_filter_scopes_rows_by_path_columns(tmp_path: Path) -> None:
    """`--source-filter 'wallstreetbets/*'` addresses a row subset the same
    way it addresses an object prefix — the partition seam for orchestrators
    (astrolabe #167 shape) with no new concept."""
    project = _project(tmp_path)

    results = {
        r.model_name: r
        for r in run_project(project, source_filter=["wallstreetbets/*"])
    }

    assert results["post_registry"].documents_processed == 2
    assert set(_registry(project)["subreddit"].to_list()) == {"wallstreetbets"}


# ─── review follow-ups (PR #330) ────────────────────────────────────────────


def test_read_relation_limit_bounds_the_query(tmp_path: Path) -> None:
    """The cap bounds the transfer, not just the post-hoc height check."""
    cfg = parse_warehouse_config(
        {"type": "duckdb", "path": str(tmp_path / "b.duckdb"), "schema": "main"}
    )
    with create_adapter(cfg) as adapter:
        adapter.execute("CREATE TABLE main.wide AS SELECT * FROM range(100)")

        assert adapter.read_relation("main.wide", limit=5).height == 5


def test_a_missing_relation_is_a_source_error_not_a_traceback(
    warehouse: WarehouseConfig, tmp_path: Path
) -> None:
    """Native driver exceptions must not reach users raw.

    DuckDB's CatalogException carries SQL text and engine suggestions; the
    boundary converts it to an actionable message that names the relation
    without replaying the engine's diagnostics.
    """
    source = _source(path="warehouse://rawdata.nonexistent")

    with pytest.raises(SourceRootError, match=r"cannot read 'rawdata\.nonexistent'") as error:
        _discover(warehouse, tmp_path, source)
    assert error.value.problem is SourceRootProblem.MISSING
    assert "SELECT" not in str(error.value)


def test_a_bare_relation_name_addresses_the_active_schema(
    tmp_path: Path,
) -> None:
    """`warehouse://events` means the target's schema, not the connection
    default — otherwise the resolution would depend on driver defaults the
    profile never chose."""
    db = tmp_path / "sch.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE SCHEMA raw")
    con.execute("CREATE TABLE raw.events AS SELECT 'e1' AS event_id")
    con.close()
    warehouse = parse_warehouse_config(
        {"type": "duckdb", "path": str(db), "schema": "raw"}
    )
    source = _source(path="warehouse://events", key_column="event_id")

    _, refs = _discover(warehouse, tmp_path, source)

    assert [r.relative_path for r in refs] == ["e1"]


def test_duplicate_keys_across_partitions_are_still_duplicates(
    warehouse: WarehouseConfig, tmp_path: Path
) -> None:
    """`path_columns` must not launder a duplicate key into two documents."""
    con = duckdb.connect(str(tmp_path / "wh.duckdb"))
    con.execute(
        "INSERT INTO rawdata.reddit_posts VALUES ('p1', 'finance', 'crosspost')"
    )
    con.close()

    with pytest.raises(SourceError, match="duplicate `post_id`"):
        _discover(warehouse, tmp_path, _source(path_columns=["subreddit"]))


def test_an_invalid_source_path_override_fails_at_resolve_time(
    tmp_path: Path,
) -> None:
    """A target override reruns source validation.

    `model_copy(update=...)` skips validators, so a bad override would
    otherwise surface mid-discovery — after credentials — instead of at
    profile resolution.
    """
    from stel.config import load_project
    from stel.profile import ProfileError, resolve_profile

    project = tmp_path / "proj"
    (project / "sources").mkdir(parents=True)
    (project / "stel_project.yml").write_text(
        "name: ov\nversion: '0.1.0'\nprofile: ov\n"
    )
    (project / "sources" / "src.yml").write_text(
        "version: 2\nsources:\n  - name: rows\n"
        "    path: warehouse://rawdata.posts\n    key_column: post_id\n"
    )
    (project / "profiles.yml").write_text(
        "ov:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
        "        type: duckdb\n        path: ./target/db.duckdb\n"
        "        schema: main\n"
        "      source_paths:\n        rows: warehouse://bad-table-name\n"
    )
    proj, _, _ = load_project(project)

    from stel.profile import apply_source_path_overrides

    resolved = resolve_profile(proj, project)
    _, sources, _ = load_project(project)

    with pytest.raises(ProfileError, match="override for 'rows' is invalid"):
        apply_source_path_overrides(sources, resolved)


def test_a_scheme_changing_override_revalidates_the_knobs(
    tmp_path: Path,
) -> None:
    # warehouse:// -> gs:// leaves `key_column:` meaningless; that must fail
    # at resolve time, not be silently ignored by the object source.
    from stel.config.source import SourceConfig as SC
    from stel.profile import (
        ProfileError,
        ResolvedProfile,
        apply_source_path_overrides,
    )

    source = SC.model_validate(
        {
            "name": "rows",
            "path": "warehouse://rawdata.posts",
            "key_column": "post_id",
        }
    )
    resolved = ResolvedProfile(
        profile_name="p",
        target_name="dev",
        warehouse=parse_warehouse_config(
            {"type": "duckdb", "path": str(tmp_path / "x.duckdb")}
        ),
        llm=None,
        source_paths={"rows": "gs://bucket/prefix"},
        profiles_path=None,
    )

    with pytest.raises(ProfileError, match="override for 'rows' is invalid"):
        apply_source_path_overrides([source], resolved)


@pytest.mark.parametrize("command", ["run", "build"])
def test_a_missing_relation_deletes_nothing_and_an_empty_one_is_empty(
    tmp_path: Path, command: str
) -> None:
    """#1105: a warehouse can tell "no such table" from "no rows", so only the
    second one removes what was published."""
    project = _project(tmp_path)
    run_project(project)
    before = _registry(project)
    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    con.execute("ALTER TABLE rawdata.reddit_posts RENAME TO reddit_posts_old")
    con.close()
    args = ["--project-dir", str(project)]
    refused = CliRunner().invoke(cli, [*args, command])
    assert refused.exit_code == 1
    assert "cannot read 'rawdata.reddit_posts'" in refused.output
    assert _registry(project).equals(before)
    planned = CliRunner().invoke(cli, [*args, "plan"])
    assert planned.exit_code == 0, planned.output
    assert "would refuse" in planned.output and "rawdata.reddit_posts" in planned.output
    # The same code on every command that asks (issue #1139).
    for asked in ([command, "--json"], ["source", "freshness", "--json"]):
        answer = CliRunner().invoke(cli, [*args, *asked])
        assert answer.exit_code == 1
        assert json.loads(answer.stdout)["metadata"]["error"]["code"] == "source_root_missing"
    answer = CliRunner().invoke(cli, [*args, "plan", "--json"])
    (refusal,) = json.loads(answer.stdout)["refusals"]
    assert refusal["code"] == "source_root_missing"

    con = duckdb.connect(str(project / "target" / "db.duckdb"))
    con.execute("CREATE TABLE rawdata.reddit_posts AS FROM rawdata.reddit_posts_old LIMIT 0")
    con.close()
    assert [result.status for result in check_freshness(project)] == ["no_data"]
    assert CliRunner().invoke(cli, [*args, command]).exit_code == 0
    assert _registry(project).is_empty()
