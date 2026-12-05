"""Publication is all-or-nothing on DuckDB (issue #923; audit PUB-05, PUB-06).

A failed publish changed nothing through 15 of 16 adapter write operations. The
two exceptions: an extraction publish committed rows and state in two
transactions, and a SQL incremental model added its new columns before the
transaction that could fail. Each test injects the failure at the point the
audit named and asserts the warehouse is as it was.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
import pytest

from stel.adapters import (
    AdapterError,
    StateRecord,
    StateScope,
    create_adapter,
    parse_warehouse_config,
)


def _adapter(tmp_path: Path) -> Any:
    return create_adapter(
        parse_warehouse_config(
            {"type": "duckdb", "path": str(tmp_path / "w.duckdb"), "schema": "s"}
        )
    )


def _record(key: str) -> StateRecord:
    return StateRecord(key, "fingerprint", "code-version")


class _FailOn:
    """A connection double that raises when a statement contains `needle`.

    It stands in for an engine error at one point of a transaction; everything
    else reaches the real connection, so the transaction really is open and
    really is rolled back."""

    def __init__(self, real: Any, needle: str) -> None:
        self._real = real
        self._needle = needle

    def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        if self._needle in sql:
            raise AdapterError("injected failure")
        return self._real.execute(sql, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


# ─── PUB-05: extraction rows and their state ────────────────────────────────


def test_rows_and_state_commit_together(tmp_path: Path) -> None:
    """The positive case first, so the failure test below is a real contrast."""
    scope = StateScope("raw")
    with _adapter(tmp_path) as adapter:
        written = adapter.materialize_incremental_with_state(
            "raw",
            pl.DataFrame({"document_id": ["a", "b"], "v": [1, 2]}),
            key_col="document_id",
            state_scope=scope,
            state_records=[_record("a"), _record("b")],
            on_schema_change="fail",
            options=None,
            update_when_changed=(),
        )
        assert written == 2
        assert adapter.row_count("raw") == 2
        assert set(adapter.fetch_state(scope)) == {"a", "b"}


def test_a_state_write_failure_rolls_the_rows_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PUB-05. Rows committed first and state second, so a failure (or a crash)
    between them left rows that removal reconciliation, which reads state only,
    could never delete."""
    scope = StateScope("raw")
    with _adapter(tmp_path) as adapter:
        adapter.materialize_full("raw", pl.DataFrame({"document_id": ["old"], "v": [0]}))

        def fail(*args: Any, **kwargs: Any) -> None:
            raise AdapterError("injected state failure")

        monkeypatch.setattr(adapter, "_upsert_state_rows", fail)
        with pytest.raises(AdapterError, match="injected state failure"):
            adapter.materialize_incremental_with_state(
                "raw",
                pl.DataFrame({"document_id": ["new"], "v": [1]}),
                key_col="document_id",
                state_scope=scope,
                state_records=[_record("new")],
                on_schema_change="fail",
                options=None,
                update_when_changed=(),
            )
        monkeypatch.undo()

        assert adapter.read_table("raw")["document_id"].to_list() == ["old"]
        assert adapter.fetch_state(scope) == {}


# ─── PUB-06: the SQL incremental schema step ────────────────────────────────


def _sql_incremental(adapter: Any) -> Any:
    return adapter.materialize_sql_incremental(
        "m",
        "SELECT 1 AS id, 'p' AS parent, 'new' AS v, 'extra' AS x",
        unique_key="id",
        on_schema_change="append_new_columns",
    )


def test_a_new_column_arrives_with_the_merge(tmp_path: Path) -> None:
    with _adapter(tmp_path) as adapter:
        adapter.materialize_full(
            "m", pl.DataFrame({"id": [1], "parent": ["p"], "v": ["old"]})
        )
        _sql_incremental(adapter)
        assert set(adapter.table_column_names("m") or ()) == {"id", "parent", "v", "x"}


def test_a_failed_merge_leaves_no_new_column_behind(tmp_path: Path) -> None:
    """PUB-06. `ALTER TABLE ... ADD COLUMN` ran before `BEGIN TRANSACTION`, so a
    merge that failed rolled the rows back and kept the column."""
    with _adapter(tmp_path) as adapter:
        adapter.materialize_full(
            "m", pl.DataFrame({"id": [1], "parent": ["p"], "v": ["old"]})
        )
        real = adapter._con
        adapter._con = _FailOn(real, "INSERT INTO")
        try:
            with pytest.raises(AdapterError):
                _sql_incremental(adapter)
        finally:
            adapter._con = real

        assert set(adapter.table_column_names("m") or ()) == {"id", "parent", "v"}
        assert adapter.read_table("m")["v"].to_list() == ["old"]
