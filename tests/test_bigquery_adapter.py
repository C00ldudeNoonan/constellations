"""BigQuery adapter (issue #83): config, SQL dialect, load planning, and
client interactions against a fake; real round-trips run only when
STEL_BQ_TEST_PROJECT is set."""
from __future__ import annotations

import ast
import io
import json
import logging
import os
import pickle
import random
import re
import signal
import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import polars as pl
import pyarrow as pa
import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from stel.adapters import (
    AdapterCapabilityError,
    AdapterError,
    LegacyWarehouseNamesError,
    ReadPredicate,
    ReadPredicateOperator,
    StaleStateFenceError,
    StateAbsenceProbe,
    StateRecord,
    StateScope,
    StateScopeFence,
    StateValue,
    TableSnapshotGenerationChangedError,
    WarehouseCapability,
    adapter_capabilities,
    create_adapter,
    list_adapter_types,
    parse_warehouse_config,
    plan_name_migration,
)
from stel.adapters.base import (
    LEGACY_SERVING_LEASE_TABLE,
    LEGACY_SERVING_LEDGER_TABLE,
    LEGACY_STAGING_TABLE_PREFIX,
    LEGACY_STATE_TABLE,
    LEGACY_TEST_FAILURES_TABLE_PREFIX,
    OPERATOR_IDENTITY,
    SERVING_LEASE_TABLE,
    SERVING_LEDGER_TABLE,
    STATE_TABLE,
    TEST_FAILURES_TABLE_PREFIX,
    PendingUpstreamRequest,
    WarehouseIdentity,
)
from stel.adapters.bigquery import (
    _STATE_CLUSTER_FIELDS,
    BigQueryAdapter,
    BigQueryWarehouseConfig,
    BigQueryWarehouseOptions,
    _coalesced_batches,
    to_query_parameters,
)
from stel.adapters.bigquery_writer import BigQueryWriterClaim, release_writer_claim
from stel.adapters.duckdb import DuckDBAdapter
from stel.adapters.errors import (
    RelationMissingError,
    WarehouseBusyError,
    WriterClaimRetainedError,
)
from stel.adapters.serialized import SerializedAdapter
from stel.cli import cli
from stel.config.identifiers import LEGACY_SCHEMA_NAME
from stel.credentials import CredentialReference, ProtectedCredential
from stel.interrupts import check_interruption, interrupt_on_termination
from stel.logging_setup import configure_diagnostics_file
from stel.sharing.landing import LANDING_RELATION, LandingRow, land, landing_schema
from stel.timing import PhaseTimings

# ─── config ─────────────────────────────────────────────────────────────────


def test_bigquery_registered() -> None:
    assert "bigquery" in list_adapter_types()


def test_bigquery_declares_only_implemented_guarantees() -> None:
    capabilities = adapter_capabilities("bigquery")

    assert WarehouseCapability.TABULAR_READS in capabilities
    assert WarehouseCapability.SQL_SCHEMA_TESTS in capabilities
    assert WarehouseCapability.STREAMING_TABULAR_READS in capabilities
    assert WarehouseCapability.TABULAR_PREDICATE_PUSHDOWN in capabilities
    assert WarehouseCapability.ATOMIC_FULL_REPLACE in capabilities
    assert WarehouseCapability.ATOMIC_KEYED_UPSERT in capabilities
    assert WarehouseCapability.TRANSACTIONS not in capabilities


def test_config_dataset_alias() -> None:
    cfg = parse_warehouse_config(
        {"type": "bigquery", "project": "my-proj", "dataset": "docs"}
    )
    assert isinstance(cfg, BigQueryWarehouseConfig)
    assert cfg.schema_name == "docs"


def test_config_schema_alias_and_defaults() -> None:
    cfg = parse_warehouse_config({"type": "bigquery", "project": "my-proj"})
    assert isinstance(cfg, BigQueryWarehouseConfig)
    assert cfg.schema_name == "stel"
    assert cfg.location is None
    assert cfg.keyfile is None
    assert cfg.catalog_name() == "my-proj"
    assert cfg.storage_location() == "my-proj.stel"


def test_config_requires_project() -> None:
    with pytest.raises(AdapterError, match="bigquery"):
        parse_warehouse_config({"type": "bigquery", "dataset": "docs"})


def test_config_rejects_unknown_field() -> None:
    with pytest.raises(AdapterError, match="datset_typo"):
        parse_warehouse_config(
            {"type": "bigquery", "project": "p", "datset_typo": "oops"}
        )


def test_keyfile_absolutized_relative_to_project(tmp_path: Path) -> None:
    cfg = parse_warehouse_config(
        {"type": "bigquery", "project": "p", "keyfile": "./secrets/sa.json"}
    )
    assert isinstance(cfg, BigQueryWarehouseConfig)
    resolved = cfg.absolutize(tmp_path)
    assert resolved.keyfile == (tmp_path / "secrets" / "sa.json").resolve()


def test_a_bare_word_keyfile_is_a_path_not_a_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #1003 (ALE-1070): `keyfile: sa` used to be read as an env-var name.

    A variable of that name is set, so the old reading would have silently
    used its value; only `{{ env_var('NAME') }}` is a reference.
    """
    monkeypatch.setenv("sa", "/somewhere/else.json")
    cfg = parse_warehouse_config({"type": "bigquery", "project": "p", "keyfile": "sa"})
    assert isinstance(cfg, BigQueryWarehouseConfig)

    assert cfg.absolutize(tmp_path).keyfile == (tmp_path / "sa").resolve()
    referenced = parse_warehouse_config(
        {"type": "bigquery", "project": "p", "keyfile": "{{ env_var('sa') }}"}
    )
    assert isinstance(referenced, BigQueryWarehouseConfig)
    assert isinstance(referenced.keyfile, CredentialReference)


# ─── SQL dialect ────────────────────────────────────────────────────────────


class _FakeStorageReadClient:
    """The BigQuery Storage Read surface the snapshot path uses.

    Column order is a first-class part of this double. The real API does not
    promise the requested projection's order back, and a fake that always
    replayed the requested order could not fail on a positional-select bug
    (issue #441) -- so `storage_order` reorders both the session schema and
    the batches, exactly as the service does.
    """

    def __init__(self) -> None:
        self.transport = self
        self.payload: pa.Table | None = None
        self.storage_order: list[str] | None = None
        self.sessions: list[tuple[str, int]] = []
        self.read_streams: list[str] = []
        self.session_parents: list[str] = []
        self.timeouts: list[Any] = []
        # The session request itself, so a test can assert what was asked
        # for rather than only what came back (issue #454). The whole message
        # rather than its `read_options`, because "no options" and "empty
        # options" are different requests and only the message shows which.
        self.read_sessions: list[Any] = []

    def close(self) -> None:
        pass

    def _served(self) -> pa.Table:
        table = self.payload
        assert table is not None, "no snapshot payload configured"
        if self.storage_order is None:
            return table
        return table.select(self.storage_order)

    def create_read_session(
        self,
        *,
        parent: str,
        read_session: Any,
        max_stream_count: int,
        timeout: Any = None,
    ) -> Any:
        assert parent.startswith("projects/")
        # Bounded memory is part of the snapshot contract, not incidental.
        assert max_stream_count == 1
        self.session_parents.append(parent)
        self.timeouts.append(timeout)
        self.sessions.append((read_session.table, max_stream_count))
        self.read_sessions.append(read_session)
        table = self._served()
        return SimpleNamespace(
            arrow_schema=SimpleNamespace(
                serialized_schema=table.schema.serialize()
            ),
            # A result with no rows has no streams at all; the schema still
            # rides on the session, so an empty snapshot stays typed.
            streams=(
                [SimpleNamespace(name="stream-0")] if table.num_rows else []
            ),
        )

    def read_rows(self, name: str, timeout: Any = None) -> Any:
        self.read_streams.append(name)
        self.timeouts.append(timeout)
        pages = [_FakeReadPage(batch) for batch in self._served().to_batches()]
        return SimpleNamespace(
            rows=lambda: SimpleNamespace(pages=iter(pages)),
            cancel=lambda: None,
        )


class _FakeReadPage:
    def __init__(self, batch: pa.RecordBatch) -> None:
        self._batch = batch

    def to_arrow(self) -> pa.RecordBatch:
        return self._batch


def _adapter(client: Any = None, **cfg_extra: Any) -> BigQueryAdapter:
    cfg = parse_warehouse_config(
        {"type": "bigquery", "project": "proj", "dataset": "ds", **cfg_extra}
    )
    adapter = create_adapter(cfg)
    assert isinstance(adapter, BigQueryAdapter)
    if client is not None:
        adapter._client = client
        adapter._bqstorage_client = _FakeStorageReadClient()
    return adapter


def test_quote_ident_backticks() -> None:
    adapter = _adapter()
    assert adapter.quote_ident("order") == "`order`"
    assert adapter.quote_ident("has`tick") == "`has\\`tick`"


def test_table_ref_fully_qualified() -> None:
    # catalog comes from config, so no connection is needed
    assert _adapter().table_ref("chunks") == "`proj`.`ds`.`chunks`"


def test_query_parameters_type_inference() -> None:
    params = to_query_parameters(["s", 3, 2.5, True, datetime.now(UTC), ["a", "b"], []])
    types = [getattr(p, "type_", None) or p.array_type for p in params]
    assert types == ["STRING", "INT64", "FLOAT64", "BOOL", "TIMESTAMP", "STRING", "STRING"]
    assert params[5].values == ["a", "b"]


# The schema-change planner is warehouse-independent; its contract now lives in
# tests/test_adapter_invariants.py (issue #190, Workstream C).


# ─── client interactions against a fake ─────────────────────────────────────


class _FakeRow(tuple[Any, ...]):
    def values(self) -> tuple[Any, ...]:
        return tuple(self)


class _FakeJob:
    def __init__(
        self,
        rows: list[tuple[Any, ...]] | None = None,
        affected: int | None = None,
        *,
        job_id: str | None = None,
        total_bytes_processed: int | None = None,
    ):
        self._rows = [_FakeRow(r) for r in (rows or [])]
        self.num_dml_affected_rows = affected
        self.job_id = job_id
        self.total_bytes_processed = total_bytes_processed
        self.result_timeout: Any = "unset"

    def result(self, timeout: Any = None) -> list[_FakeRow]:
        self.result_timeout = timeout
        return list(self._rows)

    def done(self) -> bool:
        return True


class _FailingJob(_FakeJob):
    def result(self, timeout: Any = None) -> list[_FakeRow]:
        raise RuntimeError("simulated merge failure")


_STATE_V1_SCHEMA = [
    SimpleNamespace(name=name, field_type=field_type, mode="REQUIRED")
    for name, field_type in (
        ("model_name", "STRING"),
        ("document_id", "STRING"),
        ("content_hash", "STRING"),
        ("code_version", "STRING"),
        ("last_run_at", "TIMESTAMP"),
    )
]
_STATE_V2_SCHEMA = [
    SimpleNamespace(name=name, field_type=field_type, mode="REQUIRED")
    for name, field_type in (
        ("model_name", "STRING"),
        ("state_scope", "STRING"),
        ("target_identity", "STRING"),
        ("record_key", "STRING"),
        ("input_fingerprint", "STRING"),
        ("code_version", "STRING"),
        ("last_run_at", "TIMESTAMP"),
    )
]



def _typed_fields(**types: str) -> list[Any]:
    """A fake target schema with real column types. A bare name list reads as
    all STRING, which a DataFrame batch is now compared against (#921)."""
    return [
        SimpleNamespace(name=name, field_type=field_type, mode="NULLABLE")
        for name, field_type in types.items()
    ]


class _FakeClient:
    def __init__(self) -> None:
        self.queries: list[tuple[str, Any]] = []
        self.query_kwargs: list[dict[str, Any]] = []
        self.loads: list[tuple[bytes, str, Any]] = []
        self.load_kwargs: list[dict[str, Any]] = []
        self.tables: dict[str, list[Any]] = {}
        self.table_meta: dict[str, dict[str, Any]] = {}
        self.listing: list[str] = []
        self.other_datasets: dict[str, list[str]] = {}
        self.dropped: list[str] = []
        # Any, not list[_FakeJob]: snapshot reads queue a job that serves
        # Arrow batches rather than rows (issue #418).
        self.query_results: list[Any] = []
        self.updated_tables: list[tuple[Any, list[str]]] = []
        self.claims: dict[str, Any] = {}

    def create_dataset(self, dataset: Any, exists_ok: bool = False) -> Any:
        return dataset

    def create_table(self, table: Any, exists_ok: bool = False) -> Any:
        from google.api_core.exceptions import Conflict

        key = f"{table.project}.{table.dataset_id}.{table.table_id}"
        if key in self.claims:
            if exists_ok:
                return self.claims[key]
            raise Conflict("already claimed")
        self.claims[key] = table
        return table

    def query(self, sql: str, job_config: Any = None, **kwargs: Any) -> _FakeJob:
        self.queries.append((sql, job_config))
        self.query_kwargs.append(kwargs)
        return self.query_results.pop(0) if self.query_results else _FakeJob()

    def load_table_from_file(
        self, fobj: io.BytesIO, table_id: str, job_config: Any = None, **kwargs: Any
    ) -> _FakeJob:
        self.loads.append((fobj.read(), table_id, job_config))
        self.load_kwargs.append(kwargs)
        return _FakeJob()

    def get_table(self, table_id: str) -> Any:
        from google.api_core.exceptions import NotFound

        if table_id in self.claims:
            return self.claims[table_id]
        if table_id not in self.tables:
            raise NotFound(table_id)
        schema = [
            field
            if not isinstance(field, str)
            else SimpleNamespace(name=field, field_type="STRING", mode="NULLABLE")
            for field in self.tables[table_id]
        ]
        return SimpleNamespace(
            schema=schema, _fake_table_id=table_id, **self.table_meta.get(table_id, {})
        )

    def list_tables(self, dataset_id: str) -> list[Any]:
        # `listing` is the configured dataset. `other_datasets` covers the
        # cross-dataset lookup the #313 legacy-schema guard makes, including
        # the common case of the dataset not existing at all.
        name = dataset_id.split(".")[-1]
        if name == "ds":
            return [SimpleNamespace(table_id=n) for n in self.listing]
        if name in self.other_datasets:
            return [
                SimpleNamespace(table_id=n) for n in self.other_datasets[name]
            ]
        from google.api_core.exceptions import NotFound

        raise NotFound(dataset_id)

    def delete_table(self, table_id: str, not_found_ok: bool = False, **kwargs: Any) -> None:
        if table_id in self.claims:
            del self.claims[table_id]
            return
        self.dropped.append(table_id)

    def update_table(self, table: Any, fields: list[str], **kwargs: Any) -> Any:
        if getattr(table, "table_id", None) == "stel_writer_claim":
            return table
        self.updated_tables.append((table, list(fields)))
        meta = self.table_meta.setdefault(table._fake_table_id, {})
        for field in fields:
            meta[field] = getattr(table, field)
        return table

    def close(self) -> None:
        pass


@pytest.mark.parametrize("read", ["read_relation", "relation_row_count"])
def test_a_relation_that_is_not_there_is_told_from_one_that_is_denied(
    monkeypatch: pytest.MonkeyPatch, read: str
) -> None:
    """A run and `source freshness` report the first as a missing source (issue #1139)."""
    from google.api_core.exceptions import Forbidden, NotFound

    client = _FakeClient()
    adapter = _adapter(client)
    raised: list[tuple[type[Exception], bool]] = [(NotFound, True), (Forbidden, False)]
    for native, missing in raised:

        def refuse(*_args: Any, _native: type[Exception] = native, **_kwargs: Any) -> Any:
            raise _native("proj.raw.notes for caller@example.com")

        monkeypatch.setattr(client, "query", refuse)
        with pytest.raises(AdapterError, match=r"cannot read relation 'raw\.notes'") as error:
            getattr(adapter, read)("raw.notes")
        assert isinstance(error.value, RelationMissingError) is missing
        assert "caller@example.com" not in str(error.value)


def test_materialize_full_truncating_parquet_load() -> None:
    from google.cloud import bigquery

    client = _FakeClient()
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a", "b"], "x": [1, 2]})
    assert adapter.materialize_full("docs", df) == 2

    payload, table_id, job_config = client.loads[0]
    assert table_id == "proj.ds.docs"
    assert job_config.write_disposition == bigquery.WriteDisposition.WRITE_TRUNCATE
    assert pl.read_parquet(io.BytesIO(payload)).rows() == [("a", 1), ("b", 2)]


def test_parquet_load_enables_list_inference() -> None:
    # Without list inference BigQuery loads a Parquet LIST as a nested RECORD
    # instead of ARRAY<T>, which breaks the embed→search vector contract
    # (issue #226). Every parquet load must opt in.
    client = _FakeClient()
    adapter = _adapter(client)
    df = pl.DataFrame(
        {"document_id": ["a"], "embedding": [[0.1, 0.2, 0.3]]},
        schema={"document_id": pl.Utf8, "embedding": pl.List(pl.Float64)},
    )
    assert adapter.materialize_full("chunks", df) == 1

    _, _, job_config = client.loads[0]
    assert job_config.parquet_options is not None
    assert job_config.parquet_options.enable_list_inference is True


def test_incremental_first_load_creates_table() -> None:
    client = _FakeClient()  # get_table -> NotFound
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a"], "x": [1]})
    assert adapter.materialize_incremental("docs", df, key_col="document_id") == 1

    assert client.queries == []  # no DELETE against a table that doesn't exist
    _, _, job_config = client.loads[0]
    assert job_config.write_disposition == "WRITE_APPEND"


def test_incremental_upsert_uses_staging_merge() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = _typed_fields(document_id="STRING", x="INT64")
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a", "b"], "x": [1, 2]})
    adapter.materialize_incremental("docs", df, key_col="document_id")

    payload, staging_id, job_config = client.loads[0]
    assert staging_id.startswith("proj.ds.stel_staging__docs__")
    assert job_config.write_disposition == "WRITE_TRUNCATE"
    assert pl.read_parquet(io.BytesIO(payload)).rows() == [("a", 1), ("b", 2)]

    sql, query_config = client.queries[0]
    assert sql.startswith("MERGE `proj`.`ds`.`docs` AS target")
    assert "WHEN MATCHED THEN UPDATE SET" in sql
    assert "WHEN NOT MATCHED THEN INSERT" in sql
    assert "DELETE FROM" not in sql
    assert set(query_config.labels) == {"stel_writer"}
    assert len(client.loads) == 1
    assert client.dropped == [staging_id]


def test_incremental_merge_logs_safe_publication_telemetry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # issue #292: each incremental publication logs its BigQuery job id, bytes
    # processed, and DML-affected rows so an operator can match stel's own
    # jobs against BigQuery job history and tell many tiny flushes apart from an
    # overlapping orchestrator run. Only job stats + the output relation are
    # logged — never SQL text or row values.
    client = _FakeClient()
    client.tables["proj.ds.docs"] = _typed_fields(document_id="STRING", x="INT64")
    job = _FakeJob(affected=2, job_id="job_abc123", total_bytes_processed=4096)
    client.query_results = [job]  # answers the MERGE
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a", "b"], "x": [1, 2]})

    with caplog.at_level(logging.INFO, logger="stel.adapters.bigquery"):
        adapter.materialize_incremental("docs", df, key_col="document_id")

    lines = [r.getMessage() for r in caplog.records if "published" in r.getMessage()]
    assert len(lines) == 1
    line = lines[0]
    assert "table=`proj`.`ds`.`docs`" in line
    assert "job_id=job_abc123" in line
    assert "rows_affected=2" in line
    assert "bytes_processed=4096" in line
    assert "key=document_id" in line
    # Safety: no SQL text or row values leak into the telemetry.
    assert "MERGE" not in line
    assert "SELECT" not in line
    assert "'a'" not in line and "'b'" not in line


def test_incremental_merge_telemetry_reaches_active_reporter() -> None:
    # issue #292 review: on an interactive TTY, verbose output uses the progress
    # reporter and the stel log handler is removed, so the telemetry must also
    # reach the reporter — otherwise `run -v`/`build -v` show no job id.
    from stel.progress import _NullReporter, set_reporter

    received: list[str] = []

    class _RecordingReporter(_NullReporter):
        def publication(self, message: str) -> None:
            received.append(message)

    client = _FakeClient()
    client.tables["proj.ds.docs"] = _typed_fields(document_id="STRING", x="INT64")
    client.query_results = [_FakeJob(affected=1, job_id="job_z", total_bytes_processed=8)]
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a"], "x": [1]})
    set_reporter(_RecordingReporter())
    try:
        adapter.materialize_incremental("docs", df, key_col="document_id")
    finally:
        set_reporter(None)

    assert len(received) == 1
    assert "job_id=job_z" in received[0]
    assert "table=`proj`.`ds`.`docs`" in received[0]
    assert "MERGE" not in received[0]


def test_incremental_sql_merge_logs_publication_telemetry(
    caplog: pytest.LogCaptureFixture, _fixed_staging_uuid
) -> None:
    client = _FakeClient()
    _stage_schema_for(client, "proj.ds.tgt", [("id", "INTEGER"), ("v", "STRING")])
    _stage_schema(client, [("id", "INTEGER"), ("v", "STRING")])
    merge_job = _FakeJob(affected=3, job_id="job_sql_9", total_bytes_processed=128)
    client.query_results = [
        _FakeJob(),  # CREATE TABLE staging AS select_sql
        _FakeJob(rows=[(0, 0)]),  # unique-key check
        merge_job,  # the MERGE
    ]
    adapter = _adapter(client)

    with caplog.at_level(logging.INFO, logger="stel.adapters.bigquery"):
        adapter.materialize_sql_incremental(
            "tgt", "SELECT id, v FROM src", unique_key="id"
        )

    lines = [r.getMessage() for r in caplog.records if "published" in r.getMessage()]
    assert len(lines) == 1
    assert "job_id=job_sql_9" in lines[0]
    assert "bytes_processed=128" in lines[0]
    assert "key=id" in lines[0]
    assert "SELECT id, v FROM src" not in lines[0]


def test_incremental_update_when_changed_guards_the_merge() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["document_id", "content_hash", "payload"]
    adapter = _adapter(client)
    df = pl.DataFrame(
        {"document_id": ["a"], "content_hash": ["h1"], "payload": ["big"]}
    )
    adapter.materialize_incremental(
        "docs", df, key_col="document_id", update_when_changed=["content_hash"]
    )
    sql, _ = client.queries[0]
    # A matched row is rewritten only when the fingerprint differs (NULL-safe),
    # so unchanged rows never rewrite the large payload column.
    assert (
        "WHEN MATCHED AND (target.`content_hash` IS DISTINCT FROM "
        "source.`content_hash`) THEN UPDATE SET" in sql
    )
    assert "WHEN NOT MATCHED THEN INSERT" in sql


def test_incremental_update_when_changed_rejects_unknown_column() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["document_id", "payload"]
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a"], "payload": ["x"]})
    with pytest.raises(AdapterError, match="update_when_changed column 'content_hash'"):
        adapter.materialize_incremental(
            "docs", df, key_col="document_id", update_when_changed=["content_hash"]
        )
    assert client.queries == []


def test_incremental_append_new_columns_sets_schema_update() -> None:
    from google.cloud import bigquery

    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["document_id"]
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a"], "extra": ["new"]})
    adapter.materialize_incremental(
        "docs", df, key_col="document_id", on_schema_change="append_new_columns"
    )
    schema_payload, table_id, schema_config = client.loads[0]
    assert table_id == "proj.ds.docs"
    assert pl.read_parquet(io.BytesIO(schema_payload)).height == 0
    assert schema_config.schema_update_options == [
        bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION
    ]
    data_payload, staging_id, staging_config = client.loads[1]
    assert staging_id.startswith("proj.ds.stel_staging__docs__")
    assert staging_config.write_disposition == bigquery.WriteDisposition.WRITE_TRUNCATE
    assert pl.read_parquet(io.BytesIO(data_payload)).rows() == [("a", "new")]


@pytest.mark.parametrize(
    ("df", "message"),
    [
        (pl.DataFrame({"x": [1]}), "missing required key"),
        (pl.DataFrame({"document_id": [None], "x": [1]}), "contains 1 NULL"),
        (
            pl.DataFrame({"document_id": ["a", "a"], "x": [1, 2]}),
            "contains 1 duplicate",
        ),
    ],
)
def test_incremental_rejects_invalid_keys(df: pl.DataFrame, message: str) -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    with pytest.raises(AdapterError, match=message):
        adapter.materialize_incremental("docs", df, key_col="document_id")
    assert client.loads == []
    assert client.queries == []


def test_incremental_rejects_target_without_key() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["x"]
    adapter = _adapter(client)
    with pytest.raises(AdapterError, match=r"target.*missing key"):
        adapter.materialize_incremental(
            "docs",
            pl.DataFrame({"document_id": ["a"], "x": [1]}),
            key_col="document_id",
        )
    assert client.loads == []
    assert client.queries == []


def test_incremental_merge_failure_keeps_target_and_cleans_staging() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = _typed_fields(document_id="STRING", x="INT64")
    client.query_results = [_FailingJob()]
    adapter = _adapter(client)

    with pytest.raises(RuntimeError, match="simulated merge failure"):
        adapter.materialize_incremental(
            "docs",
            pl.DataFrame({"document_id": ["a"], "x": [99]}),
            key_col="document_id",
        )

    sql, _ = client.queries[0]
    assert sql.startswith("MERGE")
    assert "DELETE FROM" not in sql
    assert len(client.dropped) == 1
    assert client.dropped[0].startswith("proj.ds.stel_staging__docs__")


def test_incremental_fail_policy_raises_before_writing() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["document_id"]
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a"], "extra": ["new"]})
    with pytest.raises(AdapterError, match="full-refresh"):
        adapter.materialize_incremental("docs", df, key_col="document_id")
    assert client.loads == []
    assert client.queries == []


def test_delete_rows_reports_affected() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["document_id"]
    client.query_results = [_FakeJob(affected=2)]
    adapter = _adapter(client)
    assert adapter.delete_rows("docs", key_col="document_id", keys=["a", "b"]) == 2


def test_delete_rows_missing_table_is_noop() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    assert adapter.delete_rows("gone", key_col="document_id", keys=["a"]) == 0
    assert client.queries == []


def test_state_table_create_uses_v2_schema() -> None:
    client = _FakeClient()
    adapter = _adapter(client)

    adapter._ensure_state_table()

    assert len(client.queries) == 1
    sql, _ = client.queries[0]
    assert "CREATE TABLE IF NOT EXISTS `proj`.`ds`.`stel_state`" in sql
    assert "state_scope STRING NOT NULL" in sql
    assert "target_identity STRING NOT NULL" in sql
    assert "record_key STRING NOT NULL" in sql
    assert "input_fingerprint STRING NOT NULL" in sql
    assert "document_id" not in sql
    assert "content_hash" not in sql
    # issue #431: clustered on exactly the MERGE join-key order, so a new
    # deployment never sees the unclustered-scan cost at all.
    assert (
        "CLUSTER BY model_name, state_scope, target_identity, record_key" in sql
    )


def test_state_table_v2_schema_is_an_exact_noop() -> None:
    client = _FakeClient()
    client.tables["proj.ds.stel_state"] = list(_STATE_V2_SCHEMA)
    client.table_meta["proj.ds.stel_state"] = {
        "clustering_fields": list(_STATE_CLUSTER_FIELDS)
    }
    adapter = _adapter(client)

    adapter._ensure_state_table()

    # One metadata read to confirm clustering, no queries or drops: the
    # steady-state path issue #431 exists to make cheap.
    assert client.queries == []
    assert client.dropped == []


def test_state_table_v2_schema_missing_clustering_is_reclustered() -> None:
    """A table created before this fix -- current columns, old physical
    layout -- must have its clustering fields set, not silently accepted
    (issue #431).

    This is an in-place metadata patch, not a rebuild (PR #433 review): a
    CTAS/verify/COPY rebuild snapshots the table and later swaps it in, and a
    concurrent MERGE landing between the snapshot and the swap would be
    silently discarded even though the row count still matched. Patching
    `clustering_fields` changes only metadata -- no snapshot, no swap,
    nothing for a concurrent writer to race.
    """
    client = _FakeClient()
    client.tables["proj.ds.stel_state"] = list(_STATE_V2_SCHEMA)
    adapter = _adapter(client)

    adapter._ensure_state_table()

    # No queries and nothing dropped: a metadata patch, not a rebuild.
    assert client.queries == []
    assert client.dropped == []
    assert len(client.updated_tables) == 1
    table, fields = client.updated_tables[0]
    assert fields == ["clustering_fields"]
    assert table.clustering_fields == list(_STATE_CLUSTER_FIELDS)
    assert client.table_meta["proj.ds.stel_state"]["clustering_fields"] == list(
        _STATE_CLUSTER_FIELDS
    )


def test_state_table_rejects_unrecognized_schema_without_mutation() -> None:
    client = _FakeClient()
    client.tables["proj.ds.stel_state"] = [
        *_STATE_V2_SCHEMA,
        SimpleNamespace(name="unexpected", field_type="STRING", mode="NULLABLE"),
    ]
    adapter = _adapter(client)

    with pytest.raises(AdapterError, match="Unsupported stel_state schema"):
        adapter._ensure_state_table()

    assert client.queries == []
    assert client.dropped == []


def test_state_table_migrates_legacy_rows_through_verified_copy() -> None:
    client = _FakeClient()
    client.tables["proj.ds.stel_state"] = list(_STATE_V1_SCHEMA)
    protected_table_ids = {
        "proj.ds.stel_staging__state_migration_v2",
        "proj.ds.stel_staging__state_migration_v2__user_owned",
    }
    for table_id in protected_table_ids:
        client.tables[table_id] = ["user_data"]
    client.query_results = [
        _FakeJob(rows=[(0,)]),
        _FakeJob(),
        _FakeJob(rows=[(2, 2)]),
        _FakeJob(),
        _FakeJob(),
    ]
    adapter = _adapter(client)

    adapter._ensure_state_table()

    # 4 for the migration itself, plus one more: every sync watermark (issue
    # #611) is invalidated in the same pass, since a v1 row's fingerprint was
    # keyed on a document rather than necessarily the grain v2's `record_key`
    # expects, carried over unchanged and verified only by row count.
    assert len(client.queries) == 5
    duplicate_sql = client.queries[0][0]
    assert "GROUP BY model_name, document_id HAVING COUNT(*) > 1" in duplicate_sql
    stage_sql = client.queries[1][0]
    assert len(client.dropped) == 1
    migration_id = client.dropped[0]
    migration_table = migration_id.removeprefix("proj.ds.")
    assert migration_table.startswith("stel_staging__state_migration_v2__")
    suffix = migration_table.removeprefix("stel_staging__state_migration_v2__")
    assert len(suffix) == 32
    assert set(suffix) <= set("0123456789abcdef")
    migration_ref = f"`proj`.`ds`.`{migration_table}`"
    assert f"CREATE TABLE {migration_ref}" in stage_sql
    assert "CREATE OR REPLACE" not in stage_sql
    assert "IF NOT EXISTS" not in stage_sql
    assert "model_name AS model_name" in stage_sql
    assert "'materialization' AS state_scope" in stage_sql
    assert "'warehouse-v1' AS target_identity" in stage_sql
    assert "document_id AS record_key" in stage_sql
    assert "content_hash AS input_fingerprint" in stage_sql
    assert "code_version AS code_version" in stage_sql
    assert "last_run_at AS last_run_at" in stage_sql
    count_sql = client.queries[2][0]
    assert count_sql.count("SELECT COUNT(*)") == 2
    assert migration_ref in count_sql
    copy_sql = client.queries[3][0]
    assert copy_sql.startswith("CREATE OR REPLACE TABLE `proj`.`ds`.`stel_state` COPY")
    assert copy_sql.endswith(f"COPY {migration_ref}")
    assert protected_table_ids.isdisjoint(client.dropped)
    watermark_sql = client.queries[4][0]
    assert watermark_sql == "DROP TABLE IF EXISTS `proj`.`ds`.`stel_sync_watermark`"

    # The v1 migration goes through _create_state_table_sql, so the table it
    # produced is already clustered -- re-checking must find that and stay a
    # noop rather than immediately queuing a recluster of what it just built.
    client.tables["proj.ds.stel_state"] = list(_STATE_V2_SCHEMA)
    client.table_meta["proj.ds.stel_state"] = {
        "clustering_fields": list(_STATE_CLUSTER_FIELDS)
    }
    adapter._ensure_state_table()
    assert len(client.queries) == 5


def test_state_table_migration_count_mismatch_keeps_legacy_table() -> None:
    client = _FakeClient()
    client.tables["proj.ds.stel_state"] = list(_STATE_V1_SCHEMA)
    client.query_results = [
        _FakeJob(rows=[(0,)]),
        _FakeJob(),
        _FakeJob(rows=[(2, 1)]),
    ]
    adapter = _adapter(client)

    with pytest.raises(AdapterError, match="row-count verification failed"):
        adapter._ensure_state_table()

    assert len(client.queries) == 3
    assert all(" COPY " not in sql for sql, _ in client.queries)
    assert len(client.dropped) == 1
    assert client.dropped[0].startswith(
        "proj.ds.stel_staging__state_migration_v2__"
    )


def test_state_table_migration_rejects_duplicate_legacy_keys_before_writes() -> None:
    client = _FakeClient()
    client.tables["proj.ds.stel_state"] = list(_STATE_V1_SCHEMA)
    client.query_results = [_FakeJob(rows=[(1,)])]
    adapter = _adapter(client)

    with pytest.raises(AdapterError, match="keys contain duplicates"):
        adapter._ensure_state_table()

    assert len(client.queries) == 1
    assert client.queries[0][0].lstrip().startswith("SELECT COUNT(*)")
    assert client.dropped == []


def test_state_table_migration_collision_never_deletes_existing_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collision_hex = "a" * 32
    collision_id = (
        "proj.ds.stel_staging__state_migration_v2__" + collision_hex
    )
    client = _FakeClient()
    client.tables["proj.ds.stel_state"] = list(_STATE_V1_SCHEMA)
    client.tables[collision_id] = ["user_data"]
    client.query_results = [_FakeJob(rows=[(0,)]), _FailingJob()]
    adapter = _adapter(client)
    monkeypatch.setattr(
        "stel.adapters.bigquery.uuid4",
        lambda: SimpleNamespace(hex=collision_hex),
    )

    with pytest.raises(RuntimeError, match="simulated merge failure"):
        adapter._ensure_state_table()

    assert collision_id in client.tables
    assert client.dropped == []
    create_sql = client.queries[1][0]
    assert f"CREATE TABLE `proj`.`ds`.`{collision_id.removeprefix('proj.ds.')}`" in create_sql
    assert "CREATE OR REPLACE" not in create_sql
    assert "IF NOT EXISTS" not in create_sql


def test_state_upsert_is_single_scoped_merge() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    scope = StateScope("m1", stage="publication", target_identity="lancedb:one")
    adapter.upsert_state(
        scope,
        [
            StateRecord("chunk-1", "h1", "v1"),
            StateRecord("chunk-2", "h2", "v2"),
        ],
    )

    sql, job_config = client.queries[0]
    assert sql.strip().startswith("MERGE")
    assert "OFFSET" in sql
    assert "target.state_scope = source.state_scope" in sql
    assert "target.target_identity = source.target_identity" in sql
    assert "target.record_key = source.record_key" in sql
    assert "WHEN NOT MATCHED BY SOURCE" not in sql
    params = job_config.query_parameters
    assert params[0].value == "m1"
    assert params[1].value == "publication"
    assert params[2].value == "lancedb:one"
    assert params[3].values == ["chunk-1", "chunk-2"]
    assert params[4].values == ["h1", "h2"]


def test_replace_state_is_one_scoped_merge_for_empty_snapshot() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    scope = StateScope("m1", stage="publication", target_identity="target-b")

    adapter.replace_state(scope, [])

    assert len(client.queries) == 1
    sql, job_config = client.queries[0]
    assert "WHEN NOT MATCHED BY SOURCE" in sql
    assert "target.model_name = ?" in sql
    assert "target.state_scope = ?" in sql
    assert "target.target_identity = ?" in sql
    params = job_config.query_parameters
    assert params[3].values == []
    assert params[4].values == []
    assert params[5].values == []
    assert [param.value for param in params[6:]] == [
        "m1",
        "publication",
        "target-b",
    ]


def test_state_upsert_stages_and_merges_at_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Above the inline threshold the record set must NOT be passed as array query
    # params (issue #256): it is staged via bounded Parquet loads and merged from
    # the staging table in one statement.
    monkeypatch.setattr("stel.adapters.bigquery._STATE_MERGE_INLINE_MAX", 3)
    monkeypatch.setattr("stel.adapters.bigquery._STATE_MERGE_LOAD_BATCH", 2)
    client = _FakeClient()
    adapter = _adapter(client)
    scope = StateScope("m1", stage="publication", target_identity="t")

    records = [StateRecord(f"chunk-{i}", f"h{i}", "v1") for i in range(5)]
    adapter.upsert_state(scope, records)

    # 5 records at load batch 2 -> 3 loads, all into one staging table.
    assert len(client.loads) == 3
    staging_ids = {table_id for _, table_id, _ in client.loads}
    assert len(staging_ids) == 1
    assert "stel_staging__state_merge__" in next(iter(staging_ids))

    merge_sqls = [sql for sql, _ in client.queries if sql.strip().startswith("MERGE")]
    assert len(merge_sqls) == 1
    merge_sql, merge_config = next(
        q for q in client.queries if q[0].strip().startswith("MERGE")
    )
    assert "stel_staging__state_merge__" in merge_sql  # reads the staging table
    assert "OFFSET" not in merge_sql                     # not the inline array form
    assert "WHEN NOT MATCHED BY SOURCE" not in merge_sql  # upsert: no delete
    # No array parameters — only the three scope scalars ride inline.
    from google.cloud import bigquery

    assert not any(
        isinstance(p, bigquery.ArrayQueryParameter)
        for p in merge_config.query_parameters
    )
    # Staging table is cleaned up.
    assert any("stel_staging__state_merge__" in t for t in client.dropped)


def test_state_replace_stages_with_delete_at_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("stel.adapters.bigquery._STATE_MERGE_INLINE_MAX", 3)
    client = _FakeClient()
    adapter = _adapter(client)
    scope = StateScope("m1", stage="publication", target_identity="t")

    adapter.replace_state(scope, [StateRecord(f"c{i}", f"h{i}", "v1") for i in range(5)])

    merge_sql = next(
        sql for sql, _ in client.queries if sql.strip().startswith("MERGE")
    )
    assert "stel_staging__state_merge__" in merge_sql
    assert "OFFSET" not in merge_sql
    # Replace still deletes rows absent from the staged snapshot, atomically.
    assert "WHEN NOT MATCHED BY SOURCE" in merge_sql
    assert any("stel_staging__state_merge__" in t for t in client.dropped)


def test_fetch_state_round_trip_shape() -> None:
    client = _FakeClient()
    client.query_results = [_FakeJob(rows=[("chunk-1", "h1", "v1"), ("chunk-2", "h2", "v2")])]
    adapter = _adapter(client)
    scope = StateScope("m1", stage="publication", target_identity="target-a")

    assert adapter.fetch_state(scope) == {
        "chunk-1": StateValue("h1", "v1"),
        "chunk-2": StateValue("h2", "v2"),
    }
    sql, job_config = client.queries[0]
    assert "record_key, input_fingerprint, code_version" in sql
    assert "state_scope = ? AND target_identity = ?" in sql
    assert [param.value for param in job_config.query_parameters] == [
        "m1",
        "publication",
        "target-a",
    ]


def test_fetch_state_rejects_duplicate_keys_without_disclosing_them() -> None:
    secret_key = "sensitive-record-key"
    client = _FakeClient()
    client.query_results = [
        _FakeJob(
            rows=[
                (secret_key, "h1", "v1"),
                (secret_key, "h2", "v2"),
            ]
        )
    ]
    adapter = _adapter(client)

    with pytest.raises(AdapterError, match="duplicate record keys") as error:
        adapter.fetch_state(StateScope("m1"))

    assert secret_key not in str(error.value)
    assert "h1" not in str(error.value)
    assert "h2" not in str(error.value)


def test_state_delete_and_clear_are_exactly_scoped() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    scope = StateScope("m1", stage="publication", target_identity="target-a")

    adapter.delete_state(scope, ["chunk-1", "chunk-2"])
    adapter.clear_state(scope)

    delete_sql, delete_config = client.queries[0]
    clear_sql, clear_config = client.queries[1]
    for sql in (delete_sql, clear_sql):
        assert "model_name = ? AND state_scope = ? AND target_identity = ?" in sql
    delete_params = delete_config.query_parameters
    assert [param.value for param in delete_params[:3]] == [
        "m1",
        "publication",
        "target-a",
    ]
    assert delete_params[3].values == ["chunk-1", "chunk-2"]
    assert [param.value for param in clear_config.query_parameters] == [
        "m1",
        "publication",
        "target-a",
    ]


def test_delete_rows_and_state_uses_one_scoped_transaction() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["document_id"]
    client.query_results = [_FakeJob(rows=[(2,)])]
    adapter = _adapter(client)
    scope = StateScope("chunks", stage="publication", target_identity="target-a")

    deleted = adapter.delete_rows_and_state(
        "docs",
        key_col="document_id",
        keys=["doc-1"],
        state_scope=scope,
        state_record_keys=["chunk-1", "chunk-2"],
    )

    assert deleted == 2
    assert len(client.queries) == 1
    sql, job_config = client.queries[0]
    assert "BEGIN TRANSACTION;" in sql
    assert "COMMIT TRANSACTION;" in sql
    assert "DELETE FROM `proj`.`ds`.`docs`" in sql
    assert "DELETE FROM `proj`.`ds`.`stel_state`" in sql
    assert "model_name = ? AND state_scope = ? AND target_identity = ?" in sql
    params = job_config.query_parameters
    assert params[0].values == ["doc-1"]
    assert [param.value for param in params[1:4]] == [
        "chunks",
        "publication",
        "target-a",
    ]
    assert params[4].values == ["chunk-1", "chunk-2"]


def test_guarded_extraction_delete_checks_baseline_inside_one_transaction() -> None:
    """#741: baseline, target and removals are checked before any committed delete."""
    client = _FakeClient()
    client.query_results = [_FakeJob(rows=[(1,)])]
    adapter = _adapter(client)
    state = {"a": StateValue("hash-a", "v1"), "b": StateValue("hash-b", "v1")}
    scope = StateScope("m")
    deleted = adapter.delete_guarded_extraction_rows(
        "docs", keys=["b"], state_scope=scope, expected_state=state
    )
    assert deleted == 1
    assert len(client.loads) == 2
    assert len(client.dropped) == 2
    sql, config = client.queries[-1]
    assert sql.index("BEGIN TRANSACTION") < sql.index("UPDATE ") < sql.index("SET guard_valid")
    assert sql.index("SET guard_valid") < sql.index("DELETE FROM") < sql.index("COMMIT TRANSACTION")
    first_check = sql.index("SET guard_valid")
    assert sql.index("UPDATE `proj`.`ds`.`stel_state`") < first_check
    assert sql.index("UPDATE `proj`.`ds`.`docs`") < first_check
    assert sql.count("SET guard_valid") == 2
    assert "Guarded extraction state changed" in sql
    assert "Guarded extraction target and state disagree" in sql
    assert [param.value for param in config.query_parameters] == [
        scope.model_name,
        scope.stage,
        scope.target_identity,
    ]


def test_guarded_extraction_delete_rejects_unknown_keys_before_staging() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    with pytest.raises(AdapterError, match="Invalid guarded"):
        adapter.delete_guarded_extraction_rows(
            "docs",
            keys=["missing"],
            state_scope=StateScope("m"),
            expected_state={"a": StateValue("hash-a", "v1")},
        )
    assert not client.loads and not client.queries


@pytest.mark.parametrize("operation", ["create", "upsert", "append", "state", "delete"])
def test_writer_claim_excludes_competing_mutations_and_profile_aliases(operation: str) -> None:
    """#741: every publication path must contend on the physical dataset, even on first use."""
    client = _FakeClient()
    owner = _adapter(client)
    contender = _adapter(client, execution_project="another-billing-project")
    frame = pl.DataFrame({"document_id": ["new"], "content_hash": ["h"], "code_version": ["v"]})
    with owner.writer_claim():
        claim = next(iter(client.claims.values()))
        assert claim.expires is None
        calls = {
            "create": lambda: contender.materialize_full("docs", frame),
            "upsert": lambda: contender.materialize_incremental(
                "docs", frame, key_col="document_id"
            ),
            "append": lambda: contender.append_rows("docs", frame),
            "state": lambda: contender.upsert_state(
                StateScope("docs"), [StateRecord("new", "h", "v")]
            ),
            "delete": lambda: contender.delete_guarded_extraction_rows(
                "docs", keys=["old"], state_scope=StateScope("docs"),
                expected_state={"old": StateValue("h", "v")},
            ),
        }
        with pytest.raises(AdapterError, match="writer claim unavailable"):
            calls[operation]()
        assert not client.loads and not client.queries
        owner.materialize_full("docs", frame)
        assert len(client.claims) == 1
    assert not client.claims
    contender.append_rows("docs", frame)
    assert not client.claims


@pytest.mark.parametrize("failure", ["pending", "lost_response"])
def test_writer_claim_retains_uncertain_jobs_and_requires_quiescent_recovery(failure: str) -> None:
    """#741: neither a process timeout nor a lost submission response releases authority."""
    class PendingJob(_FakeJob):
        terminal = False

        def result(self, timeout: Any = None) -> list[_FakeRow]:
            raise TimeoutError("sensitive-provider-response")

        def done(self) -> bool:
            return self.terminal

    class UncertainClient(_FakeClient):
        def load_table_from_file(
            self, fobj: io.BytesIO, table_id: str, job_config: Any = None, **kwargs: Any
        ) -> _FakeJob:
            super().load_table_from_file(fobj, table_id, job_config, **kwargs)
            if failure == "lost_response":
                raise TimeoutError("sensitive-provider-response")
            return pending

    pending = PendingJob()
    client = UncertainClient()
    owner = _adapter(client)
    frame = pl.DataFrame({"document_id": ["a"]})
    with pytest.raises(AdapterError, match="claim retained") as error:
        owner.materialize_full("docs", frame)
    assert "sensitive-provider-response" not in str(error.value)
    assert error.value.__suppress_context__
    assert len(client.claims) == 1
    contender = _adapter(client)
    # A held claim is typed, so a command can report `busy` (issue #1104).
    with pytest.raises(WarehouseBusyError, match="claim unavailable") as busy:
        contender.append_rows("docs", frame)
    assert busy.value.code == "bigquery_writer_claimed"
    assert len(client.loads) == 1
    # An operator must stop the owner AND establish terminal jobs before
    # manually removing the claim. There is deliberately no timed steal API.
    pending.terminal = True
    client.delete_table(next(iter(client.claims)))
    with pytest.raises(AdapterError, match="operator recovery"):
        owner.append_rows("docs", frame)
    with contender.writer_claim():
        pass


def test_writer_claim_never_deletes_another_owner_or_accepts_a_lost_acquisition() -> None:
    """#741: failed acquisition and changed ownership both fail closed without clearing a claim."""
    class LostAcquisitionClient(_FakeClient):
        def create_table(self, table: Any, exists_ok: bool = False) -> Any:
            super().create_table(table, exists_ok)
            raise TimeoutError("sensitive-acquisition-response")

    client = LostAcquisitionClient()
    with pytest.raises(AdapterError, match="unavailable") as error:
        with _adapter(client).writer_claim():
            pytest.fail("an ambiguous acquisition authorized work")
    assert "sensitive-acquisition-response" not in str(error.value)
    # A request that failed is not another writer: waiting would not help.
    assert not isinstance(error.value, WarehouseBusyError)
    assert len(client.claims) == 1
    client = _FakeClient()
    owner = _adapter(client)
    with pytest.raises(AdapterError, match="claim retained"):
        with owner.writer_claim():
            table = next(iter(client.claims.values()))
            table.labels = {"stel_writer": "replacement-owner"}
            with pytest.raises(AdapterError, match="could not be verified"):
                owner.append_rows("docs", pl.DataFrame({"document_id": ["a"]}))
            assert not client.loads
    assert next(iter(client.claims.values())).labels["stel_writer"] == "replacement-owner"


def _rate_limited() -> Exception:
    from google.api_core.exceptions import Forbidden

    return Forbidden(
        "sensitive: too many table update operations",
        errors=[{"reason": "rateLimitExceeded"}],
    )


class _RefusingClient(_FakeClient):
    """Refuses the first `len(refusals)` deletes of the claim, one error each."""

    def __init__(self, refusals: list[Exception]) -> None:
        super().__init__()
        self.refusals = refusals
        self.attempts = 0

    def delete_table(self, table_id: str, not_found_ok: bool = False, **kwargs: Any) -> None:
        assert kwargs == {"retry": None}, "the client's own retry covers a lost response too"
        self.attempts += 1
        if self.refusals:
            raise self.refusals.pop(0)
        super().delete_table(table_id, not_found_ok)


def test_writer_claim_release_retries_a_rate_limited_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1123: several short writes in a few seconds exceed BigQuery's limit on
    changes to one table. The refused delete left the claim, blocking later writes."""
    _fake_clock(monkeypatch)
    client = _RefusingClient([_rate_limited(), _rate_limited()])
    adapter = _adapter(client)
    with adapter.writer_claim():
        pass
    assert client.attempts == 3
    assert not client.claims
    with adapter.writer_claim():
        pass


def test_writer_claim_release_stops_retrying_a_rate_limited_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_clock(monkeypatch)
    client = _RefusingClient([_rate_limited() for _ in range(1000)])
    with pytest.raises(WriterClaimRetainedError, match="claim retained") as error:
        with _adapter(client).writer_claim():
            pass
    assert "sensitive" not in str(error.value)
    assert 1 < client.attempts < 20
    assert client.claims


def _errors_that_are_not_a_refusal() -> list[Exception]:
    from google.api_core.exceptions import Forbidden, InternalServerError

    return [
        TimeoutError("lost response"),
        InternalServerError("maybe done", errors=[{"reason": "rateLimitExceeded"}]),
        Forbidden("denied", errors=[{"reason": "accessDenied"}]),
        Forbidden("no reason given"),
    ]


@pytest.mark.parametrize("index", range(4))
def test_writer_claim_release_never_retries_any_other_delete_error(
    monkeypatch: pytest.MonkeyPatch, index: int
) -> None:
    """#741: after a lost response the name may belong to a new writer."""
    _fake_clock(monkeypatch)
    client = _RefusingClient([_errors_that_are_not_a_refusal()[index]])
    with pytest.raises(WriterClaimRetainedError):
        with _adapter(client).writer_claim():
            pass
    assert client.attempts == 1
    assert client.claims


def test_writer_claim_release_checks_ownership_before_each_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1123: an operator can clear the claim and a new writer take it during the wait."""
    client = _RefusingClient([_rate_limited()])

    def replace_owner(seconds: float) -> None:
        next(iter(client.claims.values())).labels = {"stel_writer": "f" * 32}

    monkeypatch.setattr(
        "stel.adapters.bigquery_writer.time",
        SimpleNamespace(monotonic=lambda: 0.0, sleep=replace_owner),
    )
    with pytest.raises(WriterClaimRetainedError):
        with _adapter(client).writer_claim():
            pass
    assert client.attempts == 1
    assert next(iter(client.claims.values())).labels["stel_writer"] == "f" * 32


@pytest.mark.parametrize("replaced", [False, True])
def test_writer_claim_recovery_retries_a_rate_limited_delete(
    monkeypatch: pytest.MonkeyPatch, replaced: bool
) -> None:
    """#1123: the operator's release deletes the same way, under its own marker."""
    from google.cloud import bigquery

    class RecoveryClient(_RefusingClient):
        def create_table(self, table: Any, exists_ok: bool = False) -> Any:
            table._properties.update(etag="e", creationTime=1_700_000_000_000)
            return super().create_table(table, exists_ok)

        def list_jobs(self, **kwargs: Any) -> Any:
            return SimpleNamespace(pages=[])

    client = RecoveryClient([_rate_limited()])
    claim = BigQueryWriterClaim(client, bigquery, "proj", "ds", None, execution_project="proj")
    claim.acquire()

    def wait(seconds: float) -> None:
        if replaced:
            client.claims[claim.table_id].labels = {"stel_writer": "f" * 32}

    monkeypatch.setattr(
        "stel.adapters.bigquery_writer.time",
        SimpleNamespace(monotonic=lambda: 0.0, sleep=wait),
    )
    if replaced:
        with pytest.raises(AdapterError, match="could not be confirmed"):
            release_writer_claim(client, claim.table_id, run_id=claim.owner)
        assert client.attempts == 1 and client.claims
    else:
        release_writer_claim(client, claim.table_id, run_id=claim.owner)
        assert client.attempts == 2 and not client.claims


def test_writer_claim_tracks_jobs_without_transparent_retries_or_completed_job_growth() -> None:
    """#741: label jobs for recovery, disable retries and forget confirmed completions."""
    client = _FakeClient()
    owner = _adapter(client)
    with owner.writer_claim():
        owner.append_rows("docs", pl.DataFrame({"document_id": ["a"]}))
        owner.scalar("SELECT 1")
        claim = owner._writer_claim
        assert claim is not None
        assert not claim._jobs
        assert client.loads[0][2].labels["stel_writer"] == claim.owner
        assert client.queries[0][1].labels["stel_writer"] == claim.owner
        assert client.query_kwargs[0]["job_retry"] is None
        assert client.query_kwargs[0]["job_id_prefix"] == f"stel_{claim.owner}_"
        assert client.load_kwargs[0]["job_id_prefix"] == f"stel_{claim.owner}_"


def test_writer_claim_retains_ambiguous_table_metadata_mutation() -> None:
    """#741: a timed-out table deletion must not land after authority moves to another writer."""
    class LostDeleteClient(_FakeClient):
        def delete_table(self, table_id: str, not_found_ok: bool = False, **kwargs: Any) -> None:
            is_claim = table_id in self.claims
            super().delete_table(table_id, not_found_ok)
            if not is_claim:
                raise TimeoutError("sensitive-metadata-response")

    client = LostDeleteClient()
    owner = _adapter(client)
    with pytest.raises(AdapterError, match="claim retained") as error:
        owner.drop_table("docs")
    assert "sensitive-metadata-response" not in str(error.value)
    assert len(client.claims) == 1
    with pytest.raises(AdapterError, match="claim unavailable"):
        _adapter(client).append_rows("docs", pl.DataFrame({"document_id": ["a"]}))
    assert not client.loads


@pytest.mark.parametrize(
    ("command", "entry_point", "during_submission", "terminal_after_cancel"),
    [
        ("run", "run_project", False, True),
        ("build", "build_project", False, True),
        ("adopt", "adopt_project", False, True),
        ("run", "run_project", True, True),
        ("run", "run_project", False, False),
    ],
)
def test_sigterm_unwinds_bigquery_writer_claim(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    entry_point: str,
    during_submission: bool,
    terminal_after_cancel: bool,
) -> None:
    """#759: the command must cancel its job and release the claim on SIGTERM."""
    class InterruptedJob(_FakeJob):
        state = "RUNNING"
        cancel_requested = False

        def result(self, timeout: Any = None) -> list[_FakeRow]:
            signal.raise_signal(signal.SIGTERM)
            pytest.fail("SIGTERM did not interrupt the job wait")

        def reload(self, *, client: Any, retry: Any, timeout: float) -> None:
            pass

        def cancel(self, **kwargs: Any) -> bool:
            self.cancel_requested = True
            if terminal_after_cancel:
                self.state = "DONE"
            return True

    class InterruptingClient(_FakeClient):
        def query(self, sql: str, job_config: Any = None, **kwargs: Any) -> _FakeJob:
            submitted = super().query(sql, job_config, **kwargs)
            if during_submission:
                signal.raise_signal(signal.SIGTERM)
            return submitted

    now = 0.0

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    monkeypatch.setattr(
        "stel.adapters.bigquery_writer.time",
        SimpleNamespace(monotonic=lambda: now, sleep=advance),
    )
    job = InterruptedJob()
    client = InterruptingClient()
    client.query_results.append(job)
    adapter = _adapter(client)

    def execute(*args: Any, **kwargs: Any) -> None:
        with adapter.writer_claim():
            try:
                adapter.scalar("SELECT 1")
            except KeyboardInterrupt:
                with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(KeyboardInterrupt):
                    pool.submit(adapter.scalar, "SELECT 2").result()
                raise

    # The command imports its entry point inside its body (issue #818), so the
    # patch goes on the module that owns it.
    owner = "adopt" if entry_point == "adopt_project" else "runner"
    monkeypatch.setattr(f"stel.{owner}.{entry_point}", execute)
    previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        result = CliRunner().invoke(cli, [command, "--select", "docs"])
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert result.exit_code == 1, result.output
    assert job.cancel_requested
    assert len(client.queries) == 1
    if terminal_after_cancel:
        assert "Aborted!" in result.output
        assert not client.claims
    else:
        assert "claim retained" in result.output
        assert client.claims


class _InFlightJob(_FakeJob):
    """A query job that is still RUNNING when the operator interrupts (#834)."""

    def __init__(self, *, finishes_on_cancel: bool, interrupt: Callable[[], None]) -> None:
        super().__init__()
        self.state = "RUNNING"
        self.cancel_calls = 0
        self._finishes_on_cancel = finishes_on_cancel
        self._interrupt = interrupt

    def result(self, timeout: Any = None) -> list[_FakeRow]:
        self._interrupt()
        pytest.fail("the interrupt did not abort the job wait")

    def done(self) -> bool:
        return self.state == "DONE"

    def reload(self, *, client: Any, retry: Any, timeout: float) -> None:
        pass

    def cancel(self, **kwargs: Any) -> bool:
        self.cancel_calls += 1
        if self._finishes_on_cancel:
            self.state = "DONE"
        return True


def _fake_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 0.0

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    monkeypatch.setattr(
        "stel.adapters.bigquery_writer.time",
        SimpleNamespace(monotonic=lambda: now, sleep=advance),
    )


def _sigint() -> None:
    signal.raise_signal(signal.SIGINT)


def _raise_keyboard_interrupt() -> None:
    raise KeyboardInterrupt


@pytest.mark.parametrize("interrupt", [_sigint, _raise_keyboard_interrupt])
def test_interrupt_during_job_result_cancels_job_and_releases_claim(
    monkeypatch: pytest.MonkeyPatch, interrupt: Callable[[], None]
) -> None:
    """#834: an interrupt mid job.result() cancels the job, waits, releases, and still propagates.

    The KeyboardInterrupt must reach the caller as itself, not as the
    AdapterError that a retained claim raises, and the adapter must not be
    poisoned for the next operation.
    """
    _fake_clock(monkeypatch)
    job = _InFlightJob(finishes_on_cancel=True, interrupt=interrupt)
    client = _FakeClient()
    client.query_results.append(job)
    adapter = _adapter(client)
    with interrupt_on_termination(), pytest.raises(KeyboardInterrupt):
        with adapter.writer_claim():
            adapter.scalar("SELECT 1")
    assert job.cancel_calls == 1
    assert not client.claims
    assert not adapter._writer_poisoned


def test_interrupt_with_no_job_in_flight_releases_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    """#834: nothing to cancel, so the interrupt releases at once and propagates."""
    _fake_clock(monkeypatch)
    client = _FakeClient()
    adapter = _adapter(client)
    with interrupt_on_termination(), pytest.raises(KeyboardInterrupt):
        with adapter.writer_claim():
            assert client.claims
            _sigint()
            check_interruption()
    assert not client.claims


def test_interrupt_keeps_claim_when_job_never_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    """#834: an uncancellable job past the bound keeps the claim and the error says why."""
    _fake_clock(monkeypatch)
    job = _InFlightJob(finishes_on_cancel=False, interrupt=_sigint)
    client = _FakeClient()
    client.query_results.append(job)
    adapter = _adapter(client)
    with interrupt_on_termination(), pytest.raises(WriterClaimRetainedError) as error:
        with adapter.writer_claim():
            adapter.scalar("SELECT 1")
    assert job.cancel_calls == 1
    assert "claim retained" in str(error.value)
    assert "cancellation was requested" in str(error.value)
    assert len(client.claims) == 1
    assert adapter._writer_poisoned


def test_writer_claim_cli_verifies_all_jobs_before_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#759: recover only the specified stopped holder with complete, terminal job evidence."""
    from google.cloud import bigquery

    created = datetime(2026, 11, 7, 18, 33, 24, tzinfo=UTC)

    class RecoveryClient(_FakeClient):
        changed = False

        def create_table(self, table: Any, exists_ok: bool = False) -> Any:
            table._properties.update(
                etag="claim-etag", creationTime=int(created.timestamp() * 1000)
            )
            return super().create_table(table, exists_ok)

        def list_jobs(self, **kwargs: Any) -> Any:
            assert kwargs == {
                "project": "original-billing",
                "all_users": True,
                "min_creation_time": created,
            }
            return SimpleNamespace(pages=[SimpleNamespace(raw_page=page) for page in pages])

        def update_table(self, table: Any, fields: list[str], **kwargs: Any) -> Any:
            if fields == ["labels"]:
                from google.api_core.exceptions import PreconditionFailed

                assert table.etag == "claim-etag"
                assert kwargs == {"retry": None}
                if self.changed:
                    table.labels.pop("stel_recovery")
                    raise PreconditionFailed("sensitive API response")
            return super().update_table(table, fields, **kwargs)

        def delete_table(self, table_id: str, not_found_ok: bool = False, **kwargs: Any) -> None:
            assert kwargs == {"retry": None}
            assert self.claims[table_id].labels["stel_recovery"]
            super().delete_table(table_id, not_found_ok)

    client = RecoveryClient()
    claim = BigQueryWriterClaim(
        client, bigquery, "proj", "ds", None, execution_project="original-billing"
    )
    claim.acquire()
    with pytest.raises(AdapterError, match="Claim created at " + re.escape(created.isoformat())):
        with _adapter(client).writer_claim():
            pytest.fail("the dataset already has a writer")

    (tmp_path / "stel_project.yml").write_text(
        "name: recovery\nprofile: recovery\n", encoding="utf-8"
    )
    (tmp_path / "profiles.yml").write_text(
        "recovery:\n"
        "  target: prod\n"
        "  outputs:\n"
        "    prod:\n"
        "      warehouse:\n"
        "        type: bigquery\n"
        "        project: proj\n"
        "        dataset: ds\n"
        "        execution_project: recovery-billing\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(BigQueryAdapter, "_make_client", lambda self: client)
    runner = CliRunner()
    args = ["writer-claim", "--project-dir", str(tmp_path), "--profiles-dir", str(tmp_path)]
    status = runner.invoke(cli, [*args, "status"])
    assert status.exit_code == 0, status.output
    payload = json.loads(status.output)
    assert payload["status"] == "claimed"
    assert payload["run_id"] == claim.owner
    assert payload["created_at"] == created.isoformat()
    assert payload["hostname"] and payload["pid"] == os.getpid()
    assert payload["started_at"] and payload["execution_project"] == "original-billing"

    job = {"jobReference": {"jobId": f"{claim.job_id_prefix}load"}, "state": "PENDING"}
    pages = [{"jobs": []}, {"jobs": [job]}]
    release = [*args, "release", "--run-id", claim.owner]
    assert runner.invoke(cli, release).exit_code == 2
    release.append("--confirm-quiescent")
    result = runner.invoke(cli, release)
    assert result.exit_code == 1 and "still active" in result.output
    assert "stel_recovery" not in client.claims[claim.table_id].labels

    job["state"] = "DONE"
    pages.append({"unreachable": ["europe-west5"]})
    result = runner.invoke(cli, release)
    assert result.exit_code == 1 and "every location" in result.output
    assert claim.table_id in client.claims

    pages.pop()
    client.changed = True
    result = runner.invoke(cli, release)
    assert result.exit_code == 1 and "could not be confirmed" in result.output
    assert "sensitive API response" not in result.output
    assert claim.table_id in client.claims

    client.changed = False
    result = runner.invoke(cli, release)
    assert result.exit_code == 0, result.output
    assert not client.claims
    assert not client.queries


def test_list_tables_filters_internal() -> None:
    client = _FakeClient()
    client.listing = ["docs", "stel_state", "stel_test_failures__docs__not_null"]
    adapter = _adapter(client)
    assert adapter.list_tables() == ["docs"]


# ─── model-level warehouse_options (issue #91) ──────────────────────────────


def _parse_options(payload: dict[str, Any]) -> Any:
    return _adapter().parse_warehouse_options(payload, model_name="filings")


def test_warehouse_options_partition_and_cluster_parse() -> None:
    opts = _parse_options(
        {
            "partition_by": {"field": "filing_date", "granularity": "day"},
            "cluster_by": ["cik", "form_type"],
        }
    )
    assert opts.partition_by.field == "filing_date"
    assert opts.partition_by.data_type == "date"
    assert opts.cluster_by == ["cik", "form_type"]


def test_warehouse_options_single_cluster_column_string() -> None:
    assert _parse_options({"cluster_by": "cik"}).cluster_by == ["cik"]


def test_warehouse_options_reject_unknown_key() -> None:
    with pytest.raises(AdapterError, match="partiton_by"):
        _parse_options({"partiton_by": {"field": "d"}})


def test_warehouse_options_int64_requires_range() -> None:
    with pytest.raises(AdapterError, match="range"):
        _parse_options({"partition_by": {"field": "bucket", "data_type": "int64"}})


def test_warehouse_options_range_only_for_int64() -> None:
    with pytest.raises(AdapterError, match="int64"):
        _parse_options(
            {
                "partition_by": {
                    "field": "filing_date",
                    "range": {"start": 0, "end": 10, "interval": 1},
                }
            }
        )


def test_warehouse_options_date_hour_rejected() -> None:
    with pytest.raises(AdapterError, match="hour"):
        _parse_options({"partition_by": {"field": "d", "granularity": "hour"}})


def test_warehouse_options_cluster_limit_four() -> None:
    with pytest.raises(AdapterError, match="cluster_by"):
        _parse_options({"cluster_by": ["a", "b", "c", "d", "e"]})


def _adapter_with_iceberg_defaults(*, target_name: str = "prod") -> BigQueryAdapter:
    adapter = _adapter(
        warehouse_defaults={
            "table_format": "iceberg",
            "connection": "proj.us.biglake",
            "external_volume": "gs://iceberg-bucket/stel",
            "labels": {"managed_by": "stel"},
        }
    )
    adapter._cfg.bind_target_name(target_name)
    return adapter


def test_profile_warehouse_defaults_derive_target_dataset_model_uri() -> None:
    prod = _adapter_with_iceberg_defaults(target_name="prod")
    dev = _adapter_with_iceberg_defaults(target_name="dev")

    prod_options = prod.parse_warehouse_options({}, model_name="filings")
    dev_options = dev.parse_warehouse_options({}, model_name="filings")

    assert isinstance(prod_options, BigQueryWarehouseOptions)
    assert isinstance(dev_options, BigQueryWarehouseOptions)
    assert prod_options.storage_uri == "gs://iceberg-bucket/stel/prod/ds/filings"
    assert dev_options.storage_uri == "gs://iceberg-bucket/stel/dev/ds/filings"
    assert prod_options.connection == "proj.us.biglake"
    assert prod_options.labels == {"managed_by": "stel"}


def test_model_warehouse_options_override_profile_defaults() -> None:
    adapter = _adapter_with_iceberg_defaults()

    options = adapter.parse_warehouse_options(
        {
            "connection": "DEFAULT",
            "storage_uri": "gs://custom-bucket/filings",
            "labels": {"team": "econ"},
        },
        model_name="filings",
    )

    assert isinstance(options, BigQueryWarehouseOptions)
    assert options.connection == "DEFAULT"
    assert options.storage_uri == "gs://custom-bucket/filings"
    assert options.labels == {"team": "econ"}


def test_model_can_opt_out_of_profile_warehouse_defaults() -> None:
    adapter = _adapter_with_iceberg_defaults()

    assert (
        adapter.parse_warehouse_options({"inherit": False}, model_name="scratch")
        is None
    )
    options = adapter.parse_warehouse_options(
        {"inherit": False, "cluster_by": ["document_id"]},
        model_name="scratch",
    )
    assert isinstance(options, BigQueryWarehouseOptions)
    assert options.table_format is None
    assert options.cluster_by == ["document_id"]


def test_model_warehouse_options_inherit_requires_boolean() -> None:
    adapter = _adapter_with_iceberg_defaults()
    with pytest.raises(AdapterError, match=r"inherit must be true or false"):
        adapter.parse_warehouse_options(
            {"inherit": "sometimes"},
            model_name="filings",
        )


def test_bigquery_warehouse_defaults_reject_unsafe_or_invalid_volume() -> None:
    with pytest.raises(AdapterError, match=r"storage_uri.*external_volume"):
        parse_warehouse_config(
            {
                "type": "bigquery",
                "project": "proj",
                "warehouse_defaults": {
                    "table_format": "iceberg",
                    "connection": "proj.us.biglake",
                    "storage_uri": "gs://shared/all-models",
                },
            }
        )
    with pytest.raises(AdapterError, match=r"external_volume.*gs://"):
        parse_warehouse_config(
            {
                "type": "bigquery",
                "project": "proj",
                "warehouse_defaults": {
                    "table_format": "iceberg",
                    "connection": "proj.us.biglake",
                    "external_volume": "s3://wrong-bucket",
                },
            }
        )


def test_bigquery_warehouse_defaults_require_complete_iceberg_policy() -> None:
    with pytest.raises(AdapterError, match="requires `external_volume`"):
        parse_warehouse_config(
            {
                "type": "bigquery",
                "project": "proj",
                "warehouse_defaults": {
                    "table_format": "iceberg",
                    "connection": "proj.us.biglake",
                },
            }
        )
    with pytest.raises(AdapterError, match=r"requires.*connection"):
        parse_warehouse_config(
            {
                "type": "bigquery",
                "project": "proj",
                "warehouse_defaults": {
                    "table_format": "iceberg",
                    "external_volume": "gs://iceberg-bucket",
                },
            }
        )


def test_partition_expression_ddl_forms() -> None:
    adapter = _adapter()

    def expr(**payload: Any) -> str:
        from stel.adapters.bigquery import BigQueryPartitionBy

        return adapter._partition_expression(BigQueryPartitionBy(**payload))

    assert expr(field="d") == "`d`"
    assert expr(field="d", granularity="month") == "DATE_TRUNC(`d`, MONTH)"
    assert (
        expr(field="ts", data_type="timestamp", granularity="hour")
        == "TIMESTAMP_TRUNC(`ts`, HOUR)"
    )
    assert (
        expr(field="dt", data_type="datetime", granularity="year")
        == "DATETIME_TRUNC(`dt`, YEAR)"
    )
    assert (
        expr(field="n", data_type="int64", range={"start": 0, "end": 100, "interval": 10})
        == "RANGE_BUCKET(`n`, GENERATE_ARRAY(0, 100, 10))"
    )
    assert expr() == "_PARTITIONDATE"
    assert expr(granularity="month", data_type="timestamp") == (
        "TIMESTAMP_TRUNC(_PARTITIONTIME, MONTH)"
    )


def test_materialize_full_applies_layout_and_replaces_atomically() -> None:
    from google.cloud import bigquery

    client = _FakeClient()
    adapter = _adapter(client)
    opts = _parse_options(
        {
            "partition_by": {"field": "filing_date"},
            "cluster_by": ["cik"],
        }
    )
    df = pl.DataFrame({"document_id": ["a"], "filing_date": ["2026-01-01"]})
    adapter.materialize_full("docs", df, options=opts)

    # Replacement is staged with the layout (validating it), then one
    # CREATE OR REPLACE swaps it in atomically — the target never disappears.
    _, staging_id, job_config = client.loads[0]
    assert staging_id.startswith("proj.ds.stel_staging__docs__")
    assert job_config.write_disposition == bigquery.WriteDisposition.WRITE_TRUNCATE
    assert job_config.time_partitioning.type_ == "DAY"
    assert job_config.time_partitioning.field == "filing_date"
    assert job_config.clustering_fields == ["cik"]
    swap_sql = client.queries[-1][0]
    staging_table = staging_id.removeprefix("proj.ds.")
    assert swap_sql == (
        "CREATE OR REPLACE TABLE `proj`.`ds`.`docs` "
        "PARTITION BY `filing_date` CLUSTER BY `cik` "
        f"AS SELECT * FROM `proj`.`ds`.`{staging_table}`"
    )
    assert client.dropped == [staging_id]  # only staging cleans up


def test_materialize_full_matching_partition_spec_replaces_atomically() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["document_id", "filing_date"]
    client.table_meta["proj.ds.docs"] = {
        "time_partitioning": SimpleNamespace(type_="DAY", field="filing_date")
    }
    adapter = _adapter(client)
    opts = _parse_options({"partition_by": {"field": "filing_date"}})
    df = pl.DataFrame({"document_id": ["a"], "filing_date": ["2026-01-01"]})
    adapter.materialize_full("docs", df, options=opts)

    swap_sql = client.queries[-1][0]
    assert swap_sql.startswith("CREATE OR REPLACE TABLE `proj`.`ds`.`docs` ")
    assert "proj.ds.docs" not in client.dropped


def test_materialize_full_partition_migration_falls_back_to_staged_swap() -> None:
    client = _FakeClient()
    # existing target is unpartitioned; the declared layout partitions it
    client.tables["proj.ds.docs"] = ["document_id", "filing_date"]
    adapter = _adapter(client)
    opts = _parse_options({"partition_by": {"field": "filing_date"}})
    df = pl.DataFrame({"document_id": ["a"], "filing_date": ["2026-01-01"]})
    adapter.materialize_full("docs", df, options=opts)

    # BigQuery cannot replace a table under a different partitioning spec:
    # the configured replacement renames in after the target drops.
    assert client.dropped == ["proj.ds.docs"]
    rename_sql = client.queries[-1][0]
    _, staging_id, _ = client.loads[0]
    staging_table = staging_id.removeprefix("proj.ds.")
    assert rename_sql == (
        f"ALTER TABLE `proj`.`ds`.`{staging_table}` RENAME TO `docs`"
    )


def test_materialize_full_bad_layout_keeps_target() -> None:
    class _FailingLoadClient(_FakeClient):
        def load_table_from_file(
            self, fobj: Any, table_id: str, job_config: Any = None, **kwargs: Any
        ) -> Any:
            raise RuntimeError("partition column type mismatch")

    client = _FailingLoadClient()
    adapter = _adapter(client)
    opts = _parse_options({"partition_by": {"field": "no_such_column"}})
    with pytest.raises(AdapterError, match="claim retained"):
        adapter.materialize_full(
            "docs", pl.DataFrame({"document_id": ["a"]}), options=opts
        )
    assert "proj.ds.docs" not in client.dropped  # last good table survives


def test_materialize_full_without_options_keeps_plain_truncate() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    adapter.materialize_full("docs", pl.DataFrame({"document_id": ["a"]}))
    assert client.dropped == []
    _, _, job_config = client.loads[0]
    assert job_config.time_partitioning is None
    assert job_config.clustering_fields is None


def test_incremental_first_load_creates_partitioned_table() -> None:
    client = _FakeClient()  # get_table -> NotFound
    adapter = _adapter(client)
    opts = _parse_options(
        {
            "partition_by": {
                "field": "bucket",
                "data_type": "int64",
                "range": {"start": 0, "end": 100, "interval": 10},
            }
        }
    )
    df = pl.DataFrame({"document_id": ["a"], "bucket": [7]})
    adapter.materialize_incremental(
        "docs", df, key_col="document_id", options=opts
    )
    _, _, job_config = client.loads[0]
    assert job_config.range_partitioning.field == "bucket"
    assert job_config.range_partitioning.range_.start == 0
    assert job_config.range_partitioning.range_.end == 100
    assert job_config.range_partitioning.range_.interval == 10


def test_incremental_existing_table_keeps_layout() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["document_id", "filing_date"]
    adapter = _adapter(client)
    opts = _parse_options({"partition_by": {"field": "filing_date"}})
    df = pl.DataFrame({"document_id": ["a"], "filing_date": ["2026-01-01"]})
    adapter.materialize_incremental("docs", df, key_col="document_id", options=opts)

    # the staging load and MERGE never carry a partitioning spec
    for _, _, job_config in client.loads:
        assert job_config.time_partitioning is None


def test_full_chunks_ctas_carries_partition_and_cluster_clauses() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    opts = _parse_options(
        {
            "partition_by": {"field": "filing_date", "granularity": "month"},
            "cluster_by": ["cik", "form_type"],
        }
    )
    total = adapter.materialize_full_chunks(
        "docs",
        iter([pl.DataFrame({"document_id": ["a"], "filing_date": ["2026-01-01"]})]),
        options=opts,
    )
    assert total == 1
    create_sql = client.queries[0][0]
    # the layout validates inside the atomic CREATE OR REPLACE — no staged swap
    assert create_sql.startswith("CREATE OR REPLACE TABLE `proj`.`ds`.`docs` ")
    assert (
        "PARTITION BY DATE_TRUNC(`filing_date`, MONTH) "
        "CLUSTER BY `cik`, `form_type` AS SELECT" in create_sql
    )
    assert len(client.queries) == 1
    assert all(d.startswith("proj.ds.stel_staging__docs__") for d in client.dropped)


def test_full_chunks_partition_migration_falls_back_to_staged_swap() -> None:
    client = _FakeClient()
    # existing target is unpartitioned; the declared layout partitions it
    client.tables["proj.ds.docs"] = ["document_id", "filing_date"]
    adapter = _adapter(client)
    opts = _parse_options({"partition_by": {"field": "filing_date"}})
    adapter.materialize_full_chunks(
        "docs",
        iter([pl.DataFrame({"document_id": ["a"], "filing_date": ["2026-01-01"]})]),
        options=opts,
    )
    create_sql = client.queries[0][0]
    # the replacement is created (validating the layout) before any drop
    assert create_sql.startswith("CREATE TABLE `proj`.`ds`.`stel_staging__docs__")
    assert client.dropped[0] == "proj.ds.docs"
    assert "RENAME TO `docs`" in client.queries[1][0]


def test_full_chunks_bad_layout_keeps_target() -> None:
    client = _FakeClient()
    client.query_results = [_FailingJob()]  # replacement CTAS rejected
    adapter = _adapter(client)
    opts = _parse_options({"cluster_by": ["no_such_column"]})
    with pytest.raises(RuntimeError, match="simulated"):
        adapter.materialize_full_chunks(
            "docs", iter([pl.DataFrame({"document_id": ["a"]})]), options=opts
        )
    assert "proj.ds.docs" not in client.dropped  # last good table survives
    # the staging table is cleaned up; the failed CREATE OR REPLACE never
    # touched the target
    assert all(d.startswith("proj.ds.stel_staging__docs__") for d in client.dropped)
    assert len(client.dropped) == 1


def test_table_options_require_partitioning_where_relevant() -> None:
    with pytest.raises(AdapterError, match="require_partition_filter"):
        _parse_options({"require_partition_filter": True})
    with pytest.raises(AdapterError, match="partition_expiration_days"):
        _parse_options({"partition_expiration_days": 30})


def test_labels_validated_client_side() -> None:
    with pytest.raises(AdapterError, match="label key"):
        _parse_options({"labels": {"Team": "econ"}})
    with pytest.raises(AdapterError, match="label value"):
        _parse_options({"labels": {"team": "Econ!"}})
    assert _parse_options({"labels": {"team": "econ"}}).labels == {"team": "econ"}


def test_materialize_full_applies_table_options_and_kms() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    opts = _parse_options(
        {
            "partition_by": {"field": "filing_date"},
            "require_partition_filter": True,
            "partition_expiration_days": 90,
            "hours_to_expiration": 48,
            "labels": {"team": "econ", "env": "prod"},
            "kms_key_name": "projects/p/locations/us/keyRings/r/cryptoKeys/k",
        }
    )
    df = pl.DataFrame({"document_id": ["a"], "filing_date": ["2026-01-01"]})
    adapter.materialize_full("docs", df, options=opts)

    _, _, job_config = client.loads[0]
    assert job_config.destination_encryption_configuration.kms_key_name == (
        "projects/p/locations/us/keyRings/r/cryptoKeys/k"
    )
    assert job_config.labels == {
        "team": "econ", "env": "prod", "stel_writer": job_config.labels["stel_writer"]
    }

    swap_sql, swap_config = client.queries[0]
    # every table option — kms included — rides the atomic CREATE OR REPLACE
    assert swap_sql.startswith("CREATE OR REPLACE TABLE `proj`.`ds`.`docs` ")
    assert " OPTIONS (" in swap_sql
    assert "require_partition_filter = TRUE" in swap_sql
    assert "partition_expiration_days = 90" in swap_sql
    assert (
        "expiration_timestamp = TIMESTAMP_ADD(CURRENT_TIMESTAMP(), "
        "INTERVAL 48 HOUR)" in swap_sql
    )
    assert "labels = [('env', 'prod'), ('team', 'econ')]" in swap_sql
    assert (
        "kms_key_name = 'projects/p/locations/us/keyRings/r/cryptoKeys/k'"
        in swap_sql
    )
    assert swap_config.labels == job_config.labels


def test_partition_migration_configures_staging_before_swap() -> None:
    client = _FakeClient()
    # existing target is unpartitioned; the declared layout partitions it
    client.tables["proj.ds.docs"] = ["document_id", "filing_date"]
    adapter = _adapter(client)
    opts = _parse_options(
        {
            "partition_by": {"field": "filing_date"},
            "require_partition_filter": True,
            "kms_key_name": "projects/p/locations/us/keyRings/r/cryptoKeys/k",
        }
    )
    df = pl.DataFrame({"document_id": ["a"], "filing_date": ["2026-01-01"]})
    adapter.materialize_full("docs", df, options=opts)

    alter_sql, _ = client.queries[0]
    # options are configured on the staging replacement before the swap
    assert alter_sql.startswith("ALTER TABLE `proj`.`ds`.`stel_staging__docs__")
    assert " SET OPTIONS (" in alter_sql
    assert "require_partition_filter = TRUE" in alter_sql
    assert "kms_key_name" not in alter_sql  # set at create, never re-keyed
    assert client.dropped == ["proj.ds.docs"]


def test_incremental_create_applies_post_create_options() -> None:
    client = _FakeClient()  # get_table -> NotFound
    adapter = _adapter(client)
    opts = _parse_options(
        {"partition_by": {"field": "filing_date"}, "require_partition_filter": True}
    )
    df = pl.DataFrame({"document_id": ["a"], "filing_date": ["2026-01-01"]})
    adapter.materialize_incremental("docs", df, key_col="document_id", options=opts)
    alter_sql, _ = client.queries[0]
    assert alter_sql.startswith("ALTER TABLE")
    assert "require_partition_filter = TRUE" in alter_sql


def test_full_chunks_ctas_carries_options_clause() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    opts = _parse_options(
        {
            "partition_by": {"field": "filing_date"},
            "labels": {"team": "econ"},
            "kms_key_name": "projects/p/locations/us/keyRings/r/cryptoKeys/k",
        }
    )
    adapter.materialize_full_chunks(
        "docs",
        iter([pl.DataFrame({"document_id": ["a"], "filing_date": ["2026-01-01"]})]),
        options=opts,
    )
    swap_sql = client.queries[0][0]
    assert "PARTITION BY `filing_date` OPTIONS (" in swap_sql
    assert "labels = [('team', 'econ')]" in swap_sql
    assert (
        "kms_key_name = 'projects/p/locations/us/keyRings/r/cryptoKeys/k'"
        in swap_sql
    )
    # labels also ride the load + swap jobs
    assert client.loads[0][2].labels == {
        "team": "econ", "stel_writer": client.loads[0][2].labels["stel_writer"]
    }
    assert client.queries[0][1].labels == client.loads[0][2].labels


# ─── the incremental MERGE is pruned to the batch's layout (issue #664) ──────
#
# A MERGE joined only on the key reads every partition and block that might
# hold a key: 4.45 GiB per flush against the 28.5 GiB SEC embeddings table.
# With the batch's own range over the partition column and value lists over
# the clustering columns in the join, BigQuery skips the rest -- but only
# after a guard proves no matched target row lies outside them, since such a
# row would otherwise be inserted a second time.

_SEC_LAYOUT = {
    "partition_by": {"field": "filing_date", "granularity": "month"},
    "cluster_by": ["symbol", "form_type"],
}


def _sec_batch(**overrides: Any) -> pl.DataFrame:
    columns: dict[str, Any] = {
        "context_id": ["a", "b", "c"],
        "filing_date": [date(2026, 3, 1), date(2026, 1, 5), date(2026, 2, 9)],
        "symbol": ["MSFT", "AAPL", "AAPL"],
        "form_type": ["10-K", "10-K", "8-K"],
        "embedding": [[0.1], [0.2], [0.3]],
    }
    columns.update(overrides)
    return pl.DataFrame(columns)


def _sec_merge(client: _FakeClient, df: pl.DataFrame, layout: dict[str, Any]) -> str:
    probe = _adapter()
    client.tables["proj.ds.emb"] = [
        SimpleNamespace(
            name=name,
            field_type=probe._bq_column_type(
                cast("pl.DataType", dtype.inner) if isinstance(dtype, pl.List) else dtype
            ),
            mode="REPEATED" if isinstance(dtype, pl.List) else "NULLABLE",
        )
        for name, dtype in df.schema.items()
    ]
    adapter = _adapter(client)
    adapter.materialize_incremental(
        "emb", df, key_col="context_id", options=_parse_options(layout)
    )
    assert len(client.queries) == 1  # the guard and the MERGE are one script
    return client.queries[0][0]


def test_bigquery_layout_pruning_columns_are_the_declared_partition_and_clusters() -> None:
    from stel.adapters import LayoutPruningColumns
    from stel.adapters.base import NO_LAYOUT_PRUNING

    adapter = _adapter()
    assert adapter.layout_pruning_columns(None) is NO_LAYOUT_PRUNING
    assert adapter.layout_pruning_columns(_parse_options(_SEC_LAYOUT)) == (
        LayoutPruningColumns("filing_date", ("symbol", "form_type"))
    )
    # Ingestion-time partitioning has no column to prune on.
    assert adapter.layout_pruning_columns(
        _parse_options({"partition_by": {"data_type": "timestamp"}, "cluster_by": "cik"})
    ) == LayoutPruningColumns(None, ("cik",))


def test_incremental_merge_is_pruned_to_the_batch_layout_behind_a_guard() -> None:
    client = _FakeClient()
    script = _sec_merge(client, _sec_batch(), _SEC_LAYOUT)
    staging = client.loads[0][1]
    staging_ref = "`proj`.`ds`.`" + staging.split(".")[-1] + "`"

    # The batch's values are read from the staging table inside the script,
    # the form BigQuery's partition pruning is documented to honor.
    assert (
        f"DECLARE stel_prune_lo DEFAULT (SELECT MIN(`filing_date`) FROM {staging_ref});"
        in script
    )
    assert (
        f"DECLARE stel_prune_hi DEFAULT (SELECT MAX(`filing_date`) FROM {staging_ref});"
        in script
    )
    assert (
        "DECLARE stel_prune_in_0 DEFAULT "
        f"ARRAY(SELECT DISTINCT `symbol` FROM {staging_ref});" in script
    )
    assert (
        "DECLARE stel_prune_in_1 DEFAULT "
        f"ARRAY(SELECT DISTINCT `form_type` FROM {staging_ref});" in script
    )
    pruned = (
        "target.`filing_date` BETWEEN stel_prune_lo AND stel_prune_hi "
        "AND target.`symbol` IN UNNEST(stel_prune_in_0) "
        "AND target.`form_type` IN UNNEST(stel_prune_in_1)"
    )
    # The guard joins the target to the batch on the key and asks whether any
    # matched row falls outside the pruned join; NULL counts as outside.
    assert (
        "SET stel_prune_strays = EXISTS(SELECT 1 FROM `proj`.`ds`.`emb` AS target "
        f"JOIN {staging_ref} AS source ON target.`context_id` = source.`context_id` "
        f"WHERE NOT COALESCE({pruned}, FALSE));" in script
    )
    head = f"MERGE `proj`.`ds`.`emb` AS target USING {staging_ref} AS source ON "
    unpruned_merge, pruned_merge = (
        line for line in script.splitlines() if line.startswith("MERGE ")
    )
    assert script.index("IF stel_prune_strays THEN") < script.index(unpruned_merge)
    assert unpruned_merge.startswith(f"{head}target.`context_id` = source.`context_id` WHEN")
    assert pruned_merge.startswith(
        f"{head}target.`context_id` = source.`context_id` AND {pruned} WHEN"
    )
    assert script.index("ELSE") < script.index(pruned_merge) < script.index("END IF;")
    # Both branches are the same MERGE otherwise.
    for merge in (unpruned_merge, pruned_merge):
        assert "WHEN MATCHED THEN UPDATE SET" in merge
        assert (
            "WHEN NOT MATCHED THEN INSERT (`context_id`, `filing_date`, `symbol`, "
            "`form_type`, `embedding`)" in merge
        )
    assert client.dropped == [staging]


def test_merge_pruning_keeps_the_fingerprint_and_labels() -> None:
    """The pruned join composes with #281's change-detection fingerprint and
    #91's job labels; neither moved."""
    client = _FakeClient()
    client.tables["proj.ds.emb"] = _typed_fields(
        context_id="STRING",
        filing_date="DATE",
        symbol="STRING",
        form_type="STRING",
        embedding="FLOAT",
    )
    adapter = _adapter(client)
    adapter.materialize_incremental(
        "emb",
        _sec_batch(),
        key_col="context_id",
        options=_parse_options({**_SEC_LAYOUT, "labels": {"team": "econ"}}),
        update_when_changed=["embedding"],
    )
    script, config = client.queries[0]
    assert script.count("WHEN MATCHED AND (") == 2
    assert config.labels == {"team": "econ", "stel_writer": config.labels["stel_writer"]}


def test_merge_pruning_skips_a_layout_column_with_a_null_in_the_batch() -> None:
    """A NULL matches no list and no range, so a matched target row would fall
    outside the pruned join and the guard would reject the whole batch. The
    column with the NULL is left out; the others still prune."""
    client = _FakeClient()
    script = _sec_merge(client, _sec_batch(symbol=["MSFT", None, "AAPL"]), _SEC_LAYOUT)
    assert "stel_prune_lo" in script
    assert "`symbol` IN UNNEST" not in script
    assert "target.`form_type` IN UNNEST(stel_prune_in_0)" in script


def test_merge_pruning_skips_a_clustering_column_past_the_membership_limit() -> None:
    """A clustering column with (nearly) one value per row -- a per-row id
    beside the key -- would make the value list the size of the batch and
    skip nothing. Past the limit the column is left out; at it, pushed."""
    from stel.adapters.base import LAYOUT_MEMBERSHIP_LIMIT

    layout = {"cluster_by": ["parent_id"]}
    n = LAYOUT_MEMBERSHIP_LIMIT + 1
    wide = pl.DataFrame({"context_id": [str(i) for i in range(n)], "parent_id": list(range(n))})
    script = _sec_merge(_FakeClient(), wide, layout)
    assert script.startswith("MERGE `proj`.`ds`.`emb` AS target")  # plain, no script
    at_limit = wide.head(LAYOUT_MEMBERSHIP_LIMIT)
    script = _sec_merge(_FakeClient(), at_limit, layout)
    assert "target.`parent_id` IN UNNEST(stel_prune_in_0)" in script


def test_merge_pruning_never_repeats_the_key_or_an_absent_column() -> None:
    """Clustering on the merge key (#294's recipe) is already the join;
    repeating it as a value list would be the whole batch as an array for
    nothing. A declared layout column the batch does not carry cannot be
    read from staging. Either way the plain MERGE is issued."""
    df = pl.DataFrame({"context_id": ["a", "b"], "embedding": [[0.1], [0.2]]})
    script = _sec_merge(
        _FakeClient(),
        df,
        {"partition_by": {"field": "filing_date"}, "cluster_by": ["context_id"]},
    )
    assert script.startswith("MERGE `proj`.`ds`.`emb` AS target")
    assert "DECLARE" not in script


def test_bigquery_materialize_sql_incremental_prunes_from_staging_stats(
    _fixed_staging_uuid,
) -> None:
    """The SQL-model path has the batch only as a staged table, so one
    aggregate over staging answers the NULL and cardinality questions the
    frame answers in memory: `symbol` carries a NULL and is left out,
    `filing_date` and `form_type` prune."""
    client = _FakeClient()
    client.tables["proj.ds.tgt"] = ["id", "filing_date", "symbol", "form_type", "v"]
    _stage_schema(
        client,
        [
            ("id", "INTEGER"),
            ("filing_date", "DATE"),
            ("symbol", "STRING"),
            ("form_type", "STRING"),
            ("v", "STRING"),
        ],
    )
    client.query_results = [
        _FakeJob(),  # CREATE TABLE staging AS select_sql
        _FakeJob(rows=[(0, 0)]),  # unique-key check
        _FakeJob(rows=[(0, 40, 2, 7, 0, 3)]),  # nulls/distinct per candidate column
        # As BigQuery reports a script: no DML count on the parent job (each
        # statement is a child job), and the result of its last statement.
        _FakeJob(rows=[(3,)], affected=None),
    ]
    adapter = _adapter(client)
    result = adapter.materialize_sql_incremental(
        "tgt",
        "SELECT * FROM src",
        unique_key="id",
        options=_parse_options(_SEC_LAYOUT),
    )
    assert result.rows_written == 3
    stats_sql, _ = client.queries[2]
    assert stats_sql == (
        "SELECT COUNTIF(`filing_date` IS NULL), COUNT(DISTINCT `filing_date`), "
        "COUNTIF(`symbol` IS NULL), COUNT(DISTINCT `symbol`), "
        "COUNTIF(`form_type` IS NULL), COUNT(DISTINCT `form_type`) "
        f"FROM `proj`.`ds`.`{_STAGING_TABLE}`"
    )
    script, _ = client.queries[-1]
    assert (
        "ON T.`id` = S.`id` AND T.`filing_date` BETWEEN stel_prune_lo AND stel_prune_hi "
        "AND T.`form_type` IN UNNEST(stel_prune_in_0) WHEN MATCHED" in script
    )
    assert "`symbol` IN UNNEST" not in script
    # The count is the MERGE's own @@row_count, captured in whichever branch
    # ran, not the parent job's statistic -- which a script does not carry,
    # so a successful model used to report rows_written=0 (Codex review on
    # #670).
    assert script.count("SET stel_merge_rows = @@row_count;") == 2
    assert script.endswith("END IF;\nSELECT stel_merge_rows;")
    assert client.dropped == [_STAGING_ID]


def test_bigquery_sql_incremental_ignored_layout_column_is_not_pruned_on(
    _fixed_staging_uuid,
) -> None:
    """Codex review on #670 (P2): under `on_schema_change: ignore` a query
    that newly selects a declared layout column has that column dropped by
    reconciliation, because the target lacks it. Pruning still read the
    staged columns, so the guard and MERGE named `T.<column>` and BigQuery
    rejected a run the policy promised to let through. Pruning is now
    decided over the reconciled columns: `form_type`, absent from the
    target, is neither measured nor predicated on."""
    client = _FakeClient()
    client.tables["proj.ds.tgt"] = ["id", "filing_date", "v"]
    _stage_schema(
        client,
        [("id", "INTEGER"), ("filing_date", "DATE"), ("form_type", "STRING"), ("v", "STRING")],
    )
    client.query_results = [
        _FakeJob(),  # CREATE TABLE staging AS select_sql
        _FakeJob(rows=[(0, 0)]),  # unique-key check
        _FakeJob(rows=[(0, 40)]),  # nulls/distinct for filing_date alone
        _FakeJob(rows=[(2,)], affected=None),  # the script
    ]
    adapter = _adapter(client)
    result = adapter.materialize_sql_incremental(
        "tgt",
        "SELECT * FROM src",
        unique_key="id",
        options=_parse_options(_SEC_LAYOUT),
        on_schema_change="ignore",
    )
    stats_sql, _ = client.queries[2]
    assert "form_type" not in stats_sql
    script, _ = client.queries[-1]
    assert "form_type" not in script
    assert "T.`filing_date` BETWEEN stel_prune_lo AND stel_prune_hi" in script
    assert result.rows_written == 2


def test_bigquery_materialize_sql_incremental_without_a_layout_issues_no_stats_query(
    _fixed_staging_uuid,
) -> None:
    """No declared layout, no extra query and no script: the plain MERGE of
    `test_bigquery_materialize_sql_incremental_builds_merge`, unchanged."""
    client = _FakeClient()
    client.tables["proj.ds.tgt"] = ["id", "v"]
    _stage_schema(client, [("id", "INTEGER"), ("v", "STRING")])
    client.query_results = [_FakeJob(), _FakeJob(rows=[(0, 0)]), _FakeJob(affected=1)]
    adapter = _adapter(client)
    adapter.materialize_sql_incremental("tgt", "SELECT id, v FROM src", unique_key="id")
    assert len(client.queries) == 3
    assert client.queries[-1][0].startswith("MERGE `proj`.`ds`.`tgt` AS T")


# ─── incremental_strategy: insert_overwrite ──────────────────────────────────


def test_insert_overwrite_requires_time_partitioning() -> None:
    with pytest.raises(AdapterError, match="requires"):
        _parse_options({"incremental_strategy": "insert_overwrite"})
    with pytest.raises(AdapterError, match="field"):
        _parse_options(
            {
                "incremental_strategy": "insert_overwrite",
                "partition_by": {"data_type": "timestamp"},  # ingestion-time
            }
        )
    with pytest.raises(AdapterError, match="time"):
        _parse_options(
            {
                "incremental_strategy": "insert_overwrite",
                "partition_by": {
                    "field": "n",
                    "data_type": "int64",
                    "range": {"start": 0, "end": 10, "interval": 1},
                },
            }
        )


def test_insert_overwrite_replaces_partitions_via_script() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["document_id", "filing_date"]
    adapter = _adapter(client)
    opts = _parse_options(
        {
            "incremental_strategy": "insert_overwrite",
            "partition_by": {"field": "filing_date"},
        }
    )
    df = pl.DataFrame({"document_id": ["a"], "filing_date": ["2026-01-01"]})
    adapter.materialize_incremental("docs", df, key_col="document_id", options=opts)

    script, _ = client.queries[0]
    assert "DECLARE stel_partitions ARRAY<DATE>;" in script
    assert (
        "SET stel_partitions = ARRAY(SELECT DISTINCT `filing_date` FROM"
        in script
    )
    assert "WHERE `filing_date` IS NOT NULL" in script
    assert "USING" in script and "ON FALSE" in script
    assert (
        "WHEN NOT MATCHED BY SOURCE AND target.`filing_date` "
        "IN UNNEST(stel_partitions) THEN DELETE" in script
    )
    assert "WHEN NOT MATCHED THEN INSERT (`document_id`, `filing_date`)" in script
    assert "WHEN MATCHED THEN UPDATE" not in script
    assert len(client.dropped) == 1  # staging cleanup


def test_insert_overwrite_monthly_truncates_partition_identity() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["document_id", "ts"]
    adapter = _adapter(client)
    opts = _parse_options(
        {
            "incremental_strategy": "insert_overwrite",
            "partition_by": {
                "field": "ts",
                "data_type": "timestamp",
                "granularity": "month",
            },
        }
    )
    df = pl.DataFrame({"document_id": ["a"], "ts": ["2026-01-01T00:00:00Z"]})
    adapter.materialize_incremental("docs", df, key_col="document_id", options=opts)
    script, _ = client.queries[0]
    assert "ARRAY<TIMESTAMP>" in script
    assert "SELECT DISTINCT TIMESTAMP_TRUNC(`ts`, MONTH)" in script
    assert "TIMESTAMP_TRUNC(target.`ts`, MONTH) IN UNNEST" in script


def test_insert_overwrite_needs_partition_column_in_batch() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = _typed_fields(document_id="STRING", x="INT64")
    adapter = _adapter(client)
    opts = _parse_options(
        {
            "incremental_strategy": "insert_overwrite",
            "partition_by": {"field": "filing_date"},
        }
    )
    df = pl.DataFrame({"document_id": ["a"], "x": [1]})
    with pytest.raises(AdapterError, match="filing_date"):
        adapter.materialize_incremental(
            "docs", df, key_col="document_id", options=opts
        )
    assert client.loads == []  # rejected before staging anything


def test_merge_stays_default_with_table_options() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["document_id", "filing_date"]
    adapter = _adapter(client)
    opts = _parse_options({"labels": {"team": "econ"}})
    df = pl.DataFrame({"document_id": ["a"], "filing_date": ["2026-01-01"]})
    adapter.materialize_incremental("docs", df, key_col="document_id", options=opts)
    sql, query_config = client.queries[0]
    assert sql.startswith("MERGE")
    assert "WHEN MATCHED THEN UPDATE SET" in sql
    assert query_config.labels == {
        "team": "econ", "stel_writer": query_config.labels["stel_writer"]
    }


def test_duckdb_ignores_warehouse_options(tmp_path: Path) -> None:
    from stel.adapters.duckdb import DuckDBAdapter

    cfg = parse_warehouse_config(
        {"type": "duckdb", "path": str(tmp_path / "wh.duckdb")}
    )
    adapter = create_adapter(cfg)
    assert isinstance(adapter, DuckDBAdapter)
    assert adapter.warehouse_options_model() is None
    parsed = adapter.parse_warehouse_options(
        {"partition_by": {"field": "filing_date"}}, model_name="filings"
    )
    assert parsed is None
    with adapter:
        rows = adapter.materialize_full(
            "docs", pl.DataFrame({"document_id": ["a"]}), options=parsed
        )
    assert rows == 1


# ─── dbt sources export ─────────────────────────────────────────────────────


def test_emit_dbt_sources_for_bigquery(tmp_path: Path) -> None:
    from stel.dbt_export import build_dbt_sources

    (tmp_path / "stel_project.yml").write_text(
        "name: econ\nversion: '0.1.0'\nprofile: econ\n"
    )
    (tmp_path / "profiles.yml").write_text(
        "\n".join(
            [
                "econ:",
                "  target: prod",
                "  outputs:",
                "    prod:",
                "      warehouse:",
                "        type: bigquery",
                "        project: econ-lakehouse",
                "        dataset: documents",
            ]
        )
        + "\n"
    )
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.yml").write_text(
        "version: 2\nmodels:\n  - name: filings\n    transform:\n"
        "      type: python\n      module: transforms.x\n"
    )

    payload = build_dbt_sources(tmp_path)
    source = payload["sources"][0]
    assert source["database"] == "econ-lakehouse"
    assert source["schema"] == "documents"
    assert source["tables"][0]["name"] == "filings"


# ─── Iceberg / BigLake managed tables (issue #163) ──────────────────────────

_ICEBERG = {
    "table_format": "iceberg",
    "storage_uri": "gs://bucket/tbl",
    "connection": "proj.us.conn",
}


def test_iceberg_options_require_storage_uri_and_connection() -> None:
    with pytest.raises(ValidationError, match="requires"):
        BigQueryWarehouseOptions.model_validate({"table_format": "iceberg"})
    with pytest.raises(ValidationError, match="requires"):
        BigQueryWarehouseOptions.model_validate(
            {"table_format": "iceberg", "storage_uri": "gs://b/t"}
        )


def test_iceberg_keys_require_table_format() -> None:
    with pytest.raises(ValidationError, match="require `table_format: iceberg`"):
        BigQueryWarehouseOptions.model_validate({"storage_uri": "gs://b/t"})


def test_iceberg_storage_uri_must_be_gs() -> None:
    with pytest.raises(ValidationError, match="gs:// Cloud Storage URI"):
        BigQueryWarehouseOptions.model_validate({**_ICEBERG, "storage_uri": "s3://b/t"})


def test_iceberg_rejects_kms_and_int64_partitioning() -> None:
    with pytest.raises(ValidationError, match=r"kms_key_name.*iceberg"):
        BigQueryWarehouseOptions.model_validate(
            {**_ICEBERG, "kms_key_name": "projects/p/locations/l/keyRings/r/cryptoKeys/k"}
        )
    with pytest.raises(ValidationError, match="time partitioning only"):
        BigQueryWarehouseOptions.model_validate(
            {
                **_ICEBERG,
                "partition_by": {
                    "field": "n",
                    "data_type": "int64",
                    "range": {"start": 0, "end": 10, "interval": 1},
                },
            }
        )


def test_iceberg_column_ddl_maps_polars_dtypes() -> None:
    adapter = _adapter()
    df = pl.DataFrame(
        schema={
            "s": pl.String,
            "i": pl.Int32,
            "f": pl.Float64,
            "b": pl.Boolean,
            "d": pl.Date,
            "ts": pl.Datetime("us", "UTC"),
            "dt": pl.Datetime("us"),
            "vec": pl.List(pl.Float64),
            "obj": pl.Struct({"a": pl.Int64, "c": pl.String}),
            "n": pl.Decimal(10, 2),
        }
    )
    assert adapter._iceberg_column_ddl(df) == (
        "`s` STRING, `i` INT64, `f` FLOAT64, `b` BOOL, `d` DATE, "
        "`ts` TIMESTAMP, `dt` TIMESTAMP, `vec` ARRAY<FLOAT64>, "
        "`obj` STRUCT<`a` INT64, `c` STRING>, `n` NUMERIC"
    )


def test_iceberg_column_ddl_rejects_unsupported_types() -> None:
    adapter = _adapter()
    duration = pl.DataFrame(schema={"d": pl.Duration})
    with pytest.raises(AdapterError, match="column 'd'"):
        adapter._iceberg_column_ddl(duration)
    big = pl.DataFrame(schema={"n": pl.Decimal(20, 10)})
    with pytest.raises(AdapterError, match="BIGNUMERIC"):
        adapter._iceberg_column_ddl(big)


def test_materialize_full_iceberg_drops_creates_and_appends() -> None:
    from google.cloud import bigquery

    client = _FakeClient()
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a", "b"], "x": [1, 2]})
    assert adapter.materialize_full("docs", df, options=_parse_options(_ICEBERG)) == 2

    assert client.dropped == ["proj.ds.docs"]
    assert client.queries[0][0] == (
        "CREATE TABLE `proj`.`ds`.`docs` (`document_id` STRING, `x` INT64) "
        "WITH CONNECTION `proj.us.conn` OPTIONS (file_format = 'PARQUET', "
        "table_format = 'ICEBERG', storage_uri = 'gs://bucket/tbl')"
    )
    payload, table_id, job_config = client.loads[0]
    assert table_id == "proj.ds.docs"
    assert job_config.write_disposition == bigquery.WriteDisposition.WRITE_APPEND
    assert pl.read_parquet(io.BytesIO(payload)).rows() == [("a", 1), ("b", 2)]


def test_materialize_full_iceberg_default_connection_and_partition() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    opts = _parse_options(
        {
            **_ICEBERG,
            "connection": "DEFAULT",
            "partition_by": {"field": "filing_date"},
            "cluster_by": ["cik"],
        }
    )
    df = pl.DataFrame({"cik": ["1"], "filing_date": ["2026-01-01"]})
    adapter.materialize_full("docs", df, options=opts)

    assert client.queries[0][0] == (
        "CREATE TABLE `proj`.`ds`.`docs` (`cik` STRING, `filing_date` STRING) "
        "PARTITION BY `filing_date` CLUSTER BY `cik` "
        "WITH CONNECTION DEFAULT OPTIONS (file_format = 'PARQUET', "
        "table_format = 'ICEBERG', storage_uri = 'gs://bucket/tbl')"
    )


def test_incremental_iceberg_first_run_creates_then_appends() -> None:
    from google.cloud import bigquery

    client = _FakeClient()  # get_table -> NotFound
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a"], "x": [1]})
    adapter.materialize_incremental(
        "docs", df, key_col="document_id", options=_parse_options(_ICEBERG)
    )

    assert client.queries[0][0].startswith("CREATE TABLE `proj`.`ds`.`docs` (")
    assert "table_format = 'ICEBERG'" in client.queries[0][0]
    _, table_id, job_config = client.loads[0]
    assert table_id == "proj.ds.docs"
    assert job_config.write_disposition == bigquery.WriteDisposition.WRITE_APPEND


def test_incremental_iceberg_existing_table_merges() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = _typed_fields(document_id="STRING", x="INT64")
    # An existing Iceberg target matching the declared format merges normally.
    client.table_meta["proj.ds.docs"] = {"biglake_configuration": SimpleNamespace()}
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a"], "x": [9]})
    adapter.materialize_incremental(
        "docs", df, key_col="document_id", options=_parse_options(_ICEBERG)
    )

    merge_sql = client.queries[-1][0]
    assert merge_sql.startswith("MERGE `proj`.`ds`.`docs` AS target ")
    assert "WHEN MATCHED THEN UPDATE SET" in merge_sql


def test_incremental_iceberg_adds_columns_with_ddl() -> None:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = _typed_fields(document_id="STRING", x="INT64")
    client.table_meta["proj.ds.docs"] = {"biglake_configuration": SimpleNamespace()}
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a"], "x": [9], "y": ["new"]})
    adapter.materialize_incremental(
        "docs",
        df,
        key_col="document_id",
        on_schema_change="append_new_columns",
        options=_parse_options(_ICEBERG),
    )

    alter = next(q[0] for q in client.queries if q[0].startswith("ALTER TABLE"))
    assert alter == "ALTER TABLE `proj`.`ds`.`docs` ADD COLUMN `y` STRING"


def test_incremental_iceberg_declared_but_target_is_standard_fails_fast() -> None:
    # issue #289: declaring Iceberg against a pre-existing standard table used to
    # silently keep writing to the standard table. It must fail fast, naming the
    # fix, before any MERGE or load runs.
    client = _FakeClient()
    client.tables["proj.ds.docs"] = _typed_fields(
        document_id="STRING", x="INT64"
    )  # no biglake meta = standard
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a"], "x": [9]})
    with pytest.raises(
        AdapterError,
        match=r"exists as a standard table.*table_format: iceberg.*--full-refresh",
    ):
        adapter.materialize_incremental(
            "docs", df, key_col="document_id", options=_parse_options(_ICEBERG)
        )
    assert client.queries == []
    assert client.loads == []


def test_incremental_standard_but_target_is_iceberg_fails_fast() -> None:
    # The mirror drift: an Iceberg target with a config that no longer declares
    # the format must not silently MERGE as if it were standard.
    client = _FakeClient()
    client.tables["proj.ds.docs"] = _typed_fields(document_id="STRING", x="INT64")
    client.table_meta["proj.ds.docs"] = {"biglake_configuration": SimpleNamespace()}
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a"], "x": [9]})
    with pytest.raises(
        AdapterError,
        match=r"exists as an Iceberg table.*does not declare.*--full-refresh",
    ):
        adapter.materialize_incremental("docs", df, key_col="document_id")
    assert client.queries == []
    assert client.loads == []


def test_incremental_standard_target_and_standard_config_still_merges() -> None:
    # Matching (standard/standard) formats are unaffected by the guard.
    client = _FakeClient()
    client.tables["proj.ds.docs"] = _typed_fields(document_id="STRING", x="INT64")
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a"], "x": [9]})
    adapter.materialize_incremental("docs", df, key_col="document_id")
    assert client.queries[-1][0].startswith("MERGE `proj`.`ds`.`docs` AS target")


def test_incremental_cluster_by_is_inert_on_existing_target() -> None:
    # issue #294: cluster_by on an existing incremental target is a layout knob,
    # applied only at table creation. The MERGE path keeps the table's physical
    # layout — no clustering DDL — until --full-refresh rebuilds it (the rebuild
    # path applying CLUSTER BY is covered by
    # test_materialize_full_applies_layout_and_replaces_atomically).
    client = _FakeClient()
    client.tables["proj.ds.docs"] = _typed_fields(document_id="STRING", x="INT64")
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a"], "x": [1]})
    adapter.materialize_incremental(
        "docs",
        df,
        key_col="document_id",
        options=_parse_options({"cluster_by": ["document_id"]}),
    )
    assert any(q[0].startswith("MERGE `proj`.`ds`.`docs`") for q in client.queries)
    assert not any("CLUSTER BY" in q[0] for q in client.queries)
    assert not any(q[0].startswith("ALTER TABLE") for q in client.queries)


def test_incremental_cluster_by_change_is_not_a_format_mismatch() -> None:
    # issue #294 + #289: re-clustering a standard incremental target is a layout
    # change, not a storage-format change, so it must not trip the #289
    # format fail-fast — the MERGE proceeds normally.
    client = _FakeClient()
    client.tables["proj.ds.docs"] = _typed_fields(document_id="STRING", x="INT64")  # standard table
    adapter = _adapter(client)
    df = pl.DataFrame({"document_id": ["a"], "x": [1]})
    adapter.materialize_incremental(
        "docs",
        df,
        key_col="document_id",
        options=_parse_options({"cluster_by": ["document_id", "x"]}),
    )
    # `x` is a clustering column the batch can prune on (issue #664), so the
    # statement is the guarded script around the MERGE, not the bare MERGE.
    assert "MERGE `proj`.`ds`.`docs` AS target" in client.queries[-1][0]


def test_materialize_full_iceberg_validates_schema_before_dropping() -> None:
    # An unsupported dtype must fail before the existing target is dropped, so a
    # bad schema never destroys the last good table.
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["document_id"]
    adapter = _adapter(client)
    df = pl.DataFrame(schema={"document_id": pl.String, "d": pl.Duration})
    with pytest.raises(AdapterError, match="column 'd'"):
        adapter.materialize_full("docs", df, options=_parse_options(_ICEBERG))
    assert client.dropped == []
    assert client.queries == []


def test_iceberg_connection_rejects_injection() -> None:
    with pytest.raises(ValidationError, match="Cloud Resource connection identifier"):
        BigQueryWarehouseOptions.model_validate(
            {**_ICEBERG, "connection": "proj.us.c` OPTIONS(x); DROP TABLE t"}
        )


def test_iceberg_connection_accepts_resource_path() -> None:
    opts = BigQueryWarehouseOptions.model_validate(
        {**_ICEBERG, "connection": "projects/p/locations/us/connections/c"}
    )
    assert opts.connection == "projects/p/locations/us/connections/c"


def test_full_chunks_iceberg_inserts_from_staging() -> None:
    client = _FakeClient()
    schema_df = pl.DataFrame(schema={"document_id": pl.String, "x": pl.Int64})

    class _ArrowJob(_FakeJob):
        def to_arrow(self) -> Any:
            return schema_df.to_arrow()

    client.query_results.append(_ArrowJob())  # answers the LIMIT 0 schema probe
    adapter = _adapter(client)
    chunks = [pl.DataFrame({"document_id": ["a"], "x": [1]})]
    adapter.materialize_full_chunks(
        "docs", iter(chunks), options=_parse_options(_ICEBERG)
    )

    create = next(q[0] for q in client.queries if q[0].startswith("CREATE TABLE"))
    assert "table_format = 'ICEBERG'" in create
    insert = next(q[0] for q in client.queries if q[0].startswith("INSERT INTO"))
    assert insert.startswith(
        "INSERT INTO `proj`.`ds`.`docs` SELECT * FROM `proj`.`ds`.`stel_staging__docs__"
    )
    assert "proj.ds.docs" in client.dropped
    # The staging name is deterministic, so a cached probe answers about a
    # previous run's staging table -- and that schema drives the CREATE below,
    # so the target itself would be built wrong (issue #653).
    probe = next(q for q in client.queries if q[0].endswith("LIMIT 0"))
    assert probe[1].use_query_cache is False


def test_materialize_sql_full_iceberg_stages_creates_and_inserts() -> None:
    # issue #290: a SQL model can materialize an Iceberg table. Iceberg supports
    # neither CREATE OR REPLACE nor a truncating load, so the query is staged
    # once, an explicit Iceberg CREATE is built from its schema, and the rows are
    # INSERT…SELECTed across (drop → create → insert, non-atomic).
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["id", "x"]
    client.table_meta["proj.ds.docs"] = {"num_rows": 1}
    schema_df = pl.DataFrame(schema={"id": pl.String, "x": pl.Int64})

    class _ArrowJob(_FakeJob):
        def to_arrow(self) -> Any:
            return schema_df.to_arrow()

    # Query order: [0] CREATE staging AS SELECT, [1] the LIMIT 0 schema probe.
    client.query_results.extend([_FakeJob(), _ArrowJob()])
    adapter = _adapter(client)

    result = adapter.materialize_sql_full(
        "docs", "SELECT id, x FROM src", options=_parse_options(_ICEBERG)
    )

    assert client.queries[0][0].startswith(
        "CREATE TABLE `proj`.`ds`.`stel_staging__docs__"
    )
    iceberg_create = next(
        q[0] for q in client.queries if "table_format = 'ICEBERG'" in q[0]
    )
    assert iceberg_create.startswith("CREATE TABLE `proj`.`ds`.`docs` (")
    insert = next(q[0] for q in client.queries if q[0].startswith("INSERT INTO"))
    assert insert.startswith(
        "INSERT INTO `proj`.`ds`.`docs` SELECT * FROM `proj`.`ds`.`stel_staging__docs__"
    )
    # Target dropped before recreate; staging always cleaned up.
    assert "proj.ds.docs" in client.dropped
    assert any("stel_staging__docs__" in d for d in client.dropped)
    assert result.rows_written == 1
    # As above: the schema this CREATE was built from may not be cached (#653).
    probe = next(q for q in client.queries if q[0].endswith("LIMIT 0"))
    assert probe[1].use_query_cache is False


def test_materialize_sql_full_standard_still_uses_create_or_replace() -> None:
    # The non-Iceberg path is unchanged: a single atomic CREATE OR REPLACE.
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["id"]
    client.table_meta["proj.ds.docs"] = {"num_rows": 3}
    adapter = _adapter(client)
    adapter.materialize_sql_full("docs", "SELECT id FROM src")
    assert client.queries[0][0].startswith(
        "CREATE OR REPLACE TABLE `proj`.`ds`.`docs`"
    )
    assert not any("table_format = 'ICEBERG'" in q[0] for q in client.queries)


# ─── a schema probe must describe the table now (issue #653) ───────────────


def test_read_table_schema_refuses_the_query_cache() -> None:
    """The probe's answer decides a contract, so it may not be a cached one.

    BigQuery served a `SELECT * ... LIMIT 0` from its query cache after the
    table gained a column -- 51 columns against `get_table()`'s 52 at the same
    moment, seven minutes after the modification. The embed downstream built
    its output schema from that answer, published every row without the new
    column, reported success, and recorded itself caught up (issue #653).
    """
    client = _FakeClient()
    schema_df = pl.DataFrame(schema={"chunk_id": pl.String, "section_topic": pl.String})

    class _ArrowJob(_FakeJob):
        def to_arrow(self) -> Any:
            return schema_df.to_arrow()

    client.query_results.append(_ArrowJob())
    adapter = _adapter(client)

    probe = adapter.read_table_schema("chunks")

    # Columns and dtypes, no rows -- the contract, not the corpus.
    assert probe.columns == ["chunk_id", "section_topic"]
    assert probe.height == 0
    [(sql, job_config)] = client.queries
    assert sql == "SELECT * FROM `proj`.`ds`.`chunks` LIMIT 0"
    assert job_config.use_query_cache is False


def test_an_ordinary_table_read_still_uses_the_query_cache() -> None:
    """The fix is scoped to the probe, not to caching.

    A payload read asks a different question: a cached answer there is an
    answer about the same rows, and the cache saves real bytes on a repeated
    one. Disabling it wholesale would have made every re-read billable to fix
    a metadata staleness bug (issue #653).
    """
    client = _FakeClient()
    rows = pl.DataFrame({"chunk_id": ["a"]})

    class _ArrowJob(_FakeJob):
        def to_arrow(self) -> Any:
            return rows.to_arrow()

    client.query_results.append(_ArrowJob())
    adapter = _adapter(client)

    assert adapter.read_table("chunks").height == 1

    [(sql, job_config)] = client.queries
    assert sql == "SELECT * FROM `proj`.`ds`.`chunks`"
    # No job config at all: nothing here overrides the client's own default.
    assert job_config is None


# ─── optional integration (needs real GCP credentials) ─────────────────────

_BQ_PROJECT = os.environ.get("STEL_BQ_TEST_PROJECT")


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_full_round_trip() -> None:
    cfg = parse_warehouse_config(
        {
            "type": "bigquery",
            "project": _BQ_PROJECT,
            "dataset": "stel_it_" + os.urandom(3).hex(),
        }
    )
    adapter = create_adapter(cfg)
    try:
        with adapter:
            adapter.materialize_full(
                "docs", pl.DataFrame({"document_id": ["a", "b"], "x": [1, 2]})
            )
            adapter.materialize_incremental(
                "docs",
                pl.DataFrame({"document_id": ["a", "c"], "x": [99, 3]}),
                key_col="document_id",
            )
            rows = adapter.rows(
                f"SELECT document_id, x FROM {adapter.table_ref('docs')} "
                "ORDER BY document_id"
            )
            assert rows == [("a", 99), ("b", 2), ("c", 3)]

            scope = StateScope("m")
            adapter.upsert_state(scope, [StateRecord("a", "h", "v")])
            adapter.upsert_state(scope, [StateRecord("a", "h2", "v2")])
            assert adapter.fetch_state(scope) == {"a": StateValue("h2", "v2")}
            assert adapter.list_tables() == ["docs"]
    finally:
        assert isinstance(adapter, BigQueryAdapter)
        adapter._reset_storage_for_test()


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_update_when_changed_skips_unchanged_payload() -> None:
    cfg = parse_warehouse_config(
        {
            "type": "bigquery",
            "project": _BQ_PROJECT,
            "dataset": "stel_it_" + os.urandom(3).hex(),
        }
    )
    adapter = create_adapter(cfg)
    try:
        with adapter:
            adapter.materialize_full(
                "docs",
                pl.DataFrame(
                    {
                        "document_id": ["a", "b"],
                        "content_hash": ["h1", "h1"],
                        "payload": ["A", "B"],
                    }
                ),
            )
            # 'a' keeps its fingerprint but ships a new payload; the guard must
            # leave the stored payload untouched. 'c' is new. 'b' is retained.
            adapter.materialize_incremental(
                "docs",
                pl.DataFrame(
                    {
                        "document_id": ["a", "c"],
                        "content_hash": ["h1", "h9"],
                        "payload": ["SHOULD_NOT_WIN", "C"],
                    }
                ),
                key_col="document_id",
                update_when_changed=["content_hash"],
            )
            assert adapter.rows(
                f"SELECT document_id, content_hash, payload "
                f"FROM {adapter.table_ref('docs')} ORDER BY document_id"
            ) == [("a", "h1", "A"), ("b", "h1", "B"), ("c", "h9", "C")]

            # A changed fingerprint does rewrite the payload.
            adapter.materialize_incremental(
                "docs",
                pl.DataFrame(
                    {"document_id": ["a"], "content_hash": ["h2"], "payload": ["Z"]}
                ),
                key_col="document_id",
                update_when_changed=["content_hash"],
            )
            assert adapter.rows(
                f"SELECT payload FROM {adapter.table_ref('docs')} "
                "WHERE document_id = 'a'"
            ) == [("Z",)]
    finally:
        assert isinstance(adapter, BigQueryAdapter)
        adapter._reset_storage_for_test()


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_iceberg_declared_over_standard_target_fails_fast() -> None:
    # issue #289 against real BigQuery: a real standard table must be detected as
    # standard (via its actual metadata), so declaring Iceberg fails fast before
    # any write rather than silently leaving the format unchanged. Needs no
    # BigLake connection — the guard raises before the Iceberg path is reached.
    cfg = parse_warehouse_config(
        {
            "type": "bigquery",
            "project": _BQ_PROJECT,
            "dataset": "stel_it_" + os.urandom(3).hex(),
        }
    )
    adapter = create_adapter(cfg)
    assert isinstance(adapter, BigQueryAdapter)
    try:
        with adapter:
            adapter.materialize_full(
                "docs", pl.DataFrame({"document_id": ["a"], "x": [1]})
            )
            iceberg_opts = adapter.parse_warehouse_options(_ICEBERG, model_name="docs")
            with pytest.raises(
                AdapterError,
                match=r"exists as a standard table.*--full-refresh",
            ):
                adapter.materialize_incremental(
                    "docs",
                    pl.DataFrame({"document_id": ["b"], "x": [2]}),
                    key_col="document_id",
                    options=iceberg_opts,
                )
            # The failed run neither wrote the new row nor changed the format.
            assert adapter.rows(
                f"SELECT document_id FROM {adapter.table_ref('docs')} "
                "ORDER BY document_id"
            ) == [("a",)]
    finally:
        adapter._reset_storage_for_test()


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_warehouse_options_round_trip() -> None:
    from datetime import date as date_type

    cfg = parse_warehouse_config(
        {
            "type": "bigquery",
            "project": _BQ_PROJECT,
            "dataset": "stel_it_" + os.urandom(3).hex(),
        }
    )
    adapter = create_adapter(cfg)
    assert isinstance(adapter, BigQueryAdapter)
    opts = adapter.parse_warehouse_options(
        {
            "partition_by": {"field": "filing_date"},
            "cluster_by": ["vendor"],
            "labels": {"managed-by": "stel-tests"},
            "incremental_strategy": "insert_overwrite",
        },
        model_name="docs",
    )
    try:
        with adapter:
            adapter.materialize_full(
                "docs",
                pl.DataFrame(
                    {
                        "document_id": ["a", "b"],
                        "vendor": ["acme", "zenith"],
                        "filing_date": [date_type(2026, 1, 1), date_type(2026, 1, 2)],
                    }
                ),
                options=opts,
            )
            table = adapter.client.get_table(adapter._table_id("docs"))
            assert table.time_partitioning.field == "filing_date"
            assert table.clustering_fields == ["vendor"]
            assert table.labels == {"managed-by": "stel-tests"}

            # insert_overwrite replaces the 2026-01-01 partition only
            adapter.materialize_incremental(
                "docs",
                pl.DataFrame(
                    {
                        "document_id": ["a2"],
                        "vendor": ["acme"],
                        "filing_date": [date_type(2026, 1, 1)],
                    }
                ),
                key_col="document_id",
                options=opts,
            )
            rows = adapter.rows(
                f"SELECT document_id FROM {adapter.table_ref('docs')} "
                "ORDER BY document_id"
            )
            assert rows == [("a2",), ("b",)]
    finally:
        adapter._reset_storage_for_test()


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_layout_pruned_merge_keeps_one_row_per_key() -> None:
    """Issue #664, against a real partitioned and clustered target. The first
    merge's batch lies inside its own layout values, so the pruned MERGE runs;
    the second carries a key whose target row sits under *other* layout values
    (a filing re-dated), which the guard must catch and route to the unpruned
    MERGE -- the failure this protects against is that key appearing twice."""
    from datetime import date as date_type

    cfg = parse_warehouse_config(
        {
            "type": "bigquery",
            "project": _BQ_PROJECT,
            "dataset": "stel_it_" + os.urandom(3).hex(),
        }
    )
    adapter = create_adapter(cfg)
    assert isinstance(adapter, BigQueryAdapter)
    opts = adapter.parse_warehouse_options(
        {"partition_by": {"field": "filing_date"}, "cluster_by": ["vendor"]},
        model_name="docs",
    )
    assert adapter.layout_pruning_columns(opts).columns == ("filing_date", "vendor")

    def _frame(rows: list[tuple[str, str, date_type, int]]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "document_id": [r[0] for r in rows],
                "vendor": [r[1] for r in rows],
                "filing_date": [r[2] for r in rows],
                "x": [r[3] for r in rows],
            }
        )

    try:
        with adapter:
            adapter.materialize_full(
                "docs",
                _frame(
                    [
                        ("a", "acme", date_type(2026, 1, 1), 1),
                        ("b", "zenith", date_type(2026, 2, 1), 2),
                    ]
                ),
                options=opts,
            )
            # Inside the layout: `a` updates in place, `c` inserts.
            adapter.materialize_incremental(
                "docs",
                _frame(
                    [
                        ("a", "acme", date_type(2026, 1, 1), 10),
                        ("c", "acme", date_type(2026, 1, 15), 3),
                    ]
                ),
                key_col="document_id",
                options=opts,
            )
            # Outside it: `b` re-dated into another partition under another
            # vendor. The pruned join would miss the stored `b`; the guard
            # must fall back so `b` is updated, not duplicated.
            adapter.materialize_incremental(
                "docs",
                _frame([("b", "acme", date_type(2026, 3, 1), 20)]),
                key_col="document_id",
                options=opts,
            )
            # The SQL-model path takes the same script, and its row count is
            # the executed MERGE's own @@row_count: the script's parent job
            # carries no DML statistic (Codex review on #670).
            sql_result = adapter.materialize_sql_incremental(
                "docs",
                "SELECT 'a' AS document_id, 'acme' AS vendor, "
                "DATE '2026-01-01' AS filing_date, 11 AS x",
                unique_key="document_id",
                options=opts,
            )
            assert sql_result.rows_written == 1
            rows = adapter.rows(
                f"SELECT document_id, vendor, filing_date, x "
                f"FROM {adapter.table_ref('docs')} ORDER BY document_id"
            )
            assert rows == [
                ("a", "acme", date_type(2026, 1, 1), 11),
                ("b", "acme", date_type(2026, 3, 1), 20),
                ("c", "acme", date_type(2026, 1, 15), 3),
            ]
    finally:
        adapter._reset_storage_for_test()


_BQ_ICEBERG_CONNECTION = os.environ.get("STEL_BQ_TEST_CONNECTION")
_BQ_ICEBERG_STORAGE_URI = os.environ.get("STEL_BQ_TEST_STORAGE_URI")


@pytest.mark.skipif(
    not (_BQ_PROJECT and _BQ_ICEBERG_CONNECTION and _BQ_ICEBERG_STORAGE_URI),
    reason=(
        "set STEL_BQ_TEST_PROJECT, STEL_BQ_TEST_CONNECTION (a BigLake Cloud "
        "Resource connection), and STEL_BQ_TEST_STORAGE_URI (a gs:// prefix) to "
        "run the Iceberg round-trip"
    ),
)
def test_integration_iceberg_round_trip() -> None:
    dataset = "stel_it_" + os.urandom(3).hex()
    cfg = parse_warehouse_config(
        {"type": "bigquery", "project": _BQ_PROJECT, "dataset": dataset}
    )
    adapter = create_adapter(cfg)
    assert isinstance(adapter, BigQueryAdapter)
    opts = adapter.parse_warehouse_options(
        {
            "table_format": "iceberg",
            "connection": _BQ_ICEBERG_CONNECTION,
            "storage_uri": f"{(_BQ_ICEBERG_STORAGE_URI or '').rstrip('/')}/{dataset}",
        },
        model_name="docs",
    )
    try:
        with adapter:
            adapter.materialize_full(
                "docs",
                pl.DataFrame(
                    {"document_id": ["a", "b"], "vec": [[0.1, 0.2], [0.3, 0.4]]}
                ),
                options=opts,
            )
            adapter.materialize_incremental(
                "docs",
                pl.DataFrame({"document_id": ["a", "c"], "vec": [[9.0, 9.0], [0.5, 0.6]]}),
                key_col="document_id",
                options=opts,
            )
            rows = adapter.rows(
                f"SELECT document_id FROM {adapter.table_ref('docs')} "
                "ORDER BY document_id"
            )
            assert rows == [("a",), ("b",), ("c",)]
    finally:
        adapter._reset_storage_for_test()


# ─── auth parity with dbt-bigquery ──────────────────────────────────────────


def test_auth_method_inference() -> None:
    assert _bq_cfg().method == "oauth"
    assert _bq_cfg(keyfile="./sa.json").method == "service-account"
    assert _bq_cfg(
        keyfile_json="{{ env_var('BQ_SERVICE_ACCOUNT_JSON') }}"
    ).method == (
        "service-account-json"
    )
    assert _bq_cfg(token="{{ env_var('BQ_ACCESS_TOKEN') }}").method == (
        "oauth-secrets"
    )


def _bq_cfg(**extra: Any) -> BigQueryWarehouseConfig:
    cfg = parse_warehouse_config({"type": "bigquery", "project": "p", **extra})
    assert isinstance(cfg, BigQueryWarehouseConfig)
    return cfg


def test_auth_method_mismatch_rejected() -> None:
    with pytest.raises(AdapterError, match="conflicts"):
        _bq_cfg(method="oauth", keyfile="./sa.json")


def test_service_account_requires_keyfile() -> None:
    with pytest.raises(AdapterError, match="keyfile"):
        _bq_cfg(method="service-account")


def test_keyfile_and_keyfile_json_conflict() -> None:
    with pytest.raises(AdapterError, match="not both"):
        _bq_cfg(
            keyfile="./sa.json",
            keyfile_json="{{ env_var('BQ_SERVICE_ACCOUNT_JSON') }}",
        )


def test_oauth_secrets_requires_token_or_full_refresh_set() -> None:
    with pytest.raises(AdapterError, match="oauth-secrets"):
        _bq_cfg(
            method="oauth-secrets",
            refresh_token="{{ env_var('BQ_REFRESH_TOKEN') }}",
            client_id="c",
        )
    cfg = _bq_cfg(
        refresh_token="{{ env_var('BQ_REFRESH_TOKEN') }}",
        client_id="c",
        client_secret="{{ env_var('BQ_CLIENT_SECRET') }}",
        token_uri="https://oauth2.googleapis.com/token",
    )
    assert cfg.method == "oauth-secrets"


@pytest.mark.parametrize(
    "field_name",
    ["keyfile_json", "token", "refresh_token", "client_secret"],
)
def test_literal_secret_fields_are_rejected_before_pydantic(
    field_name: str,
) -> None:
    sentinel = "distinctive-literal-secret-sentinel"

    with pytest.raises(AdapterError) as exc_info:
        _bq_cfg(**{field_name: sentinel})

    message = str(exc_info.value)
    assert field_name in message
    assert sentinel not in message


def test_direct_config_validation_protects_cross_field_error_inputs() -> None:
    first_name = "DISTINCTIVE_DIRECT_KEYFILE_REFERENCE"
    second_name = "DISTINCTIVE_DIRECT_TOKEN_REFERENCE"
    raw = {
        "type": "bigquery",
        "project": "p",
        "keyfile_json": f"{{{{ env_var('{first_name}') }}}}",
        "token": f"{{{{ env_var('{second_name}') }}}}",
    }

    with pytest.raises(ValidationError) as exc_info:
        BigQueryWarehouseConfig.model_validate(raw)

    error = exc_info.value
    rendered = "\n".join(
        (str(error), repr(error), repr(error.errors()), error.json())
    )
    assert first_name not in rendered
    assert second_name not in rendered
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(error)


def test_direct_config_validation_clears_rejected_literal_input() -> None:
    sentinel = "distinctive-direct-literal-secret"

    with pytest.raises(ValidationError) as exc_info:
        BigQueryWarehouseConfig.model_validate(
            {"type": "bigquery", "project": "p", "token": sentinel}
        )

    error = exc_info.value
    rendered = "\n".join(
        (str(error), repr(error), repr(error.errors()), error.json())
    )
    assert sentinel not in rendered
    assert sentinel.encode() not in pickle.dumps(error)


def test_bigquery_schema_describes_exact_environment_references() -> None:
    properties = BigQueryWarehouseConfig.model_json_schema()["properties"]

    for field_name in (
        "keyfile_json",
        "token",
        "refresh_token",
        "client_secret",
    ):
        credential_schema = next(
            candidate
            for candidate in properties[field_name]["anyOf"]
            if candidate.get("format") == "password"
        )
        assert "env_var" in credential_schema["pattern"]
        assert "Exact {{ env_var('NAME') }}" in credential_schema["description"]


@pytest.mark.parametrize(
    "token_uri",
    [
        "https://user@oauth2.googleapis.com/token",
        "https://user:distinctive-secret@oauth2.googleapis.com/token",
        "https://%75ser:%73ecret@oauth2.googleapis.com/token",
    ],
)
def test_token_uri_rejects_url_user_information(token_uri: str) -> None:
    with pytest.raises(AdapterError, match="must not contain URL user information") as exc_info:
        _bq_cfg(
            refresh_token="{{ env_var('BQ_REFRESH_TOKEN') }}",
            client_id="client",
            client_secret="{{ env_var('BQ_CLIENT_SECRET') }}",
            token_uri=token_uri,
        )

    assert "distinctive-secret" not in str(exc_info.value)


def test_auth_methods_reject_credentials_for_other_methods() -> None:
    with pytest.raises(AdapterError, match="cannot be combined"):
        _bq_cfg(
            keyfile="./sa.json",
            token="{{ env_var('BQ_ACCESS_TOKEN') }}",
        )
    with pytest.raises(AdapterError, match="conflicts"):
        _bq_cfg(
            method="oauth",
            token="{{ env_var('BQ_ACCESS_TOKEN') }}",
        )


def test_token_credentials_reject_partial_refresh_metadata() -> None:
    with pytest.raises(AdapterError, match="all of"):
        _bq_cfg(
            token="{{ env_var('BQ_ACCESS_TOKEN') }}",
            client_id="client-without-refresh-set",
        )


def test_default_scopes_match_dbt_bigquery() -> None:
    from stel.adapters.bigquery import DEFAULT_SCOPES

    assert _bq_cfg().scopes == list(DEFAULT_SCOPES)
    assert len(DEFAULT_SCOPES) == 3


def test_parse_keyfile_json_forms() -> None:
    import base64
    import json

    from stel.adapters.bigquery import parse_keyfile_json

    info = {"type": "service_account", "project_id": "p"}
    assert parse_keyfile_json(info) == info
    assert parse_keyfile_json(json.dumps(info)) == info
    encoded = base64.b64encode(json.dumps(info).encode()).decode()
    assert parse_keyfile_json(encoded) == info
    with pytest.raises(AdapterError, match="keyfile_json"):
        parse_keyfile_json("not json at all !!")
    with pytest.raises(AdapterError, match="JSON object"):
        parse_keyfile_json('["a", "list"]')


def test_parse_keyfile_json_error_scrubs_resolved_input() -> None:
    from stel.adapters.bigquery import parse_keyfile_json

    sentinel = "distinctive-invalid-service-account-secret"

    with pytest.raises(AdapterError) as exc_info:
        parse_keyfile_json(sentinel)

    error = exc_info.value
    assert sentinel not in str(error)
    assert error.__cause__ is None
    assert error.__context__ is None
    traceback = error.__traceback__
    while traceback is not None:
        if "/src/stel/" in traceback.tb_frame.f_code.co_filename:
            assert sentinel not in repr(traceback.tb_frame.f_locals)
        traceback = traceback.tb_next


def test_credentials_service_account_json_scopes_and_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.oauth2 import service_account

    captured: dict[str, Any] = {}

    class _FakeCreds:
        def with_quota_project(self, qp: str) -> _FakeCreds:
            captured["quota_project"] = qp
            return self

    def fake_from_info(info: dict[str, Any], scopes: Any = None) -> _FakeCreds:
        captured["info"] = info
        captured["scopes"] = scopes
        return _FakeCreds()

    monkeypatch.setattr(
        service_account.Credentials,
        "from_service_account_info",
        staticmethod(fake_from_info),
    )
    monkeypatch.setenv(
        "BQ_SERVICE_ACCOUNT_JSON", '{"type":"service_account"}'
    )
    adapter = _adapter(
        keyfile_json="{{ env_var('BQ_SERVICE_ACCOUNT_JSON') }}",
        quota_project="bill-here",
    )
    creds = adapter._credentials()
    assert isinstance(creds, _FakeCreds)
    assert captured["info"] == {"type": "service_account"}
    assert list(captured["scopes"]) == _bq_cfg().scopes
    assert captured["quota_project"] == "bill-here"


def test_credentials_oauth_reveals_each_value_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.oauth2 import credentials as oauth_credentials

    captured: dict[str, Any] = {}
    reveal_count = 0
    original_reveal = ProtectedCredential.reveal

    class _FakeCredentials:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    def counted_reveal(credential: ProtectedCredential) -> str:
        nonlocal reveal_count
        reveal_count += 1
        return original_reveal(credential)

    monkeypatch.setenv("BQ_ACCESS_TOKEN", "access-secret")
    monkeypatch.setenv("BQ_REFRESH_TOKEN", "refresh-secret")
    monkeypatch.setenv("BQ_CLIENT_SECRET", "client-secret")
    monkeypatch.setattr(ProtectedCredential, "reveal", counted_reveal)
    monkeypatch.setattr(oauth_credentials, "Credentials", _FakeCredentials)

    adapter = _adapter(
        token="{{ env_var('BQ_ACCESS_TOKEN') }}",
        refresh_token="{{ env_var('BQ_REFRESH_TOKEN') }}",
        client_id="public-client-id",
        client_secret="{{ env_var('BQ_CLIENT_SECRET') }}",
        token_uri="https://oauth2.googleapis.com/token",
    )
    credentials = adapter._credentials()

    assert isinstance(credentials, _FakeCredentials)
    assert captured["token"] == "access-secret"
    assert captured["refresh_token"] == "refresh-secret"
    assert captured["client_secret"] == "client-secret"
    assert captured["client_id"] == "public-client-id"
    assert reveal_count == 3


def test_adc_file_path_resolution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from stel.adapters.bigquery import _adc_file_path

    explicit = tmp_path / "explicit-adc.json"
    explicit.write_text("{}")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(explicit))
    assert _adc_file_path() == explicit

    # An explicit path that does not exist yields None, so credential
    # construction falls through to google.auth.default() and raises its
    # normal, clear error instead of silently using another source.
    monkeypatch.setenv(
        "GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "missing.json")
    )
    assert _adc_file_path() is None

    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    gcloud_dir = tmp_path / "gcloud-config"
    gcloud_dir.mkdir()
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(gcloud_dir))
    assert _adc_file_path() is None
    well_known = gcloud_dir / "application_default_credentials.json"
    well_known.write_text("{}")
    assert _adc_file_path() == well_known


def test_credentials_oauth_adc_file_loads_without_gcloud_shellout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """gcloud-SDK user ADC must load with no subprocess: google.auth.default()
    shells out to `gcloud config config-helper`, and under `stel mcp serve`
    that child inherits the MCP stdio pipes and hangs on Windows (#365)."""
    import google.auth
    import google.auth.credentials

    captured: dict[str, Any] = {}
    loaded = object()
    sentinel = object()

    adc = tmp_path / "application_default_credentials.json"
    adc.write_text("{}")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(adc))

    def fake_load(path: str, scopes: Any = None) -> tuple[Any, None]:
        captured["path"] = path
        captured["load_scopes"] = scopes
        return loaded, None

    def fake_scope_if_required(
        credentials: Any,
        scopes: Any,
        default_scopes: Any = None,
    ) -> Any:
        captured["credentials"] = credentials
        captured["applied_scopes"] = scopes
        captured["default_scopes"] = default_scopes
        return sentinel

    def fail_default(scopes: Any = None) -> tuple[Any, None]:
        raise AssertionError("google.auth.default() must not be reached")

    monkeypatch.setattr(google.auth, "load_credentials_from_file", fake_load)
    monkeypatch.setattr(google.auth, "default", fail_default)
    monkeypatch.setattr(
        google.auth.credentials,
        "with_scopes_if_required",
        fake_scope_if_required,
    )

    assert _adapter()._credentials() is sentinel
    assert captured["path"] == str(adc)
    assert captured["load_scopes"] is None
    assert captured["credentials"] is loaded
    assert list(captured["applied_scopes"]) == _bq_cfg().scopes
    assert captured["default_scopes"] is None


def test_credentials_oauth_adc_preserves_authorized_user_scopes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import google.auth
    from google.oauth2.credentials import Credentials as UserCredentials

    granted_scopes = ("https://www.googleapis.com/auth/cloud-platform",)
    credentials = UserCredentials(token="cached-test-token", scopes=granted_scopes)
    adc = tmp_path / "application_default_credentials.json"
    adc.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(adc))

    def fake_load(path: str, scopes: Any = None) -> tuple[Any, None]:
        assert path == str(adc)
        assert scopes is None
        return credentials, None

    monkeypatch.setattr(google.auth, "load_credentials_from_file", fake_load)

    resolved = _adapter()._credentials()

    assert resolved is credentials
    assert tuple(resolved.scopes) == granted_scopes


def test_credentials_oauth_falls_back_to_default_without_adc_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import google.auth

    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path / "no-such-dir"))

    sentinel = object()

    def fake_default(scopes: Any = None) -> tuple[Any, None]:
        return sentinel, None

    monkeypatch.setattr(google.auth, "default", fake_default)
    assert _adapter()._credentials() is sentinel


def test_missing_oauth_reference_fails_before_sdk_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.oauth2 import credentials as oauth_credentials

    called = False
    env_name = "DISTINCTIVE_MISSING_BQ_TOKEN"

    def unexpected_credentials(**kwargs: Any) -> None:
        del kwargs
        nonlocal called
        called = True

    monkeypatch.delenv(env_name, raising=False)
    monkeypatch.setattr(
        oauth_credentials,
        "Credentials",
        unexpected_credentials,
    )
    adapter = _adapter(token=f"{{{{ env_var('{env_name}') }}}}")

    with pytest.raises(AdapterError) as exc_info:
        adapter._credentials()

    assert called is False
    assert env_name not in str(exc_info.value)


def test_environment_token_uri_rejects_user_information_before_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.oauth2 import credentials as oauth_credentials

    called = False

    def unexpected_credentials(**kwargs: Any) -> None:
        del kwargs
        nonlocal called
        called = True

    monkeypatch.setenv("BQ_REFRESH_TOKEN", "refresh-secret")
    monkeypatch.setenv("BQ_CLIENT_SECRET", "client-secret")
    monkeypatch.setenv(
        "BQ_TOKEN_URI",
        "https://user:distinctive-url-secret@oauth2.googleapis.com/token",
    )
    monkeypatch.setattr(
        oauth_credentials,
        "Credentials",
        unexpected_credentials,
    )
    adapter = _adapter(
        refresh_token="{{ env_var('BQ_REFRESH_TOKEN') }}",
        client_id="public-client-id",
        client_secret="{{ env_var('BQ_CLIENT_SECRET') }}",
        token_uri="{{ env_var('BQ_TOKEN_URI') }}",
    )

    with pytest.raises(AdapterError) as exc_info:
        adapter._credentials()

    assert called is False
    assert "distinctive-url-secret" not in str(exc_info.value)
    assert "BQ_TOKEN_URI" not in str(exc_info.value)


def test_native_credential_error_is_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.oauth2 import credentials as oauth_credentials

    sentinel = "distinctive-native-sdk-secret"
    env_name = "DISTINCTIVE_NATIVE_ERROR_TOKEN"
    monkeypatch.setenv(env_name, sentinel)

    def fail_with_secret(**kwargs: Any) -> None:
        del kwargs
        raise RuntimeError(sentinel)

    monkeypatch.setattr(oauth_credentials, "Credentials", fail_with_secret)
    adapter = _adapter(token=f"{{{{ env_var('{env_name}') }}}}")

    with pytest.raises(AdapterError) as exc_info:
        adapter._credentials()

    cause = exc_info.value.__cause__
    assert isinstance(cause, AdapterError)
    assert str(cause) == "Native adapter error type: RuntimeError"
    assert cause.__traceback__ is None
    assert cause.__context__ is None
    assert exc_info.value.__context__ is None
    rendered = "".join(
        (str(exc_info.value), repr(exc_info.value), str(cause), repr(cause))
    )
    assert "credential construction failed" in rendered
    assert sentinel not in rendered
    assert env_name not in rendered


def test_credentials_impersonation_wraps_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.auth import impersonated_credentials
    from google.oauth2 import service_account

    captured: dict[str, Any] = {}

    class _FakeSource:
        pass

    class _FakeImpersonated:
        def __init__(
            self, source_credentials: Any, target_principal: str, target_scopes: list[Any]
        ) -> None:
            captured["source"] = source_credentials
            captured["principal"] = target_principal

    monkeypatch.setattr(
        service_account.Credentials,
        "from_service_account_file",
        staticmethod(lambda path, scopes=None: _FakeSource()),
    )
    monkeypatch.setattr(impersonated_credentials, "Credentials", _FakeImpersonated)

    adapter = _adapter(
        keyfile="./sa.json",
        impersonate_service_account="runner@proj.iam.gserviceaccount.com",
    )
    creds = adapter._credentials()
    assert isinstance(creds, _FakeImpersonated)
    assert isinstance(captured["source"], _FakeSource)
    assert captured["principal"] == "runner@proj.iam.gserviceaccount.com"


# ─── the warehouse-identity seam (issue #568, ADR-0010) ─────────────────────


def test_bigquery_claims_the_identity_scoped_connection_capability() -> None:
    """No new secret is introduced (#568): the capability rides the same
    `impersonate_service_account` field the profile can already set."""
    from stel.adapters import adapter_supports_identity_scoped_connection

    assert adapter_supports_identity_scoped_connection("bigquery") is True


def test_config_for_identity_sets_impersonation_and_nothing_else() -> None:
    """The write half of the capability: a caller identity becomes the
    impersonation target, and every other field -- `quota_project` and
    `scopes` included, both applied after impersonation in `_credentials` --
    passes through untouched."""
    config = parse_warehouse_config(
        {
            "type": "bigquery",
            "project": "proj",
            "dataset": "ds",
            "quota_project": "billing-proj",
            "scopes": ["https://www.googleapis.com/auth/bigquery"],
        }
    )
    assert isinstance(config, BigQueryWarehouseConfig)

    scoped = BigQueryAdapter.config_for_identity(
        config, WarehouseIdentity("svc-acme@example.com")
    )
    assert isinstance(scoped, BigQueryWarehouseConfig)
    assert scoped.impersonate_service_account == "svc-acme@example.com"
    assert scoped.quota_project == "billing-proj"
    assert scoped.scopes == ["https://www.googleapis.com/auth/bigquery"]
    # The source config is a Pydantic model; `model_copy` must not mutate it.
    assert config.impersonate_service_account is None


def test_config_for_identity_is_a_no_op_for_the_operator() -> None:
    """The operator identity is every path except a served governed read
    (#395); it must return the config unchanged, impersonation included."""
    config = parse_warehouse_config(
        {
            "type": "bigquery",
            "project": "proj",
            "dataset": "ds",
            "impersonate_service_account": "runner@proj.iam.gserviceaccount.com",
        }
    )
    assert BigQueryAdapter.config_for_identity(config, OPERATOR_IDENTITY) is config


def test_config_for_identity_refuses_to_compose_with_operator_impersonation() -> None:
    """An operator-configured impersonation target and a caller identity
    cannot both apply (#568): composing them is an implicit delegation chain
    the operator never stated, so this is a configuration error, not a
    silent chain of impersonation the deployment did not intend."""
    config = parse_warehouse_config(
        {
            "type": "bigquery",
            "project": "proj",
            "dataset": "ds",
            "impersonate_service_account": "runner@proj.iam.gserviceaccount.com",
        }
    )
    with pytest.raises(AdapterCapabilityError, match="already set"):
        BigQueryAdapter.config_for_identity(config, WarehouseIdentity("svc@example.com"))


def test_create_adapter_wires_a_caller_identity_through_to_impersonation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End to end through `create_adapter` (#395's plumbing, #568's adapter):
    a caller identity reaches `_credentials()` as the impersonation target,
    the same mechanism `test_credentials_impersonation_wraps_source` pins for
    an operator-configured target."""
    from google.auth import impersonated_credentials
    from google.oauth2 import service_account

    captured: dict[str, Any] = {}

    class _FakeSource:
        pass

    class _FakeImpersonated:
        def __init__(
            self, source_credentials: Any, target_principal: str, target_scopes: list[Any]
        ) -> None:
            captured["principal"] = target_principal

    monkeypatch.setattr(
        service_account.Credentials,
        "from_service_account_file",
        staticmethod(lambda path, scopes=None: _FakeSource()),
    )
    monkeypatch.setattr(impersonated_credentials, "Credentials", _FakeImpersonated)

    config = parse_warehouse_config(
        {"type": "bigquery", "project": "proj", "dataset": "ds", "keyfile": "./sa.json"}
    )
    adapter = create_adapter(config, identity=WarehouseIdentity("svc@example.com"))
    assert isinstance(adapter, BigQueryAdapter)
    adapter._credentials()

    assert captured["principal"] == "svc@example.com"


def test_environment_keyfile_resolves_relative_to_project_at_sdk_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.oauth2 import service_account

    captured: dict[str, Any] = {}

    class _FakeCredentials:
        pass

    def fake_from_file(path: str, scopes: Any = None) -> _FakeCredentials:
        captured["path"] = path
        captured["scopes"] = scopes
        return _FakeCredentials()

    monkeypatch.setenv("BQ_KEYFILE_PATH", "./secrets/service-account.json")
    monkeypatch.setattr(
        service_account.Credentials,
        "from_service_account_file",
        staticmethod(fake_from_file),
    )
    config = parse_warehouse_config(
        {
            "type": "bigquery",
            "project": "proj",
            "keyfile": "{{ env_var('BQ_KEYFILE_PATH') }}",
        }
    )
    adapter = create_adapter(config, project_dir=tmp_path)
    assert isinstance(adapter, BigQueryAdapter)

    credentials = adapter._credentials()

    assert isinstance(credentials, _FakeCredentials)
    assert captured["path"] == str(
        (tmp_path / "secrets" / "service-account.json").resolve()
    )


# ─── execution / billing options ────────────────────────────────────────────


def test_default_job_config_priority_and_cost_cap() -> None:
    adapter = _adapter(priority="batch", maximum_bytes_billed=10**9)
    job_config = adapter._default_job_config()
    assert job_config is not None
    assert job_config.priority == "BATCH"
    assert job_config.maximum_bytes_billed == 10**9

    assert _adapter()._default_job_config() is None


def test_execution_project_bills_elsewhere_data_stays_qualified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.cloud import bigquery
    from google.oauth2 import service_account

    captured: dict[str, Any] = {}

    class _FakeCreds:
        pass

    monkeypatch.setattr(
        service_account.Credentials,
        "from_service_account_info",
        staticmethod(lambda info, scopes=None: _FakeCreds()),
    )

    def fake_client(**kwargs: Any) -> str:
        captured.update(kwargs)
        return "client"

    monkeypatch.setattr(bigquery, "Client", fake_client)
    monkeypatch.setenv(
        "BQ_SERVICE_ACCOUNT_JSON", '{"type":"service_account"}'
    )

    adapter = _adapter(
        keyfile_json="{{ env_var('BQ_SERVICE_ACCOUNT_JSON') }}",
        execution_project="billing-proj",
    )
    assert adapter._make_client() == "client"
    assert captured["project"] == "billing-proj"
    # table refs still point at the data project
    assert adapter.table_ref("docs") == "`proj`.`ds`.`docs`"


def test_job_retry_and_timeout_wiring() -> None:
    client = _FakeClient()
    adapter = _adapter(
        client,
        job_retries=0,
        job_creation_timeout_seconds=7.0,
        job_execution_timeout_seconds=99.0,
    )
    job = adapter._run_query("SELECT 1")
    assert client.query_kwargs[0]["timeout"] == 7.0
    assert client.query_kwargs[0]["job_retry"] is None
    assert job.result_timeout == 99.0


def test_job_retry_deadline_applied() -> None:
    client = _FakeClient()
    adapter = _adapter(client, job_retry_deadline_seconds=120.0)
    adapter._run_query("SELECT 1")
    job_retry = client.query_kwargs[0]["job_retry"]
    assert job_retry is not None
    assert job_retry._deadline == 120.0


# ─── materialize_full_chunks (issue #77) ─────────────────────────────────────


def test_full_chunks_stages_then_swaps() -> None:
    from google.cloud import bigquery

    client = _FakeClient()
    adapter = _adapter(client)
    total = adapter.materialize_full_chunks(
        "docs",
        iter(
            [
                pl.DataFrame({"document_id": ["a"], "x": [1]}),
                pl.DataFrame({"document_id": ["b"], "extra": ["?"]}),
            ]
        ),
    )
    assert total == 2

    # Chunk 1 truncates the staging table; chunk 2 appends with field addition.
    _, staging_id, cfg1 = client.loads[0]
    assert staging_id.startswith("proj.ds.stel_staging__docs__")
    assert cfg1.write_disposition == bigquery.WriteDisposition.WRITE_TRUNCATE
    _, _, cfg2 = client.loads[1]
    assert cfg2.write_disposition == bigquery.WriteDisposition.WRITE_APPEND
    assert cfg2.schema_update_options == [
        bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION
    ]

    # Swap into the target, then drop staging.
    swap_sql = client.queries[0][0]
    assert "CREATE OR REPLACE TABLE `proj`.`ds`.`docs`" in swap_sql
    staging_table = staging_id.removeprefix("proj.ds.")
    assert f"`proj`.`ds`.`{staging_table}`" in swap_sql
    assert client.dropped == [staging_id]


def test_full_chunks_empty_iterator_drops_target() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    assert adapter.materialize_full_chunks("docs", iter([])) == 0
    assert client.loads == []
    # materialize_full(empty) drops the target; staging cleanup is a no-op drop.
    assert "proj.ds.docs" in client.dropped


def test_full_chunks_typed_empty_frame_loads_and_swaps() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    frame = pl.DataFrame(
        schema={
            "document_id": pl.String,
            "count": pl.Int64,
            "score": pl.Float64,
            "active": pl.Boolean,
        }
    )

    assert adapter.materialize_full_chunks("docs", iter([frame])) == 0

    payload, staging_id, _ = client.loads[0]
    loaded = pl.read_parquet(io.BytesIO(payload))
    assert loaded.schema == frame.schema
    assert loaded.height == 0
    assert "CREATE OR REPLACE TABLE `proj`.`ds`.`docs`" in client.queries[0][0]
    assert client.dropped == [staging_id]


def test_list_tables_excludes_staging() -> None:
    client = _FakeClient()
    client.listing = ["docs", "stel_staging__docs", "stel_state"]
    adapter = _adapter(client)
    assert adapter.list_tables() == ["docs"]
# ─── paged state reconciliation (issue #153) ────────────────────────────────


class _MessageFailingJob(_FakeJob):
    def __init__(self, message: str) -> None:
        super().__init__()
        self._message = message

    def result(self, timeout: Any = None) -> list[_FakeRow]:
        raise RuntimeError(self._message)


def _param_values(job_config: Any) -> list[Any]:
    return [
        parameter.values
        if hasattr(parameter, "values")
        else parameter.value
        for parameter in job_config.query_parameters
    ]


def test_fetch_state_subset_is_a_bounded_array_lookup() -> None:
    client = _FakeClient()
    client.query_results = [_FakeJob(rows=[("a", "fp-a", "v1")])]
    adapter = _adapter(client)
    subset = adapter.fetch_state_subset(StateScope("m"), ["a", "b"])
    assert subset == {"a": StateValue("fp-a", "v1")}
    sql, job_config = client.queries[0]
    assert "record_key IN UNNEST(?)" in sql
    assert _param_values(job_config)[-1] == ["a", "b"]


def test_state_page_reader_pins_one_system_time_snapshot() -> None:
    ts = datetime.now(UTC)
    client = _FakeClient()
    client.query_results = [
        _FakeJob(rows=[(ts,)]),
        _FakeJob(rows=[("a", "fp-a", "v1", ts), ("b", "fp-b", "v1", ts)]),
        _FakeJob(rows=[("c", "fp-c", "v1", ts)]),
    ]
    adapter = _adapter(client)
    with adapter.state_page_reader(StateScope("m"), page_size=2) as reader:
        first = reader.fetch_page(None)
        assert [record.record_key for record in first.records] == ["a", "b"]
        assert first.next_cursor is not None
        second = reader.fetch_page(first.next_cursor)
        assert [record.record_key for record in second.records] == ["c"]
        assert second.next_cursor is None

    assert client.queries[0][0] == "SELECT CURRENT_TIMESTAMP()"
    page_sql, page_config = client.queries[1]
    assert "FOR SYSTEM_TIME AS OF ?" in page_sql
    # BigQuery requires the alias before the time-travel clause; the reverse
    # order is a syntax error that blocks every state page read (#249).
    assert "AS state FOR SYSTEM_TIME AS OF ?" in page_sql
    assert "FOR SYSTEM_TIME AS OF ? AS state" not in page_sql
    assert "ORDER BY state.record_key" in page_sql
    assert "LIMIT ?" in page_sql
    assert _param_values(page_config)[0] == ts
    keyset_sql, keyset_config = client.queries[2]
    assert "state.record_key > ?" in keyset_sql
    # Same pinned timestamp plus the keyset position from page one.
    values = _param_values(keyset_config)
    assert values[0] == ts
    assert "b" in values


def test_state_page_reader_rejects_foreign_cursors() -> None:
    ts = datetime.now(UTC)
    client = _FakeClient()
    client.query_results = [_FakeJob(rows=[(ts,)])]
    adapter = _adapter(client)
    with adapter.state_page_reader(StateScope("m"), page_size=2) as reader:
        with pytest.raises(AdapterError, match="does not belong"):
            reader.fetch_page("deadbeef:aGVsbG8=")


def test_state_page_reader_absence_probe_time_travels_both_relations() -> None:
    ts = datetime.now(UTC)
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id", "text"]
    client.query_results = [_FakeJob(rows=[(ts,)]), _FakeJob(rows=[])]
    adapter = _adapter(client)
    probe = StateAbsenceProbe(table="chunks", key_column="chunk_id", predicates=())
    with adapter.state_page_reader(
        StateScope("m"), page_size=5, absent_from=probe
    ) as reader:
        page = reader.fetch_page(None)
    assert page.records == ()
    assert page.next_cursor is None
    sql, _ = client.queries[1]
    assert sql.count("FOR SYSTEM_TIME AS OF ?") == 2
    # Both relations must alias before the time-travel clause (#249).
    assert "AS state FOR SYSTEM_TIME AS OF ?" in sql
    assert "AS probe FOR SYSTEM_TIME AS OF ?" in sql
    assert "FOR SYSTEM_TIME AS OF ? AS" not in sql
    assert "NOT EXISTS" in sql
    # Cast, not a bare comparison: state keys are always STRING, the probe
    # column need not be, and BigQuery refuses STRING = INT64 rather than
    # coercing -- so a numeric id would fail removal detection (issue #428).
    assert "CAST(probe.`chunk_id` AS STRING) = state.record_key" in sql


def test_a_pinned_absence_probe_judges_the_relation_at_its_own_instant() -> None:
    # A publish reading a pinned snapshot judges absence as of that snapshot, not
    # as of the page, so rows it holds are not called stale (issue #614).
    page_instant = datetime.now(UTC)
    pinned = page_instant - timedelta(hours=7)
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id"]
    client.query_results = [_FakeJob(rows=[(page_instant,)]), _FakeJob(rows=[])]
    adapter = _adapter(client)
    probe = StateAbsenceProbe(
        table="chunks", key_column="chunk_id", predicates=(), as_of=pinned
    )
    with adapter.state_page_reader(
        StateScope("m"), page_size=5, absent_from=probe
    ) as reader:
        reader.fetch_page(None)
    _sql, job_config = client.queries[1]
    values = [parameter.value for parameter in job_config.query_parameters]
    assert pinned in values
    # The page's own state read is still judged at the page instant, once.
    assert values.count(page_instant) == 1


def test_an_absence_probe_carries_the_partition_predicate_at_the_pinned_instant() -> None:
    # Issue #764: a partitioned publisher's probe keeps only the rows its
    # snapshot read returns, judged at the instant that read pinned. A row that
    # moved to another partition still exists upstream, so only a predicate on
    # the probe itself makes it absent.
    page_instant = datetime.now(UTC)
    pinned = page_instant - timedelta(hours=7)
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = [
        "chunk_id",
        SimpleNamespace(name="filing_year", field_type="INT64", mode="NULLABLE"),
    ]
    client.query_results = [_FakeJob(rows=[(page_instant,)]), _FakeJob(rows=[])]
    adapter = _adapter(client)
    probe = StateAbsenceProbe(
        table="chunks",
        key_column="chunk_id",
        as_of=pinned,
        predicates=(ReadPredicate("filing_year", ReadPredicateOperator.EQUAL, 2024),),
    )
    with adapter.state_page_reader(
        StateScope("m"), page_size=5, absent_from=probe
    ) as reader:
        reader.fetch_page(None)

    sql, job_config = client.queries[1]
    # Inside the probe's own subquery, qualified so it cannot bind to a state
    # column, and after the key comparison it narrows.
    assert (
        "WHERE CAST(probe.`chunk_id` AS STRING) = state.record_key "
        "AND probe.`filing_year` = ?)"
    ) in sql
    values = _param_values(job_config)
    # Placeholders in text order: the probe's instant, then its predicate value,
    # then the page size.
    assert values[-3:] == [pinned, 2024, 5]


def test_an_absence_probe_binds_range_and_membership_bounds_typed_to_their_columns() -> None:
    # Issue #764: a partition is declared with bounds (ADR-0037), so the probe
    # takes ranges and membership, not only equality. Each value binds as the
    # column's own type: a DATE bound as a DATE, an IN list as an array, and a
    # naive datetime against a DATETIME column as DATETIME, because the default
    # TIMESTAMP binding is an error there (see `_read_param`).
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = [
        "chunk_id",
        SimpleNamespace(name="filed", field_type="DATE", mode="NULLABLE"),
        SimpleNamespace(name="filed_at", field_type="DATETIME", mode="NULLABLE"),
        "form",
    ]
    client.query_results = [_FakeJob(rows=[(datetime.now(UTC),)]), _FakeJob(rows=[])]
    adapter = _adapter(client)
    opened = datetime(2024, 1, 1, 0, 0, 0)
    probe = StateAbsenceProbe(
        table="chunks",
        key_column="chunk_id",
        predicates=(
            ReadPredicate("filed", ReadPredicateOperator.GREATER_THAN_OR_EQUAL, date(2024, 1, 1)),
            ReadPredicate("filed", ReadPredicateOperator.LESS_THAN, date(2025, 1, 1)),
            ReadPredicate("filed_at", ReadPredicateOperator.GREATER_THAN_OR_EQUAL, opened),
            ReadPredicate("form", ReadPredicateOperator.IN, ("10-K", "10-Q")),
        ),
    )
    with adapter.state_page_reader(
        StateScope("m"), page_size=5, absent_from=probe
    ) as reader:
        reader.fetch_page(None)

    sql, job_config = client.queries[1]
    assert (
        "AND probe.`filed` >= ? AND probe.`filed` < ? "
        "AND probe.`filed_at` >= ? AND probe.`form` IN UNNEST(?))"
    ) in sql
    values = _param_values(job_config)
    assert values[-5:] == [date(2024, 1, 1), date(2025, 1, 1), opened, ["10-K", "10-Q"], 5]
    typed = {p.value: p.type_ for p in job_config.query_parameters if hasattr(p, "type_")}
    assert typed[opened] == "DATETIME"


def test_an_absence_probe_without_predicates_is_unchanged() -> None:
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id"]
    client.query_results = [_FakeJob(rows=[(datetime.now(UTC),)]), _FakeJob(rows=[])]
    adapter = _adapter(client)
    with adapter.state_page_reader(
        StateScope("m"),
        page_size=5,
        absent_from=StateAbsenceProbe(table="chunks", key_column="chunk_id", predicates=()),
    ) as reader:
        reader.fetch_page(None)
    sql, _ = client.queries[1]
    assert "= state.record_key)" in sql


def test_an_absence_probe_predicate_on_a_missing_column_fails() -> None:
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id"]
    client.query_results = [_FakeJob(rows=[(datetime.now(UTC),)])]
    adapter = _adapter(client)
    probe = StateAbsenceProbe(
        table="chunks",
        key_column="chunk_id",
        predicates=(ReadPredicate("filing_year", ReadPredicateOperator.EQUAL, 2024),),
    )
    with pytest.raises(AdapterError, match="filing_year"):
        with adapter.state_page_reader(
            StateScope("m"), page_size=5, absent_from=probe
        ):
            pass


def test_only_an_adapter_that_can_time_travel_declares_point_in_time_absence() -> None:
    # The publish guard (issue #764) refuses an unpinned partitioned read only
    # where the probe could have been pinned, so the declaration has to match
    # what each adapter's probe really does: BigQuery reads `FOR SYSTEM_TIME AS
    # OF`, DuckDB refuses `as_of`.
    assert (
        WarehouseCapability.POINT_IN_TIME_STATE_ABSENCE
        in BigQueryAdapter.capabilities()
    )
    assert (
        WarehouseCapability.POINT_IN_TIME_STATE_ABSENCE
        not in DuckDBAdapter.capabilities()
    )


def test_state_page_reader_missing_probe_relation_fails() -> None:
    ts = datetime.now(UTC)
    client = _FakeClient()
    client.query_results = [_FakeJob(rows=[(ts,)])]
    adapter = _adapter(client)
    probe = StateAbsenceProbe(table="missing", key_column="chunk_id", predicates=())
    with pytest.raises(AdapterError, match="absence probe"):
        with adapter.state_page_reader(
            StateScope("m"), page_size=5, absent_from=probe
        ):
            pass

    client.query_results = [_FakeJob(rows=[(ts,)])]
    client.tables["proj.ds.chunks"] = ["other_column"]
    probe = StateAbsenceProbe(table="chunks", key_column="chunk_id", predicates=())
    with pytest.raises(AdapterError, match="absence probe"):
        with adapter.state_page_reader(
            StateScope("m"), page_size=5, absent_from=probe
        ):
            pass


def test_state_page_read_failure_preserves_cause_without_leaking_text() -> None:
    # The read used to swallow the warehouse error with `from None`, hiding
    # syntax faults like #249. The exception chain must be preserved via
    # `from exc`, but the artifact-visible message must stay generic so raw
    # warehouse text (SQL/response details) never reaches run_results.json
    # or the CLI (AGENTS.md).
    ts = datetime.now(UTC)
    client = _FakeClient()
    client.query_results = [_FakeJob(rows=[(ts,)]), _FailingJob()]
    adapter = _adapter(client)
    with adapter.state_page_reader(StateScope("m"), page_size=2) as reader:
        with pytest.raises(AdapterError) as excinfo:
            reader.fetch_page(None)
    assert str(excinfo.value) == "BigQuery state page read failed"
    assert "simulated merge failure" not in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_replace_state_scope_stages_batches_and_merges_once() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    written = adapter.replace_state_scope(
        StateScope("m"),
        iter(
            [
                [StateRecord("a", "fp-a", "v1")],
                [StateRecord("b", "fp-b", "v1")],
            ]
        ),
    )
    assert written == 2
    assert len(client.loads) == 2
    staging_id = client.loads[0][1]
    assert staging_id.startswith("proj.ds.stel_staging__state_replace__")
    assert client.loads[1][1] == staging_id
    assert all(
        load[2].write_disposition == "WRITE_APPEND" for load in client.loads
    )
    sql, _ = client.queries[0]
    assert sql.strip().startswith("MERGE `proj`.`ds`.`stel_state` AS target")
    assert "UNION ALL" in sql and "is_sentinel" in sql
    assert "WHEN NOT MATCHED BY SOURCE" in sql
    assert "stel-state-replace-invalid" in sql
    # Unfenced replacement must not consult the serving ledger.
    assert "stel_serving_ledger" not in sql
    assert client.dropped == [staging_id]


def test_replace_state_scope_empty_input_still_replaces_atomically() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    assert adapter.replace_state_scope(StateScope("m"), iter([])) == 0
    assert client.loads == []
    create_sql, _ = client.queries[0]
    assert create_sql.startswith("CREATE TABLE `proj`.`ds`.`stel_staging__")
    merge_sql, _ = client.queries[1]
    assert "WHEN NOT MATCHED BY SOURCE" in merge_sql
    assert len(client.dropped) == 1


def test_fenced_replace_conditions_on_the_serving_ledger() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    fence = StateScopeFence("pub123", 7)
    adapter.replace_state_scope(
        StateScope("m"),
        iter([[StateRecord("a", "fp-a", "v1")]]),
        fence=fence,
    )
    sql, job_config = client.queries[0]
    assert "`proj`.`ds`.`stel_serving_ledger`" in sql
    assert "publication_id = ? AND fencing_token = ?" in sql
    assert "stel-stale-state-fence" in sql
    values = _param_values(job_config)
    assert "pub123" in values
    assert 7 in values


def test_fenced_replace_maps_gate_errors_without_leaking() -> None:
    scope = StateScope("m")
    fence = StateScopeFence("pub123", 7)

    client = _FakeClient()
    client.query_results = [
        _MessageFailingJob("400 stel-stale-state-fence: publication reassigned")
    ]
    adapter = _adapter(client)
    with pytest.raises(StaleStateFenceError, match="reassigned"):
        adapter.replace_state_scope(
            scope, iter([[StateRecord("a", "fp", "v1")]]), fence=fence
        )
    assert len(client.dropped) == 1

    client = _FakeClient()
    client.query_results = [
        _MessageFailingJob("400 stel-state-replace-invalid: duplicate keys")
    ]
    adapter = _adapter(client)
    with pytest.raises(AdapterError, match="duplicate record keys"):
        adapter.replace_state_scope(
            scope, iter([[StateRecord("a", "fp", "v1")]]), fence=fence
        )
    assert len(client.dropped) == 1

    client = _FakeClient()
    client.query_results = [
        _MessageFailingJob("404 Not found: Table proj:ds.stel_serving_ledger")
    ]
    adapter = _adapter(client)
    with pytest.raises(StaleStateFenceError, match="serving ledger"):
        adapter.replace_state_scope(
            scope, iter([[StateRecord("a", "fp", "v1")]]), fence=fence
        )


# ─── SQL incremental materialization (issue #142) ──────────────────────────

# materialize_sql_incremental stages select_sql into a real table (named by
# adapters.base.staging_table_name, with a uuid4 suffix) before
# validating/merging it, so the checked and merged rowsets are always
# identical. Fixing uuid4 makes the staging table id predictable.
_STAGING_SUFFIX = "0" * 12
_STAGING_TABLE = f"stel_staging__tgt__{_STAGING_SUFFIX}"
_STAGING_ID = f"proj.ds.{_STAGING_TABLE}"


@pytest.fixture
def _fixed_staging_uuid(monkeypatch: pytest.MonkeyPatch) -> None:
    import uuid as uuid_module

    monkeypatch.setattr("stel.adapters.base.uuid4", lambda: uuid_module.UUID(int=0))


def _stage_schema(client: _FakeClient, columns: list[tuple[str, str]]) -> None:
    # materialize_sql_incremental reads the staged table's schema via
    # get_table(), not a dry-run query, so register it the same way as any
    # other existing table.
    client.tables[_STAGING_ID] = [
        SimpleNamespace(name=name, field_type=field_type) for name, field_type in columns
    ]
    # The target's fake schema defaults every column to STRING, which would now
    # read as type drift (issue #842) against a typed stage; give a name-only
    # target the staged types so these tests keep exercising what they name.
    staged = dict(columns)
    target = client.tables.get("proj.ds.tgt")
    if target is not None:
        client.tables["proj.ds.tgt"] = [
            SimpleNamespace(name=c, field_type=staged.get(c, "STRING"))
            if isinstance(c, str)
            else c
            for c in target
        ]


def _stage_schema_for(
    client: _FakeClient, table_id: str, columns: list[tuple[str, str]]
) -> None:
    client.tables[table_id] = [
        SimpleNamespace(name=name, field_type=field_type) for name, field_type in columns
    ]


@pytest.mark.parametrize("policy", ["fail", "ignore"])
def test_incremental_sql_key_type_change_is_refused(
    policy: str, _fixed_staging_uuid
) -> None:
    """Issue #842: a key whose type moved is refused under every policy, before
    the MERGE runs."""
    client = _FakeClient()
    _stage_schema_for(client, "proj.ds.tgt", [("id", "STRING"), ("v", "STRING")])
    _stage_schema(client, [("id", "INTEGER"), ("v", "STRING")])
    client.query_results = [_FakeJob(), _FakeJob(rows=[(0, 0)])]
    adapter = _adapter(client)

    with pytest.raises(AdapterError, match="key column 'id'"):
        adapter.materialize_sql_incremental(
            "tgt", "SELECT id, v FROM src", unique_key="id", on_schema_change=policy
        )
    assert not any("MERGE" in sql for sql, _ in client.queries)


def test_bigquery_relation_exists() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    assert adapter.relation_exists("missing") is False
    client.tables["proj.ds.present"] = ["id"]
    assert adapter.relation_exists("present") is True


def test_bigquery_materialize_sql_incremental_builds_merge(_fixed_staging_uuid) -> None:
    client = _FakeClient()
    client.tables["proj.ds.tgt"] = ["id", "v"]
    _stage_schema(client, [("id", "INTEGER"), ("v", "STRING")])
    client.query_results = [
        _FakeJob(),  # CREATE TABLE staging AS select_sql
        _FakeJob(rows=[(0, 0)]),  # unique-key check: 0 null, 0 duplicate
        _FakeJob(affected=3),  # the MERGE itself
    ]
    adapter = _adapter(client)
    result = adapter.materialize_sql_incremental(
        "tgt", "SELECT id, v FROM src", unique_key="id"
    )
    assert result.rows_written == 3

    create_sql, _ = client.queries[0]
    assert create_sql == f"CREATE TABLE `proj`.`ds`.`{_STAGING_TABLE}` AS SELECT id, v FROM src"
    check_sql, _ = client.queries[1]
    # The key check reads the staged table, never select_sql a second time.
    assert "SELECT id, v FROM src" not in check_sql
    assert f"`proj`.`ds`.`{_STAGING_TABLE}`" in check_sql
    merge_sql, _ = client.queries[-1]
    assert merge_sql.startswith(
        f"MERGE `proj`.`ds`.`tgt` AS T USING `proj`.`ds`.`{_STAGING_TABLE}` AS S"
    )
    assert "SELECT id, v FROM src" not in merge_sql  # merged from staging, not re-run
    assert "ON T.`id` = S.`id`" in merge_sql
    assert "WHEN MATCHED THEN UPDATE SET T.`v` = S.`v`" in merge_sql
    assert "WHEN NOT MATCHED THEN INSERT (`id`, `v`) VALUES (S.`id`, S.`v`)" in merge_sql
    # The staging table is always dropped, success or failure.
    assert client.dropped == [_STAGING_ID]


def test_bigquery_materialize_sql_incremental_fails_fast_on_format_mismatch(
    _fixed_staging_uuid,
) -> None:
    # issue #290 + #289: declaring Iceberg on a SQL incremental model whose
    # target already exists as a standard table must fail fast before staging
    # anything, not silently MERGE and leave the format standard.
    client = _FakeClient()
    client.tables["proj.ds.tgt"] = ["id", "v"]  # standard (no biglake meta)
    adapter = _adapter(client)
    with pytest.raises(
        AdapterError, match=r"exists as a standard table.*--full-refresh"
    ):
        adapter.materialize_sql_incremental(
            "tgt",
            "SELECT id, v FROM src",
            unique_key="id",
            options=_parse_options(_ICEBERG),
        )
    assert client.queries == []  # raised before staging the query
    assert client.dropped == []


def test_bigquery_materialize_sql_incremental_rejects_bad_key(_fixed_staging_uuid) -> None:
    client = _FakeClient()
    client.tables["proj.ds.tgt"] = ["id", "v"]
    client.query_results = [
        _FakeJob(),  # CREATE TABLE staging
        _FakeJob(rows=[(1, 2)]),  # 1 null, 2 duplicates
    ]
    adapter = _adapter(client)
    with pytest.raises(AdapterError, match="1 null and 2 duplicate"):
        adapter.materialize_sql_incremental(
            "tgt", "SELECT id, v FROM src", unique_key="id"
        )
    assert client.dropped == [_STAGING_ID]


def test_bigquery_materialize_sql_incremental_rejects_key_missing_from_target(
    _fixed_staging_uuid,
) -> None:
    # The target's unique_key changed (or never had this column); appending it
    # as a schema-drift "new column" would leave existing rows keyless.
    client = _FakeClient()
    client.tables["proj.ds.tgt"] = ["old_id", "v"]
    _stage_schema(client, [("id", "INTEGER"), ("v", "STRING")])
    client.query_results = [
        _FakeJob(),  # CREATE TABLE staging
        _FakeJob(rows=[(0, 0)]),  # key check passes
    ]
    adapter = _adapter(client)
    with pytest.raises(AdapterError, match="does not exist in the current target"):
        adapter.materialize_sql_incremental(
            "tgt",
            "SELECT id, v FROM src",
            unique_key="id",
            on_schema_change="append_new_columns",
        )
    assert client.dropped == [_STAGING_ID]


def test_bigquery_materialize_sql_incremental_schema_change_fail(
    _fixed_staging_uuid,
) -> None:
    client = _FakeClient()
    client.tables["proj.ds.tgt"] = ["id", "v"]
    _stage_schema(client, [("id", "INTEGER"), ("v", "STRING"), ("w", "STRING")])
    client.query_results = [
        _FakeJob(),  # CREATE TABLE staging
        _FakeJob(rows=[(0, 0)]),
    ]
    adapter = _adapter(client)
    with pytest.raises(AdapterError, match="Schema change"):
        adapter.materialize_sql_incremental(
            "tgt", "SELECT id, v, w FROM src", unique_key="id"
        )
    assert client.dropped == [_STAGING_ID]


def test_bigquery_materialize_sql_incremental_appends_new_columns(
    _fixed_staging_uuid,
) -> None:
    client = _FakeClient()
    client.tables["proj.ds.tgt"] = ["id", "v"]
    _stage_schema(client, [("id", "INTEGER"), ("v", "STRING"), ("w", "STRING")])
    client.query_results = [
        _FakeJob(),  # CREATE TABLE staging
        _FakeJob(rows=[(0, 0)]),  # key check
        _FakeJob(),  # ALTER TABLE ADD COLUMN
        _FakeJob(affected=1),  # the MERGE
    ]
    adapter = _adapter(client)
    adapter.materialize_sql_incremental(
        "tgt",
        "SELECT id, v, w FROM src",
        unique_key="id",
        on_schema_change="append_new_columns",
    )
    alter_sql, _ = client.queries[-2]
    assert alter_sql == "ALTER TABLE `proj`.`ds`.`tgt` ADD COLUMN `w` STRING"
    merge_sql, _ = client.queries[-1]
    assert "`w`" in merge_sql
    assert client.dropped == [_STAGING_ID]


# ── #260: batch the unbounded array-param delete/fetch methods ───────────────


def _array_param(job_config: Any) -> Any:
    from google.cloud import bigquery

    arrays = [
        p
        for p in job_config.query_parameters
        if isinstance(p, bigquery.ArrayQueryParameter)
    ]
    assert len(arrays) == 1
    return arrays[0]


def test_delete_rows_batches_large_key_sets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("stel.adapters.bigquery._KEY_REQUEST_BATCH", 2)
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["document_id"]
    client.query_results = [_FakeJob(affected=2), _FakeJob(affected=2), _FakeJob(affected=1)]
    adapter = _adapter(client)

    total = adapter.delete_rows(
        "docs", key_col="document_id", keys=["a", "b", "c", "d", "e"]
    )
    assert total == 5  # affected counts summed across batches
    deletes = [cfg for sql, cfg in client.queries if sql.strip().startswith("DELETE")]
    assert len(deletes) == 3  # 5 keys / batch 2 -> 3 bounded requests
    for cfg in deletes:
        assert len(_array_param(cfg).values) <= 2
    batched = [k for cfg in deletes for k in _array_param(cfg).values]
    assert sorted(batched) == ["a", "b", "c", "d", "e"]


def test_delete_state_batches_large_key_sets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("stel.adapters.bigquery._KEY_REQUEST_BATCH", 2)
    client = _FakeClient()
    adapter = _adapter(client)

    adapter.delete_state(StateScope("m"), [f"k{i}" for i in range(5)])
    deletes = [cfg for sql, cfg in client.queries if sql.strip().startswith("DELETE")]
    assert len(deletes) == 3
    for cfg in deletes:
        assert len(_array_param(cfg).values) <= 2
    batched = [k for cfg in deletes for k in _array_param(cfg).values]
    assert sorted(batched) == [f"k{i}" for i in range(5)]


def test_fetch_state_subset_batches_and_merges(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("stel.adapters.bigquery._KEY_REQUEST_BATCH", 2)
    client = _FakeClient()
    client.query_results = [
        _FakeJob(rows=[("k0", "h0", "v0"), ("k1", "h1", "v1")]),
        _FakeJob(rows=[("k2", "h2", "v2"), ("k3", "h3", "v3")]),
        _FakeJob(rows=[("k4", "h4", "v4")]),
    ]
    adapter = _adapter(client)

    result = adapter._fetch_state_subset(StateScope("m"), [f"k{i}" for i in range(5)])
    assert result == {f"k{i}": StateValue(f"h{i}", f"v{i}") for i in range(5)}
    selects = [sql for sql, _ in client.queries if sql.strip().startswith("SELECT")]
    assert len(selects) == 3


# ── #260: stage the atomic array-param methods at scale ──────────────────────


def test_delete_rows_and_state_stages_at_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("stel.adapters.bigquery._STATE_MERGE_INLINE_MAX", 2)
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["document_id"]
    client.query_results = [_FakeJob(rows=[(3,)])]  # SELECT deleted_count
    adapter = _adapter(client)

    deleted = adapter.delete_rows_and_state(
        "docs",
        key_col="document_id",
        keys=[f"k{i}" for i in range(3)],
        state_scope=StateScope("m"),
    )
    assert deleted == 3
    # Keys were staged via a Parquet load, not shipped as an array param.
    staged = {tbl for _, tbl, _ in client.loads}
    assert any("stel_staging__delete_target__" in t for t in staged)
    from google.cloud import bigquery

    script, cfg = client.queries[-1]
    assert "BEGIN TRANSACTION" in script  # still one atomic transaction
    assert "IN (SELECT k FROM" in script
    assert "IN UNNEST" not in script
    assert not any(
        isinstance(p, bigquery.ArrayQueryParameter) for p in (cfg.query_parameters or [])
    )
    # scoped_keys defaulted to target_keys, so the state delete reuses one staging
    # table (no second load).
    assert len(staged) == 1
    assert any("stel_staging__delete_target__" in t for t in client.dropped)


def test_replace_children_stages_parents_and_state_at_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("stel.adapters.bigquery._STATE_MERGE_INLINE_MAX", 2)
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["parent_id", "child_id"]  # existing target
    client.tables["proj.ds.stel_state"] = list(_STATE_V2_SCHEMA)
    adapter = _adapter(client)

    empty = pl.DataFrame(schema={"parent_id": pl.String, "child_id": pl.String})
    adapter.replace_children(
        "chunks",
        parent_key="parent_id",
        parent_ids=[f"p{i}" for i in range(3)],
        child_key="child_id",
        new_rows=empty,
        state_scope=StateScope("m"),
        state_records=[StateRecord(f"p{i}", f"h{i}", "v1") for i in range(3)],
    )
    staged = {tbl for _, tbl, _ in client.loads}
    assert any("stel_staging__replace_parents__" in t for t in staged)
    assert any("stel_staging__replace_state__" in t for t in staged)

    script = next(sql for sql, _ in client.queries if "BEGIN TRANSACTION" in sql)
    assert "IN (SELECT k FROM" in script  # parent delete reads the staging table
    assert "stel_staging__replace_state__" in script  # state MERGE reads staging
    assert "UNNEST(?)" not in script and "GENERATE_ARRAY" not in script
    # Both staging tables are cleaned up.
    assert any("stel_staging__replace_parents__" in t for t in client.dropped)
    assert any("stel_staging__replace_state__" in t for t in client.dropped)


def test_delete_rows_and_state_staging_preserves_native_key_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A non-string key column (e.g. INT64) must not be coerced to STRING in the
    # staging table, or the staged subquery would mismatch the native column and
    # BigQuery would reject the delete (#260 review).
    import io

    monkeypatch.setattr("stel.adapters.bigquery._STATE_MERGE_INLINE_MAX", 2)
    client = _FakeClient()
    client.tables["proj.ds.docs"] = ["id"]
    client.query_results = [_FakeJob(rows=[(0,)])]
    adapter = _adapter(client)

    adapter.delete_rows_and_state(
        "docs",
        key_col="id",
        keys=[1, 2, 3],  # INT64 target keys
        state_scope=StateScope("m"),
        state_record_keys=["a", "b", "c"],  # STRING state keys
    )
    loads = {tbl: payload for payload, tbl, _ in client.loads}
    target_tbl = next(t for t in loads if "delete_target" in t)
    state_tbl = next(t for t in loads if "delete_state" in t)
    target_df = pl.read_parquet(io.BytesIO(loads[target_tbl]))
    state_df = pl.read_parquet(io.BytesIO(loads[state_tbl]))
    assert target_df["k"].dtype == pl.Int64   # native INT64 preserved
    assert state_df["k"].dtype == pl.String


def test_bigquery_sql_error_omits_raw_warehouse_text() -> None:
    # #262: BigQuery SQL-model errors must not interpolate raw warehouse text
    # (which can carry SQL fragments or row values) into the artifact-visible
    # AdapterError message. Only the exception class is surfaced; the raw detail
    # stays on the chained cause.
    from google.api_core.exceptions import BadRequest

    class _RaisingClient(_FakeClient):
        def query(self, sql: str, job_config: Any = None, **kwargs: Any) -> _FakeJob:
            raise BadRequest("Syntax error: unexpected SECRET_VALUE at [1:5]")

    adapter = _adapter(_RaisingClient())

    with pytest.raises(AdapterError) as excinfo:
        adapter.dry_run_sql("SELECT SECRET_VALUE")

    message = str(excinfo.value)
    assert message == "SQL dry-run failed [BadRequest]"
    assert "SECRET_VALUE" not in message
    cause = excinfo.value.__cause__
    assert cause is not None
    assert "SECRET_VALUE" in str(cause)


# ─── internal-name migration (#313) ─────────────────────────────────────────


def test_list_tables_hides_the_serving_ledger_and_leases() -> None:
    """Neither was filtered before #313, so both showed up in `stel ls` as if a
    user had modeled them."""
    client = _FakeClient()
    client.listing = [
        "docs",
        SERVING_LEDGER_TABLE,
        SERVING_LEASE_TABLE,
        LEGACY_SERVING_LEDGER_TABLE,
        LEGACY_SERVING_LEASE_TABLE,
    ]
    assert _adapter(client).list_tables() == ["docs"]


def test_list_tables_still_hides_pre_rename_internals() -> None:
    client = _FakeClient()
    client.listing = [
        "docs",
        LEGACY_STATE_TABLE,
        LEGACY_TEST_FAILURES_TABLE_PREFIX + "docs__not_null",
        LEGACY_STAGING_TABLE_PREFIX + "docs",
    ]
    assert _adapter(client).list_tables() == ["docs"]


def test_list_all_tables_shows_what_the_model_namespace_hides() -> None:
    client = _FakeClient()
    client.listing = ["docs", STATE_TABLE]
    assert _adapter(client).list_all_tables() == ["docs", STATE_TABLE]


def test_list_all_tables_treats_a_missing_dataset_as_empty() -> None:
    """The legacy-schema guard asks about a dataset that usually is not there;
    an exception would turn every fresh project into a hard failure."""
    assert _adapter(_FakeClient()).list_all_tables("nope") == []


def test_rename_table_copies_before_dropping_the_original() -> None:
    """BigQuery has no portable ALTER TABLE ... RENAME, so the copy has to
    succeed before anything is deleted."""
    client = _FakeClient()
    adapter = _adapter(client)
    adapter.rename_table(LEGACY_STATE_TABLE, STATE_TABLE)
    sql = client.queries[0][0]
    assert f"CREATE TABLE `proj`.`ds`.`{STATE_TABLE}`" in sql
    assert f"COPY `proj`.`ds`.`{LEGACY_STATE_TABLE}`" in sql
    assert client.dropped == [f"proj.ds.{LEGACY_STATE_TABLE}"]


def test_a_failed_copy_leaves_the_original_in_place() -> None:
    client = _FakeClient()
    client.query_results = [_FailingJob()]
    adapter = _adapter(client)
    with pytest.raises(AdapterError):
        adapter.rename_table(LEGACY_STATE_TABLE, STATE_TABLE)
    assert client.dropped == []


def test_plan_finds_the_pre_rename_tables() -> None:
    client = _FakeClient()
    client.listing = [
        "docs",
        LEGACY_STATE_TABLE,
        LEGACY_SERVING_LEDGER_TABLE,
        LEGACY_TEST_FAILURES_TABLE_PREFIX + "docs__not_null",
    ]
    planned = {(r.old, r.new) for r in plan_name_migration(_adapter(client))}
    assert planned == {
        (LEGACY_STATE_TABLE, STATE_TABLE),
        (LEGACY_SERVING_LEDGER_TABLE, SERVING_LEDGER_TABLE),
        (
            LEGACY_TEST_FAILURES_TABLE_PREFIX + "docs__not_null",
            TEST_FAILURES_TABLE_PREFIX + "docs__not_null",
        ),
    }


def test_connect_refuses_a_dataset_holding_pre_rename_tables() -> None:
    client = _FakeClient()
    client.listing = [LEGACY_STATE_TABLE]
    adapter = _adapter(client)
    with pytest.raises(LegacyWarehouseNamesError, match="stel migrate"):
        adapter._guard_legacy_names()


def test_a_defaulted_dataset_beside_a_populated_legacy_one_refuses() -> None:
    client = _FakeClient()
    client.other_datasets = {LEGACY_SCHEMA_NAME: [LEGACY_STATE_TABLE]}
    cfg = parse_warehouse_config({"type": "bigquery", "project": "proj"})
    adapter = create_adapter(cfg)
    assert isinstance(adapter, BigQueryAdapter)
    adapter._client = client
    with pytest.raises(LegacyWarehouseNamesError, match=f"schema: {LEGACY_SCHEMA_NAME}"):
        adapter._guard_legacy_names()


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_guarded_extraction_delete_is_atomic() -> None:
    """#741: actual BigQuery checks both baselines and rolls back on disagreement."""
    from google.api_core.exceptions import BadRequest
    from google.cloud import bigquery

    dataset = "stel_it_" + os.urandom(16).hex()
    dataset_id = f"{_BQ_PROJECT}.{dataset}"
    cfg = parse_warehouse_config({"type": "bigquery", "project": _BQ_PROJECT, "dataset": dataset})
    adapter = create_adapter(cfg)
    scope = StateScope("docs")
    baseline = {"a": StateValue("hash-a", "v1"), "b": StateValue("hash-b", "v1")}
    client = bigquery.Client(project=_BQ_PROJECT)
    created = False
    try:
        # A collision must fail before cleanup can remove another dataset.
        client.create_dataset(dataset_id, exists_ok=False)
        created = True
        with adapter:
            adapter.materialize_full(
                "docs",
                pl.DataFrame({"document_id": ["a", "b"], "content_hash": ["hash-a", "hash-b"],
                              "code_version": ["v1", "v1"]}),
            )
            adapter.upsert_state(scope, [StateRecord(k, v.input_fingerprint, v.code_version)
                                         for k, v in baseline.items()])
            adapter.upsert_state(scope, [StateRecord("a", "changed", "v1")])
            changed_state = adapter.fetch_state(scope)
            with pytest.raises(BadRequest, match="Guarded extraction state changed"):
                adapter.delete_guarded_extraction_rows(
                    "docs", keys=["b"], state_scope=scope, expected_state=baseline
                )
            assert adapter.fetch_state(scope) == changed_state
            assert adapter.relation_row_count(f"{dataset}.docs") == 2
            adapter.upsert_state(scope, [StateRecord("a", "hash-a", "v1")])
            adapter.execute(f"UPDATE {adapter.table_ref('docs')} SET content_hash = 'wrong' "
                            "WHERE document_id = 'a'")
            with pytest.raises(BadRequest, match="Guarded extraction target and state disagree"):
                adapter.delete_guarded_extraction_rows(
                    "docs", keys=["b"], state_scope=scope, expected_state=baseline
                )
            assert adapter.fetch_state(scope) == baseline
            assert adapter.relation_row_count(f"{dataset}.docs") == 2
            adapter.execute(f"UPDATE {adapter.table_ref('docs')} SET content_hash = 'hash-a' "
                            "WHERE document_id = 'a'")
            adapter.execute(
                f"INSERT INTO {adapter.table_ref('docs')} "
                f"SELECT * FROM {adapter.table_ref('docs')} WHERE document_id = 'b'"
            )
            with pytest.raises(BadRequest, match="Guarded extraction target and state disagree"):
                adapter.delete_guarded_extraction_rows(
                    "docs", keys=["b"], state_scope=scope, expected_state=baseline
                )
            assert adapter.fetch_state(scope) == baseline
            assert adapter.relation_row_count(f"{dataset}.docs") == 3
            adapter.execute(f"DELETE FROM {adapter.table_ref('docs')} WHERE document_id = 'b'")
            adapter.execute(
                f"INSERT INTO {adapter.table_ref('docs')} "
                "(document_id, content_hash, code_version) VALUES ('b', 'hash-b', 'v1')"
            )
            assert adapter.delete_guarded_extraction_rows(
                "docs", keys=["b"], state_scope=scope, expected_state=baseline
            ) == 1
            assert adapter.fetch_state(scope) == {"a": baseline["a"]}
            assert adapter.rows(f"SELECT document_id FROM {adapter.table_ref('docs')}") == [("a",)]
    finally:
        try:
            if created:
                client.delete_dataset(dataset_id, delete_contents=True, not_found_ok=True)
        finally:
            client.close()


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_writer_claim_excludes_writers_and_retains_lost_job_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#741: real tables.insert exclusion covers first publication, append and job recovery."""
    from google.cloud import bigquery

    dataset_id = f"{_BQ_PROJECT}.stel_it_{os.urandom(16).hex()}"
    cfg = parse_warehouse_config(
        {"type": "bigquery", "project": _BQ_PROJECT, "dataset": dataset_id.split(".")[1]}
    )
    owner = create_adapter(cfg)
    contender = create_adapter(cfg)
    assert isinstance(owner, BigQueryAdapter)
    assert isinstance(contender, BigQueryAdapter)
    client = bigquery.Client(project=_BQ_PROJECT)
    created = False
    jobs: list[Any] = []
    try:
        dataset = bigquery.Dataset(dataset_id)
        dataset.default_table_expiration_ms = 3600000
        client.create_dataset(dataset, exists_ok=False)
        created = True
        frame = pl.DataFrame({"document_id": ["a"], "content_hash": ["h"], "code_version": ["v"]})
        # Hold before initialization/discovery, including on an empty dataset.
        with owner.writer_claim(), owner:
            claim_id = f"{dataset_id}.stel_writer_claim"
            assert client.get_table(claim_id).expires is None
            with pytest.raises(AdapterError, match="claim unavailable"):
                with contender.writer_claim():
                    pytest.fail("a competing writer acquired the same dataset")
            with contender.preflight_reads():
                with pytest.raises(AdapterError, match="claim unavailable"):
                    contender.materialize_incremental("docs", frame, key_col="document_id")
                with pytest.raises(AdapterError, match="claim unavailable"):
                    contender.append_rows("docs", frame)
            owner.materialize_full("docs", frame)
        with owner:
            original = owner.client.load_table_from_file

            def lose_response(*args: Any, **kwargs: Any) -> Any:
                jobs.append(original(*args, **kwargs))
                raise TimeoutError("synthetic lost response")

            with monkeypatch.context() as patch:
                patch.setattr(owner.client, "load_table_from_file", lose_response)
                with pytest.raises(AdapterError, match="claim retained"):
                    owner.append_rows("docs", frame)
        with pytest.raises(AdapterError, match="claim unavailable"):
            with contender.writer_claim():
                pytest.fail("a stranded claim was stolen")
        # Account for the old writer's submitted job before operator recovery.
        for job in jobs:
            job.result()
        status = contender.writer_claim_status()
        assert status["status"] == "claimed"
        run_id = status["run_id"]
        assert isinstance(run_id, str)
        assert client.get_table(claim_id).labels["stel_writer"] == run_id
        contender.release_writer_claim(run_id=run_id)
        with contender.writer_claim(), contender:
            contender.append_rows("docs", frame)
            assert contender.row_count("docs") == 3
    finally:
        try:
            for job in jobs:
                job.result()
            if created:
                client.delete_dataset(dataset_id, delete_contents=True, not_found_ok=True)
        finally:
            client.close()


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_append_rows_creates_accumulates_and_widens() -> None:
    """Live cover for the append-only log primitive (issues #333, #347).

    `append_rows` is a BigQuery-specific load job (`WRITE_APPEND` +
    `CREATE_IF_NEEDED` + `ALLOW_FIELD_ADDITION`) and the fake client cannot
    tell you whether a load job's `schema_update_options` behaves as claimed.
    The widening case matters most: log writes are best-effort, so if a later
    stel adding a column failed the write instead of widening the table, the
    failure would degrade to a warning and could go unnoticed indefinitely.
    """
    dataset = "stel_it_" + os.urandom(3).hex()
    cfg = parse_warehouse_config(
        {"type": "bigquery", "project": _BQ_PROJECT, "dataset": dataset}
    )
    adapter = create_adapter(cfg)
    try:
        with adapter:
            written = adapter.append_rows(
                "run_log",
                pl.DataFrame({"invocation_id": ["i1"], "rows": [3]}),
            )
            assert written == 1
            # CREATE_IF_NEEDED: the log exists after its first write, with no
            # separate existence probe for a concurrent writer to race.
            assert adapter.relation_exists("run_log")

            adapter.append_rows(
                "run_log",
                pl.DataFrame({"invocation_id": ["i2"], "rows": [5]}),
            )
            assert adapter.relation_row_count(f"{dataset}.run_log") == 2

            # ALLOW_FIELD_ADDITION: a later column widens the table.
            adapter.append_rows(
                "run_log",
                pl.DataFrame(
                    {
                        "invocation_id": ["i3"],
                        "rows": [7],
                        "prompt_version": ["v2"],
                    }
                ),
            )
            assert adapter.relation_row_count(f"{dataset}.run_log") == 3
            # The rows written before the column existed survive it.
            assert adapter.rows(
                f"SELECT invocation_id FROM {adapter.table_ref('run_log')} "
                "ORDER BY invocation_id"
            ) == [("i1",), ("i2",), ("i3",)]
    finally:
        assert isinstance(adapter, BigQueryAdapter)
        adapter._reset_storage_for_test()


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_schema_probe_sees_a_column_added_since_the_last_probe() -> None:
    """Live cover for the bug in #653, which no fake client can show.

    Whether BigQuery evicts a cached `SELECT * ... LIMIT 0` when the table
    gains a column is a property of BigQuery, not of stel -- and it does not:
    the cached probe reported 51 columns while `get_table()` reported 52 at the
    same moment. This is that shape, same principal and same session, with an
    `ALTER TABLE ADD COLUMN` between two probes of one table. It is the
    sequence that published 11,897 embedding rows without their new column
    and then recorded the model as caught up.
    """
    dataset = "stel_it_" + os.urandom(3).hex()
    cfg = parse_warehouse_config(
        {"type": "bigquery", "project": _BQ_PROJECT, "dataset": dataset}
    )
    adapter = create_adapter(cfg)
    try:
        with adapter:
            adapter.materialize_full(
                "chunks", pl.DataFrame({"chunk_id": ["c1"], "body": ["text"]})
            )
            before = adapter.read_table_schema("chunks")
            assert before.columns == ["chunk_id", "body"]
            assert before.height == 0

            adapter.execute(
                f"ALTER TABLE {adapter.table_ref('chunks')} "
                "ADD COLUMN section_topic STRING"
            )

            after = adapter.read_table_schema("chunks")
            assert "section_topic" in after.columns
            assert after.height == 0
    finally:
        assert isinstance(adapter, BigQueryAdapter)
        adapter._reset_storage_for_test()


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_sync_watermark_round_trips_and_overwrites() -> None:
    """Live cover for the unchanged-scan skip's watermark (issue #611).

    `write_sync_watermark` is a BigQuery MERGE statement; the fake client
    cannot tell you whether its `WHEN MATCHED`/`WHEN NOT MATCHED` branches are
    actually both reachable against a real table, whether a row deleted via a
    real DML `DELETE` is reflected in `state_generation`'s `COUNT(*)`, or
    whether `TO_JSON_STRING`/`FARM_FINGERPRINT`/`BIT_XOR` actually change
    `table_content_fingerprint` under a real `UPDATE`/`DELETE`/`ALTER TABLE` --
    the exact gap `state_generation` alone cannot close.
    """
    from stel.adapters import StateRecord, StateScope, SyncWatermark
    from stel.adapters.data_version import mint_data_version, read_data_version

    dataset = "stel_it_" + os.urandom(3).hex()
    cfg = parse_warehouse_config(
        {"type": "bigquery", "project": _BQ_PROJECT, "dataset": dataset}
    )
    adapter = create_adapter(cfg)
    try:
        with adapter:
            parent = StateScope("parent_model")
            child = StateScope("child_model")
            assert adapter.state_generation(parent) is None
            assert adapter.read_sync_watermark(child, parent) is None
            assert adapter.table_content_fingerprint("parent_model") is None

            adapter.upsert_state(parent, [StateRecord("a", "fp-a", "v1")])
            state = adapter.state_generation(parent)
            assert state is not None and state.rows == 1

            adapter.execute(
                "CREATE TABLE "
                f"{adapter.table_ref('parent_model')} (a STRING, b INT64)"
            )
            adapter.execute(f"INSERT INTO {adapter.table_ref('parent_model')} VALUES ('x', 1)")
            content = adapter.table_content_fingerprint("parent_model")
            assert content is not None and content.rows == 1

            # Data versions (ADR-0096): one row a model, replaced each time.
            assert read_data_version(adapter, "parent_model") is None
            minted = [mint_data_version(adapter, "parent_model") for _ in range(2)]
            assert minted[0] != minted[1]
            assert read_data_version(adapter, "parent_model") == minted[1]
            assert adapter.rows(
                f"SELECT COUNT(*) FROM {adapter.table_ref('stel_data_version')}"
            ) == [(1,)]

            # WHEN NOT MATCHED: first write for this (child, parent) pair.
            watermark = SyncWatermark(state=state, content=content)
            adapter.write_sync_watermark(child, parent, watermark)
            assert adapter.read_sync_watermark(child, parent) == watermark

            # WHEN MATCHED: a second write for the same pair overwrites.
            adapter.upsert_state(parent, [StateRecord("b", "fp-b", "v1")])
            advanced_state = adapter.state_generation(parent)
            assert advanced_state is not None and advanced_state.rows == 2
            assert advanced_state != state
            advanced = SyncWatermark(state=advanced_state, content=content)
            adapter.write_sync_watermark(child, parent, advanced)
            assert adapter.read_sync_watermark(child, parent) == advanced
            assert adapter.rows(
                f"SELECT COUNT(*) FROM {adapter.table_ref('stel_sync_watermark')} "
                "WHERE model_name = 'child_model' "
                "AND parent_model_name = 'parent_model'"
            ) == [(1,)]

            # A pure state deletion: `rows` drops back to 1, even though no
            # surviving row's own `last_run_at` moved -- indistinguishable
            # from `state` above for exactly that reason (both are "row a").
            adapter.delete_state(parent, ["b"])
            after_delete = adapter.state_generation(parent)
            assert after_delete == state

            # The real gap: a direct write to the parent's own table, which
            # touched no `stel_state` row at all. `state_generation` cannot
            # see it; `table_content_fingerprint` must.
            adapter.execute(
                f"UPDATE {adapter.table_ref('parent_model')} SET b = 99 WHERE a = 'x'"
            )
            after_direct_update = adapter.table_content_fingerprint("parent_model")
            assert after_direct_update is not None
            assert after_direct_update.rows == content.rows
            assert after_direct_update.fingerprint != content.fingerprint
    finally:
        assert isinstance(adapter, BigQueryAdapter)
        adapter._reset_storage_for_test()


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_a_held_connection_answers_from_several_threads() -> None:
    """Live cover for the serving session's held connection (issue #523).

    BigQuery says one connection may outlive a request, and the fake client
    cannot say whether the real one survives being shared across the MCP
    SDK's tool threads. One entered adapter, guarded per statement, answers a
    query from each of four threads.
    """
    dataset = "stel_it_" + os.urandom(3).hex()
    cfg = parse_warehouse_config(
        {"type": "bigquery", "project": _BQ_PROJECT, "dataset": dataset}
    )
    adapter = create_adapter(cfg)
    try:
        assert adapter.supports_held_connection()
        with adapter:
            guarded = SerializedAdapter(adapter, threading.Lock())
            answers: list[Any] = []

            def ask(n: int) -> None:
                answers.append(guarded.rows(f"SELECT {n}"))

            workers = [threading.Thread(target=ask, args=(n,)) for n in range(4)]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join()
            assert sorted(answers) == [[(n,)] for n in range(4)]
    finally:
        assert isinstance(adapter, BigQueryAdapter)
        adapter._reset_storage_for_test()


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_read_relation_serves_the_warehouse_table_source() -> None:
    """Live cover for the warehouse-table source read path (issues #322, #347).

    `limit` must bound the query rather than the frame: an oversized relation
    is refused after transferring cap+1 rows, not after materializing all of
    them, which is only true if the LIMIT reaches BigQuery.
    """
    dataset = "stel_it_" + os.urandom(3).hex()
    cfg = parse_warehouse_config(
        {"type": "bigquery", "project": _BQ_PROJECT, "dataset": dataset}
    )
    adapter = create_adapter(cfg)
    try:
        with adapter:
            adapter.materialize_full(
                "comments",
                pl.DataFrame(
                    {"comment_id": ["c1", "c2", "c3"], "body": ["x", "y", "z"]}
                ),
            )
            frame = adapter.read_relation(f"{dataset}.comments")
            assert frame.height == 3
            assert sorted(frame.columns) == ["body", "comment_id"]
            assert adapter.read_relation(f"{dataset}.comments", limit=2).height == 2
            assert adapter.relation_row_count(f"{dataset}.comments") == 3
    finally:
        assert isinstance(adapter, BigQueryAdapter)
        adapter._reset_storage_for_test()


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_rename_table_carries_a_table_and_its_rows() -> None:
    """Live cover for the operation `stel migrate` is built on (#313, #347).

    BigQuery has no `ALTER TABLE ... RENAME`, so the adapter copies under the
    new name and drops the old one only once the copy exists. That is a
    dialect-specific implementation moving real data — it carries every
    pre-rename warehouse across an upgrade — and until now the fake client was
    the only thing that had ever run it.
    """
    dataset = "stel_it_" + os.urandom(3).hex()
    cfg = parse_warehouse_config(
        {"type": "bigquery", "project": _BQ_PROJECT, "dataset": dataset}
    )
    adapter = create_adapter(cfg)
    try:
        with adapter:
            adapter.materialize_full(
                "old_docs", pl.DataFrame({"record_key": ["a", "b"], "x": [1, 2]})
            )
            adapter.rename_table("old_docs", "new_docs")

            assert adapter.list_tables() == ["new_docs"]
            assert not adapter.relation_exists("old_docs")
            # Rows survive: a rename that silently emptied the table would
            # strand incremental state and reprocess the corpus at cost.
            assert adapter.rows(
                f"SELECT record_key, x FROM {adapter.table_ref('new_docs')} "
                "ORDER BY record_key"
            ) == [("a", 1), ("b", 2)]
    finally:
        assert isinstance(adapter, BigQueryAdapter)
        adapter._reset_storage_for_test()


# Operations whose BigQuery behavior no live test exercises yet (issue #347).
# This is a ratchet, not a permission slip: adding a BigQuery-specific method
# without a live test fails the test below, and covering one here means
# deleting its entry. It must only ever shrink.
#
# The entries are debt, and some of it is sharp — `materialize_full_chunks`
# backs full materialization, `materialize_sql_*` back SQL models, and
# `replace_children` backs incremental child-row deletion. Each is dialect
# specific and currently proven only against a fake client.
@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_keyed_table_snapshot_streams_and_validates() -> None:
    """Live cover for the keyed snapshot path (issues #190, #418).

    This path had none, and was invisible to the gate below: `table_snapshot`
    is defined on `WarehouseAdapter` and BigQuery overrides only the private
    `_open_table_snapshot`, so neither class introspection nor the underscore
    filter reached it. It is the mechanism every search publication reads
    through, and #418 rewrote it — the key-domain check moved out of two
    unpartitioned `OVER()` columns attached to the payload, which made BigQuery
    buffer the whole projection in one worker and killed any large publish.

    What only a live run can show: that the two statements the rewrite emits
    are accepted and stream, and that an invalid key domain is refused without
    the payload query ever starting.
    """
    dataset = "stel_it_" + os.urandom(3).hex()
    cfg = parse_warehouse_config(
        {"type": "bigquery", "project": _BQ_PROJECT, "dataset": dataset}
    )
    adapter = create_adapter(cfg)
    try:
        with adapter:
            adapter.materialize_full(
                "chunks",
                pl.DataFrame(
                    {
                        "chunk_id": [f"c{index}" for index in range(50)],
                        "symbol": ["AAPL"] * 25 + ["MSFT"] * 25,
                        "body": [f"body {index}" for index in range(50)],
                    }
                ),
            )

            with adapter.table_snapshot(
                "chunks", key_column="chunk_id", batch_size=10
            ) as snapshot:
                rows = sum(batch.num_rows for batch in snapshot)
                assert snapshot.schema.names == ["chunk_id", "symbol", "body"]
            assert rows == 50

            # Projection and predicate reach BigQuery, and the key check
            # applies the same predicate rather than the whole table.
            with adapter.table_snapshot(
                "chunks",
                columns=("chunk_id", "symbol"),
                key_column="chunk_id",
                predicate=ReadPredicate(
                    "symbol", ReadPredicateOperator.EQUAL, "AAPL"
                ),
                batch_size=10,
            ) as snapshot:
                filtered = sum(batch.num_rows for batch in snapshot)
                assert snapshot.schema.names == ["chunk_id", "symbol"]
            assert filtered == 25

            # A duplicate key is refused, and refused before the payload runs.
            adapter.append_rows(
                "chunks",
                pl.DataFrame(
                    {"chunk_id": ["c0"], "symbol": ["AAPL"], "body": ["dupe"]}
                ),
            )
            with pytest.raises(AdapterError, match="key domain is invalid"):
                with adapter.table_snapshot("chunks", key_column="chunk_id"):
                    pass
    finally:
        assert isinstance(adapter, BigQueryAdapter)
        adapter._reset_storage_for_test()


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
@pytest.mark.parametrize("codec", ["lz4", "zstd"])
def test_integration_compressed_reads_round_trip(codec: str) -> None:
    """Live cover for `storage_read_compression` (issue #454).

    A fake client can prove the option reaches the request and nothing more.
    Two things only a real read can settle, and both are silent failures if
    wrong: that the service accepts an Arrow session carrying
    `buffer_compression` at all, and that pyarrow decodes the compressed
    buffers back to the exact rows that went in. A codec the client cannot
    decompress does not raise a configuration error -- it fails mid-stream,
    hours into a publish.

    Rows are compared by value rather than counted, because the failure this
    guards against is corrupted decode, not a short read.
    """
    dataset = "stel_it_" + os.urandom(3).hex()
    cfg = parse_warehouse_config(
        {
            "type": "bigquery",
            "project": _BQ_PROJECT,
            "dataset": dataset,
            "storage_read_compression": codec,
        }
    )
    adapter = create_adapter(cfg)
    # Text that actually compresses, so the codec is doing something rather
    # than passing a handful of incompressible bytes through.
    frame = pl.DataFrame(
        {
            "chunk_id": [f"c{index}" for index in range(200)],
            "body": [f"repeated body text {index % 7} " * 40 for index in range(200)],
        }
    )
    try:
        with adapter:
            adapter.materialize_full("chunks", frame)

            with adapter.table_snapshot("chunks", batch_size=50) as snapshot:
                read = pa.concat_tables(
                    [pa.Table.from_batches([batch]) for batch in snapshot]
                )

            assert read.num_rows == 200
            got = read.sort_by("chunk_id").to_pydict()
            want = frame.sort("chunk_id").to_dict(as_series=False)
            assert got["chunk_id"] == want["chunk_id"]
            assert got["body"] == want["body"]

            # The projected path too: it sets `selected_fields` on the same
            # message the codec rides on, so one overwriting the other would
            # show up here and nowhere else.
            with adapter.table_snapshot(
                "chunks", columns=("chunk_id",), batch_size=50
            ) as snapshot:
                projected = pa.concat_tables(
                    [pa.Table.from_batches([batch]) for batch in snapshot]
                )
            assert projected.schema.names == ["chunk_id"]
            assert projected.num_rows == 200
    finally:
        assert isinstance(adapter, BigQueryAdapter)
        adapter._reset_storage_for_test()


# A service account the operator may impersonate (it holds
# `roles/iam.serviceAccountTokenCreator` on it) and which has **no** BigQuery
# access to `STEL_BQ_TEST_PROJECT`. Both halves matter: without the first the
# test cannot reach BigQuery at all, and without the second there is nothing to
# be refused. There is deliberately no default -- a guessed principal would
# fail for the wrong reason and read as a pass.
_BQ_DENIED_PRINCIPAL = os.environ.get("STEL_BQ_TEST_DENIED_PRINCIPAL")


@pytest.mark.skipif(
    not (_BQ_PROJECT and _BQ_DENIED_PRINCIPAL),
    reason=(
        "set STEL_BQ_TEST_PROJECT and STEL_BQ_TEST_DENIED_PRINCIPAL (a service "
        "account the operator holds roles/iam.serviceAccountTokenCreator on, "
        "and which has no BigQuery access to that project) to run the "
        "warehouse-identity refusal proof"
    ),
)
def test_integration_a_caller_identity_is_actually_refused_by_bigquery() -> None:
    """The warehouse refuses a read stel would have allowed (#568, #395).

    Everything else about the identity seam is a config transformation, and a
    config transformation tested only against a fake proves that stel *sends*
    a different principal, never that BigQuery *enforces* one. Without this
    test the feature is a `model_copy` call wearing the word "security".

    The proof is the contrast, not the failure on its own:

    1. the operator reads the table, so the relation exists and the query is
       well-formed -- a refusal below cannot be a missing table or bad SQL;
    2. the identical read, through a config differing only in
       `impersonate_service_account`, is refused by BigQuery.

    The refusal must be `Forbidden` specifically. An impersonation that never
    happened -- the operator lacking `serviceAccountTokenCreator` on the
    target -- surfaces as `RefreshError` through the same `AdapterError`
    wrapper, and accepting that would let a misconfigured environment report
    this property as proven while no BigQuery permission check ever ran.
    """
    from google.api_core.exceptions import Forbidden

    # The skipif above guarantees this; restating it narrows the type and
    # keeps the gate's invariant visible where the value is used.
    assert _BQ_DENIED_PRINCIPAL is not None
    denied = _BQ_DENIED_PRINCIPAL

    dataset = "stel_it_" + os.urandom(3).hex()
    cfg = parse_warehouse_config(
        {"type": "bigquery", "project": _BQ_PROJECT, "dataset": dataset}
    )
    relation = f"{dataset}.governed"
    operator_adapter = create_adapter(cfg)
    try:
        with operator_adapter:
            operator_adapter.materialize_full(
                "governed",
                pl.DataFrame({"doc_id": ["d1", "d2"], "tenant_id": ["a", "b"]}),
            )
            assert operator_adapter.read_relation(relation).height == 2

        caller_cfg = BigQueryAdapter.config_for_identity(
            cfg, WarehouseIdentity(principal=denied)
        )
        assert isinstance(caller_cfg, BigQueryWarehouseConfig)
        assert caller_cfg.impersonate_service_account == denied

        caller_adapter = create_adapter(caller_cfg)
        try:
            with caller_adapter:
                with pytest.raises(AdapterError) as refused:
                    caller_adapter.read_relation(relation)
        finally:
            assert isinstance(caller_adapter, BigQueryAdapter)
            caller_adapter._reset_storage_for_test()

        assert isinstance(refused.value.__cause__, Forbidden), (
            "expected BigQuery to deny the impersonated principal; got "
            f"{type(refused.value.__cause__).__name__}. A RefreshError here "
            "means STEL_BQ_TEST_DENIED_PRINCIPAL could not be impersonated at "
            "all, so nothing about BigQuery's enforcement was tested."
        )
        # The sanitized wrapper names the class, never the engine's message:
        # a denial is not a channel for the principal's own diagnostics.
        assert f"cannot read relation '{relation}'" in str(refused.value)
        assert denied not in str(refused.value)
    finally:
        assert isinstance(operator_adapter, BigQueryAdapter)
        operator_adapter._reset_storage_for_test()


@pytest.mark.skipif(not _BQ_PROJECT, reason="live BigQuery test: set STEL_BQ_TEST_PROJECT")
def test_integration_is_nan_sql_classifies_nan_on_bigquery() -> None:
    """#890: the NaN predicate `accepted_range` appends must run on BigQuery and
    say true only for NaN, not for NULL or a finite value."""
    assert _BQ_PROJECT is not None
    dataset = "stel_it_" + os.urandom(3).hex()
    adapter = create_adapter(
        parse_warehouse_config({"type": "bigquery", "project": _BQ_PROJECT, "dataset": dataset})
    )
    try:
        with adapter:
            predicate = adapter.is_nan_sql("x")
            sql = (
                "SELECT COUNT(*) FROM UNNEST([1.0, 2.5, CAST('NaN' AS FLOAT64), NULL]) AS x "
                f"WHERE {predicate}"
            )
            assert adapter.scalar(sql) == 1
    finally:
        assert isinstance(adapter, BigQueryAdapter)
        adapter._reset_storage_for_test()


_UNCOVERED_BY_LIVE_TESTS = frozenset(
    {
        "clear_state",
        "delete_rows",
        "delete_rows_and_state",
        "drop_table",
        "dry_run_sql",
        "list_all_tables",
        "materialize_sql_full",
        "query_df",
        "quote_ident",
        "replace_state",
        "warehouse_option_defaults",
    }
)

# Base-class operations that issue BigQuery SQL through the adapter. They are
# not overridden by BigQueryAdapter, so class introspection alone would miss
# them — which is precisely how the #322/#333 additions escaped the gate.
_EXTRA_LIVE_GATE_OPERATIONS = frozenset(
    {"read_relation", "relation_row_count", "table_snapshot", "state_generation"}
)


def _live_integration_source() -> str:
    """The source of every `test_integration_*` function in this module."""
    path = Path(__file__)
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    return "\n".join(
        "\n".join(lines[node.lineno - 1 : node.end_lineno])
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_integration_")
    )


def test_every_bigquery_operation_is_live_tested_or_listed_as_debt() -> None:
    """`docs/release.md` names this file as the pre-release BigQuery gate, so a
    BigQuery-specific operation missing from it is a gate that reports success
    without touching the code it is trusted to check.

    That is not hypothetical: `append_rows` and `read_relation` shipped in
    v0.10.0 with no entry here at all, and the documented gate passed while
    neither had ever run against BigQuery. Neither is abstract on
    `WarehouseAdapter`, so "implements the ABC" never forced coverage.
    """
    operations = {
        name
        for name, value in vars(BigQueryAdapter).items()
        if callable(value) and not name.startswith("_")
    } | _EXTRA_LIVE_GATE_OPERATIONS
    source = _live_integration_source()
    uncovered = {name for name in operations if f".{name}(" not in source}

    newly_uncovered = uncovered - _UNCOVERED_BY_LIVE_TESTS
    assert not newly_uncovered, (
        "BigQuery operations added without a live integration test: "
        f"{sorted(newly_uncovered)}. Add one to this file (see "
        "test_integration_append_rows_creates_accumulates_and_widens), or add "
        "the name to _UNCOVERED_BY_LIVE_TESTS with a reason."
    )

    now_covered = _UNCOVERED_BY_LIVE_TESTS - uncovered
    assert not now_covered, (
        f"{sorted(now_covered)} now has live coverage — remove it from "
        "_UNCOVERED_BY_LIVE_TESTS so the ratchet keeps tightening."
    )


# ─── keyed table snapshots (issue #418) ─────────────────────────────────────
#
# The key-domain check used to ride along with the payload as two unpartitioned
# OVER() analytic columns. Without a PARTITION BY, BigQuery buffers the whole
# result in one worker to compute them — embedding column included — so a
# search publish over 920k rows died with "Resources exceeded ... analytic
# OVER() clauses: 99%" while a 23k-row index published fine. Scale-dependent,
# so it shipped with no test at all; these are that test.


class _FakeSnapshotJob:
    """A query job awaited through jobs.get, never through getQueryResults.

    `to_arrow()` and `result()` are the two REST result paths that made
    issue #441 unfixable at any `max_results` -- both raise here, so a
    regression that reaches for either fails these tests instead of only
    failing in production against a wide enough table.
    """

    def __init__(
        self,
        table: pa.Table,
        *,
        job_id: str = "job-1",
        error_result: dict[str, str] | None = None,
        done_after: int = 0,
    ) -> None:
        self._table = table
        self.job_id = job_id
        self.error_result = error_result
        self._done_after = done_after
        self.done_calls = 0
        self.cancelled = False
        self.destination = SimpleNamespace(
            project="proj", dataset_id="_anon", table_id="anon_result"
        )

    def done(self, **_kwargs: Any) -> bool:
        self.done_calls += 1
        return self.done_calls > self._done_after

    def cancel(self) -> None:
        self.cancelled = True

    def to_arrow(self, **_kwargs: Any) -> Any:
        raise AssertionError(
            "snapshot read used job.to_arrow() (jobs.getQueryResults); it "
            "rejects on underlying result size at any max_results (#441)"
        )

    def result(self, **_kwargs: Any) -> Any:
        raise AssertionError(
            "snapshot read used job.result() (jobs.getQueryResults); it "
            "rejects on underlying result size at any max_results (#441)"
        )


def _snapshot_adapter(rows: dict[str, list[Any]], *, nulls: int = 0, dupes: int = 0):
    """An adapter whose client answers a keyed read's three statements in order:
    the snapshot clock, the key-domain aggregate as of that instant, and the
    segment boundaries (none, since these rows fit one segment). The payload is
    read through a storage session, not a query job (issue #614)."""
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = list(rows)
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": len(
        next(iter(rows.values()))
    )}
    payload = pa.table(rows)
    client.query_results = [
        _FakeJob(rows=[(datetime.now(UTC),)]),  # the snapshot clock
        _FakeJob(rows=[(nulls, dupes)]),  # the key-domain aggregate
        _FakeJob(rows=[]),  # segment boundaries
    ]
    adapter = _adapter(client)
    adapter._bqstorage_client.payload = payload
    return adapter, client


def test_a_keyed_snapshot_keeps_analytic_functions_out_of_the_payload() -> None:
    """The bug in one assertion: the payload query must carry no OVER() clause,
    because the projection it would buffer includes the vector column."""
    adapter, client = _snapshot_adapter(
        {"chunk_id": ["a", "b"], "embedding": [[1.0], [2.0]]}
    )
    with adapter.table_snapshot("chunks", key_column="chunk_id") as snapshot:
        collected = [batch.num_rows for batch in snapshot]

    assert collected == [2]
    # The payload is read through a storage session, so no query carries it.
    # The only analytic function left is the segment boundary window, and it
    # orders the key column alone, never the payload's embedding column.
    statements = [sql for sql, _cfg in client.queries]
    assert not any("embedding" in sql for sql in statements)
    assert not any("OVER()" in sql for sql in statements)
    assert all(
        "OVER (ORDER BY `chunk_id`)" in sql for sql in statements if "OVER (" in sql
    )
    assert not any("stel_read_source" in sql for sql in statements)
    # The key domain is still checked — over the key column alone.
    validation_sql = next(sql for sql in statements if "COUNT(DISTINCT" in sql)
    assert "COUNT(DISTINCT `chunk_id`)" in validation_sql
    assert "embedding" not in validation_sql


def test_a_keyed_snapshot_still_rejects_a_null_key() -> None:
    adapter, _client = _snapshot_adapter({"chunk_id": ["a"]}, nulls=1)
    with pytest.raises(AdapterError, match="key domain is invalid"):
        with adapter.table_snapshot("chunks", key_column="chunk_id"):
            pass


def test_a_keyed_snapshot_still_rejects_a_duplicate_key() -> None:
    adapter, _client = _snapshot_adapter({"chunk_id": ["a", "a"]}, dupes=1)
    with pytest.raises(AdapterError, match="key domain is invalid"):
        with adapter.table_snapshot("chunks", key_column="chunk_id"):
            pass


def test_key_validation_is_refused_before_the_payload_query_runs() -> None:
    """An invalid key must not cost a scan of the payload — the whole point of
    doing the aggregate first rather than reading it off the first batch."""
    adapter, client = _snapshot_adapter({"chunk_id": ["a", "a"]}, dupes=1)
    with pytest.raises(AdapterError, match="key domain is invalid"):
        with adapter.table_snapshot("chunks", key_column="chunk_id"):
            pass
    # The clock and the aggregate ran; no read session was ever opened.
    assert len(client.queries) == 2
    assert adapter._bqstorage_client.sessions == []


def test_an_unkeyed_snapshot_runs_one_query_and_no_validation() -> None:
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 2}
    payload = pa.table({"chunk_id": ["a", "b"]})
    client.query_results = [_FakeSnapshotJob(payload)]
    adapter = _adapter(client)
    adapter._bqstorage_client.payload = payload
    with adapter.table_snapshot("chunks") as snapshot:
        assert [batch.num_rows for batch in snapshot] == [2]
    assert len(client.queries) == 1
    assert "COUNT(DISTINCT" not in client.queries[0][0]


def test_a_batch_read_failure_is_sanitized_with_the_native_cause_in_the_diagnostics_file(
    tmp_path: Path,
) -> None:
    """A mid-read failure -- the shape a BigQuery read session hitting its
    6-hour wall takes -- reaches the caller only as the sanitized message; a
    resumed search publish that fails the same way on every leg could not
    otherwise tell a session expiry from any other warehouse error
    (issue #614). The native exception still reaches an operator who asked
    for it, through the same `--diagnostics-file` channel `_operation_failed`
    already uses for LanceDB (issue #590)."""

    class _FailingStorageReadClient(_FakeStorageReadClient):
        def read_rows(self, name: str, timeout: Any = None) -> Any:
            self.read_streams.append(name)

            def _pages() -> Any:
                raise RuntimeError("distinctive native storage failure")
                yield  # pragma: no cover -- makes this a generator function

            return SimpleNamespace(
                rows=lambda: SimpleNamespace(pages=_pages()), cancel=lambda: None
            )

    payload = pa.table({"chunk_id": ["a"]})
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 1}
    client.query_results = [_FakeSnapshotJob(payload)]
    adapter = _adapter(client)
    adapter._bqstorage_client = _FailingStorageReadClient()
    adapter._bqstorage_client.payload = payload

    diagnostics_path = tmp_path / "diagnostics.log"
    configure_diagnostics_file(diagnostics_path)

    with pytest.raises(AdapterError) as excinfo:
        with adapter.table_snapshot("chunks") as snapshot:
            list(snapshot)

    assert str(excinfo.value) == "BigQuery table snapshot batch read failed"
    assert "distinctive" not in str(excinfo.value)

    diagnostics_text = diagnostics_path.read_text(encoding="utf-8")
    assert "BigQuery table snapshot batch read failed" in diagnostics_text
    assert "distinctive native storage failure" in diagnostics_text


def test_an_open_failure_is_sanitized_with_the_native_cause_in_the_diagnostics_file(
    tmp_path: Path,
) -> None:
    """The batch-read and generation-validation sites are not the only ones
    that sanitize a native BigQuery exception -- opening the snapshot itself
    (session creation, query startup) does too, at `bigquery.py`'s own
    `except Exception` around `_open_table_snapshot`'s body. A failure there
    needs the same DEBUG log, or `--diagnostics-file` stays empty for it even
    though the docs now claim warehouse table-snapshot reads are covered
    (issue #614, Codex review on PR #634)."""

    class _FailingStorageReadClient(_FakeStorageReadClient):
        def create_read_session(
            self,
            *,
            parent: str,
            read_session: Any,
            max_stream_count: int,
            timeout: Any = None,
        ) -> Any:
            raise RuntimeError("distinctive native session-open failure")

    payload = pa.table({"chunk_id": ["a"], "embedding": [[1.0]]})
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id", "embedding"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 1}
    adapter = _adapter(client)
    adapter._bqstorage_client = _FailingStorageReadClient()
    adapter._bqstorage_client.payload = payload

    diagnostics_path = tmp_path / "diagnostics.log"
    configure_diagnostics_file(diagnostics_path)

    with pytest.raises(AdapterError) as excinfo:
        with adapter.table_snapshot("chunks", columns=["chunk_id", "embedding"]):
            pass

    assert str(excinfo.value).startswith("BigQuery table snapshot could not be opened")
    assert "distinctive" not in str(excinfo.value)

    diagnostics_text = diagnostics_path.read_text(encoding="utf-8")
    assert "BigQuery table snapshot could not be opened" in diagnostics_text
    assert "distinctive native session-open failure" in diagnostics_text


# ─── wide-row snapshots read through the Storage API (issue #441) ───────────
#
# v0.15.1 moved the schema probe from max_results=1 to max_results=0 on the
# premise that asking for zero rows would keep a wide payload out of the REST
# response. It does not: jobs.getQueryResults rejects on the size of the
# underlying result, so a 768-float vector beside full chunk text 403s at
# either value. Both REST result paths are gone now, and _FakeSnapshotJob
# raises if anything reaches for them again.


def test_a_wide_snapshot_never_touches_the_rest_result_paths() -> None:
    """The fix in one assertion: the payload is awaited through jobs.get and
    streamed from a read session, so neither getQueryResults path is used."""
    payload = pa.table({"chunk_id": ["a", "b"], "embedding": [[1.0], [2.0]]})
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id", "embedding"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 2}
    job = _FakeSnapshotJob(payload)
    client.query_results = [job]
    adapter = _adapter(client)
    adapter._bqstorage_client.payload = payload

    with adapter.table_snapshot("chunks") as snapshot:
        assert [batch.num_rows for batch in snapshot] == [2]

    # Awaited via jobs.get, and read from the job's own destination table.
    assert job.done_calls >= 1
    assert adapter._bqstorage_client.sessions == [
        ("projects/proj/datasets/_anon/tables/anon_result", 1)
    ]
    assert adapter._bqstorage_client.read_streams == ["stream-0"]


def test_a_snapshot_projects_by_name_when_storage_reorders_columns() -> None:
    """The trap this fix has to avoid. The Storage Read API does not return
    the requested projection's column order, so taking the schema from the
    request (or a dry run) while batches arrive in the service's order makes
    a positional select transpose values -- same types, no error, provenance
    IDs silently swapped. Shape and not-null tests pass on that, which is
    what makes it expensive to find.

    An unfiltered, explicitly projected read like this one takes the direct
    Storage Read path (issue #441 round 2), which is the shape that actually
    hit this in production -- so `client.queries == []` here is not
    incidental, it is the assertion that this test exercises that path.
    """
    payload = pa.table(
        {
            "document_id": ["doc-1", "doc-2"],
            "chunk_id": ["chunk-1", "chunk-2"],
            "embedding": [[1.0], [2.0]],
        }
    )
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["document_id", "chunk_id", "embedding"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 2}
    adapter = _adapter(client)
    adapter._bqstorage_client.payload = payload
    # What the service actually did on the reported table: transpose the two
    # id columns and push the vector to the end.
    adapter._bqstorage_client.storage_order = [
        "chunk_id",
        "embedding",
        "document_id",
    ]

    with adapter.table_snapshot(
        "chunks", columns=["document_id", "chunk_id", "embedding"]
    ) as snapshot:
        assert snapshot.schema.names == ["document_id", "chunk_id", "embedding"]
        batches = list(snapshot)

    assert client.queries == []
    combined = pa.Table.from_batches(batches)
    assert combined.column_names == ["document_id", "chunk_id", "embedding"]
    # Values, not just names: an order-agnostic assertion passes while the
    # data is transposed.
    assert combined.column("document_id").to_pylist() == ["doc-1", "doc-2"]
    assert combined.column("chunk_id").to_pylist() == ["chunk-1", "chunk-2"]
    assert combined.column("embedding").to_pylist() == [[1.0], [2.0]]


def test_a_read_session_is_billed_to_the_execution_project() -> None:
    """Split-project profiles run and bill queries in execution_project, and
    the reference tells operators to grant bigquery.readsessions there. A
    session opened under the data project instead would demand IAM nobody was
    told to grant, failing every snapshot (PR #444 review)."""
    payload = pa.table({"chunk_id": ["a"]})
    client = _FakeClient()
    client.tables["data-proj.ds.chunks"] = ["chunk_id"]
    client.table_meta["data-proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 1}
    client.query_results = [_FakeSnapshotJob(payload)]
    adapter = _adapter(
        client, project="data-proj", execution_project="billing-proj"
    )
    adapter._bqstorage_client.payload = payload

    with adapter.table_snapshot("chunks") as snapshot:
        list(snapshot)

    assert adapter._bqstorage_client.session_parents == ["projects/billing-proj"]


def test_the_configured_timeout_reaches_the_storage_read_calls() -> None:
    """`job_execution_timeout_seconds` used to bound the download because it
    was passed to the SDK's iterator. Reading the stream directly has to
    thread it through both calls, or an operator's deadline silently stops
    covering the part of the read that actually moves the data."""
    payload = pa.table({"chunk_id": ["a"]})
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 1}
    client.query_results = [_FakeSnapshotJob(payload)]
    adapter = _adapter(client, job_execution_timeout_seconds=42)
    adapter._bqstorage_client.payload = payload

    with adapter.table_snapshot("chunks") as snapshot:
        list(snapshot)

    # Both the session creation and the row read, not just one of them.
    assert adapter._bqstorage_client.timeouts == [42, 42]


# ─── Storage Read transfer compression (issue #454) ────────────────────────


def _snapshot_with(adapter: Any, payload: pa.Table, **kwargs: Any) -> None:
    """Run one snapshot to completion so its read session is issued."""
    adapter._bqstorage_client.payload = payload
    with adapter.table_snapshot("chunks", **kwargs) as snapshot:
        list(snapshot)


def _storage_client(**cfg_extra: Any) -> Any:
    payload = pa.table({"chunk_id": ["a"], "body": ["x"]})
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id", "body"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 1}
    client.query_results = [_FakeSnapshotJob(payload)]
    adapter = _adapter(client, **cfg_extra)
    return adapter, payload


def test_an_unconfigured_read_session_sends_no_options_at_all() -> None:
    """The default has to leave the request exactly as it was before #454.
    An empty `TableReadOptions` is not the same message as no options, and
    sending one would change every read for operators who asked for nothing."""
    adapter, payload = _storage_client()

    _snapshot_with(adapter, payload)

    (session,) = adapter._bqstorage_client.read_sessions
    # Field presence, not truthiness: an empty `TableReadOptions` is falsy but
    # still serializes as a set field, so `assert not options` would pass on
    # exactly the regression this guards.
    assert "read_options" not in session


@pytest.mark.parametrize(
    ("setting", "codec"), [("lz4", "LZ4_FRAME"), ("zstd", "ZSTD")]
)
def test_storage_read_compression_sets_the_arrow_buffer_codec(
    setting: str, codec: str
) -> None:
    adapter, payload = _storage_client(storage_read_compression=setting)

    _snapshot_with(adapter, payload)

    (session,) = adapter._bqstorage_client.read_sessions
    options = session.read_options
    assert options.arrow_serialization_options.buffer_compression.name == codec
    # The Arrow-native mechanism, never the response-level one: only this
    # mechanism offers ZSTD, and asking for both is rejected by the service.
    assert not options.response_compression_codec


def test_compression_composes_with_a_projected_read() -> None:
    """The two settings land on the same message, so a projected read that
    also compresses must carry both rather than one overwriting the other."""
    adapter, payload = _storage_client(storage_read_compression="zstd")

    _snapshot_with(adapter, payload, columns=["chunk_id"])

    (session,) = adapter._bqstorage_client.read_sessions
    options = session.read_options
    assert list(options.selected_fields) == ["chunk_id"]
    assert options.arrow_serialization_options.buffer_compression.name == "ZSTD"


def test_an_unknown_compression_codec_is_refused_at_configuration_time() -> None:
    """Before source discovery or any credential use, per the compiler's
    validate-early boundary -- not at the first read of a long run."""
    with pytest.raises(AdapterError):
        parse_warehouse_config(
            {
                "type": "bigquery",
                "project": "proj",
                "dataset": "ds",
                "storage_read_compression": "snappy",
            }
        )


def test_compression_reaches_the_query_destination_read_too() -> None:
    """Two paths open read sessions: the projected table read above, and the
    one that reads a query job's destination, which passes no projection at
    all. The second used to send no options by construction, so it is the one
    that regresses silently if compression is wired only into the first."""
    payload = pa.table({"chunk_id": ["a"], "body": ["x"]})
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id", "body"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 1}
    client.query_results = [_FakeSnapshotJob(payload)]
    adapter = _adapter(client, storage_read_compression="zstd")
    adapter._bqstorage_client.payload = payload

    with adapter.table_snapshot(
        "chunks", predicate=ReadPredicate("body", ReadPredicateOperator.EQUAL, "x")
    ) as snapshot:
        list(snapshot)

    (session,) = adapter._bqstorage_client.read_sessions
    options = session.read_options
    assert options.arrow_serialization_options.buffer_compression.name == "ZSTD"


# ─── skip the query job for an unfiltered projection (issue #441 round 2) ──
#
# Two releases in a row (#442, #444) changed how a snapshot *read its
# result*, and both still failed on the real table: the query job itself
# fails with `responseTooLarge` before either result path is reached, because
# BigQuery has to materialize an anonymous destination table for the query
# result and that materialization is what a wide-enough projection exceeds.
# An unfiltered, explicitly projected read never needs that job at all.


def test_an_unfiltered_projected_snapshot_skips_the_query_entirely() -> None:
    """The actual fix: no query, no anonymous destination table, so
    responseTooLarge cannot arise. The read session names the real table
    directly, not a query result."""
    payload = pa.table({"chunk_id": ["a", "b"], "embedding": [[1.0], [2.0]]})
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id", "embedding"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 2}
    adapter = _adapter(client)
    adapter._bqstorage_client.payload = payload

    with adapter.table_snapshot(
        "chunks", columns=["chunk_id", "embedding"]
    ) as snapshot:
        assert [batch.num_rows for batch in snapshot] == [2]

    # No query at all -- if a query had run, _FakeSnapshotJob would exist to
    # serve it, but nothing here configured one because nothing should call
    # client.query() on this path.
    assert client.queries == []
    storage = adapter._bqstorage_client
    assert isinstance(storage, _FakeStorageReadClient)
    # The real table, not an anonymous query-result table.
    assert storage.sessions == [
        ("projects/proj/datasets/ds/tables/chunks", 1)
    ]


def test_a_predicated_snapshot_without_a_key_uses_the_query_path() -> None:
    """A predicate with no key column keeps the query path even with explicit
    columns: only a keyed read has segments to restrict, and a keyed predicated
    read is cut into them instead (issue #754, tests/test_segmented_snapshot.py)."""
    payload = pa.table({"chunk_id": ["a"], "symbol": ["AAPL"]})
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id", "symbol"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 1}
    client.query_results = [_FakeSnapshotJob(payload)]
    adapter = _adapter(client)
    adapter._bqstorage_client.payload = payload
    predicate = ReadPredicate("symbol", ReadPredicateOperator.EQUAL, "AAPL")

    with adapter.table_snapshot(
        "chunks", columns=["chunk_id", "symbol"], predicate=predicate
    ) as snapshot:
        list(snapshot)

    assert len(client.queries) == 1
    storage = adapter._bqstorage_client
    assert isinstance(storage, _FakeStorageReadClient)
    # Read from the job's anonymous destination, not the base table directly.
    assert storage.sessions == [
        ("projects/proj/datasets/_anon/tables/anon_result", 1)
    ]


def test_a_query_still_reports_responsetoolarge_by_reason() -> None:
    """Locks in the actual root cause this round found: the query job fails
    with a specific reason before any result-reading path is reached, on the
    predicated shape that still needs the query. The native message -- which
    can quote the SQL and its row values -- must not reach the caller."""
    payload = pa.table({"chunk_id": ["a"]})
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id", "symbol"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 1}
    client.query_results = [
        _FakeSnapshotJob(
            payload,
            error_result={
                "reason": "responseTooLarge",
                "message": (
                    "Response too large to return. Consider specifying a "
                    "destination table in your job configuration."
                ),
            },
        )
    ]
    adapter = _adapter(client)
    adapter._bqstorage_client.payload = payload
    predicate = ReadPredicate("symbol", ReadPredicateOperator.EQUAL, "AAPL")

    with pytest.raises(AdapterError) as excinfo:
        with adapter.table_snapshot(
            "chunks", columns=["chunk_id"], predicate=predicate
        ):
            pass

    rendered = str(excinfo.value)
    assert "responseTooLarge" in rendered
    assert "destination table" not in rendered


def test_a_direct_read_snapshot_still_rejects_a_generation_change() -> None:
    """The generation fence is table metadata, not query-job state, so it
    still has to run when the query job is skipped."""

    class _MutatingClient(_FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.get_table_calls = 0

        def get_table(self, table_id: str) -> Any:
            self.get_table_calls += 1
            if self.get_table_calls >= 2:
                self.table_meta[table_id]["etag"] = "etag-2"
            return super().get_table(table_id)

    client = _MutatingClient()
    client.tables["proj.ds.chunks"] = ["chunk_id"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 1}
    adapter = _adapter(client)
    adapter._bqstorage_client.payload = pa.table({"chunk_id": ["a"]})

    with pytest.raises(TableSnapshotGenerationChangedError, match="changed while opening"):
        with adapter.table_snapshot("chunks", columns=["chunk_id"]):
            pass


def test_an_empty_snapshot_still_carries_its_typed_schema() -> None:
    """A result with no rows has no read streams at all. The schema rides on
    the session rather than on a batch, so the snapshot stays typed."""
    payload = pa.table(
        {"chunk_id": pa.array([], type=pa.string())},
        schema=pa.schema([pa.field("chunk_id", pa.string())]),
    )
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 0}
    client.query_results = [_FakeSnapshotJob(payload)]
    adapter = _adapter(client)
    adapter._bqstorage_client.payload = payload

    with adapter.table_snapshot("chunks") as snapshot:
        assert snapshot.schema.field("chunk_id").type == pa.string()
        assert list(snapshot) == []

    assert adapter._bqstorage_client.read_streams == []


def test_a_failed_snapshot_query_reports_its_reason_not_its_message() -> None:
    """Bypassing job.result() also bypasses the exception it would have
    raised, so the job's terminal error has to be re-raised here -- carrying
    the BigQuery reason code only, never the native message, which quotes the
    SQL and its row values."""
    payload = pa.table({"chunk_id": ["a"]})
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 1}
    client.query_results = [
        _FakeSnapshotJob(
            payload,
            error_result={
                "reason": "accessDenied",
                "message": "secret-value in row 3 of `proj.ds.chunks`",
            },
        )
    ]
    adapter = _adapter(client)
    adapter._bqstorage_client.payload = payload

    with pytest.raises(AdapterError) as excinfo:
        with adapter.table_snapshot("chunks"):
            pass

    rendered = str(excinfo.value)
    assert "accessDenied" in rendered
    assert "secret-value" not in rendered
    assert "proj.ds.chunks" not in rendered


def test_a_snapshot_waits_for_a_job_that_is_not_done_yet() -> None:
    payload = pa.table({"chunk_id": ["a"]})
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 1}
    job = _FakeSnapshotJob(payload, done_after=2)
    client.query_results = [job]
    adapter = _adapter(client)
    adapter._bqstorage_client.payload = payload

    with adapter.table_snapshot("chunks") as snapshot:
        assert [batch.num_rows for batch in snapshot] == [1]

    assert job.done_calls == 3


def test_key_validation_carries_the_read_predicates() -> None:
    """It must validate the rows the read will actually return, not the whole
    table — a filtered read with a duplicate outside the filter is valid."""
    adapter, client = _snapshot_adapter(
        {"chunk_id": ["a", "b"], "symbol": ["AAPL", "AAPL"]}
    )
    # A predicate with no safe restriction literal (a control character) keeps
    # the query path, so it takes the key-domain aggregate and then the payload
    # job. A writable one is segmented, and its as-of key-domain check carries
    # the predicates too (issue #754, tests/test_segmented_snapshot.py).
    payload = pa.table({"chunk_id": ["a", "b"], "symbol": ["AAPL", "AAPL"]})
    client.query_results = [
        _FakeJob(rows=[(0, 0)]),
        _FakeSnapshotJob(payload),
    ]
    predicate = ReadPredicate("symbol", ReadPredicateOperator.EQUAL, "AAPL\t")
    with adapter.table_snapshot(
        "chunks", key_column="chunk_id", predicate=predicate
    ) as snapshot:
        list(snapshot)
    validation_sql, payload_sql = (sql for sql, _cfg in client.queries)
    assert "WHERE" in validation_sql
    assert "WHERE" in payload_sql


# ─── snapshot page size (issue #452) ────────────────────────────────────────
#
# The Storage Read API sizes its own Arrow batches, and on a wide table it
# sizes them small — ~262 rows against a configured 25,000 in production, for a
# 768-float vector plus full chunk text. Sub-slicing alone made `batch_size` an
# upper bound rather than a target, so 145 pages became 13,794 and ~9 minutes
# of fixed publish round-trip became ~14 hours.
#
# These assert pages are `batch_size`, not merely *at most* it — the weaker
# assertion is what let this ship.


def _server_batches(rows: int, per_batch: int) -> list[pa.RecordBatch]:
    """A stream shaped like the service's: many batches, all under batch_size."""
    return [
        pa.RecordBatch.from_pydict(
            {"id": [f"r{index}" for index in range(start, min(start + per_batch, rows))]}
        )
        for start in range(0, rows, per_batch)
    ]


def test_small_server_batches_are_coalesced_to_the_configured_page() -> None:
    """The #452 regression. 200 rows arriving 2 at a time must publish as four
    pages of 50, not a hundred pages of 2."""
    pages = list(_coalesced_batches(iter(_server_batches(200, 2)), [0], 50, PhaseTimings()))
    assert [page.num_rows for page in pages] == [50, 50, 50, 50]


def test_coalescing_preserves_every_row_in_order() -> None:
    """Repacking must not lose or reorder rows: the publish loop keys on them."""
    pages = list(_coalesced_batches(iter(_server_batches(97, 3)), [0], 25, PhaseTimings()))
    seen = [value for page in pages for value in page.column(0).to_pylist()]
    assert seen == [f"r{index}" for index in range(97)]
    assert [page.num_rows for page in pages] == [25, 25, 25, 22]


def test_an_oversized_server_batch_carries_its_remainder() -> None:
    """A remainder emitted short rather than carried would alternate full and
    stub pages whenever the server's size does not divide `batch_size`."""
    pages = list(_coalesced_batches(iter(_server_batches(120, 40)), [0], 25, PhaseTimings()))
    assert [page.num_rows for page in pages] == [25, 25, 25, 25, 20]


def test_a_server_batch_larger_than_the_page_is_split() -> None:
    pages = list(_coalesced_batches(iter(_server_batches(100, 100)), [0], 30, PhaseTimings()))
    assert [page.num_rows for page in pages] == [30, 30, 30, 10]


def test_an_empty_stream_yields_nothing() -> None:
    assert list(_coalesced_batches(iter([]), [0], 25, PhaseTimings())) == []


def test_coalescing_applies_the_projection() -> None:
    """The projection is positional against the session schema, which the
    service does not promise to return in the requested order (issue #441)."""
    batches = [
        pa.RecordBatch.from_pydict({"a": [1, 2], "b": ["x", "y"]}),
        pa.RecordBatch.from_pydict({"a": [3], "b": ["z"]}),
    ]
    pages = list(_coalesced_batches(iter(batches), [1], 3, PhaseTimings()))
    assert [page.schema.names for page in pages] == [["b"]]
    assert pages[0].column(0).to_pylist() == ["x", "y", "z"]


def test_a_snapshot_read_publishes_full_pages_end_to_end() -> None:
    """Through the adapter, not just the helper: the fake serves the payload's
    own chunking, so a table built from small batches reproduces the service's
    shape."""
    small = [
        pa.RecordBatch.from_pydict({"chunk_id": [f"c{index}", f"c{index + 1}"]})
        for index in range(0, 40, 2)
    ]
    payload = pa.Table.from_batches(small)
    assert len(payload.to_batches()) == 20, "the fixture must serve small batches"

    client = _FakeClient()
    client.tables["proj.ds.chunks"] = ["chunk_id"]
    client.table_meta["proj.ds.chunks"] = {"etag": "etag-1", "num_rows": 40}
    adapter = _adapter(client)
    adapter._bqstorage_client.payload = payload

    with adapter.table_snapshot(
        "chunks", columns=("chunk_id",), batch_size=10
    ) as snapshot:
        pages = [batch.num_rows for batch in snapshot]

    assert pages == [10, 10, 10, 10], (
        f"pages were {pages}; the Storage Read stream's own batch sizes are "
        "reaching the publish loop instead of the configured batch_size (#452)"
    )


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_ordered_snapshot_arrives_in_order() -> None:
    """Issue #749. Embed cuts its windows from this stream, and resume
    determinism rests on a one-stream Storage Read session returning a query's
    sorted destination table in the order it was written -- observed behaviour
    the Storage Read API does not document. The fake storage client replays
    whatever it is given, so only the real service can say whether the
    assumption holds. Both shapes embed uses are read: a projection, and
    `SELECT *`."""
    rng = random.Random(749)
    symbols = ["AAPL", "MSFT", "GOOG", "AMZN"]
    rows = [
        {
            "id": f"id{index:05d}",
            # Every 50th filing date is NULL: NULLS FIRST has to hold here too.
            "filing_date": (
                None
                if index % 50 == 0
                else date(2026, 1, 1) + timedelta(days=(index * 7) % 90)
            ),
            "symbol": symbols[index % len(symbols)],
        }
        for index in range(3000)
    ]
    rng.shuffle(rows)
    expected = sorted(
        rows,
        key=lambda row: (
            row["filing_date"] is not None,
            row["filing_date"] or date.min,
            row["symbol"],
            row["id"],
        ),
    )
    order_by = ("filing_date", "symbol", "id")

    cfg = parse_warehouse_config(
        {
            "type": "bigquery",
            "project": _BQ_PROJECT,
            "dataset": "stel_it_" + os.urandom(3).hex(),
        }
    )
    adapter = create_adapter(cfg)
    try:
        with adapter:
            adapter.materialize_full(
                "filings",
                pl.DataFrame(
                    rows,
                    schema={
                        "id": pl.String,
                        "filing_date": pl.Date,
                        "symbol": pl.String,
                    },
                ),
            )
            for columns in (("id", "filing_date", "symbol"), None):
                seen: list[str] = []
                with adapter.table_snapshot(
                    "filings", columns=columns, batch_size=400, order_by=order_by
                ) as snapshot:
                    for batch in snapshot:
                        frame = pl.from_arrow(batch)
                        assert isinstance(frame, pl.DataFrame)
                        seen.extend(frame["id"].to_list())
                assert seen == [row["id"] for row in expected], columns
    finally:
        assert isinstance(adapter, BigQueryAdapter)
        adapter._reset_storage_for_test()


def test_scoped_pending_dry_run_binds_bigquery_layout_types() -> None:
    """Issue #761: price one filtered query with the snapshot's bound parameters."""
    from stel.adapters.pending import pending_upstream

    client = _FakeClient()
    client.tables["proj.ds.chunks"] = [
        "context_id",
        "symbol",
        SimpleNamespace(name="filing_date", field_type="DATE", mode="NULLABLE"),
    ]
    client.tables[f"proj.ds.{STATE_TABLE}"] = _STATE_V2_SCHEMA
    client.query_results = [_FakeJob(total_bytes_processed=42)]
    adapter = _adapter(client)
    predicates = (
        ReadPredicate("filing_date", ReadPredicateOperator.GREATER_THAN_OR_EQUAL, "2026-03-01"),
        ReadPredicate("symbol", ReadPredicateOperator.IN, ("BBB", "CCC")),
    )
    summary = pending_upstream(
        adapter,
        PendingUpstreamRequest(
            scope=StateScope("embeddings"),
            upstream="chunks",
            key_column="context_id",
        ),
        predicates=predicates,
        dry_run=True,
    )
    assert summary.estimated_bytes == 42
    [(sql, config)] = client.queries
    assert config.dry_run
    assert "CAST(up." in sql and "SELECT *" not in sql
    assert "AND " + adapter.quote_ident("filing_date") + " >= ?" in sql
    assert "AND " + adapter.quote_ident("symbol") + " IN UNNEST(?)" in sql
    model, stage, target, day, symbols = config.query_parameters
    # CLI values reach the snapshot as strings. BigQuery coerces the date
    # parameter to the type of the column it is compared with.
    assert (day.type_, day.value) == ("STRING", "2026-03-01")
    assert (symbols.array_type, symbols.values) == ("STRING", ["BBB", "CCC"])
    assert [param.value for param in (model, stage, target)] == [
        "embeddings", "materialization", "warehouse-v1",
    ]


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_pending_upstream_counts_keys_without_state() -> None:
    """Issue #751, against a real dataset: the anti-join casts a numeric key to
    STRING, the dry run bills bytes, and neither statement names a wide column."""
    from datetime import date as date_type

    from stel.adapters import StateRecord, StateScope
    from stel.adapters.pending import pending_upstream

    cfg = parse_warehouse_config(
        {
            "type": "bigquery",
            "project": _BQ_PROJECT,
            "dataset": "stel_it_" + os.urandom(3).hex(),
        }
    )
    adapter = create_adapter(cfg)
    assert isinstance(adapter, BigQueryAdapter)
    try:
        with adapter:
            adapter.materialize_full(
                "chunks",
                pl.DataFrame(
                    {
                        "context_id": [1, 2, 3],
                        "filing_date": [
                            date_type(2026, 1, 1),
                            date_type(2026, 2, 1),
                            date_type(2026, 3, 1),
                        ],
                        "symbol": ["AAA", "BBB", "BBB"],
                    }
                ),
            )
            scope = StateScope("embeddings")
            adapter.upsert_state(
                scope, [StateRecord("1", "fp", "v1"), StateRecord("gone", "fp", "v1")]
            )
            request = PendingUpstreamRequest(
                scope=scope,
                upstream="chunks",
                key_column="context_id",
                partition_column="filing_date",
                cluster_column="symbol",
            )
            assert adapter.cast_to_text("x") == "CAST(x AS STRING)"
            new_sql, _, params = adapter._pending_upstream_sql(request, state_exists=True)
            assert (adapter.estimate_query_bytes(new_sql, params) or 0) >= 0

            summary = adapter.pending_upstream(request, dry_run=False)
            assert (summary.new_rows, summary.deleted_rows) == (2, 1)
            assert summary.partition_min == date_type(2026, 2, 1)
            assert summary.cluster_distinct == 1
            scoped = pending_upstream(
                adapter,
                PendingUpstreamRequest(
                    scope=scope,
                    upstream="chunks",
                    key_column="context_id",
                    partition_column="filing_date",
                ),
                predicates=(
                    ReadPredicate("filing_date", ReadPredicateOperator.GREATER_THAN, "2026-02-01"),
                ),
                dry_run=False,
            )
            assert (scoped.new_rows, scoped.deleted_rows) == (1, 0)
            assert scoped.partition_min == date_type(2026, 3, 1)
    finally:
        adapter._reset_storage_for_test()


def test_bigquery_spells_nan_detection_as_is_nan() -> None:
    """#890: `accepted_range` counts NaN as a violation on every warehouse, and
    BigQuery has no `isnan`."""
    assert object.__new__(BigQueryAdapter).is_nan_sql("x") == "IS_NAN(x)"


# ─── a dotted project id reaches the Storage Read path (issue #899) ────────


def _dotted_project_adapter(rows: dict[str, list[Any]]) -> BigQueryAdapter:
    """An adapter on a legacy domain-scoped project id, keyed in the fake client
    by the same `project.dataset.table` id the adapter builds."""
    table_id = "example.com:proj.ds.chunks"
    client = _FakeClient()
    client.tables[table_id] = list(rows)
    client.table_meta[table_id] = {"etag": "etag-1", "num_rows": 1}
    client.query_results = [
        _FakeJob(rows=[(datetime.now(UTC),)]),  # the snapshot clock
        _FakeJob(rows=[(0, 0)]),  # the key-domain aggregate
        _FakeJob(rows=[]),  # segment boundaries
    ]
    adapter = _adapter(client, project="example.com:proj")
    adapter._bqstorage_client.payload = pa.table(rows)
    return adapter


@pytest.mark.parametrize("kwargs", [{"columns": ["chunk_id"]}, {"key_column": "chunk_id"}])
def test_a_dotted_project_id_round_trips_to_the_storage_read_table(
    kwargs: dict[str, Any],
) -> None:
    """Issue #899: the unfiltered projected read and the segmented snapshot both
    split the table id back into parts, and a dot in the project id put the
    split in the wrong place (`projects/example/datasets/com:proj/...`)."""
    adapter = _dotted_project_adapter({"chunk_id": ["a"]})

    with adapter.table_snapshot("chunks", **kwargs) as snapshot:
        list(snapshot)

    assert adapter._bqstorage_client.sessions == [
        ("projects/example.com:proj/datasets/ds/tables/chunks", 1)
    ]


def test_incremental_first_load_types_an_all_null_column_as_string() -> None:
    """The first load creates the table, so an all-null column must be STRING
    rather than an inferred INT64 a later text value cannot fill (#907)."""
    client = _FakeClient()
    adapter = _adapter(client)
    df = pl.DataFrame({"id": ["a"], "note": [None]})
    assert df.schema["note"] == pl.Null
    adapter.materialize_incremental("docs", df, key_col="id")

    loaded = pl.read_parquet(io.BytesIO(client.loads[0][0]))
    assert loaded.schema["note"] == pl.String


def test_full_refresh_types_an_all_null_column_as_string() -> None:
    client = _FakeClient()
    adapter = _adapter(client)
    adapter.materialize_full("docs", pl.DataFrame({"id": ["a"], "note": [None]}))

    loaded = pl.read_parquet(io.BytesIO(client.loads[0][0]))
    assert loaded.schema["note"] == pl.String


def _schema_load_dtypes(client: _FakeClient) -> dict[str, Any]:
    """The Parquet schema of the zero-row ALLOW_FIELD_ADDITION load."""
    payload, _, _config = next(
        load for load in client.loads if load[2].schema_update_options
    )
    return dict(pl.read_parquet(io.BytesIO(payload)).schema)


def test_schema_update_load_keeps_existing_column_types_and_types_only_new_nulls() -> None:
    """The schema-only load carries existing columns too. Casting their null
    dtype to STRING advertised an existing INT64 column as STRING, which
    BigQuery rejects (#907 review)."""
    client = _FakeClient()
    client.tables["proj.ds.docs"] = [
        SimpleNamespace(name="id", field_type="STRING", mode="NULLABLE"),
        SimpleNamespace(name="amount", field_type="INT64", mode="NULLABLE"),
    ]
    adapter = _adapter(client)
    df = pl.DataFrame({"id": ["a"], "amount": [None], "fresh": [None]})
    adapter.materialize_incremental(
        "docs", df, key_col="id", on_schema_change="append_new_columns"
    )

    dtypes = _schema_load_dtypes(client)
    assert dtypes["amount"] != pl.String
    assert dtypes["fresh"] == pl.String


def test_replace_children_schema_update_keeps_existing_column_types() -> None:
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = [
        SimpleNamespace(name="parent_id", field_type="STRING", mode="NULLABLE"),
        SimpleNamespace(name="child_id", field_type="STRING", mode="NULLABLE"),
        SimpleNamespace(name="amount", field_type="INT64", mode="NULLABLE"),
    ]
    client.tables["proj.ds.stel_state"] = list(_STATE_V2_SCHEMA)
    adapter = _adapter(client)
    new_rows = pl.DataFrame(
        {"parent_id": ["p"], "child_id": ["c"], "amount": [None], "fresh": [None]}
    )
    adapter.replace_children(
        "chunks",
        parent_key="parent_id",
        parent_ids=["p"],
        child_key="child_id",
        new_rows=new_rows,
        state_scope=StateScope("m"),
        state_records=[StateRecord("p", "h", "v1")],
        on_schema_change="append_new_columns",
    )

    dtypes = _schema_load_dtypes(client)
    assert dtypes["amount"] != pl.String
    assert dtypes["fresh"] == pl.String


# ─── DataFrame loads compare column types (#921, ALE-916) ──────────────────


def _drift_target(client: _FakeClient, **types: str) -> None:
    client.tables["proj.ds.docs"] = _typed_fields(**types)


def _assert_nothing_written(client: _FakeClient) -> None:
    assert client.loads == []
    assert client.queries == []
    assert client.dropped == []


def test_incremental_dataframe_refuses_a_type_change_before_any_write() -> None:
    """A DataFrame batch is staged and MERGEd, so nothing else compared its
    types ahead of the write (#921). A float into an INT64 column is the pair
    the MERGE would fail on only after the staging load."""
    client = _FakeClient()
    _drift_target(client, document_id="STRING", amount="INT64")
    adapter = _adapter(client)
    batch = pl.DataFrame({"document_id": ["a"], "amount": [2.5]})

    with pytest.raises(
        AdapterError, match=r"type changes 'amount' \(target INT64, batch FLOAT64\)"
    ):
        adapter.materialize_incremental("docs", batch, key_col="document_id")
    _assert_nothing_written(client)


def test_incremental_dataframe_takes_a_lossless_widening_and_an_alias() -> None:
    """INT64 is INTEGER and an integer batch fits a FLOAT64 column, as on the
    SQL path and on DuckDB."""
    client = _FakeClient()
    _drift_target(client, document_id="STRING", amount="FLOAT", n="INTEGER")
    adapter = _adapter(client)
    batch = pl.DataFrame({"document_id": ["a"], "amount": [2], "n": [1]})

    adapter.materialize_incremental("docs", batch, key_col="document_id")
    assert len(client.loads) == 1


def test_incremental_dataframe_refuses_a_key_type_change_under_every_policy() -> None:
    client = _FakeClient()
    _drift_target(client, document_id="INT64", x="INT64")
    adapter = _adapter(client)
    batch = pl.DataFrame({"document_id": ["01"], "x": [1]})

    for policy in ("fail", "ignore", "append_new_columns"):
        with pytest.raises(AdapterError, match="Incremental key column 'document_id'"):
            adapter.materialize_incremental(
                "docs", batch, key_col="document_id", on_schema_change=policy
            )
    _assert_nothing_written(client)


def test_incremental_dataframe_ignore_policy_proceeds_past_a_non_key_type_change() -> None:
    client = _FakeClient()
    _drift_target(client, document_id="STRING", amount="INT64")
    adapter = _adapter(client)
    batch = pl.DataFrame({"document_id": ["a"], "amount": [2.5]})

    adapter.materialize_incremental(
        "docs", batch, key_col="document_id", on_schema_change="ignore"
    )
    assert len(client.loads) == 1


def test_incremental_dataframe_does_not_compare_all_null_or_nested_columns() -> None:
    """An all-null column carries no value to coerce, and a nested or repeated
    column is checked for shape by the load job, not by this comparison."""
    client = _FakeClient()
    client.tables["proj.ds.docs"] = [
        *_typed_fields(document_id="STRING", amount="INT64", tags="STRING"),
    ]
    client.tables["proj.ds.docs"][2].mode = "REPEATED"
    adapter = _adapter(client)
    batch = pl.DataFrame(
        {"document_id": ["a"], "amount": [None], "tags": [["x"]], "meta": [{"k": 1}]}
    )
    assert batch.schema["amount"] == pl.Null

    assert adapter._dataframe_type_drift(adapter._existing_table("docs"), batch) == []


def test_replace_children_refuses_a_type_change_before_any_write() -> None:
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = _typed_fields(
        parent_id="STRING", child_id="STRING", amount="INT64"
    )
    client.tables["proj.ds.stel_state"] = list(_STATE_V2_SCHEMA)
    adapter = _adapter(client)
    new_rows = pl.DataFrame({"parent_id": ["p"], "child_id": ["c"], "amount": ["many"]})

    with pytest.raises(AdapterError, match=r"type changes 'amount' \(target INT64, batch STRING\)"):
        adapter.replace_children(
            "chunks",
            parent_key="parent_id",
            parent_ids=["p"],
            child_key="child_id",
            new_rows=new_rows,
            state_scope=StateScope("m"),
            state_records=[StateRecord("p", "h", "v1")],
        )
    assert client.loads == []
    assert client.queries == []


def test_replace_children_refuses_a_child_key_type_change_under_ignore() -> None:
    client = _FakeClient()
    client.tables["proj.ds.chunks"] = _typed_fields(
        parent_id="STRING", child_id="INT64"
    )
    client.tables["proj.ds.stel_state"] = list(_STATE_V2_SCHEMA)
    adapter = _adapter(client)
    new_rows = pl.DataFrame({"parent_id": ["p"], "child_id": ["c"]})

    with pytest.raises(AdapterError, match="Incremental key column 'child_id'"):
        adapter.replace_children(
            "chunks",
            parent_key="parent_id",
            parent_ids=["p"],
            child_key="child_id",
            new_rows=new_rows,
            state_scope=StateScope("m"),
            state_records=[StateRecord("p", "h", "v1")],
            on_schema_change="ignore",
        )
    assert client.loads == []


def test_dataframe_drift_skips_dtypes_with_no_bigquery_type_and_checks_the_rest() -> None:
    """A duration or a decimal wider than NUMERIC has no BigQuery type and is
    left to the load; the comparison still runs on the other columns (#921)."""
    client = _FakeClient()
    _drift_target(client, document_id="STRING", amount="INT64", span="STRING")
    adapter = _adapter(client)
    batch = pl.DataFrame(
        {
            "document_id": ["a"],
            "amount": [2.5],
            "span": [timedelta(seconds=1)],
            "wide": pl.Series([1], dtype=pl.Decimal(38, 10)),
        }
    )

    drift = adapter._dataframe_type_drift(adapter._existing_table("docs"), batch)
    assert [d.column for d in drift] == ["amount"]


def test_dataframe_drift_does_not_swallow_an_unexpected_conversion_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported dtypes are checked for explicitly. An error from the type
    mapping itself is a defect, and must not read as permission to skip the
    drift check (#921, Codex review)."""
    import stel.adapters.bigquery as bigquery_module

    def broken(dtype: Any) -> str:
        raise ValueError("unexpected")

    monkeypatch.setattr(bigquery_module, "_bq_scalar_type", broken)
    client = _FakeClient()
    _drift_target(client, document_id="STRING", amount="INT64")
    adapter = _adapter(client)
    batch = pl.DataFrame({"document_id": ["a"], "amount": [2.5]})

    with pytest.raises(ValueError, match="unexpected"):
        adapter._dataframe_type_drift(adapter._existing_table("docs"), batch)


def _every_scalar() -> dict[str, tuple[pl.Series, str]]:
    """One value of every polars dtype `_bq_scalar_type` names, with the type a
    BigQuery table reports after a Parquet load created the column."""
    at = datetime(2026, 1, 1, 5)
    integers = (
        pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
    )
    return {
        "bool": (pl.Series([True]), "BOOLEAN"),
        **{f"i_{t}".lower(): (pl.Series([1], dtype=t), "INTEGER") for t in integers},
        "f32": (pl.Series([1.5], dtype=pl.Float32), "FLOAT"),
        "f64": (pl.Series([1.5], dtype=pl.Float64), "FLOAT"),
        "string": (pl.Series(["x"]), "STRING"),
        "categorical": (pl.Series(["x"], dtype=pl.Categorical), "STRING"),
        "enum": (pl.Series(["x"], dtype=pl.Enum(["x"])), "STRING"),
        "binary": (pl.Series([b"x"]), "BYTES"),
        "decimal": (pl.Series(["1.25"]).cast(pl.Decimal(38, 9)), "NUMERIC"),
        "date": (pl.Series([at.date()]), "DATE"),
        "time": (pl.Series([at.time()]), "INTEGER"),
        "naive_ms": (pl.Series([at], dtype=pl.Datetime("ms")), "TIMESTAMP"),
        "naive_us": (pl.Series([at], dtype=pl.Datetime("us")), "TIMESTAMP"),
        "naive_ns": (pl.Series([at], dtype=pl.Datetime("ns")), "INTEGER"),
        "utc_ms": (_utc_series(at, "ms"), "TIMESTAMP"),
        "utc_us": (_utc_series(at, "us"), "TIMESTAMP"),
        "utc_ns": (_utc_series(at, "ns"), "INTEGER"),
    }


def _utc_series(at: datetime, unit: Literal["ms", "us", "ns"]) -> pl.Series:
    return pl.Series([at.replace(tzinfo=UTC)], dtype=pl.Datetime(unit, "UTC"))


def test_a_batch_matches_the_table_its_own_first_load_created() -> None:
    """Issue #1121: the type map said DATETIME and TIME where a load creates
    TIMESTAMP and INTEGER, so the second load of the same data was refused. The
    live test below is what keeps these expected types true."""
    scalars = _every_scalar()
    client = _FakeClient()
    _drift_target(client, **{name: created for name, (_, created) in scalars.items()})
    adapter = _adapter(client)
    batch = pl.DataFrame({name: series for name, (series, _) in scalars.items()})

    assert adapter._dataframe_type_drift(adapter._existing_table("docs"), batch) == []


def test_a_datetime_batch_is_refused_by_a_datetime_column() -> None:
    """The load stages a TIMESTAMP, which BigQuery will not write to a DATETIME
    column, so say so before the staging load rather than after it (#1121)."""
    client = _FakeClient()
    _drift_target(client, at="DATETIME")
    adapter = _adapter(client)
    batch = pl.DataFrame({"at": [datetime(2026, 1, 1)]})

    [drift] = adapter._dataframe_type_drift(adapter._existing_table("docs"), batch)
    assert drift.column == "at"


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_every_scalar_type_loads_twice() -> None:
    """Issue #1121, against real BigQuery: each type is the one the map names,
    and the second load of the same columns merges."""
    scalars = _every_scalar()
    cfg = parse_warehouse_config(
        {
            "type": "bigquery",
            "project": _BQ_PROJECT,
            "dataset": "stel_it_" + os.urandom(3).hex(),
        }
    )
    adapter = create_adapter(cfg)
    assert isinstance(adapter, BigQueryAdapter)
    columns = {name: series for name, (series, _) in scalars.items()}
    try:
        with adapter:
            for key in ("a", "b"):
                adapter.materialize_incremental(
                    "docs", pl.DataFrame({"id": [key], **columns}), key_col="id"
                )
            table = adapter._existing_table("docs")
            assert table is not None
            created = {f.name: f.field_type for f in table.schema if f.name != "id"}
            assert created == {name: kind for name, (_, kind) in scalars.items()}
            assert adapter.rows(
                f"SELECT COUNT(*) FROM {adapter.table_ref('docs')}"
            ) == [(2,)]
    finally:
        adapter._reset_storage_for_test()


@pytest.mark.skipif(
    not _BQ_PROJECT, reason="set STEL_BQ_TEST_PROJECT to run BigQuery integration"
)
def test_integration_dataframe_type_drift_is_refused_before_any_write() -> None:
    """#921 against real BigQuery: the polars-to-BigQuery type map agrees with
    the types a Parquet load actually creates, so a drift is refused before the
    staging load, and a lossless widening still merges."""
    cfg = parse_warehouse_config(
        {
            "type": "bigquery",
            "project": _BQ_PROJECT,
            "dataset": "stel_it_" + os.urandom(3).hex(),
        }
    )
    adapter = create_adapter(cfg)
    assert isinstance(adapter, BigQueryAdapter)
    try:
        with adapter:
            first = pl.DataFrame(
                {
                    "document_id": ["a"],
                    "n": [1],
                    "f": [1.5],
                    "d": [date(2026, 1, 1)],
                    "ts": [datetime(2026, 1, 1)],
                    "s": ["x"],
                }
            )
            adapter.materialize_incremental("docs", first, key_col="document_id")
            # The map must name what BigQuery really created, or every later
            # batch would read as drift.
            adapter.materialize_incremental("docs", first, key_col="document_id")

            before = adapter.rows(
                f"SELECT document_id, n, f FROM {adapter.table_ref('docs')}"
            )
            tables_before = adapter.list_tables()
            for column, value in (("n", 2.5), ("f", "text"), ("s", 3)):
                bad = first.with_columns(pl.lit(value).alias(column))
                with pytest.raises(AdapterError, match=f"type changes '{column}'"):
                    adapter.materialize_incremental("docs", bad, key_col="document_id")
            assert adapter.rows(
                f"SELECT document_id, n, f FROM {adapter.table_ref('docs')}"
            ) == before
            assert adapter.list_tables() == tables_before  # no staging table left

            # An integer batch into the FLOAT64 column is a widening.
            adapter.materialize_incremental(
                "docs",
                first.with_columns(pl.lit(7).alias("f")),
                key_col="document_id",
            )
            assert adapter.rows(
                f"SELECT f FROM {adapter.table_ref('docs')}"
            ) == [(7.0,)]
    finally:
        adapter._reset_storage_for_test()


def _share_row(session_facts: str | None = None) -> LandingRow:
    at = datetime(2026, 12, 24, 9, 0, tzinfo=UTC)
    return LandingRow(
        share_id="s", kind="document", owner_subject="ana", owner_verified_by="operator",
        origin_id="a" * 32, origin_locator=None, title="t", body="b", submitted_content_hash="h",
        content_hash="h", access_groups=("eng", "platform"), policy_ref="org:notes",
        policy_version="v", source_context_ids=None, prepared_at=at, accepted_at=at,
        accepted_by="operator-1", session_facts=session_facts,
    )


def _landing_adapter(client: _FakeClient) -> BigQueryAdapter:
    """The fake has no Arrow result, which is how a table's columns are read."""
    adapter = _adapter(client)

    def columns(table: str) -> pl.DataFrame:
        fields = client.tables[f"proj.ds.{table}"]
        return pl.DataFrame(schema={field.name: pl.String for field in fields})

    adapter.read_table_schema = columns  # ty: ignore[invalid-assignment]
    return adapter


@pytest.mark.parametrize("exists", [False, True])
def test_a_landed_share_is_sent_with_access_groups_as_an_array(exists: bool) -> None:
    """Not run against BigQuery. What is pinned is what it is sent: a Parquet
    list, with the list inference that makes it an ARRAY (issue #226), and no
    type-drift refusal against a table that already has the ARRAY."""
    client = _FakeClient()
    if exists:
        repeated = ("access_groups", "source_context_ids")
        client.tables[f"proj.ds.{LANDING_RELATION}"] = [
            SimpleNamespace(
                name=name,
                field_type="TIMESTAMP" if name.endswith("_at") else "STRING",
                mode="REPEATED" if name in repeated else "NULLABLE",
            )
            for name in landing_schema()
        ]

    land(_landing_adapter(client), _share_row())

    payload, table, job_config = client.loads[0]
    assert LANDING_RELATION in table
    assert job_config.parquet_options.enable_list_inference is True
    frame = pl.read_parquet(io.BytesIO(payload))
    assert frame.schema["access_groups"] == pl.List(pl.String)
    assert frame.schema["source_context_ids"] == pl.List(pl.String)
    assert frame["access_groups"].to_list() == [["eng", "platform"]]
    merged = [sql for sql, _ in client.queries if "MERGE" in sql]
    assert bool(merged) is exists


@pytest.mark.parametrize("stated", [None, '{"repositories":null,"workflows":[]}'])
def test_a_landing_table_from_an_earlier_stel_gains_the_facts_when_one_has_them(
    stated: str | None,
) -> None:
    """Issue #1137. Not run against BigQuery: what is pinned is what it is sent."""
    client = _FakeClient()
    client.tables[f"proj.ds.{LANDING_RELATION}"] = [
        SimpleNamespace(
            name=name,
            field_type="TIMESTAMP" if name.endswith("_at") else "STRING",
            mode="REPEATED" if name in ("access_groups", "source_context_ids") else "NULLABLE",
        )
        for name in landing_schema()
        if name != "session_facts"
    ]

    land(_landing_adapter(client), _share_row(stated))

    frame = pl.read_parquet(io.BytesIO(client.loads[0][0]))
    assert ("session_facts" in frame.columns) is (stated is not None)
    (merge,) = [sql for sql, _ in client.queries if "MERGE" in sql]
    assert ("session_facts" in merge) is (stated is not None)


# --- a column that is empty in every row (issue #1134) -------------------------
# It has no type of its own. A Parquet load makes it INT64, and BigQuery does not
# assign that to a STRING column. The live tests are the ones that know what
# BigQuery accepts; the others pin what stel sends it.


def _typed_field(name: str, kind: str, mode: str = "NULLABLE", *parts: Any) -> Any:
    return SimpleNamespace(name=name, field_type=kind, mode=mode, fields=parts)


_TYPED_TARGET = [
    _typed_field("doc", "STRING"),
    _typed_field("id", "STRING"),
    _typed_field("text", "STRING"),
    _typed_field("count", "INTEGER"),
    _typed_field("score", "FLOAT"),
    _typed_field("price", "NUMERIC"),
    _typed_field("flag", "BOOLEAN"),
    _typed_field("raw", "BYTES"),
    _typed_field("day", "DATE"),
    _typed_field("at", "TIMESTAMP"),
    _typed_field("tags", "STRING", "REPEATED"),
    _typed_field(
        "span", "RECORD", "NULLABLE",
        _typed_field("label", "STRING"), _typed_field("start", "INTEGER"),
    ),
]
_EMPTY = [field.name for field in _TYPED_TARGET[2:]]
_SPAN = pl.Struct({"label": pl.String, "start": pl.Int64})
_SENT = {
    "text": pl.String, "count": pl.Int64, "score": pl.Float64, "price": pl.Decimal(38, 9),
    "flag": pl.Boolean, "raw": pl.Binary, "day": pl.Date, "at": pl.Datetime("us", "UTC"),
    "tags": pl.List(pl.String), "span": _SPAN,
}


def _empty(names: Iterable[str]) -> dict[str, list[None]]:
    return {name: [None] for name in names}


def _typed_client() -> _FakeClient:
    client = _FakeClient()
    client.tables["proj.ds.docs"] = list(_TYPED_TARGET)
    client.tables["proj.ds.stel_state"] = list(_STATE_V2_SCHEMA)
    return client


def _merge_batch(adapter: Any, batch: pl.DataFrame, *, on_schema_change: str = "fail") -> None:
    adapter.materialize_incremental(
        "docs", batch, key_col="id", on_schema_change=on_schema_change
    )


def _replace_batch(adapter: Any, batch: pl.DataFrame, *, on_schema_change: str = "fail") -> None:
    adapter.replace_children(
        "docs",
        parent_key="doc",
        parent_ids=batch["doc"].to_list(),
        child_key="id",
        new_rows=batch,
        state_scope=StateScope("m"),
        state_records=[StateRecord(key, "h", "v1") for key in batch["doc"].to_list()],
        on_schema_change=on_schema_change,
    )


_BOTH_WRITES = pytest.mark.parametrize("write", [_merge_batch, _replace_batch])


def _loaded(load: tuple[bytes, str, Any]) -> dict[str, pl.DataType]:
    return dict(pl.read_parquet(io.BytesIO(load[0])).schema)


@_BOTH_WRITES
def test_an_empty_column_is_staged_with_the_type_of_its_target(write: Any) -> None:
    client = _typed_client()
    batch = pl.DataFrame({"doc": ["d"], "id": ["a"], **_empty(_EMPTY)})
    assert batch.schema["text"] == pl.Null

    write(_adapter(client), batch)

    [staging] = client.loads
    loaded = _loaded(staging)
    assert {name: loaded[name] for name in _EMPTY} == _SENT


@_BOTH_WRITES
def test_an_empty_list_and_an_empty_part_are_typed_too(write: Any) -> None:
    client = _typed_client()
    batch = pl.DataFrame(
        {"doc": ["d"], "id": ["a"], "tags": [[]], "span": [{"label": None, "start": 3}]}
    )
    assert batch.schema["tags"] == pl.List(pl.Null)

    write(_adapter(client), batch, on_schema_change="append_new_columns")

    loaded = _loaded(client.loads[0])
    assert (loaded["tags"], loaded["span"]) == (pl.List(pl.String), _SPAN)


@_BOTH_WRITES
def test_an_added_column_is_a_string_and_the_others_keep_their_types(write: Any) -> None:
    """Advertising an existing INT64 column as STRING is refused (#907 review)."""
    client = _typed_client()
    batch = pl.DataFrame({"doc": ["d"], "id": ["a"], "count": [None], "fresh": [None]})

    write(_adapter(client), batch, on_schema_change="append_new_columns")

    schema_update, staging = client.loads
    assert schema_update[2].schema_update_options
    for load in (schema_update, staging):
        loaded = _loaded(load)
        assert (loaded["count"], loaded["fresh"]) == (pl.Int64, pl.String)


@pytest.fixture
def live() -> Iterator[BigQueryAdapter]:
    if not _BQ_PROJECT:
        pytest.skip("set STEL_BQ_TEST_PROJECT to run BigQuery integration")
    adapter = create_adapter(
        parse_warehouse_config(
            {
                "type": "bigquery",
                "project": _BQ_PROJECT,
                "dataset": "stel_it_" + os.urandom(3).hex(),
            }
        )
    )
    assert isinstance(adapter, BigQueryAdapter)
    try:
        with adapter:
            yield adapter
    finally:
        adapter._reset_storage_for_test()


def _full_row(key: str) -> dict[str, Any]:
    """One value of every type a stel load creates."""
    scalars = {name: series for name, (series, _) in _every_scalar().items()}
    return {
        "doc": [key], "id": [key], **scalars,
        "tags": [["x"]], "span": [{"label": "x", "start": 1}],
    }


def _types(adapter: BigQueryAdapter) -> dict[str, tuple[str, str]]:
    table = adapter._existing_table("docs")
    assert table is not None
    return {field.name: (field.field_type, field.mode) for field in table.schema}


@_BOTH_WRITES
def test_integration_an_empty_batch_merges_into_every_type(
    live: BigQueryAdapter, write: Any
) -> None:
    row = _full_row("a")
    empty = [name for name in row if name not in ("doc", "id")]
    write(live, pl.DataFrame(row))
    created = _types(live)

    write(live, pl.DataFrame({"doc": ["b"], "id": ["b"], **_empty(empty)}))
    # An update as well as an insert, and an added column.
    write(
        live,
        pl.DataFrame({"doc": ["a"], "id": ["a"], **_empty([*empty, "fresh"])}),
        on_schema_change="append_new_columns",
    )

    assert _types(live) == {**created, "fresh": ("STRING", "NULLABLE")}
    held = " OR ".join(
        f"ARRAY_LENGTH(`{name}`) > 0" if name == "tags" else f"`{name}` IS NOT NULL"
        for name in empty
    )
    ref = live.table_ref("docs")
    assert live.rows(f"SELECT id, {held} FROM {ref} ORDER BY id") == [("a", False), ("b", False)]


def test_integration_a_chunk_can_be_empty_where_the_first_was_not(
    live: BigQueryAdapter,
) -> None:
    row = _full_row("a")
    empty = [name for name in row if name not in ("doc", "id")]
    chunks = [
        pl.DataFrame(row),
        pl.DataFrame({"doc": ["b"], "id": ["b"], **_empty(empty)}),
    ]
    assert live.materialize_full_chunks("docs", iter(chunks)) == 2
    ref = live.table_ref("docs")
    assert live.rows(f"SELECT id, string FROM {ref} ORDER BY id") == [("a", "x"), ("b", None)]


def test_integration_a_table_created_empty_takes_text_and_a_list_of_text(
    live: BigQueryAdapter,
) -> None:
    for key, text, tags in (("a", None, []), ("b", "x", ["y"])):
        live.replace_children(
            "docs",
            parent_key="doc",
            parent_ids=[key],
            child_key="id",
            new_rows=pl.DataFrame({"doc": [key], "id": [key], "text": [text], "tags": [tags]}),
            state_scope=StateScope("m"),
            state_records=[StateRecord(key, "h", "v1")],
        )
    assert _types(live)["tags"] == ("STRING", "REPEATED")
    ref = live.table_ref("docs")
    assert live.rows(f"SELECT text, tags FROM {ref} ORDER BY id") == [(None, []), ("x", ["y"])]
