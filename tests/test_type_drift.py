"""Type drift between a batch and its incremental target (issue #842, ALE-859).

`plan_schema_change` compared column names only, and DuckDB's `INSERT ... BY
NAME` coerces, so a batch whose `amount` moved from integers to floats stored
`2.5` as `2` with no error. These tests pin the refusal, the policy that keeps
the target's type, the key rule, and the equivalences that must not be
reported as drift."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from stel.adapters.base import (
    AdapterError,
    StateRecord,
    StateScope,
    TypeDrift,
    plan_schema_change,
)
from stel.adapters.bigquery import bigquery_types_compatible
from stel.adapters.duckdb import DuckDBAdapter, DuckDBWarehouseConfig, duckdb_types_compatible


@pytest.fixture
def adapter(tmp_path: Path):
    config = DuckDBWarehouseConfig(path=tmp_path / "w.duckdb", schema_name="main")
    with DuckDBAdapter(config) as duck:
        yield duck


def _rows(adapter: DuckDBAdapter, sql: str) -> list[tuple[Any, ...]]:
    return adapter.connection.execute(sql).fetchall()


def _seed_amount(adapter: DuckDBAdapter) -> None:
    adapter.materialize_incremental(
        "t", pl.DataFrame({"id": ["a"], "amount": [3]}), key_col="id"
    )


# ── values ───────────────────────────────────────────────────────────────────


def test_float_batch_into_integer_column_is_refused_before_mutation(adapter) -> None:
    _seed_amount(adapter)
    with pytest.raises(AdapterError, match=r"'amount' \(target BIGINT, batch DOUBLE\)"):
        adapter.materialize_incremental(
            "t",
            pl.DataFrame({"id": ["a", "b"], "amount": [2.5, 1.5]}),
            key_col="id",
            on_schema_change="fail",
        )
    assert _rows(adapter, "SELECT id, amount FROM main.t") == [("a", 3)]


@pytest.mark.parametrize("policy", ["ignore", "append_new_columns"])
def test_other_policies_keep_the_target_type_and_coerce(adapter, policy: str) -> None:
    _seed_amount(adapter)
    adapter.materialize_incremental(
        "t",
        pl.DataFrame({"id": ["b"], "amount": [2.5]}),
        key_col="id",
        on_schema_change=policy,
    )
    types = adapter._relation_types("main.t")
    assert types["amount"] == "BIGINT"
    assert _rows(adapter, "SELECT amount FROM main.t WHERE id = 'b'") == [(2,)]


def test_integer_batch_into_float_column_is_not_drift(adapter) -> None:
    adapter.materialize_incremental(
        "t", pl.DataFrame({"id": ["a"], "amount": [2.5]}), key_col="id"
    )
    adapter.materialize_incremental(
        "t", pl.DataFrame({"id": ["b"], "amount": [3]}), key_col="id"
    )
    assert _rows(adapter, "SELECT amount FROM main.t ORDER BY id") == [(2.5,), (3.0,)]


def test_timestamp_precision_variants_are_not_drift(adapter) -> None:
    ts = datetime(2026, 1, 1)
    adapter.materialize_incremental(
        "t", pl.DataFrame({"id": ["a"], "at": [ts]}), key_col="id"
    )
    ns = pl.DataFrame({"id": ["b"], "at": [ts]}).with_columns(
        pl.col("at").cast(pl.Datetime("ns"))
    )
    adapter.materialize_incremental("t", ns, key_col="id")
    assert len(_rows(adapter, "SELECT * FROM main.t")) == 2


def test_timestamp_batch_into_date_column_is_refused(adapter) -> None:
    adapter.materialize_incremental(
        "t", pl.DataFrame({"id": ["a"], "d": [date(2026, 1, 1)]}), key_col="id"
    )
    with pytest.raises(AdapterError, match="'d' "):
        adapter.materialize_incremental(
            "t",
            pl.DataFrame({"id": ["b"], "d": [datetime(2026, 1, 1, 13)]}),
            key_col="id",
        )


def test_integer_batch_into_boolean_column_is_refused(adapter) -> None:
    adapter.materialize_incremental(
        "t", pl.DataFrame({"id": ["a"], "ok": [True]}), key_col="id"
    )
    with pytest.raises(AdapterError, match="BOOLEAN"):
        adapter.materialize_incremental(
            "t", pl.DataFrame({"id": ["b"], "ok": [7]}), key_col="id"
        )


# ── all-null batches ─────────────────────────────────────────────────────────


def test_all_null_batch_into_typed_column_is_not_drift(adapter) -> None:
    _seed_amount(adapter)
    adapter.materialize_incremental(
        "t", pl.DataFrame({"id": ["b"], "amount": [None]}), key_col="id"
    )
    assert _rows(adapter, "SELECT amount FROM main.t ORDER BY id") == [(3,), (None,)]


# ── keys ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("policy", ["fail", "ignore", "append_new_columns"])
def test_sql_incremental_key_type_change_is_refused_under_every_policy(
    adapter, policy: str
) -> None:
    """A key edited from text to integer without --full-refresh: the delete
    matched `'01'` against `1`, so a one-row batch deleted a row it did not name
    and a validated batch left duplicates."""
    adapter.connection.execute(
        "CREATE TABLE main.t AS SELECT * FROM (VALUES ('01', 'a'), ('1', 'b')) AS x(id, v)"
    )
    with pytest.raises(AdapterError, match=r"key column 'id'.*VARCHAR.*INTEGER"):
        adapter.materialize_sql_incremental(
            "t",
            "SELECT * FROM (VALUES (1, 'z')) AS x(id, v)",
            unique_key="id",
            on_schema_change=policy,
        )
    assert sorted(_rows(adapter, "SELECT * FROM main.t")) == [("01", "a"), ("1", "b")]


@pytest.mark.parametrize("policy", ["fail", "ignore"])
def test_dataframe_incremental_key_type_change_is_refused(adapter, policy: str) -> None:
    adapter.materialize_incremental(
        "t", pl.DataFrame({"id": ["01"], "v": ["a"]}), key_col="id"
    )
    with pytest.raises(AdapterError, match="key column 'id'"):
        adapter.materialize_incremental(
            "t",
            pl.DataFrame({"id": [1], "v": ["z"]}),
            key_col="id",
            on_schema_change=policy,
        )
    assert _rows(adapter, "SELECT * FROM main.t") == [("01", "a")]


def test_sql_incremental_non_key_type_change_follows_policy(adapter) -> None:
    adapter.connection.execute(
        "CREATE TABLE main.t AS SELECT * FROM (VALUES (1, 3)) AS x(id, amount)"
    )
    with pytest.raises(AdapterError, match="type changes 'amount'"):
        adapter.materialize_sql_incremental(
            "t",
            "SELECT * FROM (VALUES (2, 2.5::DOUBLE)) AS x(id, amount)",
            unique_key="id",
        )


# ── the hook and the dialect comparisons ─────────────────────────────────────


def test_plan_schema_change_reports_type_drift_with_both_types() -> None:
    drift = [TypeDrift("amount", "BIGINT", "DOUBLE")]
    with pytest.raises(AdapterError, match=r"target BIGINT, batch DOUBLE"):
        plan_schema_change(
            ["id", "amount"], ["id", "amount"], "fail", "t", type_drift=drift, key_col="id"
        )
    plan = plan_schema_change(
        ["id", "amount"], ["id", "amount"], "ignore", "t", type_drift=drift, key_col="id"
    )
    assert plan.columns_to_load == ["id", "amount"]


@pytest.mark.parametrize(
    ("staged", "existing"),
    [
        ("VARCHAR", "VARCHAR(10)"),
        ("VARCHAR", "TEXT"),
        ("TIMESTAMP", "TIMESTAMP_NS"),
        ("INTEGER", "BIGINT"),
        ("BIGINT", "DOUBLE"),
        ("DECIMAL(18,3)", "DECIMAL(10,2)"),
        ("DATE", "TIMESTAMP"),
    ],
)
def test_duckdb_equivalent_or_widening_types_are_compatible(
    staged: str, existing: str
) -> None:
    assert duckdb_types_compatible(staged, existing)


@pytest.mark.parametrize(
    ("staged", "existing"),
    [
        ("DOUBLE", "BIGINT"),
        ("TIMESTAMP", "DATE"),
        ("BIGINT", "BOOLEAN"),
        ("VARCHAR", "BIGINT"),
        ("TIMESTAMP", "TIMESTAMP WITH TIME ZONE"),
    ],
)
def test_duckdb_lossy_or_semantic_changes_are_drift(staged: str, existing: str) -> None:
    assert not duckdb_types_compatible(staged, existing)


def test_bigquery_aliases_are_compatible_and_lossy_changes_are_not() -> None:
    assert bigquery_types_compatible("INT64", "INTEGER")
    assert bigquery_types_compatible("BOOL", "BOOLEAN")
    assert bigquery_types_compatible("INTEGER", "FLOAT")
    assert not bigquery_types_compatible("FLOAT", "INTEGER")
    assert not bigquery_types_compatible("STRING", "INTEGER")


def test_a_null_typed_target_column_takes_any_batch(adapter) -> None:
    """DuckDB 2 types an all-null first column NULL, not INTEGER."""
    assert duckdb_types_compatible("VARCHAR", "NULL")
    assert duckdb_types_compatible("NULL", "BIGINT")


def test_sql_incremental_untyped_null_column_is_not_drift(adapter) -> None:
    adapter.connection.execute(
        "CREATE TABLE main.t AS SELECT * FROM (VALUES (1, 'a')) AS x(id, value)"
    )
    adapter.materialize_sql_incremental(
        "t", "SELECT 2 AS id, NULL AS value", unique_key="id"
    )
    assert _rows(adapter, "SELECT * FROM main.t ORDER BY id") == [(1, "a"), (2, None)]


def test_type_names_in_errors_carry_no_enum_labels(adapter) -> None:
    sentinel = "PRIVATE_DOC_SENTINEL"
    adapter.connection.execute(f"CREATE TYPE main.kind AS ENUM ('{sentinel}')")
    adapter.connection.execute(
        f"CREATE TABLE main.t AS SELECT 'a' AS id, '{sentinel}'::main.kind AS k"
    )
    adapter.connection.execute(
        f"CREATE TABLE main.u AS SELECT '{sentinel}'::main.kind AS id"
    )
    with pytest.raises(AdapterError) as value_error:
        adapter.materialize_incremental(
            "t",
            pl.DataFrame({"id": ["b"], "k": [5]}),
            key_col="id",
            on_schema_change="fail",
        )
    with pytest.raises(AdapterError) as key_error:
        adapter.materialize_incremental(
            "u", pl.DataFrame({"id": [5]}), key_col="id"
        )
    assert "'k'" in str(value_error.value)
    assert "key column 'id'" in str(key_error.value)
    for error in (value_error, key_error):
        assert sentinel not in str(error.value)


# ── an all-null first batch (issue #907, ALE-917) ────────────────────────────


def test_all_null_first_batch_creates_a_string_column_a_later_text_batch_fills(
    adapter: DuckDBAdapter,
) -> None:
    """An all-null column was created INTEGER, so the first real text value
    failed to convert and needed `--full-refresh` or `ignore` (issue #907)."""
    adapter.materialize_incremental(
        "t", pl.DataFrame({"id": ["a"], "note": [None]}), key_col="id"
    )
    assert adapter.connection.execute("DESCRIBE main.t").fetchall()[1][1] == "VARCHAR"

    adapter.materialize_incremental(
        "t", pl.DataFrame({"id": ["b"], "note": ["hello"]}), key_col="id"
    )

    assert _rows(adapter, "SELECT id, note FROM main.t ORDER BY id") == [
        ("a", None),
        ("b", "hello"),
    ]


def test_numeric_batch_fills_a_column_created_from_an_all_null_batch(
    adapter: DuckDBAdapter,
) -> None:
    """The text fallback must not block the first real scalar: a numeric batch
    into the VARCHAR column was refused as VARCHAR-versus-BIGINT drift."""
    adapter.materialize_incremental(
        "t", pl.DataFrame({"id": ["a"], "amount": [None]}), key_col="id"
    )
    adapter.materialize_incremental(
        "t", pl.DataFrame({"id": ["b"], "amount": [3]}), key_col="id"
    )
    assert _rows(adapter, "SELECT id, amount FROM main.t ORDER BY id") == [
        ("a", None),
        ("b", "3"),
    ]


def test_integer_key_into_a_text_key_column_is_still_refused(
    adapter: DuckDBAdapter,
) -> None:
    adapter.materialize_incremental(
        "t", pl.DataFrame({"id": ["01"], "v": ["x"]}), key_col="id"
    )
    with pytest.raises(AdapterError, match=r"key column 'id'"):
        adapter.materialize_incremental(
            "t", pl.DataFrame({"id": [1], "v": ["y"]}), key_col="id"
        )


def test_numeric_chunk_after_an_all_null_first_chunk_fills_the_text_column(
    adapter: DuckDBAdapter,
) -> None:
    adapter.materialize_full_chunks(
        "t",
        iter(
            [
                pl.DataFrame({"id": ["a"], "amount": [None]}),
                pl.DataFrame({"id": ["b"], "amount": [3]}),
            ]
        ),
    )
    assert _rows(adapter, "SELECT id, amount FROM main.t ORDER BY id") == [
        ("a", None),
        ("b", "3"),
    ]


# ── a list or struct field that is empty in every row (issue #1140) ──────────
# DuckDB types `[]` as INTEGER[], which no text column takes and no text fits.


def _replace(adapter: DuckDBAdapter, batch: pl.DataFrame) -> None:
    adapter.replace_children(
        "t",
        parent_key="id",
        parent_ids=batch["id"].to_list(),
        child_key="id",
        new_rows=batch,
        state_scope=StateScope("m"),
        state_records=[StateRecord(key, "h", "v1") for key in batch["id"].to_list()],
    )


def _merge(adapter: DuckDBAdapter, batch: pl.DataFrame) -> None:
    adapter.materialize_incremental("t", batch, key_col="id")


def _append(adapter: DuckDBAdapter, batch: pl.DataFrame) -> None:
    adapter.append_rows("t", batch)


_EMPTY_AND_FILLED = pytest.mark.parametrize(
    ("empty", "filled", "column_type"),
    [
        ([], ["x"], "VARCHAR[]"),
        ({"a": None, "b": 1}, {"a": "x", "b": 1}, "STRUCT(a VARCHAR, b BIGINT)"),
        ([{"a": None}], [{"a": "x"}], "STRUCT(a VARCHAR)[]"),
        ([[]], [["x"]], "VARCHAR[][]"),
    ],
)


@pytest.mark.parametrize("write", [_merge, _replace, _append])
@pytest.mark.parametrize("empty_first", [True, False])
@_EMPTY_AND_FILLED
def test_an_empty_list_or_struct_field_fits_before_and_after_text(
    adapter: DuckDBAdapter,
    write: Any,
    empty_first: bool,
    empty: Any,
    filled: Any,
    column_type: str,
) -> None:
    first, second = (empty, filled) if empty_first else (filled, empty)
    write(adapter, pl.DataFrame({"id": ["a"], "v": [first]}))
    write(adapter, pl.DataFrame({"id": ["b"], "v": [second]}))

    assert dict(_rows(adapter, "SELECT id, v FROM main.t")) == {"a": first, "b": second}
    assert _rows(adapter, "DESCRIBE main.t")[1][1] == column_type


@_EMPTY_AND_FILLED
def test_a_later_chunk_can_be_empty_or_filled(
    adapter: DuckDBAdapter, empty: Any, filled: Any, column_type: str
) -> None:
    values = [empty, filled, empty]
    chunks = (pl.DataFrame({"id": [str(n)], "v": [v]}) for n, v in enumerate(values))
    adapter.materialize_full_chunks("t", chunks)

    assert _rows(adapter, "SELECT v FROM main.t ORDER BY id") == [(v,) for v in values]
    assert _rows(adapter, "DESCRIBE main.t")[1][1] == column_type


@pytest.mark.parametrize(
    "element",
    [
        "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "UTINYINT", "USMALLINT", "UINTEGER",
        "UBIGINT", "FLOAT", "DOUBLE", "BOOLEAN", "VARCHAR", "BLOB", "DATE", "TIME_NS",
        "TIMESTAMP_MS", "TIMESTAMP", "TIMESTAMP_NS", "TIMESTAMPTZ", "DECIMAL(18,3)", "INTERVAL",
        "BIGINT[3]", "BIGINT[]", "STRUCT(a DATE, b VARCHAR[])",
    ],
)
def test_an_empty_list_fits_a_list_of_any_type_stel_writes(
    adapter: DuckDBAdapter, element: str
) -> None:
    adapter.connection.execute(f"CREATE TABLE main.t (id VARCHAR, v {element}[])")
    _merge(adapter, pl.DataFrame({"id": ["a"], "v": [[]]}))

    assert _rows(adapter, "SELECT id, len(v) FROM main.t") == [("a", 0)]


@pytest.mark.parametrize("element", ["JSON", "UUID", "HUGEINT", "MAP(VARCHAR, INTEGER)"])
def test_an_empty_list_is_refused_by_a_type_stel_does_not_write(
    adapter: DuckDBAdapter, element: str
) -> None:
    """Refused as before, and in words: reading such a type through polars
    changes it, or panics in native code."""
    adapter.connection.execute(f"CREATE TABLE main.t (id VARCHAR, v {element}[])")
    with pytest.raises(AdapterError, match="type changes 'v'"):
        _merge(adapter, pl.DataFrame({"id": ["a"], "v": [[]]}))


def test_a_column_added_while_empty_is_text(adapter: DuckDBAdapter) -> None:
    _merge(adapter, pl.DataFrame({"id": ["a"]}))
    adapter.materialize_incremental(
        "t",
        pl.DataFrame({"id": ["b"], "note": [None], "tags": [[]]}),
        key_col="id",
        on_schema_change="append_new_columns",
    )
    assert [row[1] for row in _rows(adapter, "DESCRIBE main.t")] == [
        "VARCHAR", "VARCHAR", "VARCHAR[]",
    ]


@pytest.mark.parametrize(
    ("held", "batch"),
    [(["x"], [1]), ({"a": "x", "b": 1}, {"a": None, "b": "y"})],
)
def test_a_real_change_inside_a_list_or_struct_is_still_refused(
    adapter: DuckDBAdapter, held: Any, batch: Any
) -> None:
    """The second batch has an empty field too, and only that one is filled in."""
    _merge(adapter, pl.DataFrame({"id": ["a"], "v": [held]}))
    with pytest.raises(AdapterError, match="type changes 'v'"):
        _merge(adapter, pl.DataFrame({"id": ["b"], "v": [batch]}))
