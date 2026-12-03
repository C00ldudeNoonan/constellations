"""DuckDB store: aware-timestamp predicates and the collection-name limit.

Issue #867 (ALE-871, audit SQL-01 and SQL-04). These run against a real DuckDB
file: the defect is what the engine does with the SQL, not the SQL's text.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pytest

from stel.retrieval import StoreRole
from stel.retrieval.base import (
    CollectionSpec,
    IndexedRow,
    RetrievalError,
    RetrievalPredicate,
    RetrievalPredicateOperator,
)
from stel.retrieval.duckdb import DuckDBConfig, DuckDBStore

SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("body", pa.string()),
        pa.field("ts", pa.timestamp("us", tz="UTC")),
        pa.field("embedding", pa.list_(pa.float32(), 3)),
    ]
)
HOURS = (0, 1, 2, 3)
DEFAULT_TEMPLATE = DuckDBConfig.model_fields["collection_template"].default
OP = RetrievalPredicateOperator


def _spec(name: str) -> CollectionSpec:
    return CollectionSpec(
        logical_name="ctx",
        physical_name=name,
        id_field="id",
        text_fields=("body",),
        full_text_fields=("body",),
        attribute_fields=("ts",),
        scalar_index_fields=(),
        display_fields=("body",),
        vector_field="embedding",
        vector_dimensions=3,
        distance_metric="cosine",
        vector_search="approximate",
        vector_index="ivf_hnsw_flat",
        config_fingerprint="cfg1",
        descriptor='{"distance_metric": "cosine"}',
        legacy_config_fingerprint="legacy1",
        row_fingerprint="row-fp",
        arrow_schema=SCHEMA,
    )


def _rows() -> list[IndexedRow]:
    return [
        IndexedRow(
            f"h{hour}",
            {
                "id": f"h{hour}",
                "body": f"inflation report {hour}",
                "ts": datetime(2024, 1, 1, hour, tzinfo=UTC),
                "embedding": [1.0, float(hour), 0.0],
            },
            f"fp{hour}",
        )
        for hour in HOURS
    ]


def _store(tmp_path: Path, collection_template: str | None = None) -> DuckDBStore:
    return DuckDBStore(
        DuckDBConfig(
            path=str(tmp_path / "store.duckdb"),
            hnsw_experimental_persistence=True,
            collection_template=collection_template or DEFAULT_TEMPLATE,
        ),
        project_name="proj",
        target_name="dev",
        alias="default",
        role=StoreRole.PUBLISH,
    )


@pytest.fixture
def store(tmp_path: Path) -> DuckDBStore:
    return _store(tmp_path)


def _ids(
    store: DuckDBStore, name: str, op: OP, value: datetime | tuple[datetime, ...]
) -> list[str]:
    table = store.vector_search(
        name,
        [1.0, 0.0, 0.0],
        vector_field="embedding",
        metric="cosine",
        limit=10,
        predicates=[RetrievalPredicate("ts", op, value)],
    )
    return sorted(table.column("id").to_pylist())


def _published(store: DuckDBStore) -> str:
    name = store.physical_collection("ctx")
    spec = _spec(name)
    store.create_collection(spec)
    store.upsert(name, _rows(), id_field="id", mutation_digest="d1")
    store.ensure_indexes(spec)
    return name


# The same instant, 2024-01-01T01:30Z, spelled in zones either side of UTC.
INSTANTS = [
    datetime(2024, 1, 1, 1, 30, tzinfo=UTC),
    datetime(2024, 1, 1, 3, 30, tzinfo=timezone(timedelta(hours=2))),
    datetime(2023, 12, 31, 20, 30, tzinfo=timezone(timedelta(hours=-5))),
    datetime(2024, 1, 1, 7, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))),
]


@pytest.mark.parametrize("instant", INSTANTS, ids=lambda v: str(v.utcoffset()))
def test_an_aware_timestamp_selects_the_same_instants_in_every_offset(
    store: DuckDBStore, instant: datetime
) -> None:
    """DuckDB reads the wall clock of `TIMESTAMP '...+02:00'` and drops the
    offset, so `ge 03:30+02:00` returned rows from 03:30Z instead of 01:30Z."""
    with store:
        name = _published(store)

        assert _ids(store, name, OP.GREATER_THAN_OR_EQUAL, instant) == ["h2", "h3"]
        assert _ids(store, name, OP.LESS_THAN, instant) == ["h0", "h1"]
        assert _ids(store, name, OP.NOT_EQUAL, instant) == ["h0", "h1", "h2", "h3"]


def test_equality_and_membership_honor_the_offset(store: DuckDBStore) -> None:
    with store:
        name = _published(store)
        two_plus = timezone(timedelta(hours=2))

        assert _ids(
            store, name, OP.EQUAL, datetime(2024, 1, 1, 4, tzinfo=two_plus)
        ) == ["h2"]
        assert _ids(
            store,
            name,
            OP.IN,
            (
                datetime(2024, 1, 1, 3, tzinfo=two_plus),
                datetime(2024, 1, 1, 5, tzinfo=two_plus),
            ),
        ) == ["h1", "h3"]


def test_stored_timestamps_are_utc_whatever_the_host_zone(
    store: DuckDBStore,
) -> None:
    """A zoned Arrow timestamp lands in a TIMESTAMP column in the session's
    zone, so an unpinned session stored host-local wall clock."""
    with store:
        name = _published(store)

        rows = store._connection().execute(
            f'SELECT "ts" FROM "{name}" ORDER BY "id"'
        ).fetchall()

        assert [row[0].hour for row in rows] == list(HOURS)
        zone = store._connection().execute(
            "SELECT current_setting('TimeZone')"
        ).fetchone()
        assert zone == ("UTC",)


def test_a_name_that_leaves_no_room_for_derived_names_is_refused_before_publish(
    tmp_path: Path,
) -> None:
    """`fts_main_<name>` and `<name>__hnsw` are derived from the collection
    name, so a 120-character name published and then failed every text query."""
    store = _store(tmp_path, "c" * 118 + "{collection}")
    with pytest.raises(RetrievalError, match="too long"):
        store.physical_collection("ctx", generation="abc")


def test_the_longest_permitted_name_indexes_and_answers_text_queries(
    tmp_path: Path,
) -> None:
    with _store(tmp_path, "c" * 99 + "{collection}") as store:
        # 99 + 3 for `ctx`, plus `__g` and a 16-character token: 121 without
        # the reserve, so use a shorter token that lands exactly on 119.
        name = store.physical_collection("ctx", generation="a" * 14)
        assert len(name) == 119
        spec = _spec(name)
        store.create_collection(spec)
        store.upsert(name, _rows(), id_field="id", mutation_digest="d1")
        store.ensure_indexes(spec)

        table = store.text_search(name, "inflation", text_field="body", limit=5)

        assert table.num_rows == 4


def test_configuration_time_check_reserves_room_for_the_generation_suffix(
    tmp_path: Path,
) -> None:
    """Preflight has no generation yet; a name that would only fail once the
    suffix is added must be refused there, before any rows are written."""
    store = _store(tmp_path, "c" * 100 + "{collection}")
    with pytest.raises(RetrievalError, match="too long"):
        store.physical_collection("ctx")
