"""Filter values and field names must mean the same on every store (issue #922).

The DuckDB and LanceDB stores are interchangeable behind `search.py`, but a
differential run of the audit's filters found values one store refused, values
the stores answered differently, and field names LanceDB read as keywords.
Every test here runs against every store, so a filter that drifts on one
fails here rather than in a user's governed query.
"""

from __future__ import annotations

from collections.abc import Iterator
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
    RetrievalScalar,
    RetrievalStore,
)
from stel.retrieval.duckdb import DuckDBConfig, DuckDBStore
from stel.retrieval.lancedb import LanceDBConfig, LanceDBStore
from stel.search import SearchError, SearchScalar, coerce_scalar

OP = RetrievalPredicateOperator
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1

# `null` and `exists` are keywords to LanceDB's filter parser.
_FIELDS = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("body", pa.string()),
        pa.field("embedding", pa.list_(pa.float32(), 3)),
        pa.field("score", pa.float64()),
        pa.field("label", pa.string()),
        pa.field("big", pa.int64()),
        pa.field("null", pa.string()),
        pa.field("exists", pa.string()),
    ]
)

# id -> (score, label, big, null, exists)
_DATA = {
    "neg": (-0.0, "", INT64_MIN, "A", "A"),
    "zero": (0.0, "x", 0, "B", "B"),
    "pos": (1.0, "y", INT64_MAX, "C", "C"),
}


def _build_store(kind: str, tmp_path: Path) -> RetrievalStore:
    if kind == "duckdb":
        return DuckDBStore(
            DuckDBConfig(type="duckdb", path=str(tmp_path / "store.duckdb")),
            project_name="proj",
            target_name="dev",
            alias="default",
            role=StoreRole.PUBLISH,
        )
    return LanceDBStore(
        LanceDBConfig(type="lancedb", path=str(tmp_path / "lance")),
        project_name="proj",
        target_name="dev",
        alias="default",
        role=StoreRole.PUBLISH,
    )


@pytest.fixture(params=["duckdb", "lancedb"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[RetrievalStore]:
    built = _build_store(str(request.param), tmp_path)
    with built:
        yield built


def _spec(name: str) -> CollectionSpec:
    return CollectionSpec(
        logical_name="ctx",
        physical_name=name,
        id_field="id",
        text_fields=("body",),
        full_text_fields=("body",),
        attribute_fields=("score", "label", "big", "null", "exists"),
        scalar_index_fields=(),
        display_fields=("body",),
        vector_field="embedding",
        vector_dimensions=3,
        distance_metric="cosine",
        vector_search="exact",
        vector_index=None,
        config_fingerprint="cfg1",
        descriptor='{"distance_metric": "cosine"}',
        legacy_config_fingerprint="legacy1",
        row_fingerprint="row-fp",
        arrow_schema=_FIELDS,
    )


def _populate(store: RetrievalStore) -> str:
    name = store.physical_collection("ctx")
    spec = _spec(name)
    store.create_collection(spec)
    rows = [
        IndexedRow(
            key,
            {
                "id": key,
                "body": "text",
                "embedding": [1.0, 0.0, 0.0],
                "score": score,
                "label": label,
                "big": big,
                "null": null,
                "exists": exists,
            },
            f"fp-{key}",
        )
        for key, (score, label, big, null, exists) in _DATA.items()
    ]
    store.upsert(name, rows, id_field="id", mutation_digest="d1")
    store.ensure_indexes(spec)
    return name


@pytest.fixture
def name(store: RetrievalStore) -> str:
    return _populate(store)


def _match(
    store: RetrievalStore,
    name: str,
    field: str,
    op: OP,
    value: RetrievalScalar | tuple[RetrievalScalar, ...],
) -> list[str]:
    table = store.vector_search(
        name,
        [1.0, 0.0, 0.0],
        vector_field="embedding",
        metric="cosine",
        limit=10,
        predicates=[RetrievalPredicate(field, op, value)],
    )
    return sorted(table.column("id").to_pylist())


def test_not_in_keeps_a_row_whose_column_is_null(store: RetrievalStore, name: str) -> None:
    """SQL's own NOT IN drops it, which would make an answer shorter (issue #1127)."""
    row = {"id": "none", "body": "text", "embedding": [1.0, 0.0, 0.0], "score": 2.0, "big": 1}
    store.upsert(
        name, [IndexedRow("none", {**row, "label": None, "null": None, "exists": None}, "fp")],
        id_field="id", mutation_digest="d2",
    )
    assert _match(store, name, "label", OP.NOT_IN, ("x", "y")) == ["neg", "none"]
    assert _match(store, name, "id", OP.NOT_IN, ("neg", "none")) == ["pos", "zero"]


@pytest.mark.parametrize(
    ("op", "value", "expected"),
    [
        (OP.GREATER_THAN_OR_EQUAL, 0.0, ["neg", "pos", "zero"]),
        (OP.GREATER_THAN_OR_EQUAL, -0.0, ["neg", "pos", "zero"]),
        (OP.LESS_THAN, 0.0, []),
        (OP.GREATER_THAN, 0.0, ["pos"]),
        (OP.EQUAL, 0.0, ["neg", "zero"]),
        (OP.IN, (0.0, 1.0), ["neg", "pos", "zero"]),
    ],
)
def test_negative_zero_compares_equal_to_zero(
    store: RetrievalStore,
    name: str,
    op: OP,
    value: RetrievalScalar | tuple[RetrievalScalar, ...],
    expected: list[str]
) -> None:
    """LanceDB orders floats by IEEE total order, so a stored `-0.0` (what
    `round(-0.001, 2)` yields) dropped out of `ge 0` and into `lt 0`."""
    assert _match(store, name, "score", op, value) == expected


def test_an_empty_string_is_matchable(store: RetrievalStore, name: str) -> None:
    assert _match(store, name, "label", OP.EQUAL, "") == ["neg"]
    assert _match(store, name, "label", OP.IN, ("", "x")) == ["neg", "zero"]


def test_int64_min_and_max_are_matchable(store: RetrievalStore, name: str) -> None:
    assert _match(store, name, "big", OP.EQUAL, INT64_MIN) == ["neg"]
    assert _match(store, name, "big", OP.LESS_THAN_OR_EQUAL, INT64_MIN) == ["neg"]
    assert _match(store, name, "big", OP.EQUAL, INT64_MAX) == ["pos"]


@pytest.mark.parametrize("value", [INT64_MIN - 1, INT64_MAX + 1])
def test_an_integer_past_64_bits_is_refused_identically(
    store: RetrievalStore, value: int
) -> None:
    with pytest.raises(RetrievalError, match="64-bit range"):
        RetrievalPredicate("big", OP.LESS_THAN, value)


def test_a_nul_in_a_string_is_refused_identically(store: RetrievalStore) -> None:
    with pytest.raises(RetrievalError, match="NUL"):
        RetrievalPredicate("label", OP.EQUAL, "a\x00b")


@pytest.mark.parametrize("field", ["null", "exists"])
def test_a_field_named_after_a_keyword_filters_its_column(
    store: RetrievalStore, name: str, field: str
) -> None:
    assert _match(store, name, field, OP.EQUAL, "A") == ["neg"]
    assert _match(store, name, field, OP.IN, ("B", "C")) == ["pos", "zero"]


# ─── the search layer: one refusal, whichever store is configured ──────────


def test_a_huge_integer_for_a_float_attribute_is_the_invalid_value_refusal() -> None:
    """`float(10**400)` raises OverflowError, which escaped as an internal
    error instead of the refusal every other bad value gets."""
    with pytest.raises(SearchError, match="does not match the declared field type"):
        coerce_scalar(10**400, "float")


@pytest.mark.parametrize(
    ("value", "data_type", "message"),
    [
        ("a\x00b", "string", "NUL"),
        ("a\x00b", "array[string]", "NUL"),
        (INT64_MAX + 1, "integer", "64-bit range"),
        (str(INT64_MIN - 1), "integer", "64-bit range"),
    ],
)
def test_the_search_layer_refuses_values_no_store_can_take(
    value: SearchScalar, data_type: str, message: str
) -> None:
    with pytest.raises(SearchError, match=message):
        coerce_scalar(value, data_type)


def test_the_search_layer_canonicalises_negative_zero() -> None:
    coerced = coerce_scalar(-0.0, "float")
    assert str(coerced) == "0.0"
