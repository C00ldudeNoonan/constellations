"""Types for the parts of a batch that hold no value.

polars gives a column with no value in any row the `Null` dtype, and a list with
no element or a struct field with no value has it one level down. A warehouse
still has to store it as something, and picks an integer: DuckDB makes `[]` an
`INTEGER[]`, and a Parquet load into BigQuery makes a null column INT64. That
type comes from no data, and it then conflicts with the real one (issues #907,
#1134, #1140).
"""
from __future__ import annotations

from typing import Any, cast

import polars as pl

# DuckDB's name for the column that each polars dtype creates.
_DTYPE_FOR_DUCKDB_ID: dict[str, pl.DataType] = {
    "tinyint": pl.Int8(),
    "smallint": pl.Int16(),
    "integer": pl.Int32(),
    "bigint": pl.Int64(),
    "utinyint": pl.UInt8(),
    "usmallint": pl.UInt16(),
    "uinteger": pl.UInt32(),
    "ubigint": pl.UInt64(),
    "float": pl.Float32(),
    "double": pl.Float64(),
    "boolean": pl.Boolean(),
    "varchar": pl.String(),
    "blob": pl.Binary(),
    "date": pl.Date(),
    "time_ns": pl.Time(),
    "timestamp_ms": pl.Datetime("ms"),
    "timestamp": pl.Datetime("us"),
    "timestamp_ns": pl.Datetime("ns"),
    "timestamp with time zone": pl.Datetime("us", "UTC"),
    "interval": pl.Duration("us"),
}


def has_untyped(dtype: pl.DataType) -> bool:
    """Whether `dtype` is `Null`, or has a `Null` inside it."""
    if isinstance(dtype, pl.List | pl.Array):
        return has_untyped(cast("pl.DataType", dtype.inner))
    if isinstance(dtype, pl.Struct):
        return any(has_untyped(cast("pl.DataType", part.dtype)) for part in dtype.fields)
    return dtype == pl.Null


def fill_untyped(dtype: pl.DataType, target: pl.DataType | None) -> pl.DataType:
    """`dtype` with every `Null` in it replaced by what `target` has in that
    place, and by String where `target` has nothing. What already has a type
    keeps it, so a real difference from the target still shows."""
    if dtype == pl.Null:
        return pl.String() if target is None else target
    if isinstance(dtype, pl.List):
        inner = target.inner if isinstance(target, pl.List | pl.Array) else None
        return pl.List(
            fill_untyped(cast("pl.DataType", dtype.inner), cast("pl.DataType | None", inner))
        )
    if isinstance(dtype, pl.Struct):
        parts = (
            {part.name: cast("pl.DataType", part.dtype) for part in target.fields}
            if isinstance(target, pl.Struct)
            else {}
        )
        return pl.Struct(
            {
                part.name: fill_untyped(cast("pl.DataType", part.dtype), parts.get(part.name))
                for part in dtype.fields
            }
        )
    return dtype


def duckdb_dtype(dtype: Any) -> pl.DataType:
    """The polars dtype that DuckDB stores as `dtype`, and `Null` for a type that
    no polars dtype creates, such as JSON. Reading an empty result through polars
    would answer for more types, but it changes some and panics on others."""
    if dtype.id == "decimal":
        shape = dict(dtype.children)
        return pl.Decimal(shape["precision"], shape["scale"])
    if dtype.id == "list":
        return pl.List(duckdb_dtype(dict(dtype.children)["child"]))
    if dtype.id == "array":
        shape = dict(dtype.children)
        return pl.Array(duckdb_dtype(shape["child"]), shape["size"])
    if dtype.id == "struct":
        return pl.Struct({name: duckdb_dtype(part) for name, part in dtype.children})
    return _DTYPE_FOR_DUCKDB_ID.get(dtype.id, pl.Null())
