"""Declared-data_type casts whose failures never quote a value (issue #849).

A `date`, `timestamp`, `integer` or `float` field that a provider returns as a
string is cast to its declared warehouse type. The dataframe library's own
failure message quotes the offending values, and those are whatever a model
wrote -- possibly text lifted from a source document. This module owns the one
cast, and reports a failure as the field, its declared type and a count of
failing rows, which is all an operator needs and nothing an artifact must not
hold.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

_STRICT_FAILURES = (pl.exceptions.PolarsError, TypeError, ValueError, OverflowError)


class TypeCastError(Exception):
    """A column did not match its declared data_type; the text carries no value."""

    def __init__(self, failures: Mapping[str, tuple[str, int | None]], height: int) -> None:
        super().__init__("value does not match its declared data_type")
        self.failures = dict(failures)
        self.height = height

    def describe(self, label: str) -> str:
        parts = []
        for name, (data_type, count) in self.failures.items():
            where = (
                f"in {count} of {self.height} row(s)"
                if count is not None
                else "with inconsistent value types across rows"
            )
            parts.append(f"field '{name}' (data_type {data_type}) {where}")
        return (
            f"{label} produced value(s) that do not match their declared "
            f"field data_type: {'; '.join(parts)}"
        )


def _typed_expr(
    name: str,
    dtype: Any,
    data_type: str | None,
    source_dtype: Any,
    *,
    strict: bool,
) -> pl.Expr:
    column = pl.col(name)
    if data_type == "date" and source_dtype == pl.String:
        return column.str.to_date(strict=strict)
    if data_type == "timestamp" and source_dtype == pl.String:
        return column.str.to_datetime(time_zone="UTC", strict=strict)
    return column.cast(dtype, strict=strict)


def _failed_row_count(frame: pl.DataFrame, expr: pl.Expr, name: str) -> int:
    # Rows that held a value but came out null under a lenient cast.
    try:
        lenient = frame.select(expr.alias("_cast"))["_cast"]
    except _STRICT_FAILURES:
        return frame.height
    return int((frame[name].is_not_null() & lenient.is_null()).sum())


def cast_declared_columns(
    frame: pl.DataFrame,
    targets: Mapping[str, tuple[Any, str | None]],
) -> pl.DataFrame:
    """Cast each present target column to its dtype; raise `TypeCastError` on failure.

    ``targets`` maps a column to ``(polars dtype, declared data_type or None)``.
    Columns absent from the frame are left to the caller.
    """
    present = {name: spec for name, spec in targets.items() if name in frame.columns}
    strict = {
        name: _typed_expr(name, dtype, data_type, frame.schema[name], strict=True)
        for name, (dtype, data_type) in present.items()
    }
    if not strict:
        return frame
    try:
        return frame.with_columns(list(strict.values()))
    except _STRICT_FAILURES:
        pass  # diagnose below, per column, without ever reading the message
    failures: dict[str, tuple[str, int | None]] = {}
    for name, (dtype, data_type) in present.items():
        try:
            frame.select(strict[name])
        except _STRICT_FAILURES:
            lenient = _typed_expr(name, dtype, data_type, frame.schema[name], strict=False)
            failures[name] = (
                data_type or str(dtype),
                _failed_row_count(frame, lenient, name),
            )
    raise TypeCastError(failures or {"(row)": ("declared", None)}, frame.height) from None


def frame_from_rows(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Build a frame from row dicts; a mixed-type column fails without its values.

    Types come from every row: polars looks at the first 100 by default, so a
    field first filled in later failed the frame, and a float after 100 integers
    lost its fraction (issue #997).
    """
    try:
        return pl.DataFrame(rows, infer_schema_length=None)
    except _STRICT_FAILURES:
        names = list(dict.fromkeys(key for row in rows for key in row))
        failures: dict[str, tuple[str, int | None]] = {}
        for name in names:
            try:
                pl.Series(name, [row.get(name) for row in rows])
            except _STRICT_FAILURES:
                failures[name] = ("declared", None)
        raise TypeCastError(failures or {"(row)": ("declared", None)}, len(rows)) from None
