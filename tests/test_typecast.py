"""Declared-type casts report fields and counts, never values (issue #849).

The dataframe library's own cast failure quotes the offending values. For
`integer`, `float`, `date` and `timestamp` fields a provider returns free
strings, so those values are model output -- and may be lifted from a source
document.
"""
from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from stel.execution.typecast import TypeCastError, cast_declared_columns, frame_from_rows

SECRET = "SECRET_VALUE_9f3a"


@pytest.mark.parametrize(
    ("values", "dtype", "data_type"),
    [
        (["2026-01-02", SECRET, "2026-03-04"], pl.Date, "date"),
        (["2026-01-02T00:00:00Z", SECRET], pl.Datetime("us", "UTC"), "timestamp"),
        (["1", SECRET, "3"], pl.Int64, "integer"),
        (["1.5", SECRET], pl.Float64, "float"),
    ],
)
def test_failure_names_field_type_and_count_not_value(
    values: list[str], dtype: Any, data_type: str
) -> None:
    frame = pl.DataFrame({"field": values})

    with pytest.raises(TypeCastError) as raised:
        cast_declared_columns(frame, {"field": (dtype, data_type)})

    text = raised.value.describe("llm model 'm'")
    assert SECRET not in text
    assert f"field 'field' (data_type {data_type}) in 1 of {len(values)} row(s)" in text
    assert raised.value.__cause__ is None


def test_a_clean_column_casts() -> None:
    frame = pl.DataFrame({"n": ["1", "2"], "d": ["2026-01-02", None]})

    cast = cast_declared_columns(
        frame, {"n": (pl.Int64, "integer"), "d": (pl.Date, "date")}
    )

    assert cast["n"].to_list() == [1, 2]
    assert cast["d"].null_count() == 1


def test_a_mixed_type_column_fails_without_its_values() -> None:
    with pytest.raises(TypeCastError) as raised:
        frame_from_rows([{"n": [SECRET]}, {"n": "text"}])

    assert SECRET not in raised.value.describe("llm model 'm'")
    assert "'n'" in raised.value.describe("llm model 'm'")


@pytest.mark.parametrize(
    ("first", "last"),
    [({"v": None}, {"v": "late"}), ({"v": 1}, {"v": 1.5}), ({"k": 1}, {"k": 1, "v": 2})],
    ids=["first-filled-late", "float-after-integers", "key-first-seen-late"],
)
def test_a_frame_takes_its_types_from_every_row(
    first: dict[str, object], last: dict[str, object]
) -> None:
    """An `llm:` publish window holds up to `flush_every` rows. polars infers from
    100 by default: the late text failed the window after its provider calls, the
    float was stored as 1 and the late key was dropped (issue #997)."""
    frame = frame_from_rows([first] * 100 + [last])

    assert frame["v"][-1] == last["v"]
