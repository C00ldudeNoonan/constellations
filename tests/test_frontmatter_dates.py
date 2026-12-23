"""An unquoted YAML date in frontmatter builds, as ISO 8601 text (issue #997).

PyYAML reads `published_at: 2026-12-01` as a `datetime.date`. A corpus where
every document had one built a typed column, and a corpus that mixed it with
text, a quoted date or a timestamp failed the whole run with a polars
traceback. Frontmatter dates and timestamps are now text whatever the other
documents hold; a declared `data_type` still makes a typed column.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from stel.runner import run_project

# Runs a whole project, so it belongs to the `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e

_FILES = {
    "stel_project.yml": """name: notes
version: "0.1.0"
profile: notes
source-paths: ["sources"]
model-paths: ["models"]
target-path: "target"
""",
    "profiles.yml": """notes:
  target: dev
  outputs:
    dev:
      warehouse:
        type: duckdb
        path: ./target/stel.duckdb
        schema: notes
""",
    "sources/docs.yml": """version: 2
sources:
  - name: docs
    path: "./data/"
    file_pattern: "*.md"
""",
}


def _build(
    tmp_path: Path,
    values: list[str | None],
    data_type: str | None = None,
    *,
    options: str = "{frontmatter_fields: [published_at]}",
) -> None:
    """Run one `published_at` per document; None leaves the key out."""
    model = (
        "version: 2\nmodels:\n  - name: raw_notes\n    source: ref('docs')\n"
        "    extraction:\n      backend: markdown\n"
        f"      options: {options}\n"
        "    materialization: full\n"
    )
    if data_type is not None:
        model += f"    fields:\n      - {{name: published_at, data_type: {data_type}}}\n"
    for rel, text in {**_FILES, "models/raw_notes.yml": model}.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    (tmp_path / "data").mkdir()
    for i, value in enumerate(values):
        line = "" if value is None else f"published_at: {value}\n"
        (tmp_path / "data" / f"{i:03}.md").write_text(
            f"---\ntitle: note\n{line}---\nbody\n", encoding="utf-8"
        )

    (result,) = run_project(tmp_path, profiles_dir=tmp_path)

    assert result.errors == []


def _column(tmp_path: Path) -> tuple[str, list[str | None]]:
    """The column's warehouse type, and its values as text in document order."""
    with duckdb.connect(str(tmp_path / "target" / "stel.duckdb"), read_only=True) as conn:
        conn.execute("set timezone = 'UTC'")
        rows = conn.execute(
            "select typeof(published_at), published_at::varchar "
            "from notes.raw_notes order by source_path"
        ).fetchall()
    (column_type,) = {row[0] for row in rows}
    return column_type, [row[1] for row in rows]


def test_an_unquoted_date_builds_as_text(tmp_path: Path) -> None:
    """The type does not depend on what the rest of the corpus holds."""
    _build(tmp_path, ["2026-12-01"])

    assert _column(tmp_path) == ("VARCHAR", ["2026-12-01"])


def test_a_field_that_is_a_date_in_one_document_and_text_in_another(tmp_path: Path) -> None:
    _build(tmp_path, ["2026-12-01", '"2026-12-02"', "soon"])

    assert _column(tmp_path) == ("VARCHAR", ["2026-12-01", "2026-12-02", "soon"])


def test_timestamps_with_and_without_an_offset_share_a_column(tmp_path: Path) -> None:
    _build(tmp_path, ["2026-12-01 10:00:00", "2026-12-01T10:00:00+02:00", "2026-12-01"])

    assert _column(tmp_path) == (
        "VARCHAR",
        ["2026-12-01T10:00:00", "2026-12-01T10:00:00+02:00", "2026-12-01"],
    )


def test_a_date_mapping_key_builds(tmp_path: Path) -> None:
    """`json.dumps` refuses a date key, and `default=str` does not cover keys."""
    _build(tmp_path, ["{2026-12-01: shipped}"])

    assert _column(tmp_path) == ("VARCHAR", ['{"2026-12-01": "shipped"}'])


@pytest.mark.parametrize(
    ("data_type", "values", "expected"),
    [
        ("date", ["2026-12-01", '"2026-12-02"'], ("DATE", ["2026-12-01", "2026-12-02"])),
        (
            "timestamp",
            ["2026-12-01", "2026-12-01 10:00:00.25"],
            (
                "TIMESTAMP WITH TIME ZONE",
                ["2026-12-01 00:00:00+00", "2026-12-01 10:00:00.25+00"],
            ),
        ),
    ],
)
def test_a_declared_data_type_still_makes_a_typed_column(
    tmp_path: Path, data_type: str, values: list[str | None], expected: tuple[str, list[str]]
) -> None:
    _build(tmp_path, values, data_type)

    assert _column(tmp_path) == expected


@pytest.mark.parametrize(
    ("first", "last", "expected"),
    [
        (None, "2026-12-01", ("VARCHAR", None, "2026-12-01")),
        ("7", "1.5", ("DOUBLE", "7.0", "1.5")),
    ],
    ids=["first-filled-late", "float-after-integers"],
)
def test_a_column_type_comes_from_every_document(
    tmp_path: Path, first: str | None, last: str, expected: tuple[str, str | None, str]
) -> None:
    """polars infers from 100 rows by default: the date crashed the run, and
    the float was stored as 1."""
    _build(tmp_path, [first] * 100 + [last])

    column_type, values = _column(tmp_path)

    assert (column_type, values[0], values[-1]) == expected


def test_an_unprojected_key_first_seen_late_is_kept(tmp_path: Path) -> None:
    """With nothing projected the columns are whatever keys the batch holds, and
    polars dropped one that first appeared after document 100."""
    _build(tmp_path, [None] * 100 + ["2026-12-01"], options="{}")

    column_type, values = _column(tmp_path)

    assert (column_type, values[0], values[-1]) == ("VARCHAR", None, "2026-12-01")
