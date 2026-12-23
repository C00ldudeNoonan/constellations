"""A frontmatter key that is not a string fails nothing (issue #1006).

YAML allows `2026: x`. With no `frontmatter_fields` projection the integer key
reached row building, outside the per-document error boundary, and the whole
run failed with `AttributeError: 'int' object has no attribute 'casefold'`. The
`markdown` backend now drops every top-level key that is not a string, with a
warning, and keeps the rest of that document's frontmatter.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from stel.backends.markdown_backend import MarkdownBackend
from stel.runner import run_project

# Runs a whole project, so it belongs to the `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e

_WARNING = (
    "Frontmatter key is not a string (an unquoted number, boolean or null) "
    "and is dropped; quote it to keep it"
)

_FILES = {
    "stel_project.yml": """name: corpus
version: "0.1.0"
profile: corpus
source-paths: ["sources"]
model-paths: ["models"]
target-path: "target"
""",
    "profiles.yml": """corpus:
  target: dev
  outputs:
    dev:
      warehouse:
        type: duckdb
        path: ./target/stel.duckdb
        schema: corpus
""",
    "sources/docs.yml": """version: 2
sources:
  - name: docs
    path: "./data/"
    file_pattern: "*.md"
""",
    "models/raw_docs.yml": """version: 2
models:
  - name: raw_docs
    source: ref('docs')
    extraction:
      backend: markdown
    materialization: full
""",
}


@pytest.mark.parametrize("key", ["2026", "1.5", "true", "~"], ids=["int", "float", "bool", "null"])
def test_a_non_string_key_is_dropped_and_the_run_builds(tmp_path: Path, key: str) -> None:
    for rel, text in _FILES.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "good.md").write_text("---\ntitle: ok\n---\nhello\n", encoding="utf-8")
    (tmp_path / "data" / "bad.md").write_text(
        f"---\ntitle: bad\n{key}: secret\n---\nhi\n", encoding="utf-8"
    )

    (result,) = run_project(tmp_path, profiles_dir=tmp_path)

    assert result.errors == []
    assert result.warnings == {_WARNING: 1}
    with duckdb.connect(str(tmp_path / "target" / "stel.duckdb"), read_only=True) as conn:
        columns = {row[0] for row in conn.execute("describe corpus.raw_docs").fetchall()}
        rows = conn.execute(
            "select source_path, title, body from corpus.raw_docs order by source_path"
        ).fetchall()
    # The other document builds, and so does the rest of the bad one.
    assert rows == [("bad.md", "bad", "hi\n"), ("good.md", "ok", "hello\n")]
    assert not {key, "True", "None", "null"} & columns


def test_a_key_that_reads_as_a_quoted_one_does_not_replace_it(tmp_path: Path) -> None:
    """`1` and `"1"` would be one column as text; the quoted key keeps its value."""
    path = tmp_path / "note.md"
    path.write_text(
        '---\n"1": quoted\n1: bare\ntrue: t\n"true": kept\n---\nbody\n', encoding="utf-8"
    )

    result = MarkdownBackend().extract(path, {})

    assert result.fields == {"1": "quoted", "true": "kept", "body": "body\n"}
    # One warning per document, however many keys it drops.
    assert result.warnings == [_WARNING]


def test_a_projection_is_unaffected_by_a_non_string_key(tmp_path: Path) -> None:
    """A projected model never read the key, so it gets no warning."""
    path = tmp_path / "note.md"
    path.write_text("---\ntitle: t\n2026: x\n---\nbody\n", encoding="utf-8")

    result = MarkdownBackend().extract(path, {"frontmatter_fields": ["title"]})

    assert result.fields == {"title": "t", "body": "body\n"}
    assert result.warnings == []
