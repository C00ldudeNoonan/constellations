"""One malformed document fails, at most, itself -- never the run (issue #970).

Both faults below got past the per-document error boundary in extraction and
surfaced while the run built a chunk's rows, so every model in the run failed
over one file: an email header with a raw 8-bit byte came back from the stdlib
as an ``email.header.Header`` that polars refused, and frontmatter whose
alias contains itself built a cyclic list that ``json.dumps`` refused. Each
case runs a corpus of one good and one bad document and checks the good one
is published and the bad one is reported or published with its fault made
safe.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from stel.backends.email_backend import EmailBackend
from stel.runner import run_project

# Runs a whole project, so it belongs to the `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e

_PROJECT = """name: corpus
version: "0.1.0"
profile: corpus
source-paths: ["sources"]
model-paths: ["models"]
target-path: "target"
"""
_PROFILES = """corpus:
  target: dev
  outputs:
    dev:
      warehouse:
        type: duckdb
        path: ./target/stel.duckdb
        schema: corpus
"""


def _project(tmp_path: Path, suffix: str, model: str, docs: dict[str, bytes]) -> Path:
    files = {
        "stel_project.yml": _PROJECT,
        "profiles.yml": _PROFILES,
        "sources/docs.yml": (
            "version: 2\nsources:\n  - name: docs\n"
            f'    path: "./data/"\n    file_pattern: "*{suffix}"\n'
        ),
        "models/raw_docs.yml": model,
    }
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    (tmp_path / "data").mkdir()
    for name, data in docs.items():
        (tmp_path / "data" / name).write_bytes(data)
    return tmp_path


def _rows(project: Path, columns: str) -> dict[str, tuple[object, ...]]:
    with duckdb.connect(str(project / "target" / "stel.duckdb"), read_only=True) as conn:
        rows = conn.execute(
            f"select source_path, {columns} from corpus.raw_docs order by source_path"
        ).fetchall()
    return {row[0]: row[1:] for row in rows}


@pytest.mark.parametrize("include_headers", [False, True])
def test_an_8bit_email_header_is_decoded_with_replacement(
    tmp_path: Path, include_headers: bool
) -> None:
    model = (
        "version: 2\nmodels:\n  - name: raw_docs\n    source: ref('docs')\n"
        "    extraction:\n      backend: email\n      options:\n"
        f"        include_headers: {str(include_headers).lower()}\n"
        "    materialization: full\n"
    )
    project = _project(
        tmp_path,
        ".eml",
        model,
        {
            "good.eml": b"From: a@b\nSubject: hello\n\nbody\n",
            "bad.eml": (
                b"From: a@b\nSubject: caf\xe9\n"
                b"Date: Mon, 1 Jan 2024 00:00:00 +0000 \xe9\n\nbody\n"
            ),
        },
    )

    (result,) = run_project(project, profiles_dir=project)

    assert result.errors == []
    rows = _rows(project, "subject, date")
    assert rows["good.eml"] == ("hello", None)
    # The stray byte after the date does not stop it parsing.
    assert rows["bad.eml"] == ("caf\ufffd", "2024-01-01T00:00:00+00:00")
    if include_headers:
        # The row's JSON serialises a `Header` to the same text, so only the
        # backend's own output tells a decoded header from a raw one.
        fields = EmailBackend().extract(project / "data" / "bad.eml", {"include_headers": True})
        assert all(type(value) is str for value in fields.fields["headers"].values())


@pytest.mark.parametrize(
    "frontmatter",
    ["tags: &t [*t]", "meta: &m {self: *m}", "a: &l [1, [2, *l]]"],
    ids=["list", "mapping", "nested"],
)
def test_cyclic_frontmatter_is_refused_for_that_document(
    tmp_path: Path, frontmatter: str
) -> None:
    model = (
        "version: 2\nmodels:\n  - name: raw_docs\n    source: ref('docs')\n"
        "    extraction:\n      backend: markdown\n    materialization: full\n"
    )
    project = _project(
        tmp_path,
        ".md",
        model,
        {
            "good.md": b"---\ntitle: ok\n---\nhello\n",
            "bad.md": f"---\ntitle: bad\n{frontmatter}\n---\nhi\n".encode(),
        },
    )

    (result,) = run_project(project, profiles_dir=project)

    assert result.errors == []
    assert result.warnings == {
        "Frontmatter YAML is cyclic: an alias refers to a value that contains it": 1
    }
    rows = _rows(project, "title, body")
    assert rows["good.md"] == ("ok", "hello\n")
    # The frontmatter is dropped whole, as for invalid YAML; the body stays.
    assert rows["bad.md"] == (None, "hi\n")


def test_an_alias_shared_without_a_cycle_is_kept(tmp_path: Path) -> None:
    """A value reached through two aliases is a DAG, not a cycle."""
    model = (
        "version: 2\nmodels:\n  - name: raw_docs\n    source: ref('docs')\n"
        "    extraction:\n      backend: markdown\n    materialization: full\n"
    )
    project = _project(
        tmp_path,
        ".md",
        model,
        {"shared.md": b"---\nbase: &b [1, 2]\ntags: [*b, *b]\n---\nhi\n"},
    )

    (result,) = run_project(project, profiles_dir=project)

    assert result.errors == []
    assert result.warnings == {}
    assert _rows(project, "tags") == {"shared.md": ("[[1, 2], [1, 2]]",)}


def test_a_cycle_under_a_key_the_model_does_not_keep_changes_no_row(tmp_path: Path) -> None:
    """The cycle check runs on what the projection keeps: a model that keeps
    only `title` published it before #970 for a document whose unkept `tags`
    was cyclic, and still does, with no warning."""
    model = (
        "version: 2\nmodels:\n  - name: raw_docs\n    source: ref('docs')\n"
        "    extraction:\n      backend: markdown\n"
        "      options:\n        frontmatter_fields: [title]\n"
        "    materialization: full\n"
    )
    project = _project(
        tmp_path, ".md", model, {"bad.md": b"---\ntitle: bad\ntags: &t [*t]\n---\nhi\n"}
    )

    (result,) = run_project(project, profiles_dir=project)

    assert result.errors == []
    assert result.warnings == {}
    assert _rows(project, "title, body")["bad.md"] == ("bad", "hi\n")
