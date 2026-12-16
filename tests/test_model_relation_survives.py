"""A model that reports success or `unchanged` always has its relation
(issue #859, audit RUN-02 and PUB-04).

Two ways a run used to end green with no table behind it: the unchanged-parent
skip never looked at the model's own table, so a dropped table stayed dropped;
and an incremental transform with nothing to publish upserted state but never
created the relation, so the next model down raised a native CatalogException.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import duckdb
import pytest

from stel.runner import run_project

# Runs whole projects, so it belongs to the `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
RAG_SCHEMA = "rag"
DOCS_SCHEMA = "docs"


def _tables(db: Path, schema: str) -> set[str]:
    con = duckdb.connect(str(db), read_only=True)
    try:
        rows = con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = ?",
            [schema],
        ).fetchall()
    finally:
        con.close()
    return {row[0] for row in rows}


def _drop(db: Path, schema: str, table: str) -> None:
    con = duckdb.connect(str(db))
    try:
        con.execute(f'DROP TABLE "{schema}"."{table}"')
    finally:
        con.close()


@pytest.fixture
def rag_project(tmp_path: Path) -> Path:
    pytest.importorskip("lancedb")
    dst = tmp_path / "rag_chunks_pipeline"
    shutil.copytree(
        EXAMPLES / "rag_chunks_pipeline",
        dst,
        ignore=shutil.ignore_patterns("target", "__pycache__"),
    )
    return dst


@pytest.mark.parametrize("child", ["document_chunks", "chunk_embeddings", "chunk_facts"])
def test_a_dropped_child_table_is_rebuilt_not_skipped(rag_project: Path, child: str) -> None:
    """RUN-02: the skip replaces a scan that would rebuild a missing target,
    so it may only engage while the target exists. Covers the chunk, embed
    and llm stages. Rebuilding a paid one is accepted first (ALE-1039)."""
    run_project(rag_project)
    run_project(rag_project)  # second run: every child is now `unchanged`
    db = rag_project / "target" / "stel.duckdb"
    _drop(db, RAG_SCHEMA, child)

    [result] = run_project(rag_project, select=child, accept_reprocess=True)

    assert result.status != "unchanged"
    assert child in _tables(db, RAG_SCHEMA)


def test_a_whole_project_run_after_dropping_the_chunk_table_does_not_raise(
    rag_project: Path,
) -> None:
    """The chunk stage rebuilds its table, so the models below it find one."""
    run_project(rag_project)
    db = rag_project / "target" / "stel.duckdb"
    _drop(db, RAG_SCHEMA, "document_chunks")

    results = {r.model_name: r for r in run_project(rag_project)}

    assert not any(r.errors for r in results.values())
    assert {"document_chunks", "chunk_embeddings", "chunk_facts"} <= _tables(db, RAG_SCHEMA)


_TRANSFORM = '''
from __future__ import annotations

import polars as pl

from stel.transforms import IncrementalContract, TransformContext

_SCHEMA = {
    "word_id": pl.String(),
    "document_id": pl.String(),
    "position": pl.Int64(),
    "word": pl.String(),
}


def declared_incremental_contract(options):
    return IncrementalContract(
        parent_key="document_id",
        child_key="word_id",
        parent_source_key="document_id",
    )


def run(deps: dict[str, pl.DataFrame], ctx: TransformContext) -> pl.DataFrame:
    frame = next(iter(deps.values()))
    rows = []
    for record in frame.iter_rows(named=True):
        document_id = str(record["document_id"])
        for position, word in enumerate(str(record.get("body") or "").split()):
            rows.append(
                {
                    "word_id": f"{document_id}:{position}",
                    "document_id": document_id,
                    "position": position,
                    "word": word,
                }
            )
    return pl.DataFrame(rows, schema=_SCHEMA)
'''

_DOWNSTREAM = (
    "import polars as pl\n\n\n"
    "def run(deps):\n    return next(iter(deps.values()))\n"
)


def _incremental_transform_project(root: Path, documents: dict[str, dict[str, str]]) -> Path:
    root.mkdir(parents=True)
    (root / "stel_project.yml").write_text(
        "name: docs\nversion: '0.1.0'\nprofile: docs\n", encoding="utf-8"
    )
    (root / "profiles.yml").write_text(
        "docs:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
        "        type: duckdb\n        path: ./target/db.duckdb\n        schema: docs\n",
        encoding="utf-8",
    )
    (root / "sources").mkdir()
    (root / "sources" / "src.yml").write_text(
        "version: 2\nsources:\n  - name: raw_docs\n    path: data/docs\n"
        "    file_pattern: '*.json'\n",
        encoding="utf-8",
    )
    (root / "models").mkdir()
    (root / "models" / "documents.yml").write_text(
        "version: 2\nmodels:\n  - name: documents\n"
        "    source: ref('raw_docs')\n    extraction:\n      backend: json\n"
        "      options:\n        fields: [body]\n"
        "    materialization: incremental\n",
        encoding="utf-8",
    )
    (root / "models" / "word_tokens.yml").write_text(
        "version: 2\nmodels:\n  - name: word_tokens\n"
        "    depends_on: [ref('documents')]\n"
        "    transform:\n      type: python\n      module: transforms.word_tokens\n"
        "    materialization: incremental\n",
        encoding="utf-8",
    )
    (root / "models" / "token_copy.yml").write_text(
        "version: 2\nmodels:\n  - name: token_copy\n"
        "    depends_on: [ref('word_tokens')]\n"
        "    transform:\n      type: python\n      module: transforms.token_copy\n"
        "    materialization: full\n",
        encoding="utf-8",
    )
    (root / "transforms").mkdir()
    (root / "transforms" / "word_tokens.py").write_text(_TRANSFORM, encoding="utf-8")
    (root / "transforms" / "token_copy.py").write_text(_DOWNSTREAM, encoding="utf-8")
    (root / "data" / "docs").mkdir(parents=True)
    for name, payload in documents.items():
        (root / "data" / "docs" / name).write_text(json.dumps(payload), encoding="utf-8")
    return root


@pytest.mark.parametrize(
    "documents",
    [{}, {"a.json": {"body": ""}}],
    ids=["zero-documents", "documents-emit-no-children"],
)
def test_an_incremental_transform_with_nothing_to_publish_still_creates_its_relation(
    tmp_path: Path, documents: dict[str, dict[str, str]]
) -> None:
    """PUB-04: state rows were recorded for the parents, so the second run
    skipped them, and the relation was never created -- only --full-refresh
    made it. The model below it raised a raw CatalogException."""
    project = _incremental_transform_project(tmp_path / "proj", documents)
    db = project / "target" / "db.duckdb"

    first = run_project(project)
    assert not any(r.errors for r in first)
    assert "word_tokens" in _tables(db, DOCS_SCHEMA)

    second = run_project(project)
    assert not any(r.errors for r in second)
    assert {"word_tokens", "token_copy"} <= _tables(db, DOCS_SCHEMA)


def test_a_dropped_incremental_transform_table_is_rebuilt_from_its_parents(
    tmp_path: Path,
) -> None:
    """The state rows outlive a dropped table, so trusting them skips every
    parent and publishes nothing (issue #859)."""
    project = _incremental_transform_project(tmp_path / "proj", {"a.json": {"body": "x y"}})
    db = project / "target" / "db.duckdb"
    run_project(project)
    _drop(db, DOCS_SCHEMA, "word_tokens")

    results = run_project(project)

    assert not any(r.errors for r in results)
    con = duckdb.connect(str(db), read_only=True)
    try:
        [(count,)] = con.execute('SELECT COUNT(*) FROM "docs"."word_tokens"').fetchall()
    finally:
        con.close()
    assert count == 2


@pytest.mark.parametrize("with_prior_state", [False, True], ids=["no-state", "prior-state"])
def test_the_missing_target_rebuild_honours_a_read_filter(
    tmp_path: Path, with_prior_state: bool
) -> None:
    """A filtered run whose predicate matches no parent must not fall back to
    transforming and publishing the whole upstream (issue #859 review): the
    full-replace read has to carry the same predicates classification used."""
    project = _incremental_transform_project(
        tmp_path / "proj", {"a.json": {"body": "x y"}, "b.json": {"body": "z"}}
    )
    db = project / "target" / "db.duckdb"
    run_project(project, select="documents")
    if with_prior_state:
        run_project(project, select="word_tokens")
        _drop(db, DOCS_SCHEMA, "word_tokens")

    results = run_project(
        project, select="word_tokens", read_filter=[("body", "eq", "no such body")]
    )

    assert not any(r.errors for r in results)
    con = duckdb.connect(str(db), read_only=True)
    try:
        [(count,)] = con.execute('SELECT COUNT(*) FROM "docs"."word_tokens"').fetchall()
    finally:
        con.close()
    assert count == 0
