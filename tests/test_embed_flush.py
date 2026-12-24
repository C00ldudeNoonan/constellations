"""Embed models publish at flush boundaries (issue #401).

Embeds were the last all-or-nothing stage, and the worst one to leave that
way: their re-run cost is metered provider spend, not CPU. A 3.6M-chunk corpus
ran 28 hours of paid Vertex calls and lost every one of them to a MemoryError
at the final assembly, because nothing published until the end.

These tests are about *when* rows land, not what they contain. The content
tests live in test_embedding.py and must keep passing unchanged — flush
cadence changes execution, never output.
"""
from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest

from stel.adapters import AdapterError, LayoutPruningColumns
from stel.adapters.base import NO_LAYOUT_PRUNING
from stel.adapters.duckdb import DuckDBAdapter
from stel.execution.checkpoint import FlushPublisher
from stel.execution.contracts import RunError
from stel.execution.embed import _EmbeddingReuseReader
from stel.providers.deterministic import DeterministicEmbeddingProvider
from stel.runner import run_project

# Runs a whole project or opens a retrieval store, so it belongs to the
# `e2e` tier (issue #518). `test_test_tiers.py` fails if a file that
# does either is missing this.
pytestmark = pytest.mark.e2e

DOCUMENTS = 7


def _project(
    tmp_path: Path, *, flush_every: int, overlap_publication: bool = False
) -> Path:
    project = tmp_path / "project"
    project.mkdir(parents=True)
    (project / "stel_project.yml").write_text(
        "name: embeddings\nversion: '0.1.0'\nprofile: embeddings\n",
        encoding="utf-8",
    )
    (project / "profiles.yml").write_text(
        "embeddings:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
        "        type: duckdb\n        path: ./target/db.duckdb\n"
        "        schema: docs\n",
        encoding="utf-8",
    )
    (project / "sources").mkdir()
    (project / "sources" / "documents.yml").write_text(
        "version: 2\nsources:\n  - name: documents\n    path: data\n"
        "    file_pattern: '*.json'\n",
        encoding="utf-8",
    )
    (project / "models").mkdir()
    (project / "models" / "documents.yml").write_text(
        "version: 2\nmodels:\n"
        "  - name: document_registry\n"
        "    source: ref('documents')\n"
        "    extraction:\n      backend: json\n"
        "      options:\n        fields: [title, body]\n"
        "    materialization: incremental\n"
        "  - name: document_chunks\n"
        "    depends_on: [ref('document_registry')]\n"
        "    chunk:\n      text_field: body\n      chunk_size: 1000\n"
        "      chunk_overlap: 0\n"
        "    materialization: incremental\n"
        "  - name: document_embeddings\n"
        "    depends_on: [ref('document_chunks')]\n"
        "    embed:\n      provider: deterministic\n"
        "      model: contract-v1\n      text_field: text\n"
        "      id_field: chunk_id\n      vector_field: embedding\n"
        "      dimensions: 4\n      batch_size: 1\n"
        f"      flush_every: {flush_every}\n"
        f"      overlap_publication: {str(overlap_publication).lower()}\n"
        "    materialization: incremental\n",
        encoding="utf-8",
    )
    data = project / "data"
    data.mkdir()
    for index in range(DOCUMENTS):
        (data / f"doc{index}.json").write_text(
            json.dumps({"title": f"Release {index}", "body": f"body text {index}"}),
            encoding="utf-8",
        )
    return project


def _query(project: Path, sql: str) -> list[tuple[Any, ...]]:
    connection = duckdb.connect(str(project / "target" / "db.duckdb"), read_only=True)
    try:
        return connection.execute(sql).fetchall()
    finally:
        connection.close()


def _embedded_count(project: Path) -> int:
    return int(
        _query(project, 'SELECT COUNT(*) FROM "db".docs.document_embeddings')[0][0]
    )


def _fail_after(calls: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the provider serve `calls` embeddings, then fail like a real one."""
    original = DeterministicEmbeddingProvider._embed
    served = 0

    def limited(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal served
        if served >= calls:
            raise RuntimeError("provider exhausted")
        served += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DeterministicEmbeddingProvider, "_embed", limited)


# ─── the point of the issue: paid work survives a later failure ─────────────


@pytest.mark.parametrize("overlap_publication", [False, True])
def test_a_failure_mid_run_keeps_earlier_flushes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overlap_publication: bool
) -> None:
    """The incident in #401: 28 hours of paid provider calls thrown away by a
    failure at the end. Rows embedded before the failure must already be in
    the warehouse."""
    project = _project(
        tmp_path, flush_every=2, overlap_publication=overlap_publication
    )
    run_project(project, select="document_registry")
    run_project(project, select="document_chunks")
    _fail_after(5, monkeypatch)

    with pytest.raises(RunError):
        run_project(project, select="document_embeddings")

    # Five calls served: flushes of two published twice; the third flush died
    # mid-way and is unpublished.
    assert _embedded_count(project) == 4


@pytest.mark.parametrize("overlap_publication", [False, True])
def test_provider_failure_closes_the_streamed_input_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overlap_publication: bool
) -> None:
    """Issue #432: failure must release the snapshot's warehouse cursor."""
    project = _project(
        tmp_path, flush_every=2, overlap_publication=overlap_publication
    )
    run_project(project, select="document_registry")
    run_project(project, select="document_chunks")
    original_snapshot = DuckDBAdapter.table_snapshot
    open_snapshots = 0

    @contextmanager
    def tracked_snapshot(self: Any, *args: Any, **kwargs: Any) -> Iterator[Any]:
        nonlocal open_snapshots
        with original_snapshot(self, *args, **kwargs) as snapshot:
            open_snapshots += 1
            try:
                yield snapshot
            finally:
                open_snapshots -= 1

    monkeypatch.setattr(DuckDBAdapter, "table_snapshot", tracked_snapshot)
    _fail_after(1, monkeypatch)
    with pytest.raises(RunError):
        run_project(project, select="document_embeddings")

    assert open_snapshots == 0


@pytest.mark.parametrize("overlap_publication", [False, True])
def test_the_rerun_only_pays_for_what_was_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overlap_publication: bool
) -> None:
    """State advances per flush, so a resumed run must not re-embed rows it
    already paid for — that is the whole economic argument of the issue."""
    project = _project(
        tmp_path, flush_every=2, overlap_publication=overlap_publication
    )
    run_project(project, select="document_registry")
    run_project(project, select="document_chunks")
    _fail_after(5, monkeypatch)
    with pytest.raises(RunError):
        run_project(project, select="document_embeddings")
    monkeypatch.undo()

    [resumed] = run_project(project, select="document_embeddings")

    # Four already published and state-advanced; three remain.
    assert resumed.metrics["provider_calls"] == DOCUMENTS - 4
    assert _embedded_count(project) == DOCUMENTS


def test_nothing_is_lost_across_the_whole_corpus(tmp_path: Path) -> None:
    project = _project(tmp_path, flush_every=2)

    run_project(project)

    assert _embedded_count(project) == DOCUMENTS
    vectors = _query(
        project, 'SELECT embedding FROM "db".docs.document_embeddings'
    )
    assert all(vector[0] is not None for vector in vectors)


def test_next_provider_window_runs_during_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #432: publication and the next provider call truly overlap."""
    project = _project(tmp_path, flush_every=1, overlap_publication=True)
    run_project(project, select="document_registry")
    run_project(project, select="document_chunks")
    publishing = threading.Event()
    next_embedding = threading.Event()
    original_embed = DeterministicEmbeddingProvider._embed
    original_publish = DuckDBAdapter.materialize_full
    calls = 0

    def embed(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            assert publishing.wait(5), "the first publish never started"
            next_embedding.set()
        return original_embed(self, *args, **kwargs)

    def publish(self: Any, *args: Any, **kwargs: Any) -> Any:
        if args[0] == "document_embeddings":
            publishing.set()
            assert next_embedding.wait(5), "the next provider call did not overlap"
        return original_publish(self, *args, **kwargs)

    monkeypatch.setattr(DeterministicEmbeddingProvider, "_embed", embed)
    monkeypatch.setattr(DuckDBAdapter, "materialize_full", publish)
    run_project(project, select="document_embeddings")
    assert _embedded_count(project) == DOCUMENTS


def test_overlap_reuses_text_from_a_window_still_publishing(tmp_path: Path) -> None:
    """Issue #432: an unpublished prior window still supplies duplicate text."""
    project = _project(tmp_path, flush_every=1, overlap_publication=True)
    (project / "data" / "doc1.json").write_text(
        json.dumps({"title": "Release 1", "body": "body text 0"}),
        encoding="utf-8",
    )
    run_project(project, select="document_registry")
    run_project(project, select="document_chunks")
    [result] = run_project(project, select="document_embeddings")

    assert result.metrics["provider_calls"] == DOCUMENTS - 1
    assert result.metrics["prior_window_hits"] == 1
    assert _embedded_count(project) == DOCUMENTS


def test_overlap_keeps_state_behind_a_failed_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #432: speculative provider work cannot advance unpublished state."""
    project = _project(tmp_path, flush_every=2, overlap_publication=True)
    run_project(project, select="document_registry")
    run_project(project, select="document_chunks")
    original = DuckDBAdapter.materialize_incremental

    def fail(self: Any, *args: Any, **kwargs: Any) -> Any:
        del self, args, kwargs
        raise ValueError("private row text")

    monkeypatch.setattr(DuckDBAdapter, "materialize_incremental", fail)
    with pytest.raises(RunError) as caught:
        run_project(project, select="document_embeddings")
    assert "private row text" not in str(caught.value)
    assert _embedded_count(project) == 2

    monkeypatch.setattr(DuckDBAdapter, "materialize_incremental", original)
    [resumed] = run_project(project, select="document_embeddings")
    assert resumed.status is None
    assert _embedded_count(project) == DOCUMENTS


def test_overlap_publishes_prior_window_when_next_preparation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #432: a reuse failure must not strand the preceding window."""
    project = _project(tmp_path, flush_every=2, overlap_publication=True)
    run_project(project)
    original_rows_for = _EmbeddingReuseReader.rows_for
    original_publish = DuckDBAdapter.materialize_incremental
    lookups = 0
    publications = 0

    def fail_second_reuse(
        self: _EmbeddingReuseReader, text_hashes: Sequence[str], **kwargs: Any
    ) -> dict[str, dict[str, Any]]:
        nonlocal lookups
        lookups += 1
        if lookups == 2:
            raise ValueError("reuse failed")
        return original_rows_for(self, text_hashes, **kwargs)

    def count_publication(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal publications
        if args[0] == "document_embeddings":
            publications += 1
        return original_publish(self, *args, **kwargs)

    monkeypatch.setattr(_EmbeddingReuseReader, "rows_for", fail_second_reuse)
    monkeypatch.setattr(DuckDBAdapter, "materialize_incremental", count_publication)
    with pytest.raises(ValueError, match="reuse failed"):
        run_project(project, select="document_embeddings", reprocess_all=True)

    assert lookups == 2
    assert publications == 1


# ─── cadence must not change content ────────────────────────────────────────


def test_flush_size_does_not_change_the_output(tmp_path: Path) -> None:
    """`flush_every` is an execution knob. A corpus embedded in one flush and
    the same corpus embedded in seven must come out identical, or the knob is
    silently a correctness setting."""
    columns = (
        "SELECT chunk_id, embedding, embedding_input_hash, embedding_config_hash "
        'FROM "db".docs.document_embeddings ORDER BY chunk_id'
    )

    def _run(flush_every: int) -> list[tuple[Any, ...]]:
        project = _project(tmp_path / f"f{flush_every}", flush_every=flush_every)
        run_project(project)
        return _query(project, columns)

    one_at_a_time = _run(1)
    two_at_a_time = _run(2)
    all_at_once = _run(1000)

    assert len(one_at_a_time) == DOCUMENTS
    assert one_at_a_time == two_at_a_time == all_at_once


def test_flush_every_does_not_move_code_version(tmp_path: Path) -> None:
    """A changed code_version re-embeds every existing corpus at provider
    prices, silently, because the run still succeeds. Adding this option must
    not do that, and neither must changing it."""
    from stel.config.model import EmbedConfig
    from stel.versioning import compute_code_version

    def _version(flush_every: int) -> str:
        return compute_code_version(
            extraction=None,
            transform=None,
            embed=EmbedConfig(
                provider="deterministic",
                model="contract-v1",
                dimensions=4,
                flush_every=flush_every,
            ),
            project_dir=tmp_path,
        )

    assert _version(1) == _version(5000) == _version(100_000)


# ─── memory is the other half of the incident ───────────────────────────────


def test_publications_are_bounded_by_flush_every(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Peak memory is one flush, not the corpus. Asserted where it is
    observable: no single publication may carry more rows than `flush_every`.

    The old shape held every row, every vector, and a DataFrame over both at
    once; a test that only checked the final row count passed happily while
    doing that.
    """
    from stel.adapters.duckdb import DuckDBAdapter

    heights: list[int] = []
    # Both entry points: on a first run the target does not exist yet, so the
    # opening flush replaces the table and every later one merges into it.
    # Watching only the incremental path would miss the first flush entirely.
    originals = {
        "materialize_full": DuckDBAdapter.materialize_full,
        "materialize_incremental": DuckDBAdapter.materialize_incremental,
    }

    def _spy(name: str) -> Any:
        original = originals[name]

        def spy(self: Any, table: str, frame: Any, **kwargs: Any) -> Any:
            if table == "document_embeddings":
                heights.append(frame.height)
            return original(self, table, frame, **kwargs)

        return spy

    for name in originals:
        monkeypatch.setattr(DuckDBAdapter, name, _spy(name))
    project = _project(tmp_path, flush_every=2)

    run_project(project)

    assert heights, "the embed model never published"
    assert max(heights) <= 2
    assert sum(heights) == DOCUMENTS


# ─── review follow-ups (PR #402) ────────────────────────────────────────────


def test_a_column_null_in_the_first_flush_does_not_break_a_later_one(
    tmp_path: Path,
) -> None:
    """Every flush frame is built with a schema fixed for the whole run.

    Inferring each frame from its own rows lets a passthrough column that
    happens to be all-NULL in the opening flush create the target column from
    `Null`. The later flush carrying real values then fails on conversion —
    after its provider calls have been paid for, which is precisely the loss
    this issue exists to stop.
    """
    project = _project(tmp_path, flush_every=2)
    # `note` is absent from the first four documents and present afterwards,
    # so with flush_every=2 the first two flushes see nothing but NULL.
    (project / "models" / "documents.yml").write_text(
        (project / "models" / "documents.yml")
        .read_text(encoding="utf-8")
        .replace("fields: [title, body]", "fields: [title, body, note]"),
        encoding="utf-8",
    )
    for index in range(DOCUMENTS):
        payload: dict[str, Any] = {"title": f"Release {index}", "body": f"body {index}"}
        if index >= 4:
            payload["note"] = f"note {index}"
        (project / "data" / f"doc{index}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    run_project(project)

    notes = _query(
        project,
        'SELECT note FROM "db".docs.document_embeddings ORDER BY chunk_id',
    )
    assert len(notes) == DOCUMENTS
    assert sum(1 for note in notes if note[0] is not None) == DOCUMENTS - 4


def test_a_list_column_passes_through_as_a_list(tmp_path: Path) -> None:
    """It was turned into JSON text, which does not fit a list column, so every
    value became NULL. A search index that filters on `access_groups` then had
    none to filter on (issue #1086)."""
    project = _project(tmp_path, flush_every=2)
    (project / "transforms").mkdir()
    (project / "transforms" / "grouped.py").write_text(
        "import polars as pl\n\n\ndef run(deps):\n"
        "    return deps['document_chunks'].with_columns(\n"
        "        pl.lit(['eng', 'platform']).alias('access_groups')\n    )\n",
        encoding="utf-8",
    )
    models = project / "models" / "documents.yml"
    models.write_text(
        models.read_text(encoding="utf-8").replace(
            "    depends_on: [ref('document_chunks')]\n",
            "    depends_on: [ref('grouped')]\n",
        )
        + "  - name: grouped\n    depends_on: [ref('document_chunks')]\n"
        "    transform: {type: python, module: transforms.grouped}\n"
        "    materialization: full\n",
        encoding="utf-8",
    )

    run_project(project)

    groups = _query(project, 'SELECT access_groups FROM "db".docs.document_embeddings')
    assert groups == [(["eng", "platform"],)] * DOCUMENTS


def test_a_warehouse_failure_is_not_reported_as_a_provider_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publication errors and provider errors take different sanitizers.
    Routing a warehouse error through the provider path hands its raw text to
    the fallback, and that text can quote the offending row and the SQL."""
    from stel.adapters.duckdb import DuckDBAdapter

    secret = "row value 123-45-6789 in INSERT INTO"

    def exploding(self: Any, *args: Any, **kwargs: Any) -> Any:
        del self, args, kwargs
        raise ValueError(secret)

    project = _project(tmp_path, flush_every=2)
    run_project(project, select="document_registry")
    run_project(project, select="document_chunks")
    monkeypatch.setattr(DuckDBAdapter, "materialize_full", exploding)
    monkeypatch.setattr(DuckDBAdapter, "materialize_incremental", exploding)

    with pytest.raises(RunError) as caught:
        run_project(project, select="document_embeddings")

    assert secret not in str(caught.value)
    assert "provider execution failed" not in str(caught.value)


# ─── the resume path is bounded (issue #401 follow-up) ──────────────────────


def test_resume_never_reads_the_whole_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fix for the accumulate-everything run made a second wall reachable:
    on resume, the old code read the entire existing target -- vectors
    included -- into Python dicts before the first provider call. ~25KB per
    768-dim row is ~90GB at 3.6M chunks, on a path only reachable once the
    corpus has already proven itself that large.

    Asserted where it is observable: a resume may read the target only
    through zero-row schema probes and projected snapshot reads, never as a
    full read_table materialization.
    """
    from stel.adapters.duckdb import DuckDBAdapter

    project = _project(tmp_path, flush_every=2)
    run_project(project)  # first run publishes the target

    full_reads: list[str] = []
    original = DuckDBAdapter.read_table

    def spy(self: Any, table: str, *, limit: int | None = None) -> Any:
        if table == "document_embeddings" and limit != 0:
            full_reads.append(table)
        return original(self, table, limit=limit)

    monkeypatch.setattr(DuckDBAdapter, "read_table", spy)
    # Touch one chunk's text so the resume has real work to do.
    connection = duckdb.connect(str(project / "target" / "db.duckdb"))
    try:
        connection.execute(
            "UPDATE \"db\".docs.document_chunks SET text = 'revised' "
            "WHERE chunk_id = (SELECT min(chunk_id) FROM \"db\".docs.document_chunks)"
        )
    finally:
        connection.close()

    run_project(project, select="document_embeddings")

    assert full_reads == []


def test_a_fresh_run_never_reads_the_whole_upstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The input half of the same wall (issue #410). #401 streamed the output
    and #407 bounded the resume lookup, but a fresh run still did
    `read_table(upstream)` -- one `SELECT *` into one frame -- before anything
    else happened. On the 3.6M-chunk corpus memory climbed ~1.2GiB/min for six
    minutes with zero flushes committed and zero provider calls made: a 10GiB
    container would have been OOM-killed at read time, before any of the flush
    machinery engaged.

    Asserted the same way the resume guard is: the upstream may be touched
    only by a zero-row schema probe and by streamed snapshot reads, never as a
    full read_table materialization.
    """
    from stel.adapters.duckdb import DuckDBAdapter

    project = _project(tmp_path, flush_every=2)
    run_project(project, select="document_registry")
    run_project(project, select="document_chunks")

    full_reads: list[str] = []
    original = DuckDBAdapter.read_table

    def spy(self: Any, table: str, *, limit: int | None = None) -> Any:
        if table == "document_chunks" and limit != 0:
            full_reads.append(table)
        return original(self, table, limit=limit)

    monkeypatch.setattr(DuckDBAdapter, "read_table", spy)
    run_project(project, select="document_embeddings")  # fresh: no prior target

    assert full_reads == []
    assert _embedded_count(project) == DOCUMENTS


def test_streaming_the_input_preserves_input_fingerprints(tmp_path: Path) -> None:
    """The upgrade hazard #410 has to clear before it is worth shipping.

    `input_fingerprint` is a hash of the *whole* upstream record, and
    incremental state compares against it. If reading the upstream in Arrow
    batches produced even subtly different Python values than reading it whole
    -- a dtype widened, a datetime unit shifted -- every existing embed model
    would silently re-embed its entire corpus on upgrade. That failure is
    metered provider spend and it raises nothing, so it is pinned here rather
    than left to the end-to-end tests, which only ever exercise one path.
    """
    from stel.adapters.duckdb import DuckDBAdapter, DuckDBWarehouseConfig
    from stel.hashing import canonical_fingerprint

    project = _project(tmp_path, flush_every=2)
    run_project(project, select="document_registry")
    run_project(project, select="document_chunks")

    config = DuckDBWarehouseConfig(
        path=project / "target" / "db.duckdb", schema_name="docs"
    )
    with DuckDBAdapter(config) as adapter:
        whole = adapter.read_table("document_chunks")
        # The dtypes the output schema is now built from must survive a
        # zero-row read, or a passthrough column lands in the target as the
        # wrong type.
        assert dict(adapter.read_table("document_chunks", limit=0).schema) == dict(
            whole.schema
        )

        def _fingerprint(record: dict[str, Any]) -> str:
            return canonical_fingerprint(
                record, domain="embedding-input-row", version=1
            )

        read_whole = {
            str(row["chunk_id"]): _fingerprint(row)
            for row in whole.iter_rows(named=True)
        }
        streamed: dict[str, str] = {}
        with adapter.table_snapshot("document_chunks", batch_size=2) as snapshot:
            for batch in snapshot:
                frame = pl.from_arrow(batch)
                assert isinstance(frame, pl.DataFrame)
                for row in frame.iter_rows(named=True):
                    streamed[str(row["chunk_id"])] = _fingerprint(row)

    assert read_whole  # the corpus is not empty, or this proves nothing
    assert streamed == read_whole


def test_a_duplicate_upstream_id_still_fails_before_any_provider_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Id validation moved into a streamed pass; it must stay *ahead* of the
    embedding loop. Folding it into the loop would turn a contract violation
    in the last batch into a failure the operator pays for the whole corpus to
    discover."""
    project = _project(tmp_path, flush_every=2)
    run_project(project, select="document_registry")
    run_project(project, select="document_chunks")

    connection = duckdb.connect(str(project / "target" / "db.duckdb"))
    try:
        connection.execute(
            'INSERT INTO "db".docs.document_chunks '
            'SELECT * FROM "db".docs.document_chunks LIMIT 1'
        )
    finally:
        connection.close()

    calls = 0
    original = DeterministicEmbeddingProvider._embed

    def counted(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DeterministicEmbeddingProvider, "_embed", counted)

    with pytest.raises(RunError, match="duplicate"):
        run_project(project, select="document_embeddings")
    assert calls == 0


def test_resume_still_reuses_vectors_for_metadata_only_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole-target load existed to serve vector reuse. The bounded
    per-window lookup must keep serving it, or every metadata-only change
    becomes a paid re-embedding -- correct output, silent cost."""
    project = _project(tmp_path, flush_every=2)
    run_project(project)

    # A run over an unchanged corpus: everything skips via state, no provider
    # calls, no reuse needed. Then force fingerprints to move without moving
    # text, which is exactly the reuse case: state misses, text hash matches.
    calls = {"n": 0}
    original = DeterministicEmbeddingProvider._embed

    def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DeterministicEmbeddingProvider, "_embed", counting)
    connection = duckdb.connect(str(project / "target" / "db.duckdb"))
    try:
        # Mutate an existing passthrough column so every fingerprint moves
        # while every text hash stays put -- the exact reuse case.
        connection.execute(
            "UPDATE \"db\".docs.document_chunks SET title = title || ' (reclassified)'"
        )
    finally:
        connection.close()

    [result] = run_project(project, select="document_embeddings")

    # Every row was re-fingerprinted, none re-embedded.
    assert result.documents_processed == DOCUMENTS
    assert calls["n"] == 0
    assert result.metrics["cache_hits"] == DOCUMENTS


def test_a_rekeyed_corpus_reuses_every_vector_it_already_paid_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The incident #665 was filed for: an id-space change re-paid for 3.67M
    chunks of unchanged text.

    astrolabe's SEC corpus moved its embedding identity onto `context_id` (an
    agent_context wrapper hop). The text was byte-identical and its
    `embedding_input_hash` unchanged, but reuse was looked up by row id, so
    every vector missed and the corpus was embedded about 1.9 times -- ~$195
    against a ~$100 single pass.

    Here every chunk id changes and no text does. Keyed by content, that is
    a full-reuse run with no provider call at all.
    """
    project = _project(tmp_path, flush_every=2)
    run_project(project)

    calls = {"n": 0}
    original = DeterministicEmbeddingProvider._embed

    def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DeterministicEmbeddingProvider, "_embed", counting)
    connection = duckdb.connect(str(project / "target" / "db.duckdb"))
    try:
        # A new id space over identical text: every state key misses and no
        # row in the target can be found by id any more.
        connection.execute(
            'UPDATE "db".docs.document_chunks SET chunk_id = chunk_id || \'-rekeyed\''
        )
    finally:
        connection.close()

    # The re-key is announced: without `accept_reprocess` the guard refuses an
    # embed job whose published ids were all replaced (issue #833).
    [result] = run_project(
        project, select="document_embeddings", accept_reprocess=True
    )

    assert result.documents_processed == DOCUMENTS
    assert calls["n"] == 0
    assert result.metrics["cache_hits"] == DOCUMENTS
    assert result.metrics["provider_calls"] == 0


def test_same_text_under_a_different_config_is_not_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one check that stayed load-bearing when reuse became content-keyed.

    Looking up by `embedding_input_hash` makes the old
    `embedding_input_hash == text_hash` comparison true by construction, so
    `embedding_config_hash` is now the *only* thing standing between a
    matching text and a vector produced under a different embedding
    configuration. Same text, different config, must still be a paid
    re-embed (issue #665).
    """
    project = _project(tmp_path, flush_every=2)
    run_project(project)

    calls = {"n": 0}
    original = DeterministicEmbeddingProvider._embed

    def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DeterministicEmbeddingProvider, "_embed", counting)
    connection = duckdb.connect(str(project / "target" / "db.duckdb"))
    try:
        # Text hashes stay correct; the recorded configuration does not. The
        # id change is only there to make state miss so reuse is consulted.
        connection.execute(
            'UPDATE "db".docs.document_embeddings '
            "SET embedding_config_hash = 'a-different-configuration'"
        )
        connection.execute(
            'UPDATE "db".docs.document_chunks SET chunk_id = chunk_id || \'-rekeyed\''
        )
    finally:
        connection.close()

    [result] = run_project(
        project, select="document_embeddings", accept_reprocess=True
    )

    assert calls["n"] == DOCUMENTS
    assert result.metrics["cache_hits"] == 0
    assert result.metrics["provider_calls"] == DOCUMENTS


def test_a_text_the_target_lacks_costs_no_vector_read(tmp_path: Path) -> None:
    """New text must not open a read of the vector column (issues #665/#664).

    The id/hash index is in memory, so a hash the target does not hold is
    answered without a warehouse round trip. That matters because the
    projection those reads pull is almost entirely the 768-float vector
    column -- 21.3 GiB per lookup job on astrolabe's corpus.
    """
    from stel.adapters import create_adapter, parse_warehouse_config
    from stel.config.model import EmbedConfig
    from stel.execution.embed import _EmbeddingReuseReader
    from stel.timing import PhaseTimings

    config = parse_warehouse_config(
        {"type": "duckdb", "path": str(tmp_path / "w.duckdb"), "schema": "docs"}
    )
    with create_adapter(config) as adapter:
        adapter.materialize_full(
            "emb",
            pl.DataFrame(
                {
                    "chunk_id": ["a"],
                    "embedding_input_hash": ["held"],
                    "embedding_config_hash": ["config-hash"],
                    "embedding": [[0.1]],
                    "embedded_at": ["2026-08-30T00:00:00+00:00"],
                }
            ),
        )
        reader = _EmbeddingReuseReader(
            adapter,
            "emb",
            config=EmbedConfig(
                provider="deterministic",
                model="m",
                dimensions=1,
                id_field="chunk_id",
                vector_field="embedding",
            ),
            config_hash="config-hash",
            pruning=NO_LAYOUT_PRUNING,
            timings=PhaseTimings(),
        )

        opens = {"n": 0}
        original_snapshot = adapter.table_snapshot

        @contextmanager
        def counting_snapshot(*args: Any, **kwargs: Any) -> Iterator[Any]:
            opens["n"] += 1
            with original_snapshot(*args, **kwargs) as snapshot:
                yield snapshot

        adapter.table_snapshot = counting_snapshot  # type: ignore[method-assign]

        assert reader.rows_for(["absent", "also-absent"]) == {}
        assert opens["n"] == 0

        # Positive control: a hash the target does hold is worth the read.
        assert set(reader.rows_for(["held"])) == {"held"}
        assert opens["n"] == 1


# ─── the run budget can finally see embed spend ─────────────────────────────


def test_a_budget_stop_is_graceful_and_resumable(tmp_path: Path) -> None:
    """Embeds were the only provider-spending stage the run budget could not
    gate: --max-cost stopped extraction and llm calls while a Vertex embed
    run spent freely. And a cap is only worth having if hitting it behaves
    like a crash at the same point -- published windows stay, state covers
    exactly them, and raising the cap resumes for the remainder.
    """
    project = _project(tmp_path, flush_every=2)
    profiles = project / "profiles.yml"
    profiles.write_text(
        profiles.read_text(encoding="utf-8")
        + "      llm:\n"
        "        provider: deterministic\n"
        "        model: deterministic-v1\n"
        "        budget:\n"
        "          max_api_calls: 4\n",
        encoding="utf-8",
    )
    run_project(project, select="document_registry")
    run_project(project, select="document_chunks")

    [capped] = run_project(project, select="document_embeddings")

    assert capped.status == "budget_exceeded"
    assert any("BudgetExceededError" in error for error in capped.errors)
    # Two windows of two landed before the cap; nothing after it mutated.
    assert _embedded_count(project) == 4

    profiles.write_text(
        profiles.read_text(encoding="utf-8").replace(
            "max_api_calls: 4", "max_api_calls: 100"
        ),
        encoding="utf-8",
    )
    [resumed] = run_project(project, select="document_embeddings")

    assert resumed.status is None
    assert resumed.metrics["provider_calls"] == DOCUMENTS - 4
    assert _embedded_count(project) == DOCUMENTS


# ─── review follow-ups (PR #407) ────────────────────────────────────────────


def test_headroom_reserves_every_split_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A provider may fan one logical batch into many billed requests --
    Vertex issues one per text for gemini-embedding models. Reserving one
    slot per batch would let max_api_calls: 1 admit all of them before the
    charge lands; the reservation must match what the provider says it will
    bill."""
    monkeypatch.setattr(
        DeterministicEmbeddingProvider,
        "estimate_provider_requests",
        lambda self, request: len(request.texts),
    )
    project = _project(tmp_path, flush_every=7)
    # batch_size 7 in one window; a fan-out-aware reservation of 7 must trip
    # a cap of 4 BEFORE the first call, so nothing is billed at all.
    model_path = project / "models" / "documents.yml"
    model_path.write_text(
        model_path.read_text(encoding="utf-8").replace(
            "batch_size: 1", "batch_size: 7"
        ),
        encoding="utf-8",
    )
    profiles = project / "profiles.yml"
    profiles.write_text(
        profiles.read_text(encoding="utf-8")
        + "      llm:\n"
        "        provider: deterministic\n"
        "        model: deterministic-v1\n"
        "        budget:\n"
        "          max_api_calls: 4\n",
        encoding="utf-8",
    )
    run_project(project, select="document_registry")
    run_project(project, select="document_chunks")

    [capped] = run_project(project, select="document_embeddings")

    assert capped.status == "budget_exceeded"
    assert capped.metrics["provider_calls"] == 0
    # Nothing was billed, so nothing was published -- not even the table.
    tables = _query(
        project,
        "SELECT table_name FROM duckdb_tables() "
        "WHERE table_name = 'document_embeddings'",
    )
    assert tables == []


def test_a_budget_stop_does_not_claim_deletions_it_skipped(
    tmp_path: Path,
) -> None:
    """The budget stop skips the removed-row deletion pass; the result must
    say zero, not the plan. A manifest claiming mutations that did not occur
    is the kind of lie an operator acts on."""
    project = _project(tmp_path, flush_every=2)
    run_project(project)
    connection = duckdb.connect(str(project / "target" / "db.duckdb"))
    try:
        # Remove one upstream chunk and change two rows' text, so the run has
        # a deletion to plan and enough provider work for a cap of 1 (the
        # ledger's floor) to trip mid-window, before the deletion pass.
        connection.execute(
            'DELETE FROM "db".docs.document_chunks WHERE chunk_id = '
            '(SELECT min(chunk_id) FROM "db".docs.document_chunks)'
        )
        connection.execute(
            "UPDATE \"db\".docs.document_chunks SET text = 'revised-' || chunk_id "
            "WHERE chunk_id IN (SELECT chunk_id FROM \"db\".docs.document_chunks "
            "ORDER BY chunk_id DESC LIMIT 2)"
        )
    finally:
        connection.close()
    profiles = project / "profiles.yml"
    profiles.write_text(
        profiles.read_text(encoding="utf-8")
        + "      llm:\n"
        "        provider: deterministic\n"
        "        model: deterministic-v1\n"
        "        budget:\n"
        "          max_api_calls: 1\n",
        encoding="utf-8",
    )

    [capped] = run_project(project, select="document_embeddings")

    assert capped.status == "budget_exceeded"
    assert capped.documents_deleted == 0
    # The removed row is still in the target, consistent with the report.
    assert _embedded_count(project) == DOCUMENTS

    profiles.write_text(
        profiles.read_text(encoding="utf-8").replace(
            "max_api_calls: 1", "max_api_calls: 100"
        ),
        encoding="utf-8",
    )
    [resumed] = run_project(project, select="document_embeddings")

    assert resumed.documents_deleted == 1
    assert _embedded_count(project) == DOCUMENTS - 1


def test_a_decimal_id_degrades_to_no_reuse_instead_of_failing(
    tmp_path: Path,
) -> None:
    """The read-predicate contract carries strings, numbers, bools, and
    temporals -- not decimal.Decimal, which a DuckDB DECIMAL or BigQuery
    NUMERIC id column produces. The old whole-target dict handled those ids,
    so the bounded path must not turn them into a failed resume: it skips
    reuse for such rows (a paid re-embed, same price as changed text), never
    an error."""
    from stel.adapters import create_adapter, parse_warehouse_config
    from stel.config.model import EmbedConfig
    from stel.execution.embed import _EmbeddingReuseReader
    from stel.timing import PhaseTimings

    config = parse_warehouse_config(
        {"type": "duckdb", "path": str(tmp_path / "w.duckdb"), "schema": "docs"}
    )
    with create_adapter(config) as adapter:
        adapter.execute(
            'CREATE TABLE "w".docs.emb ('
            "chunk_id DECIMAL(10, 2), embedding_input_hash VARCHAR, "
            "embedding_config_hash VARCHAR, embedding DOUBLE[], "
            "embedded_at VARCHAR)"
        )
        adapter.execute(
            "INSERT INTO \"w\".docs.emb VALUES (1.50, 'h', 'g', [0.1], 't')"
        )
        reader = _EmbeddingReuseReader(
            adapter,
            "emb",
            config=EmbedConfig(
                provider="deterministic", model="m", dimensions=1,
                id_field="chunk_id", vector_field="embedding",
            ),
            config_hash="g",
            pruning=NO_LAYOUT_PRUNING,
            timings=PhaseTimings(),
        )

        assert reader.target_key("1.50") is not None
        # Asked by the row's text hash, which the index does resolve --
        # to a Decimal key the predicate contract cannot carry. Passing
        # the record id here would answer {} for the wrong reason (#665).
        assert reader.rows_for(["h"]) == {}


def test_a_stale_config_row_cannot_shadow_a_usable_one(tmp_path: Path) -> None:
    """One representative id per text hash must be a *usable* one (#671 review).

    A target can hold the same text twice under two embedding configurations:
    duplicate text (SEC filings repeat risk-factor language), plus a config
    change, plus a publish interrupted partway. Indexing one representative
    per hash without filtering by config kept whichever row the unordered
    scan saw last -- and when that was the old-config row, the lookup fetched
    it, the caller rejected it, and stel paid to re-embed text the target
    already held a current vector for.

    The usable row is listed *first* and the stale one last, deliberately: a
    dict that keeps the last writer therefore keeps the stale row when the
    config filter is removed, and this test fails. Written the other way
    round it passed with the filter gone -- the mutation check caught that
    before the ordering was fixed.
    """
    from stel.adapters import create_adapter, parse_warehouse_config
    from stel.config.model import EmbedConfig
    from stel.execution.embed import _EmbeddingReuseReader
    from stel.timing import PhaseTimings

    config = parse_warehouse_config(
        {"type": "duckdb", "path": str(tmp_path / "w.duckdb"), "schema": "docs"}
    )
    with create_adapter(config) as adapter:
        adapter.materialize_full(
            "emb",
            pl.DataFrame(
                {
                    "chunk_id": ["usable", "stale"],
                    "embedding_input_hash": ["shared", "shared"],
                    "embedding_config_hash": ["current-config", "old-config"],
                    "embedding": [[0.1], [0.9]],
                    "embedded_at": ["2026-08-01T00:00:00+00:00"] * 2,
                }
            ),
        )
        reader = _EmbeddingReuseReader(
            adapter,
            "emb",
            config=EmbedConfig(
                provider="deterministic",
                model="m",
                dimensions=1,
                id_field="chunk_id",
                vector_field="embedding",
            ),
            config_hash="current-config",
            pruning=NO_LAYOUT_PRUNING,
            timings=PhaseTimings(),
        )

        row = reader.rows_for(["shared"])["shared"]
        assert row["chunk_id"] == "usable"
        assert row["embedding_config_hash"] == "current-config"
        # Both rows still answer for removals: the index filter narrows what
        # can be *reused*, never what the target is known to contain.
        assert reader.target_key("stale") is not None


def test_reuse_reader_retries_complete_mutable_target_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stel.adapters import (
        TableSnapshotGenerationChangedError,
        create_adapter,
        parse_warehouse_config,
    )
    from stel.config.model import EmbedConfig
    from stel.execution.embed import _EmbeddingReuseReader
    from stel.timing import PhaseTimings

    config = parse_warehouse_config(
        {"type": "duckdb", "path": str(tmp_path / "w.duckdb"), "schema": "docs"}
    )
    with create_adapter(config) as adapter:
        adapter.materialize_full(
            "emb",
            pl.DataFrame(
                {
                    "chunk_id": ["a"],
                    "embedding_input_hash": ["input-hash"],
                    "embedding_config_hash": ["config-hash"],
                    "embedding": [[0.1]],
                    "embedded_at": ["2026-08-30T00:00:00+00:00"],
                }
            ),
        )
        original_snapshot = adapter.table_snapshot
        snapshot_calls = 0
        changing_calls = {1, 3}

        @contextmanager
        def changing_snapshot(*args: Any, **kwargs: Any) -> Iterator[Any]:
            nonlocal snapshot_calls
            snapshot_calls += 1
            this_call = snapshot_calls
            with original_snapshot(*args, **kwargs) as snapshot:
                yield snapshot
            if this_call in changing_calls:
                raise TableSnapshotGenerationChangedError(
                    "simulated target generation change"
                )

        monkeypatch.setattr(adapter, "table_snapshot", changing_snapshot)
        reader = _EmbeddingReuseReader(
            adapter,
            "emb",
            config=EmbedConfig(
                provider="deterministic",
                model="m",
                dimensions=1,
                id_field="chunk_id",
                vector_field="embedding",
            ),
            config_hash="config-hash",
            pruning=NO_LAYOUT_PRUNING,
            timings=PhaseTimings(),
        )

        assert snapshot_calls == 2
        # Asked by text hash and answered by text hash: the row id 'a'
        # is how the row is fetched, not how it is looked up (#665).
        row = reader.rows_for(["input-hash"])["input-hash"]
        assert row["chunk_id"] == "a"
        assert snapshot_calls == 4

        changing_calls.update({5, 6, 7})
        with pytest.raises(
            TableSnapshotGenerationChangedError,
            match="simulated target generation change",
        ):
            reader.rows_for(["input-hash"])
        assert snapshot_calls == 7


# ─── the reuse lookup is scoped to the found rows' layout values (issue #664) ─


@contextmanager
def _layout_target(
    tmp_path: Path, *, hashes: tuple[str, str, str] = ("ha", "hb", "hc")
) -> Iterator[Any]:
    """A DuckDB embed target with two layout columns beside the reuse columns:
    DuckDB has no layout of its own, so the pruning is handed to the reader
    directly, and DuckDB executes the predicates for real."""
    from stel.adapters import create_adapter, parse_warehouse_config

    config = parse_warehouse_config(
        {"type": "duckdb", "path": str(tmp_path / "w.duckdb"), "schema": "docs"}
    )
    with create_adapter(config) as adapter:
        adapter.materialize_full(
            "emb",
            pl.DataFrame(
                {
                    "chunk_id": ["a", "b", "c"],
                    "filing_date": [date(2026, 1, 5), date(2026, 2, 9), date(2026, 3, 1)],
                    "symbol": ["AAPL", "MSFT", "AAPL"],
                    "embedding_input_hash": list(hashes),
                    "embedding_config_hash": ["g", "g", "g"],
                    "embedding": [[0.1], [0.2], [0.3]],
                    "embedded_at": ["t", "t", "t"],
                }
            ),
        )
        yield adapter


def _layout_reader(
    adapter: Any, pruning: LayoutPruningColumns, **kwargs: Any
) -> Any:
    from stel.config.model import EmbedConfig
    from stel.execution.embed import _EmbeddingReuseReader
    from stel.timing import PhaseTimings

    return _EmbeddingReuseReader(
        adapter,
        "emb",
        config=EmbedConfig(
            provider="deterministic",
            model="m",
            dimensions=1,
            id_field="chunk_id",
            vector_field="embedding",
        ),
        config_hash="g",
        pruning=pruning,
        timings=PhaseTimings(),
        **kwargs,
    )


def _capture_predicates(adapter: Any, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    captured: list[Any] = []
    original_snapshot = adapter.table_snapshot

    @contextmanager
    def recording(*args: Any, **kwargs: Any) -> Iterator[Any]:
        captured.append(kwargs.get("predicate"))
        with original_snapshot(*args, **kwargs) as snapshot:
            yield snapshot

    monkeypatch.setattr(adapter, "table_snapshot", recording)
    return captured


def test_a_reuse_lookup_is_scoped_to_the_layout_of_the_rows_it_fetches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #664: a keyed read of a column that is neither the partition nor
    a clustering key scans the whole column (21 GiB per lookup on the SEC
    table). The lookup now also carries a range over the partition column and
    value lists over the clustering columns -- built from the values the
    *found rows* hold, recorded in the key pass.

    That source is the point. Reuse is content-addressed (#665), so a hit is
    often another row than the one asking, under other layout values: here
    the window wants texts `ha` and `hb`, held by an AAPL row in January and
    an MSFT row in February. Predicates built from the asking window's own
    values would have pruned one of them away and paid to re-embed it; built
    from the fetched rows they span both, and both are found."""
    from stel.adapters import ReadPredicate, ReadPredicateOperator

    with _layout_target(tmp_path) as adapter:
        captured = _capture_predicates(adapter, monkeypatch)
        reader = _layout_reader(adapter, LayoutPruningColumns("filing_date", ("symbol",)))
        found = reader.rows_for(["ha", "hb"])
        assert set(found) == {"ha", "hb"}
        assert found["hb"]["chunk_id"] == "b"

        [lookup] = [p for p in captured if p is not None]
        assert list(lookup) == [
            ReadPredicate("chunk_id", ReadPredicateOperator.IN, ("a", "b")),
            ReadPredicate(
                "filing_date", ReadPredicateOperator.GREATER_THAN_OR_EQUAL, date(2026, 1, 5)
            ),
            ReadPredicate(
                "filing_date", ReadPredicateOperator.LESS_THAN_OR_EQUAL, date(2026, 2, 9)
            ),
            ReadPredicate("symbol", ReadPredicateOperator.IN, ("AAPL", "MSFT")),
        ]


def test_scoped_reuse_reads_only_the_windows_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #761: an older content match must not widen the vector read."""
    from stel.adapters import ReadPredicate, ReadPredicateOperator

    cutoff = ReadPredicate(
        "filing_date", ReadPredicateOperator.GREATER_THAN_OR_EQUAL, date(2026, 2, 1)
    )
    with _layout_target(tmp_path) as adapter:
        captured = _capture_predicates(adapter, monkeypatch)
        reader = _layout_reader(
            adapter,
            LayoutPruningColumns("filing_date", ("symbol",)),
            read_predicates=(cutoff,),
        )
        found = reader.rows_for(
            ["ha", "hb", "hc"],
            upstream_rows=[{"filing_date": date(2026, 3, 1), "symbol": "AAPL"}],
        )

    assert set(found) == {"hc"}
    key_scan, lookup = captured
    assert key_scan == (cutoff,)
    assert ReadPredicate("chunk_id", ReadPredicateOperator.IN, ("c",)) in lookup
    assert ReadPredicate(
        "filing_date", ReadPredicateOperator.GREATER_THAN_OR_EQUAL, date(2026, 3, 1)
    ) in lookup
    assert ReadPredicate("symbol", ReadPredicateOperator.IN, ("AAPL",)) in lookup


def test_scoped_reuse_selects_a_duplicate_inside_each_window(tmp_path: Path) -> None:
    """Issue #761: a copy in another layout must not shadow an in-window copy."""
    from stel.adapters import ReadPredicate, ReadPredicateOperator

    cutoff = ReadPredicate(
        "filing_date", ReadPredicateOperator.GREATER_THAN_OR_EQUAL, date(2026, 2, 1)
    )
    with _layout_target(tmp_path, hashes=("ha", "shared", "shared")) as adapter:
        reader = _layout_reader(
            adapter,
            LayoutPruningColumns("filing_date", ("symbol",)),
            read_predicates=(cutoff,),
        )
        for expected, symbol, bounds in (
            ("b", "MSFT", (date(2026, 2, 8), date(2026, 2, 10))),
            ("c", "AAPL", (date(2026, 3, 1),)),
        ):
            found = reader.rows_for(
                ["shared"],
                upstream_rows=[{"filing_date": day, "symbol": symbol} for day in bounds],
            )
            assert found["shared"]["chunk_id"] == expected


def test_a_layout_column_the_target_lacks_is_dropped_from_the_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The layout is declared on the model; the predicates run against the
    target. A clustering column declared after the target was built would
    fail the key pass and every lookup at snapshot open, so the reader keeps
    only the layout columns the target actually has."""
    from stel.adapters import ReadPredicate, ReadPredicateOperator

    with _layout_target(tmp_path) as adapter:
        captured = _capture_predicates(adapter, monkeypatch)
        reader = _layout_reader(
            adapter, LayoutPruningColumns("filing_date", ("symbol", "form_type"))
        )
        found = reader.rows_for(["ha"])
        assert set(found) == {"ha"}
        [lookup] = [p for p in captured if p is not None]
        assert [p.column for p in lookup] == [
            "chunk_id",
            "filing_date",
            "filing_date",
            "symbol",
        ]
        assert ReadPredicate("symbol", ReadPredicateOperator.IN, ("AAPL",)) in lookup


# ─── windows are cut in layout order (issue #749) ────────────────────────────

# Interleaved on purpose, in the order a warehouse is free to return them: each
# neighbouring pair differs in symbol and in month, so windows cut from the
# stream as it comes would span both symbols and both months.
_UNORDERED_CHUNKS = [
    ("c1", "AAPL", date(2026, 1, 5)),
    ("c2", "MSFT", date(2026, 2, 9)),
    ("c3", "AAPL", date(2026, 2, 2)),
    ("c4", "MSFT", date(2026, 1, 7)),
    ("c5", "AAPL", date(2026, 1, 6)),
    ("c6", "MSFT", date(2026, 2, 10)),
    ("c7", "AAPL", date(2026, 2, 3)),
    ("c8", "MSFT", date(2026, 1, 8)),
]
_LAYOUT_ORDERED_WINDOWS = [["c1", "c5"], ["c4", "c8"], ["c3", "c7"], ["c2", "c6"]]


def _layout_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An embed project whose upstream is the interleaved table above and whose
    target declares a layout. DuckDB declares none of its own, so the layout the
    BigQuery adapter would report for `sec_chunk_embeddings` is supplied."""
    project = _project(tmp_path, flush_every=2)
    run_project(project, select="document_registry")
    run_project(project, select="document_chunks")
    connection = duckdb.connect(str(project / "target" / "db.duckdb"))
    try:
        connection.execute(
            "CREATE OR REPLACE TABLE docs.document_chunks "
            "(chunk_id VARCHAR, text VARCHAR, filing_date DATE, symbol VARCHAR)"
        )
        connection.executemany(
            "INSERT INTO docs.document_chunks VALUES (?, ?, ?, ?)",
            [(cid, f"text {cid}", filed, symbol) for cid, symbol, filed in _UNORDERED_CHUNKS],
        )
    finally:
        connection.close()
    monkeypatch.setattr(
        DuckDBAdapter,
        "layout_pruning_columns",
        lambda self, options: LayoutPruningColumns("filing_date", ("symbol",)),
    )
    return project


def _record_windows(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The ids of each window as it publishes, in publication order."""
    windows: list[list[str]] = []
    original = FlushPublisher.publish

    def recording(self: FlushPublisher, *, state_records: Sequence[Any], **kwargs: Any) -> None:
        windows.append([record.record_key for record in state_records])
        original(self, state_records=state_records, **kwargs)

    monkeypatch.setattr(FlushPublisher, "publish", recording)
    return windows


def test_windows_are_cut_narrow_in_the_targets_layout_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #749: a 128-row window drawn from across a 3.67M-row corpus spanned
    nearly every month and dozens of symbols, so the pruned MERGE and the reuse
    read-back skipped nothing -- ~46 GiB of BigQuery per window. Read in
    partition-then-cluster order, each window is one symbol in one month, which
    is the range the batch predicates are then built from."""
    project = _layout_project(tmp_path, monkeypatch)
    windows = _record_windows(monkeypatch)

    run_project(project, select="document_embeddings")

    assert windows == _LAYOUT_ORDERED_WINDOWS
    placed = {cid: (symbol, filed) for cid, symbol, filed in _UNORDERED_CHUNKS}
    for window in windows:
        assert len({placed[cid][0] for cid in window}) == 1
        assert len({placed[cid][1].month for cid in window}) == 1


def test_a_resumed_run_cuts_the_windows_the_failed_run_had_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume has to cut the same windows (issue #749). The order ends in the
    id, so rows tied on date and symbol break the same way on every read, and
    the rows still to do keep their relative order. Without that, the windows
    after a failure would be a different cut of the same rows and could be as
    wide as the unordered ones."""
    project = _layout_project(tmp_path, monkeypatch)
    windows = _record_windows(monkeypatch)

    with pytest.MonkeyPatch.context() as failing:
        _fail_after(4, failing)
        with pytest.raises(RunError):
            run_project(project, select="document_embeddings")
    # Two windows landed; the third died mid-way and is unpublished.
    assert _embedded_count(project) == 4
    published = windows[:2]
    assert published == _LAYOUT_ORDERED_WINDOWS[:2]
    windows.clear()

    run_project(project, select="document_embeddings")

    assert windows == _LAYOUT_ORDERED_WINDOWS[2:]
    assert _embedded_count(project) == len(_UNORDERED_CHUNKS)


def _snapshot_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The keyword arguments of each `table_snapshot` open, in order."""
    calls: list[dict[str, Any]] = []
    original = DuckDBAdapter.table_snapshot

    @contextmanager
    def recording(self: Any, *args: Any, **kwargs: Any) -> Iterator[Any]:
        calls.append(kwargs)
        with original(self, *args, **kwargs) as snapshot:
            yield snapshot

    monkeypatch.setattr(DuckDBAdapter, "table_snapshot", recording)
    return calls


def test_a_run_with_no_layout_never_passes_order_by(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review of #752: embed used to hand `order_by=None` to every adapter on
    every run. An adapter or double whose `table_snapshot` predates the keyword
    would then fail a run that gains nothing from ordering. An unordered read is
    the call it always was."""
    project = _project(tmp_path, flush_every=2)
    run_project(project, select="document_registry")
    run_project(project, select="document_chunks")
    calls = _snapshot_calls(monkeypatch)

    run_project(project, select="document_embeddings")

    assert calls
    assert all("order_by" not in call for call in calls)


def test_a_layout_run_opens_its_window_read_in_layout_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _layout_project(tmp_path, monkeypatch)
    calls = _snapshot_calls(monkeypatch)

    run_project(project, select="document_embeddings")

    ordered = [call["order_by"] for call in calls if "order_by" in call]
    assert ordered == [("filing_date", "symbol", "chunk_id")]


def test_an_ordered_open_that_fails_falls_back_to_an_unordered_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Review of #752: the ordered read sorts the whole upstream, and a
    warehouse can refuse that (BigQuery's 'resources exceeded' on a wide
    result). Ordering only buys pruning; no window is wrong without it. So the
    run takes the pre-#749 read and says what that costs, rather than dying
    before it has embedded anything."""
    project = _layout_project(tmp_path, monkeypatch)
    original = DuckDBAdapter.table_snapshot
    opens: list[bool] = []

    @contextmanager
    def refusing_to_sort(self: Any, *args: Any, **kwargs: Any) -> Iterator[Any]:
        opens.append("order_by" in kwargs)
        if "order_by" in kwargs:
            raise AdapterError("simulated: result too large to sort")
        with original(self, *args, **kwargs) as snapshot:
            yield snapshot

    monkeypatch.setattr(DuckDBAdapter, "table_snapshot", refusing_to_sort)

    with caplog.at_level(logging.WARNING, logger="stel.execution.embed"):
        run_project(project, select="document_embeddings")

    assert _embedded_count(project) == len(_UNORDERED_CHUNKS)
    # The id pass opens unordered too; the window read tried ordered, then not.
    assert opens.count(True) == 1
    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "reading it unordered" in warning
    assert "simulated: result too large to sort" in warning


def test_a_failure_while_streaming_an_ordered_read_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the *open* falls back. A read that fails part-way has already
    yielded rows into a window, and re-reading unordered would hand the run
    those rows twice; the failure has to end the run."""
    project = _layout_project(tmp_path, monkeypatch)
    original = DuckDBAdapter.table_snapshot
    ordered_opens = 0

    class _FailingSnapshot:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __iter__(self) -> Iterator[Any]:
            raise AdapterError("simulated: stream broke")

    @contextmanager
    def breaking(self: Any, *args: Any, **kwargs: Any) -> Iterator[Any]:
        nonlocal ordered_opens
        with original(self, *args, **kwargs) as snapshot:
            if "order_by" in kwargs:
                ordered_opens += 1
                yield _FailingSnapshot(snapshot)
            else:
                yield snapshot

    monkeypatch.setattr(DuckDBAdapter, "table_snapshot", breaking)

    with pytest.raises(AdapterError, match="stream broke"):
        run_project(project, select="document_embeddings")

    assert ordered_opens == 1
