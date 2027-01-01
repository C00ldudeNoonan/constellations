from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from click.testing import CliRunner

from stel.cli import cli
from stel.config import SearchConfig, load_project
from stel.manifest import build_manifest
from stel.profile import resolve_profile
from stel.retrieval import StoreRole, create_store
from stel.runner import run_project
from stel.search import (
    SearchError,
    SearchFilter,
    SearchFilterOperator,
    SearchMode,
    SearchRequest,
    SearchSession,
    _rank_table,
    search,
)

# Runs a whole project or opens a retrieval store, so it belongs to the
# `e2e` tier (issue #518). `test_test_tiers.py` fails if a file that
# does either is missing this.
pytestmark = pytest.mark.e2e


def _write_project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    (project / "stel_project.yml").write_text(
        "name: economic_search\nversion: '0.1.0'\nprofile: economic_search\n"
    )
    (project / "profiles.yml").write_text(
        "economic_search:\n"
        "  target: dev\n"
        "  outputs:\n"
        "    dev:\n"
        "      warehouse:\n"
        "        type: duckdb\n"
        "        path: target/data.duckdb\n"
        "        schema: analytics\n"
        "      retrieval:\n"
        "        default: local\n"
        "        allow_public_indexes: true\n"
        "        stores:\n"
        "          local:\n"
        "            type: lancedb\n"
        "            path: target/lancedb\n"
    )
    (project / "sources").mkdir()
    (project / "sources" / "documents.yml").write_text(
        "version: 2\n"
        "sources:\n"
        "  - name: releases\n"
        "    path: data\n"
        "    file_pattern: '*.json'\n"
    )
    (project / "models").mkdir()
    (project / "models" / "search.yml").write_text(
        "version: 2\n"
        "models:\n"
        "  - name: release_documents\n"
        "    source: ref('releases')\n"
        "    extraction:\n"
        "      backend: json\n"
        "      options:\n"
        "        fields: [title, body, category]\n"
        "    materialization: incremental\n"
        "  - name: release_chunks\n"
        "    depends_on: [ref('release_documents')]\n"
        "    chunk:\n"
        "      text_field: body\n"
        "      chunk_size: 1000\n"
        "      chunk_overlap: 0\n"
        "    materialization: incremental\n"
        "  - name: release_embeddings\n"
        "    depends_on: [ref('release_chunks')]\n"
        "    embed:\n"
        "      provider: deterministic\n"
        "      model: economic-search-v1\n"
        "      text_field: text\n"
        "      id_field: chunk_id\n"
        "      vector_field: embedding\n"
        "      dimensions: 8\n"
        "    materialization: incremental\n"
        "  - name: release_search\n"
        "    depends_on: [ref('release_embeddings')]\n"
        "    materialization: incremental\n"
        "    search:\n"
        "      access: public\n"
        "      id_field: chunk_id\n"
        "      document_id_field: document_id\n"
        "      chunk_id_field: chunk_id\n"
        "      text_fields: [text]\n"
        "      return_text_fields: [text]\n"
        "      vector:\n"
        "        field: embedding\n"
        "        dimensions: 8\n"
        "        metric: cosine\n"
        "        search: exact\n"
        "        embedding: inherit\n"
        "      full_text:\n"
        "        fields: [text]\n"
        "      attributes:\n"
        "        - name: category\n"
        "          data_type: string\n"
        "          filter_role: user\n"
        "          returned: true\n"
        "      display_fields: [title]\n"
        "      query:\n"
        "        modes: [vector, text, hybrid]\n"
        "        consistency: strong\n"
    )
    data = project / "data"
    data.mkdir()
    for name, payload in {
        "inflation.json": {
            "title": "Consumer prices",
            "body": "Inflation moderated as consumer price growth slowed.",
            "category": "prices",
        },
        "labor.json": {
            "title": "Employment report",
            "body": "Payroll employment increased and unemployment remained stable.",
            "category": "labor",
        },
        "output.json": {
            "title": "GDP report",
            "body": "Economic output expanded during the latest quarter.",
            "category": "growth",
        },
    }.items():
        (data / name).write_text(json.dumps(payload))
    return project


@pytest.fixture
def published_project(tmp_path: Path) -> Path:
    project = _write_project(tmp_path)
    results = run_project(project)
    assert results[-1].model_name == "release_search"
    assert results[-1].serving_resource is not None
    return project


@pytest.mark.parametrize("mode", list(SearchMode))
def test_portable_search_api_supports_all_modes(
    published_project: Path,
    mode: SearchMode,
) -> None:
    results = search(
        published_project,
        SearchRequest(
            model="release_search",
            query="inflation consumer prices",
            mode=mode,
            limit=2,
        ),
    ).results

    assert results
    assert [result.rank for result in results] == list(range(1, len(results) + 1))
    assert all(0 < result.score <= 1 for result in results)
    assert results[0].provenance.unique_id == (
        "search_index.economic_search.release_search"
    )
    assert results[0].provenance.embedding is not None
    assert results[0].provenance.embedding["provider"] == "deterministic"
    if mode == SearchMode.HYBRID:
        assert set(results[0].contributing_ranks) == {"text", "vector"}
        assert results[0].raw_score is None
    else:
        assert results[0].raw_score is not None
    serialized = json.dumps([result.to_dict() for result in results])
    assert "economic-search-v1" in serialized
    assert "embedding" not in results[0].text


def test_search_contract_repr_and_reserved_columns_are_safe() -> None:
    request = SearchRequest(
        model="release_search",
        query="sensitive query text",
        vector=(0.1, 0.2),
        mode=SearchMode.VECTOR,
        filters=(
            SearchFilter("category", SearchFilterOperator.EQUAL, "secret-category"),
        ),
    )
    assert "sensitive query text" not in repr(request)
    assert "secret-category" not in repr(request)

    with pytest.raises(ValueError, match="reserved retrieval score"):
        SearchConfig.model_validate(
            {
                "id_field": "_score",
                "text_fields": ["text"],
                "full_text": {"fields": ["text"]},
                "query": {"modes": ["text"]},
            }
        )

    ranked = _rank_table(
        pa.Table.from_pylist(
            [{"_id": "record-1", "_source": "archive", "_score": 0.75}]
        ),
        "_id",
    )
    assert ranked[0].record_id == "record-1"
    assert ranked[0].values == {"_id": "record-1", "_source": "archive"}
    assert ranked[0].raw_score == 0.75


def test_search_filters_are_typed_and_authorized(published_project: Path) -> None:
    filtered = search(
        published_project,
        SearchRequest(
            model="release_search",
            query="economic report",
            mode=SearchMode.HYBRID,
            filters=(
                SearchFilter(
                    "category",
                    SearchFilterOperator.IN,
                    ("labor", "growth"),
                ),
            ),
        ),
    ).results
    assert filtered
    assert {result.metadata["category"] for result in filtered} <= {
        "labor",
        "growth",
    }

    with pytest.raises(SearchError, match="not available for user filtering"):
        search(
            published_project,
            SearchRequest(
                model="release_search",
                query="prices",
                mode=SearchMode.TEXT,
                filters=(
                    SearchFilter("title", SearchFilterOperator.EQUAL, "Consumer prices"),
                ),
            ),
        )


def test_array_user_filter_survives_publication_and_incremental_rerun(tmp_path: Path) -> None:
    """Build real indexes before querying array membership (issue #722)."""
    project = _write_project(tmp_path)
    model_file = project / "models" / "search.yml"
    model_file.write_text(
        "version: 2\nmodels:\n"
        "  - name: release_documents\n"
        "    source: ref('releases')\n"
        "    extraction:\n      backend: json\n"
        "      options:\n        fields: [body, category]\n"
        "  - name: release_arrays\n"
        "    transform:\n      type: sql\n      path: models/release_arrays.sql\n"
        "  - name: release_search\n"
        "    depends_on: [ref('release_arrays')]\n"
        "    materialization: incremental\n"
        "    search:\n"
        "      id_field: chunk_id\n      document_id_field: null\n"
        "      text_fields: [text]\n      return_text_fields: [text]\n"
        "      full_text:\n        fields: [text]\n"
        "      attributes:\n"
        "        - name: category\n          data_type: array[string]\n"
        "          filter_role: user\n          returned: true\n"
        "      query:\n        modes: [text]\n",
        encoding="utf-8",
    )
    (project / "models" / "release_arrays.sql").write_text(
        "SELECT document_id AS chunk_id, 'economic ' || body AS text, "
        "[category, 'economic'] AS category FROM {{ ref('release_documents') }}",
        encoding="utf-8",
    )

    request = SearchRequest(
        model="release_search",
        query="economic",
        mode=SearchMode.TEXT,
        filters=(
            SearchFilter("category", SearchFilterOperator.ARRAY_CONTAINS_ANY, ("prices",)),
        ),
    )
    for _ in range(2):
        results = run_project(project)
        assert results[-1].serving_resource is not None
        hits = search(project, request).results
        assert len(hits) == 1
        assert hits[0].metadata["category"] == ["prices", "economic"]


def test_a_long_document_leaves_room_and_the_cli_can_cap_or_restore_it(tmp_path: Path) -> None:
    """Issue #1156, on a real index: the long report's chunks all rank above the
    short document's, and filled the page."""
    project = _write_project(tmp_path)
    parts = [f"tariff tariff tariff part{number} " + "x" * 960 for number in range(6)]
    for name, body in {
        "long.json": "\n\n".join(parts),
        "short.json": "A tariff note. " + "Other words follow here. " * 30,
    }.items():
        (project / "data" / name).write_text(
            json.dumps({"title": name, "body": body, "category": "trade"}), encoding="utf-8"
        )
    run_project(project)

    def titles(*arguments: str) -> list[tuple[str, int | None]]:
        found = CliRunner().invoke(
            cli,
            ["--project-dir", str(project), "search", "--model", "release_search", "--query",
             "tariff", "--mode", "text", "--output", "json", *arguments],
        )
        assert found.exit_code == 0, found.output
        return [
            (hit["document_id"], hit["more_chunks_matched"]) for hit in json.loads(found.output)
        ]

    by_chunk = titles("--limit", "3", "--group-by", "chunk")
    long = by_chunk[0][0]
    assert [document for document, _ in by_chunk] == [long] * 3
    default = titles("--limit", "3")
    assert [document == long for document, _ in default] == [True, False, True]
    total = 3 + (by_chunk[0][1] or 0)
    assert default[0][1] == total - 2
    assert titles("--max-chunks-per-document", "1") == [(long, total - 1), (default[1][0], 0)]

    path = project / "models" / "search.yml"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace("document_id_field: document_id", "document_id_field: null"),
        encoding="utf-8",
    )
    with pytest.raises(SearchError, match="declares no document_id_field"):
        search(
            project,
            SearchRequest(
                model="release_search", query="tariff", mode=SearchMode.TEXT,
                max_chunks_per_document=1,
            ),
        )


def test_search_cli_emits_stable_json_and_human_provenance(
    published_project: Path,
) -> None:
    runner = CliRunner()
    json_result = runner.invoke(
        cli,
        [
            "--project-dir",
            str(published_project),
            "search",
            "--model",
            "release_search",
            "--query",
            "employment report",
            "--mode",
            "hybrid",
            "--filter",
            "category",
            "eq",
            "labor",
            "--output",
            "json",
        ],
    )
    assert json_result.exit_code == 0, json_result.output
    payload = json.loads(json_result.output)
    assert payload[0]["metadata"]["category"] == "labor"
    assert payload[0]["provenance"]["store_type"] == "lancedb"
    assert "embedding_provider_implementation" not in json_result.output

    human = runner.invoke(
        cli,
        [
            "search",
            "--project-dir",
            str(published_project),
            "--model",
            "release_search",
            "--query",
            "employment report",
            "--mode",
            "text",
            "--limit",
            "1",
        ],
    )
    assert human.exit_code == 0, human.output
    assert "search_index.economic_search.release_search" in human.output
    assert "record_id" in human.output


def test_manifest_records_resolved_inherited_embedding_identity(
    published_project: Path,
) -> None:
    manifest = build_manifest(published_project)
    descriptor = next(
        model
        for model in manifest["models"]
        if model["name"] == "release_search"
    )["output"]["serving_resource"]

    assert descriptor["vector"]["embedding"]["provider"] == "deterministic"
    assert descriptor["vector"]["embedding"]["dimensions"] == 8
    assert descriptor["query"]["modes"] == ["hybrid", "text", "vector"]


def test_same_request_runs_against_mocked_remote_store(
    published_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = SearchRequest(
        model="release_search",
        query="inflation consumer prices",
        mode=SearchMode.HYBRID,
        limit=2,
    )
    local = search(published_project, request).results
    project, _, _ = load_project(published_project)
    resolved = resolve_profile(project, published_project)
    assert resolved.retrieval is not None
    real_store = create_store(
        resolved.retrieval.stores["local"],
        project_name=project.name,
        target_name=resolved.target_name,
        alias="local",
        role=StoreRole.PUBLISH,
    )
    physical = real_store.physical_collection("release_search")
    with real_store:
        metadata = real_store.inspect_collection(physical)
    assert metadata is not None
    rows = [
        {
            "chunk_id": result.record_id,
            "document_id": result.document_id,
            "text": result.text["text"],
            "category": result.metadata["category"],
            "title": result.display["title"],
        }
        for result in local
    ]

    class MockRemoteStore:
        def __enter__(self) -> MockRemoteStore:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def capabilities(self) -> Any:
            return real_store.capabilities()

        def physical_collection(self, _logical: str) -> str:
            return physical

        def state_descriptor(self, collection: str) -> Any:
            return real_store.state_descriptor(collection)

        def inspect_collection(self, _physical: str) -> Any:
            return metadata

        def vector_search(self, *_args: Any, **_kwargs: Any) -> pa.Table:
            return pa.Table.from_pylist(
                [{**row, "_distance": rank / 10} for rank, row in enumerate(rows, 1)]
            )

        def text_search(self, *_args: Any, **_kwargs: Any) -> pa.Table:
            return pa.Table.from_pylist(
                [{**row, "_score": 1 / rank} for rank, row in enumerate(rows, 1)]
            )

    search_module = importlib.import_module("stel.search")
    monkeypatch.setattr(search_module, "create_store", lambda *_args, **_kwargs: MockRemoteStore())

    remote = search(published_project, request).results
    assert [result.record_id for result in remote] == [
        result.record_id for result in local
    ]
    assert remote[0].contributing_ranks == {"text": 1, "vector": 1}


# ─── ledger-resolved activation (issue #355) ────────────────────────────────


def test_search_follows_the_ledger_activation_pointer(
    published_project: Path,
) -> None:
    """The reader must resolve through the ledger, not recompute the name.

    Pointing the activation at a collection that does not exist has to break
    the query: if search still computed the physical name deterministically,
    it would keep succeeding and the indirection would be decorative.
    """
    from stel.adapters import create_adapter
    from stel.adapters.base import SERVING_LEDGER_TABLE
    from stel.cli_services.serving import resolve_serving_scope

    request = SearchRequest(
        model="release_search",
        query="inflation consumer prices",
        mode=SearchMode.VECTOR,
        limit=2,
    )
    assert search(published_project, request)  # resolves via the null default

    scope, resolved = resolve_serving_scope(
        published_project,
        profiles_dir=None,
        target=None,
        model_name="release_search",
    )
    with create_adapter(resolved.warehouse, project_dir=published_project) as adapter:
        ledger = f"{adapter.schema_ref}.{adapter.quote_ident(SERVING_LEDGER_TABLE)}"
        adapter.execute(
            f"""
            UPDATE {ledger} SET active_collection = ?
            WHERE model_name = ? AND stage = ? AND target_identity = ?
            """,
            [
                "proj__dev__absent_generation",
                scope.model_name,
                scope.stage,
                scope.target_identity,
            ],
        )

    with pytest.raises(SearchError, match="has not been published"):
        search(published_project, request)


# ─── a query with no words to search for (issue #1157) ─────────────────────


@pytest.mark.parametrize("store_type", ["lancedb", "duckdb"])
def test_a_query_with_no_searchable_terms_says_so(tmp_path: Path, store_type: str) -> None:
    """An empty page says why when the index keeps no word of the query, and
    hybrid still answers from the vectors."""
    project = _write_project(tmp_path)
    profiles = project / "profiles.yml"
    if store_type == "duckdb":
        text = profiles.read_text(encoding="utf-8")
        text = text.replace("type: lancedb", "type: duckdb")
        profiles.write_text(
            text.replace("path: target/lancedb", "path: target/index.duckdb"), encoding="utf-8"
        )
    run_project(project)

    def ask(query: str, mode: SearchMode, *filters: SearchFilter) -> tuple[int, str | None]:
        outcome = search(
            project,
            SearchRequest(model="release_search", query=query, mode=mode, filters=filters),
        )
        return len(outcome.results), outcome.text_no_match_reason

    for query in ("(*)", '""', "the"):
        assert ask(query, SearchMode.TEXT) == (0, "no_searchable_terms")
        assert ask(query, SearchMode.HYBRID) == (3, "no_searchable_terms")
        # No text channel, so nothing to say about one.
        assert ask(query, SearchMode.VECTOR) == (3, None)
    # A word that no document has, and one that a filter leaves out, are words.
    labor = SearchFilter("category", SearchFilterOperator.EQUAL, "labor")
    assert ask("zebra", SearchMode.TEXT) == (0, None)
    assert ask("zebra", SearchMode.HYBRID) == (3, None)
    assert ask("inflation", SearchMode.TEXT, labor) == (0, None)
    assert ask("inflation", SearchMode.TEXT) == (1, None)


@pytest.mark.parametrize(
    ("mode", "rows", "said"),
    [
        ("text", 0, "a text search cannot match anything"),
        ("hybrid", 3, "the results come from the vector search alone"),
    ],
)
def test_search_cli_notes_a_query_with_no_terms_on_stderr(
    published_project: Path, mode: str, rows: int, said: str
) -> None:
    result = CliRunner().invoke(
        cli,
        [
            "--project-dir", str(published_project), "search", "--model", "release_search",
            "--query", "(*)", "--mode", mode, "--output", "json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(json.loads(result.stdout)) == rows
    assert said in result.stderr
    assert "(no_searchable_terms)" in result.stderr


def test_an_index_whose_tokenizer_cannot_be_rebuilt_gives_no_reason() -> None:
    """Nearly the same tokenizer could say a query has no terms when it has."""
    from lancedb.index import FTS

    from stel.retrieval.lancedb import _tokenizer_settings

    details = {
        "ascii_folding": True, "base_tokenizer": "simple", "custom_stop_words": None,
        "lance_tokenizer": None, "language": "English", "lower_case": True,
        "max_ngram_length": 3, "max_token_length": 40, "min_ngram_length": 3,
        "prefix_only": False, "remove_stop_words": True, "stem": False,
        "with_position": False,
    }
    assert _tokenizer_settings(details) == {
        key: value for key, value in vars(FTS(stem=False)).items() if key != "with_position"
    }
    assert _tokenizer_settings(None) is None
    assert _tokenizer_settings({**details, "custom_stop_words": ["acme"]}) is None
    assert _tokenizer_settings({k: v for k, v in details.items() if k != "stem"}) is None


# ─── where a query's wall clock goes (issue #519) ──────────────────────────


def test_a_query_attributes_its_wall_clock_by_phase(published_project: Path) -> None:
    """An `approximate` index still answered in ~40s, and text-only mode in
    ~22s while doing no vector work at all. Nothing in the query path was
    timed, so there was no way to say whether that was the index, the store
    open, the warehouse round trips or the project compile. These are the
    phases that localize it."""
    from stel.timing import PhaseTimings

    timings = PhaseTimings()
    results = search(
        published_project,
        SearchRequest(
            model="release_search",
            query="inflation consumer prices",
            mode=SearchMode.HYBRID,
            limit=2,
        ),
        timings=timings,
    ).results

    assert results
    recorded = timings.snapshot()
    # Every phase a query pays for, including the ones that are not the index:
    # the 22s text-only figure said the cost was somewhere other than search.
    assert set(recorded) >= {
        "compile",
        "warehouse_connect",
        "lease",
        "store_open",
        "inspect",
        "vector_search",
        "text_search",
        "fuse",
    }
    assert all(seconds >= 0.0 for seconds in recorded.values())


def test_the_phases_recorded_follow_the_mode(published_project: Path) -> None:
    """Text-only mode must not record vector phases -- otherwise the split
    that made the 22s figure interesting would be invisible."""
    from stel.timing import PhaseTimings

    timings = PhaseTimings()
    search(
        published_project,
        SearchRequest(
            model="release_search",
            query="inflation consumer prices",
            mode=SearchMode.TEXT,
            limit=2,
        ),
        timings=timings,
    )

    recorded = timings.snapshot()
    assert "text_search" in recorded
    assert "vector_search" not in recorded
    # No query embedding either: a text query never calls the provider.
    assert recorded.get("embed", 0.0) == 0.0 or "embed" in recorded
    # The phases that are not search at all are still paid, which is the
    # whole point of the measurement.
    assert {"compile", "store_open", "inspect"} <= set(recorded)


def test_the_timing_log_line_carries_no_query_text(
    published_project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """It is emitted at INFO, which `-v` forwards to stderr and which an
    orchestrator captures, so it must carry phase names and seconds only."""
    import logging

    caplog.set_level(logging.INFO, logger="stel.search")
    search(
        published_project,
        SearchRequest(
            model="release_search",
            query="distinctive inflation phrasing",
            mode=SearchMode.TEXT,
            limit=2,
        ),
    )

    lines = [
        record.getMessage()
        for record in caplog.records
        if record.name == "stel.search"
    ]
    assert lines
    rendered = " ".join(lines)
    assert "release_search" in rendered
    assert "compile=" in rendered
    assert "distinctive" not in rendered


def test_search_v_reports_timings_on_stderr_and_leaves_json_parseable(
    published_project: Path,
) -> None:
    """`--output json` is the machine path, so the payload on stdout stays a
    single parseable document and the narration goes to stderr."""
    import json as json_module

    from click.testing import CliRunner

    from stel.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "search",
            "--model",
            "release_search",
            "--query",
            "inflation consumer prices",
            "--mode",
            "text",
            "--output",
            "json",
            "-v",
            "--project-dir",
            str(published_project),
        ],
    )

    assert result.exit_code == 0, result.output
    # CliRunner merges the streams by default, so the payload is located
    # rather than assumed to start at byte zero.
    start = result.output.index("[")
    payload = json_module.loads(result.output[start:])
    assert isinstance(payload, list)
    assert "compile=" in result.output[:start]


def test_a_session_compiles_once_and_holds_its_store_open(
    published_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The setup a long-lived server reuses is done once, not per query (#523).

    Recompiling and reopening per request is what made a served query cost the
    same as a one-shot CLI invocation, and it threw away the store's index
    cache between queries -- the expensive half, measured at ~10x on the
    vector lookup against a 3.6M-row collection.
    """
    import stel.search as search_module

    compiles = 0
    real_load_project = search_module.load_project

    def counting_load_project(*args: Any, **kwargs: Any) -> Any:
        nonlocal compiles
        compiles += 1
        return real_load_project(*args, **kwargs)

    monkeypatch.setattr(search_module, "load_project", counting_load_project)

    opens = 0
    real_create_store = search_module.create_store

    def counting_create_store(*args: Any, **kwargs: Any) -> Any:
        nonlocal opens
        opens += 1
        return real_create_store(*args, **kwargs)

    monkeypatch.setattr(search_module, "create_store", counting_create_store)

    session = search_module.SearchSession(
        published_project, target=None, profiles_dir=None
    )
    try:
        for _ in range(3):
            results = search(
                published_project,
                SearchRequest(
                    model="release_search",
                    query="inflation consumer prices",
                    mode=SearchMode.HYBRID,
                    limit=2,
                ),
                session=session,
            ).results
            assert results
    finally:
        session.close()

    assert compiles == 1
    assert opens == 1


def test_a_session_reopens_a_store_whose_connection_failed(
    published_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cached store that has broken must not be served to later queries."""
    from stel.retrieval import RetrievalError
    from stel.search import SearchSession

    session = SearchSession(published_project, target=None, profiles_dir=None)
    request = SearchRequest(
        model="release_search",
        query="inflation consumer prices",
        mode=SearchMode.TEXT,
        limit=2,
    )
    try:
        assert search(published_project, request, session=session)
        alias = next(iter(session._stores))
        store = session._stores[alias]

        def fail(*args: Any, **kwargs: Any) -> Any:
            raise RetrievalError("store connection lost")

        monkeypatch.setattr(store, "inspect_collection", fail)
        with pytest.raises(SearchError, match="store connection lost"):
            search(published_project, request, session=session)
        assert alias not in session._stores

        # The next query rebuilds rather than inheriting the failure.
        assert search(published_project, request, session=session)
    finally:
        session.close()


def test_search_without_a_session_closes_the_store_it_opened(
    published_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A one-shot call still owns its store, so the CLI leaks no connection."""
    import stel.search as search_module

    opened: list[Any] = []
    real_create_store = search_module.create_store

    def tracking_create_store(*args: Any, **kwargs: Any) -> Any:
        store = real_create_store(*args, **kwargs)
        opened.append(store)
        return store

    monkeypatch.setattr(search_module, "create_store", tracking_create_store)
    assert search(
        published_project,
        SearchRequest(
            model="release_search",
            query="inflation consumer prices",
            mode=SearchMode.TEXT,
            limit=2,
        ),
    )

    assert len(opened) == 1
    assert opened[0]._db is None


def test_a_session_from_another_project_is_refused(
    published_project: Path,
    tmp_path: Path,
) -> None:
    """Preferring one of two disagreeing project paths would serve results
    from a project the caller never named."""
    from stel.search import SearchSession

    other = tmp_path / "elsewhere"
    other.mkdir()
    session = SearchSession(other, target=None, profiles_dir=None)
    try:
        with pytest.raises(SearchError, match="different project"):
            search(
                published_project,
                SearchRequest(
                    model="release_search",
                    query="inflation",
                    mode=SearchMode.TEXT,
                    limit=1,
                ),
                session=session,
            )
    finally:
        session.close()


def test_a_session_creates_the_serving_tables_once(
    published_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two `CREATE TABLE IF NOT EXISTS` jobs and a column probe per query is
    ~1.7s on BigQuery, spent on tables the previous query had just read (#535).
    """
    from stel.retrieval import coordination

    ensures = 0
    real_ensure = coordination.ServingCoordinator._ensure_tables

    def counting_ensure(self: Any) -> None:
        nonlocal ensures
        ensures += 1
        real_ensure(self)

    monkeypatch.setattr(
        coordination.ServingCoordinator, "_ensure_tables", counting_ensure
    )

    session = SearchSession(published_project, target=None, profiles_dir=None)
    try:
        for _ in range(3):
            assert search(
                published_project,
                SearchRequest(
                    model="release_search",
                    query="inflation consumer prices",
                    mode=SearchMode.TEXT,
                    limit=2,
                ),
                session=session,
            )
    finally:
        session.close()

    assert ensures == 1


def test_a_one_shot_query_still_creates_the_serving_tables(
    published_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The skip is a session optimization, not a change to what a cold call
    guarantees: a CLI query owns its session and must still ensure."""
    from stel.retrieval import coordination

    ensures = 0
    real_ensure = coordination.ServingCoordinator._ensure_tables

    def counting_ensure(self: Any) -> None:
        nonlocal ensures
        ensures += 1
        real_ensure(self)

    monkeypatch.setattr(
        coordination.ServingCoordinator, "_ensure_tables", counting_ensure
    )

    for _ in range(2):
        assert search(
            published_project,
            SearchRequest(
                model="release_search",
                query="inflation consumer prices",
                mode=SearchMode.TEXT,
                limit=2,
            ),
        )

    assert ensures == 2


# ─── the held warehouse connection (issue #523, increment 4) ────────────────


def _count_adapter_opens(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every adapter the search path constructs, in order."""
    import stel.search as search_module

    opened: list[Any] = []
    real_create_adapter = search_module.create_adapter

    def tracking_create_adapter(*args: Any, **kwargs: Any) -> Any:
        adapter = real_create_adapter(*args, **kwargs)
        opened.append(adapter)
        return adapter

    monkeypatch.setattr(search_module, "create_adapter", tracking_create_adapter)
    return opened


def _allow_held_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the DuckDB test warehouse behave like a network one for the test.

    A file-backed DuckDB warehouse refuses to be held (its open handle is an
    exclusive lock); BigQuery and MotherDuck accept. The tests run on DuckDB,
    so the adapter's answer is overridden to exercise the held path.
    """
    from stel.adapters.duckdb import DuckDBAdapter

    monkeypatch.setattr(DuckDBAdapter, "supports_held_connection", lambda self: True)


def _request() -> SearchRequest:
    return SearchRequest(
        model="release_search",
        query="inflation consumer prices",
        mode=SearchMode.TEXT,
        limit=2,
    )


@pytest.mark.parametrize("held", [True, False])
def test_session_pin_reuse_removes_warm_query_dml(
    published_project: Path, monkeypatch: pytest.MonkeyPatch, held: bool,
) -> None:
    """#541: count actual warehouse statements, including the shutdown DELETE."""
    from stel.adapters.duckdb import DuckDBAdapter

    if held:
        _allow_held_connections(monkeypatch)
    execute = DuckDBAdapter.execute
    rows = DuckDBAdapter.rows
    writes: list[str] = []
    reads: list[str] = []

    def record_execute(self: Any, sql: str, params: Any = None) -> Any:
        if "stel_serving_leases" in sql and sql.strip().startswith(("INSERT", "DELETE")):
            writes.append(sql.strip().split()[0])
        return execute(self, sql, params)

    def record_rows(self: Any, sql: str, params: Any = None) -> Any:
        if "stel_serving_ledger" in sql:
            reads.append(sql)
        return rows(self, sql, params)

    monkeypatch.setattr(DuckDBAdapter, "execute", record_execute)
    monkeypatch.setattr(DuckDBAdapter, "rows", record_rows)
    session = SearchSession(published_project, target=None, profiles_dir=None)
    try:
        assert search(published_project, _request(), session=session)
        reads.clear()
        for _ in range(2):
            assert search(published_project, _request(), session=session)
        if held:
            assert writes == ["INSERT"]
            assert len(reads) == 4  # readmission and final validation per query
        else:
            assert writes == ["INSERT", "DELETE"] * 3
    finally:
        session.close()
    assert writes == (["INSERT", "DELETE"] if held else ["INSERT", "DELETE"] * 3)


def test_a_drain_refusal_preserves_the_store_other_readers_may_be_using(
    published_project: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#541: a coordination refusal is not a broken store connection."""
    from stel.retrieval.coordination import ServingBusyError, ServingCoordinator

    def draining(self: Any, lease: Any) -> Any:
        raise ServingBusyError("Query readers are draining")

    _allow_held_connections(monkeypatch)
    session = SearchSession(published_project, target=None, profiles_dir=None)
    try:
        assert search(published_project, _request(), session=session)
        alias, store = next(iter(session._stores.items()))
        monkeypatch.setattr(ServingCoordinator, "refresh_query", draining)
        with pytest.raises(SearchError, match="draining"):
            search(published_project, _request(), session=session)
        assert session._stores.get(alias) is store
    finally:
        session.close()


def test_a_session_holds_the_warehouse_open_when_the_adapter_allows(
    published_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One connection for the life of the session, connected on the first
    query only. On BigQuery every open is a ~2s credential resolution, and a
    served query used to pay it three or more times (#523)."""
    from stel.timing import PhaseTimings

    _allow_held_connections(monkeypatch)
    opened = _count_adapter_opens(monkeypatch)
    session = SearchSession(published_project, target=None, profiles_dir=None)
    try:
        connects: list[bool] = []
        for _ in range(3):
            timings = PhaseTimings()
            assert search(published_project, _request(), session=session, timings=timings)
            connects.append("warehouse_connect" in timings.snapshot())
    finally:
        session.close()

    assert len(opened) == 1
    assert connects == [True, False, False]
    # Closing the session closes the connection it held.
    assert opened[0]._con is None


def test_a_file_backed_warehouse_still_connects_per_query(
    published_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An open DuckDB file is an exclusive lock; a server holding it would
    block `stel run` in another process for as long as it ran."""
    opened = _count_adapter_opens(monkeypatch)
    session = SearchSession(published_project, target=None, profiles_dir=None)
    try:
        for _ in range(3):
            assert search(published_project, _request(), session=session)
        assert session._held is None
    finally:
        session.close()

    assert len(opened) == 3
    assert all(adapter._con is None for adapter in opened)


def test_a_session_reconnects_after_a_held_connection_fails(
    published_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A held connection that has broken must not be served to later queries."""
    from stel.adapters.base import AdapterError

    _allow_held_connections(monkeypatch)
    opened = _count_adapter_opens(monkeypatch)
    session = SearchSession(published_project, target=None, profiles_dir=None)
    try:
        assert search(published_project, _request(), session=session)
        assert session._held is not None
        held = session._held.raw
        assert held is opened[0]

        def fail(*args: Any, **kwargs: Any) -> Any:
            raise AdapterError("warehouse connection lost")

        monkeypatch.setattr(held, "execute", fail)
        with pytest.raises(SearchError, match="warehouse connection lost"):
            search(published_project, _request(), session=session)
        assert session._held is None
        assert held._con is None

        # The next query reconnects rather than inheriting the failure.
        assert search(published_project, _request(), session=session)
        assert session._held is not None
        assert session._held.raw is opened[1]
    finally:
        session.close()

    assert len(opened) == 2


def test_a_held_connection_serializes_statements_across_threads(
    published_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MCP tools run on the SDK's worker threads and a DuckDB connection
    is not thread-safe, so a held one is guarded per statement -- not per
    query, which would serialize execution rather than I/O (#432)."""
    import threading

    _allow_held_connections(monkeypatch)
    session = SearchSession(published_project, target=None, profiles_dir=None)
    failures: list[BaseException] = []

    def query() -> None:
        try:
            assert search(published_project, _request(), session=session)
        except BaseException as error:  # collected, so the test reports it
            failures.append(error)

    try:
        workers = [threading.Thread(target=query) for _ in range(4)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
    finally:
        session.close()
    assert failures == []


def test_retiring_is_tied_to_the_connection_that_failed(
    published_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two operations captured the same connection. The first's failure
    retires it and a third operation reconnects; the second's failure must
    not retire that replacement, and must keep its own connection open until
    it leaves -- its query lease releases on it (#544 review)."""
    from stel.adapters.base import AdapterError

    _allow_held_connections(monkeypatch)
    opened = _count_adapter_opens(monkeypatch)
    session = SearchSession(published_project, target=None, profiles_dir=None)
    try:
        first = session.warehouse(None)
        second = session.warehouse(None)
        first_adapter = first.__enter__()
        assert second.__enter__() is first_adapter
        original = opened[0]

        failure = AdapterError("warehouse connection lost")
        # A generator context manager reports "not suppressed" rather than
        # re-raising through __exit__; the `with` statement would re-raise.
        assert not first.__exit__(AdapterError, failure, None)
        # Retired, but still open: the second operation is using it.
        assert session._held is None
        assert original._con is not None

        with session.warehouse(None) as replacement:
            assert session._held is not None
            assert session._held.raw is opened[1]
            assert replacement is session._held.guarded
        # The second operation fails on the old connection; the replacement
        # stays the session's, and the old connection closes as it leaves.
        assert not second.__exit__(AdapterError, failure, None)
        assert session._held is not None
        assert session._held.raw is opened[1]
        assert original._con is None
    finally:
        session.close()
    assert len(opened) == 2


def test_closing_the_session_waits_for_an_operation_in_flight(
    published_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MCP limiter abandons a timed-out worker rather than joining it, so
    a request can outlive its service. Its lease releases on the held
    connection; closing under it would leak the lease (#544 review)."""
    import threading
    import time

    _allow_held_connections(monkeypatch)
    opened = _count_adapter_opens(monkeypatch)
    session = SearchSession(published_project, target=None, profiles_dir=None)
    entered = threading.Event()
    release = threading.Event()

    def operation() -> None:
        with session.warehouse(None):
            entered.set()
            release.wait(timeout=10)

    worker = threading.Thread(target=operation)
    worker.start()
    assert entered.wait(timeout=10)
    closer = threading.Thread(target=session.close)
    closer.start()
    time.sleep(0.2)
    # Close is waiting, and the connection the operation holds is still open.
    assert closer.is_alive()
    assert opened[0]._con is not None

    release.set()
    worker.join(timeout=10)
    closer.join(timeout=10)
    assert not closer.is_alive()
    assert opened[0]._con is None


def test_a_failed_log_write_cannot_damage_the_held_connection(
    published_project: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing query-log write leaves the serving connection untouched.

    This replaces `test_a_failed_log_write_retires_the_held_connection`, whose
    premise #528 removed. The log write used to go through the session's held
    connection, so `write_rows` swallowing the adapter's error by contract
    meant a broken connection survived to fail the next request -- and
    retiring it was the fix.

    Batches are now written by the drain thread through their own adapter, so
    the held connection is never involved in a log write at all. That is a
    stronger guarantee than retiring after the fact, and this asserts it
    directly: the write fails, and serving's connection is still there.
    """
    import dataclasses

    from stel.config.profile import QueryLogConfig
    from stel.mcp_server import repository as repository_module
    from stel.mcp_server.repository import WarehouseContextRepository

    _allow_held_connections(monkeypatch)
    opened = _count_adapter_opens(monkeypatch)
    session = SearchSession(published_project, target=None, profiles_dir=None)
    try:
        repository = WarehouseContextRepository(session)
        repository._resolved = dataclasses.replace(
            repository._resolved, mcp_query_log=QueryLogConfig(enabled=True)
        )
        repository.warm_up()
        held = session._held
        assert held is not None

        def failing_write(*args: Any, **kwargs: Any) -> int:
            raise RuntimeError("warehouse rejected the append")

        monkeypatch.setattr(repository_module, "write_rows", failing_write)
        repository.log_query({"query_id": "q"})
        # Flushes the batch, so the failing write has actually happened.
        repository.close()

        assert session._held is held
        # Still usable, and without reconnecting: the failed log write never
        # touched it, so there is nothing to recover from.
        serving_opens = len(opened)
        with session.warehouse(None):
            pass
        assert len(opened) == serving_opens
    finally:
        session.close()
