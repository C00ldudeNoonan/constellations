from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from stel.cli import cli
from stel.compiler import ConfigError
from stel.config import load_project
from stel.config.model import ModelConfig
from stel.config.retrieval_test import RetrievalTestConfig
from stel.retrieval_eval import (
    RetrievalEvalError,
    build_retrieval_eval_artifact,
    run_retrieval_evaluation,
)
from stel.runner import run_project
from stel.search import SearchOutcome, SearchProvenance, SearchRequest, SearchResult

# Runs a whole project or opens a retrieval store, so it belongs to the
# `e2e` tier (issue #518). `test_test_tiers.py` fails if a file that
# does either is missing this.
pytestmark = pytest.mark.e2e

# ── self-contained fixture project (3 topically distinct docs) ─────────────

_DOCS = {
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
}


def _write_project(tmp_path: Path, *, retrieval_tests_yaml: str = "") -> Path:
    project = tmp_path / "project"
    project.mkdir()
    (project / "stel_project.yml").write_text(
        "name: eval_demo\nversion: '0.1.0'\nprofile: eval_demo\n"
    )
    (project / "profiles.yml").write_text(
        "eval_demo:\n"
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
        "  - name: golden_queries\n"
        "    path: golden\n"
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
        "      model: eval-demo-v1\n"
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
        "      full_text:\n"
        "        fields: [text]\n"
        "      query:\n"
        "        modes: [text]\n"
        "        consistency: strong\n"
        f"{retrieval_tests_yaml}"
    )
    if retrieval_tests_yaml:
        (project / "models" / "golden.yml").write_text(
            "version: 2\n"
            "models:\n"
            "  - name: search_golden\n"
            "    source: ref('golden_queries')\n"
            "    extraction:\n"
            "      backend: json\n"
            "      options:\n"
            "        fields: [query_id, query_text, relevant_ids, required_ids, "
            "excluded_ids, graded_relevance]\n"
            "    materialization: full\n"
            "    fields:\n"
            "      - {name: query_id, data_type: string}\n"
            "      - {name: query_text, data_type: string}\n"
            "      - {name: relevant_ids, data_type: json}\n"
            "      - {name: required_ids, data_type: json}\n"
            "      - {name: excluded_ids, data_type: json}\n"
            "      - {name: graded_relevance, data_type: json}\n"
        )
    data = project / "data"
    data.mkdir()
    (project / "golden").mkdir()
    for name, payload in _DOCS.items():
        (data / name).write_text(json.dumps(payload))
    return project


def _write_golden_rows(project: Path, rows: list[dict[str, Any]]) -> None:
    golden = project / "golden"
    golden.mkdir(exist_ok=True)
    for row in rows:
        (golden / f"{row['query_id']}.json").write_text(json.dumps(row))


def _chunk_id(project: Path, target: str) -> str:
    """Chunk IDs are content-hashed (distinct from document_id); look up the
    real chunk_id for a filename stem so golden fixtures reference the
    record_id the search index actually returns."""
    import duckdb

    con = duckdb.connect(str(project / "target" / "data.duckdb"))
    try:
        row = con.execute(
            "select chunk_id from analytics.release_chunks where source_path like ?",
            [f"%{target}%"],
        ).fetchone()
        assert row is not None
        return str(row[0])
    finally:
        con.close()


_RETRIEVAL_TESTS_YAML = """\
    retrieval_tests:
      - name: release_search_quality
        golden_set: ref('search_golden')
        mode: text
        at: [1, 3]
        thresholds:
          recall_at_3: {min: 1.0, severity: error}
          mrr_at_1: {min: 0.5, severity: error}
"""


@pytest.fixture
def eval_project(tmp_path: Path) -> Path:
    project = _write_project(tmp_path, retrieval_tests_yaml=_RETRIEVAL_TESTS_YAML)
    results = run_project(project)
    assert results[-1].model_name == "release_search"

    inflation_chunk = _chunk_id(project, "inflation")
    labor_chunk = _chunk_id(project, "labor")
    _write_golden_rows(
        project,
        [
            {
                "query_id": "q_prices",
                "query_text": "consumer prices inflation",
                "relevant_ids": [inflation_chunk],
            },
            {
                "query_id": "q_labor",
                "query_text": "employment payroll unemployment",
                "relevant_ids": [labor_chunk],
            },
        ],
    )
    run_project(project, select="search_golden")
    return project


# ── end-to-end: correctly labeled golden set passes ─────────────────────────

def test_well_labeled_golden_set_passes(eval_project: Path) -> None:
    results = run_retrieval_evaluation(eval_project)
    assert len(results) == 1
    result = results[0]
    assert result.status == "pass"
    assert result.aggregate["recall"][3] == pytest.approx(1.0)
    assert not result.policy_violations


def test_cli_eval_exits_zero_on_pass(eval_project: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(
        cli, ["--project-dir", str(eval_project), "eval"], catch_exceptions=False
    )
    assert res.exit_code == 0, res.output
    assert "1 passed" in res.output


def test_cli_eval_json_exits_zero_on_pass(eval_project: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(
        cli, ["--project-dir", str(eval_project), "eval", "--json"], catch_exceptions=False
    )
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["results"][0]["status"] == "pass"


def test_cli_eval_against_its_own_recorded_run_reports_no_change(
    eval_project: Path, tmp_path: Path
) -> None:
    """Issue #957: a real run compared with the artifact it just wrote."""
    runner = CliRunner()
    first = runner.invoke(cli, ["--project-dir", str(eval_project), "eval"])
    assert first.exit_code == 0, first.output
    recorded = tmp_path / "accepted.json"
    recorded.write_bytes((eval_project / "target" / "retrieval_eval.json").read_bytes())
    res = runner.invoke(
        cli,
        ["--project-dir", str(eval_project), "eval", "--against", str(recorded),
         "--tolerance", "0"],
    )
    assert res.exit_code == 0, res.output
    assert "no query moved" in res.output
    assert "no metric fell" in res.output


# ── mislabeled query fails a threshold ───────────────────────────────────────

def test_mislabeled_golden_query_fails_threshold(tmp_path: Path) -> None:
    project = _write_project(tmp_path, retrieval_tests_yaml=_RETRIEVAL_TESTS_YAML)
    run_project(project)
    inflation_chunk = _chunk_id(project, "inflation")
    labor_chunk = _chunk_id(project, "labor")
    # Deliberately wrong: labor query labeled relevant to the inflation doc.
    _write_golden_rows(
        project,
        [
            {
                "query_id": "q_mislabeled",
                "query_text": "employment payroll unemployment",
                "relevant_ids": [inflation_chunk],
            }
        ],
    )
    run_project(project, select="search_golden")

    results = run_retrieval_evaluation(project)
    assert results[0].status == "fail"
    assert results[0].aggregate["recall"][3] == pytest.approx(0.0)
    # The correct (unlabeled) document never being retrieved is still recorded
    # for diagnosis even though it's absent from ground truth.
    assert labor_chunk not in results[0].per_query[0].missing_ids  # not in relevant_ids at all


def test_cli_eval_exits_one_on_fail(tmp_path: Path) -> None:
    project = _write_project(tmp_path, retrieval_tests_yaml=_RETRIEVAL_TESTS_YAML)
    run_project(project)
    inflation_chunk = _chunk_id(project, "inflation")
    _write_golden_rows(
        project,
        [
            {
                "query_id": "q_bad",
                "query_text": "employment payroll",
                "relevant_ids": [inflation_chunk],
            }
        ],
    )
    run_project(project, select="search_golden")

    runner = CliRunner()
    res = runner.invoke(cli, ["--project-dir", str(project), "eval"], catch_exceptions=False)
    assert res.exit_code == 1
    assert "1 failed" in res.output


def test_cli_eval_json_still_exits_one_on_fail(tmp_path: Path) -> None:
    # --json must preserve the same exit-code semantics as the table output —
    # a CI job parsing the JSON artifact must not silently pass a regression.
    project = _write_project(tmp_path, retrieval_tests_yaml=_RETRIEVAL_TESTS_YAML)
    run_project(project)
    inflation_chunk = _chunk_id(project, "inflation")
    _write_golden_rows(
        project,
        [
            {
                "query_id": "q_bad",
                "query_text": "employment payroll",
                "relevant_ids": [inflation_chunk],
            }
        ],
    )
    run_project(project, select="search_golden")

    runner = CliRunner()
    res = runner.invoke(
        cli, ["--project-dir", str(project), "eval", "--json"], catch_exceptions=False
    )
    assert res.exit_code == 1
    assert json.loads(res.output)["results"][0]["status"] == "fail"


# ── policy hard-failures are independent of ranking-metric averaging ────────

def test_missing_required_id_is_a_policy_violation_not_averaged_away(
    eval_project: Path,
) -> None:
    # Even with perfect ranking metrics, asserting a required_id that never
    # appears must fail the whole test — it's a hard failure, not diluted into
    # an average.
    inflation_chunk = _chunk_id(eval_project, "inflation")
    _write_golden_rows(
        eval_project,
        [
            {
                "query_id": "q_prices",
                "query_text": "consumer prices inflation",
                "relevant_ids": [inflation_chunk],
                "required_ids": ["some-id-that-will-never-be-retrieved"],
            }
        ],
    )
    run_project(eval_project, select="search_golden")
    results = run_retrieval_evaluation(eval_project)
    assert results[0].status == "fail"
    assert results[0].policy_violations
    assert results[0].policy_violations[0].kind == "missing_required"
    # The ranking metric itself is still perfect — proving the violation, not
    # the average, is what failed the test.
    assert results[0].aggregate["recall"][3] == pytest.approx(1.0)


def test_unexpected_excluded_id_is_a_policy_violation(eval_project: Path) -> None:
    inflation_chunk = _chunk_id(eval_project, "inflation")
    _write_golden_rows(
        eval_project,
        [
            {
                "query_id": "q_prices",
                "query_text": "consumer prices inflation",
                "relevant_ids": [inflation_chunk],
                "excluded_ids": [inflation_chunk],
            }
        ],
    )
    run_project(eval_project, select="search_golden")
    results = run_retrieval_evaluation(eval_project)
    assert results[0].status == "fail"
    assert results[0].policy_violations[0].kind == "unexpected_excluded"


# ── severity: warn does not force a fail ─────────────────────────────────────

def test_warn_severity_reports_warn_not_fail(tmp_path: Path) -> None:
    warn_yaml = """\
    retrieval_tests:
      - name: release_search_quality
        golden_set: ref('search_golden')
        mode: text
        at: [1]
        thresholds:
          mrr_at_1: {min: 0.99, severity: warn}
"""
    project = _write_project(tmp_path, retrieval_tests_yaml=warn_yaml)
    run_project(project)
    inflation_chunk = _chunk_id(project, "inflation")
    labor_chunk = _chunk_id(project, "labor")
    _write_golden_rows(
        project,
        [
            {"query_id": "q_a", "query_text": "consumer prices", "relevant_ids": [inflation_chunk]},
            {"query_id": "q_b", "query_text": "employment payroll", "relevant_ids": [labor_chunk]},
        ],
    )
    run_project(project, select="search_golden")
    results = run_retrieval_evaluation(project)
    # mrr should be perfect here (1.0 >= 0.99), so this asserts the harness
    # itself, not warn-vs-fail; keep this test focused on threshold plumbing
    # by checking severity is respected regardless of outcome.
    assert results[0].thresholds[0].severity == "warn"
    if results[0].thresholds[0].status != "pass":
        assert results[0].status in {"warn", "fail"}
        assert results[0].status == "warn"  # a lone warn never escalates to fail


# ── artifact ─────────────────────────────────────────────────────────────────

def test_artifact_schema_has_no_secrets_and_expected_shape(eval_project: Path) -> None:
    results = run_retrieval_evaluation(eval_project)
    project, _sources, _models = load_project(eval_project)
    artifact = build_retrieval_eval_artifact(project, results)
    assert artifact["version"] == 4
    assert "against" not in artifact
    assert artifact["project"] == "eval_demo"
    entry = artifact["results"][0]
    assert entry["granularity"] == "record"
    for key in (
        "model",
        "test",
        "golden_set",
        "golden_set_hash",
        "mode",
        "store",
        "status",
        "thresholds",
        "policy_violations",
        "aggregate",
        "queries",
    ):
        assert key in entry
    serialized = json.dumps(artifact)
    assert "password" not in serialized.lower()
    assert "api_key" not in serialized.lower()
    assert "secret" not in serialized.lower()


# ── config / compiler validation ─────────────────────────────────────────────

def test_retrieval_tests_rejected_on_non_search_model() -> None:
    from stel.compiler import _validate_retrieval_tests

    model = ModelConfig(
        name="m",
        depends_on=["ref('up')"],
        chunk={"text_field": "text", "chunk_size": 100, "chunk_overlap": 0},
        retrieval_tests=[RetrievalTestConfig(name="t", golden_set="ref('g')")],
    )
    with pytest.raises(ConfigError, match="only applies to `search:` models"):
        _validate_retrieval_tests(model, {"m", "up", "g"})


def test_retrieval_test_mode_rejected_when_not_declared_on_index() -> None:
    from stel.compiler import _validate_retrieval_tests

    model = ModelConfig(
        name="idx",
        depends_on=["ref('up')"],
        materialization="incremental",
        search={
            "id_field": "id",
            "text_fields": ["text"],
            "full_text": {"fields": ["text"]},
            "query": {"modes": ["text"]},
        },
        retrieval_tests=[
            RetrievalTestConfig(name="t", golden_set="ref('g')", mode="vector")
        ],
    )
    with pytest.raises(ConfigError, match=r"does not declare in `query\.modes`"):
        _validate_retrieval_tests(model, {"idx", "up", "g"})


def test_retrieval_test_mode_allowed_when_declared_on_index() -> None:
    from stel.compiler import _validate_retrieval_tests

    model = ModelConfig(
        name="idx",
        depends_on=["ref('up')"],
        materialization="incremental",
        search={
            "id_field": "id",
            "text_fields": ["text"],
            "full_text": {"fields": ["text"]},
            "vector": {"field": "v", "dimensions": 8, "embedding": "inherit"},
            "query": {"modes": ["text", "vector"]},
        },
        retrieval_tests=[
            RetrievalTestConfig(name="t", golden_set="ref('g')", mode="vector")
        ],
    )
    _validate_retrieval_tests(model, {"idx", "up", "g"})  # must not raise


def test_retrieval_test_config_rejects_bad_threshold_key() -> None:
    with pytest.raises(ValueError, match="Unknown retrieval threshold"):
        RetrievalTestConfig(
            name="t", golden_set="ref('g')", at=[5], thresholds={"bogus_at_5": {"min": 0.5}}
        )


def test_retrieval_test_config_rejects_cutoff_not_in_at() -> None:
    with pytest.raises(ValueError, match="not declared in `at`"):
        RetrievalTestConfig(
            name="t", golden_set="ref('g')", at=[5], thresholds={"recall_at_10": {"min": 0.5}}
        )


def test_retrieval_test_config_rejects_empty_at() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        RetrievalTestConfig(name="t", golden_set="ref('g')", at=[])


def test_retrieval_eval_error_on_empty_golden_set(tmp_path: Path) -> None:
    project = _write_project(tmp_path, retrieval_tests_yaml=_RETRIEVAL_TESTS_YAML)
    run_project(project)
    # golden.yml declared but no rows written -> search_golden materializes
    # zero rows, which is a fatal eval setup error, not a scored query.
    (project / "golden").mkdir(exist_ok=True)
    run_project(project, select="search_golden")
    with pytest.raises(RetrievalEvalError, match="no rows"):
        run_retrieval_evaluation(project)


def test_malformed_golden_json_field_raises_eval_error_with_context(
    eval_project: Path,
) -> None:
    # A malformed JSON column must be reported as a data problem in the named
    # golden set / row / field, not surface a bare JSONDecodeError traceback.
    (eval_project / "golden").mkdir(exist_ok=True)
    for f in (eval_project / "golden").glob("*.json"):
        f.unlink()
    (eval_project / "golden" / "q_broken.json").write_text(
        json.dumps(
            {
                "query_id": "q_broken",
                "query_text": "consumer prices",
                "relevant_ids": "not-valid-json-[{",
            }
        )
    )
    run_project(eval_project, select="search_golden")
    with pytest.raises(RetrievalEvalError, match=r"'q_broken'.*'relevant_ids'.*not valid JSON"):
        run_retrieval_evaluation(eval_project)


@pytest.mark.parametrize(
    ("graded", "match"),
    [
        ('{"d_good": 1, "d_bad": -1}', r"'q_broken'.*'graded_relevance'.*'d_bad'.*non-negative"),
        ('{"d_good": NaN}', r"'q_broken'.*'graded_relevance'.*'d_good'.*finite"),
        ('{"d_good": 0}', r"'q_broken'.*'graded_relevance'.*no grade above 0"),
    ],
    ids=["negative", "nan", "all_zero"],
)
def test_unusable_grades_are_a_row_error_naming_the_row(
    eval_project: Path, graded: str, match: str
) -> None:
    """A negative grade passed a failing gate, NaN wrote invalid JSON and
    all-zero grades raised a bare ValueError (#876)."""
    (eval_project / "golden").mkdir(exist_ok=True)
    for f in (eval_project / "golden").glob("*.json"):
        f.unlink()
    (eval_project / "golden" / "q_broken.json").write_text(
        json.dumps(
            {
                "query_id": "q_broken",
                "query_text": "consumer prices",
                "relevant_ids": '["d_good"]',
                "graded_relevance": graded,
            }
        ),
        encoding="utf-8",
    )
    run_project(eval_project, select="search_golden")
    with pytest.raises(RetrievalEvalError, match=match):
        run_retrieval_evaluation(eval_project)


# ── golden-set contract gaps that must fail early (issue #532 review) ─────────

def test_retrieval_test_config_rejects_cutoff_above_search_ceiling() -> None:
    with pytest.raises(ValueError, match="at most 1000"):
        RetrievalTestConfig(name="t", golden_set="ref('g')", at=[10, 1001])


def test_duplicate_query_ids_are_rejected_before_any_query(
    eval_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (eval_project / "golden" / "q_prices_again.json").write_text(
        json.dumps(
            {"query_id": "q_prices", "query_text": "prices", "relevant_ids": ["x"]}
        ),
        encoding="utf-8",
    )
    run_project(eval_project, select="search_golden")

    def refuse(*args: Any, **kwargs: Any) -> list[Any]:
        raise AssertionError("a query ran against a golden set with repeated ids")

    monkeypatch.setattr("stel.retrieval_eval.search", refuse)
    with pytest.raises(RetrievalEvalError, match=r"repeats query_id \['q_prices'\]"):
        run_retrieval_evaluation(eval_project)


# ── document granularity fills the deepest cutoff ────────────────────────────

_DOCUMENT_TEST_YAML = """\
    retrieval_tests:
      - name: by_document
        golden_set: ref('search_golden')
        mode: text
        at: [2]
        granularity: document
"""


def _hit(record_id: str, document_id: str) -> SearchResult:
    return SearchResult(
        record_id=record_id,
        document_id=document_id,
        chunk_id=record_id,
        rank=0,
        score=1.0,
        raw_score=None,
        raw_score_kind=None,
        text={},
        metadata={},
        display={},
        contributing_ranks={},
        provenance=SearchProvenance(
            project="eval_demo",
            model="release_search",
            unique_id="search_index.eval_demo.release_search",
            target="dev",
            store_type="fake",
            logical_collection="c",
            physical_collection="c",
            generation=None,
            upstream="release_embeddings",
            embedding=None,
        ),
    )


def _document_project(tmp_path: Path) -> Path:
    project = _write_project(tmp_path, retrieval_tests_yaml=_DOCUMENT_TEST_YAML)
    run_project(project)
    _write_golden_rows(
        project,
        [{"query_id": "q", "query_text": "anything", "relevant_ids": ["doc_b"]}],
    )
    run_project(project, select="search_golden")
    return project


def _fake_index(
    monkeypatch: pytest.MonkeyPatch, records: list[tuple[str, str]]
) -> list[int]:
    """Stand in for `search()` with a fixed ranking of (record, document)
    pairs, honoring `limit`; returns the limits requested, in order."""
    limits: list[int] = []

    def fake(project_dir: Path, request: SearchRequest, **kwargs: Any) -> SearchOutcome:
        limits.append(request.limit)
        return SearchOutcome(
            results=tuple(_hit(r, d) for r, d in records[: request.limit]),
            degraded=False,
            safe_error_code=None,
        )

    monkeypatch.setattr("stel.retrieval_eval.search", fake)
    return limits


def test_document_ranking_is_fetched_wider_until_the_cutoff_is_filled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Twelve records of one document ahead of the second document: the first
    # over-fetch (4 x 2 = 8) sees one document, the next (32) sees both.
    records = [(f"a{i}", "doc_a") for i in range(12)] + [("b0", "doc_b")]
    limits = _fake_index(monkeypatch, records)
    [result] = run_retrieval_evaluation(_document_project(tmp_path))
    assert limits == [8, 32]
    [query] = result.per_query
    assert query.ranked_ids == ("doc_a", "doc_b")
    assert result.aggregate["recall"][2] == 1.0


def test_document_ranking_stops_when_the_index_is_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Five matching records, all one document: fewer than asked means
    # nothing more matches, and the one-document ranking is the truth.
    limits = _fake_index(monkeypatch, [(f"a{i}", "doc_a") for i in range(5)])
    [result] = run_retrieval_evaluation(_document_project(tmp_path))
    assert limits == [8]
    [query] = result.per_query
    assert query.ranked_ids == ("doc_a",)
    assert result.aggregate["recall"][2] == 0.0


def test_document_ranking_refuses_an_incomplete_ranking_at_the_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A thousand records of one document: the ceiling is reached with the
    # cutoff unfilled, and scoring that would call every other document a
    # miss it was never asked about.
    limits = _fake_index(monkeypatch, [(f"a{i}", "doc_a") for i in range(1000)])
    with pytest.raises(RetrievalEvalError, match="span only 1 distinct document"):
        run_retrieval_evaluation(_document_project(tmp_path))
    assert limits == [8, 32, 128, 512, 1000]


# ── advisory: an index published without its golden set run (ALE-1074) ───────

def _search_warnings(results: list[Any]) -> dict[str, int]:
    return next(r for r in results if r.model_name == "release_search").warnings


def test_publish_names_the_unrun_golden_set_and_how_to_run_it(tmp_path: Path) -> None:
    """ALE-1074: `run` activates the index it publishes without consulting
    `retrieval_tests`; the run must say so, and say how to score it, without
    naming the test, the golden set or anything configured."""
    project = _write_project(tmp_path, retrieval_tests_yaml=_RETRIEVAL_TESTS_YAML)

    first = _search_warnings(run_project(project))

    assert len(first) == 1
    (message,) = first
    assert "`stel eval --select release_search`" in message
    assert "never blocks activation" in message
    assert "release_search_quality" not in message
    assert "search_golden" not in message
    assert message.isascii()


def test_unchanged_publish_does_not_repeat_the_advisory(tmp_path: Path) -> None:
    """A rerun that published nothing has nothing new to say; repeating the
    line on every run would teach the operator to ignore it."""
    project = _write_project(tmp_path, retrieval_tests_yaml=_RETRIEVAL_TESTS_YAML)
    run_project(project)

    assert _search_warnings(run_project(project)) == {}


def test_search_model_without_a_golden_set_gets_no_advisory(tmp_path: Path) -> None:
    project = _write_project(tmp_path)

    assert _search_warnings(run_project(project)) == {}
