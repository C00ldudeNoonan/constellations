"""`stel eval` scores a segmented search group, and compares it with the
monolithic index it would replace (ADR-0089, issue #1069).

The project is published for real, so pins, routing and generations are the
serving path's own; only the store's text ranking is canned, which makes the
right score something a reader can work out by hand.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import click
import polars as pl
import pyarrow as pa
import pytest
from click.testing import CliRunner

from stel import retrieval_compare, retrieval_eval
from stel import search as search_module
from stel.adapters import create_adapter
from stel.cli import cli
from stel.compiler import validate_project_contract
from stel.config import load_project
from stel.dag import SelectionError
from stel.manifest import build_manifest
from stel.mcp_server.service import ContextServerSettings
from stel.profile import resolve_profile
from stel.retrieval_compare import (
    build_retrieval_compare_artifact,
    compare_retrieval_variants,
    format_comparison,
)
from stel.retrieval_eval import (
    RetrievalEvalError,
    build_retrieval_eval_artifact,
    load_retrieval_eval_artifact,
    run_retrieval_evaluation,
    select_evaluation_targets,
)
from stel.runner import run_project
from stel.search import (
    DEFAULT_MAX_GROUP_FANOUT,
    SearchOutcome,
    SearchRequest,
    SearchSession,
    compiled_group_members,
)
from stel.timing import PhaseTimings
from tests.support_retrieval import materialize_upstream, write_project

# Runs a whole project and opens a retrieval store (issue #518).
pytestmark = pytest.mark.e2e

_INDEX = """\
  - name: {name}
    depends_on: [ref('embedding_rows')]
    materialization: incremental
    tags: [filings]
    search:
      access: public
      store: primary
      collection: {name}
      id_field: chunk_id
      document_id_field: document_id
      chunk_id_field: chunk_id
      text_fields: [text]
      return_text_fields: [text]
      full_text:
        fields: [text]
      attributes:
        - {{name: filing_year, data_type: integer, nullable: true, filter_role: user}}
      query:
        modes: [text, filter]
        consistency: strong
"""

_TEST = """\
{pad}retrieval_tests:
{pad}  - name: held_out
{pad}    golden_set: ref('golden')
{pad}    at: [1, 2]
{pad}    granularity: document
{pad}    thresholds:
{pad}      recall_at_2: {{min: 1.0}}
"""

#: What the store ranks, best first, for any query: (chunk, document, year).
#: The group's dated member puts two chunks of d2 ahead of d1; the monolith
#: finds d1 at once. Nothing is unfiled, so that member is empty.
_RANKED = {
    "filings_dated": [("c2", "d2", 2025), ("c3", "d2", 2025), ("c1", "d1", 2022)],
    "filings_unfiled": [],
    "filings_all": [("c1", "d1", 2022), ("c2", "d2", 2025), ("c3", "d2", 2025)],
}

_GOLDEN = [
    {
        "query_id": "q_2022",
        "query_text": "rate risk",
        "relevant_ids": '["d1"]',
        "filters": '[{"field": "filing_year", "operator": "eq", "value": 2022}]',
    },
    {
        "query_id": "q_any",
        "query_text": "rate risk",
        "relevant_ids": '["d1"]',
        "filters": None,
    },
]


def _write(project: Path) -> None:
    write_project(project)
    (project / "models" / "retrieval.yml").write_text(
        "version: 2\nmodels:\n"
        "  - name: embedding_rows\n"
        "    source: ref('documents')\n"
        "    extraction: {backend: json}\n"
        "  - name: golden\n"
        "    source: ref('documents')\n"
        "    extraction: {backend: json}\n"
        + _INDEX.format(name="filings_dated")
        + "      partition: {field: filing_year, type: integer}\n"
        + _INDEX.format(name="filings_unfiled")
        + "      partition: {field: filing_year, type: integer, nulls: true}\n"
        + _INDEX.format(name="filings_all")
        + _TEST.format(pad="    "),
        encoding="utf-8",
    )
    path = project / "stel_project.yml"
    path.write_text(
        path.read_text(encoding="utf-8")
        + "\nsearch_groups:\n"
        "  - name: filings\n"
        "    members: [filings_dated, filings_unfiled]\n" + _TEST.format(pad="    "),
        encoding="utf-8",
    )


@pytest.fixture(scope="module")
def published(tmp_path_factory: pytest.TempPathFactory) -> Path:
    project = tmp_path_factory.mktemp("eval_groups")
    _write(project)
    rows = _RANKED["filings_all"]
    materialize_upstream(
        project,
        pl.DataFrame(
            {
                "chunk_id": [chunk for chunk, _, _ in rows],
                "document_id": [document for _, document, _ in rows],
                "text": ["rate risk" for _ in rows],
                "filing_year": pl.Series([year for _, _, year in rows], dtype=pl.Int64),
            }
        ),
    )
    config, _, _ = load_project(project)
    resolved = resolve_profile(config, project)
    with create_adapter(resolved.warehouse, project_dir=project) as adapter:
        adapter.materialize_full("golden", pl.DataFrame(_GOLDEN))
    run_project(project, select="tag:filings")
    return project


@pytest.fixture
def searched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Cans the store's text ranking; collects each index asked, in order."""
    asked: list[str] = []
    real = search_module.create_store

    def canned(*args: Any, **kwargs: Any) -> Any:
        store = real(*args, **kwargs)

        def text_search(
            collection: str, query: str, *, limit: int, predicates: Sequence[Any] = (), **_: Any
        ) -> pa.Table:
            [name] = [name for name in _RANKED if name in collection]
            asked.append(name)
            years = {item.value for item in predicates if item.field == "filing_year"}
            rows = [row for row in _RANKED[name] if not years or row[2] in years][:limit]
            return pa.table(
                {
                    "chunk_id": pa.array([row[0] for row in rows], pa.string()),
                    "document_id": pa.array([row[1] for row in rows], pa.string()),
                    "filing_year": pa.array([row[2] for row in rows], pa.int64()),
                    "text": pa.array(["rate risk" for _ in rows], pa.string()),
                    "_score": pa.array([float(-i) for i in range(len(rows))], pa.float64()),
                }
            )

        monkeypatch.setattr(store, "text_search", text_search)
        return store

    monkeypatch.setattr(search_module, "create_store", canned)
    return asked


def _compare(project: Path, expression: str, **kwargs: Any) -> Any:
    return compare_retrieval_variants(
        project, compare=expression, baseline=None, target=None, profiles_dir=None, **kwargs
    )


def test_a_group_is_scored_as_one_index_over_its_routed_members(
    published: Path, searched: list[str]
) -> None:
    [result] = run_retrieval_evaluation(published, select="filings")

    # The filtered query is routed to the one member that can match; the
    # unfiltered one searches both, the empty member included.
    assert searched == ["filings_dated", "filings_dated", "filings_unfiled"]
    assert {query.query_id: query.ranked_ids for query in result.per_query} == {
        "q_2022": ("d1",),
        "q_any": ("d2", "d1"),
    }
    assert result.aggregate["recall"] == {1: 0.5, 2: 1.0}
    assert (result.model_name, result.granularity, result.status) == (
        "filings", "document", "pass",
    )


def test_the_artifact_records_fanout_and_each_members_generation(
    published: Path, searched: list[str], tmp_path: Path
) -> None:
    results = run_retrieval_evaluation(published, max_group_fanout=3)
    project, _, _ = load_project(published)
    artifact = build_retrieval_eval_artifact(project, results)

    assert artifact["version"] == 4
    monolith, group = artifact["results"]
    assert (monolith["model"], monolith["group"]) == ("filings_all", None)
    assert monolith["store"]["model"] == "filings_all"
    assert {query["members_searched"] for query in monolith["queries"]} == {None}

    assert group["model"] == "filings"
    # One member's provenance would pass for the whole group's.
    assert group["store"] is None
    [declared] = build_manifest(published)["search_groups"]
    block = group["group"]
    assert block["version"] == declared["version"]
    assert (block["target"], block["store_type"]) == ("dev", "lancedb")
    assert (block["max_fanout"], block["fanout"]) == (3, {"min": 1, "max": 2})
    assert [
        (member["model"], member["partition"]) for member in block["members"]
    ] == [(member["model"], member["partition"]) for member in declared["members"]]
    assert all(len(member["generations"]) == 1 for member in block["members"])
    assert {query["query_id"]: query["members_searched"] for query in group["queries"]} == {
        "q_2022": ["filings_dated"],
        "q_any": ["filings_dated", "filings_unfiled"],
    }
    for entry in (monolith, group):
        assert set(entry["latency_ms"]) == {"p50", "p95", "max"}
        assert all(query["latency_ms"] >= 0 for query in entry["queries"])
        assert all(query["requests"] == 1 for query in entry["queries"])

    # A group's recorded run is a baseline `--against` can read.
    recorded = tmp_path / "baseline.json"
    recorded.write_text(json.dumps(artifact), encoding="utf-8")
    assert [item.model_name for item in load_retrieval_eval_artifact(recorded)] == [
        "filings_all", "filings",
    ]


def test_a_group_is_evaluated_as_the_manifest_would_serve_it(published: Path) -> None:
    """No manifest is read, so the members must be the ones it would name."""
    project, _, _ = load_project(published)
    session = SearchSession(published, target=None, profiles_dir=None)
    try:
        members = compiled_group_members(session, project.search_groups[0])
    finally:
        session.close()
    [declared] = build_manifest(published)["search_groups"]
    assert [
        {
            "model": member.model,
            "logical_collection": member.logical_collection,
            "config_fingerprint": member.config_fingerprint,
            "partition": member.partition.identity(),
        }
        for member in members
    ] == declared["members"]


def test_a_group_compares_with_the_index_it_would_replace(
    published: Path, searched: list[str]
) -> None:
    comparison = _compare(published, "filings_all filings")
    artifact = build_retrieval_compare_artifact(comparison)
    assert artifact["version"] == 3
    [test] = artifact["tests"]
    baseline, [variant] = test["baseline"], test["variants"]
    assert (baseline["model"], variant["model"]) == ("filings_all", "filings")
    assert baseline["aggregate"]["recall"] == {1: 1.0, 2: 1.0}
    assert variant["deltas"]["recall"] == {1: -0.5, 2: 0.0}
    assert variant["delta_confidence_intervals"]["recall"][1] == {
        "lower": -1.0, "upper": 0.0, "queries": 2,
    }
    assert [query["query_id"] for query in variant["moved_queries"]] == ["q_any"]
    assert baseline["latency_ms"]["p50"] >= 0 and variant["latency_ms"]["p50"] >= 0

    assert baseline["group"] is None and baseline["code_version"]
    assert variant["code_version"] is None
    assert all(member["code_version"] for member in variant["group"]["members"])

    rows = {line.split("  ")[0]: line.split() for line in format_comparison(comparison)}
    assert len(rows["p50 ms"]) == len(rows["p95 ms"]) == 4
    assert rows["members"][1:] == ["-", "1-2", "of", "2"]
    assert "mode" not in rows


def test_both_sides_answer_one_reading_of_the_golden_set(
    published: Path, searched: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A golden set rebuilt mid-run would otherwise ask the second side
    different questions under the same query ids."""
    reads: list[str] = []
    read = retrieval_eval._read_golden_set

    def counted(adapter: Any, golden_name: str, test_name: str) -> list[dict[str, Any]]:
        reads.append(golden_name)
        return read(adapter, golden_name, test_name)

    monkeypatch.setattr(retrieval_eval, "_read_golden_set", counted)
    [test] = _compare(published, "filings filings_all").tests
    assert reads == ["golden"]
    assert test.variants[0].side.result.golden_set_hash == test.golden_set_hash


def test_a_query_past_the_fanout_limit_fails_rather_than_dropping_a_member(
    published: Path, searched: list[str]
) -> None:
    with pytest.raises(RetrievalEvalError, match=r"'q_any'.*raise --max-group-fanout"):
        run_retrieval_evaluation(published, select="filings", max_group_fanout=1)
    result = CliRunner().invoke(
        cli,
        ["--project-dir", str(published), "eval", "--compare", "filings_all filings",
         "--max-group-fanout", "1"],
    )
    assert result.exit_code == 1
    assert "exceeding max_fanout (1)" in result.output


def test_the_command_reports_a_groups_fanout(published: Path, searched: list[str]) -> None:
    result = CliRunner().invoke(
        cli, ["--project-dir", str(published), "eval", "--select", "filings"]
    )
    assert result.exit_code == 0, result.output
    assert "search group: 1 to 2 of 2 members searched per query (max 16)" in result.output


def test_a_group_published_under_other_settings_is_not_scored(published: Path) -> None:
    """The pins, not the project file, say what serves: an index published
    before the declaration changed would be scored under the wrong name."""
    models = published / "models" / "retrieval.yml"
    text = models.read_text(encoding="utf-8")
    changed = text.replace("filter_role: user}", "filter_role: user, returned: true}")
    assert changed != text
    models.write_text(changed, encoding="utf-8")
    try:
        with pytest.raises(RetrievalEvalError, match="republish it"):
            run_retrieval_evaluation(published, select="filings")
    finally:
        models.write_text(text, encoding="utf-8")


def test_latency_leaves_out_what_a_server_pays_once(
    published: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]
    monkeypatch.setattr(retrieval_eval.time, "perf_counter", lambda: clock[0])

    def fake(
        project: Path, request: SearchRequest, *, timings: PhaseTimings, **_: Any
    ) -> SearchOutcome:
        clock[0] += 9.0
        timings.add("compile", 5.0)
        timings.add("store_open", 2.0)
        timings.add("warehouse_connect", 1.75)
        return SearchOutcome((), False, None)

    monkeypatch.setattr(retrieval_eval, "search", fake)
    [result] = run_retrieval_evaluation(published, select="filings_all")
    assert result.latency_ms() == {"p50": 250.0, "p95": 250.0, "max": 250.0}


# ─── selection and refusals, before any query ───────────────────────────────


def test_a_group_is_selected_by_its_name_alone(tmp_path: Path) -> None:
    _write(tmp_path)
    project, sources, models = load_project(tmp_path)
    dag = validate_project_contract(project, sources, models, tmp_path)

    def select(select: str | None = None, exclude: str | None = None) -> set[str]:
        return select_evaluation_targets(dag, project, select=select, exclude=exclude)

    indexes = {"filings_dated", "filings_unfiled", "filings_all"}
    assert select() == {"embedding_rows", "golden", "filings", *indexes}
    assert select("filings") == {"filings"}
    assert select("tag:filings") == indexes
    assert select("tag:filings filings") == {"filings", *indexes}
    assert "filings" not in select(exclude="filings")
    with pytest.raises(SelectionError, match="takes no `\\+`"):
        select("+filings")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "    granularity: document\n        thresholds",
            "    granularity: record\n        thresholds",
            "`granularity: record` on 'filings_all' but `granularity: document` on 'filings'",
        ),
        ("ref('golden')", "ref('embedding_rows')", "a comparison needs one golden set"),
        ("at: [1, 2]", "at: [2]", r"`at: [2]` on 'filings_all' but `at: [1, 2]`"),
        ("name: held_out", "name: other", "must carry the same tests"),
    ],
)
def test_sides_that_measure_different_things_are_refused_before_the_profile_resolves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old: str, new: str, message: str
) -> None:
    _write(tmp_path)
    models = tmp_path / "models" / "retrieval.yml"
    text = models.read_text(encoding="utf-8")
    assert text.count(old) == 1
    models.write_text(text.replace(old, new), encoding="utf-8")

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the profile was resolved before comparability was checked")

    monkeypatch.setattr(retrieval_compare, "resolve_profile", refuse)
    with pytest.raises(RetrievalEvalError) as excinfo:
        _compare(tmp_path, "filings_all filings")
    assert message in str(excinfo.value)


def test_the_fanout_default_is_the_servers() -> None:
    assert ContextServerSettings.model_fields["max_group_fanout"].default == (
        DEFAULT_MAX_GROUP_FANOUT
    )
    serve = cli.commands["mcp"]
    assert isinstance(serve, click.Group)
    for command in (cli.commands["eval"], serve.commands["serve"]):
        [option] = [item for item in command.params if item.name == "max_group_fanout"]
        assert option.default == DEFAULT_MAX_GROUP_FANOUT
