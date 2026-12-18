"""`stel eval --against` compares a run with a recorded retrieval_eval.json
(issue #957, ALE-1072): deltas and moved queries, a tolerance that fails the
run, and a refusal when the two runs did not score the same ground truth."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from stel import retrieval_eval
from stel.cli import cli
from stel.config import load_project
from stel.retrieval_compare import compare_against_prior
from stel.retrieval_eval import (
    RetrievalEvalError,
    RetrievalTestResult,
    build_retrieval_eval_artifact,
    load_retrieval_eval_artifact,
)
from stel.retrieval_metrics import QueryDiagnosis, QueryMetrics


def _query(query_id: str, recall: float, ranked: tuple[str, ...] = ("a",)) -> QueryMetrics:
    return QueryMetrics(
        query_id=query_id,
        diagnosis=QueryDiagnosis.OK,
        values={"recall": {10: recall}, "mrr": {10: recall}},
        ranked_ids=ranked,
        missing_ids=(),
    )


def _result(
    recalls: dict[str, float],
    *,
    golden_hash: str = "h1",
    granularity: str = "record",
) -> RetrievalTestResult:
    queries = [_query(query_id, recall) for query_id, recall in recalls.items()]
    mean = sum(recalls.values()) / len(recalls)
    return RetrievalTestResult(
        model_name="m",
        test_name="t",
        golden_set="golden",
        mode="text",
        granularity=granularity,
        per_query=queries,
        aggregate={"recall": {10: mean}, "mrr": {10: mean}},
        golden_set_hash=golden_hash,
    )


def test_a_fall_past_the_tolerance_is_a_regression() -> None:
    prior = [_result({"q1": 1.0, "q2": 1.0})]
    current = [_result({"q1": 1.0, "q2": 0.5})]
    report = compare_against_prior(prior, current, tolerance=0.1)
    assert report.regressed()
    test = report.tests[0]
    assert {(r.metric, r.cutoff) for r in test.regressions} == {("recall", 10), ("mrr", 10)}
    assert test.deltas["recall"][10] == pytest.approx(-0.25)
    assert [m.query_id for m in test.moved] == ["q2"]
    interval = test.delta_intervals["recall"][10]
    assert interval is not None
    assert interval.queries == 2


def test_a_fall_within_the_tolerance_is_not_a_regression() -> None:
    prior = [_result({"q1": 1.0, "q2": 1.0})]
    current = [_result({"q1": 1.0, "q2": 0.5})]
    assert not compare_against_prior(prior, current, tolerance=0.25).regressed()


def test_no_tolerance_reports_and_never_regresses() -> None:
    prior = [_result({"q1": 1.0, "q2": 1.0})]
    current = [_result({"q1": 0.0, "q2": 0.0})]
    report = compare_against_prior(prior, current, tolerance=None)
    assert not report.regressed()
    assert report.tests[0].deltas["recall"][10] == pytest.approx(-1.0)


def test_an_improvement_is_not_a_regression() -> None:
    prior = [_result({"q1": 0.5})]
    current = [_result({"q1": 1.0})]
    assert not compare_against_prior(prior, current, tolerance=0.0).regressed()


def test_different_query_ids_are_refused_not_intersected() -> None:
    prior = [_result({"q1": 1.0, "q2": 1.0})]
    current = [_result({"q1": 1.0, "q3": 1.0})]
    with pytest.raises(RetrievalEvalError, match=r"different queries.*q2.*q3"):
        compare_against_prior(prior, current, tolerance=0.1)


def test_changed_golden_set_content_is_refused() -> None:
    prior = [_result({"q1": 1.0}, golden_hash="old")]
    current = [_result({"q1": 1.0}, golden_hash="new")]
    with pytest.raises(RetrievalEvalError, match="golden-set content"):
        compare_against_prior(prior, current, tolerance=0.1)


def test_changed_granularity_is_refused() -> None:
    prior = [_result({"q1": 1.0})]
    current = [_result({"q1": 1.0}, granularity="document")]
    with pytest.raises(RetrievalEvalError, match="granularity"):
        compare_against_prior(prior, current, tolerance=0.1)


def test_changed_cutoffs_are_refused() -> None:
    prior = [_result({"q1": 1.0})]
    current = [_result({"q1": 1.0})]
    current[0].aggregate["recall"] = {5: 1.0}
    with pytest.raises(RetrievalEvalError, match="cutoffs"):
        compare_against_prior(prior, current, tolerance=0.1)


def test_a_test_missing_from_the_recorded_run_is_refused() -> None:
    other = _result({"q1": 1.0})
    other.test_name = "other"
    with pytest.raises(RetrievalEvalError, match="no result for test 't'"):
        compare_against_prior([other], [_result({"q1": 1.0})], tolerance=0.1)


def test_a_recorded_test_not_evaluated_now_is_ignored() -> None:
    other = _result({"q1": 1.0})
    other.test_name = "other"
    prior = [other, _result({"q1": 1.0})]
    report = compare_against_prior(prior, [_result({"q1": 1.0})], tolerance=None)
    assert [t.test_name for t in report.tests] == ["t"]


def test_negative_tolerance_is_refused() -> None:
    with pytest.raises(RetrievalEvalError, match="tolerance"):
        compare_against_prior([_result({"q1": 1.0})], [_result({"q1": 1.0})], tolerance=-0.1)


# ── the recorded artifact round-trips ────────────────────────────────────────


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    (project / "stel_project.yml").write_text(
        "name: against_demo\nversion: '0.1.0'\nprofile: against_demo\n", encoding="utf-8"
    )
    (project / "profiles.yml").write_text(
        "against_demo:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
        "        type: duckdb\n        path: target/data.duckdb\n        schema: analytics\n",
        encoding="utf-8",
    )
    return project


def _record(project: Path, results: list[RetrievalTestResult], path: Path) -> None:
    config, _sources, _models = load_project(project)
    path.write_text(
        json.dumps(build_retrieval_eval_artifact(config, results)), encoding="utf-8"
    )


def test_a_recorded_artifact_loads_back_to_the_same_numbers(tmp_path: Path) -> None:
    project = _project(tmp_path)
    original = [_result({"q1": 1.0, "q2": 0.5})]
    recorded = tmp_path / "baseline.json"
    _record(project, original, recorded)
    loaded = load_retrieval_eval_artifact(recorded)
    assert loaded[0].aggregate == original[0].aggregate
    assert loaded[0].golden_set_hash == "h1"
    assert [q.values for q in loaded[0].per_query] == [q.values for q in original[0].per_query]
    assert not compare_against_prior(loaded, original, tolerance=0.0).regressed()


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", json.dumps({"version": 1, "results": []}), json.dumps({"version": 3})],
)
def test_an_unusable_recorded_file_is_refused(tmp_path: Path, content: str) -> None:
    path = tmp_path / "baseline.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(RetrievalEvalError, match="--against"):
        load_retrieval_eval_artifact(path)


def test_a_missing_recorded_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RetrievalEvalError, match="not a file"):
        load_retrieval_eval_artifact(tmp_path / "absent.json")


# ── the CLI: exit code, refusal, and what is written ─────────────────────────


@pytest.fixture
def cli_project(tmp_path: Path) -> Path:
    return _project(tmp_path)


def _run(
    project: Path, monkeypatch: pytest.MonkeyPatch, now: list[RetrievalTestResult], *args: str
) -> tuple[int, str]:
    monkeypatch.setattr(retrieval_eval, "run_retrieval_evaluation", lambda *a, **k: now)
    res = CliRunner().invoke(cli, ["--project-dir", str(project), "eval", *args])
    return res.exit_code, res.output


def test_cli_exits_one_when_a_metric_falls_past_the_tolerance(
    cli_project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = tmp_path / "baseline.json"
    _record(cli_project, [_result({"q1": 1.0, "q2": 1.0})], recorded)
    now = [_result({"q1": 1.0, "q2": 0.5})]
    code, output = _run(
        cli_project, monkeypatch, now, "--against", str(recorded), "--tolerance", "0.1"
    )
    assert code == 1, output
    assert "REGRESSED" in output
    assert "q2" in output
    artifact = json.loads(
        (cli_project / "target" / "retrieval_eval.json").read_text(encoding="utf-8")
    )
    assert artifact["version"] == 3
    assert artifact["against"]["regressed"] is True
    assert artifact["against"]["tolerance"] == 0.1


def test_cli_without_a_tolerance_reports_and_exits_zero(
    cli_project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = tmp_path / "baseline.json"
    _record(cli_project, [_result({"q1": 1.0, "q2": 1.0})], recorded)
    now = [_result({"q1": 1.0, "q2": 0.0})]
    code, output = _run(cli_project, monkeypatch, now, "--against", str(recorded))
    assert code == 0, output
    assert "report only" in output
    assert "-0.500" in output


def test_cli_refusal_exits_nonzero_and_leaves_the_artifact_alone(
    cli_project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = tmp_path / "baseline.json"
    _record(cli_project, [_result({"q1": 1.0})], recorded)
    now = [_result({"q1": 1.0, "q2": 1.0})]
    code, output = _run(cli_project, monkeypatch, now, "--against", str(recorded))
    assert code != 0
    assert "different queries" in output
    assert not (cli_project / "target" / "retrieval_eval.json").exists()


def test_cli_reads_the_recorded_file_before_the_run_overwrites_it(
    cli_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = cli_project / "target"
    target.mkdir()
    recorded = target / "retrieval_eval.json"
    _record(cli_project, [_result({"q1": 1.0})], recorded)
    now = [_result({"q1": 0.0})]
    code, output = _run(
        cli_project, monkeypatch, now, "--against", str(recorded), "--tolerance", "0.1"
    )
    assert code == 1, output
    assert "1.000 -> 0.000" in output


def test_cli_tolerance_needs_against(cli_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, output = _run(cli_project, monkeypatch, [], "--tolerance", "0.1")
    assert code == 2
    assert "--against" in output
