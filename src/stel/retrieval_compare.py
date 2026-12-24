"""Comparing variants of a search model on one golden set (issue #532).

Two variants of a step exist side by side (`for_each`, see the reference's
"Experimenting with variants"), and `stel eval` scores each against its
golden set, one artifact per model. Which one is better was a diff of two
JSON files by eye. This module runs the same per-model evaluation for every
model in a selection and emits one comparison: per metric, each variant's
value, its delta and paired-bootstrap confidence interval from the baseline;
per query, the ones whose score moved, so a regression is traceable to examples
rather than to a number.

No second scorer. The numbers are `retrieval_eval.py`'s, computed once per
model; this module only lines them up. Comparability is checked before any
query runs: every model must carry the same tests, each on the same golden
set, at the same cutoffs and granularity, or the comparison is meaningless
and refused with both models named.

A side may be a search group (ADR-0089): a group and the monolithic index it
would replace are compared like any two variants, on document ids.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .compiler import validate_project_contract
from .config import load_project
from .config.project import ProjectConfig
from .dag import parse_ref
from .profile import resolve_profile
from .retrieval_eval import (
    EvaluationTarget,
    RetrievalEvalError,
    RetrievalTestResult,
    evaluate_search_models,
    evaluation_targets,
    group_to_dict,
    select_evaluation_targets,
)
from .retrieval_metrics import percentile
from .search import DEFAULT_MAX_GROUP_FANOUT
from .versioning import compute_model_code_version

# A metric is unchanged when it differs by less than this; the means are
# floating-point sums over queries, so exact equality would report a
# "movement" that is only summation order.
_UNCHANGED = 1e-9
DEFAULT_BOOTSTRAP_SEED = 0
DEFAULT_BOOTSTRAP_SAMPLES = 1000
DEFAULT_CONFIDENCE_LEVEL = 0.95


@dataclass(frozen=True)
class Side:
    """One model's result for one test, with the code version that produced
    the index it was scored on -- the identity a reader needs to tie a
    number back to a configuration."""

    model_name: str
    #: None for a search group, which has no code of its own.
    code_version: str | None
    result: RetrievalTestResult
    #: A search group's members and the code version of each.
    member_code_versions: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class QueryMovement:
    query_id: str
    baseline_diagnosis: str
    diagnosis: str
    #: metric -> cutoff -> variant minus baseline; only the cutoffs that moved.
    deltas: Mapping[str, Mapping[int, float]]
    baseline_ranked_ids: tuple[str, ...]
    ranked_ids: tuple[str, ...]


@dataclass(frozen=True)
class VariantComparison:
    side: Side
    #: metric -> cutoff -> variant minus baseline, for every scored cutoff.
    deltas: Mapping[str, Mapping[int, float]]
    #: Percentile paired-bootstrap intervals for variant minus baseline.
    delta_intervals: Mapping[str, Mapping[int, BootstrapInterval | None]]
    moved: tuple[QueryMovement, ...]


@dataclass(frozen=True)
class BootstrapInterval:
    lower: float
    upper: float
    queries: int


@dataclass(frozen=True)
class TestComparison:
    test_name: str
    golden_set: str
    golden_set_hash: str
    granularity: str
    cutoffs: tuple[int, ...]
    baseline: Side
    variants: tuple[VariantComparison, ...]


@dataclass(frozen=True)
class RetrievalComparison:
    project: str
    baseline: str
    #: Baseline first, then the variants in comparison order.
    models: tuple[str, ...]
    tests: tuple[TestComparison, ...]
    #: Every per-model result the comparison was built from, in evaluation
    #: order, so the ordinary eval artifact can be written alongside.
    results: tuple[RetrievalTestResult, ...]
    bootstrap_seed: int
    bootstrap_samples: int
    confidence_level: float

    def status(self) -> str:
        """Worst status over every side: a variant that leaks an excluded id
        is a failed comparison, not a data point."""
        statuses = {result.status for result in self.results}
        for worst in ("fail", "warn"):
            if worst in statuses:
                return worst
        return "pass"


def compare_retrieval_variants(
    project_dir: Path,
    *,
    compare: str,
    baseline: str | None,
    target: str | None,
    profiles_dir: Path | None,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    max_group_fanout: int = DEFAULT_MAX_GROUP_FANOUT,
) -> RetrievalComparison:
    """Evaluate every search model and group `compare` selects and line the results up
    against `baseline` (the first selected model when None).

    Selection order is the order the models were named when every token of
    `compare` is a plain model name, and name order otherwise (a tag or a
    graph operator has no order of its own)."""
    _validate_bootstrap_options(bootstrap_seed, bootstrap_samples, confidence_level)
    project, sources, models = load_project(project_dir)
    dag = validate_project_contract(project, sources, models, project_dir)
    targets = evaluation_targets(project, models)

    # Every refusal below is decided from configuration, before the profile
    # resolves a credential or the golden set is read.
    selected = select_evaluation_targets(dag, project, select=compare, exclude=None)
    ordered = _named_order(selected, compare)
    if len(ordered) < 2:
        raise RetrievalEvalError(
            f"--compare needs at least two search models or groups; '{compare}' selects "
            f"{len(ordered)}: {ordered}"
        )
    if baseline is not None:
        if baseline not in ordered:
            raise RetrievalEvalError(
                f"--baseline '{baseline}' is not among the compared models {ordered}"
            )
        ordered = [baseline, *(name for name in ordered if name != baseline)]
    base = targets[ordered[0]]
    _require_evaluable(base)
    for name in ordered[1:]:
        variant = targets[name]
        _require_evaluable(variant)
        _require_comparable(base, variant)

    resolved = resolve_profile(project, project_dir, target=target, profiles_dir=profiles_dir)
    results = evaluate_search_models(
        project_dir,
        project,
        models,
        resolved,
        selected=set(ordered),
        target=target,
        profiles_dir=profiles_dir,
        max_group_fanout=max_group_fanout,
    )

    versions: dict[str, dict[str, str]] = {}
    for name in ordered:
        group = targets[name].group
        versions[name] = {
            scored: compute_model_code_version(
                targets[scored].model, project, project_dir, resolved=resolved
            )
            for scored in ((name,) if group is None else group.members)
        }

    def side(name: str, result: RetrievalTestResult) -> Side:
        if targets[name].group is None:
            return Side(name, versions[name][name], result)
        return Side(name, None, result, member_code_versions=versions[name])

    by_key = {(result.model_name, result.test_name): result for result in results}

    tests: list[TestComparison] = []
    for test in base.tests:
        base_result = by_key[(base.name, test.name)]
        variants: list[VariantComparison] = []
        for name in ordered[1:]:
            result = by_key[(name, test.name)]
            deltas, moved = compare_results(base_result, result)
            delta_intervals = paired_bootstrap_intervals(
                base_result,
                result,
                seed=bootstrap_seed,
                samples=bootstrap_samples,
                confidence_level=confidence_level,
            )
            variants.append(
                VariantComparison(
                    side=side(name, result),
                    deltas=deltas,
                    delta_intervals=delta_intervals,
                    moved=moved,
                )
            )
        tests.append(
            TestComparison(
                test_name=test.name,
                golden_set=base_result.golden_set,
                golden_set_hash=base_result.golden_set_hash,
                granularity=base_result.granularity,
                cutoffs=tuple(test.at),
                baseline=side(base.name, base_result),
                variants=tuple(variants),
            )
        )
    return RetrievalComparison(
        project=project.name,
        baseline=ordered[0],
        models=tuple(ordered),
        tests=tuple(tests),
        results=tuple(results),
        bootstrap_seed=bootstrap_seed,
        bootstrap_samples=bootstrap_samples,
        confidence_level=confidence_level,
    )


def _validate_bootstrap_options(seed: int, samples: int, confidence_level: float) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise RetrievalEvalError("--bootstrap-seed must be an integer")
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise RetrievalEvalError("bootstrap samples must be a positive integer")
    if not 0.0 < confidence_level < 1.0:
        raise RetrievalEvalError("bootstrap confidence level must be between 0 and 1")


def paired_bootstrap_intervals(
    baseline: RetrievalTestResult,
    variant: RetrievalTestResult,
    *,
    seed: int,
    samples: int,
    confidence_level: float,
) -> dict[str, dict[int, BootstrapInterval | None]]:
    """Percentile CIs over resampled per-query metric deltas, paired by ID."""
    baseline_queries = {query.query_id: query for query in baseline.per_query}
    variant_queries = {query.query_id: query for query in variant.per_query}
    intervals: dict[str, dict[int, BootstrapInterval | None]] = {}
    keys = sorted(
        {
            (metric, cutoff)
            for query in baseline.per_query
            for metric, values in query.values.items()
            for cutoff in values
        }
        | {
            (metric, cutoff)
            for query in variant.per_query
            for metric, values in query.values.items()
            for cutoff in values
        }
    )
    paired_ids = sorted(baseline_queries.keys() & variant_queries.keys())
    for metric, cutoff in keys:
        paired_deltas = [
            variant_queries[query_id].values[metric][cutoff]
            - baseline_queries[query_id].values[metric][cutoff]
            for query_id in paired_ids
            if metric in baseline_queries[query_id].values
            and metric in variant_queries[query_id].values
            and cutoff in baseline_queries[query_id].values.get(metric, {})
            and cutoff in variant_queries[query_id].values.get(metric, {})
        ]
        if not paired_deltas:
            intervals.setdefault(metric, {})[cutoff] = None
            continue
        rng = random.Random(_metric_seed(seed, metric, cutoff))
        means = sorted(
            sum(paired_deltas[rng.randrange(len(paired_deltas))] for _ in paired_deltas)
            / len(paired_deltas)
            for _ in range(samples)
        )
        tail = (1.0 - confidence_level) / 2.0
        intervals.setdefault(metric, {})[cutoff] = BootstrapInterval(
            lower=percentile(means, tail),
            upper=percentile(means, 1.0 - tail),
            queries=len(paired_deltas),
        )
    return intervals


def _metric_seed(seed: int, metric: str, cutoff: int) -> int:
    """Derive a stable independent RNG stream without process-randomized hash()."""
    payload = f"{seed}:{metric}:{cutoff}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _named_order(selected: set[str], compare: str) -> list[str]:
    tokens = compare.split()
    if all(token in selected for token in tokens):
        return list(dict.fromkeys(tokens))
    return sorted(selected)


def _require_evaluable(item: EvaluationTarget) -> None:
    if item.model.search is None:
        raise RetrievalEvalError(
            f"--compare selected '{item.name}', which is not a search model"
        )
    if not item.tests:
        raise RetrievalEvalError(
            f"--compare selected '{item.name}', which declares no retrieval_tests"
        )


def _require_comparable(base: EvaluationTarget, variant: EvaluationTarget) -> None:
    """The same tests on the same ground truth, or the numbers are not
    comparable and the comparison is refused before a query runs."""
    base_tests = {test.name: test for test in base.tests}
    variant_tests = {test.name: test for test in variant.tests}
    if set(base_tests) != set(variant_tests):
        raise RetrievalEvalError(
            f"--compare: '{base.name}' declares retrieval_tests "
            f"{sorted(base_tests)} but '{variant.name}' declares "
            f"{sorted(variant_tests)}; compared models must carry the same tests"
        )
    for name, base_test in base_tests.items():
        variant_test = variant_tests[name]
        base_golden = parse_ref(base_test.golden_set)
        variant_golden = parse_ref(variant_test.golden_set)
        if base_golden != variant_golden:
            raise RetrievalEvalError(
                f"--compare: test '{name}' scores '{base.name}' against golden "
                f"set '{base_golden}' but '{variant.name}' against "
                f"'{variant_golden}'; a comparison needs one golden set"
            )
        for field_name in ("at", "granularity"):
            base_value = getattr(base_test, field_name)
            variant_value = getattr(variant_test, field_name)
            if base_value != variant_value:
                raise RetrievalEvalError(
                    f"--compare: test '{name}' sets `{field_name}: "
                    f"{_render(base_value)}` on '{base.name}' but `{field_name}: "
                    f"{_render(variant_value)}` on '{variant.name}'"
                )


def _render(value: object) -> str:
    return json.dumps(list(value)) if isinstance(value, tuple) else str(value)


def compare_results(
    baseline: RetrievalTestResult, variant: RetrievalTestResult
) -> tuple[dict[str, dict[int, float]], tuple[QueryMovement, ...]]:
    """Aggregate deltas over every scored metric and cutoff, and the queries
    whose per-query score moved. A rank change that changes no metric is not
    a movement: two irrelevant results swapping places is noise."""
    deltas: dict[str, dict[int, float]] = {}
    for metric, by_cutoff in baseline.aggregate.items():
        variant_by_cutoff = variant.aggregate.get(metric, {})
        deltas[metric] = {
            cutoff: variant_by_cutoff.get(cutoff, 0.0) - value
            for cutoff, value in by_cutoff.items()
        }

    variant_queries = {query.query_id: query for query in variant.per_query}
    moved: list[QueryMovement] = []
    for base_query in baseline.per_query:
        variant_query = variant_queries.get(base_query.query_id)
        if variant_query is None:
            continue
        query_deltas = _query_deltas(base_query.values, variant_query.values)
        if not query_deltas:
            continue
        moved.append(
            QueryMovement(
                query_id=base_query.query_id,
                baseline_diagnosis=base_query.diagnosis.value,
                diagnosis=variant_query.diagnosis.value,
                deltas=query_deltas,
                baseline_ranked_ids=base_query.ranked_ids,
                ranked_ids=variant_query.ranked_ids,
            )
        )
    return deltas, tuple(moved)


def _query_deltas(
    baseline: Mapping[str, Mapping[int, float]],
    variant: Mapping[str, Mapping[int, float]],
) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    for metric in sorted(set(baseline) | set(variant)):
        base_by_cutoff = baseline.get(metric, {})
        variant_by_cutoff = variant.get(metric, {})
        for cutoff in sorted(set(base_by_cutoff) | set(variant_by_cutoff)):
            delta = variant_by_cutoff.get(cutoff, 0.0) - base_by_cutoff.get(cutoff, 0.0)
            if abs(delta) >= _UNCHANGED:
                out.setdefault(metric, {})[cutoff] = delta
    return out


RETRIEVAL_COMPARE_FILENAME = "retrieval_compare.json"
# 3: each side carries `latency_ms` and `group` (ADR-0089). A side may be a
#    search group; then its `code_version` is null and each `group` member
#    carries its own.
RETRIEVAL_COMPARE_ARTIFACT_VERSION = 3


def _side_dict(side: Side) -> dict[str, Any]:
    result = side.result
    group = group_to_dict(result)
    if group is not None:
        for member in group["members"]:
            member["code_version"] = side.member_code_versions.get(member["model"])
    return {
        "model": side.model_name,
        "code_version": side.code_version,
        "mode": result.mode,
        "status": result.status,
        "latency_ms": result.latency_ms(),
        "group": group,
        "aggregate": result.aggregate,
        "policy_violations": [
            {"query_id": v.query_id, "kind": v.kind, "ids": list(v.ids)}
            for v in result.policy_violations
        ],
    }


def build_retrieval_compare_artifact(comparison: RetrievalComparison) -> dict[str, Any]:
    """The machine-readable comparison. Metrics, model names, each side's
    code_version, and query ids with the ids each side ranked -- never chunk
    text, prompt text, or anything from a profile."""
    return {
        "version": RETRIEVAL_COMPARE_ARTIFACT_VERSION,
        "project": comparison.project,
        "baseline": comparison.baseline,
        "models": list(comparison.models),
        "status": comparison.status(),
        "bootstrap": {
            "method": "paired_percentile",
            "confidence_level": comparison.confidence_level,
            "samples": comparison.bootstrap_samples,
            "seed": comparison.bootstrap_seed,
        },
        "tests": [
            {
                "test": test.test_name,
                "golden_set": test.golden_set,
                "golden_set_hash": test.golden_set_hash,
                "granularity": test.granularity,
                "cutoffs": list(test.cutoffs),
                "baseline": _side_dict(test.baseline),
                "variants": [
                    {
                        **_side_dict(variant.side),
                        "deltas": variant.deltas,
                        "delta_confidence_intervals": {
                            metric: {
                                cutoff: (
                                    {
                                        "lower": interval.lower,
                                        "upper": interval.upper,
                                        "queries": interval.queries,
                                    }
                                    if interval is not None
                                    else None
                                )
                                for cutoff, interval in by_cutoff.items()
                            }
                            for metric, by_cutoff in variant.delta_intervals.items()
                        },
                        "moved_queries": [
                            {
                                "query_id": movement.query_id,
                                "baseline_diagnosis": movement.baseline_diagnosis,
                                "diagnosis": movement.diagnosis,
                                "deltas": movement.deltas,
                                "baseline_ranked_ids": list(movement.baseline_ranked_ids),
                                "ranked_ids": list(movement.ranked_ids),
                            }
                            for movement in variant.moved
                        ],
                    }
                    for variant in test.variants
                ],
            }
            for test in comparison.tests
        ],
    }


def write_retrieval_compare_artifact(
    project_dir: Path, project: ProjectConfig, comparison: RetrievalComparison
) -> Path:
    target_dir = (project_dir / project.target_path).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    out = target_dir / RETRIEVAL_COMPARE_FILENAME
    out.write_text(
        json.dumps(build_retrieval_compare_artifact(comparison), indent=2),
        encoding="utf-8",
    )
    return out


def format_comparison(comparison: RetrievalComparison) -> list[str]:
    """One table per test: a row per metric@k, a column per model, the
    variants' cells carrying their delta from the baseline. Then the moved
    queries per variant, each with the ranking on both sides."""
    lines: list[str] = []
    cell = _comparison_cell_width(comparison)
    label = _metric_label_width(comparison)
    for test in comparison.tests:
        queries = len(test.baseline.result.per_query)
        lines.append(
            f"{test.test_name}: golden_set={test.golden_set} ({queries} queries, "
            f"granularity={test.granularity}); baseline {test.baseline.model_name}"
        )
        names = "".join(f"{name:<{cell + 2}}" for name in comparison.models)
        header = f"{'metric':<{label}}" + names
        lines.append(header.rstrip())
        lines.append("-" * len(header.rstrip()))
        for metric, by_cutoff in test.baseline.result.aggregate.items():
            for cutoff in test.cutoffs:
                baseline_value = f"{by_cutoff.get(cutoff, 0.0):.3f}"
                row = f"{f'{metric}@{cutoff}':<{label}}{baseline_value:<{cell + 2}}"
                for variant in test.variants:
                    row += f"{_variant_cell(variant, metric, cutoff):<{cell + 2}}"
                lines.append(row.rstrip())
        lines.extend(_format_status_row(test, cell, label))
        lines.extend(_format_search_rows(test, cell, label))
        for variant in test.variants:
            lines.extend(_format_movements(variant))
        lines.append("")
    return lines


def _metric_label_width(comparison: RetrievalComparison) -> int:
    """The label column, sized from the labels printed (as table_layout.py does
    for model names) so it always ends in a space: ``precision@1000`` is 14
    characters, which a fixed 14 left touching the baseline value (ALE-891)."""
    width = 14
    for test in comparison.tests:
        for metric in test.baseline.result.aggregate:
            for cutoff in test.cutoffs:
                width = max(width, len(f"{metric}@{cutoff}") + 1)
    return width


def _comparison_cell_width(comparison: RetrievalComparison) -> int:
    width = max(18, *(len(name) for name in comparison.models))
    for test in comparison.tests:
        for metric, by_cutoff in test.baseline.result.aggregate.items():
            for cutoff, value in by_cutoff.items():
                width = max(width, len(f"{value:.3f}"))
                for variant in test.variants:
                    width = max(width, len(_variant_cell(variant, metric, cutoff)))
        for side in (test.baseline, *(variant.side for variant in test.variants)):
            width = max(width, len(side.result.status))
    return width


def _variant_cell(variant: VariantComparison, metric: str, cutoff: int) -> str:
    value = variant.side.result.aggregate.get(metric, {}).get(cutoff, 0.0)
    delta = variant.deltas.get(metric, {}).get(cutoff, 0.0)
    interval = variant.delta_intervals.get(metric, {}).get(cutoff)
    interval_text = (
        f" [{interval.lower:+.3f}, {interval.upper:+.3f}]"
        if interval is not None
        else " [n/a]"
    )
    return f"{value:.3f} ({delta:+.3f}){interval_text}"


def _format_status_row(test: TestComparison, cell: int, label: int) -> list[str]:
    row = f"{'status':<{label}}{test.baseline.result.status:<{cell + 2}}"
    for variant in test.variants:
        row += f"{variant.side.result.status:<{cell + 2}}"
    return [row.rstrip()]


def _format_search_rows(test: TestComparison, cell: int, label: int) -> list[str]:
    """How each side answered, which no metric row shows: per-query latency, a
    group's fan-out, and the mode when the sides did not run the same one."""
    results = [test.baseline.result, *(variant.side.result for variant in test.variants)]
    rows: list[tuple[str, list[str]]] = []
    latencies = [result.latency_ms() for result in results]
    if any(latency is not None for latency in latencies):
        rows += [
            (
                f"{name} ms",
                ["-" if latency is None else f"{latency[name]:.1f}" for latency in latencies],
            )
            for name in ("p50", "p95")
        ]
    if any(result.group is not None for result in results):
        rows.append(("members", [_fanout_cell(result) for result in results]))
    if len({result.mode for result in results}) > 1:
        rows.append(("mode", [result.mode for result in results]))
    return [
        (f"{name:<{label}}" + "".join(f"{value:<{cell + 2}}" for value in cells)).rstrip()
        for name, cells in rows
    ]


def _fanout_cell(result: RetrievalTestResult) -> str:
    fanout = result.fanout()
    if result.group is None or fanout is None:
        return "-"
    fewest, most = fanout
    searched = str(most) if fewest == most else f"{fewest}-{most}"
    return f"{searched} of {len(result.group.members)}"


def _format_movements(variant: VariantComparison) -> list[str]:
    name = variant.side.model_name
    if not variant.moved:
        return [f"  {name}: no query moved"]
    lines = [f"  {name}: {len(variant.moved)} query(ies) moved"]
    for movement in variant.moved:
        changes = ", ".join(
            f"{metric}@{cutoff} {delta:+.3f}"
            for metric, by_cutoff in movement.deltas.items()
            for cutoff, delta in by_cutoff.items()
        )
        lines.append(f"    {movement.query_id}: {changes}")
        lines.append(
            f"      ranked {_ids(movement.baseline_ranked_ids)} -> {_ids(movement.ranked_ids)}"
        )
    return lines


def _ids(ids: Sequence[str]) -> str:
    shown = list(ids[:5])
    suffix = f", +{len(ids) - 5}" if len(ids) > 5 else ""
    return "[" + ", ".join(shown) + suffix + "]"


# ── regression against a recorded run (issue #957) ─────────────────────────


@dataclass(frozen=True)
class Regression:
    metric: str
    cutoff: int
    delta: float


@dataclass(frozen=True)
class AgainstTest:
    """One (model, test) scored now against the same one in the prior run."""

    model_name: str
    test_name: str
    #: metric -> cutoff -> (prior value, current value).
    values: Mapping[str, Mapping[int, tuple[float, float]]]
    #: metric -> cutoff -> current minus prior.
    deltas: Mapping[str, Mapping[int, float]]
    delta_intervals: Mapping[str, Mapping[int, BootstrapInterval | None]]
    moved: tuple[QueryMovement, ...]
    #: Cutoffs that fell by more than the tolerance; always empty without one.
    regressions: tuple[Regression, ...]


@dataclass(frozen=True)
class AgainstReport:
    #: None means report only: nothing is a regression and the exit is unchanged.
    tolerance: float | None
    tests: tuple[AgainstTest, ...]
    bootstrap_seed: int
    bootstrap_samples: int
    confidence_level: float

    def regressed(self) -> bool:
        return any(test.regressions for test in self.tests)


def compare_against_prior(
    prior: Sequence[RetrievalTestResult],
    current: Sequence[RetrievalTestResult],
    *,
    tolerance: float | None,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> AgainstReport:
    """Line `current` up against a recorded run, test by test, with the same
    deltas, moved queries and paired-bootstrap intervals `--compare` reports.

    Every current result needs a prior one on the same golden set (by content
    hash), the same query ids, granularity and cutoffs; otherwise the numbers
    measure different things and the comparison is refused, never scored on
    the intersection. A prior result with no current counterpart is ignored:
    `--select` may evaluate fewer tests than the recorded run held."""
    _validate_bootstrap_options(bootstrap_seed, bootstrap_samples, confidence_level)
    if tolerance is not None and not tolerance >= 0.0:
        raise RetrievalEvalError("--tolerance must be a number >= 0")
    prior_by_key = {(result.model_name, result.test_name): result for result in prior}
    tests: list[AgainstTest] = []
    for result in current:
        recorded = prior_by_key.get((result.model_name, result.test_name))
        if recorded is None:
            raise RetrievalEvalError(
                f"--against: the recorded run has no result for test "
                f"'{result.test_name}' on '{result.model_name}'; evaluate only "
                "tests it recorded (--select), or record a new baseline"
            )
        _require_same_ground_truth(recorded, result)
        deltas, moved = compare_results(recorded, result)
        tests.append(
            AgainstTest(
                model_name=result.model_name,
                test_name=result.test_name,
                values={
                    metric: {
                        cutoff: (value, result.aggregate[metric][cutoff])
                        for cutoff, value in by_cutoff.items()
                    }
                    for metric, by_cutoff in recorded.aggregate.items()
                },
                deltas=deltas,
                delta_intervals=paired_bootstrap_intervals(
                    recorded,
                    result,
                    seed=bootstrap_seed,
                    samples=bootstrap_samples,
                    confidence_level=confidence_level,
                ),
                moved=moved,
                regressions=_regressions(deltas, tolerance),
            )
        )
    return AgainstReport(
        tolerance=tolerance,
        tests=tuple(tests),
        bootstrap_seed=bootstrap_seed,
        bootstrap_samples=bootstrap_samples,
        confidence_level=confidence_level,
    )


def _regressions(
    deltas: Mapping[str, Mapping[int, float]], tolerance: float | None
) -> tuple[Regression, ...]:
    if tolerance is None:
        return ()
    return tuple(
        Regression(metric, cutoff, delta)
        for metric, by_cutoff in deltas.items()
        for cutoff, delta in by_cutoff.items()
        if -delta > tolerance + _UNCHANGED
    )


def _require_same_ground_truth(prior: RetrievalTestResult, current: RetrievalTestResult) -> None:
    label = f"test '{current.test_name}' on '{current.model_name}'"
    prior_ids = {query.query_id for query in prior.per_query}
    current_ids = {query.query_id for query in current.per_query}
    if prior_ids != current_ids:
        gone = sorted(prior_ids - current_ids)
        new = sorted(current_ids - prior_ids)
        raise RetrievalEvalError(
            f"--against: {label} scores different queries than the recorded run "
            f"(only in the recorded run: {gone}; only now: {new}); the golden set "
            "changed, so record a new baseline with `stel eval` before comparing"
        )
    if prior.golden_set_hash != current.golden_set_hash:
        raise RetrievalEvalError(
            f"--against: {label} has the same query ids but different golden-set "
            "content (labels, queries or filters changed since the recorded run); "
            "record a new baseline with `stel eval` before comparing"
        )
    if prior.granularity != current.granularity:
        raise RetrievalEvalError(
            f"--against: {label} is `granularity: {current.granularity}` now but "
            f"`{prior.granularity}` in the recorded run"
        )
    prior_keys = {(m, c) for m, by in prior.aggregate.items() for c in by}
    current_keys = {(m, c) for m, by in current.aggregate.items() for c in by}
    if prior_keys != current_keys:
        raise RetrievalEvalError(
            f"--against: {label} scores different metrics or cutoffs (`at`) than the "
            "recorded run; record a new baseline with `stel eval` before comparing"
        )


def format_against(report: AgainstReport) -> list[str]:
    """One block per test: a row per metric@k with prior, current, delta and
    interval, a `REGRESSED` marker past the tolerance, then the moved queries."""
    tolerance = "report only" if report.tolerance is None else f"tolerance {report.tolerance:.3f}"
    lines = [f"against the recorded run ({tolerance})"]
    for test in report.tests:
        lines.append(f"{test.model_name} / {test.test_name}")
        regressed = {(r.metric, r.cutoff) for r in test.regressions}
        for metric, by_cutoff in test.values.items():
            for cutoff, (before, now) in by_cutoff.items():
                interval = test.delta_intervals.get(metric, {}).get(cutoff)
                interval_text = (
                    f" [{interval.lower:+.3f}, {interval.upper:+.3f}]"
                    if interval is not None
                    else " [n/a]"
                )
                marker = "  REGRESSED" if (metric, cutoff) in regressed else ""
                lines.append(
                    f"  {f'{metric}@{cutoff}':<16}{before:.3f} -> {now:.3f} "
                    f"({test.deltas[metric][cutoff]:+.3f}){interval_text}{marker}"
                )
        lines.extend(_format_against_moves(test))
    return lines


def _format_against_moves(test: AgainstTest) -> list[str]:
    if not test.moved:
        return ["  no query moved"]
    lines = [f"  {len(test.moved)} query(ies) moved"]
    for movement in test.moved:
        changes = ", ".join(
            f"{metric}@{cutoff} {delta:+.3f}"
            for metric, by_cutoff in movement.deltas.items()
            for cutoff, delta in by_cutoff.items()
        )
        lines.append(f"    {movement.query_id}: {changes}")
        lines.append(
            f"      ranked {_ids(movement.baseline_ranked_ids)} -> {_ids(movement.ranked_ids)}"
        )
    return lines


def against_to_dict(report: AgainstReport) -> dict[str, Any]:
    """The `against` block of `retrieval_eval.json`: no query text, only ids
    and numbers, as the rest of the artifact."""
    return {
        "tolerance": report.tolerance,
        "regressed": report.regressed(),
        "bootstrap": {
            "seed": report.bootstrap_seed,
            "samples": report.bootstrap_samples,
            "confidence_level": report.confidence_level,
        },
        "tests": [
            {
                "model": test.model_name,
                "test": test.test_name,
                "deltas": {
                    metric: {str(cutoff): delta for cutoff, delta in by_cutoff.items()}
                    for metric, by_cutoff in test.deltas.items()
                },
                "delta_intervals": {
                    metric: {
                        str(cutoff): (
                            None
                            if interval is None
                            else {"lower": interval.lower, "upper": interval.upper}
                        )
                        for cutoff, interval in by_cutoff.items()
                    }
                    for metric, by_cutoff in test.delta_intervals.items()
                },
                "regressions": [
                    {"metric": r.metric, "cutoff": r.cutoff, "delta": r.delta}
                    for r in test.regressions
                ],
                "moved_queries": [
                    {
                        "query_id": m.query_id,
                        "baseline_ranked_ids": list(m.baseline_ranked_ids),
                        "ranked_ids": list(m.ranked_ids),
                        "deltas": {
                            metric: {str(c): d for c, d in by_cutoff.items()}
                            for metric, by_cutoff in m.deltas.items()
                        },
                    }
                    for m in test.moved
                ],
            }
            for test in report.tests
        ],
    }
