"""Golden-set retrieval evaluation orchestration (issue #137).

Reads a golden-set model's rows, executes each query through the same
`search()` API a real caller would use, scores results with
`retrieval_metrics`, applies configured thresholds, and asserts policy hard
failures (required/excluded IDs) independently of ranking-metric averaging —
a query that leaks an excluded ID must fail even if its average recall is
excellent.

A search group's `retrieval_tests` run here too, through the function the MCP
server answers a group query with (ADR-0089).

See docs/architecture/semantic-retrieval.md ("Evaluation (#137)") for the
golden-set row contract and design decisions this module implements.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .adapters import WarehouseAdapter, create_adapter
from .compiler import validate_project_contract
from .config import load_project
from .config.model import ModelConfig
from .config.project import ProjectConfig
from .config.retrieval_test import RetrievalTestConfig
from .config.search_partition import SearchGroupConfig
from .dag import ProjectDAG, SelectionError, parse_ref
from .embedding import resolve_search_embedding_identity
from .hashing import canonical_fingerprint
from .profile import ResolvedProfile, resolve_profile
from .retrieval_metrics import (
    QueryDiagnosis,
    QueryMetrics,
    aggregate_metrics,
    evaluate_query,
    percentile,
)
from .search import (
    DEFAULT_MAX_GROUP_FANOUT,
    SEARCH_LIMIT_CEILING,
    SearchError,
    SearchFilter,
    SearchFilterOperator,
    SearchGroupMember,
    SearchMode,
    SearchOutcome,
    SearchRequest,
    SearchResult,
    SearchSession,
    _search_group,
    compiled_group_members,
    search,
)
from .search_groups import group_version
from .timing import PhaseTimings


class RetrievalEvalError(Exception):
    """Raised when an evaluation cannot run at all (bad golden-set row, search
    setup failure) — distinct from a query merely scoring poorly."""


@dataclass(frozen=True)
class PolicyViolation:
    query_id: str
    kind: str  # "missing_required" | "unexpected_excluded"
    ids: tuple[str, ...]


@dataclass(frozen=True)
class ThresholdStatus:
    key: str  # "<metric>_at_<k>"
    min: float
    actual: float
    severity: str
    status: str  # "pass" | "warn" | "fail"


@dataclass(frozen=True)
class EvaluationTarget:
    """What a retrieval test scores: one search model, or one search group."""

    name: str
    tests: tuple[RetrievalTestConfig, ...]
    #: The model itself, or a group's first member. The compiler has proved a
    #: group's members share query modes, store and embedding identity.
    model: ModelConfig
    group: SearchGroupConfig | None = None


@dataclass(frozen=True)
class QuerySearch:
    """How one golden query was answered, beside what it scored."""

    #: Wall clock of every request the ranking took, less one-time set-up.
    latency_ms: float
    requests: int
    #: The group members this query was routed to; None for a search model.
    members_searched: tuple[str, ...] | None


@dataclass(frozen=True)
class GroupMemberEvidence:
    model: str
    logical_collection: str
    partition: Mapping[str, Any]
    #: Every generation that answered, in the order first seen. Empty when no
    #: query was routed here; more than one means it was republished mid-test.
    generations: tuple[str, ...]


@dataclass(frozen=True)
class GroupEvidence:
    version: str
    target: str
    store_type: str
    max_fanout: int
    members: tuple[GroupMemberEvidence, ...]


@dataclass
class RetrievalTestResult:
    model_name: str
    test_name: str
    golden_set: str
    mode: str
    granularity: str = "record"
    per_query: list[QueryMetrics] = field(default_factory=list)
    aggregate: dict[str, dict[int, float]] = field(default_factory=dict)
    thresholds: list[ThresholdStatus] = field(default_factory=list)
    policy_violations: list[PolicyViolation] = field(default_factory=list)
    duration_seconds: float = 0.0
    embedding_identity: dict[str, Any] | None = None
    store_provenance: dict[str, Any] | None = None
    golden_set_hash: str = ""
    #: By query id. Empty on a result read back from a recorded artifact.
    searches: dict[str, QuerySearch] = field(default_factory=dict)
    #: Set only when a search group was scored.
    group: GroupEvidence | None = None

    def latency_ms(self) -> dict[str, float] | None:
        """Per-query latency summarized, or None when none was measured."""
        measured = sorted(item.latency_ms for item in self.searches.values())
        if not measured:
            return None
        return {
            "p50": round(percentile(measured, 0.5), 3),
            "p95": round(percentile(measured, 0.95), 3),
            "max": measured[-1],
        }

    def fanout(self) -> tuple[int, int] | None:
        """The fewest and most members one query searched, for a group."""
        counts = [
            len(item.members_searched)
            for item in self.searches.values()
            if item.members_searched is not None
        ]
        return (min(counts), max(counts)) if counts else None

    @property
    def status(self) -> str:
        """Worst outcome across thresholds, with any policy violation forcing
        `fail` regardless of threshold severities (issue #137: "security
        exclusions should be hard failures, not averaged away")."""
        if self.policy_violations:
            return "fail"
        statuses = {t.status for t in self.thresholds}
        if "fail" in statuses:
            return "fail"
        if "warn" in statuses:
            return "warn"
        return "pass"


def run_retrieval_evaluation(
    project_dir: Path,
    *,
    select: str | None = None,
    exclude: str | None = None,
    target: str | None = None,
    profiles_dir: Path | None = None,
    max_group_fanout: int = DEFAULT_MAX_GROUP_FANOUT,
) -> list[RetrievalTestResult]:
    project, sources, models = load_project(project_dir)
    dag = validate_project_contract(project, sources, models, project_dir)
    selected = select_evaluation_targets(dag, project, select=select, exclude=exclude)
    resolved = resolve_profile(project, project_dir, target=target, profiles_dir=profiles_dir)
    return evaluate_search_models(
        project_dir,
        project,
        models,
        resolved,
        selected=selected,
        target=target,
        profiles_dir=profiles_dir,
        max_group_fanout=max_group_fanout,
    )


def evaluation_targets(
    project: ProjectConfig, models: Sequence[ModelConfig]
) -> dict[str, EvaluationTarget]:
    """Every model, then every search group, by name. One namespace: the
    compiler refuses a group named like a model."""
    targets = {
        model.name: EvaluationTarget(model.name, tuple(model.retrieval_tests), model)
        for model in models
    }
    for group in project.search_groups:
        first = targets[group.members[0]].model
        targets[group.name] = EvaluationTarget(
            group.name, group.retrieval_tests, first, group=group
        )
    return targets


def select_evaluation_targets(
    dag: ProjectDAG, project: ProjectConfig, *, select: str | None, exclude: str | None
) -> set[str]:
    """Models by the ordinary selector grammar, and search groups by name.

    A group is not a DAG node, so it has no tags, kind or neighbors to select
    it by; selecting a member or a tag its members share never pulls it in.
    No `select` means every model and every group."""
    group_names = {group.name for group in project.search_groups}
    if select:
        chosen, rest = _split_group_names(select, group_names)
        if rest:
            chosen |= set(dag.select_models(select=rest))
    else:
        chosen = group_names | set(dag.select_models())
    if exclude:
        dropped, rest = _split_group_names(exclude, group_names)
        if rest:
            dropped |= set(dag.select_models(select=rest))
        chosen -= dropped
    return chosen


def _split_group_names(expression: str, group_names: set[str]) -> tuple[set[str], str]:
    named: set[str] = set()
    rest: list[str] = []
    for token in expression.split():
        if token in group_names:
            named.add(token)
            continue
        if token.strip("+") in group_names:
            raise SelectionError(
                f"'{token}': a search group is not a graph node, so it takes no `+`; "
                "select it by name"
            )
        rest.append(token)
    return named, " ".join(rest)


def evaluate_search_models(
    project_dir: Path,
    project: ProjectConfig,
    models: list[ModelConfig],
    resolved: ResolvedProfile,
    *,
    selected: set[str],
    target: str | None,
    profiles_dir: Path | None,
    max_group_fanout: int,
) -> list[RetrievalTestResult]:
    """Every `retrieval_tests` entry on the selected search models and groups,
    in project order with groups last, against one warehouse connection. The
    loaded-project entry point for callers that already validated and resolved
    (the comparison in `retrieval_compare.py`), so a project is compiled once.

    Each golden set is read once and shared, so two targets judged on one
    golden set answer the same questions even if its model is rebuilt while
    the evaluation runs."""
    models_by_name = {m.name: m for m in models}
    work = [
        (item, test)
        for item in evaluation_targets(project, models).values()
        if item.name in selected and item.model.search is not None
        for test in item.tests
    ]

    results: list[RetrievalTestResult] = []
    golden_sets: dict[str, list[dict[str, Any]]] = {}
    with create_adapter(resolved.warehouse, project_dir=project_dir) as adapter:
        for item, test in work:
            golden_name = parse_ref(test.golden_set)
            if golden_name not in golden_sets:
                golden_sets[golden_name] = _read_golden_set(adapter, golden_name, test.name)
            # One session per test, as a server would hold: a session per query
            # would put project compilation in every latency, and one shared by
            # all would hand the second target the first one's warm store.
            session = SearchSession(project_dir, target=target, profiles_dir=profiles_dir)
            try:
                results.append(
                    _run_one(
                        session,
                        item,
                        test,
                        golden_name,
                        golden_sets[golden_name],
                        models_by_name,
                        resolved,
                        max_group_fanout=max_group_fanout,
                    )
                )
            finally:
                session.close()
    return results


def _read_golden_set(
    adapter: WarehouseAdapter, golden_name: str, test_name: str
) -> list[dict[str, Any]]:
    golden_rows = adapter.read_table(golden_name).to_dicts()
    if not golden_rows:
        raise RetrievalEvalError(
            f"Retrieval test '{test_name}' golden_set '{golden_name}' has no rows"
        )
    query_ids = [_require_str(row, "query_id", golden_name) for row in golden_rows]
    repeated = sorted(query_id for query_id, n in Counter(query_ids).items() if n > 1)
    if repeated:
        # The contract says unique; a repeat would score twice and, in a
        # comparison, join one side's rows to the other's by id.
        raise RetrievalEvalError(
            f"Golden-set '{golden_name}' repeats query_id {repeated}; query_id "
            "must be unique within a golden set"
        )
    return golden_rows


# Phases a long-lived server pays once rather than per query, so they are not
# part of the latency a caller would see.
_SETUP_PHASES = ("compile", "store_open", "warehouse_connect")


class _Searcher:
    """Answers one test's queries as a server would, noting time and routing."""

    def __init__(
        self, session: SearchSession, item: EvaluationTarget, *, max_group_fanout: int
    ) -> None:
        self._session = session
        self._max_group_fanout = max_group_fanout
        self.members: tuple[SearchGroupMember, ...] = (
            compiled_group_members(session, item.group) if item.group is not None else ()
        )
        self._generations: dict[str, list[str]] = {}
        self._seconds = 0.0
        self._requests = 0
        self._searched: set[str] = set()

    def fetch(
        self, request: SearchRequest, policy_filters: Sequence[SearchFilter]
    ) -> Sequence[SearchResult]:
        timings = PhaseTimings()
        started = time.perf_counter()
        outcome = self._search(request, policy_filters, timings)
        elapsed = time.perf_counter() - started
        phases = timings.snapshot()
        self._seconds += max(0.0, elapsed - sum(phases.get(n, 0.0) for n in _SETUP_PHASES))
        self._requests += 1
        for model, generation in outcome.member_generations.items():
            self._searched.add(model)
            seen = self._generations.setdefault(model, [])
            if generation not in seen:
                seen.append(generation)
        return outcome.results

    def _search(
        self,
        request: SearchRequest,
        policy_filters: Sequence[SearchFilter],
        timings: PhaseTimings,
    ) -> SearchOutcome:
        if self.members:
            return _search_group(
                self._session,
                request,
                self.members,
                max_fanout=self._max_group_fanout,
                policy_filters=policy_filters,
                timings=timings,
            )
        return search(
            self._session.project_dir,
            request,
            policy_filters=policy_filters,
            timings=timings,
            session=self._session,
        )

    def take_query(self) -> QuerySearch:
        """The query just answered; the next `fetch` starts another."""
        taken = QuerySearch(
            latency_ms=round(self._seconds * 1000, 3),
            requests=self._requests,
            members_searched=tuple(sorted(self._searched)) if self.members else None,
        )
        self._seconds, self._requests, self._searched = 0.0, 0, set()
        return taken

    def group_evidence(
        self, model: ModelConfig, resolved: ResolvedProfile
    ) -> GroupEvidence | None:
        if not self.members:
            return None
        assert model.search is not None and resolved.retrieval is not None
        alias = model.search.store or resolved.retrieval.default
        members = tuple(
            GroupMemberEvidence(
                model=member.model,
                logical_collection=member.logical_collection,
                partition=member.partition.identity(),
                generations=tuple(self._generations.get(member.model, ())),
            )
            for member in self.members
        )
        return GroupEvidence(
            version=group_version(
                [{"model": m.model, "partition": m.partition} for m in members]
            ),
            target=resolved.target_name,
            store_type=resolved.retrieval.stores[alias].type,
            max_fanout=self._max_group_fanout,
            members=members,
        )


def _run_one(
    session: SearchSession,
    item: EvaluationTarget,
    test: RetrievalTestConfig,
    golden_name: str,
    golden_rows: list[dict[str, Any]],
    models_by_name: dict[str, ModelConfig],
    resolved: ResolvedProfile,
    *,
    max_group_fanout: int,
) -> RetrievalTestResult:
    model = item.model
    assert model.search is not None
    start = time.monotonic()
    mode = SearchMode(test.mode) if test.mode else _default_mode(model.search.query.modes)
    try:
        searcher = _Searcher(session, item, max_group_fanout=max_group_fanout)
    except SearchError as e:
        raise RetrievalEvalError(f"Retrieval test '{test.name}' failed: {e}") from e

    per_query: list[QueryMetrics] = []
    searches: dict[str, QuerySearch] = {}
    violations: list[PolicyViolation] = []
    store_provenance: dict[str, Any] | None = None
    for row in golden_rows:
        query_id = _require_str(row, "query_id", golden_name)

        def _ctx(field_name: str, _query_id: str = query_id) -> str:
            return _field_context(golden_name, _query_id, field_name)

        request = SearchRequest(
            model=item.name,
            query=row.get("query_text") or None,
            vector=_parse_vector(row.get("query_vector"), context=_ctx("query_vector")),
            mode=SearchMode(row["mode"]) if row.get("mode") else mode,
            filters=_parse_filters(row.get("filters"), context=_ctx("filters")),
        )
        policy_filters = _parse_filters(row.get("policy_filters"), context=_ctx("policy_filters"))

        def _fetch(
            limit: int,
            _request: SearchRequest = request,
            _policy: tuple[SearchFilter, ...] = policy_filters,
            _query_id: str = query_id,
        ) -> Sequence[SearchResult]:
            try:
                return searcher.fetch(replace(_request, limit=limit), _policy)
            except SearchError as e:
                raise RetrievalEvalError(
                    f"Retrieval test '{test.name}' query '{_query_id}' failed: {e}"
                ) from e

        hits, ranked_ids = _retrieve_ranking(
            _fetch, test, context=f"Retrieval test '{test.name}' query '{query_id}'"
        )
        searches[query_id] = searcher.take_query()
        if store_provenance is None and hits and item.group is None:
            # Safe store identity (type, target, logical/physical collection) —
            # the same provenance a real caller sees, captured once per test
            # rather than re-derived; never includes credentials.
            store_provenance = hits[0].provenance.to_dict()

        required_ids = set(_parse_ids(row.get("required_ids"), context=_ctx("required_ids")))
        missing_required = required_ids - set(ranked_ids)
        if missing_required:
            violations.append(
                PolicyViolation(query_id, "missing_required", tuple(sorted(missing_required)))
            )
        excluded_ids = set(_parse_ids(row.get("excluded_ids"), context=_ctx("excluded_ids")))
        found_excluded = excluded_ids & set(ranked_ids)
        if found_excluded:
            violations.append(
                PolicyViolation(query_id, "unexpected_excluded", tuple(sorted(found_excluded)))
            )

        relevant_ids = set(_parse_ids(row.get("relevant_ids"), context=_ctx("relevant_ids")))
        graded = _parse_graded_relevance(
            row.get("graded_relevance"), context=_ctx("graded_relevance")
        )
        _require_a_positive_grade(graded, relevant_ids, context=_ctx("graded_relevance"))
        per_query.append(
            evaluate_query(
                query_id,
                ranked_ids,
                relevant_ids=relevant_ids,
                graded_relevance=graded,
                cutoffs=test.at,
            )
        )

    aggregate = aggregate_metrics(per_query, cutoffs=test.at)
    thresholds = _evaluate_thresholds(test, aggregate)
    embedding_identity = None
    if model.search.vector is not None and model.search.vector.embedding == "inherit":
        try:
            identity = resolve_search_embedding_identity(model, models_by_name)
        except Exception:
            identity = None  # identity is best-effort artifact metadata
        if identity is not None:
            embedding_identity = {
                "provider": identity.provider,
                "model": identity.model,
                "dimensions": identity.dimensions,
                "implementation": identity.implementation,
            }

    return RetrievalTestResult(
        model_name=item.name,
        test_name=test.name,
        golden_set=golden_name,
        mode=mode.value,
        granularity=test.granularity,
        per_query=per_query,
        aggregate=aggregate,
        thresholds=thresholds,
        policy_violations=violations,
        duration_seconds=round(time.monotonic() - start, 3),
        embedding_identity=embedding_identity,
        store_provenance=store_provenance,
        golden_set_hash=canonical_fingerprint(
            golden_rows, domain="dbt_ml/retrieval_eval/golden_set"
        ),
        searches=searches,
        group=searcher.group_evidence(model, resolved),
    )


# Several records of one document can occupy the top of a ranking, so a
# document-granularity test asks the index for more records than the
# cutoffs it scores -- the same multiplier `search()` uses ahead of fusion --
# and asks again, wider, until the deepest cutoff is filled.
_DOCUMENT_OVERFETCH = 4


def _retrieve_ranking(
    fetch: Callable[[int], Sequence[SearchResult]],
    test: RetrievalTestConfig,
    *,
    context: str,
) -> tuple[Sequence[SearchResult], list[str]]:
    """The hits and the ranking the golden set judges: record ids as
    returned, or each hit's document at the rank of its best record.

    Under document granularity the ranking is complete when it holds the
    deepest cutoff's worth of distinct documents or the index returned fewer
    records than asked (nothing more matches). Reaching the request ceiling
    with neither is refused: scoring an incomplete ranking would count
    documents the index was never asked for as misses."""
    deepest = max(test.at)
    if test.granularity == "record":
        hits = fetch(deepest)
        return hits, [hit.record_id for hit in hits]
    limit = min(deepest * _DOCUMENT_OVERFETCH, SEARCH_LIMIT_CEILING)
    while True:
        hits = fetch(limit)
        ranked = _collapse_to_documents(hits)
        if len(ranked) >= deepest or len(hits) < limit:
            return hits, ranked[:deepest]
        if limit >= SEARCH_LIMIT_CEILING:
            raise RetrievalEvalError(
                f"{context}: the first {limit} records span only {len(ranked)} distinct "
                f"document(s), fewer than the deepest cutoff {deepest}, and one request "
                f"cannot return more than {SEARCH_LIMIT_CEILING}; lower `at` or judge "
                "at record granularity"
            )
        limit = min(limit * _DOCUMENT_OVERFETCH, SEARCH_LIMIT_CEILING)


def _collapse_to_documents(hits: Sequence[SearchResult]) -> list[str]:
    """A hit without a document id under document granularity is a data
    defect in the index, not a silent zero -- the compiler already requires
    `document_id_field`."""
    ranked: list[str] = []
    seen: set[str] = set()
    for hit in hits:
        if hit.document_id is None:
            raise RetrievalEvalError(
                f"Record '{hit.record_id}' carries no document id; a "
                "`granularity: document` test cannot place it"
            )
        if hit.document_id in seen:
            continue
        seen.add(hit.document_id)
        ranked.append(hit.document_id)
    return ranked


def _default_mode(declared_modes: frozenset[str]) -> SearchMode:
    """`declared_modes` may also contain `"filter"`, which is not a retrieval
    mode; prefer the richest actual query mode the index supports."""
    for candidate in (SearchMode.HYBRID, SearchMode.VECTOR, SearchMode.TEXT):
        if candidate.value in declared_modes:
            return candidate
    raise RetrievalEvalError(
        "Search model declares no vector/text/hybrid query mode to evaluate"
    )


def _evaluate_thresholds(
    test: RetrievalTestConfig, aggregate: dict[str, dict[int, float]]
) -> list[ThresholdStatus]:
    statuses: list[ThresholdStatus] = []
    for key, threshold in test.thresholds.items():
        metric, _, k_text = key.rpartition("_at_")
        k = int(k_text)
        actual = aggregate.get(metric, {}).get(k, 0.0)
        if actual >= threshold.min:
            status = "pass"
        else:
            status = "warn" if threshold.severity == "warn" else "fail"
        statuses.append(
            ThresholdStatus(
                key=key,
                min=threshold.min,
                actual=actual,
                severity=threshold.severity,
                status=status,
            )
        )
    return statuses


def _require_str(row: dict[str, Any], field_name: str, golden_name: str) -> str:
    value = row.get(field_name)
    if not isinstance(value, str) or not value:
        raise RetrievalEvalError(
            f"Golden-set '{golden_name}' row is missing a non-empty '{field_name}'"
        )
    return value


def _field_context(golden_name: str, query_id: str, field_name: str) -> str:
    return f"Golden-set '{golden_name}' row '{query_id}' field '{field_name}'"


def _parse_json(value: Any, *, context: str) -> Any:
    """Parse a golden-set JSON-typed column. Malformed content is a data
    problem in the golden set, not an internal error — surface it as a
    RetrievalEvalError naming the golden set, row, and field, not a bare
    traceback."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as e:
            raise RetrievalEvalError(f"{context} is not valid JSON: {e}") from e
    return value  # already a native list/dict from the adapter


def _parse_ids(value: Any, *, context: str) -> list[str]:
    parsed = _parse_json(value, context=context)
    if not parsed:
        return []
    try:
        return [str(item) for item in parsed]
    except TypeError as e:
        raise RetrievalEvalError(f"{context} must be a JSON array") from e


def _parse_vector(value: Any, *, context: str) -> tuple[float, ...] | None:
    parsed = _parse_json(value, context=context)
    if not parsed:
        return None
    try:
        return tuple(float(item) for item in parsed)
    except (TypeError, ValueError) as e:
        raise RetrievalEvalError(f"{context} must be a JSON array of numbers") from e


def _parse_graded_relevance(value: Any, *, context: str) -> dict[str, float] | None:
    parsed = _parse_json(value, context=context)
    if not parsed:
        return None
    try:
        grades = {str(k): float(v) for k, v in parsed.items()}
    except (TypeError, ValueError, AttributeError) as e:
        raise RetrievalEvalError(
            f"{context} must be a JSON object mapping id to a numeric grade"
        ) from e
    # NDCG is only bounded by 1 for non-negative, finite grades: a -1 grade
    # lifts a ranking above the ideal one, and NaN poisons the mean and writes
    # invalid JSON into the artifact (#876). `json.loads` accepts both.
    for rid, grade in grades.items():
        if not math.isfinite(grade) or grade < 0:
            raise RetrievalEvalError(
                f"{context} grade for '{rid}' must be a finite, non-negative number, "
                f"got {grade}"
            )
    return grades


def _require_a_positive_grade(
    graded: dict[str, float] | None, relevant_ids: set[str], *, context: str
) -> None:
    """All-zero grades beside non-empty `relevant_ids` leave NDCG undefined
    (the ideal DCG is zero); refuse it as a row error, not a bare ValueError."""
    if graded and relevant_ids and not any(grade > 0 for grade in graded.values()):
        raise RetrievalEvalError(
            f"{context} has no grade above 0, so NDCG is undefined; grade at least one "
            "relevant id above 0 or drop graded_relevance"
        )


def _parse_filters(value: Any, *, context: str) -> tuple[SearchFilter, ...]:
    parsed = _parse_json(value, context=context)
    if not parsed:
        return ()
    try:
        return tuple(
            SearchFilter(
                field=item["field"],
                operator=SearchFilterOperator(item["operator"]),
                value=(
                    tuple(item["value"])
                    if isinstance(item["value"], list)
                    else item["value"]
                ),
            )
            for item in parsed
        )
    except (TypeError, KeyError, ValueError) as e:
        raise RetrievalEvalError(
            f"{context} must be a JSON array of {{field, operator, value}} objects: {e}"
        ) from e


RETRIEVAL_EVAL_FILENAME = "retrieval_eval.json"
# 2: each result carries `granularity` (issue #532).
# 3: an optional top-level `against` block, present only on a run made with
#    `--against` (issue #957).
# 4: each result carries `latency_ms` and `group`, and each query `latency_ms`,
#    `requests` and `members_searched` (ADR-0089). `model` may name a search
#    group; then `group` is an object and `store` is null.
RETRIEVAL_EVAL_ARTIFACT_VERSION = 4
# The oldest artifact `--against` can read: version 2 is the first to carry
# every field the comparison pairs on (golden set hash, granularity).
_OLDEST_COMPARABLE_VERSION = 2


def group_to_dict(result: RetrievalTestResult) -> dict[str, Any] | None:
    """The `group` block of both eval artifacts; None for a search model."""
    group = result.group
    if group is None:
        return None
    fewest, most = result.fanout() or (0, 0)
    return {
        "version": group.version,
        "target": group.target,
        "store_type": group.store_type,
        "max_fanout": group.max_fanout,
        "fanout": {"min": fewest, "max": most},
        "members": [
            {
                "model": member.model,
                "logical_collection": member.logical_collection,
                "partition": dict(member.partition),
                "generations": list(member.generations),
            }
            for member in group.members
        ],
    }


def _search_to_dict(search_record: QuerySearch | None) -> dict[str, Any]:
    if search_record is None:
        return {"latency_ms": None, "requests": None, "members_searched": None}
    members = search_record.members_searched
    return {
        "latency_ms": search_record.latency_ms,
        "requests": search_record.requests,
        "members_searched": None if members is None else list(members),
    }


def build_retrieval_eval_artifact(
    project: ProjectConfig,
    results: list[RetrievalTestResult],
    *,
    against: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A machine-readable record of one `stel eval` run — safe for CI
    comparison and docs rendering. Never includes secrets, credential-bearing
    profile values, or raw embedding vectors."""
    artifact: dict[str, Any] = {
        "version": RETRIEVAL_EVAL_ARTIFACT_VERSION,
        "project": project.name,
        "results": [
            {
                "model": r.model_name,
                "test": r.test_name,
                "golden_set": r.golden_set,
                "golden_set_hash": r.golden_set_hash,
                "mode": r.mode,
                "granularity": r.granularity,
                "store": r.store_provenance,
                "group": group_to_dict(r),
                "embedding": r.embedding_identity,
                "status": r.status,
                "duration_seconds": r.duration_seconds,
                "latency_ms": r.latency_ms(),
                "thresholds": [
                    {
                        "key": t.key,
                        "min": t.min,
                        "actual": t.actual,
                        "severity": t.severity,
                        "status": t.status,
                    }
                    for t in r.thresholds
                ],
                "policy_violations": [
                    {"query_id": v.query_id, "kind": v.kind, "ids": list(v.ids)}
                    for v in r.policy_violations
                ],
                "aggregate": r.aggregate,
                "queries": [
                    {
                        "query_id": q.query_id,
                        "diagnosis": q.diagnosis.value,
                        "ranked_ids": list(q.ranked_ids),
                        "missing_ids": list(q.missing_ids),
                        "metrics": q.values,
                        **_search_to_dict(r.searches.get(q.query_id)),
                    }
                    for q in r.per_query
                ],
            }
            for r in results
        ],
    }
    if against is not None:
        artifact["against"] = against
    return artifact


def write_retrieval_eval_artifact(
    project_dir: Path,
    project: ProjectConfig,
    results: list[RetrievalTestResult],
    *,
    against: dict[str, Any] | None = None,
) -> Path:
    target_dir = (project_dir / project.target_path).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    out = target_dir / RETRIEVAL_EVAL_FILENAME
    payload = build_retrieval_eval_artifact(project, results, against=against)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def load_retrieval_eval_artifact(path: Path) -> list[RetrievalTestResult]:
    """Read a recorded `retrieval_eval.json` back into results, carrying what a
    comparison pairs on: the golden set's fingerprint, each query's metrics and
    ranking, and the aggregate. Thresholds and provenance are not restored.

    A file that is missing, unparseable or of a version too old to carry the
    golden-set fingerprint is a `RetrievalEvalError` naming the file, never a
    comparison against whatever could be read."""
    if not path.is_file():
        raise RetrievalEvalError(f"--against: '{path}' is not a file")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise RetrievalEvalError(f"--against: cannot read '{path}': {e}") from e
    version = payload.get("version") if isinstance(payload, dict) else None
    if not isinstance(version, int) or version < _OLDEST_COMPARABLE_VERSION:
        raise RetrievalEvalError(
            f"--against: '{path}' is not a retrieval_eval.json of version "
            f">= {_OLDEST_COMPARABLE_VERSION} (found {version!r}); re-run `stel eval` "
            "to record one that can be compared"
        )
    try:
        return [_result_from_artifact(entry) for entry in payload["results"]]
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise RetrievalEvalError(
            f"--against: '{path}' does not have the retrieval_eval.json shape: {e!r}"
        ) from e


def _cutoff_map(raw: dict[str, Any]) -> dict[int, float]:
    return {int(cutoff): float(value) for cutoff, value in raw.items()}


def _result_from_artifact(entry: dict[str, Any]) -> RetrievalTestResult:
    per_query = [
        QueryMetrics(
            query_id=query["query_id"],
            diagnosis=QueryDiagnosis(query["diagnosis"]),
            values={
                metric: _cutoff_map(by_cutoff) for metric, by_cutoff in query["metrics"].items()
            },
            ranked_ids=tuple(query["ranked_ids"]),
            missing_ids=tuple(query["missing_ids"]),
        )
        for query in entry["queries"]
    ]
    return RetrievalTestResult(
        model_name=entry["model"],
        test_name=entry["test"],
        golden_set=entry["golden_set"],
        mode=entry["mode"],
        granularity=entry["granularity"],
        per_query=per_query,
        aggregate={
            metric: _cutoff_map(by_cutoff) for metric, by_cutoff in entry["aggregate"].items()
        },
        golden_set_hash=entry["golden_set_hash"],
    )
