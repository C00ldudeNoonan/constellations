from __future__ import annotations

import concurrent.futures
import fnmatch
import logging
import os
import shutil
import threading
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from .adapters import (
    AdapterError,
    ReadPredicate,
    StateScope,
    SyncWatermark,
    TableContentFingerprint,
    WarehouseAdapter,
    create_adapter,
)
from .adapters.serialized import SerializedAdapter
from .append_log import RUN_LOG_SCHEMA, run_log_rows, write_rows
from .atomic_file import temporary_target
from .budget import BudgetLedger
from .checks import TestResult, run_model_tests, validate_test_requirements
from .compiler import (
    validate_project_contract,
    validate_retrieval_capabilities,
    validate_sql_model_statements,
    validate_warehouse_capabilities,
)
from .config import load_project
from .config.model import (
    ModelConfig,
)
from .config.profile import WarehouseConfig
from .config.project import ProjectConfig
from .config.source import SourceConfig
from .cost_guard import (
    CostConfirmation,
    format_cost_refusal,
    full_refresh_rows,
    project_cost,
)
from .dag import NodeKind, ProjectDAG, is_dbt_ref, parse_ref
from .downstream import versions_before_run
from .exception_chain import release_frames
from .execution import ApprovalRequiredError
from .execution import ModelRunResult as ModelRunResult
from .execution import RunError as RunError
from .execution import chunk as _chunk_execution
from .execution import cost as _cost_execution
from .execution import embed as _embed_execution
from .execution import errors as _errors_execution
from .execution import eval as _eval_execution
from .execution import extraction as _extraction_execution
from .execution import llm as _llm_execution
from .execution import ml as _ml_execution
from .execution import search as _search_execution
from .execution import transform as _transform_execution
from .execution import usage as _usage_execution
from .execution.contracts import SourceDeletionRefused, SourceRootUnavailable
from .execution.data_version import VersionedAdapter
from .execution.deletion_guard import is_valid_approval, refused_source_deletions
from .logging_setup import REPORTER_ECHO_EXTRA
from .manifest import (
    TARGET_MANIFESTS_DIRNAME,
    RunContext,
    capture_manifest,
    compute_modified_models,
    is_target_manifest_name,
)
from .paths import is_link, resolve_within_project
from .plan import (
    ModelPlan,
    plan_models,
    price_plans,
    record_consumed_ancestors,
    record_published_identity,
    run_log_relation,
)
from .profile import (
    ResolvedProfile,
    apply_source_path_overrides,
    resolve_profile,
    validate_inference_dependencies,
)
from .progress import get_reporter
from .read_filters import parse_read_filters
from .reprocess_guard import format_refusals, guard_reprocess
from .run_events import RUN_EVENTS_DIRNAME, clean_run_events, new_invocation_id
from .search_groups import model_partition_predicates
from .sharing.hidden import RebuiltRows
from .sharing.landing import LandingError
from .sharing.reach import reach_of
from .sharing.warehouse_access import ShareWarehouseError
from .sources import DocumentRef, SourceError, SourceRootError, get_document_source
from .star_map import STAR_MAP_DIRNAME, clean_star_maps
from .versioning import compute_model_code_version
from .vocabulary_sources import has_warehouse_vocabularies, resolve_warehouse_vocabularies

log = logging.getLogger(__name__)

_CHUNK_INPUT_EXCLUDED_FIELDS = _chunk_execution._CHUNK_INPUT_EXCLUDED_FIELDS
_chunk_document_ids = _chunk_execution.chunk_document_ids
_chunk_input_hash = _chunk_execution.chunk_input_hash
_chunk_row = _chunk_execution.chunk_row
_run_chunk_model = _chunk_execution.run_chunk_model

_run_sql_model = _transform_execution.run_sql_model
_run_transform_model = _transform_execution.run_transform_model
_validate_agent_context_output = _transform_execution._validate_agent_context_output
_artifact_error_text = _errors_execution.artifact_error_text

_estimate_cost = _cost_execution.estimate_cost
_budget_cost_estimator = _cost_execution.budget_cost_estimator

DiscoveredSource = _extraction_execution.DiscoveredSource
_run_extraction_model = _extraction_execution.run_extraction_model
# Compatibility re-export: the declared-field dtype contract now consumed by
# execution/llm.py directly.
_EXTRACTION_FIELD_DTYPES = _extraction_execution.EXTRACTION_FIELD_DTYPES

_run_embed_model = _embed_execution.run_embed_model
_add_provider_usage = _usage_execution.add_provider_usage

_run_llm_model = _llm_execution.run_llm_model
_run_eval_model = _eval_execution.run_eval_model

_run_search_model = _search_execution.run_search_model
_run_ml_model = _ml_execution.run_ml_model


def _modified_set(
    models: list[ModelConfig],
    project_dir: Path,
    state: Path | None,
    *,
    project: ProjectConfig,
    resolved: ResolvedProfile,
) -> set[str] | None:
    """None when no state manifest was given (state:modified then errors in
    selection); otherwise the models whose code_version diverged from it."""
    if state is None:
        return None
    return compute_modified_models(
        models,
        project_dir,
        state,
        project=project,
        resolved=resolved,
    )


def _preflight_inference(
    models: list[ModelConfig], dag: ProjectDAG, project: ProjectConfig,
    project_dir: Path, resolved: ResolvedProfile, state: Path | None,
    select: str | None, exclude: str | None,
) -> bool:
    """Validate selected providers, deferring only when state needs warehouse terms."""
    uses_state = "state:" in (select or "") or "state:" in (exclude or "")
    if uses_state and has_warehouse_vocabularies(project):
        dag.select_models(select=select, exclude=exclude, modified=set() if state else None)
        return False
    modified = (
        _modified_set(models, project_dir, state, project=project, resolved=resolved)
        if uses_state
        else None
    )
    selected = set(dag.select_models(select=select, exclude=exclude, modified=modified))
    validate_inference_dependencies(
        [model for model in models if model.name in selected], project, resolved
    )
    return True


@dataclass
class BuildResult:
    """What a run has done so far. A caller that passes its own can still report
    the finished models when the run ends by raising (ADR-0096)."""

    run_results: list[ModelRunResult] = field(default_factory=list)
    test_results: list[TestResult] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    #: Models whose tests ran, including those that declare none.
    tested: set[str] = field(default_factory=set)
    #: What each failed model of a build raised, without its traceback. A plain
    #: run raises its failure instead, and must not also keep it here: this record
    #: is in a frame of that traceback, so the two would keep the adapter alive.
    failures: dict[str, RunError] = field(default_factory=dict)
    #: None until the project and profile have loaded.
    context: RunContext | None = None
    #: What a build is about to run, in order. None until it starts on the first
    #: model, and on a plain run, which tests nothing and so reports no downstream.
    selected: list[str] | None = None
    #: The recorded `data_version` of each model before this build.
    versions_before: dict[str, str] = field(default_factory=dict)


def _validate_deletion_approvals(
    approvals: Mapping[str, str] | None,
    models: list[ModelConfig],
    full_refresh: bool,
    source_filter: Sequence[str],
    read_filter: Sequence[tuple[str, str, str]],
) -> None:
    if not approvals:
        return
    if full_refresh or source_filter or read_filter:
        raise RunError("Source deletion approval requires an unfiltered incremental run.")
    guarded = {
        model.name
        for model in models
        if model.extraction is not None and model.extraction.takes_deletion_approval
    }
    if not isinstance(approvals, Mapping) or any(
        not isinstance(name, str) or name not in guarded or not is_valid_approval(token)
        for name, token in approvals.items()
    ):
        raise RunError(
            "Invalid source deletion approval; expected a model with on_source_deletion: "
            "guard or a source_deletion_limit, and its SHA-256 token."
        )


def _validate_guarded_full_refresh(
    *,
    full_refresh: bool,
    models: list[ModelConfig],
    dag: ProjectDAG,
    select: str | None,
    exclude: str | None,
) -> None:
    if not full_refresh:
        return
    guarded = {
        model.name
        for model in models
        if model.extraction is not None and model.extraction.on_source_deletion == "guard"
    }
    if not guarded:
        return
    if "state:" in (select or "") or "state:" in (exclude or ""):
        raise _guarded_full_refresh(
            "A guarded project cannot combine --full-refresh with state selectors."
        )
    if guarded.intersection(dag.select_models(select=select, exclude=exclude)):
        raise _guarded_full_refresh(
            "A guarded extraction model cannot run with --full-refresh."
        )


def _guarded_full_refresh(message: str) -> ApprovalRequiredError:
    return ApprovalRequiredError(
        message,
        code="guarded_full_refresh",
        action=(
            "Run without --full-refresh. The guard then lists the deletions it needs "
            "a person to approve."
        ),
    )


def _validate_deletion_approval_selection(
    approvals: Mapping[str, str] | None,
    dag: ProjectDAG,
    select: str | None,
    exclude: str | None,
) -> None:
    if not approvals:
        return
    if "state:" in (select or "") or "state:" in (exclude or ""):
        raise RunError("Source deletion approval cannot use state selectors.")
    if not set(approvals).issubset(dag.select_models(select=select, exclude=exclude)):
        raise RunError("Source deletion approval names a model outside the selection.")


def run_project(
    project_dir: Path,
    *,
    full_refresh: bool = False,
    reprocess_all: bool = False,
    select: str | None = None,
    exclude: str | None = None,
    target: str | None = None,
    profiles_dir: Path | None = None,
    threads: int = 1,
    state: Path | None = None,
    source_filter: Sequence[str] = (),
    read_filter: Sequence[tuple[str, str, str]] = (),
    new_only: bool = False,
    deletion_approvals: Mapping[str, str] | None = None,
    accept_reprocess: bool = False,
    accept_cost: bool = False,
    confirm_cost: CostConfirmation | None = None,
    persist_manifest: bool = False,
    invocation_id: str | None = None,
    record: BuildResult | None = None,
) -> list[ModelRunResult]:
    """Execute selected models; CLI callers also persist the captured manifest.

    `record`, when given, is filled as models finish, including the row of the
    model whose failure ends the run."""
    record = BuildResult() if record is None else record
    if new_only and (full_refresh or reprocess_all or deletion_approvals):
        raise RunError(
            "--new-only cannot be combined with --full-refresh, --reprocess-all, "
            "or source deletion approval."
        )
    _reject_conflicting_reprocess_flags(
        full_refresh=full_refresh, reprocess_all=reprocess_all
    )
    project, sources, models = load_project(project_dir)
    dag = validate_project_contract(project, sources, models, project_dir)
    _validate_deletion_approvals(
        deletion_approvals, models, full_refresh, source_filter, read_filter
    )
    _validate_guarded_full_refresh(
        full_refresh=full_refresh, models=models, dag=dag, select=select, exclude=exclude
    )
    _validate_deletion_approval_selection(deletion_approvals, dag, select, exclude)
    # Validate --source-filter before resolving the profile: it is a deterministic
    # option error that a missing credential / bad profile must not mask, and a
    # rejected filter should not resolve credentials first (#266 review). The
    # select/exclude closure is a superset of the final (state-narrowed)
    # selection, so validating it is safe.
    subset_run = (
        _prepare_subset_run(
            source_filter,
            full_refresh=full_refresh,
            selected=dag.select_models(select=select, exclude=exclude),
            models=models,
        )
        if source_filter
        else False
    )
    # Deliberately NOT resolved here. `--read-filter` with a `state:` selector
    # needs the modified set, which needs the manifest, which is loaded below
    # -- so validating this early raises "selector requires --state" for a
    # caller who supplied --state (issue #417 review). Validation happens once
    # the real selection exists.
    read_predicates: tuple[ReadPredicate, ...] = ()
    resolved = resolve_profile(
        project, project_dir, target=target, profiles_dir=profiles_dir
    )
    record.context = RunContext(project, sources, models, resolved)
    inference_checked = _preflight_inference(
        models, dag, project, project_dir, resolved, state, select, exclude
    )
    log.info(
        "resolved profile '%s' target '%s' -> %s warehouse",
        project.profile,
        resolved.target_name,
        resolved.warehouse.type,
    )
    sources = apply_source_path_overrides(sources, resolved)
    adapter = create_adapter(resolved.warehouse, project_dir=project_dir)
    resolve_warehouse_vocabularies(project, sources, models, project_dir, adapter)
    selected = dag.select_models(
        select=select,
        exclude=exclude,
        modified=_modified_set(
            models,
            project_dir,
            state,
            project=project,
            resolved=resolved,
        ),
    )
    if not inference_checked:
        validate_inference_dependencies(
            [model for model in models if model.name in set(selected)], project, resolved
        )
    if new_only:
        selected_names = set(selected)
        unsupported = sorted(
            model.name
            for model in models
            if model.name in selected_names
            and (model.embed is None or model.materialization != "incremental")
        )
        if unsupported:
            raise RunError(
                "--new-only requires only incremental embed models. Unsupported: "
                + ", ".join(unsupported)
            )
    if deletion_approvals and not set(deletion_approvals).issubset(selected):
        raise RunError("Source deletion approval names a model outside the selection.")
    validate_warehouse_capabilities(
        [model for model in models if model.name in set(selected)],
        adapter,
    )
    validate_sql_model_statements(
        [model for model in models if model.name in set(selected)],
        adapter,
        project_dir,
        resolved.target_name,
    )
    if source_filter:
        subset_run = _prepare_subset_run(
            source_filter,
            full_refresh=full_refresh,
            selected=selected,
            models=models,
            adapter=adapter,
        )
    if read_filter:
        read_predicates = _prepare_read_filter(
            read_filter,
            full_refresh=full_refresh,
            selected=selected,
            models=models,
        )
        # Either filter flag makes the whole invocation additive: absence from
        # a deliberately narrowed run is not removal (issue #417).
        subset_run = True
    subset_run = subset_run or new_only
    validate_retrieval_capabilities(
        [model for model in models if model.name in set(selected)], project, resolved
    )
    dbt_ref_models = sorted(
        model.name
        for model in models
        if model.name in set(selected)
        and model.source is not None
        and is_dbt_ref(model.source)
    )
    if dbt_ref_models:
        # A dbt_ref('...') source reads a dbt-built table, which only dbt can
        # resolve. These models run in embedded mode (dbt-duckdb Python models via
        # `stel.dbt_embed.materialize`), not the standalone runner (#177).
        raise RunError(
            "Models "
            + ", ".join(f"'{name}'" for name in dbt_ref_models)
            + " use a `dbt_ref(...)` source and can only run in embedded mode "
            "(dbt-duckdb) via `stel codegen` + `dbt build`, not standalone "
            "`stel run`/`build`."
        )

    manifest = (
        capture_manifest(
            project_dir, project=project, sources=sources, models=models, resolved=resolved
        )
        if persist_manifest
        else None
    )
    reporter = get_reporter()
    reporter.run_started(
        len(selected),
        target=resolved.target_name,
        warehouse=resolved.warehouse.type,
        project_total=len(models),
        model_names=list(selected),
    )
    log.info(
        "selected %d of %d model(s)",
        len(selected),
        len(models),
        extra=REPORTER_ECHO_EXTRA,
    )

    required_sources = set(dag.required_sources(selected))

    models_by_name = {m.name: m for m in models}

    run_budget = _run_budget_ledger(resolved)
    rebuilt = RebuiltRows(reach_of(sources, models))

    def _run(name: str, adapter: WarehouseAdapter) -> ModelRunResult:
        model_started_at = datetime.now(UTC).isoformat()
        model_start = time.monotonic()
        versioned = VersionedAdapter(adapter, name)
        try:
            result = _dispatch(name, cast(WarehouseAdapter, versioned))
            _follow_withdrawn(rebuilt, adapter, name)
        except RunError as e:
            e.model_name = name
            failed = _failed_model_result(
                models_by_name[name],
                e,
                started_at=model_started_at,
                duration_seconds=round(time.monotonic() - model_start, 3),
            )
            failed.data_version = versioned.reported_version(clean=False)
            record.run_results.append(failed)
            raise
        result.data_version = versioned.reported_version(clean=not result.errors)
        record.run_results.append(result)
        return result

    def _dispatch(name: str, adapter: WarehouseAdapter) -> ModelRunResult:
        return _run_model(
            model=models_by_name[name],
            models_by_name=models_by_name,
            project=project,
            project_dir=project_dir,
            source_docs=source_docs,
            adapter=adapter,
            resolved=resolved,
            full_refresh=full_refresh,
            reprocess_all=reprocess_all,
            dag=dag,
            threads=threads,
            run_budget=run_budget,
            subset_run=subset_run,
            deletion_approval=(deletion_approvals or {}).get(name),
            read_predicates=read_predicates,
            new_only=new_only,
        )

    started_at = datetime.now(UTC).isoformat()
    with adapter.writer_claim(), adapter:
        source_docs = _discover_sources(
            [source for source in sources if source.name in required_sources],
            project_dir,
            source_filter=source_filter,
            warehouse=resolved.warehouse,
            extracted=extracted_sources([models_by_name[name] for name in selected]),
        )
        log.info("connected to %s warehouse", resolved.warehouse.type)
        if not subset_run:
            _enforce_source_deletion_limits(
                [models_by_name[name] for name in selected],
                project=project,
                adapter=adapter,
                resolved=resolved,
                source_docs=source_docs,
                approvals=deletion_approvals or {},
            )
        # Both pre-run guards count reprocessing of published rows. New-only
        # skips those keys, and the run budget still governs provider calls.
        if not new_only:
            _enforce_spend_guards(
                selected,
                models_by_name=models_by_name,
                dag=dag,
                project=project,
                project_dir=project_dir,
                adapter=adapter,
                resolved=resolved,
                full_refresh=full_refresh,
                reprocess_all=reprocess_all,
                accept_reprocess=accept_reprocess,
                accept_cost=accept_cost,
                confirm_cost=confirm_cost,
            )
        skipped_results: list[ModelRunResult] = []

        def _skip(name: str) -> None:
            skipped_results.append(_skipped_result(models_by_name[name]))
            reporter.model_skipped(name, "upstream failed")

        if threads > 1 and len(selected) > 1:
            results_by_name = _run_in_batches(dag, selected, adapter, _run, threads, _skip)
        else:
            results_by_name = _run_sequentially(dag, selected, adapter, _run, _skip)

        results = [results_by_name[name] for name in selected if name in results_by_name]
        # Parallel models finish in any order; the report keeps the DAG's.
        record.run_results[:] = results
        # Written inside the adapter context, after the models it describes:
        # best-effort by contract, so a log failure never turns a successful
        # run into a failed one (issue #306).
        write_rows(
            adapter,
            resolved.run_log,
            run_log_rows(
                [*results, *skipped_results],
                invocation_id=invocation_id or new_invocation_id(),
                started_at=started_at,
                completed_at=datetime.now(UTC).isoformat(),
                profile_target=resolved.target_name,
                # `run` has no notion of tests: null columns, not zeros.
                test_results=None,
            ),
            schema=RUN_LOG_SCHEMA,
            what="the run log",
        )

    errored = sum(1 for r in results if r.errors)
    reporter.run_finished(
        ok=len(results) - errored, errored=errored, skipped=len(skipped_results)
    )
    if manifest is not None:
        manifest.write()
    return results


def build_project(
    project_dir: Path,
    *,
    full_refresh: bool = False,
    reprocess_all: bool = False,
    select: str | None = None,
    exclude: str | None = None,
    target: str | None = None,
    profiles_dir: Path | None = None,
    threads: int = 1,
    store_failures: bool = False,
    state: Path | None = None,
    source_filter: Sequence[str] = (),
    read_filter: Sequence[tuple[str, str, str]] = (),
    deletion_approvals: Mapping[str, str] | None = None,
    accept_reprocess: bool = False,
    accept_cost: bool = False,
    confirm_cost: CostConfirmation | None = None,
    persist_manifest: bool = False,
    invocation_id: str | None = None,
    record: BuildResult | None = None,
) -> BuildResult:
    """Run + test each model in dependency order. A model whose run errors or
    whose tests hard-fail blocks all its descendants, which are reported as
    skipped (dbt `build` semantics). `persist_manifest` writes the configuration
    captured before execution rather than reloading it after publication.

    `record`, when given, is filled as models finish, and is what is returned."""
    out = BuildResult() if record is None else record
    _reject_conflicting_reprocess_flags(
        full_refresh=full_refresh, reprocess_all=reprocess_all
    )
    project, sources, models = load_project(project_dir)
    dag = validate_project_contract(project, sources, models, project_dir)
    _validate_deletion_approvals(
        deletion_approvals, models, full_refresh, source_filter, read_filter
    )
    _validate_guarded_full_refresh(
        full_refresh=full_refresh, models=models, dag=dag, select=select, exclude=exclude
    )
    _validate_deletion_approval_selection(deletion_approvals, dag, select, exclude)
    # Validate --source-filter before resolving the profile: it is a deterministic
    # option error that a missing credential / bad profile must not mask, and a
    # rejected filter should not resolve credentials first (#266 review). The
    # select/exclude closure is a superset of the final (state-narrowed)
    # selection, so validating it is safe.
    subset_run = (
        _prepare_subset_run(
            source_filter,
            full_refresh=full_refresh,
            selected=dag.select_models(select=select, exclude=exclude),
            models=models,
        )
        if source_filter
        else False
    )
    # Deliberately NOT resolved here. `--read-filter` with a `state:` selector
    # needs the modified set, which needs the manifest, which is loaded below
    # -- so validating this early raises "selector requires --state" for a
    # caller who supplied --state (issue #417 review). Validation happens once
    # the real selection exists.
    read_predicates: tuple[ReadPredicate, ...] = ()
    resolved = resolve_profile(
        project, project_dir, target=target, profiles_dir=profiles_dir
    )
    out.context = RunContext(project, sources, models, resolved)
    inference_checked = _preflight_inference(
        models, dag, project, project_dir, resolved, state, select, exclude
    )
    log.info(
        "resolved profile '%s' target '%s' -> %s warehouse",
        project.profile,
        resolved.target_name,
        resolved.warehouse.type,
    )
    sources = apply_source_path_overrides(sources, resolved)
    adapter = create_adapter(resolved.warehouse, project_dir=project_dir)
    resolve_warehouse_vocabularies(project, sources, models, project_dir, adapter)
    selected = dag.select_models(
        select=select,
        exclude=exclude,
        modified=_modified_set(
            models,
            project_dir,
            state,
            project=project,
            resolved=resolved,
        ),
    )
    if not inference_checked:
        validate_inference_dependencies(
            [model for model in models if model.name in set(selected)], project, resolved
        )
    if deletion_approvals and not set(deletion_approvals).issubset(selected):
        raise RunError("Source deletion approval names a model outside the selection.")
    validate_warehouse_capabilities(
        [model for model in models if model.name in set(selected)],
        adapter,
    )
    validate_sql_model_statements(
        [model for model in models if model.name in set(selected)],
        adapter,
        project_dir,
        resolved.target_name,
    )
    if source_filter:
        subset_run = _prepare_subset_run(
            source_filter,
            full_refresh=full_refresh,
            selected=selected,
            models=models,
            adapter=adapter,
        )
    if read_filter:
        read_predicates = _prepare_read_filter(
            read_filter,
            full_refresh=full_refresh,
            selected=selected,
            models=models,
        )
        # Either filter flag makes the whole invocation additive: absence from
        # a deliberately narrowed run is not removal (issue #417).
        subset_run = True
    validate_retrieval_capabilities(
        [model for model in models if model.name in set(selected)], project, resolved
    )
    dbt_ref_models = sorted(
        model.name
        for model in models
        if model.name in set(selected)
        and model.source is not None
        and is_dbt_ref(model.source)
    )
    if dbt_ref_models:
        # A dbt_ref('...') source reads a dbt-built table, which only dbt can
        # resolve. These models run in embedded mode (dbt-duckdb Python models via
        # `stel.dbt_embed.materialize`), not the standalone runner (#177).
        raise RunError(
            "Models "
            + ", ".join(f"'{name}'" for name in dbt_ref_models)
            + " use a `dbt_ref(...)` source and can only run in embedded mode "
            "(dbt-duckdb) via `stel codegen` + `dbt build`, not standalone "
            "`stel run`/`build`."
        )

    manifest = (
        capture_manifest(
            project_dir, project=project, sources=sources, models=models, resolved=resolved
        )
        if persist_manifest
        else None
    )
    reporter = get_reporter()
    reporter.run_started(
        len(selected),
        target=resolved.target_name,
        warehouse=resolved.warehouse.type,
        project_total=len(models),
        model_names=list(selected),
    )
    log.info(
        "selected %d of %d model(s)",
        len(selected),
        len(models),
        extra=REPORTER_ECHO_EXTRA,
    )

    required_sources = set(dag.required_sources(selected))
    models_by_name = {m.name: m for m in models}

    validate_test_requirements(
        [model for model in models if model.name in set(selected)], resolved
    )
    run_budget = _run_budget_ledger(resolved)
    rebuilt = RebuiltRows(reach_of(sources, models))
    blocked: set[str] = set()
    skipped_results: list[ModelRunResult] = []

    started_at = datetime.now(UTC).isoformat()
    with adapter.writer_claim(), adapter:
        source_docs = _discover_sources(
            [source for source in sources if source.name in required_sources],
            project_dir,
            source_filter=source_filter,
            warehouse=resolved.warehouse,
            extracted=extracted_sources([models_by_name[name] for name in selected]),
        )
        log.info("connected to %s warehouse", resolved.warehouse.type)
        if not subset_run:
            _enforce_source_deletion_limits(
                [models_by_name[name] for name in selected],
                project=project,
                adapter=adapter,
                resolved=resolved,
                source_docs=source_docs,
                approvals=deletion_approvals or {},
            )
        _enforce_spend_guards(
            selected,
            models_by_name=models_by_name,
            dag=dag,
            project=project,
            project_dir=project_dir,
            adapter=adapter,
            resolved=resolved,
            full_refresh=full_refresh,
            reprocess_all=reprocess_all,
            accept_reprocess=accept_reprocess,
            accept_cost=accept_cost,
            confirm_cost=confirm_cost,
        )
        out.versions_before = versions_before_run(adapter, project, selected)
        out.selected = list(selected)
        for name in selected:
            model = models_by_name[name]
            if name in blocked:
                out.skipped.append(name)
                reporter.model_skipped(name, "upstream failed")
                # Only the log gets a row: `out.run_results` also feeds
                # `run_results.json` and the error count, which a skip is
                # not part of.
                skipped_results.append(_skipped_result(model))
                continue
            # Taken here rather than inside `_run_model`, which cannot report
            # them once it has raised: the failure row below carries the
            # model's own span, not the invocation's (issue #623).
            model_started_at = datetime.now(UTC).isoformat()
            model_start = time.monotonic()
            versioned = VersionedAdapter(adapter, name)
            try:
                result = _run_model(
                    model=model,
                    models_by_name=models_by_name,
                    project=project,
                    project_dir=project_dir,
                    source_docs=source_docs,
                    adapter=cast(WarehouseAdapter, versioned),
                    resolved=resolved,
                    full_refresh=full_refresh,
                    reprocess_all=reprocess_all,
                    dag=dag,
                    threads=threads,
                    run_budget=run_budget,
                    subset_run=subset_run,
                    deletion_approval=(deletion_approvals or {}).get(name),
                    read_predicates=read_predicates,
                )
                _follow_withdrawn(rebuilt, adapter, name)
            except RunError as e:
                e.model_name = name
                release_frames(e)
                out.failures[name] = e
                failed = _failed_model_result(
                    model,
                    e,
                    started_at=model_started_at,
                    duration_seconds=round(time.monotonic() - model_start, 3),
                )
                failed.data_version = versioned.reported_version(clean=False)
                out.run_results.append(failed)
                # _run_model raised before reaching its own model_finished, so
                # the ledger would skip this model entirely without this.
                reporter.model_finished(
                    name,
                    failed.kind,
                    failed.rows_written,
                    failed.duration_seconds,
                    None,
                    failed=True,
                )
                blocked |= dag.descendants(name)
                continue

            result.data_version = versioned.reported_version(clean=not result.errors)
            out.run_results.append(result)
            if result.errors:
                blocked |= dag.descendants(name)
                continue

            log.info("testing %s", name)
            model_tests = (
                []
                if model.search is not None
                else run_model_tests(
                    model,
                    adapter,
                    project_dir=project_dir,
                    store_failures=store_failures,
                    resolved=resolved,
                    run_budget=run_budget,
                )
            )
            out.test_results.extend(model_tests)
            out.tested.add(name)
            if model_tests:
                log.info(
                    "tested %s: %d passed, %d failed",
                    name,
                    sum(1 for t in model_tests if t.status == "pass"),
                    sum(1 for t in model_tests if t.status == "fail"),
                )
            if any(t.is_hard_failure for t in model_tests):
                blocked |= dag.descendants(name)

        # Same contract as `run_project`: written inside the adapter context,
        # after the models it describes, best-effort (issue #575). A build's
        # per-model outcome includes tests, which a plain run has no notion
        # of, so its test counts ride along on the same row.
        write_rows(
            adapter,
            resolved.run_log,
            run_log_rows(
                [*out.run_results, *skipped_results],
                invocation_id=invocation_id or new_invocation_id(),
                started_at=started_at,
                completed_at=datetime.now(UTC).isoformat(),
                profile_target=resolved.target_name,
                test_results=out.test_results,
            ),
            schema=RUN_LOG_SCHEMA,
            what="the run log",
        )

    errored = sum(1 for r in out.run_results if r.errors)
    hard_failed = {t.model_name for t in out.test_results if t.is_hard_failure}
    # A model whose run succeeded but whose tests hard-failed is not "ok" — the
    # footer would otherwise disagree with the exit code.
    errored += len(hard_failed - {r.model_name for r in out.run_results if r.errors})
    reporter.run_finished(
        ok=len(out.run_results) - errored,
        errored=errored,
        skipped=len(out.skipped),
    )
    if manifest is not None:
        manifest.write()
    return out


def _follow_withdrawn(rebuilt: RebuiltRows, adapter: WarehouseAdapter, name: str) -> None:
    """Fails the model, which keeps its descendants, an index above all, from
    publishing rows that nothing would hide."""
    try:
        rebuilt.after(adapter, name)
    except (AdapterError, LandingError, ShareWarehouseError) as error:
        raise RunError(
            f"Could not check '{name}' against the record of withdrawn shares, so nothing is "
            f"built from it: {error}"
        ) from error


def _skipped_result(model: ModelConfig) -> ModelRunResult:
    """The run-log row for a model blocked by a failed upstream."""
    return ModelRunResult(
        model_name=model.name,
        materialization=model.materialization,
        kind=_model_kind_label(model),
        status="skipped",
    )


def _run_sequentially(
    dag: ProjectDAG,
    selected: list[str],
    adapter: WarehouseAdapter,
    run_one: Callable[[str, WarehouseAdapter], ModelRunResult],
    on_skip: Callable[[str], None],
) -> dict[str, ModelRunResult]:
    """Run models in order, skipping the descendants of any that returned errors.

    A model can end `budget_exceeded`, `cancelled` or with per-document errors
    without raising, having published only part of its corpus; a descendant
    would read that partial table (and replace its own with it under
    `materialization: full`). `build_project` blocks them; so does `run`.
    """
    results_by_name: dict[str, ModelRunResult] = {}
    blocked: set[str] = set()
    for name in selected:
        if name in blocked:
            on_skip(name)
            continue
        results_by_name[name] = run_one(name, adapter)
        if results_by_name[name].errors:
            blocked |= dag.descendants(name)
    return results_by_name


def _run_in_batches(
    dag: ProjectDAG,
    selected: list[str],
    adapter: WarehouseAdapter,
    run_one: Callable[[str, WarehouseAdapter], ModelRunResult],
    threads: int,
    on_skip: Callable[[str], None],
) -> dict[str, ModelRunResult]:
    """Run topological generations: models within a batch are independent and
    run concurrently; all warehouse access is serialized behind a lock. Like
    `_run_sequentially`, a later batch skips the descendants of a model that
    returned errors."""
    guarded = cast(WarehouseAdapter, SerializedAdapter(adapter, threading.Lock()))
    results_by_name: dict[str, ModelRunResult] = {}
    blocked: set[str] = set()
    for generation in dag.parallel_batches(selected):
        batch = [name for name in generation if name not in blocked]
        for name in generation:
            if name in blocked:
                on_skip(name)
        if len(batch) == 1:
            results_by_name[batch[0]] = run_one(batch[0], guarded)
        elif batch:
            results_by_name.update(_run_parallel_batch(batch, guarded, run_one, threads))
        for name in batch:
            if results_by_name[name].errors:
                blocked |= dag.descendants(name)
    return results_by_name


def _run_parallel_batch(
    batch: Sequence[str],
    adapter: WarehouseAdapter,
    run_one: Callable[[str, WarehouseAdapter], ModelRunResult],
    threads: int,
) -> dict[str, ModelRunResult]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(threads, len(batch))) as executor:
        try:
            futures = {executor.submit(run_one, name, adapter): name for name in batch}
            return {
                futures[future]: future.result()
                for future in concurrent.futures.as_completed(futures)
            }
        except KeyboardInterrupt:
            executor.shutdown(wait=True, cancel_futures=True)
            raise


def _discover_sources(
    sources: list[SourceConfig],
    project_dir: Path,
    *,
    source_filter: Sequence[str] = (),
    warehouse: WarehouseConfig | None = None,
    extracted: Collection[str],
) -> dict[str, DiscoveredSource]:
    """List every source in `sources`. A missing root stops the run when one of
    `extracted`, the sources a selected model extracts from, has it; for one
    that is only an ancestor of the selection it is a warning, because nothing
    in this run reads the source or deletes by it (issue #1105)."""
    out: dict[str, DiscoveredSource] = {}
    reporter = get_reporter()
    for source in sources:
        backend = get_document_source(
            source.path, warehouse=warehouse, project_dir=project_dir
        )
        try:
            # Passed as a listing hint only — the filter below is what
            # actually decides the run's documents (issue #348).
            refs = backend.discover(source, project_dir, source_filter=source_filter)
        except SourceRootError as e:
            if source.name in extracted:
                raise SourceRootUnavailable(
                    f"{e} Nothing was changed.", code=e.code
                ) from e
            log.warning("%s No selected model extracts from it, so the run continues.", e)
            refs = []
        except SourceError as e:
            raise RunError(str(e)) from e
        if source_filter:
            # Subset a run to documents whose source-relative path matches any
            # filter glob (`*` spans `/`, so `AAPL/*` selects a whole prefix).
            refs = [
                ref
                for ref in refs
                if any(fnmatch.fnmatch(ref.relative_path, pat) for pat in source_filter)
            ]
        # The final selected count on both verbose channels: the bar reporter
        # (TTY) and the INFO log (non-TTY). The per-source discover() log lines
        # report the pre-filter — and for GCS pre-file-pattern — count, so
        # without this a captured run could show hundreds discovered while
        # processing zero after --source-filter.
        log.info(
            "Source '%s': %d document(s) selected",
            source.name,
            len(refs),
            extra=REPORTER_ECHO_EXTRA,
        )
        reporter.source_discovered(source.name, len(refs))
        out[source.name] = DiscoveredSource(backend=backend, refs=refs)
    return out


def extracted_sources(models: Sequence[ModelConfig]) -> set[str]:
    """The sources `models` extract from: the ones whose listing decides what is
    published and what is deleted."""
    return {
        parse_ref(model.source)
        for model in models
        if model.extraction is not None and model.source
    }


def model_documents(
    models: Sequence[ModelConfig], source_docs: Mapping[str, DiscoveredSource]
) -> dict[str, list[DocumentRef]]:
    return {
        model.name: source_docs[parse_ref(model.source)].refs for model in models if model.source
    }


def _enforce_source_deletion_limits(
    selected: Sequence[ModelConfig],
    *,
    project: ProjectConfig,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
    source_docs: Mapping[str, DiscoveredSource],
    approvals: Mapping[str, str],
) -> None:
    """Stop before the first model runs if any extraction model would remove more
    published documents than its `source_deletion_limit` (issue #1105).

    Here and not only in the model's own run, because an earlier model may
    already have published by then. Applies under `--full-refresh` too, which
    replaces the table with whatever the source lists. The model's own run
    asks again against the state it deletes from."""
    limited = [
        model
        for model in selected
        if model.extraction is not None and model.extraction.source_deletion_limit is not None
    ]
    refusals = refused_source_deletions(
        limited,
        project=project.name,
        target=resolved.target_name,
        adapter=adapter,
        documents=model_documents(limited, source_docs),
        approvals=approvals,
    )
    if refusals:
        raise SourceDeletionRefused(
            "Refusing to start; nothing was changed.\n"
            + "\n".join(f"  {refusal}" for refusal in refusals),
            approvals=[approval for refusal in refusals for approval in refusal.approvals],
        )


def _reject_conflicting_reprocess_flags(
    *, full_refresh: bool, reprocess_all: bool
) -> None:
    """`--full-refresh` and `--reprocess-all` are not a redundant pair (#655).

    They disagree about the one thing that costs money. A full refresh does
    not fetch state and drops the target's rows, so there is nothing for an
    embed model to reuse and every row is re-embedded at provider prices. The
    whole point of `--reprocess-all` is the opposite: reprocess every row and
    keep what is already paid for. Accepting both would resolve silently in
    favour of the expensive one, since `is_incremental` is false and the flag
    then has nothing left to act on.
    """
    if full_refresh and reprocess_all:
        raise RunError(
            "--reprocess-all cannot be combined with --full-refresh: a full "
            "refresh rebuilds the target from scratch, so there is nothing to "
            "reuse and every row is reprocessed at provider cost. Use "
            "--reprocess-all alone to reprocess every row while reusing what "
            "the target already holds, or --full-refresh alone to rebuild."
        )


def _prepare_subset_run(
    source_filter: Sequence[str],
    *,
    full_refresh: bool,
    selected: Sequence[str],
    models: list[ModelConfig],
    adapter: WarehouseAdapter | None = None,
) -> bool:
    """Validate `--source-filter` against the run and return whether it is an
    additive subset run. A filtered run upserts a slice and never deletes, so it
    is incompatible with a full refresh or a non-incremental extraction model."""
    if not source_filter:
        return False
    if full_refresh:
        raise RunError(
            "--source-filter cannot be combined with --full-refresh: a filtered "
            "run is additive (upsert-only) and never deletes. Run a full refresh "
            "without a filter to rebuild the whole model."
        )
    selected_set = set(selected)
    unsafe: list[str] = []
    for model in models:
        if model.name not in selected_set or model.extraction is None:
            continue
        if model.materialization != "incremental":
            unsafe.append(f"{model.name} (materialization: {model.materialization})")
        else:
            strategy = model.warehouse_options.get("incremental_strategy")
            if adapter is not None:
                parsed = adapter.parse_warehouse_options(
                    model.warehouse_options,
                    model_name=model.name,
                )
                strategy = getattr(parsed, "incremental_strategy", strategy)
            if strategy != "insert_overwrite":
                continue
            # insert_overwrite replaces every partition a batch touches, so a
            # partial (filtered) batch would delete sibling documents sharing
            # those partitions — not additive. Only merge (upsert) is safe.
            unsafe.append(f"{model.name} (incremental_strategy: insert_overwrite)")
    if unsafe:
        raise RunError(
            "--source-filter requires additive extraction models — incremental "
            "materialization with the default merge strategy — because a filtered "
            "run upserts a subset and must never replace whole tables or "
            "partitions. Unsafe selected extraction models: "
            + ", ".join(sorted(unsafe))
        )
    return True


def _prepare_read_filter(
    read_filter: Sequence[tuple[str, str, str]],
    *,
    full_refresh: bool,
    selected: Sequence[str],
    models: list[ModelConfig],
) -> tuple[ReadPredicate, ...]:
    """Validate `--read-filter` and build the typed predicates (issue #417).

    A read filter narrows what transform parent reads and embed source reads
    see, so it carries the same additive contract as --source-filter -- and
    two constraints follow directly:

    - **Not with --full-refresh.** A full refresh rebuilds from what it reads;
      rebuilding from a slice silently truncates the model to the slice.
    - **Only onto incremental transform/embed models.** A `materialization:
      full` model replaces its whole table from its (now narrowed) read --
      the same truncation, without the flag to warn about it.
    """
    if not read_filter:
        return ()
    if full_refresh:
        raise RunError(
            "--read-filter cannot be combined with --full-refresh: a filtered "
            "read rebuilds from a slice, which would silently truncate the "
            "model to that slice."
        )
    selected_set = set(selected)
    unsafe: list[str] = []
    for model in models:
        if model.name not in selected_set:
            continue
        narrowed = model.embed is not None or (
            model.transform is not None and model.transform.type == "python"
        )
        if narrowed and model.materialization != "incremental":
            unsafe.append(f"{model.name} (materialization: {model.materialization})")
    if unsafe:
        raise RunError(
            "--read-filter narrows what a model reads, so every selected "
            "transform/embed model must be incremental -- a full "
            "materialization would replace the whole table with the slice. "
            "Unsafe: " + ", ".join(sorted(unsafe))
        )
    return parse_read_filters(read_filter)


def _run_budget_ledger(resolved: ResolvedProfile) -> BudgetLedger | None:
    """One shared run-scope ledger; every LLM extraction model charges it."""
    if resolved.llm is None or resolved.llm.budget is None:
        return None
    return BudgetLedger(resolved.llm.budget, scope="run")


def _enforce_spend_guards(
    selected: list[str],
    *,
    models_by_name: Mapping[str, ModelConfig],
    dag: ProjectDAG,
    project: ProjectConfig,
    project_dir: Path,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
    full_refresh: bool,
    reprocess_all: bool,
    accept_reprocess: bool,
    accept_cost: bool,
    confirm_cost: CostConfirmation | None,
) -> None:
    """Both pre-run guards, in order: rows (issue #530), then dollars (issue
    #586). The cost guard reuses the reprocess guard's plan when it made one,
    so a selection under both guards pays for one plan."""
    plans = _enforce_reprocess_guard(
        selected,
        models_by_name=models_by_name,
        dag=dag,
        project=project,
        project_dir=project_dir,
        adapter=adapter,
        resolved=resolved,
        full_refresh=full_refresh,
        reprocess_all=reprocess_all,
        accept_reprocess=accept_reprocess,
    )
    _enforce_cost_guard(
        selected,
        plans=plans,
        models_by_name=models_by_name,
        dag=dag,
        project=project,
        project_dir=project_dir,
        adapter=adapter,
        resolved=resolved,
        full_refresh=full_refresh,
        reprocess_all=reprocess_all,
        accept_cost=accept_cost,
        confirm_cost=confirm_cost,
    )


def _enforce_reprocess_guard(
    selected: list[str],
    *,
    models_by_name: Mapping[str, ModelConfig],
    dag: ProjectDAG,
    project: ProjectConfig,
    project_dir: Path,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
    full_refresh: bool,
    reprocess_all: bool,
    accept_reprocess: bool,
) -> list[ModelPlan] | None:
    """Stop before the first model runs if a paid model would reprocess
    published rows it was not told to (issue #530). Returns the plan when it
    made one.

    `--full-refresh` and `--accept-reprocess` are the operator saying so.
    Otherwise the whole selection is planned -- every model, because the
    cascade an embed model pays for starts at a chunk model above it -- and
    any `on_code_change: fail` model over its limit refuses the run. The plan
    is one aggregate query per selected model; a selection with nothing under
    the guard skips it entirely.

    `--reprocess-all` releases an *embed* model and not an *llm* one (issue
    #655). The guard exists to stop unannounced provider *spend*, and the two
    kinds answer that differently: an embed model reads its existing vectors
    back out of its own target by input hash, so an announced reprocess whose
    inputs have not changed costs nothing, and requiring a second flag to say
    so would put two flags in front of the one recovery this exists for. An
    llm model has no warehouse-side reuse at all -- only the optional local
    `llm_cache.duckdb`, which a clean or another machine does not have -- so
    announcing the reprocess does not make it free, and it stays guarded.
    `--accept-reprocess` remains the way to say yes to that one. An embed model
    whose table is missing has nothing to read back, so `guard_reprocess` does
    not release it (ALE-1039)."""
    if full_refresh or accept_reprocess:
        return None
    planned = [models_by_name[name] for name in selected]
    guarded = [
        model
        for model in planned
        if (model.embed is not None and model.embed.on_code_change == "fail")
        or (model.llm is not None and model.llm.on_code_change == "fail")
    ]
    if not guarded:
        return None
    plans = plan_models(
        planned,
        dag=dag,
        project=project,
        project_dir=project_dir,
        adapter=adapter,
        resolved=resolved,
        reprocess_all=reprocess_all,
        probe_input_identity=True,
    )
    refusals = guard_reprocess(plans, reprocess_all=reprocess_all)
    if refusals:
        raise ApprovalRequiredError(
            format_refusals(refusals),
            code="reprocess_refused",
            action=(
                "Run `stel plan` to see what would be paid for again. To accept it, a "
                "person runs once with --accept-reprocess."
            ),
        )
    log.info(
        "reprocess guard: %d guarded model(s) within their reprocess_limit",
        len(guarded),
    )
    return plans


def _enforce_cost_guard(
    selected: list[str],
    *,
    plans: list[ModelPlan] | None,
    models_by_name: Mapping[str, ModelConfig],
    dag: ProjectDAG,
    project: ProjectConfig,
    project_dir: Path,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
    full_refresh: bool,
    reprocess_all: bool,
    accept_cost: bool,
    confirm_cost: CostConfirmation | None,
) -> None:
    """Stop before the first model runs if the projected provider cost is over
    the target's `confirm_cost_above_usd` and nobody said yes (issue #586).

    `--accept-cost` is yes in advance. Otherwise `confirm_cost` asks, and a
    run with no one to ask refuses. `--full-refresh` and `--accept-reprocess`
    release the reprocess guard but not this one: they accept a reprocess,
    and this is the question of what that reprocess costs."""
    threshold = resolved.confirm_cost_above_usd
    if threshold is None or accept_cost:
        return
    source = run_log_relation(resolved)
    if source is None:
        # Profile validation requires an enabled run log beside a threshold;
        # a profile built some other way still must not skip the question.
        raise RunError(
            "confirm_cost_above_usd is set but this target has no enabled "
            "run_log to price the run from"
        )
    if plans is None:
        plans = plan_models(
            [models_by_name[name] for name in selected],
            dag=dag,
            project=project,
            project_dir=project_dir,
            adapter=adapter,
            resolved=resolved,
            reprocess_all=reprocess_all,
            probe_input_identity=True,
        )
    if full_refresh:
        plans = full_refresh_rows(plans)
    try:
        priced = price_plans(
            plans, adapter=adapter, relation=source, reprocess_all=reprocess_all
        )
    except AdapterError as error:
        # Unreadable history is not absent history: pricing nothing would
        # project $0 and start a run configured to stop above its threshold
        # (Codex review on #695). The type name only -- adapter text can
        # carry warehouse detail.
        raise RunError(
            f"Refusing to start: the run log {source} could not be read to "
            f"price this run [{type(error).__name__}], so confirm_cost_above_usd "
            "cannot be checked. Pass `--accept-cost` to run without the check."
        ) from error
    projection = project_cost(priced, threshold_usd=threshold, source=source)
    if projection.unpriced:
        log.warning(
            "cost guard: no priced history in %s for %s; the projection leaves "
            "them out",
            source,
            ", ".join(projection.unpriced),
        )
    if not projection.exceeds_threshold:
        log.info("cost guard: %s", projection.describe()[0])
        return
    if confirm_cost is None:
        raise _cost_refused(format_cost_refusal(projection, declined=False))
    if not confirm_cost(projection):
        raise _cost_refused(format_cost_refusal(projection, declined=True))
    log.info("cost guard: confirmed. %s", projection.describe()[0])


def _cost_refused(message: str) -> ApprovalRequiredError:
    return ApprovalRequiredError(
        message,
        code="cost_refused",
        action=(
            "Run `stel plan` to see the projected cost. To accept it, a person runs "
            "once with --accept-cost."
        ),
    )


def _single_data_parent(model: ModelConfig, dag: ProjectDAG) -> str | None:
    """The one upstream stel model whose content this model's classification
    scan actually reads, or None (issues #611, #848).

    Only the edges a model *declares as input* -- `source:` and `depends_on:`
    -- count. `dag.predecessors` also carries ordering-only edges (a
    relationship-test target, a drift/golden/canary test's golden set) that
    are not data the scan reads; counting them let an extraction model's one
    `relationships` test target pass for its data parent, so the skip engaged
    over a model whose real input is a raw source and its new, edited and
    deleted documents were never picked up.

    None whenever the scan reads something a parent watermark cannot vouch
    for: an extraction model (it reads its `source:` documents directly), or
    any model with a raw source among its declared inputs. Otherwise it must
    have exactly one declared non-source input: with several, no single
    parent's watermark covers the scan, which only costs a missed
    optimization, never an incorrect skip.
    """
    if model.extraction is not None:
        return None
    declared = list(model.depends_on or [])
    if model.source and not is_dbt_ref(model.source):
        declared.append(model.source)
    names = {parse_ref(ref) for ref in declared}
    if not names or any(dag.nodes[name].kind == NodeKind.SOURCE for name in names):
        return None
    return next(iter(names)) if len(names) == 1 else None


def _can_skip_unchanged_scan(
    model: ModelConfig, *, full_refresh: bool, reprocess_all: bool, subset_run: bool
) -> bool:
    """Whether this model kind and invocation are even eligible for the
    unchanged-parent skip (issue #611), before paying for the watermark and
    code_version checks that decide it for real.

    `search:` is excluded: `run_search_model` also sweeps stale retrieval
    generations inline, a side effect this skip must not suppress. `ml:` and
    `eval:` are excluded because they do not fit the same incremental,
    state-scoped-by-model-name contract the skip's state check assumes.
    `--full-refresh` and a source-filtered/read-filtered subset run each
    narrow or force what a normal run would do, so neither is safe to
    second-guess with a scan that was written for the unfiltered case.

    `--reprocess-all` is the second of the two skip tiers it has to clear
    (issue #655). This one is the outer: it decides whether the stage is
    entered at all, by asking whether the parent published anything since
    this model last synced to it. Under the flag the answer is irrelevant --
    the operator is asking for every published row to be reprocessed whether
    or not the parent moved -- so the skip is not eligible. Declining it here
    is why nothing has to clear or forge `stel_sync_watermark`."""
    return (
        not full_refresh
        and not reprocess_all
        and not subset_run
        and model.materialization == "incremental"
        and model.search is None
        and model.ml is None
        and model.eval is None
    )


def _watermark_safely[T](model_name: str, operation: str, action: Callable[[], T]) -> T | None:
    """Run one unchanged-scan-skip read or write (issue #611), never letting
    it fail the run it was only ever meant to speed up.

    This is the runner, one of the three places this codebase's exception
    policy names as a legitimate boundary. The skip is purely an
    optimization over an always-correct scan: a warehouse error here --
    including the brand-new `stel_sync_watermark` table existing but the
    caller lacking permission to create or read it, on a deployment that can
    otherwise mutate `stel_state` fine -- must fall back to the real scan,
    not abort an otherwise-successful model. The exception class, not its
    text, is logged: the same reasoning the store layer already applies to
    native warehouse errors.
    """
    try:
        return action()
    except Exception as error:
        log.warning(
            "%s: could not %s for the unchanged-scan skip [%s]; doing the full scan instead",
            model_name,
            operation,
            type(error).__name__,
        )
        return None


def _record_identity_safely(
    model: ModelConfig,
    *,
    project: ProjectConfig,
    project_dir: Path,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
) -> None:
    """Record the identity fields behind a clean run's code_version (issue
    #750) without letting a failure reach the run.

    An error boundary, like `_watermark_safely`: the record only feeds
    `stel plan` diagnostics, and a warehouse that refuses to create the table
    must not fail a model that published correctly. The class, not the text,
    is logged."""
    try:
        record_published_identity(
            model, project=project, project_dir=project_dir, adapter=adapter, resolved=resolved
        )
    except Exception as error:
        log.warning(
            "%s: could not record its code identity [%s]; `stel plan` will not "
            "be able to name what moved next release",
            model.name,
            type(error).__name__,
        )


def _record_consumed_safely(
    model: ModelConfig,
    *,
    dag: ProjectDAG,
    project: ProjectConfig,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
) -> None:
    """Record which version of each `full` ancestor this clean run consumed
    (issue #901) without letting a failure reach the run.

    An error boundary like `_record_identity_safely`. A lost record leaves the
    next plan comparing against an older one, which can only over-report a
    change, never hide one."""
    try:
        record_consumed_ancestors(
            model, dag=dag, project=project, adapter=adapter, resolved=resolved
        )
    except Exception as error:
        log.warning(
            "%s: could not record the full ancestors it consumed [%s]; a later "
            "plan may flag a change it already ran against",
            model.name,
            type(error).__name__,
        )


def _published_row_count_if_code_unchanged(
    model: ModelConfig,
    *,
    project: ProjectConfig,
    project_dir: Path,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
) -> int | None:
    """This model's published row count, when every one of those rows still
    carries the current code_version -- one aggregate query, the same one
    `stel plan` runs (issue #611). None (never skip) on a model with no
    published state or with any stale row: a first run, or a real code
    change, always has to do the real work regardless of what its parent did.
    The same goes for a model whose own table is gone: the scan this skip
    stands in for rebuilds a missing target, so the skip may only engage while
    there is one (issue #859).

    The count doubles as what a full scan would have reported as
    `documents_skipped`: with the watermark also matching (checked
    separately, by the caller), every one of this model's previously
    published rows is still exactly what the parent holds.
    """
    if model.name not in adapter.list_tables():
        return None
    counts = adapter.state_code_version_counts(StateScope(model.name))
    state_rows = sum(counts.values())
    if state_rows == 0:
        return None
    code_version = compute_model_code_version(
        model, project, project_dir, resolved=resolved
    )
    stale_rows = sum(count for version, count in counts.items() if version != code_version)
    return state_rows if stale_rows == 0 else None


def _run_model(
    *,
    model: ModelConfig,
    models_by_name: Mapping[str, ModelConfig],
    project: ProjectConfig,
    project_dir: Path,
    source_docs: dict[str, DiscoveredSource],
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
    full_refresh: bool,
    reprocess_all: bool,
    dag: ProjectDAG,
    threads: int = 1,
    run_budget: BudgetLedger | None = None,
    subset_run: bool = False,
    deletion_approval: str | None = None,
    read_predicates: Sequence[ReadPredicate] = (),
    new_only: bool = False,
) -> ModelRunResult:
    kind = _model_kind_label(model)
    log.info("starting %s (%s)", model.name, kind)
    get_reporter().model_started(model.name, kind)
    started_at = datetime.now(UTC).isoformat()
    start = time.monotonic()
    # The unchanged-scan skip (issue #611), two tiers. `state` is cheap (one
    # aggregate query over stel's own narrow bookkeeping table) and catches
    # every ordinary case, including a real code/cascade change and a real
    # deletion -- but it is blind to a write that bypassed stel entirely (a
    # direct UPDATE/DELETE/ALTER TABLE against a model's own output table,
    # which this repo's own test suite does routinely to simulate scenarios
    # cheaply, so it is not a hypothetical). `content` is the authoritative
    # confirmation: a real-cost aggregate hash over the parent's actual
    # current rows.
    #
    # `content` is read exactly once whenever it is needed at all, strictly
    # before this model's own run starts, and reused as-is for the post-run
    # watermark write rather than ever re-read afterward (Codex review,
    # #612): a parent mutated *during* this model's own dispatch -- by
    # anything other than stel, since nothing stel-owned touches it while
    # this model depends on it -- must never be folded into a watermark
    # claiming this model is caught up with content it never actually
    # consumed. It is read in two situations, both cheap relative to what
    # happens next: to confirm a skip the cheap signal alone cannot (the
    # no-op case this mechanism exists for), and -- whenever real work is
    # about to happen for any reason (a first run, a code change, a cheap
    # mismatch) -- once more, so that work ends with a fresh watermark
    # established. Without the second case a model would never acquire its
    # first watermark: the next run would find nothing to compare against
    # either, and the skip could never engage for it at all.
    parent_name = (
        _single_data_parent(model, dag)
        if _can_skip_unchanged_scan(
            model,
            full_refresh=full_refresh,
            reprocess_all=reprocess_all,
            subset_run=subset_run,
        )
        else None
    )
    parent_scope = StateScope(parent_name) if parent_name is not None else None
    parent_state = (
        _watermark_safely(
            model.name,
            "read the parent's generation",
            lambda: adapter.state_generation(parent_scope),
        )
        if parent_scope is not None
        else None
    )
    parent_content: TableContentFingerprint | None = None
    skipped_row_count = None
    if parent_state is not None:
        skipped_row_count = _published_row_count_if_code_unchanged(
            model, project=project, project_dir=project_dir, adapter=adapter, resolved=resolved
        )
        if skipped_row_count is not None:
            child_scope = StateScope(model.name)
            synced = _watermark_safely(
                model.name,
                "read its sync watermark",
                lambda: adapter.read_sync_watermark(child_scope, cast(StateScope, parent_scope)),
            )
            if synced is None or synced.state != parent_state:
                skipped_row_count = None
            else:
                # The cheap signal alone looks unchanged: pay for the
                # authoritative one now, to decide the skip for real.
                parent_content = _watermark_safely(
                    model.name,
                    "fingerprint the parent's content",
                    lambda: adapter.table_content_fingerprint(cast(str, parent_name)),
                )
                if parent_content is None or synced.content != parent_content:
                    skipped_row_count = None
        if skipped_row_count is None and parent_content is None:
            # Real work is happening regardless -- the model's own code
            # changed, no watermark was ever recorded, or the cheap signal
            # alone already proved a change. Reading content now, once, is
            # marginal next to the real scan about to run, and it is the only
            # way a watermark ever gets established for a model that has
            # never confirmed one before (otherwise it never would: the next
            # run would find no watermark to compare against either, and the
            # skip could never engage for this model at all).
            parent_content = _watermark_safely(
                model.name,
                "fingerprint the parent's content",
                lambda: adapter.table_content_fingerprint(cast(str, parent_name)),
            )
    if skipped_row_count is not None:
        # The parent published nothing since this model last synced to it (by
        # either signal), and this model's own code hasn't moved since its
        # last publish -- so there is nothing for a full parent scan to find.
        result = ModelRunResult(
            model_name=model.name,
            materialization=model.materialization,
            kind=kind,
            status="unchanged",
            documents_skipped=skipped_row_count,
        )
    elif model.extraction is not None:
        result = _run_extraction_model(
            model=model,
            project=project,
            project_dir=project_dir,
            source_docs=source_docs,
            adapter=adapter,
            resolved=resolved,
            full_refresh=full_refresh,
            reprocess_all=reprocess_all,
            threads=threads,
            run_budget=run_budget,
            subset_run=subset_run,
            deletion_approval=deletion_approval,
        )
    elif model.ml is not None:
        result = _run_ml_model(
            model=model,
            project=project,
            project_dir=project_dir,
            adapter=adapter,
        )
    elif model.transform is not None:
        if model.transform.type == "sql":
            result = _run_sql_model(
                model=model,
                project_dir=project_dir,
                adapter=adapter,
                resolved=resolved,
                full_refresh=full_refresh,
            )
        else:
            result = _run_transform_model(
                model=model,
                project=project,
                project_dir=project_dir,
                adapter=adapter,
                resolved=resolved,
                full_refresh=full_refresh,
                reprocess_all=reprocess_all,
                run_budget=run_budget,
                subset_run=subset_run,
                read_predicates=read_predicates,
            )
    elif model.chunk is not None:
        result = _run_chunk_model(
            model=model,
            project_dir=project_dir,
            adapter=adapter,
            full_refresh=full_refresh,
            reprocess_all=reprocess_all,
            subset_run=subset_run,
        )
    elif model.embed is not None:
        result = _run_embed_model(
            model=model,
            project=project,
            project_dir=project_dir,
            adapter=adapter,
            resolved=resolved,
            full_refresh=full_refresh,
            reprocess_all=reprocess_all,
            run_budget=run_budget,
            subset_run=subset_run,
            read_predicates=read_predicates,
            new_only=new_only,
        )
    elif model.llm is not None:
        result = _run_llm_model(
            model=model,
            project=project,
            project_dir=project_dir,
            adapter=adapter,
            resolved=resolved,
            full_refresh=full_refresh,
            reprocess_all=reprocess_all,
            run_budget=run_budget,
        )
    elif model.search is not None:
        result = _run_search_model(
            model=model,
            models_by_name=models_by_name,
            project=project,
            project_dir=project_dir,
            adapter=adapter,
            resolved=resolved,
            # A segmented group's member publishes only the rows its partition
            # owns (ADR-0037); any other search model publishes its whole
            # upstream, which is the empty predicate.
            partition=model_partition_predicates(model),
            full_refresh=full_refresh,
            subset_run=subset_run,
        )
    elif model.eval is not None:
        result = _run_eval_model(
            model=model,
            models_by_name=models_by_name,
            project_dir=project_dir,
            adapter=adapter,
            full_refresh=full_refresh,
        )
    else:
        raise RunError(
            f"Model '{model.name}' has no extraction, transform, ml, chunk, embed, "
            "llm, search, or eval block configured"
        )
    if parent_scope is not None and parent_content is not None and not result.errors:
        # This model just did real work and came back clean: it is now caught
        # up with the parent as of `parent_content`, read strictly before
        # this run started and never re-read since (see the comment above).
        # A model whose parent could not be read at all this round (every
        # attempt above failed, or there is no eligible parent) writes no
        # watermark, never one derived from content read after the fact.
        # Best-effort (issue #611): losing this write costs one missed skip
        # next run, never a wrong one, so it is never worth failing over.
        assert parent_state is not None  # parent_content is only ever set inside that branch
        watermark = SyncWatermark(state=parent_state, content=parent_content)
        _watermark_safely(
            model.name,
            "record its sync watermark",
            lambda: adapter.write_sync_watermark(
                StateScope(model.name), parent_scope, watermark
            ),
        )
    if not result.errors and result.status != "unchanged":
        # Best-effort like the watermark above: the record only lets a later
        # `stel plan` name what moved (issue #750), so losing it never costs
        # a run.
        _record_identity_safely(
            model, project=project, project_dir=project_dir, adapter=adapter, resolved=resolved
        )
    if not result.errors and not new_only:
        # Whatever the status: a model that found nothing to do still looked
        # at every input as of now (issue #901). Not a new-only run, which
        # skips every published key: the rows it left have not consumed the
        # ancestor's new version, so the baseline stays where it was.
        _record_consumed_safely(
            model, dag=dag, project=project, adapter=adapter, resolved=resolved
        )
    result.duration_seconds = round(time.monotonic() - start, 3)
    result.started_at = started_at
    result.completed_at = datetime.now(UTC).isoformat()
    log.info(
        "finished %s: %d row(s) in %.3fs%s",
        model.name,
        result.rows_written,
        result.duration_seconds,
        f" [{result.status}]" if result.status else "",
        extra=REPORTER_ECHO_EXTRA,
    )
    get_reporter().model_finished(
        model.name,
        kind,
        result.rows_written,
        result.duration_seconds,
        result.status,
        failed=bool(result.errors),
    )
    return result


def _failed_model_result(
    model: ModelConfig,
    error: RunError,
    *,
    started_at: str,
    duration_seconds: float,
) -> ModelRunResult:
    """The run-results row for a model whose stage raised (issue #623).

    The configured kind, the model's own span, and whatever the stage managed
    to attribute before it failed. A slow failure is the one worth diagnosing,
    and a row that says "unknown, zero rows, zero seconds" for a six-hour
    search publish is the run log being wrong exactly where an operator reads
    it. The counters come from `RunError.progress` and are filtered to the
    fields the result has, so a stage cannot smuggle an unknown key into
    `run_results.json`.
    """
    result = ModelRunResult(
        model_name=model.name,
        materialization=model.materialization,
        kind=_model_kind_label(model),
        errors=[_artifact_error_text(error)],
        duration_seconds=duration_seconds,
        started_at=started_at,
        completed_at=datetime.now(UTC).isoformat(),
        metrics=error.metrics,
    )
    for name, value in error.progress.items():
        if name in _PROGRESS_FIELDS and isinstance(value, int) and not isinstance(value, bool):
            setattr(result, name, value)
    return result


_PROGRESS_FIELDS = frozenset(
    {
        "documents_processed",
        "documents_skipped",
        "documents_deleted",
        "rows_written",
        "rows_inserted",
        "rows_updated",
        "rows_failed",
    }
)


def _model_kind_label(model: ModelConfig) -> str:
    """The run-result label for a model's kind.

    Delegates rather than re-deriving. This label, `stel ls`'s kind column and
    the `kind:` selector all have to agree about what a model is, and the only
    way to guarantee that is for there to be one answer (issue #494). Kept as a
    named function because the runner calls it in two places and tests pin it.
    """
    return model.kind_label()


_CLEANED_ARTIFACTS = ("manifest.json", "run_results.json", "plan.json", "sources.yml")
# What `atomic_file` replaces in target/, whose temporary file a killed command
# can leave behind.
_REPLACED_ARTIFACTS = ("manifest.json", "run_results.json", "plan.json", "pending.json")


def clean_project(
    project_dir: Path,
) -> str:
    """Remove known stel artifacts without invoking warehouse cleanup."""
    project, _, _ = load_project(project_dir)
    project_root = project_dir.resolve()
    target_dir = resolve_within_project(
        project.target_path, project_dir, surface="`target-path`"
    )

    if target_dir == project_root:
        raise RunError(
            "Refusing to clean because `target-path` resolves to the project root."
        )
    relative_target = target_dir.relative_to(project_root)
    if relative_target.parts[0] in {".git", ".hg", ".svn"}:
        raise RunError(
            f"Refusing to clean reserved project metadata path {target_dir}."
        )

    for label, paths in (
        ("source-paths", project.source_paths),
        ("model-paths", project.model_paths),
        ("transform-paths", project.transform_paths),
    ):
        for configured_path in paths:
            protected = resolve_within_project(
                configured_path, project_dir, surface=f"`{label}`"
            )
            if target_dir.is_relative_to(protected) or protected.is_relative_to(
                target_dir
            ):
                raise RunError(
                    f"Refusing to clean {target_dir} because it overlaps "
                    f"configured `{label}` path {protected}."
                )

    lexical_target = Path(
        os.path.abspath(
            project.target_path
            if project.target_path.is_absolute()
            else project_root / project.target_path
        )
    )
    try:
        lexical_parts = lexical_target.relative_to(project_root).parts
    except ValueError as e:
        raise RunError(
            "Refusing to clean a target path that enters the project through "
            f"a symlink: {lexical_target}."
        ) from e
    current = project_root
    for part in lexical_parts:
        current /= part
        if is_link(current):
            raise RunError(
                f"Refusing to clean target path with symlink component {current}."
            )

    if not target_dir.exists():
        return str(target_dir)
    if not target_dir.is_dir():
        raise RunError(f"Configured target path is not a directory: {target_dir}")

    leftovers = [
        entry.name
        for entry in target_dir.iterdir()
        if temporary_target(entry.name) in _REPLACED_ARTIFACTS
    ]
    for filename in (*_CLEANED_ARTIFACTS, *leftovers):
        artifact = target_dir / filename
        if artifact.is_symlink():
            raise RunError(f"Refusing to clean symlinked artifact {artifact}.")
        if artifact.exists():
            if not artifact.is_file():
                raise RunError(f"Expected generated artifact to be a file: {artifact}")
            artifact.unlink()

    for dirname in ("docs", "artifacts"):
        artifact_dir = target_dir / dirname
        if is_link(artifact_dir):
            raise RunError(f"Refusing to clean symlinked artifact {artifact_dir}.")
        if artifact_dir.exists():
            if not artifact_dir.is_dir():
                raise RunError(
                    f"Expected generated artifact to be a directory: {artifact_dir}"
                )
            shutil.rmtree(artifact_dir)

    _clean_target_manifests(target_dir)
    if is_link(target_dir / RUN_EVENTS_DIRNAME):
        raise RunError(
            f"Refusing to clean symlinked artifact {target_dir / RUN_EVENTS_DIRNAME}."
        )
    clean_run_events(target_dir)
    if is_link(target_dir / STAR_MAP_DIRNAME):
        raise RunError(
            f"Refusing to clean symlinked artifact {target_dir / STAR_MAP_DIRNAME}."
        )
    clean_star_maps(target_dir / STAR_MAP_DIRNAME)

    try:
        target_dir.rmdir()
    except OSError:
        pass
    return str(target_dir)


def _clean_target_manifests(target_dir: Path) -> None:
    """Remove the per-target manifests stel wrote, and nothing else in there.

    `target/manifests/` is a name an existing project may already use for
    something else (a warehouse path under it is valid configuration), so the
    directory is not stel's to delete wholesale; only files named the way
    `target_manifest_path` names them are (issue #760).
    """
    manifests_dir = target_dir / TARGET_MANIFESTS_DIRNAME
    if is_link(manifests_dir):
        raise RunError(f"Refusing to clean symlinked artifact {manifests_dir}.")
    if not manifests_dir.is_dir():
        return
    for entry in manifests_dir.iterdir():
        name = temporary_target(entry.name) or entry.name
        if is_target_manifest_name(name) and entry.is_file() and not entry.is_symlink():
            entry.unlink()
    try:
        manifests_dir.rmdir()
    except OSError:
        pass  # something that is not ours lives there; leave it
