"""`stel plan`: what the next run would reprocess, before it spends anything (issue #529).

Every incremental decision stel makes compares a stored (input_fingerprint,
code_version) pair against a recomputed one. A configuration change moves
code_version, so the published state already records exactly which rows the
next run will refuse to skip -- one aggregate query per model says how many.
State also only counts while the table it describes exists: the run rebuilds a
model whose table is gone, so the plan lists the warehouse's tables and says
`rebuild` for one (ALE-1039). Input changes need source discovery or an
upstream read, which this command deliberately does not do: it connects to the
warehouse, reads stel's own state table and the table names, and reads no model
table, source document, or provider.

It does ask whether each source it depends on is there, and lists the ones
behind a model that limits or guards its deletions, because a run refuses to
start over either (issue #1105) and a plan that said otherwise would mislead.

A change cascades. A re-keyed chunk model gives its embed child new ids, and
a re-run transform gives its child new input fingerprints, so a downstream
model whose own code_version is unchanged still reprocesses. The plan names
that as `cascade` with an upper bound (every published row), because the
exact count is only knowable by reading the upstream output the run will
produce.

Rows become dollars through history (issue #665): when the target keeps a
run log, each reprocessing model is priced at what its recent runs paid per
row that reached the provider. That is stel's own table too, read once.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, get_args

from .adapters import (
    AdapterError,
    ReadPredicate,
    ReadPredicateOperator,
    StateScope,
    WarehouseAdapter,
    create_adapter,
)
from .adapters.base import RETRIEVAL_PUBLISH_STAGE
from .atomic_file import replace_text
from .compiler import (
    validate_project_contract,
    validate_sql_model_statements,
    validate_warehouse_capabilities,
)
from .config.loader import ConfigError, load_project
from .config.model import ModelConfig
from .config.project import ProjectConfig
from .config.source import SourceConfig
from .dag import ProjectDAG, parse_ref
from .embedding import EmbeddingIdentity, estimate_embed_requests
from .execution.contracts import RunError, SourceRootUnavailable
from .execution.deletion_guard import refused_source_deletions
from .execution.values import warehouse_key_cast_matches_python
from .link_contracts import AliasGuardCount, count_guarded_aliases
from .profile import (
    ResolvedProfile,
    apply_source_path_overrides,
    resolve_embedding_options,
    resolve_profile,
    validate_inference_dependencies,
)
from .providers import ProviderError
from .retrieval import StoreRole, create_store
from .sources import DocumentRef, SourceError, SourceRootError, get_document_source
from .state_reconciliation import count_identity_turnover
from .versioning import (
    CodeIdentity,
    compute_model_code_identity,
    describe_model_inference,
    describe_model_llm,
)
from .vocabulary_sources import resolve_warehouse_vocabularies

log = logging.getLogger(__name__)

PLAN_FILENAME = "plan.json"
# 2: `estimated_cost_usd` per model and `cost_source` in metadata (issue #665).
# 3: `confirm_cost_above_usd` in metadata, the target's cost guard (issue #586).
# 4: `identity_changes` and `identity_recorded` per model, the identity fields
# behind a moved code_version (issue #750).
# 5: the `rebuild` status and its count, for published state whose table is gone
# (ALE-1039).
PLAN_SCHEMA_VERSION = 5

PlanStatus = Literal["new", "unchanged", "changed", "cascade", "full", "rebuild"]

# The batch an estimate is priced against. Providers split a batch by text
# count (Vertex issues one call per text for some models), never by content
# stel could know before reading the upstream, so a placeholder text is the
# honest input.
_PLACEHOLDER_TEXT = "x"

# Runs a model's cost per provider row is pooled over. Recent enough that a
# changed price or prompt shows up within a few runs, wide enough that one
# small run does not set the rate.
PRICED_RUNS = 5

# Ids per page and per state lookup in the input-identity probe (issue #833).
_IDENTITY_PROBE_ROWS = 10_000


class PlanError(RuntimeError):
    """A plan could not be produced from this project and profile."""


@dataclass(frozen=True)
class IdentityChange:
    """One identity field of a model's code_version that moved (issue #750).

    `before` / `after` are short digests of the field's value, `None` when the
    field was absent on that side. Digests, never values: a prompt or an option
    can be sensitive, and a plan is a written artifact."""

    field: str
    before: str | None
    after: str | None

    def to_dict(self) -> dict[str, str | None]:
        return {"field": self.field, "before": self.before, "after": self.after}

    def describe(self) -> str:
        return f"{self.field} ({self.before or 'absent'} to {self.after or 'absent'})"


def diff_identity(
    before: Mapping[str, str], after: Mapping[str, str]
) -> tuple[IdentityChange, ...]:
    return tuple(
        IdentityChange(name, before.get(name), after.get(name))
        for name in sorted(before.keys() | after.keys())
        if before.get(name) != after.get(name)
    )


@dataclass(frozen=True)
class ModelPlan:
    name: str
    kind: str
    materialization: str
    status: PlanStatus
    code_version: str
    #: Rows the state table holds for this model's scope.
    state_rows: int
    #: Of those, rows whose recorded code_version differs from the current one.
    stale_rows: int
    #: Rows the next run would reprocess for reasons visible before it starts.
    rows_to_reprocess: int
    #: True when `rows_to_reprocess` is a ceiling (an upstream change re-keys
    #: or re-fingerprints this model's input), False when it is exact.
    reprocess_is_upper_bound: bool
    #: Planned upstream models whose own code_version changed and whose
    #: change reaches this one; the roots, not every model in between.
    caused_by: tuple[str, ...]
    #: Provider requests those rows imply; None for a kind that spends nothing
    #: or whose fan-out per row is not knowable ahead of the run.
    estimated_provider_calls: int | None
    provider: str | None
    provider_model: str | None
    reason: str
    #: USD those rows would cost if every one reached the provider (issue
    #: #665), priced at this model's recent cost per provider row in the run
    #: log; None without a run log, without priced history, or for a kind
    #: whose rows are not counted (`full`). An estimate, not a bound, in both
    #: directions: reuse, the response caches and in-window duplicates lower
    #: what a run pays, while longer text, a costlier prompt or model, or a
    #: price rise since those runs raise it (Codex review on #690).
    estimated_cost_usd: float | None
    #: The model's `on_code_change` policy and `reprocess_limit` (issue #530);
    #: None for a kind that carries no guard.
    reprocess_policy: str | None = None
    reprocess_limit: int | None = None
    #: Of `rows_to_reprocess`, the rows `estimated_cost_usd` was priced at:
    #: fewer for an embed model under `--reprocess-all`, whose flag-only rows
    #: reuse their vectors (issue #655). None when the model is unpriced.
    priced_rows: int | None = None
    #: The identity fields that moved between the version most stale rows
    #: carry and the current one (issue #750). Empty when no row is stale or
    #: when `identity_recorded` is False.
    identity_changes: tuple[IdentityChange, ...] = ()
    #: Whether the stale rows' old identity fields were on record. None when
    #: no row is stale; False for rows published before stel kept the record,
    #: in which case the plan cannot name what moved.
    identity_recorded: bool | None = None
    #: True when this model's own code_version differs from the one it last
    #: published under, whether it keeps state rows or not (issue #840). A
    #: `full` model keeps none, so its record in the identity table is the
    #: only evidence its code moved. Not serialized: `caused_by` on its
    #: descendants and `reason` carry the finding.
    code_moved: bool = False
    #: What a `link_entities` model's ordinary-word guard flags (issue #1158).
    #: None for every other model, and for one that declares no guard.
    alias_guard: AliasGuardCount | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "materialization": self.materialization,
            "status": self.status,
            "code_version": self.code_version,
            "state_rows": self.state_rows,
            "stale_rows": self.stale_rows,
            "rows_to_reprocess": self.rows_to_reprocess,
            "reprocess_is_upper_bound": self.reprocess_is_upper_bound,
            "caused_by": list(self.caused_by),
            "estimated_provider_calls": self.estimated_provider_calls,
            "provider": self.provider,
            "provider_model": self.provider_model,
            "estimated_cost_usd": self.estimated_cost_usd,
            "reason": self.reason,
            "reprocess_policy": self.reprocess_policy,
            "reprocess_limit": self.reprocess_limit,
            "priced_rows": self.priced_rows,
            "identity_changes": [change.to_dict() for change in self.identity_changes],
            "identity_recorded": self.identity_recorded,
            "alias_guard": (
                None if self.alias_guard is None else self.alias_guard.to_dict()
            ),
        }


@dataclass(frozen=True)
class SourceRefusal:
    """What a run would raise over one source: a root it cannot read, or a
    deletion over a model's limit or guard (issue #1105). `error` is the exception
    itself, so a caller can tell them apart by type and `code`."""

    error: RunError | ConfigError
    source: str
    #: The selected models it stops: every one that extracts from a source that
    #: cannot be read, or the one that would delete.
    models: tuple[str, ...]


@dataclass(frozen=True)
class ProjectPlan:
    models: tuple[ModelPlan, ...]
    #: None only for a command that failed before it read the profile.
    target: dict[str, Any] | None
    generated_at: str
    #: The run-log relation costs were priced from, or None when the target
    #: has no run log enabled and no model could be priced.
    cost_source: str | None
    #: The target's cost-guard threshold (issue #586), or None when unset.
    confirm_cost_above_usd: float | None
    #: What a run of this selection would refuse over its sources. Serialized
    #: with the reprocess and cost guards' refusals, by `cli_services.plan_payload`.
    source_refusals: tuple[SourceRefusal, ...] = ()
    #: The sources listed in full to answer that.
    listed_sources: tuple[str, ...] = ()

    def counts(self) -> dict[str, int]:
        counts = {status: 0 for status in get_args(PlanStatus)}
        for model in self.models:
            counts[model.status] += 1
        counts["total"] = len(self.models)
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": {
                "schema_version": PLAN_SCHEMA_VERSION,
                "invocation": "plan",
                "generated_at": self.generated_at,
                "target": self.target,
                "counts": self.counts(),
                "cost_source": self.cost_source,
                "confirm_cost_above_usd": self.confirm_cost_above_usd,
            },
            "models": [model.to_dict() for model in self.models],
        }


def plan_project(
    project_dir: Path,
    *,
    select: str | None = None,
    exclude: str | None = None,
    target: str | None = None,
    profiles_dir: Path | None = None,
    reprocess_all: bool = False,
) -> ProjectPlan:
    """Classify every selected model against its published state.

    Same preflight as `run`: the project contract and warehouse capabilities
    are validated before the warehouse is opened, so a bad configuration
    fails here with the same message it would fail a run with."""
    project, sources, models = load_project(project_dir)
    dag = validate_project_contract(project, sources, models, project_dir)
    resolved = resolve_profile(
        project, project_dir, target=target, profiles_dir=profiles_dir
    )
    adapter = create_adapter(resolved.warehouse, project_dir=project_dir)
    selected = dag.select_models(select=select, exclude=exclude)
    models_by_name = {model.name: model for model in models}
    planned = [models_by_name[name] for name in selected]
    validate_inference_dependencies(planned, project, resolved)
    validate_warehouse_capabilities(planned, adapter)
    validate_sql_model_statements(
        planned, adapter, project_dir, resolved.target_name
    )
    resolve_warehouse_vocabularies(project, sources, models, project_dir, adapter)
    with adapter:
        source_refusals, listed_sources = _source_refusals(
            planned,
            sources=apply_source_path_overrides(sources, resolved),
            project=project,
            project_dir=project_dir,
            adapter=adapter,
            resolved=resolved,
        )
        plans = plan_models(
            planned,
            dag=dag,
            project=project,
            project_dir=project_dir,
            adapter=adapter,
            resolved=resolved,
            reprocess_all=reprocess_all,
            probe_input_identity=False,
        )
        # Here and not in `plan_models`, which the runner calls before every run.
        plans = [
            replace(
                plan, alias_guard=count_guarded_aliases(model, project, project_dir)
            )
            for plan, model in zip(plans, planned, strict=True)
        ]
        # Priced here rather than in `plan_models`: the runner's reprocess
        # guard reads that function before every run, and a cost it never
        # shows is not worth a warehouse read per invocation.
        cost_source = run_log_relation(resolved)
        if cost_source is not None:
            try:
                plans = price_plans(
                    plans,
                    adapter=adapter,
                    relation=cost_source,
                    reprocess_all=reprocess_all,
                )
            except AdapterError as error:
                # The run log is best-effort when written, so reading it is
                # too: a plan that cannot price is still a plan. The cost
                # guard does not get this leniency (Codex review on #695).
                log.warning(
                    "Could not read run log '%s' to price this plan [%s]",
                    cost_source,
                    type(error).__name__,
                )
    warehouse = resolved.warehouse
    return ProjectPlan(
        models=tuple(plans),
        cost_source=cost_source,
        confirm_cost_above_usd=resolved.confirm_cost_above_usd,
        source_refusals=source_refusals,
        listed_sources=listed_sources,
        target={
            "profile": resolved.profile_name,
            "name": resolved.target_name,
            "adapter_type": warehouse.type,
            "schema": warehouse.schema_name,
            "catalog": warehouse.catalog_name(),
            "location": warehouse.storage_location(),
        },
        generated_at=datetime.now(UTC).isoformat(),
    )


def empty_plan() -> ProjectPlan:
    """The plan of a command that ended before it had one."""
    return ProjectPlan(
        models=(),
        target=None,
        generated_at=datetime.now(UTC).isoformat(),
        cost_source=None,
        confirm_cost_above_usd=None,
    )


def _source_refusals(
    planned: list[ModelConfig],
    *,
    sources: list[SourceConfig],
    project: ProjectConfig,
    project_dir: Path,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
) -> tuple[tuple[SourceRefusal, ...], tuple[str, ...]]:
    """What an unfiltered run of `planned` would refuse over its sources, and
    the sources listed to find out.

    A source is only listed when a model that reads it limits or guards its
    deletions; for the rest, at most one request asks whether it is there."""
    extractions = [model for model in planned if model.extraction is not None and model.source]
    asking = [m for m in extractions if m.extraction and m.extraction.takes_deletion_approval]
    to_list = {parse_ref(model.source) for model in asking if model.source}
    refusals: list[SourceRefusal] = []
    documents: dict[str, list[DocumentRef]] = {}
    readers: dict[str, list[str]] = {}
    for model in extractions:
        if model.source:
            readers.setdefault(parse_ref(model.source), []).append(model.name)
    for source in sources:
        if source.name not in readers:
            continue
        backend = get_document_source(
            source.path, warehouse=resolved.warehouse, project_dir=project_dir
        )
        try:
            if source.name in to_list:
                documents[source.name] = backend.discover(source, project_dir)
            else:
                backend.check_root(source, project_dir)
        except (SourceError, ConfigError) as error:
            refusals.append(
                SourceRefusal(_as_the_run(error), source.name, tuple(readers[source.name]))
            )
        finally:
            backend.close()
    for model in asking:
        name = parse_ref(model.source) if model.source else ""
        if name not in documents:
            continue
        refused = refused_source_deletions(
            [model],
            project=project.name,
            target=resolved.target_name,
            adapter=adapter,
            documents={model.name: documents[name]},
            approvals={},
        )
        refusals.extend(SourceRefusal(error, name, (model.name,)) for error in refused)
    return tuple(refusals), tuple(sorted(documents))


def _as_the_run(error: SourceError | ConfigError) -> RunError | ConfigError:
    """`error` as the run raises it. The cause goes with it: a command's JSON
    result decides by the whole chain whether the text may be copied."""
    if isinstance(error, ConfigError):
        return error
    raised = (
        SourceRootUnavailable(str(error), code=error.code)
        if isinstance(error, SourceRootError)
        else RunError(str(error))
    )
    raised.__cause__ = error
    return raised


def write_plan_artifact(project_dir: Path, payload: dict[str, Any]) -> Path:
    project, _, _ = load_project(project_dir)
    target_dir = (project_dir / project.target_path).resolve()
    out = target_dir / PLAN_FILENAME
    replace_text(out, json.dumps(payload, indent=2))
    return out


def plan_models(
    planned: list[ModelConfig],
    *,
    dag: ProjectDAG,
    project: ProjectConfig,
    project_dir: Path,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
    reprocess_all: bool = False,
    probe_input_identity: bool,
) -> list[ModelPlan]:
    """Plan `planned` (in execution order) against an open adapter.

    The runner calls this before the first model runs so the reprocess guard
    (issue #530) reads the same numbers `stel plan` prints.

    `probe_input_identity` lets an embed model that looks `unchanged` read its
    upstream's id column to see whether the ids it published were replaced
    since it last ran (issue #833). That is the one read this function makes
    of a model's input, which `stel plan` deliberately avoids (see the module
    docstring), so only the runner's guard asks for it."""
    # Planned models whose own code_version moved. A change reaches every
    # descendant, through cascade and full models alike, and each of those
    # descendants has the same root in its ancestry -- so naming the roots is
    # both the complete propagation rule and the answer a reader wants.
    roots: set[str] = set()
    plans: list[ModelPlan] = []
    # The run's own test for a target that is gone (issue #859), so a table
    # moved by `relation_datasets` counts as gone here too.
    tables = set(adapter.list_tables())
    for model in planned:
        identity = compute_model_code_identity(
            model, project, project_dir, resolved=resolved
        )
        code_version = identity.code_version
        scope = state_scope_for(model, project=project, resolved=resolved)
        counts = adapter.state_code_version_counts(scope)
        changes, recorded = _moved_identity(adapter, scope, counts, identity)
        full_moved = False
        if _is_full(model):
            changes, full_moved = _full_model_moved(adapter, scope, identity)
        caused_by = tuple(
            sorted(
                (dag.ancestors(model.name) & roots)
                | _unconsumed_full_ancestors(
                    model, dag=dag, adapter=adapter, project=project, resolved=resolved
                )
            )
        )
        plan = _classify(
            model,
            code_version=code_version,
            counts=counts,
            identity_changes=changes,
            identity_recorded=recorded,
            caused_by=caused_by,
            full_code_moved=full_moved,
            # A search model publishes to a retrieval store, not a table.
            table_missing=model.search is None and model.name not in tables,
            resolved=resolved,
            project=project,
            project_dir=project_dir,
            reprocess_all=reprocess_all,
        )
        plan = replace(
            plan,
            identity_changes=changes,
            identity_recorded=recorded,
            code_moved=full_moved,
        )
        if probe_input_identity:
            plan = _with_input_turnover(
                plan,
                model,
                project=project,
                project_dir=project_dir,
                adapter=adapter,
                resolved=resolved,
            )
        if (
            plan.status == "changed"
            or plan.code_moved
            or _rebuild_changes_output(plan)
        ):
            roots.add(model.name)
        plans.append(plan)
    return plans


def _rebuild_changes_output(plan: ModelPlan) -> bool:
    """Whether rebuilding a missing table can hand descendants different input.

    Unchanged code over unchanged input rebuilds the same ids and text, so
    nothing below it reprocesses, and calling it a cascade would refuse a run
    that pays for nothing. A moved code_version or a generative provider is the
    exception. Vectors are reproducible, so an embed model is not."""
    return plan.status == "rebuild" and (
        plan.stale_rows > 0 or (plan.provider is not None and plan.kind != "embed")
    )


def _with_input_turnover(
    plan: ModelPlan,
    model: ModelConfig,
    *,
    project: ProjectConfig,
    project_dir: Path,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
) -> ModelPlan:
    """Reclassify an `unchanged` embed model whose published ids were replaced
    upstream since it last ran (issue #833).

    The cascade rule above only sees a parent that is selected alongside its
    child. Run the chunk model as one job and the embed model as another and
    the second job finds its own code_version unchanged and its parent
    unselected, then re-embeds the whole corpus unguarded. The state this
    model published is the record of what it last saw, so the comparison is
    against that: an upstream whose ids no longer match it re-keys the input,
    whatever was selected. Reported as `cascade`, exact rather than an upper
    bound, with no `caused_by` -- the cause was a run that is over. Only a
    majority of the published rows counts (see below)."""
    config = model.embed
    if (
        config is None
        or plan.status != "unchanged"
        or plan.state_rows == 0
        or config.on_code_change != "fail"
        or model.depends_on is None
        or len(model.depends_on) != 1
    ):
        return plan
    upstream = parse_ref(model.depends_on[0])
    if upstream not in adapter.list_tables():
        return plan
    schema = adapter.read_table_schema(upstream)
    # A column the warehouse cast cannot reproduce as `str(value)` reconciles in
    # Python at run time; probing it here would read the whole id domain, and a
    # wrong anti-join is destructive. Not guarded rather than guessed at.
    if config.id_field not in schema.columns or not warehouse_key_cast_matches_python(
        schema.schema[config.id_field]
    ):
        return plan
    replaced = count_identity_turnover(
        adapter,
        StateScope(model.name),
        upstream_table=upstream,
        id_field=config.id_field,
        batch_rows=_IDENTITY_PROBE_ROWS,
    )
    # A minority swapped out is ordinary churn -- a document replaced by another
    # -- which this model absorbs as one delete and one new row; the guard is for
    # a re-key, where most of what it published is gone.
    if replaced * 2 <= plan.state_rows:
        return plan
    calls, _, _ = _estimate_provider_calls(
        model, replaced, resolved=resolved, project=project, project_dir=project_dir
    )
    return replace(
        plan,
        status="cascade",
        rows_to_reprocess=replaced,
        reprocess_is_upper_bound=False,
        estimated_provider_calls=calls,
        reason=(
            f"{replaced} published ids were replaced upstream since this model "
            f"last ran: its input from '{upstream}' re-keyed, whatever was "
            "selected this run"
        ),
    )


def record_published_identity(
    model: ModelConfig,
    *,
    project: ProjectConfig,
    project_dir: Path,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
) -> None:
    """Keep the identity fields behind the code_version `model` just published
    under, so a later `stel plan` can name what moved (issue #750).

    A `full` model is recorded too: it keeps no state rows, so this record is
    what a later plan compares its code against (issue #840)."""
    identity = compute_model_code_identity(model, project, project_dir, resolved=resolved)
    adapter.record_code_identity(
        state_scope_for(model, project=project, resolved=resolved),
        identity.code_version,
        identity.components,
    )


def _moved_identity(
    adapter: WarehouseAdapter,
    scope: StateScope,
    counts: Mapping[str, int],
    identity: CodeIdentity,
) -> tuple[tuple[IdentityChange, ...], bool | None]:
    """Which identity fields separate the stale rows from the current version.

    Compared against the stale version most rows carry; a scope straddling
    several is mid-migration and the largest group is the question the
    operator has. None when nothing is stale."""
    stale = {v: n for v, n in counts.items() if v != identity.code_version}
    if not stale:
        return (), None
    dominant = max(stale, key=lambda version: stale[version])
    recorded = adapter.read_code_identity(scope, [dominant]).get(dominant)
    if recorded is None:
        return (), False
    return diff_identity(recorded, identity.components), True


def _full_model_moved(
    adapter: WarehouseAdapter, scope: StateScope, identity: CodeIdentity
) -> tuple[tuple[IdentityChange, ...], bool]:
    """Whether a `full` model's code differs from the version it last ran under.

    There are no state rows to read it from, so the identity record is the
    source. No record -- a first run, or a model last run before stel kept
    full-model records -- is not a change: nothing was published under a
    different version that a descendant could be stale against (issue #840)."""
    previous = adapter.latest_code_identity(scope)
    if previous is None or previous[0] == identity.code_version:
        return (), False
    return diff_identity(previous[1], identity.components), True


def _is_full(model: ModelConfig) -> bool:
    return model.search is None and model.materialization == "full"


def _unconsumed_full_ancestors(
    model: ModelConfig,
    *,
    dag: ProjectDAG,
    adapter: WarehouseAdapter,
    project: ProjectConfig,
    resolved: ResolvedProfile,
) -> set[str]:
    """`full` ancestors whose code moved since `model` last ran, whatever
    this run selects (issue #901).

    The cascade roots above only see an ancestor selected alongside its
    descendant. Run the changed full model as one job and its embed model as
    another, and the second job finds neither the full model in its selection
    nor any row of its own gone stale. What the descendant last consumed is
    the record of what it saw, so the comparison is against that: the version
    the ancestor last ran under, then and now. A `full` model never consumes
    anything (it rebuilds every run), and no record on either side is not a
    change -- a model last run before stel kept the record cannot be told
    from a first run."""
    if _is_full(model):
        return set()
    consumed = adapter.read_consumed_ancestors(
        state_scope_for(model, project=project, resolved=resolved)
    )
    moved: set[str] = set()
    for name in consumed.keys() & dag.ancestors(model.name):
        ancestor = dag.models.get(name)
        if ancestor is None or not _is_full(ancestor):
            continue
        latest = adapter.latest_code_identity(
            state_scope_for(ancestor, project=project, resolved=resolved)
        )
        if latest is not None and latest[0] != consumed[name]:
            moved.add(name)
    return moved


def record_consumed_ancestors(
    model: ModelConfig,
    *,
    dag: ProjectDAG,
    project: ProjectConfig,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
) -> None:
    """Keep the code_version each `full` ancestor last ran under, as of the
    clean run `model` just finished, so a later plan can tell that one moved
    while `model` was not selected (issue #901).

    A `full` parent's own latest record is what `model` just read. Further
    up, `model` has only seen what its parents have: an ancestor reaches it
    through them, so its version is the one each parent last consumed, never
    the ancestor's latest (a parent that was not run still holds the old
    output). A parent with no baseline gives none. Full models record too,
    so a chain through one stays traceable. Where parents disagree the
    version that differs from the latest is kept, so a pending change is
    never hidden."""
    scope = state_scope_for(model, project=project, resolved=resolved)
    parents = [
        dag.models[name] for name in sorted(dag.predecessors[model.name]) if name in dag.models
    ]
    inherited = [
        adapter.read_consumed_ancestors(
            state_scope_for(parent, project=project, resolved=resolved)
        )
        for parent in parents
    ]
    for name in sorted(dag.ancestors(model.name)):
        ancestor = dag.models.get(name)
        if ancestor is None or not _is_full(ancestor):
            continue
        latest = adapter.latest_code_identity(
            state_scope_for(ancestor, project=project, resolved=resolved)
        )
        if latest is None:
            continue
        seen = {
            consumed[name] for consumed in inherited if name in consumed
        }
        if name in dag.predecessors[model.name]:
            seen.add(latest[0])
        if not seen:
            continue
        stale = sorted(seen - {latest[0]})
        adapter.record_consumed_ancestor(scope, name, stale[0] if stale else latest[0])


def state_scope_for(
    model: ModelConfig, *, project: ProjectConfig, resolved: ResolvedProfile
) -> StateScope:
    """The scope the model's execution path reads its state from.

    Every warehouse-materialized kind keys state on the model name. A search
    publish keys it on the logical collection's serving descriptor, which the
    store computes from configuration alone -- no store I/O happens here."""
    search = model.search
    if search is None:
        return StateScope(model.name)
    if resolved.retrieval is None:
        raise PlanError(
            f"Search index '{model.name}' requires a configured retrieval target"
        )
    alias = search.store or resolved.retrieval.default
    store_config = resolved.retrieval.stores.get(alias)
    if store_config is None:
        raise PlanError(
            f"Search index '{model.name}' selects unknown retrieval target '{alias}'"
        )
    store = create_store(
        store_config,
        project_name=project.name,
        target_name=resolved.target_name,
        alias=alias,
        role=StoreRole.PUBLISH,
    )
    logical_collection = search.collection or model.name
    return StateScope.for_target_descriptor(
        model.name,
        stage=RETRIEVAL_PUBLISH_STAGE,
        descriptor=store.state_descriptor(logical_collection).descriptor(),
    )


def _classify(
    model: ModelConfig,
    *,
    code_version: str,
    counts: dict[str, int],
    identity_changes: tuple[IdentityChange, ...],
    identity_recorded: bool | None,
    caused_by: tuple[str, ...],
    full_code_moved: bool,
    table_missing: bool,
    resolved: ResolvedProfile,
    project: ProjectConfig,
    project_dir: Path,
    reprocess_all: bool,
) -> ModelPlan:
    state_rows = sum(counts.values())
    stale_rows = sum(
        count for version, count in counts.items() if version != code_version
    )
    upstream = ", ".join(caused_by)
    if _is_full(model):
        status: PlanStatus = "full"
        rows, upper_bound = 0, False
        reason = "materialization: full rebuilds from its input every run"
        if full_code_moved:
            reason += "; its code_version changed since it last ran"
            if identity_changes:
                reason += " (moved: " + ", ".join(c.describe() for c in identity_changes) + ")"
        if caused_by:
            reason += f"; upstream {upstream} changed, so its output changes too"
    elif state_rows == 0:
        status = "new"
        rows, upper_bound = 0, False
        reason = "no published state: the first run processes every input"
    elif table_missing and model.search is None:
        # Every row the state lists is paid for again, whatever its
        # code_version: there is no target to skip against or reuse from.
        status = "rebuild"
        rows, upper_bound = state_rows, bool(caused_by)
        reason = (
            f"its table is missing, so the run rebuilds it: {state_rows} "
            "published rows process again"
        )
        if stale_rows:
            reason += f"; code_version also differs for {stale_rows} of them"
        if caused_by:
            reason += f"; upstream {upstream} changed as well"
        if (
            model.extraction is not None
            and model.extraction.on_source_deletion == "guard"
        ):
            reason += "; on_source_deletion: guard refuses the run until it is restored"
    elif reprocess_all and model.search is None:
        # A `search:` model is excluded, as it is from the unchanged-parent
        # skip: the runner does not pass the flag to `run_search_model`,
        # whose own choice is rebuild-vs-extend rather than a per-record
        # skip, and `--full-refresh` is the documented way to rebuild an
        # index. Classifying its rows as reprocessing here would promise a
        # run that cannot happen (PR #660 review).
        #
        # Not an upper bound: every published row reprocesses, which is the
        # whole request (issue #655). Reported as `changed` so the reprocess
        # guard -- reading these same plans -- sees the real number for a
        # paid model the flag does not release.
        status = "changed"
        rows, upper_bound = state_rows, False
        reason = (
            "--reprocess-all: every published row reprocesses, whatever its "
            "code_version"
        )
        if caused_by:
            reason += f"; upstream {upstream} changed as well"
    elif stale_rows > 0:
        status = "changed"
        rows, upper_bound = (state_rows, True) if caused_by else (stale_rows, False)
        reason = f"code_version differs for {stale_rows} of {state_rows} published rows"
        if identity_changes:
            reason += "; moved: " + ", ".join(c.describe() for c in identity_changes)
        elif identity_recorded is False:
            reason += (
                "; the fields behind the old version were not recorded "
                "(published before stel kept them), so what moved is unknown"
            )
        elif identity_recorded:
            reason += "; no recorded identity field differs, so only its digest moved"
        if caused_by:
            reason += f"; upstream {upstream} changed as well"
    elif caused_by:
        status = "cascade"
        rows, upper_bound = state_rows, True
        reason = (
            f"upstream {upstream} changed: this model's input re-keys or "
            f"re-fingerprints, up to every published row"
        )
    else:
        status = "unchanged"
        rows, upper_bound = 0, False
        reason = "code_version matches every published row; only input changes run"
    calls, provider, provider_model = _estimate_provider_calls(
        model, rows, resolved=resolved, project=project, project_dir=project_dir
    )
    policy = model.embed if model.embed is not None else model.llm
    if status == "full":
        # A full model pays for every input every run, and the plan does not
        # count inputs; reporting 0 would read as "free".
        calls = None
    return ModelPlan(
        name=model.name,
        kind=model.kind_label(),
        materialization=model.materialization,
        status=status,
        code_version=code_version,
        state_rows=state_rows,
        stale_rows=stale_rows,
        rows_to_reprocess=rows,
        reprocess_is_upper_bound=upper_bound,
        caused_by=caused_by,
        estimated_provider_calls=calls,
        provider=provider,
        provider_model=provider_model,
        reason=reason,
        estimated_cost_usd=None,
        reprocess_policy=policy.on_code_change if policy is not None else None,
        reprocess_limit=policy.reprocess_limit if policy is not None else None,
    )


def _estimate_provider_calls(
    model: ModelConfig,
    rows: int,
    *,
    resolved: ResolvedProfile,
    project: ProjectConfig,
    project_dir: Path,
) -> tuple[int | None, str | None, str | None]:
    """Requests the paid kinds would issue for `rows`.

    embed: the provider's own batch split, priced against a placeholder
    batch. llm map and `backend: llm` extraction: one request per row or
    document (batch submission bills differently and is not modeled). A
    transform that calls the LLM helper fans out per parent by its own
    code, so only its provider identity is reported."""
    if model.embed is not None:
        options = resolve_embedding_options(model.embed.provider, resolved)
        identity = EmbeddingIdentity.from_config(
            model.embed, profile_options=options.provider_options
        )
        return (
            _embed_calls(
                rows,
                batch_size=model.embed.batch_size,
                identity=identity,
                profile_options=options.provider_options,
            ),
            identity.provider,
            identity.model,
        )
    if model.llm is not None:
        descriptor = describe_model_llm(
            model, resolved=resolved, project_dir=project_dir
        )
        return (rows, *_descriptor_identity(descriptor))
    descriptor = describe_model_inference(model, project, resolved=resolved)
    if descriptor is None:
        return None, None, None
    if model.extraction is not None:
        return (rows, *_descriptor_identity(descriptor))
    return (None, *_descriptor_identity(descriptor))


def run_log_relation(resolved: ResolvedProfile) -> str | None:
    run_log = resolved.run_log
    if run_log is None or not run_log.enabled:
        return None
    return run_log.relation


def price_plans(
    plans: list[ModelPlan],
    *,
    adapter: WarehouseAdapter,
    relation: str,
    reprocess_all: bool,
) -> list[ModelPlan]:
    """Price each reprocessing model at its recent cost per provider row.

    A plan cannot know what a row costs before it is read -- an embed bills
    by the characters in it, an llm call by its tokens -- so the honest unit
    is history: what this model's last priced runs paid per row that reached
    the provider. That is the run log's `estimated_cost_usd` (the arithmetic
    `pricing:` already does after the fact) over `rows_processed -
    cache_hits`, and it uses the rates those runs were priced at.

    Rows only, never calls: a request's cost depends on how many texts it
    carries, which is the provider's batch split rather than anything the
    log records.

    Raises `AdapterError` when the run log cannot be read. Each caller
    decides what that means: `stel plan` still reports, but the cost guard
    must not read an unreadable history as a free run.
    """
    wanted = tuple(
        plan.name
        for plan in plans
        if plan.rows_to_reprocess > 0 and plan.provider is not None
    )
    if not wanted:
        return plans
    rates = _cost_per_provider_row(adapter, relation=relation, models=wanted)
    code_changed = {
        plan.name
        for plan in plans
        if plan.stale_rows > 0 or plan.code_moved or _rebuild_changes_output(plan)
    }
    return [
        _priced(
            plan,
            rows=_provider_rows(
                plan, reprocess_all=reprocess_all, code_changed=code_changed
            ),
            rate=rates[plan.name],
        )
        if plan.name in rates
        else plan
        for plan in plans
    ]


def _priced(plan: ModelPlan, *, rows: int, rate: float) -> ModelPlan:
    return replace(
        plan, priced_rows=rows, estimated_cost_usd=round(rows * rate, 6)
    )


def _provider_rows(
    plan: ModelPlan, *, reprocess_all: bool, code_changed: set[str]
) -> int:
    """How many of the rows a plan reprocesses would reach the provider.

    All of them, except for an embed model under `--reprocess-all` (issue
    #655): it reads its own vectors back by input hash, so the rows the flag
    alone puts back through the stage cost nothing. Only rows whose
    code_version moved are paid for then, or every row when an upstream
    model's code changed and may have changed their text. Pricing the flag's
    rows anyway would make the cost guard ask before the one recovery run
    that is free (#586).

    `caused_by` alone cannot say which: under the flag every upstream model
    with state plans as `changed`, so it names those too. `code_changed`
    -- the planned models with a stale row -- is the upstream change that
    can move text."""
    if (
        reprocess_all
        # A missing table holds no vectors to read back (ALE-1039).
        and plan.status != "rebuild"
        and plan.kind == "embed"
        and code_changed.isdisjoint(plan.caused_by)
    ):
        return plan.stale_rows
    return plan.rows_to_reprocess


_RUN_LOG_COST_COLUMNS = (
    "model_name",
    "rows_processed",
    "cache_hits",
    "estimated_cost_usd",
    "completed_at",
)


def _cost_per_provider_row(
    adapter: WarehouseAdapter, *, relation: str, models: tuple[str, ...]
) -> dict[str, float]:
    """USD per provider row over each model's last priced runs.

    A run counts when it was priced and something reached the provider: a
    run with no `pricing:` has no cost, and a run answered wholly by reuse
    has no denominator. Pooled (total cost over total rows) rather than a
    mean of per-run rates, so a 10-row run cannot outvote a 3.6M-row one.
    """
    if relation not in adapter.list_all_tables():
        return {}
    present = set(adapter.read_table_schema(relation).columns)
    if not set(_RUN_LOG_COST_COLUMNS).issubset(present):
        # A log from before a column existed is history the plan cannot read,
        # not a reason to fail one.
        return {}
    # Read only when a plan prices a run: planning without cost history never
    # pays for the dataframe library (issue #947, ALE-1034).
    import polars as pl

    runs: dict[str, list[tuple[str, float, int]]] = {}
    with adapter.table_snapshot(
        relation,
        columns=list(_RUN_LOG_COST_COLUMNS),
        predicate=ReadPredicate("model_name", ReadPredicateOperator.IN, models),
    ) as snapshot:
        for batch in snapshot:
            frame = pl.from_arrow(batch)
            assert isinstance(frame, pl.DataFrame)
            for row in frame.iter_rows(named=True):
                priced = _priced_run(row)
                if priced is not None:
                    runs.setdefault(row["model_name"], []).append(priced)
    rates: dict[str, float] = {}
    for name, history in runs.items():
        recent = sorted(history, reverse=True)[:PRICED_RUNS]
        rates[name] = sum(cost for _, cost, _ in recent) / sum(
            rows for _, _, rows in recent
        )
    return rates


def _priced_run(row: dict[str, Any]) -> tuple[str, float, int] | None:
    cost = row["estimated_cost_usd"]
    processed = row["rows_processed"] or 0
    provider_rows = processed - (row["cache_hits"] or 0)
    if cost is None or cost <= 0 or provider_rows <= 0:
        return None
    return (row["completed_at"] or "", float(cost), provider_rows)


def _descriptor_identity(
    descriptor: dict[str, str] | None,
) -> tuple[str | None, str | None]:
    if descriptor is None:
        return None, None
    return descriptor.get("provider"), descriptor.get("model")


def _embed_calls(
    rows: int,
    *,
    batch_size: int,
    identity: EmbeddingIdentity,
    profile_options: Any,
) -> int | None:
    if rows == 0:
        return 0
    full_batches, remainder = divmod(rows, batch_size)
    try:
        per_full_batch = (
            estimate_embed_requests(
                [_PLACEHOLDER_TEXT] * batch_size,
                identity,
                profile_options=profile_options,
            )
            if full_batches
            else 0
        )
        per_remainder = (
            estimate_embed_requests(
                [_PLACEHOLDER_TEXT] * remainder,
                identity,
                profile_options=profile_options,
            )
            if remainder
            else 0
        )
    except ProviderError:
        # The provider plugin is absent or unconfigured on the planning host.
        # The run would fail on the same condition; the plan reports the rows
        # and leaves the request count unknown rather than failing to plan.
        return None
    return full_batches * per_full_batch + per_remainder


def format_plan_table(plan: ProjectPlan) -> list[str]:
    """The terminal rendering: one row per model, a reason line under any
    model that is not unchanged, and a one-line summary."""
    name_width = max([len("model"), *(len(model.name) for model in plan.models)]) + 2
    header = (
        f"{'model':<{name_width}}{'kind':<12}{'mater.':<13}{'status':<11}"
        f"{'state_rows':>11}{'reprocess':>11}{'est_calls':>11}{'est_cost':>12}"
    )
    lines = [header, "-" * len(header)]
    for model in plan.models:
        reprocess = (
            f"<={model.rows_to_reprocess}"
            if model.reprocess_is_upper_bound
            else str(model.rows_to_reprocess)
        )
        calls = (
            "-"
            if model.estimated_provider_calls is None
            else (
                f"<={model.estimated_provider_calls}"
                if model.reprocess_is_upper_bound
                else str(model.estimated_provider_calls)
            )
        )
        cost = (
            "-"
            if model.estimated_cost_usd is None
            else f"~{format_usd(model.estimated_cost_usd)}"
        )
        lines.append(
            f"{model.name:<{name_width}}{model.kind:<12}{model.materialization:<13}"
            f"{model.status:<11}{model.state_rows:>11}{reprocess:>11}{calls:>11}"
            f"{cost:>12}"
        )
        if model.status != "unchanged":
            lines.append(f"  {model.reason}")
        if model.alias_guard is not None:
            lines.append(f"  {model.alias_guard.describe()}")
    lines.append("")
    lines.append(_summary_line(plan))
    return lines


def format_source_refusals(plan: ProjectPlan) -> list[str]:
    if not plan.source_refusals:
        return []
    return [
        "",
        "`stel run` and `stel build` would refuse over a source or its deletions:",
        *(f"  {refusal.error}" for refusal in plan.source_refusals),
    ]


def _summary_line(plan: ProjectPlan) -> str:
    counts = plan.counts()
    reprocessing = counts["changed"] + counts["cascade"] + counts["rebuild"]
    parts = [
        f"{counts['total']} model(s) planned: "
        f"{counts['unchanged']} unchanged, {counts['changed']} changed, "
        f"{counts['cascade']} downstream of a change, {counts['new']} new, "
        f"{counts['full']} rebuilt every run, "
        f"{counts['rebuild']} with a missing table."
    ]
    if reprocessing:
        exact = sum(
            m.rows_to_reprocess
            for m in plan.models
            if m.status == "changed" and not m.reprocess_is_upper_bound
        )
        bounded = sum(
            m.rows_to_reprocess
            for m in plan.models
            if m.reprocess_is_upper_bound and m.status != "rebuild"
        )
        rebuilt = sum(
            m.rows_to_reprocess for m in plan.models if m.status == "rebuild"
        )
        parts.append(
            f"Rows to reprocess: {exact} from code changes, "
            f"up to {bounded} more downstream, {rebuilt} to rebuild missing tables."
        )
        if cost := _cost_sentence(plan):
            parts.append(cost)
    listed = (
        f"Listed {', '.join(plan.listed_sources)} to check source deletions; "
        if plan.listed_sources
        else "No source was discovered and "
    )
    parts.append(
        f"{listed}no provider was called; changed inputs are found by the run itself."
    )
    return " ".join(parts)


def _cost_sentence(plan: ProjectPlan) -> str:
    priced = [m for m in plan.models if m.estimated_cost_usd is not None]
    # A paid model with rows to reprocess and no price is the case the reader
    # most needs told about: a blank would read as free.
    unpriced = [
        m.name
        for m in plan.models
        if m.estimated_cost_usd is None
        and m.provider is not None
        and m.rows_to_reprocess > 0
    ]
    if plan.cost_source is None:
        if not unpriced:
            return ""
        return (
            "Provider cost is not estimated: a plan prices rows from the run "
            "log's history, and this target has no run-log enabled."
        )
    sentence = ""
    if priced:
        total = sum(m.estimated_cost_usd or 0.0 for m in priced)
        sentence = (
            f"Provider cost: about {format_usd(total)}, priced at each "
            f"model's cost per provider row over its last {PRICED_RUNS} "
            f"priced runs in {plan.cost_source}. An estimate, not a cap: reuse "
            "and caches lower it, longer text or a costlier model raise it."
        )
    if unpriced:
        sentence += (
            f"{' ' if sentence else ''}No priced history in {plan.cost_source} "
            f"for {', '.join(unpriced)}."
        )
    return sentence


def format_usd(value: float) -> str:
    if value == 0:
        return "$0"
    if value < 0.01:
        return "$<0.01"
    return f"${value:,.2f}"

