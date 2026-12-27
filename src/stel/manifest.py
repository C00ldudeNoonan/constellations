from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ._distribution import distribution_version
from .adapters import StateScope, create_adapter
from .adapters.base import RETRIEVAL_PUBLISH_STAGE
from .agent_context import contract_descriptor
from .atomic_file import replace_text
from .command_result import Outcome, Verdict, run_verdict, with_envelope
from .compiler import validate_project_contract, validate_retrieval_capabilities
from .config import ConfigError, load_project, load_project_file
from .config.class_hierarchy import ClassDef
from .config.model import LLMTransformConfig, ModelConfig
from .config.project import ProjectConfig
from .config.source import SourceConfig
from .dag import NodeKind, ProjectDAG, parse_ref
from .dbt_export import dbt_source_for_schema, default_dbt_source_name
from .downstream import downstream_inputs, validate_downstream
from .embedding import (
    effective_search_config,
    resolve_search_embedding_options,
)
from .execution.contracts import ModelRunResult
from .hashing import canonical_fingerprint
from .paths import is_link, resolve_within_project
from .profile import (
    ProfileError,
    ResolvedProfile,
    apply_source_path_overrides,
    resolve_profile,
    validate_inference_dependencies,
)
from .retrieval import (
    StoreRole,
    collection_config_fingerprint,
    create_store,
    store_class,
)
from .search_groups import group_manifest_entries
from .versioning import (
    compute_model_code_version,
    describe_model_embedding,
    describe_model_inference,
    describe_model_llm,
)
from .vocabulary_sources import has_warehouse_vocabularies, resolve_warehouse_vocabularies

# The manifest of a project with no search or agent-context model. 7 names the
# graph by unique id, as the serving manifest does; 1 named it by node name
# (issue #1111). The two manifests share one run of numbers, so a number always
# means one shape: 2 to 5 were serving manifests.
MANIFEST_VERSION = 7
# The serving manifest: written for a project with a search or agent-context
# model, and the artifact the MCP server reads. v3 adds `declarations`, the
# project's `classes:` and `vocabularies:` as compiled (issue #669), so the
# catalog interprets published entity links under the declaration that was
# in force when the artifact was written rather than whatever the project
# file says when the server starts. v4 carries class hierarchy declarations;
# v5 adds the optional `iri` an ontology import gives a term or class (#767).
# v6 adds `search_groups`, each segmented search group's members and partition
# bounds as compiled (ADR-0037, issue #771), and a member's `partition` on its
# serving resource, so a query routes from the artifact that was published.
SERVING_MANIFEST_VERSION = 6
MANIFEST_FILENAME = "manifest.json"
RUN_RESULTS_FILENAME = "run_results.json"
# Directory under `target/` holding one manifest per target (issue #760).
TARGET_MANIFESTS_DIRNAME = "manifests"


def target_manifest_path(target_dir: Path, target_name: str) -> Path:
    """The manifest compiled for one target, beside the shared `manifest.json`.

    `target/manifest.json` is last-writer-wins across targets, so a run against
    `dev` replaces what `prod` compiled and the prod MCP server refuses it
    (issue #760). Each target also gets its own file, which only that target's
    compile or run replaces. A target name is an arbitrary profile key, so it
    reaches the filename only as a slug plus a digest of the exact name: two
    names that slug alike stay apart, and nothing path-like gets through.
    """
    slug = re.sub(r"[^a-z0-9_-]+", "_", target_name.lower()).strip("_")[:40] or "target"
    digest = hashlib.sha256(target_name.encode("utf-8")).hexdigest()[:8]
    return target_dir / TARGET_MANIFESTS_DIRNAME / f"{slug}-{digest}.json"


_TARGET_MANIFEST_NAME = re.compile(r"^[a-z0-9_-]+-[0-9a-f]{8}\.json$")


def is_target_manifest_name(filename: str) -> bool:
    """Whether a file is named the way `target_manifest_path` names its output."""
    return _TARGET_MANIFEST_NAME.fullmatch(filename) is not None


@dataclass(frozen=True)
class ManifestSnapshot:
    """An immutable artifact captured from the configuration used to execute."""

    path: Path
    target_path: Path
    content: str = field(repr=False)

    def write(self) -> Path:
        _write_manifest_files(self.path, self.target_path, self.content)
        return self.path


def _write_manifest_files(shared: Path, per_target: Path, content: str) -> None:
    """Write the per-target manifest first, so the shared copy never leads it."""
    replace_text(per_target, content)
    replace_text(shared, content)


def capture_manifest(
    project_dir: Path,
    *,
    project: ProjectConfig,
    sources: list[SourceConfig],
    models: list[ModelConfig],
    resolved: ResolvedProfile,
) -> ManifestSnapshot:
    """Freeze values and code identities before execution, without writing yet."""
    payload = _build_manifest_from_project(project, sources, models, project_dir, resolved)
    target_dir = project_dir / project.target_path
    return ManifestSnapshot(
        path=target_dir / MANIFEST_FILENAME,
        target_path=target_manifest_path(target_dir, resolved.target_name),
        content=json.dumps(payload, indent=2),
    )


def build_manifest(
    project_dir: Path,
    *,
    target: str | None = None,
    profiles_dir: Path | None = None,
) -> dict[str, Any]:
    return _build_with_profile(project_dir, target=target, profiles_dir=profiles_dir)[0]


def _build_with_profile(
    project_dir: Path,
    *,
    target: str | None,
    profiles_dir: Path | None,
) -> tuple[dict[str, Any], ResolvedProfile]:
    project, sources, models = load_project(project_dir)
    resolved = resolve_profile(
        project, project_dir, target=target, profiles_dir=profiles_dir
    )
    validate_inference_dependencies(models, project, resolved)
    if has_warehouse_vocabularies(project):
        adapter = create_adapter(resolved.warehouse, project_dir=project_dir)
        resolve_warehouse_vocabularies(project, sources, models, project_dir, adapter)
    sources = apply_source_path_overrides(sources, resolved)
    payload = _build_manifest_from_project(project, sources, models, project_dir, resolved)
    return payload, resolved


def _build_manifest_from_project(
    project: ProjectConfig,
    sources: list[SourceConfig],
    models: list[ModelConfig],
    project_dir: Path,
    resolved: ResolvedProfile,
) -> dict[str, Any]:
    has_search = any(model.search is not None for model in models)
    has_agent_context = any(model.agent_context is not None for model in models)
    dag = (
        validate_project_contract(project, sources, models, project_dir)
        if has_search
        else ProjectDAG(sources, models)
    )
    validate_downstream(
        project,
        source_names={source.name for source in sources},
        model_names={model.name for model in models},
    )
    if has_search:
        validate_retrieval_capabilities(models, project, resolved)
    if has_search or has_agent_context:
        return _build_manifest_v2(project, sources, models, dag, project_dir, resolved)

    return {
        "manifest_version": MANIFEST_VERSION,
        "generated_at": _now(),
        "project": {
            "name": project.name,
            "version": project.version,
            "profile": resolved.profile_name,
            "target": resolved.target_name,
            "duckdb_path": resolved.warehouse.storage_location(),
            "duckdb_schema": resolved.warehouse.schema_name,
        },
        "sources": [
            {
                "name": s.name,
                "description": s.description,
                "path": s.path,
                "file_pattern": s.file_pattern,
                "recursive": s.recursive,
                "external": s.external,
                "tags": s.tags,
            }
            for s in sources
        ],
        "models": [
            _model_dict(m, project, project_dir, resolved) for m in models
        ],
        "downstream": _downstream_entries(project, dag),
        "dag": _graph(project, dag),
    }


def write_manifest(
    project_dir: Path,
    *,
    target: str | None = None,
    profiles_dir: Path | None = None,
) -> Path:
    project, _, _ = load_project(project_dir)
    target_dir = (project_dir / project.target_path).resolve()
    out = target_dir / MANIFEST_FILENAME
    payload, resolved = _build_with_profile(
        project_dir, target=target, profiles_dir=profiles_dir
    )
    _write_manifest_files(
        out,
        target_manifest_path(target_dir, resolved.target_name),
        json.dumps(payload, indent=2),
    )
    return out


# Key naming the producing release in run_results metadata. Dagster reads
# this payload (#87), so the key is an external contract, not a label; its
# presence is pinned in tests/test_characterization.py.
RUN_RESULTS_VERSION_KEY = "dbt_ml_version"


# 2: `outcome` and `error` in the metadata, and `tests`, `dbt_source` and
# `data_version` on each row (ADR-0096). A file without the key is version 1.
RUN_RESULTS_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class RunContext:
    """The configuration a run used, so that reporting it does not read it again."""

    project: ProjectConfig
    sources: list[SourceConfig]
    models: list[ModelConfig]
    # None when the profile could not be resolved: a completed run never fails
    # just to describe its target.
    resolved: ResolvedProfile | None


def load_run_context(
    project_dir: Path, *, target: str | None, profiles_dir: Path | None
) -> RunContext:
    project, sources, models = load_project(project_dir)
    try:
        resolved = resolve_profile(
            project, project_dir, target=target, profiles_dir=profiles_dir
        )
    except ProfileError:
        resolved = None
    return RunContext(project, sources, models, resolved)


def build_run_results(
    project_dir: Path,
    results: list[ModelRunResult],
    *,
    target: str | None = None,
    profiles_dir: Path | None = None,
    invocation: str = "run",
    skipped: list[str] | None = None,
    elapsed_seconds: float | None = None,
    test_failures: dict[str, list[str]] | None = None,
    invocation_id: str | None = None,
) -> dict[str, Any]:
    """The run_results.json payload of a run that reached its end, for a caller
    that holds only its results. See `run_results_payload`."""
    failed_tests = [name for name, labels in (test_failures or {}).items() for _ in labels]
    return run_results_payload(
        load_run_context(project_dir, target=target, profiles_dir=profiles_dir),
        results,
        invocation=invocation,
        invocation_id=invocation_id,
        verdict=run_verdict(
            results, skipped=skipped or [], failed_tests=failed_tests, failures={}
        ),
        skipped=skipped or [],
        test_failures=test_failures or {},
        tests={},
        downstream=None,
        elapsed_seconds=elapsed_seconds,
    )


def run_results_payload(
    context: RunContext | None,
    results: Sequence[ModelRunResult],
    *,
    invocation: str,
    invocation_id: str | None,
    verdict: Verdict,
    skipped: Sequence[str],
    test_failures: Mapping[str, list[str]],
    tests: Mapping[str, list[dict[str, Any]]],
    downstream: list[dict[str, Any]] | None,
    elapsed_seconds: float | None,
) -> dict[str, Any]:
    """Assemble the run_results.json payload: run-level metadata (target,
    counts, status, outcome) plus per-model status and the fully-qualified
    relation each model materialized into. This is the contract an orchestrator
    reads (issue #87, ADR-0096).

    `context` is None for a command that failed before it had a project.

    `test_failures` maps model_name → hard-failed test labels (from `build`). A
    model that materialized fine but failed a test has empty `errors`, so its
    status must be derived here too — otherwise a failing test on a leaf model
    (no skipped descendants) would report `success` while the command exits 1.

    `tests` maps model_name → its tests, for each model whose tests ran.

    `downstream` is `downstream_report`'s, or None from a command that tests
    nothing or ended before its first model."""
    resolved = None if context is None else context.resolved
    models = {} if context is None else {model.name: model for model in context.models}
    sources_considered: list[str] = []
    if context is not None:
        considered = [
            name for name in [*(r.model_name for r in results), *skipped] if name in models
        ]
        dag = ProjectDAG(context.sources, context.models)
        sources_considered = dag.required_sources(considered)

    def finish_row(row: dict[str, Any], status: str) -> dict[str, Any]:
        name = row["model_name"]
        model = models.get(name)
        # A search model publishes to an index, which is not a relation.
        has_relation = model is None or model.search is None
        row["status"] = status
        row["test_failures"] = test_failures.get(name, [])
        row["tests"] = tests.get(name)
        row["relation"] = _relation(resolved, name) if has_relation else None
        row["dbt_source"] = _dbt_source(context, name) if has_relation else None
        return row

    result_rows: list[dict[str, Any]] = []
    n_error = 0
    for r in results:
        failed = bool(r.errors or test_failures.get(r.model_name))
        # Distinct terminal outcomes (budget_exceeded, cancelled) win over
        # the derived error/success so operators can tell a stopped run
        # from a broken one; both carry errors, so they count as errors.
        # `unchanged` carries none: that model is up to date.
        n_error += failed
        status = "error" if failed and r.status in (None, "unchanged") else r.status
        result_rows.append(finish_row(asdict(r), status or "success"))
    for name in skipped:
        row = asdict(ModelRunResult(model_name=name, materialization="", kind="skipped"))
        result_rows.append(finish_row(row, "skipped"))

    metadata: dict[str, Any] = {
        "schema_version": RUN_RESULTS_SCHEMA_VERSION,
        RUN_RESULTS_VERSION_KEY: distribution_version(),
        "generated_at": _now(),
        "invocation": invocation,
        "status": "success" if verdict.outcome is Outcome.SUCCESS else "error",
        "elapsed_seconds": elapsed_seconds,
        "target": _target_block(context),
        "sources_considered": sources_considered,
        "counts": {
            "total": len(results) + len(skipped),
            "success": len(results) - n_error,
            "error": n_error,
            "skipped": len(skipped),
            "warnings": sum(sum(r.warnings.values()) for r in results),
        },
    }
    # `invocation_id` joins this payload to the run-event file and the warehouse
    # run log (ALE-1007). None when a caller did not mint one.
    return with_envelope(
        {"metadata": metadata, "results": result_rows, "downstream": downstream},
        invocation_id=invocation_id,
        verdict=verdict,
    )


def write_run_results(
    project_dir: Path,
    results: list[ModelRunResult],
    *,
    target: str | None = None,
    profiles_dir: Path | None = None,
    invocation: str = "run",
    skipped: list[str] | None = None,
    elapsed_seconds: float | None = None,
    test_failures: dict[str, list[str]] | None = None,
    invocation_id: str | None = None,
) -> Path:
    payload = build_run_results(
        project_dir,
        results,
        target=target,
        profiles_dir=profiles_dir,
        invocation=invocation,
        skipped=skipped,
        elapsed_seconds=elapsed_seconds,
        test_failures=test_failures,
        invocation_id=invocation_id,
    )
    out = _project_run_results_path(project_dir, load_project_file(project_dir))
    replace_text(out, json.dumps(payload, indent=2))
    return out


def run_results_path(project_dir: Path) -> Path | None:
    """Where this project's run_results.json is, or None if stel has none here.

    Reads the project file alone, so a broken model file does not hide the path.
    When the project file itself cannot be read, only a file at the default path
    that stel wrote is named: a directory that is not a stel project can hold
    dbt's own `target/run_results.json`.
    """
    try:
        return _project_run_results_path(project_dir, load_project_file(project_dir))
    except ConfigError:
        default = project_dir / ProjectConfig.model_fields["target_path"].default
        path = default / RUN_RESULTS_FILENAME
        return path if _is_stel_run_results(path) else None


def _project_run_results_path(project_dir: Path, project: ProjectConfig) -> Path:
    target_dir = resolve_within_project(
        project.target_path, project_dir, surface="`target-path`"
    )
    return target_dir / RUN_RESULTS_FILENAME


def _is_stel_run_results(path: Path) -> bool:
    if is_link(path) or not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    metadata = payload.get("metadata") if isinstance(payload, dict) else None
    return isinstance(metadata, dict) and RUN_RESULTS_VERSION_KEY in metadata


def _target_block(context: RunContext | None) -> dict[str, Any] | None:
    """Warehouse target descriptor for run_results, or None if it is not known."""
    if context is None or context.resolved is None:
        return None
    w = context.resolved.warehouse
    return {
        "profile": context.resolved.profile_name,
        "name": context.resolved.target_name,
        "adapter_type": w.type,
        "schema": w.schema_name,
        "catalog": w.catalog_name(),
        "location": w.storage_location(),
    }


def _relation(resolved: ResolvedProfile | None, name: str) -> dict[str, Any]:
    catalog = resolved.warehouse.catalog_name() if resolved is not None else None
    # A relation can be placed in another schema than the target's (ADR-0078).
    schema = resolved.warehouse.schema_of(name) if resolved is not None else None
    parts = [p for p in (catalog, schema, name) if p]
    return {
        "catalog": catalog,
        "schema": schema,
        "name": name,
        "fully_qualified": ".".join(parts),
    }


def _dbt_source(context: RunContext | None, name: str) -> dict[str, str] | None:
    """The names `stel emit-dbt-sources` gives this table by default."""
    if context is None or context.resolved is None:
        return None
    warehouse = context.resolved.warehouse
    source = dbt_source_for_schema(
        default_dbt_source_name(context.project.name),
        schema=warehouse.schema_of(name),
        target_schema=warehouse.schema_name,
    )
    return {"source": source, "table": name}


def _llm_dict(config: LLMTransformConfig | None) -> dict[str, Any] | None:
    if config is None:
        return None
    block = config.model_dump()
    prompt = block.pop("prompt", None)
    if isinstance(prompt, Mapping):
        block["prompt_name"] = prompt.get("name")
        block["prompt_version"] = prompt.get("version")
    else:
        # An inline prompt has no identity to record — only the fact that one
        # was configured, which `llm_config_hash` already covers per row.
        block["prompt_name"] = None
        block["prompt_version"] = None
    return block


def _model_dict(
    model: ModelConfig,
    project: ProjectConfig,
    project_dir: Path,
    resolved: ResolvedProfile,
) -> dict[str, Any]:
    model_dict = {
        "name": model.name,
        "description": model.description,
        # The same spelling run results and `stel ls` use. A hand-kept
        # if-chain here had no `search` branch, so every search model was
        # "unknown" in manifest.json (issue #623).
        "kind": model.kind_label(),
        "materialization": model.materialization,
        "tags": model.tags,
        "source": model.source,
        "depends_on": model.depends_on or [],
        # Project-local hook options may contain prompts, environment-variable
        # references, or other operator-sensitive configuration. Runtime and
        # code-versioning consume them from the validated model, but artifacts
        # expose only the hook module identity.
        "extraction": (
            model.extraction.model_dump(
                exclude={"post_extract": {"options"}}
            )
            if model.extraction
            else None
        ),
        "transform": model.transform.model_dump() if model.transform else None,
        "ml": model.ml.model_dump(mode="json") if model.ml else None,
        "chunk": model.chunk.model_dump() if model.chunk else None,
        "embed": model.embed.model_dump() if model.embed else None,
        # Prompt text never enters an artifact (issue #303, rule 5). This
        # was already the documented rule and the `backend: llm` behavior,
        # but a native `llm:` model's inline prompt reached manifest.json
        # verbatim — verified before fixing. The reference form records name
        # and version, which is what a reader needs and all they need.
        "llm": _llm_dict(model.llm),
        "eval": model.eval.model_dump() if model.eval else None,
        "fields": [f.model_dump() for f in model.fields],
        "tests": model.tests,
        "code_version": compute_model_code_version(
            model,
            project,
            project_dir,
            resolved=resolved,
        ),
    }
    inference = describe_model_inference(model, project, resolved=resolved)
    if inference is not None:
        model_dict["inference"] = inference
    embedding = describe_model_embedding(model, resolved=resolved)
    if embedding is not None:
        model_dict["embedding"] = embedding
    llm_identity = describe_model_llm(
        model, resolved=resolved, project_dir=project_dir
    )
    if llm_identity is not None:
        model_dict["llm_identity"] = llm_identity
    if model.agent_context is not None:
        model_dict["agent_context"] = {
            **contract_descriptor(model.agent_context.grain),
            "relation": _relation(resolved, model.name),
            "unique_id": f"model.{project.name}.{model.name}",
        }
    return model_dict


def _build_manifest_v2(
    project: ProjectConfig,
    sources: list[Any],
    models: list[ModelConfig],
    dag: ProjectDAG,
    project_dir: Path,
    resolved: ResolvedProfile,
) -> dict[str, Any]:
    models_by_name = {model.name: model for model in models}
    used_aliases = {
        (model.search.store or resolved.retrieval.default)
        for model in models
        if model.search is not None and resolved.retrieval is not None
    }
    warehouse_identity = canonical_fingerprint(
        {
            "type": resolved.warehouse.type,
            "catalog": resolved.warehouse.catalog_name(),
            "schema": resolved.warehouse.schema_name,
            "location": resolved.warehouse.storage_location(),
        },
        domain="dbt-ml-safe-warehouse-target",
    )
    retrieval_targets: list[dict[str, Any]] = []
    if resolved.retrieval is not None:
        for alias in sorted(used_aliases):
            config = resolved.retrieval.stores[alias]
            store = create_store(
                config,
                project_name=project.name,
                target_name=resolved.target_name,
                alias=alias,
                # Descriptors for the manifest; nothing is read or written.
                role=StoreRole.INSPECT,
            )
            safe = store.safe_descriptor()
            retrieval_targets.append(
                {
                    "alias": alias,
                    "store_type": config.type,
                    "safe_target_identity": safe.safe_target_identity,
                }
            )
    model_nodes = [
        _model_dict_v2(
            model,
            project,
            project_dir,
            resolved,
            models_by_name,
        )
        for model in models
    ]
    return {
        "manifest_version": SERVING_MANIFEST_VERSION,
        "generated_at": _now(),
        "project": {"name": project.name, "version": project.version},
        "declarations": _declarations(project),
        "target": {
            "profile": resolved.profile_name,
            "name": resolved.target_name,
            "warehouse": {
                "adapter_type": resolved.warehouse.type,
                "safe_target_identity": warehouse_identity,
                "catalog": resolved.warehouse.catalog_name(),
                "schema": resolved.warehouse.schema_name,
            },
            "retrieval": retrieval_targets,
        },
        "sources": [
            {
                "name": source.name,
                "unique_id": f"source.{project.name}.{source.name}",
                "description": source.description,
                "path": source.path,
                "file_pattern": source.file_pattern,
                "recursive": source.recursive,
                "external": source.external,
                "tags": source.tags,
            }
            for source in sources
        ],
        "models": model_nodes,
        "search_groups": group_manifest_entries(
            project, models, published=_published_members(model_nodes)
        ),
        "downstream": _downstream_entries(project, dag),
        "dag": _graph(project, dag),
    }


def _model_dict_v2(
    model: ModelConfig,
    project: ProjectConfig,
    project_dir: Path,
    resolved: ResolvedProfile,
    models_by_name: dict[str, ModelConfig],
) -> dict[str, Any]:
    if model.search is None:
        row = _model_dict(model, project, project_dir, resolved)
        row["unique_id"] = f"model.{project.name}.{model.name}"
        row["resource_type"] = "model"
        row["output"] = {
            "type": "warehouse_relation",
            "relation": _relation(resolved, model.name),
        }
        return row

    assert resolved.retrieval is not None
    search = model.search
    alias = search.store or resolved.retrieval.default
    config = resolved.retrieval.stores[alias]
    store = create_store(
        config,
        project_name=project.name,
        target_name=resolved.target_name,
        alias=alias,
        role=StoreRole.INSPECT,
    )
    logical = search.collection or model.name
    state_target = store.state_descriptor(logical)
    scope = StateScope.for_target_descriptor(
        model.name,
        stage=RETRIEVAL_PUBLISH_STAGE,
        descriptor=state_target.descriptor(),
    )
    capabilities = store_class(config.type).capabilities()
    embedding_runtime = resolve_search_embedding_options(
        model,
        models_by_name,
        resolved,
    )
    effective_search = effective_search_config(
        model,
        models_by_name,
        profile_options=embedding_runtime.provider_options
        if embedding_runtime is not None
        else None,
    )
    required = [
        "keyed_upsert",
        "keyed_delete",
        "index_readiness",
        "durable_write_ack",
        "atomic_batch_mutation",
    ]
    if search.vector is not None:
        required.append(f"{search.vector.search}_vector_search")
        if search.vector.nprobes is not None:
            required.append("partition_probes")
    if search.full_text is not None:
        required.append("full_text_search")
    if any(attribute.filter_role != "none" for attribute in search.attributes):
        required.append("metadata_filtering")
    upstream = parse_ref((model.depends_on or [""])[0])
    return {
        "name": model.name,
        "unique_id": f"search_index.{project.name}.{model.name}",
        "resource_type": "search_index",
        "kind": "search",
        "description": model.description,
        "access": search.access,
        "materialization": model.materialization,
        "tags": model.tags,
        "depends_on": [f"model.{project.name}.{upstream}"],
        "code_version": compute_model_code_version(
            model, project, project_dir, resolved=resolved
        ),
        "tests": [],
        "output": {
            "type": "serving_resource",
            "serving_resource": {
                "kind": "retrieval_index",
                "store_type": config.type,
                "store_implementation": store_class(config.type).implementation_identity(),
                "safe_target_identity": store.safe_descriptor().safe_target_identity,
                "logical_collection": logical,
                "physical_collection": state_target.physical_collection,
                "scope_fingerprint": scope.target_identity,
                "materialization": model.materialization,
                # 2 (issue #476): `vector` may carry `index`, the declared ANN
                # structure, when it is not the default. Absent means
                # `ivf_hnsw_flat` -- the config's serializer omits the default
                # so every descriptor written under version 1 reads the same.
                # 3 (issues #682, #684): `stale_after_seconds` carries the
                # declared freshness policy, so the MCP catalog can judge the
                # index's activation time without reading project YAML; null
                # means no policy was declared, which is what every descriptor
                # written under 1 and 2 means. And `vector` may carry the
                # query-time knobs `refine_factor` and `nprobes`, each only when
                # set -- #520 added `refine_factor` under 2 without a bump
                # (Codex review, #686). Both landed before any release shipped
                # 3, so one version covers them.
                "schema_version": 3,
                "config_fingerprint": collection_config_fingerprint(
                    effective_search, store_type=config.type
                ),
                "id_field": search.id_field,
                "text_fields": list(search.text_fields),
                "return_text_fields": list(search.return_text_fields),
                "full_text": (
                    {"fields": list(search.full_text.fields)}
                    if search.full_text is not None
                    else None
                ),
                "vector": effective_search.get("vector"),
                "attributes": [
                    attribute.model_dump(mode="json") for attribute in search.attributes
                ],
                "display_fields": list(search.display_fields),
                "query": {
                    "modes": sorted(search.query.modes),
                    "consistency": search.query.consistency,
                },
                "stale_after_seconds": (
                    None
                    if search.freshness is None
                    else search.freshness.stale_after.to_seconds()
                ),
                "capabilities": {
                    "required": sorted(required),
                    "available": sorted(feature.value for feature in capabilities.features),
                    "consistency_modes": sorted(capabilities.consistency_modes),
                    "distance_metrics": sorted(capabilities.distance_metrics),
                    "max_batch_size": capabilities.max_batch_size,
                },
                "upstream": f"model.{project.name}.{upstream}",
                # Present only on a segmented group's member, so every other
                # index's resource reads exactly as it did before groups.
                **(
                    {"partition": search.partition.identity()}
                    if search.partition is not None
                    else {}
                ),
            },
        },
    }


def _downstream_entries(project: ProjectConfig, dag: ProjectDAG) -> list[dict[str, Any]]:
    """The `downstream:` block, its inputs named as the graph names them."""
    return [
        {
            "name": downstream.name,
            "type": downstream.type,
            "depends_on": [
                _unique_id(dag.nodes[name].kind, project.name, name)
                for name in downstream_inputs(downstream)
            ],
        }
        for downstream in project.downstream
    ]


def _graph(project: ProjectConfig, dag: ProjectDAG) -> dict[str, Any]:
    """The graph, the same in both manifests."""

    def unique_id(name: str) -> str:
        return _unique_id(dag.nodes[name].kind, project.name, name)

    return {
        "execution_order": [unique_id(name) for name in dag.execution_order()],
        "nodes": [
            {"name": node.name, "kind": node.kind.value, "unique_id": unique_id(node.name)}
            for node in dag.all_nodes_in_order()
        ],
        # Sorted, because predecessors are a set and would move between runs.
        "edges": [
            [unique_id(pred), unique_id(succ)]
            for succ, predecessors in dag.predecessors.items()
            for pred in sorted(predecessors)
        ],
    }


def _unique_id(kind: NodeKind, project_name: str, name: str) -> str:
    prefix = {
        NodeKind.SOURCE: "source",
        NodeKind.MODEL: "model",
        NodeKind.SEARCH_INDEX: "search_index",
    }[kind]
    return f"{prefix}.{project_name}.{name}"


class StateError(Exception):
    pass


def read_state_code_versions(state_path: Path) -> dict[str, str]:
    """Read {model_name: code_version} from a previous manifest.

    `state_path` may be the manifest.json itself or a directory containing
    one (dbt's --state convention).
    """
    path = state_path / MANIFEST_FILENAME if state_path.is_dir() else state_path
    if not path.exists():
        raise StateError(
            f"No manifest found at {path}. Point --state at a manifest.json "
            "(or its directory) written by a previous `compile` or `run`."
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise StateError(f"{path} is not valid JSON: {e}") from e
    models = data.get("models")
    if not isinstance(models, list):
        raise StateError(f"{path} has no `models` list; is it a stel manifest?")
    return {
        m["name"]: m.get("code_version", "")
        for m in models
        if isinstance(m, dict) and "name" in m
    }


def compute_modified_models(
    models: list[ModelConfig],
    project_dir: Path,
    state_path: Path,
    *,
    project: ProjectConfig | None = None,
    resolved: ResolvedProfile | None = None,
    target: str | None = None,
    profiles_dir: Path | None = None,
) -> set[str]:
    """Models whose code_version differs from the state manifest, or that
    the state manifest has never seen."""
    previous = read_state_code_versions(state_path)
    if project is None:
        project, _, _ = load_project(project_dir)
    if resolved is None:
        resolved = resolve_profile(
            project,
            project_dir,
            target=target,
            profiles_dir=profiles_dir,
        )
    modified: set[str] = set()
    for model in models:
        current = compute_model_code_version(
            model,
            project,
            project_dir,
            resolved=resolved,
        )
        if previous.get(model.name) != current:
            modified.add(model.name)
    return modified


def _published_members(model_nodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Each search index's compiled fingerprint and collection, by model name."""
    published: dict[str, dict[str, Any]] = {}
    for node in model_nodes:
        if node.get("resource_type") != "search_index":
            continue
        resource = node["output"]["serving_resource"]
        published[str(node["name"])] = {
            "config_fingerprint": resource["config_fingerprint"],
            "logical_collection": resource["logical_collection"],
        }
    return published


def _declarations(project: ProjectConfig) -> dict[str, Any]:
    """The project's domain declaration as the serving catalog reads it.

    Term order and every term field survive the round trip: `Vocabulary`
    validates the payload back into the same model at load, so a hierarchy or
    class membership the catalog resolves is the compiled one, not the live
    file's. `class:` keeps its authored spelling (`by_alias`) so the block
    reads like the project file it came from.
    """
    return {
        "classes": [
            value.model_dump(mode="json") if isinstance(value, ClassDef) else value
            for value in project.classes
        ],
        "vocabularies": {
            name: vocabulary.model_dump(mode="json", by_alias=True)
            for name, vocabulary in project.vocabularies.items()
        },
    }


def _now() -> str:
    return datetime.now(UTC).isoformat()
