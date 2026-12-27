from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .backends import get_backend, validate_backend_options
from .backends.options import LLMBackendOptions
from .config.loader import ConfigError
from .config.model import (
    AgentContextConfig,
    ChunkConfig,
    EmbedConfig,
    EvalConfig,
    ExtractionConfig,
    FieldConfig,
    LLMTransformConfig,
    MLConfig,
    ModelConfig,
    RelationEvalConfig,
    SearchConfig,
    TransformConfig,
)
from .config.profile import DEFAULT_LLM_PROVIDER
from .config.project import ProjectConfig
from .config.relation_characteristics import orientation_identity
from .dag import parse_ref
from .embedding import EmbeddingIdentity
from .hashing import HASH_DIGEST_SIZE, canonical_json
from .llm_map import LLMMapError, resolve_llm_runtime
from .paths import resolve_module_file, resolve_within_project
from .profile import (
    ResolvedProfile,
    resolve_embedding_options,
    resolve_llm_options,
)
from .providers import (
    get_inference_provider,
    profile_options_fingerprint,
    resolve_provider_model,
)
from .relation_contracts import RELATION_TRANSFORM_MODULE
from .retrieval.evolution import search_code_identity
from .sql_models import SQL_COMPILER_CONTRACT_VERSION
from .transforms import transform_code_version_identity
from .vocabulary_sources import require_resolved_vocabularies

_HASH_CHUNK_SIZE = 1024 * 1024
# 8 bytes: enough to tell two values of one field apart in a plan line, short
# enough to read.
_COMPONENT_DIGEST_SIZE = 8
_NON_SEMANTIC_EXTRACTION_OPTIONS = frozenset(
    {
        "api_key_env",
        "batch",
        "batch_poll_max_seconds",
        "batch_poll_seconds",
        "batch_size",
        "batch_timeout_seconds",
        "budget",
        "cache_path",
        "max_concurrent",
        "max_retries",
        "on_partial_batch",
        # The raw mapping may hold execution/credential fields that must not
        # invalidate state; the semantic subset re-enters identity through the
        # inference descriptor's provider_options_identity (issue #71).
        "provider_options",
        "timeout_seconds",
    }
)


def compute_content_hash(path: Path) -> str:
    return _hash_file(path)


def compute_document_id(scope: str, relative_path: str) -> str:
    return hashlib.blake2b(
        f"{scope}:{relative_path}".encode(), digest_size=HASH_DIGEST_SIZE
    ).hexdigest()


# Embed settings that shape execution rather than output. Excluded from
# code_version so tuning throughput never re-embeds a corpus at provider cost.
_EMBED_EXECUTION_FIELDS = frozenset(
    {
        "batch_size",
        "max_retries",
        "flush_every",
        "max_concurrent",
        "overlap_publication",
        # The reprocess guard (issue #530) decides whether a run may start;
        # putting it in the identity would make relaxing it a reprocess.
        "on_code_change",
        "reprocess_limit",
    }
)
_LLM_EXECUTION_FIELDS = frozenset(
    {"max_concurrent", "max_retries", "flush_every", "on_code_change", "reprocess_limit"}
)


def code_version_payload(
    *,
    extraction: ExtractionConfig | None,
    transform: TransformConfig | None,
    ml: MLConfig | None = None,
    chunk: ChunkConfig | None = None,
    embed: EmbedConfig | None = None,
    llm: LLMTransformConfig | None = None,
    search: SearchConfig | None = None,
    eval_config: EvalConfig | RelationEvalConfig | None = None,
    depends_on: list[str] | None = None,
    fields: list[FieldConfig] | None = None,
    effective_extraction: Mapping[str, Any] | None = None,
    effective_transform: Mapping[str, Any] | None = None,
    effective_embedding: Mapping[str, Any] | None = None,
    effective_llm: Mapping[str, Any] | None = None,
    project_dir: Path,
    agent_context: AgentContextConfig | None = None,
    unique_key: str | None = None,
    on_schema_change: str | None = None,
) -> dict[str, Any]:
    """The mapping `code_version` is the digest of (issue #750).

    Split out so the same mapping can be broken into its identity fields: a
    digest alone cannot say which input moved."""
    payload: dict[str, Any] = {
        # flush_every shapes execution (memory/flush cadence), never output
        # content — including it would invalidate every model's incremental
        # state on upgrade. ModelConfig.warehouse_options stays out for the
        # same reason (issue #91): partitioning/clustering shape physical
        # layout, not row content, and applying a layout change needs
        # --full-refresh regardless.
        "extraction": (
            dict(effective_extraction)
            if effective_extraction is not None
            else extraction.model_dump(
                exclude={
                    "flush_every",
                    "publish_every",
                    "on_source_deletion",
                    "source_deletion_limit",
                }
            )
            if extraction
            else None
        ),
        "transform": (
            dict(effective_transform)
            if effective_transform is not None
            else transform.model_dump(exclude={"commit_every"})
            if transform
            else None
        ),
        # artifact.external is boundary policy, not code identity (see
        # flush_every above).
        "ml": ml.model_dump(mode="json", exclude={"artifact": {"external"}})
        if ml
        else None,
        "chunk": chunk.model_dump(exclude={"flush_every"}) if chunk else None,
        # Scoring configuration changes what the metric rows mean, so it
        # invalidates them like any other row-content change (issue #309).
        "eval": eval_config.model_dump() if eval_config else None,
        "embed": (
            dict(effective_embedding)
            if effective_embedding is not None
            else {
                **embed.model_dump(exclude=set(_EMBED_EXECUTION_FIELDS)),
                "identity": EmbeddingIdentity.from_config(embed).to_dict(),
            }
            if embed
            else None
        ),
        # For llm map models the resolved runtime identity (provider
        # implementation, model, prompt, schema, and sampling parameters, folded
        # into config_hash) is the code identity; execution-only tuning like
        # concurrency/retries is excluded, matching how embed folds its identity.
        "llm": (
            dict(effective_llm)
            if effective_llm is not None
            else llm.model_dump(exclude=set(_LLM_EXECUTION_FIELDS))
            if llm
            else None
        ),
        # The descriptor's own notion of what defines the index, plus routing.
        # Publish cadence (`batch_size`, `index_options`, `on_index_change`)
        # and the query-time `vector.refine_factor` (issue #520) and
        # `vector.nprobes` (issue #684) change no published row, so they must
        # not re-key the model: a 3.6M-row corpus
        # was rewritten in full for a `batch_size` change that had to be made
        # to recover from a failing publish (issue #587).
        "search": (
            search_code_identity(search.model_dump(mode="python")) if search else None
        ),
        "agent_context": (
            agent_context.model_dump(mode="json") if agent_context else None
        ),
        "depends_on": depends_on or None,
        "fields": [
            {"name": field.name, "data_type": field.data_type} for field in fields
        ]
        if fields
        else None,
    }
    if transform and transform.module:
        module_file = resolve_module_file(transform.module, project_dir)
        if module_file.exists():
            payload["transform_code_hash"] = _hash_code_file(module_file)
        else:
            payload["transform_code_hash"] = "missing"
        # A built-in stel transform (`stel.text.transforms.*`) has no
        # project-local file, so the hash above is always "missing" — it
        # cannot see which internal implementation the transform selected or
        # that implementation's own version (issue #627 review: bumping
        # `ALIAS_RESOLVER_VERSION` alone left an already-materialized
        # incremental model's rows at the old version indefinitely). A
        # transform that selects between versioned internal implementations
        # by option reports it through this optional hook instead.
        code_version_identity = transform_code_version_identity(
            transform.module, project_dir, transform.options
        )
        if code_version_identity is not None:
            payload["transform_code_version_identity"] = code_version_identity

    if extraction and extraction.post_extract:
        hook = extraction.post_extract
        module_file = resolve_module_file(hook.module, project_dir)
        extraction_identity = payload["extraction"]
        assert isinstance(extraction_identity, dict)
        extraction_identity["post_extract"] = {
            **hook.model_dump(),
            "code_hash": (
                _hash_code_file(module_file) if module_file.is_file() else "missing"
            ),
        }

    if transform and transform.type == "sql" and transform.path:
        # Raw source-SQL content + template contract version drive state
        # selection; the compiled, target-specific SQL is recorded separately in
        # the manifest so DuckDB vs BigQuery spelling never churns code_version.
        # unique_key/on_schema_change are ModelConfig-level (issue #142): scoped
        # to this block only, so other model kinds' incremental state is
        # untouched.
        payload["sql_contract"] = SQL_COMPILER_CONTRACT_VERSION
        if unique_key is not None:
            payload["sql_unique_key"] = unique_key
            payload["sql_on_schema_change"] = on_schema_change
        try:
            sql_file = resolve_within_project(
                transform.path, project_dir, surface="transform.path"
            )
        except ConfigError:
            payload["transform_sql_hash"] = "missing"
        else:
            payload["transform_sql_hash"] = (
                _hash_code_file(sql_file) if sql_file.exists() else "missing"
            )

    return payload


def _digest_payload(payload: Mapping[str, Any]) -> str:
    return hashlib.blake2b(
        canonical_json(payload).encode(), digest_size=HASH_DIGEST_SIZE
    ).hexdigest()


def compute_code_version(**inputs: Any) -> str:
    return _digest_payload(code_version_payload(**inputs))


@dataclass(frozen=True)
class CodeIdentity:
    """A model's `code_version` and the identity fields it was derived from.

    `components` maps a field name to a short digest of its value, one level
    deep so a nested entry such as `extraction.backend_implementation` is named
    on its own. Digests, not values: options and prompts can be sensitive, and
    this is persisted (issue #750)."""

    code_version: str
    components: dict[str, str]


def identity_components(payload: Mapping[str, Any]) -> dict[str, str]:
    components: dict[str, str] = {}
    for key, value in payload.items():
        if value is None:
            continue
        if isinstance(value, Mapping) and value:
            for sub_key, sub_value in value.items():
                components[f"{key}.{sub_key}"] = _component_digest(sub_value)
        else:
            components[key] = _component_digest(value)
    return components


def _component_digest(value: Any) -> str:
    return hashlib.blake2b(
        canonical_json(value).encode(), digest_size=_COMPONENT_DIGEST_SIZE
    ).hexdigest()


def compute_model_code_version(
    model: ModelConfig,
    project: ProjectConfig,
    project_dir: Path,
    *,
    resolved: ResolvedProfile | None = None,
) -> str:
    return compute_model_code_identity(
        model, project, project_dir, resolved=resolved
    ).code_version


def compute_model_code_identity(
    model: ModelConfig,
    project: ProjectConfig,
    project_dir: Path,
    *,
    resolved: ResolvedProfile | None = None,
) -> CodeIdentity:
    payload = _model_code_version_payload(model, project, project_dir, resolved=resolved)
    return CodeIdentity(
        code_version=_digest_payload(payload), components=identity_components(payload)
    )


def _model_code_version_payload(
    model: ModelConfig,
    project: ProjectConfig,
    project_dir: Path,
    *,
    resolved: ResolvedProfile | None = None,
) -> dict[str, Any]:
    effective_extraction: dict[str, Any] | None = None
    require_resolved_vocabularies(project)
    effective_transform: dict[str, Any] | None = None
    resolved_extraction = _resolve_extraction_options(model, project, resolved)
    if resolved_extraction is not None:
        backend_name, canonical_options = resolved_extraction
        semantic_options = (
            {
                key: value
                for key, value in canonical_options.items()
                if key not in _NON_SEMANTIC_EXTRACTION_OPTIONS
            }
            if backend_name == "llm"
            else canonical_options
        )
        backend = get_backend(backend_name)
        # version() is row provenance and release-tagged for backends without
        # a parsing library; hashing it here re-keyed every corpus on every
        # release (issue #363). Code identity comes from the source digests in
        # implementation_identity(); third-party parser upgrades invalidate
        # via parser_identity().
        effective_extraction = {
            "backend": backend_name,
            "backend_parser": backend.parser_identity(),
            "backend_implementation": backend.implementation_identity(),
            "options": semantic_options,
        }
        if backend_name == "llm":
            effective_extraction["inference"] = _inference_descriptor(
                canonical_options
            )
    if model.transform is not None and model.transform.uses_llm:
        # Same exclusion as the non-LLM path below (Codex review). This branch
        # builds the transform payload itself, so without it `commit_every`
        # stayed in the hash for exactly the transforms where a needless
        # reprocess is most expensive — tuning the batch size would re-run
        # every parent through inference.
        effective_transform = model.transform.model_dump(exclude={"commit_every"})
        effective_transform["inference"] = _profile_inference_descriptor(resolved)
        effective_transform["llm_helper_implementation"] = get_backend(
            "llm"
        ).implementation_identity()
        effective_transform["system_prompt_fingerprint"] = (
            _profile_system_prompt_fingerprint(resolved)
        )

    effective_llm: dict[str, Any] | None = None
    if model.llm is not None:
        try:
            effective_llm = resolve_llm_runtime(
                model.llm,
                model.fields,
                resolved,
                project_dir=project_dir,
                model_name=model.name,
            ).identity()
        except LLMMapError:
            # Provider unresolved (e.g. offline docs tooling) — fall back to the
            # raw block so the version still computes deterministically.
            effective_llm = None
    effective_embedding: dict[str, Any] | None = None
    if model.embed is not None:
        embedding_options = resolve_embedding_options(
            model.embed.provider,
            resolved,
        )
        effective_embedding = {
            **model.embed.model_dump(exclude=set(_EMBED_EXECUTION_FIELDS)),
            "identity": EmbeddingIdentity.from_config(
                model.embed,
                profile_options=embedding_options.provider_options,
            ).to_dict(),
        }

    payload = code_version_payload(
        extraction=model.extraction,
        transform=model.transform,
        ml=model.ml,
        chunk=model.chunk,
        eval_config=model.eval,
        embed=model.embed,
        llm=model.llm,
        search=model.search,
        agent_context=model.agent_context,
        depends_on=(
            [parse_ref(dependency) for dependency in model.depends_on]
            if (
                model.chunk is not None
                or model.embed is not None
                or model.llm is not None
                or model.search is not None
            )
            and model.depends_on
            else None
        ),
        fields=model.fields,
        effective_extraction=effective_extraction,
        effective_transform=effective_transform,
        effective_embedding=effective_embedding,
        effective_llm=effective_llm,
        project_dir=project_dir,
        unique_key=model.unique_key,
        on_schema_change=model.on_schema_change,
    )
    # How `extract_relations` orients its rows comes from the project's
    # `relations:`, which no model option carries (issue #775). Without it, a
    # changed `inverse_of` would leave an incremental table's unchanged
    # documents on the old orientation. Absent when the project declares no
    # inverse or symmetric relation, so existing identities do not move.
    if model.transform is not None and model.transform.module == RELATION_TRANSFORM_MODULE:
        orientation = orientation_identity(project.relations)
        if orientation is not None:
            payload["relation_orientation"] = orientation
    return payload


def describe_model_inference(
    model: ModelConfig,
    project: ProjectConfig,
    *,
    resolved: ResolvedProfile | None = None,
) -> dict[str, str] | None:
    """Return the effective, artifact-safe inference implementation descriptor."""
    if model.transform is not None and model.transform.uses_llm:
        return _profile_inference_descriptor(resolved)
    resolved_extraction = _resolve_extraction_options(model, project, resolved)
    if resolved_extraction is None:
        return None
    backend_name, canonical_options = resolved_extraction
    if backend_name != "llm":
        return None
    return _inference_descriptor(canonical_options)


def describe_model_embedding(
    model: ModelConfig,
    *,
    resolved: ResolvedProfile | None = None,
) -> dict[str, str | int] | None:
    if model.embed is None:
        return None
    options = resolve_embedding_options(model.embed.provider, resolved)
    return EmbeddingIdentity.from_config(
        model.embed,
        profile_options=options.provider_options,
    ).to_dict()


def describe_model_llm(
    model: ModelConfig,
    *,
    resolved: ResolvedProfile | None = None,
    project_dir: Path | None = None,
) -> dict[str, str] | None:
    """Artifact-safe resolved-inference descriptor for a native `llm:` model."""
    if model.llm is None:
        return None
    try:
        return resolve_llm_runtime(
            model.llm,
            model.fields,
            resolved,
            project_dir=project_dir,
            model_name=model.name,
        ).identity()
    except LLMMapError:
        return None


def _resolve_extraction_options(
    model: ModelConfig,
    project: ProjectConfig,
    resolved: ResolvedProfile | None,
) -> tuple[str, dict[str, Any]] | None:
    if model.extraction is None:
        return None
    backend_name = model.extraction.backend or project.extraction.default_backend
    options = model.extraction.options
    if backend_name == "llm" and resolved is not None:
        options = resolve_llm_options(options, resolved)
    return backend_name, validate_backend_options(backend_name, options)


def _inference_descriptor(options: Mapping[str, Any]) -> dict[str, str]:
    effective = LLMBackendOptions.model_validate(options)
    return _provider_descriptor(
        effective.provider,
        effective.model,
        base_url=effective.base_url,
        provider_options=effective.provider_options,
    )


def _profile_inference_descriptor(
    resolved: ResolvedProfile | None,
) -> dict[str, str]:
    provider_name = (
        resolved.llm.provider
        if resolved is not None and resolved.llm is not None
        else DEFAULT_LLM_PROVIDER
    )
    model = (
        resolved.llm.model
        if resolved is not None and resolved.llm is not None
        else None
    )
    base_url = (
        resolved.llm.base_url
        if resolved is not None and resolved.llm is not None
        else None
    )
    provider_options = (
        resolved.llm.provider_options
        if resolved is not None and resolved.llm is not None
        else {}
    )
    return _provider_descriptor(
        provider_name, model, base_url=base_url, provider_options=provider_options
    )


def _profile_system_prompt_fingerprint(
    resolved: ResolvedProfile | None,
) -> str:
    system_prompt = (
        resolved.llm.system_prompt
        if resolved is not None and resolved.llm is not None
        else None
    )
    canonical = canonical_json({"system_prompt": system_prompt})
    return hashlib.blake2b(
        canonical.encode(), digest_size=HASH_DIGEST_SIZE
    ).hexdigest()


def _provider_descriptor(
    provider_name: str,
    model: str | None,
    *,
    base_url: str | None = None,
    provider_options: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    if provider_options:
        provider = get_inference_provider(
            provider_name, profile_options=provider_options
        )
    else:
        provider = get_inference_provider(provider_name)
    descriptor = {
        "provider": provider_name,
        "model": resolve_provider_model(provider, model),
        "implementation": provider.implementation_identity(),
    }
    resolved_base_url = provider.resolve_base_url(base_url)
    if resolved_base_url is not None:
        descriptor["endpoint_identity"] = hashlib.blake2b(
            canonical_json({"base_url": resolved_base_url}).encode(),
            digest_size=HASH_DIGEST_SIZE,
        ).hexdigest()
    # Semantic provider_options change provider behavior, so they are part
    # of the transformation's identity; execution and credential fields
    # never reach this fingerprint.
    options_fingerprint = profile_options_fingerprint(
        getattr(provider, "profile_options", None)
    )
    if options_fingerprint is not None:
        descriptor["provider_options_identity"] = options_fingerprint
    return descriptor


def _hash_file(path: Path) -> str:
    h = hashlib.blake2b(digest_size=HASH_DIGEST_SIZE)
    with path.open("rb") as f:
        while chunk := f.read(_HASH_CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest()


def _hash_code_file(path: Path) -> str:
    """Hash a text-like code file with CRLF and lone CR folded to LF.

    A CRLF checkout of a transform, hook or SQL model is the same code as its
    LF copy, so it must not carry a different `code_version` (issue #832).
    Source documents keep `_hash_file`: their bytes are content and may be
    binary.
    """
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.blake2b(data, digest_size=HASH_DIGEST_SIZE).hexdigest()
