"""The group records a share says it used, as the group holds them now (issue
#1068, ADR-0083).

An id resolves when the group's MCP server could serve the record behind it: a
row of the context model behind one of the project's search indexes, whose
document the registry has too, with access resolved on both.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..adapters.base import ReadPredicate, ReadPredicateOperator
from ..agent_context_grain import AgentContextGrain
from ..dag import ProjectDAG
from .evaluate import ResolvedSource, UnresolvedSource

if TYPE_CHECKING:
    from ..adapters.base import WarehouseAdapter
    from ..config.model import ModelConfig
    from ..config.source import SourceConfig

_ACCESS_GROUPS = "access_groups"
_POLICY_COLUMNS = ("is_public", _ACCESS_GROUPS, "tenant_id", "authorization_resolved")


@dataclass(frozen=True)
class ContextIndex:
    """The two relations behind one search index."""

    chunks: str
    registry: str
    # The index's grants bind something besides `access_groups`.
    binds_more_than_groups: bool


def context_indexes(
    sources: list[SourceConfig], models: list[ModelConfig]
) -> tuple[ContextIndex, ...]:
    """Every index the MCP server would serve, found as its catalog finds them."""
    dag = ProjectDAG(sources, models)
    indexes: list[ContextIndex] = []
    for model in models:
        if model.search is None:
            continue
        chunks = _closest(dag, model.name, AgentContextGrain.DOCUMENT_CHUNKS)
        registry = (
            None if chunks is None else _closest(dag, chunks, AgentContextGrain.DOCUMENT_REGISTRY)
        )
        if chunks is None or registry is None:
            continue
        bound = {
            attribute.name
            for attribute in model.search.attributes
            if attribute.filter_role in ("policy", "user_and_policy")
        }
        indexes.append(ContextIndex(chunks, registry, bool(bound - {_ACCESS_GROUPS})))
    return tuple(indexes)


def resolve_sources(
    adapter: WarehouseAdapter, context_ids: tuple[str, ...], indexes: tuple[ContextIndex, ...]
) -> tuple[ResolvedSource | UnresolvedSource, ...]:
    """Every record behind each id. An id in two indexes is held to both."""
    found: list[ResolvedSource | UnresolvedSource] = []
    for index in indexes:
        found.extend(_resolve_in(adapter, context_ids, index))
    missing = set(context_ids) - {source.context_id for source in found}
    return (*found, *(UnresolvedSource(context_id=value) for value in sorted(missing)))


def _resolve_in(
    adapter: WarehouseAdapter, context_ids: tuple[str, ...], index: ContextIndex
) -> list[ResolvedSource | UnresolvedSource]:
    if not (adapter.relation_exists(index.chunks) and adapter.relation_exists(index.registry)):
        return []
    chunks = _rows(
        adapter,
        index.chunks,
        "context_id",
        context_ids,
        ("context_id", "document_id", "document_version_id", *_POLICY_COLUMNS),
    )
    versions = tuple(sorted({str(chunk["document_version_id"]) for chunk in chunks}))
    documents = {
        (row["document_id"], row["document_version_id"]): row
        for row in _rows(
            adapter,
            index.registry,
            "document_version_id",
            versions,
            ("document_id", "document_version_id", *_POLICY_COLUMNS),
        )
    }
    sources: list[ResolvedSource | UnresolvedSource] = []
    for chunk in chunks:
        context_id = str(chunk["context_id"])
        document = documents.get((chunk["document_id"], chunk["document_version_id"]))
        # The server checks a reader against both rows, so both limit a share.
        if document is None:
            sources.append(UnresolvedSource(context_id=context_id))
        else:
            sources.append(_source(context_id, chunk, index))
            sources.append(_source(context_id, document, index))
    return sources


def _source(
    context_id: str, row: Mapping[str, Any], index: ContextIndex
) -> ResolvedSource | UnresolvedSource:
    if row["authorization_resolved"] is not True:
        return UnresolvedSource(context_id=context_id)
    return ResolvedSource(
        context_id=context_id,
        is_public=row["is_public"] is True,
        # A name no share can carry only narrows what is allowed.
        access_groups=tuple(
            group
            for group in row[_ACCESS_GROUPS] or ()
            if isinstance(group, str) and group.isprintable() and group and group == group.strip()
        ),
        restricted_beyond_groups=index.binds_more_than_groups or bool(row["tenant_id"]),
    )


def _rows(
    adapter: WarehouseAdapter,
    relation: str,
    key: str,
    values: tuple[str, ...],
    columns: Sequence[str],
) -> list[dict[str, Any]]:
    if not values:
        return []
    rows: list[dict[str, Any]] = []
    with adapter.table_snapshot(
        relation,
        columns=columns,
        predicate=(ReadPredicate(key, ReadPredicateOperator.IN, values),),
    ) as snapshot:
        for batch in snapshot:
            rows.extend(batch.to_pylist())
    return rows


def _closest(dag: ProjectDAG, start: str, grain: AgentContextGrain) -> str | None:
    """The nearest upstream model with this grain, by name when several tie."""
    seen = {start}
    level = dag.predecessors[start]
    while level:
        matches = sorted(name for name in level if _grain(dag, name) == grain)
        if matches:
            return matches[0]
        seen |= level
        level = {parent for name in level for parent in dag.predecessors[name]} - seen
    return None


def _grain(dag: ProjectDAG, name: str) -> AgentContextGrain | None:
    model = dag.models.get(name)
    return None if model is None or model.agent_context is None else model.agent_context.grain
