from __future__ import annotations

import base64
import contextlib
import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest

from stel.adapters.base import (
    OPERATOR_IDENTITY,
    RETRIEVAL_PUBLISH_STAGE,
    SERVING_LEDGER_TABLE,
    ReadPredicate,
    ReadPredicateOperator,
    WarehouseIdentity,
)
from stel.agent_context import (
    CONTEXT_RECORD_NAME,
    CONTEXT_RECORD_NAMESPACE,
    FreshnessStatus,
    canonical_entity_key,
    context_record_key,
    contract_descriptor,
    make_entity_id,
    project_context_entity_edge,
    project_entity_link,
)
from stel.agent_context_grain import AgentContextGrain
from stel.append_log import QUERY_LOG_SCHEMA, query_fingerprint
from stel.config.sharing import SharingPolicy, parse_sharing_policy
from stel.config.vocabulary import Vocabulary, VocabularyTerm
from stel.manifest import SERVING_MANIFEST_VERSION
from stel.mcp_server.authorization import (
    AuthorizationError,
    ClaimAuthorizationProvider,
    PolicyAttribute,
    Principal,
    StaticPrincipalResolver,
)
from stel.mcp_server.catalog import ArtifactCatalog, ArtifactCatalogError, _group_resources
from stel.mcp_server.contracts import (
    BusinessFilter,
    EntityExpansion,
    EntityScope,
    FilterOperator,
    GetContextLineageRequest,
    GetDocumentRequest,
    GetEntityNeighborsRequest,
    GetSharingPolicyRequest,
    GetSharingPolicyResponse,
    LineageReferenceType,
    ListContextModelsRequest,
    MCPErrorCode,
    SearchContextRequest,
    SearchContextResponse,
)
from stel.mcp_server.grants import WarehouseIdentityResolver
from stel.mcp_server.repository import ContextRepositoryError, ContextRepositoryLimitError
from stel.mcp_server.server import create_mcp_server
from stel.mcp_server.service import (
    ContextSearch,
    ContextServerSettings,
    ContextService,
    OrgPolicyProblem,
    _load_org_policy,
)
from stel.opportunities import parse_log_row
from stel.search import (
    SearchFilter,
    SearchOutcome,
    SearchProvenance,
    SearchRequest,
    SearchResult,
)
from stel.search_groups import group_version
from stel.timing import PhaseTimings
from tests.support_mcp_client import in_process

DOC_ALLOWED = "a" * 32
VERSION_ALLOWED = "b" * 32
CONTEXT_ALLOWED_1 = "c" * 32
CHUNK_ALLOWED_1 = "d" * 32
CONTEXT_ALLOWED_2 = "e" * 32
CHUNK_ALLOWED_2 = "f" * 32
DOC_HIDDEN = "1" * 32
VERSION_HIDDEN = "2" * 32
CONTEXT_HIDDEN = "3" * 32
CHUNK_HIDDEN = "4" * 32
MISSING_ID = "0" * 32

# The serving ledger's `target_identity` for each fixture index, as compilation
# writes it into the descriptor. The MCP catalog reads the index's activation
# record under this key (issue #682), so a row only counts when the scope
# matches -- an orphaned row left by a store that moved must not date the index
# that replaced it.
GOVERNED_SCOPE = "a1" * 16
PUBLIC_SCOPE = "b2" * 16

# When the fixture indexes' live generation was activated. The catalog reports
# this as `last_successful_materialization`; it used to come from
# `run_results.json`, which is the bug (issue #682).
ACTIVATED_AT = datetime(2026, 7, 20, 12, tzinfo=UTC)


class FakeRepository:
    def __init__(
        self,
        rows: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        capture_query_text: bool = False,
    ) -> None:
        self.rows = rows
        self.calls: list[tuple[str, tuple[ReadPredicate, ...]]] = []
        self.identities: list[WarehouseIdentity] = []
        # Query-log rows the service handed us (issue #329), so tests can
        # assert what a served query records without a warehouse.
        self.logged: list[Mapping[str, Any]] = []
        self._capture_query_text = capture_query_text
        self.warm_ups = 0
        self.closes = 0

    def log_query(self, row: Mapping[str, Any]) -> None:
        self.logged.append(row)

    def query_log_captures_text(self) -> bool:
        return self._capture_query_text

    def warm_up(self) -> None:
        self.warm_ups += 1

    def close(self) -> None:
        self.closes += 1

    def read_owned_rows(
        self,
        relation: str,
        *,
        predicates: Sequence[ReadPredicate],
        max_rows: int,
        columns: Sequence[str],
    ) -> tuple[Mapping[str, Any], ...]:
        """stel's own tables, which the model namespace hides (issue #682).

        Records the operator identity the real implementation has no choice
        about, so a test can still assert which reads were the caller's.
        """
        if not columns:
            raise AssertionError("read_owned_rows requires a projection")
        return self.read_rows(
            relation,
            identity=OPERATOR_IDENTITY,
            predicates=predicates,
            max_rows=max_rows,
        )

    def read_rows(
        self,
        relation: str,
        *,
        identity: WarehouseIdentity,
        predicates: Sequence[ReadPredicate],
        max_rows: int,
        columns: Sequence[str] | None = None,
    ) -> tuple[Mapping[str, Any], ...]:
        del columns
        self.calls.append((relation, tuple(predicates)))
        # Which warehouse principal each read ran as (issue #395): the point
        # of the seam is that a governed read and stel's own reads differ.
        self.identities.append(identity)
        selected = tuple(
            row
            for row in self.rows.get(relation, ())
            if all(_matches(row, predicate) for predicate in predicates)
        )
        if len(selected) > max_rows:
            raise AssertionError("fixture exceeded service scan limit")
        return selected

    def read_admitted_rows(
        self,
        relation: str,
        *,
        identity: WarehouseIdentity,
        predicates: Sequence[ReadPredicate],
        max_rows: int,
        admit: Callable[[Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]],
    ) -> tuple[Mapping[str, Any], ...]:
        self.calls.append((relation, tuple(predicates)))
        self.identities.append(identity)
        selected = tuple(
            row
            for row in self.rows.get(relation, ())
            if all(_matches(row, predicate) for predicate in predicates)
        )
        # Whole result as one batch; the real repository admits per batch.
        admitted = tuple(admit(selected))
        if len(admitted) > max_rows:
            raise ContextRepositoryLimitError("too many rows")
        return admitted


class FakeSearch(ContextSearch):
    def __init__(
        self,
        metadata: Mapping[str, Any] | None = None,
        *,
        degraded: bool = False,
        safe_error_code: str | None = None,
    ) -> None:
        self.request: SearchRequest | None = None
        self.policy_filters: tuple[SearchFilter, ...] = ()
        # What `search()` resolved from the model's `returned: true`
        # declaration for the hit (issue #524).
        self.metadata = metadata
        # The query lease's own status, set independently of the hits below
        # so a test can exercise a degraded index that still answers fully
        # (issue #617, ask 3).
        self.degraded = degraded
        self.safe_error_code = safe_error_code

    def execute(
        self,
        request: SearchRequest,
        *,
        policy_filters: Sequence[SearchFilter],
        timings: PhaseTimings | None = None,
    ) -> SearchOutcome:
        self.request = request
        self.policy_filters = tuple(policy_filters)
        if timings is not None:
            # A real query records phases; the double records one, so a row
            # built from it still exercises the `phase_ms` column.
            timings.add("text_search", 0.25)
        return SearchOutcome(
            results=(
                _hit(
                    CONTEXT_ALLOWED_1,
                    DOC_ALLOWED,
                    CHUNK_ALLOWED_1,
                    rank=1,
                    metadata=self.metadata,
                ),
                _hit(
                    CONTEXT_HIDDEN,
                    DOC_HIDDEN,
                    CHUNK_HIDDEN,
                    rank=2,
                    metadata=self.metadata,
                ),
            ),
            degraded=self.degraded,
            safe_error_code=self.safe_error_code,
        )


def _matches(row: Mapping[str, Any], predicate: ReadPredicate) -> bool:
    value = row.get(predicate.column)
    if predicate.operator is ReadPredicateOperator.EQUAL:
        return value == predicate.value
    if predicate.operator is ReadPredicateOperator.IN:
        assert isinstance(predicate.value, tuple)
        return value in predicate.value
    if predicate.operator is ReadPredicateOperator.IS_NULL:
        return value is None
    raise AssertionError(f"unsupported fixture predicate {predicate.operator}")


def _artifact_catalog(
    *,
    with_public_model: bool = False,
    vocabularies: Mapping[str, Vocabulary] | None = None,
    stale_after_seconds: int | None = None,
    class_declarations: list[str | dict[str, str]] | None = None,
    with_edges: bool = True,
) -> ArtifactCatalog:
    registry_id = "model.context_demo.document_registry"
    chunks_id = "model.context_demo.document_chunks"
    links_id = "model.context_demo.context_entity_links"
    edges_id = "model.context_demo.context_entity_edges"
    embed_id = "model.context_demo.context_embeddings"
    search_id = "search_index.context_demo.context_search"
    manifest = {
        "manifest_version": SERVING_MANIFEST_VERSION,
        # The declaration travels in the artifact, not beside it (issue #669):
        # the service reads what `stel compile` wrote, the same way the server
        # does, so these tests exercise the persisted shape.
        "declarations": _declarations_block(vocabularies),
        "target": {"name": "dev", "warehouse": {}},
        "models": [
            _context_model(
                "document_registry",
                registry_id,
                AgentContextGrain.DOCUMENT_REGISTRY,
            ),
            _context_model(
                "document_chunks",
                chunks_id,
                AgentContextGrain.DOCUMENT_CHUNKS,
            ),
            {
                "name": "context_embeddings",
                "unique_id": embed_id,
                "resource_type": "model",
                "output": {
                    "type": "warehouse_relation",
                    "relation": {"name": "context_embeddings"},
                },
            },
            _context_model(
                "context_entity_links",
                links_id,
                AgentContextGrain.CONTEXT_ENTITY_LINKS,
            ),
            {
                "name": "context_search",
                "unique_id": search_id,
                "resource_type": "search_index",
                "description": "Governed economic document context",
                "access": "governed",
                "output": {
                    "type": "serving_resource",
                    "serving_resource": {
                        "store_type": "fake",
                        "id_field": "context_id",
                        "scope_fingerprint": GOVERNED_SCOPE,
                        "stale_after_seconds": stale_after_seconds,
                        "attributes": [
                            {
                                "name": "tenant_id",
                                "data_type": "string",
                                "filter_role": "policy",
                            },
                            {
                                "name": "category",
                                "data_type": "string",
                                "filter_role": "user",
                            },
                            {
                                "name": "classification",
                                "data_type": "string",
                                "filter_role": "policy",
                            },
                        ],
                        "query": {
                            "modes": ["hybrid", "text", "vector"],
                            "consistency": "strong",
                        },
                    },
                },
            },
        ],
        "dag": {
            "execution_order": [
                "source.context_demo.documents",
                registry_id,
                chunks_id,
                embed_id,
                links_id,
                search_id,
            ],
            "edges": [
                ["source.context_demo.documents", registry_id],
                [registry_id, chunks_id],
                [chunks_id, embed_id],
                [chunks_id, links_id],
                [embed_id, search_id],
            ],
        },
    }
    if with_edges:
        manifest["models"].append(
            _context_model(
                "context_entity_edges",
                edges_id,
                AgentContextGrain.CONTEXT_ENTITY_EDGES,
            )
        )
        manifest["dag"]["execution_order"].append(edges_id)
        manifest["dag"]["edges"].append([chunks_id, edges_id])
    if with_public_model:
        public_id = "search_index.context_demo.public_search"
        manifest["models"].append(
            {
                "name": "public_search",
                "unique_id": public_id,
                "resource_type": "search_index",
                "description": "Public economic document context",
                "access": "public",
                "output": {
                    "type": "serving_resource",
                    "serving_resource": {
                        "store_type": "fake",
                        "id_field": "context_id",
                        "scope_fingerprint": PUBLIC_SCOPE,
                        "attributes": [],
                        "query": {
                            "modes": ["hybrid", "text", "vector"],
                            "consistency": "strong",
                        },
                    },
                },
            }
        )
        manifest["dag"]["execution_order"].append(public_id)
        manifest["dag"]["edges"].append([embed_id, public_id])
    if class_declarations is not None:
        manifest["declarations"]["classes"] = class_declarations
    return ArtifactCatalog.from_payloads(manifest)


def _declarations_block(
    vocabularies: Mapping[str, Vocabulary] | None,
) -> dict[str, Any]:
    declared = dict(vocabularies or {})
    return {
        "classes": sorted(
            {
                term.entity_class
                for vocabulary in declared.values()
                for term in vocabulary.terms
                if term.entity_class is not None
            }
        ),
        "vocabularies": {
            name: vocabulary.model_dump(mode="json", by_alias=True)
            for name, vocabulary in declared.items()
        },
    }


def _context_model(
    name: str,
    unique_id: str,
    grain: AgentContextGrain,
) -> dict[str, Any]:
    return {
        "name": name,
        "unique_id": unique_id,
        "resource_type": "model",
        "agent_context": {
            **contract_descriptor(grain),
            "unique_id": unique_id,
            "relation": {"name": name},
        },
        "output": {
            "type": "warehouse_relation",
            "relation": {"name": name},
        },
    }


def _ledger_row(
    model_name: str,
    target_identity: str,
    *,
    activated_at: datetime | None = ACTIVATED_AT,
    status: str = "ready",
    active_generation: str | None = "g1b2c3d4",
) -> dict[str, Any]:
    """One serving-ledger row, as the coordinator would have written it.

    Only the columns the catalog's read projects. `activated_at=None` is a
    scope that has never activated a generation, or one last activated by a
    release older than the column.
    """
    return {
        "model_name": model_name,
        "stage": RETRIEVAL_PUBLISH_STAGE,
        "target_identity": target_identity,
        "status": status,
        # A row that has a date has a generation to date: the reader refuses
        # to report an age without one (PR #685 review).
        "active_generation": active_generation,
        "activated_epoch": (
            None if activated_at is None else int(activated_at.timestamp())
        ),
    }


def _fixture_rows() -> dict[str, tuple[Mapping[str, Any], ...]]:
    return {
        SERVING_LEDGER_TABLE: (
            _ledger_row("context_search", GOVERNED_SCOPE),
            _ledger_row("public_search", PUBLIC_SCOPE),
        ),
        "document_registry": (
            _registry(DOC_ALLOWED, VERSION_ALLOWED, tenant="research", source_version="v2"),
            _registry(DOC_HIDDEN, VERSION_HIDDEN, tenant="restricted", source_version="v9"),
        ),
        "document_chunks": (
            _chunk(
                DOC_ALLOWED,
                VERSION_ALLOWED,
                CONTEXT_ALLOWED_1,
                CHUNK_ALLOWED_1,
                index=0,
                tenant="research",
                text=(
                    "Consumer prices slowed while inflation remained above target. "
                    "The release also revised the prior month."
                ),
            ),
            _chunk(
                DOC_ALLOWED,
                VERSION_ALLOWED,
                CONTEXT_ALLOWED_2,
                CHUNK_ALLOWED_2,
                index=1,
                tenant="research",
                text="Payroll growth was steady in the latest employment report.",
            ),
            _chunk(
                DOC_HIDDEN,
                VERSION_HIDDEN,
                CONTEXT_HIDDEN,
                CHUNK_HIDDEN,
                index=0,
                tenant="restricted",
                text="This hidden tenant content must never leave the service.",
            ),
        ),
        "context_entity_links": (
            {
                "context_entity_link_id": "8" * 32,
                "context_id": CONTEXT_ALLOWED_1,
                "entity_namespace": "economic_data",
                "entity_name": "series",
                "entity_id": "9" * 32,
                "entity_key": '[["string","CPIAUCSL"]]',
                "dbt_unique_id": "semantic_model.economic_data.series",
                "relationship_type": "applies_to",
                "link_method": "deterministic:v1",
                "confidence": None,
                "recorded_from": datetime(2026, 7, 1, tzinfo=UTC),
                "recorded_to": None,
            },
            {
                "context_entity_link_id": "5" * 32,
                "context_id": CONTEXT_HIDDEN,
                "entity_namespace": "economic_data",
                "entity_name": "confidential_series",
                "entity_id": "6" * 32,
                "entity_key": '[["string","HIDDEN"]]',
                "dbt_unique_id": None,
                "relationship_type": "applies_to",
                "link_method": "deterministic:v1",
                "confidence": None,
                "recorded_from": datetime(2026, 7, 1, tzinfo=UTC),
                "recorded_to": None,
            },
        ),
    }


def _policy(tenant: str) -> dict[str, Any]:
    return {
        "tenant_id": tenant,
        "is_public": False,
        "access_groups": [],
        "classification": "internal",
        "policy_ref": "policy:economic-context",
        "policy_version": "1",
        "authorization_resolved": True,
    }


def _temporal() -> dict[str, Any]:
    observed = datetime(2026, 7, 1, tzinfo=UTC)
    return {
        "validity_known": True,
        "valid_from": datetime(2026, 1, 1, tzinfo=UTC),
        "valid_to": None,
        "recorded_from": observed,
        "recorded_to": None,
        "source_updated_at": observed,
        "source_observed_at": observed,
        "ingested_at": observed,
        "materialized_at": observed,
        "freshness_checked_at": observed,
        # Compared with the real clock, so not a date that will arrive.
        "refresh_due_at": datetime(2100, 1, 1, tzinfo=UTC),
        "stale_after": datetime(2100, 1, 1, tzinfo=UTC),
    }


def _provenance() -> dict[str, Any]:
    return {
        "upstream_unique_id": "source.context_demo.documents",
        "invocation_id": "invocation-2026-07-20",
        "parser_identity": "pdf:v1",
        "transform_identity": "economic-context:v1",
        "prompt_fingerprint": None,
        "schema_fingerprint": "schema-v1",
        "provider_identity": None,
        "model_identity": None,
        "provenance_fingerprint": "7" * 32,
    }


def _registry(
    document_id: str,
    version_id: str,
    *,
    tenant: str,
    source_version: str,
) -> Mapping[str, Any]:
    return {
        "document_id": document_id,
        "document_version_id": version_id,
        "source_system": "fred",
        "source_key": f"release:{document_id}",
        "source_uri": f"https://example.test/releases/{document_id}",
        "source_version": source_version,
        "source_content_hash": "6" * 32,
        **_temporal(),
        **_policy(tenant),
        **_provenance(),
    }


def _chunk(
    document_id: str,
    version_id: str,
    context_id: str,
    chunk_id: str,
    *,
    index: int,
    tenant: str,
    text: str,
) -> Mapping[str, Any]:
    return {
        "document_id": document_id,
        "document_version_id": version_id,
        "context_id": context_id,
        "chunk_id": chunk_id,
        "chunk_index": index,
        "text": text,
        "source_uri": f"https://example.test/releases/{document_id}",
        "citation_page_number": index + 1,
        "citation_section_path": ["Economic releases"],
        "citation_char_start": index * 100,
        "citation_char_end": index * 100 + len(text),
        "citation_speaker": None,
        "citation_start_seconds": None,
        "citation_end_seconds": None,
        "citation_locator": '{"format":"release"}',
        **_temporal(),
        **_policy(tenant),
        **_provenance(),
    }


def _hit(
    context_id: str,
    document_id: str,
    chunk_id: str,
    *,
    rank: int,
    metadata: Mapping[str, Any] | None = None,
) -> SearchResult:
    return SearchResult(
        record_id=context_id,
        document_id=document_id,
        chunk_id=chunk_id,
        rank=rank,
        score=1 / rank,
        raw_score=None,
        raw_score_kind=None,
        text={"text": "retrieval content is not trusted by the MCP boundary"},
        metadata=dict(metadata or {}),
        display={},
        contributing_ranks={"text": rank},
        provenance=SearchProvenance(
            project="context_demo",
            model="context_search",
            unique_id="search_index.context_demo.context_search",
            target="dev",
            store_type="fake",
            logical_collection="context_search",
            physical_collection="context_search__generation",
            generation="g-test",
            upstream="model.context_demo.context_embeddings",
            embedding=None,
        ),
    )


def _service(
    *,
    principal: Principal | None = None,
    settings: ContextServerSettings | None = None,
    repository: FakeRepository | None = None,
    hit_metadata: Mapping[str, Any] | None = None,
    search: FakeSearch | None = None,
    warehouse_identity: WarehouseIdentityResolver | None = None,
    with_public_model: bool = False,
    vocabularies: Mapping[str, Vocabulary] | None = None,
    stale_after_seconds: int | None = None,
    class_declarations: list[str | dict[str, str]] | None = None,
    with_edges: bool = True,
    org_policy: SharingPolicy | OrgPolicyProblem = "missing",
) -> tuple[ContextService, FakeSearch]:
    fake_search = search if search is not None else FakeSearch(hit_metadata)
    service = ContextService(
        catalog=_artifact_catalog(
            with_public_model=with_public_model,
            vocabularies=vocabularies,
            stale_after_seconds=stale_after_seconds,
            class_declarations=class_declarations,
            with_edges=with_edges,
        ),
        repository=repository or FakeRepository(_fixture_rows()),
        context_search=fake_search,
        principal_resolver=StaticPrincipalResolver(
            principal
            if principal is not None
            else Principal(
                "local-user",
                tenant_id="research",
                policy_claims={"classification": "internal"},
            )
        ),
        authorization=ClaimAuthorizationProvider(),
        warehouse_identity=warehouse_identity,
        settings=settings,
        org_policy=org_policy,
    )
    return service, fake_search


def test_context_models_are_artifact_backed_and_principal_scoped() -> None:
    service, _ = _service()
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    assert response.error is None
    assert [model.name for model in response.models] == ["context_search"]
    model = response.models[0]
    assert model.contract == "agent_context/v1"
    assert model.last_successful_materialization == ACTIVATED_AT
    assert model.retrieval.modes == ("hybrid", "text", "vector")
    assert [field.field for field in model.retrieval.filter_fields] == ["category"]
    assert model.entity_types == ("series",)


def _ledger(*rows: Mapping[str, Any]) -> dict[str, tuple[Mapping[str, Any], ...]]:
    """The standard fixture rows with the serving ledger replaced."""
    return _fixture_rows() | {SERVING_LEDGER_TABLE: tuple(rows)}


def test_a_served_index_is_dated_by_its_activation_not_by_a_run_artifact() -> None:
    """The catalog dates an index from the serving ledger (issue #682).

    The fixture carries no `run_results.json` at all, which is the point: the
    timestamp used to come from the latest one, and so went back to null after
    any run whose selection left the index out, or a container start that
    rehydrated the store without running anything. The ledger survives both.

    Declaring no policy leaves the age unjudged rather than unknown: the index
    has materialized, and nothing says that was too long ago.
    """
    # Whole seconds: the ledger column is epoch seconds, so a stamp carries
    # no sub-second part to compare against.
    activated = (datetime.now(UTC) - timedelta(hours=3)).replace(microsecond=0)
    service, _ = _service(
        repository=FakeRepository(
            _ledger(
                _ledger_row("context_search", GOVERNED_SCOPE, activated_at=activated)
            )
        )
    )
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    model = response.models[0]
    assert model.last_successful_materialization == activated
    assert model.freshness == "fresh"


def test_an_index_past_its_declared_freshness_policy_reports_stale() -> None:
    """An index that has stopped publishing must stop looking fresh (#682).

    This is the #617 shape: queries are still served, from a generation that
    went live days ago, because every publish since has failed. The activation
    stamp is what makes that visible -- a failed publish does not move it, so
    the age keeps growing past the policy.
    """
    service, _ = _service(
        stale_after_seconds=int(timedelta(days=1).total_seconds()),
        repository=FakeRepository(
            _ledger(
                _ledger_row(
                    "context_search",
                    GOVERNED_SCOPE,
                    activated_at=datetime.now(UTC) - timedelta(days=5),
                    # Still servable, and that is exactly the problem.
                    status="degraded",
                )
            )
        ),
    )
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    assert response.models[0].freshness == "pipeline_stale"


def test_an_index_inside_its_declared_freshness_policy_is_fresh() -> None:
    """The other side of the same threshold, so a policy that always reported
    stale could not pass the test above."""
    service, _ = _service(
        stale_after_seconds=int(timedelta(days=7).total_seconds()),
        repository=FakeRepository(
            _ledger(
                _ledger_row(
                    "context_search",
                    GOVERNED_SCOPE,
                    activated_at=datetime.now(UTC) - timedelta(days=5),
                )
            )
        ),
    )
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    assert response.models[0].freshness == "fresh"


def test_an_index_with_no_activation_on_record_reports_unknown() -> None:
    """`unknown` keeps one meaning: nothing has ever been activated here
    (issue #682). A ledger row with a null stamp is also a scope last
    published by a release older than the column, which is the same answer."""
    service, _ = _service(
        repository=FakeRepository(
            _ledger(_ledger_row("context_search", GOVERNED_SCOPE, activated_at=None))
        )
    )
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    model = response.models[0]
    assert model.freshness == "unknown"
    assert model.last_successful_materialization is None


def test_an_index_with_no_active_generation_reports_no_materialization() -> None:
    """A date is about a generation (PR #685 review, P1).

    Several paths clear the active pointer -- a fail-closed in-place failure,
    a non-preserving publish claim, recovery with nothing servable -- and each
    now clears the stamp with it. The reader asserts the invariant anyway,
    because trusting the stamp alone means one missed writer reports a
    successful materialization for an index that serves nothing, which is a
    worse answer than `unknown`.
    """
    stranded = _ledger_row("context_search", GOVERNED_SCOPE, status="failed")
    del stranded["active_generation"]
    service, _ = _service(repository=FakeRepository(_ledger(stranded)))
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    model = response.models[0]
    assert model.last_successful_materialization is None
    assert model.freshness == "unknown"


def test_a_ledger_row_under_another_scope_does_not_date_this_index() -> None:
    """The scope, not the model name, identifies the row (issue #682).

    A store that moved leaves a row under the old target identity with the
    same model name. Dating the index from it would report the age of an index
    nobody is serving -- and report it as the age of one they are.
    """
    service, _ = _service(
        repository=FakeRepository(
            _ledger(
                _ledger_row(
                    "context_search",
                    "orphaned-scope-from-a-store-that-moved",
                    activated_at=datetime.now(UTC),
                )
            )
        )
    )
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    assert response.models[0].freshness == "unknown"


def test_a_ledger_that_cannot_be_read_still_lists_the_models() -> None:
    """A missing diagnostic must not become a missing catalog (issue #682).

    Listing the models is the tool's job; saying how old they are is metadata
    on top of it. A ledger this deployment cannot read -- no permission on
    stel's own schema -- degrades to an unknown age.
    """

    class _UnreadableLedger(FakeRepository):
        def read_owned_rows(
            self, relation: str, **kwargs: Any
        ) -> tuple[Mapping[str, Any], ...]:
            raise ContextRepositoryError(f"{relation} could not be read")

    service, _ = _service(repository=_UnreadableLedger(_fixture_rows()))
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    assert response.error is None
    assert [model.name for model in response.models] == ["context_search"]
    assert response.models[0].freshness == "unknown"


def test_entity_types_come_from_the_declaration_without_scanning() -> None:
    """Derived from the declaration, not discovered by scanning (issue #628).

    The scanned answer -- which the test above still pins, because a project
    with no `vocabularies:` keeps it -- reads every entity-link row and then
    every chunk those rows name, and raises past `max_scan_rows`, so a
    descriptor call fails outright on a large corpus. It is also per-caller,
    which makes `entity_types` a way to learn what the corpus holds.

    So this asserts both halves: the value comes from the declaration, and
    the entity-link relation is never read at all. The declared labels are
    deliberately disjoint from the fixture's entity names (`series`), so a
    scan that still ran would show up in the value too.
    """
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(
        repository=repository,
        vocabularies={
            "indicators": Vocabulary(
                terms=[
                    VocabularyTerm(label="Unemployment rate"),
                    VocabularyTerm(label="Headline inflation"),
                ]
            ),
            "institutions": Vocabulary(terms=[VocabularyTerm(label="Federal Reserve")]),
        },
    )
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    assert response.error is None
    assert response.models[0].entity_types == (
        "Federal Reserve",
        "Headline inflation",
        "Unemployment rate",
    )
    assert not [relation for relation, _ in repository.calls if "entity" in relation]


class _TwoAllowedSearch(FakeSearch):
    """Returns both readable chunks, so a scope has something to exclude.

    `FakeSearch` returns one readable hit and one the policy hides, which
    cannot tell "the scope excluded it" from "authorization did". Subclassed
    rather than written fresh so it keeps the same recording attributes every
    other search test asserts against.
    """

    def execute(
        self,
        request: SearchRequest,
        *,
        policy_filters: Sequence[SearchFilter],
        timings: PhaseTimings | None = None,
    ) -> SearchOutcome:
        self.request = request
        self.policy_filters = tuple(policy_filters)
        # Truncated to the requested limit, exactly as `search()` does to
        # its fused ranking. A double that returned everything regardless
        # would hide whether a scoped request retrieves a deeper pool at
        # all (Codex review on #668).
        results = (
            _hit(CONTEXT_ALLOWED_1, DOC_ALLOWED, CHUNK_ALLOWED_1, rank=1),
            _hit(CONTEXT_ALLOWED_2, DOC_ALLOWED, CHUNK_ALLOWED_2, rank=2),
        )
        return SearchOutcome(
            results=results[: request.limit],
            degraded=False,
            safe_error_code=None,
        )


def _declared_link(context_id: str, namespace: str, label: str) -> Mapping[str, Any]:
    """One `context_entity_links` row naming a declared term.

    Built through `project_entity_link`, the documented bridge from
    `link_entities` output into the governed grain, so the row's `entity_key`
    carries the label in exactly the encoding a real project writes. A
    hand-written key would let the scope match a shape that never ships.
    """
    return project_entity_link(
        context_id=context_id,
        entity_namespace=namespace,
        entity_name="institution",
        canonical_id=label,
        relationship_type="applies_to",
        link_method="deterministic:v1",
        recorded_from=datetime(2026, 7, 1, tzinfo=UTC),
    )


def _scope_vocabularies() -> dict[str, Vocabulary]:
    """Two vocabularies; one carries a two-level hierarchy under one class."""
    return {
        "institutions": Vocabulary(
            terms=[
                VocabularyTerm(label="Central bank", entity_class="institution"),
                VocabularyTerm(
                    label="Federal Reserve",
                    broader="Central bank",
                    entity_class="institution",
                ),
                VocabularyTerm(
                    label="Bank of England",
                    broader="Central bank",
                    entity_class="institution",
                ),
            ]
        ),
        "indicators": Vocabulary(
            terms=[VocabularyTerm(label="Headline inflation", entity_class="indicator")]
        ),
    }


def _scope_rows(*, namespace: str = "institutions") -> dict[str, Any]:
    """The shared fixture with declared entity links on both readable chunks.

    `CONTEXT_ALLOWED_1` is linked to the narrower term and `CONTEXT_ALLOWED_2`
    to its parent, so a term scope and its expansion reach *different* chunks
    and a test can tell which one answered.
    """
    return dict(_fixture_rows()) | {
        "context_entity_links": (
            _declared_link(CONTEXT_ALLOWED_1, namespace, "Federal Reserve"),
            _declared_link(CONTEXT_ALLOWED_2, namespace, "Central bank"),
        )
    }


def _scoped_service(
    *,
    rows: Mapping[str, Any] | None = None,
    declared: bool = True,
    settings: ContextServerSettings | None = None,
) -> tuple[ContextService, FakeSearch]:
    return _service(
        repository=FakeRepository(rows if rows is not None else _scope_rows()),
        search=_TwoAllowedSearch(),
        vocabularies=_scope_vocabularies() if declared else None,
        settings=settings,
    )


def _scoped_search(
    service: ContextService, scope: EntityScope | None, *, limit: int = 10
) -> SearchContextResponse:
    return service.search_context(
        SearchContextRequest(
            model="context_search",
            query="rates",
            mode="text",
            limit=limit,
            entity_scope=scope,
        )
    )


def test_parent_class_scope_includes_subclasses_but_not_unrelated_classes() -> None:
    """#738: use the compiled ancestry when resolving a class scope."""
    service, _ = _service(
        repository=FakeRepository(_scope_rows()),
        search=_TwoAllowedSearch(),
        vocabularies=_scope_vocabularies(),
        class_declarations=[
            "entity", "indicator",
            {"name": "institution", "subclass_of": "organization"},
            {"name": "organization", "subclass_of": "entity"},
        ],
    )
    try:
        response = _scoped_search(service, EntityScope(entity_class="entity"))
    finally:
        service.close()
    assert response.error is None
    assert len(response.results) == 2
    assert response.entity_scope_applied is not None
    assert response.entity_scope_applied.accepted_terms == (
        "Bank of England", "Central bank", "Federal Reserve"
    )


def test_a_class_scope_keeps_only_the_chunks_that_class_names() -> None:
    """A class scope filters both ways, and says what it resolved to (#628).

    Both directions, because a filter broken one way passes the other: a
    scope that matched everything would satisfy the `institution` assertion
    alone, and one that matched nothing would satisfy the `indicator` one.
    """
    service, _ = _scoped_service()
    try:
        institutions = _scoped_search(service, EntityScope(entity_class="institution"))
        indicators = _scoped_search(service, EntityScope(entity_class="indicator"))
    finally:
        service.close()

    assert institutions.error is None
    assert len(institutions.results) == 2
    applied = institutions.entity_scope_applied
    assert applied is not None
    assert applied.requested_class == "institution"
    assert applied.requested_term is None
    assert applied.accepted_terms == (
        "Bank of England",
        "Central bank",
        "Federal Reserve",
    )
    assert applied.expanded_terms == ()
    assert applied.results_excluded == 0
    assert [term.relation for result in institutions.results for term in result.matched_terms] == [
        "class_member",
        "class_member",
    ]

    # The declaration holds `Headline inflation` under `indicator`, which no
    # fixture chunk links to -- so the scope is valid and excludes everything.
    assert indicators.results == ()
    assert indicators.entity_scope_applied is not None
    assert indicators.entity_scope_applied.results_excluded == 2


def test_narrower_expansion_is_opt_in_and_names_the_term_that_matched() -> None:
    """The issue's central requirement: expansion is never silent (#628).

    Without `expand`, a scope on `Central bank` reaches only the chunk linked
    to that exact term. With it, the chunk linked to `Federal Reserve` is
    reached too -- and says so, both per result and in the applied scope, so
    an agent never has to infer that the hierarchy was walked.
    """
    service, _ = _scoped_service()
    try:
        exact = _scoped_search(service, EntityScope(term="Central bank"))
        expanded = _scoped_search(
            service,
            EntityScope(term="Central bank", expand=EntityExpansion.NARROWER),
        )
    finally:
        service.close()

    assert [result.context_id for result in exact.results] == [CONTEXT_ALLOWED_2]
    assert [term.relation for term in exact.results[0].matched_terms] == ["exact"]
    assert exact.entity_scope_applied is not None
    assert exact.entity_scope_applied.expanded_terms == ()
    assert exact.entity_scope_applied.results_excluded == 1

    assert [result.context_id for result in expanded.results] == [
        CONTEXT_ALLOWED_1,
        CONTEXT_ALLOWED_2,
    ]
    reached = expanded.results[0].matched_terms
    assert [(term.label, term.relation, term.requested) for term in reached] == [
        ("Federal Reserve", "narrower", "Central bank")
    ]
    applied = expanded.entity_scope_applied
    assert applied is not None
    assert applied.requested_term == "Central bank"
    assert applied.expand is EntityExpansion.NARROWER
    assert applied.expanded_terms == ("Bank of England", "Federal Reserve")
    assert applied.results_excluded == 0


def test_broader_expansion_reaches_the_parent_term() -> None:
    """The other direction the issue names, and it is not symmetric (#628).

    `broader` walks the chain the declaration authored, so a scope on
    `Federal Reserve` also reaches the chunk linked only to `Central bank`.
    The sibling `Bank of England` is never reached: it is neither the term
    nor above it.
    """
    service, _ = _scoped_service()
    try:
        response = _scoped_search(
            service,
            EntityScope(term="Federal Reserve", expand=EntityExpansion.BROADER),
        )
    finally:
        service.close()

    assert [result.context_id for result in response.results] == [
        CONTEXT_ALLOWED_1,
        CONTEXT_ALLOWED_2,
    ]
    assert [term.relation for term in response.results[0].matched_terms] == ["exact"]
    parent = response.results[1].matched_terms
    assert [(term.label, term.relation) for term in parent] == [
        ("Central bank", "broader")
    ]
    applied = response.entity_scope_applied
    assert applied is not None
    assert applied.expanded_terms == ("Central bank",)


def test_an_unscoped_search_reports_no_scope_at_all() -> None:
    """The scope report is absent unless asked for (#628).

    Both fields are additive to `mcp_context/v2` under ADR-0008's precedent,
    which only holds if an unscoped caller sees exactly the response it saw
    before.
    """
    service, _ = _scoped_service()
    try:
        response = _scoped_search(service, None)
    finally:
        service.close()

    assert len(response.results) == 2
    assert response.entity_scope_applied is None
    assert all(result.matched_terms == () for result in response.results)


@pytest.mark.parametrize(
    ("scope", "expected"),
    [
        (EntityScope(entity_class="central_bank"), "Declared classes"),
        (EntityScope(term="Bundesbank"), "not a declared vocabulary term"),
    ],
    ids=["undeclared-class", "undeclared-term"],
)
def test_a_scope_naming_something_undeclared_is_refused(
    scope: EntityScope, expected: str
) -> None:
    """Refused, not silently empty (#628).

    An undeclared class and an empty result are different answers, and an
    agent that cannot tell them apart will conclude the corpus is empty when
    it actually mistyped a class name. Both branches are covered because they
    look up different things and fail independently.
    """
    service, _ = _scoped_service()
    try:
        response = _scoped_search(service, scope)
    finally:
        service.close()

    assert response.results == ()
    assert response.error is not None
    assert response.error.code is MCPErrorCode.INVALID_REQUEST
    assert expected in response.error.message


def test_a_scope_against_a_project_with_no_declaration_is_refused() -> None:
    """`entity_scope` needs a declaration to mean anything (#628).

    Distinct from an undeclared class: nothing is declared, so the capability
    itself is absent rather than the request being wrong.
    """
    service, _ = _scoped_service(declared=False)
    try:
        response = _scoped_search(service, EntityScope(entity_class="institution"))
    finally:
        service.close()

    assert response.error is not None
    assert response.error.code is MCPErrorCode.CAPABILITY_UNAVAILABLE
    assert "declare `vocabularies:`" in response.error.message


def test_a_link_outside_the_declaration_cannot_satisfy_a_class_scope() -> None:
    """The declaration boundary, which is a correctness property (#628).

    A fuzzy or hand-maintained resolver writes `entity_namespace` too, and it
    is not a declaration. Matching on the label alone would let those rows
    answer a scope that names a declared class, so the namespace has to name
    a declared vocabulary -- the same rule `declared_terms` states and the
    concept cloud follows. The labels here are the declared ones, so a match
    on label alone would return both chunks.
    """
    service, _ = _scoped_service(rows=_scope_rows(namespace="fuzzy_kb"))
    try:
        response = _scoped_search(service, EntityScope(entity_class="institution"))
    finally:
        service.close()

    assert response.error is None
    assert response.results == ()
    assert response.entity_scope_applied is not None
    assert response.entity_scope_applied.results_excluded == 2


def test_expanding_a_class_scope_is_refused_at_the_contract() -> None:
    """A class is already a set of terms (#628).

    Expanding one would mean walking every member's hierarchy -- a much
    larger request than the issue asks for. Refused rather than ignored, so a
    caller is never handed something other than what it asked for.
    """
    with pytest.raises(ValueError, match="expand applies to a term scope"):
        EntityScope(entity_class="institution", expand=EntityExpansion.NARROWER)

    with pytest.raises(ValueError, match="exactly one of class or term"):
        EntityScope(entity_class="institution", term="Central bank")


def test_limit_counts_scoped_results_and_is_not_an_exclusion() -> None:
    """`limit` applies after the scope, and does not inflate the count (#628).

    The scope filters before the limit slice, so `limit` counts results that
    satisfy it rather than retrieval hits that may not. `results_excluded`
    reports what the *scope* dropped and nothing else -- counting the limit's
    truncation there would tell a caller to widen `candidate_limit` when the
    answer was simply capped.
    """
    service, _ = _scoped_service()
    try:
        response = _scoped_search(
            service, EntityScope(entity_class="institution"), limit=1
        )
    finally:
        service.close()

    assert len(response.results) == 1
    assert response.entity_scope_applied is not None
    assert response.entity_scope_applied.results_excluded == 0


def test_a_scoped_request_retrieves_a_pool_deeper_than_its_limit() -> None:
    """Otherwise the scope could only ever filter `limit` hits (#668 review).

    `search()` truncates its fused ranking to the limit it is given, so a
    scope applied afterwards would see exactly `limit` hits and no more --
    `candidate_limit` could not deepen it, and the documented advice to raise
    it would be false.

    The qualifying chunk here is the *second* hit and `limit` is 1, so a
    request that retrieved only `limit` would hand the scope one
    non-qualifying hit and return nothing.
    """
    service, search = _scoped_service()
    try:
        response = _scoped_search(service, EntityScope(term="Central bank"), limit=1)
    finally:
        service.close()

    assert response.error is None
    assert [result.context_id for result in response.results] == [CONTEXT_ALLOWED_2]
    assert search.request is not None
    assert search.request.limit > 1


class _RankedSearch(FakeSearch):
    """Returns `hits`, best first, with `held_back` beside them as `search()` does."""

    def __init__(
        self, hits: Sequence[SearchResult], held_back: Sequence[SearchResult] = ()
    ) -> None:
        super().__init__()
        self.hits, self.held_back = tuple(hits), tuple(held_back)

    def execute(
        self,
        request: SearchRequest,
        *,
        policy_filters: Sequence[SearchFilter],
        timings: PhaseTimings | None = None,
    ) -> SearchOutcome:
        self.request = request
        return SearchOutcome(self.hits[: request.limit], False, None, held_back=self.held_back)


def _numbered_chunks(
    *tenants: str, document_id: str = DOC_ALLOWED, version_id: str = VERSION_ALLOWED,
    first: int = 0,
) -> tuple[tuple[Mapping[str, Any], ...], tuple[SearchResult, ...]]:
    """One document's chunks, a tenant each, as warehouse rows and as hits."""
    ids = [f"{0xABC000 + first + number:032x}" for number in range(len(tenants))]
    rows = tuple(
        _chunk(
            document_id, version_id, chunk_id, chunk_id, index=index, tenant=tenant, text="text"
        )
        for index, (chunk_id, tenant) in enumerate(zip(ids, tenants, strict=True))
    )
    hits = tuple(
        _hit(chunk_id, document_id, chunk_id, rank=rank) for rank, chunk_id in enumerate(ids, 1)
    )
    return rows, hits


def test_more_chunks_matched_counts_only_what_the_caller_may_read() -> None:
    """Five more matched; two of them belong to another tenant, and one is in
    the index and no longer in the warehouse (#1156)."""
    rows, hits = _numbered_chunks(
        "research", "research", "restricted", "research", "restricted", "research"
    )
    repository = FakeRepository(_fixture_rows() | {"document_chunks": rows[:-1]})
    service, _ = _service(
        repository=repository, search=_RankedSearch(hits[:1], held_back=hits[1:])
    )
    request = SearchContextRequest(model="context_search", query="q", mode="text", limit=1)
    try:
        response = service.search_context(request)
    finally:
        service.close()

    assert response.error is None
    assert [(hit.chunk_id, hit.more_chunks_matched) for hit in response.results] == [
        (hits[0].chunk_id, 2)
    ]


@pytest.mark.parametrize(
    "settings",
    [ContextServerSettings(max_candidates=2), ContextServerSettings(max_scan_rows=2)],
)
def test_counting_reads_no_more_than_the_servers_ceilings(
    settings: ContextServerSettings,
) -> None:
    """A lower count, and not the scan-limit error a search never had before."""
    rows, hits = _numbered_chunks(*["research"] * 5)
    service, _ = _service(
        repository=FakeRepository(_fixture_rows() | {"document_chunks": rows}),
        search=_RankedSearch(hits[:1], held_back=hits[1:]),
        settings=settings,
    )
    try:
        response = service.search_context(
            SearchContextRequest(model="context_search", query="q", limit=1)
        )
    finally:
        service.close()

    assert response.error is None
    assert response.results[0].more_chunks_matched == 1


def _two_scoped_documents() -> tuple[ContextService, tuple[str, ...]]:
    """Ranked a1 a2 a3 b1, where the scope leaves out a1."""
    other, other_version = "e" * 32, "f" * 32
    rows_a, hits_a = _numbered_chunks(*["research"] * 3)
    rows_b, hits_b = _numbered_chunks(
        "research", document_id=other, version_id=other_version, first=8
    )
    ids = tuple(hit.record_id for hit in (*hits_a, *hits_b))
    fixture = _fixture_rows()
    rows = fixture | {
        "document_registry": (
            *fixture["document_registry"],
            _registry(other, other_version, tenant="research", source_version="v1"),
        ),
        "document_chunks": (*rows_a, *rows_b),
        "context_entity_links": tuple(
            _declared_link(context_id, "institutions", "Central bank") for context_id in ids[1:]
        ),
    }
    hits = [replace(hit, rank=rank) for rank, hit in enumerate((*hits_a, *hits_b), 1)]
    service, _ = _service(
        repository=FakeRepository(rows),
        search=_RankedSearch(hits),
        vocabularies=_scope_vocabularies(),
    )
    return service, ids


def test_a_scoped_search_takes_turns_and_caps_after_the_scope() -> None:
    """The scope left out the first document's best chunk, so its second one
    leads, and the chunk that was left out is not counted (#1156)."""
    service, (_, a2, a3, b1) = _two_scoped_documents()

    def found(**fields: Any) -> list[tuple[str, int, int | None]]:
        request = SearchContextRequest(
            model="context_search",
            query="rates",
            mode="text",
            entity_scope=EntityScope(term="Central bank"),
        )
        response = service.search_context(request.model_copy(update=fields))
        assert response.error is None
        return [(hit.context_id, hit.rank, hit.more_chunks_matched) for hit in response.results]

    try:
        assert found() == [(a2, 1, 0), (b1, 2, 0), (a3, 3, 0)]
        assert found(max_chunks_per_document=1) == [(a2, 1, 1), (b1, 2, 0)]
        # Not capped by the search: its best chunk may be one the scope leaves out.
        asked = cast(FakeSearch, service._search).request
        assert asked is not None and asked.max_chunks_per_document is None
        assert found(group_by="chunk") == [(a2, 2, 0), (a3, 3, 0), (b1, 4, 0)]
        # Hybrid's order is its documents' fused scores, and stays.
        assert found(mode="hybrid") == [(a2, 2, 0), (a3, 3, 0), (b1, 4, 0)]
    finally:
        service.close()


def test_grouping_arguments_reach_the_search_and_a_hybrid_chunk_order_is_refused() -> None:
    service, search = _service()
    try:
        service.search_context(
            SearchContextRequest(
                model="context_search", query="q", mode="text",
                max_chunks_per_document=3, group_by="chunk",
            )
        )
        assert search.request is not None
        assert search.request.max_chunks_per_document == 3
        assert search.request.group_by == "chunk"
        search.request = None
        refused = service.search_context(
            SearchContextRequest(model="context_search", query="q", group_by="chunk")
        )
    finally:
        service.close()

    assert refused.error is not None
    assert refused.error.code is MCPErrorCode.INVALID_REQUEST
    assert "hybrid search always ranks documents" in refused.error.message
    assert search.request is None


@pytest.mark.parametrize("scoped", [False, True])
def test_an_index_without_document_ids_has_no_count_and_refuses_a_scoped_cap(
    scoped: bool,
) -> None:
    hit = replace(_hit(CONTEXT_ALLOWED_1, DOC_ALLOWED, CHUNK_ALLOWED_1, rank=1), document_id=None)
    service, _ = _service(
        repository=FakeRepository(_scope_rows()),
        search=_RankedSearch([hit]),
        vocabularies=_scope_vocabularies(),
    )
    scope = EntityScope(entity_class="institution") if scoped else None
    request = SearchContextRequest(
        model="context_search", query="q", mode="text", entity_scope=scope
    )
    try:
        plain = service.search_context(request)
        capped = service.search_context(request.model_copy(update={"max_chunks_per_document": 1}))
    finally:
        service.close()

    assert [item.more_chunks_matched for item in plain.results] == [None]
    if scoped:  # unscoped, `search()` itself refuses it
        assert capped.error is not None and "no document_id_field" in capped.error.message


def test_a_caller_can_deepen_the_scoped_pool_with_candidate_limit() -> None:
    """The documented lever has to actually move the pool (#668 review).

    `results_excluded` tells a caller to raise `candidate_limit` when a scope
    returns little; that advice is only true if the value reaches retrieval.
    """
    service, search = _scoped_service()
    try:
        service.search_context(
            SearchContextRequest(
                model="context_search",
                query="rates",
                mode="text",
                limit=2,
                candidate_limit=200,
                entity_scope=EntityScope(entity_class="institution"),
            )
        )
    finally:
        service.close()

    assert search.request is not None
    assert search.request.limit == 200


def test_scope_membership_is_judged_on_every_link_not_the_bounded_list() -> None:
    """The response's entity list is capped; qualification is not (#668 review).

    `max_entities_per_context` truncates what a result carries. Judging a
    scope against that truncated list would exclude a chunk whose qualifying
    term fell past the cap -- and since row order is not guaranteed, exclude
    it only sometimes. Here the cap is 1 and the declared term is the *second*
    link on the chunk.
    """
    rows = dict(_fixture_rows()) | {
        "context_entity_links": (
            _declared_link(CONTEXT_ALLOWED_2, "institutions", "Headline inflation"),
            _declared_link(CONTEXT_ALLOWED_2, "institutions", "Central bank"),
        )
    }
    service, _ = _scoped_service(
        rows=rows,
        settings=ContextServerSettings(max_entities_per_context=1),
    )
    try:
        response = _scoped_search(service, EntityScope(term="Central bank"))
    finally:
        service.close()

    assert response.error is None
    assert [result.context_id for result in response.results] == [CONTEXT_ALLOWED_2]
    # The bounded list the response carries is still capped at one entity --
    # the fix must not widen what a caller receives.
    assert len(response.results[0].entities) == 1


def test_max_entities_cannot_change_what_a_scope_matches() -> None:
    """#1154: the caller's cap is presentation too, down to none at all."""
    results: list[Any] = []
    for max_entities in (None, 0):
        service, _ = _scoped_service()
        try:
            response = service.search_context(
                SearchContextRequest(
                    model="context_search",
                    query="rates",
                    mode="text",
                    entity_scope=EntityScope(term="Federal Reserve"),
                    max_entities=max_entities,
                )
            )
        finally:
            service.close()
        assert response.error is None
        results.append(response)

    whole, bare = results
    assert whole.results
    assert [hit.entities for hit in bare.results] == [()] * len(whole.results)
    assert [(h.context_id, h.matched_terms) for h in bare.results] == [
        (h.context_id, h.matched_terms) for h in whole.results
    ]
    assert bare.entity_scope_applied == whole.entity_scope_applied


def test_an_undeclared_scope_is_refused_before_retrieval_runs() -> None:
    """No embedding call, no warehouse read, for a request that cannot work.

    Resolution used to happen after `_search.execute` and after the chunk,
    registry and entity-link reads, so an undeclared class spent remote work
    before being refused -- and if retrieval failed first the caller got that
    operational error instead of the deterministic refusal (#668 review).
    """
    repository = FakeRepository(_scope_rows())
    service, search = _service(
        repository=repository,
        search=_TwoAllowedSearch(),
        vocabularies=_scope_vocabularies(),
    )
    try:
        response = _scoped_search(service, EntityScope(entity_class="central_bank"))
    finally:
        service.close()

    assert response.error is not None
    assert response.error.code is MCPErrorCode.INVALID_REQUEST
    assert search.request is None
    assert repository.calls == []


def test_missing_principal_fails_closed_before_discovery() -> None:
    service = ContextService(
        catalog=_artifact_catalog(),
        repository=FakeRepository(_fixture_rows()),
        context_search=FakeSearch(),
        principal_resolver=StaticPrincipalResolver(None),
        authorization=ClaimAuthorizationProvider(),
    )
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    assert response.models == ()
    assert response.error is not None
    assert response.error.code is MCPErrorCode.MISSING_PRINCIPAL


def test_shared_group_cannot_cross_a_tenant_boundary() -> None:
    provider = ClaimAuthorizationProvider()
    row = {
        **_policy("restricted"),
        "access_groups": ["shared-reviewers"],
    }

    assert provider.can_read(
        Principal(
            "local-user",
            tenant_id="research",
            access_groups=("shared-reviewers",),
        ),
        row,
    ) is False


def test_declared_policy_attributes_are_required_on_each_row() -> None:
    provider = ClaimAuthorizationProvider()
    row = {**_policy("research"), "classification": None}

    assert provider.can_read(
        Principal(
            "local-user",
            tenant_id="research",
            policy_claims={"classification": "internal"},
        ),
        row,
        attributes=(PolicyAttribute("classification", "string"),),
    ) is False


def test_request_rate_limit_returns_a_retryable_busy_error() -> None:
    service, _ = _service(
        settings=ContextServerSettings(max_requests_per_minute=1)
    )
    try:
        first = service.list_context_models(ListContextModelsRequest())
        second = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    assert first.error is None
    assert second.error is not None
    assert second.error.code is MCPErrorCode.BUSY
    assert second.error.retryable is True


def test_search_uses_server_policy_and_rechecks_returned_rows() -> None:
    service, fake_search = _service(
        settings=ContextServerSettings(max_snippet_bytes=64)
    )
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search",
                query="inflation and employment",
                mode="text",
            )
        )
    finally:
        service.close()

    assert response.error is None
    assert len(response.results) == 1
    result = response.results[0]
    assert result.context_id == CONTEXT_ALLOWED_1
    assert result.document_version_id == VERSION_ALLOWED
    assert result.source_version == "v2"
    assert result.snippet_truncated is True
    assert result.entities[0].name == "series"
    assert result.citation.page_number == 1
    assert (result.interval, result.freshness, result.lineage) == (None, None, None)
    assert response.detail == "lean"
    assert fake_search.policy_filters[0].field == "tenant_id"
    assert fake_search.policy_filters[0].value == "research"
    assert fake_search.request is not None
    assert fake_search.request.filters == ()


def test_policy_scope_is_not_a_tool_argument_or_business_filter() -> None:
    assert "tenant_id" not in SearchContextRequest.model_fields
    assert "access_groups" not in SearchContextRequest.model_fields
    assert "policy_filters" not in SearchContextRequest.model_fields

    service, _ = _service()
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search",
                query="inflation",
                mode="text",
                filters=(
                    BusinessFilter(
                        field="tenant_id",
                        operator=FilterOperator.EQUAL,
                        value="restricted",
                    ),
                ),
            )
        )
    finally:
        service.close()

    assert response.results == ()
    assert response.error is not None
    assert response.error.code is MCPErrorCode.CAPABILITY_UNAVAILABLE


def test_document_fetch_rechecks_permissions_and_paginates() -> None:
    service, _ = _service()
    try:
        first = service.get_document(
            GetDocumentRequest(
                model="context_search",
                document_id=DOC_ALLOWED,
                document_version_id=VERSION_ALLOWED,
                limit=1,
            )
        )
        assert first.error is None
        assert [chunk.context_id for chunk in first.chunks] == [CONTEXT_ALLOWED_1]
        assert first.next_cursor is not None
        second = service.get_document(
            GetDocumentRequest(
                model="context_search",
                document_id=DOC_ALLOWED,
                document_version_id=VERSION_ALLOWED,
                limit=1,
                cursor=first.next_cursor,
            )
        )
        hidden = service.get_document(
            GetDocumentRequest(
                model="context_search",
                document_id=DOC_HIDDEN,
                document_version_id=VERSION_HIDDEN,
            )
        )
        absent = service.get_document(
            GetDocumentRequest(
                model="context_search",
                document_id=MISSING_ID,
                document_version_id=MISSING_ID,
            )
        )
    finally:
        service.close()

    assert second.error is None
    assert [chunk.context_id for chunk in second.chunks] == [CONTEXT_ALLOWED_2]
    assert second.next_cursor is None
    assert hidden.error is not None and absent.error is not None
    assert hidden.error == absent.error
    assert hidden.error.code is MCPErrorCode.NOT_FOUND_OR_DENIED


def test_document_cursor_past_the_last_chunk_returns_an_empty_page() -> None:
    cursor_payload = {
        "kind": "document",
        "model": "context_search",
        "document_id": DOC_ALLOWED,
        "document_version_id": VERSION_ALLOWED,
        "after": [999, "f" * 32],
    }
    cursor = base64.urlsafe_b64encode(
        json.dumps(cursor_payload, sort_keys=True, separators=(",", ":")).encode()
    ).decode().rstrip("=")
    service, _ = _service()
    try:
        empty = service.get_document(
            GetDocumentRequest(
                model="context_search",
                document_id=DOC_ALLOWED,
                document_version_id=VERSION_ALLOWED,
                limit=1,
                cursor=cursor,
            )
        )
    finally:
        service.close()

    assert empty.error is None
    assert empty.chunks == ()
    assert empty.next_cursor is None
    assert empty.lineage is not None


def test_full_detail_carries_provenance_and_lean_does_not() -> None:
    """Issue #812: the three blocks are present exactly when asked for."""
    service, _ = _service()
    try:
        lean = service.search_context(
            SearchContextRequest(model="context_search", query="inflation", mode="text")
        )
        full = service.search_context(
            SearchContextRequest(
                model="context_search", query="inflation", mode="text", detail="full"
            )
        )
    finally:
        service.close()

    assert (lean.detail, full.detail) == ("lean", "full")
    (lean_hit,) = lean.results
    (full_hit,) = full.results
    assert lean_hit.lineage is None and lean_hit.interval is None
    assert full_hit.lineage is not None and full_hit.interval is not None
    assert full_hit.lineage.search_index_unique_id == "search_index.context_demo.context_search"
    assert full_hit.freshness is not None
    # Everything else is identical, so lean drops the blocks and nothing more.
    dropped = {"interval", "freshness", "lineage"}
    assert lean_hit.model_dump(exclude=dropped) == full_hit.model_dump(exclude=dropped)


def test_lineage_is_authorized_and_uses_safe_artifact_identities() -> None:
    service, _ = _service()
    try:
        response = service.get_context_lineage(
            GetContextLineageRequest(
                model="context_search",
                reference_type=LineageReferenceType.CONTEXT,
                reference_id=CONTEXT_ALLOWED_1,
            )
        )
        hidden = service.get_context_lineage(
            GetContextLineageRequest(
                model="context_search",
                reference_type=LineageReferenceType.CONTEXT,
                reference_id=CONTEXT_HIDDEN,
            )
        )
    finally:
        service.close()

    assert response.error is None and response.record is not None
    assert response.record.source.source_system == "fred"
    assert response.record.lineage.resources == (
        "source.context_demo.documents",
        "model.context_demo.document_registry",
        "model.context_demo.document_chunks",
        "model.context_demo.context_embeddings",
        "search_index.context_demo.context_search",
    )
    assert hidden.record is None
    assert hidden.error is not None
    assert hidden.error.code is MCPErrorCode.NOT_FOUND_OR_DENIED


@pytest.mark.anyio
async def test_mcp_protocol_discovers_exactly_six_read_only_tools() -> None:
    from mcp import Client

    
    service, _ = _service()
    app = create_mcp_server(service)
    try:
        async with Client(
            in_process(app),
            raise_exceptions=True,
        ) as session:
            tools = await session.list_tools()
            assert {tool.name for tool in tools.tools} == {
                "list_context_models",
                "search_context",
                "get_document",
                "get_context_lineage",
                "get_entity_neighbors",
                "get_sharing_policy",
            }
            search_tool = next(
                tool for tool in tools.tools if tool.name == "search_context"
            )
            input_properties = search_tool.input_schema["properties"]
            assert "tenant_id" not in input_properties
            assert "access_groups" not in input_properties
            result = await session.call_tool("list_context_models", {})
            assert result.is_error is False
            assert result.structured_content is not None
            assert result.structured_content["models"][0]["name"] == "context_search"
    finally:
        service.close()


@pytest.mark.anyio
async def test_a_crash_in_a_tool_reaches_the_client_without_its_text() -> None:
    """Native exception text can carry warehouse or provider detail, so a
    crash crosses the protocol boundary as the tool's name and nothing else.
    The SDK's server did that by default; FastMCP sends `str(error)` unless
    told otherwise (ALE-960). A bad argument is still explained, because that
    is the caller's mistake to correct and carries nothing of the server's."""
    from unittest.mock import MagicMock

    from mcp import Client

    service = MagicMock()
    service.list_context_models.side_effect = RuntimeError(
        "connection to warehouse-host.internal refused for svc-account"
    )
    app = create_mcp_server(service)
    async with Client(in_process(app)) as session:
        crashed = await session.call_tool("list_context_models", {})
        mistaken = await session.call_tool("list_context_models", {"limit": "many"})

    assert crashed.is_error is True
    crashed_text = " ".join(getattr(part, "text", "") for part in crashed.content)
    assert "list_context_models" in crashed_text
    assert "warehouse-host" not in crashed_text
    assert mistaken.is_error is True
    mistaken_text = " ".join(getattr(part, "text", "") for part in mistaken.content)
    assert "limit" in mistaken_text


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# ─── MCP query log (issue #329 phase 1) ─────────────────────────────────────


def _searched(repository: FakeRepository, query: str = "inflation and employment"):
    service, _ = _service(repository=repository)
    try:
        return service.search_context(
            SearchContextRequest(model="context_search", query=query, mode="text")
        )
    finally:
        service.close()


def test_a_served_query_is_logged_with_a_fingerprint_not_its_text() -> None:
    """The privacy default: fingerprint always, text never unless opted in.

    "Which questions repeat, and which return nothing" is answerable without
    storing what anyone typed.
    """
    repository = FakeRepository(_fixture_rows())

    response = _searched(repository)

    assert response.error is None
    assert len(repository.logged) == 1
    row = repository.logged[0]
    assert row["query_fingerprint"] == query_fingerprint("inflation and employment")
    assert row["query_text"] is None
    assert "inflation" not in json.dumps(row)


def test_capture_query_text_is_a_separate_opt_in() -> None:
    repository = FakeRepository(_fixture_rows(), capture_query_text=True)

    _searched(repository)

    assert repository.logged[0]["query_text"] == "inflation and employment"


def test_the_log_records_the_principal_and_what_was_served() -> None:
    repository = FakeRepository(_fixture_rows())

    _searched(repository)

    row = repository.logged[0]
    assert row["principal_id"] == "local-user"
    assert row["tenant_id"] == "research"
    assert row["model_name"] == "context_search"
    assert row["result_count"] == 1
    assert row["zero_results"] is False
    # Post-authorization: only chunks this principal was allowed to see.
    assert row["returned_chunk_ids"] == [CHUNK_ALLOWED_1]


class EmptySearch(FakeSearch):
    def execute(
        self,
        request: SearchRequest,
        *,
        policy_filters: Sequence[SearchFilter],
        timings: PhaseTimings | None = None,
    ) -> SearchOutcome:
        del request, policy_filters, timings
        return SearchOutcome(
            results=(), degraded=self.degraded, safe_error_code=self.safe_error_code
        )


def test_a_search_with_no_searchable_terms_says_so() -> None:
    """An agent can tell a query to rewrite from an index with no answer (#1157)."""

    class NoTermsSearch(FakeSearch):
        def execute(self, *args: Any, **kwargs: Any) -> SearchOutcome:
            return replace(
                super().execute(*args, **kwargs),
                results=(),
                text_no_match_reason="no_searchable_terms",
            )

    replies = []
    for double in (NoTermsSearch(), FakeSearch()):
        service, _ = _service(search=double)
        try:
            replies.append(
                service.search_context(
                    SearchContextRequest(model="context_search", query="(*)", mode="text")
                )
            )
        finally:
            service.close()

    assert [(reply.error, reply.text_no_match_reason) for reply in replies] == [
        (None, "no_searchable_terms"), (None, None),
    ]


def test_a_zero_result_query_is_logged_as_such() -> None:
    """The cheapest quality signal there is, materialized as a column.

    A question the index cannot answer is exactly what a chunking or metadata
    gap looks like from outside, so it has to be a `WHERE` clause rather than
    something reconstructed from an empty id list.
    """
    repository = FakeRepository(_fixture_rows())
    service = ContextService(
        catalog=_artifact_catalog(),
        repository=repository,
        context_search=EmptySearch(),
        principal_resolver=StaticPrincipalResolver(
            Principal(
                "local-user",
                tenant_id="research",
                policy_claims={"classification": "internal"},
            )
        ),
        authorization=ClaimAuthorizationProvider(),
    )
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search", query="nothing answers this", mode="text"
            )
        )
    finally:
        service.close()

    assert response.error is None
    assert response.results == ()
    row = repository.logged[0]
    assert row["zero_results"] is True
    assert row["result_count"] == 0
    assert row["returned_chunk_ids"] == []
    assert row["top_score"] is None


@pytest.mark.parametrize("degraded", [False, True])
def test_an_empty_search_row_reads_as_an_opportunity_only_when_healthy(degraded: bool) -> None:
    """`stel suggest opportunities` reads this row (issue #1129), so a column
    the service renames or stops filling fails here."""
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(repository=repository, search=EmptySearch(degraded=degraded))
    try:
        service.search_context(
            SearchContextRequest(model="context_search", query="nothing here", mode="text")
        )
    finally:
        service.close()

    search = parse_log_row(repository.logged[0])
    assert search is not None
    assert search.outcome == ("unclear" if degraded else "empty")
    assert (search.person, search.model) == ("local-user", "context_search")
    assert search.fingerprint == query_fingerprint("nothing here")
    assert search.keyword_only
    assert not search.filtered


def test_a_denied_request_logs_nothing() -> None:
    # Logging happens after authorization, so a refused request leaves no row
    # — and cannot be used to probe which models exist.
    service, _ = _service(
        principal=Principal("intruder", tenant_id="other"),
        repository=(repository := FakeRepository(_fixture_rows())),
    )
    try:
        response = service.search_context(
            SearchContextRequest(model="context_search", query="x", mode="text")
        )
    finally:
        service.close()

    assert response.error is not None
    assert repository.logged == []


def test_a_slow_log_write_cannot_time_out_a_served_answer() -> None:
    """Logging happens outside the request deadline.

    The limiter times the guarded operation; a synchronous append inside it
    meant a stalled warehouse could turn an otherwise successful search into
    a TIMEOUT, contradicting the best-effort guarantee (Codex review, #333).
    """

    class SlowLogRepository(FakeRepository):
        def log_query(self, row: Mapping[str, Any]) -> None:
            time.sleep(0.3)
            super().log_query(row)

    repository = SlowLogRepository(_fixture_rows())
    # A deadline far shorter than the log write: if the write were inside it,
    # this search would fail.
    service, _ = _service(
        repository=repository,
        settings=ContextServerSettings(timeout_seconds=0.15),
    )
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search", query="inflation and employment", mode="text"
            )
        )
    finally:
        service.close()

    assert response.error is None
    assert len(response.results) == 1
    assert len(repository.logged) == 1


def test_warm_up_delegates_to_repository() -> None:
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(repository=repository)
    try:
        service.warm_up()
    finally:
        service.close()

    assert repository.warm_ups == 1


def test_serve_stdio_warms_up_before_the_transport_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Credential problems must fail loudly at boot, not as per-call
    "timeout" errors once the stdio transport owns the pipes (issue #365)."""
    from stel.mcp_server import server as server_module

    events: list[str] = []

    class StubService:
        group_context = None  # no `mcp-upstream`, so nothing to refuse

        def warm_up(self) -> None:
            events.append("warm_up")

        def close(self) -> None:
            events.append("close")

    class StubApp:
        def run(self, transport: str, show_banner: bool) -> None:
            events.append(f"run:{transport}")

    monkeypatch.setattr(
        server_module.ContextService,
        "from_project",
        classmethod(lambda cls, project_dir, **kwargs: StubService()),
    )
    monkeypatch.setattr(
        server_module,
        "create_mcp_server",
        lambda service, token_verifier=None, **auth: StubApp(),
    )

    server_module.serve_stdio(Path("unused-project-dir"))

    assert events == ["warm_up", "run:stdio", "close"]


# ─── deployable transports (issue #392) ─────────────────────────────────────


def test_a_network_transport_refuses_a_process_wide_principal(
    tmp_path: Path,
) -> None:
    """The footgun has to be impossible, not discouraged.

    The environment resolver is right for stdio — the operator running the
    process is the principal — and inverted over a network, where every caller
    would be served as whichever identity the process started with, filtered by
    that identity's tenant. Nothing about the responses would look wrong.
    """
    from stel.mcp_server.authorization import (
        EnvironmentPrincipalResolver,
        Principal,
        StaticPrincipalResolver,
    )
    from stel.mcp_server.server import serve_network

    for resolver in (
        EnvironmentPrincipalResolver(),
        StaticPrincipalResolver(Principal(subject_id="a", access_groups=("g",))),
    ):
        with pytest.raises(ValueError, match="one identity for the whole process"):
            serve_network(
                tmp_path,
                transport="streamable-http",
                host="127.0.0.1",
                port=8000,
                principal_resolver=resolver,
            )


def test_an_unknown_network_transport_is_refused(tmp_path: Path) -> None:
    from stel.mcp_server.authorization import TrustedHeaderPrincipalResolver
    from stel.mcp_server.server import serve_network

    with pytest.raises(ValueError, match="Unknown network transport"):
        serve_network(
            tmp_path,
            transport="websocket",
            host="127.0.0.1",
            port=8000,
            principal_resolver=TrustedHeaderPrincipalResolver(),
        )


def test_the_header_resolver_reads_the_request_in_flight() -> None:
    """Identity is per call, not per process — that is the whole point."""
    from stel.mcp_server.authorization import TrustedHeaderPrincipalResolver

    resolver = TrustedHeaderPrincipalResolver()

    class _Request:
        def __init__(self, headers: dict[str, str]) -> None:
            self.headers = headers

    alice = _Request(
        {
            "x-stel-principal-id": "alice",
            "x-stel-tenant-id": "acme",
            "x-stel-access-groups": "analysts, admins",
        }
    )
    with _request_in_flight(alice):
        principal = resolver.resolve()
    assert principal is not None
    assert principal.subject_id == "alice"
    assert principal.tenant_id == "acme"
    # Principal normalizes groups to a sorted, de-duplicated tuple.
    assert principal.access_groups == ("admins", "analysts")

    bob = _Request({"x-stel-principal-id": "bob", "x-stel-tenant-id": "globex"})
    with _request_in_flight(bob):
        other = resolver.resolve()
    assert other is not None
    assert other.tenant_id == "globex"


def test_the_header_resolver_yields_nothing_without_a_request() -> None:
    """Off a request — stdio, or a bad wiring — there is no identity to infer,
    and inventing one is how a server ends up unauthenticated by default."""
    from stel.mcp_server.authorization import TrustedHeaderPrincipalResolver

    assert TrustedHeaderPrincipalResolver().resolve() is None


def test_an_unidentified_request_yields_no_principal() -> None:
    """A request that reaches the server without the proxy's header is not
    anonymous-but-allowed; it has no principal at all."""
    from stel.mcp_server.authorization import TrustedHeaderPrincipalResolver

    class _Request:
        def __init__(self) -> None:
            self.headers = {"x-stel-tenant-id": "acme"}

    with _request_in_flight(_Request()):
        assert TrustedHeaderPrincipalResolver().resolve() is None


@contextlib.contextmanager
def _request_in_flight(request: Any) -> Any:
    """Stand in for the request a tool binds before calling the service."""
    from types import SimpleNamespace

    from stel.mcp_server.authorization import serving_request

    with serving_request(SimpleNamespace(request=request)):
        yield


def test_the_cli_refuses_a_network_transport_without_a_per_request_identity(
    tmp_path: Path,
) -> None:
    """Refusing by default is the guardrail: forgetting the flag must not
    quietly fall back to the stdio identity model."""
    from click.testing import CliRunner

    from stel.cli import cli

    result = CliRunner().invoke(
        cli,
        ["--project-dir", str(tmp_path), "mcp", "serve", "--transport", "streamable-http"],
    )

    assert result.exit_code != 0
    assert "needs its own identity" in result.output


def test_the_cli_refuses_proxy_headers_on_stdio(tmp_path: Path) -> None:
    """Accepting the flag on stdio would imply the headers were doing something
    there; they are not, and a silently ignored security flag is worse than a
    rejected one."""
    from click.testing import CliRunner

    from stel.cli import cli

    result = CliRunner().invoke(
        cli,
        [
            "--project-dir",
            str(tmp_path),
            "mcp",
            "serve",
            "--trust-proxy-principal-headers",
        ],
    )

    assert result.exit_code != 0
    assert "applies to a network transport" in result.output


def test_a_request_scoped_resolver_sees_the_calling_thread_context() -> None:
    """The network transport resolves identity from a contextvar the SDK sets
    per request (issue #392). Every operation is submitted to a
    ThreadPoolExecutor, and contextvars do not cross that boundary on their
    own — so without propagation the resolver finds nothing and every network
    call is refused as MISSING_PRINCIPAL, no matter who the caller is
    (Codex review).
    """
    import contextvars

    current: contextvars.ContextVar[Principal | None] = contextvars.ContextVar(
        "test_request_principal", default=None
    )

    class RequestScopedResolver:
        def resolve(self) -> Principal | None:
            return current.get()

    service = ContextService(
        catalog=_artifact_catalog(),
        repository=FakeRepository(_fixture_rows()),
        context_search=FakeSearch(),
        principal_resolver=cast(Any, RequestScopedResolver()),
        authorization=ClaimAuthorizationProvider(),
    )
    token = current.set(
        Principal(
            "network-caller",
            tenant_id="research",
            policy_claims={"classification": "internal"},
        )
    )
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        current.reset(token)
        service.close()

    assert response.error is None, response.error
    assert [model.name for model in response.models] == ["context_search"]


# ─── hits carry what the model declares returnable (issue #524) ────────────


def test_a_hit_carries_the_attributes_the_model_declares_returned() -> None:
    """A hit carried no business attributes at all, so a search scoped to one
    ticker could not say which ticker any hit belonged to. The values were
    already on the row that produced the hit; nothing was carrying them across
    the MCP boundary."""
    service, _ = _service(
        hit_metadata={
            "symbol": "AAPL",
            "form_type": "10-Q",
            "section": "Risk Factors",
        }
    )
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search", query="tariffs", mode="text"
            )
        )
    finally:
        service.close()

    assert response.error is None
    assert response.results[0].attributes == {
        "symbol": "AAPL",
        "form_type": "10-Q",
        "section": "Risk Factors",
    }


def test_declared_attribute_values_are_json_safe() -> None:
    """`mcp_context/v2` admits no `date`, so a filing date has to arrive as a
    string. The CLI and the MCP share one coercion precisely so the two
    surfaces cannot disagree about a value the model declares."""
    from datetime import date

    service, _ = _service(
        hit_metadata={
            "filing_date_dt": date(2018, 2, 1),
            "restated": False,
            "page_count": 38,
            "tags": ["tariffs", "supply-chain"],
        }
    )
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search", query="tariffs", mode="text"
            )
        )
    finally:
        service.close()

    assert response.error is None
    assert response.results[0].attributes == {
        "filing_date_dt": "2018-02-01",
        "restated": False,
        "page_count": 38,
        "tags": ["tariffs", "supply-chain"],
    }


def test_a_model_declaring_no_returned_attributes_is_unchanged() -> None:
    """Additive within `mcp_context/v2`: a model that declares none produces
    the response it produced before the field existed."""
    service, _ = _service()
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search", query="inflation", mode="text"
            )
        )
    finally:
        service.close()

    assert response.error is None
    assert response.results[0].attributes == {}


def test_attributes_come_from_the_hit_not_the_warehouse_row() -> None:
    """The row behind a hit carries columns the model never declared -- policy
    values among them. Sourcing the field from the hit's resolved
    `returned: true` set is what keeps an undeclared column from riding along
    just because it sits on the same row."""
    service, _ = _service(hit_metadata={"symbol": "AAPL"})
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search", query="tariffs", mode="text"
            )
        )
    finally:
        service.close()

    assert response.error is None
    attributes = response.results[0].attributes
    assert attributes == {"symbol": "AAPL"}
    # The fixture row carries these; none is declared returnable.
    for undeclared in ("tenant_id", "classification", "text", "context_id"):
        assert undeclared not in attributes


# ─── candidate_limit reaches the store (issue #525) ─────────────────────────


def test_candidate_limit_is_passed_through_to_the_search_request() -> None:
    """The parity gap #525 reported: `--candidate-limit` exists on the CLI and
    had no equivalent here, so the two paths asked the same index for
    different amounts of work and only one of them could be tuned."""
    service, search = _service()
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search", query="inflation", mode="text", candidate_limit=200
            )
        )
    finally:
        service.close()

    assert response.error is None
    assert search.request is not None
    assert search.request.candidate_limit == 200


def test_an_omitted_candidate_limit_leaves_the_portable_default() -> None:
    """Absent, nothing about a query changes: `search()` still derives the
    candidate set from `limit`."""
    service, search = _service()
    try:
        service.search_context(
            SearchContextRequest(model="context_search", query="inflation", mode="text")
        )
    finally:
        service.close()

    assert search.request is not None
    assert search.request.candidate_limit is None


def test_a_candidate_limit_below_limit_is_a_named_bad_argument() -> None:
    """The portable request rejects this too, but as a ValueError the caller
    would see as an internal failure rather than as the bad argument it is."""
    service, _ = _service()
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search", query="inflation", mode="text",
                limit=20, candidate_limit=5,
            )
        )
    finally:
        service.close()

    assert response.error is not None
    assert response.error.code is MCPErrorCode.INVALID_REQUEST
    assert response.results == ()


def test_the_operator_can_cap_how_many_candidates_a_caller_may_request() -> None:
    """More candidates is more store work, which on a served transport is the
    operator's budget to bound — the same reason `max_results` exists."""
    service, _ = _service(settings=ContextServerSettings(max_candidates=100))
    try:
        allowed = service.search_context(
            SearchContextRequest(
                model="context_search", query="inflation", mode="text", candidate_limit=100
            )
        )
        refused = service.search_context(
            SearchContextRequest(
                model="context_search", query="inflation", mode="text", candidate_limit=101
            )
        )
    finally:
        service.close()

    assert allowed.error is None
    assert refused.error is not None
    assert refused.error.code is MCPErrorCode.INVALID_REQUEST


@pytest.mark.anyio
async def test_the_tool_schema_offers_candidate_limit_to_callers() -> None:
    from mcp import Client

    """An argument the service honors but the tool does not advertise is
    unreachable for every MCP client, which is the shape of the original gap."""
    
    service, _ = _service()
    app = create_mcp_server(service)
    try:
        async with Client(
            in_process(app), raise_exceptions=True
        ) as session:
            tools = await session.list_tools()
            search_tool = next(
                tool for tool in tools.tools if tool.name == "search_context"
            )
            assert "candidate_limit" in search_tool.input_schema["properties"]
    finally:
        service.close()


def test_a_served_query_does_not_wait_for_its_own_log_write() -> None:
    """The log write is batched onto a background thread (issue #528).

    It used to open a warehouse connection and append one row per query. On
    BigQuery that is a connect plus a Parquet load job -- seconds, charged to
    the query that produced the row, on a path that had just been taken from
    39.7s to 13.7s. `test_a_slow_log_write_cannot_time_out_a_served_answer`
    proves the write is outside the *deadline*; this proves the caller does
    not wait for it at all.

    The proof is the order of events, not a wall-clock bound, which failed on a
    busy machine with nothing wrong (issue #1147): the write cannot end until
    `submit` has returned, because only the line after it lets the write go on.
    """
    from stel.mcp_server.query_log import BufferedQueryLog

    submit_returned = threading.Event()
    events: list[str] = []

    def slow_write(rows: list[Mapping[str, Any]]) -> None:
        # The timeout is only reached when the caller waits for this write. It
        # turns that deadlock into a wrong order.
        submit_returned.wait(timeout=10)
        events.extend(f"wrote {row['logged_at']}" for row in rows)

    buffer = BufferedQueryLog(
        slow_write, max_rows_per_flush=1, flush_interval_seconds=0.05
    )
    buffer.submit({"logged_at": "now"})
    events.append("submit returned")
    submit_returned.set()
    buffer.close(timeout_seconds=10)

    assert events == ["submit returned", "wrote now"]


def test_a_full_query_log_queue_drops_rows_rather_than_blocking() -> None:
    """A log line must never cost an answer, including in latency.

    No write can end before all 50 rows are submitted, so a `submit` that waited
    for room in the queue could not return until the writer gave up (issue
    #1147: this was a wall-clock bound too).
    """
    from stel.mcp_server.query_log import BufferedQueryLog

    all_submitted = threading.Event()
    gave_up = threading.Event()

    def blocked_write(rows: list[Mapping[str, Any]]) -> None:
        if not gave_up.is_set() and not all_submitted.wait(timeout=10):
            gave_up.set()

    buffer = BufferedQueryLog(
        blocked_write,
        max_rows_per_flush=1,
        flush_interval_seconds=0.05,
        max_pending=2,
    )
    try:
        for index in range(50):
            buffer.submit({"logged_at": str(index)})
    finally:
        all_submitted.set()
        buffer.close(timeout_seconds=10)

    assert not gave_up.is_set(), "submit waited for the writer to make room"
    # Two rows fit in the queue, and the blocked writer holds one at most.
    assert buffer.dropped_rows >= 47


def test_a_quiet_server_still_flushes_its_last_query() -> None:
    """Batching by size alone would strand the final row of a quiet server."""
    from stel.mcp_server.query_log import BufferedQueryLog

    written: list[Mapping[str, Any]] = []

    def record(rows: list[Mapping[str, Any]]) -> None:
        written.extend(rows)

    buffer = BufferedQueryLog(
        record, max_rows_per_flush=100, flush_interval_seconds=0.05
    )
    try:
        buffer.submit({"logged_at": "only-one"})
        deadline = time.monotonic() + 5
        while not written and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        buffer.close(timeout_seconds=5)

    assert len(written) == 1


def test_a_failing_log_writer_does_not_stop_later_batches() -> None:
    """One bad batch must not silently end all logging for the process."""
    from stel.mcp_server.query_log import BufferedQueryLog

    seen: list[str] = []

    def flaky_write(rows: list[Mapping[str, Any]]) -> None:
        if any(row["logged_at"] == "boom" for row in rows):
            raise RuntimeError("warehouse said no")
        seen.extend(str(row["logged_at"]) for row in rows)

    buffer = BufferedQueryLog(
        flaky_write, max_rows_per_flush=1, flush_interval_seconds=0.05
    )
    try:
        buffer.submit({"logged_at": "boom"})
        buffer.submit({"logged_at": "after"})
        deadline = time.monotonic() + 5
        while "after" not in seen and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        buffer.close(timeout_seconds=5)

    assert seen == ["after"]


def test_the_log_row_carries_the_calling_client_and_request() -> None:
    """The field #528 exists for: which client asked.

    Claude Desktop and Cowork expose no hooks and write no transcript anywhere
    reachable, so the handshake's `clientInfo` is the only place the server
    can learn who is querying the index.
    """
    from stel.mcp_server.service import CallerInfo

    repository = FakeRepository(_fixture_rows())
    service, _ = _service(repository=repository)
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search", query="inflation and employment", mode="text"
            ),
            caller=CallerInfo(
                request_id="req-7",
                client_name="claude-desktop",
                client_version="1.2.3",
                transport="stdio",
            ),
        )
    finally:
        service.close()

    assert response.error is None
    row = repository.logged[0]
    assert row["request_id"] == "req-7"
    assert row["client_name"] == "claude-desktop"
    assert row["client_version"] == "1.2.3"
    assert row["transport"] == "stdio"


def test_a_log_row_without_a_caller_is_still_written() -> None:
    """A direct service call has no MCP client, and null is the honest answer
    rather than a default standing in for one."""
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(repository=repository)
    try:
        service.search_context(
            SearchContextRequest(
                model="context_search", query="inflation and employment", mode="text"
            )
        )
    finally:
        service.close()

    row = repository.logged[0]
    assert row["client_name"] is None
    assert row["request_id"] is None
    assert set(QUERY_LOG_SCHEMA) >= set(row)


def test_a_steady_trickle_of_queries_still_flushes_on_the_interval() -> None:
    """The interval runs from the batch's first row, not its last.

    A server taking one query every so often — each gap shorter than the
    flush interval, never enough queries at once to reach `flush_max_rows` —
    restarted the wait on every row, so the batch could sit unwritten for as
    long as the traffic lasted. That contradicts the documented "whichever
    comes first" and widens what a crash loses (Codex review, #528).
    """
    from stel.mcp_server.query_log import BufferedQueryLog

    written: list[Mapping[str, Any]] = []

    def record(rows: list[Mapping[str, Any]]) -> None:
        written.extend(rows)

    # A row cap far out of reach, so only the interval can trigger the flush.
    buffer = BufferedQueryLog(
        record, max_rows_per_flush=1000, flush_interval_seconds=0.3
    )
    # Recorded *before* close, which flushes unconditionally and would make
    # this pass against the very bug it is here to catch.
    flushed_while_running = False
    try:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            buffer.submit({"logged_at": str(time.monotonic())})
            # Comfortably shorter than the interval: under the old loop each
            # of these reset the wait and nothing was ever written.
            time.sleep(0.05)
            if written:
                flushed_while_running = True
                break
    finally:
        buffer.close(timeout_seconds=5)

    assert flushed_while_running, "a steady trickle never flushed within 3s"


def test_the_log_row_carries_the_request_and_where_its_time_went() -> None:
    """`phase_ms`, `filters` and `candidate_limit` per request (issue #528).

    #519 got a phase breakdown behind `stel search -v`; a served query had no
    equivalent, so latency could only ever be discussed as an anecdote. The
    filters and candidate limit are the evidence #525 rests on — how often
    agents actually filter is not reconstructable from the results.
    """
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(repository=repository)
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search",
                query="inflation and employment",
                mode="text",
                candidate_limit=200,
                filters=(
                    BusinessFilter(
                        field="category",
                        operator=FilterOperator.EQUAL,
                        value="macro",
                    ),
                ),
            )
        )
    finally:
        service.close()

    assert response.error is None
    row = repository.logged[0]
    assert row["candidate_limit"] == 200
    # Field and operator, no value: a filter value is user-authored content
    # exactly as a query is, so it follows `capture_query_text` (Codex review).
    assert json.loads(row["filters"]) == [{"field": "category", "operator": "eq"}]
    # Milliseconds, not seconds: the column is named for the unit it holds.
    assert json.loads(row["phase_ms"]) == {"text_search": 250.0}
    assert row["served_generation"] == "g-test"
    assert row["served_degraded"] is False
    assert row["served_safe_error_code"] is None
    assert row["error_code"] is None


def test_an_unfiltered_query_records_no_filters() -> None:
    """Null rather than an empty list, so `filters IS NOT NULL` is the whole
    query for "did this caller filter"."""
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(repository=repository)
    try:
        service.search_context(
            SearchContextRequest(
                model="context_search", query="inflation and employment", mode="text"
            )
        )
    finally:
        service.close()

    row = repository.logged[0]
    assert row["filters"] is None
    assert row["candidate_limit"] is None


def test_an_operational_failure_is_logged_with_its_code() -> None:
    """A refused request used to log nothing, so the log was silent about
    exactly the traffic an operator most wants to see (issue #528)."""

    class SlowSearch(FakeSearch):
        def execute(
            self,
            request: SearchRequest,
            *,
            policy_filters: Sequence[SearchFilter],
            timings: PhaseTimings | None = None,
        ) -> SearchOutcome:
            del request, policy_filters, timings
            time.sleep(0.3)
            return SearchOutcome(results=(), degraded=False, safe_error_code=None)

    repository = FakeRepository(_fixture_rows())
    service, _ = _service(
        repository=repository,
        search=SlowSearch(),
        settings=ContextServerSettings(timeout_seconds=0.05),
    )
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search", query="inflation and employment", mode="text"
            )
        )
    finally:
        service.close()

    assert response.error is not None
    assert response.error.code is MCPErrorCode.TIMEOUT
    row = repository.logged[0]
    assert row["error_code"] == "timeout"
    assert row["result_count"] == 0
    # Null, not True: a timeout is not a question the index could not answer,
    # and counting it as one would inflate the retrieval-quality signal.
    assert row["zero_results"] is None
    # Identity resolved, so the row says who timed out (issue #622); no
    # authorization happened, and the tenant, which only authorization can
    # supply, does not pretend it did.
    assert row["principal_id"] == "local-user"
    assert row["tenant_id"] is None
    assert row["served_generation"] is None
    assert set(QUERY_LOG_SCHEMA) >= set(row)


def test_a_refused_search_logs_the_principal_who_was_turned_away() -> None:
    """Issue #622. All 61 `capability_unavailable` rows from the
    `sec_chunk_search` outage had `principal_id` NULL while the served calls
    beside them carried one, so the audit log could say an index refused
    queries but not whose. A refusal's row now records the identity that
    resolved; the tenant stays null because no policy filters were compiled
    for a call that was never authorized to read anything."""
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(repository=repository)
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search",
                query="inflation",
                mode="text",
                filters=(
                    BusinessFilter(
                        field="tenant_id",
                        operator=FilterOperator.EQUAL,
                        value="restricted",
                    ),
                ),
            )
        )
    finally:
        service.close()

    assert response.error is not None
    assert response.error.code is MCPErrorCode.CAPABILITY_UNAVAILABLE
    (row,) = repository.logged
    assert row["error_code"] == "capability_unavailable"
    assert row["principal_id"] == "local-user"
    assert row["tenant_id"] is None
    assert row["model_name"] == "context_search"


def test_a_resolver_that_fails_cannot_escape_through_the_log_row() -> None:
    """Codex on #646. The refusal row is built after `_respond` has already
    turned the operation's failure into a structured error, outside that
    boundary. A pluggable resolver that raises something other than
    `AuthorizationError` while the row resolves the principal must not turn
    that structured error into an escaped exception: the row records no
    principal and the caller still gets the sanitized `internal`."""

    class FailingResolver:
        def resolve(self) -> Principal | None:
            raise RuntimeError("identity backend unreachable")

    repository = FakeRepository(_fixture_rows())
    service = ContextService(
        catalog=_artifact_catalog(),
        repository=repository,
        context_search=FakeSearch(None),
        principal_resolver=FailingResolver(),
        authorization=ClaimAuthorizationProvider(),
        warehouse_identity=None,
        settings=None,
    )
    try:
        response = service.search_context(
            SearchContextRequest(model="context_search", query="inflation", mode="text")
        )
    finally:
        service.close()

    assert response.error is not None
    assert response.error.code is MCPErrorCode.INTERNAL
    assert "unreachable" not in response.error.message
    (row,) = repository.logged
    assert row["error_code"] == "internal"
    assert row["principal_id"] is None


def test_a_refused_document_fetch_logs_the_principal_too() -> None:
    """Issue #622, the other tools: the principal lives on the base row every
    tool's refusal is built from, so a document fetch refused for a bad
    argument names its caller as a search refusal does."""
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(
        repository=repository, settings=ContextServerSettings(max_document_chunks=5)
    )
    try:
        response = service.get_document(
            GetDocumentRequest(
                model="context_search",
                document_id=DOC_ALLOWED,
                document_version_id=VERSION_ALLOWED,
                limit=50,
            )
        )
    finally:
        service.close()

    assert response.error is not None
    assert response.error.code is MCPErrorCode.INVALID_REQUEST
    (row,) = repository.logged
    assert row["tool"] == "get_document"
    assert row["principal_id"] == "local-user"


def test_a_degraded_index_with_zero_hits_still_reports_degraded() -> None:
    """The gap issue #617's ask 3 describes: a degraded index can answer
    "nothing matched" exactly as a ready one does, and a reader who only
    looks at `results` cannot tell the two apart. The signal has to come
    from the lease's own status, not from the hits, which is exactly what
    `EmptySearch` here exercises -- no hits at all, but still degraded.
    """
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(
        repository=repository,
        search=EmptySearch(degraded=True, safe_error_code="store_error"),
    )
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search", query="inflation and employment", mode="text"
            )
        )
    finally:
        service.close()

    assert response.error is None
    assert response.results == ()
    assert response.degraded is True
    assert response.safe_error_code == "store_error"
    row = repository.logged[0]
    assert row["result_count"] == 0
    assert row["served_degraded"] is True
    assert row["served_safe_error_code"] == "store_error"


def test_an_authorization_refusal_still_logs_nothing() -> None:
    """The one guarantee the error rows must not erode.

    `test_a_denied_request_logs_nothing` states it: logging happens after
    authorization, so a refused request leaves no row and cannot be used to
    probe which models exist. Every other code describes what the server did
    -- a deadline, a size cap, a failure -- and discloses nothing about what
    the caller was allowed to see.
    """
    service, _ = _service(
        principal=Principal("intruder", tenant_id="other"),
        repository=(repository := FakeRepository(_fixture_rows())),
    )
    try:
        response = service.search_context(
            SearchContextRequest(model="context_search", query="x", mode="text")
        )
    finally:
        service.close()

    assert response.error is not None
    assert response.error.code is MCPErrorCode.NOT_FOUND_OR_DENIED
    assert repository.logged == []


def test_filter_values_follow_the_query_text_opt_in() -> None:
    """A filter value is user-authored content, exactly as a query is.

    `email eq alice@example.com` is a person's address written by a caller,
    and serializing it into a durable log would carry it past the opt-in that
    exists to govern precisely that (Codex review, #528). Field and operator
    are not user-authored — they name the index's own declared attributes,
    already public in the catalog — and they are what the evidence needs.
    """
    request = SearchContextRequest(
        model="context_search",
        query="inflation and employment",
        mode="text",
        filters=(
            BusinessFilter(
                field="category", operator=FilterOperator.EQUAL, value="macro"
            ),
        ),
    )

    private = FakeRepository(_fixture_rows())
    service, _ = _service(repository=private)
    try:
        service.search_context(request)
    finally:
        service.close()
    assert json.loads(private.logged[0]["filters"]) == [
        {"field": "category", "operator": "eq"}
    ]

    opted_in = FakeRepository(_fixture_rows(), capture_query_text=True)
    service, _ = _service(repository=opted_in)
    try:
        service.search_context(request)
    finally:
        service.close()
    assert json.loads(opted_in.logged[0]["filters"]) == [
        {"field": "category", "operator": "eq", "value": "macro"}
    ]


def test_a_response_refused_for_size_is_not_logged_as_a_served_answer() -> None:
    """The search succeeded and the serialized response was then refused.

    The row is built inside the guarded operation, so it already existed and
    read as a served answer while the caller got `response_limit` (Codex
    review, #528). It is stamped rather than replaced: what the query did is
    the useful half of a size-cap failure.
    """
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(
        repository=repository,
        # Smaller than any real response, so serialization always overruns.
        settings=ContextServerSettings(max_response_bytes=1024),
    )
    try:
        response = service.search_context(
            SearchContextRequest(
                model="context_search", query="inflation and employment", mode="text"
            )
        )
    finally:
        service.close()

    assert response.error is not None
    assert response.error.code is MCPErrorCode.RESPONSE_LIMIT
    assert len(repository.logged) == 1
    row = repository.logged[0]
    assert row["error_code"] == "response_limit"
    # The search really ran, and what it did is worth keeping.
    assert row["result_count"] == 1
    assert row["phase_ms"] is not None
    # But it is not a zero-result query, and not a served answer.
    assert row["zero_results"] is None


def test_every_tool_logs_its_call_not_only_search() -> None:
    """The log covered `search_context` alone, so three of the four tools an
    agent uses were invisible to it (issue #528).

    Each row says which tool served it and what it asked for; the columns a
    tool has no answer for are null rather than zero, because a
    `list_context_models` call has no mode and no generation and should not
    claim one.
    """
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(repository=repository)
    try:
        assert service.list_context_models(ListContextModelsRequest()).error is None
        assert (
            service.get_document(
                GetDocumentRequest(
                    model="context_search",
                    document_id=DOC_ALLOWED,
                    document_version_id=VERSION_ALLOWED,
                    limit=1,
                )
            ).error
            is None
        )
        assert (
            service.get_context_lineage(
                GetContextLineageRequest(
                    model="context_search",
                    reference_type=LineageReferenceType.CONTEXT,
                    reference_id=CONTEXT_ALLOWED_1,
                )
            ).error
            is None
        )
        assert (
            service.search_context(
                SearchContextRequest(
                    model="context_search",
                    query="inflation and employment",
                    mode="text",
                )
            ).error
            is None
        )
    finally:
        service.close()

    rows = {row["tool"]: row for row in repository.logged}
    assert set(rows) == {
        "list_context_models",
        "get_document",
        "get_context_lineage",
        "search_context",
    }
    for row in rows.values():
        # Every row carries the whole column set, so a reader never has to
        # know which release added which column.
        assert set(row) == set(QUERY_LOG_SCHEMA)
        assert row["error_code"] is None
        assert row["elapsed_ms"] is not None

    listing = rows["list_context_models"]
    assert listing["result_count"] == 1
    assert listing["model_name"] is None
    assert listing["target_id"] is None
    # A listing has no mode, no generation and no phases, and says so.
    assert listing["mode"] is None
    assert listing["served_generation"] is None
    assert listing["phase_ms"] is None

    document = rows["get_document"]
    assert document["model_name"] == "context_search"
    assert document["target_id"] == DOC_ALLOWED
    assert document["returned_chunk_ids"] == [CHUNK_ALLOWED_1]
    assert document["query_fingerprint"] is None

    lineage = rows["get_context_lineage"]
    assert lineage["target_id"] == CONTEXT_ALLOWED_1
    assert lineage["result_count"] == 1
    assert lineage["zero_results"] is False

    assert rows["search_context"]["mode"] == "text"
    assert rows["search_context"]["phase_ms"] is not None


def test_a_refused_document_fetch_is_logged_with_its_tool() -> None:
    """Operational refusals reach the log for every tool, not just search."""
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(
        repository=repository,
        settings=ContextServerSettings(max_document_chunks=2),
    )
    try:
        response = service.get_document(
            GetDocumentRequest(
                model="context_search",
                document_id=DOC_ALLOWED,
                document_version_id=VERSION_ALLOWED,
                limit=50,
            )
        )
    finally:
        service.close()

    assert response.error is not None
    assert response.error.code is MCPErrorCode.INVALID_REQUEST
    row = repository.logged[0]
    assert row["tool"] == "get_document"
    assert row["error_code"] == "invalid_request"
    assert row["target_id"] == DOC_ALLOWED
    assert row["requested_limit"] == 50
    assert row["zero_results"] is None


def test_an_unauthorized_document_fetch_still_logs_nothing() -> None:
    """The authorization guarantee holds for every tool, not just search."""
    service, _ = _service(
        principal=Principal("intruder", tenant_id="other"),
        repository=(repository := FakeRepository(_fixture_rows())),
    )
    try:
        response = service.get_document(
            GetDocumentRequest(
                model="context_search",
                document_id=DOC_ALLOWED,
                document_version_id=VERSION_ALLOWED,
                limit=1,
            )
        )
    finally:
        service.close()

    assert response.error is not None
    assert repository.logged == []


# ─── warehouse identity (issue #395, ADR-0010) ──────────────────────────────


class _FixedWarehouseIdentity:
    """A resolver standing in for the grant-backed one."""

    def __init__(self, identity: WarehouseIdentity) -> None:
        self._identity = identity

    def identity_for(self, principal: Principal) -> WarehouseIdentity:
        del principal
        return self._identity


def test_governed_reads_run_as_the_callers_warehouse_identity() -> None:
    """The property the whole seam exists for: a served answer is assembled
    from reads executed as a principal narrower than the operator, so a
    dropped policy filter is refused by the warehouse rather than answered."""
    repository = FakeRepository(_fixture_rows())
    caller = WarehouseIdentity("svc-research@example.com")
    service, _ = _service(
        repository=repository, warehouse_identity=_FixedWarehouseIdentity(caller)
    )
    try:
        response = service.search_context(
            SearchContextRequest(model="context_search", query="quarterly revenue")
        )
    finally:
        service.close()

    assert response.error is None
    assert repository.identities, "the search must have read something"
    assert set(repository.identities) == {caller}


def test_an_unconfigured_deployment_still_reads_as_the_operator() -> None:
    """stdio and single-tenant use are unaffected: without an identity
    resolver every read is the operator's, exactly as before #395."""
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(repository=repository)
    try:
        service.search_context(
            SearchContextRequest(model="context_search", query="quarterly revenue")
        )
    finally:
        service.close()

    assert repository.identities
    assert set(repository.identities) == {OPERATOR_IDENTITY}


class _NoGrantedIdentity:
    """The grant-backed resolver's behaviour for an unprovisioned subject."""

    def identity_for(self, principal: Principal) -> WarehouseIdentity:
        del principal
        raise AuthorizationError("The caller has no warehouse identity grant")


def test_a_public_model_is_still_readable_without_a_warehouse_identity() -> None:
    """A public resource declares no policy attributes and no tenancy
    boundary, so there is nothing for a narrower principal to enforce.

    Requiring an identity for one would deny public data to every caller who
    has not been provisioned -- a regression, not a boundary (PR #570 review).
    """
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(
        repository=repository,
        warehouse_identity=_NoGrantedIdentity(),
        with_public_model=True,
    )
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    assert response.error is None
    # The governed model is denied for want of an identity; the public one is
    # not, and the catalog is not emptied by the denial.
    assert [model.name for model in response.models] == ["public_search"]
    assert set(repository.identities) == {OPERATOR_IDENTITY}


def test_a_governed_model_without_an_identity_is_denied_not_served() -> None:
    """The other half: enforcement on, no grant, governed resource."""
    service, _ = _service(warehouse_identity=_NoGrantedIdentity())
    try:
        response = service.search_context(
            SearchContextRequest(model="context_search", query="quarterly revenue")
        )
    finally:
        service.close()

    assert response.error is not None
    assert response.error.code == MCPErrorCode.NOT_FOUND_OR_DENIED


def test_a_public_model_still_uses_an_identity_when_the_caller_has_one() -> None:
    """`access` comes from the catalog, so a resource marked public in error
    is exactly the "bug in stel" this layer defends against. A caller who has
    an identity keeps the warehouse-side limit on public reads too."""
    repository = FakeRepository(_fixture_rows())
    caller = WarehouseIdentity("svc-research@example.com")
    service, _ = _service(
        repository=repository,
        warehouse_identity=_FixedWarehouseIdentity(caller),
        with_public_model=True,
    )
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    assert response.error is None
    assert {model.name for model in response.models} == {
        "context_search",
        "public_search",
    }
    # Every read of a caller-visible relation runs as the caller. The one
    # exception is stel's own serving ledger, which the catalog reads as the
    # operator to date each index (issue #682, ADR-0010) -- a caller holds no
    # grant on stel's infrastructure tables, so reading it as them would deny
    # the age of a model they are allowed to see.
    ledger_reads = [
        identity
        for (relation, _), identity in zip(
            repository.calls, repository.identities, strict=True
        )
        if relation == SERVING_LEDGER_TABLE
    ]
    assert ledger_reads == [OPERATOR_IDENTITY]
    assert set(repository.identities) - {OPERATOR_IDENTITY} == {caller}


def test_group_catalog_lists_one_resource_and_keeps_members_addressable() -> None:
    catalog = _artifact_catalog()
    original = catalog.get("context_search")
    assert original is not None
    resources = [
        replace(
            original, name=name, unique_id=f"search_index.context_demo.{name}",
            lineage_resources=(f"search_index.context_demo.{name}",),
        )
        for name in ("old", "new", "nulls")
    ]
    members = [
        {
            "model": name, "logical_collection": name, "config_fingerprint": name,
            "partition": {
                "field": "year", "type": "integer", "lower": lower,
                "upper": upper, "nulls": nulls,
            },
        }
        for name, lower, upper, nulls in (
            ("old", None, 2024, False), ("new", 2024, None, False),
            ("nulls", None, None, True),
        )
    ]
    entry = {"name": "filings", "field": "year", "type": "integer", "members": members,
             "version": group_version(members)}
    groups = _group_resources({"search_groups": [entry]}, resources)
    result = ArtifactCatalog(
        [*resources, *groups], vocabularies={}, class_hierarchy={}
    )
    assert [resource.name for resource in result.all()] == ["filings"]
    assert result.get("old") is resources[0]
    assert result.get("filings") is groups[0]
    assert [member.model for member in groups[0].group_members] == ["old", "new", "nulls"]

    service, _ = _service()
    service._catalog = result
    now = datetime.now(UTC)
    activations = {"old": now - timedelta(days=3), "new": now, "nulls": now}
    assert service._activation(groups[0], activations) == activations["old"]
    stale_resource = replace(resources[0], stale_after_seconds=60)
    service._catalog = ArtifactCatalog(
        [stale_resource, *resources[1:], *groups], vocabularies={}, class_hierarchy={}
    )
    assert service._freshness(groups[0], activations, now) == FreshnessStatus.PIPELINE_STALE
    assert service._activation(groups[0], {"new": now, "nulls": now}) is None
    hit = _hit(CONTEXT_ALLOWED_1, DOC_ALLOWED, CHUNK_ALLOWED_1, rank=1)
    hit = replace(hit, provenance=replace(
        hit.provenance, model="new", unique_id="search_index.context_demo.new"
    ))
    fixture = _fixture_rows()
    served = service._search_result(
        groups[0], hit, fixture["document_chunks"][0], fixture["document_registry"][0], {},
        matched_terms=(), detail="full", more_chunks_matched=None,
    )
    assert served.lineage is not None
    assert served.lineage.resources == ("search_index.context_demo.new",)
    assert served.lineage.search_index_unique_id == "search_index.context_demo.new"
    assert served.served_generation == "g-test"

    class GroupSearch(FakeSearch):
        def execute(
            self, request: SearchRequest, *, policy_filters: Sequence[SearchFilter],
            timings: PhaseTimings | None = None,
        ) -> SearchOutcome:
            outcome = super().execute(request, policy_filters=policy_filters, timings=timings)
            hits = tuple(replace(item, provenance=replace(
                item.provenance, model="new", unique_id="search_index.context_demo.new"
            )) for item in outcome.results)
            return replace(outcome, results=hits, member_generations={"new": "g-test", "old": "g0"})

    group_search = GroupSearch()
    service._search = group_search
    response = service.search_context(SearchContextRequest(model="filings", query="inflation"))
    assert response.error is None
    assert len(response.results) == 1
    assert response.results[0].served_model == "new"
    assert {item.field for item in group_search.policy_filters} == {"tenant_id", "classification"}
    repository = cast(FakeRepository, service._repository)
    assert json.loads(repository.logged[-1]["served_generations"]) == {"new": "g-test", "old": "g0"}
    service.close()

    incomplete = [members[0], members[2]]
    entry["members"] = incomplete
    entry["version"] = group_version(incomplete)
    with pytest.raises(ArtifactCatalogError, match="invalid"):
        _group_resources({"search_groups": [entry]}, resources)
    entry["members"] = members
    entry["version"] = "wrong"
    with pytest.raises(ArtifactCatalogError, match="invalid"):
        _group_resources({"search_groups": [entry]}, resources)


# ─── get_entity_neighbors (issue #796, ALE-424) ─────────────────────────────

_RECORDED = datetime(2026, 7, 1, tzinfo=UTC)
_NS = "markets"
_JAN = datetime(2026, 1, 1, tzinfo=UTC)
_JUNE = datetime(2026, 6, 1, tzinfo=UTC)
_TICK = timedelta(microseconds=1)


def _eid(label: str) -> str:
    return make_entity_id(_NS, "instrument", canonical_entity_key(label))


def _edge_row(
    context_id: str,
    relation_id: str,
    relation_type: str,
    subject: str,
    obj: str,
    *,
    directed: bool = True,
    valid_from: datetime | None = None,
    valid_to: datetime | None = None,
) -> Mapping[str, Any]:
    return project_context_entity_edge(
        context_id=context_id,
        relation_id=relation_id,
        relation_type=relation_type,
        directed=directed,
        subject_namespace=_NS,
        subject_name="instrument",
        subject_canonical_id=subject,
        object_namespace=_NS,
        object_name="instrument",
        object_canonical_id=obj,
        recorded_from=_RECORDED,
        valid_from=valid_from,
        valid_to=valid_to,
    )


def _neighbor_edges() -> tuple[Mapping[str, Any], ...]:
    """Apple -> Technology -> Fed funds rate -> FOMC meeting, plus a side branch
    that only a hidden context asserts and a visible fact hanging off it."""
    return (
        _edge_row(
            CONTEXT_ALLOWED_1, "r1", "sector_member_of", "Apple", "Technology",
            valid_from=_JAN,
        ),
        _edge_row(
            CONTEXT_ALLOWED_2, "r2", "driven_by", "Technology", "Fed funds rate",
            valid_from=_JAN, valid_to=_JUNE,
        ),
        _edge_row(CONTEXT_ALLOWED_1, "r3", "reported_at", "Fed funds rate", "FOMC meeting"),
        _edge_row(
            CONTEXT_HIDDEN, "r4", "competes_with", "Apple", "HiddenCo",
            directed=False, valid_from=_JAN,
        ),
        _edge_row(
            CONTEXT_ALLOWED_1, "r5", "supplies", "HiddenCo", "Ghost", valid_from=_JAN,
        ),
    )


def _neighbor_service(
    *,
    edges: Sequence[Mapping[str, Any]] | None = None,
    repository: FakeRepository | None = None,
    **kwargs: Any,
) -> ContextService:
    rows = dict(_fixture_rows())
    rows["context_entity_edges"] = tuple(edges if edges is not None else _neighbor_edges())
    service, _ = _service(repository=repository or FakeRepository(rows), **kwargs)
    return service


def _neighbors(service: ContextService, **arguments: Any) -> Any:
    arguments.setdefault("model", "context_search")
    try:
        return service.get_entity_neighbors(GetEntityNeighborsRequest(**arguments))
    finally:
        service.close()


def _labels(response: Any) -> list[tuple[int, str, str, str]]:
    return [
        (
            edge.hop,
            edge.relation_type,
            edge.source.entity_key[1],
            edge.target.entity_key[1],
        )
        for edge in response.edges
    ]


def test_two_hops_return_typed_cited_edges() -> None:
    response = _neighbors(_neighbor_service(), entity_id=_eid("Apple"), hops=2)

    assert response.error is None
    assert _labels(response) == [
        (1, "sector_member_of", "Apple", "Technology"),
        (2, "driven_by", "Technology", "Fed funds rate"),
    ]
    first, second = response.edges
    assert first.direction == "outgoing"
    assert first.context_id == CONTEXT_ALLOWED_1
    assert first.document_id == DOC_ALLOWED
    assert first.document_version_id == VERSION_ALLOWED
    # The citation is the authorized chunk's, not anything the edge table says.
    assert first.citation.chunk_index == 0
    assert second.citation.chunk_index == 1
    assert [entity.entity_key[1] for entity in response.start] == ["Apple"]
    assert response.truncated is False


def test_an_edge_is_oriented_from_the_entity_it_was_reached_from() -> None:
    response = _neighbors(_neighbor_service(), entity_id=_eid("Technology"))

    assert _labels(response) == [
        (1, "driven_by", "Technology", "Fed funds rate"),
        (1, "sector_member_of", "Technology", "Apple"),
    ]
    by_type = {edge.relation_type: edge for edge in response.edges}
    assert by_type["driven_by"].direction == "outgoing"
    assert by_type["sector_member_of"].direction == "incoming"


def test_an_undirected_edge_reads_the_same_from_either_end() -> None:
    service = _neighbor_service(
        edges=(_edge_row(CONTEXT_ALLOWED_1, "u", "co_occurs_with", "A", "B", directed=False),)
    )
    response = _neighbors(service, entity_id=_eid("B"))

    assert [edge.direction for edge in response.edges] == ["undirected"]
    assert _labels(response) == [(1, "co_occurs_with", "B", "A")]


def test_a_hidden_first_hop_cannot_reveal_a_visible_second_hop() -> None:
    """r4 is asserted only by a context the caller may not read, and r5, which
    they may read, hangs off it. Neither may appear: filtering only the final
    response would let the hidden edge decide what the second hop reaches."""
    response = _neighbors(_neighbor_service(), entity_id=_eid("Apple"), hops=3)

    assert response.error is None
    seen = {
        label
        for edge in response.edges
        for label in (edge.source.entity_key[1], edge.target.entity_key[1])
    }
    assert "HiddenCo" not in seen
    assert "Ghost" not in seen
    assert [edge.relation_type for edge in response.edges] == [
        "sector_member_of",
        "driven_by",
        "reported_at",
    ]


def test_the_visible_fact_is_served_when_walked_to_directly() -> None:
    """The control for the test above: r5 is not hidden, only unreachable
    through a hidden edge, so starting at HiddenCo (whose r4 stays hidden)
    still returns it."""
    response = _neighbors(_neighbor_service(), entity_id=_eid("HiddenCo"))

    assert [edge.relation_id for edge in response.edges] == ["r5"]


def _record_edge(relation_id: str, subject: str, record: str) -> Mapping[str, Any]:
    return project_context_entity_edge(
        context_id=CONTEXT_ALLOWED_1,
        relation_id=relation_id,
        relation_type="used",
        directed=True,
        subject_namespace=_NS,
        subject_name="instrument",
        subject_canonical_id=subject,
        object_namespace=CONTEXT_RECORD_NAMESPACE,
        object_name=CONTEXT_RECORD_NAME,
        object_canonical_id=record,
        recorded_from=_RECORDED,
    )


def test_an_end_that_is_a_context_is_authorized_like_the_asserting_one() -> None:
    """ADR-0108. The caller may read the passage that asserts all of these. One
    names a record they may not read, one a record that is gone, and one no
    record at all. None is served, walked through or counted against `limit`."""
    service = _neighbor_service(
        edges=(
            _record_edge("hidden", "A", context_record_key(CONTEXT_HIDDEN)),
            _record_edge("gone", "A", context_record_key("0" * 32)),
            _record_edge("malformed", "A", CONTEXT_ALLOWED_2),
            _record_edge("readable", "A", context_record_key(CONTEXT_ALLOWED_2)),
            _record_edge("through-hidden", "B", context_record_key(CONTEXT_HIDDEN)),
            _record_edge("through-readable", "C", context_record_key(CONTEXT_ALLOWED_2)),
        )
    )
    response = _neighbors(service, entity_id=_eid("A"), hops=2, limit=2)

    assert response.error is None and response.truncated is False
    assert [edge.relation_id for edge in response.edges] == ["readable", "through-readable"]


def test_as_of_is_half_open_and_leaves_out_unknown_validity() -> None:
    def types(**arguments: Any) -> list[str]:
        response = _neighbors(
            _neighbor_service(), entity_id=_eid("Apple"), hops=3, **arguments
        )
        assert response.error is None
        return [edge.relation_type for edge in response.edges]

    assert types() == ["sector_member_of", "driven_by", "reported_at"]
    # r2 is [Jan 1, Jun 1): still holding the instant before it ends ...
    assert types(as_of=_JUNE - _TICK) == ["sector_member_of", "driven_by"]
    # ... and gone at the instant it ends, so the walk cannot reach past Technology.
    assert types(as_of=_JUNE) == ["sector_member_of"]
    # Known from `valid_from` inclusive, and not a moment before.
    assert types(as_of=_JAN) == ["sector_member_of", "driven_by"]
    assert types(as_of=_JAN - _TICK) == []


def test_as_of_agrees_with_relations_as_of() -> None:
    """The service's interval rule and the one `supersede_relations` publishes
    for must not drift: each is checked against the other at the boundaries."""
    import polars as pl

    from stel.mcp_server.neighbors import edge_holds_at
    from stel.relation_validity import INSTANT_DTYPE, relations_as_of

    spans = [(None, None), (_JAN, None), (_JAN, _JUNE), (_JUNE, None)]
    frame = pl.DataFrame(
        {
            "i": list(range(len(spans))),
            "valid_from": [start for start, _ in spans],
            "valid_to": [end for _, end in spans],
        },
        schema={"i": pl.Int64, "valid_from": INSTANT_DTYPE, "valid_to": INSTANT_DTYPE},
    )
    instants = (_JAN, _JUNE, datetime(2026, 3, 1, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC))
    for instant in instants:
        expected = set(
            relations_as_of(frame, instant, include_unknown_validity=False)["i"].to_list()
        )
        got = {
            index
            for index, (start, end) in enumerate(spans)
            if edge_holds_at({"valid_from": start, "valid_to": end}, instant)
        }
        assert got == expected, instant


def test_without_as_of_unknown_validity_is_kept_and_reported() -> None:
    response = _neighbors(_neighbor_service(), entity_id=_eid("Fed funds rate"))

    unknown = next(edge for edge in response.edges if edge.relation_type == "reported_at")
    assert unknown.interval.validity_known is False
    assert unknown.interval.valid_from is None


def test_relation_types_keep_only_those_edges() -> None:
    response = _neighbors(
        _neighbor_service(),
        entity_id=_eid("Apple"),
        hops=3,
        relation_types=("sector_member_of", "reported_at"),
    )

    # `driven_by` is filtered out, so the walk cannot reach `reported_at` either.
    assert [edge.relation_type for edge in response.edges] == ["sector_member_of"]


def test_a_caller_without_access_gets_the_denial_search_gives() -> None:
    def denied(call: Any) -> Any:
        service, _ = _service(principal=Principal("intruder", tenant_id="other"))
        try:
            return call(service).error
        finally:
            service.close()

    search = denied(
        lambda service: service.search_context(
            SearchContextRequest(model="context_search", query="x", mode="text")
        )
    )
    neighbors = denied(
        lambda service: service.get_entity_neighbors(
            GetEntityNeighborsRequest(model="context_search", entity_id=_eid("Apple"))
        )
    )

    assert search is not None
    assert neighbors == search


def test_an_unknown_model_is_indistinguishable_from_a_denied_one() -> None:
    response = _neighbors(_neighbor_service(), model="nope", entity_id=_eid("Apple"))

    assert response.error is not None
    assert response.error.code is MCPErrorCode.NOT_FOUND_OR_DENIED


def test_a_denied_neighbors_request_logs_nothing() -> None:
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(
        principal=Principal("intruder", tenant_id="other"), repository=repository
    )
    response = _neighbors(service, entity_id=_eid("Apple"))

    assert response.error is not None
    assert repository.logged == []


def test_an_edge_whose_context_is_missing_or_mismatched_fails_closed() -> None:
    rows = dict(_fixture_rows())
    # CONTEXT_ALLOWED_2's chunk claims a document its registry row does not.
    rows["document_chunks"] = tuple(
        {**row, "document_id": DOC_HIDDEN} if row["context_id"] == CONTEXT_ALLOWED_2 else row
        for row in rows["document_chunks"]
    )
    rows["context_entity_edges"] = (
        _edge_row("9" * 32, "m1", "owns", "Apple", "Missing"),
        _edge_row(CONTEXT_ALLOWED_2, "m2", "owns", "Apple", "Mismatched"),
        _edge_row(CONTEXT_ALLOWED_1, "m3", "owns", "Apple", "Fine"),
    )
    service, _ = _service(repository=FakeRepository(rows))
    response = _neighbors(service, entity_id=_eid("Apple"))

    assert [edge.target.entity_key[1] for edge in response.edges] == ["Fine"]


def _hub(size: int) -> tuple[Mapping[str, Any], ...]:
    return tuple(
        _edge_row(CONTEXT_ALLOWED_1, f"h{n}", "linked_to", "Hub", f"Leaf{n:02d}")
        for n in range(size)
    )


def test_limit_truncates_deterministically_and_says_so() -> None:
    hub = _hub(8)

    def run(order: Sequence[Mapping[str, Any]], limit: int) -> Any:
        return _neighbors(_neighbor_service(edges=order), entity_id=_eid("Hub"), limit=limit)

    first = run(hub, 3)
    second = run(tuple(reversed(hub)), 3)

    assert first.truncated is True
    assert len(first.edges) == 3
    assert [edge.edge_id for edge in first.edges] == [edge.edge_id for edge in second.edges]
    fits = run(hub, 8)
    assert fits.truncated is False
    assert len(fits.edges) == 8


def test_the_server_ceiling_bounds_limit() -> None:
    response = _neighbors(
        _neighbor_service(
            edges=_hub(5), settings=ContextServerSettings(max_neighbor_edges=2)
        ),
        entity_id=_eid("Hub"),
        limit=200,
    )

    assert len(response.edges) == 2
    assert response.truncated is True


def test_a_cycle_ends_and_repeats_no_edge() -> None:
    ring = (
        _edge_row(CONTEXT_ALLOWED_1, "c1", "next", "A", "B"),
        _edge_row(CONTEXT_ALLOWED_1, "c2", "next", "B", "C"),
        _edge_row(CONTEXT_ALLOWED_1, "c3", "next", "C", "A"),
    )
    response = _neighbors(_neighbor_service(edges=ring), entity_id=_eid("A"), hops=3)

    assert response.truncated is False
    assert len({edge.edge_id for edge in response.edges}) == len(response.edges) == 3


def test_a_scan_limit_is_an_error_not_a_partial_graph() -> None:
    class Overflowing(FakeRepository):
        def read_rows(self, relation: str, **kwargs: Any) -> Any:
            return super().read_rows(relation, **kwargs)

        def read_admitted_rows(self, relation: str, **kwargs: Any) -> Any:
            if relation == "context_entity_edges":
                raise ContextRepositoryLimitError("too many rows")
            return super().read_admitted_rows(relation, **kwargs)

    response = _neighbors(
        _neighbor_service(repository=Overflowing(_fixture_rows())),
        entity_id=_eid("Apple"),
    )

    assert response.edges == ()
    assert response.error is not None
    assert response.error.code is MCPErrorCode.RESPONSE_LIMIT


def _neighbor_vocabularies() -> dict[str, Vocabulary]:
    terms = [VocabularyTerm(label="Apple"), VocabularyTerm(label="Technology")]
    return {_NS: Vocabulary(terms=terms)}


def test_a_declared_term_starts_the_walk() -> None:
    response = _neighbors(
        _neighbor_service(vocabularies=_neighbor_vocabularies()), term="Apple"
    )

    assert response.error is None
    assert _labels(response) == [(1, "sector_member_of", "Apple", "Technology")]


def test_an_undeclared_or_ambiguous_term_is_refused() -> None:
    undeclared = _neighbors(
        _neighbor_service(vocabularies=_neighbor_vocabularies()), term="Nokia"
    )
    assert undeclared.error is not None
    assert undeclared.error.code is MCPErrorCode.INVALID_REQUEST

    both = {**_neighbor_vocabularies(), "other": Vocabulary(terms=[VocabularyTerm(label="Apple")])}
    ambiguous = _neighbors(_neighbor_service(vocabularies=both), term="Apple")
    assert ambiguous.error is not None
    assert ambiguous.error.code is MCPErrorCode.INVALID_REQUEST
    assert "more than one vocabulary" in ambiguous.error.message

    none = _neighbors(_neighbor_service(), term="Apple")
    assert none.error is not None
    assert none.error.code is MCPErrorCode.CAPABILITY_UNAVAILABLE


def test_a_model_without_edges_says_so() -> None:
    service, _ = _service(with_edges=False)
    response = _neighbors(service, entity_id=_eid("Apple"))

    assert response.error is not None
    assert response.error.code is MCPErrorCode.CAPABILITY_UNAVAILABLE


def test_an_unknown_entity_is_an_empty_answer_not_an_error() -> None:
    response = _neighbors(_neighbor_service(), entity_id="7" * 32)

    assert response.error is None
    assert response.edges == ()
    assert response.start == ()


def test_neighbors_logs_the_call_with_its_tool_name() -> None:
    repository = FakeRepository({**_fixture_rows(), "context_entity_edges": _neighbor_edges()})
    _neighbors(_neighbor_service(repository=repository), entity_id=_eid("Apple"))

    row = repository.logged[-1]
    assert row["tool"] == "get_entity_neighbors"
    assert row["result_count"] == 1
    assert row["returned_chunk_ids"] == [CHUNK_ALLOWED_1]


def test_a_request_names_exactly_one_start_and_a_timezone() -> None:
    cases: tuple[dict[str, Any], ...] = (
        {},
        {"entity_id": _eid("Apple"), "term": "Apple"},
        {"entity_id": "not-an-id"},
        {"entity_id": _eid("Apple"), "hops": 4},
        {"entity_id": _eid("Apple"), "as_of": datetime(2026, 1, 1)},
    )
    for arguments in cases:
        with pytest.raises(ValueError):
            GetEntityNeighborsRequest.model_validate({"model": "context_search", **arguments})


# ---- issue #874: scan limits and the query log must not disclose ----------


def _hub_edges(context_id: str, count: int) -> tuple[Mapping[str, Any], ...]:
    return tuple(
        _edge_row(context_id, f"hub{i}", "x", "HubCo", f"Leaf{i}", valid_from=_JAN)
        for i in range(count)
    )


def _limited_neighbors(edges: Sequence[Mapping[str, Any]], entity: str) -> Any:
    service = _neighbor_service(
        edges=edges, settings=ContextServerSettings(max_scan_rows=5)
    )
    return _neighbors(service, entity_id=_eid(entity))


def test_a_hidden_hub_over_the_scan_limit_answers_as_an_unknown_entity() -> None:
    """Issue #874 (MCP-06): `response_limit` for a hidden hub, against an empty
    answer for an unknown one, confirmed that the hub exists."""
    edges = (*_neighbor_edges(), *_hub_edges(CONTEXT_HIDDEN, 6))

    hidden = _limited_neighbors(edges, "HubCo")
    unknown = _limited_neighbors(edges, "NoSuchCo")

    assert hidden.error is None
    assert hidden.model_dump() == unknown.model_dump()


def test_a_hidden_hub_term_over_the_scan_limit_answers_as_unknown() -> None:
    """Issue #874: a `term` start scans the same unauthorized edges."""
    vocab = {_NS: Vocabulary(terms=[VocabularyTerm(label="HubCo")])}
    edges = (*_neighbor_edges(), *_hub_edges(CONTEXT_HIDDEN, 6))
    service = _neighbor_service(
        edges=edges,
        vocabularies=vocab,
        settings=ContextServerSettings(max_scan_rows=5),
    )

    response = _neighbors(service, term="HubCo")

    assert response.error is None
    assert response.edges == ()


def test_a_readable_hub_over_the_scan_limit_still_reports_the_limit() -> None:
    """The limit is unchanged for rows the caller can read."""
    edges = (*_neighbor_edges(), *_hub_edges(CONTEXT_ALLOWED_1, 6))

    response = _limited_neighbors(edges, "HubCo")

    assert response.error is not None
    assert response.error.code is MCPErrorCode.RESPONSE_LIMIT


def _lineage_of_document(rows: Mapping[str, Any], document_id: str) -> Any:
    service, _ = _service(
        repository=FakeRepository(rows),
        settings=ContextServerSettings(max_scan_rows=5),
    )
    try:
        return service.get_context_lineage(
            GetContextLineageRequest(
                model="context_search",
                reference_type=LineageReferenceType.DOCUMENT,
                reference_id=document_id,
            )
        )
    finally:
        service.close()


def _rows_with_big_document(tenant: str) -> dict[str, Any]:
    rows = dict(_fixture_rows())
    rows["document_registry"] = (
        *rows["document_registry"],
        _registry("d" * 32, "e" * 32, tenant=tenant, source_version="v1"),
    )
    rows["document_chunks"] = (
        *rows["document_chunks"],
        *(
            _chunk(
                "d" * 32,
                "e" * 32,
                f"{i:032x}",
                f"{i + 100:032x}",
                index=i,
                tenant=tenant,
                text="bulk",
            )
            for i in range(1, 7)
        ),
    )
    return rows


def test_a_hidden_document_over_the_scan_limit_answers_as_unknown() -> None:
    """Issue #874 (MCP-06): lineage of a hidden 6-chunk document hit the scan
    limit before any row was authorized."""
    rows = _rows_with_big_document("restricted")

    hidden = _lineage_of_document(rows, "d" * 32)
    unknown = _lineage_of_document(rows, "f" * 32)

    assert hidden.error is not None
    assert hidden.error.code is MCPErrorCode.NOT_FOUND_OR_DENIED
    assert hidden.model_dump() == unknown.model_dump()


def test_a_readable_document_over_the_scan_limit_still_reports_the_limit() -> None:
    rows = _rows_with_big_document("research")

    response = _lineage_of_document(rows, "d" * 32)

    assert response.error is not None
    assert response.error.code is MCPErrorCode.RESPONSE_LIMIT


_FREE_TEXT_TERM = "Tell-tale Free Text Term"


def _logged_neighbors(*, capture: bool, hidden_term: bool) -> Mapping[str, Any]:
    vocab = {_NS: Vocabulary(terms=[VocabularyTerm(label="Apple")])}
    rows = dict(_fixture_rows())
    rows["context_entity_edges"] = _neighbor_edges()
    repository = FakeRepository(rows, capture_query_text=capture)
    service, _ = _service(repository=repository, vocabularies=vocab)
    term = _FREE_TEXT_TERM if hidden_term else "Apple"
    _neighbors(service, term=term)
    return repository.logged[-1]


@pytest.mark.parametrize("hidden_term", [False, True], ids=["served", "refused"])
def test_a_neighbors_term_is_not_logged_verbatim_when_capture_is_off(
    hidden_term: bool,
) -> None:
    """Issue #874 (MCP-10): `target_id` held the caller's free text."""
    row = _logged_neighbors(capture=False, hidden_term=hidden_term)
    term = _FREE_TEXT_TERM if hidden_term else "Apple"

    assert term not in json.dumps(row, default=str)
    assert row["query_text"] is None
    assert row["query_fingerprint"] == query_fingerprint(term)


def test_a_neighbors_term_is_logged_under_capture_query_text() -> None:
    row = _logged_neighbors(capture=True, hidden_term=False)

    assert row["query_text"] == "Apple"
    assert row["target_id"] is None


# ─── the org's sharing policy (issue #1070, ADR-0083) ──────────────────────

_ORG_SHARING = """\
version: sharing_policy/v1
# distinctive-comment
rules:
  - {id: b, direction: out, action: deny, match: {session: [s-1]}}
  - {id: a, direction: out, action: allow, access_groups: [platform]}
"""


def _sharing_policy(service: ContextService) -> GetSharingPolicyResponse:
    try:
        return service.get_sharing_policy(GetSharingPolicyRequest())
    finally:
        service.close()


def test_the_policy_is_served_as_what_it_says_with_its_version() -> None:
    policy = parse_sharing_policy(_ORG_SHARING, layer="org", origin=Path("sharing.yml"))
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(org_policy=policy, repository=repository)

    response = _sharing_policy(service)

    assert response.error is None and response.problem is None
    assert response.policy_version == policy.policy_version
    assert response.policy == {
        "version": "sharing_policy/v1",
        "rules": [
            {"id": "a", "direction": "out", "action": "allow", "access_groups": ["platform"]},
            {"id": "b", "direction": "out", "action": "deny", "match": {"session": ["s-1"]}},
        ],
    }
    (row,) = repository.logged
    assert (row["tool"], row["principal_id"]) == ("get_sharing_policy", "local-user")


@pytest.mark.parametrize("known", [True, False], ids=["reads-nothing", "no-principal"])
def test_the_policy_is_refused_to_a_caller_the_other_tools_refuse(known: bool) -> None:
    """It names access groups and session ids. The refusal does not say whether
    there is a policy, and leaves no log row."""
    repository = FakeRepository(_fixture_rows())
    service, _ = _service(
        org_policy=parse_sharing_policy(_ORG_SHARING, layer="org", origin=Path("sharing.yml")),
        principal=Principal("stranger"),
        repository=repository,
    )
    if not known:
        service._principal_resolver = StaticPrincipalResolver(None)

    response = _sharing_policy(service)

    assert response.error is not None
    assert response.error.code is (
        MCPErrorCode.NOT_FOUND_OR_DENIED if known else MCPErrorCode.MISSING_PRINCIPAL
    )
    assert (response.policy, response.policy_version, response.problem) == (None, None, None)
    assert repository.logged == []


@pytest.mark.parametrize(
    ("text", "personal", "expected"),
    [
        (None, False, "missing"),
        (_ORG_SHARING + "distinctive-key: 1\n", False, "invalid"),
        # A personal project's file is the person's own rules, not an org's.
        (_ORG_SHARING, True, "missing"),
    ],
    ids=["none", "invalid", "personal"],
)
def test_a_project_with_no_usable_org_policy_still_serves(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    text: str | None,
    personal: bool,
    expected: str,
) -> None:
    if text is not None:
        (tmp_path / "sharing.yml").write_text(text, encoding="utf-8")

    assert _load_org_policy(tmp_path, personal=personal) == expected

    # The operator is told what is wrong, without the file's own text.
    assert ("Nothing can be shared" in caplog.text) is (expected == "invalid")
    assert "distinctive" not in caplog.text
