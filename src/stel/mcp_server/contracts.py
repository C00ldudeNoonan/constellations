from __future__ import annotations

import re
from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Any, Final, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

MCP_CONTEXT_SCHEMA_VERSION: Final = "mcp_context/v2"
_STABLE_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_STRICT_CONFIG = ConfigDict(extra="forbid", frozen=True)

type JsonScalar = str | int | float | bool | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]
type FilterScalar = str | int | float | bool | date | datetime


class MCPErrorCode(StrEnum):
    MISSING_PRINCIPAL = "missing_principal"
    NOT_FOUND_OR_DENIED = "not_found_or_denied"
    ARTIFACT_UNAVAILABLE = "artifact_unavailable"
    CAPABILITY_UNAVAILABLE = "capability_unavailable"
    INVALID_REQUEST = "invalid_request"
    RESPONSE_LIMIT = "response_limit"
    TIMEOUT = "timeout"
    BUSY = "busy"
    INTERNAL = "internal"


class ToolError(BaseModel):
    model_config = _STRICT_CONFIG

    code: MCPErrorCode
    message: str
    retryable: bool = False


class FilterOperator(StrEnum):
    EQUAL = "eq"
    NOT_EQUAL = "ne"
    LESS_THAN = "lt"
    LESS_THAN_OR_EQUAL = "le"
    GREATER_THAN = "gt"
    GREATER_THAN_OR_EQUAL = "ge"
    IN = "in"
    ARRAY_CONTAINS_ANY = "array_contains_any"


# Spellings a caller may send for an operator, normalized to the canonical one
# on input. `ge`/`le` stay canonical: they are what `list_context_models`
# advertises, what the query log records, and what the CLI and every store map
# accept, so an alias adds a way to say it without a second operator to support.
_OPERATOR_ALIASES: Final = {
    "gte": FilterOperator.GREATER_THAN_OR_EQUAL,
    "lte": FilterOperator.LESS_THAN_OR_EQUAL,
}


def _canonical_operator(value: object) -> object:
    if isinstance(value, str):
        return _OPERATOR_ALIASES.get(value, value)
    return value


class BusinessFilter(BaseModel):
    model_config = _STRICT_CONFIG

    field: str = Field(min_length=1, max_length=128)
    operator: Annotated[FilterOperator, BeforeValidator(_canonical_operator)] = (
        FilterOperator.EQUAL
    )
    value: FilterScalar | tuple[FilterScalar, ...]

    @model_validator(mode="after")
    def _validate_value_shape(self) -> BusinessFilter:
        if self.operator in {FilterOperator.IN, FilterOperator.ARRAY_CONTAINS_ANY}:
            if not isinstance(self.value, tuple) or not self.value:
                raise ValueError(f"{self.operator.value} filters require one or more values")
        elif isinstance(self.value, tuple):
            raise ValueError("scalar filters accept exactly one value")
        return self


# Which side of a personal server an entry came from (ADR-0082).
type ContextScope = Literal["personal", "group"]


class EntityExpansion(StrEnum):
    """How far a declared term scope reaches past the term itself (issue #628).

    `NONE` is the default because expansion changes what a search means: a
    caller that asked for one term and silently received its children cannot
    tell the difference, which is the behaviour the issue forbids.
    """

    NONE = "none"
    NARROWER = "narrower"
    BROADER = "broader"


class EntityScope(BaseModel):
    """Restrict a search to chunks linked to declared vocabulary terms.

    Exactly one of `entity_class` (terms in that class or its subclasses) or
    `term` (one term, optionally expanded through `broader`). Both name
    *declared* things: a scope naming something the project does not declare
    is refused rather than quietly matching nothing, because an empty result
    and an undeclared class are different answers to an agent.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    # Authored as `class:` to match `vocabularies:` term syntax; `class` is a
    # Python keyword, so the attribute carries the same name it does on
    # `VocabularyTerm`.
    entity_class: str | None = Field(
        default=None, alias="class", min_length=1, max_length=128
    )
    term: str | None = Field(default=None, min_length=1, max_length=256)
    expand: EntityExpansion = EntityExpansion.NONE

    @model_validator(mode="after")
    def _validate_target(self) -> EntityScope:
        if (self.entity_class is None) == (self.term is None):
            raise ValueError("an entity scope names exactly one of class or term")
        if self.entity_class is not None and self.expand is not EntityExpansion.NONE:
            # A class is already a set of terms; expanding it would mean
            # walking every member's hierarchy, which is a different and much
            # larger request than the issue asks for. Refused rather than
            # ignored, so a caller is never told something it did not ask.
            raise ValueError("expand applies to a term scope, not a class scope")
        return self


class MatchedTerm(BaseModel):
    """Why one result satisfied the request's entity scope (issue #628).

    Present on every result of a scoped search, so an agent can tell an exact
    hit from one reached through the hierarchy without comparing the result's
    entities against its own request.
    """

    model_config = _STRICT_CONFIG

    namespace: str
    # The term the chunk is actually linked to, which is not the requested
    # term when `relation` is anything but `exact`.
    label: str
    # What the caller asked for: the class name, or the term.
    requested: str
    relation: Literal["exact", "narrower", "broader", "class_member"]


class AppliedEntityScope(BaseModel):
    """What the request's entity scope resolved to, and what it cost.

    Reported on every scoped response rather than only when expansion
    happened: "nothing was expanded" is itself the answer to "did a narrower
    term reach me", and a caller should not have to infer it from absence.
    """

    model_config = _STRICT_CONFIG

    requested_class: str | None = None
    requested_term: str | None = None
    expand: EntityExpansion = EntityExpansion.NONE
    # Every declared label the scope accepts, including the requested term.
    accepted_terms: tuple[str, ...] = ()
    # The subset reached by expansion — empty under `expand: none`. An agent
    # reading only this field can tell whether the hierarchy was walked.
    expanded_terms: tuple[str, ...] = ()
    # Hits the caller could read that the scope excluded. A scoped search
    # filters after retrieval (see ADR-0025), so this is how a caller learns
    # that a short result set means "the scope was narrow", not "the corpus
    # is thin" — and that raising `candidate_limit` may return more.
    results_excluded: int = 0


class ScopeReport(BaseModel):
    """What one scope contributed to a response that asked it (ADR-0082).

    `missing` is how an unreachable or refusing group server shows: the call
    still answers from the other scope, and `error` says why this one did not.

    For a search, `result_count` is how many hits this scope answered with, up
    to the request's `limit`. A merged list may keep fewer of them, which the
    labels on its hits already say.
    """

    model_config = _STRICT_CONFIG

    scope: ContextScope
    # The model asked, for a search; null for the catalog, which names none.
    model: str | None = None
    status: Literal["answered", "missing"]
    result_count: int = 0
    degraded: bool = False
    entity_scope_applied: AppliedEntityScope | None = None
    text_no_match_reason: str | None = None
    error: ToolError | None = None


class ContextField(BaseModel):
    model_config = _STRICT_CONFIG

    name: str
    data_type: str
    nullable: bool
    description: str


class FilterCapability(BaseModel):
    model_config = _STRICT_CONFIG

    field: str
    data_type: str
    operators: tuple[FilterOperator, ...]


class RetrievalCapability(BaseModel):
    model_config = _STRICT_CONFIG

    modes: tuple[str, ...]
    consistency: str
    filter_fields: tuple[FilterCapability, ...]


class ContextModelSummary(BaseModel):
    model_config = _STRICT_CONFIG

    name: str
    description: str | None
    contract: Literal["agent_context/v1"]
    grain: Literal["document_chunks"]
    access: Literal["public", "governed"]
    schema_fields: tuple[ContextField, ...]
    retrieval: RetrievalCapability
    freshness: str
    last_successful_materialization: datetime | None
    entity_types: tuple[str, ...] = ()
    # Null from a server with no `mcp-upstream`. Additive within
    # `mcp_context/v2`, like `scopes` below (ADR-0008, ADR-0082).
    scope: ContextScope | None = None


class ListContextModelsRequest(BaseModel):
    model_config = _STRICT_CONFIG

    schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION
    limit: int = Field(default=20, ge=1, le=100)
    cursor: str | None = Field(default=None, max_length=4096)


class ListContextModelsResponse(BaseModel):
    model_config = _STRICT_CONFIG

    schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION
    models: tuple[ContextModelSummary, ...] = ()
    next_cursor: str | None = None
    error: ToolError | None = None
    # One entry per scope this page asked; empty with no `mcp-upstream`.
    scopes: tuple[ScopeReport, ...] = ()


type SearchDetail = Literal["titles", "lean", "full"]
type SearchGroupBy = Literal["document", "chunk"]


class SearchContextRequest(BaseModel):
    model_config = _STRICT_CONFIG

    schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION
    model: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=32_768)
    mode: Literal["vector", "text", "hybrid"] = "hybrid"
    limit: int = Field(default=10, ge=1, le=100)
    # Candidates each retrieval mode fetches before fusion, matching the
    # `--candidate-limit` CLI flag's bounds (issue #525). Unset keeps the
    # portable default, which scales with `limit`. Raising it deepens what
    # hybrid fusion has to work with; it does not change how many results
    # come back, which is `limit`.
    candidate_limit: int | None = Field(default=None, ge=1, le=1000)
    filters: tuple[BusinessFilter, ...] = ()
    # Restrict results to chunks linked to declared vocabulary terms (issue
    # #628). Unlike `filters`, which compile into the store's prefilter, this
    # is applied after retrieval against the entity links a hit already
    # carries; ADR-0025 records why, and `AppliedEntityScope.results_excluded`
    # is how a caller sees the consequence.
    entity_scope: EntityScope | None = None
    # How much provenance each result carries (issue #812). `lean` is the
    # default because most reads want the passage and where it came from, not
    # the per-chunk lineage block, whose `resources` list repeats verbatim on
    # every result. `get_context_lineage` answers the deep question for one
    # chunk; `full` inlines the block on every result. `titles` is less than
    # `lean`: which document, and where in it (issue #1154).
    detail: SearchDetail = "lean"
    # Less of each row, or of the list, than the server would give (issue
    # #1154). None of them can ask for more: the service refuses one above its
    # own cap. Applied by the server that receives the call and never sent to a
    # group server, whose hits are cut to the same lengths here (ADR-0109).
    snippet_chars: int | None = Field(default=None, ge=0)
    max_entities: int | None = Field(default=None, ge=0)
    response_budget_chars: int | None = Field(default=None, ge=1)
    # Which side `model` names, and a group model to ask the same question of
    # and merge with (ADR-0082). Read by the server that receives the call and
    # never sent to a group server: see `upstream.NEVER_SENT`.
    scope: ContextScope = "personal"
    group_model: str | None = Field(default=None, min_length=1, max_length=128)
    # The most results one document may take, and what a text or vector ranking
    # is ordered by (ADR-0110). Sent to a group server only when the caller set
    # them: see `upstream.LATER_ARGUMENTS`.
    max_chunks_per_document: int | None = Field(default=None, ge=1, le=100)
    group_by: SearchGroupBy = "document"


class ContextEntity(BaseModel):
    model_config = _STRICT_CONFIG

    namespace: str
    name: str
    entity_id: str
    entity_key: JsonValue
    dbt_unique_id: str | None
    relationship_type: str
    confidence: float | None


class ContextInterval(BaseModel):
    model_config = _STRICT_CONFIG

    validity_known: bool
    valid_from: datetime | None
    valid_to: datetime | None
    recorded_from: datetime
    recorded_to: datetime | None


class FreshnessDescriptor(BaseModel):
    model_config = _STRICT_CONFIG

    status: str
    source_updated_at: datetime | None
    source_observed_at: datetime | None
    freshness_checked_at: datetime | None
    refresh_due_at: datetime | None
    stale_after: datetime | None


class CitationDescriptor(BaseModel):
    model_config = _STRICT_CONFIG

    source_uri: str | None = None
    chunk_index: int | None = None
    page_number: int | None = None
    section_path: tuple[str, ...] | None = None
    char_start: int | None = None
    char_end: int | None = None
    speaker: str | None = None
    start_seconds: float | None = None
    end_seconds: float | None = None
    extra: JsonValue = None


class CompactLineage(BaseModel):
    model_config = _STRICT_CONFIG

    resources: tuple[str, ...]
    upstream_unique_id: str
    invocation_id: str
    parser_identity: str | None
    transform_identity: str | None
    provider_identity: str | None
    model_identity: str | None
    prompt_fingerprint: str | None
    schema_fingerprint: str | None
    provenance_fingerprint: str
    search_index_unique_id: str
    store_type: str


class SearchContextResult(BaseModel):
    model_config = _STRICT_CONFIG

    rank: int
    score: float
    document_id: str
    document_version_id: str
    context_id: str
    chunk_id: str
    # Only in a `detail: titles` row, where it is the `title` attribute the
    # model declares `returned: true`, or null when it declares none. Other
    # rows have it in `attributes`, and no `title` key (issue #1154).
    title: str | None = None
    # These four have defaults because a `titles` row leaves them out.
    snippet: str = ""
    snippet_truncated: bool = False
    source_version: str = ""
    entities: tuple[ContextEntity, ...] = ()
    citation: CitationDescriptor
    # Present only under `detail: full`, null under `lean` (mcp_context/v2,
    # issue #812). Null means "not requested", never "unknown": the response's
    # own `detail` says which.
    interval: ContextInterval | None = None
    freshness: FreshnessDescriptor | None = None
    lineage: CompactLineage | None = None
    # The attributes the model declares `returned: true`, which the catalog
    # already advertises and callers already filter on (issue #524). Without
    # them a hit cannot say which symbol, form or section it came from, so an
    # agent can scope a search to one ticker and be unable to label the answer.
    #
    # Additive within `mcp_context/v2`, and defaulted: a model that declares
    # none produces the response it produced before. See
    # `docs/adr/0008-mcp-hits-carry-declared-attributes.md` for why this is not
    # a v2.
    attributes: dict[str, JsonValue] = Field(default_factory=dict)
    # Why this result satisfied the request's `entity_scope`, empty on an
    # unscoped search (issue #628). Additive and defaulted, like `attributes`
    # above and for the same reason — see ADR-0008.
    matched_terms: tuple[MatchedTerm, ...] = ()
    served_model: str | None = None
    served_generation: str | None = None
    # Null from a server with no `mcp-upstream`. `score` means something only
    # against hits of the same scope.
    scope: ContextScope | None = None
    # Position in its own scope's list, on a merged search only; `rank` is then
    # the position in the merged one.
    scope_rank: int | None = None
    # At least this many more chunks of the document were among the candidates,
    # are readable by this caller and satisfy the entity scope, and are not in
    # `results`. Null when nobody counted: the index declares no document id,
    # or an older group server answered.
    more_chunks_matched: int | None = None


# What a `detail: titles` row says, besides a `title` that may be null. The ids
# are what `get_document` and `get_context_lineage` take, and what transcript
# capture reads.
_TITLE_ROW_KEYS: Final = (
    "rank",
    "score",
    "document_id",
    "document_version_id",
    "context_id",
    "chunk_id",
    "title",
    "citation",
    "scope",
    "scope_rank",
    "more_chunks_matched",
)


def _title_row(row: dict[str, Any]) -> dict[str, Any]:
    kept = {
        key: row.get(key)
        for key in _TITLE_ROW_KEYS
        if key == "title" or row.get(key) is not None
    }
    citation = row.get("citation") or {}
    return kept | {
        "citation": {k: value for k, value in citation.items() if value is not None}
    }


class SearchContextResponse(BaseModel):
    model_config = _STRICT_CONFIG

    schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION
    results: tuple[SearchContextResult, ...] = ()
    # The detail level the results were built at, echoed so a reader of a
    # stored response can tell a lean `null` from a missing one.
    detail: SearchDetail = "lean"
    # The pinned generation's own status, not inferred from `results`: a
    # degraded index can answer "nothing matched" exactly as a ready one
    # does, and without this field that reader has no way to tell a stale
    # answer from a healthy one (issue #617, ask 3). False/None on an error
    # response, where there is no lease to ask. Additive to `mcp_context/v2`
    # rather than a v2, per the precedent ADR-0008 set for `attributes`.
    degraded: bool = False
    # What the request's `entity_scope` resolved to, None when unscoped
    # (issue #628).
    entity_scope_applied: AppliedEntityScope | None = None
    safe_error_code: str | None = None
    # `no_searchable_terms` when the index's tokenizer keeps no word of the
    # query, so the text channel could match nothing; hybrid may still have
    # vector results. A string and not a Literal, so that a server one reason
    # ahead can still be read (issue #1157; additive, per ADR-0008).
    text_no_match_reason: str | None = None
    error: ToolError | None = None
    # One entry per scope the call asked; empty with no `mcp-upstream`. On a
    # merged search the fields above describe the personal half, and this
    # is where the group's half says the same of itself.
    scopes: tuple[ScopeReport, ...] = ()
    # Whether `response_budget_chars` cost rows, and how many. Counted among
    # the rows this caller would have received without it, so it says nothing
    # of any other. Absent, not null, when the call set no budget.
    truncated: bool | None = None
    rows_dropped: int | None = None

    # No return annotation: pydantic would publish it as the output schema in
    # place of the fields above.
    @model_serializer(mode="wrap")
    def _leave_out_what_was_not_asked_for(self, handler: SerializerFunctionWrapHandler):  # noqa: ANN202
        """Keys that exist only for a caller who asked (issue #1154), so that a
        call that does not is answered with the bytes it always was."""
        body = handler(self)
        if self.truncated is None:
            body.pop("truncated", None)
            body.pop("rows_dropped", None)
        if self.detail == "titles":
            return body | {"results": [_title_row(row) for row in body.get("results", ())]}
        for row in body.get("results", ()):
            row.pop("title", None)
        return body


class GetDocumentRequest(BaseModel):
    model_config = _STRICT_CONFIG

    schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION
    model: str = Field(min_length=1, max_length=128)
    document_id: str
    document_version_id: str
    limit: int = Field(default=20, ge=1, le=100)
    cursor: str | None = Field(default=None, max_length=4096)
    scope: ContextScope = "personal"

    @field_validator("document_id", "document_version_id")
    @classmethod
    def _validate_stable_id(cls, value: str) -> str:
        if not _STABLE_ID_PATTERN.fullmatch(value):
            raise ValueError("stable IDs must be 32 lowercase hexadecimal characters")
        return value


class DocumentSource(BaseModel):
    model_config = _STRICT_CONFIG

    source_system: str
    source_key: str
    source_uri: str | None
    source_version: str
    source_content_hash: str


class DocumentChunk(BaseModel):
    model_config = _STRICT_CONFIG

    context_id: str
    chunk_id: str
    chunk_index: int
    text: str
    text_truncated: bool
    citation: CitationDescriptor
    entities: tuple[ContextEntity, ...]


class GetDocumentResponse(BaseModel):
    model_config = _STRICT_CONFIG

    schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION
    document_id: str | None = None
    document_version_id: str | None = None
    source: DocumentSource | None = None
    interval: ContextInterval | None = None
    freshness: FreshnessDescriptor | None = None
    lineage: CompactLineage | None = None
    chunks: tuple[DocumentChunk, ...] = ()
    next_cursor: str | None = None
    error: ToolError | None = None
    scope: ContextScope | None = None


class LineageReferenceType(StrEnum):
    DOCUMENT = "document"
    DOCUMENT_VERSION = "document_version"
    CONTEXT = "context"
    CHUNK = "chunk"
    SEARCH_RESULT = "search_result"


class GetContextLineageRequest(BaseModel):
    model_config = _STRICT_CONFIG

    schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION
    model: str = Field(min_length=1, max_length=128)
    reference_type: LineageReferenceType
    reference_id: str
    scope: ContextScope = "personal"

    @field_validator("reference_id")
    @classmethod
    def _validate_reference_id(cls, value: str) -> str:
        if not _STABLE_ID_PATTERN.fullmatch(value):
            raise ValueError("stable IDs must be 32 lowercase hexadecimal characters")
        return value


class ContextLineageRecord(BaseModel):
    model_config = _STRICT_CONFIG

    document_id: str
    document_version_id: str
    context_id: str
    chunk_id: str
    source: DocumentSource
    citation: CitationDescriptor
    entities: tuple[ContextEntity, ...]
    lineage: CompactLineage
    scope: ContextScope | None = None


class GetContextLineageResponse(BaseModel):
    model_config = _STRICT_CONFIG

    schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION
    record: ContextLineageRecord | None = None
    error: ToolError | None = None


class EdgeDirection(StrEnum):
    """An edge's orientation relative to the entity it was reached from."""

    OUTGOING = "outgoing"
    INCOMING = "incoming"
    UNDIRECTED = "undirected"


class GraphEntity(BaseModel):
    model_config = _STRICT_CONFIG

    namespace: str
    name: str
    entity_id: str
    entity_key: JsonValue


class EntityEdge(BaseModel):
    """One asserted fact between two entities, with the passage that asserts it.

    `source` is the entity the walk reached the edge from and `target` the one it
    leads to, so a caller can follow `target` without reading `direction`;
    `direction` says whether the fact itself points from `source` to `target`,
    the other way, or is symmetric. `document_id`, `document_version_id`,
    `context_id` and `citation` come from the authorized context row, never from
    the edge table.
    """

    model_config = _STRICT_CONFIG

    edge_id: str
    hop: int
    relation_type: str
    direction: EdgeDirection
    source: GraphEntity
    target: GraphEntity
    relation_id: str
    confidence: float | None
    interval: ContextInterval
    context_id: str
    document_id: str
    document_version_id: str
    citation: CitationDescriptor


class GetEntityNeighborsRequest(BaseModel):
    """Entity-neighborhood request: exactly one of `entity_id` or `term`."""

    model_config = _STRICT_CONFIG

    schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION
    model: str = Field(min_length=1, max_length=128)
    entity_id: str | None = None
    term: str | None = Field(default=None, min_length=1, max_length=256)
    hops: int = Field(default=1, ge=1, le=3)
    relation_types: tuple[str, ...] = Field(default=(), max_length=32)
    as_of: datetime | None = None
    limit: int = Field(default=25, ge=1, le=200)
    scope: ContextScope = "personal"

    @field_validator("entity_id")
    @classmethod
    def _validate_entity_id(cls, value: str | None) -> str | None:
        if value is not None and not _STABLE_ID_PATTERN.fullmatch(value):
            raise ValueError("stable IDs must be 32 lowercase hexadecimal characters")
        return value

    @field_validator("as_of")
    @classmethod
    def _validate_as_of(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        return value

    @model_validator(mode="after")
    def _validate_target(self) -> GetEntityNeighborsRequest:
        if (self.entity_id is None) == (self.term is None):
            raise ValueError("name exactly one of entity_id or term")
        return self


class GetEntityNeighborsResponse(BaseModel):
    """The edges within `hops` of the start entity.

    `truncated` is True whenever authorized edges were withheld to honor `limit`,
    so a short list is never mistaken for the whole neighborhood. `edges` are
    ordered by hop, then relation type, then entity ids, so two calls over the
    same data agree.
    """

    model_config = _STRICT_CONFIG

    schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION
    start: tuple[GraphEntity, ...] = ()
    edges: tuple[EntityEdge, ...] = ()
    hops: int | None = None
    as_of: datetime | None = None
    truncated: bool = False
    error: ToolError | None = None
    scope: ContextScope | None = None


class GetSharingPolicyRequest(BaseModel):
    model_config = _STRICT_CONFIG

    schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION


class GetSharingPolicyResponse(BaseModel):
    """The org's sharing policy, or why this server has none (ADR-0083).

    `policy` is a `sharing_policy/v1` document, typed as plain JSON on purpose:
    a client reads this response leniently, and a typed policy would then lose
    an unknown matcher without a word. The client validates it strictly instead
    (`config/sharing.py`), and compares `policy_version` with its own hash.
    """

    model_config = _STRICT_CONFIG

    schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION
    policy_version: str | None = None
    policy: dict[str, JsonValue] | None = None
    problem: Literal["missing", "invalid", "unreadable"] | None = None
    error: ToolError | None = None
