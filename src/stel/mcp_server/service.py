from __future__ import annotations

import base64
import contextvars
import json
import logging
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Any, Literal, Protocol, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..adapters import adapter_supports_identity_scoped_connection
from ..adapters.base import (
    OPERATOR_IDENTITY,
    ReadPredicate,
    ReadPredicateOperator,
    WarehouseIdentity,
)
from ..agent_context import (
    FreshnessStatus,
    canonical_entity_key,
    citation_locator,
    freshness_status,
)
from ..append_log import query_fingerprint
from ..config.class_hierarchy import class_ancestors
from ..config.sharing import (
    SHARING_POLICY_FILENAME,
    SharingPolicy,
    SharingPolicyError,
    load_sharing_policy,
    sharing_policy_document,
)
from ..document_order import document_key, interleave_documents, page_by_document
from ..retrieval.servability import (
    DEFAULT_CONTEXT_TIMEOUT_SECONDS,
    MAX_CONTEXT_TIMEOUT_SECONDS,
)
from ..search import (
    GROUPS_RANK_DOCUMENTS,
    HYBRID_RANKS_DOCUMENTS,
    SearchError,
    SearchFilter,
    SearchFilterOperator,
    SearchGrouping,
    SearchMode,
    SearchOutcome,
    SearchRequest,
    SearchResult,
    SearchSession,
    _search_group,
    json_value,
    search,
)
from ..timing import PhaseTimings
from .authorization import (
    AuthorizationError,
    AuthorizationProvider,
    ClaimAuthorizationProvider,
    EnvironmentPrincipalResolver,
    Principal,
    PrincipalResolver,
)
from .catalog import ArtifactCatalog, ContextResource
from .contracts import (
    AppliedEntityScope,
    BusinessFilter,
    CitationDescriptor,
    CompactLineage,
    ContextEntity,
    ContextInterval,
    ContextLineageRecord,
    ContextScope,
    DocumentChunk,
    DocumentSource,
    EntityEdge,
    EntityExpansion,
    EntityScope,
    FreshnessDescriptor,
    GetContextLineageRequest,
    GetContextLineageResponse,
    GetDocumentRequest,
    GetDocumentResponse,
    GetEntityNeighborsRequest,
    GetEntityNeighborsResponse,
    GetSharingPolicyRequest,
    GetSharingPolicyResponse,
    GraphEntity,
    LineageReferenceType,
    ListContextModelsRequest,
    ListContextModelsResponse,
    MatchedTerm,
    MCPErrorCode,
    ScopeReport,
    SearchContextRequest,
    SearchContextResponse,
    SearchContextResult,
    SearchDetail,
    ToolError,
)
from .federation import interleave
from .grants import (
    DEFAULT_GRANT_TTL_SECONDS,
    GrantAuthorizationProvider,
    GrantConfigurationError,
    GrantWarehouseIdentityResolver,
    OperatorWarehouseIdentityResolver,
    WarehouseGrantStore,
    WarehouseIdentityResolver,
)
from .neighbors import edge_contexts, edge_direction, edge_holds_at, edge_sort_key
from .repository import (
    ContextRepository,
    ContextRepositoryError,
    ContextRepositoryLimitError,
    WarehouseContextRepository,
)
from .serving_state import freshness as serving_freshness
from .serving_state import read_activations
from .shortening import shortened, with_rows_dropped
from .upstream import GroupContext, HttpGroupContext, UpstreamFailure


class ContextServerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_results: int = Field(default=20, ge=1, le=100)
    # Ceiling on `search_context`'s `candidate_limit` (issue #525). A caller
    # asking for more candidates asks the store for more work, which on a
    # served transport is the operator's budget to bound, exactly as
    # `max_results` bounds the response. The default is the portable maximum,
    # so this only ever narrows.
    max_candidates: int = Field(default=1000, ge=1, le=1000)
    max_group_fanout: int = Field(default=16, ge=1, le=1000)
    max_document_chunks: int = Field(default=50, ge=1, le=100)
    max_entities_per_context: int = Field(default=50, ge=1, le=1000)
    max_snippet_bytes: int = Field(default=2000, ge=64, le=100_000)
    max_chunk_bytes: int = Field(default=16_000, ge=64, le=1_000_000)
    max_response_bytes: int = Field(default=256_000, ge=1024, le=10_000_000)
    max_scan_rows: int = Field(default=10_000, ge=1, le=1_000_000)
    # Ceiling on `get_entity_neighbors`'s `limit`: the edges one call may return
    # across all hops, so a hub entity cannot flood a context window.
    max_neighbor_edges: int = Field(default=100, ge=1, le=200)
    timeout_seconds: float = Field(
        default=DEFAULT_CONTEXT_TIMEOUT_SECONDS,
        gt=0,
        le=MAX_CONTEXT_TIMEOUT_SECONDS,
    )
    max_concurrency: int = Field(default=4, ge=1, le=64)
    max_requests_per_minute: int = Field(default=120, ge=1, le=100_000)
    # Per-caller share of that budget (issue #463). `max_requests_per_minute`
    # was sized for one local stdio client; on a network transport it is one
    # global cap every caller draws from, so a single principal can exhaust it
    # and starve the rest. Unset keeps the old behavior exactly. Set, each
    # subject gets this many per minute and the global cap stays as the
    # ceiling above them all. Requests with no resolvable principal share one
    # anonymous bucket at the same size, so they count against something.
    max_requests_per_minute_per_principal: int | None = Field(
        default=None, ge=1, le=100_000
    )

    @model_validator(mode="after")
    def _per_principal_cap_fits_under_the_global_one(self) -> ContextServerSettings:
        per = self.max_requests_per_minute_per_principal
        if per is not None and per > self.max_requests_per_minute:
            raise ValueError(
                f"max_requests_per_minute_per_principal ({per}) exceeds "
                f"max_requests_per_minute ({self.max_requests_per_minute}); the "
                "global cap is the ceiling, so a larger per-principal share can "
                "never be reached and would only mislead"
            )
        return self


# Refusals that stay unlogged, preserving the guarantee
# `test_a_denied_request_logs_nothing` states: logging happens after
# authorization, so a refused request leaves no row and cannot be used to
# probe which models exist. Every other code describes what the *server* did
# -- a deadline, a size cap, a failure -- and says nothing about what the
# caller was or was not allowed to see.
log = logging.getLogger(__name__)

_UNLOGGED_ERROR_CODES = frozenset(
    {MCPErrorCode.MISSING_PRINCIPAL, MCPErrorCode.NOT_FOUND_OR_DENIED}
)

# Kept back from a merged search's group half, so that merging and serializing
# after a group that used all of its time still beats the request's deadline.
_MERGE_SECONDS = 1.0
_MERGE_SHARE_OF_TIMEOUT = 0.1


def _filters_json(
    filters: Sequence[BusinessFilter], *, capture_values: bool
) -> str | None:
    """The user filters of a request, as JSON, for the query log (issue #528).

    User filters only. Policy filters are the authorization context the
    service computed, not something the caller asked for, and logging them
    would record the shape of a tenant boundary next to the principal it
    applies to. `tenant_id` already carries what an operator needs.

    **Values are recorded only under `capture_query_text`** (Codex review).
    A filter value is user-authored content exactly as a query is -- `email eq
    alice@example.com` is a person's address written by a caller -- and
    serializing it would have carried that into a durable log past the opt-in
    that exists to govern precisely this. Field and operator are not: they
    name the index's own declared attributes, which are already public in the
    catalog, and they are what the evidence needs. "How often do agents
    filter, and on which fields" is answered without a single value.

    A fingerprint was considered instead of omission and rejected: filter
    values are frequently low-cardinality (a ticker, a form type, a section),
    so a hash of one is trivially reversed by enumeration and would offer
    protection it does not have.
    """
    if not filters:
        return None
    return json.dumps(
        [
            {"field": item.field, "operator": item.operator.value}
            | ({"value": json_value(item.value)} if capture_values else {})
            for item in filters
        ],
        sort_keys=True,
    )


def _phase_ms_json(timings: PhaseTimings) -> str | None:
    """A query's phase breakdown as JSON milliseconds, or None if unmeasured."""
    snapshot = timings.snapshot()
    if not snapshot:
        return None
    return json.dumps(
        {name: round(seconds * 1000, 3) for name, seconds in snapshot.items()},
        sort_keys=True,
    )


@dataclass(frozen=True, slots=True)
class CallerInfo:
    """Who asked, and over what, for one MCP request (issue #528).

    The MCP `initialize` handshake carries `clientInfo`, and it is the only
    thing that distinguishes Claude Desktop from Code from Cowork on the
    server side -- the distinction #528 exists to measure, because the clients
    people actually query from write no transcript anywhere reachable.

    Optional throughout: a direct `ContextService` call has no MCP client and
    no transport, and `None` is the correct answer for it rather than a
    default standing in for one.
    """

    request_id: str | None = None
    client_name: str | None = None
    client_version: str | None = None
    transport: str | None = None


class ContextSearch(Protocol):
    def execute(
        self,
        request: SearchRequest,
        *,
        policy_filters: Sequence[SearchFilter],
        timings: PhaseTimings | None = None,
    ) -> SearchOutcome:
        """`timings`, when given, collects the query's per-phase wall clock.

        Optional so a search that measures nothing still satisfies the
        protocol, and defaulted rather than required because a caller that
        does not want the breakdown should not have to build one (issue
        #528, on the timing #519 added).
        """
        ...


class PortableContextSearch:
    """Serve queries from one long-lived `SearchSession` (issue #523).

    This class used to hold only paths and call `search()`, which recompiled
    the project, resolved the profile and reopened the retrieval store on
    every request -- so a served query paid the same setup a one-shot CLI
    invocation does, and the store's index cache was discarded before a
    second query could hit it. The session keeps all three across requests,
    and the warehouse connection too where the adapter allows it; the query
    lease is still taken per request, because it is the generation pin
    rather than setup. The session is the service's, shared with its
    repository, so the reads that follow a search use the same connection.
    """

    def __init__(
        self, session: SearchSession, *, catalog: ArtifactCatalog | None = None,
        max_group_fanout: int = 16,
    ) -> None:
        self._session = session
        self._catalog = catalog
        self._max_group_fanout = max_group_fanout

    def execute(
        self,
        request: SearchRequest,
        *,
        policy_filters: Sequence[SearchFilter],
        timings: PhaseTimings | None = None,
    ) -> SearchOutcome:
        resource = self._catalog.get(request.model) if self._catalog is not None else None
        if resource is not None and resource.group_members:
            return _search_group(
                self._session, request, resource.group_members,
                max_fanout=self._max_group_fanout, policy_filters=policy_filters,
                timings=timings if timings is not None else PhaseTimings(),
            )
        return search(
            self._session.project_dir,
            request,
            policy_filters=policy_filters,
            session=self._session,
            timings=timings,
        )

    def close(self) -> None:
        self._session.close()


class ContextServiceError(Exception):
    def __init__(
        self,
        code: MCPErrorCode,
        message: str,
        *,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


def timeout_error(timeout_seconds: float) -> ContextServiceError:
    """The TIMEOUT this server should report at a given deadline (issue #461).

    Issue #461 asked whether `retryable: true` is right for a timeout no retry
    can satisfy — a full `exact` vector scan costs the same on every attempt,
    and at the ceiling there is no larger `timeout_seconds` left to set.

    It is right, because this is the wrong layer to answer it from. The limiter
    sees a deadline elapse and nothing else: the same expiry at 600s covers an
    oversized deterministic scan, an approximate search behind a congested
    store, and a warehouse read that was merely unlucky. Two of those succeed
    on a retry. Marking them all permanent to catch the first would trade a
    misleading flag for a wrong one, and the flag would still carry no
    evidence — the serving layer knows neither the collection's row count nor
    its search mode.

    So `retryable` stays true and the *message* carries what the server does
    know: whether a larger deadline is still available. A caller at the ceiling
    learns that retrying is the only lever left, rather than being sent to
    raise a setting that is already at its maximum. The structural claim — this
    index cannot be served at any permitted deadline — is made at publish time
    instead, in `retrieval/servability.py`, which has the row count and the
    search mode in hand (Codex review, #461).
    """
    if timeout_seconds < MAX_CONTEXT_TIMEOUT_SECONDS:
        return ContextServiceError(
            MCPErrorCode.TIMEOUT,
            "The context operation exceeded its time limit",
            retryable=True,
        )
    return ContextServiceError(
        MCPErrorCode.TIMEOUT,
        "The context operation exceeded its time limit, and the server is "
        f"already at the maximum timeout_seconds ({MAX_CONTEXT_TIMEOUT_SECONDS:.0f}s), "
        "so no larger deadline can be configured. If this is not transient "
        "congestion, the index is too expensive to query — an `exact` vector "
        "index scans its whole vector column on every query",
        retryable=True,
    )


T = TypeVar("T")
class _ToolResponse(Protocol):
    """What `_respond` and `_respond_and_log` need of a tool response.

    Narrower than `BaseModel`, and deliberately: `_respond_and_log` reads
    `error` to decide whether a call was refused, which `BaseModel` does not
    promise. Every one of the four tool responses carries both members
    (issue #528).
    """

    error: ToolError | None

    def model_dump_json(self) -> str: ...


ResponseT = TypeVar("ResponseT", bound=_ToolResponse)


# Requests with no resolvable principal share this bucket when per-principal
# limiting is on. One caller's worth, not zero: an unauthenticated flood must
# count against something. A private object, not a string: a subject that
# happens to be named "<anonymous>" is a legitimate principal and must not
# share this bucket with real anonymous traffic (Codex review, #466).
_ANONYMOUS_KEY: object = object()
# How often idle principal keys are swept. One window length, so a key is
# reclaimed within two windows of its last request and the table tracks recent
# callers rather than every caller ever seen.
#
# A size trigger was the first shape of this and is the wrong one: past the
# threshold every request pays the O(n) sweep, so a deployment with more
# concurrent principals than the threshold sweeps continuously — the cost
# scales with legitimate load rather than with the churn the sweep exists to
# clean up. Elapsed time bounds residency without that coupling.
_SWEEP_INTERVAL_SECONDS = 60.0


def _trim(times: deque[float], cutoff: float) -> deque[float]:
    """Drop timestamps at or before `cutoff`; returns the deque for chaining."""
    while times and times[0] <= cutoff:
        times.popleft()
    return times


class _OperationLimiter:
    def __init__(
        self,
        *,
        max_concurrency: int,
        max_requests_per_minute: int,
        timeout_seconds: float,
        # Defaulted, against the usual preference for required parameters,
        # because None is right for essentially every caller: it is the
        # documented "off" state that keeps the single-window behavior exactly,
        # and ContextServerSettings defaults it the same way. Requiring it here
        # would only force every test that does not care about per-principal
        # limiting to say so.
        max_requests_per_minute_per_principal: int | None = None,
    ) -> None:
        self._semaphore = BoundedSemaphore(max_concurrency)
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrency,
            thread_name_prefix="stel-mcp",
        )
        self._max_requests_per_minute = max_requests_per_minute
        self._max_requests_per_minute_per_principal = max_requests_per_minute_per_principal
        self._request_times: deque[float] = deque()
        # One sliding window per principal key (issue #463). Grows with the
        # number of distinct callers seen in the last minute, and is swept on
        # a time cadence so a churn of one-off subjects cannot turn it into a
        # leak. Keyed by `object` rather than `str`: the anonymous bucket's
        # key is a sentinel, not a string.
        self._per_principal_times: dict[object, deque[float]] = {}
        self._request_lock = Lock()
        self._last_sweep = monotonic()
        self._timeout_seconds = timeout_seconds

    def run(self, operation: Callable[[], T], *, principal_key: str | None) -> T:
        self._check_rate_limit(principal_key)
        if not self._semaphore.acquire(blocking=False):
            raise ContextServiceError(
                MCPErrorCode.BUSY,
                "The context server is at its concurrency limit",
                retryable=True,
            )

        # The operation runs in a worker thread, and contextvars do not cross
        # that boundary on their own. A network transport resolves the caller's
        # identity from the SDK's per-request contextvar, so without this the
        # resolver finds nothing and every call is refused as
        # MISSING_PRINCIPAL regardless of who asked (Codex review, #392).
        # Copied here, in the calling thread, while the request context is
        # still current.
        context = contextvars.copy_context()

        def guarded() -> T:
            try:
                return context.run(operation)
            finally:
                self._semaphore.release()

        try:
            future = self._executor.submit(guarded)
        except BaseException:
            self._semaphore.release()
            raise
        try:
            return future.result(timeout=self._timeout_seconds)
        except TimeoutError:
            raise timeout_error(self._timeout_seconds) from None

    def _check_rate_limit(self, principal_key: str | None) -> None:
        now = monotonic()
        cutoff = now - 60
        per_cap = self._max_requests_per_minute_per_principal
        with self._request_lock:
            _trim(self._request_times, cutoff)
            # Decide both windows before appending to either, so a request the
            # global ceiling refuses is not charged to the caller's own share.
            caller_times: deque[float] | None = None
            if per_cap is not None:
                key = principal_key if principal_key is not None else _ANONYMOUS_KEY
                caller_times = self._per_principal_times.setdefault(key, deque())
                _trim(caller_times, cutoff)
                if len(caller_times) >= per_cap:
                    # Worded apart from the global refusal, and the anonymous
                    # bucket apart from a named caller: an operator reading
                    # logs is trying to tell "one tenant is loud" from "an
                    # unauthenticated flood" from "this deployment is
                    # undersized", and those have three different fixes.
                    raise ContextServiceError(
                        MCPErrorCode.BUSY,
                        "This caller is at its request rate limit"
                        if principal_key is not None
                        else "Unauthenticated callers are at their shared "
                        "request rate limit",
                        retryable=True,
                    )
            if len(self._request_times) >= self._max_requests_per_minute:
                raise ContextServiceError(
                    MCPErrorCode.BUSY,
                    "The context server is at its request rate limit",
                    retryable=True,
                )
            self._request_times.append(now)
            if caller_times is not None:
                caller_times.append(now)
                self._sweep_idle_principals(now, cutoff)

    def _sweep_idle_principals(self, now: float, cutoff: float) -> None:
        # Called under the lock. A key whose window is empty after trimming has
        # been idle for the whole minute and holds nothing worth keeping.
        if now - self._last_sweep < _SWEEP_INTERVAL_SECONDS:
            return
        self._last_sweep = now
        for key in [
            key
            for key, times in self._per_principal_times.items()
            if not _trim(times, cutoff)
        ]:
            del self._per_principal_times[key]

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


@dataclass(frozen=True, slots=True)
class _AuthorizedResource:
    principal: Principal
    resource: ContextResource
    policy_filters: tuple[SearchFilter, ...]
    # The warehouse principal this request's governed reads execute as
    # (issue #395, ADR-0010). `OPERATOR_IDENTITY` unless the deployment
    # opted into identity-scoped serving.
    warehouse_identity: WarehouseIdentity


OrgPolicyProblem = Literal["missing", "invalid", "unreadable"]


class ContextService:
    def __init__(
        self,
        *,
        catalog: ArtifactCatalog,
        repository: ContextRepository,
        context_search: ContextSearch,
        principal_resolver: PrincipalResolver,
        authorization: AuthorizationProvider,
        warehouse_identity: WarehouseIdentityResolver | None = None,
        settings: ContextServerSettings | None = None,
        group_context: GroupContext | None = None,
        org_policy: SharingPolicy | OrgPolicyProblem = "missing",
    ) -> None:
        self._group_context = group_context
        self._org_policy = org_policy
        self._catalog = catalog
        self._repository = repository
        self._search = context_search
        self._principal_resolver = principal_resolver
        self._authorization = authorization
        self._warehouse_identity = (
            warehouse_identity or OperatorWarehouseIdentityResolver()
        )
        self._settings = settings or ContextServerSettings()
        self._limiter = _OperationLimiter(
            max_concurrency=self._settings.max_concurrency,
            max_requests_per_minute=self._settings.max_requests_per_minute,
            max_requests_per_minute_per_principal=(
                self._settings.max_requests_per_minute_per_principal
            ),
            timeout_seconds=self._settings.timeout_seconds,
        )

    @classmethod
    def from_project(
        cls,
        project_dir: Path,
        *,
        target: str | None = None,
        profiles_dir: Path | None = None,
        principal_resolver: PrincipalResolver | None = None,
        authorization: AuthorizationProvider | None = None,
        grants_relation: str | None = None,
        grant_ttl_seconds: float = DEFAULT_GRANT_TTL_SECONDS,
        enforce_warehouse_identity: bool = False,
        settings: ContextServerSettings | None = None,
    ) -> ContextService:
        """Build a service against a project directory.

        `grants_relation` names an operator-owned warehouse relation of
        (subject_id, attribute, value) rows. Supplying it swaps the default
        claim-derived authorization for grants looked up by subject, so a
        forged access-group or tenant header buys the caller nothing
        (issue #392).
        """
        if grants_relation is not None and authorization is not None:
            raise ValueError(
                "Pass either 'authorization' or 'grants_relation', not both: "
                "a grants relation builds an authorization provider, so "
                "supplying both leaves it ambiguous which policy is in force."
            )
        if enforce_warehouse_identity and grants_relation is None:
            raise ValueError(
                "enforce_warehouse_identity needs a grants_relation: the "
                "warehouse identity a caller reads as is a grant, so there is "
                "nowhere to look it up without one."
            )
        session = SearchSession(project_dir, target=target, profiles_dir=profiles_dir)
        repository = WarehouseContextRepository(session)
        warehouse_identity: WarehouseIdentityResolver | None = None
        if grants_relation is not None:
            store = WarehouseGrantStore(
                repository,
                relation=grants_relation,
                ttl_seconds=grant_ttl_seconds,
            )
            authorization = GrantAuthorizationProvider(store)
            if enforce_warehouse_identity:
                _refuse_unenforceable_identity(session)
                warehouse_identity = GrantWarehouseIdentityResolver(store)
        resolved = session.resolve(None)
        profile = resolved.profile
        catalog = ArtifactCatalog.load(project_dir, expected_target=profile.target_name)
        effective_settings = settings or ContextServerSettings()
        # Built, not contacted: a personal server has to start with no network
        # (ADR-0082). The first call that asks the group reports a failure.
        group_context = (
            HttpGroupContext(
                profile.mcp_upstream,
                max_response_bytes=effective_settings.max_response_bytes,
            )
            if profile.mcp_upstream is not None
            else None
        )
        return cls(
            catalog=catalog,
            repository=repository,
            context_search=PortableContextSearch(
                session, catalog=catalog, max_group_fanout=effective_settings.max_group_fanout
            ),
            principal_resolver=principal_resolver or EnvironmentPrincipalResolver(),
            authorization=authorization or ClaimAuthorizationProvider(),
            warehouse_identity=warehouse_identity,
            settings=effective_settings,
            group_context=group_context,
            org_policy=_load_org_policy(project_dir, personal=resolved.project_config.personal),
        )

    @property
    def settings(self) -> ContextServerSettings:
        return self._settings

    @property
    def group_context(self) -> GroupContext | None:
        """The group server this one may read, or None without `mcp-upstream`."""
        return self._group_context

    @property
    def catalog(self) -> ArtifactCatalog:
        """The compiled catalog for the same target as the serving warehouse."""
        return self._catalog

    def close(self) -> None:
        self._limiter.close()
        # `ContextSearch` is a protocol with no close(): an in-memory or test
        # search satisfies it without holding a store to release (issue #523).
        closing = getattr(self._search, "close", None)
        if closing is not None:
            closing()
        # Flushes whatever the query log has buffered (issue #528). Last, so a
        # row recorded by a request still in flight above is not stranded.
        self._repository.close()

    def warm_up(self) -> None:
        """Resolve warehouse credentials and connectivity before serving.

        Called by `serve_stdio` ahead of the stdio transport so a broken auth
        setup fails loudly at boot instead of as a per-call "timeout"
        (issue #365).
        """
        self._repository.warm_up()

    def list_context_models(
        self,
        request: ListContextModelsRequest,
        *,
        caller: CallerInfo | None = None,
    ) -> ListContextModelsResponse:
        pending: list[Mapping[str, Any]] = []
        return self._respond_and_log(
            lambda: self._list_context_models(request, pending, caller),
            lambda error: ListContextModelsResponse(error=error),
            pending=pending,
            error_row=lambda error: self._base_log_row("list_context_models", caller)
            | {"requested_limit": request.limit, "error_code": error.code.value},
        )

    def _base_log_row(self, tool: str, caller: CallerInfo | None) -> dict[str, Any]:
        """Every column the query log has, defaulted to "not applicable".

        Built here rather than per tool so a row is never missing a key the
        schema declares, and so adding a column does not mean editing four
        builders and finding the fifth in production. Each tool overrides only
        what it can answer; the rest stay null, and `tool` is what tells a
        reader which nulls mean what (issue #528).
        """
        caller = caller or CallerInfo()
        return {
            "logged_at": datetime.now(UTC).isoformat(),
            "tool": tool,
            # Server-generated per request, so a client-side trace and this
            # row can be lined up when a caller reports a slow call (#528).
            "request_id": caller.request_id,
            # From the MCP `initialize` handshake. This is what separates
            # Desktop from Code from Cowork, which is the question #528 was
            # filed to answer and the one no client-side transcript can.
            "client_name": caller.client_name,
            "client_version": caller.client_version,
            "transport": caller.transport,
            # Who called, whether or not they were served. Identity is not
            # authorization: a refused row naming its principal says who was
            # turned away, which is the one row an audit most wants to
            # attribute, and it claims nothing about what they may read --
            # `tenant_id` comes only from compiled policy filters. Every
            # refusal used to log null here (issue #622).
            "principal_id": self._resolved_subject_id(),
            "tenant_id": None,
            "model_name": None,
            "target_id": None,
            "mode": None,
            "query_fingerprint": None,
            "query_text": None,
            "requested_limit": None,
            "candidate_limit": None,
            "filters": None,
            "detail": None,
            "snippet_chars": None,
            "max_entities": None,
            "response_budget_chars": None,
            "rows_dropped": None,
            "result_count": None,
            "zero_results": None,
            "returned_chunk_ids": [],
            "top_score": None,
            "served_generation": None,
            "served_generations": None,
            "served_degraded": None,
            "served_safe_error_code": None,
            "phase_ms": None,
            "elapsed_ms": None,
            "error_code": None,
            "scope": self._own_scope,
            "group_model": None,
            "group_result_count": None,
            "group_error_code": None,
        }

    @property
    def _own_scope(self) -> ContextScope | None:
        """The label on what this server reads itself: null with no upstream,
        so such a server's responses say nothing new (ADR-0082)."""
        return None if self._group_context is None else "personal"

    def _asked_scope(self, scope: ContextScope) -> ContextScope | None:
        """The label on a refused document or neighbors call."""
        return None if self._group_context is None else scope

    def _respond_and_log(
        self,
        operation: Callable[[], ResponseT],
        error_response: Callable[[ToolError], ResponseT],
        *,
        pending: list[Mapping[str, Any]],
        error_row: Callable[[ToolError], Mapping[str, Any]],
    ) -> ResponseT:
        """Serve one call and log it, whatever the outcome.

        The row is collected inside the guarded operation but written after it
        returns, so a slow warehouse cannot spend the request deadline and
        turn a served answer into a TIMEOUT (Codex review, #333). A per-call
        list keeps that thread-safe under the limiter's concurrency.
        """
        answers: list[ResponseT] = []

        def answered() -> ResponseT:
            answers.append(operation())
            return answers[-1]

        response = self._respond(answered, error_response)
        # An operation raises its own refusals. One that *returns* an error is
        # passing on the group's, and has logged it as the group's.
        forwarded = any(answer is response for answer in answers)
        error = response.error
        if (
            error is not None
            and not forwarded
            and error.code not in _UNLOGGED_ERROR_CODES
        ):
            # A refused request logged nothing at all, so the log was silent
            # about timeouts, oversized responses and internal failures --
            # exactly the traffic an operator wants to see (issue #528).
            if pending:
                # The operation succeeded and `_respond` then refused its
                # serialized response for exceeding `max_response_bytes`. The
                # row is worth keeping -- it carries what the call really did
                # -- but must not read as a served answer when the caller got
                # an error (Codex review). Stamped rather than replaced.
                pending[:] = [
                    {**row, "error_code": error.code.value, "zero_results": None}
                    for row in pending
                ]
            else:
                pending.append(error_row(error))
        for row in pending:
            self._repository.log_query(row)
        return response

    def search_context(
        self,
        request: SearchContextRequest,
        *,
        caller: CallerInfo | None = None,
    ) -> SearchContextResponse:
        # The log row is collected inside the guarded operation but written
        # after it returns, so a slow warehouse cannot spend the request
        # deadline and turn a served answer into a TIMEOUT (Codex review,
        # #333). A per-call list keeps this thread-safe under the limiter's
        # concurrency.
        pending: list[Mapping[str, Any]] = []
        return self._respond_and_log(
            lambda: self._search_within_budget(request, pending, caller),
            lambda error: SearchContextResponse(error=error),
            pending=pending,
            error_row=lambda error: self._error_log_row(request, error, caller),
        )

    def _error_log_row(
        self,
        request: SearchContextRequest,
        error: ToolError,
        caller: CallerInfo | None,
    ) -> Mapping[str, Any]:
        """One refused query's log row.

        The principal is whoever identity resolved to (issue #622); the tenant
        stays null rather than best-guess, because it comes from the policy
        filters authorization compiles, and a refusal compiled none. A request
        refused *because* identity did not resolve is MISSING_PRINCIPAL, which
        is never logged, so a null principal on a logged refusal means the
        resolver had no answer, not that the service declined to say.
        """
        return self._base_log_row("search_context", caller) | {
            # Caller-supplied, and deliberately not checked against what
            # exists: what someone asked for when they were refused is the
            # point of the row.
            **self._search_request_columns(request),
            **_addressed_model(request.scope, request.model),
            "result_count": 0 if request.scope == "personal" else None,
            # Null, not True: `zero_results` is the retrieval-quality signal
            # -- a question the index could not answer -- and a timeout or an
            # internal failure is not that. Counting refusals as zero-result
            # queries would inflate exactly the rate a chunking or recall
            # decision rests on (Codex review). Failures are counted through
            # `error_code`.
            "zero_results": None,
            "returned_chunk_ids": [],
            "top_score": None,
            "elapsed_ms": None,
            "phase_ms": None,
            "served_generation": None,
            "error_code": error.code.value,
        }

    def _search_request_columns(
        self, request: SearchContextRequest
    ) -> Mapping[str, Any]:
        """The query-log columns that say what a search asked, on any outcome."""
        captures_text = self._repository.query_log_captures_text()
        columns: dict[str, Any] = {
            "mode": request.mode,
            "query_fingerprint": query_fingerprint(request.query),
            "query_text": request.query if captures_text else None,
            "requested_limit": request.limit,
            # The lever a filtered agent query has and the filters it used
            # (issues #525, #528): how often callers actually filter is what
            # says whether widening the candidate set matters, and that
            # cannot be reconstructed from the results.
            "candidate_limit": request.candidate_limit,
            "filters": _filters_json(request.filters, capture_values=captures_text),
            # How short an answer was asked for: whether callers use the levels,
            # and whether a short one costs a second call (issue #1154).
            "detail": request.detail,
            "snippet_chars": request.snippet_chars,
            "max_entities": request.max_entities,
            "response_budget_chars": request.response_budget_chars,
        }
        if request.group_model is not None:
            columns["group_model"] = request.group_model
        return columns

    def get_document(
        self,
        request: GetDocumentRequest,
        *,
        caller: CallerInfo | None = None,
    ) -> GetDocumentResponse:
        pending: list[Mapping[str, Any]] = []
        return self._respond_and_log(
            lambda: (
                self._get_document(request, pending, caller)
                if request.scope == "personal"
                else self._get_group_document(request, pending, caller)
            ),
            lambda error: GetDocumentResponse(
                error=error, scope=self._asked_scope(request.scope)
            ),
            pending=pending,
            error_row=lambda error: self._base_log_row("get_document", caller)
            | {
                **_addressed_model(request.scope, request.model),
                "target_id": (
                    request.document_id if request.scope == "personal" else None
                ),
                "requested_limit": request.limit,
                "error_code": error.code.value,
            },
        )

    def get_context_lineage(
        self,
        request: GetContextLineageRequest,
        *,
        caller: CallerInfo | None = None,
    ) -> GetContextLineageResponse:
        pending: list[Mapping[str, Any]] = []
        return self._respond_and_log(
            lambda: (
                self._get_context_lineage(request, pending, caller)
                if request.scope == "personal"
                else self._get_group_lineage(request, pending, caller)
            ),
            lambda error: GetContextLineageResponse(error=error),
            pending=pending,
            error_row=lambda error: self._base_log_row("get_context_lineage", caller)
            | {
                **_addressed_model(request.scope, request.model),
                "target_id": (
                    request.reference_id if request.scope == "personal" else None
                ),
                "error_code": error.code.value,
            },
        )

    def get_entity_neighbors(
        self,
        request: GetEntityNeighborsRequest,
        *,
        caller: CallerInfo | None = None,
    ) -> GetEntityNeighborsResponse:
        pending: list[Mapping[str, Any]] = []
        return self._respond_and_log(
            lambda: (
                self._get_entity_neighbors(request, pending, caller)
                if request.scope == "personal"
                else self._get_group_neighbors(request, pending, caller)
            ),
            lambda error: GetEntityNeighborsResponse(
                error=error, scope=self._asked_scope(request.scope)
            ),
            pending=pending,
            error_row=lambda error: self._base_log_row("get_entity_neighbors", caller)
            | {
                **_addressed_model(request.scope, request.model),
                **self._neighbor_target_columns(request),
                "error_code": error.code.value,
            },
        )

    def get_sharing_policy(
        self,
        request: GetSharingPolicyRequest,
        *,
        caller: CallerInfo | None = None,
    ) -> GetSharingPolicyResponse:
        del request  # only its schema version, which is already validated
        pending: list[Mapping[str, Any]] = []
        return self._respond_and_log(
            lambda: self._get_sharing_policy(pending, caller),
            lambda error: GetSharingPolicyResponse(error=error),
            pending=pending,
            error_row=lambda error: self._base_log_row("get_sharing_policy", caller)
            | {"error_code": error.code.value},
        )

    def _neighbor_target_columns(
        self, request: GetEntityNeighborsRequest
    ) -> Mapping[str, Any]:
        """The query-log columns naming what a neighbors call asked about.

        An `entity_id` is a 32-hex hash, so it is safe in `target_id`. A `term`
        is free text a caller typed, which the log holds only under
        `capture_query_text` and otherwise as the same fingerprint a search
        query gets (issue #874). It never goes in `target_id`, and neither does
        an id of the group's, which nothing on this server can resolve.
        """
        if request.term is None:
            return {
                "target_id": (
                    request.entity_id if request.scope == "personal" else None
                )
            }
        return {
            "target_id": None,
            "query_fingerprint": query_fingerprint(request.term),
            "query_text": (
                request.term if self._repository.query_log_captures_text() else None
            ),
        }

    def _respond(
        self,
        operation: Callable[[], ResponseT],
        error_response: Callable[[ToolError], ResponseT],
    ) -> ResponseT:
        try:
            response = self._limiter.run(
                operation, principal_key=self._rate_limit_key()
            )
            if self._exceeds_response_limit(response):
                raise _response_too_large()
            return response
        except ContextServiceError as error:
            return error_response(
                ToolError(
                    code=error.code,
                    message=error.message,
                    retryable=error.retryable,
                )
            )
        except ContextRepositoryLimitError:
            return error_response(
                ToolError(
                    code=MCPErrorCode.RESPONSE_LIMIT,
                    message="The governed context read exceeded its configured scan limit",
                )
            )
        except ContextRepositoryError:
            return error_response(
                ToolError(
                    code=MCPErrorCode.CAPABILITY_UNAVAILABLE,
                    message="The governed context relation could not be read",
                    retryable=True,
                )
            )
        except SearchError as error:
            return error_response(
                ToolError(
                    code=MCPErrorCode.CAPABILITY_UNAVAILABLE,
                    message=str(error),
                    retryable=True,
                )
            )
        except Exception:
            return error_response(
                ToolError(
                    code=MCPErrorCode.INTERNAL,
                    message="The context operation failed",
                    retryable=True,
                )
            )

    def _exceeds_response_limit(self, response: _ToolResponse) -> bool:
        size = len(response.model_dump_json().encode())
        return size > self._settings.max_response_bytes

    def _rate_limit_key(self) -> str | None:
        """The subject to rate-limit on, or None for the anonymous bucket.

        Resolved here, in the request thread, because the limiter runs before
        the operation and the operation is what normally resolves identity
        (inside a worker, from the copied context). Deliberately does not raise
        MISSING_PRINCIPAL: an unauthenticated request still has to count
        against a bucket, and the operation will refuse it with the same error
        it always has. Both resolvers this can reach are O(1) reads of a
        contextvar or a header, so resolving twice per request costs nothing.
        """
        if self._settings.max_requests_per_minute_per_principal is None:
            return None
        return self._resolved_subject_id()

    def _resolved_subject_id(self) -> str | None:
        """The caller's subject id if identity resolves, else None.

        Never raises: the rate limiter and the query log both need an answer
        for a caller the operation is about to refuse, and the log row is
        built after `_respond` has already turned the operation's failure into
        a structured error, outside that boundary. The resolver is pluggable,
        so this is the "third-party call with no alternative" case: anything
        it raises here would turn a sanitized `internal` into an escaped
        exception (Codex on #646). Only the class name is logged; the
        operation that failed on the same resolver has already answered the
        caller without its text. Both resolvers stel ships are O(1) reads of
        a contextvar or a header, so resolving here as well as in the
        operation costs nothing.
        """
        try:
            principal = self._principal_resolver.resolve()
        except AuthorizationError:
            return None
        except Exception as exc:  # pluggable resolver, outside the error boundary
            log.warning(
                "principal resolver failed while building a log row [%s]; "
                "recording no principal",
                type(exc).__name__,
            )
            return None
        return principal.subject_id if principal is not None else None

    def _principal(self) -> Principal:
        try:
            principal = self._principal_resolver.resolve()
        except AuthorizationError:
            principal = None
        if principal is None:
            raise ContextServiceError(
                MCPErrorCode.MISSING_PRINCIPAL,
                "No authenticated caller principal is available",
            )
        return principal

    def _authorize_resource(self, name: str) -> _AuthorizedResource:
        principal = self._principal()
        resource = self._catalog.get(name)
        if resource is None:
            raise _not_found_or_denied()
        try:
            policy_filters = self._authorization.search_policy_filters(
                principal,
                access=resource.access,
                attributes=resource.policy_attributes,
            )
        except GrantConfigurationError as exc:
            # Not a denial: the relation is broken, and reporting it as
            # "denied" would leave the operator with no signal to act on.
            raise ContextServiceError(MCPErrorCode.INTERNAL, str(exc)) from None
        except AuthorizationError:
            raise _not_found_or_denied() from None
        return _AuthorizedResource(
            principal,
            resource,
            policy_filters,
            self._identity_for(principal, access=resource.access),
        )

    def _identity_for(
        self, principal: Principal, *, access: str
    ) -> WarehouseIdentity:
        """The warehouse principal this caller's reads of one resource run as.

        Resolved per resource rather than per request, because whether an
        identity is *required* depends on what is being read. A public
        resource declares no policy attributes and no tenancy boundary, so
        there is nothing for a narrower principal to enforce: a caller with no
        `warehouse_identity` grant reads it on the operator's connection,
        exactly as before enforcement existed. Requiring one would deny public
        data to every caller who has not been provisioned, which is a
        regression rather than a boundary.

        A caller who *does* have an identity still uses it for public reads.
        `access` comes from the catalog, so a resource marked public in error
        is precisely the "bug in stel" this layer defends against, and it
        should not also lose the warehouse-side limit.
        """
        identity = self._identity_or_none(principal, access=access)
        if identity is None:
            # No identity granted for a governed resource. Deliberately
            # indistinguishable from having no grants at all, and deliberately
            # not a fall back to the operator's credentials.
            raise _not_found_or_denied()
        return identity

    def _identity_or_none(
        self, principal: Principal, *, access: str
    ) -> WarehouseIdentity | None:
        """`_identity_for`, returning None where it would deny.

        `list_context_models` needs to *skip* a resource the caller cannot
        read rather than fail the whole listing, and the denial it raises is a
        `ContextServiceError` — not the `AuthorizationError` that loop already
        catches. Splitting the lookup from the response keeps that difference
        visible instead of leaving it to an except clause that would not fire.
        """
        try:
            return self._warehouse_identity.identity_for(principal)
        except GrantConfigurationError as exc:
            # A subject granted two warehouse identities is a contradictory
            # relation, not a denial: reporting it as "denied" would leave the
            # operator with nothing to act on (ADR-0010).
            raise ContextServiceError(MCPErrorCode.INTERNAL, str(exc)) from None
        except AuthorizationError:
            return OPERATOR_IDENTITY if access == "public" else None

    def _list_context_models(
        self,
        request: ListContextModelsRequest,
        pending_log: list[Mapping[str, Any]] | None = None,
        caller: CallerInfo | None = None,
    ) -> ListContextModelsResponse:
        started = monotonic()
        principal = self._principal()
        cursor = _decode_list_cursor(
            request.cursor, federated=self._group_context is not None
        )
        identities = {} if cursor.on_group else self._readable_models(principal)
        available = [
            resource for resource in self._catalog.all() if resource.name in identities
        ]
        after = cursor.after
        if after is not None:
            available = [resource for resource in available if resource.name > after]
        page_limit = min(request.limit, self._settings.max_results)
        page = available[:page_limit]
        next_cursor = (
            _encode_cursor({"kind": "models", "after": page[-1].name})
            if len(available) > len(page) and page
            else None
        )
        # One ledger read for the whole page, before the summaries (issue
        # #682). How current an index is is live warehouse state: the manifest
        # cannot know it, and `run_results.json` -- which this used to read --
        # was wrong whenever a run left the index out or a container start
        # rehydrated the store without running anything.
        activation_resources = [
            member_resource
            for resource in page
            for member_resource in (
                tuple(self._catalog.get(member.model) for member in resource.group_members)
                if resource.group_members else (resource,)
            )
            if member_resource is not None
        ]
        activations = read_activations(self._repository, activation_resources)
        now = datetime.now(UTC)
        models = tuple(
            resource.summary(
                entity_types=self._entity_types(
                    resource, principal, identity=identities[resource.name]
                ),
                last_successful_materialization=self._activation(resource, activations),
                freshness=self._freshness(resource, activations, now),
            )
            for resource in page
        )
        if pending_log is not None:
            pending_log.append(
                self._base_log_row("list_context_models", caller)
                | {
                    "principal_id": principal.subject_id,
                    "requested_limit": request.limit,
                    "result_count": len(models),
                    # A caller who can see no models at all is usually a
                    # grants misconfiguration, and this is where that shows.
                    # A page of the group's models asked this catalog nothing.
                    "zero_results": None if cursor.on_group else not models,
                    "elapsed_ms": round((monotonic() - started) * 1000, 3),
                }
            )
        personal = ListContextModelsResponse(models=models, next_cursor=next_cursor)
        if self._group_context is None:
            return personal
        return self._with_group_catalog(
            self._group_context, personal, cursor, room=page_limit - len(page)
        )

    def _readable_models(self, principal: Principal) -> dict[str, WarehouseIdentity]:
        """The models this caller may list, and the identity each is read as.

        Per resource, not once for the catalog: a caller with no warehouse
        identity may still list every public model, and resolving once up
        front would deny the whole catalog instead.
        """
        identities: dict[str, WarehouseIdentity] = {}
        for resource in self._catalog.all():
            try:
                self._authorization.search_policy_filters(
                    principal,
                    access=resource.access,
                    attributes=resource.policy_attributes,
                )
            except GrantConfigurationError as exc:
                raise ContextServiceError(MCPErrorCode.INTERNAL, str(exc)) from None
            except AuthorizationError:
                continue
            identity = self._identity_or_none(principal, access=resource.access)
            if identity is not None:
                identities[resource.name] = identity
        return identities

    def _get_sharing_policy(
        self, pending_log: list[Mapping[str, Any]], caller: CallerInfo | None
    ) -> GetSharingPolicyResponse:
        started = monotonic()
        # The policy names access groups, rule ids and session ids, so a caller
        # who may read nothing here is not shown it either.
        if not self._readable_models(self._principal()):
            raise _not_found_or_denied()
        policy = self._org_policy
        response = (
            GetSharingPolicyResponse(
                policy_version=policy.policy_version,
                policy=sharing_policy_document(policy),
            )
            if isinstance(policy, SharingPolicy)
            else GetSharingPolicyResponse(problem=policy)
        )
        pending_log.append(
            self._base_log_row("get_sharing_policy", caller)
            | {"elapsed_ms": round((monotonic() - started) * 1000, 3)}
        )
        return response

    def _with_group_catalog(
        self,
        group: GroupContext,
        personal: ListContextModelsResponse,
        cursor: _ListCursor,
        *,
        room: int,
    ) -> ListContextModelsResponse:
        """The page with the group's models after this server's own (ADR-0082).

        The group is asked only once the personal models are exhausted and the
        page has room. When it cannot answer, the page says so in `scopes` and
        ends the listing: a cursor to retry from would loop a client that pages
        until there is none.
        """
        labelled = tuple(
            model.model_copy(update={"scope": "personal"}) for model in personal.models
        )
        asked = (
            ()
            if cursor.on_group
            else (
                ScopeReport(
                    scope="personal", status="answered", result_count=len(labelled)
                ),
            )
        )
        own = personal.model_copy(update={"models": labelled, "scopes": asked})
        if personal.next_cursor is not None:
            return own
        # What reads the group from where this page would have.
        group_later = own.model_copy(
            update={"next_cursor": _encode_group_cursor(cursor.upstream)}
        )
        if room == 0:
            return group_later
        reply = group.list_context_models(
            ListContextModelsRequest(limit=room, cursor=cursor.upstream)
        )
        if reply.error is not None:
            missing = ScopeReport(scope="group", status="missing", error=reply.error)
            return own.model_copy(update={"scopes": (*asked, missing)})
        # Labelled here, whatever the upstream called itself.
        theirs = tuple(
            model.model_copy(update={"scope": "group"}) for model in reply.models
        )
        answered = ScopeReport(
            scope="group", status="answered", result_count=len(theirs)
        )
        merged = ListContextModelsResponse(
            models=(*labelled, *theirs),
            next_cursor=(
                None
                if reply.next_cursor is None
                else _encode_group_cursor(reply.next_cursor)
            ),
            scopes=(*asked, answered),
        )
        if labelled and self._exceeds_response_limit(merged):
            # Each half fits and the two together do not: the group's models
            # get a page of their own rather than costing the personal ones.
            return group_later
        return merged

    def _activation(
        self, resource: ContextResource, activations: Mapping[str, datetime]
    ) -> datetime | None:
        names = tuple(member.model for member in resource.group_members) or (resource.name,)
        if any(name not in activations for name in names):
            return None
        return min(activations[name] for name in names)

    def _freshness(
        self, resource: ContextResource, activations: Mapping[str, datetime], now: datetime
    ) -> FreshnessStatus:
        members = (
            tuple(self._catalog.get(member.model) for member in resource.group_members)
            if resource.group_members else (resource,)
        )
        statuses = [
            serving_freshness(
                activations.get(member.name),
                stale_after_seconds=member.stale_after_seconds,
                now=now,
            )
            for member in members if member is not None
        ]
        if FreshnessStatus.PIPELINE_STALE in statuses:
            return FreshnessStatus.PIPELINE_STALE
        if len(statuses) != len(members) or FreshnessStatus.UNKNOWN in statuses:
            return FreshnessStatus.UNKNOWN
        return statuses[0]

    def _search_within_budget(
        self,
        request: SearchContextRequest,
        pending_log: list[Mapping[str, Any]],
        caller: CallerInfo | None,
    ) -> SearchContextResponse:
        """The search, less the last rows that `response_budget_chars` has no
        room for. The log row keeps what the search found and says how many of
        its rows were not sent, so that a small budget is not a question the
        index could not answer."""
        response = self._search_context(request, pending_log, caller)
        budget = request.response_budget_chars
        if budget is None or response.error is not None:
            return response
        kept = with_rows_dropped(
            response,
            fits=lambda shorter: (
                len(shorter.model_dump_json()) <= budget
                and not self._exceeds_response_limit(shorter)
            ),
        )
        pending_log[-1] = {**pending_log[-1], "rows_dropped": kept.rows_dropped}
        return kept

    def _search_context(
        self,
        request: SearchContextRequest,
        pending_log: list[Mapping[str, Any]] | None = None,
        caller: CallerInfo | None = None,
    ) -> SearchContextResponse:
        """One search over this server's context, the group's, or both.

        The personal half runs to its end first, so nothing is sent to the
        group for a request this server refuses or cannot answer.
        """
        started = monotonic()
        if request.scope == "group":
            return self._search_group_alone(request, pending_log, caller)
        group = None if request.group_model is None else self._group_asked()
        own = self._search_personal(request, pending_log, caller)
        if group is None:
            return own
        merged = self._with_group_hits(group, request, own, started=started)
        if pending_log:
            report = merged.scopes[-1]
            answered = report.error is None
            pending_log[-1] = {
                **pending_log[-1],
                "group_result_count": report.result_count if answered else None,
                "group_error_code": (
                    None if report.error is None else report.error.code.value
                ),
            }
        return merged

    def _group_asked(self) -> GroupContext:
        """The group server a call addresses, once there is a caller to ask for."""
        self._principal()
        if self._group_context is None:
            raise ContextServiceError(
                MCPErrorCode.CAPABILITY_UNAVAILABLE,
                "This server reads no group context server, so scope group and "
                "group_model are not available",
            )
        return self._group_context

    def _with_group_hits(
        self,
        group: GroupContext,
        request: SearchContextRequest,
        own: SearchContextResponse,
        *,
        started: float,
    ) -> SearchContextResponse:
        """The personal results merged with the group's answer to the same
        question, or the personal results and why there is no such answer."""

        def too_big(response: SearchContextResponse) -> bool:
            # With a budget, rows are dropped to fit instead, at the end.
            return request.response_budget_chars is None and (
                self._exceeds_response_limit(response)
            )

        def without_group(error: ToolError) -> SearchContextResponse:
            missing = ScopeReport(
                scope="group", model=request.group_model, status="missing", error=error
            )
            return own.model_copy(update={"scopes": (*own.scopes, missing)})

        too_large = without_group(UpstreamFailure.MERGED_TOO_LARGE.value)
        if too_big(too_large):
            # The personal half leaves no room even to report on the group's, so
            # it is refused as one that is too large is, before anything is sent.
            raise _response_too_large()
        left = self._seconds_to_ask_the_group(started)
        if left <= 0:
            return without_group(UpstreamFailure.NO_TIME_LEFT.value)
        reply = group.search_context(
            request.model_copy(
                update={"model": request.group_model, "group_model": None}
            ),
            within_seconds=left,
        )
        if reply.error is not None:
            explained = without_group(reply.error)
            if not too_big(explained):
                return explained
            # The group's own message is what does not fit; its code does.
            return without_group(
                reply.error.model_copy(
                    update={"message": "The group's reason did not fit in this response"}
                )
            )
        answered = _group_report(
            request.group_model, reply, result_count=min(len(reply.results), request.limit)
        )
        merged = own.model_copy(
            update={
                "results": interleave(
                    own.results,
                    [shortened(hit, request) for hit in reply.results],
                    limit=request.limit,
                ),
                "scopes": (*own.scopes, answered),
            }
        )
        return too_large if too_big(merged) else merged

    def _seconds_to_ask_the_group(self, started: float) -> float:
        """What is left of the request's deadline, less the time to merge.

        The whole request expiring would take the personal results with it, and
        the upstream's own `timeout_seconds` knows nothing of the time the
        personal half took.
        """
        timeout = self._settings.timeout_seconds
        kept_back = min(_MERGE_SECONDS, timeout * _MERGE_SHARE_OF_TIMEOUT)
        return timeout - kept_back - (monotonic() - started)

    def _search_group_alone(
        self,
        request: SearchContextRequest,
        pending_log: list[Mapping[str, Any]] | None,
        caller: CallerInfo | None,
    ) -> SearchContextResponse:
        group = self._group_asked()
        if request.group_model is not None:
            raise ContextServiceError(
                MCPErrorCode.INVALID_REQUEST,
                "group_model is for a personal search to merge with; with scope "
                "group, name the group's model in model",
            )
        reply = group.search_context(request, within_seconds=group.timeout_seconds)
        self._log_group_call(
            "search_context",
            caller,
            pending_log,
            model=request.model,
            error=reply.error,
            result_count=len(reply.results),
            asked=self._search_request_columns(request),
        )
        # Labelled here, whatever the upstream called them: it may be a server
        # with an upstream of its own.
        return reply.model_copy(
            update={
                "results": tuple(
                    shortened(hit, request).model_copy(
                        update={"scope": "group", "scope_rank": None}
                    )
                    for hit in reply.results
                ),
                # The group was asked for `lean`; see `HttpGroupContext`.
                "detail": "titles" if request.detail == "titles" else reply.detail,
                "scopes": (
                    _group_report(
                        request.model, reply, result_count=len(reply.results)
                    ),
                ),
            }
        )

    def _get_group_document(
        self,
        request: GetDocumentRequest,
        pending_log: list[Mapping[str, Any]],
        caller: CallerInfo | None,
    ) -> GetDocumentResponse:
        reply = self._group_asked().get_document(request)
        self._log_group_call(
            "get_document",
            caller,
            pending_log,
            model=request.model,
            error=reply.error,
            result_count=len(reply.chunks),
            asked={"requested_limit": request.limit},
        )
        return reply.model_copy(update={"scope": "group"})

    def _get_group_lineage(
        self,
        request: GetContextLineageRequest,
        pending_log: list[Mapping[str, Any]],
        caller: CallerInfo | None,
    ) -> GetContextLineageResponse:
        reply = self._group_asked().get_context_lineage(request)
        self._log_group_call(
            "get_context_lineage",
            caller,
            pending_log,
            model=request.model,
            error=reply.error,
            result_count=0 if reply.record is None else 1,
            asked={},
        )
        if reply.record is None:
            return reply
        return reply.model_copy(
            update={"record": reply.record.model_copy(update={"scope": "group"})}
        )

    def _get_group_neighbors(
        self,
        request: GetEntityNeighborsRequest,
        pending_log: list[Mapping[str, Any]],
        caller: CallerInfo | None,
    ) -> GetEntityNeighborsResponse:
        reply = self._group_asked().get_entity_neighbors(request)
        self._log_group_call(
            "get_entity_neighbors",
            caller,
            pending_log,
            model=request.model,
            error=reply.error,
            result_count=len(reply.edges),
            asked={
                "requested_limit": request.limit,
                **self._neighbor_target_columns(request),
            },
        )
        return reply.model_copy(update={"scope": "group"})

    def _log_group_call(
        self,
        tool: str,
        caller: CallerInfo | None,
        pending_log: list[Mapping[str, Any]] | None,
        *,
        model: str,
        error: ToolError | None,
        result_count: int,
        asked: Mapping[str, Any],
    ) -> None:
        """The row for a call the group answered alone.

        This server retrieved nothing, so every column about its own model or
        outcome stays null: a group answer with no hits must not read as a
        question this index could not answer.
        """
        if pending_log is None:
            return
        pending_log.append(
            self._base_log_row(tool, caller)
            | {
                **asked,
                **_addressed_model("group", model),
                "group_result_count": result_count if error is None else None,
                "group_error_code": None if error is None else error.code.value,
            }
        )

    def _search_personal(
        self,
        request: SearchContextRequest,
        pending_log: list[Mapping[str, Any]] | None,
        caller: CallerInfo | None,
    ) -> SearchContextResponse:
        started = monotonic()
        authorized = self._authorize_resource(request.model)
        resource = authorized.resource
        if request.limit > self._settings.max_results:
            raise ContextServiceError(
                MCPErrorCode.INVALID_REQUEST,
                f"limit must not exceed {self._settings.max_results}",
            )
        self._refuse_more_than_the_caps(request)
        if request.candidate_limit is not None:
            if request.candidate_limit > self._settings.max_candidates:
                raise ContextServiceError(
                    MCPErrorCode.INVALID_REQUEST,
                    f"candidate_limit must not exceed {self._settings.max_candidates}",
                )
            if request.candidate_limit < request.limit:
                # The portable request enforces this too, but as a ValueError
                # the caller would see as an internal failure rather than as
                # the bad argument it is.
                raise ContextServiceError(
                    MCPErrorCode.INVALID_REQUEST,
                    "candidate_limit must be at least limit; it is how many "
                    "candidates are fetched before fusion, not how many results "
                    "are returned",
                )
        if request.group_by == "chunk":
            if request.mode == "hybrid":
                raise ContextServiceError(
                    MCPErrorCode.INVALID_REQUEST, HYBRID_RANKS_DOCUMENTS
                )
            if resource.group_members:
                raise ContextServiceError(
                    MCPErrorCode.INVALID_REQUEST, GROUPS_RANK_DOCUMENTS
                )
        if request.mode not in resource.modes:
            raise ContextServiceError(
                MCPErrorCode.CAPABILITY_UNAVAILABLE,
                "The context model does not support the requested retrieval mode",
            )
        # Resolved before retrieval, so a scope naming an undeclared class
        # cannot spend an embedding call and a warehouse read before being
        # refused -- and so the refusal is deterministic rather than
        # whichever error retrieval happened to raise first (Codex review on
        # #668). It reads the declaration only; nothing here touches the
        # network.
        scope = self._resolve_entity_scope(request.entity_scope)
        filters = tuple(
            self._business_filter(resource, item) for item in request.filters
        )
        timings = PhaseTimings()
        # `search()` truncates its fused ranking to the limit it is given, so
        # a scope that filters afterwards would only ever see `limit` hits and
        # `candidate_limit` could not deepen what it filters. A scoped request
        # therefore retrieves a pool and the caller's `limit` is applied after
        # scoping (ADR-0025).
        retrieval_limit = (
            _scope_pool_size(request, self._settings.max_candidates)
            if scope is not None
            else request.limit
        )
        # What the scope leaves out can be a document's best chunk, so one is put
        # in order and capped after scoping too. Hybrid and a search group come
        # back in the order of their documents' fused scores, and keep it.
        order_after_scope = (
            scope is not None
            and request.mode != "hybrid"
            and request.group_by == "document"
            and not resource.group_members
        )
        outcome = self._search.execute(
            SearchRequest(
                model=resource.name,
                query=request.query,
                mode=SearchMode(request.mode),
                limit=retrieval_limit,
                candidate_limit=(
                    retrieval_limit
                    if scope is not None
                    else request.candidate_limit
                ),
                filters=filters,
                max_chunks_per_document=(
                    None if scope is not None else request.max_chunks_per_document
                ),
                group_by=SearchGrouping(
                    "chunk" if order_after_scope else request.group_by
                ),
            ),
            policy_filters=authorized.policy_filters,
            timings=timings,
        )
        hits = outcome.results
        if (
            scope is not None
            and request.max_chunks_per_document is not None
            and hits
            and all(hit.document_id is None for hit in hits)
        ):
            raise ContextServiceError(
                MCPErrorCode.CAPABILITY_UNAVAILABLE,
                "The context model declares no document_id_field, so "
                "max_chunks_per_document has no documents to count by; leave it out",
            )
        held_back = () if scope is not None else self._to_count(outcome)
        # Read with the hits: a count of chunks this caller may not see would
        # say that they exist.
        chunk_rows = self._chunks_for_hits(
            resource, (*hits, *held_back), identity=authorized.warehouse_identity
        )
        registry_rows = self._registry_by_versions(
            resource,
            {
                str(row["document_version_id"])
                for row in chunk_rows.values()
                if isinstance(row.get("document_version_id"), str)
            },
            identity=authorized.warehouse_identity,
            max_rows=self._settings.max_scan_rows,
        )

        def readable_of(
            found: Sequence[SearchResult],
        ) -> list[tuple[SearchResult, Mapping[str, Any], Mapping[str, Any]]]:
            allowed: list[tuple[SearchResult, Mapping[str, Any], Mapping[str, Any]]] = []
            for hit in found:
                row = chunk_rows.get(self._hit_key(resource, hit))
                if row is None:
                    continue
                registry = registry_rows.get(str(row.get("document_version_id", "")))
                if registry is None or not self._can_read_pair(
                    resource,
                    authorized.principal,
                    registry,
                    row,
                ):
                    continue
                allowed.append((hit, row, registry))
            return allowed

        readable = readable_of(hits)
        links, link_keys = self._entity_links_and_keys(
            resource,
            {str(row["context_id"]) for _, row, _ in readable},
            identity=authorized.warehouse_identity,
        )
        # Scoped before the limit slice, so `limit` counts results that
        # satisfy the scope rather than retrieval hits that may not.
        matches: dict[str, tuple[MatchedTerm, ...]] = {}
        excluded = 0
        if scope is not None:
            scoped: list[tuple[SearchResult, Mapping[str, Any], Mapping[str, Any]]] = []
            for hit, row, registry in readable:
                context_id = str(row["context_id"])
                # Matched against *every* link row read, not the bounded list
                # the response carries: `max_entities_per_context` truncates
                # the presentation set, and a chunk whose qualifying term fell
                # past that cap would otherwise be excluded -- and, since row
                # order is not guaranteed, excluded nondeterministically
                # (Codex review on #668).
                matched = scope.matches(link_keys.get(context_id, ()))
                if matched:
                    matches[context_id] = matched
                    scoped.append((hit, row, registry))
            excluded = len(readable) - len(scoped)
            readable = scoped

        def document_of(
            item: tuple[SearchResult, Mapping[str, Any], Mapping[str, Any]],
        ) -> tuple[str, str]:
            return document_key(item[0].document_id, item[0].record_id)

        if order_after_scope:
            readable = [
                (replace(hit, rank=rank), row, registry)
                for rank, (hit, row, registry) in enumerate(
                    interleave_documents(readable, document_of), start=1
                )
            ]
        page, left_out = page_by_document(
            readable,
            document_of,
            limit=request.limit,
            max_chunks_per_document=request.max_chunks_per_document,
        )
        more = Counter(document_of(item) for item in (*left_out, *readable_of(held_back)))
        results = tuple(
            shortened(
                self._search_result(
                    resource,
                    hit,
                    row,
                    registry,
                    links,
                    matched_terms=matches.get(str(row["context_id"]), ()),
                    detail=request.detail,
                    more_chunks_matched=(
                        None
                        if hit.document_id is None
                        else more[document_of((hit, row, registry))]
                    ),
                ),
                request,
            )
            for hit, row, registry in page
        )
        if pending_log is not None:
            pending_log.append(
                self._query_log_row(
                    request,
                    authorized.principal,
                    policy_filters=authorized.policy_filters,
                    resource_name=resource.name,
                    results=results,
                    elapsed_ms=round((monotonic() - started) * 1000, 3),
                    caller=caller,
                    timings=timings,
                    hits=hits,
                    outcome=outcome,
                )
            )
        applied = scope.applied(excluded) if scope is not None else None
        return SearchContextResponse(
            results=results,
            detail=request.detail,
            degraded=outcome.degraded,
            entity_scope_applied=applied,
            safe_error_code=outcome.safe_error_code,
            text_no_match_reason=outcome.text_no_match_reason,
            scopes=(
                ()
                if self._own_scope is None
                else (
                    ScopeReport(
                        scope=self._own_scope,
                        model=request.model,
                        status="answered",
                        result_count=len(results),
                        degraded=outcome.degraded,
                        entity_scope_applied=applied,
                        text_no_match_reason=outcome.text_no_match_reason,
                    ),
                )
            ),
        )

    def _refuse_more_than_the_caps(self, request: SearchContextRequest) -> None:
        """A length above the server's own is refused, as `limit` is, and not
        quietly served as the shorter one."""
        for name, asked, cap in (
            ("snippet_chars", request.snippet_chars, self._settings.max_snippet_bytes),
            (
                "max_entities",
                request.max_entities,
                self._settings.max_entities_per_context,
            ),
            (
                "response_budget_chars",
                request.response_budget_chars,
                self._settings.max_response_bytes,
            ),
        ):
            if asked is not None and asked > cap:
                raise ContextServiceError(
                    MCPErrorCode.INVALID_REQUEST, f"{name} must not exceed {cap}"
                )

    def _to_count(self, outcome: SearchOutcome) -> tuple[SearchResult, ...]:
        """The candidates to check for `more_chunks_matched`, within the ceilings
        on what one search may read. Leaving some out only lowers the count."""
        ceiling = min(self._settings.max_candidates, self._settings.max_scan_rows)
        return outcome.held_back[: max(0, ceiling - len(outcome.results))]

    def _query_log_row(
        self,
        request: SearchContextRequest,
        principal: Principal,
        *,
        policy_filters: tuple[SearchFilter, ...],
        resource_name: str,
        results: tuple[SearchContextResult, ...],
        elapsed_ms: float,
        caller: CallerInfo | None,
        timings: PhaseTimings,
        hits: Sequence[SearchResult],
        outcome: SearchOutcome,
    ) -> Mapping[str, Any]:
        """Build one served query's log row.

        Built after authorization and policy filtering, so the row reflects
        what the caller was actually allowed to see — a log of pre-filter hits
        would leak the existence of documents the principal cannot read.

        The query fingerprint is always recorded and the text never is unless
        the target separately opted in: "which questions repeat, and which
        return nothing" is answerable without keeping what anyone typed.

        The tenant comes from the compiled policy filters rather than the
        principal's claim. Under grant-based authorization the claim is
        caller-supplied and ignored for policy, so logging it would file a
        served query under a tenant the caller merely asserted.
        """
        return self._base_log_row("search_context", caller) | {
            "principal_id": principal.subject_id,
            "tenant_id": _authorizing_tenant(policy_filters),
            "model_name": resource_name,
            **self._search_request_columns(request),
            "result_count": len(results),
            # The cheapest quality signal there is, materialized as a column
            # so it is a WHERE clause rather than a computation.
            "zero_results": not results,
            "returned_chunk_ids": [result.chunk_id for result in results],
            "top_score": results[0].score if results else None,
            "elapsed_ms": elapsed_ms,
            # Where this query's wall clock went, per phase, in milliseconds
            # (the breakdown #519 asked for, per request rather than per
            # `-v` run). Phase names and durations only -- the same thing
            # already considered safe to log at INFO.
            "phase_ms": _phase_ms_json(timings),
            # Which index build answered, so latency and recall attach to a
            # generation rather than to a model name that outlives it.
            "served_generation": (
                hits[0].provenance.generation if hits and not outcome.member_generations else None
            ),
            "served_generations": (
                json.dumps(dict(outcome.member_generations), sort_keys=True)
                if outcome.member_generations else None
            ),
            # The lease's own status, not inferred from whether any hit came
            # back: a degraded index answers "nothing matched" exactly as a
            # ready one does, and `hits[0]` above is already blind to that
            # for the same reason (issue #617, ask 3).
            "served_degraded": outcome.degraded,
            "served_safe_error_code": outcome.safe_error_code,
            "error_code": None,
        }

    def _get_document(
        self,
        request: GetDocumentRequest,
        pending_log: list[Mapping[str, Any]] | None = None,
        caller: CallerInfo | None = None,
    ) -> GetDocumentResponse:
        started = monotonic()
        authorized = self._authorize_resource(request.model)
        if request.limit > self._settings.max_document_chunks:
            raise ContextServiceError(
                MCPErrorCode.INVALID_REQUEST,
                f"limit must not exceed {self._settings.max_document_chunks}",
            )
        resource = authorized.resource
        registry_rows = self._repository.read_rows(
            resource.registry_relation,
            identity=authorized.warehouse_identity,
            predicates=(
                _eq("document_id", request.document_id),
                _eq("document_version_id", request.document_version_id),
            ),
            max_rows=2,
        )
        if len(registry_rows) != 1 or not self._authorization.can_read(
            authorized.principal,
            registry_rows[0],
            attributes=resource.policy_attributes,
        ):
            raise _not_found_or_denied()
        registry = registry_rows[0]
        rows = self._repository.read_rows(
            resource.context_relation,
            identity=authorized.warehouse_identity,
            predicates=(
                _eq("document_id", request.document_id),
                _eq("document_version_id", request.document_version_id),
            ),
            max_rows=self._settings.max_scan_rows,
        )
        if not rows or any(
            not self._authorization.can_read(
                authorized.principal,
                row,
                attributes=resource.policy_attributes,
            )
            for row in rows
        ):
            raise _not_found_or_denied()
        all_ordered = sorted(rows, key=_chunk_sort_key)
        ordered = all_ordered
        after = _decode_document_cursor(request)
        if after is not None:
            ordered = [row for row in ordered if _chunk_sort_key(row) > after]
        page = ordered[: request.limit]
        links = self._entity_links(
            resource,
            {str(row["context_id"]) for row in page},
            identity=authorized.warehouse_identity,
        )
        next_cursor = (
            _encode_cursor(
                {
                    "kind": "document",
                    "model": resource.name,
                    "document_id": request.document_id,
                    "document_version_id": request.document_version_id,
                    "after": list(_chunk_sort_key(page[-1])),
                }
            )
            if len(ordered) > len(page) and page
            else None
        )
        chunks = tuple(self._document_chunk(row, links) for row in page)
        if pending_log is not None:
            pending_log.append(
                self._base_log_row("get_document", caller)
                | {
                    "principal_id": authorized.principal.subject_id,
                    "tenant_id": _authorizing_tenant(authorized.policy_filters),
                    "model_name": resource.name,
                    "target_id": request.document_id,
                    "requested_limit": request.limit,
                    "result_count": len(chunks),
                    "zero_results": not chunks,
                    "returned_chunk_ids": [chunk.chunk_id for chunk in chunks],
                    "elapsed_ms": round((monotonic() - started) * 1000, 3),
                }
            )
        return GetDocumentResponse(
            document_id=request.document_id,
            document_version_id=request.document_version_id,
            source=_source(registry),
            interval=_interval(registry),
            freshness=_freshness(registry),
            lineage=_lineage(resource, all_ordered[0]),
            chunks=chunks,
            next_cursor=next_cursor,
            scope=self._own_scope,
        )

    def _get_context_lineage(
        self,
        request: GetContextLineageRequest,
        pending_log: list[Mapping[str, Any]] | None = None,
        caller: CallerInfo | None = None,
    ) -> GetContextLineageResponse:
        started = monotonic()
        authorized = self._authorize_resource(request.model)
        resource = authorized.resource
        field = {
            LineageReferenceType.DOCUMENT: "document_id",
            LineageReferenceType.DOCUMENT_VERSION: "document_version_id",
            LineageReferenceType.CONTEXT: "context_id",
            LineageReferenceType.CHUNK: "chunk_id",
            LineageReferenceType.SEARCH_RESULT: resource.id_field,
        }[request.reference_type]
        if field not in {"document_id", "document_version_id", "context_id", "chunk_id"}:
            raise ContextServiceError(
                MCPErrorCode.CAPABILITY_UNAVAILABLE,
                "The search result ID cannot be resolved to an agent-context record",
            )
        # The scan limit counts only rows the caller may read, so a hidden
        # document that is merely large answers as "unknown" (issue #874).
        rows = self._repository.read_admitted_rows(
            resource.context_relation,
            identity=authorized.warehouse_identity,
            predicates=(_eq(field, request.reference_id),),
            max_rows=self._settings.max_scan_rows,
            admit=lambda batch: self._readable_chunks(resource, authorized, batch),
        )
        rows = tuple(sorted(rows, key=_lineage_sort_key, reverse=True))
        for row in rows:
            version_id = row.get("document_version_id")
            if not isinstance(version_id, str):
                continue
            registry = self._registry_by_versions(
                resource,
                {version_id},
                identity=authorized.warehouse_identity,
                max_rows=self._settings.max_scan_rows,
            ).get(version_id)
            if registry is None or not self._can_read_pair(
                resource,
                authorized.principal,
                registry,
                row,
            ):
                continue
            context_id = _required_string(row, "context_id")
            links = self._entity_links(
                resource, {context_id}, identity=authorized.warehouse_identity
            )
            if pending_log is not None:
                pending_log.append(
                    self._base_log_row("get_context_lineage", caller)
                    | {
                        "principal_id": authorized.principal.subject_id,
                        "tenant_id": _authorizing_tenant(authorized.policy_filters),
                        "model_name": resource.name,
                        "target_id": request.reference_id,
                        "result_count": 1,
                        "zero_results": False,
                        "returned_chunk_ids": [
                            _required_string(row, "chunk_id"),
                        ],
                        "elapsed_ms": round((monotonic() - started) * 1000, 3),
                    }
                )
            return GetContextLineageResponse(
                record=ContextLineageRecord(
                    document_id=_required_string(row, "document_id"),
                    document_version_id=version_id,
                    context_id=context_id,
                    chunk_id=_required_string(row, "chunk_id"),
                    source=_source(registry),
                    citation=_citation(row),
                    entities=links.get(context_id, ()),
                    lineage=_lineage(resource, row),
                    scope=self._own_scope,
                )
            )
        raise _not_found_or_denied()

    def _get_entity_neighbors(
        self,
        request: GetEntityNeighborsRequest,
        pending_log: list[Mapping[str, Any]] | None = None,
        caller: CallerInfo | None = None,
    ) -> GetEntityNeighborsResponse:
        """Walk `context_entity_edges` outward from one entity (issue #796).

        Authorization is per edge and happens before an edge can be returned
        *or* walked through: an edge is served only if the caller may read the
        registry row and chunk of the context that asserts it, which is the test
        `search_context` applies to a hit, and of an endpoint that is a context
        itself (ADR-0108). Walking only authorized edges is what
        keeps a hidden first-hop edge from revealing a visible second-hop one.
        A caller who cannot see the model gets the denial search gives.

        The result is bounded three ways. `hops` is at most 3; `limit` caps the
        edges returned across all hops and `truncated` says when it bit; and
        every read carries `max_scan_rows`, so a hub whose edges outnumber the
        scan budget fails with a limit error rather than a quietly partial graph.
        """
        started = monotonic()
        authorized = self._authorize_resource(request.model)
        resource = authorized.resource
        if not resource.edge_relations:
            raise ContextServiceError(
                MCPErrorCode.CAPABILITY_UNAVAILABLE,
                "This context model publishes no context_entity_edges, so it has "
                "no entity neighborhoods to walk",
            )
        cap = min(request.limit, self._settings.max_neighbor_edges)
        frontier = self._neighbor_start_ids(request, resource, authorized)
        visited = set(frontier)
        taken: list[tuple[int, str, Mapping[str, Any], Mapping[str, Any]]] = []
        seen_edges: set[str] = set()
        truncated = False
        for hop in range(1, request.hops + 1):
            if not frontier:
                break
            candidates = {
                edge_id: row
                for edge_id, row in self._edges_touching(
                    resource, frontier, request, authorized
                ).items()
                if edge_id not in seen_edges and edge_holds_at(row, request.as_of)
            }
            readable = self._readable_edge_contexts(
                resource,
                authorized,
                {context for row in candidates.values() for context in edge_contexts(row)},
                scan_rows=self._settings.max_scan_rows,
            )
            edges = sorted(
                (row for row in candidates.values() if edge_contexts(row) <= readable.keys()),
                key=edge_sort_key,
            )
            room = cap - len(taken)
            if len(edges) > room:
                truncated = True
                edges = edges[:room]
            reached: set[str] = set()
            for row in edges:
                subject = str(row["subject_entity_id"])
                source = subject if subject in frontier else str(row["object_entity_id"])
                target = (
                    str(row["object_entity_id"]) if source == subject else subject
                )
                seen_edges.add(str(row["context_entity_edge_id"]))
                chunk = readable[str(row["context_id"])]
                taken.append((hop, source, row, chunk))
                if target not in visited:
                    reached.add(target)
            visited |= reached
            frontier = reached
            if truncated:
                break
        response_edges = tuple(
            self._neighbor_edge(hop, source, row, chunk)
            for hop, source, row, chunk in taken
        )
        starts = {
            source: _graph_entity(
                row, "subject" if str(row["subject_entity_id"]) == source else "object"
            )
            for hop, source, row, _ in taken
            if hop == 1
        }
        if pending_log is not None:
            pending_log.append(
                self._base_log_row("get_entity_neighbors", caller)
                | {
                    "principal_id": authorized.principal.subject_id,
                    "tenant_id": _authorizing_tenant(authorized.policy_filters),
                    "model_name": resource.name,
                    **self._neighbor_target_columns(request),
                    "requested_limit": request.limit,
                    "result_count": len(response_edges),
                    "zero_results": not response_edges,
                    "returned_chunk_ids": sorted(
                        {_required_string(chunk, "chunk_id") for _, _, _, chunk in taken}
                    ),
                    "elapsed_ms": round((monotonic() - started) * 1000, 3),
                }
            )
        return GetEntityNeighborsResponse(
            start=tuple(starts[key] for key in sorted(starts)),
            edges=response_edges,
            hops=request.hops,
            as_of=request.as_of,
            truncated=truncated,
            scope=self._own_scope,
        )

    def _neighbor_start_ids(
        self,
        request: GetEntityNeighborsRequest,
        resource: ContextResource,
        authorized: _AuthorizedResource,
    ) -> set[str]:
        """The entity ids a walk starts from.

        An `entity_id` is itself. A `term` is a declared vocabulary label, and
        names the entities whose `(namespace, key)` is `(vocabulary, label)` --
        the reading of a row `entity_scope` uses. A label declared in two
        vocabularies is refused, never guessed at: an agent that asked for
        "Postgres" and was walked from another system's would not know.
        """
        if request.entity_id is not None:
            return {request.entity_id}
        term = request.term
        assert term is not None  # the request validator permits no third case
        vocabularies = self._catalog.vocabularies
        if not vocabularies:
            raise ContextServiceError(
                MCPErrorCode.CAPABILITY_UNAVAILABLE,
                "term lookup requires the project to declare `vocabularies:`; "
                "this one declares none. Pass entity_id instead",
            )
        holders = sorted(
            name
            for name, vocabulary in vocabularies.items()
            if any(item.label == term for item in vocabulary.terms)
        )
        if not holders:
            raise ContextServiceError(
                MCPErrorCode.INVALID_REQUEST,
                f"'{term}' is not a declared vocabulary term. The declared "
                "terms are published as a context model's `entity_types`.",
            )
        if len(holders) > 1:
            raise ContextServiceError(
                MCPErrorCode.INVALID_REQUEST,
                f"'{term}' is declared in more than one vocabulary "
                f"({', '.join(holders)}); pass entity_id to say which",
            )
        key = canonical_entity_key(term)
        identity = authorized.warehouse_identity
        found: set[str] = set()
        for relation in resource.edge_relations:
            for side in ("subject", "object"):
                rows = self._repository.read_admitted_rows(
                    relation,
                    identity=identity,
                    predicates=(
                        _eq(f"{side}_entity_namespace", holders[0]),
                        _eq(f"{side}_entity_key", key),
                        _is_null("recorded_to"),
                    ),
                    max_rows=self._settings.max_scan_rows,
                    admit=lambda batch: self._readable_edges(resource, authorized, batch),
                )
                found.update(
                    str(row[f"{side}_entity_id"])
                    for row in rows
                    if isinstance(row.get(f"{side}_entity_id"), str)
                )
        return found

    def _edges_touching(
        self,
        resource: ContextResource,
        frontier: set[str],
        request: GetEntityNeighborsRequest,
        authorized: _AuthorizedResource,
    ) -> dict[str, Mapping[str, Any]]:
        """Current edges with an endpoint in `frontier`, by edge id.

        Both ends are read: a fact `A owns B` is as much a neighbor of B as of A,
        and `direction` is what tells the caller which way it points.
        """
        values = tuple(sorted(frontier))
        identity = authorized.warehouse_identity
        rows: dict[str, Mapping[str, Any]] = {}
        for relation in resource.edge_relations:
            for side in ("subject", "object"):
                predicates = [
                    _in(f"{side}_entity_id", values),
                    _is_null("recorded_to"),
                ]
                if request.relation_types:
                    predicates.append(_in("relation_type", request.relation_types))
                for row in self._repository.read_admitted_rows(
                    relation,
                    identity=identity,
                    predicates=tuple(predicates),
                    max_rows=self._settings.max_scan_rows,
                    admit=lambda batch: self._readable_edges(resource, authorized, batch),
                ):
                    edge_id = row.get("context_entity_edge_id")
                    if isinstance(edge_id, str):
                        rows[edge_id] = row
        return rows

    def _readable_edges(
        self,
        resource: ContextResource,
        authorized: _AuthorizedResource,
        edges: Sequence[Mapping[str, Any]],
    ) -> list[Mapping[str, Any]]:
        """The edges whose every context (`edge_contexts`) the caller may read.

        Used as a scan limit's admission test, so a hub the caller cannot read
        is not counted against `max_scan_rows` (issue #874)."""
        readable = self._readable_edge_contexts(
            resource,
            authorized,
            {context for edge in edges for context in edge_contexts(edge)},
            scan_rows=max(self._settings.max_scan_rows, _ADMISSION_SCAN_ROWS),
        )
        return [edge for edge in edges if edge_contexts(edge) <= readable.keys()]

    def _readable_chunks(
        self,
        resource: ContextResource,
        authorized: _AuthorizedResource,
        chunks: Sequence[Mapping[str, Any]],
    ) -> list[Mapping[str, Any]]:
        """The chunk rows whose registry row and chunk the caller may read, as
        a scan limit's admission test (issue #874)."""
        versions = {
            str(chunk["document_version_id"])
            for chunk in chunks
            if isinstance(chunk.get("document_version_id"), str)
        }
        registry = self._registry_by_versions(
            resource,
            versions,
            identity=authorized.warehouse_identity,
            max_rows=max(self._settings.max_scan_rows, _ADMISSION_SCAN_ROWS),
        )
        return [
            chunk
            for chunk in chunks
            if (document := registry.get(str(chunk.get("document_version_id")))) is not None
            and self._can_read_pair(resource, authorized.principal, document, chunk)
        ]

    def _readable_edge_contexts(
        self,
        resource: ContextResource,
        authorized: _AuthorizedResource,
        context_ids: set[str],
        *,
        scan_rows: int,
    ) -> dict[str, Mapping[str, Any]]:
        """The chunk row of each context in `context_ids` the caller may read.

        A context that is missing, ambiguous or denied is absent, so the edges it
        asserts are neither returned nor walked."""
        if not context_ids:
            return {}
        identity = authorized.warehouse_identity
        chunks: dict[str, list[Mapping[str, Any]]] = {}
        for row in self._repository.read_rows(
            resource.context_relation,
            identity=identity,
            predicates=(_in("context_id", tuple(sorted(context_ids))),),
            max_rows=scan_rows,
        ):
            if isinstance(row.get("context_id"), str):
                chunks.setdefault(str(row["context_id"]), []).append(row)
        versions = {
            str(row["document_version_id"])
            for rows in chunks.values()
            for row in rows
            if isinstance(row.get("document_version_id"), str)
        }
        registry = self._registry_by_versions(
            resource, versions, identity=identity, max_rows=scan_rows
        )
        readable: dict[str, Mapping[str, Any]] = {}
        for context_id, rows in chunks.items():
            if len(rows) != 1:
                continue
            chunk = rows[0]
            document = registry.get(str(chunk.get("document_version_id")))
            if (
                document is not None
                and document.get("document_id") == chunk.get("document_id")
                and self._can_read_pair(resource, authorized.principal, document, chunk)
            ):
                readable[context_id] = chunk
        return readable

    @staticmethod
    def _neighbor_edge(
        hop: int,
        source: str,
        row: Mapping[str, Any],
        chunk: Mapping[str, Any],
    ) -> EntityEdge:
        subject_is_source = str(row["subject_entity_id"]) == source
        return EntityEdge(
            edge_id=_required_string(row, "context_entity_edge_id"),
            hop=hop,
            relation_type=_required_string(row, "relation_type"),
            direction=edge_direction(row, source),
            source=_graph_entity(row, "subject" if subject_is_source else "object"),
            target=_graph_entity(row, "object" if subject_is_source else "subject"),
            relation_id=_required_string(row, "relation_id"),
            confidence=(
                float(row["confidence"]) if row.get("confidence") is not None else None
            ),
            interval=_interval(row),
            context_id=_required_string(chunk, "context_id"),
            document_id=_required_string(chunk, "document_id"),
            document_version_id=_required_string(chunk, "document_version_id"),
            citation=_citation(chunk),
        )

    def _business_filter(
        self,
        resource: ContextResource,
        value: BusinessFilter,
    ) -> SearchFilter:
        capability = next(
            (item for item in resource.business_filters if item.field == value.field),
            None,
        )
        if capability is None or value.operator not in capability.operators:
            raise ContextServiceError(
                MCPErrorCode.CAPABILITY_UNAVAILABLE,
                "The context model does not support the requested business filter",
            )
        return SearchFilter(
            value.field,
            SearchFilterOperator(value.operator.value),
            value.value,
        )

    def _chunks_for_hits(
        self,
        resource: ContextResource,
        hits: Sequence[SearchResult],
        *,
        identity: WarehouseIdentity,
    ) -> dict[str, Mapping[str, Any]]:
        if resource.id_field not in {"context_id", "chunk_id"}:
            raise ContextServiceError(
                MCPErrorCode.CAPABILITY_UNAVAILABLE,
                "The search index must use context_id or chunk_id for MCP retrieval",
            )
        values = tuple(sorted({self._hit_key(resource, hit) for hit in hits}))
        if not values:
            return {}
        rows = self._repository.read_rows(
            resource.context_relation,
            identity=identity,
            predicates=(_in(resource.id_field, values),),
            max_rows=self._settings.max_scan_rows,
        )
        return {
            str(row[resource.id_field]): row
            for row in rows
            if isinstance(row.get(resource.id_field), str)
        }

    @staticmethod
    def _hit_key(resource: ContextResource, hit: SearchResult) -> str:
        if resource.id_field == "context_id":
            return hit.record_id
        return hit.chunk_id or hit.record_id

    def _registry_by_versions(
        self,
        resource: ContextResource,
        versions: set[str],
        *,
        identity: WarehouseIdentity,
        max_rows: int,
    ) -> dict[str, Mapping[str, Any]]:
        if not versions:
            return {}
        rows = self._repository.read_rows(
            resource.registry_relation,
            identity=identity,
            predicates=(_in("document_version_id", tuple(sorted(versions))),),
            max_rows=max_rows,
        )
        return {
            str(row["document_version_id"]): row
            for row in rows
            if isinstance(row.get("document_version_id"), str)
        }

    def _entity_links(
        self,
        resource: ContextResource,
        context_ids: set[str],
        *,
        identity: WarehouseIdentity,
    ) -> dict[str, tuple[ContextEntity, ...]]:
        return self._entity_links_and_keys(
            resource, context_ids, identity=identity
        )[0]

    def _entity_links_and_keys(
        self,
        resource: ContextResource,
        context_ids: set[str],
        *,
        identity: WarehouseIdentity,
    ) -> tuple[
        dict[str, tuple[ContextEntity, ...]],
        dict[str, tuple[tuple[str, Any], ...]],
    ]:
        """The bounded entity list a response carries, and every link's key.

        Two returns from one read, because they answer different questions.
        The first is presentation and is capped at
        `max_entities_per_context`. The second is every
        `(entity_namespace, entity_key)` the rows carry, uncapped, because an
        entity scope decides whether a chunk *qualifies* -- and judging that
        against a truncated list would exclude a chunk whose qualifying term
        happened to fall past the cap, nondeterministically, since row order
        is not guaranteed (Codex review on #668). Uncapped costs nothing
        extra: these rows are already read, and the cap was only ever applied
        while projecting them.
        """
        grouped: dict[str, list[ContextEntity]] = {}
        keys: dict[str, list[tuple[str, Any]]] = {}
        if not context_ids:
            return {}, {}
        for relation in resource.entity_relations:
            rows = self._repository.read_rows(
                relation,
                identity=identity,
                predicates=(
                    _in("context_id", tuple(sorted(context_ids))),
                    _is_null("recorded_to"),
                ),
                max_rows=self._settings.max_scan_rows,
            )
            for row in rows:
                context_id = row.get("context_id")
                if not isinstance(context_id, str) or context_id not in context_ids:
                    continue
                entity = _entity(row)
                keys.setdefault(context_id, []).append(
                    (entity.namespace, entity.entity_key)
                )
                entities = grouped.setdefault(context_id, [])
                if len(entities) >= self._settings.max_entities_per_context:
                    continue
                entities.append(entity)
        return (
            {
                context_id: tuple(sorted(entities, key=lambda item: item.entity_id))
                for context_id, entities in grouped.items()
            },
            {
                context_id: tuple(pairs)
                for context_id, pairs in keys.items()
            },
        )

    def _declared_entity_types(self) -> tuple[str, ...] | None:
        """The labels a project's declaration offers, or None when it declares
        no vocabulary (issue #628).

        Two things change when a project has one, and both are the point:

        - **No scan.** The scanned answer below reads every entity-link row and
          then every chunk those rows name, and raises
          `ContextRepositoryLimitError` past `max_scan_rows` -- so on a large
          corpus a descriptor call fails outright. A declaration answers in
          constant time.
        - **Schema, not corpus.** The scanned answer is the entity names
          present in chunks *this caller* may read, which makes the descriptor
          a channel for learning what is in the corpus. The declared answer is
          what the operator wrote in `stel_project.yml`: the same kind of
          operator-authored schema as `schema_fields`, which this descriptor
          already publishes to every caller, and it says nothing about which
          documents exist. A caller can no longer use `entity_types` to find
          out what the corpus actually contains, which is a capability removed
          deliberately.

        Project-wide rather than per-model: `entity_namespace` is set by the
        `link_entities` transform's options per row, not declared per model, so
        there is nothing in the manifest that says which vocabulary a given
        context model links against. Narrowing it would mean reinstating the
        scan this exists to remove, for precision no reader has asked for -- a
        declaration describes the domain, and every context model in a project
        shares that domain.
        """
        vocabularies = self._catalog.vocabularies
        if not vocabularies:
            return None
        return tuple(
            sorted(
                {
                    term.label
                    for vocabulary in vocabularies.values()
                    for term in vocabulary.terms
                }
            )
        )

    def _resolve_entity_scope(
        self, scope: EntityScope | None
    ) -> _ResolvedEntityScope | None:
        """Turn a requested scope into the declared labels it accepts.

        Refuses rather than returning an empty scope in three cases, because
        each is a caller mistake and an empty result set would hide it: the
        project declares no vocabulary at all, the named class is not
        declared, or the named term is not declared. The messages name what
        *is* declared, matching how `values_from:` reports an unknown
        vocabulary at compile (issue #628).
        """
        if scope is None:
            return None
        vocabularies = self._catalog.vocabularies
        if not vocabularies:
            raise ContextServiceError(
                MCPErrorCode.CAPABILITY_UNAVAILABLE,
                "entity_scope requires the project to declare `vocabularies:`; "
                "this one declares none",
            )
        if scope.entity_class is not None:
            accepted = {
                (name, term.label)
                for name, vocabulary in vocabularies.items()
                for term in vocabulary.terms
                if term.entity_class is not None
                and scope.entity_class in (
                    term.entity_class,
                    *class_ancestors(term.entity_class, self._catalog.class_hierarchy),
                )
            }
            if not accepted:
                declared = sorted(
                    {
                        term.entity_class
                        for vocabulary in vocabularies.values()
                        for term in vocabulary.terms
                        if term.entity_class is not None
                    }
                )
                raise ContextServiceError(
                    MCPErrorCode.INVALID_REQUEST,
                    f"No declared term has class '{scope.entity_class}'. "
                    f"Declared classes: {declared or '(none)'}",
                )
            return _ResolvedEntityScope(
                requested=scope.entity_class,
                requested_is_class=True,
                expand=scope.expand,
                exact=frozenset(accepted),
                expanded=frozenset(),
            )
        term = scope.term
        assert term is not None  # the scope validator permits no third case
        holders = [
            (name, vocabulary)
            for name, vocabulary in vocabularies.items()
            if any(item.label == term for item in vocabulary.terms)
        ]
        if not holders:
            raise ContextServiceError(
                MCPErrorCode.INVALID_REQUEST,
                f"'{term}' is not a declared vocabulary term. The declared "
                f"terms are published as a context model's `entity_types`.",
            )
        # A label may be declared in more than one vocabulary; the scope
        # accepts it in each, and the hierarchy is walked per vocabulary so a
        # term never inherits another vocabulary's parents or children.
        expanded: set[tuple[str, str]] = set()
        for name, vocabulary in holders:
            if scope.expand is EntityExpansion.NARROWER:
                expanded.update(
                    (name, label) for label in vocabulary.narrower_labels(term)
                )
            elif scope.expand is EntityExpansion.BROADER:
                expanded.update(
                    (name, label) for label in vocabulary.broader_chain(term)
                )
        return _ResolvedEntityScope(
            requested=term,
            requested_is_class=False,
            expand=scope.expand,
            exact=frozenset((name, term) for name, _ in holders),
            expanded=frozenset(expanded),
        )

    def _entity_types(
        self,
        resource: ContextResource,
        principal: Principal,
        *,
        identity: WarehouseIdentity,
    ) -> tuple[str, ...]:
        declared = self._declared_entity_types()
        if declared is not None:
            return declared
        links: list[Mapping[str, Any]] = []
        for relation in resource.entity_relations:
            links.extend(
                self._repository.read_rows(
                    relation,
                    identity=identity,
                    predicates=(_is_null("recorded_to"),),
                    max_rows=self._settings.max_scan_rows,
                    columns=("context_id", "entity_name"),
                )
            )
            if len(links) > self._settings.max_scan_rows:
                raise ContextRepositoryLimitError(
                    "Entity-type discovery exceeded its scan limit"
                )
        context_ids = {
            str(row["context_id"])
            for row in links
            if isinstance(row.get("context_id"), str)
        }
        if not context_ids:
            return ()
        chunks = self._repository.read_rows(
            resource.context_relation,
            identity=identity,
            predicates=(_in("context_id", tuple(sorted(context_ids))),),
            max_rows=self._settings.max_scan_rows,
        )
        readable = {
            str(row["context_id"])
            for row in chunks
            if isinstance(row.get("context_id"), str)
            and self._authorization.can_read(
                principal,
                row,
                attributes=resource.policy_attributes,
            )
        }
        return tuple(
            sorted(
                {
                    str(row["entity_name"])
                    for row in links
                    if row.get("context_id") in readable
                    and isinstance(row.get("entity_name"), str)
                }
            )
        )

    def _search_result(
        self,
        resource: ContextResource,
        hit: SearchResult,
        row: Mapping[str, Any],
        registry: Mapping[str, Any],
        links: Mapping[str, tuple[ContextEntity, ...]],
        *,
        matched_terms: tuple[MatchedTerm, ...],
        detail: SearchDetail,
        more_chunks_matched: int | None,
    ) -> SearchContextResult:
        snippet, truncated = _truncate_text(
            _required_string(row, "text"),
            self._settings.max_snippet_bytes,
        )
        context_id = _required_string(row, "context_id")
        lineage_resource = resource
        if resource.group_members:
            if hit.provenance.model not in {member.model for member in resource.group_members}:
                raise ContextServiceError(
                    MCPErrorCode.CAPABILITY_UNAVAILABLE,
                    "A search result does not belong to the requested group",
                )
            member_resource = self._catalog.get(hit.provenance.model)
            if member_resource is None:
                raise ContextServiceError(
                    MCPErrorCode.CAPABILITY_UNAVAILABLE,
                    "A search group member is missing from the catalog",
                )
            lineage_resource = member_resource
        full = detail == "full"
        return SearchContextResult(
            rank=hit.rank,
            score=hit.score,
            scope=self._own_scope,
            document_id=_required_string(row, "document_id"),
            document_version_id=_required_string(row, "document_version_id"),
            context_id=context_id,
            chunk_id=_required_string(row, "chunk_id"),
            snippet=snippet,
            snippet_truncated=truncated,
            source_version=_required_string(registry, "source_version"),
            entities=links.get(context_id, ()),
            citation=_citation(row),
            interval=_interval(row) if full else None,
            freshness=_freshness(row) if full else None,
            lineage=(
                _lineage(lineage_resource, row).model_copy(
                    update={"search_index_unique_id": hit.provenance.unique_id}
                )
                if full
                else None
            ),
            # From the hit, not the warehouse row: `search()` already resolved
            # exactly the declared `returned: true` set, so this needs no
            # second read and cannot disagree with what the model declares.
            attributes=json_value(hit.metadata),
            matched_terms=matched_terms,
            more_chunks_matched=more_chunks_matched,
            served_model=hit.provenance.model,
            served_generation=hit.provenance.generation,
        )

    def _document_chunk(
        self,
        row: Mapping[str, Any],
        links: Mapping[str, tuple[ContextEntity, ...]],
    ) -> DocumentChunk:
        text, truncated = _truncate_text(
            _required_string(row, "text"),
            self._settings.max_chunk_bytes,
        )
        context_id = _required_string(row, "context_id")
        return DocumentChunk(
            context_id=context_id,
            chunk_id=_required_string(row, "chunk_id"),
            chunk_index=int(row["chunk_index"]),
            text=text,
            text_truncated=truncated,
            citation=_citation(row),
            entities=links.get(context_id, ()),
        )

    def _can_read_pair(
        self,
        resource: ContextResource,
        principal: Principal,
        registry: Mapping[str, Any],
        chunk: Mapping[str, Any],
    ) -> bool:
        return self._authorization.can_read(
            principal,
            registry,
            attributes=resource.policy_attributes,
        ) and self._authorization.can_read(
            principal,
            chunk,
            attributes=resource.policy_attributes,
        )


# Bound on the lookups that decide whether one batch of scanned rows is
# readable. Those lookups must not hit the scan limit themselves, or a hidden
# batch would reveal itself through them instead.
_ADMISSION_SCAN_ROWS = 10_000


def _load_org_policy(
    project_dir: Path, *, personal: bool
) -> SharingPolicy | OrgPolicyProblem:
    """The org policy this server serves until it stops (ADR-0083).

    One that cannot be used does not stop the server: search has nothing to do
    with sharing. It is reported to whoever asks, by kind only, and in full in
    this server's own log.
    """
    if personal:
        # That project's `sharing.yml` is the person's own rules.
        return "missing"
    try:
        return load_sharing_policy(project_dir / SHARING_POLICY_FILENAME, layer="org")
    except SharingPolicyError as error:
        if error.problem == "missing":
            return "missing"
        log.warning("Nothing can be shared with this group. %s", error)
        return "invalid" if error.problem == "invalid" else "unreadable"


def _not_found_or_denied() -> ContextServiceError:
    return ContextServiceError(
        MCPErrorCode.NOT_FOUND_OR_DENIED,
        "The requested governed context is unavailable",
    )


def _eq(column: str, value: str) -> ReadPredicate:
    return ReadPredicate(column, ReadPredicateOperator.EQUAL, value)


def _in(column: str, values: tuple[str, ...]) -> ReadPredicate:
    return ReadPredicate(column, ReadPredicateOperator.IN, values)


def _is_null(column: str) -> ReadPredicate:
    return ReadPredicate(column, ReadPredicateOperator.IS_NULL)


def _required_string(row: Mapping[str, Any], field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise ContextServiceError(
            MCPErrorCode.INTERNAL,
            "A governed context relation contains an invalid contract row",
        )
    return value


def _authorizing_tenant(policy_filters: tuple[SearchFilter, ...]) -> str | None:
    """The tenant the query was actually filtered to, if exactly one.

    Ground truth for the audit log: this is what was sent to the warehouse,
    not what the caller claimed. `None` for a public model or a multi-tenant
    grant, where no single value is the honest answer.
    """
    for policy_filter in policy_filters:
        if policy_filter.field == "tenant_id":
            value = policy_filter.value
            return value if isinstance(value, str) else None
    return None


def _source(row: Mapping[str, Any]) -> DocumentSource:
    source_uri = row.get("source_uri")
    return DocumentSource(
        source_system=_required_string(row, "source_system"),
        source_key=_required_string(row, "source_key"),
        source_uri=source_uri if isinstance(source_uri, str) else None,
        source_version=_required_string(row, "source_version"),
        source_content_hash=_required_string(row, "source_content_hash"),
    )


def _interval(row: Mapping[str, Any]) -> ContextInterval:
    recorded_from = row.get("recorded_from")
    if not isinstance(recorded_from, datetime):
        raise ContextServiceError(
            MCPErrorCode.INTERNAL,
            "A governed context relation contains an invalid contract row",
        )
    return ContextInterval(
        validity_known=row.get("validity_known") is True,
        valid_from=row.get("valid_from"),
        valid_to=row.get("valid_to"),
        recorded_from=recorded_from,
        recorded_to=row.get("recorded_to"),
    )


def _freshness(row: Mapping[str, Any]) -> FreshnessDescriptor:
    return FreshnessDescriptor(
        status=freshness_status(row).value,
        source_updated_at=row.get("source_updated_at"),
        source_observed_at=row.get("source_observed_at"),
        freshness_checked_at=row.get("freshness_checked_at"),
        refresh_due_at=row.get("refresh_due_at"),
        stale_after=row.get("stale_after"),
    )


def _citation(row: Mapping[str, Any]) -> CitationDescriptor:
    locator = citation_locator(row)
    return CitationDescriptor.model_validate(locator)


def _lineage(resource: ContextResource, row: Mapping[str, Any]) -> CompactLineage:
    return CompactLineage(
        resources=resource.lineage_resources,
        upstream_unique_id=_required_string(row, "upstream_unique_id"),
        invocation_id=_required_string(row, "invocation_id"),
        parser_identity=_optional_string(row.get("parser_identity")),
        transform_identity=_optional_string(row.get("transform_identity")),
        provider_identity=_optional_string(row.get("provider_identity")),
        model_identity=_optional_string(row.get("model_identity")),
        prompt_fingerprint=_optional_string(row.get("prompt_fingerprint")),
        schema_fingerprint=_optional_string(row.get("schema_fingerprint")),
        provenance_fingerprint=_required_string(row, "provenance_fingerprint"),
        search_index_unique_id=resource.unique_id,
        store_type=resource.store_type,
    )


def _scope_pool_size(request: SearchContextRequest, ceiling: int) -> int:
    """How deep a scoped request retrieves before the scope filters it.

    `candidate_limit` when the caller set one, which is what makes the
    documented advice true: raising it deepens the pool the scope sees.
    Otherwise the same default `search()` would have computed for its own
    candidates, so an unset `candidate_limit` behaves as it does everywhere
    else. Bounded by the server's `max_candidates` because this is the number
    of hits the service will then read chunks and registry rows for.
    """
    requested = request.candidate_limit or max(request.limit * 4, 50)
    return max(request.limit, min(requested, ceiling))


def _declared_entity_key(label: str) -> Any:
    """The decoded `entity_key` a declared term's link row carries.

    Compared forward — label to key — rather than decoding a row's key back
    into a label, because `canonical_entity_key` is this project's encoding
    and its inverse is not published. A forward comparison cannot drift from
    it; a hand-written decoder could.

    Deliberately uncached: a module-level cache here would be process-global
    state that outlives the test that filled it, and the encoding is a JSON
    round trip over a short string.
    """
    return json.loads(canonical_entity_key(label))


@dataclass(frozen=True)
class _ResolvedEntityScope:
    """A requested `entity_scope` resolved against the declaration (#628).

    Matching is `(entity_namespace, entity_key)` against `(vocabulary name,
    term label)` — the same reading of a link row that
    `config.vocabulary.declared_terms` defines and the concept cloud uses, so
    the two cannot disagree about what a link row means. A row whose
    namespace names no declared vocabulary therefore matches nothing, which
    is what keeps a fuzzy or hand-maintained resolver's rows from satisfying
    a scope that names a declared class.
    """

    requested: str
    requested_is_class: bool
    expand: EntityExpansion
    exact: frozenset[tuple[str, str]]
    expanded: frozenset[tuple[str, str]]

    def matches(
        self, link_keys: Sequence[tuple[str, Any]]
    ) -> tuple[MatchedTerm, ...]:
        """Every accepted term one chunk's links satisfy.

        `link_keys` is every `(entity_namespace, entity_key)` the chunk's link
        rows carry, uncapped — see `_entity_links_and_keys` for why the
        bounded presentation list is the wrong input here.

        Sorted so a response is stable across runs: the link order comes from
        the warehouse and the accepted set from a frozenset, neither of which
        a caller should see vary.
        """
        found: list[MatchedTerm] = []
        for namespace, label in sorted(self.exact | self.expanded):
            expected = _declared_entity_key(label)
            for link_namespace, link_key in link_keys:
                if link_namespace == namespace and link_key == expected:
                    found.append(
                        MatchedTerm(
                            namespace=namespace,
                            label=label,
                            requested=self.requested,
                            relation=self._relation(namespace, label),
                        )
                    )
                    break
        return tuple(found)

    def _relation(
        self, namespace: str, label: str
    ) -> Literal["exact", "narrower", "broader", "class_member"]:
        if (namespace, label) in self.exact:
            return "class_member" if self.requested_is_class else "exact"
        return "narrower" if self.expand is EntityExpansion.NARROWER else "broader"

    def applied(self, excluded: int) -> AppliedEntityScope:
        return AppliedEntityScope(
            requested_class=self.requested if self.requested_is_class else None,
            requested_term=None if self.requested_is_class else self.requested,
            expand=self.expand,
            # Requested terms first, then the expanded ones, each sorted: a
            # caller reading the head of the list sees what it asked for.
            accepted_terms=(
                tuple(sorted({label for _, label in self.exact}))
                + tuple(sorted({label for _, label in self.expanded}))
            ),
            expanded_terms=tuple(sorted({label for _, label in self.expanded})),
            results_excluded=excluded,
        )


def _entity(row: Mapping[str, Any]) -> ContextEntity:
    key = row.get("entity_key")
    if isinstance(key, str):
        try:
            key = json.loads(key)
        except json.JSONDecodeError:
            pass
    return ContextEntity(
        namespace=_required_string(row, "entity_namespace"),
        name=_required_string(row, "entity_name"),
        entity_id=_required_string(row, "entity_id"),
        entity_key=cast(Any, key),
        dbt_unique_id=_optional_string(row.get("dbt_unique_id")),
        relationship_type=_required_string(row, "relationship_type"),
        confidence=(
            float(row["confidence"]) if row.get("confidence") is not None else None
        ),
    )


def _graph_entity(row: Mapping[str, Any], side: str) -> GraphEntity:
    key = row.get(f"{side}_entity_key")
    if isinstance(key, str):
        try:
            key = json.loads(key)
        except json.JSONDecodeError:
            pass
    return GraphEntity(
        namespace=_required_string(row, f"{side}_entity_namespace"),
        name=_required_string(row, f"{side}_entity_name"),
        entity_id=_required_string(row, f"{side}_entity_id"),
        entity_key=cast(Any, key),
    )


def _optional_string(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _truncate_text(value: str, limit: int) -> tuple[str, bool]:
    encoded = value.encode()
    if len(encoded) <= limit:
        return value, False
    return encoded[:limit].decode("utf-8", errors="ignore"), True


def _chunk_sort_key(row: Mapping[str, Any]) -> tuple[int, str]:
    return int(row.get("chunk_index", -1)), str(row.get("context_id", ""))


def _lineage_sort_key(row: Mapping[str, Any]) -> tuple[str, str, int, str]:
    return (
        str(row.get("recorded_from", "")),
        str(row.get("document_version_id", "")),
        int(row.get("chunk_index", -1)),
        str(row.get("context_id", "")),
    )


def _encode_cursor(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(value: str) -> Mapping[str, Any]:
    try:
        padded = value + "=" * (-len(value) % 4)
        decoded = json.loads(base64.urlsafe_b64decode(padded).decode())
    except Exception:
        # Any failure to decode caller-supplied text is an invalid cursor, not
        # an internal error: a 4,000-character run of `[` raises RecursionError
        # from the JSON parser, which no tuple of "expected" types lists
        # (ALE-881, MCP-17). Raised `from None` so no parser text escapes.
        raise ContextServiceError(
            MCPErrorCode.INVALID_REQUEST,
            "The pagination cursor is invalid",
        ) from None
    if not isinstance(decoded, dict):
        raise ContextServiceError(
            MCPErrorCode.INVALID_REQUEST,
            "The pagination cursor is invalid",
        )
    return decoded


def _response_too_large() -> ContextServiceError:
    return ContextServiceError(
        MCPErrorCode.RESPONSE_LIMIT,
        "The context response exceeded its configured size limit",
    )


def _addressed_model(scope: ContextScope, model: str) -> Mapping[str, Any]:
    """The query-log columns naming a call's model. A group's never goes in
    `model_name`, where it would be counted with a personal model of that name."""
    if scope == "group":
        return {"scope": "group", "model_name": None, "group_model": model}
    return {"model_name": model}


def _group_report(
    model: str | None, reply: SearchContextResponse, *, result_count: int
) -> ScopeReport:
    """What the group said of its own half of a search."""
    return ScopeReport(
        scope="group",
        model=model,
        status="answered" if reply.error is None else "missing",
        result_count=result_count,
        degraded=reply.degraded,
        entity_scope_applied=reply.entity_scope_applied,
        text_no_match_reason=reply.text_no_match_reason,
        error=reply.error,
    )


@dataclass(frozen=True, slots=True)
class _ListCursor:
    """Where a catalog page starts: which side, and where on it."""

    on_group: bool = False
    # The last personal model already listed.
    after: str | None = None
    # The group server's own cursor, opaque here.
    upstream: str | None = None


def _encode_group_cursor(upstream: str | None) -> str:
    return _encode_cursor({"kind": "group_models", "cursor": upstream})


def _decode_list_cursor(value: str | None, *, federated: bool) -> _ListCursor:
    if value is None:
        return _ListCursor()
    payload = _decode_cursor(value)
    if federated and payload.get("kind") == "group_models":
        upstream = payload.get("cursor")
        if upstream is None or isinstance(upstream, str):
            return _ListCursor(on_group=True, upstream=upstream)
    after = payload.get("after")
    if payload.get("kind") != "models" or not isinstance(after, str):
        raise ContextServiceError(
            MCPErrorCode.INVALID_REQUEST,
            "The pagination cursor is invalid",
        )
    return _ListCursor(after=after)


def _decode_document_cursor(
    request: GetDocumentRequest,
) -> tuple[int, str] | None:
    if request.cursor is None:
        return None
    payload = _decode_cursor(request.cursor)
    after = payload.get("after")
    if (
        payload.get("kind") != "document"
        or payload.get("model") != request.model
        or payload.get("document_id") != request.document_id
        or payload.get("document_version_id") != request.document_version_id
        or not isinstance(after, list)
        or len(after) != 2
        or not isinstance(after[0], int)
        or not isinstance(after[1], str)
    ):
        raise ContextServiceError(
            MCPErrorCode.INVALID_REQUEST,
            "The pagination cursor is invalid",
        )
    return after[0], after[1]


def _refuse_unenforceable_identity(session: SearchSession) -> None:
    """Refuse at startup if this warehouse cannot execute reads as a principal.

    The whole value of identity-scoped serving is that the warehouse refuses a
    query stel should not have issued. An adapter that cannot narrow its
    principal would serve every caller on the operator's credentials while the
    deployment believed otherwise — a silent success, which is worse than not
    offering the feature (issue #395, ADR-0010).
    """
    warehouse_type = session.resolve(None).profile.warehouse.type
    if not adapter_supports_identity_scoped_connection(warehouse_type):
        raise ValueError(
            f"warehouse.type='{warehouse_type}' cannot execute reads as a named "
            "principal, so enforce_warehouse_identity cannot be honoured. "
            "Serving would silently use the operator's credentials for every "
            "caller."
        )
