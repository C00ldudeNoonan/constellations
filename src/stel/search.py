from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from datetime import date, datetime
from enum import StrEnum
from math import isfinite
from pathlib import Path
from threading import Condition, Lock, RLock
from time import perf_counter
from types import MappingProxyType
from typing import Any, cast

import pyarrow as pa

from .adapters import WarehouseAdapter, create_adapter
from .adapters.base import (
    OPERATOR_IDENTITY,
    RETRIEVAL_PUBLISH_STAGE,
    AdapterError,
    StateScope,
    WarehouseIdentity,
)
from .adapters.serialized import SerializedAdapter
from .compiler import validate_project_contract, validate_retrieval_capabilities
from .config import load_project
from .config.model import ModelConfig, SearchAttributeConfig
from .config.search_partition import SearchGroupConfig, SearchPartitionConfig
from .document_order import (
    document_key,
    interleave_documents,
    page_by_document,
    take_turns,
)
from .embedding import (
    effective_search_config,
    embed_query,
    resolve_search_embedding_identity,
    resolve_search_embedding_options,
)
from .profile import (
    ProfileError,
    ResolvedEmbeddingOptions,
    ResolvedProfile,
    apply_source_path_overrides,
    resolve_profile,
)
from .providers import ProviderError
from .retrieval import (
    RetrievalCapabilityError,
    RetrievalError,
    RetrievalFeature,
    RetrievalPredicate,
    RetrievalPredicateOperator,
    RetrievalStore,
    ServingCoordinator,
    StoreRole,
    collection_config_fingerprint,
    create_store,
)
from .retrieval.base import canonical_predicate_value, predicate_value_problem
from .retrieval.coordination import STATUS_DEGRADED, QueryLease, ServingCoordinationError
from .retrieval.group_pins import GroupPinRequest, pin_group
from .retrieval.group_routing import partition_may_match
from .retrieval.query_pins import SessionQueryPins
from .sharing.hidden import NOTHING_WITHDRAWN, UNREADABLE, Withdrawn, WithdrawnList
from .sharing.reach import reach_of
from .timing import PhaseTimings

log = logging.getLogger(__name__)


class SearchError(Exception):
    """A query failure that is safe to display without request contents."""


class SearchMode(StrEnum):
    VECTOR = "vector"
    TEXT = "text"
    HYBRID = "hybrid"


class SearchFilterOperator(StrEnum):
    EQUAL = "eq"
    NOT_EQUAL = "ne"
    LESS_THAN = "lt"
    LESS_THAN_OR_EQUAL = "le"
    GREATER_THAN = "gt"
    GREATER_THAN_OR_EQUAL = "ge"
    IN = "in"
    # Overlap against an array-valued attribute (issue #397): "the row's
    # groups include at least one of mine". IN cannot express this -- it asks
    # whether a scalar column is one of several values, which is the inverse.
    ARRAY_CONTAINS_ANY = "array_contains_any"


SearchScalar = str | int | float | bool | date | datetime
_TUPLE_VALUED_FILTER_OPERATORS = frozenset(
    {SearchFilterOperator.IN, SearchFilterOperator.ARRAY_CONTAINS_ANY}
)
_SCORE_COLUMNS = ("_distance", "_score", "_relevance_score")
_RESERVED_SCORE_COLUMNS = frozenset(_SCORE_COLUMNS)


@dataclass(frozen=True, slots=True, repr=False)
class SearchFilter:
    field: str
    operator: SearchFilterOperator
    value: SearchScalar | tuple[SearchScalar, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or not self.field:
            raise ValueError("search filter field must not be empty")
        try:
            operator = SearchFilterOperator(self.operator)
        except ValueError:
            raise ValueError("search filter operator is invalid") from None
        object.__setattr__(self, "operator", operator)
        if operator in _TUPLE_VALUED_FILTER_OPERATORS:
            values = tuple(self.value) if isinstance(self.value, list | tuple) else ()
            if not values:
                raise ValueError(
                    f"search {operator.value} filters require at least one value"
                )
            object.__setattr__(self, "value", values)
        elif isinstance(self.value, list | tuple):
            raise ValueError("search scalar filters require one value")

    def __repr__(self) -> str:
        return (
            f"SearchFilter(field={self.field!r}, operator={self.operator.value!r}, "
            "value=<redacted>)"
        )


# The most records one request may ask for. Named because the evaluator
# sizes its document-granularity over-fetch against it (issue #532).
SEARCH_LIMIT_CEILING = 1000

HYBRID_RANKS_DOCUMENTS = (
    "group_by chunk is for text and vector searches; hybrid search always ranks documents"
)
GROUPS_RANK_DOCUMENTS = (
    "group_by chunk is not available on a search group, which always ranks documents"
)


class SearchGrouping(StrEnum):
    """What a vector or text ranking is ordered by (ADR-0110)."""

    # Every document's best chunk, then every document's second.
    DOCUMENT = "document"
    # The store's own order, in which one document can take every place.
    CHUNK = "chunk"


@dataclass(frozen=True, slots=True, repr=False)
class SearchRequest:
    model: str
    query: str | None = None
    vector: tuple[float, ...] | None = None
    mode: SearchMode = SearchMode.HYBRID
    limit: int = 10
    candidate_limit: int | None = None
    filters: tuple[SearchFilter, ...] = ()
    fields: tuple[str, ...] = ()
    consistency: str = "strong"
    max_chunks_per_document: int | None = None
    group_by: SearchGrouping = SearchGrouping.DOCUMENT

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model:
            raise ValueError("search model must not be empty")
        try:
            mode = SearchMode(self.mode)
        except ValueError:
            raise ValueError("search mode is invalid") from None
        object.__setattr__(self, "mode", mode)
        if self.query is not None and (
            not isinstance(self.query, str)
            or not self.query
            or len(self.query.encode()) > 32_768
        ):
            raise ValueError("search query must be a non-empty string within 32768 bytes")
        if isinstance(self.limit, bool) or not 1 <= self.limit <= SEARCH_LIMIT_CEILING:
            raise ValueError(f"search limit must be between 1 and {SEARCH_LIMIT_CEILING}")
        if self.candidate_limit is not None and (
            isinstance(self.candidate_limit, bool)
            or not self.limit <= self.candidate_limit <= SEARCH_LIMIT_CEILING
        ):
            raise ValueError(
                f"search candidate_limit must be between limit and {SEARCH_LIMIT_CEILING}"
            )
        if self.vector is not None:
            if any(isinstance(value, bool) for value in self.vector):
                raise ValueError("search vector must contain finite numeric values")
            vector = tuple(float(value) for value in self.vector)
            if not vector or any(not isfinite(value) for value in vector):
                raise ValueError("search vector must contain finite numeric values")
            object.__setattr__(self, "vector", vector)
        filters = tuple(self.filters)
        if any(not isinstance(item, SearchFilter) for item in filters):
            raise ValueError("search filters must be SearchFilter values")
        object.__setattr__(self, "filters", filters)
        fields = tuple(self.fields)
        if any(not isinstance(field, str) or not field for field in fields):
            raise ValueError("search fields must be non-empty strings")
        if len(fields) != len(set(fields)):
            raise ValueError("search fields must not contain duplicates")
        object.__setattr__(self, "fields", fields)
        if not isinstance(self.consistency, str) or not self.consistency:
            raise ValueError("search consistency must not be empty")
        if self.max_chunks_per_document is not None and (
            isinstance(self.max_chunks_per_document, bool)
            or self.max_chunks_per_document < 1
        ):
            raise ValueError("search max_chunks_per_document must be at least 1")
        try:
            grouping = SearchGrouping(self.group_by)
        except ValueError:
            raise ValueError("search group_by is invalid") from None
        object.__setattr__(self, "group_by", grouping)
        if grouping == SearchGrouping.CHUNK and mode == SearchMode.HYBRID:
            raise ValueError(HYBRID_RANKS_DOCUMENTS)

    def __repr__(self) -> str:
        return (
            f"SearchRequest(model={self.model!r}, mode={self.mode.value!r}, "
            f"limit={self.limit!r}, candidate_limit={self.candidate_limit!r}, "
            f"filters={self.filters!r}, fields={self.fields!r}, "
            f"consistency={self.consistency!r}, "
            f"max_chunks_per_document={self.max_chunks_per_document!r}, "
            f"group_by={self.group_by.value!r}, query=<redacted>, vector=<redacted>)"
        )


@dataclass(frozen=True, slots=True)
class SearchProvenance:
    project: str
    model: str
    unique_id: str
    target: str
    store_type: str
    logical_collection: str
    physical_collection: str
    # The ready generation the query lease pinned (issue #528). The physical
    # collection name usually carries it as a suffix, but not for an index
    # published before generations existed, and a consumer should not have to
    # parse a name to learn which build answered it.
    generation: str | None
    upstream: str
    embedding: Mapping[str, Any] | None

    def __post_init__(self) -> None:
        if self.embedding is not None:
            object.__setattr__(self, "embedding", _frozen_mapping(self.embedding))

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "model": self.model,
            "unique_id": self.unique_id,
            "target": self.target,
            "store_type": self.store_type,
            "logical_collection": self.logical_collection,
            "physical_collection": self.physical_collection,
            "generation": self.generation,
            "upstream": self.upstream,
            "embedding": json_value(self.embedding),
        }


@dataclass(frozen=True, slots=True)
class SearchResult:
    record_id: str
    document_id: str | None
    chunk_id: str | None
    rank: int
    score: float
    raw_score: float | None
    raw_score_kind: str | None
    text: Mapping[str, Any]
    metadata: Mapping[str, Any]
    display: Mapping[str, Any]
    contributing_ranks: Mapping[str, int]
    provenance: SearchProvenance
    # How many more chunks of this document were among the candidates and are
    # not in the results: a floor, since deeper ones were never fetched. None
    # when the hit has no document id.
    more_chunks_matched: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", _frozen_mapping(self.text))
        object.__setattr__(self, "metadata", _frozen_mapping(self.metadata))
        object.__setattr__(self, "display", _frozen_mapping(self.display))
        object.__setattr__(
            self, "contributing_ranks", MappingProxyType(dict(self.contributing_ranks))
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "rank": self.rank,
            "score": self.score,
            "raw_score": self.raw_score,
            "raw_score_kind": self.raw_score_kind,
            "text": json_value(self.text),
            "metadata": json_value(self.metadata),
            "display": json_value(self.display),
            "contributing_ranks": dict(self.contributing_ranks),
            "provenance": self.provenance.to_dict(),
            "more_chunks_matched": self.more_chunks_matched,
        }


# The index's own tokenizer keeps no word of the query (issue #1157).
NO_SEARCHABLE_TERMS = "no_searchable_terms"


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    """Ranked results plus the generation-pinned lease's serving status.

    Zero hits carry this too: a degraded index answers "nothing matched"
    exactly as a ready one does, and without this a reader has no way to
    tell a stale answer from a healthy one -- the gap issue #617's ask 3
    describes. `safe_error_code` is set only when `degraded` is, mirroring
    the same ledger column `stel serving status` already explains in words.

    `text_no_match_reason` says why the text channel could not match anything,
    `NO_SEARCHABLE_TERMS` being the only reason. Null in vector mode, which has
    no text channel; in hybrid mode there can be vector hits beside it.
    """

    results: tuple[SearchResult, ...]
    degraded: bool
    safe_error_code: str | None
    member_generations: Mapping[str, str] = dataclass_field(default_factory=dict)
    text_no_match_reason: str | None = None
    # The candidates `more_chunks_matched` counts. A service that checks each
    # row against its caller has to check these too before it states a count.
    held_back: tuple[SearchResult, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "member_generations", MappingProxyType(dict(self.member_generations))
        )


@dataclass(frozen=True, slots=True)
class SearchGroupMember:
    model: str
    logical_collection: str
    config_fingerprint: str
    partition: SearchPartitionConfig


@dataclass(frozen=True, slots=True)
class _RankedRow:
    record_id: str
    values: Mapping[str, Any]
    raw_score: float | None
    raw_score_kind: str | None


@dataclass(frozen=True, slots=True)
class _ScoredRow:
    record_id: str
    values: Mapping[str, Any]
    score: float
    raw_score: float | None
    raw_score_kind: str | None
    contributing_ranks: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class _ResolvedProject:
    project_config: Any
    models: tuple[ModelConfig, ...]
    models_by_name: Mapping[str, ModelConfig]
    profile: ResolvedProfile
    # Whether any model is built from landed shares. Only then can something have
    # been taken back, so no other project ever asks (ADR-0106).
    takes_shares: bool


# How long `SearchSession.close()` waits for operations still holding the
# warehouse connection before leaving the close to the last of them. The MCP
# limiter abandons a timed-out worker rather than joining it, so a request can
# outlive the service that served it; its query lease releases on this very
# connection, and closing under it would leak the lease.
_DRAIN_SECONDS = 30.0


@dataclass
class _HeldWarehouse:
    """The session's warehouse connection and who is using it.

    `holders` counts operations inside `SearchSession.warehouse()` on this
    connection. Retiring marks it as no longer the session's; the last holder
    to leave closes it, so an operation that captured it before the retire --
    one still holding a query lease, whose release runs on this connection --
    finishes on a live connection rather than a closed one.
    """

    raw: WarehouseAdapter
    guarded: WarehouseAdapter
    holders: int = 0
    retired: bool = False
    closed: bool = False


class SearchSession:
    """Query setup a long-lived server reuses across requests (issue #523).

    A query's embedding and index lookups are per request; its durable pin
    may be shared across requests. Compiling the project, resolving the
    profile and opening the retrieval store are not: none of them can change under a running server,
    which is why `WarehouseContextRepository` already caches the first two.
    The search path cached none of them, so every MCP request redid all three.

    Holding the store open is the reason this class exists, and it buys far
    more than the connect it saves. `LanceDBStore.__enter__` builds the
    `lancedb.Session` that carries the configured index cache budget (#479),
    and a store closed after every query throws that cache away before a
    second query can hit it. Measured against the 3.6M-row prod collection
    over GCS, holding one store open across queries took `vector_search` from
    7.87s to 0.76s and `text_search` from 5.86s to 1.00s -- an order of
    magnitude, and the explanation for the "warm is no faster than cold"
    observation in both #461 and #519.

    The warehouse connection is held too, when the adapter says one may
    outlive a request (`supports_held_connection`). A served query opens the
    warehouse for its lease, then again for every re-read of the hits' rows
    and once more for the query log -- three or more opens per request, each
    a credential resolution on BigQuery -- and every one now shares the
    session's connection. A file-backed DuckDB warehouse still connects per
    call, because its open handle is an exclusive lock that would block
    `stel run` in another process for as long as the server ran. A DuckDB
    store in the warehouse file defeats that: the store held above is the
    same file, so a run is refused until the server exits (#996).

    Remote operator queries share a durable pin between requests (#541),
    validating it at each admission. File-backed warehouses keep per-query
    pins so an idle server does not block the local build loop.

    Concurrency: the MCP tools are registered as synchronous functions, so the
    SDK runs them off the event loop and concurrent callers are not
    serialized. `store_guard()` serializes store I/O per store, and the #432
    lesson is why it is not wider than that -- a lock spanning the whole query
    would serialize the lease round trips and the provider call too, which is
    serialized execution rather than serialized I/O.
    """

    def __init__(
        self,
        project: str | Path,
        *,
        target: str | None,
        profiles_dir: Path | None,
    ) -> None:
        self.project_dir = Path(project).resolve()
        self._target = target
        self._profiles_dir = profiles_dir
        self._lock = RLock()
        self._resolved: _ResolvedProject | None = None
        self._stores: dict[str, RetrievalStore] = {}
        self._store_locks: dict[str, Lock] = {}
        self._schema_ensured = False
        # The held warehouse, if the adapter allows one: the entered adapter
        # (to close) and its per-statement guard (to hand out). None until
        # the first operation, and None again after a discard.
        self._held: _HeldWarehouse | None = None
        self._statement_lock = Lock()
        self._drained = Condition(self._lock)
        # Decided on the first open and remembered, so a file-backed warehouse
        # does not construct a throwaway adapter per call to ask again.
        self._warehouse_holdable: bool | None = None
        self._query_pins: SessionQueryPins | None = None
        self._withdrawn = WithdrawnList(lambda: self.warehouse(None))

    def withdrawn(self, timings: PhaseTimings | None) -> Withdrawn:
        """What people took back and is not deleted yet (ADR-0106).

        Every row this session hands to a reader is checked against it: index
        rows in `_execute_query`, table rows in `WarehouseContextRepository`. Ask
        before reading them, never after: `stel revoke` could finish in between
        and empty the list while the rows are the old ones.

        Read as the operator, whoever asks: a caller's own identity may not be
        able to see the tombstones, and that must not look like there are none.
        Refuses when they cannot be read, and never says how many there are.
        """
        if not self.resolve(timings).takes_shares:
            return NOTHING_WITHDRAWN
        with timings.phase("withdrawn") if timings is not None else nullcontext():
            try:
                return self._withdrawn.current()
            except Exception as error:  # a driver's own text can quote a row
                log.warning(
                    "could not read the record of withdrawn shares [%s]", type(error).__name__
                )
                raise SearchError(UNREADABLE) from None

    @contextmanager
    def query_lease(
        self, coordinator: ServingCoordinator, scope: StateScope, *, legacy_scope: StateScope,
        timings: PhaseTimings,
    ) -> Iterator[QueryLease]:
        """Share pins only where a held operator connection is supported."""
        with self._lock:
            if self._held is not None and self._query_pins is None:
                self._query_pins = SessionQueryPins(lambda: self.warehouse(None))
            pins = self._query_pins
        if pins is not None:
            with pins.query(
                coordinator, scope, legacy_scope=legacy_scope, timings=timings
            ) as lease:
                yield lease
            return
        with timings.phase("lease"):
            lease = coordinator.acquire_query(scope, legacy_scope=legacy_scope)
        try:
            yield lease
        finally:
            with timings.phase("lease"):
                coordinator.release_query(lease)

    def resolve(self, timings: PhaseTimings | None) -> _ResolvedProject:
        """Compile the project and resolve the profile, once per session."""
        with self._lock:
            if self._resolved is None:
                with timings.phase("compile") if timings is not None else nullcontext():
                    project_config, sources, models = load_project(self.project_dir)
                    validate_project_contract(
                        project_config, sources, models, self.project_dir
                    )
                    resolved = resolve_profile(
                        project_config,
                        self.project_dir,
                        target=self._target,
                        profiles_dir=self._profiles_dir,
                    )
                self._resolved = _ResolvedProject(
                    project_config=project_config,
                    models=tuple(models),
                    models_by_name={item.name: item for item in models},
                    profile=resolved,
                    takes_shares=bool(
                        reach_of(apply_source_path_overrides(sources, resolved), models).models
                    ),
                )
            return self._resolved

    def store(
        self,
        alias: str,
        build: Callable[[], RetrievalStore],
        timings: PhaseTimings,
    ) -> RetrievalStore:
        """Return an entered store for `alias`, opening it on first use.

        The store stays open for the life of the session; `close()` releases
        it. `build` is called only on a miss, so a cache hit costs no store
        construction and, more to the point, no reconnect.
        """
        with self._lock:
            store = self._stores.get(alias)
            if store is None:
                opening = perf_counter()
                store = build()
                try:
                    store.__enter__()
                except RetrievalError as error:
                    raise SearchError(str(error)) from None
                timings.add("store_open", perf_counter() - opening)
                self._stores[alias] = store
                self._store_locks[alias] = Lock()
            return store

    @contextmanager
    def warehouse(
        self,
        timings: PhaseTimings | None,
        *,
        identity: WarehouseIdentity = OPERATOR_IDENTITY,
    ) -> Iterator[WarehouseAdapter]:
        """An open warehouse adapter for one operation, connecting as `identity`.

        Held across operations when the adapter allows it, opened and closed
        per call otherwise. A held adapter serializes concurrent tool threads
        per statement, not per operation: the #432 lesson is that a lock
        spanning a whole query serializes execution rather than I/O. An
        `AdapterError` inside the block retires the held connection, so the
        next operation reconnects rather than inheriting the failure; the
        connection itself closes once every operation using it has left.

        Only the **operator** connection is ever held. A narrower identity
        (issue #395, ADR-0010) opens and closes per call: the session holds
        one connection, and handing a caller-scoped one to the next request
        would be the exact confusion this seam exists to prevent. Holding
        per identity needs a bounded, swept pool — deferred to the adapter
        work, where the cost it saves can be measured rather than guessed.
        """
        resolved = self.resolve(timings).profile
        if not identity.is_operator:
            connecting = perf_counter()
            with create_adapter(
                resolved.warehouse, project_dir=self.project_dir, identity=identity
            ) as adapter:
                _record(timings, "warehouse_connect", perf_counter() - connecting)
                yield adapter
            return
        with self._lock:
            held, fresh = self._warehouse_for_call(resolved, timings)
            if held is not None:
                held.holders += 1
        if held is None:
            assert fresh is not None
            connecting = perf_counter()
            with fresh as adapter:
                # Timed on entry rather than around the block: the `with`
                # spans the whole operation, and what is wanted is the connect.
                _record(timings, "warehouse_connect", perf_counter() - connecting)
                yield adapter
            return
        try:
            yield held.guarded
        except AdapterError:
            self.retire_warehouse(held.guarded)
            raise
        finally:
            self._release(held)

    def _warehouse_for_call(
        self, resolved: ResolvedProfile, timings: PhaseTimings | None
    ) -> tuple[_HeldWarehouse | None, WarehouseAdapter | None]:
        """The held connection, or an unentered adapter for this call alone.

        The adapter decides which on the first call and the answer is kept,
        so a file-backed warehouse constructs exactly one adapter per call
        rather than a second to ask again. Called under the session lock.
        """
        if self._held is not None:
            return self._held, None
        adapter = create_adapter(resolved.warehouse, project_dir=self.project_dir)
        if self._warehouse_holdable is None:
            self._warehouse_holdable = adapter.supports_held_connection()
        if not self._warehouse_holdable:
            return None, adapter
        connecting = perf_counter()
        adapter.__enter__()
        _record(timings, "warehouse_connect", perf_counter() - connecting)
        self._held = _HeldWarehouse(
            raw=adapter,
            guarded=cast(WarehouseAdapter, SerializedAdapter(adapter, self._statement_lock)),
        )
        return self._held, None

    def _release(self, held: _HeldWarehouse) -> None:
        with self._lock:
            held.holders -= 1
            closing = held.retired and held.holders == 0 and _take_close(held)
            self._drained.notify_all()
        if closing:
            _close_quietly(held.raw)

    def retire_warehouse(self, adapter: WarehouseAdapter) -> None:
        """Stop handing out `adapter`, if it is still the session's connection.

        Identity-checked: two operations that captured the same connection
        can fail in turn, and the second must not retire the replacement the
        first's failure already caused. The connection closes when its last
        holder leaves, not here -- an operation that captured it before the
        retire may still be releasing its query lease on it.
        """
        with self._lock:
            held = self._held
            if held is None or held.guarded is not adapter:
                return
            self._held = None
            held.retired = True
            closing = held.holders == 0 and _take_close(held)
        if closing:
            _close_quietly(held.raw)

    def _close_warehouse(self) -> None:
        """Retire the held connection and wait for its holders to finish.

        A service can close while a request is still running -- the MCP
        limiter abandons a timed-out worker rather than joining it -- and
        that request may hold a query lease whose release runs on this
        connection. Closing under it would leak the lease and block
        publication until `stel serving recover`. So the close waits for the
        holders, up to `_DRAIN_SECONDS`; past that the last holder closes the
        connection when it leaves, and a warning says so.
        """
        with self._lock:
            held = self._held
            self._held = None
            if held is None:
                return
            held.retired = True
            drained = self._drained.wait_for(
                lambda: held.holders == 0, timeout=_DRAIN_SECONDS
            )
            closing = drained and _take_close(held)
            remaining = held.holders
        if closing:
            _close_quietly(held.raw)
        elif not drained:
            log.warning(
                "Closing the search session with %d warehouse operation(s) still "
                "running; the connection closes when the last one finishes",
                remaining,
            )

    def needs_schema_ensure(self) -> bool:
        """Whether a coordinator built now should create the serving tables.

        True until one has (issue #535). The tables cannot vanish under a
        running session, so re-creating them per query bought nothing and cost
        two BigQuery jobs and a column probe on every request.
        """
        with self._lock:
            return not self._schema_ensured

    def mark_schema_ensured(self) -> None:
        """Record that a coordinator finished creating the serving tables.

        Called after the coordinator is built, not before: a construction that
        raised has not ensured anything, and the next query should try again
        rather than inherit an assumption from a failure.
        """
        with self._lock:
            self._schema_ensured = True

    def store_guard(self, alias: str) -> AbstractContextManager[Any]:
        """Serialize store I/O for one alias across concurrent tool threads."""
        with self._lock:
            guard = self._store_locks.get(alias)
        return nullcontext() if guard is None else guard

    def discard_store(self, alias: str) -> None:
        """Drop a store whose connection failed, so the next query rebuilds it.

        A cached connection that has broken stays broken, and every later
        query would inherit the failure. Exiting is best-effort for the same
        reason: the store is already being discarded, and a failure to close a
        broken connection must not mask the error that caused the discard.
        """
        with self._lock:
            store = self._stores.pop(alias, None)
            self._store_locks.pop(alias, None)
        if store is not None:
            try:
                store.__exit__(None, None, None)
            except Exception:  # see the docstring
                log.debug("Discarding a failed retrieval store raised on close")

    def close(self) -> None:
        if self._query_pins is not None:
            self._query_pins.close()
        with self._lock:
            aliases = list(self._stores)
        for alias in aliases:
            self.discard_store(alias)
        self._close_warehouse()
        with self._lock:
            self._resolved = None


def _take_close(held: _HeldWarehouse) -> bool:
    """Claim the one close of a retired connection. Called under the lock."""
    if held.closed:
        return False
    held.closed = True
    return True


def _close_quietly(adapter: WarehouseAdapter) -> None:
    """Best-effort, for the same reason `discard_store` is: the connection is
    already retired, and a failure to close a broken one must not mask the
    error that retired it."""
    try:
        adapter.__exit__(None, None, None)
    except Exception:  # see the docstring
        log.debug("Closing a retired warehouse connection raised")


def _record(timings: PhaseTimings | None, phase: str, seconds: float) -> None:
    if timings is not None:
        timings.add(phase, seconds)


def search(
    project: str | Path,
    request: SearchRequest,
    *,
    target: str | None = None,
    profiles_dir: Path | None = None,
    policy_filters: Sequence[SearchFilter] = (),
    timings: PhaseTimings | None = None,
    session: SearchSession | None = None,
) -> SearchOutcome:
    """Query a published search index through a generation-pinned read lease.

    `policy_filters` is the trusted authorization context for governed
    indexes: the calling service — not the end user — supplies predicates
    that must constrain every policy-role attribute. They are composed with
    user filters as mandatory prefilters inside the store; a governed query
    without them fails closed. Public indexes reject the argument.

    `timings` collects per-phase wall clock for one query (issue #519).
    Passed in rather than returned because the outcome is the contract and
    callers read the phases differently: the CLI prints them, a server
    would export them. Omitted, one is created and only logged.

    `session` supplies the reusable half of that setup (issue #523). Omitted,
    a private one is built and closed around this single query, which is what
    a one-shot CLI invocation wants; a long-lived server passes one in and
    keeps the compiled project and the open store across requests.
    """
    timings = PhaseTimings() if timings is None else timings
    started = perf_counter()
    owned_session = session is None
    if session is None:
        session = SearchSession(project, target=target, profiles_dir=profiles_dir)
    elif session.project_dir != Path(project).resolve():
        # Both were given and they disagree. Silently preferring one would
        # serve results from a project the caller did not name.
        raise SearchError(
            "The search session belongs to a different project than the one queried"
        )
    try:
        return _search(
            session, request, policy_filters=policy_filters, timings=timings, started=started
        )
    finally:
        if owned_session:
            session.close()


# What `stel mcp serve --max-group-fanout` also defaults to, so an evaluation
# refuses the queries a default server would.
DEFAULT_MAX_GROUP_FANOUT = 16


def _member_fingerprint(
    model: ModelConfig, models_by_name: Mapping[str, ModelConfig], resolved: ResolvedProfile
) -> str:
    """The fingerprint a member's serving generation must have published under."""
    config = model.search
    if config is None or resolved.retrieval is None:
        raise SearchError("The active profile has no retrieval configuration")
    store_config = resolved.retrieval.stores.get(config.store or resolved.retrieval.default)
    if store_config is None:
        raise SearchError("A search group selects an unavailable retrieval store")
    options = _search_embedding_options(model, models_by_name, resolved)
    effective = effective_search_config(
        model, models_by_name,
        profile_options=options.provider_options if options is not None else None,
    )
    return collection_config_fingerprint(effective, store_type=store_config.type)


def compiled_group_members(
    session: SearchSession, group: SearchGroupConfig
) -> tuple[SearchGroupMember, ...]:
    """The members `stel compile` would write to the manifest for `group`.

    For a caller that just compiled the project and has no manifest to read
    (`stel eval`, ADR-0089). `_search_group` refuses a manifest that differs
    from the project it resolves, so the two sources cannot answer differently.
    """
    context = session.resolve(None)
    members: list[SearchGroupMember] = []
    for name in group.members:
        model = context.models_by_name[name]
        assert model.search is not None and model.search.partition is not None
        members.append(
            SearchGroupMember(
                model=name,
                logical_collection=model.search.collection or name,
                config_fingerprint=_member_fingerprint(
                    model, context.models_by_name, context.profile
                ),
                partition=model.search.partition,
            )
        )
    return tuple(members)


def _search_group(
    session: SearchSession,
    request: SearchRequest,
    members: Sequence[SearchGroupMember],
    *,
    max_fanout: int,
    policy_filters: Sequence[SearchFilter],
    timings: PhaseTimings,
) -> SearchOutcome:
    """Query the manifest's members under their own simultaneously held pins."""
    if not members:
        raise SearchError("The search group has no members; recompile the project")
    if request.group_by == SearchGrouping.CHUNK:
        raise SearchError(GROUPS_RANK_DOCUMENTS)
    context = session.resolve(timings)
    resolved = context.profile
    if resolved.retrieval is None:
        raise SearchError("The active profile has no retrieval configuration")
    models: list[ModelConfig] = []
    pins: list[GroupPinRequest] = []
    selected: list[int] = []
    for index, member in enumerate(members):
        model = context.models_by_name.get(member.model)
        if model is None or model.search is None:
            raise SearchError("A search group member is missing; recompile the project")
        config = model.search
        if not config.document_id_field:
            raise SearchError(
                f"Search group member '{model.name}' must declare document_id_field "
                "for document-grain ranking"
            )
        if request.mode.value not in config.query.modes:
            raise SearchError(f"Search index '{model.name}' does not allow {request.mode.value}")
        if config.partition != member.partition or (config.collection or model.name) != (
            member.logical_collection
        ):
            raise SearchError("A search group member differs from the manifest; recompile")
        validate_retrieval_capabilities([model], context.project_config, resolved)
        predicates = _resolve_predicates(model, request.filters)
        _resolve_result_fields(model, request.fields)
        if config.access == "governed":
            if request.consistency != "strong" or not policy_filters:
                raise SearchError("Governed search requires strong consistency and policy filters")
            _resolve_policy_predicates(model, policy_filters)
        elif policy_filters:
            raise SearchError("Public search indexes do not accept policy filters")
        if partition_may_match(member.partition, predicates):
            selected.append(index)
        models.append(model)
    if len(selected) > max_fanout:
        raise SearchError(
            f"Search group selects {len(selected)} members, exceeding max_fanout "
            f"({max_fanout}); narrow the partition filter or raise --max-group-fanout"
        )
    for member, model in zip(members, models, strict=True):
        if _member_fingerprint(model, context.models_by_name, resolved) != (
            member.config_fingerprint
        ):
            raise SearchError("A search group member differs from the manifest; recompile")
    for member, model in zip(members, models, strict=True):
        config = model.search
        assert config is not None
        alias = config.store or resolved.retrieval.default
        store_config = resolved.retrieval.stores.get(alias)
        assert store_config is not None
        store = session.store(
            alias,
            lambda store_config=store_config, alias=alias: create_store(
                store_config, project_name=context.project_config.name,
                target_name=resolved.target_name, alias=alias, role=StoreRole.SERVE,
            ),
            timings,
        )
        _validate_capabilities(
            model, request, store.capabilities(), store_type=store_config.type,
            policy_filters=policy_filters,
        )
        descriptor = store.state_descriptor(member.logical_collection)
        pins.append(GroupPinRequest(
            StateScope.for_target_descriptor(
                model.name, stage=RETRIEVAL_PUBLISH_STAGE, descriptor=descriptor.descriptor()
            ),
            StateScope.for_target_descriptor(
                model.name, stage=RETRIEVAL_PUBLISH_STAGE,
                descriptor=descriptor.legacy_descriptor(),
            ),
            member.config_fingerprint,
        ))
    withdrawn = session.withdrawn(timings)
    try:
        with session.warehouse(timings) as adapter:
            ensuring = session.needs_schema_ensure()
            coordinator = ServingCoordinator(adapter, ensure_schema=ensuring)
            if ensuring:
                session.mark_schema_ensured()
            with pin_group(coordinator, pins) as leases:
                if not selected:
                    return SearchOutcome((), False, None)
                with timings.phase("embed"):
                    vector = _resolve_query_vector(
                        models[selected[0]], context.models_by_name, request, resolved=resolved
                    )
                outcomes = {
                    members[index].model: _member_outcome(
                        session, replace(request, model=members[index].model, vector=vector),
                        policy_filters=policy_filters, timings=timings,
                        pinned=(coordinator, leases[index], withdrawn),
                    )
                    for index in selected
                }
                degraded = any(outcome.degraded for outcome in outcomes.values())
                error_code = next(
                    (outcome.safe_error_code for outcome in outcomes.values()
                     if outcome.safe_error_code is not None), None
                )
                results, held_back = _group_page(outcomes, request)
                return SearchOutcome(
                    results, degraded, error_code,
                    {members[index].model: leases[index].pinned_generation for index in selected},
                    # Only if every member says so: members may be in stores
                    # whose tokenizers differ.
                    text_no_match_reason=(
                        NO_SEARCHABLE_TERMS
                        if all(
                            outcome.text_no_match_reason == NO_SEARCHABLE_TERMS
                            for outcome in outcomes.values()
                        )
                        else None
                    ),
                    held_back=held_back,
                )
    except (AdapterError, RetrievalError) as error:
        raise SearchError(str(error)) from None


# A vector or text member ranks chunks, so its first `limit` rows can all
# belong to one document and hide the member's second document from the
# group's document-grain fusion (issue #883). Widen by the same factor the
# retrieval evaluator uses until the member shows `limit` distinct documents.
_GROUP_MEMBER_WIDEN = 4


def _member_outcome(
    session: SearchSession,
    request: SearchRequest,
    *,
    policy_filters: Sequence[SearchFilter],
    timings: PhaseTimings,
    pinned: tuple[ServingCoordinator, QueryLease, Withdrawn],
) -> SearchOutcome:
    """One group member's ranking, deep enough to hold `request.limit` documents.

    The group's own page is capped per document, so a member's is not. Hybrid
    already returns a document-interleaved list, so it is queried once.
    Otherwise the member is asked in its store's order, which is what the
    fusion ranks a document's chunks by, and asked again, wider, until it holds `limit` distinct
    documents, returned fewer rows than asked (nothing more matches), or the
    request ceiling is reached."""
    wanted = request.limit
    current = replace(
        request,
        max_chunks_per_document=None,
        group_by=(
            SearchGrouping.DOCUMENT
            if request.mode == SearchMode.HYBRID
            else SearchGrouping.CHUNK
        ),
    )
    while True:
        outcome = _search(
            session, current, policy_filters=policy_filters, timings=timings,
            started=perf_counter(), pinned=pinned,
        )
        if request.mode == SearchMode.HYBRID:
            return outcome
        documents = {item.document_id for item in outcome.results}
        if (
            len(documents) >= wanted
            or len(outcome.results) < current.limit
            or current.limit >= SEARCH_LIMIT_CEILING
        ):
            return outcome
        widened = min(current.limit * _GROUP_MEMBER_WIDEN, SEARCH_LIMIT_CEILING)
        candidates = current.candidate_limit
        current = replace(
            current,
            limit=widened,
            candidate_limit=None if candidates is None else max(candidates, widened),
        )


def _search(
    session: SearchSession,
    request: SearchRequest,
    *,
    policy_filters: Sequence[SearchFilter],
    timings: PhaseTimings,
    started: float,
    pinned: tuple[ServingCoordinator, QueryLease, Withdrawn] | None = None,
) -> SearchOutcome:
    context = session.resolve(timings)
    project_config = context.project_config
    resolved = context.profile
    model = context.models_by_name.get(request.model)
    if model is None or model.search is None:
        raise SearchError(f"Search index '{request.model}' was not found")
    validate_retrieval_capabilities([model], project_config, resolved)
    search_config = model.search
    if resolved.retrieval is None:
        raise SearchError("The active profile has no retrieval configuration")
    alias = search_config.store or resolved.retrieval.default
    store_config = resolved.retrieval.stores.get(alias)
    if store_config is None:
        raise SearchError("The search index selects an unavailable retrieval store")
    if request.mode.value not in search_config.query.modes:
        raise SearchError(
            f"Search index '{model.name}' does not allow {request.mode.value} queries"
        )
    if request.max_chunks_per_document is not None and search_config.document_id_field is None:
        raise SearchError(
            f"Search index '{model.name}' declares no document_id_field, so "
            "max_chunks_per_document has no documents to count by; leave it out, or "
            "declare the field and republish"
        )
    # Querying: ANN latency depends on the index staying resident, which is
    # what the session's held-open store actually delivers (issue #523).
    store = session.store(
        alias,
        lambda: create_store(
            store_config,
            project_name=project_config.name,
            target_name=resolved.target_name,
            alias=alias,
            role=StoreRole.SERVE,
        ),
        timings,
    )
    _validate_capabilities(
        model,
        request,
        store.capabilities(),
        store_type=store_config.type,
        policy_filters=policy_filters,
    )
    if search_config.access == "governed":
        if request.consistency != "strong":
            raise SearchError("Governed search indexes require strong consistency")
        if not policy_filters:
            raise SearchError(
                "Governed search indexes fail closed without trusted policy filters; "
                "the calling service must supply the authorization context"
            )
        policy_predicates = _resolve_policy_predicates(model, policy_filters)
    else:
        if policy_filters:
            raise SearchError("Public search indexes do not accept policy filters")
        policy_predicates = ()
    predicates = policy_predicates + _resolve_predicates(model, request.filters)
    included_fields = _resolve_result_fields(model, request.fields)
    models_by_name = context.models_by_name
    embedding_options = _search_embedding_options(
        model,
        models_by_name,
        resolved,
    )
    effective_config = effective_search_config(
        model,
        models_by_name,
        profile_options=embedding_options.provider_options
        if embedding_options is not None
        else None,
    )
    expected_fingerprint = collection_config_fingerprint(
        effective_config,
        store_type=store_config.type,
    )
    logical_collection = search_config.collection or model.name
    state_descriptor = store.state_descriptor(logical_collection)
    state_scope = StateScope.for_target_descriptor(
        model.name,
        stage=RETRIEVAL_PUBLISH_STAGE,
        descriptor=state_descriptor.descriptor(),
    )
    # Only read when the current key misses, to tell "never published" apart
    # from "published before #355 re-keyed the scope" (issue #413).
    legacy_state_scope = StateScope.for_target_descriptor(
        model.name,
        stage=RETRIEVAL_PUBLISH_STAGE,
        descriptor=state_descriptor.legacy_descriptor(),
    )
    candidate_limit = request.candidate_limit or min(max(request.limit * 4, 50), 1000)
    withdrawn = session.withdrawn(timings) if pinned is None else pinned[2]

    try:
        warehouse = session.warehouse(timings) if pinned is None else nullcontext(None)
        with warehouse as adapter:
            if pinned is None:
                assert adapter is not None
                ensuring_schema = session.needs_schema_ensure()
                coordinator = ServingCoordinator(adapter, ensure_schema=ensuring_schema)
                if ensuring_schema:
                    session.mark_schema_ensured()
                query_lease = session.query_lease(
                    coordinator, state_scope, legacy_scope=legacy_state_scope, timings=timings
                )
            else:
                coordinator, group_lease, _ = pinned
                if group_lease.scope != state_scope:
                    raise SearchError("The group pin does not match the member's serving scope")
                query_lease = nullcontext(group_lease)
            with query_lease as lease:
                if lease.config_fingerprint != expected_fingerprint:
                    raise SearchError(
                        f"Search index '{model.name}' was published under a different "
                        "configuration; republish it"
                    )
                # The shared lease pins the ready generation through query
                # embedding, store search, and result validation.
                with timings.phase("embed"):
                    query_vector = _resolve_query_vector(
                        model,
                        models_by_name,
                        request,
                        resolved=resolved,
                    )
                # Follow the ledger's activation pointer (issue #355) rather
                # than recomputing the name: the logical collection resolves
                # to whichever generation the lease pinned. A null pointer is
                # every index published before generations existed, and means
                # the unsuffixed default.
                physical_collection = (
                    lease.pinned_collection
                    or store.physical_collection(logical_collection)
                )
                with session.store_guard(alias):
                    with timings.phase("inspect"):
                        metadata = store.inspect_collection(physical_collection)
                    if metadata is None:
                        raise SearchError(
                            f"Search index '{model.name}' has not been published; "
                            "run `stel run`"
                        )
                    if metadata.config_fingerprint != expected_fingerprint:
                        raise SearchError(
                            f"Search index '{model.name}' is stale or incompatible; "
                            "republish it"
                        )
                    if metadata.physical_generation != lease.pinned_generation:
                        raise SearchError(
                            f"Search index '{model.name}' does not match its ready "
                            "generation; recover or republish the serving scope"
                        )
                    ranked = _execute_query(
                        model,
                        store,
                        physical_collection,
                        request,
                        query_vector,
                        predicates,
                        candidate_limit,
                        included_fields,
                        timings,
                        withdrawn,
                    )
                    text_no_match_reason = _text_no_match_reason(
                        model, store, physical_collection, request, ranked, timings
                    )
                with timings.phase("lease"):
                    coordinator.validate_query(lease)
    except SearchError:
        raise
    except (AdapterError, RetrievalError) as error:
        if pinned is not None and isinstance(error, AdapterError):
            # The outer group warehouse must see this to retire a held connection.
            raise
        # A cached store that has failed stays failed, and every later query
        # on this session would inherit it -- so drop it and let the next one
        # reopen (issue #523). AdapterError is a warehouse failure, not a
        # store one, and leaves the store cached; `session.warehouse()` has
        # already retired a held connection on it.
        # Admission/drain refusals do not mean the store failed. Closing it
        # here could interrupt another reader that still holds its pin (#541).
        if isinstance(error, RetrievalError) and not isinstance(error, ServingCoordinationError):
            session.discard_store(alias)
        raise SearchError(str(error)) from None

    vector_config = effective_config.get("vector")
    embedding = vector_config.get("embedding") if isinstance(vector_config, dict) else None
    upstream = (model.depends_on or [""])[0]
    provenance = SearchProvenance(
        project=project_config.name,
        model=model.name,
        unique_id=f"search_index.{project_config.name}.{model.name}",
        target=resolved.target_name,
        store_type=store_config.type,
        logical_collection=logical_collection,
        physical_collection=physical_collection,
        generation=lease.pinned_generation,
        upstream=upstream,
        embedding=embedding if isinstance(embedding, Mapping) else None,
    )
    # Phase names and seconds only: no query text, no row values, nothing
    # from the index. Safe at INFO, which is where `-v` reads (issue #519).
    log.info(
        "search %s mode=%s: %.3fs total (%s)",
        model.name,
        request.mode.value,
        perf_counter() - started,
        " ".join(
            f"{name}={seconds:.3f}s"
            for name, seconds in sorted(timings.snapshot().items())
        )
        or "no phases recorded",
    )
    results, held_back = _page_of_results(
        [
            _to_result(
                model,
                item,
                rank=rank,
                included_fields=included_fields,
                provenance=provenance,
            )
            for rank, item in enumerate(ranked, 1)
        ],
        (),
        request,
    )
    return SearchOutcome(
        results=results,
        degraded=lease.status == STATUS_DEGRADED,
        safe_error_code=lease.safe_error_code,
        text_no_match_reason=text_no_match_reason,
        held_back=held_back,
    )


def _page_of_results(
    ranked: Sequence[SearchResult],
    deeper: Sequence[SearchResult],
    request: SearchRequest,
) -> tuple[tuple[SearchResult, ...], tuple[SearchResult, ...]]:
    """The hits to return, saying what each one's document held back, and that.

    `deeper` is candidates that may be counted and never returned."""

    def key(result: SearchResult) -> tuple[str, str]:
        return document_key(result.document_id, result.record_id)

    page, held_back = page_by_document(
        ranked,
        key,
        limit=request.limit,
        max_chunks_per_document=request.max_chunks_per_document,
    )
    shown = {key(result) for result in page}
    held_back.extend(result for result in deeper if key(result) in shown)
    more = Counter(key(result) for result in held_back)
    return (
        tuple(
            replace(
                result,
                rank=rank,
                more_chunks_matched=(
                    None if result.document_id is None else more[key(result)]
                ),
            )
            for rank, result in enumerate(page, 1)
        ),
        tuple(held_back),
    )


def _validate_capabilities(
    model: ModelConfig,
    request: SearchRequest,
    capabilities: Any,
    *,
    store_type: str,
    policy_filters: Sequence[SearchFilter],
) -> None:
    search_config = model.search
    assert search_config is not None
    required: dict[RetrievalFeature, str] = {}
    if request.mode in {SearchMode.VECTOR, SearchMode.HYBRID}:
        vector = search_config.vector
        if vector is None:
            raise SearchError("The search index has no vector configuration")
        required[
            RetrievalFeature.APPROXIMATE_VECTOR_SEARCH
            if vector.search == "approximate"
            else RetrievalFeature.EXACT_VECTOR_SEARCH
        ] = f"{request.mode.value} query"
        if vector.nprobes is not None:
            required[RetrievalFeature.PARTITION_PROBES] = "`nprobes` on the model"
    if request.mode in {SearchMode.TEXT, SearchMode.HYBRID}:
        if search_config.full_text is None:
            raise SearchError("The search index has no full-text configuration")
        if request.query is None:
            raise SearchError("Text and hybrid queries require query text")
        required[RetrievalFeature.FULL_TEXT_SEARCH] = f"{request.mode.value} query"
    if request.filters:
        required[RetrievalFeature.METADATA_FILTERING] = "query filters"
    if search_config.access == "governed":
        required[RetrievalFeature.METADATA_FILTERING] = "mandatory policy prefilters"
    if any(
        item.operator == SearchFilterOperator.ARRAY_CONTAINS_ANY
        for item in (*request.filters, *policy_filters)
    ):
        required[RetrievalFeature.ARRAY_CONTAINMENT_FILTERS] = (
            "array-valued attribute filters"
        )
    try:
        capabilities.require(required, store_type=store_type)
    except RetrievalCapabilityError as error:
        raise SearchError(str(error)) from None
    if request.consistency not in capabilities.consistency_modes:
        raise SearchError(
            f"Retrieval store does not support consistency mode '{request.consistency}'"
        )


def _resolve_query_vector(
    model: ModelConfig,
    models_by_name: Mapping[str, ModelConfig],
    request: SearchRequest,
    *,
    resolved: ResolvedProfile,
) -> tuple[float, ...] | None:
    if request.mode not in {SearchMode.VECTOR, SearchMode.HYBRID}:
        return None
    search_config = model.search
    assert search_config is not None and search_config.vector is not None
    if request.vector is not None:
        vector = request.vector
    else:
        if request.query is None:
            raise SearchError("Vector queries require query text or a precomputed vector")
        try:
            embedding_options = _search_embedding_options(
                model,
                models_by_name,
                resolved,
            )
            identity = resolve_search_embedding_identity(
                model,
                models_by_name,
                profile_options=embedding_options.provider_options
                if embedding_options is not None
                else None,
            )
        except (ValueError, ProviderError) as error:
            raise SearchError(str(error)) from None
        if identity is None:
            raise SearchError(
                "This index uses an external embedding identity; provide a precomputed "
                "query vector"
            )
        try:
            vector = embed_query(
                request.query,
                identity,
                credential_env=embedding_options.api_key_env
                if embedding_options is not None
                else None,
                profile_options=embedding_options.provider_options
                if embedding_options is not None
                else None,
                timeout_seconds=embedding_options.timeout_seconds
                if embedding_options is not None
                else 60.0,
            )
        except (ValueError, ProviderError) as error:
            raise SearchError(f"Query embedding failed: {error}") from None
    if len(vector) != search_config.vector.dimensions:
        raise SearchError("Query vector dimensions do not match the search index")
    return vector


def _search_embedding_options(
    model: ModelConfig,
    models_by_name: Mapping[str, ModelConfig],
    resolved: ResolvedProfile,
) -> ResolvedEmbeddingOptions | None:
    try:
        return resolve_search_embedding_options(model, models_by_name, resolved)
    except ProfileError as error:
        raise SearchError(str(error)) from None


def _resolve_policy_predicates(
    model: ModelConfig,
    policy_filters: Sequence[SearchFilter],
) -> tuple[RetrievalPredicate, ...]:
    """Validate the trusted authorization context for a governed query.

    Every policy filter must target a policy-role attribute, and every
    policy-role attribute must be constrained by at least one policy filter —
    partial authorization coverage fails closed rather than widening access."""
    search_config = model.search
    assert search_config is not None
    attributes = {attribute.name: attribute for attribute in search_config.attributes}
    policy_fields = {
        attribute.name
        for attribute in search_config.attributes
        if attribute.filter_role in {"policy", "user_and_policy"}
    }
    predicates: list[RetrievalPredicate] = []
    covered: set[str] = set()
    for item in policy_filters:
        attribute = attributes.get(item.field)
        if attribute is None or item.field not in policy_fields:
            raise SearchError(
                f"Field '{item.field}' is not a policy attribute of this search index"
            )
        _reject_operator_type_mismatch(item, attribute)
        value = _coerce_filter_value(item.value, attribute)
        predicates.append(
            RetrievalPredicate(
                item.field,
                RetrievalPredicateOperator(item.operator.value),
                value,
            )
        )
        covered.add(item.field)
    missing = sorted(policy_fields - covered)
    if missing:
        raise SearchError(
            "Governed queries must constrain every policy attribute; missing: "
            + ", ".join(missing)
        )
    return tuple(predicates)


def _resolve_predicates(
    model: ModelConfig,
    filters: Sequence[SearchFilter],
) -> tuple[RetrievalPredicate, ...]:
    search_config = model.search
    assert search_config is not None
    attributes = {attribute.name: attribute for attribute in search_config.attributes}
    predicates: list[RetrievalPredicate] = []
    for item in filters:
        attribute = attributes.get(item.field)
        if attribute is None or attribute.filter_role not in {"user", "user_and_policy"}:
            raise SearchError(f"Field '{item.field}' is not available for user filtering")
        _reject_operator_type_mismatch(item, attribute)
        value = _coerce_filter_value(item.value, attribute)
        if item.operator not in {
            SearchFilterOperator.EQUAL,
            SearchFilterOperator.NOT_EQUAL,
            SearchFilterOperator.IN,
            SearchFilterOperator.ARRAY_CONTAINS_ANY,
        } and attribute.data_type in {"boolean", "array[string]"}:
            raise SearchError(
                f"Operator '{item.operator.value}' is not valid for field '{item.field}'"
            )
        predicates.append(
            RetrievalPredicate(
                item.field,
                RetrievalPredicateOperator(item.operator.value),
                value,
            )
        )
    return tuple(predicates)


def _reject_operator_type_mismatch(
    item: SearchFilter,
    attribute: SearchAttributeConfig,
) -> None:
    """Keep array overlap and scalar comparison from being used for each other.

    Both directions are silent failures otherwise. `array_contains_any` on a
    scalar column asks a question the column cannot answer, and a scalar
    operator on an array column compares a list against one value -- which a
    store may reject, or may quietly evaluate false for every row, leaving a
    governed query that returns nothing and looks like an empty result set.
    """
    is_array_attribute = attribute.data_type == "array[string]"
    uses_overlap = item.operator == SearchFilterOperator.ARRAY_CONTAINS_ANY
    if uses_overlap and not is_array_attribute:
        raise SearchError(
            f"Operator '{item.operator.value}' requires an array-valued field, "
            f"but '{item.field}' is declared {attribute.data_type}"
        )
    if is_array_attribute and not uses_overlap:
        raise SearchError(
            f"Field '{item.field}' is array-valued, so it must be filtered with "
            f"'{SearchFilterOperator.ARRAY_CONTAINS_ANY.value}', not "
            f"'{item.operator.value}'"
        )


def _coerce_filter_value(
    value: SearchScalar | tuple[SearchScalar, ...],
    attribute: SearchAttributeConfig,
) -> SearchScalar | tuple[SearchScalar, ...]:
    values = value if isinstance(value, tuple) else (value,)
    converted = tuple(coerce_scalar(item, attribute.data_type) for item in values)
    return converted if isinstance(value, tuple) else converted[0]


def coerce_scalar(value: SearchScalar, data_type: str) -> SearchScalar:
    """Coerce to the declared type, refusing what a retrieval store cannot take.

    The value rules both stores must agree on (NUL in a string, an integer
    outside 64 bits) are checked here, before either store sees the filter, so
    the refusal is one message rather than a different native error per store
    (issue #922).
    """
    coerced = _coerce_declared_type(value, data_type)
    problem = predicate_value_problem(coerced)
    if problem is not None:
        raise SearchError(problem)
    return coerced


def _coerce_declared_type(value: SearchScalar, data_type: str) -> SearchScalar:
    try:
        if data_type in {"string", "array[string]"}:
            if not isinstance(value, str):
                raise ValueError
            return value
        if data_type == "integer":
            if isinstance(value, int) and not isinstance(value, bool):
                return value
            if isinstance(value, str):
                return int(value)
            raise ValueError
        if data_type == "float":
            if not isinstance(value, str | int | float) or isinstance(value, bool):
                raise ValueError
            converted = float(value)
            if not isfinite(converted):
                raise ValueError
            return canonical_predicate_value(converted)
        if data_type == "boolean":
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.lower() in {"true", "false"}:
                return value.lower() == "true"
            raise ValueError
        if data_type == "date":
            if isinstance(value, datetime):
                raise ValueError
            return value if isinstance(value, date) else date.fromisoformat(str(value))
        if data_type == "timestamp":
            return value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    except (TypeError, ValueError, OverflowError):
        # OverflowError: float() of an integer too large for a double (#922).
        raise SearchError("Search filter value does not match the declared field type") from None
    raise SearchError("Search filter uses an unsupported field type")


def _resolve_result_fields(model: ModelConfig, requested: Sequence[str]) -> tuple[str, ...]:
    search_config = model.search
    assert search_config is not None
    identity_fields = (
        search_config.id_field,
        search_config.document_id_field,
        search_config.chunk_id_field,
    )
    ordered: list[str] = []
    for field in (
        *identity_fields,
        *search_config.return_text_fields,
        *(item.name for item in search_config.attributes if item.returned),
        *search_config.display_fields,
    ):
        if field is not None and field not in ordered:
            ordered.append(field)
    if not requested:
        return tuple(ordered)
    unavailable = sorted(set(requested) - set(ordered))
    if unavailable:
        raise SearchError(
            "Requested fields are not declared for return: " + ", ".join(unavailable)
        )
    required = {field for field in identity_fields if field is not None}
    return tuple(
        field
        for field in ordered
        if field in requested or field in required
    )


def _execute_query(
    model: ModelConfig,
    store: Any,
    collection: str,
    request: SearchRequest,
    vector: tuple[float, ...] | None,
    predicates: Sequence[RetrievalPredicate],
    candidate_limit: int,
    included_fields: Sequence[str],
    timings: PhaseTimings,
    withdrawn: Withdrawn,
) -> list[_ScoredRow]:
    """The only place that reads rows out of a search index for a reader, so the
    one where what was taken back is left out, before anything is ranked."""
    search_config = model.search
    assert search_config is not None

    def visible(fetch: Callable[[Sequence[RetrievalPredicate]], pa.Table]) -> list[_RankedRow]:
        return _visible_rows(
            fetch,
            predicates=predicates,
            limit=candidate_limit,
            id_field=search_config.id_field,
            document_id_field=search_config.document_id_field,
            withdrawn=withdrawn,
        )

    vector_rows: list[_ScoredRow] = []
    if request.mode in {SearchMode.VECTOR, SearchMode.HYBRID}:
        vector_config = search_config.vector
        assert vector is not None and vector_config is not None
        with timings.phase("vector_search"):
            rows = visible(
                lambda wanted: store.vector_search(
                    collection,
                    vector,
                    vector_field=vector_config.field,
                    metric=vector_config.metric,
                    limit=candidate_limit,
                    columns=included_fields,
                    predicates=wanted,
                    refine_factor=vector_config.refine_factor,
                    nprobes=vector_config.nprobes,
                )
            )
        vector_rows = _score_single(rows, label="vector")

    text_rows: list[_ScoredRow] = []
    if request.mode in {SearchMode.TEXT, SearchMode.HYBRID}:
        assert request.query is not None and search_config.full_text is not None
        by_field: dict[str, list[_ScoredRow]] = {}
        for field in search_config.full_text.fields:
            with timings.phase("text_search"):
                rows = visible(
                    lambda wanted, field=field: store.text_search(
                        collection,
                        request.query,
                        text_field=field,
                        limit=candidate_limit,
                        columns=included_fields,
                        predicates=wanted,
                    )
                )
            by_field[f"text:{field}"] = _score_single(rows, label=f"text:{field}")
        text_rows = (
            next(iter(by_field.values()))
            if len(by_field) == 1
            else _rrf(by_field)
        )

    document_id_field = search_config.document_id_field
    if request.mode != SearchMode.HYBRID:
        ranked = vector_rows if request.mode == SearchMode.VECTOR else text_rows
        if document_id_field is None or request.group_by == SearchGrouping.CHUNK:
            return ranked
        return interleave_documents(
            ranked, lambda row: document_key(row.values.get(document_id_field), row.record_id)
        )
    with timings.phase("fuse"):
        legs = {"vector": vector_rows, "text": text_rows}
        if document_id_field is None:
            return _rrf(legs)
        return _rrf_by_document(legs, document_id_field=document_id_field)


def _text_no_match_reason(
    model: ModelConfig,
    store: Any,
    collection: str,
    request: SearchRequest,
    ranked: Sequence[_ScoredRow],
    timings: PhaseTimings,
) -> str | None:
    """Why the text channel matched nothing, asked of the store only when it did not."""
    if request.mode == SearchMode.VECTOR:
        return None
    if any(leg != "vector" for row in ranked for leg in row.contributing_ranks):
        return None
    search_config = model.search
    assert request.query is not None
    assert search_config is not None and search_config.full_text is not None
    with timings.phase("text_search"):
        kept = [
            store.has_searchable_terms(collection, request.query, text_field=field)
            for field in search_config.full_text.fields
        ]
    return NO_SEARCHABLE_TERMS if all(answer is False for answer in kept) else None


def _visible_rows(
    fetch: Callable[[Sequence[RetrievalPredicate]], pa.Table],
    *,
    predicates: Sequence[RetrievalPredicate],
    limit: int,
    id_field: str,
    document_id_field: str | None,
    withdrawn: Withdrawn,
) -> list[_RankedRow]:
    """The best `limit` rows that nobody took back.

    A full page with a hidden row in it is asked for again without the documents
    and records just seen, so a hidden hit never makes the answer shorter. Each
    round names at least one more of them, so this ends; a store that returned one
    it was told to leave out ends it too, with that row still dropped.
    """
    left_out: dict[str, set[str]] = {}
    while True:
        exclusions = tuple(
            RetrievalPredicate(name, RetrievalPredicateOperator.NOT_IN, tuple(sorted(ids)))
            for name, ids in left_out.items()
        )
        table = fetch((*predicates, *exclusions))
        rows: list[_RankedRow] = []
        found = False
        for row in _rank_table(table, id_field):
            if not withdrawn.hides(row.values):
                rows.append(row)
                continue
            name, value = id_field, row.record_id
            document_id = None if document_id_field is None else row.values.get(document_id_field)
            if document_id_field is not None and document_id in withdrawn.ids:
                name, value = document_id_field, document_id
            known = left_out.setdefault(name, set())
            found = found or value not in known
            known.add(value)
        if not found or table.num_rows < limit:
            return rows


def _rank_table(table: pa.Table, id_field: str) -> list[_RankedRow]:
    rows: list[_RankedRow] = []
    seen: set[str] = set()
    for raw in table.to_pylist():
        record_id = raw.get(id_field)
        if not isinstance(record_id, str) or not record_id:
            raise SearchError("Retrieval store returned an invalid record ID")
        if record_id in seen:
            continue
        seen.add(record_id)
        raw_score: float | None = None
        raw_score_kind: str | None = None
        for name in _SCORE_COLUMNS:
            candidate = raw.get(name)
            if isinstance(candidate, int | float) and not isinstance(candidate, bool):
                converted = float(candidate)
                if isfinite(converted):
                    raw_score = converted
                    raw_score_kind = name.removeprefix("_")
                    break
        rows.append(
            _RankedRow(
                record_id=record_id,
                values={
                    key: value
                    for key, value in raw.items()
                    if key not in _RESERVED_SCORE_COLUMNS
                },
                raw_score=raw_score,
                raw_score_kind=raw_score_kind,
            )
        )
    return rows


def _score_single(rows: Sequence[_RankedRow], *, label: str) -> list[_ScoredRow]:
    return [
        _ScoredRow(
            record_id=row.record_id,
            values=row.values,
            score=1.0 / rank,
            raw_score=row.raw_score,
            raw_score_kind=row.raw_score_kind,
            contributing_ranks={label: rank},
        )
        for rank, row in enumerate(rows, 1)
    ]


def _rrf(
    ranked: Mapping[str, Sequence[_ScoredRow]],
    *,
    rank_constant: int = 60,
) -> list[_ScoredRow]:
    nonempty = {name: rows for name, rows in ranked.items() if rows}
    if not nonempty:
        return []
    scores: dict[str, float] = {}
    values: dict[str, dict[str, Any]] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name in sorted(nonempty):
        for rank, row in enumerate(nonempty[name], 1):
            scores[row.record_id] = scores.get(row.record_id, 0.0) + 1.0 / (
                rank_constant + rank
            )
            values.setdefault(row.record_id, {}).update(row.values)
            ranks.setdefault(row.record_id, {})[name] = rank
    maximum = len(nonempty) / (rank_constant + 1)
    ordered = sorted(scores, key=lambda record_id: (-scores[record_id], record_id))
    return [
        _ScoredRow(
            record_id=record_id,
            values=values[record_id],
            score=scores[record_id] / maximum,
            raw_score=None,
            raw_score_kind=None,
            contributing_ranks=ranks[record_id],
        )
        for record_id in ordered
    ]


def _rrf_by_document(
    ranked: Mapping[str, Sequence[_ScoredRow]],
    *,
    document_id_field: str,
    rank_constant: int = 60,
) -> list[_ScoredRow]:
    """Hybrid fusion at document grain (ADR-0036, issue #701).

    Chunk-grain RRF lets a chunk that ranks middling in *both* legs outrank
    the single best chunk of either leg, so a document whose best chunk
    differs per leg loses to boilerplate from its neighbours. Each leg is
    therefore collapsed to documents at the rank of their best chunk and the
    documents are fused. The result expands back to chunks interleaved: every
    document's best chunk in document order, then every document's second,
    so a record-grain caller sees one chunk per document before a second from
    any. Within a document chunks keep their chunk-grain RRF order.

    A chunk's score is its document's fused score, so a document's second
    chunk scores above the next document's first: rank is the ordering. A row
    with no document id is its own document, which is chunk-grain RRF.
    """
    chunks = _rrf(ranked, rank_constant=rank_constant)
    if not chunks:
        return []

    def key_of(row: _ScoredRow) -> tuple[str, str]:
        return document_key(row.values.get(document_id_field), row.record_id)

    scores: dict[tuple[str, str], float] = {}
    for name in sorted(ranked):
        seen: set[tuple[str, str]] = set()
        for row in ranked[name]:
            key = key_of(row)
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rank_constant + len(seen))
    maximum = sum(1 for rows in ranked.values() if rows) / (rank_constant + 1)

    members: dict[tuple[str, str], list[_ScoredRow]] = {}
    for row in chunks:
        members.setdefault(key_of(row), []).append(row)
    documents = sorted(members, key=lambda key: (-scores[key], key[1], key[0]))
    return take_turns(
        [
            [replace(row, score=scores[key] / maximum) for row in members[key]]
            for key in documents
        ]
    )


def _group_page(
    outcomes: Mapping[str, SearchOutcome], request: SearchRequest
) -> tuple[tuple[SearchResult, ...], tuple[SearchResult, ...]]:
    """The group's hits, and the members' candidates left off that page.

    A member counts only the documents it returned, so a document that another
    member put on the page can have more candidates here than are counted.
    """
    ranked = {name: outcome.results for name, outcome in outcomes.items()}
    fused = _fuse_group_results(ranked, limit=sum(map(len, ranked.values())))
    seen = {result.record_id for result in fused}
    deeper: list[SearchResult] = []
    for outcome in outcomes.values():
        for result in outcome.held_back:
            if result.record_id not in seen:
                seen.add(result.record_id)
                deeper.append(result)
    return _page_of_results(fused, deeper, request)


def _fuse_group_results(
    ranked: Mapping[str, Sequence[SearchResult]], *, limit: int
) -> tuple[SearchResult, ...]:
    """Fuse member ranks at document grain without comparing native scores."""
    nonempty = {name: rows for name, rows in ranked.items() if rows}
    if not nonempty:
        return ()
    scores: dict[tuple[str, str], float] = {}
    documents: dict[tuple[str, str], dict[str, tuple[int, str, SearchResult]]] = {}
    for name in sorted(nonempty):
        seen: set[tuple[str, str]] = set()
        for rank, result in enumerate(nonempty[name], 1):
            if not result.document_id:
                raise SearchError(
                    f"Search group member '{name}' returned a hit without a document ID"
                )
            key = ("document", result.document_id)
            if key not in seen:
                seen.add(key)
                scores[key] = scores.get(key, 0.0) + 1.0 / (60 + len(seen))
            rows = documents.setdefault(key, {})
            candidate = (rank, name, result)
            previous = rows.get(result.record_id)
            if previous is None or candidate[:2] < previous[:2]:
                rows[result.record_id] = candidate
    maximum = len(nonempty) / 61
    ordered = sorted(documents, key=lambda key: (-scores[key], key[1], key[0]))
    chunks = {
        key: sorted(documents[key].values(), key=lambda item: (item[0], item[1], item[2].record_id))
        for key in ordered
    }
    results: list[SearchResult] = []
    for depth in range(max(len(rows) for rows in chunks.values())):
        for key in ordered:
            if depth >= len(chunks[key]):
                continue
            member_rank, member, result = chunks[key][depth]
            results.append(replace(
                result,
                rank=len(results) + 1,
                score=round(scores[key] / maximum, 12),
                raw_score=None,
                raw_score_kind=None,
                contributing_ranks={member: member_rank},
            ))
            if len(results) == limit:
                return tuple(results)
    return tuple(results)


def _to_result(
    model: ModelConfig,
    row: _ScoredRow,
    *,
    rank: int,
    included_fields: Sequence[str],
    provenance: SearchProvenance,
) -> SearchResult:
    search_config = model.search
    assert search_config is not None
    included = set(included_fields)
    text = {
        field: row.values.get(field)
        for field in search_config.return_text_fields
        if field in included
    }
    metadata = {
        item.name: row.values.get(item.name)
        for item in search_config.attributes
        if item.returned and item.name in included
    }
    display = {
        field: row.values.get(field)
        for field in search_config.display_fields
        if field in included
    }
    document_id = (
        row.values.get(search_config.document_id_field)
        if search_config.document_id_field is not None
        else None
    )
    chunk_id = (
        row.values.get(search_config.chunk_id_field)
        if search_config.chunk_id_field is not None
        else None
    )
    return SearchResult(
        record_id=row.record_id,
        document_id=document_id if isinstance(document_id, str) else None,
        chunk_id=chunk_id if isinstance(chunk_id, str) else None,
        rank=rank,
        score=round(row.score, 12),
        raw_score=row.raw_score,
        raw_score_kind=row.raw_score_kind,
        text=text,
        metadata=metadata,
        display=display,
        contributing_ranks=row.contributing_ranks,
        provenance=provenance,
    )


def _frozen_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(value))


def json_value(value: Any) -> Any:
    """Coerce a search value into something JSON and Pydantic will take.

    Public because two surfaces need the *same* coercion: the CLI's
    `--output json` and the MCP `mcp_context/v2` contract, whose value
    type admits no `date` (issue #524). Two implementations of this would
    drift, and the drift would show up as one surface rendering a filing
    date the other rejects.
    """
    if isinstance(value, Mapping):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [json_value(item) for item in value]
    if isinstance(value, date | datetime):
        return value.isoformat()
    return value
