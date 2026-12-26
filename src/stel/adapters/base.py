"""Warehouse adapter base class.

Each adapter wraps a warehouse-specific connection and exposes a uniform
interface for the runner: connect/close, schema management, materialization
(full + incremental), querying, and incremental-state CRUD. The point is
that runner.py / manifest.py / dbt_export.py / cli.py never speak DuckDB
SQL directly — they call adapter methods.

Today: DuckDB and BigQuery. Future warehouse adapters follow the dbt-core set.
Vector stores such as LanceDB are a separate role and do not emulate this API.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from base64 import urlsafe_b64decode, urlsafe_b64encode
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from enum import StrEnum
from math import isfinite
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self, cast
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from ..config.identifiers import DEFAULT_SCHEMA_NAME, LEGACY_SCHEMA_NAME
from ..config.profile import WarehouseConfig
from ..hashing import canonical_fingerprint
from ..sql_models import STANDARD_RULES, SqlModelError, validate_single_select
from ..timing import PhaseTimings

if TYPE_CHECKING:
    # Annotations only: validating a project must not import a dataframe
    # library (issue #823, ALE-791).
    import polars as pl
    import pyarrow as pa


class AdapterError(Exception):
    pass


class CodedAdapterError(AdapterError):
    """A failure whose message is stel's own fixed text, with a stable code.

    The message may be copied into a command's JSON result (ADR-0096), so it
    must never quote the warehouse client, a credential or its variable's name.
    """

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


class WarehouseBusyError(CodedAdapterError):
    """Another process holds the warehouse, so the same command may work later."""

    def __init__(self, message: str, *, code: str, action: str) -> None:
        super().__init__(message, code=code)
        self.action = action


class WriterClaimRetainedError(CodedAdapterError):
    """The writer claim was left in place, because releasing it could not be proven safe."""


class TableSnapshotGenerationChangedError(AdapterError):
    """A snapshot attempt crossed a relation-generation change."""


def sanitized_adapter_cause(error: Exception) -> AdapterError:
    """Retain only a native exception's type in a diagnostic-safe cause chain."""
    return AdapterError(f"Native adapter error type: {type(error).__name__}")


class AdapterConfigError(AdapterError):
    """Adapter validation failure carrying only diagnostic-safe details."""

    def __init__(
        self,
        message: str,
        validation_details: Iterable[Mapping[str, Any]],
    ) -> None:
        super().__init__(message)
        self.validation_details = tuple(
            {
                "loc": tuple(
                    part if isinstance(part, str | int) else "<unknown>"
                    for part in detail.get("loc", ())
                ),
                "msg": str(detail.get("msg", "Invalid value")),
                "type": str(detail.get("type", "value_error")),
            }
            for detail in validation_details
        )


class AdapterCapabilityError(AdapterError):
    pass


@dataclass(frozen=True, slots=True)
class WarehouseIdentity:
    """Which warehouse principal a read executes as (issue #395, ADR-0010).

    stel is the enforcement point for governed context: it compiles a policy
    filter and the warehouse runs whatever it is sent. A served deployment can
    narrow that by executing a caller's reads as a principal smaller than the
    operator, so a dropped or mis-compiled filter is refused by the warehouse
    rather than answered.

    `principal` is an opaque, operator-supplied name — a BigQuery
    service-account email, say. It is **not a credential**: it names who to be,
    never how to authenticate, so it carries no secret and is safe in logs and
    diagnostics. `None` means the operator's own credentials, which is what
    stel's own infrastructure (the serving ledger, the query lease, the grants
    relation, the query log) always uses.
    """

    principal: str | None = None

    def __post_init__(self) -> None:
        if self.principal is not None and not self.principal.strip():
            raise ValueError("warehouse identity principal must not be blank")

    @property
    def is_operator(self) -> bool:
        return self.principal is None


# The operator's own credentials: stel's infrastructure reads and every
# deployment that has not opted into identity-scoped reads.
OPERATOR_IDENTITY = WarehouseIdentity()


@dataclass(frozen=True)
class StateScope:
    model_name: str
    stage: str = "materialization"
    target_identity: str = "warehouse-v1"

    def __post_init__(self) -> None:
        for field_name in ("model_name", "stage", "target_identity"):
            if not getattr(self, field_name):
                raise ValueError(f"State scope {field_name} must not be empty")
        if self.stage != "materialization" and self.target_identity == "warehouse-v1":
            raise ValueError(
                "Non-materialization state scopes require an explicit target_identity; "
                "use StateScope.for_target_descriptor() for semantic target config"
            )

    @classmethod
    def for_target_descriptor(
        cls,
        model_name: str,
        *,
        stage: str,
        descriptor: Mapping[str, Any],
    ) -> Self:
        """Build a scope from semantic, non-secret serving-target configuration.

        The caller must exclude credentials and execution-only configuration;
        only the resulting domain-separated fingerprint is retained.
        """
        target_identity = canonical_fingerprint(
            descriptor,
            domain="dbt-ml-state-target-identity",
            version=1,
        )
        return cls(model_name, stage, target_identity)


@dataclass(frozen=True)
class StateValue:
    input_fingerprint: str
    code_version: str

    def __post_init__(self) -> None:
        if not self.input_fingerprint:
            raise ValueError("State input_fingerprint must not be empty")
        if not self.code_version:
            raise ValueError("State code_version must not be empty")


@dataclass(frozen=True)
class StateRecord:
    record_key: str
    input_fingerprint: str
    code_version: str

    def __post_init__(self) -> None:
        if not self.record_key:
            raise ValueError("State record_key must not be empty")
        if not self.input_fingerprint:
            raise ValueError("State input_fingerprint must not be empty")
        if not self.code_version:
            raise ValueError("State code_version must not be empty")


def validate_state_records(records: Sequence[StateRecord]) -> None:
    keys = [record.record_key for record in records]
    if len(keys) != len(set(keys)):
        raise AdapterError("State records contain duplicate record_key values")


def validate_state_keys(record_keys: Sequence[str]) -> None:
    if any(not record_key for record_key in record_keys):
        raise AdapterError("State record keys must not be empty")
    if len(record_keys) != len(set(record_keys)):
        raise AdapterError("State record keys contain duplicate values")


# ─── frozen warehouse object names ───────────────────────────────────────
#
# Every name below identifies something that already exists in users'
# warehouses, so its value is data rather than code. Renaming one orphans what
# it points at: the next run finds no prior state, reports every document as
# new, and reprocesses the corpus at provider cost, with no error to notice.
# Change these only with a migration that carries the existing objects over.
#
# #313 did exactly that: every name here moved from `dbt_ml_*` to `stel_*`,
# carried by `stel migrate` (adapters/migration.py) and fenced by the
# connect-time guard in `WarehouseAdapter.__enter__`, so a warehouse that
# still holds the old objects raises instead of starting over.

# The `LEGACY_*` names below, the `LegacyWarehouseNamesError` guards, and
# `adapters/migration.py` are one removable unit whose deletion criterion is
# recorded in that module's docstring (issue #321). They are not dead code
# while any warehouse still carries pre-rename names: the guard is what stops
# stel treating such a warehouse as a fresh project and reprocessing its
# corpus at provider cost.
#
# Incremental state. Hoisted from the DuckDB and BigQuery adapters, which
# declared it separately with nothing asserting the two agreed.
STATE_TABLE = "stel_state"
LEGACY_STATE_TABLE = "dbt_ml_state"

# A non-expiring BigQuery dataset writer claim, never a sweepable staging table.
WRITER_CLAIM_TABLE = "stel_writer_claim"

# One row per (child model, parent model) pair: the parent generation
# (`state_max_last_run_at`) a child was caught up with as of its own last
# *successful* publish (issue #611). Lazily created on first write, like the
# append-only logs -- an optional optimization, not core state, so a project
# that never benefits from it never gets an empty table for it.
SYNC_WATERMARK_TABLE = "stel_sync_watermark"

# The identity fields behind each code_version a scope has published under
# (issue #750): `stel_state` keeps only the digest, so without this `stel plan`
# can say a model's code_version moved but not what moved it. Lazily created on
# first write, best-effort like the watermark -- diagnostics, not core state.
CODE_IDENTITY_TABLE = "stel_code_identity"

# State-scope prefix of the rows in that table which record the code_version a
# `full` ancestor had when a descendant last ran (issue #901). No real scope's
# stage starts with it.
CONSUMED_SCOPE_PREFIX = "consumed:"

# Append-only record of `stel adopt` restamps: who moved which published rows
# from which code_version to which, and when (issue #750).
ADOPTION_LOG_TABLE = "stel_adoption_log"

# Serving-ledger table name shared with retrieval.coordination: fenced state
# replacement must verify a publication claim in the same warehouse that owns
# the state rows, without adapters importing retrieval code.
SERVING_LEDGER_TABLE = "stel_serving_ledger"
LEGACY_SERVING_LEDGER_TABLE = "dbt_ml_serving_ledger"

# The ledger stage a search index's serving scope is keyed under. Here with the
# table name, and for the same reason: it is half of the ledger's key, and the
# modules that compute the scope -- compilation, planning, the CLI, publication
# -- must not have to import retrieval code to spell it. It became a shared
# constant rather than nine string literals when the MCP catalog started
# reading this row to say how current the index it serves is (issue #682): two
# spellings of the stage would make that read miss, and a miss reports
# "unknown" forever, which is the bug it was added to fix.
RETRIEVAL_PUBLISH_STAGE = "retrieval_publish"

# Serving leases, aliased by retrieval.coordination, which owns the protocol.
# The name lives here so migration planning can see all three persisted tables
# without adapters importing retrieval code.
SERVING_LEASE_TABLE = "stel_serving_leases"
LEGACY_SERVING_LEASE_TABLE = "dbt_ml_serving_leases"

# Every persisted internal table, oldest name first, as (legacy, current)
# pairs. `stel migrate` renames each pair it finds; nothing else may.
MIGRATED_TABLE_NAMES: tuple[tuple[str, str], ...] = (
    (LEGACY_STATE_TABLE, STATE_TABLE),
    (LEGACY_SERVING_LEDGER_TABLE, SERVING_LEDGER_TABLE),
    (LEGACY_SERVING_LEASE_TABLE, SERVING_LEASE_TABLE),
)

# `--store-failures` inspection tables and in-flight full-load staging tables
# (#77). Both are stel-internal and must stay out of the model namespace, so
# the producers that create them and the `list_tables` filters that hide them
# derive from the same prefixes — a prefix that drifts on one side only would
# leak internal tables into every catalog listing and test sweep.
TEST_FAILURES_TABLE_PREFIX = "stel_test_failures__"
STAGING_TABLE_PREFIX = "stel_staging__"
LEGACY_TEST_FAILURES_TABLE_PREFIX = "dbt_ml_test_failures__"
LEGACY_STAGING_TABLE_PREFIX = "dbt_ml_staging__"

# `stel migrate` renames the failure tables it finds, but staging tables are
# in-flight debris from a crashed run and orphaned ones are left where they
# are. Either way the filter must keep hiding the old spellings: dropping them
# would surface pre-rename internals as if they were models.
MIGRATED_TABLE_PREFIXES: tuple[tuple[str, str], ...] = (
    (LEGACY_TEST_FAILURES_TABLE_PREFIX, TEST_FAILURES_TABLE_PREFIX),
)
INTERNAL_TABLE_PREFIXES = (
    TEST_FAILURES_TABLE_PREFIX,
    STAGING_TABLE_PREFIX,
    LEGACY_TEST_FAILURES_TABLE_PREFIX,
    LEGACY_STAGING_TABLE_PREFIX,
)

# Named internal tables `list_tables()` hides, for the same reason as the
# prefixes above. The ledger and lease tables were never filtered before #313
# and showed up in `stel ls`/`stel show` as if a user had modeled them.
INTERNAL_TABLE_NAMES = (
    WRITER_CLAIM_TABLE,
    STATE_TABLE,
    SERVING_LEDGER_TABLE,
    SERVING_LEASE_TABLE,
    SYNC_WATERMARK_TABLE,
    CODE_IDENTITY_TABLE,
    ADOPTION_LOG_TABLE,
    LEGACY_STATE_TABLE,
    LEGACY_SERVING_LEDGER_TABLE,
    LEGACY_SERVING_LEASE_TABLE,
)


def staging_table_name(label: str) -> str:
    """Name a single-use staging table. Both adapters spelled this inline at a
    dozen sites; going through one function is what lets a test assert that what
    the producers create is what `list_tables` hides."""
    return f"{STAGING_TABLE_PREFIX}{label}__{uuid4().hex[:12]}"


def owning_relation(table: str, placed: Iterable[str]) -> str | None:
    """The placed relation `table` holds rows of, or None.

    Staging tables, test-failure tables and a model's `<model>__<suffix>` side
    tables hold rows derived from the relation, so they must be written where it
    is: left in the target's schema they would copy the content the placement
    moved out of it, and a DuckDB staging table could not be renamed over its
    target (issue #941).
    """
    names = set(placed)
    if table.startswith(TEST_FAILURES_TABLE_PREFIX):
        rest = table.removeprefix(TEST_FAILURES_TABLE_PREFIX)
        owners = [n for n in names if rest.startswith(f"{n.strip('_')}__")]
        return max(owners, key=len, default=None)
    if table.startswith(STAGING_TABLE_PREFIX):
        table = table.removeprefix(STAGING_TABLE_PREFIX).rsplit("__", 1)[0]
    if table in names:
        return table
    owners = [n for n in names if table.startswith(f"{n}__")]
    return max(owners, key=len, default=None)


_MAX_STATE_CURSOR_CHARS = 8192
_MAX_STATE_PAGE_SIZE = 100_000
_MAX_STATE_SUBSET_KEYS = 100_000


class StaleStateFenceError(AdapterError):
    """A fenced state mutation observed a reassigned serving-ledger claim."""


class LegacyWarehouseNamesError(AdapterError):
    """The target still holds pre-#313 names, or is pointed at a schema that
    does. Raised instead of silently treating the project as new."""


@dataclass(frozen=True)
class StateScopeFence:
    """Serving-ledger claim a fenced state replacement must still hold.

    Values come from an acquired `PublishLease`; the adapter refuses the
    replacement unless the ledger row for the scope still carries exactly
    this publication id and fencing token.
    """

    publication_id: str
    fencing_token: int

    def __post_init__(self) -> None:
        if not self.publication_id:
            raise AdapterError("State scope fence publication_id must not be empty")
        if self.fencing_token < 1:
            raise AdapterError("State scope fence fencing_token must be positive")


@dataclass(frozen=True)
class StateAbsenceProbe:
    """Restrict ordered state iteration to keys absent from one relation.

    The probe relation lives in the same warehouse as the state table, so the
    adapter can evaluate absence without materializing either key domain.

    `as_of` judges absence against the relation as it was at that instant,
    rather than as it is at the page. A publish that read a pinned snapshot must
    use the same instant, or it removes rows that snapshot contains and keeps
    rows it does not (issue #614).

    `predicates` restrict the probe to the rows a partitioned publisher reads
    (issue #764). A key counts as present only when an upstream row carries it
    *and* satisfies every predicate, so a row that moved out of the partition
    is absent and its published copy is stale. These must be the predicates
    the publisher's own snapshot read used: a probe over a wider relation is
    the bug this field exists to close, because a moved row still exists
    upstream and would survive in its old collection. Empty means the whole
    relation, which is the unpartitioned publish.
    """

    table: str
    key_column: str
    # Required, with `()` for the whole relation: a caller that leaves it out
    # by accident would probe more than it published, which is the bug this
    # field exists to close, so the choice is made visible at each call site.
    predicates: tuple[ReadPredicate, ...]
    as_of: datetime | None = None

    def __post_init__(self) -> None:
        if not self.table:
            raise AdapterError("State absence probe table must not be empty")
        if not self.key_column:
            raise AdapterError("State absence probe key_column must not be empty")
        if self.as_of is not None and self.as_of.tzinfo is None:
            raise AdapterError("State absence probe as_of must be timezone-aware")

    def require_predicate_columns(self, available: Iterable[str]) -> None:
        """Refuse a predicate on a column the relation lacks.

        Read as "no row satisfies it", it would call every published key stale
        and delete them all, so the publish stops instead. Names are compared as
        the snapshot read compares them: exactly."""
        missing = sorted({p.column for p in self.predicates} - set(available))
        if missing:
            raise AdapterError(
                "State absence probe predicate column(s) "
                f"{', '.join(missing)} are not in relation '{self.table}'"
            )


@dataclass(frozen=True)
class StateScopeAbsenceProbe:
    """Restrict ordered state iteration to keys absent from another *scope*.

    The sibling of `StateAbsenceProbe`, for the case where the thing to be
    absent from is a slice of the state table rather than a separate relation.
    Probing `stel_state` through the relation form would ask "absent from the
    whole table", which is a different and wrong question: a key present under
    some other model or target would wrongly count as known.

    Why this exists rather than the caller resolving absence itself: activation
    decided which of a serving scope's records a generation lacked by fetching
    the generation's keys per batch, which re-scanned that whole slice every
    time -- about 514 MB per batch, 2.6 GB of the 3.4 GB a batch cost in total
    (issue #635). The obvious alternative, holding one scope's key domain in
    memory and comparing locally, is what issue #428 deliberately moved *out*
    of Python: `docs/architecture/bounded-memory.md` puts a 3.6M-row key
    domain at 370-740 MB and records the warehouse-side paged anti-join as the
    fix. This is that anti-join, pointed at a scope.
    """

    scope: StateScope

    def __post_init__(self) -> None:
        # `StateScope.__post_init__` already rejects an empty triple, so there
        # is nothing to add -- declared so the dataclass reads like its
        # sibling and a later field cannot be added without validation.
        return None


@dataclass(frozen=True)
class StatePageRecord:
    """Projected state row surfaced by ordered paged iteration."""

    record_key: str
    input_fingerprint: str
    code_version: str
    committed_at: datetime | None = None

    def __post_init__(self) -> None:
        if not self.record_key:
            raise AdapterError("State page record_key must not be empty")
        if not self.input_fingerprint:
            raise AdapterError("State page input_fingerprint must not be empty")
        if not self.code_version:
            raise AdapterError("State page code_version must not be empty")


@dataclass(frozen=True)
class StateScopeSummary:
    """One state scope as `list_state_scopes` reports it (issue #531)."""

    scope: StateScope
    rows: int
    code_versions: int
    last_run_at: str | None


@dataclass(frozen=True)
class PendingUpstreamRequest:
    """What `pending_upstream` should compare (issue #751).

    `key_column` is the upstream column the model's state keys are the
    stringified value of. `partition_column` and `cluster_column` are layout
    columns the *upstream* carries, or None; the summary reports a span over
    the first and a distinct count over the second.
    """

    scope: StateScope
    upstream: str
    key_column: str
    partition_column: str | None = None
    cluster_column: str | None = None


@dataclass(frozen=True)
class PendingUpstreamSummary:
    """Upstream rows with no state row, and state rows with no upstream row.

    `new_rows` is exact. It says nothing about rows whose content changed: a
    changed row has a state row, and telling it apart needs the row's content
    fingerprint, which no kind computes from key and layout columns alone.
    """

    new_rows: int
    partition_min: Any | None
    partition_max: Any | None
    cluster_distinct: int | None
    deleted_rows: int
    estimated_bytes: int | None


@dataclass(frozen=True)
class StateGeneration:
    """A model's state scope, cheaply enough to tell whether it changed since
    a sync watermark last recorded it (issue #611).

    Both fields matter, and neither alone is enough. `last_run_at` is blind to
    a pure deletion: removing a row touches no surviving row's own timestamp,
    so `MAX(last_run_at)` can stay exactly where it was -- found via this
    mechanism's own regression suite, where a parent's deleted document never
    reached a child that read only the timestamp. `rows` is blind to a
    same-count replace (one row removed, a different one added at the same
    moment), which `last_run_at` catches instead. Equality on both together is
    what "nothing a child would need to notice happened" actually requires.
    """

    rows: int
    last_run_at: str


@dataclass(frozen=True)
class TableContentFingerprint:
    """A cheap, warehouse-computed summary of a table's entire current
    content: a row count and an order-independent hash over every column of
    every row (issue #611).

    Unlike `StateGeneration`, this reads the model's own published table, not
    stel's bookkeeping about it -- so it is the one signal that still changes
    when a write did not go through stel at all: a direct `UPDATE`, `DELETE`,
    or `ALTER TABLE` against a stel-managed table. `stel_state` sees none of
    those; this does, because it is re-derived from the table every time
    rather than trusted from anything persisted. The cost is real -- a full
    aggregate scan of the table, comparable to a provider-free read of it --
    so a sync watermark only pays for this once `StateGeneration` alone
    already looks unchanged, never as a replacement for that cheaper check.
    """

    rows: int
    fingerprint: str


@dataclass(frozen=True)
class SyncWatermark:
    """What a child recorded about one parent as of its own last successful
    publish (issue #611): both signals, together. A skip requires both to
    still match -- `state` alone cannot see a write that bypassed stel, and
    `content` alone would mean paying its real cost on every single run."""

    state: StateGeneration
    content: TableContentFingerprint


@dataclass(frozen=True)
class StatePage:
    """One bounded, key-ordered page of scoped state records.

    `next_cursor` is an opaque adapter value scoped to the open reader's
    snapshot; None marks the final page.
    """

    records: tuple[StatePageRecord, ...]
    next_cursor: str | None


@dataclass(frozen=True)
class StatePageRequest:
    scope: StateScope
    page_size: int
    absent_from: StateAbsenceProbe | StateScopeAbsenceProbe | None

    def __post_init__(self) -> None:
        if not 1 <= self.page_size <= _MAX_STATE_PAGE_SIZE:
            raise AdapterError(
                f"State page_size must be between 1 and {_MAX_STATE_PAGE_SIZE}"
            )


def validate_state_cursor(cursor: str | None) -> None:
    if cursor is None:
        return
    if not cursor or len(cursor) > _MAX_STATE_CURSOR_CHARS:
        raise AdapterError("State page cursor is invalid for this reader")


def encode_state_cursor(nonce: str, last_key: str) -> str:
    """Build an opaque keyset cursor bound to one reader snapshot."""
    payload = urlsafe_b64encode(last_key.encode("utf-8")).decode("ascii")
    cursor = f"{nonce}:{payload}"
    validate_state_cursor(cursor)
    return cursor


def decode_state_cursor(cursor: str | None, nonce: str) -> str | None:
    """Recover the keyset position, rejecting foreign or malformed cursors."""
    if cursor is None:
        return None
    validate_state_cursor(cursor)
    prefix, sep, payload = cursor.partition(":")
    if not sep or prefix != nonce:
        raise AdapterError(
            "State page cursor does not belong to this reader snapshot"
        )
    try:
        return urlsafe_b64decode(payload.encode("ascii")).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        raise AdapterError("State page cursor is malformed") from None


class StatePageReader:
    """Ordered, snapshot-consistent paged access to one state scope.

    Ordering is strict ascending Unicode code-point order on `record_key`,
    which both DuckDB (binary collation) and BigQuery (code-point STRING
    comparison) provide natively and Python `str` comparison matches, so core
    merge logic can validate it. Each page is deterministic for its cursor:
    retrying a cursor within the open reader returns the same page, and a
    cursor from another reader or snapshot is rejected rather than silently
    skipping or repeating records.
    """

    def __init__(
        self,
        *,
        page_size: int,
        fetch: Callable[[str | None], StatePage],
        close: Callable[[], None],
    ) -> None:
        self._page_size = page_size
        self._fetch = fetch
        self._close_callback = close
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def fetch_page(self, cursor: str | None = None) -> StatePage:
        if self._closed:
            raise AdapterError("State page reader is closed")
        validate_state_cursor(cursor)
        page = self._fetch(cursor)
        if len(page.records) > self._page_size:
            raise AdapterError("State page exceeded the requested page size")
        validate_state_cursor(page.next_cursor)
        previous_key: str | None = None
        for record in page.records:
            if previous_key is not None and record.record_key <= previous_key:
                raise AdapterError(
                    "State page records are not strictly ordered by record_key"
                )
            previous_key = record.record_key
        return page

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_callback()


class WarehouseCapability(StrEnum):
    SQL_QUERIES = "sql_queries"
    SQL_MODEL_MATERIALIZATION = "sql_model_materialization"
    SQL_INCREMENTAL_MATERIALIZATION = "sql_incremental_materialization"
    TABULAR_READS = "tabular_reads"
    SQL_SCHEMA_TESTS = "sql_schema_tests"
    ATOMIC_FULL_REPLACE = "atomic_full_replace"
    ATOMIC_KEYED_UPSERT = "atomic_keyed_upsert"
    TRANSACTIONS = "transactions"
    TYPED_EMPTY_RELATIONS = "typed_empty_relations"
    CHUNKED_WRITES = "chunked_writes"
    SCHEMA_EVOLUTION = "schema_evolution"
    STREAMING_TABULAR_READS = "streaming_tabular_reads"
    TABULAR_PREDICATE_PUSHDOWN = "tabular_predicate_pushdown"
    # A snapshot read can be asked for rows in a column order (issue #749). The
    # order is a property of the read, not of the table: it is what lets a
    # consumer cut batches that are narrow in the target's partition and cluster
    # columns.
    ORDERED_TABULAR_READS = "ordered_tabular_reads"
    # A state absence probe can be judged against the relation as it was at an
    # earlier instant (`StateAbsenceProbe.as_of`, issues #614 and #764). A
    # publisher that reads a partition of its upstream needs the probe at the
    # instant the read pinned, so on an adapter with this capability it refuses
    # a read that pinned none. An adapter without it (DuckDB has no time travel)
    # judges absence inside its own read transaction and refuses `as_of`.
    POINT_IN_TIME_STATE_ABSENCE = "point_in_time_state_absence"
    PAGED_STATE_RECONCILIATION = "paged_state_reconciliation"
    ATOMIC_STATE_SCOPE_REPLACE = "atomic_state_scope_replace"
    ATOMIC_PARENT_CHILD_REPLACE = "atomic_parent_child_replace"
    # Managed open-table formats (BigLake Apache Iceberg, issue #163). Full
    # replacement of such a table is not atomic — it is gated by this capability
    # instead of ATOMIC_FULL_REPLACE.
    ICEBERG_TABLE_FORMAT = "iceberg_table_format"
    # A named relation can live in a schema other than the target's, via the
    # profile's `relation_schemas` (issue #941).
    RELATION_PLACEMENT = "relation_placement"


@dataclass(frozen=True)
class SqlRelationColumn:
    name: str
    data_type: str


@dataclass(frozen=True)
class SqlRelationSchema:
    """Output schema of a compiled SELECT, from an adapter dry-run."""

    columns: tuple[SqlRelationColumn, ...]


@dataclass(frozen=True)
class SqlMaterializationResult:
    """Receipt from materializing a SQL model via CTAS/replace, or a keyed
    merge/upsert for `materialization: incremental` (issue #142). For a merge,
    `rows_written` is the total staged/source row count; `rows_inserted` and
    `rows_updated` are a best-effort split where the adapter can distinguish
    them, else both stay `None`."""

    relation: str
    rows_written: int
    job_metadata: dict[str, Any] = field(default_factory=dict)
    rows_inserted: int | None = None
    rows_updated: int | None = None


class ReadPredicateOperator(StrEnum):
    EQUAL = "eq"
    NOT_EQUAL = "ne"
    LESS_THAN = "lt"
    LESS_THAN_OR_EQUAL = "le"
    GREATER_THAN = "gt"
    GREATER_THAN_OR_EQUAL = "ge"
    IN = "in"
    NOT_IN = "not_in"
    IS_NULL = "is_null"
    IS_NOT_NULL = "is_not_null"


ReadScalar = str | int | float | bool | date | datetime


@dataclass(frozen=True, repr=False)
class ReadPredicate:
    column: str
    operator: ReadPredicateOperator
    value: ReadScalar | tuple[ReadScalar, ...] | None = None

    def __post_init__(self) -> None:
        if not self.column:
            raise AdapterError("Read predicate column must not be empty")
        if not isinstance(self.operator, ReadPredicateOperator):
            raise AdapterError("Read predicate operator is invalid")
        null_operator = self.operator in {
            ReadPredicateOperator.IS_NULL,
            ReadPredicateOperator.IS_NOT_NULL,
        }
        membership_operator = self.operator in {
            ReadPredicateOperator.IN,
            ReadPredicateOperator.NOT_IN,
        }
        if null_operator:
            if self.value is not None:
                raise AdapterError(
                    f"Read predicate operator '{self.operator.value}' does not accept a value"
                )
            return
        if self.value is None:
            raise AdapterError(
                f"Read predicate operator '{self.operator.value}' requires a value"
            )
        if membership_operator:
            if not isinstance(self.value, tuple) or not self.value:
                raise AdapterError(
                    f"Read predicate operator '{self.operator.value}' requires a non-empty tuple"
                )
            if any(not _is_read_scalar(item) for item in self.value):
                raise AdapterError("Read predicate tuple contains an unsupported value")
            first_type = type(self.value[0])
            if any(type(item) is not first_type for item in self.value[1:]):
                raise AdapterError("Read predicate tuple values must share one type")
            return
        if isinstance(self.value, tuple):
            raise AdapterError(
                f"Read predicate operator '{self.operator.value}' requires a scalar value"
            )
        if not _is_read_scalar(self.value):
            raise AdapterError("Read predicate contains an unsupported value")

    def __repr__(self) -> str:
        value = "" if self.value is None else ", value=<redacted>"
        return (
            f"ReadPredicate(column={self.column!r}, operator={self.operator.value!r}{value})"
        )

    def _fingerprint_payload(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "operator": self.operator.value,
            "value": self.value,
        }


def _is_read_scalar(value: Any) -> bool:
    if not isinstance(value, str | int | float | bool | date | datetime):
        return False
    return not isinstance(value, float) or isfinite(value)


@dataclass(frozen=True)
class SnapshotResumePoint:
    """Where a segmented snapshot read stands, persisted so a later attempt can
    continue it instead of re-reading from the start (issue #614).

    Every segment reads as of `snapshot_time`, so the segments are one
    relation however long the publish takes. `boundaries` are the ascending
    lower bounds of segments 1..n, as text, and `completed` counts the leading
    segments that were fully published. The adapter decides whether a stored
    point is still usable; this type only records it.
    """

    snapshot_time: str
    key_type: str
    boundaries: tuple[str, ...]
    completed: int
    # Rows the completed segments yielded. A resumed read starts its own count
    # here, so the row-count validation still sees the whole relation.
    rows: int
    # The table generation the snapshot was planned against, as the adapter
    # reports it. A resumed read reports this one, not the current table's, since
    # its rows are the content as of `snapshot_time`.
    generation: str
    # Identity of the row predicates the boundaries were cut under, "" for none.
    # The boundaries partition the key domain of one filtered relation, so a
    # point is only a valid place to continue a read of that same relation.
    predicates: str

    def __post_init__(self) -> None:
        if not self.snapshot_time:
            raise AdapterError("Snapshot resume point needs a snapshot_time")
        # One more segment than boundaries: segment 0 starts unbounded below.
        if not 0 <= self.completed <= len(self.boundaries) + 1:
            raise AdapterError("Snapshot resume point completed count is out of range")
        if self.rows < 0:
            raise AdapterError("Snapshot resume point row count is negative")
        if not self.generation:
            raise AdapterError("Snapshot resume point needs a generation")

    def to_stamp(self) -> str:
        return json.dumps(
            {
                "snapshot_time": self.snapshot_time,
                "key_type": self.key_type,
                "boundaries": list(self.boundaries),
                "completed": self.completed,
                "rows": self.rows,
                "generation": self.generation,
                "predicates": self.predicates,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def from_stamp(cls, text: str | None) -> SnapshotResumePoint | None:
        """The stored point, or None when there is none or it is unreadable.

        Unreadable means a fresh read, never a failed publish: the resume point
        is an optimization over re-reading, and the row reconciliation is what
        keeps the result correct either way.
        """
        if not text:
            return None
        try:
            payload = json.loads(text)
            return cls(
                snapshot_time=str(payload["snapshot_time"]),
                key_type=str(payload["key_type"]),
                boundaries=tuple(str(value) for value in payload["boundaries"]),
                completed=int(payload["completed"]),
                rows=int(payload["rows"]),
                generation=str(payload["generation"]),
                # A stamp written before predicated reads were segmented has no
                # key, and every such read was unfiltered.
                predicates=str(payload.get("predicates", "")),
            )
        except (ValueError, KeyError, TypeError, AdapterError):
            return None


@dataclass(frozen=True)
class TableReadRequest:
    table: str
    columns: tuple[str, ...] | None
    batch_size: int
    predicates: tuple[ReadPredicate, ...]
    key_column: str | None
    # Ascending, NULLs first, in this column order. A consumer that needs the
    # same rows in the same order on a rerun ends the list with a unique column.
    order_by: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.table:
            raise AdapterError("Table read name must not be empty")
        if any(not column for column in self.order_by):
            raise AdapterError("Table read order_by columns must not be empty")
        if len(self.order_by) != len(set(self.order_by)):
            raise AdapterError("Table read order_by contains duplicate names")
        if not 1 <= self.batch_size <= 100_000:
            raise AdapterError("Table read batch_size must be between 1 and 100000")
        if self.columns is not None:
            if not self.columns or any(not column for column in self.columns):
                raise AdapterError("Table read columns must not be empty")
            if len(self.columns) != len(set(self.columns)):
                raise AdapterError("Table read columns contain duplicate names")
        if self.key_column == "":
            raise AdapterError("Table read key_column must not be empty")
        if (
            self.columns is not None
            and self.key_column is not None
            and self.key_column not in self.columns
        ):
            raise AdapterError("Table read key_column must be included in columns")

    @property
    def referenced_columns(self) -> frozenset[str]:
        columns = {predicate.column for predicate in self.predicates}
        if self.columns is not None:
            columns.update(self.columns)
        if self.key_column is not None:
            columns.add(self.key_column)
        columns.update(self.order_by)
        return frozenset(columns)

    def _fingerprint_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "table": self.table,
            "columns": self.columns,
            "predicates": [
                predicate._fingerprint_payload() for predicate in self.predicates
            ],
            "key_column": self.key_column,
        }
        # Only when set: an unordered request must hash exactly as it did before
        # order_by existed, because a BigQuery resume point is keyed by it.
        if self.order_by:
            payload["order_by"] = list(self.order_by)
        return payload


# A membership predicate past this many distinct values is not pushed. Both
# consumers hand the list to the warehouse as one array value (a BigQuery
# `IN UNNEST(?)` parameter, a DuckDB list), and a high-cardinality layout
# column -- clustered on a per-row id rather than a per-group attribute --
# would turn one flush into an array the size of the batch for no storage
# skipped: every block holds some of the keys anyway.
LAYOUT_MEMBERSHIP_LIMIT = 1_000


@dataclass(frozen=True)
class LayoutPruningColumns:
    """The columns of a target whose physical layout lets a read or a merge skip
    storage when the statement carries a constant predicate on them (issue #664).

    `range_column` is the column the target is partitioned on, pruned by a
    closed range; `membership_columns` are the ones it is clustered on, pruned
    by a value list. An adapter with no such layout answers `NO_LAYOUT_PRUNING`;
    the consumers then push no predicate and behave exactly as before.
    """

    range_column: str | None
    membership_columns: tuple[str, ...]

    @property
    def columns(self) -> tuple[str, ...]:
        if self.range_column is None:
            return self.membership_columns
        return (self.range_column, *self.membership_columns)


NO_LAYOUT_PRUNING = LayoutPruningColumns(None, ())


def _uniform_layout_values(
    rows: Sequence[Mapping[str, Any]], column: str
) -> list[Any] | None:
    """The column's values across `rows`, or None when a predicate over them
    cannot be stated: a row without the column, a NULL (no comparison matches
    it, so a matched target row would be missed), a value outside the predicate
    contract, or two Python types in one column (the contract requires one)."""
    values: list[Any] = []
    for row in rows:
        if column not in row:
            return None
        value = row[column]
        if value is None or not _is_read_scalar(value):
            return None
        values.append(value)
    if not values:
        return None
    first_type = type(values[0])
    if any(type(value) is not first_type for value in values[1:]):
        return None
    return values


def layout_pruning_predicates(
    pruning: LayoutPruningColumns,
    rows: Sequence[Mapping[str, Any]],
    *,
    exclude: str,
) -> tuple[ReadPredicate, ...]:
    """Batch-scoped predicates on a target's layout columns, from the batch's
    own rows (issue #664).

    The range column gets `>= min AND <= max` of the batch; each membership
    column gets `IN (distinct values)` when the batch holds at most
    `LAYOUT_MEMBERSHIP_LIMIT` of them. A column whose values cannot be stated
    as one predicate (`_uniform_layout_values`) is left out rather than
    narrowed wrongly, and `exclude` -- the key the read or merge already joins
    on -- is never repeated as a layout predicate.

    The predicates describe where `rows` say they belong. A target row under
    other layout values is outside them, so a consumer passing rows that are
    not the target's own has to check for such a row first (the BigQuery
    merge does). The embed reuse read passes the target rows it is about to
    fetch, read in its key pass, so its predicates cannot exclude one.
    """
    predicates: list[ReadPredicate] = []
    if pruning.range_column is not None and pruning.range_column != exclude:
        values = _uniform_layout_values(rows, pruning.range_column)
        if values is not None:
            predicates.append(
                ReadPredicate(
                    pruning.range_column,
                    ReadPredicateOperator.GREATER_THAN_OR_EQUAL,
                    min(values),
                )
            )
            predicates.append(
                ReadPredicate(
                    pruning.range_column,
                    ReadPredicateOperator.LESS_THAN_OR_EQUAL,
                    max(values),
                )
            )
    for column in pruning.membership_columns:
        if column == exclude:
            continue
        values = _uniform_layout_values(rows, column)
        if values is None:
            continue
        distinct = sorted(set(values))
        if len(distinct) > LAYOUT_MEMBERSHIP_LIMIT:
            continue
        predicates.append(
            ReadPredicate(column, ReadPredicateOperator.IN, tuple(distinct))
        )
    return tuple(predicates)


class ReadOrdering(StrEnum):
    UNSPECIFIED = "unspecified"


def _empty_record_batch(schema: pa.Schema) -> pa.RecordBatch:
    import pyarrow as pa

    return pa.RecordBatch.from_arrays(
        [pa.array([], type=field.type) for field in schema],
        schema=schema,
    )


class TableReadSnapshot:
    """One-shot bounded Arrow stream tied to one immutable warehouse snapshot."""

    def __init__(
        self,
        *,
        schema: pa.Schema,
        fingerprint: str,
        batches: Iterator[pa.RecordBatch],
        validate_unchanged: Callable[[], None],
        close: Callable[[], None],
        ordering: ReadOrdering = ReadOrdering.UNSPECIFIED,
        generation_fingerprint: str | None = None,
        timings: PhaseTimings | None = None,
        progress: Callable[[], SnapshotResumePoint | None] | None = None,
        resume: Callable[[SnapshotResumePoint], TableReadSnapshot | None] | None = None,
    ) -> None:
        _validate_read_fingerprint(fingerprint)
        if generation_fingerprint is not None:
            _validate_read_fingerprint(generation_fingerprint)
        self._progress = progress
        self._resume = resume
        self.schema = schema
        # Adapter-side attribution of the read, when the adapter can separate
        # its phases (issue #454). A caller timing `next(batches)` measures
        # transfer *and* decode *and* any client-side copy together, which is
        # precisely the distinction #454 needs -- compressing a client that is
        # already CPU-bound on decode makes it slower, so a conflated number
        # can argue for the opposite of the right change. Empty when the
        # adapter does not break the read down.
        self.timings = timings if timings is not None else PhaseTimings()
        self.fingerprint = fingerprint
        self._generation_fingerprint = generation_fingerprint
        self.ordering = ordering
        self._batches = batches
        self._validate_callback = validate_unchanged
        self._validate_guard: Callable[[Callable[[], None]], None] | None = None
        self._close_callback = close
        self._started = False
        self._exhausted = False
        self._closed = False

    @property
    def exhausted(self) -> bool:
        return self._exhausted

    @property
    def resume_point(self) -> SnapshotResumePoint | None:
        """Where this read stands, for a caller to persist; None when the
        adapter cannot resume a read and so reports no progress.

        Only segments whose rows have all been yielded count as complete, so a
        point read here is safe to resume from: every row it covers has already
        been handed to the caller.
        """
        return self._progress() if self._progress is not None else None

    def resume_from(self, point: SnapshotResumePoint) -> bool:
        """Re-plan this unread snapshot to continue from `point` (issue #614).

        Possible only before the first batch is pulled: a read that has begun
        cannot change which rows it covers. Returns False and leaves the
        snapshot as it was when the adapter cannot resume or the point is not
        usable; the caller then reads from the start, which is always correct.
        """
        if self._resume is None or self._started or self._closed:
            return False
        resumed = self._resume(point)
        if resumed is None or not resumed.schema.equals(self.schema, check_metadata=False):
            return False
        self._batches = resumed._batches
        self._progress = resumed._progress
        self._validate_callback = resumed._validate_callback
        self._close_callback = resumed._close_callback
        self.fingerprint = resumed.fingerprint
        self._generation_fingerprint = resumed._generation_fingerprint
        return True

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def generation_fingerprint(self) -> str | None:
        """A digest that changes whenever the relation's content may have.

        None when the adapter cannot know it before the read. BigQuery derives
        it from table metadata — etag, modification time, row count — so it is
        available at open and stable across runs while the table is untouched.
        DuckDB has no such metadata and sets it only once the stream is drained,
        from the content itself, so before a read it is None.

        A search publish resuming a private generation compares this against
        the generation it recorded when its rows were last complete: equal
        means the upstream has not changed since, so there is nothing to read
        (issue #508). Unavailable means read, which is always correct.
        """
        return self._generation_fingerprint

    def __iter__(self) -> Iterator[pa.RecordBatch]:
        if self._closed:
            raise AdapterError("Table read snapshot is closed")
        if self._started:
            raise AdapterError("Table read snapshot batches can only be consumed once")
        self._started = True
        try:
            for ordinal, batch in enumerate(self._batches):
                if not batch.schema.equals(self.schema, check_metadata=False):
                    batch = _empty_record_batch(batch.schema)
                    raise AdapterError(
                        "Warehouse returned an unstable schema while reading table batches "
                        f"at batch {ordinal}"
                    )
                yield batch
            self._exhausted = True
        except BaseException as error:
            try:
                self.close()
            except BaseException:
                error.add_note("Failed to close table read snapshot after batch failure")
            raise

    def validate_unchanged(self) -> None:
        if self._closed:
            raise AdapterError("Table read snapshot is closed")
        if self._validate_guard is None:
            self._validate_callback()
        else:
            self._validate_guard(self._validate_callback)

    def guard_validation(self, guard: Callable[[Callable[[], None]], None]) -> None:
        """Route `validate_unchanged` through `guard`, which receives the
        adapter's own check and runs it. `SerializedAdapter` uses this to hold
        its lock: the check opens a cursor on the shared connection, and the
        snapshot is handed to the caller after the lock is released (issue
        #923). Survives `resume_from`, which swaps the callback underneath."""
        self._validate_guard = guard

    def _set_generation_fingerprint(self, fingerprint: str) -> None:
        _validate_read_fingerprint(fingerprint)
        self._generation_fingerprint = fingerprint

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close_batches = getattr(self._batches, "close", None)
        try:
            if callable(close_batches):
                close_batches()
        except BaseException as error:
            try:
                self._close_callback()
            except BaseException:
                error.add_note("Failed to close table read snapshot resources")
            raise
        else:
            self._close_callback()


def _validate_read_fingerprint(fingerprint: str) -> None:
    if len(fingerprint) != 32:
        raise AdapterError(
            "Table read snapshot fingerprint must be 32 hexadecimal characters"
        )
    try:
        int(fingerprint, 16)
    except ValueError:
        raise AdapterError(
            "Table read snapshot fingerprint must be 32 hexadecimal characters"
        ) from None


def validate_incremental_keys(df: pl.DataFrame, key_col: str) -> None:
    if key_col not in df.columns:
        raise AdapterError(
            f"Incremental input is missing required key column '{key_col}'"
        )
    null_count = df[key_col].null_count()
    if null_count:
        raise AdapterError(
            f"Incremental key column '{key_col}' contains {null_count} NULL value(s)"
        )
    duplicate_count = df.height - df[key_col].n_unique()
    if duplicate_count:
        raise AdapterError(
            f"Incremental key column '{key_col}' contains "
            f"{duplicate_count} duplicate value(s)"
        )


def validate_update_when_changed_columns(
    columns: Sequence[str],
    source_columns: Sequence[str],
    target_columns: Sequence[str],
    table: str,
) -> None:
    """Every change-detection column (issue #281) must be present in both the
    incoming batch and the existing target, or the generated predicate would
    reference a missing column."""
    source_set = set(source_columns)
    target_set = set(target_columns)
    for column in columns:
        if column not in source_set:
            raise AdapterError(
                f"update_when_changed column '{column}' is not in the batch "
                f"for incremental target '{table}'"
            )
        if column not in target_set:
            raise AdapterError(
                f"update_when_changed column '{column}' is not in incremental "
                f"target '{table}'"
            )


def change_predicate(
    columns: Sequence[str],
    quote: Callable[[str], str],
    *,
    target: str = "target",
    source: str = "source",
) -> str:
    """SQL that is true when any change-detection column differs (NULL-safe).
    `IS DISTINCT FROM` is supported by both DuckDB and BigQuery GoogleSQL."""
    return " OR ".join(
        f"{target}.{quote(column)} IS DISTINCT FROM {source}.{quote(column)}"
        for column in columns
    )


def unchanged_predicate(
    columns: Sequence[str],
    quote: Callable[[str], str],
    *,
    target: str = "target",
    source: str = "source",
) -> str:
    """SQL that is true when every change-detection column matches (NULL-safe)."""
    return " AND ".join(
        f"{target}.{quote(column)} IS NOT DISTINCT FROM {source}.{quote(column)}"
        for column in columns
    )


@dataclass(frozen=True)
class SchemaChangePlan:
    """The adapter-neutral outcome of comparing a staged rowset's columns
    against an existing incremental target under an `on_schema_change` policy.

    Column-set arithmetic and the policy decision are warehouse-independent and
    live here; how new columns are actually added (ALTER DDL and type
    translation, or a native load option) stays adapter-owned. `columns_to_add`
    is the ordered list of new columns an adapter must materialize before the
    load; `allow_field_addition` is the same signal as a boolean for adapters
    whose load path adds columns natively rather than via explicit DDL."""

    columns_to_load: list[str]
    allow_field_addition: bool
    columns_to_add: list[str]


def null_columns_as_string(
    df: pl.DataFrame, *, only: Collection[str] | None
) -> pl.DataFrame:
    """`df` with every all-null (`Null` dtype) column cast to a string column.

    `only` restricts the cast to the named columns (None means all). A
    schema-update load that carries existing columns must pass just the ones
    it creates, so an existing INT64 column is not advertised as STRING.

    A table created from a batch whose column holds no value would otherwise
    take a type nothing in the data justifies (DuckDB makes it INTEGER), and
    the first real text value to arrive would then fail to convert and need
    `--full-refresh` (issue #907, ALE-917). VARCHAR/STRING takes a later value
    of any scalar type without loss of information at read time. Used only
    where a table is *created*: a batch loaded into an existing column keeps
    its own dtype, so a null batch still fits whatever the target declares.
    """
    # Imported here, not at module level: this module is imported to validate a
    # project, which must not load a dataframe library (see the TYPE_CHECKING
    # note above).
    import polars

    nulls = [
        name
        for name, dtype in df.schema.items()
        if dtype == polars.Null and (only is None or name in only)
    ]
    if not nulls:
        return df
    return df.with_columns(polars.col(name).cast(polars.String) for name in nulls)


@dataclass(frozen=True)
class TypeDrift:
    """One column whose staged type differs from the target's.

    The type strings are the adapter's own spelling (`BIGINT`, `INTEGER`), so a
    refusal reads in the warehouse's vocabulary."""

    column: str
    existing_type: str
    staged_type: str

    @property
    def existing_label(self) -> str:
        return diagnostic_type_name(self.existing_type)

    @property
    def staged_label(self) -> str:
        return diagnostic_type_name(self.staged_type)


def diagnostic_type_name(type_name: str) -> str:
    """The type with its parameters removed, safe to put in an error.

    A parameterized type can carry values (`ENUM('label')`) or field names
    (`STRUCT(a INTEGER)`), and errors reach `run_results.json`; only the leading
    type name is kept (`ENUM`, `STRUCT`, `DECIMAL`)."""
    head, paren, _ = type_name.partition("(")
    if not paren:
        return type_name
    tail = "[]" if type_name.rstrip().endswith("]") else ""
    return head.strip() + tail


def find_type_drift(
    existing_types: Mapping[str, str],
    staged_types: Mapping[str, str],
    compatible: Callable[[str, str], bool],
    *,
    skip: Collection[str],
) -> list[TypeDrift]:
    """Columns present on both sides whose staged type the target cannot take
    without a silent coercion (issue #842).

    Whether two spellings are the same type, or a lossless widening, is
    dialect knowledge, so each adapter passes its own `compatible(staged,
    existing)`. `skip` names staged columns that carry no value (all null): a
    batch with nothing in a column cannot coerce anything into it."""
    return [
        TypeDrift(column, existing_types[column], staged_type)
        for column, staged_type in staged_types.items()
        if column in existing_types
        and column not in skip
        and not compatible(staged_type, existing_types[column])
    ]


def plan_schema_change(
    existing_cols: list[str],
    staging_cols: list[str],
    on_schema_change: str,
    table: str,
    *,
    type_drift: Sequence[TypeDrift],
    key_col: str | None,
) -> SchemaChangePlan:
    """Decide how an incremental load reconciles with an existing target.

    Adapter-neutral: operates only on column names and the adapter's precomputed
    type drift. Raises AdapterError with the same message every adapter
    surfaced inline, so schema-drift and unknown-policy failures read
    identically across warehouses.

    Type drift (issue #842): a changed type on the incremental key is fatal
    under every policy, because a key compared across two types matches
    differently than it was stored and the delete-then-insert leaves duplicates
    or removes a row the batch did not name. On any other column `fail` refuses,
    and `ignore` / `append_new_columns` keep the target's column type and let
    the warehouse coerce the batch into it, as documented."""
    for drift in type_drift:
        if drift.column == key_col:
            raise AdapterError(
                f"Incremental key column '{drift.column}' of '{table}' changed "
                f"type: the target has {drift.existing_label} but the batch has "
                f"{drift.staged_label}. Run with --full-refresh to rebuild the "
                "target under the new type."
            )
    new = [c for c in staging_cols if c not in existing_cols]
    removed = [c for c in existing_cols if c not in staging_cols]
    if not new and not removed and not (type_drift and on_schema_change == "fail"):
        return SchemaChangePlan(list(staging_cols), False, [])

    if on_schema_change == "fail":
        drift_text = "; ".join(
            part
            for part in (
                f"new columns {new}" if new else "",
                f"removed columns {removed}" if removed else "",
                "type changes "
                + ", ".join(
                    f"'{d.column}' (target {d.existing_label}, batch {d.staged_label})"
                    for d in type_drift
                )
                if type_drift
                else "",
            )
            if part
        )
        raise AdapterError(
            f"Schema change on incremental table '{table}': {drift_text}. "
            "Run with --full-refresh to rebuild it, or set "
            "`on_schema_change: append_new_columns` (or `ignore`) on the model"
            + (
                "; those keep each existing column's type and coerce the batch "
                "into it."
                if type_drift
                else "."
            )
        )
    if on_schema_change == "append_new_columns":
        return SchemaChangePlan(list(staging_cols), bool(new), list(new))
    if on_schema_change == "ignore":
        return SchemaChangePlan(
            [c for c in staging_cols if c in existing_cols], False, []
        )
    raise AdapterError(
        f"Unknown on_schema_change policy '{on_schema_change}'. "
        "Allowed: fail, ignore, append_new_columns."
    )


class WarehouseAdapter(ABC):
    """Lifecycle-managed warehouse driver."""

    def __init__(self, config: WarehouseConfig, *, project_dir: Path | None = None) -> None:
        self.config = config
        self.project_dir = project_dir

    # ─── classification ────────────────────────────────────────────────────

    @classmethod
    @abstractmethod
    def adapter_type(cls) -> str:
        """Short name used in profiles.yml `warehouse.type`."""

    @classmethod
    @abstractmethod
    def config_model(cls) -> type[WarehouseConfig]:
        """The WarehouseConfig subclass this adapter's profile block
        validates against."""

    @classmethod
    @abstractmethod
    def capabilities(cls) -> frozenset[WarehouseCapability]:
        """Operations and guarantees callers may rely on for this adapter."""

    @classmethod
    def supports(cls, capability: WarehouseCapability) -> bool:
        return capability in cls.capabilities()

    def require_capability(
        self, capability: WarehouseCapability, *, operation: str
    ) -> None:
        if self.supports(capability):
            return
        raise AdapterCapabilityError(
            f"Warehouse adapter '{self.adapter_type()}' does not support {operation} "
            f"(missing capability: {capability.value})"
        )

    @classmethod
    def warehouse_options_model(cls) -> type[BaseModel] | None:
        """Pydantic model validating model-level `warehouse_options` for this
        adapter (issue #91), or None when the adapter supports none. A None
        adapter ignores the block entirely — a project can carry e.g. BigQuery
        partitioning config while its dev target runs DuckDB."""
        return None

    def layout_pruning_columns(self, options: BaseModel | None) -> LayoutPruningColumns:
        """The columns a target published under `options` can be pruned on by a
        constant predicate (issue #664): its partition column as a range, its
        clustering columns as value lists. The default is no layout at all, so
        a consumer pushes nothing and reads exactly as it did before; an
        adapter with a physical layout overrides this, and only this."""
        del options
        return NO_LAYOUT_PRUNING

    def warehouse_option_defaults(self, *, model_name: str) -> dict[str, Any]:
        """Return adapter-owned profile defaults for one model.

        Defaults are resolved without warehouse I/O. Adapters may derive
        model-specific routing here, but must not resolve credentials.
        """
        del model_name
        return {}

    def parse_warehouse_options(
        self, options: dict[str, Any], *, model_name: str
    ) -> BaseModel | None:
        """Merge profile defaults and validate effective warehouse options.

        Model-level top-level keys override profile defaults. `inherit: false`
        starts from an empty mapping, providing an explicit target-local opt-out.
        Adapters without an options model continue to ignore the whole block so
        portable projects can carry BigQuery settings while running on DuckDB.
        """
        options_model = self.warehouse_options_model()
        if options_model is None:
            return None
        inherit = options.get("inherit", True)
        if not isinstance(inherit, bool):
            raise AdapterError(
                f"Model '{model_name}': warehouse_options.inherit must be true or false"
            )
        effective = (
            self.warehouse_option_defaults(model_name=model_name) if inherit else {}
        )
        effective.update(
            {key: value for key, value in options.items() if key != "inherit"}
        )
        if not effective:
            return None
        try:
            return options_model.model_validate(effective)
        except ValidationError as e:
            raise AdapterError(
                f"Model '{model_name}': invalid warehouse_options for "
                f"{self.adapter_type()}: {e}"
            ) from e

    # ─── lifecycle ────────────────────────────────────────────────────────

    #: Set by `stel migrate` only. Suppresses the legacy-name guards below and
    #: the schema/state-table creation they protect, because the migration is
    #: the one operation that must be able to open a warehouse still holding
    #: pre-#313 names — and must not create the new empty objects it is about
    #: to rename the old ones into.
    migration_mode: bool = False

    @contextmanager
    def writer_claim(self) -> Iterator[None]:
        """Hold cooperating writers out from discovery through publication.

        File-backed adapters already exclude other processes while connected.
        BigQuery overrides this with a claim table, because writes can outlive
        the caller. MotherDuck is the DuckDB adapter with an `md:` path: it has
        no file to lock and no claim, so this is a no-op there and one writer
        per database is the operator's discipline (ADR-0074, #920).
        """
        yield

    @contextmanager
    def preflight_reads(self) -> Iterator[Self]:
        """Connect for input validation without creating stel schema/state (#718).

        This is a connection lifecycle, not a read-only SQL sandbox. Callers
        use only adapter read methods and close it before normal execution.
        """
        self._connect()
        try:
            yield self
        finally:
            self._close()

    def __enter__(self) -> Self:
        self._connect()
        try:
            if not self.migration_mode:
                self._guard_legacy_names()
                self._ensure_schema()
                self._ensure_state_table()
        except BaseException as error:
            try:
                self._close()
            except BaseException as close_error:
                error.add_note(
                    f"Failed to close warehouse adapter after initialization "
                    f"failed: {close_error}"
                )
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._close()

    def supports_held_connection(self) -> bool:
        """Whether one open connection may be held for a process lifetime
        without excluding other processes from the warehouse (issue #523).

        A serving process reuses its connection across requests when this is
        true. False is the safe answer and the default: a file-backed engine
        holds an exclusive lock for as long as it is open, so a server that
        kept it would block every `stel run` in another process until it
        exited. A network warehouse has no such lock and overrides this.
        """
        return False

    @classmethod
    def supports_identity_scoped_connection(cls) -> bool:
        """Whether this engine can execute reads as a narrower principal than
        the operator, given a `WarehouseIdentity` (issue #395, ADR-0010).

        False is the safe answer and the default. An adapter says True only
        when it also overrides `config_for_identity`, and enforcement
        configured against an adapter that says False is refused at startup
        rather than silently downgraded to the operator's credentials. A
        deployment that believes it has warehouse-level enforcement and does
        not is the failure this exists to prevent, so it must never be
        reachable by omission.

        A classmethod because the startup check has a config and needs the
        answer before it opens anything.
        """
        return False

    @classmethod
    def config_for_identity(
        cls, config: WarehouseConfig, identity: WarehouseIdentity
    ) -> WarehouseConfig:
        """`config`, connecting as `identity`'s principal instead of the operator.

        The write half of `supports_identity_scoped_connection`. An adapter
        claiming the capability overrides this to return a copy carrying the
        narrower principal; the default refuses anything but the operator.

        Refusing rather than returning `config` unchanged is the point — a
        silent no-op would hand the operator's credentials to a caller the
        deployment believes is constrained. `identity.principal` names who to
        connect as, never how to authenticate, so no credential passes here.
        """
        if identity.is_operator:
            return config
        raise AdapterCapabilityError(
            f"warehouse.type='{config.type}' cannot execute reads as a named "
            "principal, so identity-scoped serving cannot be enforced on it"
        )

    @abstractmethod
    def _connect(self) -> None: ...

    @abstractmethod
    def _close(self) -> None: ...

    @abstractmethod
    def _ensure_schema(self) -> None: ...

    @abstractmethod
    def _ensure_state_table(self) -> None: ...

    # ─── legacy-name guards (#313) ────────────────────────────────────────

    def _guard_legacy_names(self) -> None:
        """Refuse to start over on a warehouse still holding pre-#313 names.

        Both failures below look identical to a fresh project from inside the
        run — no state rows, so every document is new — and both would then
        reprocess the whole corpus at provider cost without an error. That is
        the one outcome the rename was not allowed to cause, so each is a hard
        stop naming the exact fix.
        """
        present = set(self.list_all_tables())
        self._guard_legacy_schema(present)
        self._guard_legacy_tables(present)

    def _guard_legacy_schema(self, present: set[str]) -> None:
        if not self.config.schema_is_default():
            return
        if present & set(INTERNAL_TABLE_NAMES):
            return
        legacy_present = set(self.list_all_tables(LEGACY_SCHEMA_NAME))
        if not legacy_present & set(INTERNAL_TABLE_NAMES):
            return
        raise LegacyWarehouseNamesError(
            f"The default schema is now '{DEFAULT_SCHEMA_NAME}', but this "
            f"target's stel objects are in '{LEGACY_SCHEMA_NAME}' - the schema "
            f"stel defaulted to before it was renamed (#313). Continuing would "
            f"treat every model as new and reprocess the corpus at provider "
            f"cost."
            f"""

Keep using the existing data by pinning the schema explicitly:

    warehouse:
      schema: {LEGACY_SCHEMA_NAME}

Or set `schema: {DEFAULT_SCHEMA_NAME}` to declare that starting fresh is
what you want."""
        )

    def _guard_legacy_tables(self, present: set[str]) -> None:
        stranded = [
            (legacy, current)
            for legacy, current in MIGRATED_TABLE_NAMES
            if legacy in present and current not in present
        ]
        if not stranded:
            return
        names = ", ".join(f"'{legacy}'" for legacy, _current in stranded)
        raise LegacyWarehouseNamesError(
            f"Schema '{self.schema}' holds stel's pre-#313 internal tables "
            f"({names}). Continuing would create empty replacements beside them "
            f"and reprocess every model's corpus at provider cost."
            """

Run `stel migrate` to rename them in place, or `stel migrate --dry-run`
to see the plan first."""
        )

    # ─── identity / SQL references ────────────────────────────────────────

    @property
    @abstractmethod
    def catalog(self) -> str:
        """Catalog name used in SQL references and emitted dbt sources."""

    @property
    def schema(self) -> str:
        return self.config.schema_name

    @property
    def schema_ref(self) -> str:
        """Quoted, fully-qualified schema reference for use in SQL."""
        self.require_capability(
            WarehouseCapability.SQL_QUERIES,
            operation="SQL schema references",
        )
        raise AdapterCapabilityError(
            f"Warehouse adapter '{self.adapter_type()}' does not implement schema_ref"
        )

    def schema_for(self, table: str) -> str:
        """The schema holding `table`: the target's, unless the profile places it."""
        placed = self.config.relation_schemas
        if not placed:
            return self.schema
        owner = owning_relation(table, placed)
        return self.schema if owner is None else placed[owner]

    def placed_schemas(self) -> list[str]:
        """Schemas other than the target's that the profile places relations in."""
        return sorted(set(self.config.relation_schemas.values()) - {self.schema})

    def quote_ident(self, name: str) -> str:
        """Quote a single SQL identifier. ANSI rules (double quotes, embedded
        quotes doubled); adapters with other dialects override. Every table,
        schema, catalog, and column name interpolated into SQL must pass
        through here — values stay in bound parameters."""
        return '"' + name.replace('"', '""') + '"'

    def table_ref(self, table: str) -> str:
        self.require_capability(
            WarehouseCapability.SQL_QUERIES,
            operation="SQL table references",
        )
        schema = self.schema_for(table)
        if schema == self.schema:
            return f"{self.schema_ref}.{self.quote_ident(table)}"
        return (
            f"{self.quote_ident(self.catalog)}.{self.quote_ident(schema)}."
            f"{self.quote_ident(table)}"
        )

    # ─── SQL model materialization (#143) ─────────────────────────────────

    def materialize_sql_full(
        self,
        table: str,
        select_sql: str,
        *,
        options: BaseModel | None = None,
    ) -> SqlMaterializationResult:
        """Replace `table` with the result of the compiled `select_sql` via an
        adapter-owned CTAS/replace — rows never leave the warehouse. `select_sql`
        is a validated single SELECT with refs already compiled to quoted
        relations; the adapter owns target quoting, staging, atomic replacement,
        and physical layout from `options`. Availability is gated on the
        `SQL_MODEL_MATERIALIZATION` capability."""
        raise AdapterError(
            f"Adapter '{self.adapter_type()}' does not support SQL model "
            "materialization (SQL_MODEL_MATERIALIZATION)."
        )

    @classmethod
    def validate_select_statement(cls, select_sql: str) -> None:
        """Raise AdapterError unless `select_sql` is exactly one SELECT.

        Needs no connection and no catalog, so it runs at preflight against a
        placeholder-rendered model. The default is a quote- and comment-aware
        lexical guard; an adapter whose engine ships a parser overrides it,
        because the engine, not a lexer, decides what is one statement
        (issue #866, ALE-884)."""
        try:
            validate_single_select(select_sql, rules=STANDARD_RULES)
        except SqlModelError as e:
            raise AdapterError(str(e)) from None

    def dry_run_sql(self, select_sql: str) -> SqlRelationSchema:
        """Validate `select_sql` against the real dialect without materializing
        rows and return its output schema. Raises AdapterError on invalid SQL."""
        raise AdapterError(
            f"Adapter '{self.adapter_type()}' does not support SQL dry-run."
        )

    def relation_exists(self, table: str) -> bool:
        """True if `table` currently exists in the target schema. Used to
        decide, per run, whether an incremental SQL model's `is_incremental()`
        branch is active (issue #142)."""
        raise AdapterError(
            f"Adapter '{self.adapter_type()}' cannot check relation existence."
        )

    def materialize_sql_incremental(
        self,
        table: str,
        select_sql: str,
        *,
        unique_key: str,
        on_schema_change: str = "fail",
        options: BaseModel | None = None,
    ) -> SqlMaterializationResult:
        """Merge/upsert the result of `select_sql` into the existing `table`,
        keyed on `unique_key`. Only called when `table` already exists and the
        run is not a full refresh — the runner compiles `select_sql` from the
        model's `is_incremental()` branch and calls `materialize_sql_full`
        instead on first run or `--full-refresh`. The adapter validates
        `unique_key` is non-null and unique in `select_sql`'s result via an
        in-warehouse check (never pulling rows into Python) before mutating the
        target, and applies `on_schema_change` exactly as
        `materialize_incremental` does for DataFrame-sourced models. Availability
        is gated on the `SQL_INCREMENTAL_MATERIALIZATION` capability."""
        raise AdapterError(
            f"Adapter '{self.adapter_type()}' does not support incremental SQL "
            "model materialization (SQL_INCREMENTAL_MATERIALIZATION)."
        )

    # ─── materialization ──────────────────────────────────────────────────

    @abstractmethod
    def materialize_full(
        self, table: str, df: pl.DataFrame, *, options: BaseModel | None = None
    ) -> int:
        """Replace `table` with `df`. Returns row count written.

        `options` is this adapter's parsed warehouse_options (from
        `parse_warehouse_options`); it shapes physical layout when the target
        table is (re)created and is None for adapters that support none."""

    @abstractmethod
    def materialize_incremental(
        self,
        table: str,
        df: pl.DataFrame,
        *,
        key_col: str,
        on_schema_change: str = "fail",
        options: BaseModel | None = None,
        update_when_changed: Sequence[str] = (),
    ) -> int:
        """Upsert rows in `df` into `table`, keyed on `key_col`. Returns rows written.

        Columns are matched by name, never by position. When `df`'s columns
        differ from the existing table's, `on_schema_change` decides:
        `fail` raises with a hint to --full-refresh; `append_new_columns`
        adds missing columns to the table (existing rows get NULL);
        `ignore` inserts only the columns the table already has.

        `options` (parsed warehouse_options) applies only when the target
        table does not exist yet — an existing table keeps its physical
        layout until --full-refresh rebuilds it.

        `update_when_changed` (issue #281) is a change-detection fingerprint: a
        matched row is rewritten only when at least one listed column differs
        (NULL-safe) between the batch and the target, so re-publishing unchanged
        rows does not rewrite large payload columns. Empty (default) always
        overwrites matched rows. Every listed column must be present in both the
        batch and the target."""

    def materialize_incremental_with_state(
        self,
        table: str,
        df: pl.DataFrame,
        *,
        key_col: str,
        state_scope: StateScope,
        state_records: Sequence[StateRecord],
        on_schema_change: str,
        options: BaseModel | None,
        update_when_changed: Sequence[str],
    ) -> int:
        """`materialize_incremental`, plus `state_records` upserted into
        `state_scope` in the same transaction (issue #923). Returns rows written.

        Rows without their state commit separately on an adapter that cannot do
        this, and a crash between the two leaves rows that removal
        reconciliation, which reads state only, can never delete. An adapter
        that declares `WarehouseCapability.TRANSACTIONS` implements it; a caller
        checks the capability and otherwise publishes, then advances state."""
        raise AdapterCapabilityError(
            f"Warehouse adapter '{self.adapter_type()}' cannot commit rows and "
            "state in one transaction"
        )

    @abstractmethod
    def materialize_full_chunks(
        self,
        table: str,
        chunks: Iterable[pl.DataFrame],
        *,
        options: BaseModel | None = None,
    ) -> int:
        """Replace `table` with the concatenation of `chunks` without holding
        them all in memory (issue #77): chunks land in a staging table
        (`dbt_ml_staging__<table>`) that replaces the target once every chunk
        is in. Intra-run schema drift between chunks is unioned — new columns
        are added, missing columns fill with NULL — matching what one
        whole-run DataFrame gave for free. Returns total rows written."""

    @abstractmethod
    def delete_rows(self, table: str, *, key_col: str, keys: list[str]) -> int:
        """Delete rows from `table` where `key_col` is in `keys`. Returns the
        number of rows removed. A no-op (returns 0) if the table does not exist."""

    @abstractmethod
    def delete_rows_and_state(
        self,
        table: str,
        *,
        key_col: str,
        keys: Sequence[Any],
        state_scope: StateScope,
        state_record_keys: Sequence[str] | None = None,
    ) -> int:
        """Atomically delete target rows and their scoped state when supported."""

    def delete_guarded_extraction_rows(
        self,
        table: str,
        *,
        keys: Sequence[str],
        state_scope: StateScope,
        expected_state: Mapping[str, StateValue],
    ) -> int:
        """Delete only while the target and scoped state match the reviewed baseline.

        Implementations must compare and delete within the same transaction,
        and refuse when they cannot provide the guarantee.
        """
        raise AdapterCapabilityError(
            f"Warehouse adapter '{self.adapter_type()}' cannot atomically guard extraction deletion"
        )


    @abstractmethod
    def replace_children(
        self,
        table: str,
        *,
        parent_key: str,
        parent_ids: Sequence[str],
        child_key: str,
        new_rows: pl.DataFrame,
        state_scope: StateScope,
        state_records: Sequence[StateRecord],
        on_schema_change: str = "fail",
        options: BaseModel | None = None,
    ) -> int:
        """Atomically replace children for `parent_ids` and advance state.

        Within a single warehouse transaction: deletes rows in `table` where
        `parent_key` is in `parent_ids`, upserts `new_rows` by `child_key`,
        and upserts `state_records`. Returns the number of rows written."""

    @abstractmethod
    def drop_table(self, table: str) -> None: ...

    # ─── querying ─────────────────────────────────────────────────────────

    @contextmanager
    def table_snapshot(
        self,
        table: str,
        *,
        columns: Sequence[str] | None = None,
        batch_size: int = 10_000,
        predicate: ReadPredicate | Sequence[ReadPredicate] | None = None,
        key_column: str | None = None,
        order_by: Sequence[str] | None = None,
    ) -> Iterator[TableReadSnapshot]:
        """Open a bounded, projected, immutable relation snapshot.

        Predicates are combined with logical AND. Ordering is unspecified
        unless `order_by` names columns, which needs the
        `ORDERED_TABULAR_READS` capability: rows then arrive ascending in that
        column order, NULLs first. The list must end in a column that is
        unique within the read: that makes the order total, so a rerun over the
        same relation yields the same sequence, and an adapter that validates a
        snapshot by re-reading it is not misled by ties it broke differently
        (issue #749). An ordered read gives up whatever the adapter does to
        resume or fan out an unordered one.

        With `key_column`, the snapshot refuses a key domain containing NULLs
        or duplicates before yielding its first batch. This is a contract, not
        an implementation detail: a private-generation search publish appends
        rows without a keyed merge (#474), so uniqueness has to be established
        here. An adapter that cannot check it must not accept `key_column`.
        """
        self.require_capability(
            WarehouseCapability.STREAMING_TABULAR_READS,
            operation="streaming materialized table reads",
        )
        if predicate is None:
            predicates: tuple[ReadPredicate, ...] = ()
        elif isinstance(predicate, ReadPredicate):
            predicates = (predicate,)
        else:
            predicates = tuple(predicate)
        request = TableReadRequest(
            table=table,
            columns=tuple(columns) if columns is not None else None,
            batch_size=batch_size,
            predicates=predicates,
            key_column=key_column,
            order_by=tuple(order_by) if order_by is not None else (),
        )
        if request.order_by:
            self.require_capability(
                WarehouseCapability.ORDERED_TABULAR_READS,
                operation="ordered table reads",
            )
        if request.predicates:
            self.require_capability(
                WarehouseCapability.TABULAR_PREDICATE_PUSHDOWN,
                operation="typed table predicate pushdown",
            )
        snapshot = self._open_table_snapshot(request)
        try:
            yield snapshot
            if snapshot.exhausted:
                snapshot.validate_unchanged()
        except BaseException as error:
            try:
                snapshot.close()
            except BaseException:
                error.add_note(
                    "Failed to close table read snapshot after operation failure"
                )
            raise
        else:
            snapshot.close()

    def _open_table_snapshot(self, request: TableReadRequest) -> TableReadSnapshot:
        self.require_capability(
            WarehouseCapability.STREAMING_TABULAR_READS,
            operation="streaming materialized table reads",
        )
        raise AdapterCapabilityError(
            f"Warehouse adapter '{self.adapter_type()}' does not implement "
            "streaming materialized table reads"
        )

    def read_table(self, table: str, *, limit: int | None = None) -> pl.DataFrame:
        """Read a materialized relation without exposing SQL to core callers.

        SQL adapters inherit this implementation. A future non-SQL tabular
        warehouse can override it while retaining the same core contract.
        """
        self.require_capability(
            WarehouseCapability.TABULAR_READS,
            operation="reading materialized tables",
        )
        if limit is not None and limit < 0:
            raise AdapterError("Table read limit must be non-negative")
        suffix = f" LIMIT {limit}" if limit is not None else ""
        return self.query_df(f"SELECT * FROM {self.table_ref(table)}{suffix}")

    def read_table_schema(self, table: str) -> pl.DataFrame:
        """A zero-row frame carrying `table`'s columns and dtypes *as they are*.

        Named apart from `read_table(table, limit=0)` because the answer
        decides a contract rather than speeding one up. Callers ask which
        columns exist, and an embed model's entire output schema is this
        frame's schema plus its generated fields -- so an answer describing
        the table as it used to be is not a stale optimization, it is a wrong
        decision taken silently. BigQuery served exactly that from its query
        cache: an embed published without a column its upstream had gained,
        reported success, and recorded itself caught up (issue #653).

        SQL adapters inherit this. An adapter whose reads may be answered
        from a cache of any kind must override it with one that cannot be.
        """
        return self.read_table(table, limit=0)

    def read_table_sample(
        self, table: str, *, columns: Sequence[str], limit: int
    ) -> pl.DataFrame:
        """At most `limit` rows of `table`, with only `columns`, in no set order.

        The read `stel ui --previews` shows on a model page (issue #1036,
        ADR-0086). Projected in the query rather than after it, so a column
        the caller withholds never leaves the warehouse; `limit` bounds the
        query itself. One SELECT, no state, no DDL. SQL adapters inherit this;
        an adapter without tabular reads refuses it by capability.
        """
        self.require_capability(
            WarehouseCapability.TABULAR_READS,
            operation="sampling materialized table rows",
        )
        if not columns:
            raise AdapterError("Table sample needs at least one column")
        if len(columns) != len(set(columns)):
            raise AdapterError("Table sample columns contain duplicate names")
        if not 1 <= limit <= 1000:
            raise AdapterError("Table sample limit must be between 1 and 1000")
        projection = ", ".join(self.quote_ident(column) for column in columns)
        return self.query_df(
            f"SELECT {projection} FROM {self.table_ref(table)} LIMIT {int(limit)}"
        )

    def relation_ref(self, qualified: str) -> str:
        """Validated, quoted reference for a relation outside stel's schema.

        Warehouse-table sources (issue #322) name relations that live wherever
        an upstream loader put them — `economics_raw.reddit_comments_raw`, not
        stel's own schema — so this is the one place a cross-schema name from
        project YAML becomes SQL. Parts are re-validated here (defense in
        depth with config-load validation) and quoted per dialect. A one-part
        name addresses the **active target schema**, not the connection's
        default — otherwise `warehouse://events` would resolve somewhere the
        profile never pointed at (Codex review, #330).
        """
        from ..config.source import validate_relation_name

        validate_relation_name(qualified)
        parts = qualified.split(".")
        if len(parts) == 1:
            return self.table_ref(parts[0])
        return ".".join(self.quote_ident(part) for part in parts)

    def _guard_relation_read(self, qualified: str, error: Exception) -> AdapterError:
        # Native driver exceptions (DuckDB CatalogException, BigQuery client
        # errors) carry SQL text and engine diagnostics that must not reach
        # users as a raw traceback; the class name locates the failure without
        # replaying the engine's message (Codex review, #330).
        return AdapterError(
            f"cannot read relation '{qualified}' ({type(error).__name__}); "
            "check that the relation exists and the target's credentials can "
            "read it"
        )

    def read_relation(
        self, qualified: str, *, limit: int | None = None
    ) -> pl.DataFrame:
        """Read a relation by qualified name, wherever it lives (issue #322).

        `limit` bounds the query itself, not just the frame: warehouse-table
        sources pass their row cap here so an oversized relation is refused
        after transferring cap+1 rows, not after materializing all of them.
        """
        self.require_capability(
            WarehouseCapability.TABULAR_READS,
            operation="reading warehouse source relations",
        )
        if limit is not None and limit < 0:
            raise AdapterError("Relation read limit must be non-negative")
        suffix = f" LIMIT {limit}" if limit is not None else ""
        # Validation runs outside the guard: its errors are stel's own safe
        # messages and must reach the user verbatim, not be sanitized away.
        ref = self.relation_ref(qualified)
        try:
            return self.query_df(f"SELECT * FROM {ref}{suffix}")
        except AdapterError:
            raise
        except Exception as error:
            raise self._guard_relation_read(qualified, error) from error

    def relation_row_count(self, qualified: str) -> int:
        """Row count of a qualified relation, for source freshness scans."""
        self.require_capability(
            WarehouseCapability.TABULAR_READS,
            operation="counting warehouse source relation rows",
        )
        ref = self.relation_ref(qualified)
        try:
            value = self.scalar(f"SELECT COUNT(*) FROM {ref}")
        except AdapterError:
            raise
        except Exception as error:
            raise self._guard_relation_read(qualified, error) from error
        return int(value or 0)

    def append_rows(self, table: str, df: pl.DataFrame) -> int:
        """Append `df` to `table`, creating the relation on first write.

        The primitive behind stel's append-only logs (issues #306, #329): a
        run log and an MCP query log are histories, never rewritten, so they
        need adding-without-replacing rather than the upsert
        `materialize_incremental` provides. Creating on first write keeps the
        logs opt-in with no separate provisioning step.

        Adapters implement this natively; there is no portable SQL fallback,
        because the create-or-insert split and its concurrency behavior are
        dialect-specific.
        """
        raise AdapterCapabilityError(
            f"Warehouse adapter '{self.adapter_type()}' does not implement "
            "append_rows, so append-only logs cannot be written to it"
        )

    def row_count(self, table: str) -> int:
        """Return the relation row count through a typed core operation."""
        self.require_capability(
            WarehouseCapability.TABULAR_READS,
            operation="counting materialized table rows",
        )
        value = self.scalar(f"SELECT COUNT(*) FROM {self.table_ref(table)}")
        return int(value or 0)

    def execute(self, sql: str, params: list[Any] | None = None) -> Any:
        self.require_capability(
            WarehouseCapability.SQL_QUERIES,
            operation="executing SQL",
        )
        raise AdapterCapabilityError(
            f"Warehouse adapter '{self.adapter_type()}' does not implement execute"
        )

    def query_df(self, sql: str, params: list[Any] | None = None) -> pl.DataFrame:
        self.require_capability(
            WarehouseCapability.SQL_QUERIES,
            operation="querying SQL into a DataFrame",
        )
        raise AdapterCapabilityError(
            f"Warehouse adapter '{self.adapter_type()}' does not implement query_df"
        )

    def scalar(self, sql: str, params: list[Any] | None = None) -> Any:
        """First column of first row, or None."""
        self.require_capability(
            WarehouseCapability.SQL_QUERIES,
            operation="querying SQL scalar values",
        )
        raise AdapterCapabilityError(
            f"Warehouse adapter '{self.adapter_type()}' does not implement scalar"
        )

    def rows(
        self, sql: str, params: list[Any] | None = None
    ) -> list[tuple[Any, ...]]:
        self.require_capability(
            WarehouseCapability.SQL_QUERIES,
            operation="querying SQL rows",
        )
        raise AdapterCapabilityError(
            f"Warehouse adapter '{self.adapter_type()}' does not implement rows"
        )

    @abstractmethod
    def list_all_tables(self, schema: str | None = None) -> list[str]:
        """Every table in `schema` (default: the configured one), unfiltered.

        Internal tables included, which is what separates this from
        `list_tables`. Migration planning and the legacy-name guards need to
        see the objects the model namespace deliberately hides, and the guards
        must be able to look into a schema the adapter is not connected to —
        so an unknown or absent schema returns an empty list rather than
        raising.
        """

    def list_tables(self) -> list[str]:
        """Tables in the model namespace: everything stel does not own.

        A placed relation is listed only when it is in the schema the profile
        places it in. A copy left in the target's schema by an earlier profile
        is not it, and reporting it would make incremental state look satisfied
        by a table nothing writes to (issues #859, #941).
        """
        return sorted(
            name
            for schema in (self.schema, *self.placed_schemas())
            for name in self.list_all_tables(None if schema == self.schema else schema)
            if name not in INTERNAL_TABLE_NAMES
            and not name.startswith(INTERNAL_TABLE_PREFIXES)
            and self.schema_for(name) == schema
        )

    @abstractmethod
    def rename_table(self, old: str, new: str) -> None:
        """Rename a table within the configured schema, preserving its rows.

        Only `stel migrate` calls this. Adapters must make it atomic to the
        extent their engine allows: a half-renamed internal table is state
        that neither the old name nor the new one accounts for.
        """

    # ─── incremental state CRUD ───────────────────────────────────────────

    @abstractmethod
    def fetch_state(self, scope: StateScope) -> dict[str, StateValue]:
        """Return state values keyed by the stable record identity in `scope`."""

    @abstractmethod
    def upsert_state(
        self, scope: StateScope, records: Sequence[StateRecord]
    ) -> None: ...

    @abstractmethod
    def replace_state(
        self, scope: StateScope, records: Sequence[StateRecord]
    ) -> None:
        """Atomically replace the complete state snapshot for `scope`."""

    @abstractmethod
    def clear_state(self, scope: StateScope) -> None: ...

    @abstractmethod
    def delete_state(self, scope: StateScope, record_keys: Sequence[str]) -> None:
        """Remove state rows for `record_keys` within exactly `scope`."""

    def table_column_names(self, table: str) -> frozenset[str] | None:
        """Lowercased column names of a stel-owned table, None if it is absent.

        Used to add a column to a persisted table that predates it: the
        serving tables are created with CREATE TABLE IF NOT EXISTS, which is
        silently a no-op against an existing table with an older schema.
        """
        columns = self._state_columns(table)
        if columns is None:
            return None
        return frozenset(str(name).lower() for name, _type, _nullable in columns)

    def _state_columns(
        self, table: str
    ) -> tuple[tuple[str, str, str], ...] | None:
        raise AdapterCapabilityError(
            f"Warehouse adapter '{self.adapter_type()}' cannot introspect "
            "table columns"
        )

    # ─── serving scope re-keying (issue #355) ─────────────────────────────

    def rekey_state_scope(self, old: StateScope, new: StateScope) -> int:
        """Move every state row from `old` to `new`, returning rows moved.

        Issue #355 re-keys the retrieval serving scope from the physical
        collection to the logical one, which changes `target_identity` for
        indexes published before that change. Their state is otherwise
        unreachable — and unreachable publication state means the next run
        treats a published index as new and re-embeds it.

        Refuses rather than merges when `new` already holds rows: a collision
        means two distinct publications resolved to one identity, and picking
        a winner here would silently discard one of them. Idempotent — a
        second call finds nothing under `old` and reports zero.
        """
        if old.model_name != new.model_name or old.stage != new.stage:
            raise AdapterError(
                "State scope re-keying may only change target_identity"
            )
        if old.target_identity == new.target_identity:
            return 0
        table = f"{self.schema_ref}.{self.quote_ident(STATE_TABLE)}"

        def _count(scope: StateScope) -> int:
            # The state table spells StateScope.stage as `state_scope`.
            found = self.rows(
                f"""
                SELECT COUNT(*) FROM {table}
                WHERE model_name = ? AND state_scope = ? AND target_identity = ?
                """,
                [scope.model_name, scope.stage, scope.target_identity],
            )
            return int(found[0][0]) if found else 0

        # Source first. After a completed migration the destination holds the
        # moved rows and the source is empty, which is success, not a
        # collision — checking the destination first would make the second run
        # of an idempotent command fail.
        count = _count(old)
        if count == 0:
            return 0
        if _count(new) > 0:
            raise AdapterError(
                "Refusing to re-key state: the destination scope already holds "
                "rows. Resolve the collision before migrating."
            )
        self.execute(
            f"""
            UPDATE {table} SET target_identity = ?
            WHERE model_name = ? AND state_scope = ? AND target_identity = ?
            """,
            [
                new.target_identity,
                old.model_name,
                old.stage,
                old.target_identity,
            ],
        )
        return count

    # ─── code-version accounting (issue #529) ─────────────────────────────

    def state_code_version_counts(self, scope: StateScope) -> dict[str, int]:
        """Rows in `scope`, grouped by the code_version that published them.

        The read `stel plan` makes: comparing the keys against the model's
        current code_version says how many published rows the next run would
        reclassify as changed, without loading the scope. One aggregate query
        per model, so a corpus of millions of rows costs one round trip.
        Read-only; an absent state table means nothing has been published.
        """
        if self.table_column_names(STATE_TABLE) is None:
            return {}
        table = f"{self.schema_ref}.{self.quote_ident(STATE_TABLE)}"
        # The state table spells StateScope.stage as `state_scope`.
        found = self.rows(
            f"""
            SELECT code_version, COUNT(*) FROM {table}
            WHERE model_name = ? AND state_scope = ? AND target_identity = ?
            GROUP BY code_version
            """,
            [scope.model_name, scope.stage, scope.target_identity],
        )
        return {str(code_version): int(count) for code_version, count in found}

    # ─── code identity and adoption (issue #750) ──────────────────────────

    def record_code_identity(
        self, scope: StateScope, code_version: str, components: Mapping[str, str]
    ) -> None:
        """Remember which identity fields produced `code_version` for `scope`.

        Written after a clean run, so a later release that moves the version
        can be compared field by field. Replaces any earlier record for the
        same version: the fields are a pure function of it."""
        table = self._ensure_code_identity_table()
        key = [scope.model_name, scope.stage, scope.target_identity, code_version]
        self.execute(
            f"DELETE FROM {table} WHERE model_name = ? AND state_scope = ? "
            "AND target_identity = ? AND code_version = ?",
            key,
        )
        self.execute(
            f"INSERT INTO {table} (model_name, state_scope, target_identity, "
            "code_version, components, recorded_at) VALUES (?, ?, ?, ?, ?, ?)",
            [*key, json.dumps(dict(components), sort_keys=True), datetime.now(UTC)],
        )

    def _ensure_code_identity_table(self) -> str:
        table = f"{self.schema_ref}.{self.quote_ident(CODE_IDENTITY_TABLE)}"
        self.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {table} (
                model_name STRING NOT NULL,
                state_scope STRING NOT NULL,
                target_identity STRING NOT NULL,
                code_version STRING NOT NULL,
                components STRING NOT NULL,
                recorded_at TIMESTAMP NOT NULL
            )
            """
        )
        return table

    def record_consumed_ancestor(
        self, scope: StateScope, ancestor: str, code_version: str
    ) -> None:
        """Remember the code_version `ancestor` last ran under when `scope`
        last ran cleanly (issue #901).

        A `full` model keeps no state rows, so a descendant cannot see its
        code change in any row it holds; the change shows only as a difference
        between the version the ancestor last ran under and the one the
        descendant last consumed. Kept in the identity table under a
        `consumed:<ancestor>` state_scope, which no real scope can carry, so a
        record never collides with `read_code_identity`. Replaces the earlier
        record for the same ancestor."""
        table = self._ensure_code_identity_table()
        key = [scope.model_name, f"{CONSUMED_SCOPE_PREFIX}{ancestor}", scope.target_identity]
        self.execute(
            f"DELETE FROM {table} WHERE model_name = ? AND state_scope = ? "
            "AND target_identity = ?",
            key,
        )
        self.execute(
            f"INSERT INTO {table} (model_name, state_scope, target_identity, "
            "code_version, components, recorded_at) VALUES (?, ?, ?, ?, ?, ?)",
            [*key, code_version, "{}", datetime.now(UTC)],
        )

    def read_consumed_ancestors(self, scope: StateScope) -> dict[str, str]:
        """Each ancestor `scope` has a consumed record for, with the
        code_version it last ran under at that point. Empty when none was
        recorded: a first run, or one before stel kept the record."""
        if self.table_column_names(CODE_IDENTITY_TABLE) is None:
            return {}
        table = f"{self.schema_ref}.{self.quote_ident(CODE_IDENTITY_TABLE)}"
        found = self.rows(
            f"SELECT state_scope, code_version FROM {table} "
            "WHERE model_name = ? AND target_identity = ? AND state_scope LIKE ?",
            [scope.model_name, scope.target_identity, f"{CONSUMED_SCOPE_PREFIX}%"],
        )
        return {str(stage)[len(CONSUMED_SCOPE_PREFIX) :]: str(version) for stage, version in found}

    def read_code_identity(
        self, scope: StateScope, code_versions: Sequence[str]
    ) -> dict[str, dict[str, str]]:
        """The recorded identity fields for each of `code_versions` that has
        a record; a version published before records were kept is absent."""
        if not code_versions or self.table_column_names(CODE_IDENTITY_TABLE) is None:
            return {}
        table = f"{self.schema_ref}.{self.quote_ident(CODE_IDENTITY_TABLE)}"
        found = self.rows(
            f"SELECT code_version, components FROM {table} "
            "WHERE model_name = ? AND state_scope = ? AND target_identity = ?",
            [scope.model_name, scope.stage, scope.target_identity],
        )
        wanted = set(code_versions)
        return {
            str(version): {str(k): str(v) for k, v in json.loads(str(raw)).items()}
            for version, raw in found
            if str(version) in wanted
        }

    def latest_code_identity(
        self, scope: StateScope
    ) -> tuple[str, dict[str, str]] | None:
        """The code_version most recently recorded for `scope`, with its fields.

        A `full` model keeps no state rows, so this record is the only place
        its previous code_version survives (issue #840). None when nothing was
        ever recorded: a first run, or a model last run before stel kept the
        record."""
        if self.table_column_names(CODE_IDENTITY_TABLE) is None:
            return None
        table = f"{self.schema_ref}.{self.quote_ident(CODE_IDENTITY_TABLE)}"
        found = self.rows(
            f"SELECT code_version, components FROM {table} "
            "WHERE model_name = ? AND state_scope = ? AND target_identity = ? "
            "ORDER BY recorded_at DESC LIMIT 1",
            [scope.model_name, scope.stage, scope.target_identity],
        )
        if not found:
            return None
        version, raw = found[0]
        return str(version), {str(k): str(v) for k, v in json.loads(str(raw)).items()}

    def adopt_code_version(
        self,
        scope: StateScope,
        new_code_version: str,
        components: Mapping[str, str],
        *,
        adopted_by: str,
    ) -> dict[str, int]:
        """Restamp every published row in `scope` to `new_code_version`.

        Touches `stel_state` only: no model table, no provider, no input is
        read. Returns the row count adopted from each old version (a scope
        already at the new version adopts nothing). Writes the restamp, then
        one `stel_adoption_log` row per old version; a failure on the log
        write raises after the restamp has landed, and says so."""
        counts = self.state_code_version_counts(scope)
        moving = {v: n for v, n in counts.items() if v != new_code_version}
        if not moving:
            return {}
        state = f"{self.schema_ref}.{self.quote_ident(STATE_TABLE)}"
        self.execute(
            f"UPDATE {state} SET code_version = ? WHERE model_name = ? "
            "AND state_scope = ? AND target_identity = ? AND code_version <> ?",
            [
                new_code_version,
                scope.model_name,
                scope.stage,
                scope.target_identity,
                new_code_version,
            ],
        )
        try:
            self.record_code_identity(scope, new_code_version, components)
            log_table = f"{self.schema_ref}.{self.quote_ident(ADOPTION_LOG_TABLE)}"
            self.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {log_table} (
                    model_name STRING NOT NULL,
                    state_scope STRING NOT NULL,
                    target_identity STRING NOT NULL,
                    old_code_version STRING NOT NULL,
                    new_code_version STRING NOT NULL,
                    rows_adopted BIGINT NOT NULL,
                    adopted_by STRING NOT NULL,
                    adopted_at TIMESTAMP NOT NULL
                )
                """
            )
            adopted_at = datetime.now(UTC)
            for old_version, rows in moving.items():
                self.execute(
                    f"INSERT INTO {log_table} VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        scope.model_name,
                        scope.stage,
                        scope.target_identity,
                        old_version,
                        new_code_version,
                        rows,
                        adopted_by,
                        adopted_at,
                    ],
                )
        except AdapterError as error:
            raise AdapterError(
                f"The rows of '{scope.model_name}' were restamped to "
                f"{new_code_version}, but recording the adoption failed: {error}"
            ) from error
        return moving

    # ─── pending upstream rows (issue #751) ───────────────────────────────

    def cast_to_text(self, expression: str) -> str:
        """`expression` as the text type state keys are stored in."""
        return f"CAST({expression} AS VARCHAR)"

    def is_nan_sql(self, expression: str) -> str:
        """A boolean SQL expression that is true when the numeric `expression`
        is NaN. NaN is not ordered the same way on every warehouse, so a bound
        comparison cannot be trusted to classify it."""
        return f"isnan({expression})"

    def estimate_query_bytes(self, sql: str, params: list[Any]) -> int | None:
        """Bytes `sql` would bill, or None where the warehouse does not bill by
        bytes scanned. Reads nothing."""
        del sql, params
        return None

    def _pending_upstream_sql(
        self, request: PendingUpstreamRequest, *, state_exists: bool
    ) -> tuple[str, str, list[Any]]:
        """The new-rows and deleted-rows statements and their shared parameters.

        Key, partition and cluster columns only: neither statement names a wide
        column, so a columnar warehouse bills those columns and nothing else."""
        upstream = self.table_ref(request.upstream)
        state = f"{self.schema_ref}.{self.quote_ident(STATE_TABLE)}"
        key = self.quote_ident(request.key_column)
        partition = (
            self.quote_ident(request.partition_column)
            if request.partition_column is not None
            else None
        )
        cluster = (
            self.quote_ident(request.cluster_column)
            if request.cluster_column is not None
            else None
        )
        # Distinct keys, not rows: a key repeated upstream is one record to
        # the runners. A NULL key never matches a state row, so it is left
        # out rather than reported as pending forever.
        select = [
            f"COUNT(DISTINCT up.{key})",
            f"MIN(up.{partition})" if partition else "NULL",
            f"MAX(up.{partition})" if partition else "NULL",
            f"COUNT(DISTINCT up.{cluster})" if cluster else "NULL",
        ]
        in_state = (
            f"SELECT 1 FROM {state} AS st WHERE st.model_name = ? "
            "AND st.state_scope = ? AND st.target_identity = ? "
        )
        new_sql = (
            f"SELECT {', '.join(select)} FROM {upstream} AS up "
            f"WHERE up.{key} IS NOT NULL AND NOT EXISTS ({in_state}"
            f"AND st.record_key = {self.cast_to_text(f'up.{key}')})"
        )
        deleted_sql = (
            f"SELECT COUNT(*) FROM {state} AS st WHERE st.model_name = ? "
            "AND st.state_scope = ? AND st.target_identity = ? "
            f"AND NOT EXISTS (SELECT 1 FROM {upstream} AS up "
            f"WHERE {self.cast_to_text(f'up.{key}')} = st.record_key)"
        )
        if not state_exists:
            # Nothing has been published, so every upstream row is new.
            all_sql = (
                f"SELECT {', '.join(select)} FROM {upstream} AS up "
                f"WHERE up.{key} IS NOT NULL"
            )
            return all_sql, "SELECT 0", []
        scope = request.scope
        return (
            new_sql,
            deleted_sql,
            [scope.model_name, scope.stage, scope.target_identity],
        )

    def pending_upstream(
        self, request: PendingUpstreamRequest, *, dry_run: bool
    ) -> PendingUpstreamSummary:
        """Count the upstream rows the model's state has never seen.

        Read-only, and it reads the key, partition and cluster columns plus
        stel's own state table. With `dry_run` it runs nothing and returns only
        the byte estimate (zeros elsewhere). An absent state table means
        nothing has been published, so every upstream row is new."""
        self.require_capability(
            WarehouseCapability.SQL_QUERIES, operation="pending upstream rows"
        )
        new_sql, deleted_sql, params = self._pending_upstream_sql(
            request, state_exists=self.table_column_names(STATE_TABLE) is not None
        )
        estimates = [
            self.estimate_query_bytes(new_sql, params),
            self.estimate_query_bytes(deleted_sql, params),
        ]
        known = [value for value in estimates if value is not None]
        estimated = sum(known) if known else None
        if dry_run:
            return PendingUpstreamSummary(0, None, None, None, 0, estimated)
        found = self.rows(new_sql, params)[0]
        deleted = self.rows(deleted_sql, params)[0][0]
        return PendingUpstreamSummary(
            new_rows=int(found[0]),
            partition_min=found[1],
            partition_max=found[2],
            cluster_distinct=None if found[3] is None else int(found[3]),
            deleted_rows=int(deleted),
            estimated_bytes=estimated,
        )

    def state_generation(self, scope: StateScope) -> StateGeneration | None:
        """`scope`'s row count and most recent `last_run_at`, or None when it
        has never published a row.

        The cheap signal a sync watermark (issue #611) compares against: a row
        count and a max timestamp, together, only change when that model's
        published state really did -- never on a run that scanned and found
        nothing to do. One aggregate query, the same shape as
        `state_code_version_counts`. See `StateGeneration` for why it takes
        both fields rather than either alone.
        """
        if self.table_column_names(STATE_TABLE) is None:
            return None
        table = f"{self.schema_ref}.{self.quote_ident(STATE_TABLE)}"
        found = self.rows(
            f"""
            SELECT COUNT(*), MAX(last_run_at) FROM {table}
            WHERE model_name = ? AND state_scope = ? AND target_identity = ?
            """,
            [scope.model_name, scope.stage, scope.target_identity],
        )
        rows, last_run_at = found[0]
        if not rows:
            return None
        return StateGeneration(
            rows=int(rows), last_run_at=cast(str, _isoformat_or_none(last_run_at))
        )

    def table_content_fingerprint(self, table: str) -> TableContentFingerprint | None:
        """`table`'s entire current content, cheaply but authoritatively
        (issue #611): None when the table does not exist. See
        `TableContentFingerprint` for what this is for and what it costs.
        """
        return None

    def read_sync_watermark(
        self, child: StateScope, parent: StateScope
    ) -> SyncWatermark | None:
        """The parent generation `child` last successfully synced to (issue
        #611), or None.

        None means either "never recorded" -- an adapter that does not
        override this, or a child with no successful run since this mechanism
        shipped -- and either way the safe reading is the same: do the real
        scan. Unlike `append_rows`-backed logs, there is no `enabled:` flag an
        operator turns on and expects to work: this purely optimizes an
        existing, always-correct scan, so an adapter that cannot support it
        simply never gets the skip, with no error and no configuration.
        """
        return None

    def write_sync_watermark(
        self, child: StateScope, parent: StateScope, synced_parent_generation: SyncWatermark
    ) -> None:
        """Record that `child`'s last successful run was caught up with
        `parent` as of `synced_parent_generation` (issue #611).

        Losing this write costs a missed optimization on the next run, never
        correctness -- the skip's read side requires an exact match, and an
        absent or stale watermark always resolves to "scan for real". That
        makes the default no-op body here a legitimate, permanent answer for
        an adapter that chooses not to implement this, not a placeholder.
        """
        return None

    def list_state_scopes(self) -> list[StateScopeSummary]:
        """Every state scope the warehouse holds, with its size and activity.

        The read `stel ls --orphans` makes to find state no model in the
        project claims any more (issue #531): a renamed model or a dropped
        `for_each` variant leaves its scope behind with nothing pointing at
        it. One aggregate query; read-only; an absent state table is an empty
        warehouse, not an error.
        """
        if self.table_column_names(STATE_TABLE) is None:
            return []
        table = f"{self.schema_ref}.{self.quote_ident(STATE_TABLE)}"
        # The state table spells StateScope.stage as `state_scope`.
        found = self.rows(
            f"""
            SELECT model_name, state_scope, target_identity,
                   COUNT(*), COUNT(DISTINCT code_version), MAX(last_run_at)
            FROM {table}
            GROUP BY model_name, state_scope, target_identity
            ORDER BY model_name, state_scope, target_identity
            """
        )
        return [
            StateScopeSummary(
                scope=StateScope(str(model_name), str(stage), str(target_identity)),
                rows=int(rows),
                code_versions=int(versions),
                last_run_at=_isoformat_or_none(last_run_at),
            )
            for model_name, stage, target_identity, rows, versions, last_run_at in found
        ]

    # ─── paged state reconciliation (issue #153) ──────────────────────────

    def fetch_state_subset(
        self, scope: StateScope, record_keys: Sequence[str]
    ) -> dict[str, StateValue]:
        """Return state values for exactly `record_keys` within `scope`.

        Bounded point lookups for one publication batch; memory residency is
        proportional to `record_keys`, never to the total scope size."""
        self.require_capability(
            WarehouseCapability.PAGED_STATE_RECONCILIATION,
            operation="bounded state key lookups",
        )
        validate_state_keys(record_keys)
        if len(record_keys) > _MAX_STATE_SUBSET_KEYS:
            raise AdapterError(
                f"State subset lookups are bounded to {_MAX_STATE_SUBSET_KEYS} keys"
            )
        if not record_keys:
            return {}
        return self._fetch_state_subset(scope, record_keys)

    def _fetch_state_subset(
        self, scope: StateScope, record_keys: Sequence[str]
    ) -> dict[str, StateValue]:
        raise AdapterCapabilityError(
            f"Warehouse adapter '{self.adapter_type()}' does not implement "
            "bounded state key lookups"
        )

    @contextmanager
    def state_page_reader(
        self,
        scope: StateScope,
        *,
        page_size: int,
        absent_from: StateAbsenceProbe | StateScopeAbsenceProbe | None = None,
    ) -> Iterator[StatePageReader]:
        """Open ordered, snapshot-consistent paged iteration over `scope`.

        Records stream in strict ascending `record_key` order across pages.
        All pages observe one immutable snapshot of the state scope (and of
        the `absent_from` relation when given), so interleaved mutations —
        including the caller's own deletions — cannot skip or repeat records.
        A snapshot that cannot be maintained fails the read; it never
        degrades silently."""
        self.require_capability(
            WarehouseCapability.PAGED_STATE_RECONCILIATION,
            operation="ordered paged state reads",
        )
        request = StatePageRequest(
            scope=scope, page_size=page_size, absent_from=absent_from
        )
        reader = self._open_state_page_reader(request)
        try:
            yield reader
        finally:
            reader.close()

    def _open_state_page_reader(self, request: StatePageRequest) -> StatePageReader:
        raise AdapterCapabilityError(
            f"Warehouse adapter '{self.adapter_type()}' does not implement "
            "ordered paged state reads"
        )

    def replace_state_scope(
        self,
        scope: StateScope,
        record_batches: Iterable[Sequence[StateRecord]],
        *,
        fence: StateScopeFence | None = None,
    ) -> int:
        """Atomically replace every state row in `scope` with the streamed
        batches, returning rows written.

        Input is bounded: batches are validated and written incrementally,
        never held together in memory. The replacement commits atomically —
        on any failure (including cross-batch duplicate keys, detected
        warehouse-side) the prior scope state is fully retained. With a
        `fence`, the replacement succeeds only while the serving ledger row
        for this scope still carries the fenced publication claim; a
        reassigned claim raises StaleStateFenceError without mutating
        state."""
        self.require_capability(
            WarehouseCapability.ATOMIC_STATE_SCOPE_REPLACE,
            operation="atomic state scope replacement",
        )
        return self._replace_state_scope(
            scope, _validated_state_batches(record_batches), fence
        )

    def _replace_state_scope(
        self,
        scope: StateScope,
        record_batches: Iterator[Sequence[StateRecord]],
        fence: StateScopeFence | None,
    ) -> int:
        raise AdapterCapabilityError(
            f"Warehouse adapter '{self.adapter_type()}' does not implement "
            "atomic state scope replacement"
        )


def _isoformat_or_none(value: Any) -> str | None:
    """Timestamps come back as datetime on DuckDB and BigQuery alike, but the
    listing is a report, so a string is what it carries."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _validated_state_batches(
    record_batches: Iterable[Sequence[StateRecord]],
) -> Iterator[Sequence[StateRecord]]:
    for batch in record_batches:
        validate_state_records(batch)
        if batch:
            yield batch
