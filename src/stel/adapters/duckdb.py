from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import blake2b
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

import duckdb
from pydantic import BaseModel, Field, model_validator

from ..config.profile import WarehouseConfig
from ..credentials import CredentialReference
from ..duckdb_lock import held_by_another_process
from ..hashing import canonical_fingerprint
from ..logging_setup import REPORTER_ECHO_EXTRA
from ..memory import container_memory_limit_bytes
from ..progress import get_reporter
from ..sql_models import build_key_check_sql
from .base import (
    SERVING_LEDGER_TABLE,
    STAGING_TABLE_PREFIX,
    AdapterError,
    ReadPredicate,
    ReadPredicateOperator,
    SchemaChangePlan,
    SqlMaterializationResult,
    SqlRelationColumn,
    SqlRelationSchema,
    StaleStateFenceError,
    StateAbsenceProbe,
    StateGeneration,
    StatePage,
    StatePageReader,
    StatePageRecord,
    StatePageRequest,
    StateRecord,
    StateScope,
    StateScopeAbsenceProbe,
    StateScopeFence,
    StateValue,
    SyncWatermark,
    TableContentFingerprint,
    TableReadRequest,
    TableReadSnapshot,
    TableSnapshotGenerationChangedError,
    TypeDrift,
    WarehouseAdapter,
    WarehouseCapability,
    change_predicate,
    decode_state_cursor,
    encode_state_cursor,
    find_type_drift,
    plan_schema_change,
    sanitized_adapter_cause,
    staging_table_name,
    unchanged_predicate,
    validate_incremental_keys,
    validate_state_keys,
    validate_state_records,
    validate_update_when_changed_columns,
)
from .base import STATE_TABLE as _STATE_TABLE
from .base import SYNC_WATERMARK_TABLE as _SYNC_WATERMARK_TABLE
from .data_version import DATA_VERSION_TABLE
from .errors import CodedAdapterError, RelationMissingError, WarehouseBusyError
from .registry import register

if TYPE_CHECKING:
    import polars as pl
    import pyarrow as pa

log = logging.getLogger(__name__)


_WAREHOUSE_LOCKED = (
    "The DuckDB warehouse file is already open in another process "
    "(code=duckdb_warehouse_locked). DuckDB lets one process write to a file at a "
    "time, and `stel mcp serve` keeps the file open when a search index is stored in "
    "it. Stop the process that has it open (an MCP server, another stel command or a "
    "DuckDB client), then run this command again."
)
_WAREHOUSE_NOT_OPENED = (
    "The DuckDB warehouse file could not be opened (code=duckdb_connect_failed). "
    "Check that the warehouse `path` in the profile names a DuckDB database file, "
    "that this user can read and write it, and that the installed duckdb version "
    "is not older than the one that wrote it."
)


def _connect_file(path: Path) -> duckdb.DuckDBPyConnection:
    """Open a database file, or say why not without DuckDB's own words (#996).

    DuckDB's message carries the file's path and, for a held file, the holder's
    executable, pid and user, so only the failure's class is kept. The error is
    raised outside the handler because `from` alone would leave the native
    exception reachable as `__context__`.
    """
    try:
        return duckdb.connect(str(path))
    except duckdb.Error as error:
        locked = isinstance(error, duckdb.IOException) and held_by_another_process(
            str(error), path
        )
        cause = sanitized_adapter_cause(error)
    if locked:
        raise WarehouseBusyError(
            _WAREHOUSE_LOCKED,
            code="duckdb_warehouse_locked",
            action=(
                "Stop the process that has the warehouse file open, or wait for it to "
                "finish, then run the same command again."
            ),
        ) from cause
    raise CodedAdapterError(_WAREHOUSE_NOT_OPENED, code="duckdb_connect_failed") from cause


_MOTHERDUCK_NOT_CONNECTED = (
    "Could not connect to MotherDuck (code=motherduck_connect_failed). Check that "
    "the MotherDuck token is set and still valid (the profile's `token`, or "
    "MotherDuck's own token variable when the profile names none), that the "
    "database in the warehouse `path` exists in that account, and that this "
    "machine can reach MotherDuck over the network."
)


def _connect_motherduck(config: DuckDBWarehouseConfig) -> duckdb.DuckDBPyConnection:
    """Open a MotherDuck connection, or say why not without DuckDB's words (#1005).

    The token, when configured, is revealed only here, into the native
    connection config, and never logged or serialized. Without it, DuckDB reads
    MotherDuck's own token environment variable. The native message can carry
    the database name, account detail or authentication text, so only the
    failure's class is kept. The error is raised outside the handler because
    `from` alone would leave the native exception reachable as `__context__`.
    """
    # A missing credential raises its own error before the handler is entered.
    connect_config: dict[str, str | bool | int | float | list[str]] | None = None
    if config.token is not None:
        connect_config = {"motherduck_token": config.token.resolve().reveal()}
    try:
        if connect_config is not None:
            return duckdb.connect(str(config.path), config=connect_config)
        return duckdb.connect(str(config.path))
    except duckdb.Error as error:
        cause = sanitized_adapter_cause(error)
    raise CodedAdapterError(
        _MOTHERDUCK_NOT_CONNECTED, code="motherduck_connect_failed"
    ) from cause


_DUCKDB_INTEGER_TYPES = frozenset(
    {
        "TINYINT", "SMALLINT", "INTEGER", "INT", "BIGINT", "HUGEINT",
        "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT",
        "INT1", "INT2", "INT4", "INT8", "SHORT", "LONG", "SIGNED",
    }
)  # fmt: skip
_DUCKDB_FLOAT_TYPES = frozenset({"FLOAT", "DOUBLE", "REAL", "FLOAT4", "FLOAT8"})
_DUCKDB_STRING_TYPES = frozenset({"VARCHAR", "TEXT", "STRING", "CHAR", "BPCHAR"})
_DUCKDB_TIMESTAMP_TYPES = frozenset(
    {"TIMESTAMP", "DATETIME", "TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP_NS"}
)
_DUCKDB_TIMESTAMPTZ_TYPES = frozenset({"TIMESTAMPTZ", "TIMESTAMP WITH TIME ZONE"})


def _duckdb_type_family(type_name: str) -> str:
    """Collapse the spellings DuckDB treats as one type, so an alias or a
    precision variant is not reported as drift (issue #842). Parameterized
    names lose their parameters (`VARCHAR(10)`, `DECIMAL(18,3)`); nested types
    keep their full text, since a changed member is a real change."""
    name = " ".join(type_name.upper().split())
    base = name.split("(", 1)[0].strip()
    if base in _DUCKDB_INTEGER_TYPES:
        return "INTEGER"
    if base in _DUCKDB_FLOAT_TYPES:
        return "FLOAT"
    if base in _DUCKDB_STRING_TYPES:
        return "VARCHAR"
    if base in ("DECIMAL", "NUMERIC"):
        return "DECIMAL"
    if base in ("BOOLEAN", "BOOL", "LOGICAL"):
        return "BOOLEAN"
    if name in _DUCKDB_TIMESTAMP_TYPES:
        return "TIMESTAMP"
    if name in _DUCKDB_TIMESTAMPTZ_TYPES:
        return "TIMESTAMPTZ"
    return name


# Staged family -> target families that take it without losing information.
_DUCKDB_LOSSLESS_WIDENINGS: dict[str, frozenset[str]] = {
    "INTEGER": frozenset({"FLOAT", "DECIMAL"}),
    "DATE": frozenset({"TIMESTAMP"}),
}


def duckdb_types_compatible(staged_type: str, existing_type: str) -> bool:
    """True when inserting `staged_type` values into an `existing_type` column
    is the same type or a lossless widening (an integer batch into a float
    column, a date into a timestamp). Anything else (a float into an integer
    column, a timestamp into a date, an integer into a boolean) is a coercion
    DuckDB performs silently under `INSERT ... BY NAME`."""
    staged = _duckdb_type_family(staged_type)
    existing = _duckdb_type_family(existing_type)
    # DuckDB 2 types a column created from an all-null batch as NULL: no type
    # was ever chosen, so there is nothing to drift from (or to).
    if "NULL" in (staged, existing):
        return True
    return staged == existing or existing in _DUCKDB_LOSSLESS_WIDENINGS.get(
        staged, frozenset()
    )


_DUCKDB_TEXT_FALLBACK_SOURCES = frozenset(
    {"INTEGER", "FLOAT", "DECIMAL", "BOOLEAN", "DATE", "TIMESTAMP", "TIMESTAMPTZ"}
)


def _scalar_into_text(drift: TypeDrift) -> bool:
    """True when a batch column of a scalar type lands in a text column.

    A column created from an all-null batch is VARCHAR (issue #907), so the
    first real value of any scalar type must be able to fill it; the cast to
    text loses nothing. Not applied to the incremental key, whose comparison
    across two types matches differently than it was stored."""
    return (
        _duckdb_type_family(drift.existing_type) == "VARCHAR"
        and _duckdb_type_family(drift.staged_type) in _DUCKDB_TEXT_FALLBACK_SOURCES
    )


def _log_publication(
    operation: str, table_ref: str, rows: int, *, key: str | None = None
) -> None:
    """Safe per-publication telemetry, the DuckDB counterpart to the BigQuery
    one (issue #292). BigQuery has a job id to correlate against; DuckDB is
    in-process, so the useful facts are just which relation was written, how,
    and how many rows — enough to see a long incremental model making progress
    flush by flush. Never SQL text or row values.

    Marked as a reporter echo: the reporter renders its own `[publish]` line
    from the same call, so the log record is the copy for a run where nothing
    else is rendering."""
    message = (
        f"published {operation}: table={table_ref} rows={rows}"
        + (f" key={key}" if key else "")
    )
    log.info("%s", message, extra=REPORTER_ECHO_EXTRA)
    get_reporter().publication(message)

_STATE_V1_COLUMNS = (
    ("model_name", "VARCHAR", "NO"),
    ("document_id", "VARCHAR", "NO"),
    ("content_hash", "VARCHAR", "NO"),
    ("code_version", "VARCHAR", "NO"),
    ("last_run_at", "TIMESTAMP", "NO"),
)
_STATE_V2_COLUMNS = (
    ("model_name", "VARCHAR", "NO"),
    ("state_scope", "VARCHAR", "NO"),
    ("target_identity", "VARCHAR", "NO"),
    ("record_key", "VARCHAR", "NO"),
    ("input_fingerprint", "VARCHAR", "NO"),
    ("code_version", "VARCHAR", "NO"),
    ("last_run_at", "TIMESTAMP", "NO"),
)
_STATE_V1_KEY = ("model_name", "document_id")
_STATE_V2_KEY = ("model_name", "state_scope", "target_identity", "record_key")

# Every DuckDB session stel opens is pinned to UTC (issue #339). DuckDB
# otherwise defaults to the host's local zone and converts
# `TIMESTAMP WITH TIME ZONE` values into it on read, so what stel read back
# depended on where the developer sat.
_SESSION_TIME_ZONE = "UTC"

_READ_BINARY_OPERATORS = {
    ReadPredicateOperator.EQUAL: "=",
    ReadPredicateOperator.NOT_EQUAL: "!=",
    ReadPredicateOperator.LESS_THAN: "<",
    ReadPredicateOperator.LESS_THAN_OR_EQUAL: "<=",
    ReadPredicateOperator.GREATER_THAN: ">",
    ReadPredicateOperator.GREATER_THAN_OR_EQUAL: ">=",
}


def _duckdb_read_clauses(
    adapter: DuckDBAdapter, predicates: Sequence[ReadPredicate], *, qualifier: str
) -> tuple[list[str], list[Any]]:
    """The predicates as ANDable clauses and their bound parameters, in the
    order the placeholders appear. `qualifier` prefixes each column (`probe.`)
    where the clause sits beside another table's columns, so a partition column
    named like a state column cannot bind to the wrong one."""
    clauses: list[str] = []
    params: list[Any] = []
    for predicate in predicates:
        column = f"{qualifier}{adapter.quote_ident(predicate.column)}"
        if predicate.operator in _READ_BINARY_OPERATORS:
            clauses.append(f"{column} {_READ_BINARY_OPERATORS[predicate.operator]} ?")
            params.append(predicate.value)
        elif predicate.operator is ReadPredicateOperator.IN:
            clauses.append(f"{column} IN ?")
            params.append(list(cast(tuple[Any, ...], predicate.value)))
        elif predicate.operator is ReadPredicateOperator.NOT_IN:
            clauses.append(f"{column} NOT IN ?")
            params.append(list(cast(tuple[Any, ...], predicate.value)))
        elif predicate.operator is ReadPredicateOperator.IS_NULL:
            clauses.append(f"{column} IS NULL")
        else:
            assert predicate.operator is ReadPredicateOperator.IS_NOT_NULL
            clauses.append(f"{column} IS NOT NULL")
    return clauses, params


def _duckdb_read_predicates(
    adapter: DuckDBAdapter, predicates: Sequence[ReadPredicate]
) -> tuple[str, list[Any]]:
    clauses, params = _duckdb_read_clauses(adapter, predicates, qualifier="")
    return (" WHERE " + " AND ".join(clauses) if clauses else "", params)


def _duckdb_arrow_batches(
    reader: pa.RecordBatchReader,
    on_complete: Any,
) -> Iterator[pa.RecordBatch]:
    digest = _arrow_reader_digest(reader.schema)
    batch: pa.RecordBatch | None = None
    failure: AdapterError | None = None
    failure_cause: AdapterError | None = None
    try:
        for batch in reader:
            _update_arrow_digest(digest, batch)
            yield batch
            batch = None
        on_complete(digest.hexdigest())
    except Exception as error:
        batch = None
        failure = AdapterError("DuckDB table snapshot batch read failed")
        failure_cause = sanitized_adapter_cause(error)
    finally:
        reader.close()
    if failure is not None:
        assert failure_cause is not None
        raise failure from failure_cause


def _arrow_reader_digest(schema: pa.Schema) -> Any:
    digest = blake2b(digest_size=16)
    payload = schema.serialize().to_pybytes()
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)
    return digest


def _update_arrow_digest(digest: Any, batch: pa.RecordBatch) -> None:
    if not any(column.null_count for column in batch.columns):
        _update_digest_payload(digest, batch)
        return
    # Arrow leaves value bytes behind NULLs unspecified, and DuckDB 2 may
    # return different ones for the same logical row on a second read. Hash
    # such a column as its validity plus its non-null values, both built by
    # Arrow kernels: a round trip through Python objects would refuse valid
    # dates past year 9999 and nanosecond timestamps.
    import pyarrow as pa

    digest.update(b"\x01")
    for field, column in zip(batch.schema, batch.columns, strict=True):
        if column.null_count:
            digest.update(b"n")
            parts = [column.is_valid().cast(pa.int8()), column.drop_null()]
        else:
            digest.update(b"v")
            parts = [column]
        for part in parts:
            _update_digest_payload(
                digest, pa.RecordBatch.from_arrays([part], names=[field.name])
            )


def _update_digest_payload(digest: Any, batch: pa.RecordBatch) -> None:
    payload = batch.serialize().to_pybytes()
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)


_MEMORY_LIMIT_PATTERN = re.compile(
    r"^\d+(\.\d+)?\s*(B|K|KB|KIB|M|MB|MIB|G|GB|GIB|T|TB|TIB)$", re.IGNORECASE
)

# Fraction of a detected container ceiling handed to DuckDB. DuckDB's own
# default is 80% of physical RAM; this is deliberately lower because inside a
# container that same ceiling also has to hold the Python process — Polars
# frames, provider buffers, the flush window. stel's own peak is bounded by
# design (issues #401, #410), so the remainder is headroom rather than a budget.
_CGROUP_MEMORY_FRACTION = 0.75
# The smallest limit worth handing DuckDB. There is no engine floor — DuckDB
# accepts 16MiB — so this exists only to keep a pathological ceiling from
# producing a limit of zero after integer division.
#
# Deliberately *not* a threshold below which detection declines: an earlier
# revision skipped detection under ~683MiB on the theory that a tiny limit
# would only make DuckDB thrash. That inverted the fix for the containers that
# need it most — a 256MiB or 512MiB cgroup got no bound at all and kept the
# host-sized default, which is the OOM this exists to prevent. Slow beats
# killed, and the operator can still override.
_MIN_DETECTED_LIMIT_BYTES = 16 * 1024 * 1024


def _detected_memory_limit() -> str | None:
    """A DuckDB size string derived from the container ceiling, or None.

    Advisory only: an explicit `memory_limit:` in the profile always wins, and
    this never raises a limit DuckDB would otherwise have chosen — it only
    supplies one where DuckDB would otherwise size itself from host RAM.
    """
    # The reader itself is shared (`stel.memory`, issue #476); the 75%
    # budget below is what is DuckDB's own.
    ceiling = container_memory_limit_bytes()
    if ceiling is None:
        return None
    budget = max(int(ceiling * _CGROUP_MEMORY_FRACTION), _MIN_DETECTED_LIMIT_BYTES)
    # Never hand DuckDB more than the ceiling itself, however small that is.
    budget = min(budget, ceiling)
    return f"{budget // (1024 * 1024)}MiB"


class DuckDBWarehouseConfig(WarehouseConfig):
    """DuckDB warehouse config, local or MotherDuck.

    A `path:` of `md:<database>` targets MotherDuck — the managed deployment of
    the same DuckDB engine, not a separate adapter (#186). MotherDuck reuses the
    full DuckDB capability contract; only the connection differs. The `token:`
    is an operator-owned MotherDuck service token; like every credential it must
    be an exact `{{ env_var('NAME') }}` reference, is never serialized into
    manifests or dbt sources, and is revealed only at `duckdb.connect`. When
    omitted, MotherDuck falls back to its own `motherduck_token` env var.
    """

    type: Literal["duckdb"] = "duckdb"
    path: Path
    token: CredentialReference | None = Field(default=None, repr=False, exclude=True)
    # DuckDB sizes its buffer pool from *host* RAM, which is the wrong number
    # inside a container: the cgroup ceiling is invisible to it, so it will grow
    # past the limit the kernel actually kills at (issue #412). `memory_limit`
    # is a DuckDB size string ("4GB", "512MB"); the literal "none" opts out of
    # both this setting and the cgroup detection that would otherwise apply one.
    memory_limit: str | None = None
    # Where DuckDB spills once it hits that limit. Defaults to DuckDB's own
    # choice, which for a file-backed database is a directory beside the file.
    temp_directory: Path | None = None

    @classmethod
    def prepare_profile_input(cls, raw: Mapping[str, Any]) -> dict[str, Any]:
        prepared = dict(raw)
        value = prepared.get("token")
        if value is not None and not isinstance(value, CredentialReference):
            try:
                prepared["token"] = CredentialReference.from_env_var_expression(value)
            except (TypeError, ValueError):
                raise ValueError(
                    "`token` must be an exact {{ env_var('NAME') }} reference with "
                    "no default; move literal MotherDuck tokens to an environment "
                    "variable"
                ) from None
        return prepared

    @model_validator(mode="after")
    def _validate_memory_limit(self) -> DuckDBWarehouseConfig:
        """Reject a malformed size here rather than at connect.

        DuckDB's own rejection arrives from inside the native driver, partway
        into a run that has already resolved credentials — exactly the class of
        failure preflight validation exists to move earlier.
        """
        if self.memory_limit is None or self.memory_limit.strip().lower() == "none":
            return self
        if not _MEMORY_LIMIT_PATTERN.match(self.memory_limit.strip()):
            raise ValueError(
                f"`memory_limit` must be a DuckDB size string such as '4GB' or "
                f"'512MiB', or 'none' to leave DuckDB unbounded; got "
                f"{self.memory_limit!r}"
            )
        return self

    @model_validator(mode="after")
    def _token_requires_motherduck(self) -> DuckDBWarehouseConfig:
        if self.token is not None and not self.is_motherduck:
            raise ValueError(
                "`token` is only valid for a MotherDuck `path: md:<database>`; a "
                "local DuckDB file needs no token"
            )
        if self.is_motherduck:
            # storage_location() (the full path) is written into manifest.json
            # target blocks, so a credential smuggled into the URI query string
            # (md:db?motherduck_token=...) would leak despite the protected
            # `token` field. Reject credential-bearing parameters outright.
            raw = str(self.path)
            query = raw.split("?", 1)[1] if "?" in raw else ""
            for param in query.split("&"):
                name = param.split("=", 1)[0].strip().lower()
                if name and "token" in name:
                    raise ValueError(
                        "MotherDuck `path` must not carry credentials in its "
                        f"query string (found `{name}`); use the protected "
                        "`token:` field with an {{ env_var('NAME') }} reference"
                    )
        return self

    @property
    def is_motherduck(self) -> bool:
        return str(self.path).startswith("md:")

    def _motherduck_database(self) -> str:
        # `md:`, `md:my_db`, `md:my_db?param=x` -> the database name (or "" for
        # the account default).
        remainder = str(self.path)[len("md:") :]
        return remainder.split("?", 1)[0]

    def absolutize(self, project_dir: Path) -> DuckDBWarehouseConfig:
        # `temp_directory` resolves the same way `path` does. DuckDB creates it
        # lazily — only on an actual spill — so a CWD-relative reading would
        # not surface until a large run finally needed it, somewhere the
        # operator did not put it.
        updates: dict[str, Any] = {}
        if self.temp_directory is not None:
            updates["temp_directory"] = (project_dir / self.temp_directory).resolve()
        if self.is_motherduck:
            return self.model_copy(update=updates) if updates else self
        updates["path"] = (project_dir / self.path).resolve()
        return self.model_copy(update=updates)

    def storage_location(self) -> str:
        return str(self.path)

    def catalog_name(self) -> str:
        if self.is_motherduck:
            return self._motherduck_database() or "my_db"
        return self.path.stem

    def local_path(self) -> Path | None:
        return None if self.is_motherduck else self.path


@register
class DuckDBAdapter(WarehouseAdapter):
    """The reference implementation. Wraps a single DuckDB connection.

    DuckDB-specific wrinkle: the catalog name comes from the database
    filename's stem; if the schema and the catalog collide (both `stel`)
    we have to fully-qualify SQL references as `"catalog"."schema"`.
    """

    def __init__(self, config: WarehouseConfig, *, project_dir: Path | None = None) -> None:
        super().__init__(config, project_dir=project_dir)
        self._con: duckdb.DuckDBPyConnection | None = None
        self._catalog: str = ""
        self._deferred_unregister: set[str] = set()

    @classmethod
    def adapter_type(cls) -> str:
        return "duckdb"

    @classmethod
    def config_model(cls) -> type[WarehouseConfig]:
        return DuckDBWarehouseConfig

    @classmethod
    def capabilities(cls) -> frozenset[WarehouseCapability]:
        return frozenset(
            {
                WarehouseCapability.ATOMIC_FULL_REPLACE,
                WarehouseCapability.ATOMIC_KEYED_UPSERT,
                WarehouseCapability.ATOMIC_PARENT_CHILD_REPLACE,
                WarehouseCapability.ATOMIC_STATE_SCOPE_REPLACE,
                WarehouseCapability.RELATION_PLACEMENT,
                WarehouseCapability.CHUNKED_WRITES,
                WarehouseCapability.ORDERED_TABULAR_READS,
                WarehouseCapability.PAGED_STATE_RECONCILIATION,
                WarehouseCapability.SCHEMA_EVOLUTION,
                WarehouseCapability.SQL_QUERIES,
                WarehouseCapability.SQL_MODEL_MATERIALIZATION,
                WarehouseCapability.SQL_INCREMENTAL_MATERIALIZATION,
                WarehouseCapability.SQL_SCHEMA_TESTS,
                WarehouseCapability.STREAMING_TABULAR_READS,
                WarehouseCapability.TABULAR_PREDICATE_PUSHDOWN,
                WarehouseCapability.TABULAR_READS,
                WarehouseCapability.TRANSACTIONS,
                WarehouseCapability.TYPED_EMPTY_RELATIONS,
            }
        )

    # ─── lifecycle ────────────────────────────────────────────────────────

    def _connect(self) -> None:
        config = self.config
        assert isinstance(config, DuckDBWarehouseConfig)
        if config.is_motherduck:
            # MotherDuck is the same engine reached over the network.
            self._con = _connect_motherduck(config)
        else:
            db_path = self._resolved_path()
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._con = _connect_file(db_path)
        # Pin the session to UTC (issue #339). DuckDB defaults `TimeZone` to
        # the host's local zone and converts `TIMESTAMP WITH TIME ZONE` values
        # into it on read, so a genuinely-UTC timestamp came back bearing the
        # developer's offset — and the publish-time "search timestamp
        # attributes must be UTC" check rejected it. What stel reads back is
        # now what the warehouse stores, rather than a host-local rendering,
        # which keeps that invariant meaningful instead of geographic.
        #
        # Content fingerprints were never affected: `hashing.canonical_json`
        # normalizes aware datetimes with `astimezone(UTC)` before
        # serializing, so incremental state and content hashes are identical
        # either way. Verified before making this change, because a hash that
        # differed by developer timezone would have been a far worse bug.
        self._con.execute(f"SET TimeZone='{_SESSION_TIME_ZONE}'")
        self._apply_memory_settings(config)
        row = self._con.execute("SELECT current_database()").fetchone()
        self._catalog = row[0] if row else "memory"

    def _apply_memory_settings(self, config: DuckDBWarehouseConfig) -> None:
        """Bound DuckDB's buffer pool (issue #412).

        Unset, DuckDB sizes itself from *host* RAM. Inside a container that is
        the wrong number in the dangerous direction: the cgroup ceiling is
        invisible to it, so it grows past the limit the kernel kills at, and a
        streamed read that is bounded on stel's side still OOMs the process.

        `memory_limit` and `temp_directory` are GLOBAL settings, so one
        application at connect covers the cursors too — unlike `TimeZone`
        above, which each fresh cursor session has to be told again (#339).
        """
        if config.temp_directory is not None:
            self.connection.execute(
                "SET temp_directory=?", [str(config.temp_directory)]
            )
        configured = config.memory_limit
        if configured is not None and configured.strip().lower() == "none":
            # An explicit opt-out: leave DuckDB unbounded and skip detection.
            return
        limit = configured or _detected_memory_limit()
        if limit is None:
            return
        self.connection.execute("SET memory_limit=?", [limit])
        if configured is None:
            log.info(
                "bounded DuckDB memory to %s from the detected container ceiling; "
                "set `memory_limit:` on the warehouse profile to override",
                limit,
            )

    def _cursor(self) -> Any:
        """A cursor with this adapter's session settings applied.

        `connection.cursor()` starts a *fresh* session rather than inheriting
        the parent's, so a `TimeZone` pinned at connect does not reach it —
        which is why pinning only in `_connect` left the Arrow snapshot path
        still returning host-local timestamps (issue #339). Every cursor goes
        through here so the next one added cannot reintroduce that.
        """
        cursor = self.connection.cursor()
        cursor.execute(f"SET TimeZone='{_SESSION_TIME_ZONE}'")
        return cursor

    def supports_held_connection(self) -> bool:
        # An open DuckDB file is an exclusive lock: one process reads and
        # writes, or several read. A server holding it would block `stel run`
        # in another terminal for as long as it served. MotherDuck is the same
        # engine reached over the network, with no file to lock.
        config = self.config
        assert isinstance(config, DuckDBWarehouseConfig)
        return config.is_motherduck

    def _close(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None

    def _ensure_schema(self) -> None:
        self.connection.execute(f"CREATE SCHEMA IF NOT EXISTS {self.schema_ref}")
        for schema in self.placed_schemas():
            self.connection.execute(
                "CREATE SCHEMA IF NOT EXISTS "
                f"{self.quote_ident(self.catalog)}.{self.quote_ident(schema)}"
            )

    def _ensure_state_table(self) -> None:
        columns = self._state_columns(_STATE_TABLE)
        if columns is None:
            self.connection.execute(self._create_state_table_sql(_STATE_TABLE))
            return

        primary_key = self._state_primary_key(_STATE_TABLE)
        if columns == _STATE_V2_COLUMNS and primary_key == _STATE_V2_KEY:
            return
        if columns == _STATE_V1_COLUMNS and primary_key == _STATE_V1_KEY:
            self._migrate_v1_state()
            return

        shape = ", ".join(name for name, _type, _nullable in columns)
        raise AdapterError(
            f"Unsupported {_STATE_TABLE} schema; expected the legacy v1 or current "
            f"v2 shape, found columns: {shape or '(none)'}. Back up the table and "
            "run --full-refresh after resolving the state schema."
        )

    def _create_state_table_sql(self, table: str) -> str:
        return f"""
            CREATE TABLE {self.schema_ref}.{self.quote_ident(table)} (
                model_name VARCHAR NOT NULL,
                state_scope VARCHAR NOT NULL,
                target_identity VARCHAR NOT NULL,
                record_key VARCHAR NOT NULL,
                input_fingerprint VARCHAR NOT NULL,
                code_version VARCHAR NOT NULL,
                last_run_at TIMESTAMP NOT NULL,
                PRIMARY KEY (
                    model_name, state_scope, target_identity, record_key
                )
            )
        """

    def _ensure_sync_watermark_table(self) -> None:
        if self.table_column_names(_SYNC_WATERMARK_TABLE) is None:
            self.connection.execute(
                f"""
                CREATE TABLE {self.schema_ref}.{self.quote_ident(_SYNC_WATERMARK_TABLE)} (
                    model_name VARCHAR NOT NULL,
                    state_scope VARCHAR NOT NULL,
                    target_identity VARCHAR NOT NULL,
                    parent_model_name VARCHAR NOT NULL,
                    parent_state_scope VARCHAR NOT NULL,
                    parent_target_identity VARCHAR NOT NULL,
                    synced_parent_rows BIGINT NOT NULL,
                    synced_parent_last_run_at VARCHAR NOT NULL,
                    synced_content_rows BIGINT NOT NULL,
                    synced_content_fingerprint VARCHAR NOT NULL,
                    updated_at TIMESTAMP NOT NULL,
                    PRIMARY KEY (
                        model_name, state_scope, target_identity,
                        parent_model_name, parent_state_scope, parent_target_identity
                    )
                )
                """
            )

    def table_content_fingerprint(self, table: str) -> TableContentFingerprint | None:
        schema = self._table_column_types(table)
        if schema is None:
            return None
        # Each row is hashed as its own text rendering (`CAST(t AS VARCHAR)`,
        # `{'col': value, ...}`), not `hash(t)`: DuckDB's struct hash mixes the
        # last column in by plain XOR, so across rows the last column and
        # everything before it are XOR-ed independently and an edit that keeps
        # both XORs -- swapping last-column values between two rows, or moving
        # an even number of rows between two shared values -- goes unseen
        # (issue #882). Hashing the rendered row binds every column, and its
        # name, into one value before `bit_xor` combines rows, which keeps the
        # aggregate order-independent (no row order is guaranteed). The column
        # names and declared types are folded in separately because the text
        # rendering shows neither a type change (INTEGER -> BIGINT) nor a
        # column set with no rows. Detects: any row insert, delete or value
        # edit, a column add, drop, rename or retype. Does not detect: a row
        # reorder (by design), or a 64-bit hash collision between two
        # different row multisets, which is a chance of roughly 2**-64 per
        # edit once the structural XOR blindness is gone. `COUNT(*)` is kept
        # beside it as a free cross-check.
        found = self.connection.execute(
            "SELECT COUNT(*), bit_xor(hash(CAST(t AS VARCHAR))) "
            f"FROM {self.table_ref(table)} AS t"
        ).fetchone()
        assert found is not None  # COUNT(*) always returns exactly one row
        rows, row_hash = found
        schema_digest = blake2b(
            "\x1f".join(f"{name}\x1e{type_}" for name, type_ in schema).encode("utf-8"),
            digest_size=8,
        ).hexdigest()
        return TableContentFingerprint(
            rows=int(rows), fingerprint=f"{schema_digest}:{row_hash}"
        )

    def _table_column_types(self, table: str) -> list[tuple[str, str]] | None:
        rows = self.connection.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_catalog = ? AND table_schema = ? AND table_name = ? "
            "ORDER BY ordinal_position",
            [self.catalog, self.schema_for(table), table],
        ).fetchall()
        if not rows:
            return None
        return [(str(name), str(type_)) for name, type_ in rows]

    def read_sync_watermark(
        self, child: StateScope, parent: StateScope
    ) -> SyncWatermark | None:
        if self.table_column_names(_SYNC_WATERMARK_TABLE) is None:
            return None
        table = f"{self.schema_ref}.{self.quote_ident(_SYNC_WATERMARK_TABLE)}"
        row = self.connection.execute(
            f"""
            SELECT synced_parent_rows, synced_parent_last_run_at,
                   synced_content_rows, synced_content_fingerprint
            FROM {table}
            WHERE model_name = ? AND state_scope = ? AND target_identity = ?
              AND parent_model_name = ? AND parent_state_scope = ?
              AND parent_target_identity = ?
            """,
            [
                child.model_name,
                child.stage,
                child.target_identity,
                parent.model_name,
                parent.stage,
                parent.target_identity,
            ],
        ).fetchone()
        if row is None:
            return None
        state_rows, last_run_at, content_rows, fingerprint = row
        return SyncWatermark(
            state=StateGeneration(rows=int(state_rows), last_run_at=last_run_at),
            content=TableContentFingerprint(rows=int(content_rows), fingerprint=fingerprint),
        )

    def write_sync_watermark(
        self, child: StateScope, parent: StateScope, synced_parent_generation: SyncWatermark
    ) -> None:
        self._ensure_sync_watermark_table()
        table = f"{self.schema_ref}.{self.quote_ident(_SYNC_WATERMARK_TABLE)}"
        state = synced_parent_generation.state
        content = synced_parent_generation.content
        self.connection.execute(
            f"""
            INSERT INTO {table} (
                model_name, state_scope, target_identity,
                parent_model_name, parent_state_scope, parent_target_identity,
                synced_parent_rows, synced_parent_last_run_at,
                synced_content_rows, synced_content_fingerprint, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (
                model_name, state_scope, target_identity,
                parent_model_name, parent_state_scope, parent_target_identity
            )
            DO UPDATE SET
                synced_parent_rows = excluded.synced_parent_rows,
                synced_parent_last_run_at = excluded.synced_parent_last_run_at,
                synced_content_rows = excluded.synced_content_rows,
                synced_content_fingerprint = excluded.synced_content_fingerprint,
                updated_at = excluded.updated_at
            """,
            [
                child.model_name,
                child.stage,
                child.target_identity,
                parent.model_name,
                parent.stage,
                parent.target_identity,
                state.rows,
                state.last_run_at,
                content.rows,
                content.fingerprint,
                datetime.now(UTC),
            ],
        )

    def _state_columns(
        self, table: str
    ) -> tuple[tuple[str, str, str], ...] | None:
        rows = self.connection.execute(
            "SELECT column_name, data_type, is_nullable "
            "FROM information_schema.columns "
            "WHERE table_catalog = ? AND table_schema = ? AND table_name = ? "
            "ORDER BY ordinal_position",
            [self.catalog, self.schema_for(table), table],
        ).fetchall()
        if not rows:
            return None
        return tuple(
            (str(name), str(data_type).upper(), str(nullable))
            for name, data_type, nullable in rows
        )

    def _state_primary_key(self, table: str) -> tuple[str, ...] | None:
        row = self.connection.execute(
            "SELECT constraint_column_names FROM duckdb_constraints() "
            "WHERE database_name = ? AND schema_name = ? AND table_name = ? "
            "AND constraint_type = 'PRIMARY KEY'",
            [self.catalog, self.schema_for(table), table],
        ).fetchone()
        if row is None:
            return None
        return tuple(str(column) for column in row[0])

    def _migrate_v1_state(self) -> None:
        old_ref = f"{self.schema_ref}.{self.quote_ident(_STATE_TABLE)}"
        migration_table = f"{STAGING_TABLE_PREFIX}state_migration_v2__{uuid4().hex}"
        migration_ref = f"{self.schema_ref}.{self.quote_ident(migration_table)}"
        with self._transaction():
            self.connection.execute(self._create_state_table_sql(migration_table))
            source_row = self.connection.execute(
                f"SELECT COUNT(*) FROM {old_ref}"
            ).fetchone()
            if source_row is None:
                raise AdapterError("DuckDB state migration could not count v1 rows")
            source_count = int(source_row[0])
            self.connection.execute(
                f"""
                INSERT INTO {migration_ref} (
                    model_name, state_scope, target_identity, record_key,
                    input_fingerprint, code_version, last_run_at
                )
                SELECT model_name, 'materialization', 'warehouse-v1', document_id,
                       content_hash, code_version, last_run_at
                FROM {old_ref}
                """
            )
            migrated_row = self.connection.execute(
                f"SELECT COUNT(*) FROM {migration_ref}"
            ).fetchone()
            if migrated_row is None:
                raise AdapterError("DuckDB state migration could not verify v2 rows")
            migrated_count = int(migrated_row[0])
            if migrated_count != source_count:
                raise AdapterError(
                    "DuckDB state migration row-count verification failed: "
                    f"expected {source_count}, migrated {migrated_count}"
                )
            self.connection.execute(f"DROP TABLE {old_ref}")
            self.connection.execute(
                f"ALTER TABLE {migration_ref} RENAME TO {self.quote_ident(_STATE_TABLE)}"
            )
            # A v1 state row's fingerprint was keyed on a document, not
            # necessarily on the same grain v2's `record_key` expects (e.g. one
            # hash per source document where a chunk model now needs one per
            # chunk) -- carried over unchanged by this migration, verified only
            # by row count. A sync watermark (issue #611) trusts a child's own
            # published state without re-deriving it, so a child whose
            # migrated fingerprints are wrong for their new grain would never
            # be corrected if a stale watermark let it skip the one real scan
            # that would notice. In the same transaction as the migration
            # itself: every model must re-derive its classification at least
            # once after any state-shape change, not just once per migration
            # attempt that happens to also touch the warehouse successfully.
            self.connection.execute(
                f"DROP TABLE IF EXISTS "
                f"{self.schema_ref}.{self.quote_ident(_SYNC_WATERMARK_TABLE)}"
            )

    # ─── identity ────────────────────────────────────────────────────────

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        if self._con is None:
            raise AdapterError("Adapter must be used as a context manager")
        return self._con

    @property
    def raw_connection(self) -> duckdb.DuckDBPyConnection:
        """The underlying warehouse driver. Handed to custom python tests."""
        return self.connection

    @property
    def catalog(self) -> str:
        if not self._catalog:
            raise AdapterError("Adapter must be used as a context manager")
        return self._catalog

    @property
    def schema_ref(self) -> str:
        return f"{self.quote_ident(self.catalog)}.{self.quote_ident(self.schema)}"

    # ─── materialization ─────────────────────────────────────────────────

    def materialize_full(
        self, table: str, df: pl.DataFrame, *, options: BaseModel | None = None
    ) -> int:
        full = self.table_ref(table)
        df = self._typed_frame(df, None)
        self._register_frame("stel_staging", df)
        try:
            self.connection.execute(
                f"CREATE OR REPLACE TABLE {full} AS SELECT * FROM stel_staging"
            )
        finally:
            self._unregister_frame("stel_staging")
        return df.height

    def append_rows(self, table: str, df: pl.DataFrame) -> int:
        if df.height == 0:
            return 0
        full = self.table_ref(table)
        df = self._typed_frame(df, table)
        self._register_frame("stel_append", df)
        try:
            # BY NAME tolerates a log whose column order differs from an
            # older table's; a genuinely new column still fails loudly rather
            # than silently dropping history.
            self.connection.execute(
                f"CREATE TABLE IF NOT EXISTS {full} AS "
                f"SELECT * FROM stel_append WHERE false"
            )
            self._evolve_append_target(full, df)
            self.connection.execute(
                f"INSERT INTO {full} BY NAME SELECT * FROM stel_append"
            )
        finally:
            self._unregister_frame("stel_append")
        return df.height

    def _evolve_append_target(self, full: str, df: pl.DataFrame) -> None:
        """Add columns a log has grown since the table was created.

        An append-only log outlives the release that created it, so a later
        stel adding a column (`prompt_name`, say) would otherwise make every
        write fail — silently, because log writes are best-effort by contract,
        stopping the durable history at the upgrade (Codex review, #334).
        Widening is the only evolution allowed: columns are added, never
        dropped or retyped, so existing history stays readable.
        """
        existing = {
            str(row[0])
            for row in self.connection.execute(
                f"SELECT column_name FROM (DESCRIBE {full})"
            ).fetchall()
        }
        # The registered frame already has DuckDB-side types; asking for them
        # beats maintaining a polars→DuckDB map that would drift.
        incoming = {
            str(row[0]): str(row[1])
            for row in self.connection.execute(
                "SELECT column_name, column_type FROM (DESCRIBE stel_append)"
            ).fetchall()
        }
        for name in df.columns:
            if name in existing:
                continue
            self.connection.execute(
                f"ALTER TABLE {full} ADD COLUMN {self.quote_ident(name)} "
                f"{incoming.get(name, 'VARCHAR')}"
            )

    def materialize_sql_full(
        self,
        table: str,
        select_sql: str,
        *,
        options: BaseModel | None = None,
    ) -> SqlMaterializationResult:
        full = self.table_ref(table)
        # DuckDB CREATE OR REPLACE is atomic (same guarantee materialize_full
        # relies on) and leaves the prior table intact if the SELECT errors.
        try:
            self.connection.execute(f"CREATE OR REPLACE TABLE {full} AS {select_sql}")
        except duckdb.Error as e:
            # Raw warehouse text can echo SQL fragments or row values into
            # run_results.json; surface only the safe error class and preserve
            # the cause via `from e` for local tracebacks (#262).
            raise AdapterError(
                f"SQL model materialization for '{table}' failed "
                f"[{type(e).__name__}]"
            ) from e
        row = self.connection.execute(f"SELECT COUNT(*) FROM {full}").fetchone()
        return SqlMaterializationResult(
            relation=full, rows_written=int(row[0]) if row else 0
        )

    @classmethod
    def validate_select_statement(cls, select_sql: str) -> None:
        # DuckDB's own parser, so a `;` inside a literal is not a boundary and a
        # comment cannot hide a second statement (issue #866, ALE-884).
        try:
            statements = duckdb.extract_statements(select_sql)
        except duckdb.Error as e:
            raise AdapterError(
                f"SQL model is not valid DuckDB SQL [{type(e).__name__}]"
            ) from e
        if not statements:
            raise AdapterError("SQL model is empty")
        if len(statements) > 1:
            raise AdapterError(
                "SQL model must be a single statement; DuckDB parsed "
                f"{len(statements)}."
            )
        if statements[0].type != duckdb.StatementType.SELECT:
            raise AdapterError(
                "SQL model must be a single SELECT (or WITH … SELECT); DuckDB "
                f"parsed a {statements[0].type.name} statement."
            )

    def dry_run_sql(self, select_sql: str) -> SqlRelationSchema:
        try:
            self._abort_pending_result(self.connection)
            rel = self.connection.sql(
                f"SELECT * FROM ({select_sql}) AS _stel_dry_run LIMIT 0"
            )
            columns = tuple(
                SqlRelationColumn(name=name, data_type=str(dtype))
                for name, dtype in zip(rel.columns, rel.types, strict=True)
            )
        except duckdb.Error as e:
            raise AdapterError(f"SQL dry-run failed [{type(e).__name__}]") from e
        return SqlRelationSchema(columns=columns)

    def relation_exists(self, table: str) -> bool:
        return self._table_columns(table) is not None

    def materialize_sql_incremental(
        self,
        table: str,
        select_sql: str,
        *,
        unique_key: str,
        on_schema_change: str = "fail",
        options: BaseModel | None = None,
    ) -> SqlMaterializationResult:
        full = self.table_ref(table)
        key = self.quote_ident(unique_key)
        staging = f"stel_sql_staging__{table}"
        try:
            # A session-scoped temp table: never persisted, never visible to
            # list_tables()/tests, and dropped in `finally` even on failure.
            self.connection.execute(
                f"CREATE OR REPLACE TEMP TABLE {staging} AS {select_sql}"
            )
            check = self.connection.execute(
                build_key_check_sql(f"SELECT * FROM {staging}", key)
            ).fetchone()
            null_count, duplicate_count = (check[0] or 0, check[1] or 0) if check else (0, 0)
            if null_count or duplicate_count:
                raise AdapterError(
                    f"Incremental SQL model '{table}' unique_key '{unique_key}' "
                    f"has {null_count} null and {duplicate_count} duplicate "
                    "value(s) in the query result."
                )

            staging_cols = self._temp_table_columns(staging)
            if unique_key not in staging_cols:
                raise AdapterError(
                    f"Incremental SQL model '{table}' query does not select its "
                    f"unique_key column '{unique_key}'"
                )
            # Planning only reads, so it may precede the transaction; the
            # ALTER it plans must not (issue #923): a merge that then failed
            # rolled the rows back and left the new column behind.
            plan = self._plan_sql_schema(
                table, staging, staging_cols, on_schema_change, unique_key=unique_key
            )
            insert_cols = plan.columns_to_load

            self.connection.execute("BEGIN TRANSACTION")
            try:
                # Before any row is touched: DuckDB refuses to commit a table a
                # transaction altered after it modified it.
                self._add_sql_columns(table, staging, plan.columns_to_add)
                updated_row = self.connection.execute(
                    f"SELECT COUNT(*) FROM {staging} AS s "
                    f"JOIN {full} AS t ON t.{key} = s.{key}"
                ).fetchone()
                updated = int(updated_row[0]) if updated_row else 0
                self.connection.execute(
                    f"""
                    DELETE FROM {full} AS target
                    USING {staging} AS source
                    WHERE target.{key} = source.{key}
                    """
                )
                col_list = ", ".join(self.quote_ident(c) for c in insert_cols)
                self.connection.execute(
                    f"INSERT INTO {full} BY NAME SELECT {col_list} FROM {staging}"
                )
            except BaseException:
                self.connection.execute("ROLLBACK")
                raise
            else:
                self.connection.execute("COMMIT")

            total_row = self.connection.execute(
                f"SELECT COUNT(*) FROM {staging}"
            ).fetchone()
            total = int(total_row[0]) if total_row else 0
        except duckdb.Error as e:
            raise AdapterError(
                f"Incremental SQL model materialization for '{table}' failed "
                f"[{type(e).__name__}]"
            ) from e
        finally:
            self.connection.execute(f"DROP TABLE IF EXISTS {staging}")
        return SqlMaterializationResult(
            relation=full,
            rows_written=total,
            rows_inserted=total - updated,
            rows_updated=updated,
        )

    def _temp_table_columns(self, table: str) -> list[str]:
        rows = self.connection.execute(f"DESCRIBE {table}").fetchall()
        return [row[0] for row in rows]

    def _plan_sql_schema(
        self,
        table: str,
        staging: str,
        staging_cols: list[str],
        on_schema_change: str,
        *,
        unique_key: str,
    ) -> SchemaChangePlan:
        """SQL-sourced analogue of `_reconcile_schema`: compares a staging
        *table name*'s columns against the existing target instead of a
        DataFrame's, since a SQL model's staged result has no Polars frame.

        Read-only: the caller applies `columns_to_add` inside its publish
        transaction with `_add_sql_columns`."""
        target_cols = self._table_columns(table) or []
        if unique_key not in target_cols:
            # The key changed (or was never in this target). Appending it as
            # "just another new column" would leave every existing row with a
            # NULL key — silently breaking the incremental key invariant — so
            # this is fatal under every on_schema_change policy, not only
            # `fail`.
            raise AdapterError(
                f"Incremental SQL model '{table}' unique_key '{unique_key}' does "
                "not exist in the current target table (the key may have "
                "changed). Run with --full-refresh to rebuild the target under "
                "the new key."
            )
        staging_types = self._relation_types(staging)
        plan = plan_schema_change(
            target_cols,
            staging_cols,
            on_schema_change,
            table,
            type_drift=find_type_drift(
                self._relation_types(self.table_ref(table)),
                staging_types,
                duckdb_types_compatible,
                skip=self._all_null_columns(staging, staging_cols),
            ),
            key_col=unique_key,
        )
        return plan

    def _add_sql_columns(
        self, table: str, staging: str, columns: Sequence[str]
    ) -> None:
        if not columns:
            return
        staging_types = self._relation_types(staging)
        for col in columns:
            self.connection.execute(
                f"ALTER TABLE {self.table_ref(table)} "
                f"ADD COLUMN {self.quote_ident(col)} {staging_types[col]}"
            )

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
        return self._materialize_incremental(
            table,
            df,
            key_col=key_col,
            on_schema_change=on_schema_change,
            update_when_changed=update_when_changed,
            state=None,
        )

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
        return self._materialize_incremental(
            table,
            df,
            key_col=key_col,
            on_schema_change=on_schema_change,
            update_when_changed=update_when_changed,
            state=(state_scope, state_records),
        )

    def _materialize_incremental(
        self,
        table: str,
        df: pl.DataFrame,
        *,
        key_col: str,
        on_schema_change: str,
        update_when_changed: Sequence[str],
        state: tuple[StateScope, Sequence[StateRecord]] | None,
    ) -> int:
        """The upsert, with `state` (when given) written in the same transaction
        so a crash cannot leave rows published and state not (issue #923)."""
        if state is not None:
            validate_state_records(state[1])
        if df.height == 0:
            if state is not None and state[1]:
                self.upsert_state(*state)
            return 0
        validate_incremental_keys(df, key_col)
        existing = self._table_columns(table)
        if existing is not None and key_col not in existing:
            raise AdapterError(
                f"Incremental target '{table}' is missing key column '{key_col}'"
            )
        if update_when_changed and existing is not None:
            validate_update_when_changed_columns(
                update_when_changed, df.columns, existing, table
            )
        full = self.table_ref(table)
        df = self._typed_frame(df, table)
        self._register_frame("stel_staging", df)
        try:
            self.connection.execute("BEGIN TRANSACTION")
            try:
                table_existed = existing is not None
                self.connection.execute(
                    f"CREATE TABLE IF NOT EXISTS {full} AS "
                    f"SELECT * FROM stel_staging LIMIT 0"
                )
                insert_cols = self._reconcile_schema(
                    table, df, on_schema_change, key_col=key_col
                )
                key = self.quote_ident(key_col)
                # A change-detection fingerprint only helps against an existing
                # target; a fresh table takes the whole batch. Delete just the
                # changed keys so unchanged rows keep their bytes, then insert
                # only the rows that are new or changed (the unchanged ones are
                # still present, so re-inserting them would duplicate the key).
                changed = (
                    change_predicate(update_when_changed, self.quote_ident)
                    if update_when_changed and table_existed
                    else None
                )
                if changed is None:
                    self.connection.execute(
                        f"DELETE FROM {full} AS target "
                        f"USING stel_staging AS source "
                        f"WHERE target.{key} = source.{key}"
                    )
                else:
                    self.connection.execute(
                        f"DELETE FROM {full} AS target "
                        f"USING stel_staging AS source "
                        f"WHERE target.{key} = source.{key} AND ({changed})"
                    )
                col_list = ", ".join(self.quote_ident(c) for c in insert_cols)
                if changed is None:
                    self.connection.execute(
                        f"INSERT INTO {full} BY NAME "
                        f"SELECT {col_list} FROM stel_staging"
                    )
                else:
                    unchanged = unchanged_predicate(
                        update_when_changed, self.quote_ident
                    )
                    self.connection.execute(
                        f"INSERT INTO {full} BY NAME "
                        f"SELECT {col_list} FROM stel_staging AS source "
                        f"WHERE NOT EXISTS (SELECT 1 FROM {full} AS target "
                        f"WHERE target.{key} = source.{key} AND ({unchanged}))"
                    )
                if state is not None and state[1]:
                    self._upsert_state_rows(*state)
            except BaseException:
                self.connection.execute("ROLLBACK")
                raise
            else:
                self.connection.execute("COMMIT")
        finally:
            self._unregister_frame("stel_staging")
        _log_publication(
            "incremental",
            f"{self.schema_ref}.{self.quote_ident(table)}",
            df.height,
            key=key_col,
        )
        return df.height

    def materialize_full_chunks(
        self,
        table: str,
        chunks: Iterable[pl.DataFrame],
        *,
        options: BaseModel | None = None,
    ) -> int:
        staging = staging_table_name(table)
        staging_ref = self.table_ref(staging)
        total = 0
        first = True
        try:
            for chunk in chunks:
                df = self._typed_frame(chunk, None if first else staging)
                self._register_frame("stel_staging", df)
                try:
                    if first:
                        self.connection.execute(
                            f"CREATE OR REPLACE TABLE {staging_ref} AS "
                            f"SELECT * FROM stel_staging"
                        )
                        first = False
                    else:
                        # Chunks of one full refresh share a target built from
                        # the first chunk; drift between them is not checked
                        # (append_new_columns keeps the first chunk's types).
                        insert_cols = self._reconcile_schema(
                            staging, df, "append_new_columns", key_col=None
                        )
                        col_list = ", ".join(
                            self.quote_ident(c) for c in insert_cols
                        )
                        self.connection.execute(
                            f"INSERT INTO {staging_ref} BY NAME "
                            f"SELECT {col_list} FROM stel_staging"
                        )
                finally:
                    self._unregister_frame("stel_staging")
                total += df.height
            if first:
                # Empty corpus: drop the target (BigQuery's materialize_full
                # contract for an empty frame) rather than swap in nothing.
                self.drop_table(table)
                return 0
            self.connection.execute("BEGIN TRANSACTION")
            try:
                self.connection.execute(
                    f"DROP TABLE IF EXISTS {self.table_ref(table)}"
                )
                self._rename_staging(staging_ref, table)
            except BaseException:
                self.connection.execute("ROLLBACK")
                raise
            else:
                self.connection.execute("COMMIT")
        except BaseException as error:
            try:
                self.connection.execute(f"DROP TABLE IF EXISTS {staging_ref}")
            except Exception as cleanup_error:
                error.add_note(f"Failed to clean staging table: {cleanup_error}")
            raise
        return total

    def _rename_staging(self, staging_ref: str, table: str) -> None:
        self.connection.execute(
            f"ALTER TABLE {staging_ref} RENAME TO {self.quote_ident(table)}"
        )

    def _table_columns(self, table: str) -> list[str] | None:
        rows = self.connection.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_catalog = ? AND table_schema = ? AND table_name = ? "
            "ORDER BY ordinal_position",
            [self.catalog, self.schema_for(table), table],
        ).fetchall()
        if not rows:
            return None
        return [str(row[0]) for row in rows]

    def _all_null_columns(self, relation: str, columns: list[str]) -> list[str]:
        """Columns of `relation` with no non-null value. DuckDB describes an
        untyped `NULL` as INTEGER, so its declared type says nothing."""
        counts = self.connection.execute(
            "SELECT "
            + ", ".join(f"COUNT({self.quote_ident(c)})" for c in columns)
            + f" FROM {relation}"
        ).fetchone()
        return [c for c, n in zip(columns, counts or (), strict=True) if not n]

    def _relation_types(self, relation: str) -> dict[str, str]:
        """Column name -> DuckDB type for a table reference or registered view,
        spelled by DuckDB itself so the target and the staged rows agree on
        aliases."""
        rows = self.connection.execute(
            f"SELECT column_name, column_type FROM (DESCRIBE {relation})"
        ).fetchall()
        return {str(name): str(column_type) for name, column_type in rows}

    def _reconcile_schema(
        self,
        table: str,
        df: pl.DataFrame,
        on_schema_change: str,
        *,
        key_col: str | None,
    ) -> list[str]:
        """Compare staging columns against the existing table and apply the
        on_schema_change policy. Returns the staging columns to insert."""
        target_cols = self._table_columns(table) or []
        staging_types = self._relation_types("stel_staging")
        plan = plan_schema_change(
            target_cols,
            list(df.columns),
            on_schema_change,
            table,
            type_drift=[
                drift
                for drift in find_type_drift(
                    self._relation_types(self.table_ref(table)),
                    staging_types,
                    duckdb_types_compatible,
                    skip=[c for c in df.columns if df[c].null_count() == df.height],
                )
                if drift.column == key_col or not _scalar_into_text(drift)
            ],
            key_col=key_col,
        )
        for col in plan.columns_to_add:
            self.connection.execute(
                f"ALTER TABLE {self.table_ref(table)} "
                f"ADD COLUMN {self.quote_ident(col)} {staging_types[col]}"
            )
        return plan.columns_to_load

    def delete_rows(self, table: str, *, key_col: str, keys: list[str]) -> int:
        if not keys or table not in self.list_tables():
            return 0
        full = self.table_ref(table)
        placeholders = ", ".join("?" for _ in keys)
        cursor = self.connection.execute(
            f"DELETE FROM {full} WHERE {self.quote_ident(key_col)} IN ({placeholders})",
            keys,
        )
        deleted = cursor.fetchone()
        return int(deleted[0]) if deleted else 0

    def delete_rows_and_state(
        self,
        table: str,
        *,
        key_col: str,
        keys: Sequence[Any],
        state_scope: StateScope,
        state_record_keys: Sequence[str] | None = None,
    ) -> int:
        target_keys = list(keys)
        scoped_keys = (
            target_keys if state_record_keys is None else list(state_record_keys)
        )
        validate_state_keys(scoped_keys)

        deleted_count = 0
        with self._transaction():
            if target_keys and self._table_columns(table) is not None:
                placeholders = ", ".join("?" for _ in target_keys)
                cursor = self.connection.execute(
                    f"DELETE FROM {self.table_ref(table)} "
                    f"WHERE {self.quote_ident(key_col)} IN ({placeholders})",
                    target_keys,
                )
                deleted = cursor.fetchone()
                deleted_count = int(deleted[0]) if deleted else 0
            self._delete_state_rows(state_scope, scoped_keys)
        return deleted_count

    def delete_guarded_extraction_rows(
        self,
        table: str,
        *,
        keys: Sequence[str],
        state_scope: StateScope,
        expected_state: Mapping[str, StateValue],
    ) -> int:
        validate_state_keys(keys)
        with self._transaction():
            if self.fetch_state(state_scope) != dict(expected_state):
                raise AdapterError("Guarded extraction state changed; retry and review again")
            if self._table_columns(table) is None:
                raise AdapterError("Guarded extraction target is missing; refusing deletion")
            ids = self.connection.execute(
                "SELECT document_id, content_hash, code_version "
                f"FROM {self.table_ref(table)}"
            ).fetchall()
            expected = {
                (key, value.input_fingerprint, value.code_version)
                for key, value in expected_state.items()
            }
            if len(ids) != len(expected) or set(ids) != expected:
                raise AdapterError(
                    "Guarded extraction target and state disagree; refusing deletion"
                )
            if not keys:
                return 0
            placeholders = ", ".join("?" for _ in keys)
            cursor = self.connection.execute(
                f"DELETE FROM {self.table_ref(table)} "
                f"WHERE {self.quote_ident('document_id')} IN ({placeholders})",
                list(keys),
            )
            deleted = cursor.fetchone()
            self._delete_state_rows(state_scope, keys)
            return int(deleted[0]) if deleted else 0


    def replace_children(
        self,
        table: str,
        *,
        parent_key: str,
        parent_ids: Sequence[Any],
        child_key: str,
        new_rows: pl.DataFrame,
        state_scope: StateScope,
        state_records: Sequence[StateRecord],
        on_schema_change: str = "fail",
        options: BaseModel | None = None,
    ) -> int:
        validate_state_records(state_records)
        # A zero-row frame that still carries columns is a schema: it creates
        # a missing relation, as BigQuery's replace_children does, so state is
        # never recorded for a table that does not exist (issue #859).
        has_schema = new_rows.width > 0
        has_rows = new_rows.height > 0 and has_schema
        if has_rows:
            validate_incremental_keys(new_rows, child_key)
        if has_schema:
            new_rows = self._typed_frame(new_rows, table)
            self._register_frame("stel_staging", new_rows)
        try:
            with self._transaction():
                full = self.table_ref(table)
                existing = self._table_columns(table)
                insert_cols: list[str] = []
                if has_schema:
                    self.connection.execute(
                        f"CREATE TABLE IF NOT EXISTS {full} AS "
                        f"SELECT * FROM stel_staging LIMIT 0"
                    )
                if has_rows:
                    # Before any row is deleted: DuckDB refuses to commit a
                    # table a transaction altered after it modified it, so
                    # `append_new_columns` while reprocessing an existing parent
                    # failed at commit. `existing` was read first, so a table
                    # created just above still skips the parent delete.
                    insert_cols = self._reconcile_schema(
                        table, new_rows, on_schema_change, key_col=child_key
                    )
                if existing is not None and parent_ids:
                    placeholders = ", ".join("?" for _ in parent_ids)
                    self.connection.execute(
                        f"DELETE FROM {full} "
                        f"WHERE {self.quote_ident(parent_key)} IN ({placeholders})",
                        list(parent_ids),
                    )
                if has_rows:
                    key = self.quote_ident(child_key)
                    self.connection.execute(
                        f"DELETE FROM {full} AS target "
                        "USING stel_staging AS source "
                        f"WHERE target.{key} = source.{key}"
                    )
                    col_list = ", ".join(self.quote_ident(c) for c in insert_cols)
                    self.connection.execute(
                        f"INSERT INTO {full} BY NAME SELECT {col_list} FROM stel_staging"
                    )
                if state_records:
                    self._upsert_state_rows(state_scope, state_records)
        finally:
            if has_schema:
                self._unregister_frame("stel_staging")
        return new_rows.height

    def drop_table(self, table: str) -> None:
        self.connection.execute(f"DROP TABLE IF EXISTS {self.table_ref(table)}")

    # ─── querying ────────────────────────────────────────────────────────

    def _arrow_relation_reader(
        self,
        cursor: duckdb.DuckDBPyConnection,
        sql: str,
        params: list[Any],
        batch_size: int,
    ) -> pa.RecordBatchReader:
        self._abort_pending_result(cursor)
        relation = cursor.sql(sql, params=params)
        assert relation is not None
        return relation.to_arrow_reader(batch_size)

    def _open_table_snapshot(self, request: TableReadRequest) -> TableReadSnapshot:
        cursor = self._cursor()
        reader: pa.RecordBatchReader | None = None
        params: list[Any] = []
        transaction_open = False
        failure: AdapterError | None = None
        failure_cause: AdapterError | None = None
        snapshot_digest: str | None = None
        snapshot_ref: TableReadSnapshot | None = None
        try:
            cursor.execute("BEGIN TRANSACTION")
            transaction_open = True
            table_ref = self.table_ref(request.table)
            schema_reader = self._arrow_relation_reader(
                cursor, f"SELECT * FROM {table_ref} LIMIT 0", [], 1
            )
            try:
                available_columns = frozenset(schema_reader.schema.names)
            finally:
                schema_reader.close()
            missing = sorted(request.referenced_columns - available_columns)
            if missing:
                raise AdapterError(
                    "Table snapshot references missing column(s): "
                    + ", ".join(missing)
                )

            where_sql, params = _duckdb_read_predicates(self, request.predicates)
            if request.key_column is not None:
                key = self.quote_ident(request.key_column)
                validation = cursor.execute(
                    "SELECT COUNT(*) FILTER (WHERE "
                    f"{key} IS NULL), COUNT({key}) - COUNT(DISTINCT {key}) "
                    f"FROM {table_ref}{where_sql}",
                    params,
                ).fetchone()
                null_count = int(validation[0]) if validation else 0
                duplicate_count = int(validation[1]) if validation else 0
                if null_count or duplicate_count:
                    params.clear()
                    raise AdapterError(
                        "Table snapshot key domain is invalid: "
                        f"{null_count} NULL and {duplicate_count} duplicate value(s)"
                    )

            projection = (
                "*"
                if request.columns is None
                else ", ".join(self.quote_ident(column) for column in request.columns)
            )
            reader = self._arrow_relation_reader(
                cursor,
                f"SELECT {projection} FROM {table_ref}{where_sql}"
                f"{self._order_sql(request)}",
                params,
                request.batch_size,
            )
            snapshot_reader = reader
            fingerprint = canonical_fingerprint(
                {
                    "adapter": self.adapter_type(),
                    "catalog": self.catalog,
                    "schema": self.schema,
                    "request": request._fingerprint_payload(),
                    "snapshot_nonce": uuid4().hex,
                },
                domain="dbt-ml-warehouse-table-snapshot",
                version=1,
            )

            def complete(digest: str) -> None:
                nonlocal snapshot_digest, snapshot_ref
                snapshot_digest = digest
                assert snapshot_ref is not None
                snapshot_ref._set_generation_fingerprint(
                    canonical_fingerprint(
                        {
                            "content_digest": digest,
                            "request": request._fingerprint_payload(),
                        },
                        domain="dbt-ml-warehouse-table-generation",
                        version=1,
                    )
                )

            def validate_unchanged() -> None:
                if not transaction_open:
                    raise AdapterError(
                        "DuckDB table snapshot transaction is no longer active"
                    )
                if snapshot_digest is None:
                    raise AdapterError("DuckDB table snapshot was not fully consumed")
                current_digest = self._current_table_digest(request)
                if current_digest != snapshot_digest:
                    raise TableSnapshotGenerationChangedError(
                        "DuckDB table changed during its snapshot read"
                    )

            def close() -> None:
                nonlocal transaction_open
                try:
                    # An unexhausted reader keeps the database file pinned; close it
                    # before the cursor so the file handle is actually released.
                    snapshot_reader.close()
                finally:
                    try:
                        if transaction_open:
                            cursor.execute("ROLLBACK")
                            transaction_open = False
                    finally:
                        cursor.close()

            snapshot_ref = TableReadSnapshot(
                schema=reader.schema,
                fingerprint=fingerprint,
                batches=_duckdb_arrow_batches(reader, complete),
                validate_unchanged=validate_unchanged,
                close=close,
            )
            return snapshot_ref
        except AdapterError:
            params.clear()
            if reader is not None:
                reader.close()
            if transaction_open:
                cursor.execute("ROLLBACK")
            cursor.close()
            raise
        except Exception as error:
            params.clear()
            if reader is not None:
                reader.close()
            if transaction_open:
                try:
                    cursor.execute("ROLLBACK")
                except Exception:
                    pass
            cursor.close()
            failure = AdapterError("DuckDB table snapshot could not be opened")
            failure_cause = sanitized_adapter_cause(error)
        if failure is not None:
            assert failure_cause is not None
            raise failure from failure_cause
        raise AssertionError("unreachable DuckDB table snapshot state")

    def _order_sql(self, request: TableReadRequest) -> str:
        """The ORDER BY a snapshot read and its validation re-read share.

        NULLS FIRST is explicit: DuckDB defaults to NULLS LAST and BigQuery to
        FIRST, and the contract is one order on every adapter.
        """
        if not request.order_by:
            return ""
        return " ORDER BY " + ", ".join(
            f"{self.quote_ident(column)} ASC NULLS FIRST"
            for column in request.order_by
        )

    def _current_table_digest(self, request: TableReadRequest) -> str:
        cursor = self._cursor()
        params: list[Any] = []
        reader: pa.RecordBatchReader | None = None
        transaction_open = False
        failure: AdapterError | None = None
        failure_cause: AdapterError | None = None
        result: str | None = None
        batch: pa.RecordBatch | None = None
        try:
            cursor.execute("BEGIN TRANSACTION")
            transaction_open = True
            table_ref = self.table_ref(request.table)
            where_sql, params = _duckdb_read_predicates(self, request.predicates)
            projection = (
                "*"
                if request.columns is None
                else ", ".join(self.quote_ident(column) for column in request.columns)
            )
            # The same order as the read being validated: the digest is over the
            # rows in sequence, so a re-read in storage order would disagree
            # with an ordered stream of an unchanged table.
            reader = self._arrow_relation_reader(
                cursor,
                f"SELECT {projection} FROM {table_ref}{where_sql}"
                f"{self._order_sql(request)}",
                params,
                request.batch_size,
            )
            digest = _arrow_reader_digest(reader.schema)
            for batch in reader:
                _update_arrow_digest(digest, batch)
                batch = None
            result = digest.hexdigest()
        except Exception as error:
            batch = None
            params.clear()
            failure = AdapterError(
                "DuckDB table snapshot generation could not be validated"
            )
            failure_cause = sanitized_adapter_cause(error)
        finally:
            if reader is not None:
                reader.close()
            if transaction_open:
                try:
                    cursor.execute("ROLLBACK")
                except Exception:
                    pass
            cursor.close()
        if failure is not None:
            assert failure_cause is not None
            raise failure from failure_cause
        assert result is not None
        return result

    @staticmethod
    def _abort_pending_result(connection: duckdb.DuckDBPyConnection) -> None:
        # DuckDB 2 keeps a partially fetched execute() result open. Its
        # relation and registration APIs refuse that connection until the
        # result ends; DuckDB 1 has no abort() and replaced it implicitly.
        abort = getattr(connection, "abort", None)
        if abort is not None:
            abort()

    def _register_frame(self, name: str, frame: pl.DataFrame) -> None:
        self._abort_pending_result(self.connection)
        self.connection.register(name, frame)

    def _typed_frame(self, frame: pl.DataFrame, target: str | None) -> pl.DataFrame:
        """`frame` with a type for what holds no value in any row: the type of the
        column in the table `target`, or text where there is none (issue #1140).

        A plain null column that `target` already has is left alone. DuckDB fits
        it into a column of any type, and the type comparison skips it."""
        from .untyped import duckdb_dtype, fill_untyped, has_untyped

        untyped = [name for name, dtype in frame.schema.items() if has_untyped(dtype)]
        if not untyped:
            return frame
        existing = (self._table_columns(target) if target is not None else None) or []
        shared = [name for name in untyped if name in existing and frame.schema[name].is_nested()]
        held: dict[str, pl.DataType] = {}
        if shared:
            assert target is not None
            columns = ", ".join(self.quote_ident(name) for name in shared)
            self._abort_pending_result(self.connection)
            relation = self.connection.sql(
                f"SELECT {columns} FROM {self.table_ref(target)} LIMIT 0"
            )
            held = {
                name: duckdb_dtype(dtype)
                for name, dtype in zip(shared, relation.types, strict=True)
            }
        typed = {
            name: fill_untyped(frame.schema[name], held.get(name))
            for name in untyped
            if name in shared or name not in existing
        }
        return frame.with_columns(frame[name].cast(dtype) for name, dtype in typed.items())

    def _unregister_frame(self, name: str) -> None:
        try:
            self.connection.unregister(name)
        except duckdb.TransactionException:
            # DuckDB 2 blocks unregister after a statement aborts its
            # transaction. The transaction owner will roll back and retry.
            self._deferred_unregister.add(name)

    def execute(self, sql: str, params: list[Any] | None = None) -> Any:
        if params is None:
            return self.connection.execute(sql)
        return self.connection.execute(sql, params)

    def _guard_relation_read(self, qualified: str, error: Exception) -> AdapterError:
        guarded = super()._guard_relation_read(qualified, error)
        # The one name in the query is the relation's, so the catalog error is
        # about it, or about what a view of that name reads.
        if isinstance(error, duckdb.CatalogException):
            return RelationMissingError(str(guarded))
        return guarded

    def query_df(self, sql: str, params: list[Any] | None = None) -> pl.DataFrame:
        self._abort_pending_result(self.connection)
        relation = self.connection.sql(sql, params=params)
        assert relation is not None
        return relation.pl()

    def scalar(self, sql: str, params: list[Any] | None = None) -> Any:
        row = self.execute(sql, params).fetchone()
        return row[0] if row else None

    def rows(self, sql: str, params: list[Any] | None = None) -> list[tuple[Any, ...]]:
        return cast(list[tuple[Any, ...]], self.execute(sql, params).fetchall())

    def _reset_storage_for_test(self) -> str:
        """Delete the DuckDB file for isolated adapter integration teardown."""
        if self._con is not None:
            self._close()
        path = self._resolved_path()
        if path.exists():
            path.unlink()
        return str(path)

    def list_tables(self) -> list[str]:
        return [name for name in super().list_tables() if name != DATA_VERSION_TABLE]

    def list_all_tables(self, schema: str | None = None) -> list[str]:
        rows = self.connection.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_catalog = ? AND table_schema = ? "
            "ORDER BY table_name",
            [self.catalog, schema if schema is not None else self.schema],
        ).fetchall()
        # A schema that does not exist simply has no rows here, which is the
        # empty result the guards want rather than an error.
        return [str(r[0]) for r in rows]

    def rename_table(self, old: str, new: str) -> None:
        old_ref = f"{self.schema_ref}.{self.quote_ident(old)}"
        try:
            # DuckDB DDL is transactional, so the rename either lands or does
            # not; there is no half-renamed table to reason about.
            with self._transaction():
                self.connection.execute(
                    f"ALTER TABLE {old_ref} RENAME TO {self.quote_ident(new)}"
                )
        except Exception as error:
            raise AdapterError(
                f"DuckDB could not rename '{old}' to '{new}'"
            ) from sanitized_adapter_cause(error)

    # ─── state CRUD ──────────────────────────────────────────────────────

    def fetch_state(self, scope: StateScope) -> dict[str, StateValue]:
        rows = self.connection.execute(
            f"SELECT record_key, input_fingerprint, code_version "
            f"FROM {self.schema_ref}.{self.quote_ident(_STATE_TABLE)} "
            "WHERE model_name = ? AND state_scope = ? AND target_identity = ?",
            [scope.model_name, scope.stage, scope.target_identity],
        ).fetchall()
        return {str(r[0]): StateValue(str(r[1]), str(r[2])) for r in rows}

    def upsert_state(
        self, scope: StateScope, records: Sequence[StateRecord]
    ) -> None:
        validate_state_records(records)
        if not records:
            return
        with self._transaction():
            self._upsert_state_rows(scope, records)

    def replace_state(
        self, scope: StateScope, records: Sequence[StateRecord]
    ) -> None:
        validate_state_records(records)
        with self._transaction():
            self._clear_state_rows(scope)
            self._insert_state_rows(scope, records)

    def clear_state(self, scope: StateScope) -> None:
        self._clear_state_rows(scope)

    def delete_state(self, scope: StateScope, record_keys: Sequence[str]) -> None:
        validate_state_keys(record_keys)
        self._delete_state_rows(scope, record_keys)

    def _state_frame(
        self, scope: StateScope, records: Sequence[StateRecord]
    ) -> pl.DataFrame:
        """One window of state records as a frame, for a set-based write."""
        import polars as pl

        return pl.DataFrame(
            {
                "model_name": [scope.model_name] * len(records),
                "state_scope": [scope.stage] * len(records),
                "target_identity": [scope.target_identity] * len(records),
                "record_key": [record.record_key for record in records],
                "input_fingerprint": [record.input_fingerprint for record in records],
                "code_version": [record.code_version for record in records],
            },
            schema={
                "model_name": pl.String,
                "state_scope": pl.String,
                "target_identity": pl.String,
                "record_key": pl.String,
                "input_fingerprint": pl.String,
                "code_version": pl.String,
            },
        )

    def _write_state_rows(
        self, scope: StateScope, records: Sequence[StateRecord], *, on_conflict: str
    ) -> None:
        """Insert one window of state rows in a single statement.

        This used to be `executemany`, which DuckDB runs as one execution per
        parameter set — and the engine is columnar, so per-row execution is the
        one shape it is worst at. Measured on this adapter: a 100-record window
        cost 1.24s and a 2000-record window 42.2s, degrading per row as the
        window grew, against 0.008s and 0.022s for the same rows bound as a
        frame. Advancing state was ~60% of a local embed run and is now
        immaterial. BigQuery never had this: its state writes are already one
        MERGE.
        """
        if not records:
            return
        self._register_frame("stel_state_rows", self._state_frame(scope, records))
        try:
            self.connection.execute(
                f"""
                INSERT INTO {self.schema_ref}.{self.quote_ident(_STATE_TABLE)} (
                    model_name, state_scope, target_identity, record_key,
                    input_fingerprint, code_version, last_run_at
                )
                SELECT
                    model_name, state_scope, target_identity, record_key,
                    input_fingerprint, code_version, current_timestamp
                FROM stel_state_rows
                {on_conflict}
                """
            )
        finally:
            self._unregister_frame("stel_state_rows")

    _STATE_ON_CONFLICT = """
            ON CONFLICT (
                model_name, state_scope, target_identity, record_key
            ) DO UPDATE SET
                input_fingerprint = excluded.input_fingerprint,
                code_version = excluded.code_version,
                last_run_at  = excluded.last_run_at
    """

    def _upsert_state_rows(
        self, scope: StateScope, records: Sequence[StateRecord]
    ) -> None:
        self._write_state_rows(scope, records, on_conflict=self._STATE_ON_CONFLICT)

    def _insert_state_rows(
        self, scope: StateScope, records: Sequence[StateRecord]
    ) -> None:
        # `replace_state` clears the scope first, so there is nothing to
        # conflict with and the plain insert is correct here.
        self._write_state_rows(scope, records, on_conflict="")

    def _clear_state_rows(self, scope: StateScope) -> None:
        self.connection.execute(
            f"DELETE FROM {self.schema_ref}.{self.quote_ident(_STATE_TABLE)} "
            "WHERE model_name = ? AND state_scope = ? AND target_identity = ?",
            [scope.model_name, scope.stage, scope.target_identity],
        )

    def _delete_state_rows(
        self, scope: StateScope, record_keys: Sequence[str]
    ) -> None:
        if not record_keys:
            return
        placeholders = ", ".join("?" for _ in record_keys)
        self.connection.execute(
            f"DELETE FROM {self.schema_ref}.{self.quote_ident(_STATE_TABLE)} "
            "WHERE model_name = ? AND state_scope = ? AND target_identity = ? "
            f"AND record_key IN ({placeholders})",
            [scope.model_name, scope.stage, scope.target_identity, *record_keys],
        )

    # ─── paged state reconciliation (issue #153) ─────────────────────────

    def _fetch_state_subset(
        self, scope: StateScope, record_keys: Sequence[str]
    ) -> dict[str, StateValue]:
        placeholders = ", ".join("?" for _ in record_keys)
        rows = self.connection.execute(
            f"SELECT record_key, input_fingerprint, code_version "
            f"FROM {self.schema_ref}.{self.quote_ident(_STATE_TABLE)} "
            "WHERE model_name = ? AND state_scope = ? AND target_identity = ? "
            f"AND record_key IN ({placeholders})",
            [scope.model_name, scope.stage, scope.target_identity, *record_keys],
        ).fetchall()
        return {str(r[0]): StateValue(str(r[1]), str(r[2])) for r in rows}

    def _relation_absence_sql(
        self, cursor_conn: Any, probe: StateAbsenceProbe
    ) -> tuple[str, list[Any]]:
        """The `AND NOT EXISTS (...)` clause for a relation probe and its bound
        parameters, in placeholder order."""
        probe_ref = self.table_ref(probe.table)
        probe_key = self.quote_ident(probe.key_column)
        try:
            cursor_conn.execute(f"SELECT {probe_key} FROM {probe_ref} LIMIT 0")
        except duckdb.Error:
            raise AdapterError(
                "State absence probe relation "
                f"'{probe.table}.{probe.key_column}' is unavailable"
            ) from None
        if probe.predicates:
            described = cursor_conn.execute(f"SELECT * FROM {probe_ref} LIMIT 0")
            probe.require_predicate_columns(str(column[0]) for column in described.description)
        # `record_key` is always a VARCHAR, because state keys are the
        # stringified id. The probe column need not be -- a numeric id is a
        # supported contract for embed -- so the cast keeps the comparison on
        # the same normalization the keys were written with, rather than
        # relying on implicit coercion (issue #428).
        #
        # A partitioned publisher's probe keeps only the rows it reads (issue
        # #764), so a key whose row moved to another partition counts as absent.
        # The predicates ride on the probe's own subquery, which is what lets
        # NOT EXISTS see a moved row as missing rather than as present elsewhere.
        clauses, params = _duckdb_read_clauses(self, probe.predicates, qualifier="probe.")
        extra = "".join(f" AND {clause}" for clause in clauses)
        sql = (
            f" AND NOT EXISTS (SELECT 1 FROM {probe_ref} AS probe "
            f"WHERE CAST(probe.{probe_key} AS VARCHAR) = state.record_key{extra})"
        )
        return sql, params

    def _open_state_page_reader(self, request: StatePageRequest) -> StatePageReader:
        # A dedicated cursor holds one read transaction open for the reader's
        # lifetime, so every page observes the same MVCC snapshot even while
        # the main connection mutates state between pages.
        cursor_conn = self.connection.cursor()
        transaction_open = False
        try:
            cursor_conn.execute("BEGIN TRANSACTION")
            transaction_open = True
            state_ref = f"{self.schema_ref}.{self.quote_ident(_STATE_TABLE)}"
            absence_sql = ""
            probe_params: list[Any] = []
            # Bound separately rather than narrowed in place: each form
            # compiles a different predicate.
            scope_probe = (
                request.absent_from
                if isinstance(request.absent_from, StateScopeAbsenceProbe)
                else None
            )
            relation_probe = (
                request.absent_from
                if isinstance(request.absent_from, StateAbsenceProbe)
                else None
            )
            if relation_probe is not None and relation_probe.as_of is not None:
                # DuckDB has no time travel, so it cannot judge absence against a
                # pinned instant. Refusing beats silently judging the live table.
                raise AdapterError(
                    "DuckDB cannot judge state absence as of a pinned snapshot"
                )
            if scope_probe is not None:
                # Absence from another slice of the same table (issue #635).
                # No CAST: both sides are `record_key`. The snapshot is the
                # enclosing transaction, which already covers the probe.
                absence_sql = (
                    f" AND NOT EXISTS (SELECT 1 FROM {state_ref} AS probe "
                    "WHERE probe.model_name = ? AND probe.state_scope = ? "
                    "AND probe.target_identity = ? "
                    "AND probe.record_key = state.record_key)"
                )
            elif relation_probe is not None:
                absence_sql, probe_params = self._relation_absence_sql(
                    cursor_conn, relation_probe
                )
            nonce = uuid4().hex
            scope = request.scope

            def fetch(cursor_value: str | None) -> StatePage:
                last_key = decode_state_cursor(cursor_value, nonce)
                key_sql = " AND state.record_key > ?" if last_key is not None else ""
                params: list[Any] = [
                    scope.model_name,
                    scope.stage,
                    scope.target_identity,
                ]
                if last_key is not None:
                    params.append(last_key)
                if relation_probe is not None:
                    params.extend(probe_params)
                if scope_probe is not None:
                    params.extend(
                        [
                            scope_probe.scope.model_name,
                            scope_probe.scope.stage,
                            scope_probe.scope.target_identity,
                        ]
                    )
                try:
                    rows = cursor_conn.execute(
                        "SELECT state.record_key, state.input_fingerprint, "
                        "state.code_version, state.last_run_at "
                        f"FROM {state_ref} AS state "
                        "WHERE state.model_name = ? AND state.state_scope = ? "
                        f"AND state.target_identity = ?{key_sql}{absence_sql} "
                        "ORDER BY state.record_key LIMIT ?",
                        [*params, request.page_size],
                    ).fetchall()
                except duckdb.Error:
                    raise AdapterError("DuckDB state page read failed") from None
                records = tuple(
                    StatePageRecord(str(r[0]), str(r[1]), str(r[2]), r[3])
                    for r in rows
                )
                next_cursor = (
                    encode_state_cursor(nonce, records[-1].record_key)
                    if len(records) == request.page_size
                    else None
                )
                return StatePage(records=records, next_cursor=next_cursor)

            def close() -> None:
                nonlocal transaction_open
                try:
                    if transaction_open:
                        cursor_conn.execute("ROLLBACK")
                        transaction_open = False
                finally:
                    cursor_conn.close()

            return StatePageReader(
                page_size=request.page_size, fetch=fetch, close=close
            )
        except BaseException:
            if transaction_open:
                try:
                    cursor_conn.execute("ROLLBACK")
                except duckdb.Error:
                    pass
            cursor_conn.close()
            raise

    def _replace_state_scope(
        self,
        scope: StateScope,
        record_batches: Iterator[Sequence[StateRecord]],
        fence: StateScopeFence | None,
    ) -> int:
        total = 0
        try:
            with self._transaction():
                if fence is not None:
                    self._verify_state_fence(scope, fence)
                self._clear_state_rows(scope)
                for batch in record_batches:
                    self._insert_state_rows(scope, batch)
                    total += len(batch)
        except duckdb.ConstraintException:
            raise AdapterError(
                "State scope replacement contains duplicate record keys "
                "across batches"
            ) from None
        return total

    def _verify_state_fence(self, scope: StateScope, fence: StateScopeFence) -> None:
        # Self-assignment write instead of a plain read: touching the ledger
        # row makes this transaction conflict with any concurrent authority
        # reassignment, so a stale fence cannot commit alongside recovery.
        ledger_ref = f"{self.schema_ref}.{self.quote_ident(SERVING_LEDGER_TABLE)}"
        try:
            row = self.connection.execute(
                f"UPDATE {ledger_ref} SET fencing_token = fencing_token "
                "WHERE model_name = ? AND stage = ? AND target_identity = ? "
                "AND publication_id = ? AND fencing_token = ?",
                [
                    scope.model_name,
                    scope.stage,
                    scope.target_identity,
                    fence.publication_id,
                    fence.fencing_token,
                ],
            ).fetchone()
        except duckdb.CatalogException:
            raise StaleStateFenceError(
                "Fenced state replacement requires a serving ledger, and this "
                "schema has none"
            ) from None
        changed = int(row[0]) if row else 0
        if changed != 1:
            raise StaleStateFenceError(
                "Serving publication authority was reassigned; state scope "
                "replacement aborted without mutation"
            )

    # ─── internals ───────────────────────────────────────────────────────

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self.connection.execute("BEGIN TRANSACTION")
        try:
            yield
            self.connection.execute("COMMIT")
        except BaseException as error:
            try:
                self.connection.execute("ROLLBACK")
            except Exception as rollback_error:
                error.add_note(
                    f"Failed to roll back DuckDB transaction: {rollback_error}"
                )
            self._cleanup_deferred_unregister(error)
            raise

    def _cleanup_deferred_unregister(self, error: BaseException) -> None:
        for name in self._deferred_unregister:
            try:
                self.connection.unregister(name)
            except Exception:
                error.add_note("Failed to unregister a DuckDB temporary frame")
        self._deferred_unregister.clear()

    def _resolved_path(self) -> Path:
        config = self.config
        assert isinstance(config, DuckDBWarehouseConfig)
        assert not config.is_motherduck, "MotherDuck targets have no local path"
        path = config.path
        if path.is_absolute() or self.project_dir is None:
            return path.resolve()
        return (self.project_dir / path).resolve()
