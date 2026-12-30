"""BigQuery warehouse adapter (issue #83).

Materializes stel tables into a BigQuery dataset; incremental state lives
in the same dataset (`stel_state`), so a project can run against BigQuery
with no DuckDB involvement in materialization or state.

The google-cloud-bigquery dependency is an optional extra — this module
imports lazily so the adapter registers without it and fails with an
install hint only when actually used:

    pip install 'stel[bigquery]'

DataFrames travel as Parquet load jobs (polars → parquet bytes → load), so
column matching is by name and never positional. Queries use positional `?`
parameters, converted to BigQuery query parameters here.
"""
from __future__ import annotations

import io
import logging
import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import wraps
from itertools import pairwise
from pathlib import Path
from typing import Any, Concatenate, Literal, cast
from urllib.parse import quote
from uuid import uuid4

import polars as pl
import pyarrow as pa
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, PydanticCustomError, core_schema

from ..config.identifiers import DEFAULT_SCHEMA_NAME
from ..config.profile import WarehouseConfig
from ..credentials import (
    CredentialFreeUrl,
    CredentialReference,
    CredentialResolutionError,
)
from ..hashing import canonical_fingerprint
from ..interrupts import check_interruption, defer_interrupts, interruption_requested
from ..logging_setup import REPORTER_ECHO_EXTRA
from ..progress import get_reporter
from ..sql_models import (
    BIGQUERY_RULES,
    SqlModelError,
    build_key_check_sql,
    validate_single_select,
)
from ..timing import PhaseTimings
from .base import (
    LAYOUT_MEMBERSHIP_LIMIT,
    NO_LAYOUT_PRUNING,
    SERVING_LEDGER_TABLE,
    STAGING_TABLE_PREFIX,
    WRITER_CLAIM_TABLE,
    AdapterCapabilityError,
    AdapterError,
    LayoutPruningColumns,
    ReadPredicate,
    ReadPredicateOperator,
    SnapshotResumePoint,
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
    WarehouseIdentity,
    change_predicate,
    decode_state_cursor,
    encode_state_cursor,
    find_type_drift,
    plan_schema_change,
    sanitized_adapter_cause,
    staging_table_name,
    validate_incremental_keys,
    validate_state_keys,
    validate_state_records,
    validate_update_when_changed_columns,
)
from .base import STATE_TABLE as _STATE_TABLE
from .base import SYNC_WATERMARK_TABLE as _SYNC_WATERMARK_TABLE
from .bigquery_writer import BigQueryWriterClaim, release_writer_claim, writer_claim_status
from .data_version import DATA_VERSION_TABLE
from .errors import RelationMissingError
from .registry import register

log = logging.getLogger(__name__)

_INSTALL_HINT = (
    "BigQuery support requires google-cloud-bigquery. "
    "Install it with: pip install 'stel[bigquery]'"
)
_STORAGE_INSTALL_HINT = (
    "BigQuery streaming reads require google-cloud-bigquery-storage. "
    "Install it with: pip install 'stel[bigquery]'"
)


def _adc_file_path() -> Path | None:
    """The credentials file google.auth's ADC lookup would load, or None.

    ``GOOGLE_APPLICATION_CREDENTIALS`` wins, then gcloud's documented
    well-known file (``CLOUDSDK_CONFIG``, else ``%APPDATA%\\gcloud`` on
    Windows, else ``~/.config/gcloud``). Resolved here — never by asking
    gcloud — so loading ADC needs no subprocess (issue #365).
    """
    explicit = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if explicit:
        path = Path(explicit)
        return path if path.is_file() else None
    config_dir = os.environ.get("CLOUDSDK_CONFIG")
    if config_dir:
        gcloud_dir = Path(config_dir)
    elif os.name == "nt":
        appdata = os.environ.get("APPDATA")
        gcloud_dir = (
            Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        ) / "gcloud"
    else:
        gcloud_dir = Path.home() / ".config" / "gcloud"
    path = gcloud_dir / "application_default_credentials.json"
    return path if path.is_file() else None


def _log_publication(
    operation: str,
    table_ref: str,
    job: Any,
    *,
    key: str | None = None,
) -> None:
    """Emit safe, structured telemetry for one incremental publication job
    (issue #292). The BigQuery job id, bytes processed, and DML-affected row
    count let an operator match stel's own jobs against BigQuery job history
    and INFORMATION_SCHEMA, distinguishing many tiny stel flushes from an
    overlapping external orchestrator run. Only job-level statistics and the
    output relation are surfaced — never SQL text or row values.

    Sent to both verbose channels: the `stel` INFO log (which a captured
    orchestrator run reads) and the progress reporter (which owns an interactive
    TTY). Both are live at once on a TTY since issue #403, so the log record is
    marked as a reporter echo and dropped there — the reporter's own
    `[publish]` line is the one that prints, deferred past any live bar."""
    message = (
        f"published {operation}: table={table_ref} "
        f"job_id={getattr(job, 'job_id', None)} "
        f"rows_affected={getattr(job, 'num_dml_affected_rows', None)} "
        f"bytes_processed={getattr(job, 'total_bytes_processed', None)}"
        + (f" key={key}" if key else "")
    )
    log.info("%s", message, extra=REPORTER_ECHO_EXTRA)
    get_reporter().publication(message)


_STATE_MIGRATION_PREFIX = f"{STAGING_TABLE_PREFIX}state_migration_v2__"
# Above this many records, `_merge_state` stages the set via a Parquet load and
# one MERGE instead of passing it inline as array query parameters — whose single
# request grows with the record count and fails at scale (issue #256). Below it,
# the inline MERGE is kept: fewer round trips, no staging table.
_STATE_MERGE_INLINE_MAX = 5000
# Rows per Parquet load when staging a large state set (bounds peak memory).
_STATE_MERGE_LOAD_BATCH = 20000
# Keys per request for the array-parameter delete/fetch paths, so a large key
# set is split across bounded requests instead of one that fails at scale (#260).
_KEY_REQUEST_BATCH = 5000


def _chunked(items: Sequence[Any], size: int) -> Iterator[list[Any]]:
    for start in range(0, len(items), size):
        yield list(items[start : start + size])
_STATE_V1_COLUMNS = (
    ("model_name", "STRING", "REQUIRED"),
    ("document_id", "STRING", "REQUIRED"),
    ("content_hash", "STRING", "REQUIRED"),
    ("code_version", "STRING", "REQUIRED"),
    ("last_run_at", "TIMESTAMP", "REQUIRED"),
)
_STATE_V2_COLUMNS = (
    ("model_name", "STRING", "REQUIRED"),
    ("state_scope", "STRING", "REQUIRED"),
    ("target_identity", "STRING", "REQUIRED"),
    ("record_key", "STRING", "REQUIRED"),
    ("input_fingerprint", "STRING", "REQUIRED"),
    ("code_version", "STRING", "REQUIRED"),
    ("last_run_at", "TIMESTAMP", "REQUIRED"),
)
# Every state write is a MERGE joining on exactly these four columns, in this
# order (issue #431). An unclustered stel_state scans the whole table per
# MERGE -- on a 2.36M-row production table, measured at 404MB billed per
# write, 4,413 writes, 99.7% of one publish's BigQuery bill. Clustering on
# the join-key prefix is the fix BigQuery's own MERGE-pruning is built for;
# no partitioning column exists here (model_name is a STRING, and BigQuery
# native partitioning wants DATE/TIMESTAMP/DATETIME/INT64-range) and nothing
# in the read or write paths filters by last_run_at, so partitioning on it
# would add metadata overhead for no pruning benefit -- clustering alone is
# the effective fix and #431's own sibling measurement confirms it.
_STATE_CLUSTER_FIELDS = (
    "model_name",
    "state_scope",
    "target_identity",
    "record_key",
)


def _bigquery() -> Any:
    try:
        from google.cloud import bigquery
    except ImportError as e:
        raise AdapterError(_INSTALL_HINT) from e
    return bigquery


# Profile spelling -> `ArrowSerializationOptions.CompressionCodec` member.
# Resolved by name at call time because the enum lives on the lazily imported
# storage module, which a core-only install does not have (issue #454).
_ARROW_BUFFER_COMPRESSION = {"lz4": "LZ4_FRAME", "zstd": "ZSTD"}

# A segmented snapshot read (issue #614) is cut into segments of this many rows
# by key. Each segment is its own read session, so it has to finish inside
# BigQuery's six-hour session limit on its own: at the slowest page rate the
# incident measured, 250k rows is about ten pages, well inside that.
_SEGMENT_ROWS = 250_000
# Time travel keeps 2 to 7 days, depending on the table's setting. A resume point
# older than this may already be gone, so a resume past it starts over with a
# fresh point rather than failing partway through a publish.
_RESUME_SNAPSHOT_MAX_AGE = timedelta(hours=48)
# Key columns a segment boundary can be written as a literal for, and the
# BigQuery type each one is reported as.
_SEGMENT_KEY_TYPES = {"INTEGER": "INT64", "INT64": "INT64", "STRING": "STRING"}
_UNQUOTED_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _storage_table_path(table_id: str) -> str:
    """The Storage Read resource path for a `project.dataset.table` id.

    Split from the right: a dataset or table name cannot contain a dot, but a
    legacy domain-scoped project id (`example.com:proj`) can (issue #899).
    """
    project, dataset, table = table_id.rsplit(".", 2)
    return f"projects/{project}/datasets/{dataset}/tables/{table}"


def _segment_literal(value: str, key_type: str) -> str:
    """A boundary value as a row-restriction literal.

    Callers have already refused any value this cannot write safely, so this
    only renders: integers as numbers, strings with their quote and backslash
    escaped.
    """
    if key_type == "INT64":
        return str(int(value))
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def _predicate_literal(value: Any, column_type: str | None) -> str | None:
    """One predicate value as a row-restriction literal, or None when it cannot
    be written so that it selects exactly what the bound query parameter would.

    A restriction takes literals, not parameters, so the pairing is narrow on
    purpose: only a Python type the column's own type accepts, and no string
    with a control character. Anything else keeps the query path, which binds
    the value and so keeps whatever behavior (or error) it had before.
    """
    kind = type(value)
    if kind is bool:
        return str(value).upper() if column_type in ("BOOLEAN", "BOOL") else None
    if kind is int:
        if column_type in ("INTEGER", "INT64", "FLOAT", "FLOAT64"):
            return str(value)
        return None
    if kind is float:
        return repr(value) if column_type in ("FLOAT", "FLOAT64") else None
    if kind is str:
        if column_type != "STRING" or any(ord(char) < 32 for char in value):
            return None
        escaped = value.replace("\\", "\\\\").replace("'", "\\'")
        return f"'{escaped}'"
    if kind is date:
        return f"DATE '{value.isoformat()}'" if column_type == "DATE" else None
    if kind is datetime:
        if column_type == "DATETIME" and value.tzinfo is None:
            return f"DATETIME '{value.isoformat(sep=' ')}'"
        if column_type == "TIMESTAMP":
            # A naive value is UTC, as the client serializes it for a parameter.
            instant = value.replace(tzinfo=UTC) if value.tzinfo is None else value
            return f"TIMESTAMP '{instant.astimezone(UTC).isoformat(sep=' ')}'"
    return None


def _predicate_restrictions(
    predicates: Sequence[ReadPredicate], column_types: Mapping[str, str]
) -> list[str] | None:
    """The predicates as row-restriction clauses (ANDed by the caller), or None
    when any one of them cannot be written as one. Empty for no predicates."""
    clauses: list[str] = []
    for predicate in predicates:
        if not _UNQUOTED_IDENTIFIER.match(predicate.column):
            return None
        column = predicate.column
        column_type = column_types.get(column)
        operator = predicate.operator
        if operator is ReadPredicateOperator.IS_NULL:
            clauses.append(f"{column} IS NULL")
        elif operator is ReadPredicateOperator.IS_NOT_NULL:
            clauses.append(f"{column} IS NOT NULL")
        elif operator in (ReadPredicateOperator.IN, ReadPredicateOperator.NOT_IN):
            members = [
                _predicate_literal(item, column_type)
                for item in cast(tuple[Any, ...], predicate.value)
            ]
            if any(member is None for member in members):
                return None
            keyword = "IN" if operator is ReadPredicateOperator.IN else "NOT IN"
            clauses.append(f"{column} {keyword} ({', '.join(cast(list[str], members))})")
        else:
            literal = _predicate_literal(predicate.value, column_type)
            if literal is None:
                return None
            clauses.append(f"{column} {_READ_BINARY_OPERATORS[operator]} {literal}")
    return clauses


def _predicates_identity(predicates: Sequence[ReadPredicate]) -> str:
    """What a resume point records about the filter it was cut under; "" for an
    unfiltered read, which is what every point written before this was."""
    if not predicates:
        return ""
    return canonical_fingerprint(
        {"predicates": [predicate._fingerprint_payload() for predicate in predicates]},
        domain="dbt-ml-warehouse-snapshot-predicates",
        version=1,
    )


def _segment_restriction(
    key_column: str,
    key_type: str,
    boundaries: tuple[str, ...],
    index: int,
    predicate_clauses: Sequence[str],
) -> str | None:
    """The row restriction selecting segment `index`, or None for the only segment
    of an unfiltered, unpartitioned read. Segment `i` holds keys in
    [boundaries[i-1], boundaries[i]) with the first segment open below and the
    last open above, among the rows the predicates keep."""
    clauses: list[str] = list(predicate_clauses)
    if index > 0:
        lower = _segment_literal(boundaries[index - 1], key_type)
        clauses.append(f"{key_column} >= {lower}")
    if index < len(boundaries):
        upper = _segment_literal(boundaries[index], key_type)
        clauses.append(f"{key_column} < {upper}")
    return " AND ".join(clauses) or None


def _snapshot_point_is_recent(snapshot_time: str) -> bool:
    """Whether a segmented read's instant is young enough to still be reachable
    by time travel, and parses at all."""
    try:
        taken = datetime.fromisoformat(snapshot_time)
    except ValueError:
        return False
    if taken.tzinfo is None:
        return False
    return datetime.now(UTC) - taken <= _RESUME_SNAPSHOT_MAX_AGE


def _boundaries_are_writable(boundaries: list[str], key_type: str) -> bool:
    """Whether every boundary can be written as a restriction literal and the
    list is strictly ascending, so the segments partition the key domain with
    no gap and no overlap."""
    if key_type == "INT64":
        try:
            values = [int(value) for value in boundaries]
        except ValueError:
            return False
        return all(a < b for a, b in pairwise(values))
    if any(ord(char) < 32 for value in boundaries for char in value):
        return False
    return all(a < b for a, b in pairwise(boundaries))


def _bigquery_storage() -> Any:
    try:
        from google.cloud import bigquery_storage
    except ImportError as e:
        raise AdapterError(_STORAGE_INSTALL_HINT) from e
    return bigquery_storage


def _not_found_error() -> type[Exception]:
    try:
        from google.api_core.exceptions import NotFound
    except ImportError as e:
        raise AdapterError(_INSTALL_HINT) from e
    return NotFound


def _forbidden_error() -> type[Exception]:
    try:
        from google.api_core.exceptions import Forbidden
    except ImportError as e:
        raise AdapterError(_INSTALL_HINT) from e
    return Forbidden


# dbt-bigquery's default scopes, kept identical so profiles port over unchanged.
DEFAULT_SCOPES = (
    "https://www.googleapis.com/auth/bigquery",
    "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/drive",
)

AuthMethod = Literal["oauth", "service-account", "service-account-json", "oauth-secrets"]
_ENV_REFERENCE_JSON_PATTERN = (
    r"^\{\{[ \t]*env_var\([ \t]*(['\"])[A-Za-z_][A-Za-z0-9_]*"
    r"\1[ \t]*\)[ \t]*\}\}$"
)


class _ProtectedBigQueryInput:
    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value

    def __repr__(self) -> str:
        return "<redacted>"

    __str__ = __repr__

    def take(self) -> Any:
        value = self.value
        self.value = None
        return value


class BigQueryWarehouseConfig(WarehouseConfig):
    """Non-secret fields mirror dbt-bigquery's profile. Secret-bearing fields
    accept only an exact ``env_var()`` reference, which remains opaque until
    native credential construction. `method:` may be omitted and is inferred
    from the selected auth fields.

    profiles.yml:

    warehouse:
      type: bigquery
      project: my-gcp-project
      dataset: stel              # `schema:` works too
      location: US               # optional BigQuery region
      keyfile: ./sa.json         # service-account file auth; omit for ADC
    """

    type: Literal["bigquery"] = "bigquery"
    project: str
    schema_name: str = Field(
        default=DEFAULT_SCHEMA_NAME,
        validation_alias=AliasChoices("dataset", "schema", "schema_name"),
        serialization_alias="schema",
    )
    location: str | None = None
    relation_schemas: dict[str, str] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("relation_datasets", "relation_schemas"),
    )

    # ─── auth (dbt-bigquery parity) ───────────────────────────────────────
    method: AuthMethod | None = None
    # A path field takes a path or an exact `{{ env_var('NAME') }}`, which
    # `prepare_profile_input` has already turned into a reference. Path is
    # tried first, left to right: in Pydantic's default smart mode a bare
    # word such as `rsa_key` matched the reference branch's environment-name
    # check and was read as a variable (issue #1003, ALE-1070).
    keyfile: Path | CredentialReference | None = Field(
        default=None,
        repr=False,
        exclude=True,
        union_mode="left_to_right",
    )
    keyfile_json: CredentialReference | None = Field(
        default=None,
        repr=False,
        exclude=True,
    )
    token: CredentialReference | None = Field(
        default=None,
        repr=False,
        exclude=True,
    )
    refresh_token: CredentialReference | None = Field(
        default=None,
        repr=False,
        exclude=True,
    )
    client_id: str | None = None
    client_secret: CredentialReference | None = Field(
        default=None,
        repr=False,
        exclude=True,
    )
    token_uri: CredentialReference | CredentialFreeUrl | None = Field(
        default=None,
        repr=False,
        exclude=True,
    )
    impersonate_service_account: str | None = None
    scopes: list[str] = Field(default_factory=lambda: list(DEFAULT_SCOPES))

    # ─── execution / billing (dbt-bigquery parity) ────────────────────────
    execution_project: str | None = None
    quota_project: str | None = None
    priority: Literal["interactive", "batch"] | None = None
    maximum_bytes_billed: int | None = None
    job_retries: int = 1
    job_retry_deadline_seconds: float | None = None
    job_creation_timeout_seconds: float | None = None
    job_execution_timeout_seconds: float | None = None
    # Target-scoped physical-layout policy. The adapter validates and merges
    # this mapping before source discovery; model-level warehouse_options win.
    warehouse_defaults: dict[str, Any] = Field(default_factory=dict)

    # ─── Storage Read transfer (issue #454) ───────────────────────────────
    # Compresses the Arrow buffers a read session streams. Off by default and
    # deliberately not inferred: compression trades wire bytes for client CPU,
    # so a read already dominated by decode gets *slower* under it, and stel
    # knows neither the client's CPU headroom nor the network to BigQuery.
    # `seconds_read_transfer` against `seconds_read_decode` is the measurement
    # that decides it -- see docs/reference.md.
    #
    # This is the Arrow-native mechanism, not `response_compression_codec`:
    # only this one offers ZSTD (what Google's guidance recommends), and
    # exposing both would let a profile request the combination the service
    # rejects.
    storage_read_compression: Literal["none", "lz4", "zstd"] = "none"

    @classmethod
    def __get_pydantic_core_schema__(
        cls,
        source_type: Any,
        handler: GetCoreSchemaHandler,
    ) -> CoreSchema:
        model_schema = handler(source_type)
        return core_schema.chain_schema(
            [
                core_schema.no_info_plain_validator_function(
                    _ProtectedBigQueryInput,
                    json_schema_input_schema=model_schema,
                ),
                core_schema.no_info_plain_validator_function(
                    cls._prepare_model_input,
                    json_schema_input_schema=model_schema,
                ),
                model_schema,
            ]
        )

    @classmethod
    def __get_pydantic_json_schema__(
        cls,
        schema: CoreSchema,
        handler: GetJsonSchemaHandler,
    ) -> JsonSchemaValue:
        json_schema = handler(schema)
        resolved = handler.resolve_ref_schema(json_schema)
        properties = resolved.get("properties", {})
        for field_name in (
            "client_secret",
            "keyfile",
            "keyfile_json",
            "refresh_token",
            "token",
            "token_uri",
        ):
            property_schema = properties.get(field_name, {})
            for candidate in property_schema.get("anyOf", ()):
                if candidate.get("format") == "password":
                    candidate["pattern"] = _ENV_REFERENCE_JSON_PATTERN
                    candidate["description"] = (
                        "Exact {{ env_var('NAME') }} credential reference"
                    )
        return json_schema

    @classmethod
    def _prepare_model_input(cls, wrapped: _ProtectedBigQueryInput) -> Any:
        raw = wrapped.take()
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise PydanticCustomError(
                "bigquery_config",
                "BigQuery warehouse config must be a mapping",
            )
        try:
            return cls.prepare_profile_input(raw)
        except (TypeError, ValueError) as error:
            raise PydanticCustomError(
                "protected_bigquery_config",
                "{message}",
                {"message": str(error)},
            ) from None

    @classmethod
    def prepare_profile_input(cls, raw: Mapping[str, Any]) -> dict[str, Any]:
        prepared = dict(raw)
        if "warehouse_defaults" in prepared:
            prepared["warehouse_defaults"] = _prepare_warehouse_defaults_input(
                prepared["warehouse_defaults"]
            )
        for field_name in (
            "keyfile_json",
            "token",
            "refresh_token",
            "client_secret",
        ):
            value = prepared.get(field_name)
            if value is None or isinstance(value, CredentialReference):
                continue
            try:
                prepared[field_name] = (
                    CredentialReference.from_env_var_expression(value)
                )
            except (TypeError, ValueError):
                raise ValueError(
                    f"`{field_name}` must be an exact "
                    "{{ env_var('NAME') }} reference with no default; move "
                    "literal credentials to an environment variable"
                ) from None

        for field_name in ("keyfile", "token_uri"):
            value = prepared.get(field_name)
            if value is None or isinstance(value, CredentialReference):
                continue
            if isinstance(value, str) and (
                "{{" in value or "env_var(" in value
            ):
                try:
                    prepared[field_name] = (
                        CredentialReference.from_env_var_expression(value)
                    )
                except (TypeError, ValueError):
                    raise ValueError(
                        f"`{field_name}` environment configuration must be an "
                        "exact {{ env_var('NAME') }} reference with no default"
                    ) from None

        token_uri = prepared.get("token_uri")
        if isinstance(token_uri, str):
            prepared["token_uri"] = _validate_token_uri(token_uri)
        return prepared

    @model_validator(mode="after")
    def _resolve_auth_method(self) -> BigQueryWarehouseConfig:
        if self.keyfile is not None and self.keyfile_json is not None:
            raise ValueError("set either `keyfile` or `keyfile_json`, not both")

        oauth_values = (
            self.token,
            self.refresh_token,
            self.client_id,
            self.client_secret,
            self.token_uri,
        )
        has_oauth_values = any(value is not None for value in oauth_values)
        if (self.keyfile is not None or self.keyfile_json is not None) and (
            has_oauth_values
        ):
            raise ValueError(
                "service-account and OAuth credential fields cannot be combined"
            )

        inferred: AuthMethod
        if self.keyfile is not None:
            inferred = "service-account"
        elif self.keyfile_json is not None:
            inferred = "service-account-json"
        elif has_oauth_values:
            inferred = "oauth-secrets"
        else:
            inferred = "oauth"
        if self.method is None:
            self.method = inferred

        if self.method == "service-account" and self.keyfile is None:
            raise ValueError("method 'service-account' requires `keyfile`")
        if self.method == "service-account-json" and self.keyfile_json is None:
            raise ValueError("method 'service-account-json' requires `keyfile_json`")
        if self.method == "oauth-secrets":
            refresh_values = (
                self.refresh_token,
                self.client_id,
                self.client_secret,
                self.token_uri,
            )
            has_refresh_set = all(value is not None for value in refresh_values)
            has_partial_refresh_set = any(
                value is not None for value in refresh_values
            ) and not has_refresh_set
            if has_partial_refresh_set or (
                self.token is None and not has_refresh_set
            ):
                raise ValueError(
                    "method 'oauth-secrets' requires `token`, or all of "
                    "`refresh_token`, `client_id`, `client_secret`, `token_uri`"
                )

        if self.method != inferred:
            raise ValueError(
                f"method '{self.method}' conflicts with the credential fields "
                f"provided (which imply '{inferred}')"
            )
        return self

    @model_validator(mode="after")
    def _validate_warehouse_defaults(self) -> BigQueryWarehouseConfig:
        try:
            _bigquery_default_options(
                self.warehouse_defaults,
                target_name="target",
                schema_name=self.schema_name,
                model_name="model",
            )
        except ValueError as error:
            raise ValueError(str(error)) from None
        return self

    def absolutize(self, project_dir: Path) -> BigQueryWarehouseConfig:
        if self.keyfile is None or isinstance(
            self.keyfile, CredentialReference
        ):
            return self
        return self.model_copy(
            update={"keyfile": (project_dir / self.keyfile).resolve()}
        )

    def storage_location(self) -> str:
        return f"{self.project}.{self.schema_name}"

    def catalog_name(self) -> str:
        return self.project


def _validate_token_uri(value: str) -> CredentialFreeUrl:
    return CredentialFreeUrl(value)


class BigQueryPartitionRange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: int
    end: int
    interval: int = Field(gt=0)


class BigQueryPartitionBy(BaseModel):
    """Mirrors dbt-bigquery's `partition_by` resource config: a time column
    (timestamp/date/datetime + granularity), an integer-range column
    (int64 + range), or ingestion time when `field` is omitted."""

    model_config = ConfigDict(extra="forbid")

    field: str | None = None
    data_type: Literal["timestamp", "date", "datetime", "int64"] = "date"
    granularity: Literal["hour", "day", "month", "year"] = "day"
    range: BigQueryPartitionRange | None = None

    @model_validator(mode="after")
    def _validate_shape(self) -> BigQueryPartitionBy:
        if self.data_type == "int64":
            if self.field is None:
                raise ValueError("int64 partitioning requires `field`")
            if self.range is None:
                raise ValueError(
                    "int64 partitioning requires `range` (start/end/interval)"
                )
        elif self.range is not None:
            raise ValueError("`range` applies only to `data_type: int64`")
        if self.data_type == "date" and self.granularity == "hour":
            raise ValueError("date columns cannot partition by hour granularity")
        return self


_LABEL_KEY_RE = re.compile(r"^[a-z][a-z0-9_-]{0,62}$")
_LABEL_VALUE_RE = re.compile(r"^[a-z0-9_-]{0,63}$")
# BigLake Cloud Resource connection identifier (issue #163). Accepts the
# `project.region.name` short form and the `projects/…/locations/…/connections/…`
# resource path; the character class deliberately excludes backticks, quotes,
# whitespace, and statement punctuation so a connection value cannot break out of
# the backtick-quoted identifier in `WITH CONNECTION`.
_CONNECTION_RE = re.compile(r"^[A-Za-z0-9._/-]+$")

# Polars integer dtypes that map to BigQuery INT64 for explicit Iceberg column
# DDL (issue #163). Unsigned 64-bit values above 2^63-1 overflow INT64; BigQuery
# has no unsigned integer type, matching how the Parquet load path coerces them.
_BQ_INT_DTYPES = (
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
)


def _bq_scalar_type(dtype: pl.DataType) -> str | None:
    """The BigQuery type a Parquet load gives a scalar polars dtype, or None
    when it has none (a nested dtype, an all-null column, a duration, a decimal
    wider than NUMERIC). Checks membership rather than raising, so a caller that
    skips unsupported dtypes cannot also skip an unexpected failure (issue #921).

    These are the types a load creates, not the closest BigQuery names. A load
    makes every datetime a TIMESTAMP, zone or not, and makes a time or a
    nanosecond datetime a plain integer. Naming DATETIME or TIME here refuses
    the second load of a column stel wrote itself (issue #1121)."""
    if isinstance(dtype, pl.Datetime):
        return "INT64" if dtype.time_unit == "ns" else "TIMESTAMP"
    if isinstance(dtype, pl.Decimal):
        precision = dtype.precision if dtype.precision is not None else 38
        return "NUMERIC" if precision <= 38 and dtype.scale <= 9 else None
    if isinstance(dtype, pl.Enum):
        return "STRING"
    if dtype == pl.Boolean:
        return "BOOL"
    if dtype in _BQ_INT_DTYPES:
        return "INT64"
    if dtype in (pl.Float32, pl.Float64):
        return "FLOAT64"
    if dtype in (pl.String, pl.Categorical):
        return "STRING"
    if dtype == pl.Date:
        return "DATE"
    if dtype == pl.Time:
        return "INT64"
    if dtype == pl.Binary:
        return "BYTES"
    return None


# What a load must carry for a column of each type. The client names a type
# either way: `INTEGER` from the API, `INT64` in a schema written by hand.
_DTYPE_FOR_BQ_TYPE: dict[str, pl.DataType] = {
    "STRING": pl.String(),
    "BYTES": pl.Binary(),
    "INTEGER": pl.Int64(),
    "INT64": pl.Int64(),
    "FLOAT": pl.Float64(),
    "FLOAT64": pl.Float64(),
    "NUMERIC": pl.Decimal(38, 9),
    "BOOLEAN": pl.Boolean(),
    "BOOL": pl.Boolean(),
    "DATE": pl.Date(),
    "TIMESTAMP": pl.Datetime("us", "UTC"),
}


def _typed_empty_columns(df: pl.DataFrame, fields: Iterable[Any]) -> pl.DataFrame:
    """`df` with a type for every column that holds no value, taken from the
    target's `fields`, and STRING for a column the target does not have.

    Such a column has no dtype of its own, and a Parquet load makes it INT64. A
    new table would then have an INT64 column that no text fits later (issue
    #907), and BigQuery does not assign it to an existing STRING column, although
    every value is null, so the MERGE fails (issue #1134). A list that is empty
    in every row is the same case one level down."""
    by_name = {str(field.name): field for field in fields}
    typed = {
        name: _typed_empty(dtype, by_name.get(name)) for name, dtype in df.schema.items()
    }
    changed = [name for name, dtype in df.schema.items() if typed[name] != dtype]
    return df.with_columns(pl.col(name).cast(typed[name]) for name in changed)


def _typed_empty(dtype: pl.DataType, field: Any | None, *, element: bool = False) -> pl.DataType:
    """`dtype` with every `Null` in it replaced by the type of `field`, or of one
    `element` of it when it is repeated. A type that no stel load creates has no
    dtype here, and stays `Null`."""
    parts = {str(part.name): part for part in getattr(field, "fields", None) or ()}
    if dtype == pl.Null:
        if field is None:
            return pl.String()
        if field.mode == "REPEATED" and not element:
            return pl.List(_typed_empty(dtype, field, element=True))
        if parts:
            return pl.Struct({name: _typed_empty(dtype, part) for name, part in parts.items()})
        return _DTYPE_FOR_BQ_TYPE.get(str(field.field_type).upper(), dtype)
    if isinstance(dtype, pl.List):
        return pl.List(_typed_empty(cast("pl.DataType", dtype.inner), field, element=True))
    if isinstance(dtype, pl.Struct):
        return pl.Struct(
            {
                part.name: _typed_empty(cast("pl.DataType", part.dtype), parts.get(part.name))
                for part in dtype.fields
            }
        )
    return dtype


class BigQueryWarehouseOptions(BaseModel):
    """Model-level `warehouse_options` for BigQuery (issue #91). Layout
    (partitioning/clustering) applies when a target table is (re)created; an
    existing incremental table keeps its layout until --full-refresh rebuilds
    it. Table options (labels, expirations, require_partition_filter,
    kms_key_name) are set on every (re)create; `labels` are also attached to
    the load and query jobs the adapter runs for the model."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    partition_by: BigQueryPartitionBy | None = None
    cluster_by: list[str] = Field(default_factory=list, max_length=4)
    require_partition_filter: bool | None = None
    partition_expiration_days: float | None = Field(default=None, gt=0)
    hours_to_expiration: int | None = Field(default=None, gt=0)
    labels: dict[str, str] = Field(default_factory=dict)
    kms_key_name: str | None = None
    # merge (default) upserts by key. insert_overwrite replaces every
    # partition present in the incoming batch — dbt-bigquery semantics,
    # for pipelines that reprocess whole partitions at a time.
    incremental_strategy: Literal["merge", "insert_overwrite"] = "merge"
    # BigLake managed Apache Iceberg tables (issue #163). When set, the target is
    # created with explicit column DDL and a `WITH CONNECTION … OPTIONS(…)` clause
    # rather than via load-job schema autodetect; data is stored as Iceberg in the
    # `storage_uri` bucket. `connection` is a Cloud Resource connection name
    # (`project.region.name` or `DEFAULT`).
    table_format: Literal["iceberg"] | None = None
    storage_uri: str | None = None
    connection: str | None = None

    @field_validator("cluster_by", mode="before")
    @classmethod
    def _single_column_ok(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value

    @field_validator("labels")
    @classmethod
    def _validate_labels(cls, labels: dict[str, str]) -> dict[str, str]:
        for key, value in labels.items():
            if not _LABEL_KEY_RE.match(key):
                raise ValueError(
                    f"label key {key!r} must be 1-63 chars of lowercase "
                    "letters, digits, _ or -, starting with a letter"
                )
            if not _LABEL_VALUE_RE.match(value):
                raise ValueError(
                    f"label value {value!r} must be 0-63 chars of lowercase "
                    "letters, digits, _ or -"
                )
        return labels

    @model_validator(mode="after")
    def _validate_partition_dependencies(self) -> BigQueryWarehouseOptions:
        if self.partition_by is None:
            for name in ("require_partition_filter", "partition_expiration_days"):
                if getattr(self, name) is not None:
                    raise ValueError(f"`{name}` requires `partition_by`")
        if self.incremental_strategy == "insert_overwrite":
            if self.partition_by is None or self.partition_by.field is None:
                raise ValueError(
                    "incremental_strategy: insert_overwrite requires "
                    "`partition_by` with a `field`"
                )
            if self.partition_by.data_type == "int64":
                raise ValueError(
                    "incremental_strategy: insert_overwrite supports time "
                    "partitioning only (timestamp/date/datetime)"
                )
        return self

    @model_validator(mode="after")
    def _validate_iceberg(self) -> BigQueryWarehouseOptions:
        """Interaction matrix for BigLake Iceberg tables (issue #163). Managed
        Iceberg tables need a Cloud Storage location and a Cloud Resource
        connection, support time partitioning only, and — for now — cannot pair
        with customer-managed encryption (unconfirmed on managed Iceberg)."""
        if self.table_format is None:
            if self.storage_uri is not None or self.connection is not None:
                raise ValueError(
                    "`storage_uri` and `connection` require `table_format: iceberg`"
                )
            return self
        if self.storage_uri is None or self.connection is None:
            missing = ", ".join(
                f"`{name}`"
                for name in ("storage_uri", "connection")
                if getattr(self, name) is None
            )
            raise ValueError(f"`table_format: iceberg` requires {missing}")
        if not self.storage_uri.startswith("gs://") or len(self.storage_uri) <= len(
            "gs://"
        ):
            raise ValueError(
                "`storage_uri` must be a gs:// Cloud Storage URI, e.g. "
                "gs://my-bucket/my-table"
            )
        if not self.connection.strip():
            raise ValueError("`connection` must not be empty")
        if not _CONNECTION_RE.match(self.connection):
            raise ValueError(
                "`connection` must be a Cloud Resource connection identifier "
                "(project.region.name, a projects/…/locations/…/connections/… "
                "path, or DEFAULT) — letters, digits, `.`, `_`, `-`, `/` only"
            )
        if self.kms_key_name is not None:
            raise ValueError(
                "`kms_key_name` is not supported with `table_format: iceberg` "
                "(customer-managed encryption on managed Iceberg tables is not "
                "yet supported by stel)"
            )
        if self.partition_by is not None and self.partition_by.data_type == "int64":
            raise ValueError(
                "`table_format: iceberg` supports time partitioning only "
                "(timestamp/date/datetime), not int64 range partitioning"
            )
        return self


_BIGQUERY_WAREHOUSE_DEFAULT_KEYS = frozenset(
    {*BigQueryWarehouseOptions.model_fields, "external_volume"}
)
_GCS_EXTERNAL_VOLUME_RE = re.compile(r"^gs://[^/\s?#]+(?:/[^\s?#]*)?$")


def _prepare_warehouse_defaults_input(value: Any) -> dict[str, Any]:
    """Reject unsafe/unknown default keys before generic env interpolation."""
    if not isinstance(value, Mapping):
        raise ValueError("`warehouse_defaults` must be a mapping")
    raw = dict(value)
    unknown = sorted(
        str(key) for key in raw if key not in _BIGQUERY_WAREHOUSE_DEFAULT_KEYS
    )
    if unknown:
        raise ValueError(
            "unknown BigQuery warehouse_defaults key(s): " + ", ".join(unknown)
        )
    if "storage_uri" in raw:
        raise ValueError(
            "`warehouse_defaults.storage_uri` is unsafe because every model would "
            "share one location; set `external_volume` so stel derives a unique "
            "target/dataset/model path"
        )
    return raw


def _warehouse_defaults_validation_message(error: ValidationError) -> str:
    details: list[str] = []
    for item in error.errors(
        include_url=False,
        include_context=False,
        include_input=False,
    ):
        location = ".".join(str(part) for part in item["loc"])
        prefix = f"{location}: " if location else ""
        details.append(f"{prefix}{item['msg']}")
    return "; ".join(details)


def _bigquery_default_options(
    defaults: Mapping[str, Any],
    *,
    target_name: str,
    schema_name: str,
    model_name: str,
) -> dict[str, Any]:
    raw = _prepare_warehouse_defaults_input(defaults)
    if not raw:
        return {}
    external_volume = raw.pop("external_volume", None)
    table_format = raw.get("table_format")
    if table_format == "iceberg" and external_volume is None:
        raise ValueError(
            "`warehouse_defaults.table_format: iceberg` requires `external_volume`"
        )
    if external_volume is not None:
        if table_format != "iceberg":
            raise ValueError(
                "`warehouse_defaults.external_volume` requires "
                "`table_format: iceberg`"
            )
        if not isinstance(external_volume, str) or not _GCS_EXTERNAL_VOLUME_RE.match(
            external_volume
        ):
            raise ValueError(
                "`warehouse_defaults.external_volume` must be a gs:// Cloud "
                "Storage URI"
            )
        segments = (target_name, schema_name, model_name)
        raw["storage_uri"] = "/".join(
            [
                external_volume.rstrip("/"),
                *(quote(segment, safe="") for segment in segments),
            ]
        )
    try:
        BigQueryWarehouseOptions.model_validate(raw)
    except ValidationError as error:
        message = _warehouse_defaults_validation_message(error)
        raise ValueError(f"invalid BigQuery warehouse_defaults: {message}") from None
    return raw


def parse_keyfile_json(value: dict[str, Any] | str) -> dict[str, Any]:
    """Decode a resolved service-account mapping, JSON, or base64 JSON value."""
    import base64
    import json

    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        del value
        raise AdapterError(
            "keyfile_json must be a mapping, a JSON string, or base64-encoded JSON"
        )
    parsed: Any = None
    failure: AdapterError | None = None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        try:
            parsed = json.loads(base64.b64decode(value, validate=True))
        except Exception:
            failure = AdapterError(
                "keyfile_json must be a mapping, a JSON string, or base64-encoded JSON"
            )
    if failure is not None:
        value = ""
        parsed = None
        raise failure
    if not isinstance(parsed, dict):
        value = ""
        parsed = None
        failure = AdapterError("keyfile_json must decode to a JSON object")
        raise failure
    return parsed


def _bq_param_type(value: Any) -> str:
    # bool first: bool is a subclass of int
    if isinstance(value, bool):
        return "BOOL"
    if isinstance(value, int):
        return "INT64"
    if isinstance(value, float):
        return "FLOAT64"
    if isinstance(value, datetime):
        return "TIMESTAMP"
    if isinstance(value, date):
        return "DATE"
    return "STRING"


@dataclass(frozen=True)
class _TypedParam:
    """A positional parameter whose BigQuery type is stated rather than
    inferred from its Python value (a list value is an ARRAY of `bq_type`)."""

    value: Any
    bq_type: str


def to_query_parameters(params: list[Any]) -> list[Any]:
    """Positional `?` params → BigQuery query parameters. Lists become
    ARRAY parameters (for `IN UNNEST(?)`), scalars are type-inferred unless
    wrapped in `_TypedParam`."""
    bigquery = _bigquery()
    out: list[Any] = []
    for value in params:
        if isinstance(value, _TypedParam):
            if isinstance(value.value, list):
                out.append(bigquery.ArrayQueryParameter(None, value.bq_type, value.value))
            else:
                out.append(bigquery.ScalarQueryParameter(None, value.bq_type, value.value))
        elif isinstance(value, list | tuple):
            elem_type = _bq_param_type(value[0]) if value else "STRING"
            out.append(bigquery.ArrayQueryParameter(None, elem_type, list(value)))
        else:
            out.append(bigquery.ScalarQueryParameter(None, _bq_param_type(value), value))
    return out


_READ_BINARY_OPERATORS = {
    ReadPredicateOperator.EQUAL: "=",
    ReadPredicateOperator.NOT_EQUAL: "!=",
    ReadPredicateOperator.LESS_THAN: "<",
    ReadPredicateOperator.LESS_THAN_OR_EQUAL: "<=",
    ReadPredicateOperator.GREATER_THAN: ">",
    ReadPredicateOperator.GREATER_THAN_OR_EQUAL: ">=",
}


def _read_param(value: Any, column_type: str | None) -> Any:
    """A predicate value typed for the column it is compared with.

    `_bq_param_type` binds every `datetime` as TIMESTAMP, which is right for a
    TIMESTAMP column and an error against a DATETIME one: GoogleSQL coerces
    only a STRING parameter to DATETIME, never a TIMESTAMP. A DATETIME
    partition or clustering column is a supported layout, and the embed reuse
    read pushes layout values back at it (issue #664), so the column's own
    type decides."""
    sample = value[0] if isinstance(value, list) and value else value
    if column_type == "DATETIME" and isinstance(sample, datetime):
        return _TypedParam(value, "DATETIME")
    return value


def _bigquery_read_clauses(
    adapter: BigQueryAdapter,
    predicates: Sequence[ReadPredicate],
    column_types: Mapping[str, str],
    *,
    qualifier: str,
) -> tuple[list[str], list[Any]]:
    """The predicates as ANDable clauses and their bound parameters, in the
    order the placeholders appear. `qualifier` prefixes each column (`probe.`)
    where the clause sits beside another table's columns."""
    clauses: list[str] = []
    params: list[Any] = []
    for predicate in predicates:
        column = f"{qualifier}{adapter.quote_ident(predicate.column)}"
        column_type = column_types.get(predicate.column)
        if predicate.operator in _READ_BINARY_OPERATORS:
            clauses.append(f"{column} {_READ_BINARY_OPERATORS[predicate.operator]} ?")
            params.append(_read_param(predicate.value, column_type))
        elif predicate.operator is ReadPredicateOperator.IN:
            clauses.append(f"{column} IN UNNEST(?)")
            params.append(
                _read_param(list(cast(tuple[Any, ...], predicate.value)), column_type)
            )
        elif predicate.operator is ReadPredicateOperator.NOT_IN:
            clauses.append(f"{column} NOT IN UNNEST(?)")
            params.append(
                _read_param(list(cast(tuple[Any, ...], predicate.value)), column_type)
            )
        elif predicate.operator is ReadPredicateOperator.IS_NULL:
            clauses.append(f"{column} IS NULL")
        else:
            assert predicate.operator is ReadPredicateOperator.IS_NOT_NULL
            clauses.append(f"{column} IS NOT NULL")
    return clauses, params


def _bigquery_read_predicates(
    adapter: BigQueryAdapter,
    predicates: Sequence[ReadPredicate],
    column_types: Mapping[str, str],
) -> tuple[str, list[Any]]:
    clauses, params = _bigquery_read_clauses(
        adapter, predicates, column_types, qualifier=""
    )
    return (" WHERE " + " AND ".join(clauses) if clauses else "", params)


# The script variable a layout-pruned MERGE records its row count in.
_MERGE_ROWS_VARIABLE = "stel_merge_rows"


def _merge_rows_affected(job: Any, *, scripted: bool) -> int:
    """Rows a MERGE job inserted or updated.

    A plain MERGE reports it on the job. The layout-pruned form is a script
    (issue #664), whose parent job does not -- each statement is a child job --
    so the script selects its own `@@row_count` last and the count is read from
    the result rows. Reading the parent's statistic there reported a
    successful SQL model as `rows_written=0`.
    """
    if not scripted:
        return int(job.num_dml_affected_rows or 0)
    rows = list(job.result())
    return int(rows[0][0] or 0) if rows else 0


def _read_session_arrow_schema(session: Any) -> pa.Schema:
    """The Arrow schema the read session's own batches carry.

    This must be the only source of the projected schema and of the
    positional indices taken against it. The Storage Read API does not
    promise the requested projection's column order, so pairing a schema
    obtained anywhere else with these batches would make a positional
    `select` quietly return the wrong columns -- right types, no error,
    transposed values (issue #441).
    """
    return pa.ipc.read_schema(
        pa.py_buffer(session.arrow_schema.serialized_schema)
    )


def _projected_indices(session: Any, output_names: Sequence[str]) -> list[int]:
    """Positions of the output columns in this session's own batches, read from
    the session's schema (see `_read_session_arrow_schema`)."""
    query_schema = _read_session_arrow_schema(session)
    indices = [query_schema.get_field_index(name) for name in output_names]
    if any(index < 0 for index in indices):
        raise AdapterError("BigQuery snapshot returned an unexpected projected schema")
    return indices


def _projected_schema(session: Any, output_names: Sequence[str]) -> pa.Schema:
    query_schema = _read_session_arrow_schema(session)
    return pa.schema(
        [query_schema.field(index) for index in _projected_indices(session, output_names)]
    )


def _storage_read_batches(
    read_client: Any,
    session: Any,
    *,
    timeout: float | None,
    timings: PhaseTimings,
) -> Iterator[pa.RecordBatch]:
    """Stream one read session's Arrow pages, one page held at a time.

    A session over an empty result has no streams at all; the typed schema
    still came from the session, so an empty snapshot stays typed.

    `timeout` bounds the read RPC, and a deadline bounds the download that
    follows it. The RPC timeout alone would not: a stream that keeps
    delivering pages slowly never exceeds any single call's deadline, and
    before this path existed the operator's configured timeout covered the
    whole download.
    """
    streams = list(session.streams)
    if not streams:
        return
    deadline = None if timeout is None else time.monotonic() + timeout
    reader = read_client.read_rows(streams[0].name, timeout=timeout)
    try:
        # Transfer and decode are timed apart because #454 turns on which one
        # dominates: compression trades wire bytes for client CPU, so a read
        # that is already decode-bound gets *slower* under it. A single
        # "read" number cannot tell those apart, and would argue for the
        # wrong change half the time.
        pages = iter(reader.rows().pages)
        while True:
            with timings.phase("read_transfer"):
                page = next(pages, None)
            if page is None:
                break
            if deadline is not None and time.monotonic() >= deadline:
                raise AdapterError(
                    "BigQuery table snapshot stream did not complete within "
                    f"{timeout}s"
                )
            with timings.phase("read_decode"):
                decoded = page.to_arrow()
            yield decoded
    finally:
        cancel = getattr(reader, "cancel", None)
        if callable(cancel):
            cancel()


def _table_read_options(
    storage: Any,
    *,
    selected_fields: list[str] | None,
    compression: str,
    row_restriction: str | None = None,
) -> Any:
    """Read options for one session, or None when no setting is in play.

    One place because the settings compose onto the same message: a projected
    read that also compresses (or is restricted to a segment) needs them all
    set, and a session with none of them must send no options at all, so an
    unconfigured read stays exactly the request it was before issue #454.
    """
    if selected_fields is None and compression == "none" and row_restriction is None:
        return None
    options = storage.types.ReadSession.TableReadOptions()
    if selected_fields is not None:
        options.selected_fields = selected_fields
    if row_restriction is not None:
        options.row_restriction = row_restriction
    if compression != "none":
        options.arrow_serialization_options = storage.types.ArrowSerializationOptions(
            buffer_compression=getattr(
                storage.types.ArrowSerializationOptions.CompressionCodec,
                _ARROW_BUFFER_COMPRESSION[compression],
            )
        )
    return options


def _coalesced_batches(
    arrow_batches: Iterator[pa.RecordBatch],
    output_indices: list[int],
    batch_size: int,
    timings: PhaseTimings,
) -> Iterator[pa.RecordBatch]:
    """Project each server batch and emit pages of `batch_size` rows.

    The Storage Read API sizes its own Arrow batches, and on a wide table it
    sizes them small: a 768-float vector plus full chunk text is ~6KB a row, so
    a production read came back at ~262 rows per batch against a configured
    25,000 (issue #452). Sub-slicing alone made `batch_size` an upper bound
    rather than a target, which turned 145 pages into 13,794 — and every page
    costs the publish loop two ledger reads and a MERGE, so ~9 minutes of fixed
    round-trip time became ~14 hours.

    Coalescing has to happen here because the service offers no knob for it.
    `ReadSession.TableReadOptions` carries `selected_fields`, `row_restriction`,
    `sample_percentage`, the two serialization-options messages and
    `response_compression_codec` — nothing that sets rows or bytes per
    `ReadRowsResponse`. The only documented size bound is a 128MB ceiling per
    response, which a 6KB row does not approach at 262 rows. So the batch sizes
    are the backend's to choose and ours to repack.

    Coalescing restores `batch_size` as the thing it claims to be. Residency
    stays bounded by it: at most one page plus the server batch that completed
    it is held, and the remainder of an oversized page is carried rather than
    emitted short, so a stream of large batches does not alternate full and
    stub pages.

    The one cost worth knowing when sizing a container: a drain briefly holds
    the page twice, since `combine_chunks` copies the accumulated chunks into
    contiguous buffers. Peak is ~2x the page — still O(batch_size), never
    O(corpus), but `batch_size` is capped at 100,000 and a wide row is ~6KB, so
    the ceiling that setting buys is real.
    """
    pending: list[pa.RecordBatch] = []
    pending_rows = 0
    for batch in arrow_batches:
        with timings.phase("read_coalesce"):
            pending.append(batch.select(output_indices))
            pending_rows += len(pending[-1])
        if pending_rows < batch_size:
            continue
        with timings.phase("read_coalesce"):
            combined = pa.Table.from_batches(pending).combine_chunks()
        offset = 0
        while combined.num_rows - offset >= batch_size:
            yield from combined.slice(offset, batch_size).to_batches()
            offset += batch_size
        remainder = combined.slice(offset)
        pending = remainder.to_batches() if remainder.num_rows else []
        pending_rows = remainder.num_rows
    if pending_rows:
        with timings.phase("read_coalesce"):
            combined = pa.Table.from_batches(pending).combine_chunks()
        yield from combined.to_batches(max_chunksize=batch_size)


def _bigquery_table_generation(table: Any) -> str:
    etag = getattr(table, "etag", None)
    modified = getattr(table, "modified", None)
    if etag is None and modified is None:
        raise AdapterError("BigQuery table does not expose a stable generation")
    return canonical_fingerprint(
        {
            "etag": str(etag) if etag is not None else None,
            "modified": modified,
            "num_rows": getattr(table, "num_rows", None),
        },
        domain="dbt-ml-bigquery-table-generation",
        version=1,
    )


def _serialized_write[**P, T](
    method: Callable[Concatenate[BigQueryAdapter, P], T],
) -> Callable[Concatenate[BigQueryAdapter, P], T]:
    @wraps(method)
    def claimed(self: BigQueryAdapter, *args: P.args, **kwargs: P.kwargs) -> T:
        with self.writer_claim():
            return method(self, *args, **kwargs)

    return claimed


_BIGQUERY_TYPE_ALIASES = {
    "INT64": "INTEGER", "INT": "INTEGER", "SMALLINT": "INTEGER",
    "BIGINT": "INTEGER", "TINYINT": "INTEGER", "BYTEINT": "INTEGER",
    "FLOAT64": "FLOAT", "BOOL": "BOOLEAN", "STRUCT": "RECORD",
    "DECIMAL": "NUMERIC", "BIGNUMERIC": "NUMERIC", "BIGDECIMAL": "NUMERIC",
}  # fmt: skip
_BIGQUERY_LOSSLESS_WIDENINGS = {
    "INTEGER": frozenset({"FLOAT", "NUMERIC"}),
    "DATE": frozenset({"DATETIME"}),
}


def bigquery_types_compatible(staged_type: str, existing_type: str) -> bool:
    """True when `staged_type` is the same BigQuery type as `existing_type`
    under its legacy and GoogleSQL spellings (`INT64` / `INTEGER`), or a
    lossless widening of it (issue #842)."""
    staged = _BIGQUERY_TYPE_ALIASES.get(staged_type.upper(), staged_type.upper())
    existing = _BIGQUERY_TYPE_ALIASES.get(existing_type.upper(), existing_type.upper())
    return staged == existing or existing in _BIGQUERY_LOSSLESS_WIDENINGS.get(
        staged, frozenset()
    )


@register
class BigQueryAdapter(WarehouseAdapter):
    def __init__(
        self, config: WarehouseConfig, *, project_dir: Path | None = None
    ) -> None:
        super().__init__(config, project_dir=project_dir)
        self._client: Any = None
        self._bqstorage_client: Any = None
        self._writer_claim: BigQueryWriterClaim | None = None
        self._writer_depth = 0
        self._writer_lock = threading.RLock()
        self._writer_poisoned = False
        self._writer_owns_client = False

    @contextmanager
    def writer_claim(self) -> Iterator[None]:
        """Serialize participating writers to this physical dataset, without expiry.

        run/build hold this across discovery and every publication. Individual
        mutation APIs also participate, including first creation and append.
        Read-only source discovery uses preflight_reads and does not claim.
        """
        entered = False
        interrupted = False
        try:
            with defer_interrupts(), self._writer_lock:
                check_interruption()
                self._enter_writer_claim()
                entered = True
            check_interruption()
            yield
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            if entered:
                with defer_interrupts(), self._writer_lock:
                    self._leave_writer_claim(interrupted=interrupted or interruption_requested())
        check_interruption()

    @contextmanager
    def _writer_claim_recovery_client(self) -> Iterator[Any]:
        try:
            client = self._make_client()
        except AdapterError:
            raise
        except Exception:
            raise AdapterError("Could not connect to BigQuery for writer claim recovery.") from None
        try:
            yield client
        finally:
            client.close()

    def writer_claim_status(self) -> dict[str, str | int | None]:
        with self._writer_claim_recovery_client() as client:
            return writer_claim_status(client, self._table_id(WRITER_CLAIM_TABLE))

    def release_writer_claim(self, *, run_id: str) -> None:
        with self._writer_claim_recovery_client() as client:
            release_writer_claim(client, self._table_id(WRITER_CLAIM_TABLE), run_id=run_id)

    def _enter_writer_claim(self) -> None:
        if self._writer_poisoned:
            raise AdapterError("BigQuery writer claim requires operator recovery")
        if self._writer_claim is None:
            self._acquire_writer_claim()
        else:
            self._writer_claim.verify()
        self._writer_depth += 1

    def _acquire_writer_claim(self) -> None:
        owns_client = self._client is None
        client = self._make_client() if owns_client else self.client
        claim = BigQueryWriterClaim(
            client, _bigquery(), self._cfg.project, self._cfg.schema_name, self._cfg.location,
            execution_project=self._cfg.execution_project or self._cfg.project,
        )
        try:
            claim.acquire()
        except BaseException:
            if owns_client:
                client.close()
            raise
        self._writer_claim = claim
        self._writer_owns_client = owns_client

    def _leave_writer_claim(self, *, interrupted: bool) -> None:
        self._writer_depth -= 1
        if self._writer_depth:
            return
        claim = self._writer_claim
        assert claim is not None
        try:
            claim.release(interrupted=interrupted)
        except BaseException:
            self._writer_poisoned = True
            raise
        finally:
            self._writer_claim = None
            if self._writer_owns_client:
                claim.client.close()
            self._writer_owns_client = False

    def _submit_claimed_job(self, operation: Callable[[], Any]) -> Any:
        check_interruption()
        claim = self._writer_claim
        return operation() if claim is None else claim.submit(operation)

    def _claimed_job_completed(self, job: Any) -> None:
        if self._writer_claim is not None:
            self._writer_claim.completed(job)

    def _delete_table_claimed(self, table_id: str, *, not_found_ok: bool) -> None:
        def operation() -> None:
            self.client.delete_table(table_id, not_found_ok=not_found_ok)

        if self._writer_claim is None:
            operation()
        else:
            self._writer_claim.mutate_metadata(operation)

    def _update_table_claimed(self, table: Any, fields: list[str]) -> Any:
        def operation() -> Any:
            return self.client.update_table(table, fields)

        if self._writer_claim is None:
            return operation()
        return self._writer_claim.mutate_metadata(operation)

    @classmethod
    def adapter_type(cls) -> str:
        return "bigquery"

    @classmethod
    def config_model(cls) -> type[WarehouseConfig]:
        return BigQueryWarehouseConfig

    @classmethod
    def supports_identity_scoped_connection(cls) -> bool:
        """BigQuery can narrow to a named principal with no new secret (#568,
        ADR-0010): `impersonate_service_account` wraps the operator's own
        credentials via `impersonated_credentials.Credentials` rather than
        resolving a credential for the identity. See `config_for_identity`."""
        return True

    @classmethod
    def config_for_identity(
        cls, config: WarehouseConfig, identity: WarehouseIdentity
    ) -> WarehouseConfig:
        """`config`, impersonating `identity`'s principal instead of the
        operator's own credentials (#568).

        Every other field is untouched, so `quota_project` and `scopes` -- both
        applied after impersonation in `_credentials` -- carry through
        unchanged, and so does the operator's own `impersonate_service_account`
        when `identity` is the operator.

        A profile that already impersonates cannot also carry a caller
        identity: composing them would mean the caller's reads execute as
        whatever the operator's own impersonation target can further
        impersonate, an implicit delegation chain the operator never stated.
        Refusing at startup surfaces that as a configuration error instead of
        a silent, unintended chain.
        """
        assert isinstance(config, BigQueryWarehouseConfig)
        if identity.is_operator:
            return config
        if config.impersonate_service_account is not None:
            raise AdapterCapabilityError(
                "warehouse.impersonate_service_account is already set; a "
                "caller-scoped identity cannot be composed underneath an "
                "operator-configured impersonation target"
            )
        return config.model_copy(
            update={"impersonate_service_account": identity.principal}
        )

    @classmethod
    def capabilities(cls) -> frozenset[WarehouseCapability]:
        return frozenset(
            {
                # Full replacement is one atomic truncating load or CREATE OR
                # REPLACE whenever the target's partitioning spec is unchanged;
                # only a partitioning-spec migration (which BigQuery cannot
                # replace atomically) falls back to a staged drop-and-rename.
                WarehouseCapability.ATOMIC_FULL_REPLACE,
                WarehouseCapability.ATOMIC_KEYED_UPSERT,
                WarehouseCapability.ATOMIC_PARENT_CHILD_REPLACE,
                WarehouseCapability.ATOMIC_STATE_SCOPE_REPLACE,
                WarehouseCapability.CHUNKED_WRITES,
                WarehouseCapability.ICEBERG_TABLE_FORMAT,
                WarehouseCapability.ORDERED_TABULAR_READS,
                WarehouseCapability.PAGED_STATE_RECONCILIATION,
                WarehouseCapability.POINT_IN_TIME_STATE_ABSENCE,
                WarehouseCapability.SCHEMA_EVOLUTION,
                WarehouseCapability.SQL_QUERIES,
                WarehouseCapability.SQL_MODEL_MATERIALIZATION,
                WarehouseCapability.SQL_INCREMENTAL_MATERIALIZATION,
                WarehouseCapability.SQL_SCHEMA_TESTS,
                WarehouseCapability.STREAMING_TABULAR_READS,
                WarehouseCapability.TABULAR_PREDICATE_PUSHDOWN,
                WarehouseCapability.TABULAR_READS,
                WarehouseCapability.TYPED_EMPTY_RELATIONS,
                WarehouseCapability.RELATION_PLACEMENT,
            }
        )

    @classmethod
    def warehouse_options_model(cls) -> type[BaseModel] | None:
        return BigQueryWarehouseOptions

    def warehouse_option_defaults(self, *, model_name: str) -> dict[str, Any]:
        try:
            return _bigquery_default_options(
                self._cfg.warehouse_defaults,
                target_name=self._cfg.target_name or "default",
                schema_name=self.schema_for(model_name),
                model_name=model_name,
            )
        except ValueError as error:
            raise AdapterError(str(error)) from None

    def layout_pruning_columns(self, options: BaseModel | None) -> LayoutPruningColumns:
        # The *declared* layout, not the table's. An incremental target keeps
        # its physical layout until --full-refresh, so the two can differ; a
        # predicate on a column the table is not actually partitioned or
        # clustered on skips nothing and excludes nothing, because the merge
        # proves every matched row satisfies it first and the reuse read
        # tolerates a miss.
        layout = self._layout(options)
        if layout is None:
            return NO_LAYOUT_PRUNING
        partition_by = layout.partition_by
        range_column = partition_by.field if partition_by is not None else None
        return LayoutPruningColumns(range_column, tuple(layout.cluster_by))

    # ─── lifecycle ────────────────────────────────────────────────────────

    @property
    def _cfg(self) -> BigQueryWarehouseConfig:
        config = self.config
        assert isinstance(config, BigQueryWarehouseConfig)
        return config

    @property
    def client(self) -> Any:
        if self._client is None:
            raise AdapterError("Adapter must be used as a context manager")
        return self._client

    def _credentials(self) -> Any:
        """Build google credentials per the configured auth method, then apply
        impersonation and quota-project wrapping — mirroring dbt-bigquery."""
        failure: AdapterError | None = None
        failure_cause: AdapterError | None = None
        try:
            return self._build_credentials()
        except ImportError:
            failure = AdapterError(_INSTALL_HINT)
        except CredentialResolutionError as error:
            failure = AdapterError(str(error))
        except AdapterError as error:
            failure = AdapterError(str(error))
        except Exception as error:
            failure = AdapterError("BigQuery credential construction failed")
            failure_cause = sanitized_adapter_cause(error)
        if failure is not None:
            if failure_cause is not None:
                raise failure from failure_cause
            raise failure
        raise AssertionError("unreachable credential construction state")

    def _build_credentials(self) -> Any:
        cfg = self._cfg
        scopes = tuple(cfg.scopes)
        if cfg.method == "service-account":
            from google.oauth2 import service_account

            keyfile = cfg.keyfile
            if isinstance(keyfile, CredentialReference):
                keyfile_value = keyfile.resolve().reveal()
                keyfile_path = Path(keyfile_value)
                if self.project_dir is not None and not keyfile_path.is_absolute():
                    keyfile_path = (self.project_dir / keyfile_path).resolve()
            else:
                assert isinstance(keyfile, Path)
                keyfile_path = keyfile
            creds = service_account.Credentials.from_service_account_file(  # type: ignore[no-untyped-call]
                str(keyfile_path), scopes=scopes
            )
        elif cfg.method == "service-account-json":
            from google.oauth2 import service_account

            assert cfg.keyfile_json is not None
            keyfile_json = cfg.keyfile_json.resolve().reveal()
            creds = service_account.Credentials.from_service_account_info(  # type: ignore[no-untyped-call]
                parse_keyfile_json(keyfile_json), scopes=scopes
            )
        elif cfg.method == "oauth-secrets":
            from google.oauth2.credentials import Credentials as UserCredentials

            token = (
                cfg.token.resolve().reveal()
                if cfg.token is not None
                else None
            )
            refresh_token = (
                cfg.refresh_token.resolve().reveal()
                if cfg.refresh_token is not None
                else None
            )
            client_secret = (
                cfg.client_secret.resolve().reveal()
                if cfg.client_secret is not None
                else None
            )
            token_uri = cfg.token_uri
            resolved_token_uri: str | None
            if isinstance(token_uri, CredentialReference):
                resolved_token_uri = token_uri.resolve().reveal()
            elif token_uri is not None:
                resolved_token_uri = str(token_uri)
            else:
                resolved_token_uri = None
            if resolved_token_uri is not None:
                resolved_token_uri = str(_validate_token_uri(resolved_token_uri))
            creds = UserCredentials(  # type: ignore[no-untyped-call]
                token=token,
                refresh_token=refresh_token,
                client_id=cfg.client_id,
                client_secret=client_secret,
                token_uri=resolved_token_uri,
                scopes=scopes,
            )
        else:  # oauth: gcloud Application Default Credentials
            import google.auth

            # google.auth.default() resolves gcloud-SDK user ADC by shelling
            # out to `gcloud config config-helper` for a project id. Under
            # `stel mcp serve` that child inherits the MCP stdio pipes and,
            # on Windows, never exits — hanging the first warehouse call
            # (issue #365). The discovered project is never used (`project:`
            # is a required profile field), so load the ADC file directly and
            # fall back to full discovery only for non-file credential
            # sources such as the GCE metadata server.
            adc_file = _adc_file_path()
            if adc_file is not None:
                from google.auth.credentials import with_scopes_if_required

                # Passing scopes into the file loader replaces the grant on
                # gcloud authorized-user ADC. A normal `application-default
                # login` grants cloud-platform, so forcing the dbt-compatible
                # BigQuery/Drive list makes its next refresh fail with
                # `invalid_scope`. Match google.auth.default(): preserve user
                # grants, while still scoping service-account and external
                # credentials that explicitly require it.
                creds, _ = google.auth.load_credentials_from_file(str(adc_file))
                creds = with_scopes_if_required(creds, scopes)
            else:
                creds, _ = google.auth.default(scopes=scopes)

        if cfg.impersonate_service_account:
            from google.auth import impersonated_credentials

            creds = impersonated_credentials.Credentials(  # type: ignore[no-untyped-call]
                source_credentials=creds,
                target_principal=cfg.impersonate_service_account,
                target_scopes=list(scopes),
            )
        if cfg.quota_project:
            creds = creds.with_quota_project(cfg.quota_project)
        return creds

    def _default_job_config(self) -> Any | None:
        """Client-level QueryJobConfig defaults (priority, cost cap); BigQuery
        merges these into every query job unless overridden per call."""
        cfg = self._cfg
        if cfg.priority is None and cfg.maximum_bytes_billed is None:
            return None
        bigquery = _bigquery()
        job_config = bigquery.QueryJobConfig()
        if cfg.priority is not None:
            job_config.priority = cfg.priority.upper()
        if cfg.maximum_bytes_billed is not None:
            job_config.maximum_bytes_billed = cfg.maximum_bytes_billed
        return job_config

    def _make_client(self) -> Any:
        bigquery = _bigquery()
        cfg = self._cfg
        # execution_project bills the queries; data still lives in `project`
        # (all table refs are fully qualified with the data project).
        return bigquery.Client(
            project=cfg.execution_project or cfg.project,
            credentials=self._credentials(),
            location=cfg.location,
            default_query_job_config=self._default_job_config(),
        )

    def _ensure_bqstorage_client(self) -> Any:
        if self._bqstorage_client is None:
            storage = _bigquery_storage()
            self._bqstorage_client = storage.BigQueryReadClient(
                credentials=self._credentials()
            )
        return self._bqstorage_client

    def _await_query_destination(self, job: Any) -> Any:
        """Wait for a query job, then hand back its destination table.

        Deliberately not `job.result()`: that builds its row iterator through
        jobs.getQueryResults, which rejects on the *underlying* result size
        rather than on how many rows were asked for, so a wide projection
        fails it before any row is read (issue #441). `job.done()` polls
        jobs.get, which carries no result payload at all.

        Bypassing `result()` also bypasses the exception it would have raised
        for a failed query, so the job's own terminal error is re-raised here
        -- only its BigQuery reason code, never the native message, which can
        quote the SQL and its row values.
        """
        timeout = self._cfg.job_execution_timeout_seconds
        deadline = None if timeout is None else time.monotonic() + timeout
        delay = 0.5
        while not job.done(timeout=timeout):
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise AdapterError(
                    "BigQuery table snapshot query did not complete within "
                    f"{timeout}s"
                )
            time.sleep(delay if remaining is None else min(delay, remaining))
            delay = min(delay * 2, 5.0)
        error_result = getattr(job, "error_result", None)
        if error_result:
            reason = str(error_result.get("reason", "unknown"))
            raise AdapterError(
                f"BigQuery table snapshot query failed (reason: {reason})"
            )
        destination = getattr(job, "destination", None)
        if destination is None:
            raise AdapterError(
                "BigQuery table snapshot query produced no destination table"
            )
        return destination

    def _open_storage_read_session(self, destination: Any) -> Any:
        """Create a single-stream Arrow read session over a finished job's
        anonymous destination table."""
        table_path = (
            f"projects/{destination.project}/datasets/{destination.dataset_id}"
            f"/tables/{destination.table_id}"
        )
        return self._create_read_session(table_path)

    def _open_storage_read_session_for_table(
        self, table_id: str, selected_fields: list[str]
    ) -> Any:
        """Read a table directly through the Storage Read API, no query job.

        An unfiltered projection maps onto this API's own column selection
        exactly, and skipping the query job means BigQuery never has to
        materialize an anonymous destination table for the result at all --
        which is what actually fails (`responseTooLarge`) on a projection
        wide enough to trip it, upstream of either REST or Storage-API
        result-reading path (issue #441).
        """
        table_path = _storage_table_path(table_id)
        return self._create_read_session(table_path, selected_fields=selected_fields)

    def _segmented_key(
        self, request: TableReadRequest, initial_table: Any
    ) -> tuple[str, str] | None:
        """The (column, BigQuery key type) a read can be cut into segments on.

        None keeps the single-session path. That path is correct, just not
        resumable past BigQuery's six-hour session limit, which is the only
        thing segmenting buys.
        """
        key = request.key_column
        if key is None or not _UNQUOTED_IDENTIFIER.match(key):
            return None
        for field in initial_table.schema:
            if str(field.name) == key:
                key_type = _SEGMENT_KEY_TYPES.get(str(field.field_type).upper())
                return None if key_type is None else (key, key_type)
        return None

    def _plan_segments(
        self,
        request: TableReadRequest,
        table_id: str,
        key: str,
        key_type: str,
        generation: str,
        where_sql: str,
        params: Sequence[Any],
    ) -> SnapshotResumePoint | None:
        """The segments for a fresh read.

        The time comes from BigQuery's own clock, then the key domain is checked
        and the boundaries cut at that same instant, so no row written after it
        can slip into the boundaries or past the domain check. Both run over the
        rows the predicates keep, so the segments split the relation the read
        returns and not the whole table. None when the boundaries cannot be
        written safely.
        """
        taken = self._snapshot_clock()
        table_ref = self.table_ref(request.table)
        as_of = f"FOR SYSTEM_TIME AS OF TIMESTAMP('{taken.isoformat()}')"
        self._refuse_invalid_key_domain_as_of(table_ref, as_of, key, where_sql, params)
        boundaries = self._segment_boundaries(table_ref, as_of, key, where_sql, params)
        if not _boundaries_are_writable(boundaries, key_type):
            return None
        return SnapshotResumePoint(
            snapshot_time=taken.isoformat(),
            key_type=key_type,
            boundaries=tuple(boundaries),
            completed=0,
            rows=0,
            generation=generation,
            predicates=_predicates_identity(request.predicates),
        )

    def _snapshot_clock(self) -> datetime:
        job = self._start_query("SELECT CURRENT_TIMESTAMP()", use_query_cache=False)
        value = next(iter(job.result())).values()[0]
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value

    def _refuse_invalid_key_domain_as_of(
        self,
        table_ref: str,
        as_of: str,
        key: str,
        where_sql: str,
        params: Sequence[Any],
    ) -> None:
        """The NULL and duplicate check, pinned to the snapshot instant.

        `_validate_read_key_domain` checks the live table, which a row written
        between that check and the snapshot would slip past. A segmented read
        cannot afford that gap: a NULL key matches no segment's restriction and
        would be dropped without a sound.
        """
        ident = self.quote_ident(key)
        job = self._start_query(
            f"SELECT COUNTIF({ident} IS NULL), "
            f"COUNT({ident}) - COUNT(DISTINCT {ident}) "
            f"FROM {table_ref} {as_of}{where_sql}",
            list(params),
            use_query_cache=False,
        )
        rows = [tuple(row.values()) for row in job.result()]
        null_count = int(rows[0][0]) if rows else 0
        duplicate_count = int(rows[0][1]) if rows else 0
        if null_count or duplicate_count:
            raise AdapterError(
                "Table snapshot key domain is invalid: "
                f"{null_count} NULL and {duplicate_count} duplicate value(s)"
            )

    def _segment_boundaries(
        self,
        table_ref: str,
        as_of: str,
        key: str,
        where_sql: str,
        params: Sequence[Any],
    ) -> list[str]:
        """The key at the start of each segment after the first, in key order.

        Exact rather than approximate, so segments hold `_SEGMENT_ROWS` rows
        apart from the last. The window sorts the key column in one place; the
        key alone is narrow enough that this is the cheap part of the read.
        """
        ident = self.quote_ident(key)
        job = self._start_query(
            f"SELECT {ident} FROM (SELECT {ident}, "
            f"ROW_NUMBER() OVER (ORDER BY {ident}) AS rn "
            f"FROM {table_ref} {as_of}{where_sql}) "
            f"WHERE rn > 1 AND MOD(rn - 1, {_SEGMENT_ROWS}) = 0 ORDER BY rn",
            list(params),
            use_query_cache=False,
        )
        return [str(row.values()[0]) for row in job.result()]

    def _open_segmented_snapshot(
        self,
        request: TableReadRequest,
        table_id: str,
        point: SnapshotResumePoint,
        key: str,
        output_names: Sequence[str],
        predicate_clauses: Sequence[str],
    ) -> TableReadSnapshot:
        """Read the remaining segments one session at a time, each as of the
        point's snapshot instant (issue #614). A predicated read restricts every
        segment to the rows the predicates keep (issue #754).

        One session per segment keeps every session inside BigQuery's six-hour
        limit, however long the publish runs. Pinning every session to the same
        instant keeps the segments one relation, so a table rewritten mid-publish
        does not split the read. The point's `completed` count records how many
        leading segments are fully yielded; a later attempt starts there.
        """
        table_path = _storage_table_path(table_id)
        selected_fields = list(request.columns) if request.columns is not None else None
        taken = datetime.fromisoformat(point.snapshot_time)
        segment_count = len(point.boundaries) + 1

        def open_segment(index: int) -> Any:
            return self._create_read_session(
                table_path,
                selected_fields=selected_fields,
                snapshot_time=taken,
                row_restriction=_segment_restriction(
                    key, point.key_type, point.boundaries, index, predicate_clauses
                ),
            )

        # The output schema has to be known before the first pull, so the first
        # segment still to read is opened now and reused for its reads. A point
        # with nothing left to read still needs a typed snapshot, so it opens
        # the last segment for its schema and reads nothing.
        schema_index = min(point.completed, segment_count - 1)
        opened: dict[int, Any] = {schema_index: open_segment(schema_index)}
        output_schema = _projected_schema(opened[schema_index], output_names)

        completed = point.completed
        # Rows the completed segments hold, carried in from the point so a resumed
        # read reports the whole relation, not just the segments it reads.
        completed_rows = point.rows
        read_timings = PhaseTimings()
        read_client = self._ensure_bqstorage_client()
        timeout = self._cfg.job_execution_timeout_seconds

        def batches() -> Iterator[pa.RecordBatch]:
            nonlocal completed, completed_rows
            for index in range(point.completed, segment_count):
                session = opened.pop(index) if index in opened else open_segment(index)
                arrow_batches = _storage_read_batches(
                    read_client, session, timeout=timeout, timings=read_timings
                )
                segment_rows = 0
                try:
                    output_indices = _projected_indices(session, output_names)
                    for projected in _coalesced_batches(
                        arrow_batches,
                        output_indices,
                        request.batch_size,
                        read_timings,
                    ):
                        segment_rows += projected.num_rows
                        yield projected
                except AdapterError:
                    raise
                except Exception as error:
                    # The native error, which would name a session expiry, goes
                    # only to the DEBUG log, as in the single-session read.
                    log.debug(
                        "BigQuery table snapshot batch read failed", exc_info=error
                    )
                    cause = sanitized_adapter_cause(error)
                    raise AdapterError(
                        "BigQuery table snapshot batch read failed"
                    ) from cause
                finally:
                    close_batches = getattr(arrow_batches, "close", None)
                    if callable(close_batches):
                        close_batches()
                # Only now, with every batch of this segment yielded, is it
                # complete. The caller has written each of them before pulling
                # the next one, which is what makes the point safe to persist.
                completed = index + 1
                completed_rows += segment_rows

        def resume(candidate: SnapshotResumePoint) -> TableReadSnapshot | None:
            # Only a point for this same key type and the same filter, taken
            # recently enough that time travel still reaches it, can be
            # continued. Its boundaries cut one relation; under another filter
            # its completed count would skip rows this read still owes. Anything
            # else reads fresh.
            if candidate.key_type != point.key_type:
                return None
            if candidate.predicates != point.predicates:
                return None
            if not _snapshot_point_is_recent(candidate.snapshot_time):
                return None
            return self._open_segmented_snapshot(
                request, table_id, candidate, key, output_names, predicate_clauses
            )

        def progress() -> SnapshotResumePoint:
            return SnapshotResumePoint(
                snapshot_time=point.snapshot_time,
                key_type=point.key_type,
                boundaries=point.boundaries,
                completed=completed,
                rows=completed_rows,
                generation=point.generation,
                predicates=point.predicates,
            )

        def validate_unchanged() -> None:
            # A point-in-time read cannot change under itself, so the live table
            # moving during the publish is expected and is not a failure here.
            return None

        def close() -> None:
            # Sessions expire on their own, and an unfinished read has nothing
            # else to cancel.
            return None

        payload = request._fingerprint_payload()
        return TableReadSnapshot(
            schema=output_schema,
            fingerprint=canonical_fingerprint(
                {
                    "adapter": self.adapter_type(),
                    "snapshot_time": point.snapshot_time,
                    "segments": list(point.boundaries),
                    "request": payload,
                },
                domain="dbt-ml-warehouse-table-snapshot",
                version=1,
            ),
            batches=batches(),
            validate_unchanged=validate_unchanged,
            close=close,
            # The same identity the single-session read reports for this table
            # generation, so a retry over an unchanged table matches the stamp
            # (issue #508) whichever read path wrote it.
            generation_fingerprint=canonical_fingerprint(
                {"generation": point.generation, "request": payload},
                domain="dbt-ml-warehouse-table-generation",
                version=1,
            ),
            timings=read_timings,
            progress=progress,
            resume=resume,
        )

    def _create_read_session(
        self,
        table_path: str,
        *,
        selected_fields: list[str] | None = None,
        snapshot_time: datetime | None = None,
        row_restriction: str | None = None,
    ) -> Any:
        storage = _bigquery_storage()
        cfg = self._cfg
        read_options = _table_read_options(
            storage,
            selected_fields=selected_fields,
            compression=cfg.storage_read_compression,
            row_restriction=row_restriction,
        )
        session_fields: dict[str, Any] = {
            "table": table_path,
            "data_format": storage.types.DataFormat.ARROW,
            "read_options": read_options,
        }
        if snapshot_time is not None:
            # Reads the table as it was at this instant, so a session opened
            # hours later still sees the same rows as the first one did.
            session_fields["table_modifiers"] = storage.types.ReadSession.TableModifiers(
                snapshot_time=snapshot_time
            )
        return self._ensure_bqstorage_client().create_read_session(
            # The session is billed to, and authorized against, the project
            # the query client itself runs in -- which is execution_project
            # when one is set, the data project otherwise. Naming the data
            # project here would demand bigquery.readsessions on it, against
            # the split-project IAM the reference documents.
            parent=f"projects/{cfg.execution_project or cfg.project}",
            read_session=storage.types.ReadSession(**session_fields),
            # One stream, matching the one-queued-page bound the snapshot
            # contract already promises: this payload is deliberately read
            # in bounded memory, not fanned out.
            max_stream_count=1,
            timeout=cfg.job_execution_timeout_seconds,
        )

    def _connect(self) -> None:
        self._client = self._make_client()

    def supports_held_connection(self) -> bool:
        # A client over HTTP; nothing about holding it excludes another
        # process, and each open costs a credential resolution (~2s).
        return True

    def _close(self) -> None:
        bqstorage_client = self._bqstorage_client
        client = self._client
        self._bqstorage_client = None
        self._client = None
        try:
            if bqstorage_client is not None:
                bqstorage_client.transport.close()
        finally:
            if client is not None:
                client.close()

    def _ensure_schema(self) -> None:
        bigquery = _bigquery()
        dataset = bigquery.Dataset(f"{self._cfg.project}.{self.schema}")
        if self._cfg.location:
            dataset.location = self._cfg.location
        self.client.create_dataset(dataset, exists_ok=True)
        self._verify_placed_datasets()

    def _verify_placed_datasets(self) -> None:
        """Refuse a placement naming a dataset that is absent or elsewhere.

        Never created here: a new dataset inherits the project's grants, and a
        placement exists to give a relation grants of its own (ADR-0078). A
        principal that may not see the dataset is let through -- a served,
        narrowed reader is meant not to, and a write it cannot make fails.
        """
        placed = self.placed_schemas()
        if not placed:
            return
        target = self.client.get_dataset(f"{self._cfg.project}.{self.schema}")
        for schema in placed:
            dataset_id = f"{self._cfg.project}.{schema}"
            try:
                dataset = self.client.get_dataset(dataset_id)
            except _forbidden_error():
                continue
            except _not_found_error():
                raise AdapterError(
                    f"relation_datasets names dataset '{dataset_id}', which does "
                    "not exist. stel never creates a placed dataset: create it, "
                    "with the grants you intend, then re-run."
                ) from None
            if dataset.location != target.location:
                raise AdapterError(
                    f"relation_datasets names dataset '{dataset_id}' in "
                    f"{dataset.location}, but the target dataset is in "
                    f"{target.location}; BigQuery cannot query across locations."
                )

    def _ensure_state_table(self) -> None:
        columns = self._state_columns(_STATE_TABLE)
        if columns is None:
            self.execute(self._create_state_table_sql(_STATE_TABLE))
            return
        if columns == _STATE_V1_COLUMNS:
            self._migrate_v1_state()
            return
        if columns == _STATE_V2_COLUMNS:
            # A table created before this fix, or one a prior --full-refresh
            # of something else happened to recreate without it, still has
            # the current columns but the old (unclustered) physical layout.
            # Checked once per connection, not per write (issue #431).
            if not self._state_is_clustered():
                self._recluster_state_table()
            return

        shape = ", ".join(name for name, _type, _mode in columns)
        raise AdapterError(
            f"Unsupported {_STATE_TABLE} schema; expected the legacy v1 or current "
            f"v2 shape, found columns: {shape or '(none)'}. Back up the table and "
            "run --full-refresh after resolving the state schema."
        )

    def _state_is_clustered(self) -> bool:
        bq_table = self.client.get_table(self._table_id(_STATE_TABLE))
        fields = tuple(getattr(bq_table, "clustering_fields", None) or ())
        return fields == _STATE_CLUSTER_FIELDS

    def _create_state_table_sql(
        self,
        table: str,
        *,
        if_not_exists: bool = True,
        select: str | None = None,
    ) -> str:
        action = "CREATE TABLE IF NOT EXISTS" if if_not_exists else "CREATE TABLE"
        suffix = f"\n            AS {select}" if select is not None else ""
        cluster_by = ", ".join(_STATE_CLUSTER_FIELDS)
        return f"""
            {action} {self.table_ref(table)} (
                model_name STRING NOT NULL,
                state_scope STRING NOT NULL,
                target_identity STRING NOT NULL,
                record_key STRING NOT NULL,
                input_fingerprint STRING NOT NULL,
                code_version STRING NOT NULL,
                last_run_at TIMESTAMP NOT NULL
            )
            CLUSTER BY {cluster_by}{suffix}
        """

    def _ensure_sync_watermark_table(self) -> None:
        if self.table_column_names(_SYNC_WATERMARK_TABLE) is None:
            self.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table_ref(_SYNC_WATERMARK_TABLE)} (
                    model_name STRING NOT NULL,
                    state_scope STRING NOT NULL,
                    target_identity STRING NOT NULL,
                    parent_model_name STRING NOT NULL,
                    parent_state_scope STRING NOT NULL,
                    parent_target_identity STRING NOT NULL,
                    synced_parent_rows INT64 NOT NULL,
                    synced_parent_last_run_at STRING NOT NULL,
                    synced_content_rows INT64 NOT NULL,
                    synced_content_fingerprint STRING NOT NULL,
                    updated_at TIMESTAMP NOT NULL
                )
                """
            )

    def table_content_fingerprint(self, table: str) -> TableContentFingerprint | None:
        if self.table_column_names(table) is None:
            return None
        # TO_JSON_STRING(t) serializes the whole row regardless of schema, so
        # this needs no column list and so no schema change invalidates it by
        # construction -- an `ALTER TABLE ADD COLUMN` changes the fingerprint
        # too, exactly like a row edit would (issue #611, verified
        # empirically against a live project). BIT_XOR makes the aggregate
        # order-independent, since no row order is guaranteed; COUNT(*) is a
        # near-free belt-and-suspenders against the vanishing chance two
        # different row sets fingerprint to the same value.
        found = self.rows(
            f"SELECT COUNT(*), BIT_XOR(FARM_FINGERPRINT(TO_JSON_STRING(t))) "
            f"FROM {self.table_ref(table)} AS t"
        )
        rows, fingerprint = found[0]
        return TableContentFingerprint(rows=int(rows), fingerprint=str(fingerprint))

    def read_sync_watermark(
        self, child: StateScope, parent: StateScope
    ) -> SyncWatermark | None:
        if self.table_column_names(_SYNC_WATERMARK_TABLE) is None:
            return None
        found = self.rows(
            f"""
            SELECT synced_parent_rows, synced_parent_last_run_at,
                   synced_content_rows, synced_content_fingerprint
            FROM {self.table_ref(_SYNC_WATERMARK_TABLE)}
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
        )
        if not found:
            return None
        state_rows, last_run_at, content_rows, fingerprint = found[0]
        return SyncWatermark(
            state=StateGeneration(rows=int(state_rows), last_run_at=str(last_run_at)),
            content=TableContentFingerprint(rows=int(content_rows), fingerprint=str(fingerprint)),
        )

    @_serialized_write
    def write_sync_watermark(
        self, child: StateScope, parent: StateScope, synced_parent_generation: SyncWatermark
    ) -> None:
        self._ensure_sync_watermark_table()
        state = synced_parent_generation.state
        content = synced_parent_generation.content
        # A single-row MERGE: this table never approaches the row counts that
        # make `stel_state`'s own writes need staging tables and batching, so
        # the portable `self.execute` layer is the right tool here, not that
        # machinery.
        self.execute(
            f"""
            MERGE {self.table_ref(_SYNC_WATERMARK_TABLE)} AS target
            USING (
                SELECT ? AS model_name, ? AS state_scope, ? AS target_identity,
                       ? AS parent_model_name, ? AS parent_state_scope,
                       ? AS parent_target_identity,
                       ? AS synced_parent_rows, ? AS synced_parent_last_run_at,
                       ? AS synced_content_rows, ? AS synced_content_fingerprint,
                       ? AS updated_at
            ) AS source
            ON target.model_name = source.model_name
               AND target.state_scope = source.state_scope
               AND target.target_identity = source.target_identity
               AND target.parent_model_name = source.parent_model_name
               AND target.parent_state_scope = source.parent_state_scope
               AND target.parent_target_identity = source.parent_target_identity
            WHEN MATCHED THEN UPDATE SET
                synced_parent_rows = source.synced_parent_rows,
                synced_parent_last_run_at = source.synced_parent_last_run_at,
                synced_content_rows = source.synced_content_rows,
                synced_content_fingerprint = source.synced_content_fingerprint,
                updated_at = source.updated_at
            WHEN NOT MATCHED THEN INSERT (
                model_name, state_scope, target_identity,
                parent_model_name, parent_state_scope, parent_target_identity,
                synced_parent_rows, synced_parent_last_run_at,
                synced_content_rows, synced_content_fingerprint, updated_at
            ) VALUES (
                source.model_name, source.state_scope, source.target_identity,
                source.parent_model_name, source.parent_state_scope,
                source.parent_target_identity,
                source.synced_parent_rows, source.synced_parent_last_run_at,
                source.synced_content_rows, source.synced_content_fingerprint,
                source.updated_at
            )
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

    def _state_columns(self, table: str) -> tuple[tuple[str, str, str], ...] | None:
        try:
            bq_table = self.client.get_table(self._table_id(table))
        except _not_found_error():
            return None
        return tuple(
            (
                str(field.name),
                str(field.field_type).upper(),
                str(field.mode).upper(),
            )
            for field in bq_table.schema
        )

    def _migrate_v1_state(self) -> None:
        source_select = (
            "SELECT model_name AS model_name, "
            "'materialization' AS state_scope, "
            "'warehouse-v1' AS target_identity, "
            "document_id AS record_key, "
            "content_hash AS input_fingerprint, "
            "code_version AS code_version, "
            f"last_run_at AS last_run_at FROM {self._state_ref}"
        )
        duplicate_count = self.scalar(
            "SELECT COUNT(*) FROM ("
            "SELECT model_name, document_id "
            f"FROM {self._state_ref} "
            "GROUP BY model_name, document_id HAVING COUNT(*) > 1)"
        )
        if int(duplicate_count or 0):
            raise AdapterError(
                f"Cannot migrate BigQuery {_STATE_TABLE} because legacy "
                "(model_name, document_id) keys contain duplicates. Back up and "
                "deduplicate the state table before retrying."
            )
        self._replace_state_table(source_select)
        # A v1 state row's fingerprint was keyed on a document, not
        # necessarily on the same grain v2's `record_key` expects (e.g. one
        # hash per source document where a chunk model now needs one per
        # chunk) -- carried over unchanged by this migration, verified only
        # by row count. A sync watermark (issue #611) trusts a child's own
        # published state without re-deriving it, so a child whose migrated
        # fingerprints are wrong for their new grain would never be corrected
        # if a stale watermark let it skip the one real scan that would
        # notice. Every model must re-derive its classification at least once
        # after any state-shape change.
        self.execute(f"DROP TABLE IF EXISTS {self.table_ref(_SYNC_WATERMARK_TABLE)}")

    @_serialized_write
    def _recluster_state_table(self) -> None:
        """Set stel_state's clustering columns via an in-place metadata patch.

        Deliberately not the v1 migration's CREATE/verify/COPY rebuild: that
        path snapshots the table with a CTAS and later swaps it in, and a
        concurrent MERGE landing between the snapshot and the swap would be
        silently discarded even though the row count still matches (issue
        #431 review). `tables.patch` on `clustering_fields` changes only
        table metadata -- existing writers keep MERGE-ing the live table
        throughout, nothing is copied or swapped, and BigQuery reclusters the
        existing data in the background at no query cost. New writes land
        clustered immediately.
        """
        bq_table = self.client.get_table(self._table_id(_STATE_TABLE))
        bq_table.clustering_fields = list(_STATE_CLUSTER_FIELDS)
        self._update_table_claimed(bq_table, ["clustering_fields"])

    @_serialized_write
    def _replace_state_table(self, source_select: str) -> None:
        """CREATE the rebuilt table under a staging name, verify its row
        count against the table it will replace, then swap it in via COPY --
        which carries over the CLUSTER BY (and any future PARTITION BY)
        `_create_state_table_sql` declares, so the production table ends up
        with the same physical layout as the staging one it copied.
        """
        migration_table = f"{_STATE_MIGRATION_PREFIX}{uuid4().hex}"
        migration_ref = self.table_ref(migration_table)
        migration_created = False
        try:
            self.execute(
                self._create_state_table_sql(
                    migration_table,
                    if_not_exists=False,
                    select=source_select,
                )
            )
            migration_created = True
            counts = self.rows(
                "SELECT "
                f"(SELECT COUNT(*) FROM {self._state_ref}), "
                f"(SELECT COUNT(*) FROM {migration_ref})"
            )
            if len(counts) != 1 or int(counts[0][0]) != int(counts[0][1]):
                source_count = int(counts[0][0]) if counts else 0
                migrated_count = int(counts[0][1]) if counts else 0
                raise AdapterError(
                    "BigQuery state migration row-count verification failed: "
                    f"expected {source_count}, migrated {migrated_count}"
                )
            self.execute(f"CREATE OR REPLACE TABLE {self._state_ref} COPY {migration_ref}")
        except BaseException as error:
            if migration_created:
                try:
                    self._delete_table_claimed(
                        self._table_id(migration_table), not_found_ok=True
                    )
                except Exception as cleanup_error:
                    error.add_note(
                        "Failed to clean BigQuery state migration table: "
                        f"{cleanup_error}"
                    )
            raise
        else:
            self._delete_table_claimed(
                self._table_id(migration_table), not_found_ok=True
            )

    # ─── identity ────────────────────────────────────────────────────────

    @property
    def catalog(self) -> str:
        return self._cfg.project

    @property
    def schema_ref(self) -> str:
        return f"{self.quote_ident(self.catalog)}.{self.quote_ident(self.schema)}"

    def quote_ident(self, name: str) -> str:
        """BigQuery quotes identifiers with backticks; embedded backticks and
        backslashes are backslash-escaped."""
        return "`" + name.replace("\\", "\\\\").replace("`", "\\`") + "`"

    @property
    def _state_ref(self) -> str:
        return self.table_ref(_STATE_TABLE)

    def _table_id(self, table: str) -> str:
        """Unquoted `project.dataset.table` id for client API calls."""
        return f"{self._cfg.project}.{self.schema_for(table)}.{table}"

    # ─── querying ────────────────────────────────────────────────────────

    def _validate_read_key_domain(
        self,
        request: TableReadRequest,
        where_sql: str,
        params: list[Any],
    ) -> None:
        """Check the read key has no NULLs and no duplicates, over the key alone.

        This used to ride along with the payload as two unpartitioned `OVER()`
        analytic columns (issue #418). Without a `PARTITION BY`, BigQuery
        buffers the whole result in a single worker to compute them — including
        a 768-float embedding column — so a search publish over 920k rows died
        with "Resources exceeded ... analytic OVER() clauses: 99%" while a 23k
        row index published fine. Scale-dependent, so it shipped unnoticed.

        One aggregate over the key column is kilobytes where the payload is
        gigabytes, and BigQuery bills columns scanned, so the extra statement
        costs far less than the projection it no longer has to buffer. It also
        matches what the DuckDB adapter has always done, and validates the
        whole key domain up front rather than at whichever batch happens to
        arrive first.
        """
        key = self.quote_ident(request.key_column or "")
        # Uncached, like the payload query it guards. A cached aggregate would
        # be answering about a different read than the one about to run, and
        # the generation fence around the snapshot could not see the
        # difference — the fence compares table etags, not query results.
        job = self._start_query(
            f"SELECT COUNTIF({key} IS NULL), "
            f"COUNT({key}) - COUNT(DISTINCT {key}) "
            f"FROM {self.table_ref(request.table)}{where_sql}",
            list(params),
            use_query_cache=False,
        )
        rows = [tuple(row.values()) for row in job.result()]
        null_count = int(rows[0][0]) if rows else 0
        duplicate_count = int(rows[0][1]) if rows else 0
        if null_count or duplicate_count:
            raise AdapterError(
                "Table snapshot key domain is invalid: "
                f"{null_count} NULL and {duplicate_count} duplicate value(s)"
            )

    def _start_query(
        self,
        sql: str,
        params: list[Any] | None = None,
        *,
        job_labels: dict[str, str] | None = None,
        use_query_cache: bool | None = None,
    ) -> Any:
        bigquery = _bigquery()
        cfg = self._cfg
        kwargs: dict[str, Any] = {}
        if params or job_labels or use_query_cache is not None or self._writer_claim is not None:
            job_config = bigquery.QueryJobConfig()
            if params:
                job_config.query_parameters = to_query_parameters(params)
            if job_labels:
                job_config.labels = dict(job_labels)
            if self._writer_claim is not None:
                job_config.labels = {
                    **(job_config.labels or {}), "stel_writer": self._writer_claim.owner
                }
                kwargs["job_id_prefix"] = self._writer_claim.job_id_prefix
            if use_query_cache is not None:
                job_config.use_query_cache = use_query_cache
            kwargs["job_config"] = job_config
        if cfg.job_creation_timeout_seconds is not None:
            kwargs["timeout"] = cfg.job_creation_timeout_seconds
        if cfg.job_retries == 0 or self._writer_claim is not None:
            kwargs["job_retry"] = None
        elif cfg.job_retry_deadline_seconds is not None:
            from google.cloud.bigquery.retry import DEFAULT_JOB_RETRY

            kwargs["job_retry"] = DEFAULT_JOB_RETRY.with_deadline(
                cfg.job_retry_deadline_seconds
            )
        return self._submit_claimed_job(lambda: self.client.query(sql, **kwargs))

    def _run_query(
        self,
        sql: str,
        params: list[Any] | None = None,
        *,
        job_labels: dict[str, str] | None = None,
        use_query_cache: bool | None = None,
    ) -> Any:
        # `use_query_cache` mirrors `_start_query`'s own parameter rather than
        # introducing a policy here: None leaves the client default alone, so
        # every existing caller is unchanged.
        cfg = self._cfg
        job = self._start_query(
            sql, params, job_labels=job_labels, use_query_cache=use_query_cache
        )
        job.result(timeout=cfg.job_execution_timeout_seconds)
        self._claimed_job_completed(job)
        return job

    def _open_table_snapshot(self, request: TableReadRequest) -> TableReadSnapshot:
        arrow_batches: Iterator[pa.RecordBatch] | None = None
        params: list[Any] = []
        job: Any = None
        fully_consumed = False
        failure: AdapterError | None = None
        failure_cause: AdapterError | None = None
        try:
            table_id = self._table_id(request.table)
            initial_table = self.client.get_table(table_id)
            initial_generation = _bigquery_table_generation(initial_table)
            available_names = tuple(str(field.name) for field in initial_table.schema)
            available_columns = frozenset(available_names)
            missing = sorted(request.referenced_columns - available_columns)
            if missing:
                raise AdapterError(
                    "Table snapshot references missing column(s): "
                    + ", ".join(missing)
                )

            column_types = {
                str(field.name): str(field.field_type).upper()
                for field in initial_table.schema
            }
            where_sql, params = _bigquery_read_predicates(
                self, request.predicates, column_types
            )
            projection = (
                "*"
                if request.columns is None
                else ", ".join(self.quote_ident(column) for column in request.columns)
            )
            output_names = request.columns or available_names
            # A keyed read is cut into resumable segments pinned to one instant
            # (issue #614). A predicated one is too (issue #754): the predicates
            # shape the boundary queries and ride on every session as a row
            # restriction. It runs its own key-domain check as of that instant,
            # so it returns before the live-table check below.
            #
            # Not an ordered one: segments are cut and resumed in key order,
            # so a read ordered by anything else cannot be one of them. Nor a
            # predicate that cannot be written as a restriction literal, which
            # keeps the query path that binds it.
            predicate_clauses = _predicate_restrictions(request.predicates, column_types)
            segmented_key = (
                self._segmented_key(request, initial_table)
                if predicate_clauses is not None and not request.order_by
                else None
            )
            if segmented_key is not None and predicate_clauses is not None:
                key, key_type = segmented_key
                point = self._plan_segments(
                    request, table_id, key, key_type, initial_generation, where_sql, params
                )
                if point is not None:
                    return self._open_segmented_snapshot(
                        request, table_id, point, key, output_names, predicate_clauses
                    )
            if request.key_column is not None:
                self._validate_read_key_domain(request, where_sql, params)
            # ORDER BY runs in the query, so the sorted result is what the
            # destination table holds; the one-stream session below reads it
            # back in that order (issue #749). NULLS FIRST is stated rather than
            # left to BigQuery's default so the contract is one order on every
            # adapter.
            order_sql = (
                " ORDER BY "
                + ", ".join(
                    f"{self.quote_ident(column)} ASC NULLS FIRST"
                    for column in request.order_by
                )
                if request.order_by
                else ""
            )
            sql = (
                f"SELECT {projection} FROM "
                f"{self.table_ref(request.table)}{where_sql}{order_sql}"
            )

            # An unfiltered, explicitly projected read never needs a query
            # job at all: it maps directly onto the Storage Read API's own
            # column selection. Going through a query here is what actually
            # fails on a table this wide -- BigQuery has to materialize an
            # anonymous destination table for the query result, and that
            # materialization itself is rejected (`responseTooLarge`) before
            # either REST or Storage-API result path is ever reached. No
            # amount of changing how the result is *read* could have fixed
            # that (issue #441); only not running the query does.
            #
            # Predicated reads without a key keep the query path -- only a
            # keyed read has segments to restrict (issue #754), and the failing
            # shape here (a search publish reading its own embeddings table
            # back) is unfiltered.
            if not where_sql and request.columns is not None and not request.order_by:
                job = None
                session = self._open_storage_read_session_for_table(
                    table_id, list(request.columns)
                )
            else:
                job = self._start_query(sql, params, use_query_cache=False)
                # Nothing on this path may touch jobs.getQueryResults. That
                # endpoint rejects on the *underlying* result size rather
                # than on the number of rows requested, so a wide projection
                # fails it at max_results=0 exactly as it did at
                # max_results=1 -- both `job.result()` and `job.to_arrow()`
                # go through it. The query is awaited via jobs.get instead.
                destination = self._await_query_destination(job)
                session = self._open_storage_read_session(destination)
            current_generation = _bigquery_table_generation(
                self.client.get_table(table_id)
            )
            if current_generation != initial_generation:
                raise TableSnapshotGenerationChangedError(
                    "BigQuery table changed while opening its snapshot"
                )
            query_schema = _read_session_arrow_schema(session)
            output_indices = [
                query_schema.get_field_index(name) for name in output_names
            ]
            if any(index < 0 for index in output_indices):
                raise AdapterError(
                    "BigQuery snapshot returned an unexpected projected schema"
                )
            output_schema = pa.schema(
                [query_schema.field(index) for index in output_indices]
            )
            read_timings = PhaseTimings()
            arrow_batches = _storage_read_batches(
                self._ensure_bqstorage_client(),
                session,
                timeout=self._cfg.job_execution_timeout_seconds,
                timings=read_timings,
            )

            def batches() -> Iterator[pa.RecordBatch]:
                nonlocal fully_consumed
                projected: pa.RecordBatch | None = None
                batch_failure: AdapterError | None = None
                batch_failure_cause: AdapterError | None = None
                try:
                    assert arrow_batches is not None
                    for projected in _coalesced_batches(
                        arrow_batches,
                        output_indices,
                        request.batch_size,
                        read_timings,
                    ):
                        yield projected
                        projected = None
                    fully_consumed = True
                except AdapterError:
                    raise
                except Exception as error:
                    projected = None
                    # The message below and its cause chain (type name only)
                    # are all that reach run_results.json or the CLI. The
                    # native exception -- which would show a read-session
                    # expiry distinctly from any other mid-read failure --
                    # goes only to the DEBUG log, which `--diagnostics-file`
                    # writes to the one file the operator named (issue #614,
                    # following the convention at lancedb.py's
                    # `_operation_failed`).
                    log.debug(
                        "BigQuery table snapshot batch read failed", exc_info=error
                    )
                    batch_failure = AdapterError(
                        "BigQuery table snapshot batch read failed"
                    )
                    batch_failure_cause = sanitized_adapter_cause(error)
                finally:
                    close_batches = getattr(arrow_batches, "close", None)
                    if callable(close_batches):
                        close_batches()
                if batch_failure is not None:
                    assert batch_failure_cause is not None
                    raise batch_failure from batch_failure_cause

            def validate_unchanged() -> None:
                validation_failure: AdapterError | None = None
                validation_failure_cause: AdapterError | None = None
                try:
                    generation = _bigquery_table_generation(
                        self.client.get_table(table_id)
                    )
                except AdapterError:
                    raise
                except Exception as error:
                    log.debug(
                        "BigQuery table snapshot generation could not be validated",
                        exc_info=error,
                    )
                    validation_failure = AdapterError(
                        "BigQuery table snapshot generation could not be validated"
                    )
                    validation_failure_cause = sanitized_adapter_cause(error)
                if validation_failure is not None:
                    assert validation_failure_cause is not None
                    raise validation_failure from validation_failure_cause
                if generation != initial_generation:
                    raise TableSnapshotGenerationChangedError(
                        "BigQuery table changed during its snapshot read"
                    )

            def close() -> None:
                if fully_consumed or job is None:
                    return
                try:
                    job.cancel()
                except Exception:
                    pass

            job_id = str(getattr(job, "job_id", "unavailable"))
            fingerprint = canonical_fingerprint(
                {
                    "adapter": self.adapter_type(),
                    "generation": initial_generation,
                    "job_id": job_id,
                    "request": request._fingerprint_payload(),
                },
                domain="dbt-ml-warehouse-table-snapshot",
                version=1,
            )
            generation_fingerprint = canonical_fingerprint(
                {
                    "generation": initial_generation,
                    "request": request._fingerprint_payload(),
                },
                domain="dbt-ml-warehouse-table-generation",
                version=1,
            )
            return TableReadSnapshot(
                schema=output_schema,
                fingerprint=fingerprint,
                batches=batches(),
                validate_unchanged=validate_unchanged,
                close=close,
                generation_fingerprint=generation_fingerprint,
                timings=read_timings,
            )
        except AdapterError:
            params.clear()
            arrow_batches = None
            if job is not None:
                try:
                    job.cancel()
                except Exception:
                    pass
            job = None
            raise
        except Exception as error:
            params.clear()
            arrow_batches = None
            if job is not None:
                try:
                    job.cancel()
                except Exception:
                    pass
            job = None
            log.debug(
                "BigQuery table snapshot could not be opened", exc_info=error
            )
            failure_cause = sanitized_adapter_cause(error)
            failure = AdapterError(
                "BigQuery table snapshot could not be opened "
                f"({failure_cause})"
            )
        if failure is not None:
            assert failure_cause is not None
            raise failure from failure_cause
        raise AssertionError("unreachable BigQuery table snapshot state")

    def execute(self, sql: str, params: list[Any] | None = None) -> Any:
        return self._run_query(sql, params).result()

    def scalar(self, sql: str, params: list[Any] | None = None) -> Any:
        for row in self._run_query(sql, params).result():
            return row[0]
        return None

    def rows(self, sql: str, params: list[Any] | None = None) -> list[tuple[Any, ...]]:
        return [tuple(row.values()) for row in self._run_query(sql, params).result()]

    def _guard_relation_read(self, qualified: str, error: Exception) -> AdapterError:
        guarded = super()._guard_relation_read(qualified, error)
        if isinstance(error, _not_found_error()):
            return RelationMissingError(str(guarded))
        return guarded

    def query_df(self, sql: str, params: list[Any] | None = None) -> pl.DataFrame:
        arrow = self._run_query(sql, params).to_arrow()
        return cast(pl.DataFrame, pl.from_arrow(arrow))

    def read_table_schema(self, table: str) -> pl.DataFrame:
        return self._schema_probe_df(self.table_ref(table))

    def _schema_probe_df(self, ref: str) -> pl.DataFrame:
        """A zero-row read that must describe `ref` as it is *now* (issue #653).

        BigQuery does not evict a cached `SELECT * ... LIMIT 0` when the table
        gains a column. Measured on a live dataset: the cached probe reported
        51 columns while `get_table()` reported 52 at the same moment, and the
        entry outlived the table's modification by at least seven minutes and
        survived an uncached run of the same query. A zero-row, zero-byte
        result evidently does not carry the table dependency that invalidates
        a cached result over data.

        Still the same query through the same Arrow path, only not from the
        cache, rather than reading the schema from `get_table()` as
        `_state_columns` does. That would need a BigQuery-to-polars dtype
        mapping of its own, and these dtypes *become* an embed model's output
        column types -- a mapping that disagreed with the Arrow path on one
        type would quietly change what every embed model writes. `LIMIT 0`
        bills no bytes, so what the cache was saving here is a job's latency,
        not scan cost.
        """
        arrow = self._run_query(
            f"SELECT * FROM {ref} LIMIT 0", use_query_cache=False
        ).to_arrow()
        return cast(pl.DataFrame, pl.from_arrow(arrow))

    def list_tables(self) -> list[str]:
        return [name for name in super().list_tables() if name != DATA_VERSION_TABLE]

    def list_all_tables(self, schema: str | None = None) -> list[str]:
        dataset = schema if schema is not None else self.schema
        try:
            tables = list(self.client.list_tables(f"{self._cfg.project}.{dataset}"))
        except _not_found_error():
            # A dataset that is not there has no tables, which is what the
            # legacy-schema guard asks about before anything creates one.
            return []
        return sorted(str(t.table_id) for t in tables)

    @_serialized_write
    def rename_table(self, old: str, new: str) -> None:
        # BigQuery has no ALTER TABLE ... RENAME across all editions, so this
        # mirrors the v1 state migration below: copy under the new name, then
        # drop the old one only once the copy exists. A failed copy therefore
        # leaves the original where it was, and re-running resumes.
        try:
            self.execute(
                f"CREATE TABLE {self.table_ref(new)} COPY {self.table_ref(old)}"
            )
            self._delete_table_claimed(self._table_id(old), not_found_ok=True)
        except Exception as error:
            raise AdapterError(
                f"BigQuery could not rename '{old}' to '{new}'"
            ) from sanitized_adapter_cause(error)

    # ─── materialization ─────────────────────────────────────────────────

    @staticmethod
    def _layout(options: BaseModel | None) -> BigQueryWarehouseOptions | None:
        if options is None:
            return None
        assert isinstance(options, BigQueryWarehouseOptions)
        return options

    def _apply_layout_to_load(
        self, job_config: Any, options: BaseModel | None
    ) -> None:
        """Partitioning/clustering/encryption on a load job creating the
        target table; labels ride along as job labels."""
        layout = self._layout(options)
        if layout is None:
            return
        bigquery = _bigquery()
        if layout.kms_key_name:
            job_config.destination_encryption_configuration = (
                bigquery.EncryptionConfiguration(kms_key_name=layout.kms_key_name)
            )
        if layout.labels:
            job_config.labels = dict(layout.labels)
        if layout.cluster_by:
            job_config.clustering_fields = list(layout.cluster_by)
        pb = layout.partition_by
        if pb is None:
            return
        if pb.data_type == "int64":
            assert pb.range is not None
            job_config.range_partitioning = bigquery.RangePartitioning(
                field=pb.field,
                range_=bigquery.PartitionRange(
                    start=pb.range.start, end=pb.range.end, interval=pb.range.interval
                ),
            )
        else:
            job_config.time_partitioning = bigquery.TimePartitioning(
                type_=pb.granularity.upper(), field=pb.field
            )

    def _partition_expression(self, pb: BigQueryPartitionBy) -> str:
        if pb.data_type == "int64":
            assert pb.field is not None and pb.range is not None
            return (
                f"RANGE_BUCKET({self.quote_ident(pb.field)}, "
                f"GENERATE_ARRAY({pb.range.start}, {pb.range.end}, "
                f"{pb.range.interval}))"
            )
        granularity = pb.granularity.upper()
        if pb.field is None:
            if granularity == "DAY":
                return "_PARTITIONDATE"
            return f"TIMESTAMP_TRUNC(_PARTITIONTIME, {granularity})"
        return self._partition_scalar(pb, self.quote_ident(pb.field))

    @staticmethod
    def _partition_scalar(pb: BigQueryPartitionBy, ref: str) -> str:
        """The partition identity of `ref` (a column reference) for a
        time-partitioned table."""
        granularity = pb.granularity.upper()
        if pb.data_type == "date":
            return ref if granularity == "DAY" else f"DATE_TRUNC({ref}, {granularity})"
        trunc = "TIMESTAMP_TRUNC" if pb.data_type == "timestamp" else "DATETIME_TRUNC"
        return f"{trunc}({ref}, {granularity})"

    def _prunable_merge_columns(
        self, df: pl.DataFrame, options: BaseModel | None, *, key_col: str
    ) -> LayoutPruningColumns:
        """The declared layout columns this batch can prune its MERGE on
        (issue #664): present in the batch, never the merge key itself, with
        no NULL (a NULL matches no range and no list, so a matched target row
        would fall outside the predicate and the guard would reject the whole
        batch), and for a clustering column at most `LAYOUT_MEMBERSHIP_LIMIT`
        distinct values. Decided from the frame, which is in hand, rather than
        from the staging table, which would cost a query."""
        declared = self.layout_pruning_columns(options)
        range_column = declared.range_column
        if (
            range_column is not None
            and (
                range_column == key_col
                or range_column not in df.columns
                or df[range_column].null_count() > 0
            )
        ):
            range_column = None
        membership = tuple(
            column
            for column in declared.membership_columns
            if column != key_col
            and column in df.columns
            and df[column].null_count() == 0
            and df[column].n_unique() <= LAYOUT_MEMBERSHIP_LIMIT
        )
        return LayoutPruningColumns(range_column, membership)

    def _prunable_merge_columns_from_staging(
        self,
        staging: str,
        options: BaseModel | None,
        *,
        key_col: str,
        staged_columns: Sequence[str],
    ) -> LayoutPruningColumns:
        """`_prunable_merge_columns` for a batch that exists only as a staged
        table (the SQL-model path): one aggregate over the staging table
        answers the NULL and cardinality questions the frame answers in
        memory. Staging holds the batch, not the target, so the aggregate is
        priced by the batch."""
        declared = self.layout_pruning_columns(options)
        candidates = [
            column
            for column in declared.columns
            if column != key_col and column in staged_columns
        ]
        if not candidates:
            return NO_LAYOUT_PRUNING
        measures = ", ".join(
            f"COUNTIF({self.quote_ident(column)} IS NULL), "
            f"COUNT(DISTINCT {self.quote_ident(column)})"
            for column in candidates
        )
        rows = list(
            self._run_query(f"SELECT {measures} FROM {self.table_ref(staging)}").result()
        )
        if not rows:
            return NO_LAYOUT_PRUNING
        stats = list(rows[0].values())
        usable: set[str] = set()
        for index, column in enumerate(candidates):
            nulls = int(stats[2 * index] or 0)
            distinct = int(stats[2 * index + 1] or 0)
            if nulls == 0 and (
                column == declared.range_column or distinct <= LAYOUT_MEMBERSHIP_LIMIT
            ):
                usable.add(column)
        range_column = declared.range_column
        return LayoutPruningColumns(
            range_column if range_column in usable else None,
            tuple(column for column in declared.membership_columns if column in usable),
        )

    def _layout_pruned_merge(
        self,
        table: str,
        staging: str,
        *,
        key_col: str,
        prunable: LayoutPruningColumns,
        target_alias: str,
        source_alias: str,
        merge_body: str,
    ) -> str:
        """One MERGE of `staging` into `table` on `key_col`, pruned to the
        batch's layout values when that is provably safe (issue #664).

        A MERGE whose join is only `target.key = source.key` reads every
        partition and block of the target that *might* hold a key, which on a
        wide table is most of it: 4.45 GiB per flush against a 28.5 GiB
        embeddings table, 4 TiB over one backfill. A constant predicate on the
        partition column (a closed range) and the clustering columns (a value
        list) lets BigQuery skip the storage outside the batch -- but a target
        row whose key is in the batch and whose layout values are *not* would
        then be unmatched, and the MERGE would insert its key a second time.
        dbt leaves that hazard to the operator (`incremental_predicates`); here
        the script proves its absence first, with one join over the key and
        layout columns only, and falls back to the unpruned MERGE when any
        such row exists. The batch's values come from the staging table inside
        the script, as script variables, which is the form BigQuery's own
        partition pruning is documented to honor (the same form
        `_insert_overwrite_script` relies on).

        The script's parent job carries no `num_dml_affected_rows` -- BigQuery
        runs each statement as a child job -- so whichever MERGE runs records
        `@@row_count` into a variable and the script ends by selecting it;
        `_merge_rows_affected` reads it back from there.

        Without a prunable column the plain MERGE is returned unchanged.
        """
        join = (
            f"{target_alias}.{self.quote_ident(key_col)} = "
            f"{source_alias}.{self.quote_ident(key_col)}"
        )
        head = (
            f"MERGE {self.table_ref(table)} AS {target_alias} "
            f"USING {self.table_ref(staging)} AS {source_alias} ON "
        )
        if not prunable.columns:
            return f"{head}{join} {merge_body}"
        staging_ref = self.table_ref(staging)
        declarations: list[str] = []
        conditions: list[str] = []
        if prunable.range_column is not None:
            column = self.quote_ident(prunable.range_column)
            declarations.append(
                f"DECLARE stel_prune_lo DEFAULT (SELECT MIN({column}) FROM {staging_ref});"
            )
            declarations.append(
                f"DECLARE stel_prune_hi DEFAULT (SELECT MAX({column}) FROM {staging_ref});"
            )
            conditions.append(
                f"{target_alias}.{column} BETWEEN stel_prune_lo AND stel_prune_hi"
            )
        for index, name in enumerate(prunable.membership_columns):
            column = self.quote_ident(name)
            declarations.append(
                f"DECLARE stel_prune_in_{index} DEFAULT "
                f"ARRAY(SELECT DISTINCT {column} FROM {staging_ref});"
            )
            conditions.append(f"{target_alias}.{column} IN UNNEST(stel_prune_in_{index})")
        pruned = " AND ".join(conditions)
        # NOT COALESCE(..., FALSE): a target row with a NULL layout value fails
        # the pruned join just as one outside the range does, so it has to
        # count as a stray too.
        guard = (
            "DECLARE stel_prune_strays BOOL;\n"
            "SET stel_prune_strays = EXISTS("
            f"SELECT 1 FROM {self.table_ref(table)} AS {target_alias} "
            f"JOIN {staging_ref} AS {source_alias} ON {join} "
            f"WHERE NOT COALESCE({pruned}, FALSE));"
        )
        # Captured inside each branch, straight after its MERGE: @@row_count
        # describes the *previous* statement, and after END IF that is the IF.
        return (
            "\n".join(declarations)
            + f"\nDECLARE {_MERGE_ROWS_VARIABLE} INT64;\n"
            + guard
            + "\nIF stel_prune_strays THEN\n"
            + f"{head}{join} {merge_body};\n"
            + f"SET {_MERGE_ROWS_VARIABLE} = @@row_count;\n"
            + "ELSE\n"
            + f"{head}{join} AND {pruned} {merge_body};\n"
            + f"SET {_MERGE_ROWS_VARIABLE} = @@row_count;\n"
            + "END IF;\n"
            + f"SELECT {_MERGE_ROWS_VARIABLE};"
        )

    def _insert_overwrite_script(
        self,
        table: str,
        staging: str,
        columns: list[str],
        pb: BigQueryPartitionBy,
    ) -> str:
        """dbt-bigquery's dynamic insert_overwrite: collect the partitions
        present in the batch, then one MERGE that drops those partitions and
        inserts the batch. Rows with a NULL partition value insert without
        clearing the NULL partition."""
        assert pb.field is not None
        array_type = {
            "date": "DATE",
            "timestamp": "TIMESTAMP",
            "datetime": "DATETIME",
        }[pb.data_type]
        field = self.quote_ident(pb.field)
        source_expr = self._partition_scalar(pb, field)
        target_expr = self._partition_scalar(pb, f"target.{field}")
        insert_columns = ", ".join(self.quote_ident(c) for c in columns)
        insert_values = ", ".join(f"source.{self.quote_ident(c)}" for c in columns)
        return (
            f"DECLARE stel_partitions ARRAY<{array_type}>;\n"
            f"SET stel_partitions = ARRAY(SELECT DISTINCT {source_expr} "
            f"FROM {self.table_ref(staging)} WHERE {field} IS NOT NULL);\n"
            f"MERGE {self.table_ref(table)} AS target "
            f"USING {self.table_ref(staging)} AS source ON FALSE "
            f"WHEN NOT MATCHED BY SOURCE AND {target_expr} "
            "IN UNNEST(stel_partitions) THEN DELETE "
            f"WHEN NOT MATCHED THEN INSERT ({insert_columns}) "
            f"VALUES ({insert_values});"
        )

    @staticmethod
    def _sql_string(value: str) -> str:
        return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"

    def _table_option_entries(
        self, layout: BigQueryWarehouseOptions, *, include_kms: bool
    ) -> list[str]:
        """`key = value` entries for OPTIONS(...) in CREATE and ALTER DDL.
        kms_key_name is create-only: on load-created tables encryption is
        already set via the job config, and re-keying via ALTER is out of
        scope for a materialization run."""
        entries: list[str] = []
        if layout.require_partition_filter is not None:
            entries.append(
                "require_partition_filter = "
                + ("TRUE" if layout.require_partition_filter else "FALSE")
            )
        if layout.partition_expiration_days is not None:
            entries.append(
                f"partition_expiration_days = {layout.partition_expiration_days}"
            )
        if layout.hours_to_expiration is not None:
            entries.append(
                "expiration_timestamp = TIMESTAMP_ADD(CURRENT_TIMESTAMP(), "
                f"INTERVAL {layout.hours_to_expiration} HOUR)"
            )
        if layout.labels:
            pairs = ", ".join(
                f"({self._sql_string(k)}, {self._sql_string(v)})"
                for k, v in sorted(layout.labels.items())
            )
            entries.append(f"labels = [{pairs}]")
        if include_kms and layout.kms_key_name:
            entries.append(f"kms_key_name = {self._sql_string(layout.kms_key_name)}")
        return entries

    def _ddl_layout_clauses(self, options: BaseModel | None) -> str:
        """` PARTITION BY … CLUSTER BY … OPTIONS (…)` for CREATE TABLE DDL,
        or ''."""
        layout = self._layout(options)
        if layout is None:
            return ""
        clauses: list[str] = []
        if layout.partition_by is not None:
            clauses.append(
                f"PARTITION BY {self._partition_expression(layout.partition_by)}"
            )
        if layout.cluster_by:
            clauses.append(
                "CLUSTER BY "
                + ", ".join(self.quote_ident(c) for c in layout.cluster_by)
            )
        option_entries = self._table_option_entries(layout, include_kms=True)
        if option_entries:
            clauses.append(f"OPTIONS ({', '.join(option_entries)})")
        return (" " + " ".join(clauses)) if clauses else ""

    # ─── Iceberg (BigLake managed) tables, issue #163 ─────────────────────
    #
    # Managed Iceberg tables cannot be created by load-job autodetect and do not
    # support CREATE OR REPLACE, so they need explicit column DDL. These helpers
    # build the column list and the `WITH CONNECTION … OPTIONS(…)` suffix.

    def _dataframe_type_drift(
        self, existing_table: Any, df: pl.DataFrame
    ) -> list[TypeDrift]:
        """Columns of a DataFrame batch whose BigQuery type the target cannot
        take (issue #921, ALE-916), compared before any write.

        A DataFrame batch is loaded to a staging table and MERGEd into the
        target, so nothing else compares types ahead of the write: BigQuery
        coerces an integer into a FLOAT64 column silently and fails the MERGE
        on the rest with its own message, after the staging load. The batch's
        type is derived from its polars dtype by the map Iceberg DDL uses.
        Only scalar columns on both sides are compared: an all-null column
        carries no value, and a nested or repeated column (or a dtype with no
        BigQuery type) is left to the load job, which checks mode and shape."""
        if existing_table is None:
            return []
        existing_types = {
            str(f.name): str(f.field_type)
            for f in existing_table.schema
            if getattr(f, "mode", "NULLABLE") != "REPEATED"
            and str(f.field_type).upper() not in ("RECORD", "STRUCT")
        }
        staged_types: dict[str, str] = {}
        for name, dtype in df.schema.items():
            scalar = _bq_scalar_type(dtype)
            if scalar is not None:
                staged_types[name] = scalar
        return find_type_drift(
            existing_types, staged_types, bigquery_types_compatible, skip=()
        )

    def _bq_column_type(self, dtype: pl.DataType) -> str:
        """The BigQuery column type for a polars dtype, for explicit Iceberg DDL.
        Raises ValueError for dtypes BigQuery Iceberg cannot represent."""
        if isinstance(dtype, pl.Struct):
            fields = ", ".join(
                f"{self.quote_ident(field.name)} "
                f"{self._bq_column_type(cast('pl.DataType', field.dtype))}"
                for field in dtype.fields
            )
            return f"STRUCT<{fields}>"
        if isinstance(dtype, pl.List | pl.Array):
            inner = cast("pl.DataType", dtype.inner)
            if isinstance(inner, pl.List | pl.Array):
                raise ValueError(
                    "nested arrays are not supported in a BigQuery Iceberg column"
                )
            return f"ARRAY<{self._bq_column_type(inner)}>"
        if isinstance(dtype, pl.Decimal):
            precision = dtype.precision if dtype.precision is not None else 38
            if precision > 38 or dtype.scale > 9:
                raise ValueError(
                    f"decimal(precision={precision}, scale={dtype.scale}) exceeds "
                    "BigQuery NUMERIC; BIGNUMERIC is not supported on Iceberg tables"
                )
        scalar = _bq_scalar_type(dtype)
        if scalar is not None:
            return scalar
        raise ValueError(
            f"polars dtype {dtype} has no BigQuery Iceberg column type "
            "(unsupported: Duration/INTERVAL, JSON, Object, or an all-null column)"
        )

    def _iceberg_column_ddl(self, df: pl.DataFrame) -> str:
        columns: list[str] = []
        for name, dtype in df.schema.items():
            try:
                bq_type = self._bq_column_type(dtype)
            except ValueError as error:
                raise AdapterError(
                    f"Cannot create Iceberg table column '{name}': {error}"
                ) from None
            columns.append(f"{self.quote_ident(name)} {bq_type}")
        return ", ".join(columns)

    @staticmethod
    def _connection_clause(connection: str) -> str:
        if connection.strip().upper() == "DEFAULT":
            return "WITH CONNECTION DEFAULT"
        # Config validation already restricts `connection` to a safe grammar
        # (`_CONNECTION_RE`); escaping backticks is defense-in-depth so the value
        # can never break out of the quoted identifier.
        escaped = connection.replace("\\", "\\\\").replace("`", "\\`")
        return f"WITH CONNECTION `{escaped}`"

    def _iceberg_ddl_clauses(self, layout: BigQueryWarehouseOptions) -> str:
        """`[PARTITION BY …] [CLUSTER BY …] WITH CONNECTION … OPTIONS(…)` for an
        Iceberg CREATE TABLE. kms_key_name is excluded (rejected by config)."""
        assert layout.storage_uri is not None and layout.connection is not None
        clauses: list[str] = []
        if layout.partition_by is not None:
            clauses.append(
                f"PARTITION BY {self._partition_expression(layout.partition_by)}"
            )
        if layout.cluster_by:
            clauses.append(
                "CLUSTER BY "
                + ", ".join(self.quote_ident(c) for c in layout.cluster_by)
            )
        clauses.append(self._connection_clause(layout.connection))
        option_entries = [
            "file_format = 'PARQUET'",
            "table_format = 'ICEBERG'",
            f"storage_uri = {self._sql_string(layout.storage_uri)}",
            *self._table_option_entries(layout, include_kms=False),
        ]
        clauses.append(f"OPTIONS ({', '.join(option_entries)})")
        return " " + " ".join(clauses)

    def _iceberg_create_sql(
        self, table: str, df: pl.DataFrame, layout: BigQueryWarehouseOptions
    ) -> str:
        """The Iceberg `CREATE TABLE` statement. Building it validates every
        column dtype — `_iceberg_column_ddl` raises on an unsupported type — so a
        caller that must drop the target first should build this *before* the
        drop, to avoid destroying the last good table on a bad schema."""
        return (
            f"CREATE TABLE {self.table_ref(table)} "
            f"({self._iceberg_column_ddl(df)})"
            f"{self._iceberg_ddl_clauses(layout)}"
        )

    def _create_iceberg_table(
        self, table: str, df: pl.DataFrame, layout: BigQueryWarehouseOptions
    ) -> None:
        self._run_query(
            self._iceberg_create_sql(table, df, layout),
            job_labels=layout.labels or None,
        )

    def _iceberg_append_load(
        self, table: str, df: pl.DataFrame, layout: BigQueryWarehouseOptions
    ) -> None:
        """Append `df` to an existing Iceberg table. Iceberg load jobs are
        append-only, so callers create/truncate the target first."""
        bigquery = _bigquery()
        job_config = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.PARQUET,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        )
        if layout.labels:
            job_config.labels = dict(layout.labels)
        self._load_parquet(table, df, job_config)

    def _iceberg_full_materialize(
        self, table: str, df: pl.DataFrame, layout: BigQueryWarehouseOptions
    ) -> int:
        """Full replacement for a managed Iceberg target. Iceberg supports
        neither CREATE OR REPLACE nor a truncating load, so this drops the
        target, recreates it with explicit column DDL, then appends. The
        drop→create→append window is intentionally not atomic — Iceberg
        full-refresh is gated by the ICEBERG_TABLE_FORMAT capability rather than
        ATOMIC_FULL_REPLACE, and a failed append leaves an empty table that the
        next run repopulates."""
        create_sql = self._iceberg_create_sql(table, df, layout)  # validates schema
        self.drop_table(table)
        self._run_query(create_sql, job_labels=layout.labels or None)
        self._iceberg_append_load(table, df, layout)
        return df.height

    def _iceberg_add_columns(
        self, table: str, df: pl.DataFrame, columns: list[str]
    ) -> None:
        """Evolve an Iceberg target's schema via `ALTER TABLE … ADD COLUMN`,
        the DDL equivalent of the load-job field addition used for standard
        tables (`on_schema_change: append_new_columns`)."""
        if not columns:
            return
        schema = df.schema
        try:
            additions = ", ".join(
                f"ADD COLUMN {self.quote_ident(name)} "
                f"{self._bq_column_type(schema[name])}"
                for name in columns
            )
        except ValueError as error:
            raise AdapterError(f"Cannot add Iceberg column: {error}") from None
        self._run_query(f"ALTER TABLE {self.table_ref(table)} {additions}")

    def _apply_post_create_options(
        self, table: str, options: BaseModel | None
    ) -> None:
        """Table options a load job cannot express, set right after a load
        creates the table."""
        layout = self._layout(options)
        if layout is None:
            return
        entries = self._table_option_entries(layout, include_kms=False)
        if not entries:
            return
        self._run_query(
            f"ALTER TABLE {self.table_ref(table)} SET OPTIONS ({', '.join(entries)})",
            job_labels=layout.labels,
        )

    def _load_parquet(self, table: str, df: pl.DataFrame, job_config: Any) -> None:
        # Polars writes a List column as a Parquet LIST logical type. Without
        # list inference, BigQuery's Parquet loader represents that group as a
        # nested RECORD (`{ list: RECORD REPEATED }`) instead of ARRAY<T>, which
        # breaks the embed→search vector contract (a vector column must read
        # back as a numeric Arrow list). Enabling it on every load makes all
        # List-typed columns materialize as native ARRAY<T> (issue #226).
        bigquery = _bigquery()
        parquet_options = job_config.parquet_options or bigquery.ParquetOptions()
        parquet_options.enable_list_inference = True
        job_config.parquet_options = parquet_options
        buffer = io.BytesIO()
        df.write_parquet(buffer)
        buffer.seek(0)
        kwargs: dict[str, Any] = {}
        if self._writer_claim is not None:
            job_config.labels = {
                **(job_config.labels or {}), "stel_writer": self._writer_claim.owner
            }
            kwargs["job_id_prefix"] = self._writer_claim.job_id_prefix
        job = self._submit_claimed_job(
            lambda: self.client.load_table_from_file(
                buffer, self._table_id(table), job_config=job_config, **kwargs
            )
        )
        job.result()
        self._claimed_job_completed(job)

    @_serialized_write
    def materialize_sql_full(
        self,
        table: str,
        select_sql: str,
        *,
        options: BaseModel | None = None,
    ) -> SqlMaterializationResult:
        layout = self._layout(options)
        if layout is not None and layout.table_format == "iceberg":
            return self._materialize_sql_full_iceberg(table, select_sql, layout)
        # Pure DDL: a single CREATE OR REPLACE ... AS SELECT is atomic and,
        # unlike a load job, may also change the partition/cluster spec — so no
        # staging swap is needed. A failed statement leaves the target intact.
        try:
            job = self._run_query(
                f"CREATE OR REPLACE TABLE {self.table_ref(table)}"
                f"{self._ddl_layout_clauses(options)} AS {select_sql}",
                job_labels=(layout.labels or None) if layout is not None else None,
            )
        except Exception as e:
            # Raw warehouse text can echo SQL fragments or row values into
            # run_results.json; surface only the safe error class and preserve
            # the cause via `from e` for local tracebacks (#262).
            raise AdapterError(
                f"SQL model materialization for '{table}' failed "
                f"[{type(e).__name__}]"
            ) from e
        num_rows = int(self.client.get_table(self._table_id(table)).num_rows or 0)
        job_metadata: dict[str, Any] = {}
        job_id = getattr(job, "job_id", None)
        if job_id:
            job_metadata["job_id"] = job_id
        total_bytes = getattr(job, "total_bytes_processed", None)
        if total_bytes is not None:
            job_metadata["total_bytes_processed"] = total_bytes
        return SqlMaterializationResult(
            relation=self.table_ref(table),
            rows_written=num_rows,
            job_metadata=job_metadata,
        )

    def _materialize_sql_full_iceberg(
        self, table: str, select_sql: str, layout: BigQueryWarehouseOptions
    ) -> SqlMaterializationResult:
        """Full SQL materialization into a managed Iceberg target (issue #290).
        Iceberg supports neither CREATE OR REPLACE nor a truncating load, so the
        query is staged once into a standard table, its schema drives an explicit
        Iceberg CREATE TABLE, and the rows are INSERT…SELECTed across. Staging
        once (rather than running select_sql inside INSERT) keeps a
        nondeterministic query from producing a different rowset than the one the
        schema was derived from. The drop→create→insert window is intentionally
        not atomic — same tradeoff as the DataFrame Iceberg full path, gated by
        ICEBERG_TABLE_FORMAT rather than ATOMIC_FULL_REPLACE."""
        job_labels = layout.labels or None
        staging = staging_table_name(table)
        staging_ref = self.table_ref(staging)
        try:
            try:
                self._run_query(f"CREATE TABLE {staging_ref} AS {select_sql}")
            except Exception as e:
                raise AdapterError(
                    f"SQL model materialization for '{table}' failed "
                    f"[{type(e).__name__}]"
                ) from e
            schema_df = self._schema_probe_df(staging_ref)
            # Build (and dtype-validate) the CREATE before dropping the target, so
            # an unsupported Iceberg column type never destroys the last good table.
            create_sql = self._iceberg_create_sql(table, schema_df, layout)
            self.drop_table(table)
            self._run_query(create_sql, job_labels=job_labels)
            job = self._run_query(
                f"INSERT INTO {self.table_ref(table)} SELECT * FROM {staging_ref}",
                job_labels=job_labels,
            )
        finally:
            self.drop_table(staging)
        num_rows = int(self.client.get_table(self._table_id(table)).num_rows or 0)
        job_metadata: dict[str, Any] = {}
        job_id = getattr(job, "job_id", None)
        if job_id:
            job_metadata["job_id"] = job_id
        total_bytes = getattr(job, "total_bytes_processed", None)
        if total_bytes is not None:
            job_metadata["total_bytes_processed"] = total_bytes
        return SqlMaterializationResult(
            relation=self.table_ref(table),
            rows_written=num_rows,
            job_metadata=job_metadata,
        )

    def cast_to_text(self, expression: str) -> str:
        return f"CAST({expression} AS STRING)"

    def is_nan_sql(self, expression: str) -> str:
        return f"IS_NAN({expression})"

    def estimate_query_bytes(self, sql: str, params: list[Any]) -> int | None:
        check_interruption()
        bigquery = _bigquery()
        job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        if params:
            job_config.query_parameters = to_query_parameters(params)
        try:
            job = self.client.query(sql, job_config=job_config)
        except Exception as e:
            raise AdapterError(f"Query dry-run failed [{type(e).__name__}]") from e
        total = getattr(job, "total_bytes_processed", None)
        return None if total is None else int(total)

    @classmethod
    def validate_select_statement(cls, select_sql: str) -> None:
        # No local BigQuery parser exists and a dry-run is a remote call, so
        # preflight uses the lexer with BigQuery's quoting rules (backslash
        # escapes, triple quotes, `#` comments).
        try:
            validate_single_select(select_sql, rules=BIGQUERY_RULES)
        except SqlModelError as e:
            raise AdapterError(str(e)) from None

    def dry_run_sql(self, select_sql: str) -> SqlRelationSchema:
        check_interruption()
        bigquery = _bigquery()
        job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        try:
            job = self.client.query(select_sql, job_config=job_config)
        except Exception as e:
            raise AdapterError(f"SQL dry-run failed [{type(e).__name__}]") from e
        columns = tuple(
            SqlRelationColumn(name=str(f.name), data_type=str(f.field_type))
            for f in (job.schema or [])
        )
        return SqlRelationSchema(columns=columns)

    def relation_exists(self, table: str) -> bool:
        return self._table_columns(table) is not None

    @_serialized_write
    def materialize_sql_incremental(
        self,
        table: str,
        select_sql: str,
        *,
        unique_key: str,
        on_schema_change: str = "fail",
        options: BaseModel | None = None,
    ) -> SqlMaterializationResult:
        key = self.quote_ident(unique_key)
        # Fail fast on a storage-format mismatch before staging anything (issue
        # #289, now reachable for SQL models via #290): the MERGE writes in place
        # regardless of the declared table_format, so an existing standard target
        # under an iceberg config (or the reverse) would silently keep its format.
        # --full-refresh routes through materialize_sql_full and rebuilds it.
        existing_table = self._existing_table(table)
        if existing_table is not None:
            layout = self._layout(options)
            self._check_incremental_format(
                table,
                existing_table,
                declared_iceberg=layout is not None
                and layout.table_format == "iceberg",
            )
        # Materialize select_sql exactly once into a staging table, then
        # validate and merge that SAME rowset. Re-executing select_sql for the
        # key check and again inside the MERGE would let a nondeterministic
        # query — or an upstream table that changed between the two jobs —
        # merge a different, unvalidated rowset than the one that passed
        # validation (issue #142 review).
        staging = staging_table_name(table)
        staging_ref = self.table_ref(staging)
        try:
            try:
                self._run_query(f"CREATE TABLE {staging_ref} AS {select_sql}")
            except Exception as e:
                raise AdapterError(
                    f"Incremental SQL model staging for '{table}' failed "
                    f"[{type(e).__name__}]"
                ) from e

            check_rows = list(
                self._run_query(
                    build_key_check_sql(f"SELECT * FROM {staging_ref}", key)
                ).result()
            )
            null_count, duplicate_count = (
                tuple(check_rows[0].values()) if check_rows else (0, 0)
            )
            null_count = int(null_count or 0)
            duplicate_count = int(duplicate_count or 0)
            if null_count or duplicate_count:
                raise AdapterError(
                    f"Incremental SQL model '{table}' unique_key '{unique_key}' "
                    f"has {null_count} null and {duplicate_count} duplicate "
                    "value(s) in the query result."
                )

            staging_schema = self._relation_schema(staging)
            source_cols = [c.name for c in staging_schema.columns]
            if unique_key not in source_cols:
                raise AdapterError(
                    f"Incremental SQL model '{table}' query does not select its "
                    f"unique_key column '{unique_key}'"
                )
            target_cols = self._table_columns(table) or []
            if unique_key not in target_cols:
                # The key changed (or was never in this target). Appending it
                # as "just another new column" would leave every existing row
                # with a NULL key, so this is fatal under every
                # on_schema_change policy, not only `fail`.
                raise AdapterError(
                    f"Incremental SQL model '{table}' unique_key '{unique_key}' "
                    "does not exist in the current target table (the key may "
                    "have changed). Run with --full-refresh to rebuild the "
                    "target under the new key."
                )
            insert_cols = self._reconcile_sql_schema(
                table,
                staging_schema,
                target_cols,
                on_schema_change,
                target_schema=self._relation_schema(table),
                unique_key=unique_key,
            )
            # From the reconciled columns, not everything staged: under
            # `on_schema_change: ignore` a newly selected layout column is not
            # in the target, and a predicate on `T.<it>` fails the run that
            # policy promises to let through.
            prunable = self._prunable_merge_columns_from_staging(
                staging, options, key_col=unique_key, staged_columns=insert_cols
            )

            other_cols = [c for c in insert_cols if c != unique_key]
            update_set = ", ".join(
                f"T.{self.quote_ident(c)} = S.{self.quote_ident(c)}"
                for c in other_cols
            )
            insert_col_list = ", ".join(self.quote_ident(c) for c in insert_cols)
            insert_val_list = ", ".join(
                f"S.{self.quote_ident(c)}" for c in insert_cols
            )
            # A single MERGE is one atomic DML statement — it either fully
            # commits or fails, so a failed merge never leaves the target
            # partially updated. USING references the staged table directly
            # (not the original select_sql), so the merged rowset is exactly
            # what was validated above. The layout-pruned form (issue #664)
            # keeps that: its guard and its one MERGE run in one script.
            merge_sql = self._layout_pruned_merge(
                table,
                staging,
                key_col=unique_key,
                prunable=prunable,
                target_alias="T",
                source_alias="S",
                merge_body=(
                    f"WHEN MATCHED THEN UPDATE SET {update_set} "
                    if update_set
                    else ""
                )
                + f"WHEN NOT MATCHED THEN INSERT ({insert_col_list}) "
                f"VALUES ({insert_val_list})",
            )
            try:
                job = self._run_query(merge_sql)
            except Exception as e:
                raise AdapterError(
                    f"Incremental SQL model materialization for '{table}' "
                    f"failed [{type(e).__name__}]"
                ) from e
            _log_publication(
                "incremental sql merge", self.table_ref(table), job, key=unique_key
            )
            affected = _merge_rows_affected(job, scripted=bool(prunable.columns))
            job_metadata: dict[str, Any] = {}
            job_id = getattr(job, "job_id", None)
            if job_id:
                job_metadata["job_id"] = job_id
            return SqlMaterializationResult(
                relation=self.table_ref(table),
                rows_written=affected,
                job_metadata=job_metadata,
            )
        finally:
            self.drop_table(staging)

    def _relation_schema(self, table: str) -> SqlRelationSchema:
        """Full column name + type schema of an existing table (unlike
        `_table_columns`, which discards types)."""
        bq_table = self.client.get_table(self._table_id(table))
        columns = tuple(
            SqlRelationColumn(name=str(f.name), data_type=str(f.field_type))
            for f in bq_table.schema
        )
        return SqlRelationSchema(columns=columns)

    def _reconcile_sql_schema(
        self,
        table: str,
        source_schema: SqlRelationSchema,
        target_cols: list[str],
        on_schema_change: str,
        *,
        target_schema: SqlRelationSchema,
        unique_key: str,
    ) -> list[str]:
        """Compares the compiled query's schema against the existing target's
        columns and applies the on_schema_change policy — the BigQuery analogue
        of DuckDB's `_reconcile_sql_schema`."""
        source_cols = [c.name for c in source_schema.columns]
        plan = plan_schema_change(
            target_cols,
            source_cols,
            on_schema_change,
            table,
            type_drift=find_type_drift(
                {c.name: c.data_type for c in target_schema.columns},
                {c.name: c.data_type for c in source_schema.columns},
                bigquery_types_compatible,
                skip=(),
            ),
            key_col=unique_key,
        )
        if plan.columns_to_add:
            types_by_name = {c.name: c.data_type for c in source_schema.columns}
            for col in plan.columns_to_add:
                self._run_query(
                    f"ALTER TABLE {self.table_ref(table)} "
                    f"ADD COLUMN {self.quote_ident(col)} {types_by_name[col]}"
                )
        return plan.columns_to_load

    @_serialized_write
    def materialize_full(
        self, table: str, df: pl.DataFrame, *, options: BaseModel | None = None
    ) -> int:
        if df.width == 0:
            self.drop_table(table)
            return 0
        # The table is rebuilt from `df`, so an all-null column is typed
        # STRING rather than whatever the loader infers (issue #907).
        df = _typed_empty_columns(df, ())
        bigquery = _bigquery()
        job_config = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.PARQUET,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        )
        layout = self._layout(options)
        if layout is not None and layout.table_format == "iceberg":
            return self._iceberg_full_materialize(table, df, layout)
        if layout is None:
            self._load_parquet(table, df, job_config)
            return df.height

        # A load job cannot change an existing table's partitioning or
        # clustering spec, and dropping the target up front would make a bad
        # layout declaration destructive. Build the replacement in a staging
        # table — the load validates partition/cluster columns against the
        # data — then swap.
        self._apply_layout_to_load(job_config, options)
        staging = staging_table_name(table)
        target_dropped = False
        try:
            self._load_parquet(staging, df, job_config)
            if self._partition_spec_matches(table, layout):
                # One CREATE OR REPLACE swaps the replacement in atomically;
                # BigQuery permits it whenever the partitioning spec is
                # unchanged (clustering and table options may differ), and a
                # failed statement leaves the target untouched.
                self._run_query(
                    f"CREATE OR REPLACE TABLE {self.table_ref(table)}"
                    f"{self._ddl_layout_clauses(options)} "
                    f"AS SELECT * FROM {self.table_ref(staging)}",
                    job_labels=layout.labels or None,
                )
                self.drop_table(staging)
                return df.height
            # A partitioning-spec migration cannot replace atomically:
            # configure the replacement, then drop and rename. The target
            # only drops after the replacement is fully created and
            # configured, so a bad layout never destroys the last good table.
            self._apply_post_create_options(staging, options)
            self.drop_table(table)
            target_dropped = True
            self._rename_table(staging, table, job_labels=layout.labels or None)
        except BaseException as error:
            if target_dropped:
                error.add_note(
                    f"Target '{table}' was dropped but the swap failed; the "
                    f"replacement data is preserved in '{staging}'."
                )
            else:
                try:
                    self.drop_table(staging)
                except Exception as cleanup_error:
                    error.add_note(f"Failed to clean staging table: {cleanup_error}")
            raise
        return df.height

    def _partition_spec_matches(
        self, table: str, layout: BigQueryWarehouseOptions | None
    ) -> bool:
        """Whether `table`'s partitioning spec already matches the declared
        layout (a missing target trivially matches), making CREATE OR REPLACE
        a valid — and atomic — full replacement. BigQuery rejects replacing a
        table under a different partitioning spec; clustering and table
        options are free to change."""
        try:
            existing = self.client.get_table(self._table_id(table))
        except _not_found_error():
            return True
        time_part = getattr(existing, "time_partitioning", None)
        range_part = getattr(existing, "range_partitioning", None)
        pb = layout.partition_by if layout is not None else None
        if pb is None:
            return time_part is None and range_part is None
        if pb.data_type == "int64":
            assert pb.range is not None
            if range_part is None:
                return False
            existing_range = range_part.range_
            return bool(
                range_part.field == pb.field
                and existing_range.start == pb.range.start
                and existing_range.end == pb.range.end
                and existing_range.interval == pb.range.interval
            )
        return bool(
            time_part is not None
            and time_part.type_ == pb.granularity.upper()
            and getattr(time_part, "field", None) == pb.field
        )

    def _rename_table(
        self, current: str, new_name: str, *, job_labels: dict[str, str] | None = None
    ) -> None:
        self._run_query(
            f"ALTER TABLE {self.table_ref(current)} "
            f"RENAME TO {self.quote_ident(new_name)}",
            job_labels=job_labels,
        )

    @_serialized_write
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
        if df.height == 0:
            return 0
        validate_incremental_keys(df, key_col)
        bigquery = _bigquery()
        load_df = df
        allow_field_addition = False

        layout = self._layout(options)
        is_iceberg = layout is not None and layout.table_format == "iceberg"

        existing_table = self._existing_table(table)
        if existing_table is None:
            # A first batch's all-null column is created STRING (issue #907).
            load_df = _typed_empty_columns(load_df, ())
            if is_iceberg:
                assert layout is not None
                self._create_iceberg_table(table, load_df, layout)
                self._iceberg_append_load(table, load_df, layout)
                return df.height
            job_config = bigquery.LoadJobConfig(
                source_format=bigquery.SourceFormat.PARQUET,
                write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
            )
            self._apply_layout_to_load(job_config, options)
            self._load_parquet(table, load_df, job_config)
            self._apply_post_create_options(table, options)
            return df.height

        # Fail fast on a storage-format mismatch (issue #289). An existing target
        # is written through the standard MERGE/load path regardless of the
        # declared `table_format`, so a config that declares Iceberg against a
        # standard target (or vice versa) would silently leave the format
        # unchanged and report success forever. Only --full-refresh (which routes
        # through materialize_full → _iceberg_full_materialize) can change the
        # stored format, so surface that instead of a silent no-op.
        self._check_incremental_format(table, existing_table, declared_iceberg=is_iceberg)

        existing = [f.name for f in existing_table.schema]
        if key_col not in existing:
            raise AdapterError(
                f"Incremental target '{table}' is missing key column '{key_col}'"
            )
        plan = plan_schema_change(
            existing,
            list(df.columns),
            on_schema_change,
            table,
            type_drift=self._dataframe_type_drift(existing_table, df),
            key_col=key_col,
        )
        allow_field_addition = plan.allow_field_addition
        if plan.columns_to_load != list(df.columns):
            load_df = df.select(plan.columns_to_load)
        load_df = _typed_empty_columns(load_df, existing_table.schema)

        job_labels = layout.labels if layout is not None else None
        insert_overwrite = (
            layout is not None and layout.incremental_strategy == "insert_overwrite"
        )
        if insert_overwrite:
            assert layout is not None and layout.partition_by is not None
            if layout.partition_by.field not in load_df.columns:
                raise AdapterError(
                    f"insert_overwrite on '{table}' needs partition column "
                    f"'{layout.partition_by.field}' in the incremental batch"
                )

        if allow_field_addition:
            if is_iceberg:
                # Iceberg load jobs are append-only and cannot evolve the target
                # schema, so add the new columns with DDL instead.
                self._iceberg_add_columns(
                    table, load_df, [c for c in load_df.columns if c not in existing]
                )
            else:
                schema_config = bigquery.LoadJobConfig(
                    source_format=bigquery.SourceFormat.PARQUET,
                    write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
                    schema_update_options=[
                        bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION
                    ],
                )
                self._load_parquet(table, load_df.head(0), schema_config)

        staging = staging_table_name(table)
        staging_config = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.PARQUET,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        )
        try:
            self._load_parquet(staging, load_df, staging_config)
            if insert_overwrite:
                assert layout is not None and layout.partition_by is not None
                job = self._run_query(
                    self._insert_overwrite_script(
                        table, staging, list(load_df.columns), layout.partition_by
                    ),
                    job_labels=job_labels,
                )
                _log_publication(
                    "incremental insert_overwrite",
                    self.table_ref(table),
                    job,
                    key=layout.partition_by.field,
                )
            else:
                final_columns = [*existing]
                final_columns.extend(
                    c for c in load_df.columns if c not in final_columns
                )
                assignments = ", ".join(
                    f"target.{self.quote_ident(column)} = "
                    f"source.{self.quote_ident(column)}"
                    if column in load_df.columns
                    else f"target.{self.quote_ident(column)} = NULL"
                    for column in final_columns
                )
                insert_columns = ", ".join(
                    self.quote_ident(column) for column in load_df.columns
                )
                insert_values = ", ".join(
                    f"source.{self.quote_ident(column)}" for column in load_df.columns
                )
                # Change-detection fingerprint (issue #281): a matched row is
                # updated only when a listed column differs, so re-publishing an
                # unchanged row does not rewrite its (possibly large) payload
                # columns and BigQuery bills far fewer bytes for that MERGE.
                when_matched = "WHEN MATCHED THEN UPDATE SET"
                if update_when_changed:
                    validate_update_when_changed_columns(
                        update_when_changed, load_df.columns, existing, table
                    )
                    changed = change_predicate(
                        update_when_changed, self.quote_ident
                    )
                    when_matched = f"WHEN MATCHED AND ({changed}) THEN UPDATE SET"
                job = self._run_query(
                    self._layout_pruned_merge(
                        table,
                        staging,
                        key_col=key_col,
                        prunable=self._prunable_merge_columns(
                            load_df, options, key_col=key_col
                        ),
                        target_alias="target",
                        source_alias="source",
                        merge_body=(
                            f"{when_matched} {assignments} "
                            f"WHEN NOT MATCHED THEN INSERT ({insert_columns}) "
                            f"VALUES ({insert_values})"
                        ),
                    ),
                    job_labels=job_labels,
                )
                _log_publication(
                    "incremental merge", self.table_ref(table), job, key=key_col
                )
        except BaseException as error:
            try:
                self.drop_table(staging)
            except Exception as cleanup_error:
                error.add_note(f"Failed to clean staging table: {cleanup_error}")
            raise
        else:
            self.drop_table(staging)
        return df.height

    @_serialized_write
    def append_rows(self, table: str, df: pl.DataFrame) -> int:
        if df.height == 0:
            return 0
        bigquery = _bigquery()
        # WRITE_APPEND with the default CREATE_IF_NEEDED disposition both
        # creates the log on first write and adds to it thereafter, in one
        # job — no existence probe, so concurrent writers cannot race between
        # the check and the insert.
        job_config = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.PARQUET,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
            # A log outlives the release that created it, so a later stel
            # adding a column must widen the table rather than fail every
            # write — silently, given best-effort log writes (Codex review,
            # #334). Addition only: nothing is dropped or retyped.
            schema_update_options=[
                bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION
            ],
        )
        self._load_parquet(table, df, job_config)
        return df.height

    @_serialized_write
    def materialize_full_chunks(
        self,
        table: str,
        chunks: Iterable[pl.DataFrame],
        *,
        options: BaseModel | None = None,
    ) -> int:
        bigquery = _bigquery()
        layout = self._layout(options)
        job_labels = layout.labels if layout is not None else None
        staging = staging_table_name(table)
        replacement: str | None = None
        target_dropped = False
        total = 0
        first = True
        try:
            for df in chunks:
                job_config = bigquery.LoadJobConfig(
                    source_format=bigquery.SourceFormat.PARQUET,
                    write_disposition=(
                        bigquery.WriteDisposition.WRITE_TRUNCATE
                        if first
                        else bigquery.WriteDisposition.WRITE_APPEND
                    ),
                )
                if job_labels:
                    job_config.labels = dict(job_labels)
                if not first:
                    # Union intra-run schema drift: new columns are added,
                    # columns missing from a chunk load as NULL.
                    job_config.schema_update_options = [
                        bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION
                    ]
                untyped = df
                df = _typed_empty_columns(df, ())
                if not first and df.schema != untyped.schema:
                    # The first chunk decided what these columns are.
                    staged = self._existing_table(staging)
                    assert staged is not None
                    df = _typed_empty_columns(untyped, staged.schema)
                self._load_parquet(staging, df, job_config)
                first = False
                total += df.height
            if first:
                return self.materialize_full(table, pl.DataFrame())
            if layout is not None and layout.table_format == "iceberg":
                # Iceberg cannot CREATE OR REPLACE or be renamed into; build the
                # explicit-schema target from the staged rows and INSERT them.
                # Non-atomic like the single-frame Iceberg full path.
                schema_df = self._schema_probe_df(self.table_ref(staging))
                create_sql = self._iceberg_create_sql(table, schema_df, layout)
                self.drop_table(table)
                self._run_query(create_sql, job_labels=job_labels)
                self._run_query(
                    f"INSERT INTO {self.table_ref(table)} "
                    f"SELECT * FROM {self.table_ref(staging)}",
                    job_labels=job_labels,
                )
                self.drop_table(staging)
                return total
            layout_clauses = self._ddl_layout_clauses(options)
            if not layout_clauses or self._partition_spec_matches(table, layout):
                # One CREATE OR REPLACE swaps the staged rows in atomically;
                # BigQuery permits it whenever the partitioning spec is
                # unchanged (clustering and table options may differ). The
                # statement validates the declared layout against real columns
                # and leaves the target untouched if it fails.
                self._run_query(
                    f"CREATE OR REPLACE TABLE {self.table_ref(table)}"
                    f"{layout_clauses} "
                    f"AS SELECT * FROM {self.table_ref(staging)}",
                    job_labels=job_labels,
                )
            else:
                # A partitioning-spec migration cannot replace atomically:
                # materialize the replacement (validating the declared layout
                # against real columns), then drop and rename. The target only
                # drops after the replacement fully exists, so a bad layout
                # never destroys the last good table.
                replacement = staging_table_name(table)
                self._run_query(
                    f"CREATE TABLE {self.table_ref(replacement)}{layout_clauses} "
                    f"AS SELECT * FROM {self.table_ref(staging)}",
                    job_labels=job_labels,
                )
                self.drop_table(table)
                target_dropped = True
                self._rename_table(replacement, table, job_labels=job_labels)
        except BaseException as error:
            if target_dropped:
                error.add_note(
                    f"Target '{table}' was dropped but the swap failed; the "
                    f"replacement data is preserved in '{replacement}'."
                )
                cleanup = [staging]
            else:
                cleanup = [staging, replacement] if replacement else [staging]
            for name in cleanup:
                try:
                    self.drop_table(name)
                except Exception as cleanup_error:
                    error.add_note(f"Failed to clean staging table: {cleanup_error}")
            raise
        else:
            self.drop_table(staging)
        return total

    def _table_columns(self, table: str) -> list[str] | None:
        bq_table = self._existing_table(table)
        return None if bq_table is None else [f.name for f in bq_table.schema]

    def _existing_table(self, table: str) -> Any | None:
        """The target's BigQuery Table object, or None if it does not exist."""
        try:
            return self.client.get_table(self._table_id(table))
        except _not_found_error():
            return None

    @staticmethod
    def _table_is_iceberg(bq_table: Any) -> bool:
        """Whether an existing target is actually stored as a managed Iceberg /
        BigLake table. Derived from the target's real metadata, not the declared
        config — the two can disagree (issue #289)."""
        if getattr(bq_table, "biglake_configuration", None) is not None:
            return True
        properties = getattr(bq_table, "_properties", None)
        return isinstance(properties, dict) and (
            properties.get("biglakeConfiguration") is not None
        )

    def _check_incremental_format(
        self, table: str, existing_table: Any, *, declared_iceberg: bool
    ) -> None:
        """Raise when the declared storage format disagrees with the existing
        target's actual format (issue #289). Incremental publication cannot
        change a table's format in place; --full-refresh rebuilds it."""
        target_is_iceberg = self._table_is_iceberg(existing_table)
        if target_is_iceberg == declared_iceberg:
            return
        if declared_iceberg:
            raise AdapterError(
                f"Incremental target '{table}' exists as a standard table but the "
                "config declares `table_format: iceberg`. Re-run with "
                "--full-refresh to rebuild it as Iceberg."
            )
        raise AdapterError(
            f"Incremental target '{table}' exists as an Iceberg table but the "
            "config does not declare `table_format: iceberg`. Re-run with "
            "--full-refresh to rebuild it as a standard table, or add "
            "`table_format: iceberg` to keep it as Iceberg."
        )

    @_serialized_write
    def delete_rows(self, table: str, *, key_col: str, keys: list[str]) -> int:
        if not keys or self._table_columns(table) is None:
            return 0
        # Batch the key set so the request never carries an unbounded array (#260).
        affected = 0
        for chunk in _chunked(keys, _KEY_REQUEST_BATCH):
            job = self._run_query(
                f"DELETE FROM {self.table_ref(table)} "
                f"WHERE {self.quote_ident(key_col)} IN UNNEST(?)",
                [chunk],
            )
            affected += int(job.num_dml_affected_rows or 0)
        return affected

    @_serialized_write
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
        scoped_keys = target_keys if state_record_keys is None else list(state_record_keys)
        validate_state_keys(scoped_keys)
        target_exists = bool(target_keys) and self._table_columns(table) is not None
        if not target_exists and not scoped_keys:
            return 0
        # One atomic transaction deletes the target rows and their state together
        # (issue #229). Small key sets ride inline as array params; large sets are
        # staged into temp tables the transaction references, so the request stays
        # bounded without splitting the atomic delete into non-atomic chunks (#260).
        if max(len(target_keys), len(scoped_keys)) <= _STATE_MERGE_INLINE_MAX:
            return self._delete_rows_and_state_inline(
                table, key_col, target_keys, scoped_keys, state_scope, target_exists
            )
        return self._delete_rows_and_state_staged(
            table,
            key_col,
            target_keys,
            scoped_keys,
            state_scope,
            target_exists,
            reuse_state_from_target=state_record_keys is None,
        )

    @_serialized_write
    def delete_guarded_extraction_rows(
        self,
        table: str,
        *,
        keys: Sequence[str],
        state_scope: StateScope,
        expected_state: Mapping[str, StateValue],
    ) -> int:
        """Compare the complete reviewed baseline and delete in one transaction."""
        validate_state_keys(keys)
        if not keys or not set(keys).issubset(expected_state):
            raise AdapterError("Invalid guarded extraction deletion set")
        records = [
            StateRecord(key, value.input_fingerprint, value.code_version)
            for key, value in expected_state.items()
        ]
        validate_state_records(records)
        bigquery = _bigquery()
        load = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.PARQUET,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        )
        baseline = staging_table_name("guard_baseline")
        deleted_keys = staging_table_name("guard_deleted")
        try:
            self._load_state_records(baseline, records, load)
            self._load_keys(deleted_keys, keys, load)
            state = self._state_ref
            target = self.table_ref(table)
            prior = self.table_ref(baseline)
            removals = self.table_ref(deleted_keys)
            scope = (
                "model_name = guard_model AND state_scope = guard_stage "
                "AND target_identity = guard_target"
            )
            columns = "record_key, input_fingerprint, code_version"
            sql = f"""
DECLARE guard_model STRING DEFAULT ?;
DECLARE guard_stage STRING DEFAULT ?;
DECLARE guard_target STRING DEFAULT ?;
DECLARE deleted_count INT64 DEFAULT 0;
DECLARE guard_valid BOOL DEFAULT FALSE;
BEGIN TRANSACTION;
-- Acquire the mutation locks before checking the snapshot. Both updates roll
-- back if either check fails; on success these same rows are deleted below.
UPDATE {state} SET input_fingerprint = input_fingerprint
  WHERE {scope} AND record_key IN (SELECT k FROM {removals});
UPDATE {target} SET document_id = document_id WHERE document_id IN (SELECT k FROM {removals});
SET guard_valid = IF(
  (SELECT COUNT(*) = COUNT(DISTINCT record_key) FROM {state} WHERE {scope})
  AND NOT EXISTS (SELECT {columns} FROM {state} WHERE {scope}
                  EXCEPT DISTINCT SELECT {columns} FROM {prior})
  AND NOT EXISTS (SELECT {columns} FROM {prior}
                  EXCEPT DISTINCT SELECT {columns} FROM {state} WHERE {scope}),
  TRUE, ERROR('Guarded extraction state changed; retry and review again'));
SET guard_valid = IF(
  (SELECT COUNT(*) = COUNT(DISTINCT document_id) FROM {target})
  AND NOT EXISTS (SELECT DISTINCT document_id, content_hash, code_version FROM {target}
              EXCEPT DISTINCT SELECT {columns} FROM {prior})
  AND NOT EXISTS (SELECT {columns} FROM {prior}
                  EXCEPT DISTINCT
                  SELECT DISTINCT document_id, content_hash, code_version FROM {target}),
  TRUE, ERROR('Guarded extraction target and state disagree'));
DELETE FROM {target} WHERE document_id IN (SELECT k FROM {removals});
SET deleted_count = @@row_count;
DELETE FROM {state} WHERE {scope} AND record_key IN (SELECT k FROM {removals});
COMMIT TRANSACTION;
SELECT deleted_count;
"""
            result = self.scalar(
                sql, [state_scope.model_name, state_scope.stage, state_scope.target_identity]
            )
            return int(result or 0)
        finally:
            for staging in (baseline, deleted_keys):
                self._delete_table_claimed(self._table_id(staging), not_found_ok=True)


    def _delete_rows_and_state_inline(
        self,
        table: str,
        key_col: str,
        target_keys: list[Any],
        scoped_keys: list[str],
        state_scope: StateScope,
        target_exists: bool,
    ) -> int:
        statements = ["DECLARE deleted_count INT64 DEFAULT 0;", "BEGIN TRANSACTION;"]
        params: list[Any] = []
        if target_exists:
            statements.extend(
                [
                    f"DELETE FROM {self.table_ref(table)} "
                    f"WHERE {self.quote_ident(key_col)} IN UNNEST(?);",
                    "SET deleted_count = @@row_count;",
                ]
            )
            params.append(target_keys)
        if scoped_keys:
            statements.append(
                f"DELETE FROM {self._state_ref} "
                "WHERE model_name = ? AND state_scope = ? AND target_identity = ? "
                "AND record_key IN UNNEST(?);"
            )
            params.extend(
                [
                    state_scope.model_name,
                    state_scope.stage,
                    state_scope.target_identity,
                    scoped_keys,
                ]
            )
        statements.extend(["COMMIT TRANSACTION;", "SELECT deleted_count;"])
        deleted = self.scalar("\n".join(statements), params)
        return int(deleted or 0)

    def _delete_rows_and_state_staged(
        self,
        table: str,
        key_col: str,
        target_keys: list[Any],
        scoped_keys: list[str],
        state_scope: StateScope,
        target_exists: bool,
        *,
        reuse_state_from_target: bool,
    ) -> int:
        bigquery = _bigquery()
        append = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.PARQUET,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        )
        target_staging: str | None = None
        state_staging: str | None = None
        try:
            statements = [
                "DECLARE deleted_count INT64 DEFAULT 0;",
                "BEGIN TRANSACTION;",
            ]
            params: list[Any] = []
            if target_exists:
                target_staging = staging_table_name("delete_target")
                self._load_keys(target_staging, target_keys, append)
                statements.extend(
                    [
                        f"DELETE FROM {self.table_ref(table)} "
                        f"WHERE {self.quote_ident(key_col)} IN "
                        f"(SELECT k FROM {self.table_ref(target_staging)});",
                        "SET deleted_count = @@row_count;",
                    ]
                )
            if scoped_keys:
                if reuse_state_from_target and target_staging is not None:
                    # scoped_keys IS target_keys — reuse the staged set, no reload.
                    state_source = target_staging
                else:
                    state_staging = staging_table_name("delete_state")
                    self._load_keys(state_staging, scoped_keys, append)
                    state_source = state_staging
                statements.append(
                    f"DELETE FROM {self._state_ref} "
                    "WHERE model_name = ? AND state_scope = ? AND target_identity = ? "
                    f"AND record_key IN (SELECT k FROM {self.table_ref(state_source)});"
                )
                params.extend(
                    [
                        state_scope.model_name,
                        state_scope.stage,
                        state_scope.target_identity,
                    ]
                )
            statements.extend(["COMMIT TRANSACTION;", "SELECT deleted_count;"])
            deleted = self.scalar("\n".join(statements), params or None)
            return int(deleted or 0)
        finally:
            for staging in (target_staging, state_staging):
                if staging is not None:
                    self._delete_table_claimed(self._table_id(staging), not_found_ok=True)

    def _load_keys(self, table: str, keys: Sequence[Any], job_config: Any) -> None:
        """Stream a key set into a single-column (`k`) staging table via bounded
        Parquet loads, so a large IN-list can reference the table instead of
        shipping every key as an array query parameter. The column dtype is
        inferred from the keys — never coerced to string — so the staged
        subquery still matches a native (e.g. INT64) key column (#260 review)."""
        for chunk in _chunked(keys, _STATE_MERGE_LOAD_BATCH):
            self._load_parquet(table, pl.DataFrame({"k": chunk}), job_config)

    def _load_state_records(
        self, table: str, records: Sequence[StateRecord], job_config: Any
    ) -> None:
        """Stream state records into a staging table (record_key/input_fingerprint/
        code_version) via bounded Parquet loads, so a large state MERGE can read
        the table instead of shipping parallel array query parameters."""
        for chunk in _chunked(records, _STATE_MERGE_LOAD_BATCH):
            df = pl.DataFrame(
                {
                    "record_key": [r.record_key for r in chunk],
                    "input_fingerprint": [r.input_fingerprint for r in chunk],
                    "code_version": [r.code_version for r in chunk],
                },
                schema={
                    "record_key": pl.String,
                    "input_fingerprint": pl.String,
                    "code_version": pl.String,
                },
            )
            self._load_parquet(table, df, job_config)

    @_serialized_write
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
        if new_rows.height > 0:
            validate_incremental_keys(new_rows, child_key)
        bigquery = _bigquery()

        target = self._existing_table(table)

        # First run: create an empty table from the schema so the transactional
        # MERGE path below can run for both children and state in one script,
        # eliminating the gap where a failed state merge leaves committed children
        # without state (issue #229 P1).
        if target is None:
            if new_rows.width > 0:
                create_config = bigquery.LoadJobConfig(
                    source_format=bigquery.SourceFormat.PARQUET,
                    write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
                )
                self._apply_layout_to_load(create_config, options)
                self._load_parquet(
                    table, _typed_empty_columns(new_rows.head(0), ()), create_config
                )
                self._apply_post_create_options(table, options)
                target = self._existing_table(table)
            else:
                # No schema available; only state needs advancing (no children to be
                # inconsistent with when the table does not exist yet).
                if state_records:
                    self._merge_state(state_scope, state_records, replace=False)
                return new_rows.height

        # Existing table: build one atomic multi-statement script.
        assert target is not None
        existing = [field.name for field in target.schema]
        load_df = new_rows
        if new_rows.height > 0:
            plan = plan_schema_change(
                existing,
                list(new_rows.columns),
                on_schema_change,
                table,
                type_drift=self._dataframe_type_drift(target, new_rows),
                key_col=child_key,
            )
            if plan.columns_to_load != list(new_rows.columns):
                load_df = new_rows.select(plan.columns_to_load)
            load_df = _typed_empty_columns(load_df, target.schema)
            if plan.allow_field_addition:
                schema_config = bigquery.LoadJobConfig(
                    source_format=bigquery.SourceFormat.PARQUET,
                    write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
                    schema_update_options=[
                        bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION
                    ],
                )
                self._load_parquet(table, load_df.head(0), schema_config)

        # Stage the child rows, and any large parent-id / state-record set, into
        # temp tables the transaction references — so the request never carries an
        # unbounded array while the delete + child MERGE + state MERGE stay one
        # atomic script (#260). Every staging table name is chosen before its load
        # and loaded inside the try, so a mid-load failure still cleans them up.
        append_config = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.PARQUET,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        )
        staging: str | None = (
            staging_table_name(table)
            if load_df.height > 0
            else None
        )
        parent_staging: str | None = (
            staging_table_name("replace_parents")
            if parent_ids and len(parent_ids) > _STATE_MERGE_INLINE_MAX
            else None
        )
        state_staging: str | None = (
            staging_table_name("replace_state")
            if state_records and len(state_records) > _STATE_MERGE_INLINE_MAX
            else None
        )
        staging_tables = [
            t for t in (staging, parent_staging, state_staging) if t is not None
        ]

        try:
            if staging is not None:
                staging_config = bigquery.LoadJobConfig(
                    source_format=bigquery.SourceFormat.PARQUET,
                    write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
                )
                self._load_parquet(staging, load_df, staging_config)
            if parent_staging is not None:
                self._load_keys(parent_staging, list(parent_ids), append_config)
            if state_staging is not None:
                self._load_state_records(state_staging, state_records, append_config)

            statements: list[str] = ["BEGIN TRANSACTION;"]
            params: list[Any] = []

            if parent_ids:
                if parent_staging is not None:
                    statements.append(
                        f"DELETE FROM {self.table_ref(table)} "
                        f"WHERE {self.quote_ident(parent_key)} IN "
                        f"(SELECT k FROM {self.table_ref(parent_staging)});"
                    )
                else:
                    statements.append(
                        f"DELETE FROM {self.table_ref(table)} "
                        f"WHERE {self.quote_ident(parent_key)} IN UNNEST(?);"
                    )
                    params.append(list(parent_ids))

            if staging is not None:
                final_columns = list(existing)
                final_columns.extend(
                    c for c in load_df.columns if c not in final_columns
                )
                key = self.quote_ident(child_key)
                assignments = ", ".join(
                    f"target.{self.quote_ident(col)} = source.{self.quote_ident(col)}"
                    if col in load_df.columns
                    else f"target.{self.quote_ident(col)} = NULL"
                    for col in final_columns
                )
                insert_cols_str = ", ".join(
                    self.quote_ident(c) for c in load_df.columns
                )
                insert_vals_str = ", ".join(
                    f"source.{self.quote_ident(c)}" for c in load_df.columns
                )
                statements.append(
                    f"MERGE {self.table_ref(table)} AS target "
                    f"USING {self.table_ref(staging)} AS source "
                    f"ON target.{key} = source.{key} "
                    f"WHEN MATCHED THEN UPDATE SET {assignments} "
                    f"WHEN NOT MATCHED THEN INSERT ({insert_cols_str}) "
                    f"VALUES ({insert_vals_str});"
                )

            if state_records:
                if state_staging is not None:
                    source_select = (
                        "    SELECT ? AS model_name, ? AS state_scope,\n"
                        "        ? AS target_identity,\n"
                        "        record_key, input_fingerprint, code_version\n"
                        f"    FROM {self.table_ref(state_staging)}\n"
                    )
                else:
                    source_select = (
                        "    SELECT\n"
                        "        ? AS model_name,\n"
                        "        ? AS state_scope,\n"
                        "        ? AS target_identity,\n"
                        "        ids[OFFSET(o)] AS record_key,\n"
                        "        fs[OFFSET(o)] AS input_fingerprint,\n"
                        "        vs[OFFSET(o)] AS code_version\n"
                        "    FROM (SELECT ? AS ids, ? AS fs, ? AS vs),\n"
                        "        UNNEST(GENERATE_ARRAY(0, ARRAY_LENGTH(ids) - 1)) AS o\n"
                    )
                statements.append(
                    f"MERGE {self._state_ref} AS target\n"
                    "USING (\n"
                    f"{source_select}"
                    ") AS source\n"
                    "ON target.model_name = source.model_name\n"
                    "    AND target.state_scope = source.state_scope\n"
                    "    AND target.target_identity = source.target_identity\n"
                    "    AND target.record_key = source.record_key\n"
                    "WHEN MATCHED THEN UPDATE SET\n"
                    "    input_fingerprint = source.input_fingerprint,\n"
                    "    code_version = source.code_version,\n"
                    "    last_run_at = CURRENT_TIMESTAMP()\n"
                    "WHEN NOT MATCHED THEN INSERT\n"
                    "    (model_name, state_scope, target_identity, record_key,\n"
                    "     input_fingerprint, code_version, last_run_at)\n"
                    "    VALUES (source.model_name, source.state_scope,\n"
                    "            source.target_identity, source.record_key,\n"
                    "            source.input_fingerprint, source.code_version,\n"
                    "            CURRENT_TIMESTAMP());"
                )
                params.extend(
                    [
                        state_scope.model_name,
                        state_scope.stage,
                        state_scope.target_identity,
                    ]
                )
                if state_staging is None:
                    params.extend(
                        [
                            [r.record_key for r in state_records],
                            [r.input_fingerprint for r in state_records],
                            [r.code_version for r in state_records],
                        ]
                    )

            statements.append("COMMIT TRANSACTION;")
            if len(statements) > 2:
                self._run_query("\n".join(statements), params or None)
        except BaseException as error:
            for staging_table in staging_tables:
                try:
                    self.drop_table(staging_table)
                except Exception as cleanup_error:
                    error.add_note(
                        f"Failed to clean staging table {staging_table}: {cleanup_error}"
                    )
            raise
        else:
            for staging_table in staging_tables:
                self.drop_table(staging_table)
        return new_rows.height

    @_serialized_write
    def drop_table(self, table: str) -> None:
        self._delete_table_claimed(self._table_id(table), not_found_ok=True)

    def _reset_storage_for_test(self) -> str:
        """Drop the isolated test dataset used by live adapter integration tests."""
        cfg = self._cfg
        dataset_id = f"{cfg.project}.{cfg.schema_name}"
        client = self._client or self._make_client()
        try:
            client.delete_dataset(dataset_id, delete_contents=True, not_found_ok=True)
        finally:
            if self._client is None:
                client.close()
        return f"dropped BigQuery dataset {dataset_id}"

    # ─── state CRUD ──────────────────────────────────────────────────────

    def fetch_state(self, scope: StateScope) -> dict[str, StateValue]:
        result = self.rows(
            f"SELECT record_key, input_fingerprint, code_version FROM {self._state_ref} "
            "WHERE model_name = ? AND state_scope = ? AND target_identity = ?",
            [scope.model_name, scope.stage, scope.target_identity],
        )
        state: dict[str, StateValue] = {}
        for row in result:
            record_key = str(row[0])
            if record_key in state:
                raise AdapterError(
                    "BigQuery state contains duplicate record keys in the requested "
                    "scope; repair the state table before retrying."
                )
            state[record_key] = StateValue(str(row[1]), str(row[2]))
        return state

    @_serialized_write
    def upsert_state(self, scope: StateScope, records: Sequence[StateRecord]) -> None:
        validate_state_records(records)
        if not records:
            return
        self._merge_state(scope, records, replace=False)

    @_serialized_write
    def replace_state(self, scope: StateScope, records: Sequence[StateRecord]) -> None:
        validate_state_records(records)
        self._merge_state(scope, records, replace=True)

    def _merge_state(
        self,
        scope: StateScope,
        records: Sequence[StateRecord],
        *,
        replace: bool,
    ) -> None:
        # A single inline MERGE passes the whole record set as array query
        # parameters, so its one request grows with the record count and fails at
        # scale (SSLEOFError at ~75k, issue #256). Small sets stay inline (cheap,
        # no staging); large sets are staged via bounded Parquet loads and merged
        # from the staging table — still one atomic MERGE.
        if len(records) <= _STATE_MERGE_INLINE_MAX:
            self._merge_state_inline(scope, records, replace=replace)
        else:
            self._merge_state_staged(scope, records, replace=replace)

    def _state_replace_clause(self, replace: bool) -> str:
        return (
            """
            WHEN NOT MATCHED BY SOURCE
                AND target.model_name = ?
                AND target.state_scope = ?
                AND target.target_identity = ?
            THEN DELETE
            """
            if replace
            else ""
        )

    def _merge_state_inline(
        self,
        scope: StateScope,
        records: Sequence[StateRecord],
        *,
        replace: bool,
    ) -> None:
        record_keys = [record.record_key for record in records]
        fingerprints = [record.input_fingerprint for record in records]
        versions = [record.code_version for record in records]
        params: list[Any] = [
            scope.model_name,
            scope.stage,
            scope.target_identity,
            record_keys,
            fingerprints,
            versions,
        ]
        if replace:
            params.extend([scope.model_name, scope.stage, scope.target_identity])
        self._run_query(
            f"""
            MERGE {self._state_ref} AS target
            USING (
                SELECT
                    ? AS model_name,
                    ? AS state_scope,
                    ? AS target_identity,
                    ids[OFFSET(o)] AS record_key,
                    fs[OFFSET(o)] AS input_fingerprint,
                    vs[OFFSET(o)] AS code_version
                FROM (SELECT ? AS ids, ? AS fs, ? AS vs),
                    UNNEST(GENERATE_ARRAY(0, ARRAY_LENGTH(ids) - 1)) AS o
            ) AS source
            ON target.model_name = source.model_name
                AND target.state_scope = source.state_scope
                AND target.target_identity = source.target_identity
                AND target.record_key = source.record_key
            WHEN MATCHED THEN UPDATE SET
                input_fingerprint = source.input_fingerprint,
                code_version = source.code_version,
                last_run_at = CURRENT_TIMESTAMP()
            WHEN NOT MATCHED THEN INSERT
                (model_name, state_scope, target_identity, record_key,
                 input_fingerprint, code_version, last_run_at)
                VALUES (source.model_name, source.state_scope, source.target_identity,
                        source.record_key, source.input_fingerprint,
                        source.code_version, CURRENT_TIMESTAMP())
            {self._state_replace_clause(replace)}
            """,
            params,
        )

    def _merge_state_staged(
        self,
        scope: StateScope,
        records: Sequence[StateRecord],
        *,
        replace: bool,
    ) -> None:
        bigquery = _bigquery()
        staging = staging_table_name("state_merge")
        append_config = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.PARQUET,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        )
        try:
            for start in range(0, len(records), _STATE_MERGE_LOAD_BATCH):
                chunk = records[start : start + _STATE_MERGE_LOAD_BATCH]
                df = pl.DataFrame(
                    {
                        "record_key": [r.record_key for r in chunk],
                        "input_fingerprint": [r.input_fingerprint for r in chunk],
                        "code_version": [r.code_version for r in chunk],
                    },
                    schema={
                        "record_key": pl.String,
                        "input_fingerprint": pl.String,
                        "code_version": pl.String,
                    },
                )
                self._load_parquet(staging, df, append_config)
            params: list[Any] = [scope.model_name, scope.stage, scope.target_identity]
            if replace:
                params.extend([scope.model_name, scope.stage, scope.target_identity])
            self._run_query(
                f"""
                MERGE {self._state_ref} AS target
                USING (
                    SELECT
                        ? AS model_name,
                        ? AS state_scope,
                        ? AS target_identity,
                        record_key, input_fingerprint, code_version
                    FROM {self.table_ref(staging)}
                ) AS source
                ON target.model_name = source.model_name
                    AND target.state_scope = source.state_scope
                    AND target.target_identity = source.target_identity
                    AND target.record_key = source.record_key
                WHEN MATCHED THEN UPDATE SET
                    input_fingerprint = source.input_fingerprint,
                    code_version = source.code_version,
                    last_run_at = CURRENT_TIMESTAMP()
                WHEN NOT MATCHED THEN INSERT
                    (model_name, state_scope, target_identity, record_key,
                     input_fingerprint, code_version, last_run_at)
                    VALUES (source.model_name, source.state_scope,
                            source.target_identity, source.record_key,
                            source.input_fingerprint, source.code_version,
                            CURRENT_TIMESTAMP())
                {self._state_replace_clause(replace)}
                """,
                params,
            )
        finally:
            self._delete_table_claimed(self._table_id(staging), not_found_ok=True)

    @_serialized_write
    def clear_state(self, scope: StateScope) -> None:
        self._run_query(
            f"DELETE FROM {self._state_ref} "
            "WHERE model_name = ? AND state_scope = ? AND target_identity = ?",
            [scope.model_name, scope.stage, scope.target_identity],
        )

    @_serialized_write
    def delete_state(self, scope: StateScope, record_keys: Sequence[str]) -> None:
        validate_state_keys(record_keys)
        if not record_keys:
            return
        # Batch the key set so the request never carries an unbounded array (#260).
        for chunk in _chunked(record_keys, _KEY_REQUEST_BATCH):
            self._run_query(
                f"DELETE FROM {self._state_ref} "
                "WHERE model_name = ? AND state_scope = ? AND target_identity = ? "
                "AND record_key IN UNNEST(?)",
                [
                    scope.model_name,
                    scope.stage,
                    scope.target_identity,
                    chunk,
                ],
            )

    # ─── paged state reconciliation (issue #153) ─────────────────────────

    def _fetch_state_subset(
        self, scope: StateScope, record_keys: Sequence[str]
    ) -> dict[str, StateValue]:
        # Dedupe so a repeated input key cannot be mistaken for a duplicate state
        # row, then batch so the request never carries an unbounded array (#260).
        unique_keys = list(dict.fromkeys(record_keys))
        state: dict[str, StateValue] = {}
        for chunk in _chunked(unique_keys, _KEY_REQUEST_BATCH):
            result = self.rows(
                "SELECT record_key, input_fingerprint, code_version "
                f"FROM {self._state_ref} "
                "WHERE model_name = ? AND state_scope = ? AND target_identity = ? "
                "AND record_key IN UNNEST(?)",
                [
                    scope.model_name,
                    scope.stage,
                    scope.target_identity,
                    chunk,
                ],
            )
            for row in result:
                record_key = str(row[0])
                if record_key in state:
                    raise AdapterError(
                        "BigQuery state contains duplicate record keys in the "
                        "requested scope; repair the state table before retrying."
                    )
                state[record_key] = StateValue(str(row[1]), str(row[2]))
        return state

    def _open_state_page_reader(self, request: StatePageRequest) -> StatePageReader:
        # BigQuery has no cross-statement transactions here; pinning every
        # page (and the absence probe) to one server-side timestamp via
        # `FOR SYSTEM_TIME AS OF` gives the same immutable-snapshot guarantee:
        # interleaved mutations, including the caller's own state deletions,
        # cannot skip or repeat records between pages.
        snapshot_at = self.scalar("SELECT CURRENT_TIMESTAMP()")
        if not isinstance(snapshot_at, datetime):
            raise AdapterError(
                "BigQuery did not return a snapshot timestamp for state paging"
            )
        absence_sql = ""
        probe = request.absent_from
        # Bound separately rather than narrowed in place: each form compiles a
        # different predicate, and a single variable of the union type would
        # make every field access below conditional on a check the reader has
        # to re-derive.
        scope_probe = probe if isinstance(probe, StateScopeAbsenceProbe) else None
        relation_probe = probe if isinstance(probe, StateAbsenceProbe) else None
        probe_params: list[Any] = []
        if scope_probe is not None:
            # Absence from another slice of the same table (issue #635). No
            # CAST: both sides are `record_key`, which is always the
            # stringified id, unlike the relation probe's typed column. Pinned
            # to the same `snapshot_at` as the page itself, so the anti-join
            # cannot see a key the caller's own writes added mid-walk.
            absence_sql = (
                " AND NOT EXISTS (SELECT 1 FROM "
                f"{self._state_ref} AS probe FOR SYSTEM_TIME AS OF ? "
                "WHERE probe.model_name = ? AND probe.state_scope = ? "
                "AND probe.target_identity = ? "
                "AND probe.record_key = state.record_key)"
            )
        if relation_probe is not None:
            try:
                probe_table = self.client.get_table(self._table_id(relation_probe.table))
            except Exception:
                raise AdapterError(
                    "State absence probe relation "
                    f"'{relation_probe.table}.{relation_probe.key_column}' is unavailable"
                ) from None
            probe_column_types = {
                str(field.name): str(field.field_type).upper()
                for field in probe_table.schema
            }
            if relation_probe.key_column not in probe_column_types:
                raise AdapterError(
                    "State absence probe relation "
                    f"'{relation_probe.table}.{relation_probe.key_column}' is unavailable"
                )
            relation_probe.require_predicate_columns(probe_column_types)
            probe_clauses, probe_params = _bigquery_read_clauses(
                self,
                relation_probe.predicates,
                probe_column_types,
                qualifier="probe.",
            )
            probe_filter = "".join(f" AND {clause}" for clause in probe_clauses)
            # `record_key` is always a STRING, because state keys are the
            # stringified id. The probe column need not be -- a numeric id is
            # a supported contract for embed -- and BigQuery refuses to
            # compare STRING to INT64 rather than coercing, so the cast is
            # what lets removal detection run against a typed key at all
            # (issue #428).
            absence_sql = (
                " AND NOT EXISTS (SELECT 1 FROM "
                f"{self.table_ref(relation_probe.table)} AS probe FOR SYSTEM_TIME AS OF ? "
                f"WHERE CAST(probe.{self.quote_ident(relation_probe.key_column)} AS STRING) = "
                f"state.record_key{probe_filter})"
            )
        nonce = uuid4().hex
        scope = request.scope

        def fetch(cursor_value: str | None) -> StatePage:
            last_key = decode_state_cursor(cursor_value, nonce)
            key_sql = " AND state.record_key > ?" if last_key is not None else ""
            params: list[Any] = [
                snapshot_at,
                scope.model_name,
                scope.stage,
                scope.target_identity,
            ]
            if last_key is not None:
                params.append(last_key)
            if relation_probe is not None:
                # A pinned probe reads the relation as of the snapshot it is
                # judged against, which can be hours older than this page.
                params.append(
                    relation_probe.as_of
                    if relation_probe.as_of is not None
                    else snapshot_at
                )
                params.extend(probe_params)
            if scope_probe is not None:
                params.extend(
                    [
                        snapshot_at,
                        scope_probe.scope.model_name,
                        scope_probe.scope.stage,
                        scope_probe.scope.target_identity,
                    ]
                )
            try:
                rows = self.rows(
                    "SELECT state.record_key, state.input_fingerprint, "
                    "state.code_version, state.last_run_at "
                    f"FROM {self._state_ref} AS state FOR SYSTEM_TIME AS OF ? "
                    "WHERE state.model_name = ? AND state.state_scope = ? "
                    f"AND state.target_identity = ?{key_sql}{absence_sql} "
                    "ORDER BY state.record_key LIMIT ?",
                    [*params, request.page_size],
                )
            except AdapterError:
                raise
            except Exception as exc:
                # Preserve the cause for the exception chain, but keep the
                # artifact-visible message generic: raw warehouse exception
                # text may carry SQL or response details and must not reach
                # run_results.json or the CLI (AGENTS.md).
                raise AdapterError("BigQuery state page read failed") from exc
            records = tuple(
                StatePageRecord(
                    str(row[0]),
                    str(row[1]),
                    str(row[2]),
                    row[3] if isinstance(row[3], datetime) else None,
                )
                for row in rows
            )
            next_cursor = (
                encode_state_cursor(nonce, records[-1].record_key)
                if len(records) == request.page_size
                else None
            )
            return StatePage(records=records, next_cursor=next_cursor)

        return StatePageReader(
            page_size=request.page_size, fetch=fetch, close=lambda: None
        )

    @_serialized_write
    def _replace_state_scope(
        self,
        scope: StateScope,
        record_batches: Iterator[Sequence[StateRecord]],
        fence: StateScopeFence | None,
    ) -> int:
        bigquery = _bigquery()
        staging = staging_table_name("state_replace")
        append_config = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.PARQUET,
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        )
        total = 0
        try:
            for batch in record_batches:
                df = pl.DataFrame(
                    {
                        "record_key": [r.record_key for r in batch],
                        "input_fingerprint": [r.input_fingerprint for r in batch],
                        "code_version": [r.code_version for r in batch],
                    },
                    schema={
                        "record_key": pl.String,
                        "input_fingerprint": pl.String,
                        "code_version": pl.String,
                    },
                )
                self._load_parquet(staging, df, append_config)
                total += len(batch)
            if total == 0:
                self._run_query(
                    f"CREATE TABLE {self.table_ref(staging)} (record_key STRING, "
                    "input_fingerprint STRING, code_version STRING)"
                )
            self._run_state_replace_merge(scope, staging, fence)
        finally:
            self._delete_table_claimed(self._table_id(staging), not_found_ok=True)
        return total

    def _run_state_replace_merge(
        self, scope: StateScope, staging: str, fence: StateScopeFence | None
    ) -> None:
        """One fence-gated MERGE makes the staged snapshot the scope's state.

        BigQuery DML is atomic per statement but merge search conditions
        cannot hold subqueries, so the fence ride along in the source query:
        every source row's join key evaluates a gate that ERROR()s the whole
        statement on a stale fence or duplicated staging keys. A sentinel
        source row keeps the gate evaluated even when staging is empty, so a
        pure delete-all replacement is fenced too."""
        staging_ref = self.table_ref(staging)
        params: list[Any] = []
        if fence is None:
            fence_check = "TRUE"
        else:
            fence_check = (
                "(SELECT COUNT(*) FROM "
                f"{self.table_ref(SERVING_LEDGER_TABLE)} "
                "WHERE model_name = ? AND stage = ? AND target_identity = ? "
                "AND publication_id = ? AND fencing_token = ?) = 1"
            )
            params.extend(
                [
                    scope.model_name,
                    scope.stage,
                    scope.target_identity,
                    fence.publication_id,
                    fence.fencing_token,
                ]
            )
        params.extend([scope.model_name, scope.stage, scope.target_identity])
        params.extend([scope.model_name, scope.stage, scope.target_identity])
        params.extend([scope.model_name, scope.stage, scope.target_identity])
        sql = f"""
            MERGE {self._state_ref} AS target
            USING (
                SELECT
                    IF(gate.ok, source_rows.record_key, NULL) AS record_key,
                    source_rows.input_fingerprint,
                    source_rows.code_version,
                    source_rows.is_sentinel
                FROM (
                    SELECT record_key, input_fingerprint, code_version,
                        0 AS is_sentinel
                    FROM {staging_ref}
                    UNION ALL
                    SELECT CAST(NULL AS STRING), CAST(NULL AS STRING),
                        CAST(NULL AS STRING), 1
                ) AS source_rows
                CROSS JOIN (
                    SELECT IF(
                        {fence_check},
                        TRUE,
                        ERROR('stel-stale-state-fence: publication reassigned')
                    ) AND IF(
                        (SELECT COUNT(*) - COUNT(DISTINCT record_key)
                         FROM {staging_ref}) = 0,
                        TRUE,
                        ERROR('stel-state-replace-invalid: duplicate keys')
                    ) AS ok
                ) AS gate
            ) AS source
            ON target.model_name = ? AND target.state_scope = ?
                AND target.target_identity = ?
                AND target.record_key = source.record_key
                AND source.is_sentinel = 0
            WHEN MATCHED THEN UPDATE SET
                input_fingerprint = source.input_fingerprint,
                code_version = source.code_version,
                last_run_at = CURRENT_TIMESTAMP()
            WHEN NOT MATCHED AND source.is_sentinel = 0 THEN INSERT
                (model_name, state_scope, target_identity, record_key,
                 input_fingerprint, code_version, last_run_at)
                VALUES (?, ?, ?, source.record_key, source.input_fingerprint,
                        source.code_version, CURRENT_TIMESTAMP())
            WHEN NOT MATCHED BY SOURCE
                AND target.model_name = ?
                AND target.state_scope = ?
                AND target.target_identity = ?
            THEN DELETE
            """
        try:
            self._run_query(sql, params)
        except Exception as error:
            message = str(error)
            if "stel-stale-state-fence" in message:
                raise StaleStateFenceError(
                    "Serving publication authority was reassigned; state scope "
                    "replacement aborted without mutation"
                ) from None
            if "stel-state-replace-invalid" in message:
                raise AdapterError(
                    "State scope replacement contains duplicate record keys "
                    "across batches"
                ) from None
            if (
                fence is not None
                and SERVING_LEDGER_TABLE in message
                and "Not found" in message
            ):
                raise StaleStateFenceError(
                    "Fenced state replacement requires a serving ledger, and "
                    "this dataset has none"
                ) from None
            raise
