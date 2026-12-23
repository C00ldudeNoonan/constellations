"""Snowflake warehouse adapter skeleton (ALE-992, ADR-0075).

Registered, not yet usable. The adapter validates its profile block, builds a
connector connection with sanitized errors, and declares an empty capability
set, so the compiler refuses every model that targets it before any credential
or remote call. Each later leaf adds one capability together with the tests
that prove it; nothing here is derived from the whole `WarehouseCapability`
enum.

`snowflake-connector-python` is an optional extra and is imported lazily, only
when a connection is built:

    pip install 'stel[snowflake]'

Authentication is key pair, programmatic access token, OAuth token, or
`externalbrowser` for a person at a terminal. Password and MFA are refused.
Secret-bearing fields accept only an exact `{{ env_var('NAME') }}` reference and
are revealed only when the connector's arguments are built.
"""
from __future__ import annotations

import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, PydanticCustomError, core_schema

from ..config.identifiers import DEFAULT_SCHEMA_NAME
from ..config.profile import WarehouseConfig
from ..credentials import CredentialReference, CredentialResolutionError
from ..interactive_auth import interactive_auth_refused
from .base import (
    AdapterCapabilityError,
    AdapterError,
    StateRecord,
    StateScope,
    StateValue,
    WarehouseAdapter,
    WarehouseCapability,
    WarehouseIdentity,
    sanitized_adapter_cause,
)
from .registry import register

if TYPE_CHECKING:
    import polars as pl

_INSTALL_HINT = (
    "Snowflake support requires snowflake-connector-python. "
    "Install it with: pip install 'stel[snowflake]'"
)

AuthMethod = Literal["key-pair", "pat", "oauth", "externalbrowser"]

# Account identifiers are `org-account` or `locator.region.cloud`: no scheme,
# host suffix, path or whitespace. A URL here would put a host in front of the
# credential the connector sends.
_ACCOUNT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_RUN_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

_ENV_REFERENCE_JSON_PATTERN = (
    r"^\{\{[ \t]*env_var\([ \t]*(['\"])[A-Za-z_][A-Za-z0-9_]*"
    r"\1[ \t]*\)[ \t]*\}\}$"
)
_SECRET_FIELDS = ("private_key", "private_key_passphrase", "token")
_PATH_FIELDS = ("private_key_path", "token_file_path")
# Fields that would carry a password or a one-time passcode. Named, never
# echoed: the value is the secret.
_REFUSED_FIELDS = ("password", "passcode", "passcode_in_password")
_REFUSED_METHODS = ("password", "mfa", "username_password_mfa", "snowflake")
_REFUSED_MESSAGE = (
    "password and MFA authentication are not supported; use `method: key-pair`, "
    "`pat`, `oauth` or `externalbrowser`"
)

# Which credential fields each method takes, and which of them it needs. A
# group is a tuple of alternatives of which exactly one must be set.
_METHOD_FIELDS: dict[str, frozenset[str]] = {
    "key-pair": frozenset({"private_key", "private_key_path", "private_key_passphrase"}),
    "pat": frozenset({"token", "token_file_path"}),
    "oauth": frozenset({"token"}),
    "externalbrowser": frozenset(),
}
_METHOD_REQUIRES: dict[str, tuple[str, ...]] = {
    "key-pair": ("private_key", "private_key_path"),
    "pat": ("token", "token_file_path"),
    "oauth": ("token",),
    "externalbrowser": (),
}
_ALL_CREDENTIAL_FIELDS = frozenset(_SECRET_FIELDS) | frozenset(_PATH_FIELDS)


class _ProtectedSnowflakeInput:
    """Hides raw profile input from tracebacks until `prepare_profile_input`."""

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


def _as_reference(field_name: str, value: Any) -> CredentialReference:
    try:
        return CredentialReference.from_env_var_expression(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"`{field_name}` must be an exact {{ env_var('NAME') }} reference "
            "with no default; move literal credentials to an environment variable"
        ) from None


def _reject_password_input(prepared: Mapping[str, Any]) -> None:
    for field_name in _REFUSED_FIELDS:
        if field_name in prepared:
            raise ValueError(f"`{field_name}` is not supported: {_REFUSED_MESSAGE}")
    method = prepared.get("method")
    if isinstance(method, str) and method.lower() in _REFUSED_METHODS:
        raise ValueError(f"`method` is not supported: {_REFUSED_MESSAGE}")
    if "authenticator" in prepared:
        raise ValueError(
            "`authenticator` is not a profile field; choose `method: key-pair`, "
            "`pat`, `oauth` or `externalbrowser`"
        )


class SnowflakeWarehouseConfig(WarehouseConfig):
    """Non-secret fields mirror dbt-snowflake's profile. Secret-bearing fields
    accept only an exact ``env_var()`` reference, which stays opaque until the
    connector's arguments are built. `method:` may be omitted when the
    credential fields imply it; `externalbrowser` and a `token` (programmatic
    access token or OAuth) must be named.

    profiles.yml:

    warehouse:
      type: snowflake
      account: myorg-myaccount
      user: STEL_SERVICE
      database: ANALYTICS
      schema: stel
      warehouse: STEL_WH          # optional
      role: STEL_ROLE             # optional
      private_key: "{{ env_var('SNOWFLAKE_PRIVATE_KEY') }}"   # PEM text
    """

    type: Literal["snowflake"] = "snowflake"
    account: str = Field(min_length=1, max_length=255)
    user: str = Field(min_length=1)
    database: str = Field(min_length=1)
    schema_name: str = Field(
        default=DEFAULT_SCHEMA_NAME,
        validation_alias=AliasChoices("schema", "schema_name"),
        serialization_alias="schema",
        min_length=1,
    )
    warehouse: str | None = Field(default=None, min_length=1)
    role: str | None = Field(default=None, min_length=1)

    # ─── auth ─────────────────────────────────────────────────────────────
    method: AuthMethod | None = None
    private_key: CredentialReference | None = Field(default=None, repr=False, exclude=True)
    # A path field takes a path or an exact `{{ env_var('NAME') }}`, which
    # `prepare_profile_input` has already turned into a reference. Path is
    # tried first, left to right: in Pydantic's default smart mode a bare
    # word such as `rsa_key` matched the reference branch's environment-name
    # check and was read as a variable (issue #1003, ALE-1070).
    private_key_path: Path | CredentialReference | None = Field(
        default=None, repr=False, exclude=True, union_mode="left_to_right"
    )
    private_key_passphrase: CredentialReference | None = Field(
        default=None, repr=False, exclude=True
    )
    token: CredentialReference | None = Field(default=None, repr=False, exclude=True)
    token_file_path: Path | CredentialReference | None = Field(
        default=None, repr=False, exclude=True, union_mode="left_to_right"
    )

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
                    _ProtectedSnowflakeInput,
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
        for field_name in (*_SECRET_FIELDS, *_PATH_FIELDS):
            for candidate in properties.get(field_name, {}).get("anyOf", ()):
                if candidate.get("format") == "password":
                    candidate["pattern"] = _ENV_REFERENCE_JSON_PATTERN
                    candidate["description"] = "Exact {{ env_var('NAME') }} credential reference"
        return json_schema

    @classmethod
    def _prepare_model_input(cls, wrapped: _ProtectedSnowflakeInput) -> Any:
        raw = wrapped.take()
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise PydanticCustomError(
                "snowflake_config", "Snowflake warehouse config must be a mapping"
            )
        try:
            return cls.prepare_profile_input(raw)
        except (TypeError, ValueError) as error:
            raise PydanticCustomError(
                "protected_snowflake_config", "{message}", {"message": str(error)}
            ) from None

    @classmethod
    def prepare_profile_input(cls, raw: Mapping[str, Any]) -> dict[str, Any]:
        prepared = dict(raw)
        _reject_password_input(prepared)
        for field_name in _SECRET_FIELDS:
            value = prepared.get(field_name)
            if value is not None and not isinstance(value, CredentialReference):
                prepared[field_name] = _as_reference(field_name, value)
        for field_name in _PATH_FIELDS:
            value = prepared.get(field_name)
            if isinstance(value, str) and ("{{" in value or "env_var(" in value):
                prepared[field_name] = _as_reference(field_name, value)
        return prepared

    @model_validator(mode="after")
    def _validate_account(self) -> SnowflakeWarehouseConfig:
        if _ACCOUNT_RE.fullmatch(self.account) is None:
            raise ValueError(
                "`account` must be an account identifier such as `myorg-myaccount` "
                "or `xy12345.us-east-1`, not a URL or host name"
            )
        return self

    @model_validator(mode="after")
    def _resolve_auth_method(self) -> SnowflakeWarehouseConfig:
        given = {name for name in _ALL_CREDENTIAL_FIELDS if getattr(self, name) is not None}
        if self.method is None:
            self.method = self._infer_method(given)
        method = self.method
        stray = sorted(given - _METHOD_FIELDS[method])
        if stray:
            raise ValueError(
                f"method '{method}' does not take " + ", ".join(f"`{name}`" for name in stray)
            )
        alternatives = _METHOD_REQUIRES[method]
        present = [name for name in alternatives if name in given]
        if alternatives and not present:
            raise ValueError(
                f"method '{method}' requires " + " or ".join(f"`{name}`" for name in alternatives)
            )
        if len(present) > 1:
            both = " or ".join(f"`{name}`" for name in present)
            raise ValueError(f"set either {both}, not both")
        return self

    @staticmethod
    def _infer_method(given: set[str]) -> AuthMethod:
        if given & {"private_key", "private_key_path", "private_key_passphrase"}:
            return "key-pair"
        if "token_file_path" in given:
            return "pat"
        # A bare `token` is a programmatic access token or an OAuth bearer
        # token, and the connector authenticates each differently.
        raise ValueError(
            "set `method:` to `key-pair`, `pat`, `oauth` or `externalbrowser`"
            + (" (a `token` may be either `pat` or `oauth`)" if "token" in given else "")
        )

    def absolutize(self, project_dir: Path) -> SnowflakeWarehouseConfig:
        updates: dict[str, Path] = {}
        for field_name in _PATH_FIELDS:
            value = getattr(self, field_name)
            if isinstance(value, Path):
                updates[field_name] = (project_dir / value).resolve()
        return self.model_copy(update=updates) if updates else self

    def storage_location(self) -> str:
        return f"{self.account}/{self.database}.{self.schema_name}"

    def catalog_name(self) -> str:
        return self.database


def _snowflake_connector() -> Any:
    try:
        import snowflake.connector as connector
    except ImportError as error:
        raise AdapterError(_INSTALL_HINT) from error
    return connector


def build_query_tag(run_id: str | None) -> str:
    """The session `QUERY_TAG`: a fixed prefix and a run id, never SQL, a path
    or a profile value, because the tag is visible to every account admin."""
    if run_id is None:
        return "stel"
    if _RUN_ID_RE.fullmatch(run_id) is None:
        raise AdapterError("run id for the query tag must be 1-64 letters, digits, `_` or `-`")
    return f"stel:run={run_id}"


def _private_key_der(pem: str, passphrase: str | None) -> bytes:
    """PKCS8 DER bytes, which is what the connector takes, from PEM text."""
    from cryptography.hazmat.primitives import serialization

    # An environment variable often carries the PEM on one line with `\n`.
    text = pem.replace("\\n", "\n").strip()
    try:
        key = serialization.load_pem_private_key(
            text.encode("utf-8"),
            password=passphrase.encode("utf-8") if passphrase is not None else None,
        )
    except (ValueError, TypeError):
        raise AdapterError(
            "`private_key` is not a PEM private key, or `private_key_passphrase` is wrong"
        ) from None
    return key.private_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def _not_usable(adapter: str, operation: str) -> NoReturn:
    raise AdapterCapabilityError(
        f"Warehouse adapter '{adapter}' is registered but not yet usable: "
        f"{operation} is not implemented"
    )


@register
class SnowflakeAdapter(WarehouseAdapter):
    """Skeleton: configuration, credentials and an empty capability set."""

    _connection: Any | None = None

    @classmethod
    def adapter_type(cls) -> str:
        return "snowflake"

    @classmethod
    def config_model(cls) -> type[WarehouseConfig]:
        return SnowflakeWarehouseConfig

    @classmethod
    def capabilities(cls) -> frozenset[WarehouseCapability]:
        # Empty on purpose (ADR-0075): a capability is declared only by the leaf
        # whose contract tests cover it, and the compiler refuses a model whose
        # required capability is absent.
        return frozenset()

    @classmethod
    def supports_identity_scoped_connection(cls) -> bool:
        # False until a leaf maps a principal to a role the operator holds and
        # refuses composition, as BigQuery does (ADR-0010).
        return False

    @classmethod
    def config_for_identity(
        cls, config: WarehouseConfig, identity: WarehouseIdentity
    ) -> WarehouseConfig:
        if identity.is_operator:
            return config
        raise AdapterCapabilityError(
            "warehouse.type='snowflake' cannot execute reads as a named principal "
            "yet, so identity-scoped serving cannot be enforced on it"
        )

    # ─── connection ───────────────────────────────────────────────────────

    @property
    def _cfg(self) -> SnowflakeWarehouseConfig:
        config = self.config
        assert isinstance(config, SnowflakeWarehouseConfig)
        return config

    def _make_connection(self, *, run_id: str | None) -> Any:
        """Open a connector connection, or raise an `AdapterError` carrying no
        driver text: driver messages embed SQL, the query id and the account."""
        failure: AdapterError | None = None
        failure_cause: AdapterError | None = None
        try:
            return self._build_connection(run_id=run_id)
        except ImportError:
            failure = AdapterError(_INSTALL_HINT)
        except CredentialResolutionError as error:
            failure = AdapterError(str(error))
        except AdapterError as error:
            failure = AdapterError(str(error))
        except Exception as error:
            failure = AdapterError("Snowflake connection failed")
            failure_cause = sanitized_adapter_cause(error)
        if failure_cause is not None:
            raise failure from failure_cause
        raise failure

    def _build_connection(self, *, run_id: str | None) -> Any:
        cfg = self._cfg
        if cfg.method == "externalbrowser":
            self._require_interactive_session()
        arguments = self._connect_arguments(run_id=run_id)
        connector = _snowflake_connector()
        return connector.connect(**arguments)

    @staticmethod
    def _require_interactive_session() -> None:
        if interactive_auth_refused():
            raise AdapterError(
                "`method: externalbrowser` opens a browser and cannot run under "
                "`stel mcp serve` or the FastMCP Gateway; use `key-pair`, `pat` or "
                "`oauth`"
            )
        stdin = sys.stdin
        if stdin is None or not stdin.isatty():
            raise AdapterError(
                "`method: externalbrowser` needs an interactive terminal; use "
                "`key-pair`, `pat` or `oauth` for a non-interactive run"
            )

    def _connect_arguments(self, *, run_id: str | None) -> dict[str, Any]:
        cfg = self._cfg
        # The host comes from `account` alone. The connector reads
        # connections.toml, and its default-connection variables, only for a
        # `connection_name`, a `connections_file_path` or a bare `connect()`,
        # so none of those, nor `host` or `server_url`, is ever passed (SF-10,
        # issue #1028). `client_store_temporary_credential` is set rather
        # than left to the connector's default: only a browser sign-in yields
        # an ID token worth caching in the OS credential store.
        arguments: dict[str, Any] = {
            "account": cfg.account,
            "user": cfg.user,
            "database": cfg.database,
            "schema": cfg.schema_name,
            "application": "stel",
            "paramstyle": "qmark",
            "session_parameters": {"QUERY_TAG": build_query_tag(run_id)},
            "client_store_temporary_credential": cfg.method == "externalbrowser",
        }
        if cfg.warehouse is not None:
            arguments["warehouse"] = cfg.warehouse
        if cfg.role is not None:
            arguments["role"] = cfg.role
        arguments.update(self._auth_arguments())
        return arguments

    def _auth_arguments(self) -> dict[str, Any]:
        cfg = self._cfg
        if cfg.method == "key-pair":
            return self._key_pair_arguments()
        if cfg.method == "externalbrowser":
            return {"authenticator": "externalbrowser"}
        if cfg.method == "oauth":
            assert cfg.token is not None
            return {"authenticator": "oauth", "token": cfg.token.resolve().reveal()}
        assert cfg.method == "pat"
        arguments: dict[str, Any] = {"authenticator": "PROGRAMMATIC_ACCESS_TOKEN"}
        if cfg.token is not None:
            arguments["token"] = cfg.token.resolve().reveal()
        else:
            arguments["token_file_path"] = self._path_value(cfg.token_file_path)
        return arguments

    def _key_pair_arguments(self) -> dict[str, Any]:
        cfg = self._cfg
        passphrase = (
            cfg.private_key_passphrase.resolve().reveal()
            if cfg.private_key_passphrase is not None
            else None
        )
        arguments: dict[str, Any] = {"authenticator": "SNOWFLAKE_JWT"}
        if cfg.private_key is not None:
            pem = cfg.private_key.resolve().reveal()
            arguments["private_key"] = _private_key_der(pem, passphrase)
            return arguments
        arguments["private_key_file"] = self._path_value(cfg.private_key_path)
        if passphrase is not None:
            arguments["private_key_file_pwd"] = passphrase
        return arguments

    def _path_value(self, value: Path | CredentialReference | None) -> str:
        assert value is not None
        path = Path(value.resolve().reveal()) if isinstance(value, CredentialReference) else value
        if self.project_dir is not None and not path.is_absolute():
            path = (self.project_dir / path).resolve()
        return str(path)

    def _connect(self) -> None:
        # No connection is opened while the capability set is empty: nothing may
        # run on this adapter, so nothing should authenticate to the account
        # either. `_make_connection` is the tested seam a later leaf calls here.
        _not_usable(self.adapter_type(), "opening a connection")

    def _close(self) -> None:
        connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()

    # ─── not implemented (every later leaf replaces one of these) ─────────

    def _ensure_schema(self) -> None:
        _not_usable(self.adapter_type(), "creating the schema")

    def _ensure_state_table(self) -> None:
        _not_usable(self.adapter_type(), "creating the state table")

    @property
    def catalog(self) -> str:
        return self._cfg.catalog_name()

    def materialize_full(
        self, table: str, df: pl.DataFrame, *, options: BaseModel | None = None
    ) -> int:
        _not_usable(self.adapter_type(), "full materialization")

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
        _not_usable(self.adapter_type(), "incremental materialization")

    def materialize_full_chunks(
        self,
        table: str,
        chunks: Iterable[pl.DataFrame],
        *,
        options: BaseModel | None = None,
    ) -> int:
        _not_usable(self.adapter_type(), "chunked materialization")

    def delete_rows(self, table: str, *, key_col: str, keys: list[str]) -> int:
        _not_usable(self.adapter_type(), "deleting rows")

    def delete_rows_and_state(
        self,
        table: str,
        *,
        key_col: str,
        keys: Sequence[Any],
        state_scope: StateScope,
        state_record_keys: Sequence[str] | None = None,
    ) -> int:
        _not_usable(self.adapter_type(), "deleting rows and state")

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
        _not_usable(self.adapter_type(), "replacing child rows")

    def drop_table(self, table: str) -> None:
        _not_usable(self.adapter_type(), "dropping a table")

    def list_all_tables(self, schema: str | None = None) -> list[str]:
        _not_usable(self.adapter_type(), "listing tables")

    def rename_table(self, old: str, new: str) -> None:
        _not_usable(self.adapter_type(), "renaming a table")

    def fetch_state(self, scope: StateScope) -> dict[str, StateValue]:
        _not_usable(self.adapter_type(), "reading state")

    def upsert_state(self, scope: StateScope, records: Sequence[StateRecord]) -> None:
        _not_usable(self.adapter_type(), "writing state")

    def replace_state(self, scope: StateScope, records: Sequence[StateRecord]) -> None:
        _not_usable(self.adapter_type(), "replacing state")

    def clear_state(self, scope: StateScope) -> None:
        _not_usable(self.adapter_type(), "clearing state")

    def delete_state(self, scope: StateScope, record_keys: Sequence[str]) -> None:
        _not_usable(self.adapter_type(), "deleting state")
