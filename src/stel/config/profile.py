from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    PrivateAttr,
    field_validator,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, PydanticCustomError, core_schema

from ..budget import LLMBudgetConfig
from ..credentials import (
    CredentialReference,
    CredentialReferenceError,
    ProtectedCredential,
)
from ..endpoints import OpenAICompatibleBaseUrl
from .identifiers import DEFAULT_SCHEMA_NAME, validate_node_name

DEFAULT_LLM_API_KEY_ENV = "ANTHROPIC_API_KEY"
DEFAULT_LLM_PROVIDER = "anthropic"


def resolve_llm_credential(
    options: Mapping[str, Any],
) -> ProtectedCredential | None:
    """Resolve the selected provider's protected runtime credential."""
    from ..providers import (
        ProviderError,
        ProviderRequestError,
        get_inference_provider,
        sanitized_provider_error,
    )

    provider_name = options.get("provider", DEFAULT_LLM_PROVIDER)
    configured = options.get("api_key_env")
    options = {}
    if not isinstance(provider_name, str):
        provider_name = None
        configured = None
        raise ValueError("llm provider must be a registered provider name")
    failure: Exception | None = None
    reference: CredentialReference | None = None
    if configured is not None:
        try:
            reference = (
                configured
                if isinstance(configured, CredentialReference)
                else CredentialReference.from_env_name(configured)
            )
        except (TypeError, CredentialReferenceError):
            failure = ValueError(
                "llm api_key_env must be a valid environment-variable name"
            )
    configured = None
    if failure is not None:
        raise failure

    provider = get_inference_provider(provider_name)
    if not provider.requires_credentials and reference is None:
        return None
    if reference is None:
        default_reference = provider.default_credential_env
        if default_reference is None:
            failure = ValueError(
                f"llm api_key_env must be configured for provider '{provider_name}'"
            )
        else:
            try:
                reference = CredentialReference.from_env_name(default_reference)
            except (TypeError, CredentialReferenceError):
                failure = ValueError(
                    "llm api_key_env must be a valid environment-variable name"
                )
        default_reference = None
    if failure is None and reference is not None:
        try:
            return provider.resolve_credential(reference)
        except ProviderError as error:
            failure = sanitized_provider_error(
                provider.name(), "credential resolution", error
            )
        except Exception as error:
            failure = ProviderRequestError(
                provider.name(),
                "credential resolution",
                code=type(error).__name__,
            )
    if failure is not None:
        raise failure
    raise AssertionError("llm credential resolution did not complete")


class WarehouseConfig(BaseModel):
    """Base for adapter-specific warehouse configs, discriminated by `type:`.

    Each adapter owns a subclass declaring its connection fields (DuckDB: a
    file path; BigQuery: project/dataset; ...) and registers it via
    `WarehouseAdapter.config_model()`. Raw profile blocks are validated
    against the subclass at resolve time, so unknown fields and missing
    credentials fail with the adapter named.
    """

    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        hide_input_in_errors=True,
    )

    _target_name: str | None = PrivateAttr(default=None)

    type: str = "duckdb"
    schema_name: str = Field(default=DEFAULT_SCHEMA_NAME, alias="schema")
    # Relations (model names, the run log, the query log) that live in a
    # schema other than `schema` (issue #941, ADR-0078). Operator-owned and per
    # target, because a schema's grants are.
    relation_schemas: dict[str, str] = Field(default_factory=dict)

    @field_validator("relation_schemas")
    @classmethod
    def _validate_relation_schemas(cls, value: dict[str, str]) -> dict[str, str]:
        for relation, schema in value.items():
            validate_node_name(relation, kind="Placed relation")
            validate_node_name(schema, kind="Placed schema")
        return value

    def schema_of(self, relation: str) -> str:
        """The schema a relation is named in by emitted artifacts."""
        return self.relation_schemas.get(relation, self.schema_name)

    def schema_is_default(self) -> bool:
        """True only when the operator never named a schema.

        The #313 legacy-schema guard fires on this: an operator who wrote
        `schema:` chose where their data lives and is not being surprised by a
        changed default, so the guard must stay out of their way even when the
        value they chose happens to equal the current default.
        """
        return "schema_name" not in self.model_fields_set

    def bind_target_name(self, target_name: str) -> None:
        """Attach resolved runtime target identity without making it profile YAML."""
        self._target_name = target_name

    @property
    def target_name(self) -> str | None:
        return self._target_name

    @classmethod
    def prepare_profile_input(cls, raw: Mapping[str, Any]) -> dict[str, Any]:
        """Protect adapter-owned values before generic profile interpolation."""
        return dict(raw)

    def absolutize(self, project_dir: Path) -> WarehouseConfig:
        """Resolve project-relative paths. Default: nothing to resolve."""
        return self

    def storage_location(self) -> str:
        """Human-readable storage location (file path, DSN, dataset, ...)."""
        return ""

    def catalog_name(self) -> str:
        """Catalog/database name for SQL references and emitted dbt sources
        (DuckDB: database file stem; BigQuery: GCP project)."""
        return ""

    def local_path(self) -> Path | None:
        """Filesystem location backing this warehouse, if file-backed
        (DuckDB); None for remote warehouses."""
        return None


class PricingConfig(BaseModel):
    """User-supplied token prices (USD per million tokens) for cost estimates
    in run results. No prices ship with stel — they drift; you own them."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    input_usd_per_mtok: float
    output_usd_per_mtok: float
    cache_read_usd_per_mtok: float | None = None
    cache_write_usd_per_mtok: float | None = None


class LLMConfig(BaseModel):
    """Defaults for the LLM extraction backend and LLM-using transforms."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    provider: str = Field(
        default=DEFAULT_LLM_PROVIDER,
        min_length=1,
        pattern=r"^[a-z0-9][a-z0-9_-]*$",
    )
    model: str | None = Field(default=None, min_length=1)
    api_key_env: CredentialReference | None = Field(
        default=None,
        repr=False,
        exclude=True,
    )
    base_url: OpenAICompatibleBaseUrl | None = None
    # Opaque to core: validated by the selected provider's published
    # profile-options model at profile resolution (issue #71). Excluded from
    # repr/serialization like api_key_env — the raw mapping may hold
    # credential environment-variable names.
    provider_options: dict[str, Any] = Field(
        default_factory=dict,
        repr=False,
        exclude=True,
    )
    timeout_seconds: float = Field(
        default=60.0,
        ge=0.1,
        le=3600.0,
        allow_inf_nan=False,
    )
    cache_path: Path | None = None
    system_prompt: str | None = None
    pricing: PricingConfig | None = None
    # Run-level execution caps shared by every model in one invocation;
    # operator-owned policy, like the credential reference.
    budget: LLMBudgetConfig | None = None


class EmbeddingPricingConfig(BaseModel):
    """User-supplied embedding prices for cost estimates (issue #665).

    Two units because providers bill embeddings in two: Vertex's text
    embedding models charge per input character, token-metered providers per
    token. Set the one your provider bills; setting both adds them. Like
    `llm.pricing`, no prices ship with stel.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    input_usd_per_mtok: float | None = Field(
        default=None, ge=0.0, allow_inf_nan=False
    )
    input_usd_per_mchar: float | None = Field(
        default=None, ge=0.0, allow_inf_nan=False
    )

    @model_validator(mode="after")
    def _require_a_rate(self) -> EmbeddingPricingConfig:
        if self.input_usd_per_mtok is None and self.input_usd_per_mchar is None:
            raise ValueError(
                "embedding pricing needs input_usd_per_mtok or input_usd_per_mchar"
            )
        return self


class EmbeddingProfileConfig(BaseModel):
    """Operator-owned defaults for embedding-provider execution."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    provider: str = Field(
        min_length=1,
        pattern=r"^[a-z0-9][a-z0-9_-]*$",
    )
    api_key_env: CredentialReference | None = Field(
        default=None,
        repr=False,
        exclude=True,
    )
    provider_options: dict[str, Any] = Field(
        default_factory=dict,
        repr=False,
        exclude=True,
    )
    timeout_seconds: float = Field(
        default=60.0,
        ge=0.1,
        le=3600.0,
        allow_inf_nan=False,
    )
    # The embed-side twin of `llm.cache_path` (issue #665): every vector a
    # provider returns is written here before its window publishes, so a
    # crash, a duplicate text, or a rebuilt target never pays for it twice.
    # Operator-owned and outside code_version, like the llm cache.
    cache_path: Path | None = None
    pricing: EmbeddingPricingConfig | None = None


class _RedactedWarehouseInput:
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


class ProtectedWarehouseConfig(dict[str, Any]):
    """Raw adapter mapping whose credential fields are protected on entry."""

    @classmethod
    def __get_pydantic_core_schema__(
        cls,
        source_type: Any,
        handler: GetCoreSchemaHandler,
    ) -> CoreSchema:
        del source_type, handler
        return core_schema.chain_schema(
            [
                core_schema.no_info_plain_validator_function(
                    _RedactedWarehouseInput
                ),
                core_schema.no_info_plain_validator_function(cls._validate),
            ],
            serialization=core_schema.plain_serializer_function_ser_schema(
                dict,
                return_schema=core_schema.dict_schema(
                    keys_schema=core_schema.str_schema(),
                    values_schema=core_schema.any_schema(),
                ),
            ),
        )

    @classmethod
    def __get_pydantic_json_schema__(
        cls,
        schema: CoreSchema,
        handler: GetJsonSchemaHandler,
    ) -> JsonSchemaValue:
        del schema, handler
        return {"type": "object", "additionalProperties": True}

    @classmethod
    def _validate(cls, wrapped: _RedactedWarehouseInput) -> ProtectedWarehouseConfig:
        raw = wrapped.take()
        if not isinstance(raw, Mapping):
            raise PydanticCustomError(
                "warehouse_config",
                "warehouse config must be a mapping",
            )
        from ..adapters import AdapterError, prepare_warehouse_profile_input

        try:
            prepared = prepare_warehouse_profile_input(raw)
        except AdapterError as error:
            raise PydanticCustomError(
                "warehouse_config",
                "{message}",
                {"message": str(error)},
            ) from None
        for field_name in (
            "client_secret",
            "keyfile",
            "keyfile_json",
            "refresh_token",
            "token",
            "token_uri",
        ):
            value = prepared.get(field_name)
            if isinstance(value, str) and (
                "{{" in value or "env_var(" in value
            ):
                raise PydanticCustomError(
                    "warehouse_config",
                    f"credential field `{field_name}` was not protected by a "
                    "registered adapter",
                )
        return cls(prepared)


class RetrievalProfileConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    default: str
    allow_public_indexes: bool = False
    stores: dict[str, dict[str, Any]]


class AppendLogConfig(BaseModel):
    """An opt-in, append-only history table for this target.

    Shared by the run log (issue #306) and the MCP query log (issue #329):
    both are the same primitive — rows added, never rewritten, in a relation
    stel creates on first write. Off by default, because a log is data the
    operator chose to keep.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    enabled: bool = False
    relation: str

    @field_validator("relation")
    @classmethod
    def _validate_relation(cls, v: str) -> str:
        return validate_node_name(v, kind="Log relation")


class QueryLogConfig(AppendLogConfig):
    """The MCP query log (issue #329, phase 1).

    `capture_query_text` is a *second* opt-in beyond `enabled`, and stays off
    even when the log is on: a query fingerprint answers "which questions
    repeat, and which return nothing" without storing what anyone typed.
    Turning it on records user-authored text in the warehouse, so it is a
    deliberate, separate decision.
    """

    relation: str = "stel_mcp_query_log"
    capture_query_text: bool = False
    # Batching, so a served query pays no warehouse round trip for its own
    # log line (issue #528). Rows are written by a background thread, one
    # connect and one append per batch rather than per query. Whichever
    # threshold comes first wins; the interval is what makes a quiet server's
    # last query land rather than waiting for the next one.
    flush_max_rows: int = Field(default=100, ge=1, le=10_000)
    flush_interval_seconds: float = Field(default=5.0, gt=0, le=300)


class RunLogConfig(AppendLogConfig):
    """The per-run inference usage log (issue #306)."""

    relation: str = "stel_run_log"


_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class McpUpstreamConfig(BaseModel):
    """The one group stel MCP server this target may read (ADR-0082).

    `url` is checked here so a token is never sent over plaintext or to a host
    hidden behind user information. Its messages never quote the value.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    url: str
    token_env: CredentialReference = Field(repr=False, exclude=True)
    # Must also be less than `stel mcp serve --timeout-seconds`, which is a
    # serve flag and so is checked when the server starts (`server.py`).
    timeout_seconds: float = Field(default=10.0, gt=0, le=60, allow_inf_nan=False)

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        _check_upstream_url(value)
        return value


def _check_upstream_url(value: str) -> None:
    # Before parsing, because `urlsplit` drops tabs and newlines and reads a
    # backslash differently from the HTTP client: the host checked here has to
    # be the host connected to.
    if "\\" in value or not all("!" <= character <= "~" for character in value):
        raise ValueError(
            "url must be printable ASCII with no spaces or backslashes"
        )
    malformed = False
    host: str | None = None
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        malformed = parsed.port == 0
    except ValueError:
        malformed = True
    if malformed or host is None:
        raise ValueError("url must be a valid https URL")
    if "@" in parsed.netloc:
        raise ValueError("url must not contain user information")
    if "?" in value or "#" in value:
        raise ValueError("url must not contain a query or fragment")
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and host in _LOOPBACK_HOSTS
    ):
        raise ValueError(
            "url must be https; http is accepted only for localhost, 127.0.0.1 or ::1"
        )


class TargetConfig(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        hide_input_in_errors=True,
    )

    # Raw mapping: validated against the adapter's config model at resolve
    # time, once `type:` is known (the adapter registry owns that lookup).
    warehouse: ProtectedWarehouseConfig
    llm: LLMConfig | None = None
    embedding: EmbeddingProfileConfig | None = None
    retrieval: RetrievalProfileConfig | None = None
    run_log: RunLogConfig | None = Field(default=None, alias="run-log")
    mcp_query_log: QueryLogConfig | None = Field(
        default=None, alias="mcp-query-log"
    )
    # The group's MCP server, read next to this project's own context by a
    # stdio `stel mcp serve` (issue #1016, ADR-0082).
    mcp_upstream: McpUpstreamConfig | None = Field(
        default=None, alias="mcp-upstream"
    )
    # Operator-owned source roots for this target. Keys are source names from
    # project YAML; values replace SourceConfig.path after target resolution.
    source_paths: dict[str, str] = Field(default_factory=dict, alias="source-paths")
    # The cost guard (issue #586): a run whose projected provider cost exceeds
    # this asks before the first model runs. Per target, because what is
    # worth a question on dev is routine on prod.
    confirm_cost_above_usd: float | None = Field(
        default=None, gt=0.0, allow_inf_nan=False, alias="confirm-cost-above-usd"
    )

    @model_validator(mode="after")
    def _cost_guard_needs_a_run_log(self) -> TargetConfig:
        # The projection is priced from run-log history, so a threshold over a
        # target with no log would never be able to trip. Saying so here beats
        # a guard that silently never asks.
        if self.confirm_cost_above_usd is not None and (
            self.run_log is None or not self.run_log.enabled
        ):
            raise ValueError(
                "confirm_cost_above_usd prices a run from the run log's history; "
                "enable run_log on this target (run_log: {enabled: true})"
            )
        return self


class ProfileConfig(BaseModel):
    """A named profile: one or more targets (e.g. dev/prod), plus default target."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    target: str = "dev"
    outputs: dict[str, TargetConfig]
