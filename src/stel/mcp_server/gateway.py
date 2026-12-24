"""The FastMCP Gateway entrypoint: `create_server()` (ALE-960).

The FastMCP Gateway (Prefect's managed MCP hosting, formerly Horizon) deploys
a repository by importing a server object -- `server.py:create_server` -- and
serving it over streamable HTTP at `https://<name>.fastmcp.app/mcp`. It cannot
run `stel mcp serve` or pass it flags, so this factory reads the same settings
from environment variables (`GATEWAY_ENV_VARS`; `STEL_MCP_JWT_ISSUER` is `--jwt-issuer`)
and builds the same server: the same tools, the same verifiers, the same
service, the same refusals.

A deploy repository needs one line, in `server.py`:

    from stel.mcp_server.gateway import create_server

with `server.py:create_server` as the gateway's entrypoint and `stel[mcp]` in
its requirements. `fastmcp run server.py:create_server --transport http` loads
it the way the gateway does.

**Identity is fail-closed, as for every network transport (#392).** Exactly one
per-request source must be configured, or `create_server` raises and the
gateway reports a failed deploy:

- stel's own token verification (`STEL_MCP_JWT_*` or
  `STEL_MCP_INTROSPECTION_*`, with `STEL_MCP_PUBLIC_URL`). The gateway's own
  authentication must then be off, so the caller's bearer token reaches stel.
- The gateway's identity (`STEL_MCP_TRUST_GATEWAY_IDENTITY=true`, with
  `STEL_MCP_GRANTS_RELATION`): the subject is the `horizon-user-email` the
  gateway sets once its authentication admitted the caller. Weakest of the
  sources, and warned about at every start; see
  `GatewayIdentityPrincipalResolver` and ADR-0088.

`--trust-proxy-principal-headers` has no counterpart: the gateway neither
sets nor overwrites `X-Stel-*` headers, so trusting them there would let any
caller name any principal.

Imported lazily, by the gateway or by a deploy repository, never by the CLI.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from ..env import read_env
from .authorization import GatewayIdentityPrincipalResolver
from .deployment import (
    IntrospectionIdentity,
    JwtIdentity,
    NetworkIdentity,
    network_identity,
)
from .grants import parse_grant_ttl_seconds
from .server import create_mcp_server, network_service
from .service import ContextServerSettings, ContextService

log = logging.getLogger(__name__)

# The variables this entrypoint reads. Each stands for the `stel mcp serve`
# flag of the same name (`STEL_MCP_JWT_ISSUER` is `--jwt-issuer`), since a
# gateway imports the server and cannot pass flags.
#
# Declared here rather than in `env.py`, which declares the names the rest of
# stel resolves, on purpose: `env.py` is in the import closure the `llm`
# backend's implementation digest hashes, so adding a name there moves every
# `llm` model's code_version and asks every operator to `stel adopt` after
# upgrading, for a change that alters no output (ADR-0050,
# `test_release_identity_gate.py`). `STEL_PROFILES_DIR` is in `env.py` already
# and is read by profile resolution itself.
PROJECT_DIR_ENV = "STEL_PROJECT_DIR"
TARGET_ENV = "STEL_TARGET"
MCP_JWT_ISSUER_ENV = "STEL_MCP_JWT_ISSUER"
MCP_JWT_AUDIENCE_ENV = "STEL_MCP_JWT_AUDIENCE"
MCP_JWT_JWKS_URI_ENV = "STEL_MCP_JWT_JWKS_URI"
MCP_INTROSPECTION_ENDPOINT_ENV = "STEL_MCP_INTROSPECTION_ENDPOINT"
MCP_INTROSPECTION_ISSUER_ENV = "STEL_MCP_INTROSPECTION_ISSUER"
MCP_INTROSPECTION_AUDIENCE_ENV = "STEL_MCP_INTROSPECTION_AUDIENCE"
MCP_INTROSPECTION_CLIENT_ID_ENV = "STEL_MCP_INTROSPECTION_CLIENT_ID"
# The *name* of the variable holding the secret, as the flag takes it: the
# secret itself is read only where a request is built.
MCP_INTROSPECTION_CLIENT_SECRET_ENV_ENV = "STEL_MCP_INTROSPECTION_CLIENT_SECRET_ENV"
MCP_PUBLIC_URL_ENV = "STEL_MCP_PUBLIC_URL"
# No flag: take the subject from the gateway's own identity header. The
# weakest identity source, like `--trust-proxy-principal-headers`.
MCP_TRUST_GATEWAY_IDENTITY_ENV = "STEL_MCP_TRUST_GATEWAY_IDENTITY"
MCP_GRANTS_RELATION_ENV = "STEL_MCP_GRANTS_RELATION"
MCP_GRANT_TTL_SECONDS_ENV = "STEL_MCP_GRANT_TTL_SECONDS"
MCP_ENFORCE_WAREHOUSE_IDENTITY_ENV = "STEL_MCP_ENFORCE_WAREHOUSE_IDENTITY"
# Serving limits, keyed by the `ContextServerSettings` field each one sets.
MCP_LIMIT_ENVS: dict[str, str] = {
    "timeout_seconds": "STEL_MCP_TIMEOUT_SECONDS",
    "max_concurrency": "STEL_MCP_MAX_CONCURRENCY",
    "max_requests_per_minute": "STEL_MCP_MAX_REQUESTS_PER_MINUTE",
    "max_requests_per_minute_per_principal": (
        "STEL_MCP_MAX_REQUESTS_PER_MINUTE_PER_PRINCIPAL"
    ),
    "max_response_bytes": "STEL_MCP_MAX_RESPONSE_BYTES",
    "max_scan_rows": "STEL_MCP_MAX_SCAN_ROWS",
    "max_group_fanout": "STEL_MCP_MAX_GROUP_FANOUT",
}
# Every variable above, for enumeration by tests and diagnostics.
GATEWAY_ENV_VARS: tuple[str, ...] = (
    PROJECT_DIR_ENV,
    TARGET_ENV,
    MCP_JWT_ISSUER_ENV,
    MCP_JWT_AUDIENCE_ENV,
    MCP_JWT_JWKS_URI_ENV,
    MCP_INTROSPECTION_ENDPOINT_ENV,
    MCP_INTROSPECTION_ISSUER_ENV,
    MCP_INTROSPECTION_AUDIENCE_ENV,
    MCP_INTROSPECTION_CLIENT_ID_ENV,
    MCP_INTROSPECTION_CLIENT_SECRET_ENV_ENV,
    MCP_PUBLIC_URL_ENV,
    MCP_TRUST_GATEWAY_IDENTITY_ENV,
    MCP_GRANTS_RELATION_ENV,
    MCP_GRANT_TTL_SECONDS_ENV,
    MCP_ENFORCE_WAREHOUSE_IDENTITY_ENV,
    *MCP_LIMIT_ENVS.values(),
)

# What the gateway serves. Recorded as each query-log row's transport.
GATEWAY_TRANSPORT = "streamable-http"

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"", "0", "false", "no", "off"})


def create_server() -> Any:
    """Build stel's FastMCP server from the environment, or refuse.

    Nothing is opened here. The service is warmed -- credentials resolved,
    warehouse opened -- when the server starts, so a credential problem fails
    the deploy at boot rather than the first caller's request (#365), and it
    is closed when the server stops.
    """
    identity = gateway_identity()
    grants_relation = _setting(MCP_GRANTS_RELATION_ENV)
    if isinstance(identity.principal_resolver, GatewayIdentityPrincipalResolver) and (
        grants_relation is None
    ):
        raise ValueError(
            f"{MCP_TRUST_GATEWAY_IDENTITY_ENV} needs {MCP_GRANTS_RELATION_ENV}: "
            "the gateway's identity is a subject and nothing else, so what "
            "that subject may read has to come from operator-owned grants. "
            "Without them, authorization would fall back to claims the "
            "request carries."
        )
    if isinstance(identity.principal_resolver, GatewayIdentityPrincipalResolver):
        # The one condition this mode rests on is a gateway setting stel cannot
        # see, so every start says it (ADR-0088).
        log.warning(identity.description)
    grant_ttl = _setting(MCP_GRANT_TTL_SECONDS_ENV)
    service = network_service(
        Path(_setting(PROJECT_DIR_ENV) or "."),
        transport=GATEWAY_TRANSPORT,
        principal_resolver=identity.principal_resolver,
        token_verifier=identity.token_verifier,
        target=_setting(TARGET_ENV),
        # `STEL_PROFILES_DIR` is read by profile resolution itself.
        profiles_dir=None,
        grants_relation=grants_relation,
        grant_ttl_seconds=(
            None
            if grant_ttl is None
            else parse_grant_ttl_seconds(grant_ttl, name=MCP_GRANT_TTL_SECONDS_ENV)
        ),
        enforce_warehouse_identity=_flag(MCP_ENFORCE_WAREHOUSE_IDENTITY_ENV),
        settings=gateway_settings(),
    )
    return create_mcp_server(
        service,
        token_verifier=identity.token_verifier,
        issuer_url=identity.issuer_url,
        public_url=identity.public_url,
        transport=GATEWAY_TRANSPORT,
        lifespan=_service_lifespan(service),
    )


def gateway_identity() -> NetworkIdentity:
    """The per-request identity source the environment configures."""
    jwt = JwtIdentity(
        issuer=_setting(MCP_JWT_ISSUER_ENV),
        audience=_setting(MCP_JWT_AUDIENCE_ENV),
        jwks_uri=_setting(MCP_JWT_JWKS_URI_ENV),
    )
    introspection = IntrospectionIdentity(
        endpoint=_setting(MCP_INTROSPECTION_ENDPOINT_ENV),
        issuer=_setting(MCP_INTROSPECTION_ISSUER_ENV),
        audience=_setting(MCP_INTROSPECTION_AUDIENCE_ENV),
        client_id=_setting(MCP_INTROSPECTION_CLIENT_ID_ENV),
        client_secret_env=_setting(MCP_INTROSPECTION_CLIENT_SECRET_ENV_ENV),
    )
    public_url = _setting(MCP_PUBLIC_URL_ENV)
    verifying = any(vars(jwt).values()) or any(vars(introspection).values())
    if _flag(MCP_TRUST_GATEWAY_IDENTITY_ENV):
        if verifying or public_url:
            raise ValueError(
                f"Choose one identity source. {MCP_TRUST_GATEWAY_IDENTITY_ENV} "
                "takes the caller from the gateway's header; token "
                "verification checks the caller's own token. With both, the "
                "header decides and the token checking is decoration -- and "
                "with the gateway's authentication on, the bearer token stel "
                "would check is the gateway's, not the caller's."
            )
        return NetworkIdentity(
            principal_resolver=GatewayIdentityPrincipalResolver(),
            token_verifier=None,
            issuer_url=None,
            public_url=None,
            description=(
                "Caller identity comes from the gateway's horizon-user-email "
                "header, which stel cannot verify. Keep the gateway's "
                "Authentication on: with it off, any caller can claim any "
                "subject and read what that subject was granted."
            ),
        )
    if not verifying:
        raise ValueError(
            "The gateway serves many callers, so each request needs its own "
            "identity, and none is configured. Set STEL_MCP_JWT_ISSUER, "
            "STEL_MCP_JWT_AUDIENCE, STEL_MCP_JWT_JWKS_URI and "
            "STEL_MCP_PUBLIC_URL to verify tokens locally, the "
            "STEL_MCP_INTROSPECTION_* variables to verify them at the issuer, "
            f"or {MCP_TRUST_GATEWAY_IDENTITY_ENV}=true with "
            f"{MCP_GRANTS_RELATION_ENV} to trust the gateway's own sign-in."
        )
    return network_identity(
        transport=GATEWAY_TRANSPORT,
        jwt=jwt,
        introspection=introspection,
        public_url=public_url,
        trust_proxy_principal_headers=False,
    )


def gateway_settings() -> ContextServerSettings:
    """Serving limits from `STEL_MCP_*`; unset ones keep `stel mcp serve`'s
    defaults, and the settings model bounds each as the flags do."""
    values = {
        field: value
        for field, name in MCP_LIMIT_ENVS.items()
        if (value := _setting(name)) is not None
    }
    return ContextServerSettings.model_validate(values)


def _service_lifespan(service: ContextService) -> Any:
    @asynccontextmanager
    async def lifespan(server: Any) -> AsyncIterator[None]:
        # Resolve credentials and open the warehouse before the first caller
        # (#365); close it however the server stops.
        try:
            service.warm_up()
            yield
        finally:
            service.close()

    return lifespan


def _setting(name: str) -> str | None:
    """The variable's value, with an empty or blank one counted as unset."""
    value = read_env(name)
    if value is None or not value.strip():
        return None
    return value.strip()


def _flag(name: str) -> bool:
    """A strict on/off switch: an unrecognised value is refused, not read as
    off, because these switches turn on enforcement and identity sources."""
    value = (read_env(name) or "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(
        f"{name} must be one of true/false, yes/no, on/off or 1/0; "
        f"got {value!r}."
    )
