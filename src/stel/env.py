"""Environment-variable names stel reads, and the single reader for them.

Every `STEL_*` name the tool itself resolves is declared here so the set is
enumerable and a rename is one diff rather than a grep. Operator-chosen
credential variables are deliberately absent: stel never names those, it
resolves whatever `profiles.yml` references (see `credentials.py`), so they are
unaffected by anything in this module.

`read_env` takes several names on purpose. A name change that drops the old
variable fails silently — the value is simply absent and the caller falls back
to its default — so the reader supports reading a preferred name with older
names as fallbacks, making a future transition a one-argument change at each
call site instead of new branching logic.

Stdlib-only by design: config, logging, and the MCP authorization boundary all
import this, so it must stay a leaf.
"""

from __future__ import annotations

import os
from typing import overload

# Directory searched for profiles.yml before the project and home locations.
PROFILES_DIR_ENV = "STEL_PROFILES_DIR"
# Truthy enables the stderr log handler and the live progress reporter.
VERBOSE_ENV = "STEL_VERBOSE"
# Truthy emits the redacted provider-error allowlist -- exception types, stel
# frame locations, an external frame count, never native text -- to the
# diagnostics file if one is configured, otherwise to stderr (issue #599).
PROVIDER_DEBUG_ENV = "STEL_DEBUG_PROVIDER_ERRORS"
# A path: sanitized failures also write their native exception and traceback
# there (issue #590). The file is the only place that detail goes.
DIAGNOSTICS_FILE_ENV = "STEL_DIAGNOSTICS_FILE"

# MCP serving identity. These are security-relevant: when one stops resolving,
# a principal is still constructed — with no tenant and no access groups — so
# the failure surfaces as missing context rather than as an error.
MCP_PRINCIPAL_ID_ENV = "STEL_MCP_PRINCIPAL_ID"
MCP_TENANT_ID_ENV = "STEL_MCP_TENANT_ID"
MCP_ACCESS_GROUPS_ENV = "STEL_MCP_ACCESS_GROUPS"
MCP_POLICY_CLAIMS_ENV = "STEL_MCP_POLICY_CLAIMS"

# Who the grants audit log records as having made a change (issue #580).
# Advisory, not authenticated: anyone who can run `stel grants` can set it,
# exactly as anyone who can run `stel grants` can write the relation. It exists
# so a provisioning job can name itself instead of logging a service account's
# OS user, not to establish identity.
GRANTS_ACTOR_ENV = "STEL_GRANTS_ACTOR"

# The FastMCP Gateway entrypoint (`mcp_server/gateway.py`, ALE-960). A gateway
# imports the server rather than running `stel mcp serve`, so it cannot pass
# flags; each of these stands for the `stel mcp serve` flag of the same name
# (`STEL_MCP_JWT_ISSUER` is `--jwt-issuer`). The project directory defaults to
# the working directory, which on the gateway is the deployed repository.
PROJECT_DIR_ENV = "STEL_PROJECT_DIR"
TARGET_ENV = "STEL_TARGET"
MCP_JWT_ISSUER_ENV = "STEL_MCP_JWT_ISSUER"
MCP_JWT_AUDIENCE_ENV = "STEL_MCP_JWT_AUDIENCE"
MCP_JWT_JWKS_URI_ENV = "STEL_MCP_JWT_JWKS_URI"
MCP_INTROSPECTION_ENDPOINT_ENV = "STEL_MCP_INTROSPECTION_ENDPOINT"
MCP_INTROSPECTION_ISSUER_ENV = "STEL_MCP_INTROSPECTION_ISSUER"
MCP_INTROSPECTION_AUDIENCE_ENV = "STEL_MCP_INTROSPECTION_AUDIENCE"
MCP_INTROSPECTION_CLIENT_ID_ENV = "STEL_MCP_INTROSPECTION_CLIENT_ID"
# The *name* of the variable holding the secret, as `--introspection-client-
# secret-env` takes it: the secret itself is read only where a request is built.
MCP_INTROSPECTION_CLIENT_SECRET_ENV_ENV = "STEL_MCP_INTROSPECTION_CLIENT_SECRET_ENV"
MCP_PUBLIC_URL_ENV = "STEL_MCP_PUBLIC_URL"
# Gateway-only, no flag: take the subject from the gateway's own identity
# header. The weakest identity source, like `--trust-proxy-principal-headers`.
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
ENV_VARS: tuple[str, ...] = (
    PROFILES_DIR_ENV,
    VERBOSE_ENV,
    PROVIDER_DEBUG_ENV,
    DIAGNOSTICS_FILE_ENV,
    MCP_PRINCIPAL_ID_ENV,
    MCP_TENANT_ID_ENV,
    MCP_ACCESS_GROUPS_ENV,
    MCP_POLICY_CLAIMS_ENV,
    GRANTS_ACTOR_ENV,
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


@overload
def read_env(*names: str) -> str | None: ...


@overload
def read_env(*names: str, default: str) -> str: ...


def read_env(*names: str, default: str | None = None) -> str | None:
    """Return the value of the first name present in the environment.

    Presence, not truthiness, decides: a variable explicitly set to the empty
    string shadows any later name, matching `os.environ.get` for a single name.
    """
    if not names:
        raise ValueError("read_env requires at least one variable name")
    for name in names:
        value = os.environ.get(name)
        if value is not None:
            return value
    return default


def env_flag_enabled(name: str) -> bool:
    """Whether an on/off switch is set to a value a human would call enabled.

    Shared rather than repeated at each reader: `logging_setup` has to agree
    with `providers.base` about whether `STEL_DEBUG_PROVIDER_ERRORS` is on,
    because one decides the destination and the other decides whether anything
    is emitted, and a disagreement is silence rather than an error (#599).
    """
    return read_env(name, default="").strip().lower() in {"1", "true", "yes", "on"}
