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
# Who `stel intake` records in `accepted_by`. Advisory in the same way.
INTAKE_ACTOR_ENV = "STEL_INTAKE_ACTOR"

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
    INTAKE_ACTOR_ENV,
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


def actor_name(env_name: str) -> str:
    """Who to record as having made a change (issue #580).

    `env_name` first, so a provisioning job can name itself rather than logging
    whatever OS user its runner happens to use. Otherwise the OS user, which
    `getuser` can fail to determine at all on a host with no passwd entry and no
    environment -- unknown is a better record than a crash, and a failed lookup
    must not be the thing that stops a revocation.

    Advisory in every case, and the docs say so: anyone who can run the command
    can set the variable. It distinguishes actors, it does not authenticate them.
    """
    named = read_env(env_name)
    if named and named.strip():
        return named.strip()
    try:
        import getpass

        return getpass.getuser()
    except Exception:
        return "unknown"


def env_flag_enabled(name: str) -> bool:
    """Whether an on/off switch is set to a value a human would call enabled.

    Shared rather than repeated at each reader: `logging_setup` has to agree
    with `providers.base` about whether `STEL_DEBUG_PROVIDER_ERRORS` is on,
    because one decides the destination and the other decides whether anything
    is emitted, and a disagreement is silence rather than an error (#599).
    """
    return read_env(name, default="").strip().lower() in {"1", "true", "yes", "on"}
