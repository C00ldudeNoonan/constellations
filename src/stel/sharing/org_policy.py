"""The org's sharing policy, as a personal project gets it (issue #1070,
ADR-0083).

The group's MCP server is asked each time. The copy kept from the last answer is
used only when no answer comes, and only for 24 hours, so a tightened rule
applies as soon as the server can be reached. An answer that there is no usable
policy also drops the copy: going offline must not bring an older policy back.

Everything the server sends is untrusted. It is validated as strictly as a
file, no message here repeats any of it, and the group checks a share against
its own policy when it arrives, whatever this machine concluded.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError

from ..config.profile import McpUpstreamConfig
from ..config.sharing import (
    PolicyProblem,
    SharingPolicy,
    SharingPolicyError,
    load_sharing_policy,
    read_sharing_policy_document,
    sharing_policy_document,
)
from ..hashing import canonical_fingerprint
from ..mcp_server.contracts import GetSharingPolicyResponse, MCPErrorCode
from ..mcp_server.upstream import HttpGroupContext, UpstreamFailure
from ..optional_dependencies import OptionalDependencyError
from ..paths import is_link
from .evaluate import PolicyUnavailable
from .private_files import PRIVATE_DIR, write_private

# ADR-0083's starting point, not a measurement.
MAX_AGE = timedelta(hours=24)

# A policy is a short file. The same limit a server puts on its own replies.
MAX_POLICY_BYTES = 256_000

CACHE_PATH = PRIVATE_DIR / "org_policy.json"

_ORIGIN = "from the group's server"

# The group gave no answer about its policy, so an earlier one may stand in. A
# refused token is not here: the group did answer, and it said no.
_NO_ANSWER = frozenset(
    {UpstreamFailure.UNREACHABLE, UpstreamFailure.TIMEOUT, UpstreamFailure.BUSY}
)

# Where the shared message is about a running server rather than a command.
_FAILURE_REASONS = {
    UpstreamFailure.REFUSED: (
        "The group's server refused your token, which may have expired. Set a new one "
        "in the variable `mcp-upstream` names"
    ),
    UpstreamFailure.NO_TOKEN: (
        "The token for the group's server is not set or is not a usable bearer token. "
        "Set it in the variable `mcp-upstream` names"
    ),
    UpstreamFailure.TOO_LARGE: (
        f"The group's server sent more than {MAX_POLICY_BYTES:,} bytes, which is not a "
        "sharing policy stel will read"
    ),
}

_PROBLEM_REASONS: dict[Literal["missing", "invalid", "unreadable"], str] = {
    "missing": (
        "The group's server has no org policy. The group's project needs a `sharing.yml`, "
        "and the server a restart after it is added"
    ),
    "invalid": (
        "The group's own `sharing.yml` is not valid. Its server's log says what is wrong"
    ),
    "unreadable": (
        "The group's server could not read its own `sharing.yml`. Its log says why"
    ),
}


@dataclass(frozen=True)
class OrgPolicy:
    """The org's policy, or why there is none to use."""

    policy: SharingPolicy | PolicyUnavailable
    # Where it came from, for the dry run to say.
    source: str
    # Why there is none, in stel's own words. None when there is one.
    reason: str | None


class _CachedPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, hide_input_in_errors=True)

    version: Literal["org_policy_cache/v1"] = "org_policy_cache/v1"
    # Which server it came from, hashed: a target pointed at another group must
    # not be answered with this group's rules.
    server: str
    fetched_at: AwareDatetime
    policy_version: str
    policy: dict[str, Any]


def org_policy_from_file(path: Path) -> OrgPolicy:
    source = f"the file {path}"
    try:
        return OrgPolicy(load_sharing_policy(path, layer="org"), source, None)
    except SharingPolicyError as error:
        return _unavailable(error.problem, source, str(error))


def org_policy_from_server(
    upstream: McpUpstreamConfig, *, project_dir: Path, now: datetime
) -> OrgPolicy:
    """Ask the group's server, or fall back on a copy at most `MAX_AGE` old."""
    path = project_dir / CACHE_PATH
    server = canonical_fingerprint(upstream.url, domain="stel-org-policy-server")
    source = "the group's server"
    try:
        answer = HttpGroupContext(
            upstream, max_response_bytes=MAX_POLICY_BYTES
        ).get_sharing_policy()
    except OptionalDependencyError as error:
        return _unavailable("unreadable", source, str(error))

    if answer is UpstreamFailure.NOT_OFFERED:
        _forget(path)
        return _unavailable(
            "missing",
            source,
            "The group's server does not serve a sharing policy, so it may run an older "
            "stel. Until it is upgraded, pass the group's own `sharing.yml` with "
            "--org-policy",
        )
    if isinstance(answer, UpstreamFailure):
        reason = _FAILURE_REASONS.get(answer, answer.value.message)
        if answer in _NO_ANSWER:
            return _from_copy(path, server=server, now=now, reason=reason)
        return _unavailable("unreadable", source, reason)
    if answer.error is not None:
        reason = _refusal_reason(answer.error.code)
        if answer.error.code in (MCPErrorCode.BUSY, MCPErrorCode.TIMEOUT):
            return _from_copy(path, server=server, now=now, reason=reason)
        return _unavailable("unreadable", source, reason)
    return _from_answer(answer, path=path, server=server, now=now, source=source)


def _from_answer(
    answer: GetSharingPolicyResponse, *, path: Path, server: str, now: datetime, source: str
) -> OrgPolicy:
    if answer.problem is not None:
        _forget(path)
        return _unavailable(answer.problem, source, _PROBLEM_REASONS[answer.problem])
    try:
        policy = _checked(answer.policy, answer.policy_version)
    except SharingPolicyError as error:
        _forget(path)
        return _unavailable("invalid", source, str(error))
    _keep(
        path,
        _CachedPolicy(
            server=server,
            fetched_at=now,
            policy_version=policy.policy_version,
            policy=sharing_policy_document(policy),
        ),
    )
    return OrgPolicy(policy, source, None)


def _checked(document: Mapping[str, Any] | None, policy_version: str | None) -> SharingPolicy:
    """The policy, validated by this stel and hashed by it too.

    A version that differs means the two sides do not read the document alike,
    and a person would be shown a verdict on rules the group does not have.
    """
    policy = read_sharing_policy_document(document or {}, layer="org", origin=_ORIGIN)
    if policy.policy_version != policy_version:
        raise SharingPolicyError(
            "The sharing policy from the group's server does not match the "
            "`policy_version` sent with it",
            "invalid",
        )
    return policy


def _from_copy(path: Path, *, server: str, now: datetime, reason: str) -> OrgPolicy:
    copy = _read_copy(path)
    source = "the group's server"
    if copy is None or copy.server != server:
        return _unavailable(
            "unreadable",
            source,
            f"{reason}. There is no earlier copy of its sharing policy on this machine",
        )
    fetched = f"{copy.fetched_at.astimezone(UTC):%Y-%m-%d %H:%M UTC}"
    source = f"a copy from {fetched}, because the group's server did not answer"
    if now < copy.fetched_at:
        # The clock went back, so nobody can say how old the copy is.
        return _unavailable(
            "stale",
            source,
            f"{reason}. The copy on this machine is dated {fetched}, later than this "
            "machine's clock, so its age is not known",
        )
    if now - copy.fetched_at > MAX_AGE:
        return _unavailable(
            "stale",
            source,
            f"{reason}. The copy on this machine is from {fetched}, more than 24 hours ago",
        )
    try:
        policy = _checked(copy.policy, copy.policy_version)
    except SharingPolicyError as error:
        return _unavailable("invalid", source, str(error))
    return OrgPolicy(policy, source, None)


def _refusal_reason(code: MCPErrorCode) -> str:
    """Why the group's own server refused. Its message is its text, so the
    code, which is one of stel's names, decides."""
    if code is MCPErrorCode.NOT_FOUND_OR_DENIED:
        return (
            "The group's server does not show you its sharing policy, because you have "
            "access to none of its context models"
        )
    if code is MCPErrorCode.MISSING_PRINCIPAL:
        return "The group's server could not tell who you are"
    if code is MCPErrorCode.BUSY:
        return "The group's server is at its request limit"
    return f"The group's server could not give its sharing policy ({code.value})"


def _unavailable(problem: PolicyProblem, source: str, reason: str) -> OrgPolicy:
    return OrgPolicy(PolicyUnavailable(problem), source, reason)


def _read_copy(path: Path) -> _CachedPolicy | None:
    """The kept copy, or None when there is none this version can read."""
    if _through_a_link(path) or not path.is_file():
        return None
    try:
        return _CachedPolicy.model_validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return None


def _keep(path: Path, copy: _CachedPolicy) -> None:
    """Best effort. Without a copy the next offline share is refused, which is
    no reason to refuse this one."""
    if _through_a_link(path):
        return
    try:
        write_private(path, copy.model_dump_json(indent=2).encode("utf-8"))
    except OSError:
        return


def _forget(path: Path) -> None:
    if _through_a_link(path):
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        # Still bounded by its age, and by the group's own check on arrival.
        return


def _through_a_link(path: Path) -> bool:
    return is_link(path.parent) or is_link(path)
