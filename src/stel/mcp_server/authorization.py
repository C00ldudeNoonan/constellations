from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol

from ..env import (
    MCP_ACCESS_GROUPS_ENV,
    MCP_POLICY_CLAIMS_ENV,
    MCP_PRINCIPAL_ID_ENV,
    MCP_TENANT_ID_ENV,
    read_env,
)
from ..search import SearchFilter, SearchFilterOperator, SearchScalar


class AuthorizationError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class PolicyAttribute:
    name: str
    data_type: str


@dataclass(frozen=True, slots=True, repr=False)
class Principal:
    subject_id: str
    tenant_id: str | None = None
    access_groups: tuple[str, ...] = ()
    policy_claims: Mapping[str, SearchScalar | tuple[SearchScalar, ...]] = MappingProxyType({})

    def __post_init__(self) -> None:
        if not self.subject_id:
            raise ValueError("principal subject_id must not be empty")
        groups = tuple(sorted(set(self.access_groups)))
        if any(not group for group in groups):
            raise ValueError("principal access groups must not be empty")
        object.__setattr__(self, "access_groups", groups)
        object.__setattr__(self, "policy_claims", MappingProxyType(dict(self.policy_claims)))

    def __repr__(self) -> str:
        return "Principal(<redacted>)"


class PrincipalResolver(Protocol):
    def resolve(self) -> Principal | None: ...


@dataclass(frozen=True, slots=True)
class StaticPrincipalResolver:
    principal: Principal | None

    def resolve(self) -> Principal | None:
        return self.principal


class EnvironmentPrincipalResolver:
    """Resolve one local stdio principal from operator-owned environment state."""

    def resolve(self) -> Principal | None:
        subject_id = read_env(MCP_PRINCIPAL_ID_ENV, default="").strip()
        if not subject_id:
            return None
        tenant_id = read_env(MCP_TENANT_ID_ENV)
        groups = tuple(
            value.strip()
            for value in read_env(MCP_ACCESS_GROUPS_ENV, default="").split(",")
            if value.strip()
        )
        claims = _parse_policy_claims(read_env(MCP_POLICY_CLAIMS_ENV))
        return Principal(
            subject_id=subject_id,
            tenant_id=tenant_id.strip() if tenant_id and tenant_id.strip() else None,
            access_groups=groups,
            policy_claims=claims,
        )


# Header names the trusted-proxy resolver reads. Chosen to be unmistakable in
# a proxy config: anything a caller could set directly must be overwritten
# there, so the names should never look incidental.
PRINCIPAL_HEADER = "x-stel-principal-id"
TENANT_HEADER = "x-stel-tenant-id"
ACCESS_GROUPS_HEADER = "x-stel-access-groups"
POLICY_CLAIMS_HEADER = "x-stel-policy-claims"


class TrustedHeaderPrincipalResolver:
    """Resolve one principal per request from headers set by a trusted proxy.

    **This resolver trusts its input completely.** It is sound only when
    something in front of the server authenticates the caller and *overwrites*
    these headers on every request — an authenticating reverse proxy, an
    identity-aware proxy, a service mesh. Reachable directly by callers, it is
    not authentication at all: anyone can claim any tenant by setting a header.

    That is why it is never a default and why the CLI requires naming the
    trust boundary to enable it. The failure is silent — a forged header
    produces correct-looking answers scoped to someone else's corpus — so it
    has to be impossible to switch on by accident rather than merely
    discouraged.

    Reads the live request through the SDK's request contextvar, so identity
    is per call rather than per process. Outside a request, or on a transport
    with no HTTP request behind it, it resolves to None and the service
    refuses the call as unauthenticated.
    """

    def resolve(self) -> Principal | None:
        request = _current_http_request()
        if request is None:
            return None
        headers = request.headers
        subject_id = (headers.get(PRINCIPAL_HEADER) or "").strip()
        if not subject_id:
            return None
        tenant_id = (headers.get(TENANT_HEADER) or "").strip()
        groups = tuple(
            value.strip()
            for value in (headers.get(ACCESS_GROUPS_HEADER) or "").split(",")
            if value.strip()
        )
        return Principal(
            subject_id=subject_id,
            tenant_id=tenant_id or None,
            access_groups=groups,
            policy_claims=_parse_policy_claims(headers.get(POLICY_CLAIMS_HEADER)),
        )


# Headers the FastMCP Gateway (Horizon) sets on a request it authenticated:
# the signed-in user, and the actor when one acts for them (ALE-734).
GATEWAY_USER_HEADER = "horizon-user-email"
GATEWAY_ACTOR_HEADER = "horizon-actor-email"


class GatewayIdentityPrincipalResolver:
    """Resolve one principal per request from the FastMCP Gateway's identity.

    **The same trust class as `TrustedHeaderPrincipalResolver`**, and opt-in
    for the same reason (ALE-960). With its authentication enabled, the
    gateway admits only members of the operator's organization and sets
    `horizon-user-email` on what it forwards. That header is an assertion by
    the gateway, not something stel verified. A copy a caller sent itself did
    not reach stel on a live deploy (ALE-1182), which is what the gateway did
    that day and not a guarantee it publishes. Reachable other than through an
    authenticating gateway, it is not authentication at all.

    Only the subject is taken, the email address. Authorization comes from the
    grant store keyed by that subject (#396), which is why the gateway
    entrypoint refuses this resolver without a grants relation: nothing a
    request carries may answer what it can see.

    Fails closed: no request, no user header, a blank one, or a header
    repeated (two values cannot both be the caller) resolve to None, and the
    service refuses the call as unauthenticated. So does an actor header that
    names someone other than the user: when they differ it is not settled
    whose grants should apply, and stel does not guess.
    """

    def resolve(self) -> Principal | None:
        request = _current_http_request()
        if request is None:
            return None
        users = request.headers.getlist(GATEWAY_USER_HEADER)
        actors = request.headers.getlist(GATEWAY_ACTOR_HEADER)
        if len(users) != 1 or len(actors) > 1:
            return None
        user = users[0].strip()
        if not user:
            return None
        if actors and actors[0].strip() != user:
            return None
        return Principal(subject_id=user)


class AccessTokenPrincipalResolver:
    """Resolve one principal per request from a verified bearer token (#392).

    The counterpart to `TrustedHeaderPrincipalResolver`, and the reason a
    network deployment does not need a proxy in front: identity comes from a
    token this server verified itself rather than from a header it was told to
    believe.

    Only the subject is taken. #396 made grants the authorization source —
    groups and tenants are looked up by subject, never carried — so a token
    that claims a tenant or a group gains nothing by claiming it. That is
    deliberate: the token answers who, the grant store answers what, and
    neither gets to answer the other's question.

    Outside a request, or when no token was verified, resolves to None and the
    service refuses the call as unauthenticated.
    """

    def resolve(self) -> Principal | None:
        token = _verified_access_token()
        if token is None:
            return None
        subject_id = str(getattr(token, "subject", "") or "").strip()
        if not subject_id:
            return None
        return Principal(subject_id=subject_id)


def _verified_access_token() -> Any:
    """The access token the SDK verified for the call in flight, or None.

    Read through the SDK's contextvar for the same reason the header resolver
    reads the request that way: the resolver is invoked deep in the service,
    which has no request parameter, and the `PrincipalResolver` Protocol exists
    precisely so transports can differ without the service knowing.
    """
    try:
        from mcp.server.auth.middleware.auth_context import get_access_token
    except ImportError:
        return None
    return get_access_token()


# The request the server is answering, handed over by the tool that received it.
# SDK v2 removed its ambient request contextvar (v1's `request_ctx`): a handler
# now gets its request only through an injected `Context`. A resolver is called
# deep in the service, which has no request parameter and should not grow one --
# the `PrincipalResolver` Protocol exists so transports can differ without the
# service knowing -- so the tool binds the request here, once, and resolvers
# read it back. Unset outside a tool call, which is what makes a resolver
# answer None (unauthenticated) there.
_request_context: ContextVar[Any] = ContextVar("stel_mcp_request_context", default=None)


@contextmanager
def serving_request(request_context: Any) -> Iterator[None]:
    """Bind the SDK's per-request context for the duration of one tool call."""
    token = _request_context.set(request_context)
    try:
        yield
    finally:
        _request_context.reset(token)


def current_request_context() -> Any:
    """The SDK request context of the call in flight, or None outside one."""
    return _request_context.get()


def _current_http_request() -> Any:
    """The Starlette request for the call in flight, or None.

    The resolver is invoked deep in the service, which has no request
    parameter, so identity comes from `serving_request` rather than from a
    changed `PrincipalResolver` signature.
    """
    context = current_request_context()
    return getattr(context, "request", None) if context is not None else None


def policy_values_overlap(
    row_value: Any,
    allowed: SearchScalar | tuple[SearchScalar, ...],
) -> bool:
    """Whether an array-valued row attribute shares an element with the policy.

    An absent or empty list is refused, matching the scalar rule: a row that
    carries no value for a required attribute is not thereby public. Non-string
    elements are ignored rather than coerced, so a malformed row cannot match
    by stringification, and a bare string is not treated as a one-element list.
    """
    if not isinstance(row_value, list | tuple):
        return False
    permitted = allowed if isinstance(allowed, tuple) else (allowed,)
    return any(item in permitted for item in row_value if isinstance(item, str))


class AuthorizationProvider(Protocol):
    def search_policy_filters(
        self,
        principal: Principal,
        *,
        access: str,
        attributes: Sequence[PolicyAttribute],
    ) -> tuple[SearchFilter, ...]: ...

    def can_read(
        self,
        principal: Principal,
        row: Mapping[str, Any],
        *,
        attributes: Sequence[PolicyAttribute] = (),
    ) -> bool: ...


class ClaimAuthorizationProvider:
    """Minimal deterministic policy adapter for local stdio and tests.

    Production transports can inject a policy decision service without changing
    any MCP request contract. This implementation only matches trusted claims;
    it never treats a tool argument as authorization state.
    """

    def search_policy_filters(
        self,
        principal: Principal,
        *,
        access: str,
        attributes: Sequence[PolicyAttribute],
    ) -> tuple[SearchFilter, ...]:
        if access == "public":
            return ()
        filters: list[SearchFilter] = []
        for attribute in attributes:
            value = self._claim_value(principal, attribute.name)
            if value is None or value == ():
                raise AuthorizationError(
                    "The caller has no trusted value for every required policy attribute"
                )
            if attribute.data_type == "array[string]":
                # The row holds a list and the claim is the set to overlap it
                # with, so a single claim still compiles to a one-element set
                # rather than an equality test against a list (issue #397).
                filters.append(
                    SearchFilter(
                        attribute.name,
                        SearchFilterOperator.ARRAY_CONTAINS_ANY,
                        value if isinstance(value, tuple) else (value,),
                    )
                )
                continue
            operator = (
                SearchFilterOperator.IN
                if isinstance(value, tuple)
                else SearchFilterOperator.EQUAL
            )
            filters.append(SearchFilter(attribute.name, operator, value))
        if not filters:
            raise AuthorizationError(
                "The governed context model has no enforceable policy attributes"
            )
        return tuple(filters)

    def can_read(
        self,
        principal: Principal,
        row: Mapping[str, Any],
        *,
        attributes: Sequence[PolicyAttribute] = (),
    ) -> bool:
        if row.get("authorization_resolved") is not True:
            return False
        if row.get("is_public") is True:
            return True
        matched = False
        tenant_id = row.get("tenant_id")
        if isinstance(tenant_id, str) and tenant_id:
            if principal.tenant_id != tenant_id:
                return False
            matched = True
        row_groups = row.get("access_groups")
        groups = {
            value
            for value in row_groups
            if isinstance(value, str) and value
        } if isinstance(row_groups, list | tuple) else set()
        if groups:
            if not groups.intersection(principal.access_groups):
                return False
            matched = True
        for attribute in attributes:
            claim = self._claim_value(principal, attribute.name)
            row_value = row.get(attribute.name)
            if claim is None or row_value is None:
                return False
            if attribute.data_type == "array[string]":
                # The row holds a list, so the question is overlap, not
                # membership. Comparing the list against the claim tuple
                # rejects every row, including the ones the prefilter just
                # selected (issue #397).
                if not policy_values_overlap(row_value, claim):
                    return False
                matched = True
                continue
            if isinstance(claim, tuple):
                if row_value not in claim:
                    return False
            elif row_value != claim:
                return False
            matched = True
        for field, claim in principal.policy_claims.items():
            row_value = row.get(field)
            if row_value is None:
                continue
            if isinstance(claim, tuple):
                if row_value not in claim:
                    return False
            elif row_value != claim:
                return False
            matched = True
        return matched

    @staticmethod
    def _claim_value(
        principal: Principal,
        field: str,
    ) -> SearchScalar | tuple[SearchScalar, ...] | None:
        if field in principal.policy_claims:
            return principal.policy_claims[field]
        if field in {"tenant", "tenant_id"}:
            return principal.tenant_id
        # `access_groups` is the name the agent-context contract documents for
        # the array-valued form; the singular aliases predate it (issue #397).
        if field in {"access_groups", "access_group", "group"}:
            return principal.access_groups
        return None


def _parse_policy_claims(
    raw: str | None,
) -> Mapping[str, SearchScalar | tuple[SearchScalar, ...]]:
    if raw is None or not raw.strip():
        return MappingProxyType({})
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        raise AuthorizationError(
            f"{MCP_POLICY_CLAIMS_ENV} must be a JSON object"
        ) from None
    if not isinstance(decoded, dict):
        raise AuthorizationError(f"{MCP_POLICY_CLAIMS_ENV} must be a JSON object")
    claims: dict[str, SearchScalar | tuple[SearchScalar, ...]] = {}
    for name, value in decoded.items():
        if not isinstance(name, str) or not name:
            raise AuthorizationError("Policy claim names must be non-empty strings")
        if isinstance(value, list):
            if not value or any(not _is_claim_scalar(item) for item in value):
                raise AuthorizationError(
                    "Policy claim arrays must contain one or more scalar values"
                )
            claims[name] = tuple(value)
        elif _is_claim_scalar(value):
            claims[name] = value
        else:
            raise AuthorizationError("Policy claims must contain only scalar values")
    return MappingProxyType(claims)


def _is_claim_scalar(value: Any) -> bool:
    return isinstance(value, str | int | float | bool) and not (
        isinstance(value, float) and (value != value or value in {float("inf"), float("-inf")})
    )
