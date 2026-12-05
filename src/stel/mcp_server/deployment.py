"""Where a network deployment's caller identity comes from, decided once.

`stel mcp serve` (flags) and the FastMCP Gateway entrypoint (`gateway.py`,
environment variables) are two front doors to the same server, and the rule
for both is the one issue #392 set: a network transport serves many callers,
so each request needs its own verified identity, and the server refuses to
start rather than default. This module is that rule, so the two doors cannot
drift apart (ALE-960). Each refusal raises `ValueError`; its message names the
`stel mcp serve` flag, and `docs/mcp.md` maps each flag to its environment
variable.

Verifiers are constructed here, but nothing is fetched: a JWKS is read on the
first token, and the introspection secret is read only where a request is built.
"""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class JwtIdentity:
    issuer: str | None
    audience: str | None
    jwks_uri: str | None


@dataclass(frozen=True)
class IntrospectionIdentity:
    endpoint: str | None
    issuer: str | None
    audience: str | None
    client_id: str | None
    client_secret_env: str | None


@dataclass(frozen=True)
class NetworkIdentity:
    """The per-request identity a network deployment was configured with."""

    principal_resolver: Any
    token_verifier: Any
    issuer_url: str | None
    public_url: str | None
    # One line for the operator naming the identity source, without the port.
    description: str


def network_identity(
    *,
    transport: str,
    jwt: JwtIdentity,
    introspection: IntrospectionIdentity,
    public_url: str | None,
    trust_proxy_principal_headers: bool,
) -> NetworkIdentity:
    """Validate the identity settings and build the resolver and verifier.

    Refuses every ambiguous or partial configuration: both verifiers, a
    verifier missing any of its settings, a verifier alongside trusted
    headers, no identity source at all, and a public URL that has nothing to
    describe. Each is a security boundary, so none of them gets a default.
    """
    jwt_settings = (jwt.issuer, jwt.audience, jwt.jwks_uri)
    introspection_settings = (
        introspection.endpoint,
        introspection.issuer,
        introspection.audience,
        introspection.client_id,
        introspection.client_secret_env,
    )
    verifying_jwt = any(jwt_settings)
    introspecting = any(introspection_settings)
    verifying_tokens = verifying_jwt or introspecting
    if verifying_jwt and introspecting:
        raise ValueError(
            "Choose one token verifier. --jwt-* verifies a JWT's signature "
            "locally against the issuer's published keys; "
            "--introspection-* asks the issuer about each token instead, "
            "which is what an opaque token needs. Configuring both leaves "
            "it ambiguous which one a rejected caller was refused by."
        )
    if verifying_jwt and not all(jwt_settings):
        missing = _missing(
            ("--jwt-issuer", jwt.issuer),
            ("--jwt-audience", jwt.audience),
            ("--jwt-jwks-uri", jwt.jwks_uri),
        )
        raise ValueError(
            "JWT verification needs all three of --jwt-issuer, "
            f"--jwt-audience and --jwt-jwks-uri; missing {missing}. "
            "Each is a security boundary, so none of them gets a default."
        )
    if introspecting and not all(introspection_settings):
        missing = _missing(
            ("--introspection-endpoint", introspection.endpoint),
            ("--introspection-issuer", introspection.issuer),
            ("--introspection-audience", introspection.audience),
            ("--introspection-client-id", introspection.client_id),
            ("--introspection-client-secret-env", introspection.client_secret_env),
        )
        raise ValueError(
            "Token introspection needs all five of "
            "--introspection-endpoint, --introspection-issuer, "
            "--introspection-audience, --introspection-client-id and "
            f"--introspection-client-secret-env; missing {missing}. "
            "Each is a security boundary, so none of them gets a default."
        )
    if verifying_tokens and trust_proxy_principal_headers:
        raise ValueError(
            "Choose one identity source. --trust-proxy-principal-headers "
            "believes whatever the proxy sets; JWT verification checks the "
            "caller's own token. Enabling both means the headers decide, "
            "and the token checking is decoration."
        )
    if not verifying_tokens and not trust_proxy_principal_headers:
        raise ValueError(
            f"--transport {transport} serves many callers, so each request "
            "needs its own identity. No per-request principal source is "
            "configured, and the stdio default would serve every caller as "
            "one principal — with that principal's tenant filters. Pass "
            "--jwt-issuer/--jwt-audience/--jwt-jwks-uri to verify tokens "
            "locally, --introspection-* to verify them at the issuer, or "
            "--trust-proxy-principal-headers if an authenticating proxy "
            "sets them."
        )
    if verifying_tokens and not public_url:
        raise ValueError(
            "Token verification needs --public-url: this deployment's own "
            "externally reachable URL. It is published as the OAuth "
            "protected-resource metadata and named in the "
            "WWW-Authenticate challenge a client follows to discover the "
            "authorization server, and --host/--port cannot stand in for "
            "it — those are what the process binds behind a proxy, not "
            "what a caller reaches."
        )
    if public_url and not verifying_tokens:
        raise ValueError(
            "--public-url describes a deployment that verifies tokens; "
            "with proxy-set headers there is no challenge to issue and no "
            "protected-resource metadata to publish."
        )
    # Imported here, not at module level: the verifiers' own imports are
    # lazy, but `authorization` is what the stdio path never needs to load.
    from .authorization import (
        AccessTokenPrincipalResolver,
        TrustedHeaderPrincipalResolver,
    )

    if verifying_jwt:
        from .tokens import JwksTokenVerifier, JwtVerifierConfig

        return NetworkIdentity(
            principal_resolver=AccessTokenPrincipalResolver(),
            token_verifier=JwksTokenVerifier(
                JwtVerifierConfig(
                    issuer=str(jwt.issuer),
                    audience=str(jwt.audience),
                    jwks_uri=str(jwt.jwks_uri),
                )
            ),
            issuer_url=str(jwt.issuer),
            public_url=public_url,
            description=(
                "Caller identity comes from bearer tokens verified against "
                f"{jwt.issuer}."
            ),
        )
    if introspecting:
        from .introspection import (
            IntrospectionTokenVerifier,
            IntrospectionVerifierConfig,
        )

        # The variable's name is passed through, not its value: the secret is
        # read only where the request is built, so no long-lived object here
        # holds it. The config refuses at startup if it is unset.
        return NetworkIdentity(
            principal_resolver=AccessTokenPrincipalResolver(),
            token_verifier=IntrospectionTokenVerifier(
                IntrospectionVerifierConfig(
                    issuer=str(introspection.issuer),
                    audience=str(introspection.audience),
                    introspection_endpoint=str(introspection.endpoint),
                    client_id=str(introspection.client_id),
                    client_secret_env=str(introspection.client_secret_env),
                )
            ),
            issuer_url=str(introspection.issuer),
            public_url=public_url,
            description=(
                "Caller identity comes from bearer tokens introspected at "
                f"{introspection.issuer}. A revoked token keeps working for up "
                "to the cache TTL."
            ),
        )
    return NetworkIdentity(
        principal_resolver=TrustedHeaderPrincipalResolver(),
        token_verifier=None,
        issuer_url=None,
        public_url=None,
        description=(
            "Caller identity comes from proxy-set headers — verify the proxy "
            "authenticates and overwrites them."
        ),
    )


def _missing(*settings: tuple[str, str | None]) -> str:
    return ", ".join(name for name, value in settings if not value)
