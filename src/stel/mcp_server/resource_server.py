"""stel's token verifiers as a FastMCP resource-server auth provider (ALE-960).

Imported lazily, from `server.py` only, because `fastmcp` is in the optional
`mcp` extra: this module imports it at module level, so importing this module
is what requires the extra.

stel is a **resource server**: it validates tokens somebody else issued and
never issues one. FastMCP's `RemoteAuthProvider` is exactly that shape -- a
token verifier plus the RFC 9728 protected-resource metadata naming who issues
the tokens -- so stel's own verifiers (`JwksTokenVerifier`,
`IntrospectionTokenVerifier`) are wrapped rather than replaced by FastMCP's
`JWTVerifier`. Theirs are the verifiers stel's audit has been run against:
mandatory audience, bounded key-set refetch, no token text in a diagnostic.
Swapping them for FastMCP's would re-open each of those questions for no gain.
"""

from typing import Any

from fastmcp.server.auth import AccessToken, RemoteAuthProvider, TokenVerifier
from mcp.server.auth.routes import create_protected_resource_routes
from pydantic import AnyHttpUrl
from starlette.routing import Route


class StelTokenVerifier(TokenVerifier):
    """Delegate to one of stel's verifiers, unchanged.

    stel's verifiers return the SDK's `AccessToken` (subject and claims set),
    which FastMCP's bearer backend stores as-is; the SDK's auth contextvar,
    which `AccessTokenPrincipalResolver` reads, is set by the same SDK
    middleware FastMCP installs. So identity flows exactly as it did on the
    SDK's own server.
    """

    def __init__(self, verifier: Any) -> None:
        super().__init__()
        self._verifier = verifier

    async def verify_token(self, token: str) -> AccessToken | None:
        return await self._verifier.verify_token(token)


class StelResourceServerAuth(RemoteAuthProvider):
    """Protected-resource metadata naming exactly what the operator configured.

    Two things differ from `RemoteAuthProvider`'s own document, and both are
    pinned by `test_mcp_wire_compat.py`:

    - **The resource** is the configured public URL, verbatim.
      `RemoteAuthProvider` joins a base URL to the MCP path; stel's
      `--public-url` is already the full URL a caller reaches, and behind a
      proxy or a gateway the mount path need not be the path this process
      serves.
    - **The issuer** is the configured string, not a parsed URL. Parsing turns
      `https://issuer.example` into `https://issuer.example/`, and RFC 8414
      compares issuers as exact strings -- the unnormalized form is the one
      that matches a token's `iss`. No `scopes_supported` is published either:
      stel requires no scope, and an empty list is not the same statement as
      none.
    """

    def __init__(self, verifier: Any, *, issuer_url: str, public_url: str) -> None:
        super().__init__(
            token_verifier=StelTokenVerifier(verifier),
            authorization_servers=[AnyHttpUrl(issuer_url)],
            base_url=public_url,
        )
        self._issuer_url = issuer_url
        self._public_url = AnyHttpUrl(public_url)

    def _get_resource_url(self, path: str | None = None) -> AnyHttpUrl | None:
        return self._public_url

    def get_routes(self, mcp_path: str | None = None) -> list[Route]:
        self.set_mcp_path(mcp_path)
        return create_protected_resource_routes(
            resource_url=self._public_url,
            # A string on purpose: the metadata model keeps an empty path as
            # given (`url_preserve_empty_path`) only when it does the parsing.
            authorization_servers=[self._issuer_url],  # ty: ignore[invalid-argument-type]
            scopes_supported=None,
        )
