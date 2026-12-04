"""JWT bearer verification for the network transport (issue #392, item 4).

#394 gave the network transport a per-request principal, but only through
headers a proxy in front is trusted to set. That is sound behind an
authenticating proxy and nothing at all without one, so `--transport` has
required naming that trust boundary. This module is the other option: verify
the caller's own bearer token, so a deployment with no proxy in front is not
reduced to auth theater.

**Identity only.** #396 moved authorization to operator-owned grants — groups
and tenants are looked up by subject, never carried — so a verified token has
to establish exactly one thing: who is calling. Nothing here reads a scope, a
group, or a tenant out of a token, and a token that claims them gains nothing
by it. That is what keeps this small: the security question is "is this
subject who it says it is", not "what may it see".

**What is checked, and why each one matters.** All of these are refusals, not
warnings, for the reason the whole issue exists: a mis-scoped answer looks
exactly like a correct one.

- *Signature*, against the issuer's published keys.
- *Asymmetric algorithms only.* Accepting an HMAC algorithm alongside RSA is
  the classic JWKS forgery: an attacker signs a token with the public key as
  the HMAC secret, and a verifier that will take either accepts it. `none` is
  refused for the obvious reason.
- *Issuer*, exactly. A token from another issuer is another system's.
- *Audience*, exactly, and required. This is the confused-deputy defense the
  MCP authorization spec calls out: without it, a token a caller legitimately
  holds for *some other service* is a valid token here.
- *Expiry and not-before*, with a small leeway for clock skew.
- *A subject.* A verified token with no subject cannot be matched to a grant,
  and the caller would arrive as an unauthenticated request rather than a
  wrong one — but refusing here says why.

**HTTPS only for the key source.** Keys fetched over plaintext can be replaced
in transit, which makes every other check above decorative.

**Key fetches are bounded, because they sit on the unauthenticated path.** A
token naming a key id the cached JWKS does not have triggers a refetch — that
is how a routine key rotation works without a restart. It is also the one
network call an unauthenticated caller can provoke, before any rate limit
applies: a stream of syntactically valid tokens with fresh, invented key ids
would otherwise hit the issuer once per request and hold the server for each
fetch. So the refetch is taken at most once per `_JWKS_REFRESH_MIN_INTERVAL`,
concurrent misses coalesce onto that one fetch, the fetch itself has a short
timeout, and the whole decode runs in a worker thread rather than on the event
loop. The cost to a legitimate caller is a token signed with a key rotated in
*during* the interval after an attacker's probe — refused until the interval
lapses, never accepted wrongly.
"""
from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Any
from urllib.parse import urlparse

from ..optional_dependencies import import_optional_dependency

# RSA, ECDSA and RSA-PSS. Deliberately no HMAC family: a JWKS verifier that
# accepts one can be forged with the published public key as the shared
# secret, and `none` needs no explanation.
ALLOWED_ALGORITHMS = (
    "RS256",
    "RS384",
    "RS512",
    "ES256",
    "ES384",
    "ES512",
    "PS256",
    "PS384",
    "PS512",
)

# Clock skew tolerated on `exp`/`nbf`. Small on purpose: this widens the window
# in which a revoked-by-expiry token still works.
_LEEWAY_SECONDS = 30.0

# How long one JWKS fetch may hold a worker thread. PyJWT's default is 30s,
# which on the unauthenticated path is 30s of a worker per invented key id.
_JWKS_FETCH_TIMEOUT_SECONDS = 5.0
# Minimum spacing between refetches provoked by an unknown key id. A real
# rotation needs one; anything asking for more than one a minute is probing.
_JWKS_REFRESH_MIN_INTERVAL_SECONDS = 60.0


class TokenVerificationError(Exception):
    """The verifier could not be configured. Not raised per request."""


@dataclass(frozen=True)
class JwtVerifierConfig:
    """Everything the verifier needs, all of it required.

    No defaults anywhere. Each of these is a security boundary, and a default
    would be this module quietly choosing one — the failure mode being a
    server that verifies signatures beautifully against the wrong issuer.
    """

    issuer: str
    audience: str
    jwks_uri: str

    def __post_init__(self) -> None:
        for name in ("issuer", "audience", "jwks_uri"):
            if not str(getattr(self, name)).strip():
                raise TokenVerificationError(
                    f"JWT verification requires a non-empty {name}"
                )
        scheme = urlparse(self.jwks_uri).scheme.lower()
        if scheme != "https":
            raise TokenVerificationError(
                f"jwks_uri must be https, got {scheme or 'no scheme'!r}: keys "
                "fetched in plaintext can be replaced in transit, which makes "
                "verifying against them meaningless"
            )


class JwksTokenVerifier:
    """Verify bearer tokens against an issuer's published JWKS.

    Implements the MCP SDK's `TokenVerifier` protocol. Returns `None` for any
    token that does not verify — the SDK turns that into an unauthenticated
    response, and the service then refuses the call. Returning `None` rather
    than raising is the protocol's contract, and it also means a malformed
    token cannot produce a stack trace carrying its contents.
    """

    def __init__(self, config: JwtVerifierConfig) -> None:
        self._config = config
        jwt = import_optional_dependency(
            "jwt", extra="mcp", feature="MCP JWT token verification"
        )
        self._jwt = jwt
        # Caches the key set (PyJWT's default lifespan is five minutes). The
        # unknown-`kid` refetch that handles rotation is done by
        # `_signing_key` below, not by PyJWT, so that it can be bounded.
        self._keys = jwt.PyJWKClient(
            config.jwks_uri, timeout=_JWKS_FETCH_TIMEOUT_SECONDS
        )
        self._refresh_lock = Lock()
        self._last_refresh_at: float | None = None

    async def verify_token(self, token: str) -> Any:
        access_token = import_optional_dependency(
            "mcp.server.auth.provider",
            extra="mcp",
            feature="MCP JWT token verification",
        ).AccessToken
        # Off the event loop: signature checks are CPU and a cache miss is a
        # network fetch, and neither may stall every other caller's request.
        claims = await asyncio.to_thread(self._decode, token)
        if claims is None:
            return None
        subject = str(claims.get("sub") or "").strip()
        if not subject:
            # Verified but unusable: grants are keyed by subject, so this
            # caller could never be authorized. Refused here so the reason is
            # "no subject" rather than an anonymous-looking request.
            return None
        expires_at = whole_seconds(claims["exp"])
        if expires_at is None:
            # PyJWT coerces a numeric-string `exp` for its own check but leaves
            # the string in the claims; the SDK cannot carry it, so refuse.
            return None
        scopes = claims.get("scope")
        return access_token(
            token=token,
            client_id=str(claims.get("client_id") or subject),
            scopes=scopes.split() if isinstance(scopes, str) else [],
            # The SDK takes whole seconds; RFC 7519 allows a fractional `exp`
            # and PyJWT has already checked it, so floor it (ALE-881, MCP-09).
            expires_at=expires_at,
            subject=subject,
            claims=claims,
        )

    def _decode(self, token: str) -> dict[str, Any] | None:
        """Verified claims, or None. Never raises on caller-supplied input."""
        try:
            signing_key = self._signing_key(token)
            if signing_key is None:
                return None
            key = signing_key.key
            return dict(
                self._jwt.decode(
                    token,
                    key,
                    algorithms=list(ALLOWED_ALGORITHMS),
                    issuer=self._config.issuer,
                    audience=self._config.audience,
                    leeway=_LEEWAY_SECONDS,
                    options={
                        "require": ["exp", "iss", "aud", "sub"],
                        "verify_signature": True,
                        "verify_exp": True,
                        "verify_nbf": True,
                        "verify_iss": True,
                        "verify_aud": True,
                    },
                )
            )
        except Exception:
            # Every failure is the same answer to the caller. Distinguishing
            # "bad signature" from "wrong audience" in the response is a
            # probing oracle, and the exception text can carry token contents
            # into a log (AGENTS.md: sensitive exception text stays out of
            # logs and artifacts).
            return None

    def _signing_key(self, token: str) -> Any | None:
        """The published key this token names, or None.

        The same lookup PyJWT's `get_signing_key_from_jwt` performs, except
        that *every* fetch is rate-bounded and shared. PyJWT fetches not only
        on an unknown key id but whenever its own key-set cache is cold or past
        its lifespan, so the cache is read here without letting PyJWT fetch:
        a hit is answered locally, and a miss goes under the lock, where only
        the first per interval fetches and the rest are refused. The stamp is
        taken before the fetch so that a slow or failing issuer counts against
        the interval too, rather than inviting a retry storm while it is down
        (ALE-881, MCP-07: with the issuer down and the cache expired, fifty
        invented key ids used to cost fifty fetches).
        """
        kid = self._jwt.get_unverified_header(token).get("kid")
        key = _find_key(self._cached_key_set(), kid)
        if key is not None:
            return key
        with self._refresh_lock:
            now = monotonic()
            last = self._last_refresh_at
            if last is None or now - last >= _JWKS_REFRESH_MIN_INTERVAL_SECONDS:
                self._last_refresh_at = now
                key_set = self._keys.get_jwk_set(refresh=True)
            else:
                key_set = self._cached_key_set()
        return _find_key(key_set, kid)

    def _cached_key_set(self) -> Any | None:
        """PyJWT's cached key set, or None when cold or expired. Never fetches."""
        cache = self._keys.jwk_set_cache
        cached = None if cache is None else cache.get()
        if isinstance(cached, dict):
            # Some PyJWT releases cache the raw payload rather than a parsed set.
            return self._jwt.PyJWKSet.from_dict(cached)
        return cached


def is_finite_number(value: object) -> bool:
    """A JSON number, not a bool (an `int` subclass), NaN or infinity."""
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def whole_seconds(expiry: Any) -> int | None:
    """`exp` as the SDK's whole-second `expires_at`, or None if it is not a
    finite number. RFC 7519 allows a fractional NumericDate; flooring never
    extends a token's life (ALE-881, MCP-09)."""
    return math.floor(expiry) if is_finite_number(expiry) else None


def _find_key(key_set: Any | None, kid: object) -> Any | None:
    """The signing key named `kid` in `key_set`, matching PyJWT's own filter."""
    if key_set is None or not isinstance(kid, str):
        return None
    for key in key_set.keys:
        if key.key_id == kid and key.public_key_use in ("sig", None):
            return key
    return None
