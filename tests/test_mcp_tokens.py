"""JWT bearer verification for the network transport (issue #392, item 4).

The failure mode this whole issue exists for is silent: a request served under
the wrong identity produces a correct-looking answer out of someone else's
corpus. So these assert refusals, not happy paths — a verifier that accepts
something it should not is indistinguishable from a working one until an
auditor asks.

Tokens are signed with a real RSA key and verified through the real PyJWT
path. A fake verifier would only prove the wiring, and the wiring is not the
part that is dangerous.
"""
from __future__ import annotations

import io
import json
import threading
import time
import urllib.request
from typing import Any
from urllib.error import URLError

import pytest

from stel.mcp_server import tokens as tokens_module
from stel.mcp_server.tokens import (
    ALLOWED_ALGORITHMS,
    JwksTokenVerifier,
    JwtVerifierConfig,
    TokenVerificationError,
)

ISSUER = "https://issuer.example"
AUDIENCE = "https://stel.example/mcp"
JWKS_URI = "https://issuer.example/.well-known/jwks.json"


@pytest.fixture(scope="module")
def rsa_key() -> Any:
    from cryptography.hazmat.primitives.asymmetric import rsa

    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _config(**overrides: Any) -> JwtVerifierConfig:
    return JwtVerifierConfig(
        **{"issuer": ISSUER, "audience": AUDIENCE, "jwks_uri": JWKS_URI, **overrides}
    )


PUBLISHED_KID = "k1"


def _jwk(rsa_key: Any, kid: str) -> dict[str, Any]:
    """One entry of the issuer's JWKS document."""
    from jwt.algorithms import RSAAlgorithm

    entry = json.loads(RSAAlgorithm.to_jwk(rsa_key.public_key()))
    return {**entry, "kid": kid, "use": "sig"}


class _Issuer:
    """The issuer's JWKS endpoint, stubbed at the HTTP boundary.

    PyJWT's own client runs: its key-set cache, its expiry and its decision to
    fetch are all real, so a test can only count the fetches that really would
    have gone to the network. `keys=None` is an issuer that is down.
    """

    def __init__(self, keys: list[dict[str, Any]] | None) -> None:
        self.keys = keys
        self.fetches = 0

    def open(self, *_args: Any, **_kwargs: Any) -> Any:
        self.fetches += 1
        if self.keys is None:
            raise URLError("issuer unreachable")
        return io.BytesIO(json.dumps({"keys": self.keys}).encode("utf-8"))


def _issuer(
    monkeypatch: pytest.MonkeyPatch, keys: list[dict[str, Any]] | None
) -> _Issuer:
    issuer = _Issuer(keys)
    monkeypatch.setattr(
        urllib.request.OpenerDirector,
        "open",
        lambda _self, *args, **kwargs: issuer.open(*args, **kwargs),
    )
    return issuer


def _verifier(rsa_key: Any, monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> Any:
    """A verifier whose published key set is `rsa_key`'s public half.

    Only the HTTP fetch is stubbed, so the key cache and lookup by key id run
    for real, as do the signature, issuer, audience, expiry and algorithm
    checks.
    """
    _issuer(monkeypatch, [_jwk(rsa_key, PUBLISHED_KID)])
    return JwksTokenVerifier(_config(**overrides))


def _token(
    rsa_key: Any,
    *,
    algorithm: str = "RS256",
    kid: str | None = PUBLISHED_KID,
    **claims: Any,
) -> str:
    import jwt

    payload = {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "sub": "svc-analytics",
        "exp": int(time.time()) + 300,
        **claims,
    }
    key: Any = rsa_key if algorithm.startswith(("RS", "ES", "PS")) else "secret"
    headers = {"kid": kid} if kid is not None else None
    return jwt.encode(payload, key, algorithm=algorithm, headers=headers)


async def _verify(verifier: Any, token: str) -> Any:
    return await verifier.verify_token(token)


# ─── configuration is a security boundary, so it has no defaults ────────────


def test_plaintext_jwks_is_refused() -> None:
    """Keys fetched over http can be replaced in transit, which makes every
    other check decorative."""
    with pytest.raises(TokenVerificationError, match="https"):
        _config(jwks_uri="http://issuer.example/jwks.json")


@pytest.mark.parametrize("field", ["issuer", "audience", "jwks_uri"])
def test_every_field_is_required(field: str) -> None:
    with pytest.raises(TokenVerificationError, match=field):
        _config(**{field: "   "})


def test_no_symmetric_algorithm_is_accepted() -> None:
    """The classic JWKS forgery: sign with the published public key as an HMAC
    secret. A verifier that accepts both families takes it."""
    assert not [name for name in ALLOWED_ALGORITHMS if name.startswith("HS")]
    assert "none" not in ALLOWED_ALGORITHMS


# ─── what the verifier refuses ─────────────────────────────────────────────


@pytest.mark.anyio
async def test_a_valid_token_yields_its_subject(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    verifier = _verifier(rsa_key, monkeypatch)
    token = await _verify(verifier, _token(rsa_key))
    assert token is not None
    assert token.subject == "svc-analytics"


@pytest.mark.anyio
async def test_a_token_for_another_audience_is_refused(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The confused-deputy case the MCP authorization spec calls out: a token
    the caller legitimately holds, for a different service."""
    verifier = _verifier(rsa_key, monkeypatch)
    assert await _verify(verifier, _token(rsa_key, aud="https://other.example")) is None


@pytest.mark.anyio
async def test_a_token_from_another_issuer_is_refused(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    verifier = _verifier(rsa_key, monkeypatch)
    assert await _verify(verifier, _token(rsa_key, iss="https://evil.example")) is None


@pytest.mark.anyio
async def test_an_expired_token_is_refused(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    verifier = _verifier(rsa_key, monkeypatch)
    stale = _token(rsa_key, exp=int(time.time()) - 3600)
    assert await _verify(verifier, stale) is None


@pytest.mark.anyio
async def test_a_token_signed_by_someone_else_is_refused(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cryptography.hazmat.primitives.asymmetric import rsa

    attacker = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    verifier = _verifier(rsa_key, monkeypatch)
    assert await _verify(verifier, _token(attacker)) is None


@pytest.mark.anyio
async def test_a_token_without_a_subject_is_refused(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Grants are keyed by subject, so a subjectless token could never be
    authorized — refused here so the reason is stated rather than arriving as
    an anonymous-looking request."""
    verifier = _verifier(rsa_key, monkeypatch)
    assert await _verify(verifier, _token(rsa_key, sub="")) is None


@pytest.mark.anyio
async def test_garbage_is_refused_without_raising(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Caller-supplied input must never raise out of the verifier: the message
    would distinguish failure reasons (a probing oracle) and could carry token
    contents into a log."""
    verifier = _verifier(rsa_key, monkeypatch)
    for bad in ("", "not-a-jwt", "a.b.c", "Bearer x"):
        assert await _verify(verifier, bad) is None


# ─── the token carries identity, never authorization ───────────────────────


@pytest.mark.anyio
async def test_claimed_groups_and_tenant_are_not_carried_into_the_principal(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#396 made grants the authorization source: groups and tenants are looked
    up by subject, never carried. A token asserting them must gain nothing —
    otherwise a legitimately-issued token becomes a privilege escalation."""
    from stel.mcp_server.authorization import AccessTokenPrincipalResolver

    verifier = _verifier(rsa_key, monkeypatch)
    token = await _verify(
        verifier,
        _token(
            rsa_key,
            tenant_id="someone-elses-tenant",
            access_groups=["admin"],
            groups=["admin"],
        ),
    )
    assert token is not None

    monkeypatch.setattr(
        "stel.mcp_server.authorization._verified_access_token", lambda: token
    )
    principal = AccessTokenPrincipalResolver().resolve()

    assert principal is not None
    assert principal.subject_id == "svc-analytics"
    assert principal.tenant_id is None
    assert principal.access_groups == ()
    assert not principal.policy_claims


def test_no_verified_token_resolves_to_no_principal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outside a request, or with nothing verified, the service must see an
    unauthenticated call rather than a partially-built principal."""
    from stel.mcp_server.authorization import AccessTokenPrincipalResolver

    monkeypatch.setattr(
        "stel.mcp_server.authorization._verified_access_token", lambda: None
    )
    assert AccessTokenPrincipalResolver().resolve() is None


# ─── key fetches are bounded, because they sit on the unauthenticated path ──


@pytest.mark.anyio
async def test_a_warm_cache_serves_every_valid_token_with_one_fetch(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    issuer = _issuer(monkeypatch, [_jwk(rsa_key, PUBLISHED_KID)])
    verifier = JwksTokenVerifier(_config())

    for _ in range(5):
        assert await _verify(verifier, _token(rsa_key)) is not None
    assert issuer.fetches == 1


@pytest.mark.anyio
async def test_unknown_key_ids_refresh_the_jwks_at_most_once_per_interval(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The attack: syntactically valid tokens with invented key ids, each of
    which would otherwise cost the issuer a fetch and this server a blocked
    worker — before any rate limit applies. Five probes, one fetch."""
    issuer = _issuer(monkeypatch, [_jwk(rsa_key, PUBLISHED_KID)])
    verifier = JwksTokenVerifier(_config())
    clock = {"now": 1000.0}
    monkeypatch.setattr(tokens_module, "monotonic", lambda: clock["now"])

    for i in range(5):
        assert await _verify(verifier, _token(rsa_key, kid=f"probe-{i}")) is None
    assert issuer.fetches == 1

    clock["now"] += tokens_module._JWKS_REFRESH_MIN_INTERVAL_SECONDS + 1
    assert await _verify(verifier, _token(rsa_key, kid="probe-later")) is None
    assert issuer.fetches == 2, "the interval lapsing permits exactly one more"


@pytest.mark.anyio
async def test_a_rotated_key_is_found_by_the_one_refresh(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The legitimate case the refetch exists for: the issuer rotated, the
    cached set is stale, and the token still verifies without a restart."""
    issuer = _issuer(monkeypatch, [_jwk(rsa_key, PUBLISHED_KID)])
    verifier = JwksTokenVerifier(_config())
    clock = {"now": 1000.0}
    monkeypatch.setattr(tokens_module, "monotonic", lambda: clock["now"])
    assert await _verify(verifier, _token(rsa_key)) is not None

    issuer.keys = [_jwk(rsa_key, "rotated")]
    clock["now"] += tokens_module._JWKS_REFRESH_MIN_INTERVAL_SECONDS + 1
    token = await _verify(verifier, _token(rsa_key, kid="rotated"))
    assert token is not None and token.subject == "svc-analytics"
    assert issuer.fetches == 2


@pytest.mark.anyio
@pytest.mark.parametrize("cache_state", ["cold", "expired"])
async def test_a_failing_issuer_is_fetched_at_most_once_per_interval(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch, cache_state: str
) -> None:
    """ALE-881, MCP-07. PyJWT fetches on its own whenever its key-set cache is
    empty or past its lifespan, and the verifier used to ask it for the cached
    keys before taking the bounded path, so with the issuer down fifty invented
    key ids cost fifty fetches (each holding a worker for the fetch timeout).
    The real PyJWT client runs here; only the HTTP call is stubbed."""
    issuer = _issuer(monkeypatch, [_jwk(rsa_key, PUBLISHED_KID)])
    verifier = JwksTokenVerifier(_config())
    clock = {"now": 1000.0}
    monkeypatch.setattr(tokens_module, "monotonic", lambda: clock["now"])
    if cache_state == "expired":
        assert await _verify(verifier, _token(rsa_key)) is not None
        cache = verifier._keys.jwk_set_cache
        cache.lifespan = 0.0
        time.sleep(0.01)
        clock["now"] += tokens_module._JWKS_REFRESH_MIN_INTERVAL_SECONDS + 1
    issuer.keys = None
    fetches_before = issuer.fetches

    for i in range(50):
        assert await _verify(verifier, _token(rsa_key, kid=f"probe-{i}")) is None
    assert issuer.fetches - fetches_before == 1


@pytest.mark.anyio
async def test_verification_runs_off_the_event_loop(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A signature check is CPU and a cache miss is a network fetch; neither
    may run on the loop thread, where it would stall every other request."""
    seen: list[int] = []
    issuer = _issuer(monkeypatch, [_jwk(rsa_key, PUBLISHED_KID)])
    original = issuer.open

    def recording_open(*args: Any, **kwargs: Any) -> Any:
        seen.append(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(issuer, "open", recording_open)
    verifier = JwksTokenVerifier(_config())
    assert await _verify(verifier, _token(rsa_key)) is not None
    assert seen and all(ident != threading.get_ident() for ident in seen)


@pytest.mark.anyio
async def test_a_fractional_exp_yields_a_token_not_an_exception(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ALE-881, MCP-09. RFC 7519 allows a fractional `exp`; the SDK's
    `AccessToken.expires_at` is whole seconds and used to raise a Pydantic
    ValidationError out of the verifier."""
    verifier = _verifier(rsa_key, monkeypatch)
    exp = int(time.time()) + 300
    token = await _verify(verifier, _token(rsa_key, exp=exp + 0.75))
    assert token is not None
    assert token.expires_at == exp


# ─── the transport refuses a half-configured identity plane ────────────────


def test_a_token_resolver_without_a_verifier_is_refused() -> None:
    """Nothing would verify anything; every call would arrive unauthenticated.
    Noisy rather than dangerous, but it is not the deployment the operator
    configured, so it must not start."""
    from stel.mcp_server.authorization import AccessTokenPrincipalResolver
    from stel.mcp_server.server import _reject_unverified_token_identity

    with pytest.raises(ValueError, match="no token verifier"):
        _reject_unverified_token_identity(AccessTokenPrincipalResolver(), None)


def test_a_verifier_with_a_header_resolver_is_refused() -> None:
    """The dangerous shape: tokens are checked and then ignored, because the
    headers decide. The operator believes tokens gate access; they do not."""
    from stel.mcp_server.authorization import TrustedHeaderPrincipalResolver
    from stel.mcp_server.server import _reject_unverified_token_identity

    with pytest.raises(ValueError, match="checked and then ignored"):
        _reject_unverified_token_identity(TrustedHeaderPrincipalResolver(), object())


def test_a_matched_verifier_and_resolver_pass() -> None:
    from stel.mcp_server.authorization import AccessTokenPrincipalResolver
    from stel.mcp_server.server import _reject_unverified_token_identity

    _reject_unverified_token_identity(AccessTokenPrincipalResolver(), object())


def test_stdio_stays_untouched_by_the_guard() -> None:
    """The guard only ever runs on the network path; the stdio default
    resolves from the environment and has no verifier, which is correct."""
    from stel.mcp_server.authorization import EnvironmentPrincipalResolver
    from stel.mcp_server.server import _reject_unverified_token_identity

    _reject_unverified_token_identity(EnvironmentPrincipalResolver(), None)


# ─── the CLI names every refusal ───────────────────────────────────────────


def _serve(args: list[str], tmp_path: Any) -> Any:
    from click.testing import CliRunner

    from stel.cli import cli

    (tmp_path / "stel_project.yml").write_text(
        "name: p\nversion: '0.1.0'\n", encoding="utf-8"
    )
    return CliRunner().invoke(
        cli, ["--project-dir", str(tmp_path), "mcp", "serve", *args]
    )


def test_cli_refuses_a_partial_jwt_configuration(tmp_path: Any) -> None:
    result = _serve(
        ["--transport", "streamable-http", "--jwt-issuer", ISSUER], tmp_path
    )
    assert result.exit_code != 0
    assert "--jwt-audience" in result.output
    assert "--jwt-jwks-uri" in result.output
    assert "none of them gets a default" in result.output


def test_cli_refuses_both_identity_sources_at_once(tmp_path: Any) -> None:
    """Enabling both means the headers decide and the token checking is
    decoration — the exact shape the server-side guard exists to catch, caught
    one layer earlier with a message that says which one to drop."""
    result = _serve(
        [
            "--transport", "streamable-http",
            "--trust-proxy-principal-headers",
            "--jwt-issuer", ISSUER,
            "--jwt-audience", AUDIENCE,
            "--jwt-jwks-uri", JWKS_URI,
        ],
        tmp_path,
    )
    assert result.exit_code != 0
    assert "Choose one identity source" in result.output


def test_cli_still_refuses_a_network_transport_with_no_identity(tmp_path: Any) -> None:
    """The #394 refusal survives, and now names both ways out."""
    result = _serve(["--transport", "streamable-http"], tmp_path)
    assert result.exit_code != 0
    assert "--jwt-issuer" in result.output
    assert "--trust-proxy-principal-headers" in result.output


def test_cli_refuses_jwt_flags_on_stdio(tmp_path: Any) -> None:
    """Accepted-and-ignored would look like authentication from the outside;
    the proxy flag is already refused on stdio for the same reason."""
    result = _serve(["--jwt-issuer", ISSUER], tmp_path)
    assert result.exit_code != 0
    assert "network transport" in result.output
    assert "verify nothing" in result.output


def test_cli_refuses_a_plaintext_jwks_uri(tmp_path: Any) -> None:
    result = _serve(
        [
            "--transport", "streamable-http",
            "--public-url", "https://stel.example/mcp",
            "--jwt-issuer", ISSUER,
            "--jwt-audience", AUDIENCE,
            "--jwt-jwks-uri", "http://issuer.example/jwks.json",
        ],
        tmp_path,
    )
    assert result.exit_code != 0
    assert "https" in result.output


@pytest.mark.anyio
async def test_a_numeric_string_exp_is_refused_not_raised(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PyJWT coerces a numeric-string `exp` for its own check and leaves the
    string in the claims; flooring it raised TypeError out of the verifier."""
    verifier = _verifier(rsa_key, monkeypatch)
    exp = str(int(time.time()) + 300)
    assert await _verify(verifier, _token(rsa_key, exp=exp)) is None


@pytest.mark.anyio
async def test_a_cache_that_holds_the_raw_payload_still_serves_keys(
    rsa_key: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Some PyJWT releases cache the raw JWKS dict, not a parsed key set
    (Codex review, #897); the verifier must read either without fetching."""
    issuer = _issuer(monkeypatch, [_jwk(rsa_key, PUBLISHED_KID)])
    verifier = JwksTokenVerifier(_config())
    payload = {"keys": [_jwk(rsa_key, PUBLISHED_KID)]}
    monkeypatch.setattr(verifier._keys.jwk_set_cache, "get", lambda: payload)

    assert await _verify(verifier, _token(rsa_key)) is not None
    assert issuer.fetches == 0
