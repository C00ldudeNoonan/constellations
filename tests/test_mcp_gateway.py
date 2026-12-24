"""The FastMCP Gateway entrypoint, `stel.mcp_server.gateway.create_server` (ALE-960).

The gateway imports a deploy repository's `server.py:create_server` and serves
what it returns; it cannot run `stel mcp serve` or pass it flags. So the tests
here load the entrypoint through FastMCP's own loader, the code path the
gateway runs, and talk to the result over HTTP in stateless mode, which the
gateway sets (`FASTMCP_STATELESS_HTTP`, ALE-734).

The service behind it is the wire tests' fixture service
(`tests/support_mcp_wire.py`), with grants: alice reads tenant `research`.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastmcp")

from starlette.testclient import TestClient

from stel.mcp_server.authorization import (
    GATEWAY_ACTOR_HEADER,
    GATEWAY_USER_HEADER,
    GatewayIdentityPrincipalResolver,
    serving_request,
)
from stel.mcp_server.service import ContextService
from tests import support_mcp_wire

ISSUER = "https://issuer.example"
PUBLIC_URL = "https://stel.example/mcp"
PROTOCOL_VERSION = "2025-06-18"

JWT = {
    "STEL_MCP_JWT_ISSUER": ISSUER,
    "STEL_MCP_JWT_AUDIENCE": PUBLIC_URL,
    "STEL_MCP_JWT_JWKS_URI": "https://issuer.example/jwks.json",
    "STEL_MCP_PUBLIC_URL": PUBLIC_URL,
}
GATEWAY_IDENTITY = {
    "STEL_MCP_TRUST_GATEWAY_IDENTITY": "true",
    "STEL_MCP_GRANTS_RELATION": "stel_grants",
}


# The service's warm-up and close, which the server owns, in order.
LIFECYCLE: list[str] = []


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """A clean `STEL_MCP_*` environment and the fixture service behind it."""
    from stel.env import ENV_VARS
    from stel.mcp_server.gateway import GATEWAY_ENV_VARS

    for name in (*ENV_VARS, *GATEWAY_ENV_VARS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(support_mcp_wire.AUTHORIZATION_ENV, "grants")
    monkeypatch.setenv("STEL_PROJECT_DIR", str(tmp_path))
    built: list[dict[str, Any]] = []

    def from_project(project_dir: Path, **kwargs: Any) -> ContextService:
        built.append({"project_dir": project_dir, **kwargs})
        service = support_mcp_wire._from_project(project_dir, **kwargs)
        monkeypatch.setattr(
            service, "warm_up", lambda: LIFECYCLE.append("warm_up")
        )
        monkeypatch.setattr(service, "close", lambda: LIFECYCLE.append("close"))
        return service

    monkeypatch.setattr(ContextService, "from_project", staticmethod(from_project))
    LIFECYCLE.clear()

    def configure(**values: str) -> list[dict[str, Any]]:
        for name, value in values.items():
            monkeypatch.setenv(name, value)
        return built

    return configure


def _load_like_the_gateway(tmp_path: Path) -> Any:
    """Load `server.py:create_server` with FastMCP's loader, as the gateway does."""
    from fastmcp.utilities.mcp_server_config.v1.sources.filesystem import (
        FileSystemSource,
    )

    server_file = tmp_path / "server.py"
    server_file.write_text(
        "from stel.mcp_server.gateway import create_server\n", encoding="utf-8"
    )
    source = FileSystemSource(path=f"{server_file}:create_server")
    return asyncio.run(source.load_server())


def _rpc(client: TestClient, method: str, params: dict[str, Any], **headers: str) -> Any:
    response = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
        headers={
            "accept": "application/json, text/event-stream",
            "content-type": "application/json",
            "mcp-protocol-version": PROTOCOL_VERSION,
            **headers,
        },
    )
    return response


def _serve(app: Any) -> TestClient:
    # Stateless and plain JSON: what the gateway runs, minus the SSE framing
    # that is not under test here.
    return TestClient(
        app.http_app(stateless_http=True, json_response=True),
        base_url="http://localhost",
    )


# ─── it loads where the gateway loads it ───────────────────────────────────


def test_the_gateway_loader_builds_stels_server(environment: Any, tmp_path: Path) -> None:
    """The deploy contract: FastMCP's loader finds the factory, calls it, and
    gets a FastMCP server -- the loader refuses anything else."""
    from fastmcp import FastMCP

    built = environment(**JWT)

    app = _load_like_the_gateway(tmp_path)

    assert isinstance(app, FastMCP)
    assert app.name == "stel"
    assert built[0]["project_dir"] == tmp_path
    assert built[0]["principal_resolver"].__class__.__name__ == (
        "AccessTokenPrincipalResolver"
    )


def test_the_service_is_warmed_at_startup_and_closed_at_shutdown(
    environment: Any, tmp_path: Path
) -> None:
    """Credentials fail the deploy at boot, not the first caller (#365)."""
    from stel.mcp_server.gateway import create_server

    environment(**GATEWAY_IDENTITY)
    app = create_server()
    assert LIFECYCLE == []

    with _serve(app):
        assert LIFECYCLE == ["warm_up"]

    assert LIFECYCLE == ["warm_up", "close"]


# ─── no identity, no server ────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("values", "warned"),
    [(GATEWAY_IDENTITY, True), (JWT, False)],
    ids=["gateway-identity", "tokens"],
)
def test_trusting_the_gateways_identity_is_warned_about_at_every_start(
    environment: Any,
    caplog: pytest.LogCaptureFixture,
    values: dict[str, str],
    warned: bool,
) -> None:
    """The mode is safe only while a gateway setting stel cannot see is on, so
    the server says so (ADR-0088, issue #1074). Verifying tokens needs no such
    condition, and a warning there would teach operators to ignore this one."""
    from stel.mcp_server.gateway import create_server

    environment(**values)
    with caplog.at_level("WARNING", logger="stel.mcp_server.gateway"):
        create_server()
    messages = [r.getMessage() for r in caplog.records if r.name == "stel.mcp_server.gateway"]
    assert len(messages) == (1 if warned else 0)
    if warned:
        assert "Keep the gateway's Authentication on" in messages[0]


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({}, "none is configured"),
        ({"STEL_MCP_TRUST_GATEWAY_IDENTITY": "true"}, "needs STEL_MCP_GRANTS_RELATION"),
        ({**GATEWAY_IDENTITY, **JWT}, "Choose one identity source"),
        ({"STEL_MCP_JWT_ISSUER": ISSUER}, "missing --jwt-audience, --jwt-jwks-uri"),
        ({**JWT, "STEL_MCP_PUBLIC_URL": ""}, "needs --public-url"),
        ({**GATEWAY_IDENTITY, "STEL_MCP_ENFORCE_WAREHOUSE_IDENTITY": "ture"}, "got 'ture'"),
        ({**JWT, "STEL_MCP_MAX_CONCURRENCY": "0"}, "max_concurrency"),
    ],
    ids=[
        "nothing",
        "gateway-identity-without-grants",
        "gateway-identity-and-tokens",
        "partial-jwt",
        "jwt-without-public-url",
        "misspelt-switch",
        "out-of-range-limit",
    ],
)
def test_a_wrong_configuration_refuses_to_build(
    environment: Any, values: dict[str, str], message: str
) -> None:
    """Each is a deployment that is not the one the operator meant, and the
    gateway reports a factory that raises as a failed deploy. A misspelt switch
    is refused rather than read as off: these switches turn enforcement on."""
    from stel.mcp_server.gateway import create_server

    built = environment(**values)

    with pytest.raises(ValueError, match=message):
        create_server()

    assert built == [], "the service was built before the refusal"


def test_proxy_headers_are_not_an_identity_source_on_the_gateway(
    environment: Any,
) -> None:
    """The gateway neither sets nor overwrites `X-Stel-*`, so the CLI's
    `--trust-proxy-principal-headers` has no counterpart here."""
    from stel.mcp_server.gateway import GATEWAY_ENV_VARS

    assert not [name for name in GATEWAY_ENV_VARS if "PROXY" in name]


# ─── the grant TTL: one rule at both doors ─────────────────────────────────

BAD_GRANT_TTLS = ["inf", "-inf", "nan", "0", "-5", "0.5", "3601", "sixty", "1e400"]


@pytest.mark.parametrize("value", BAD_GRANT_TTLS)
def test_the_cli_and_the_gateway_refuse_the_same_grant_ttl_with_the_same_words(
    environment: Any, value: str
) -> None:
    """Issue #1002 (ALE-1063): the gateway read `STEL_MCP_GRANT_TTL_SECONDS`
    with a bare `float()`, so `inf` kept a revoked grant applying until a
    restart, `nan` meant no cache entry ever expired, and `0` became the
    60-second default where `--grant-ttl-seconds 0` was refused. The CLI's
    `FloatRange(min=1)` let `inf` and `nan` through too. Both doors now refuse
    each of these before building anything, with one message that differs only
    in the name of the setting."""
    from click.testing import CliRunner

    from stel.cli import cli
    from stel.mcp_server.gateway import create_server

    built = environment(**GATEWAY_IDENTITY, STEL_MCP_GRANT_TTL_SECONDS=value)
    with pytest.raises(ValueError) as refused:
        create_server()
    assert built == [], "the service was built before the refusal"

    result = CliRunner().invoke(
        cli, ["mcp", "serve", "--grant-ttl-seconds", value], catch_exceptions=False
    )
    assert result.exit_code == 2, result.output
    assert built == [], "the CLI built the service before the refusal"

    gateway_message = str(refused.value)
    assert gateway_message.startswith("STEL_MCP_GRANT_TTL_SECONDS must be ")
    assert f"got {value!r}" in gateway_message
    cli_message = " ".join(result.output.split())
    expected = gateway_message.replace(
        "STEL_MCP_GRANT_TTL_SECONDS", "--grant-ttl-seconds"
    )
    assert expected in cli_message


@pytest.mark.parametrize(("value", "seconds"), [("1", 1.0), ("30", 30.0), ("3600", 3600.0)])
def test_a_grant_ttl_in_range_reaches_the_service_as_written(
    environment: Any, value: str, seconds: float
) -> None:
    """The gateway passes the operator's TTL through unchanged, the bounds
    inclusive (#1002); before, a falsy value was replaced by the default."""
    from stel.mcp_server.gateway import create_server

    built = environment(**GATEWAY_IDENTITY, STEL_MCP_GRANT_TTL_SECONDS=value)
    create_server()

    assert built[0]["grant_ttl_seconds"] == seconds


def test_an_unset_grant_ttl_is_the_default(environment: Any) -> None:
    from stel.mcp_server.gateway import create_server
    from stel.mcp_server.grants import DEFAULT_GRANT_TTL_SECONDS

    built = environment(**GATEWAY_IDENTITY)
    create_server()

    assert built[0]["grant_ttl_seconds"] == DEFAULT_GRANT_TTL_SECONDS


# ─── browser sign-in: refused at every door ───────────────────────────────

DOORS = ["gateway", "cli-stdio", "cli-network"]


@pytest.mark.parametrize("door", DOORS)
def test_every_door_refuses_a_browser_sign_in_before_the_service_is_built(
    environment: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, door: str
) -> None:
    """Issue #1023 (ALE-1069): `stel mcp serve` refused interactive auth
    (Snowflake `externalbrowser`, #365), but the gateway's `create_server` did
    not, so a gateway-hosted server would have tried to open a browser on the
    host. The refusal now lives in the serving code both doors go through, and
    must be in force by the time the service -- whose warm-up opens the
    warehouse -- is built."""
    from click.testing import CliRunner

    from stel.cli import cli
    from stel.interactive_auth import interactive_auth_refused
    from stel.mcp_server.gateway import create_server

    built_while_refused: list[bool] = []
    build = ContextService.from_project

    def from_project(project_dir: Path, **kwargs: Any) -> ContextService:
        built_while_refused.append(interactive_auth_refused())
        return build(project_dir, **kwargs)

    monkeypatch.setattr(ContextService, "from_project", staticmethod(from_project))
    # The CLI would go on to run the transport; building is what is under test.
    monkeypatch.setattr("stel.mcp_server.server._run", lambda *_a, **_k: None)
    assert not interactive_auth_refused()

    if door == "gateway":
        environment(**GATEWAY_IDENTITY)
        create_server()
    else:
        environment()
        network = [] if door == "cli-stdio" else [
            "--transport", "streamable-http",
            "--jwt-issuer", JWT["STEL_MCP_JWT_ISSUER"],
            "--jwt-audience", JWT["STEL_MCP_JWT_AUDIENCE"],
            "--jwt-jwks-uri", JWT["STEL_MCP_JWT_JWKS_URI"],
            "--public-url", JWT["STEL_MCP_PUBLIC_URL"],
        ]  # fmt: skip
        result = CliRunner().invoke(
            cli,
            ["--project-dir", str(tmp_path), "mcp", "serve", *network],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output

    assert built_while_refused == [True]


# ─── the gateway's identity ────────────────────────────────────────────────


def test_a_signed_in_caller_reads_their_grants(environment: Any) -> None:
    """End to end: the gateway's header names the subject, and the grants
    relation -- not anything the request carries -- decides what it reads."""
    from stel.mcp_server.gateway import create_server

    environment(**GATEWAY_IDENTITY)

    with _serve(create_server()) as client:
        alice = _rpc(
            client,
            "tools/call",
            {"name": "list_context_models", "arguments": {}},
            **{GATEWAY_USER_HEADER: "alice"},
        )
        nobody = _rpc(
            client,
            "tools/call",
            {"name": "list_context_models", "arguments": {}},
            **{GATEWAY_USER_HEADER: "mallory"},
        )

    assert alice.status_code == 200, alice.text
    assert alice.json()["result"]["structuredContent"]["models"]
    # Signed in, with no grants: identified, and authorized for nothing.
    stranger = nobody.json()["result"]["structuredContent"]
    assert stranger["models"] == []
    assert stranger["error"] is None


def test_the_gateways_health_probe_needs_no_identity(environment: Any) -> None:
    """The gateway probes a deployed server with identity-less `initialize`
    calls and stops routing to one that refuses them (astrolabe, ALE-834).
    stel resolves identity per tool call, so the handshake and discovery are
    open and every tool call is not."""
    from stel.mcp_server.gateway import create_server

    environment(**GATEWAY_IDENTITY)

    with _serve(create_server()) as client:
        handshake = _rpc(
            client,
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "probe", "version": "0"},
            },
        )
        listing = _rpc(client, "tools/list", {})
        call = _rpc(client, "tools/call", {"name": "list_context_models", "arguments": {}})

    assert handshake.status_code == 200, handshake.text
    assert handshake.json()["result"]["serverInfo"]["name"] == "stel"
    assert listing.status_code == 200, listing.text
    assert listing.json()["result"]["tools"]
    refused = call.json()["result"]["structuredContent"]
    assert refused["models"] == []
    assert refused["error"]["code"] == "missing_principal"


class _Request:
    def __init__(self, headers: list[tuple[str, str]]) -> None:
        from starlette.datastructures import Headers

        self.headers = Headers(raw=[(k.encode(), v.encode()) for k, v in headers])


class _RequestContext:
    def __init__(self, headers: list[tuple[str, str]]) -> None:
        self.request = _Request(headers)


@pytest.mark.parametrize(
    ("headers", "subject"),
    [
        ([(GATEWAY_USER_HEADER, "alice@example.com")], "alice@example.com"),
        (
            [
                (GATEWAY_USER_HEADER, "alice@example.com"),
                (GATEWAY_ACTOR_HEADER, "alice@example.com"),
            ],
            "alice@example.com",
        ),
        ([], None),
        ([(GATEWAY_USER_HEADER, "  ")], None),
        (
            [(GATEWAY_USER_HEADER, "alice@example.com"), (GATEWAY_USER_HEADER, "bob@x")],
            None,
        ),
        (
            [
                (GATEWAY_USER_HEADER, "alice@example.com"),
                (GATEWAY_ACTOR_HEADER, "bob@example.com"),
            ],
            None,
        ),
    ],
    ids=["user", "actor-is-user", "absent", "blank", "repeated", "actor-differs"],
)
def test_the_gateway_identity_fails_closed(
    headers: list[tuple[str, str]], subject: str | None
) -> None:
    """Only one unambiguous caller resolves. Two user values, or an actor who
    is someone else, cannot be settled without guessing whose grants apply."""
    with serving_request(_RequestContext(headers)):
        principal = GatewayIdentityPrincipalResolver().resolve()

    assert (principal and principal.subject_id) == subject
    if principal is not None:
        # The subject only: tenant and groups come from grants (#396).
        assert principal.tenant_id is None
        assert principal.access_groups == ()


def test_outside_a_request_there_is_no_gateway_identity() -> None:
    assert GatewayIdentityPrincipalResolver().resolve() is None


# ─── stel's own token verification ─────────────────────────────────────────


def test_with_token_verification_a_call_without_a_token_is_challenged(
    environment: Any,
) -> None:
    """The gateway's own authentication is off in this mode, so stel issues the
    challenge and publishes the metadata a client follows to the issuer."""
    from stel.mcp_server.gateway import create_server

    environment(**JWT)

    with _serve(create_server()) as client:
        challenged = _rpc(client, "tools/list", {})
        metadata = client.get("/.well-known/oauth-protected-resource/mcp")

    assert challenged.status_code == 401
    assert "resource_metadata=" in challenged.headers["www-authenticate"]
    assert json.loads(metadata.text)["authorization_servers"] == [ISSUER]
