"""The federation seam: `mcp-upstream`, its client and the merged catalog.

Issue #1016 (ALE-1149), as ADR-0082 records it. The client is tested against
real loopback servers, because what it guards against -- redirects, statuses,
unbounded bodies, what the libraries log -- is the SDK's and the HTTP client's
own behavior, which a stubbed transport would not have.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastmcp")

from mcp import Client

from stel.config.loader import load_project
from stel.config.profile import McpUpstreamConfig, TargetConfig
from stel.hashing import canonical_fingerprint
from stel.mcp_server import upstream_http
from stel.mcp_server.authorization import TrustedHeaderPrincipalResolver
from stel.mcp_server.contracts import (
    GetContextLineageRequest,
    GetDocumentRequest,
    GetEntityNeighborsRequest,
    LineageReferenceType,
    ListContextModelsRequest,
    ListContextModelsResponse,
    MCPErrorCode,
    SearchContextRequest,
    ToolError,
)
from stel.mcp_server.server import create_mcp_server, network_service, serve_stdio
from stel.mcp_server.service import ContextServerSettings, ContextService
from stel.mcp_server.upstream import (
    MAX_GROUP_MESSAGE_CHARS,
    HttpGroupContext,
    UpstreamFailure,
)
from stel.profile import ProfileError, ResolvedProfile, resolve_profile
from tests.support_group_context import (
    CHUNK_ALLOWED_1,
    CONTEXT_ALLOWED_1,
    DOC_ALLOWED,
    GROUP_TOKEN,
    VERSION_ALLOWED,
    FakeGroupContext,
    ScriptedServer,
    group_model,
    group_server,
    personal_service,
    rpc_result,
    send_body,
    send_json,
    tool_result,
)
from tests.support_mcp_client import in_process
from tests.support_mcp_wire import FakeRepository, _fixture_rows

TOKEN_ENV = "DISTINCTIVE_GROUP_TOKEN_NAME"
# Text only a server's reply or a native exception would carry.
SENTINEL = "distinctive-upstream-body-text"

# ─── the profile block ─────────────────────────────────────────────────────


def _profile(tmp_path: Path, block: str) -> ResolvedProfile:
    (tmp_path / "stel_project.yml").write_text(
        "name: p\nversion: '0.1.0'\nprofile: p\n", encoding="utf-8"
    )
    (tmp_path / "profiles.yml").write_text(
        "p:\n  target: dev\n  outputs:\n    dev:\n"
        "      warehouse: {type: duckdb, path: ./w.duckdb}\n"
        f"      mcp-upstream: {block}\n",
        encoding="utf-8",
    )
    project, _, _ = load_project(tmp_path)
    return resolve_profile(project, tmp_path)


@pytest.mark.parametrize(
    "url",
    [
        "https://context.example.com/mcp",
        "http://localhost:8000/mcp",
        "http://127.0.0.1:8000/mcp",
        "http://[::1]:8000/mcp",
    ],
)
def test_a_target_may_name_one_upstream(tmp_path: Path, url: str) -> None:
    resolved = _profile(tmp_path, f'{{url: "{url}", token_env: {TOKEN_ENV}}}')

    assert resolved.mcp_upstream is not None
    assert resolved.mcp_upstream.url == url
    assert resolved.mcp_upstream.timeout_seconds == 10


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ('url: "http://context.example.com/mcp"', "url must be https"),
        # Hosts that only look like loopback.
        ('url: "http://127.0.0.1.example.com/mcp"', "url must be https"),
        ('url: "https://hunter2:hunter2@example.com/mcp"', "user information"),
        ('url: "https://example.com/mcp?key=hunter2"', "query or fragment"),
        ('url: "https://example.com/mcp#hunter2"', "query or fragment"),
        ('url: "https://example.com\\\\@hunter2/mcp"', "backslashes"),
        ('url: "https:///hunter2"', "valid https URL"),
        ('url: "https://example.com/mcp", timeout_seconds: 0', "greater than 0"),
        ('url: "https://example.com/mcp", timeout_seconds: 61', "less than or equal to 60"),
        ('url: "https://example.com/mcp", timeout_seconds: .nan', "finite"),
        ('url: "https://example.com/mcp", retries: 3', "retries"),
    ],
)
def test_a_malformed_block_is_refused_when_the_profile_loads(
    tmp_path: Path, fields: str, reason: str
) -> None:
    with pytest.raises(ProfileError) as raised:
        _profile(tmp_path, f"{{{fields}, token_env: {TOKEN_ENV}}}")

    assert reason in str(raised.value)
    assert "hunter2" not in str(raised.value)
    assert TOKEN_ENV not in str(raised.value)


def test_a_token_is_named_never_interpolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`env_var()` here would put the token itself where its name belongs."""
    monkeypatch.setenv(TOKEN_ENV, GROUP_TOKEN)

    with pytest.raises(ProfileError, match="must name an environment variable") as raised:
        _profile(
            tmp_path,
            "{url: https://example.com/mcp, "
            f"token_env: \"{{{{ env_var('{TOKEN_ENV}') }}}}\"}}",
        )

    assert GROUP_TOKEN not in str(raised.value)
    assert TOKEN_ENV not in str(raised.value)


def test_the_token_name_is_in_no_dump_and_no_fingerprint() -> None:
    def target(name: str) -> TargetConfig:
        return TargetConfig.model_validate(
            {
                "warehouse": {"type": "duckdb"},
                "mcp-upstream": {"url": "https://example.com/mcp", "token_env": name},
            }
        )

    first, second = target(TOKEN_ENV), target("ANOTHER_NAME")

    assert TOKEN_ENV not in repr(first) + repr(first.model_dump()) + first.model_dump_json()
    assert canonical_fingerprint(
        first.mcp_upstream, domain="test"
    ) == canonical_fingerprint(second.mcp_upstream, domain="test")


# ─── the startup refusals ──────────────────────────────────────────────────


def _serve_this(monkeypatch: pytest.MonkeyPatch, service: ContextService) -> list[str]:
    """Make `from_project` return `service`; the list records how far it got."""
    events: list[str] = []
    monkeypatch.setattr(
        ContextService, "from_project", staticmethod(lambda *_, **__: service)
    )
    monkeypatch.setattr(service, "warm_up", lambda: events.append("warm_up"))
    monkeypatch.setattr(service, "close", lambda: events.append("close"))
    return events


@pytest.mark.parametrize("upstream_seconds", [30.0, 45.0])
def test_an_upstream_timeout_the_server_would_cut_short_is_refused(
    monkeypatch: pytest.MonkeyPatch, upstream_seconds: float
) -> None:
    events = _serve_this(
        monkeypatch,
        personal_service(
            FakeGroupContext(timeout_seconds=upstream_seconds),
            settings=ContextServerSettings(timeout_seconds=30),
        ),
    )

    with pytest.raises(ValueError, match="must be less than the server's --timeout-seconds"):
        serve_stdio(Path("unused"))

    assert events == ["close"]


@pytest.mark.parametrize("transport", ["streamable-http", "sse"])
def test_a_network_transport_refuses_an_upstream(
    monkeypatch: pytest.MonkeyPatch, transport: str
) -> None:
    """One token would answer every caller as its owner (ADR-0082). Refused in
    `network_service`, which is what the gateway entrypoint builds from too."""
    events = _serve_this(monkeypatch, personal_service(FakeGroupContext()))

    with pytest.raises(ValueError, match="cannot serve: its one token"):
        network_service(
            Path("unused"),
            transport=transport,
            principal_resolver=TrustedHeaderPrincipalResolver(),
            token_verifier=None,
            target=None,
            profiles_dir=None,
            grants_relation=None,
            grant_ttl_seconds=None,
            enforce_warehouse_identity=False,
            settings=None,
        )

    assert events == ["close"]


def test_the_gateway_entrypoint_refuses_an_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from stel.mcp_server import gateway

    for name in gateway.GATEWAY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STEL_MCP_TRUST_GATEWAY_IDENTITY", "true")
    monkeypatch.setenv("STEL_MCP_GRANTS_RELATION", "stel_grants")
    _serve_this(monkeypatch, personal_service(FakeGroupContext()))

    with pytest.raises(ValueError, match="cannot serve: its one token"):
        gateway.create_server()


# ─── the merged catalog ────────────────────────────────────────────────────


def _list(
    service: ContextService, *, limit: int = 20, cursor: str | None = None
) -> ListContextModelsResponse:
    response = service.list_context_models(
        ListContextModelsRequest(limit=limit, cursor=cursor)
    )
    assert response.error is None, response.error
    return response


def _names(response: ListContextModelsResponse) -> list[tuple[str | None, str]]:
    return [(model.scope, model.name) for model in response.models]


def _statuses(response: ListContextModelsResponse) -> list[tuple[str, str, int]]:
    return [(entry.scope, entry.status, entry.result_count) for entry in response.scopes]


def test_without_an_upstream_the_catalog_names_no_scope() -> None:
    service = personal_service(None)
    try:
        response = _list(service)
    finally:
        service.close()

    assert _names(response) == [(None, "context_search"), (None, "public_search")]
    assert response.scopes == ()
    assert response.next_cursor is None


def test_the_catalog_lists_personal_models_then_the_groups() -> None:
    """A shared name stays two entries: names are never merged or rewritten."""
    service = personal_service(FakeGroupContext("a_first", "context_search"))
    try:
        response = _list(service)
    finally:
        service.close()

    assert _names(response) == [
        ("personal", "context_search"),
        ("personal", "public_search"),
        ("group", "a_first"),
        ("group", "context_search"),
    ]
    assert _statuses(response) == [("personal", "answered", 2), ("group", "answered", 2)]
    assert response.next_cursor is None


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_paging_crosses_from_the_personal_side_to_the_groups(limit: int) -> None:
    """Every model once, in order, wherever the page boundary falls: inside a
    side, exactly between the two, or with one page holding both."""
    group = FakeGroupContext("g1", "g2", "g3")
    service = personal_service(group)
    seen: list[tuple[str | None, str]] = []
    cursor: str | None = None
    pages = 0
    try:
        while True:
            response = _list(service, limit=limit, cursor=cursor)
            pages += 1
            assert len(response.models) <= limit
            seen += _names(response)
            cursor = response.next_cursor
            if cursor is None:
                break
    finally:
        service.close()

    assert seen == [
        ("personal", "context_search"),
        ("personal", "public_search"),
        ("group", "g1"),
        ("group", "g2"),
        ("group", "g3"),
    ]
    assert pages == -(-5 // limit)
    # The group got its own cursors back, not this server's wrapping of them.
    assert all(r.cursor is None or r.cursor.startswith("at-") for r in group.listed)


def test_an_unreachable_group_leaves_the_personal_catalog_and_says_why() -> None:
    reason = ToolError(
        code=MCPErrorCode.CAPABILITY_UNAVAILABLE, message="unreachable", retryable=True
    )
    service = personal_service(FakeGroupContext(error=reason))
    try:
        response = _list(service)
    finally:
        service.close()

    assert _names(response) == [("personal", "context_search"), ("personal", "public_search")]
    assert _statuses(response) == [("personal", "answered", 2), ("group", "missing", 0)]
    assert response.scopes[1].error == reason
    # Ends here: a client that pages until there is no cursor must stop.
    assert response.next_cursor is None


def test_a_catalog_too_big_for_one_response_gives_the_group_its_own_page() -> None:
    """Two halves that each fit must not cost the caller both."""
    group = FakeGroupContext(*(f"g{index}" for index in range(8)))
    alone = personal_service(group)
    try:
        whole = len(_list(alone).model_dump_json())
    finally:
        alone.close()
    service = personal_service(
        group, settings=ContextServerSettings(max_response_bytes=whole - 100)
    )
    try:
        first = _list(service)
        second = _list(service, cursor=first.next_cursor)
    finally:
        service.close()

    assert _statuses(first) == [("personal", "answered", 2)]
    assert _statuses(second) == [("group", "answered", 8)]


def test_a_caller_the_personal_server_refuses_sends_nothing_upstream() -> None:
    group = FakeGroupContext("g1")
    service = personal_service(group, principal_resolver=TrustedHeaderPrincipalResolver())
    try:
        response = service.list_context_models(ListContextModelsRequest())
    finally:
        service.close()

    assert response.error is not None
    assert response.error.code is MCPErrorCode.MISSING_PRINCIPAL
    assert group.listed == []


def test_the_query_log_row_describes_the_personal_half() -> None:
    repository = FakeRepository(_fixture_rows())
    service = personal_service(FakeGroupContext("g1"), repository=repository)
    try:
        first = _list(service, limit=2)
        _list(service, limit=2, cursor=first.next_cursor)
    finally:
        service.close()

    counts = [(row["result_count"], row["zero_results"]) for row in repository.logged]
    # The second page asked only the group, so it is not a zero-result catalog.
    assert counts == [(2, False), (0, None)]


# ─── the client against a server that misbehaves ───────────────────────────


@pytest.fixture
def scripted() -> Iterator[ScriptedServer]:
    server = ScriptedServer()
    try:
        yield server
    finally:
        server.close()


@pytest.fixture
def leaked_tasks(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Tasks still alive on a call's event loop when it is closed."""
    leaked: list[Any] = []
    new_event_loop = asyncio.new_event_loop

    def tracked() -> asyncio.AbstractEventLoop:
        loop = new_event_loop()
        close = loop.close

        def closing() -> None:
            leaked.extend(asyncio.all_tasks(loop))
            close()

        monkeypatch.setattr(loop, "close", closing)
        return loop

    monkeypatch.setattr(upstream_http.asyncio, "new_event_loop", tracked)
    return leaked


def _client(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    *,
    token: str | None = GROUP_TOKEN,
    timeout_seconds: float = 20,
    max_response_bytes: int = 256_000,
) -> HttpGroupContext:
    if token is None:
        monkeypatch.delenv(TOKEN_ENV, raising=False)
    else:
        monkeypatch.setenv(TOKEN_ENV, token)
    config = McpUpstreamConfig.model_validate(
        {"url": url, "token_env": TOKEN_ENV, "timeout_seconds": timeout_seconds}
    )
    return HttpGroupContext(config, max_response_bytes=max_response_bytes)


def _refuse_with(status: int, **headers: str) -> Callable[[BaseHTTPRequestHandler], bool]:
    def refuse(handler: BaseHTTPRequestHandler) -> bool:
        body = json.dumps({"error": SENTINEL}).encode()
        send_body(handler, status, body, content_type="application/json", **headers)
        return True

    return refuse


def _reply_with(body: bytes, content_type: str = "application/json") -> Any:
    return lambda handler, _: send_body(handler, 200, body, content_type=content_type)


def _reply_tool(structured: Any, *, is_error: bool = False) -> Any:
    return lambda handler, message: send_json(
        handler, 200, rpc_result(message, tool_result(structured, is_error=is_error))
    )


def _drop_a_resumable_stream(handler: BaseHTTPRequestHandler, _: Any) -> None:
    """An event stream that names an event id and ends before the reply, which
    the SDK would reconnect to."""
    body = b"id: 1\nretry: 1\ndata: \n\n"
    send_body(handler, 200, body, content_type="text/event-stream")


def _catalog(**extra: Any) -> dict[str, Any]:
    return ListContextModelsResponse(models=(group_model("filings"),)).model_dump(
        mode="json"
    ) | extra


@pytest.mark.parametrize(
    ("on_request", "on_call", "code", "retryable"),
    [
        (_refuse_with(401), None, "missing_principal", False),
        (_refuse_with(403), None, "missing_principal", False),
        (_refuse_with(429), None, "busy", True),
        (_refuse_with(503), None, "capability_unavailable", True),
        (None, _reply_with(SENTINEL.encode()), "capability_unavailable", True),
        (None, _reply_with(SENTINEL.encode(), "text/html"), "capability_unavailable", True),
        (None, _drop_a_resumable_stream, "capability_unavailable", True),
        (
            None,
            _reply_tool(_catalog(schema_version="mcp_context/v3")),
            "capability_unavailable",
            True,
        ),
        # Every field has a default, so this would read as an empty catalog.
        (None, _reply_tool({"note": SENTINEL}), "capability_unavailable", True),
        (
            None,
            _reply_tool({"schema_version": "mcp_context/v2", "models": SENTINEL}),
            "capability_unavailable",
            True,
        ),
        (None, _reply_tool(_catalog(), is_error=True), "capability_unavailable", True),
        (
            None,
            _reply_tool(_catalog(padding="x" * 60_000)),
            "response_limit",
            False,
        ),
    ],
    ids=[
        "401", "403", "429", "503", "not-json", "not-mcp", "broken-stream",
        "wrong-version", "no-version", "not-the-contract", "tool-crash", "too-large",
    ],
)
def test_each_upstream_failure_is_the_error_the_adr_names(
    scripted: ScriptedServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
    leaked_tasks: list[Any],
    on_request: Any,
    on_call: Any,
    code: str,
    retryable: bool,
) -> None:
    """The failure table of ADR-0082, with what must hold for every row of it:
    one attempt, nothing native in the message or any log at any level, and
    nothing left running."""
    caplog.set_level(logging.DEBUG)
    scripted.on_request = on_request
    if on_call is not None:
        scripted.on_call = on_call
    client = _client(monkeypatch, scripted.url, max_response_bytes=50_000)

    response = client.list_context_models(ListContextModelsRequest())

    assert response.error is not None
    assert (response.error.code.value, response.error.retryable) == (code, retryable)
    assert response.models == ()
    captured = capfd.readouterr()
    everything = response.model_dump_json() + caplog.text + captured.out + captured.err
    for secret in (SENTINEL, GROUP_TOKEN, TOKEN_ENV, scripted.url):
        assert secret not in everything
    assert len(scripted.calls()) == (0 if on_request is not None else 1)
    assert not [r for r in scripted.requests if r["verb"] == "GET"]
    assert leaked_tasks == []
    deadline = time.monotonic() + 5
    while scripted.open_connections and time.monotonic() < deadline:
        time.sleep(0.02)
    assert scripted.open_connections == 0


def _reply_protocol_error(handler: BaseHTTPRequestHandler, message: Any) -> None:
    error = {"code": -32602, "message": SENTINEL}
    send_json(handler, 200, {"jsonrpc": "2.0", "id": message["id"], "error": error})


@pytest.mark.parametrize(
    "refuse",
    [_reply_protocol_error, _reply_tool(None, is_error=True)],
    ids=["protocol-error", "tool-error"],
)
@pytest.mark.parametrize("offered", [True, False], ids=["offered", "not-offered"])
def test_a_tool_the_group_lacks_is_told_from_one_that_failed(
    scripted: ScriptedServer, monkeypatch: pytest.MonkeyPatch, refuse: Any, offered: bool
) -> None:
    """Servers refuse an unknown tool in either form, and a tool that crashed
    looks the same, so the group's own tool list decides (issue #1070)."""
    scripted.on_call = refuse
    scripted.tools = ("search_context", "get_sharing_policy")[: 2 if offered else 1]

    answer = _client(monkeypatch, scripted.url).get_sharing_policy()

    assert answer is (
        UpstreamFailure.NOT_THE_CONTRACT if offered else UpstreamFailure.NOT_OFFERED
    )
    assert len(scripted.calls()) == 1


@pytest.mark.parametrize("same_origin", [True, False], ids=["same-origin", "other-host"])
def test_no_redirect_is_followed(
    scripted: ScriptedServer, monkeypatch: pytest.MonkeyPatch, same_origin: bool
) -> None:
    """The SDK follows a same-origin 307 by itself, whatever the HTTP client is
    told, so "the client follows no redirects" is stel's to keep."""
    other = ScriptedServer()
    target = "/elsewhere" if same_origin else other.url
    scripted.on_request = lambda handler: (
        False if handler.path == "/elsewhere" else _refuse_with(307, location=target)(handler)
    )
    try:
        response = _client(monkeypatch, scripted.url).list_context_models(
            ListContextModelsRequest()
        )
    finally:
        other.close()

    assert response.error is not None
    assert response.error.code is MCPErrorCode.CAPABILITY_UNAVAILABLE
    assert "redirect" in response.error.message
    assert other.requests == []
    assert [request["path"] for request in scripted.requests] == ["/mcp"]


def test_a_proxy_from_the_environment_is_not_given_the_token(
    scripted: ScriptedServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A proxy variable names a host the profile did not."""
    proxy = ScriptedServer()
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.port}")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    scripted.on_call = _reply_tool(_catalog())
    try:
        response = _client(monkeypatch, scripted.url).list_context_models(
            ListContextModelsRequest()
        )
    finally:
        proxy.close()

    assert response.error is None
    assert proxy.requests == []


def test_an_endless_reply_is_abandoned_at_the_limit_not_buffered(
    scripted: ScriptedServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = 0

    def endless(handler: BaseHTTPRequestHandler, _: Any) -> None:
        nonlocal sent
        handler.send_response(200)
        handler.send_header("content-type", "application/json")
        handler.end_headers()
        while True:  # until the client hangs up
            handler.wfile.write(b" " * 65_536)
            sent += 65_536

    scripted.on_call = endless
    client = _client(monkeypatch, scripted.url, max_response_bytes=10_000)

    response = client.list_context_models(ListContextModelsRequest())

    assert response.error is not None
    assert response.error.code is MCPErrorCode.RESPONSE_LIMIT
    # What the kernel's socket buffers hold, not what stel read; the point is
    # that it stopped long before the 20-second deadline would have.
    assert sent < 50_000_000


def test_a_silent_group_times_out_on_time(
    scripted: ScriptedServer, monkeypatch: pytest.MonkeyPatch, leaked_tasks: list[Any]
) -> None:
    scripted.on_call = lambda *_: time.sleep(8)
    client = _client(monkeypatch, scripted.url, timeout_seconds=1)
    started = time.monotonic()

    response = client.list_context_models(ListContextModelsRequest())

    assert time.monotonic() - started < 4
    assert response.error is not None
    assert response.error.code is MCPErrorCode.TIMEOUT
    assert response.error.retryable
    assert leaked_tasks == []


def test_an_answer_is_kept_when_the_goodbye_hangs(
    scripted: ScriptedServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ending the session comes after the answer and must not cost it."""

    def hang_on_delete(handler: BaseHTTPRequestHandler) -> bool:
        if handler.command == "DELETE":
            time.sleep(8)
        return False

    scripted.on_request = hang_on_delete
    scripted.on_call = _reply_tool(_catalog())
    started = time.monotonic()

    response = _client(monkeypatch, scripted.url).list_context_models(
        ListContextModelsRequest()
    )

    assert time.monotonic() - started < 6
    assert [model.name for model in response.models] == ["filings"]


def test_nothing_listening_is_unavailable(
    scripted: ScriptedServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripted.close()

    response = _client(monkeypatch, scripted.url).list_context_models(
        ListContextModelsRequest()
    )

    assert response.error is not None
    assert response.error.code is MCPErrorCode.CAPABILITY_UNAVAILABLE
    assert response.error.retryable


@pytest.mark.parametrize("token", [None, f"{GROUP_TOKEN}\n"], ids=["unset", "newline"])
def test_an_unusable_token_is_refused_before_anything_is_sent(
    scripted: ScriptedServer, monkeypatch: pytest.MonkeyPatch, token: str | None
) -> None:
    client = _client(monkeypatch, scripted.url, token=token)

    response = client.list_context_models(ListContextModelsRequest())

    assert response.error is not None
    assert response.error.code is MCPErrorCode.MISSING_PRINCIPAL
    assert not response.error.retryable
    assert TOKEN_ENV not in response.error.message
    assert scripted.requests == []


def test_a_reply_one_field_ahead_is_still_read(
    scripted: ScriptedServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The contract grows by defaulted fields (ADR-0008), at any depth."""
    payload = _catalog(new_field={"any": "thing"})
    payload["models"][0]["another_new_field"] = 1
    scripted.on_call = _reply_tool(payload)

    response = _client(monkeypatch, scripted.url).list_context_models(
        ListContextModelsRequest()
    )

    assert response.error is None
    assert response.models == (group_model("filings"),)


def test_the_groups_own_error_is_passed_on_bounded_and_unlogged(
    scripted: ScriptedServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    error = {"code": "invalid_request", "message": SENTINEL * 100, "retryable": False}
    scripted.on_call = _reply_tool({"schema_version": "mcp_context/v2", "error": error})

    response = _client(monkeypatch, scripted.url).list_context_models(
        ListContextModelsRequest()
    )

    assert response.error is not None
    assert response.error.code is MCPErrorCode.INVALID_REQUEST
    assert response.error.message == (SENTINEL * 100)[:MAX_GROUP_MESSAGE_CHARS]
    assert SENTINEL not in caplog.text


def test_the_first_call_of_a_process_logs_nothing_either(
    scripted: ScriptedServer,
) -> None:
    """`httpx2` loads `httpcore2` lazily, whose loggers write the host and every
    response header at DEBUG. Only a fresh interpreter shows a first call: here,
    an earlier test has already created them."""
    scripted.on_call = _reply_with(SENTINEL.encode())
    script = f"""
import logging, sys
logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)
from stel.config.profile import McpUpstreamConfig
from stel.mcp_server.contracts import ListContextModelsRequest
from stel.mcp_server.upstream import HttpGroupContext
config = McpUpstreamConfig(url={scripted.url!r}, token_env={TOKEN_ENV!r})
client = HttpGroupContext(config, max_response_bytes=50_000)
print("CALLING")
print(client.list_context_models(ListContextModelsRequest()).error.code.value)
"""
    finished = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, TOKEN_ENV: GROUP_TOKEN},
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )

    assert finished.returncode == 0, finished.stderr
    assert finished.stdout.split("CALLING")[1].split() == ["capability_unavailable"]
    assert finished.stderr == ""


def test_building_the_client_contacts_nothing(
    scripted: ScriptedServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A personal server has to start with no network (ADR-0082)."""
    service = personal_service(_client(monkeypatch, scripted.url))
    service.warm_up()
    service.close()

    assert scripted.requests == []


# ─── the client against stel's own server ──────────────────────────────────


@pytest.mark.parametrize("json_response", [True, False], ids=["json", "event-stream"])
def test_the_five_context_tools_answer_from_a_real_group_server(
    monkeypatch: pytest.MonkeyPatch, json_response: bool
) -> None:
    """Both framings: `stel mcp serve` replies in plain JSON, and a server
    behind the FastMCP Gateway may reply with an event stream."""
    with group_server(json_response=json_response) as (url, repository):
        client = _client(monkeypatch, url)
        catalog = client.list_context_models(ListContextModelsRequest())
        found = client.search_context(
            SearchContextRequest(model="context_search", query="inflation"),
            within_seconds=20,
        )
        document = client.get_document(
            GetDocumentRequest(
                model="context_search",
                document_id=DOC_ALLOWED,
                document_version_id=VERSION_ALLOWED,
            )
        )
        lineage = client.get_context_lineage(
            GetContextLineageRequest(
                model="context_search",
                reference_type=LineageReferenceType.CHUNK,
                reference_id=CHUNK_ALLOWED_1,
            )
        )
        neighbors = client.get_entity_neighbors(
            GetEntityNeighborsRequest(model="context_search", entity_id="9" * 32)
        )

    assert [model.name for model in catalog.models] == ["context_search"]
    # The grants of the token's subject decided this: the fixture search also
    # returns a hit from a tenant alice may not read.
    assert [hit.context_id for hit in found.results] == [CONTEXT_ALLOWED_1]
    assert document.error is None and document.document_id == DOC_ALLOWED
    assert lineage.record is not None and lineage.record.chunk_id == CHUNK_ALLOWED_1
    assert neighbors.error is None
    # What the group's operator sees: the token's subject, through stel.
    assert {(row["principal_id"], row["client_name"]) for row in repository.logged} == {
        ("alice", "stel")
    }


def test_a_group_that_does_not_know_the_token_refuses_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with group_server(json_response=True) as (url, _):
        response = _client(monkeypatch, url, token="expired").list_context_models(
            ListContextModelsRequest()
        )

    assert response.error is not None
    assert response.error.code is MCPErrorCode.MISSING_PRINCIPAL


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_a_personal_server_reads_the_group_from_inside_its_own_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stdio shape: tools are called on a loop, and the client needs one of
    its own. Several at once, because each call brings its own."""
    with group_server(json_response=True) as (url, _):
        service = personal_service(_client(monkeypatch, url))
        try:
            app = in_process(create_mcp_server(service, transport="stdio"))
            async with Client(app, raise_exceptions=True) as session:
                results = await asyncio.gather(
                    *(session.call_tool("list_context_models", {}) for _ in range(3))
                )
        finally:
            service.close()

    for result in results:
        assert result.structured_content is not None
        assert [
            (model["scope"], model["name"]) for model in result.structured_content["models"]
        ] == [
            ("personal", "context_search"),
            ("personal", "public_search"),
            ("group", "context_search"),
        ]
