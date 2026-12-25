"""One tool call to the group's MCP server over streamable HTTP (ADR-0082).

Imported by `upstream.py` on the first call, never at startup: this is the
module that loads the `mcp` client.

**The SDK's transport is not the boundary; `_GuardedTransport` is.** Under the
SDK's client sits an HTTP transport of stel's that sees every request and every
response first, because three of the ADR's rules are ones the SDK does not
keep:

- It follows a redirect that stays on the endpoint's origin, whatever the HTTP
  client's own setting is. Every redirect is refused here instead.
- It turns a 401, a 403 and a 429 into one "server returned an error response",
  so the status is read here.
- It buffers a JSON body whole. The bytes are counted here as they arrive, and
  the reply is abandoned at the limit.

The SDK also re-opens a broken event stream and holds a GET open for server
messages. Neither is part of a single attempt, so no GET leaves this module.

**Failures are returned, never raised**, so nothing native is on an exception
chain, and the client libraries' log records are dropped for the length of a
call: the SDK logs a reply it cannot parse, traceback and body included.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from ssl import SSLContext
from typing import Any

import anyio
import httpcore2  # noqa: F401 -- see `_drop_client_log_records`
import httpx2
import mcp_types as types
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError

from .._distribution import distribution_version
from ..credentials import ProtectedCredential
from .upstream import UpstreamFailure

# The name the group's query log records as the client.
CLIENT_NAME = "stel"

# A tool result arrives twice in one body, as structured content and as the same
# JSON inside a JSON string, where escaping can double it. So a payload at the
# limit may take three times its size on the wire, plus the handshake. Counting
# the wire at the payload's own limit would refuse replies the limit allows;
# `HttpGroupContext` applies that limit exactly, to the payload.
_WIRE_BYTES_PER_PAYLOAD_BYTE = 3
_HANDSHAKE_BYTES = 64 * 1024

# Ending the session is a courtesy to the server, after the answer is in hand.
_GOODBYE_SECONDS = 1.0


def call_tool(
    *,
    url: str,
    token: ProtectedCredential,
    tool: str,
    arguments: Mapping[str, Any],
    timeout_seconds: float,
    max_payload_bytes: int,
    may_be_absent: bool,
) -> Mapping[str, Any] | UpstreamFailure:
    """The tool's structured result, or why there is none. Never raises for a
    failure of the server, the network or the reply.

    `may_be_absent` is for a tool an older group server does not have. Servers
    refuse an unknown tool in more than one way, none of them stated in the
    protocol, so after a refusal the server's own tool list is read, within the
    same limits, to tell `NOT_OFFERED` from a failure.
    """
    _drop_client_log_records()
    call = _Call(
        url=url,
        token=token,
        tool=tool,
        arguments=arguments,
        timeout_seconds=timeout_seconds,
        max_wire_bytes=(
            max_payload_bytes * _WIRE_BYTES_PER_PAYLOAD_BYTE + _HANDSHAKE_BYTES
        ),
        may_be_absent=may_be_absent,
    )
    # An empty context, not a copy of the caller's: the caller is inside a
    # served MCP request, whose identity and trace context are not the group's
    # business.
    return contextvars.Context().run(_run, call)


@dataclass
class _Call:
    """One attempt, and what became of it."""

    url: str
    token: ProtectedCredential = field(repr=False)
    tool: str
    arguments: Mapping[str, Any]
    timeout_seconds: float
    max_wire_bytes: int
    may_be_absent: bool
    received_bytes: int = 0
    result: types.CallToolResult | None = None
    failure: UpstreamFailure | None = None
    scope: anyio.CancelScope | None = None

    def fail(self, failure: UpstreamFailure) -> None:
        """Record the first failure and stop: the SDK would retry some of them."""
        if self.failure is None:
            self.failure = failure
        if self.scope is not None:
            self.scope.cancel()

    def outcome(self) -> Mapping[str, Any] | UpstreamFailure:
        if self.result is not None:
            structured = self.result.structured_content
            if self.result.is_error or not isinstance(structured, dict):
                return UpstreamFailure.NOT_THE_CONTRACT
            return structured
        if self.failure is not None:
            return self.failure
        # Only `fail` and the deadline cancel the scope.
        if self.scope is not None and self.scope.cancel_called:
            return UpstreamFailure.TIMEOUT
        return UpstreamFailure.NOT_THE_CONTRACT


class _Abandoned(Exception):
    """Unwinds the SDK after `_Call.fail`. Carries nothing."""


def _run(call: _Call) -> Mapping[str, Any] | UpstreamFailure:
    """Run one call on an event loop of its own, on this thread.

    `asyncio.run` would do, except that it waits for the default executor to
    finish, and a DNS lookup runs there and cannot be cancelled: on a laptop
    with a dead resolver the call would outlive its timeout by however long the
    lookup takes. `loop.close` leaves that thread to end by itself.
    """
    _in_upstream_call.set(True)
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(_attempt(call))
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()
    return call.outcome()


async def _attempt(call: _Call) -> None:
    with anyio.move_on_after(call.timeout_seconds) as scope:
        call.scope = scope
        try:
            await _exchange(call)
        except Exception:
            # The error boundary. Whatever this is, its text may quote the
            # request, the token or the reply, so only the outcome recorded on
            # `call` leaves.
            return


async def _exchange(call: _Call) -> None:
    transport = _GuardedTransport(
        # `trust_env=False` on both: a proxy from the environment is a host the
        # profile did not name, and `.netrc` would replace the token.
        httpx2.AsyncHTTPTransport(verify=_tls_context(), trust_env=False),
        call,
    )
    async with (
        httpx2.AsyncClient(
            transport=transport,
            trust_env=False,
            follow_redirects=False,
            # `_attempt` bounds the whole call, which per-read timeouts do not.
            timeout=None,
            headers={
                "Authorization": f"Bearer {call.token.reveal()}",
                # Compression would hide a reply's size from the byte count.
                "Accept-Encoding": "identity",
                "User-Agent": CLIENT_NAME,
            },
        ) as http_client,
        streamable_http_client(
            call.url,
            http_client=http_client,
            # Bounded by `_GuardedStream`, whichever way the reply is framed.
            max_sse_event_size=None,
        ) as (read_stream, write_stream),
        ClientSession(
            read_stream,
            write_stream,
            client_info=types.Implementation(
                name=CLIENT_NAME, version=distribution_version()
            ),
        ) as session,
    ):
        await session.initialize()
        # Not `session.call_tool`: it fetches the server's tool list to validate
        # the result against, a second request for a check `HttpGroupContext`
        # makes against stel's own contract.
        result: types.CallToolResult | None = None
        try:
            result = await session.send_request(
                types.CallToolRequest(
                    params=types.CallToolRequestParams(
                        name=call.tool, arguments=dict(call.arguments)
                    )
                ),
                types.CallToolResult,
            )
        except MCPError:
            # An answer, in the protocol's own error form.
            if not call.may_be_absent:
                raise
        if (
            call.may_be_absent
            and (result is None or result.is_error)
            and not await _offers(session, call.tool)
        ):
            call.fail(UpstreamFailure.NOT_OFFERED)
            return
        call.result = result


async def _offers(session: ClientSession, tool: str) -> bool:
    """Whether the server lists `tool`. `_attempt` bounds how long it may list."""
    cursor: str | None = None
    while True:
        page = await session.list_tools(
            params=types.PaginatedRequestParams(cursor=cursor)
        )
        if any(offered.name == tool for offered in page.tools):
            return True
        cursor = page.next_cursor
        if cursor is None:
            return False


@lru_cache(maxsize=1)
def _tls_context() -> SSLContext:
    """The system's trust store, or the CA file `SSL_CERT_FILE` names.

    Built once: loading a trust store costs more than the call does.
    """
    return httpx2.create_ssl_context()


class _GuardedTransport(httpx2.AsyncBaseTransport):
    def __init__(self, inner: httpx2.AsyncBaseTransport, call: _Call) -> None:
        self._inner = inner
        self._call = call

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return await self._end_session(request)
        if request.method == "GET":
            return self._refuse_stream(request)
        try:
            response = await self._inner.handle_async_request(request)
        except Exception:
            self._call.fail(UpstreamFailure.UNREACHABLE)
            raise
        failure = _failure_of(response)
        if failure is not None:
            await response.aclose()
            self._call.fail(failure)
            raise _Abandoned
        assert isinstance(response.stream, httpx2.AsyncByteStream)
        response.stream = _GuardedStream(response.stream, self._call)
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()

    def _refuse_stream(self, request: httpx2.Request) -> httpx2.Response:
        """Answer the SDK's GET here, as a server that offers no stream does."""
        if "last-event-id" in request.headers:
            # The reply's own stream broke, and this would be a second attempt.
            self._call.fail(UpstreamFailure.UNREACHABLE)
        return httpx2.Response(405)

    async def _end_session(self, request: httpx2.Request) -> httpx2.Response:
        """Let the server drop the session, without letting it change the outcome."""
        with anyio.move_on_after(_GOODBYE_SECONDS):
            try:
                response = await self._inner.handle_async_request(request)
                await response.aclose()
            except httpx2.TransportError:
                pass
        return httpx2.Response(200)


class _GuardedStream(httpx2.AsyncByteStream):
    """A reply's bytes, abandoned at the limit instead of buffered past it."""

    def __init__(self, inner: httpx2.AsyncByteStream, call: _Call) -> None:
        self._inner = inner
        self._call = call

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for part in self._inner:
                self._call.received_bytes += len(part)
                if self._call.received_bytes > self._call.max_wire_bytes:
                    self._call.fail(UpstreamFailure.TOO_LARGE)
                    raise _Abandoned
                yield part
        except httpx2.TransportError:
            self._call.fail(UpstreamFailure.UNREACHABLE)
            raise

    async def aclose(self) -> None:
        await self._inner.aclose()


def _failure_of(response: httpx2.Response) -> UpstreamFailure | None:
    status = response.status_code
    if 300 <= status < 400:
        return UpstreamFailure.REDIRECTED
    if status in (401, 403):
        return UpstreamFailure.REFUSED
    if status == 429:
        return UpstreamFailure.BUSY
    encoding = response.headers.get("content-encoding", "identity")
    if status >= 400 or encoding.strip().lower() != "identity":
        return UpstreamFailure.NOT_THE_CONTRACT
    return None


_in_upstream_call: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "stel_in_upstream_call", default=False
)
_CLIENT_LOGGER_ROOTS = ("mcp", "client", "httpx2", "httpcore2", "anyio", "asyncio")


def _outside_upstream_call(record: logging.LogRecord) -> bool:
    """`logging.Filter` callable: False drops the record."""
    del record
    return not _in_upstream_call.get()


def _drop_client_log_records() -> None:
    """Keep what the client libraries log about a call out of every handler.

    They log the URL, response headers and, for a reply that does not parse, a
    traceback quoting the body; with no logging configured the last goes to
    stderr. Filtered by call rather than silenced, because the server half of
    the same SDK is running in this process. A logger's filter does not apply
    to its children, so each existing one gets it; adding it again is a no-op.
    """
    # `httpx2` imports `httpcore2` on its first request, and a logger created
    # then would miss the filter for that whole call, so this module imports it.
    # These two are created only when they first log.
    logging.getLogger("asyncio")
    logging.getLogger("anyio.streams.tls")
    for name in list(logging.Logger.manager.loggerDict):
        if name.partition(".")[0] in _CLIENT_LOGGER_ROOTS:
            logging.getLogger(name).addFilter(_outside_upstream_call)
