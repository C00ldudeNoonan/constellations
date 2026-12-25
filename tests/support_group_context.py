"""A group context server for tests of the personal side (issue #1016, ADR-0082).

Three stand-ins, from the least real to the most:

- `FakeGroupContext` implements the `GroupContext` protocol, for the service.
- `ScriptedServer` is a loopback HTTP server that misbehaves on request, for the
  client's failure mapping.
- `group_server` is stel's own MCP server on a loopback port, verifying tokens
  and applying grants over the wire tests' fixture data.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from stel.config.sharing import SharingPolicy
from stel.mcp_server.authorization import (
    AccessTokenPrincipalResolver,
    ClaimAuthorizationProvider,
    Principal,
    PrincipalResolver,
    StaticPrincipalResolver,
)
from stel.mcp_server.contracts import (
    CitationDescriptor,
    ContextModelSummary,
    GetContextLineageRequest,
    GetContextLineageResponse,
    GetDocumentRequest,
    GetDocumentResponse,
    GetEntityNeighborsRequest,
    GetEntityNeighborsResponse,
    ListContextModelsRequest,
    ListContextModelsResponse,
    RetrievalCapability,
    SearchContextRequest,
    SearchContextResponse,
    SearchContextResult,
    ToolError,
)
from stel.mcp_server.grants import Grant, GrantAuthorizationProvider, StaticGrantStore
from stel.mcp_server.server import create_mcp_server
from stel.mcp_server.service import (
    ContextSearch,
    ContextServerSettings,
    ContextService,
    OrgPolicyProblem,
)
from stel.mcp_server.upstream import GroupContext
from stel.search import SearchOutcome
from tests.test_mcp_server import (
    CHUNK_ALLOWED_1,
    CHUNK_ALLOWED_2,
    CONTEXT_ALLOWED_1,
    CONTEXT_ALLOWED_2,
    DOC_ALLOWED,
    VERSION_ALLOWED,
    FakeRepository,
    FakeSearch,
    _artifact_catalog,
    _fixture_rows,
    _hit,
)

__all__ = [
    "CHUNK_ALLOWED_1",
    "CONTEXT_ALLOWED_1",
    "CONTEXT_ALLOWED_2",
    "DOC_ALLOWED",
    "GROUP_TOKEN",
    "VERSION_ALLOWED",
    "FakeGroupContext",
    "ScriptedServer",
    "TwoHitSearch",
    "group_hit",
    "group_model",
    "group_server",
    "personal_service",
]

GROUP_TOKEN = "distinctive-group-token-value"


# ─── the double ────────────────────────────────────────────────────────────


def group_model(name: str) -> ContextModelSummary:
    return ContextModelSummary(
        name=name,
        description=None,
        contract="agent_context/v1",
        grain="document_chunks",
        access="governed",
        schema_fields=(),
        retrieval=RetrievalCapability(
            modes=("text",), consistency="strong", filter_fields=()
        ),
        freshness="fresh",
        last_successful_materialization=None,
    )


def group_hit(number: int, **fields: Any) -> SearchContextResult:
    """One hit, whose ids and snippet carry `number`."""
    values: dict[str, Any] = {
        "rank": number,
        "score": 0.5,
        "document_id": f"{number:032x}",
        "document_version_id": f"{number:032x}",
        "context_id": f"{number:032x}",
        "chunk_id": f"{number:032x}",
        "snippet": f"hit {number}",
        "snippet_truncated": False,
        "source_version": "v1",
        "entities": (),
        "citation": CitationDescriptor(),
    }
    return SearchContextResult(**(values | fields))


class TwoHitSearch(FakeSearch):
    """Finds both chunks the personal caller may read, after `delay` seconds."""

    def __init__(self, *, delay: float = 0.0, error: Exception | None = None) -> None:
        super().__init__()
        self._delay = delay
        self._error = error

    def execute(self, *args: Any, **kwargs: Any) -> SearchOutcome:
        time.sleep(self._delay)
        if self._error is not None:
            raise self._error
        return SearchOutcome(
            results=(
                _hit(CONTEXT_ALLOWED_1, DOC_ALLOWED, CHUNK_ALLOWED_1, rank=1),
                _hit(CONTEXT_ALLOWED_2, DOC_ALLOWED, CHUNK_ALLOWED_2, rank=2),
            ),
            degraded=False,
            safe_error_code=None,
        )


class FakeGroupContext(GroupContext):
    """Lists `models`, a page at a time, or fails every call with `error`.

    The other four tools answer with the reply they are given, and `asked` is
    every request of theirs, so a test can say that nothing was sent.
    """

    def __init__(
        self,
        *names: str,
        error: ToolError | None = None,
        timeout_seconds: float = 10.0,
        search: SearchContextResponse | None = None,
        document: GetDocumentResponse | None = None,
        lineage: GetContextLineageResponse | None = None,
        neighbors: GetEntityNeighborsResponse | None = None,
    ) -> None:
        self._search = search or SearchContextResponse()
        self._document = document or GetDocumentResponse()
        self._lineage = lineage or GetContextLineageResponse()
        self._neighbors = neighbors or GetEntityNeighborsResponse()
        self.asked: list[Any] = []
        self.within: list[float] = []
        self.models = tuple(group_model(name) for name in names)
        self.error = error
        self._timeout_seconds = timeout_seconds
        self.listed: list[ListContextModelsRequest] = []

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    def list_context_models(
        self, request: ListContextModelsRequest
    ) -> ListContextModelsResponse:
        self.listed.append(request)
        if self.error is not None:
            return ListContextModelsResponse(error=self.error)
        # A cursor of the group's own making, which only the group can read.
        start = 0 if request.cursor is None else int(request.cursor.removeprefix("at-"))
        end = start + request.limit
        return ListContextModelsResponse(
            models=self.models[start:end],
            next_cursor=f"at-{end}" if end < len(self.models) else None,
        )

    def search_context(
        self, request: SearchContextRequest, *, within_seconds: float
    ) -> SearchContextResponse:
        self.asked.append(request)
        self.within.append(within_seconds)
        return SearchContextResponse(error=self.error) if self.error else self._search

    def get_document(self, request: GetDocumentRequest) -> GetDocumentResponse:
        self.asked.append(request)
        return GetDocumentResponse(error=self.error) if self.error else self._document

    def get_context_lineage(
        self, request: GetContextLineageRequest
    ) -> GetContextLineageResponse:
        self.asked.append(request)
        return (
            GetContextLineageResponse(error=self.error) if self.error else self._lineage
        )

    def get_entity_neighbors(
        self, request: GetEntityNeighborsRequest
    ) -> GetEntityNeighborsResponse:
        self.asked.append(request)
        return (
            GetEntityNeighborsResponse(error=self.error)
            if self.error
            else self._neighbors
        )


def personal_service(
    group: GroupContext | None,
    *,
    settings: ContextServerSettings | None = None,
    repository: FakeRepository | None = None,
    principal_resolver: PrincipalResolver | None = None,
    context_search: ContextSearch | None = None,
) -> ContextService:
    """A service with two models of its own: `context_search`, `public_search`."""
    return ContextService(
        catalog=_artifact_catalog(with_public_model=True),
        repository=repository or FakeRepository(_fixture_rows()),
        context_search=context_search or FakeSearch(),
        principal_resolver=principal_resolver
        or StaticPrincipalResolver(
            Principal(
                "me", tenant_id="research", policy_claims={"classification": "internal"}
            )
        ),
        authorization=ClaimAuthorizationProvider(),
        settings=settings,
        group_context=group,
    )


# ─── a server that misbehaves ──────────────────────────────────────────────


class ScriptedServer:
    """Answers the MCP handshake, then answers `tools/call` with `on_call`.

    `on_request`, when set, sees every request first and answers it itself by
    returning True, as a server that refuses at the HTTP layer does.
    """

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.on_request: Callable[[BaseHTTPRequestHandler], bool] | None = None
        # The answer to `tools/list`: these names, and nothing else about them.
        self.tools: tuple[str, ...] = ()
        self.on_call: Callable[[BaseHTTPRequestHandler, Any], None] = lambda *_: None
        self.open_connections = 0
        self._lock = threading.Lock()
        script = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self) -> None:
                super().setup()
                with script._lock:
                    script.open_connections += 1

            def finish(self) -> None:
                try:
                    super().finish()
                finally:
                    with script._lock:
                        script.open_connections -= 1

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _answer(self) -> None:
                length = int(self.headers.get("content-length") or 0)
                raw = self.rfile.read(length)
                message = json.loads(raw) if raw else {}
                script.requests.append(
                    {
                        "verb": self.command,
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "message": message,
                    }
                )
                if script.on_request is not None and script.on_request(self):
                    return
                if message.get("method") == "initialize":
                    result = {
                        "protocolVersion": message["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "group", "version": "1"},
                    }
                    send_json(self, 200, rpc_result(message, result), session="s-1")
                elif message.get("method") == "tools/call":
                    script.on_call(self, message)
                elif message.get("method") == "tools/list":
                    listed = [
                        {"name": name, "inputSchema": {"type": "object"}}
                        for name in script.tools
                    ]
                    send_json(self, 200, rpc_result(message, {"tools": listed}))
                else:
                    send_json(self, 202 if self.command == "POST" else 200, None)

            do_POST = do_GET = do_DELETE = _answer

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request: Any, client_address: Any) -> None:
                return  # a client that hung up, which several tests arrange

        self._server = Server(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def calls(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["message"].get("method") == "tools/call"]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def rpc_result(message: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": message["id"], "result": result}


def tool_result(structured: Any, *, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(structured)}],
        "structuredContent": structured,
        "isError": is_error,
    }


def send_body(
    handler: BaseHTTPRequestHandler, status: int, body: bytes, **headers: str
) -> None:
    handler.send_response(status)
    for name, value in headers.items():
        handler.send_header(name.replace("_", "-"), value)
    handler.send_header("content-length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def send_json(
    handler: BaseHTTPRequestHandler, status: int, payload: Any, *, session: str | None = None
) -> None:
    body = b"" if payload is None else json.dumps(payload).encode()
    headers = {"content_type": "application/json"}
    if session is not None:
        headers["mcp_session_id"] = session
    send_body(handler, status, body, **headers)


# ─── stel's own server ─────────────────────────────────────────────────────


class _OneToken:
    """Verifies `GROUP_TOKEN` as `subject` and nothing else."""

    def __init__(self, subject: str) -> None:
        self._subject = subject

    async def verify_token(self, token: str) -> Any:
        from mcp.server.auth.provider import AccessToken

        if token != GROUP_TOKEN:
            return None
        return AccessToken(
            token=token, client_id="personal", scopes=[], subject=self._subject
        )


@contextmanager
def group_server(
    *,
    json_response: bool,
    org_policy: SharingPolicy | OrgPolicyProblem = "missing",
    subject: str = "alice",
    without_tool: str | None = None,
) -> Iterator[tuple[str, FakeRepository]]:
    """stel's server over streamable HTTP. Yields its URL and its repository,
    whose `logged` rows are the group's query log. The token is `subject`'s, and
    only alice has grants. `without_tool` makes it a server older than a tool."""
    import uvicorn

    repository = FakeRepository(_fixture_rows())
    service = ContextService(
        catalog=_artifact_catalog(),
        repository=repository,
        context_search=FakeSearch(),
        principal_resolver=AccessTokenPrincipalResolver(),
        authorization=GrantAuthorizationProvider(
            StaticGrantStore(
                [
                    Grant("alice", "tenant_id", "research"),
                    Grant("alice", "classification", "internal"),
                ]
            )
        ),
        org_policy=org_policy,
    )
    server_object = create_mcp_server(
        service,
        token_verifier=_OneToken(subject),
        issuer_url="https://issuer.example",
        public_url="https://stel.example/mcp",
        transport="streamable-http",
    )
    if without_tool is not None:
        server_object.local_provider.remove_tool(without_tool)
    app = server_object.http_app(json_response=json_response)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_config=None, log_level="critical")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline, "no group server"
            time.sleep(0.02)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}/mcp", repository
    finally:
        server.should_exit = True
        thread.join(30)
        service.close()
