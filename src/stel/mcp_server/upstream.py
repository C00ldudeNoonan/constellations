"""The group's MCP server, as a personal server reads it (issue #1016, ADR-0082).

`GroupContext` is the seam: one synchronous method per tool, taking and
returning the `mcp_context/v2` models. **It never raises for a failure.** What
went wrong arrives in the response's `error`, whether the group refused the
request or no request got through, so a caller has one thing to check and no
native exception, response body or token can travel out on an exception chain.

This module imports no MCP client. The wire is `upstream_http.py`, loaded on
the first call, so a project without `mcp-upstream` pays nothing for it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from enum import Enum
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from ..config.profile import McpUpstreamConfig
from ..credentials import CredentialResolutionError, ProtectedCredential
from ..optional_dependencies import import_optional_dependency
from .contracts import (
    MCP_CONTEXT_SCHEMA_VERSION,
    GetContextLineageRequest,
    GetContextLineageResponse,
    GetDocumentRequest,
    GetDocumentResponse,
    GetEntityNeighborsRequest,
    GetEntityNeighborsResponse,
    GetSharingPolicyRequest,
    GetSharingPolicyResponse,
    ListContextModelsRequest,
    ListContextModelsResponse,
    MCPErrorCode,
    SearchContextRequest,
    SearchContextResponse,
    ToolError,
)

# A group's own error message is passed on, because it is the reason the caller
# needs, and bounded, because it is somebody else's text.
MAX_GROUP_MESSAGE_CHARS = 500

# Request fields addressed to this server, about which side to ask. The group's
# contract may predate them and refuses an argument it does not know, so they
# are never on the wire (ADR-0082).
# The lengths are cut here from the hits the group answers with (ADR-0109).
NEVER_SENT = frozenset(
    {
        "scope",
        "group_model",
        "snippet_chars",
        "max_entities",
        "response_budget_chars",
    }
)

# Search arguments that a group server from before them refuses. One is sent only
# when the caller set it, so a search that uses neither still works there.
LATER_ARGUMENTS = ("max_chunks_per_document", "group_by")


class UpstreamFailure(Enum):
    """Why the group did not answer, and what the caller is told.

    Every message is stel's own fixed text. Nothing the group server or the
    HTTP client said is in them.
    """

    UNREACHABLE = ToolError(
        code=MCPErrorCode.CAPABILITY_UNAVAILABLE,
        message="The group context server could not be reached",
        retryable=True,
    )
    REDIRECTED = ToolError(
        code=MCPErrorCode.CAPABILITY_UNAVAILABLE,
        message=(
            "The group context server answered with a redirect, which stel does "
            "not follow; the mcp-upstream url must be the server's final address"
        ),
        retryable=True,
    )
    NOT_THE_CONTRACT = ToolError(
        code=MCPErrorCode.CAPABILITY_UNAVAILABLE,
        message=(
            "The group context server's reply was not a "
            f"{MCP_CONTEXT_SCHEMA_VERSION} response"
        ),
        retryable=True,
    )
    TIMEOUT = ToolError(
        code=MCPErrorCode.TIMEOUT,
        message="The group context server did not reply within its time limit",
        retryable=True,
    )
    REFUSED = ToolError(
        code=MCPErrorCode.MISSING_PRINCIPAL,
        message=(
            "The group context server refused this server's token, which may have "
            "expired; restart stel with a new one"
        ),
    )
    NO_TOKEN = ToolError(
        code=MCPErrorCode.MISSING_PRINCIPAL,
        message=(
            "The token for the group context server is not set or is not a usable "
            "bearer token; set it and restart stel"
        ),
    )
    BUSY = ToolError(
        code=MCPErrorCode.BUSY,
        message="The group context server is at its request rate limit",
        retryable=True,
    )
    TOO_LARGE = ToolError(
        code=MCPErrorCode.RESPONSE_LIMIT,
        message=(
            "The group context server's reply exceeded this server's response "
            "size limit"
        ),
    )
    # Only for a tool that an older group server may lack; see `call_tool`.
    NOT_OFFERED = ToolError(
        code=MCPErrorCode.CAPABILITY_UNAVAILABLE,
        message="The group context server does not offer this tool",
    )
    # Inferred: a server refuses an argument it does not know in words of its own.
    ARGUMENTS_REFUSED = ToolError(
        code=MCPErrorCode.CAPABILITY_UNAVAILABLE,
        message=(
            "The group context server did not accept this search. It may run an "
            "older stel that does not know max_chunks_per_document or group_by; "
            "ask again without them"
        ),
    )
    # The two below are this server's own limits, met while answering a merged
    # search: the group half is left out so that the personal half is not lost.
    MERGED_TOO_LARGE = ToolError(
        code=MCPErrorCode.RESPONSE_LIMIT,
        message=(
            "The group's results were left out: with the personal ones they exceed "
            "this server's response size limit. Ask for a smaller limit, or for the "
            "group alone with scope group"
        ),
    )
    NO_TIME_LEFT = ToolError(
        code=MCPErrorCode.TIMEOUT,
        message=(
            "The personal half of this search left no time to ask the group "
            "context server"
        ),
        retryable=True,
    )


class GroupContext(Protocol):
    """The group's five context tools. Failures are in each response's `error`.

    `get_sharing_policy` is not one of them: `stel share` asks for that itself,
    and a personal server never does.
    """

    @property
    def timeout_seconds(self) -> float:
        """The longest one call may take."""
        ...

    def list_context_models(
        self, request: ListContextModelsRequest
    ) -> ListContextModelsResponse: ...

    def search_context(
        self, request: SearchContextRequest, *, within_seconds: float
    ) -> SearchContextResponse:
        """`within_seconds` shortens `timeout_seconds`, and never extends it: a
        merged search has already spent some of the request's time."""
        ...

    def get_document(self, request: GetDocumentRequest) -> GetDocumentResponse: ...

    def get_context_lineage(
        self, request: GetContextLineageRequest
    ) -> GetContextLineageResponse: ...

    def get_entity_neighbors(
        self, request: GetEntityNeighborsRequest
    ) -> GetEntityNeighborsResponse: ...


ResponseT = TypeVar(
    "ResponseT",
    ListContextModelsResponse,
    SearchContextResponse,
    GetDocumentResponse,
    GetContextLineageResponse,
    GetEntityNeighborsResponse,
    GetSharingPolicyResponse,
)


class HttpGroupContext:
    """`GroupContext` over streamable HTTP, as the person the token names.

    One connection and one attempt per call. Must be called from a thread with
    no running event loop, which is where `ContextService` runs every operation.
    """

    def __init__(self, config: McpUpstreamConfig, *, max_response_bytes: int) -> None:
        self._config = config
        self._max_response_bytes = max_response_bytes

    @property
    def timeout_seconds(self) -> float:
        return self._config.timeout_seconds

    def list_context_models(
        self, request: ListContextModelsRequest
    ) -> ListContextModelsResponse:
        return self._call("list_context_models", request, ListContextModelsResponse)

    def search_context(
        self, request: SearchContextRequest, *, within_seconds: float
    ) -> SearchContextResponse:
        if request.detail == "titles":
            # A level the group's contract may predate, made here from a lean
            # row, which has everything in it (ADR-0109).
            request = request.model_copy(update={"detail": "lean"})
        unset = {
            name
            for name in LATER_ARGUMENTS
            if getattr(request, name) == SearchContextRequest.model_fields[name].default
        }
        answer = self._ask(
            "search_context",
            request,
            SearchContextResponse,
            may_be_absent=False,
            within_seconds=within_seconds,
            left_out=unset,
        )
        if answer is UpstreamFailure.NOT_THE_CONTRACT and len(unset) < len(LATER_ARGUMENTS):
            answer = UpstreamFailure.ARGUMENTS_REFUSED
        if isinstance(answer, UpstreamFailure):
            return SearchContextResponse(error=answer.value)
        return answer

    def get_document(self, request: GetDocumentRequest) -> GetDocumentResponse:
        return self._call("get_document", request, GetDocumentResponse)

    def get_context_lineage(
        self, request: GetContextLineageRequest
    ) -> GetContextLineageResponse:
        return self._call("get_context_lineage", request, GetContextLineageResponse)

    def get_entity_neighbors(
        self, request: GetEntityNeighborsRequest
    ) -> GetEntityNeighborsResponse:
        return self._call("get_entity_neighbors", request, GetEntityNeighborsResponse)

    def get_sharing_policy(self) -> GetSharingPolicyResponse | UpstreamFailure:
        """The group's sharing policy (ADR-0083).

        Unlike the tools above, a failure is returned as what it was: whether an
        earlier copy may stand in depends on whether the group answered. The
        policy itself is not validated here.
        """
        return self._ask(
            "get_sharing_policy",
            GetSharingPolicyRequest(),
            GetSharingPolicyResponse,
            may_be_absent=True,
        )

    def _call(
        self,
        tool: str,
        request: BaseModel,
        response_type: type[ResponseT],
    ) -> ResponseT:
        answer = self._ask(tool, request, response_type, may_be_absent=False)
        if isinstance(answer, UpstreamFailure):
            return response_type(error=answer.value)
        return answer

    def _ask(
        self,
        tool: str,
        request: BaseModel,
        response_type: type[ResponseT],
        *,
        may_be_absent: bool,
        within_seconds: float = math.inf,
        left_out: AbstractSet[str] = frozenset(),
    ) -> ResponseT | UpstreamFailure:
        token = self._token()
        if token is None:
            return UpstreamFailure.NO_TOKEN
        wire = import_optional_dependency(
            "stel.mcp_server.upstream_http", extra="mcp", feature="mcp-upstream"
        )
        reply = wire.call_tool(
            url=self._config.url,
            token=token,
            tool=tool,
            arguments=request.model_dump(
                mode="json",
                by_alias=True,
                exclude_none=True,
                exclude={*NEVER_SENT, *left_out},
            ),
            timeout_seconds=min(self._config.timeout_seconds, within_seconds),
            max_payload_bytes=self._max_response_bytes,
            may_be_absent=may_be_absent,
        )
        if isinstance(reply, UpstreamFailure):
            return reply
        return self._read(reply, response_type)

    def _token(self) -> ProtectedCredential | None:
        try:
            token = self._config.token_env.resolve()
        except CredentialResolutionError:
            return None
        # A character no header can carry would be refused by the HTTP client
        # in an error that quotes the header.
        usable = all("!" <= character <= "~" for character in token.reveal())
        return token if usable else None

    def _read(
        self, payload: Mapping[str, Any], response_type: type[ResponseT]
    ) -> ResponseT | UpstreamFailure:
        """The reply as this version's contract, or why it is not one.

        Read leniently: a field this version does not know is ignored, so a
        group server one additive field ahead still answers (ADR-0008).
        """
        if payload.get("schema_version") != MCP_CONTEXT_SCHEMA_VERSION:
            return UpstreamFailure.NOT_THE_CONTRACT
        size = len(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8", "replace"
            )
        )
        if size > self._max_response_bytes:
            return UpstreamFailure.TOO_LARGE
        response: ResponseT | None = None
        try:
            response = response_type.model_validate(payload, extra="ignore")
        except ValidationError:
            response = None
        if response is None:
            return UpstreamFailure.NOT_THE_CONTRACT
        if response.error is None:
            return response
        # An error carries nothing else, whatever came with it.
        message = response.error.message[:MAX_GROUP_MESSAGE_CHARS]
        return response_type(
            error=response.error.model_copy(update={"message": message})
        )
