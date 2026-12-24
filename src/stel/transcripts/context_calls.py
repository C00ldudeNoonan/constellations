"""Recognizing stel's own MCP calls inside a transcript (issues #380, #1017).

The reduction in #360 drops every tool result body, which is right for the
search corpus and wrong for exactly one case: a `search_context` call against
stel's own MCP server carries the retrieval judgment this project exists to
learn from — the query, the context ids that came back, and (with the prose
that follows) which of them the answer actually used.

This module is the narrow, structured exception. It keeps ids and a query
fingerprint, never result bodies and never — unless separately opted in — the
query text, mirroring `QueryLogConfig.capture_query_text`.

The other tools that return context (`get_document`, `get_context_lineage`,
`get_entity_neighbors`) carry no judgment, but a check over which group
context a session saw needs their ids (ADR-0083). They become a separate
`ContextRead`, so nothing that derives judgments ever meets one.

Recognition keys on the **response's own contract marker**
(`schema_version: mcp_context/v2`; v1 in older transcripts), not on the MCP
server's name: the server name is operator-chosen in client configuration, so matching it would
privilege one deployment's spelling and miss every other.

A call whose result cannot be read has no marker to key on. Dropping it would
hide a possible read, so it is recorded as a `ContextRead` with no ids, unless
its arguments or its result show that it was some other server's tool.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any, get_args

from ..append_log import query_fingerprint
from ..mcp_server.contracts import MCP_CONTEXT_SCHEMA_VERSION, MCPErrorCode
from .contract import (
    MODEL_NAME_PATTERN,
    ContextScope,
    ContextTool,
    IdsStatus,
    RequestedGroupModelStatus,
    RequestedScope,
)
from .events import ContextCall, ContextRead

# The tool whose calls carry a (query, returned ids) judgment. The others are
# recorded, but as reads: fetching an already-chosen document is not a
# retrieval to judge.
SEARCH_TOOL: ContextTool = "search_context"
_CONTEXT_TOOLS: tuple[ContextTool, ...] = get_args(ContextTool)

# Arguments the server requires of each tool. A same-named tool called with
# arguments that lack one is not stel's, or was refused before it read anything.
_REQUIRED_ARGUMENTS: dict[ContextTool, tuple[str, ...]] = {
    "search_context": ("model", "query"),
    "get_document": ("model", "document_id", "document_version_id"),
    "get_context_lineage": ("model", "reference_type", "reference_id"),
    "get_entity_neighbors": ("model",),
}

# A transcript is a record of calls already made, so one captured before the
# v2 bump still parses: the fields this module reads (ids, results, error) are
# the same in both versions (issue #812).
_RECOGNISED_SCHEMA_VERSIONS = frozenset({MCP_CONTEXT_SCHEMA_VERSION, "mcp_context/v1"})

# The only values copied out of a result body are ids and an error code, so
# each is checked against the shape stel's server produces: a 32-character
# lowercase hex id (`agent_context.make_chunk_id` / `make_context_id`) and an
# `MCPErrorCode` value. Anything else is result text, and result text is
# dropped (issue #972).
_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
_ERROR_CODES = frozenset(code.value for code in MCPErrorCode)

# A read's `model` and a search's `group_model` are the agent's own text, so
# each lands only when it is spelled as a stel model name.
_MODEL_PATTERN = re.compile(MODEL_NAME_PATTERN)


def parse_context_call(
    tool_name: str,
    args: dict[str, Any],
    result: Any,
    *,
    capture_query: bool,
) -> ContextCall | ContextRead | None:
    """The reduced record of one call to a stel context tool, or None when
    this is not one. `result` is the raw tool-result payload, None when the
    transcript holds none."""
    tool = _context_tool(tool_name)
    if tool is None:
        return None
    payload = _as_context_payload(result)
    if payload is None:
        if _is_another_servers_call(tool, args, result):
            return None
        return _unread(tool, args, "no_result" if result is None else "unreadable")
    if tool == SEARCH_TOOL:
        return _search_call(args, payload, capture_query=capture_query)
    return _read_call(tool, args, payload)


def _search_call(
    args: dict[str, Any], payload: dict[str, Any], *, capture_query: bool
) -> ContextCall:
    results = payload.get("results")
    rows = results if isinstance(results, list) else []
    context_ids: list[str] = []
    context_scopes: list[ContextScope] = []
    chunk_ids: list[str] = []
    chunk_scopes: list[ContextScope] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        scope = _scope(row)
        context_id = row.get("context_id")
        if _is_id(context_id):
            context_ids.append(context_id)
            context_scopes.append(scope)
        chunk_id = row.get("chunk_id")
        if _is_id(chunk_id):
            chunk_ids.append(chunk_id)
            chunk_scopes.append(scope)
    query = args.get("query")
    query_text = query if isinstance(query, str) else None
    model = args.get("model")
    error_code = _error_code(payload)
    requested_scope, group_model, group_model_status = _requested_sides(args)
    return ContextCall(
        model=model if isinstance(model, str) else None,
        # Fingerprinted with the same function and domain the MCP query log
        # uses, so a transcript row joins to a phase-1 log row directly.
        query_fingerprint=(
            query_fingerprint(query_text) if query_text is not None else None
        ),
        query_text=query_text if capture_query else None,
        returned_context_ids=tuple(context_ids),
        returned_chunk_ids=tuple(chunk_ids),
        cited_context_ids=(),
        # A failed call returned nothing because it failed, not because the
        # corpus had no match; only a successful empty result is a zero
        # result (Codex review).
        # Rows whose ids were refused still came back, so the count of rows,
        # not of kept ids, decides whether the retrieval was empty. Only a
        # mapping is a row: a bare string or number in `results` is not one.
        zero_results=error_code is None and not any(isinstance(row, dict) for row in rows),
        error_code=error_code,
        returned_context_scopes=tuple(context_scopes),
        returned_chunk_scopes=tuple(chunk_scopes),
        ids_status=_ids_status(
            results, ("context_id", "chunk_id"), failed=error_code is not None
        ),
        requested_scope=requested_scope,
        requested_group_model=group_model,
        requested_group_model_status=group_model_status,
    )


def _requested_sides(
    args: dict[str, Any],
) -> tuple[RequestedScope | None, str | None, RequestedGroupModelStatus | None]:
    """The `scope`, `group_model` and group model status a search asked for.

    All null when the arguments lack one the server requires. The server
    answered, so they were sent: the transcript's copy is what is missing (an
    unparseable one arrives here empty), and an argument absent from it was not
    necessarily omitted.
    """
    if any(name not in args for name in _REQUIRED_ARGUMENTS[SEARCH_TOOL]):
        return None, None, None
    scope: RequestedScope = "unrecognized"
    if "scope" not in args:
        scope = "omitted"
    elif args["scope"] == "personal":
        scope = "personal"
    elif args["scope"] == "group":
        scope = "group"
    # The server's own default is null, so passing null is leaving it out.
    if args.get("group_model") is None:
        return scope, None, "omitted"
    name = _model_name(args, "group_model")
    return scope, name, "unrecognized" if name is None else "named"


def _read_call(
    tool: ContextTool, args: dict[str, Any], payload: dict[str, Any]
) -> ContextRead:
    """The record of a readable response to one of the non-search tools.

    Each response is viewed as rows that name ids. The scope label sits where
    ADR-0082 puts it: on the document and neighbors responses themselves, and
    on the lineage record.
    """
    error_code = _error_code(payload)
    failed = error_code is not None
    document_keys = ("document_id", "document_version_id")
    labelled: Any = payload
    if tool == "get_document":
        rows = payload.get("chunks")
        status = _ids_status(rows, ("context_id", "chunk_id"), failed=failed)
        document_rows: Any = [payload]
        # An error response names no document, and that is not a gap.
        if not failed and _ids_status([payload], document_keys, failed=False) != "complete":
            status = "partial"
    elif tool == "get_context_lineage":
        labelled = payload.get("record")
        rows = document_rows = None if labelled is None else [labelled]
        status = _ids_status(
            rows, (*document_keys, "context_id", "chunk_id"), failed=failed
        )
    else:
        rows = document_rows = payload.get("edges")
        status = _ids_status(rows, (*document_keys, "context_id"), failed=failed)
    return ContextRead(
        tool=tool,
        model=_model_name(args, "model"),
        requested_document_id=_requested_id(tool, args, "document_id"),
        requested_document_version_id=_requested_id(tool, args, "document_version_id"),
        returned_document_ids=_ids(document_rows, "document_id"),
        returned_document_version_ids=_ids(document_rows, "document_version_id"),
        returned_context_ids=_ids(rows, "context_id"),
        returned_chunk_ids=_ids(rows, "chunk_id"),
        scope=_scope(labelled),
        ids_status=status,
        error_code=error_code,
    )


def _unread(tool: ContextTool, args: dict[str, Any], status: IdsStatus) -> ContextRead:
    """A call whose result says nothing readable about what it returned."""
    return ContextRead(
        tool=tool,
        model=_model_name(args, "model"),
        requested_document_id=_requested_id(tool, args, "document_id"),
        requested_document_version_id=_requested_id(tool, args, "document_version_id"),
        returned_document_ids=(),
        returned_document_version_ids=(),
        returned_context_ids=(),
        returned_chunk_ids=(),
        scope="unknown",
        ids_status=status,
        error_code=None,
    )


def _is_another_servers_call(
    tool: ContextTool, args: dict[str, Any], result: Any
) -> bool:
    """True when a call with an unrecognized result is shown not to be stel's.

    Empty arguments prove nothing: that is also what unparseable ones become.
    """
    if args and any(name not in args for name in _REQUIRED_ARGUMENTS[tool]):
        return True
    return any(
        isinstance(marker := decoded.get("schema_version"), str)
        and not marker.startswith("mcp_context/")
        for decoded in _decoded_objects(result)
    )


def _ids_status(rows: Any, keys: tuple[str, ...], *, failed: bool) -> IdsStatus:
    """Whether every row gave a valid id under every key. A failed call may
    carry no rows at all; a successful one always carries the list."""
    if rows is None and failed:
        return "complete"
    if not isinstance(rows, list):
        return "partial"
    whole = all(
        isinstance(row, dict) and all(_is_id(row.get(key)) for key in keys)
        for row in rows
    )
    return "complete" if whole else "partial"


def _ids(rows: Any, key: str) -> tuple[str, ...]:
    """The distinct valid ids under `key`, in order: many edges can cite one
    passage."""
    if not isinstance(rows, list):
        return ()
    values = (row.get(key) for row in rows if isinstance(row, dict))
    return tuple(dict.fromkeys(value for value in values if _is_id(value)))


def _requested_id(tool: ContextTool, args: dict[str, Any], key: str) -> str | None:
    value = args.get(key) if tool == "get_document" else None
    return value if _is_id(value) else None


def _model_name(args: dict[str, Any], key: str) -> str | None:
    model = args.get(key)
    if isinstance(model, str) and _MODEL_PATTERN.fullmatch(model):
        return model
    return None


def _scope(labelled: Any) -> ContextScope:
    """The response's own scope label, `unknown` unless it is exactly one of
    the two ADR-0082 defines."""
    value = labelled.get("scope") if isinstance(labelled, dict) else None
    if value == "personal":
        return "personal"
    if value == "group":
        return "group"
    return "unknown"


def cited_ids(prose: str, candidates: tuple[str, ...]) -> tuple[str, ...]:
    """Which returned ids the assistant's answer actually names.

    A mechanical substring test over opaque 32-hex ids, deliberately: a model
    judging its own citations is the self-reinforcement trap #329 rule 2
    names. Order follows `candidates` so the result is deterministic.
    """
    if not prose:
        return ()
    return tuple(
        candidate for candidate in candidates if candidate and candidate in prose
    )


def _error_code(payload: dict[str, Any]) -> str | None:
    """The MCP error code of a failed context response, else None.

    An error response still declares `mcp_context/v2` and carries empty
    `results`, so without this a denied or timed-out call would be recorded as
    a genuine zero-result retrieval.
    """
    error = payload.get("error")
    if error is None:
        return None
    if isinstance(error, dict):
        code = error.get("code")
        if isinstance(code, str) and code in _ERROR_CODES:
            return code
    return "unknown"


def _is_id(value: Any) -> bool:
    return isinstance(value, str) and _ID_PATTERN.fullmatch(value) is not None


def _context_tool(tool_name: str) -> ContextTool | None:
    # Claude Code namespaces MCP tools as `mcp__<server>__<tool>`; other
    # harnesses pass the bare name. Both end in the tool's own name.
    for tool in _CONTEXT_TOOLS:
        if tool_name == tool or tool_name.endswith(f"__{tool}"):
            return tool
    return None


def _as_context_payload(result: Any) -> dict[str, Any] | None:
    """`result` parsed as an mcp_context/v2 response, or None."""
    for decoded in _decoded_objects(result):
        marker = decoded.get("schema_version")
        # A list or dict marker is unhashable, so test the type before membership.
        if isinstance(marker, str) and marker in _RECOGNISED_SCHEMA_VERSIONS:
            return decoded
    return None


def _decoded_objects(result: Any) -> Iterable[dict[str, Any]]:
    """The JSON objects in a tool result.

    Handles the three shapes one travels in: a JSON string, an already-decoded
    object, and the list of `{"type": "text"}` blocks MCP results usually
    arrive as.
    """
    if isinstance(result, list):
        parts = [block.get("text") for block in result if isinstance(block, dict)]
    else:
        parts = [result]
    for part in parts:
        decoded = _decoded(part) if isinstance(part, str) else part
        if isinstance(decoded, dict):
            yield decoded


def _decoded(text: str) -> Any:
    stripped = text.strip()
    if not stripped.startswith("{"):
        return None
    # The text is untrusted: one nested deeply enough raises RecursionError.
    try:
        return json.loads(stripped)
    except (ValueError, RecursionError):
        return None
