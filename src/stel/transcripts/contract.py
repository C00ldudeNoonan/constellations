"""The transcript/v1 landing contract (issue #360).

One JSON document per agent session, written into a landing directory that an
ordinary local source then consumes through the json backend. The rendered
`text` carries the whole reduced session with one `## [<ordinal>] <prompt>`
markdown heading per exchange, so the existing chunk splitter attributes every
chunk to the exchange that produced it; `exchanges` carries the structured
metadata a chunk-grain wrapper joins back by that ordinal.

This shape is an explicit versioned contract: additions bump the minor
version, incompatible changes bump `transcript/v<N>`.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# v1.1 adds `TranscriptExchange.context_calls` (issue #380). Additive: v1
# documents are still valid, and readers that ignore the field are unaffected.
# v1.2 adds `TranscriptExchange.context_reads`, and the scopes and `ids_status`
# of a `TranscriptContextCall` (issue #1017). Additive again: each new field is
# null in an older document, meaning "not recorded", never "nothing to record".
TRANSCRIPT_SCHEMA_VERSION = "transcript/v1.2"

Harness = Literal["claude-code", "codex"]

# Which side of a personal server's merged context an id came from (ADR-0082).
# `unknown` is a response that did not say. It is never a guess, so a reader
# that must not leak group context has to treat it as possibly `group`.
ContextScope = Literal["personal", "group", "unknown"]

# Whether a record lists every id its response returned:
#   complete    it does (a failed call that returned no ids included);
#   partial     something came back whose id was missing or refused;
#   unreadable  there was a result, but not a whole stel response (truncated,
#               saved to a file by the harness, or a plain-text error);
#   no_result   the transcript holds no result for the call.
# Only `complete` lets a reader conclude that no other id was involved.
IdsStatus = Literal["complete", "partial", "unreadable", "no_result"]

ContextTool = Literal[
    "search_context", "get_document", "get_context_lineage", "get_entity_neighbors"
]

# The session id comes from inside the transcript file and names the landing
# file, so it is untrusted input that reaches a filesystem path (issue #966).
# Both harnesses write UUIDs; anything with a separator, a dot, whitespace or
# non-ASCII is refused rather than sanitized, so two hostile ids can never
# collapse onto one landing name.
SESSION_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$"
_SESSION_ID = re.compile(SESSION_ID_PATTERN)


def is_plain_session_id(session_id: str) -> bool:
    """True when `session_id` is safe to use as part of a landing file name."""
    return _SESSION_ID.fullmatch(session_id) is not None


class TranscriptContextCall(BaseModel):
    """One stel `search_context` call the exchange made (issue #380).

    The retrieval judgment in reduced form: which ids came back, and which of
    them the answer went on to name, or the MCP error code if the call
    failed. `query_fingerprint` uses the
    same function and domain as the MCP query log, so a transcript row joins
    to a served-side log row. `query_text` is null unless the converter was
    run with query capture opted in.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str | None
    query_fingerprint: str | None
    query_text: str | None
    returned_context_ids: tuple[str, ...]
    returned_chunk_ids: tuple[str, ...]
    cited_context_ids: tuple[str, ...]
    # True only for a call that succeeded and matched nothing. A call that
    # failed carries `error_code` instead and is neither a relevant judgment
    # nor a hard negative.
    zero_results: bool
    error_code: str | None = None
    # One scope per entry of the id tuple it is named for, in the same order.
    # Null, like `ids_status`, in a document older than v1.2.
    returned_context_scopes: tuple[ContextScope, ...] | None = None
    returned_chunk_scopes: tuple[ContextScope, ...] | None = None
    ids_status: IdsStatus | None = None

    @model_validator(mode="after")
    def _scopes_align_with_ids(self) -> Self:
        pairs = (
            (self.returned_context_scopes, self.returned_context_ids),
            (self.returned_chunk_scopes, self.returned_chunk_ids),
        )
        if any(scopes is not None and len(scopes) != len(ids) for scopes, ids in pairs):
            raise ValueError("returned scopes must match the returned ids one to one")
        return self


class TranscriptContextRead(BaseModel):
    """One stel call that put context in front of the session but is not a
    retrieval to judge (issue #1017).

    Kept apart from `context_calls`, whose readers derive retrieval judgments
    and number the calls by position. It exists so a check over the group
    context a session used (ADR-0083) can see all of it:

    - `get_document` returns a document's text.
    - `get_context_lineage` returns a record's source, citation and entities.
    - `get_entity_neighbors` returns entities, relations and citations.
    - `search_context` appears here only when its result could not be read, so
      it cannot be a `TranscriptContextCall`.

    `list_context_models` is not recorded: it returns no context id.

    `requested_*` are what the agent asked `get_document` for, null for the
    other tools or when the value was not a stel id. `scope` is the response's
    own label and covers every returned id: these responses carry one label,
    not one per id. No document text, title, attribute or search term lands.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool: ContextTool
    model: str | None
    requested_document_id: str | None
    requested_document_version_id: str | None
    returned_document_ids: tuple[str, ...]
    returned_document_version_ids: tuple[str, ...]
    returned_context_ids: tuple[str, ...]
    returned_chunk_ids: tuple[str, ...]
    scope: ContextScope
    ids_status: IdsStatus
    error_code: str | None


class TranscriptExchange(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ordinal: int
    # The `## [<ordinal>] <first prompt line>` heading exactly as rendered in
    # `text` (without the leading `## `), unique within the session by the
    # ordinal prefix — identical prompts must not collide the join key.
    heading: str
    started_at: datetime | None
    ended_at: datetime | None
    prompt_chars: int
    prompt_truncated: bool
    assistant_chars: int
    tool_calls: int
    tool_errors: int
    tools_used: tuple[str, ...]
    files_touched: tuple[str, ...]
    context_calls: tuple[TranscriptContextCall, ...] = ()
    # Null in a document older than v1.2, which could not record these; an
    # empty tuple means the exchange made no such call.
    context_reads: tuple[TranscriptContextRead, ...] | None = None


class TranscriptDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["transcript/v1", "transcript/v1.1", "transcript/v1.2"] = (
        TRANSCRIPT_SCHEMA_VERSION
    )
    harness: Harness
    session_id: str = Field(pattern=SESSION_ID_PATTERN)
    source_path: str
    project_path: str | None
    git_branch: str | None
    started_at: datetime | None
    ended_at: datetime | None
    exchange_count: int
    tools_used: tuple[str, ...]
    files_touched: tuple[str, ...]
    text: str
    exchanges: tuple[TranscriptExchange, ...]
