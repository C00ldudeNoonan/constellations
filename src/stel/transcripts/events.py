"""Neutral in-memory model of one agent session, shared by harness parsers.

Each parser reduces its harness's transcript format to this small vocabulary;
exchange assembly, reduction accounting, and markdown rendering happen once in
`convert` regardless of harness (issue #360).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .contract import (
    WORKFLOW_NAME_PATTERN,
    ContextScope,
    ContextTool,
    Harness,
    IdsStatus,
    RequestedGroupModelStatus,
    RequestedScope,
    TranscriptRepository,
    TranscriptUsage,
    WorkflowKind,
)

_WORKFLOW_NAME = re.compile(WORKFLOW_NAME_PATTERN)


@dataclass(frozen=True)
class UserTurn:
    """One real user prompt. Seals the previous exchange and opens the next."""

    text: str
    timestamp: datetime | None


@dataclass(frozen=True)
class AssistantProse:
    """Assistant text output. Thinking blocks and tool exhaust never get here."""

    text: str
    timestamp: datetime | None


@dataclass(frozen=True)
class ContextCall:
    """The reduced record of one stel `search_context` call (issue #380).

    The single structured exception to the tool-result reduction: ids and a
    query fingerprint survive so a retrieval judgment can be derived, while
    result bodies never do. `query_text` is None unless the operator opted in,
    mirroring `QueryLogConfig.capture_query_text`. `cited_context_ids` is
    filled in during exchange assembly, once the prose that follows the call
    is known.
    """

    model: str | None
    query_fingerprint: str | None
    query_text: str | None
    returned_context_ids: tuple[str, ...]
    returned_chunk_ids: tuple[str, ...]
    cited_context_ids: tuple[str, ...]
    zero_results: bool
    # The MCP error code when the call failed, else None. A failed search is
    # not an empty one: conflating them would poison the zero-result rate,
    # which is the cheapest retrieval-quality signal there is (Codex review).
    error_code: str | None
    # Aligned with the id tuple each is named for.
    returned_context_scopes: tuple[ContextScope, ...]
    returned_chunk_scopes: tuple[ContextScope, ...]
    ids_status: IdsStatus
    # What the call asked for; see `contract.TranscriptContextCall`.
    requested_scope: RequestedScope | None
    requested_group_model: str | None
    requested_group_model_status: RequestedGroupModelStatus | None


@dataclass(frozen=True)
class ContextRead:
    """The reduced record of a stel call that is not a retrieval to judge
    (issue #1017); see `contract.TranscriptContextRead`, its landing shape."""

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


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation, already reduced: never argument values or result
    bodies — only the fingerprint, the file paths named by known file-bearing
    argument keys, and the outcome accounting.

    `context` is the one exception: a call to one of stel's context tools also
    carries its reduced record (issues #380 and #1017).
    """

    name: str
    args_fingerprint: str
    files: tuple[str, ...]
    # The files this call changed: only an editing tool's, and only when the
    # transcript shows it ran without an error. None when it may have changed
    # files the transcript does not name.
    files_edited: tuple[str, ...] | None
    # None when the transcript carries no verdict for this call.
    ok: bool | None
    result_bytes: int | None
    timestamp: datetime | None
    context: ContextCall | ContextRead | None = None


@dataclass(frozen=True)
class FileChange:
    """Files a harness reports a tool acted on, apart from the call itself
    (issue #1095). `files_edited` is empty when the change did not go through."""

    files: tuple[str, ...]
    files_edited: tuple[str, ...]
    timestamp: datetime | None


@dataclass(frozen=True)
class WorkflowStart:
    """A workflow the session ran (issue #1038); see
    `contract.TranscriptWorkflow`. `name` is None when the transcript named it
    with something other than a plain identifier."""

    kind: WorkflowKind
    name: str | None
    timestamp: datetime | None


SessionEvent = UserTurn | AssistantProse | ToolCall | FileChange | WorkflowStart


@dataclass(frozen=True)
class ParsedSession:
    harness: Harness
    session_id: str
    # See `contract.TranscriptDocument.session_group_id`.
    session_group_id: str | None
    # A Claude Code subagent's file, which lands as its own document; see
    # `contract.TranscriptDocument.parent_session_id` for the parent.
    is_subagent: bool
    parent_session_id: str | None
    source_path: Path
    project_path: str | None
    git_branch: str | None
    events: tuple[SessionEvent, ...]
    # Every distinct working directory the transcript records, in order of
    # first appearance; the repository is read from these when the transcript
    # did not record one itself (issue #1038).
    directories: tuple[str, ...]
    # The repository as the harness recorded it, or None when it recorded
    # none (Claude Code never does).
    repository: TranscriptRepository | None
    # False when this transcript's format cannot show a workflow, so finding
    # none would not mean there was none.
    records_workflows: bool
    # See `contract.TranscriptDocument`; None when not recorded.
    usage: TranscriptUsage | None
    models: tuple[str, ...] | None
    involved_session_ids: tuple[str, ...] | None
    automatic_review: bool | None


def workflow_name(raw: str) -> str | None:
    """`raw` as a workflow name, or None when it is not a plain identifier."""
    name = raw.strip().removeprefix("/")
    return name if _WORKFLOW_NAME.fullmatch(name) else None


# Tool-argument keys that name a file being read or written. Deterministic
# allow-list, never path guessing: a wrong guess would put noise in the best
# search filter this corpus has (issue #360 §2).
FILE_ARGUMENT_KEYS = ("file_path", "notebook_path")


def file_arguments(args: dict[str, object]) -> tuple[str, ...]:
    files = []
    for key in FILE_ARGUMENT_KEYS:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            files.append(value)
    return tuple(files)


def parse_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    # fromisoformat has no non-raising variant; harness timestamps are
    # untrusted input, and an unparseable one degrades to None by design.
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
