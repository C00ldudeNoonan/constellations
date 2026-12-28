"""The transcript/v1 landing contract (issue #360).

One JSON document per agent session (for Codex, per thread; for a Claude Code
subagent, when asked for, its own), written into a landing directory that an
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
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# v1.1 adds `TranscriptExchange.context_calls` (issue #380). Additive: v1
# documents are still valid, and readers that ignore the field are unaffected.
# v1.2 adds `TranscriptExchange.context_reads`, and the scopes and `ids_status`
# of a `TranscriptContextCall` (issue #1017). Additive again: each new field is
# null in an older document, meaning "not recorded", never "nothing to record".
# v1.3 adds `TranscriptDocument.repository` and `.workflows` (issue #1038), so a
# sharing rule can match on them (ADR-0083). Additive, null when not recorded.
# v1.4 adds `TranscriptDocument.session_group_id` (issue #1052), when a Codex
# document's `session_id` became its thread's own id. Additive, null when not
# recorded.
# v1.5 adds `TranscriptContextCall.requested_scope`, `.requested_group_model`
# and `.requested_group_model_status` (issue #1056): which index a hit came
# from, and which were searched, depends on what the call asked. Additive, null
# when not recorded; an argument the call left out is `omitted`, not null.
# v1.6 adds `TranscriptDocument.parent_session_id` (issue #1088). Only a Claude
# Code subagent's document was ever written as v1.6 (ADR-0094).
# v1.7 adds `TranscriptDocument.usage` and `.models` (issue #1094), and
# `files_edited` on a document and its exchanges (issue #1095). Additive, null
# when not recorded. Every document is written as v1.7, subagents included
# (ADR-0097).
# v1.8 adds `TranscriptDocument.involved_session_ids` and `.automatic_review`
# (issue #1115), which a check over everything a session read needs (ADR-0093),
# and a Codex thread's document now records its `parent_session_id`. Additive,
# null when not recorded.
TRANSCRIPT_SCHEMA_VERSION = "transcript/v1.8"

_PARENT_VERSIONS = ("transcript/v1.6", "transcript/v1.7", "transcript/v1.8")

Harness = Literal["claude-code", "codex"]

# Which side of a personal server's merged context an id came from (ADR-0082).
# `unknown` is a response that did not say. It is never a guess, so a reader
# that must not leak group context has to treat it as possibly `group`.
ContextScope = Literal["personal", "group", "unknown"]

# What a `search_context` call passed as `scope`. `omitted` means the server
# applied its default, `personal`; `unrecognized` is any other value, which is
# not copied. Null, where a field allows it, means not recorded.
RequestedScope = Literal["personal", "group", "omitted", "unrecognized"]

# The same for `group_model`. `unrecognized` is a value not spelled as a stel
# model name: a group model was asked, but which one is not known.
RequestedGroupModelStatus = Literal["named", "omitted", "unrecognized"]

# A stel model name (`config.identifiers`) within the request contract's 128
# characters. Model names come from the agent's own arguments.
MODEL_NAME_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]{0,127}$"

# The name of a language model as a harness records it, such as
# `claude-sonnet-5-6`, or a cloud's path or ARN for one.
LANGUAGE_MODEL_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:/@\[\]-]{0,199}$"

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


# How a session's repository identity was obtained (issue #1038):
#   transcript  the harness recorded the remote when the session ran (Codex);
#   checkout    read from the local checkout's git config at conversion time,
#               which can since have been moved, deleted or re-pointed.
RepositorySource = Literal["transcript", "checkout"]

# Why `identity` is or is not set. Every value but `known` is unknown, never a
# non-match: a rule that matches on the repository must treat it as possibly
# any repository.
RepositoryStatus = Literal[
    "known",
    "no_directory",
    "missing_directory",
    "not_a_repository",
    "no_remote",
    "several_remotes",
    "unrecognized_remote",
    "unreadable",
    "several_repositories",
]

# `github.com/acme/platform`: a lowercase host and one or more path segments,
# never a scheme, user, password, token or port.
REPOSITORY_IDENTITY_PATTERN = (
    r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*"
    r"(?:/[a-z0-9_.~-]+)+$"
)

# What started or steered a session (issue #1038). See `TranscriptWorkflow`.
WorkflowKind = Literal["scheduled", "slash_command", "skill"]

WORKFLOW_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9:._-]{0,127}$"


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

    `requested_*` are what the call asked for (issue #1056). `model` names the
    group's model when `requested_scope` is `group`, and this server's own
    otherwise, with `requested_group_model` the group model searched beside it.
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
    # Scope and status are null together: a document older than v1.5, or a call
    # whose arguments could not be read. The name is set only when `named`.
    requested_scope: RequestedScope | None = None
    requested_group_model: str | None = Field(default=None, pattern=MODEL_NAME_PATTERN)
    requested_group_model_status: RequestedGroupModelStatus | None = None

    @model_validator(mode="after")
    def _request_is_recorded_whole(self) -> Self:
        if (self.requested_scope is None) != (self.requested_group_model_status is None):
            raise ValueError("a request's scope and group model are recorded together")
        named = self.requested_group_model_status == "named"
        if (self.requested_group_model is not None) != named:
            raise ValueError("a requested group model is set exactly when its status is named")
        return self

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


class TranscriptRepository(BaseModel):
    """Which repository a session worked in (issue #1038).

    `identity` is set only when `status` is `known`. It is normalized so the
    HTTPS and SSH remotes of one repository give one value, and it never holds
    the user, password or token a remote URL can embed: those are dropped
    before the value exists. `source` is null only for `no_directory`, where
    there was nothing to read.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    identity: str | None = Field(pattern=REPOSITORY_IDENTITY_PATTERN)
    status: RepositoryStatus
    source: RepositorySource | None

    @model_validator(mode="after")
    def _identity_only_when_known(self) -> Self:
        if (self.identity is not None) != (self.status == "known"):
            raise ValueError("a repository identity is set exactly when its status is known")
        if (self.source is None) != (self.status == "no_directory"):
            raise ValueError("a repository source is null exactly when there was no directory")
        return self


class TranscriptWorkflow(BaseModel):
    """One named workflow the session ran (issue #1038).

    - `scheduled`: the session was started by a schedule. Claude Code's
      `<scheduled-task name=...>` prompt; Codex's automation, named by its
      `Automation ID`.
    - `slash_command`: a prompt that invoked a slash command (Claude Code).
      A skill the person invoked by its slash name is recorded here too: the
      transcript does not tell the two apart.
    - `skill`: the agent loaded a skill with Claude Code's `Skill` tool.

    `name` is null when the transcript shows the workflow ran but its name was
    not a plain identifier: unknown, never a guess. `exchange_ordinal` is the
    first exchange it appeared in; each kind and name is listed once.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: WorkflowKind
    name: str | None = Field(pattern=WORKFLOW_NAME_PATTERN)
    exchange_ordinal: int


class TranscriptUsage(BaseModel):
    """The tokens of the replies in one document's transcript (issue #1094).

    Each reply is counted once, however many records it spans. `output_tokens`
    includes reasoning. `new_input_tokens` is input the model read afresh, what
    it wrote to the prompt cache included; `cache_read_tokens` is the rest. A
    field is null when any reply did not record it, never a partial sum.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    output_tokens: int | None = Field(ge=0)
    new_input_tokens: int | None = Field(ge=0)
    cache_read_tokens: int | None = Field(ge=0)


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
    # The files of `files_touched` that one of the harness's own editing tools
    # changed. Null means not recorded: a document older than v1.7, or a Codex
    # patch whose files the rollout does not name. Empty means none was.
    files_edited: tuple[str, ...] | None = None
    context_calls: tuple[TranscriptContextCall, ...] = ()
    # Null in a document older than v1.2, which could not record these; an
    # empty tuple means the exchange made no such call.
    context_reads: tuple[TranscriptContextRead, ...] | None = None


class TranscriptDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[
        "transcript/v1",
        "transcript/v1.1",
        "transcript/v1.2",
        "transcript/v1.3",
        "transcript/v1.4",
        "transcript/v1.5",
        "transcript/v1.6",
        "transcript/v1.7",
        "transcript/v1.8",
    ] = TRANSCRIPT_SCHEMA_VERSION
    harness: Harness
    # Unique per document: the session's id for Claude Code, the thread's for
    # Codex, where one session can hold several threads. A Claude Code
    # subagent's is `<session id>-agent-<agent id>`.
    session_id: str = Field(pattern=SESSION_ID_PATTERN)
    # The id a Codex session's main, subagent and forked threads share. Equal
    # to `session_id` on the main thread. On a Claude Code subagent, the id of
    # the session it ran in, however deeply nested. Null means not recorded: a
    # document older than v1.4, a rollout that has none, or a Claude Code
    # session's own document.
    session_group_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)
    # The `session_id` of the document that started this one: the session's, or
    # another subagent's or thread's. Null on a Claude Code subagent or a Codex
    # thread means the harness's files did not say, and a Codex thread older
    # than v1.8 never says. A Claude Code session's own document has none. No
    # document older than v1.6 may set it.
    parent_session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)
    # The `session_id` of every other document whose thread this transcript
    # shows it started or exchanged messages with: a Claude Code subagent, a
    # Codex thread. Sorted. Whether those documents were landed is not said.
    # Empty means the transcript shows none. Null means not recorded: a document
    # older than v1.8, or a launch whose thread the transcript does not name.
    # Only a list lets a reader conclude that no other thread was involved, and
    # then only when `automatic_review` is false.
    involved_session_ids: (
        tuple[Annotated[str, Field(pattern=SESSION_ID_PATTERN)], ...] | None
    ) = None
    # Whether Codex's automatic approval reviewer was on at any time. It runs in
    # threads of its own, which this document's transcript neither names nor
    # counts, so they are never in `involved_session_ids`. False for Claude
    # Code, which has no such threads. Null means not recorded: a document older
    # than v1.8, or a rollout without its settings.
    automatic_review: bool | None = None
    source_path: str
    project_path: str | None
    git_branch: str | None
    # Null in a document older than v1.3: not recorded. An empty `workflows`
    # means the transcript showed none; for a harness whose transcript cannot
    # show one (a Codex rollout without `thread_source`) it stays null.
    repository: TranscriptRepository | None = None
    workflows: tuple[TranscriptWorkflow, ...] | None = None
    started_at: datetime | None
    ended_at: datetime | None
    exchange_count: int
    tools_used: tuple[str, ...]
    files_touched: tuple[str, ...]
    # Every exchange's together, and null when any exchange's is.
    files_edited: tuple[str, ...] | None = None
    # This document's own replies. A subagent's or another thread's are in its
    # own document; a session continued under a new id, or a fork, can repeat
    # replies of the one it came from. Null, like `models`, when not recorded.
    usage: TranscriptUsage | None = None
    models: tuple[Annotated[str, Field(pattern=LANGUAGE_MODEL_PATTERN)], ...] | None = None
    text: str
    exchanges: tuple[TranscriptExchange, ...]

    @model_validator(mode="after")
    def _parent_needs_its_version(self) -> Self:
        if self.parent_session_id is not None and self.schema_version not in _PARENT_VERSIONS:
            raise ValueError("parent_session_id needs transcript/v1.6 or later")
        return self

    @model_validator(mode="after")
    def _involved_threads_need_their_version(self) -> Self:
        recorded = self.involved_session_ids is not None or self.automatic_review is not None
        if recorded and self.schema_version != "transcript/v1.8":
            raise ValueError(
                "involved_session_ids and automatic_review need transcript/v1.8 or later"
            )
        return self
