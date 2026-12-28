"""Parser for Claude Code session transcripts (issue #360).

Format: one JSON object per line under `~/.claude/projects/<slug>/<id>.jsonl`.
The format is unversioned and carries many auxiliary record types
(`attachment`, `system`, `queue-operation`, title records, …), so this parser
is tolerant by contract: unknown types, unparseable lines, and missing fields
skip rather than fail. Only `user` and `assistant` records become events, and
of those, sidechain (subagent) and meta records are dropped from a session's
own file.

Identity (issue #1099). A session's file is named by its own id. Its records
are not enough: a session continued under a new id can open with a copy of the
first one's records, the first one's `sessionId` included. A file renamed since
has the id its last records carry, because the copy comes first.

Subagents (issue #1088). Each writes `<project>/<session>/subagents/
agent-<id>.jsonl`, every conversation record of it flagged `isSidechain` and
carrying the `sessionId` of the session it ran in. That holds for a subagent
started by another subagent too, and all of a session's files sit in the one
flat directory, so neither says who started it. The `agent-<id>.meta.json`
beside it does: `spawnDepth` is 1 when the session did, and `parentAgentId`
names the subagent that did otherwise. Without that file the parent is unknown.
`parse_claude_subagent` reads these with the same reduction; nothing reads them
unless asked to.

Reduction happens here because this is the last code that sees the raw file:
tool results contribute only an error flag and a byte count, tool arguments
only a fingerprint plus known file-bearing argument values, and thinking
blocks are dropped entirely.

Some output reaches the file as an ordinary user turn rather than as a tool
result, so the same drop rule is applied to it by shape (issue #972). Each of
these is dropped whole, wherever it appears in a user turn's text:

* `<bash-input>`, `<bash-stdout>`, `<bash-stderr>`: a `!` shell command and
  its output;
* `<local-command-stdout>`, `<local-command-stderr>`: a slash command's
  output;
* `<task-notification>`: a background task's or subagent's completion, whose
  summary and result are tool output.

A record flagged `isCompactSummary` is dropped entirely: it is a
model-written summary of the turns before it, tool output included.

Workflows (issue #1038), as Claude Code writes them:

* a scheduled task's prompt opens with `<scheduled-task name="..."
  file="...">` and its record has `origin.subkind: scheduled-trigger`. Only
  the name is kept; `file` is a local path;
* a slash command's prompt opens with `<command-message>` and
  `<command-name>/<name></command-name>`. Its `<command-args>` are not a
  workflow name and are not read here;
* the agent loading a skill is a `Skill` tool call whose `input.skill` names
  it.

Usage (issue #1094). A reply is written as one record per content block, each
carrying the reply's `message.id` and `message.usage`, so usage is counted once
per id: one machine's files held about two records for each reply. The repeats
are equal, but for a rare earlier one with fewer output tokens, so the largest
is taken. A record whose model is `<synthetic>` was written by Claude Code
itself and is no reply.

Involved threads (issue #1115). The result of a call that started a subagent is
a record whose `toolUseResult.agentId` names it, whatever the tool is called.
That record's `sessionId` is the session the subagent ran in, which is another
session's when the exchange was copied from the one this session continues. On
one machine, 1,982 of 1,987 `Agent` calls had such a result; the other five had
failed, and one of those had started a subagent all the same. So a call to a
launching tool whose result names no subagent leaves the list unknown. A
subagent's own file names none that way: there the `agent-<id>.meta.json` of
each subagent it started names it, by `parentAgentId` and `toolUseId`.

The transcript records the working directory (`cwd`) but no git remote, so
the repository is read from the checkout at conversion (see `repository`).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..hashing import canonical_fingerprint
from ..paths import entry_is_link
from .context_calls import parse_context_call
from .contract import Harness, is_plain_session_id
from .events import (
    AssistantProse,
    ParsedSession,
    SessionEvent,
    ToolCall,
    UserTurn,
    WorkflowStart,
    file_arguments,
    parse_timestamp,
    workflow_name,
)
from .reading import open_transcript
from .repository import small_text
from .usage import ReplyTokens, language_models, token_count, total_usage

HARNESS: Harness = "claude-code"

# Wrappers whose content is shell, command or task output (see the module
# docstring). The drop runs from the first opening tag to the *last* closing
# tag: the output inside is arbitrary text, and output that prints a closing
# tag itself (a grep over transcripts, a subagent quoting one) must not end its
# wrapper early and leak the rest. With no closing tag the drop runs to the end
# of the text: a torn record must not leak the output it was cut from.
_OUTPUT_WRAPPERS = (
    "bash-input",
    "bash-stdout",
    "bash-stderr",
    "local-command-stdout",
    "local-command-stderr",
    "task-notification",
)
_OUTPUT_OPEN = re.compile(r"<(?:" + "|".join(_OUTPUT_WRAPPERS) + r")>")
_OUTPUT_CLOSE = re.compile(r"</(?:" + "|".join(_OUTPUT_WRAPPERS) + r")>")

# Harness-injected reminders can precede a scheduled task's own tag.
_LEADING_REMINDERS = re.compile(r"^(?:\s*<system-reminder>.*?</system-reminder>)*\s*", re.S)
_SCHEDULED_TAG = re.compile(r"<scheduled-task\b([^>]*)>")
_SCHEDULED_NAME = re.compile(r'\bname="([^"]*)"')
_COMMAND = re.compile(
    r"^\s*(?:<command-message>[^<]*</command-message>\s*)?"
    r"<command-name>([^<]*)</command-name>"
)
_SCHEDULED_SUBKIND = "scheduled-trigger"
_SKILL_TOOL = "Skill"
_EDITING_TOOLS = frozenset({"Edit", "MultiEdit", "NotebookEdit", "Write"})
_SYNTHETIC_MODEL = "<synthetic>"

# The name Claude Code gives a session's file: the session's id, a UUID.
_SESSION_FILE = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")

_SUBAGENT_DIRECTORY = "subagents"
_SUBAGENT_PREFIX = "agent-"
_SUBAGENT_META = ".meta.json"
# The tools that start a subagent, as Claude Code has named them. Used only to
# notice a launch that names no subagent; one that does is found by its result.
_LAUNCH_TOOLS = frozenset({"Agent", "Task"})


def parse_claude_code(
    path: Path, *, capture_query: bool = False
) -> ParsedSession | None:
    """Parse one session file, or None when it holds no conversation."""
    return _parse(path, capture_query=capture_query, subagent=False, started={})


def is_subagent_file(path: Path) -> bool:
    """Whether `path` is where Claude Code writes a subagent's transcript."""
    # Absolute, not resolved: resolving would follow a link.
    return (
        path.absolute().parent.name == _SUBAGENT_DIRECTORY
        and path.name.startswith(_SUBAGENT_PREFIX)
        and path.suffix == ".jsonl"
    )


def parse_claude_subagent(
    path: Path, *, capture_query: bool = False
) -> ParsedSession | None:
    """Parse one subagent file (see `is_subagent_file`) as a document of its
    own, or None when it holds no conversation."""
    agent_id = path.stem.removeprefix(_SUBAGENT_PREFIX)
    session = _parse(
        path, capture_query=capture_query, subagent=True, started=_started_by(path, agent_id)
    )
    if session is None:
        return None
    started_in = session.session_id
    return replace(
        session,
        session_id=_subagent_id(started_in, agent_id),
        session_group_id=started_in,
        parent_session_id=_subagent_parent(path, started_in),
    )


def is_copied_subagent(session: ParsedSession) -> bool:
    """Whether a subagent's file sits under a session other than its own.

    Claude Code copies the subagents of a session it continues under a new id,
    records unchanged and without the `.meta.json`. The copy is the same
    subagent again, under a session that did not start it.
    """
    directory = session.source_path.absolute().parent.parent.name
    return session.is_subagent and session.session_group_id != directory


def _subagent_id(session_id: str, agent_id: str) -> str:
    # The session is part of the id: nothing says an agent id is unique across
    # sessions, and an agent id alone could name a session's own document.
    return f"{session_id}-{_SUBAGENT_PREFIX}{agent_id}"


def _subagent_parent(path: Path, session_id: str) -> str | None:
    """The document id of what started the subagent, or None when the
    `.meta.json` beside its file does not say."""
    text = small_text(path.with_suffix(".meta.json"))
    if text is None:
        return None
    try:
        meta = json.loads(text)
    except ValueError:
        return None
    if not isinstance(meta, dict):
        return None
    agent = meta.get("parentAgentId")
    if agent is not None:
        parent = _subagent_id(session_id, agent) if isinstance(agent, str) and agent else None
        return parent if parent is not None and is_plain_session_id(parent) else None
    # Deeper than 1 without a `parentAgentId`: some subagent did, unnamed.
    return session_id if meta.get("spawnDepth") == 1 else None


def _started_by(path: Path, agent_id: str) -> dict[str, str]:
    """Call id -> agent id, for each subagent beside `path` whose `.meta.json`
    names `agent_id` as what started it. No link is read."""
    started: dict[str, str] = {}
    with os.scandir(path.absolute().parent) as entries:
        names = sorted(
            entry.name
            for entry in entries
            if entry.name.startswith(_SUBAGENT_PREFIX)
            and entry.name.endswith(_SUBAGENT_META)
            and not entry_is_link(entry)
        )
    for name in names:
        text = small_text(path.with_name(name))
        try:
            meta = json.loads(text) if text is not None else None
        except ValueError:
            continue
        if not isinstance(meta, dict) or meta.get("parentAgentId") != agent_id:
            continue
        child = name.removeprefix(_SUBAGENT_PREFIX).removesuffix(_SUBAGENT_META)
        call = meta.get("toolUseId")
        # Without a call id it still counts, under a key no call has.
        started[call if isinstance(call, str) and call else f"{_SUBAGENT_PREFIX}{child}"] = child
    return started


def _named_launches(
    entries: list[dict[str, Any]], *, subagent: bool
) -> dict[str, tuple[str, Any]]:
    """Call id -> (agent id, the record's `sessionId`), for each tool result
    whose record names the subagent the call started."""
    named: dict[str, tuple[str, Any]] = {}
    for entry in entries:
        result = entry.get("toolUseResult")
        message = entry.get("message")
        if (
            bool(entry.get("isSidechain")) != subagent
            or not isinstance(result, dict)
            or not isinstance(result.get("agentId"), str)
            or not isinstance(message, dict)
            or not isinstance(message.get("content"), list)
        ):
            continue
        for block in message["content"]:
            if (
                isinstance(block, dict)
                and block.get("type") == "tool_result"
                and isinstance(block.get("tool_use_id"), str)
            ):
                named[block["tool_use_id"]] = (result["agentId"], entry.get("sessionId"))
    return named


def _involved(
    launches: list[str],
    named: dict[str, tuple[str, Any]],
    started: dict[str, str],
    session_id: str,
) -> tuple[str, ...] | None:
    """The documents of the subagents this transcript started, or None when it
    started one it does not name. `launches` are the ids of its calls to a
    launching tool; `started` is `_started_by`'s, and those ran in `session_id`.
    """
    if any(call not in named and call not in started for call in launches):
        return None
    documents: set[str] = set()
    for agent, ran_in in named.values():
        if not isinstance(ran_in, str):
            return None
        documents.add(_subagent_id(ran_in, agent))
    documents.update(_subagent_id(session_id, agent) for agent in started.values())
    # Ids come from the files, and land in a field of plain ids only.
    if not all(is_plain_session_id(document) for document in documents):
        return None
    return tuple(sorted(documents))


def _parse(
    path: Path, *, capture_query: bool, subagent: bool, started: dict[str, str]
) -> ParsedSession | None:
    entries = _entries(path)
    session_id: str | None = None
    project_path: str | None = None
    git_branch: str | None = None
    directories: list[str] = []
    results = _tool_results(entries)
    events: list[SessionEvent] = []
    replies: dict[str | None, ReplyTokens] = {}
    models: set[str] = set()
    launches: list[str] = []
    for entry in entries:
        kind = entry.get("type")
        if kind not in ("user", "assistant"):
            continue
        if (
            bool(entry.get("isSidechain")) != subagent
            or entry.get("isMeta")
            or entry.get("isCompactSummary")
        ):
            continue
        # A subagent keeps its first, which `is_copied_subagent` checks.
        if (session_id is None or not subagent) and isinstance(entry.get("sessionId"), str):
            session_id = entry["sessionId"]
        cwd = entry.get("cwd")
        if isinstance(cwd, str) and cwd and cwd not in directories:
            directories.append(cwd)
        if project_path is None and isinstance(cwd, str):
            project_path = cwd
        if git_branch is None and isinstance(entry.get("gitBranch"), str):
            git_branch = entry["gitBranch"]
        timestamp = parse_timestamp(entry.get("timestamp"))
        message = entry.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if kind == "user":
            # A forked subagent's prompt arrives beside the result of the call
            # that started it, so the opening turn is read past that result.
            opening = subagent and not any(isinstance(e, UserTurn) for e in events)
            text = _user_text(content, beside_results=opening)
            if text:
                events.append(UserTurn(text=text, timestamp=timestamp))
                workflow = _prompt_workflow(entry, content, timestamp)
                if workflow is not None:
                    events.append(workflow)
            continue
        if message.get("model") != _SYNTHETIC_MODEL:
            if isinstance(message.get("model"), str):
                models.add(message["model"])
            _count_reply(replies, message)
        launches.extend(_launch_calls(content))
        events.extend(
            _assistant_events(
                content, timestamp, results, capture_query=capture_query
            )
        )
    if session_id is None or not any(isinstance(e, UserTurn) for e in events):
        return None
    # Before the file's name replaces it: a subagent's document is named after
    # the session its records carry.
    involved = _involved(
        launches, _named_launches(entries, subagent=subagent), started, session_id
    )
    if not subagent and _SESSION_FILE.fullmatch(path.stem):
        session_id = path.stem
    return ParsedSession(
        harness=HARNESS,
        session_id=session_id,
        session_group_id=None,
        is_subagent=subagent,
        parent_session_id=None,
        source_path=path,
        project_path=project_path,
        git_branch=git_branch,
        events=tuple(events),
        directories=tuple(directories),
        repository=None,
        records_workflows=True,
        usage=total_usage(replies.values()),
        models=language_models(models),
        involved_session_ids=involved,
        automatic_review=False,
    )


def _launch_calls(content: Any) -> list[str]:
    """The ids of the calls to a launching tool in one reply's content. A call
    without an id cannot be matched to a result, and gets a key none has."""
    if not isinstance(content, list):
        return []
    return [
        block["id"] if isinstance(block.get("id"), str) else ""
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "tool_use"
        and block.get("name") in _LAUNCH_TOOLS
    ]


def _count_reply(replies: dict[str | None, ReplyTokens], message: dict[str, Any]) -> None:
    raw = message.get("id")
    reply_id = raw if isinstance(raw, str) and raw else None
    usage = message.get("usage")
    # Without an id a record cannot be told from a repeat, so it is not counted
    # and the totals become unknown.
    if reply_id is None or not isinstance(usage, dict):
        tokens = ReplyTokens(None, None, None)
    else:
        fresh = token_count(usage.get("input_tokens"))
        cached = token_count(usage.get("cache_creation_input_tokens"))
        tokens = ReplyTokens(
            output=token_count(usage.get("output_tokens")),
            new_input=None if fresh is None or cached is None else fresh + cached,
            cache_read=token_count(usage.get("cache_read_input_tokens")),
        )
    known = replies.get(reply_id)
    replies[reply_id] = tokens if known is None else known.largest(tokens)


def _prompt_workflow(
    entry: dict[str, Any], content: Any, timestamp: Any
) -> WorkflowStart | None:
    """The scheduled task or slash command a user prompt opens with."""
    text = _raw_text(content)
    origin = entry.get("origin")
    scheduled_trigger = (
        isinstance(origin, dict) and origin.get("subkind") == _SCHEDULED_SUBKIND
    )
    body = _LEADING_REMINDERS.sub("", text, count=1)
    tag = _SCHEDULED_TAG.match(body)
    if scheduled_trigger or tag is not None:
        if tag is None:
            tag = _SCHEDULED_TAG.search(text)
        name = _SCHEDULED_NAME.search(tag.group(1)) if tag is not None else None
        return WorkflowStart(
            kind="scheduled",
            name=workflow_name(name.group(1)) if name is not None else None,
            timestamp=timestamp,
        )
    command = _COMMAND.match(text)
    if command is not None:
        return WorkflowStart(
            kind="slash_command", name=workflow_name(command.group(1)), timestamp=timestamp
        )
    return None


def _raw_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n\n".join(
        block["text"]
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    )


def _entries(path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    with open_transcript(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            # Tolerant by contract: a torn tail line on a live file, or a
            # record shape this parser has never seen, must not fail the run.
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                entries.append(obj)
    return entries


def _tool_results(
    entries: list[dict[str, Any]],
) -> dict[str, tuple[bool | None, int, Any]]:
    """tool_use id -> (ok, result byte count, raw payload). Results arrive as
    user-role `tool_result` blocks, possibly after intervening records, so
    they are collected up front and joined onto their calls by id.

    The raw payload is held only long enough for `parse_context_call` to
    recognize a stel context response; it never reaches a landing document.
    """
    results: dict[str, tuple[bool | None, int, Any]] = {}
    for entry in entries:
        if entry.get("type") != "user":
            continue
        message = entry.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            use_id = block.get("tool_use_id")
            if not isinstance(use_id, str):
                continue
            is_error = block.get("is_error")
            ok = None if not isinstance(is_error, bool) else not is_error
            payload = block.get("content")
            results[use_id] = (ok, _content_bytes(payload), payload)
    return results


def _content_bytes(content: Any) -> int:
    if isinstance(content, str):
        return len(content.encode("utf-8"))
    if content is None:
        return 0
    return len(json.dumps(content, ensure_ascii=False, default=str).encode("utf-8"))


def _user_text(content: Any, *, beside_results: bool) -> str | None:
    """The prompt text of a real user turn; None for tool-result carriers,
    unless `beside_results` asks for the text blocks next to the results."""
    if isinstance(content, str):
        return _without_output(content) or None
    if not isinstance(content, list):
        return None
    texts = [
        text
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
        and (text := _without_output(block["text"]))
    ]
    if not beside_results and any(
        isinstance(block, dict) and block.get("type") == "tool_result"
        for block in content
    ):
        return None
    return "\n\n".join(texts) or None


def _without_output(text: str) -> str:
    """`text` with every shell, command and task output wrapper removed."""
    opening = _OUTPUT_OPEN.search(text)
    if opening is None:
        return text.strip()
    end = len(text)
    for closing in _OUTPUT_CLOSE.finditer(text, opening.end()):
        end = closing.end()
    return (text[: opening.start()] + text[end:]).strip()


def _assistant_events(
    content: Any,
    timestamp: Any,
    results: dict[str, tuple[bool | None, int, Any]],
    *,
    capture_query: bool,
) -> list[SessionEvent]:
    if not isinstance(content, list):
        return []
    events: list[SessionEvent] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if isinstance(text, str) and text.strip():
                events.append(AssistantProse(text=text.strip(), timestamp=timestamp))
        elif kind == "tool_use":
            name = block.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            args = block.get("input")
            args_dict: dict[str, Any] = args if isinstance(args, dict) else {}
            use_id = block.get("id")
            ok: bool | None = None
            result_bytes: int | None = None
            payload: Any = None
            if isinstance(use_id, str) and use_id in results:
                ok, result_bytes, payload = results[use_id]
            files = file_arguments(args_dict)
            # A call with no result was not seen to run: it can have been
            # refused at the prompt, or cut off with the session.
            edited = name in _EDITING_TOOLS and result_bytes is not None and ok is not False
            if name == _SKILL_TOOL:
                skill = args_dict.get("skill")
                events.append(
                    WorkflowStart(
                        kind="skill",
                        name=workflow_name(skill) if isinstance(skill, str) else None,
                        timestamp=timestamp,
                    )
                )
            events.append(
                ToolCall(
                    name=name,
                    args_fingerprint=canonical_fingerprint(
                        {"name": name, "args": args_dict},
                        domain="stel.transcript-tool-args",
                    ),
                    files=files,
                    files_edited=files if edited else (),
                    ok=ok,
                    result_bytes=result_bytes,
                    timestamp=timestamp,
                    context=parse_context_call(
                        name, args_dict, payload, capture_query=capture_query
                    ),
                )
            )
    return events
