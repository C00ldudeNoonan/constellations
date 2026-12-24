"""Parser for Claude Code session transcripts (issue #360).

Format: one JSON object per line under `~/.claude/projects/<slug>/<id>.jsonl`.
The format is unversioned and carries many auxiliary record types
(`attachment`, `system`, `queue-operation`, title records, …), so this parser
is tolerant by contract: unknown types, unparseable lines, and missing fields
skip rather than fail. Only `user` and `assistant` records become events, and
of those, sidechain (subagent) and meta records are dropped.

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

The transcript records the working directory (`cwd`) but no git remote, so
the repository is read from the checkout at conversion (see `repository`).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..hashing import canonical_fingerprint
from .context_calls import parse_context_call
from .contract import Harness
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


def parse_claude_code(
    path: Path, *, capture_query: bool = False
) -> ParsedSession | None:
    """Parse one session file, or None when it holds no conversation."""
    entries = _entries(path)
    session_id: str | None = None
    project_path: str | None = None
    git_branch: str | None = None
    directories: list[str] = []
    results = _tool_results(entries)
    events: list[SessionEvent] = []
    for entry in entries:
        kind = entry.get("type")
        if kind not in ("user", "assistant"):
            continue
        if (
            entry.get("isSidechain")
            or entry.get("isMeta")
            or entry.get("isCompactSummary")
        ):
            continue
        if session_id is None and isinstance(entry.get("sessionId"), str):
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
            text = _user_text(content)
            if text:
                events.append(UserTurn(text=text, timestamp=timestamp))
                workflow = _prompt_workflow(entry, content, timestamp)
                if workflow is not None:
                    events.append(workflow)
            continue
        events.extend(
            _assistant_events(
                content, timestamp, results, capture_query=capture_query
            )
        )
    if session_id is None or not any(isinstance(e, UserTurn) for e in events):
        return None
    return ParsedSession(
        harness=HARNESS,
        session_id=session_id,
        session_group_id=None,
        source_path=path,
        project_path=project_path,
        git_branch=git_branch,
        events=tuple(events),
        directories=tuple(directories),
        repository=None,
        records_workflows=True,
    )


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


def _user_text(content: Any) -> str | None:
    """The prompt text of a real user turn; None for tool-result carriers."""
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
    if any(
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
                    files=file_arguments(args_dict),
                    ok=ok,
                    result_bytes=result_bytes,
                    timestamp=timestamp,
                    context=parse_context_call(
                        name, args_dict, payload, capture_query=capture_query
                    ),
                )
            )
    return events
