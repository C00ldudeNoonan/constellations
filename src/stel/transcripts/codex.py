"""Parser for Codex CLI session rollouts (issue #360).

Format: one JSON object per line under
`~/.codex/sessions/<yyyy>/<mm>/<dd>/rollout-*.jsonl` (or `.jsonl.zst`, which
`reading.py` decompresses), each an envelope of
`{timestamp, type, payload}`. Conversation lives in `response_item` payloads
(`message`, `custom_tool_call`/`function_call` and their `_output` twins);
`session_meta` carries the session identity. Everything else — `event_msg`
progress records, `turn_context`, `world_state`, reasoning payloads — is
dropped, as are developer-role messages and the environment/instruction
pseudo-user messages Codex injects.

Identity (issue #1052). `session_meta.id` is the thread's own id, one per
rollout file. `session_meta.session_id` is shared by every thread of a session:
the main one, its subagents and its forks. The document is keyed on the thread,
so each lands in its own file, and the shared id is kept as `session_group_id`.
A rollout without `id` falls back to `session_id`.

Tolerant by contract, and the reduction point for this harness: tool outputs
contribute a byte count only, tool arguments a fingerprint plus known
file-bearing argument values.

Repository and workflow (issue #1038). `session_meta.git.repository_url` is
the remote when the session started; it is normalized here and the raw URL,
which can carry a token, goes no further. A session an automation started has
`session_meta.thread_source: automation`, and the automation's prompt opens with
`Automation: <title>` and `Automation ID: <id>` lines; the id is the
workflow's name. Rollouts show no slash command or skill, and one without
`thread_source` cannot show an automation either, so its workflows are not
recorded rather than recorded as none.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..hashing import canonical_fingerprint
from .context_calls import parse_context_call
from .contract import Harness, TranscriptRepository, is_plain_session_id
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
from .repository import repository_from_remote

HARNESS: Harness = "codex"

_TOOL_CALL_TYPES = ("custom_tool_call", "function_call")
_TOOL_OUTPUT_TYPES = ("custom_tool_call_output", "function_call_output")
# Pseudo-user messages Codex injects; real prompts never start with these.
_INJECTED_USER_PREFIXES = ("<environment_context>", "<user_instructions>")
_AUTOMATION_SOURCE = "automation"
_AUTOMATION_PROMPT = "Automation:"
_AUTOMATION_ID = re.compile(r"^Automation ID:[ \t]*(\S*)[ \t]*$", re.M)


def parse_codex(
    path: Path, *, capture_query: bool = False
) -> ParsedSession | None:
    """Parse one rollout file, or None when it holds no conversation."""
    lines = _payload_lines(path)
    session_id: str | None = None
    session_group_id: str | None = None
    project_path: str | None = None
    git_branch: str | None = None
    repository: TranscriptRepository | None = None
    directories: list[str] = []
    # Only the first session_meta counts, as for the session id.
    thread_source: str | None = None
    meta_seen = False
    outputs = _tool_outputs(lines)
    events: list[SessionEvent] = []
    for kind, timestamp, payload in lines:
        cwd = payload.get("cwd")
        if kind in ("session_meta", "turn_context") and isinstance(cwd, str) and cwd:
            if cwd not in directories:
                directories.append(cwd)
        if kind == "session_meta":
            if session_id is None:
                # Both from one record: a forked rollout can go on to repeat
                # its parent's session_meta.
                session_id, session_group_id = _thread_identity(payload)
            if project_path is None and isinstance(cwd, str):
                project_path = cwd
            git = payload.get("git")
            if git_branch is None and isinstance(git, dict):
                branch = git.get("branch")
                if isinstance(branch, str):
                    git_branch = branch
            if not meta_seen:
                repository = _recorded_repository(git)
                source = payload.get("thread_source")
                thread_source = source if isinstance(source, str) else None
            meta_seen = True
            continue
        if kind != "response_item":
            continue
        payload_type = payload.get("type")
        if payload_type == "message":
            event = _message_event(payload, timestamp)
            if event is not None:
                events.append(event)
        elif payload_type in _TOOL_CALL_TYPES:
            call = _tool_call_event(
                payload, timestamp, outputs, capture_query=capture_query
            )
            if call is not None:
                events.append(call)
    if session_id is None or not any(isinstance(e, UserTurn) for e in events):
        return None
    if thread_source == _AUTOMATION_SOURCE:
        events = _with_automation(events)
    return ParsedSession(
        harness=HARNESS,
        session_id=session_id,
        session_group_id=session_group_id,
        is_subagent=False,
        parent_session_id=None,
        source_path=path,
        project_path=project_path,
        git_branch=git_branch,
        events=tuple(events),
        directories=tuple(directories),
        repository=repository,
        records_workflows=thread_source is not None,
    )


def _thread_identity(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    """The id the document is keyed on, and the id its session's threads share.

    A shared id that is not a plain identifier is left unrecorded. It names no
    file, so unlike the thread's own id it is no reason to refuse the rollout.
    """
    thread = payload.get("id")
    shared = payload.get("session_id")
    if not isinstance(shared, str) or not shared:
        shared = None
    own = thread if isinstance(thread, str) and thread else shared
    group = shared if shared is not None and is_plain_session_id(shared) else None
    return own, group


def _recorded_repository(git: Any) -> TranscriptRepository | None:
    """The remote the rollout recorded; None when it recorded no git block,
    so the checkout is read instead."""
    if not isinstance(git, dict):
        return None
    url = git.get("repository_url")
    return repository_from_remote(url if isinstance(url, str) and url.strip() else None)


def _with_automation(events: list[SessionEvent]) -> list[SessionEvent]:
    """`events` with the automation recorded after the prompt that names it.

    Codex can put injected instructions in a user message ahead of the
    automation's own prompt, so that prompt is the first opening with
    `Automation:`. With none, the session is still an automation's, under an
    unknown name, recorded after the first prompt.
    """
    turns = [index for index, event in enumerate(events) if isinstance(event, UserTurn)]
    for index in turns:
        prompt = events[index]
        assert isinstance(prompt, UserTurn)
        if not prompt.text.startswith(_AUTOMATION_PROMPT):
            continue
        match = _AUTOMATION_ID.search(prompt.text)
        name = workflow_name(match.group(1)) if match is not None else None
        return _inserted(events, index, name)
    return _inserted(events, turns[0], None)


def _inserted(
    events: list[SessionEvent], index: int, name: str | None
) -> list[SessionEvent]:
    workflow = WorkflowStart(kind="scheduled", name=name, timestamp=events[index].timestamp)
    return [*events[: index + 1], workflow, *events[index + 1 :]]


def _payload_lines(path: Path) -> list[tuple[str, Any, dict[str, Any]]]:
    lines: list[tuple[str, Any, dict[str, Any]]] = []
    with open_transcript(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            # Tolerant by contract: torn tail lines and unknown shapes skip.
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            kind = obj.get("type")
            payload = obj.get("payload")
            if isinstance(kind, str) and isinstance(payload, dict):
                lines.append((kind, parse_timestamp(obj.get("timestamp")), payload))
    return lines


def _tool_outputs(
    lines: list[tuple[str, Any, dict[str, Any]]],
) -> dict[str, tuple[int, Any]]:
    """call_id -> (output byte count, raw output). Codex outputs carry no
    error verdict, so outcome stays unknown; the byte count still records the
    exhaust dropped. The raw output is held only long enough for
    `parse_context_call` to recognize a stel context response (issue #380).
    """
    outputs: dict[str, tuple[int, Any]] = {}
    for kind, _timestamp, payload in lines:
        if kind != "response_item" or payload.get("type") not in _TOOL_OUTPUT_TYPES:
            continue
        call_id = payload.get("call_id")
        if not isinstance(call_id, str):
            continue
        output = payload.get("output")
        if isinstance(output, str):
            outputs[call_id] = (len(output.encode("utf-8")), output)
        elif output is not None:
            encoded = json.dumps(output, ensure_ascii=False, default=str)
            outputs[call_id] = (len(encoded.encode("utf-8")), output)
    return outputs


def _message_event(
    payload: dict[str, Any], timestamp: Any
) -> UserTurn | AssistantProse | None:
    role = payload.get("role")
    if role not in ("user", "assistant"):
        return None
    content = payload.get("content")
    if not isinstance(content, list):
        return None
    text_types = ("input_text",) if role == "user" else ("output_text",)
    texts = [
        block["text"].strip()
        for block in content
        if isinstance(block, dict)
        and block.get("type") in text_types
        and isinstance(block.get("text"), str)
        and block["text"].strip()
    ]
    if role == "user":
        texts = [
            text
            for text in texts
            if not text.startswith(_INJECTED_USER_PREFIXES)
        ]
    joined = "\n\n".join(texts)
    if not joined:
        return None
    if role == "user":
        return UserTurn(text=joined, timestamp=timestamp)
    return AssistantProse(text=joined, timestamp=timestamp)


def _tool_call_event(
    payload: dict[str, Any],
    timestamp: Any,
    outputs: dict[str, tuple[int, Any]],
    *,
    capture_query: bool,
) -> ToolCall | None:
    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    raw_args = payload.get("input")
    if raw_args is None:
        raw_args = payload.get("arguments")
    args_dict: dict[str, Any] = {}
    if isinstance(raw_args, dict):
        args_dict = raw_args
    elif isinstance(raw_args, str) and raw_args.strip().startswith("{"):
        # Function arguments usually travel as a JSON string.
        try:
            parsed = json.loads(raw_args)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            args_dict = parsed
    status = payload.get("status")
    ok: bool | None = None
    if status == "completed":
        ok = True
    elif status == "failed":
        ok = False
    call_id = payload.get("call_id")
    result_bytes: int | None = None
    output: Any = None
    if isinstance(call_id, str) and call_id in outputs:
        result_bytes, output = outputs[call_id]
    return ToolCall(
        name=name,
        args_fingerprint=canonical_fingerprint(
            {"name": name, "args": args_dict if args_dict else raw_args},
            domain="stel.transcript-tool-args",
        ),
        files=file_arguments(args_dict),
        ok=ok,
        result_bytes=result_bytes,
        timestamp=timestamp,
        context=parse_context_call(
            name, args_dict, output, capture_query=capture_query
        ),
    )
