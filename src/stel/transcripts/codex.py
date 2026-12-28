"""Parser for Codex CLI session rollouts (issue #360).

Format: one JSON object per line under
`~/.codex/sessions/<yyyy>/<mm>/<dd>/rollout-*.jsonl` (or `.jsonl.zst`, which
`reading.py` decompresses), each an envelope of
`{timestamp, type, payload}`. Conversation lives in `response_item` payloads
(`message`, `custom_tool_call`/`function_call` and their `_output` twins);
`session_meta` carries the session identity. Three more are read for single
facts, described below: `turn_context`, `token_usage_record`, and the
`event_msg` types `token_count` and `item_completed`. Everything else — other
progress records, `world_state`, reasoning payloads — is dropped, as are
developer-role messages and the environment/instruction pseudo-user messages
Codex injects.

Identity (issue #1052). `session_meta.id` is the thread's own id, one per
rollout file. `session_meta.session_id` is shared by every thread of a session:
the main one, its subagents and its forks. The document is keyed on the thread,
so each lands in its own file, and the shared id is kept as `session_group_id`.
A rollout without `id` falls back to `session_id`. A thread another one started
has `session_meta.parent_thread_id`, kept as `parent_session_id`.

Involved threads (issue #1115). A thread that starts or messages another has an
`item_completed` event with a `SubAgentActivity` item naming it
(`agent_thread_id`), with `kind: started` for a launch. Older rollouts have the
`spawn_agent` call and no such item, so more calls than started threads leaves
the list unknown. The automatic approval reviewer is different: each review
runs in a thread of its own (`thread_source: guardian_review`) that names this
one as its parent, and this rollout shows only the setting
(`thread_settings_applied`, `approvals_reviewer`), never a review. On one
machine 547 of 683 rollouts were reviews; none had called an MCP server.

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

Files edited (issue #1095). Codex edits with `apply_patch`, usually from inside
a script passed to its `exec` tool, so the call has no file-bearing argument.
What it did is in an `item_completed` event: a `FileChange` item with a
`status` and the changed paths. The diffs in it are not read. Some subagent
rollouts have the patch but no such item; there the files are not recorded, and
the paths are not dug out of the script, which may have failed or built them.

Usage (issue #1094). `token_usage_record` has one reply's tokens and its
`response_id`. Older rollouts have only `token_count`, whose
`total_token_usage` is a running total, repeated when nothing was added: the
increases are counted, never the totals added up. The first one can include
tokens from before the rollout, so its `last_token_usage` is counted instead.
Each can miss a reply the other has and neither repeats one, so where both are
there the larger is taken. `input_tokens` includes the cached ones. Models are
those the `turn_context` records name.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..hashing import canonical_fingerprint
from .context_calls import parse_context_call
from .contract import Harness, TranscriptRepository, TranscriptUsage, is_plain_session_id
from .events import (
    AssistantProse,
    FileChange,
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
from .usage import ReplyTokens, language_models, token_count, total_usage

HARNESS: Harness = "codex"

_TOOL_CALL_TYPES = ("custom_tool_call", "function_call")
_TOOL_OUTPUT_TYPES = ("custom_tool_call_output", "function_call_output")
# Pseudo-user messages Codex injects; real prompts never start with these.
_INJECTED_USER_PREFIXES = ("<environment_context>", "<user_instructions>")
_PATCH_TOOL = "apply_patch"
_PATCH_MARKER = "*** Begin Patch"
_FILE_CHANGE = "FileChange"
_SPAWN_TOOL = "spawn_agent"
_AGENT_ACTIVITY = "SubAgentActivity"
_STARTED = "started"
# The reviewer setting under which no thread reviews: the person does.
_PERSON_REVIEWS = "user"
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
    parent_session_id: str | None = None
    project_path: str | None = None
    git_branch: str | None = None
    repository: TranscriptRepository | None = None
    directories: list[str] = []
    # Only the first session_meta counts, as for the session id.
    thread_source: str | None = None
    meta_seen = False
    outputs = _tool_outputs(lines)
    changes_recorded = any(_changed_files(kind, payload) for kind, _, payload in lines)
    models: set[str] = set()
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
                parent = payload.get("parent_thread_id")
                if isinstance(parent, str) and is_plain_session_id(parent):
                    parent_session_id = parent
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
        if kind == "turn_context" and isinstance(payload.get("model"), str):
            models.add(payload["model"])
        change = _changed_files(kind, payload)
        if change is not None:
            files, completed = change
            events.append(
                FileChange(
                    files=files, files_edited=files if completed else (), timestamp=timestamp
                )
            )
        if kind != "response_item":
            continue
        payload_type = payload.get("type")
        if payload_type == "message":
            event = _message_event(payload, timestamp)
            if event is not None:
                events.append(event)
        elif payload_type in _TOOL_CALL_TYPES:
            call = _tool_call_event(
                payload,
                timestamp,
                outputs,
                capture_query=capture_query,
                changes_recorded=changes_recorded,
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
        parent_session_id=parent_session_id,
        source_path=path,
        project_path=project_path,
        git_branch=git_branch,
        events=tuple(events),
        directories=tuple(directories),
        repository=repository,
        records_workflows=thread_source is not None,
        usage=_usage(lines),
        models=language_models(models),
        involved_session_ids=_involved(lines, events),
        automatic_review=_automatic_review(lines),
    )


def _involved(
    lines: list[tuple[str, Any, dict[str, Any]]], events: list[SessionEvent]
) -> tuple[str, ...] | None:
    """The threads this rollout shows it started or messaged, or None when it
    started one it does not name."""
    threads: set[str] = set()
    started: set[str] = set()
    for kind, _timestamp, payload in lines:
        item = payload.get("item")
        if (
            kind != "event_msg"
            or payload.get("type") != "item_completed"
            or not isinstance(item, dict)
            or item.get("type") != _AGENT_ACTIVITY
        ):
            continue
        thread = item.get("agent_thread_id")
        # An activity that names no thread, or one no document could have.
        if not isinstance(thread, str) or not is_plain_session_id(thread):
            return None
        threads.add(thread)
        if item.get("kind") == _STARTED:
            started.add(thread)
    spawns = sum(1 for e in events if isinstance(e, ToolCall) and e.name == _SPAWN_TOOL)
    if spawns > len(started):
        return None
    return tuple(sorted(threads))


def _automatic_review(lines: list[tuple[str, Any, dict[str, Any]]]) -> bool | None:
    """Whether any recorded setting had a thread review approvals; None when
    the rollout records no such setting."""
    reviewers: set[str] = set()
    for kind, _timestamp, payload in lines:
        settings = payload.get("thread_settings")
        if (
            kind == "event_msg"
            and payload.get("type") == "thread_settings_applied"
            and isinstance(settings, dict)
            and isinstance(settings.get("approvals_reviewer"), str)
        ):
            reviewers.add(settings["approvals_reviewer"])
    if not reviewers:
        return None
    # Any value but the one known to mean the person: a new one is not a no.
    return reviewers != {_PERSON_REVIEWS}


def _changed_files(kind: str, payload: dict[str, Any]) -> tuple[tuple[str, ...], bool] | None:
    """The files a `FileChange` item names and whether the change went through,
    or None for any other record."""
    item = payload.get("item")
    if (
        kind != "event_msg"
        or payload.get("type") != "item_completed"
        or not isinstance(item, dict)
        or item.get("type") != _FILE_CHANGE
        or not isinstance(item.get("changes"), dict)
    ):
        return None
    files: list[str] = []
    for path, change in item["changes"].items():
        moved = change.get("move_path") if isinstance(change, dict) else None
        files.extend(f for f in (path, moved) if isinstance(f, str) and f.strip())
    return tuple(files), item.get("status") == "completed"


def _usage(lines: list[tuple[str, Any, dict[str, Any]]]) -> TranscriptUsage | None:
    replies: dict[str, ReplyTokens] = {}
    running: list[tuple[ReplyTokens, ReplyTokens]] = []
    for kind, _timestamp, payload in lines:
        if kind == "token_usage_record" and isinstance(payload.get("response_id"), str):
            replies[payload["response_id"]] = _tokens(payload.get("usage"))
        info = payload.get("info")
        if (
            kind == "event_msg"
            and payload.get("type") == "token_count"
            and isinstance(info, dict)
        ):
            running.append(
                (_tokens(info.get("total_token_usage")), _tokens(info.get("last_token_usage")))
            )
    each, increases = total_usage(replies.values()), total_usage(_increases(running))
    return max((each, increases), key=_size)


def _size(usage: TranscriptUsage | None) -> tuple[int, int]:
    """To compare by; what was not recorded is smaller than anything that was."""
    if usage is None:
        return (-2, -2)
    counts = (usage.output_tokens, usage.new_input_tokens)
    output, new_input = (-1 if count is None else count for count in counts)
    return output, new_input


def _increases(running: list[tuple[ReplyTokens, ReplyTokens]]) -> list[ReplyTokens]:
    """What each running total added to the one before it."""
    added: list[ReplyTokens] = []
    before: ReplyTokens | None = None
    for total, last in running:
        added.append(last if before is None else total.since(before) or last)
        before = total
    return added


def _tokens(raw: Any) -> ReplyTokens:
    usage: dict[str, Any] = raw if isinstance(raw, dict) else {}
    read = token_count(usage.get("input_tokens"))
    cached = token_count(usage.get("cached_input_tokens"))
    split = read is not None and cached is not None and cached <= read
    return ReplyTokens(
        output=token_count(usage.get("output_tokens")),
        new_input=read - cached if split else None,
        cache_read=cached if split else None,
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
    changes_recorded: bool,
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
    patches = name == _PATCH_TOOL or (isinstance(raw_args, str) and _PATCH_MARKER in raw_args)
    return ToolCall(
        name=name,
        args_fingerprint=canonical_fingerprint(
            {"name": name, "args": args_dict if args_dict else raw_args},
            domain="stel.transcript-tool-args",
        ),
        files=file_arguments(args_dict),
        # A patch's files come from its `FileChange` item, where there are any.
        files_edited=None if patches and not changes_recorded else (),
        ok=ok,
        result_bytes=result_bytes,
        timestamp=timestamp,
        context=parse_context_call(
            name, args_dict, output, capture_query=capture_query
        ),
    )
