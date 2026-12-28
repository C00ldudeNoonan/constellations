"""Assembly, reduction accounting, rendering, and landing writes (issue #360).

The exchange is the unit: one user turn plus everything it caused, sealed by
the next user turn. Each exchange renders under a `## [<ordinal>] <prompt>`
markdown heading, so the existing chunk splitter's heading attribution maps
every chunk back to the request that produced it; the ordinal prefix keeps
headings unique when prompts repeat ("continue").

Landing writes are atomic (temp file + replace) and named
`{harness}-{session_id}.json`, so re-converting a grown live session rewrites
exactly one document and content-hash-based extraction reprocesses only it.
For Codex the id is the thread's, so a session's subagent and forked threads
each land as their own document (issue #1052). A Claude Code subagent lands as
its own document only when asked for (issue #1088, ADR-0094).
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..paths import entry_is_link
from .claude_code import (
    is_copied_subagent,
    is_subagent_file,
    parse_claude_code,
    parse_claude_subagent,
)
from .codex import parse_codex
from .context_calls import cited_ids
from .contract import (
    TranscriptContextCall,
    TranscriptContextRead,
    TranscriptDocument,
    TranscriptExchange,
    TranscriptWorkflow,
    is_plain_session_id,
)
from .events import (
    AssistantProse,
    ContextCall,
    ContextRead,
    FileChange,
    ParsedSession,
    SessionEvent,
    ToolCall,
    UserTurn,
    WorkflowStart,
)
from .reading import (
    TranscriptReadError,
    is_compressed,
    open_transcript,
    zstd_available,
)
from .repository import repository_from_checkouts

# Reduction caps. Prompt bodies carry pasted content — the main way secrets
# and bulk data would otherwise enter the corpus — so they are truncated with
# an explicit marker rather than kept whole (issue #360 §2).
_PROMPT_CHAR_CAP = 4000
_HEADING_CHAR_CAP = 100

# Default idle threshold for `sync`: a transcript modified more recently than
# this is treated as a live session and skipped (issue #360 §3).
DEFAULT_MIN_IDLE_SECONDS = 300

# What `sync` reads from each harness directory. Codex writes its rollouts
# zstd-compressed (ALE-1204); Claude Code writes plain JSONL only.
_CLAUDE_SUFFIXES = (".jsonl",)
_CODEX_SUFFIXES = (".jsonl", ".jsonl.zst")
# `<project>/<session>/subagents/agent-*.jsonl`
_SUBAGENT_DEPTH = 4


class InvalidSessionIdError(ValueError):
    """A transcript's session id cannot name a landing file (issue #966).

    The message names the transcript file and never the id: the id is text
    from inside the file, chosen by whoever wrote it.
    """

    def __init__(self, source: Path | str) -> None:
        super().__init__(
            f"Transcript {source} has a session id that is not a plain identifier "
            "(letters, digits, '-' and '_', at most 128 characters); "
            "refusing to name a landing file from it."
        )
        self.source = source


class CopiedSubagentError(ValueError):
    """A subagent's file lies under a session it did not run in."""

    def __init__(self, source: Path) -> None:
        super().__init__(
            f"Transcript {source} is a copy of another session's subagent; convert "
            "the one in that session's own directory."
        )
        self.source = source


@dataclass(frozen=True)
class SyncResult:
    """What `sync_transcripts` wrote, and which transcripts it refused.

    `unreadable` holds the transcripts that could not be read within their
    bounds, with the error naming each and why. `needs_zstd` holds the
    compressed rollouts left unread because no zstd module is installed.
    `copied` holds the subagent files skipped because they lie under a session
    other than the one they ran in. `unchanged` holds the documents in
    `written` whose landing file already had the same text.
    """

    written: tuple[Path, ...]
    unchanged: tuple[Path, ...]
    rejected: tuple[Path, ...]
    unreadable: tuple[TranscriptReadError, ...]
    needs_zstd: tuple[Path, ...]
    copied: tuple[Path, ...]


def detect_harness(path: Path) -> str | None:
    """Which parser understands this file, from its first parseable line."""
    with open_transcript(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                return None
            if not isinstance(obj, dict):
                return None
            if "payload" in obj and "type" in obj:
                return "codex"
            if "type" in obj and ("sessionId" in obj or "message" in obj):
                return "claude-code"
            return None
    return None


def parse_transcript(
    path: Path, *, capture_query: bool = False
) -> ParsedSession | None:
    harness = detect_harness(path)
    if harness == "claude-code":
        return parse_claude_code(path, capture_query=capture_query)
    if harness == "codex":
        return parse_codex(path, capture_query=capture_query)
    return None


def build_document(session: ParsedSession) -> TranscriptDocument | None:
    """Assemble a transcript/v1 document, or None for an empty conversation.

    Events before the first user turn have no exchange to belong to and are
    dropped — for these harnesses that prefix is injected context, not
    conversation.

    The repository is the one the transcript recorded or, failing that, read
    from the session's checkouts now (issue #1038), so building a document
    can read the filesystem.
    """
    groups = _exchange_groups(session.events)
    if not groups:
        return None
    exchanges: list[TranscriptExchange] = []
    sections: list[str] = []
    for ordinal, group in enumerate(groups):
        exchange, rendered = _build_exchange(ordinal, group)
        exchanges.append(exchange)
        sections.append(rendered)
    tools_used = sorted({name for e in exchanges for name in e.tools_used})
    files_touched = sorted({name for e in exchanges for name in e.files_touched})
    timestamps = [e.started_at for e in exchanges if e.started_at is not None] + [
        e.ended_at for e in exchanges if e.ended_at is not None
    ]
    return TranscriptDocument(
        harness=session.harness,
        session_id=session.session_id,
        session_group_id=session.session_group_id,
        parent_session_id=session.parent_session_id,
        involved_session_ids=session.involved_session_ids,
        automatic_review=session.automatic_review,
        source_path=str(session.source_path),
        project_path=session.project_path,
        git_branch=session.git_branch,
        repository=session.repository or repository_from_checkouts(session.directories),
        workflows=_workflows(groups) if session.records_workflows else None,
        started_at=min(timestamps) if timestamps else None,
        ended_at=max(timestamps) if timestamps else None,
        exchange_count=len(exchanges),
        tools_used=tuple(tools_used),
        files_touched=tuple(files_touched),
        files_edited=_together([e.files_edited for e in exchanges]),
        usage=session.usage,
        models=session.models,
        # The document opens directly with the first exchange heading: a
        # session-header line above it would leave every session's first
        # chunk attributed to no exchange (heading offsets are positional).
        text="\n\n".join(sections) + "\n",
        exchanges=tuple(exchanges),
    )


def convert_file(
    path: Path,
    out_dir: Path,
    *,
    capture_query: bool = False,
    include_subagents: bool = False,
) -> Path | None:
    """Convert one transcript into the landing directory; None when the file
    is not a recognized transcript or holds no conversation. A Claude Code
    subagent's file is one only with `include_subagents`.

    Raises `InvalidSessionIdError` when the transcript's session id could not
    safely name a landing file, and `TranscriptReadError` when a compressed
    transcript could not be read within its bounds, and `CopiedSubagentError`
    for a subagent's file under a session it did not run in.
    """
    parse = (
        parse_claude_subagent
        if include_subagents and is_subagent_file(path)
        else parse_transcript
    )
    session = parse(path, capture_query=capture_query)
    if session is None:
        return None
    if not is_plain_session_id(session.session_id):
        raise InvalidSessionIdError(path)
    if is_copied_subagent(session):
        raise CopiedSubagentError(path)
    document = build_document(session)
    if document is None:
        return None
    return write_landing_document(document, out_dir)


def write_landing_document(document: TranscriptDocument, out_dir: Path) -> Path:
    return _land(document, out_dir)[0]


def _land(document: TranscriptDocument, out_dir: Path) -> tuple[Path, bool]:
    """Write the document, and say whether its file already held this text.

    The file is replaced either way, as it always was: a repeat sync writes the
    same bytes (ADR-0096).
    """
    # The contract already holds this rule; a document built with
    # `model_construct` skips validation, so the write checks again.
    if not is_plain_session_id(document.session_id):
        raise InvalidSessionIdError(document.source_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{document.harness}-{document.session_id}.json"
    text = document.model_dump_json(indent=2) + "\n"
    unchanged = target.is_file() and target.read_text(encoding="utf-8") == text
    # Atomic publish: the landing directory is a live source for extraction,
    # which must never observe a half-written document.
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(target)
    return target, unchanged


def sync_transcripts(
    *,
    out_dir: Path,
    claude_dir: Path | None,
    codex_dir: Path | None,
    min_idle_seconds: float,
    capture_query: bool = False,
    include_subagents: bool = False,
) -> SyncResult:
    """Convert every settled transcript under the harness directories.

    A file modified more recently than `min_idle_seconds` is a live session
    still being appended; its sealed exchanges will land on a later sync. A
    transcript whose session id cannot name a landing file is skipped and
    reported in `rejected`, one that cannot be read within its bounds in
    `unreadable`, so one bad file does not stop the others.

    `include_subagents` also converts each Claude Code subagent's file. Off by
    default: every corpus over `out_dir` would gain those documents.

    Discovery follows no symlink or junction, to a file or a directory: a link
    under a harness directory could otherwise point the sync at any file the
    operator can read.
    """
    candidates: list[tuple[Path, Callable[..., ParsedSession | None]]] = []
    if claude_dir is not None and claude_dir.is_dir():
        for path in _transcript_files(claude_dir, _CLAUDE_SUFFIXES, depth=2):
            candidates.append((path, parse_transcript))
        if include_subagents:
            deeper = _transcript_files(claude_dir, _CLAUDE_SUFFIXES, depth=_SUBAGENT_DEPTH)
            candidates.extend(
                (path, parse_claude_subagent) for path in deeper if is_subagent_file(path)
            )
    if codex_dir is not None and codex_dir.is_dir():
        for path in _transcript_files(codex_dir, _CODEX_SUFFIXES, depth=None):
            candidates.append((path, parse_transcript))
    can_decompress = zstd_available()
    cutoff = time.time() - min_idle_seconds
    written: list[Path] = []
    rejected: list[Path] = []
    unreadable: list[TranscriptReadError] = []
    needs_zstd: list[Path] = []
    copied: list[Path] = []
    unchanged: list[Path] = []
    for path, parse in candidates:
        if path.stat().st_mtime > cutoff:
            continue
        if is_compressed(path) and not can_decompress:
            needs_zstd.append(path)
            continue
        try:
            session = parse(path, capture_query=capture_query)
        except TranscriptReadError as error:
            unreadable.append(error)
            continue
        if session is None:
            continue
        if not is_plain_session_id(session.session_id):
            rejected.append(path)
            continue
        if is_copied_subagent(session):
            copied.append(path)
            continue
        document = build_document(session)
        if document is None:
            continue
        landed, same = _land(document, out_dir)
        written.append(landed)
        if same:
            unchanged.append(landed)
    return SyncResult(
        written=tuple(written),
        unchanged=tuple(unchanged),
        rejected=tuple(rejected),
        unreadable=tuple(unreadable),
        needs_zstd=tuple(needs_zstd),
        copied=tuple(copied),
    )


def default_claude_dir() -> Path:
    return Path(os.path.expanduser("~")) / ".claude" / "projects"


def default_codex_dir() -> Path:
    return Path(os.path.expanduser("~")) / ".codex" / "sessions"


def _transcript_files(
    root: Path, suffixes: tuple[str, ...], *, depth: int | None
) -> list[Path]:
    """Regular files under `root` whose names end in one of `suffixes`, sorted.

    `depth` is how many levels below `root` a file sits (Claude Code's
    `<project>/<session>.jsonl` is 2), or None for any depth. Links are
    skipped, never followed.
    """
    found: list[Path] = []
    pending: list[tuple[Path, int]] = [(root, 0)]
    while pending:
        directory, level = pending.pop()
        subdirectories, files = _scan(directory, suffixes)
        if depth is None or level + 1 == depth:
            found.extend(files)
        if depth is None or level + 1 < depth:
            pending.extend((sub, level + 1) for sub in subdirectories)
    return sorted(found)


def _scan(directory: Path, suffixes: tuple[str, ...]) -> tuple[list[Path], list[Path]]:
    subdirectories: list[Path] = []
    files: list[Path] = []
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry_is_link(entry):
                continue
            if entry.is_dir(follow_symlinks=False):
                subdirectories.append(Path(entry.path))
            elif entry.is_file(follow_symlinks=False) and entry.name.endswith(suffixes):
                files.append(Path(entry.path))
    return subdirectories, files


def _exchange_groups(
    events: tuple[SessionEvent, ...],
) -> list[list[SessionEvent]]:
    groups: list[list[SessionEvent]] = []
    for event in events:
        if isinstance(event, UserTurn):
            groups.append([event])
        elif groups:
            groups[-1].append(event)
    return groups


def _together(edits: Iterable[tuple[str, ...] | None]) -> tuple[str, ...] | None:
    """Every file edited, sorted, or None when any part was not recorded."""
    files: set[str] = set()
    for edited in edits:
        if edited is None:
            return None
        files.update(edited)
    return tuple(sorted(files))


def _workflows(groups: list[list[SessionEvent]]) -> tuple[TranscriptWorkflow, ...]:
    """Each kind and name once, at the first exchange it appeared in."""
    seen: dict[tuple[str, str | None], TranscriptWorkflow] = {}
    for ordinal, group in enumerate(groups):
        for event in group:
            if isinstance(event, WorkflowStart) and (event.kind, event.name) not in seen:
                seen[(event.kind, event.name)] = TranscriptWorkflow(
                    kind=event.kind, name=event.name, exchange_ordinal=ordinal
                )
    return tuple(seen.values())


def _build_exchange(
    ordinal: int, group: list[SessionEvent]
) -> tuple[TranscriptExchange, str]:
    prompt = group[0]
    assert isinstance(prompt, UserTurn)
    heading_text = _heading_text(prompt.text)
    heading = f"[{ordinal}] {heading_text}"
    body, truncated = _capped(prompt.text, _PROMPT_CHAR_CAP)
    lines = [f"## {heading}"]
    # A single-line prompt is already the heading; repeating it as the body
    # would only pad the index with duplicate text.
    if body != heading_text:
        lines.extend(["", body])

    prose_chars = 0
    tool_lines: list[str] = []
    tools_used: set[str] = set()
    files_touched: set[str] = set()
    edits: list[tuple[str, ...] | None] = []
    tool_calls = 0
    tool_errors = 0
    timestamps: list[datetime] = []
    # Context calls and prose carry their position in the exchange: a
    # citation is evidence only when the prose naming an id came *after* the
    # call that returned it (issue #380).
    context_calls: list[tuple[int, ContextCall]] = []
    context_reads: list[ContextRead] = []
    prose_positions: list[tuple[int, str]] = []
    if prompt.timestamp is not None:
        timestamps.append(prompt.timestamp)
    for position, event in enumerate(group[1:]):
        if event.timestamp is not None:
            timestamps.append(event.timestamp)
        if isinstance(event, AssistantProse):
            if tool_lines:
                lines.extend(["", *tool_lines])
                tool_lines = []
            lines.extend(["", event.text])
            prose_chars += len(event.text)
            prose_positions.append((position, event.text))
        elif isinstance(event, ToolCall):
            tool_calls += 1
            tools_used.add(event.name)
            files_touched.update(event.files)
            edits.append(event.files_edited)
            if event.ok is False:
                tool_errors += 1
            tool_lines.append(_tool_line(event))
            if isinstance(event.context, ContextCall):
                context_calls.append((position, event.context))
            elif isinstance(event.context, ContextRead):
                context_reads.append(event.context)
        elif isinstance(event, FileChange):
            files_touched.update(event.files)
            edits.append(event.files_edited)
    if tool_lines:
        lines.extend(["", *tool_lines])
    if files_touched:
        lines.extend(["", "Files: " + ", ".join(sorted(files_touched))])

    exchange = TranscriptExchange(
        ordinal=ordinal,
        heading=heading,
        started_at=min(timestamps) if timestamps else None,
        ended_at=max(timestamps) if timestamps else None,
        prompt_chars=len(prompt.text),
        prompt_truncated=truncated,
        assistant_chars=prose_chars,
        tool_calls=tool_calls,
        tool_errors=tool_errors,
        tools_used=tuple(sorted(tools_used)),
        files_touched=tuple(sorted(files_touched)),
        files_edited=_together(edits),
        context_calls=_context_calls(context_calls, prose_positions),
        context_reads=tuple(_context_read(read) for read in context_reads),
    )
    return exchange, "\n".join(lines)


def _context_calls(
    calls: list[tuple[int, ContextCall]],
    prose_positions: list[tuple[int, str]],
) -> tuple[TranscriptContextCall, ...]:
    """Landing records for an exchange's stel context calls, each resolving
    which of the returned ids the assistant went on to name."""
    records: list[TranscriptContextCall] = []
    for position, call in calls:
        following = "\n".join(
            text
            for prose_position, text in prose_positions
            if prose_position > position
        )
        records.append(
            TranscriptContextCall(
                model=call.model,
                query_fingerprint=call.query_fingerprint,
                query_text=call.query_text,
                returned_context_ids=call.returned_context_ids,
                returned_chunk_ids=call.returned_chunk_ids,
                cited_context_ids=cited_ids(following, call.returned_context_ids),
                zero_results=call.zero_results,
                error_code=call.error_code,
                returned_context_scopes=call.returned_context_scopes,
                returned_chunk_scopes=call.returned_chunk_scopes,
                ids_status=call.ids_status,
                requested_scope=call.requested_scope,
                requested_group_model=call.requested_group_model,
                requested_group_model_status=call.requested_group_model_status,
            )
        )
    return tuple(records)


def _context_read(read: ContextRead) -> TranscriptContextRead:
    return TranscriptContextRead(
        tool=read.tool,
        model=read.model,
        requested_document_id=read.requested_document_id,
        requested_document_version_id=read.requested_document_version_id,
        returned_document_ids=read.returned_document_ids,
        returned_document_version_ids=read.returned_document_version_ids,
        returned_context_ids=read.returned_context_ids,
        returned_chunk_ids=read.returned_chunk_ids,
        scope=read.scope,
        ids_status=read.ids_status,
        error_code=read.error_code,
    )


def _heading_text(prompt: str) -> str:
    first_line = next(
        (line.strip() for line in prompt.splitlines() if line.strip()), ""
    )
    # A leading '#' would change the markdown heading level; '[' would blur
    # the ordinal prefix that keeps headings unique.
    cleaned = " ".join(first_line.lstrip("#[ ").split())
    if len(cleaned) > _HEADING_CHAR_CAP:
        cleaned = cleaned[: _HEADING_CHAR_CAP - 1].rstrip() + "…"
    return cleaned or "(empty prompt)"


def _capped(text: str, cap: int) -> tuple[str, bool]:
    stripped = text.strip()
    if len(stripped) <= cap:
        return stripped, False
    dropped = len(stripped) - cap
    return stripped[:cap].rstrip() + f"\n[+{dropped} chars truncated]", True


def _tool_line(event: ToolCall) -> str:
    outcome = {True: "ok", False: "error"}.get(event.ok, "?")
    size = f", {event.result_bytes}B" if event.result_bytes is not None else ""
    return f"- tool {event.name} ({outcome}{size}) args:{event.args_fingerprint[:12]}"
