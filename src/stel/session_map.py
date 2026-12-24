"""The map of agent sessions `stel ui --sessions <landing-dir>` draws (issue #1071, ADR-0092).

Reads the `transcript/v1.x` documents `stel transcripts sync` landed, and
answers with sessions, the files more than one of them touched and the context
records more than one of them retrieved. Of a file it also says which sessions
edited it, and whether two were editing it at the same time (issue #1095). It
opens no raw transcript, no warehouse and no profile.

A landing document holds a whole conversation, so the reply is built from an
allow-list, field by field, and never by dumping a document. Not sent: `text`,
an exchange's `heading` (the first line of a prompt), `query_text`, the
absolute `source_path` and `project_path`, `git_branch`, tool and workflow
names, and any file or context only one session used. A file's label is its
path inside the session's project or, outside it, only its folder and name.

The directory is not stel's own: a link in place of it is refused, a linked
document is skipped, and each document stands alone, so one that cannot be read
is counted and the rest are shown. Counts say why, never which file or what
was in it. The work is bounded by the limits below, and a document is read
again only when its size or modification time changes.
"""
from __future__ import annotations

import ntpath
import os
import posixpath
import re
import stat
import threading
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Any, Literal

from .paths import entry_is_link, is_link, is_link_stat
from .transcripts.contract import (
    MODEL_NAME_PATTERN,
    TranscriptContextCall,
    TranscriptDocument,
    TranscriptUsage,
)

#: Documents read, newest first; the rest are counted, not opened.
DOCUMENT_LIMIT = 500
#: Bytes of one document; a larger one is skipped.
DOCUMENT_BYTES_LIMIT = 16 * 1024 * 1024
#: Bytes of all the documents read together, by the sizes the listing reports.
TOTAL_BYTES_LIMIT = 256 * 1024 * 1024
#: Shared files, and shared context records, drawn at most; the most shared first.
SHARED_LIMIT = 300
#: Lines drawn at most to shared files, and the same to shared context records.
EDGE_LIMIT = 3000
#: Characters of a file's label, keeping its end.
LABEL_CHARS = 200

# Far past any real path, and short enough that normalizing one costs nothing.
_PATH_CHARS = 4096

_BINARY = getattr(os, "O_BINARY", 0)
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)

_WINDOWS_ABSOLUTE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
# What the converter lands (`context_calls.py`). The contract types both as a
# plain string, so a document someone else wrote could hold any text there.
_CONTEXT_ID = re.compile(r"[0-9a-f]{32}")
_MODEL_NAME = re.compile(MODEL_NAME_PATTERN)

SkipReason = Literal["linked", "too_large", "unreadable", "invalid", "duplicate"]
_SKIP_REASONS: tuple[SkipReason, ...] = (
    "linked", "too_large", "unreadable", "invalid", "duplicate"
)


# What one session did to a file it touched:
#   overlap     edited it while another session was editing it too;
#   edited      edited it, at no time another session shown is known to have;
#   untimed     edited it, but not every edit's exchange has a start and an end;
#   none        did not edit it with a tool the transcript records;
#   unrecorded  its document does not say.
Edit = Literal["overlap", "edited", "untimed", "none", "unrecorded"]


class SessionMapError(Exception):
    """The landing directory cannot be read. The message never holds its path."""


@dataclass(frozen=True)
class _ContextUse:
    cited: bool
    models: frozenset[str]
    scopes: frozenset[str]


@dataclass(frozen=True)
class _Edits:
    """When a session edited one file: the start and end of each exchange that
    did, and whether an exchange was left out for want of them."""

    spans: tuple[tuple[datetime, datetime], ...]
    untimed: bool


@dataclass(frozen=True)
class _Session:
    """What is kept of one document. `files` maps a path's identity, which is
    absolute and never sent, to its label; `edits` has the same keys."""

    harness: str
    session_id: str
    session_group_id: str | None
    started_at: str | None
    ended_at: str | None
    exchanges: int
    repository: str | None
    usage: TranscriptUsage | None
    models: tuple[str, ...] | None
    files: Mapping[str, str]
    edits: Mapping[str, _Edits]
    edits_recorded: bool
    context: Mapping[str, _ContextUse]

    @property
    def whole_session(self) -> tuple[str, str]:
        """One value for every thread of a Codex session, and for a Claude Code
        session and its subagents: a file two of them touched was still touched
        by one session."""
        return self.harness, self.session_group_id or self.session_id


@dataclass(frozen=True)
class _Listed:
    name: str
    mtime_ns: int
    size: int


@dataclass(frozen=True)
class _Cached:
    listed: _Listed
    found: _Session | SkipReason


class SessionMapReader:
    """Reads one landing directory, keeping each document's reduced form until
    the file changes. One lock: the server answers on threads, and two requests
    must not each read the whole directory."""

    def __init__(self, landing_dir: Path) -> None:
        # Absolute but not resolved: `resolve()` would follow the very link that
        # is refused here.
        self._dir = landing_dir.absolute()
        self._cache: dict[str, _Cached] = {}
        self._lock = threading.Lock()
        self._directory_identity()

    def payload(self) -> dict[str, Any]:
        with self._lock:
            return self._payload()

    def _directory_identity(self) -> tuple[int, int]:
        if is_link(self._dir):
            raise SessionMapError(
                "The --sessions directory is a link; stel does not follow one. "
                "Pass the directory it points to."
            )
        if not self._dir.is_dir():
            raise SessionMapError(
                "The --sessions directory does not exist. Create it with "
                "`stel transcripts sync --out <landing-dir>`."
            )
        info = self._dir.lstat()
        return info.st_dev, info.st_ino

    def _payload(self) -> dict[str, Any]:
        before = self._directory_identity()
        skipped: Counter[SkipReason] = Counter()
        try:
            listed = self._list(skipped)
        except OSError as error:
            raise SessionMapError(
                f"The --sessions directory cannot be listed: {type(error).__name__}"
            ) from error
        chosen = _newest_within_limits(listed)
        cache: dict[str, _Cached] = {}
        for entry in chosen:
            known = self._cache.get(entry.name)
            if known is None or known.listed != entry:
                known = _Cached(entry, _read_session(self._dir / entry.name))
            cache[entry.name] = known
        # Documents are opened by path, so a directory swapped for a link while
        # they were read is caught here, before anything is sent or kept.
        if self._directory_identity() != before:
            raise SessionMapError("The --sessions directory changed while it was read; reload.")
        self._cache = cache
        sessions: dict[tuple[str, str], _Session] = {}
        for item in cache.values():
            if not isinstance(item.found, _Session):
                skipped[item.found] += 1
                continue
            key = (item.found.harness, item.found.session_id)
            if key in sessions:
                skipped["duplicate"] += 1  # a copied file; the newest is kept
            else:
                sessions[key] = item.found
        return {
            **_graph(list(sessions.values())),
            "older_documents": len(listed) - len(chosen),
            "skipped": {reason: skipped[reason] for reason in _SKIP_REASONS},
        }

    def _list(self, skipped: Counter[SkipReason]) -> list[_Listed]:
        """The directory's `*.json` files, newest first. Not recursive: a
        landing directory is flat."""
        found: list[_Listed] = []
        with os.scandir(self._dir) as entries:
            for entry in entries:
                if not entry.name.endswith(".json"):
                    continue
                try:
                    if entry_is_link(entry):
                        skipped["linked"] += 1
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    info = entry.stat(follow_symlinks=False)
                except OSError:
                    skipped["unreadable"] += 1
                    continue
                if info.st_size > DOCUMENT_BYTES_LIMIT:
                    skipped["too_large"] += 1
                    continue
                found.append(_Listed(entry.name, info.st_mtime_ns, info.st_size))
        return sorted(found, key=lambda item: (-item.mtime_ns, item.name))


def _newest_within_limits(listed: Sequence[_Listed]) -> Sequence[_Listed]:
    total = 0
    for index, entry in enumerate(listed[:DOCUMENT_LIMIT]):
        total += entry.size
        if total > TOTAL_BYTES_LIMIT:
            return listed[:index]
    return listed[:DOCUMENT_LIMIT]


def _read_session(path: Path) -> _Session | SkipReason:
    try:
        data = _read_regular_file(path)
    except _LinkedError:
        return "linked"
    except OSError:
        return "unreadable"
    if len(data) > DOCUMENT_BYTES_LIMIT:
        return "too_large"
    try:
        document = TranscriptDocument.model_validate_json(data)
    except ValueError:
        # Not chained or logged: a validation error quotes the document.
        return "invalid"
    return _reduced(document)


class _LinkedError(OSError):
    pass


def _read_regular_file(path: Path) -> bytes:
    """At most one byte past the limit, from the file `path` named when checked."""
    before = path.lstat()
    if is_link_stat(before):
        raise _LinkedError("a link")
    if not stat.S_ISREG(before.st_mode):
        raise OSError("not a regular file")
    with os.fdopen(os.open(path, os.O_RDONLY | _BINARY | _NOFOLLOW), "rb") as handle:
        after = os.fstat(handle.fileno())
        if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
            raise OSError("changed while opening")
        return handle.read(DOCUMENT_BYTES_LIMIT + 1)


def _reduced(document: TranscriptDocument) -> _Session:
    files: dict[str, str] = {}
    for raw in document.files_touched:
        placed = _file_identity(raw, document.project_path)
        if placed is not None:
            files[placed[0]] = placed[1]
    repository = document.repository
    return _Session(
        harness=document.harness,
        session_id=document.session_id,
        session_group_id=document.session_group_id,
        started_at=document.started_at.isoformat() if document.started_at else None,
        ended_at=document.ended_at.isoformat() if document.ended_at else None,
        exchanges=len(document.exchanges),
        repository=repository.identity if repository is not None else None,
        usage=document.usage,
        models=document.models,
        files=files,
        edits=_edits(document),
        edits_recorded=document.files_edited is not None,
        context=_context_uses(document),
    )


def _edits(document: TranscriptDocument) -> dict[str, _Edits]:
    spans: dict[str, set[tuple[datetime, datetime]]] = {}
    untimed: set[str] = set()
    for exchange in document.exchanges:
        start, end = exchange.started_at, exchange.ended_at
        for raw in exchange.files_edited or ():
            placed = _file_identity(raw, document.project_path)
            if placed is None:
                continue
            known = spans.setdefault(placed[0], set())
            # A time without an offset cannot be compared with one that has it.
            if start is None or end is None or start.tzinfo is None or end.tzinfo is None:
                untimed.add(placed[0])
            else:
                known.add((min(start, end), max(start, end)))
    return {
        identity: _Edits(tuple(sorted(found)), identity in untimed)
        for identity, found in spans.items()
    }


def _context_uses(document: TranscriptDocument) -> dict[str, _ContextUse]:
    cited: set[str] = set()
    models: dict[str, set[str]] = {}
    scopes: dict[str, set[str]] = {}

    def returned(context_id: str, scope: str, model: str | None) -> None:
        if _CONTEXT_ID.fullmatch(context_id) is None:
            return
        scopes.setdefault(context_id, set()).add(scope)
        named = models.setdefault(context_id, set())
        if model is not None and _MODEL_NAME.fullmatch(model):
            named.add(model)

    for exchange in document.exchanges:
        for call in exchange.context_calls:
            for context_id, scope in _scoped_ids(call):
                returned(context_id, scope, _model_of(call, scope))
            cited.update(set(call.cited_context_ids) & set(call.returned_context_ids))
        for read in exchange.context_reads or ():
            for context_id in read.returned_context_ids:
                returned(context_id, read.scope, read.model)
    return {
        context_id: _ContextUse(
            cited=context_id in cited,
            models=frozenset(models[context_id]),
            scopes=frozenset(scopes[context_id]),
        )
        for context_id in models
    }


def _scoped_ids(call: TranscriptContextCall) -> list[tuple[str, str]]:
    ids = call.returned_context_ids
    scopes = call.returned_context_scopes or ("unknown",) * len(ids)
    return list(zip(ids, scopes, strict=True))


def _model_of(call: TranscriptContextCall, scope: str) -> str | None:
    """The model a returned id came from, or None when the document does not say.

    `call.model` names the personal side of a merged search, so it is not
    claimed for the hits a group's server may have answered (issue #1043).
    """
    if scope == "group" and call.requested_group_model is not None:
        return call.requested_group_model
    # A server with no group attached labels nothing.
    unlabelled = set(call.returned_context_scopes or ()) <= {"unknown"}
    if scope == "personal" or unlabelled or call.requested_group_model_status == "omitted":
        return call.model
    return None


def _file_identity(raw: str, project_path: str | None) -> tuple[str, str] | None:
    """The (identity, label) of a touched file, or None if it cannot be placed.

    Lexical only: the paths come from inside a transcript, so none is looked up
    on disk. A relative path is placed under the session's project; with no
    absolute project it names no particular file, and two sessions' `README.md`
    must not be drawn as one.
    """
    project = project_path if project_path and _placeable(project_path) else None
    if not _placeable(raw):
        return None
    if _is_absolute(raw):
        full = raw
    elif project is not None and _is_absolute(project):
        full = f"{project}/{raw}"
    else:
        return None
    file = _normalized(full)
    label = _outside_label(file)
    if project is not None and _is_absolute(project):
        root = _normalized(project)
        if type(root) is type(file) and file != root and file.is_relative_to(root):
            label = file.relative_to(root).as_posix()
    if len(label) > LABEL_CHARS:
        label = "…" + label[1 - LABEL_CHARS :]
    identity = str(file).lower() if isinstance(file, PureWindowsPath) else str(file)
    return identity, label


def _placeable(path: str) -> bool:
    return len(path) <= _PATH_CHARS and _CONTROL.search(path) is None


def _is_absolute(path: str) -> bool:
    return path.startswith("/") or _WINDOWS_ABSOLUTE.match(path) is not None


def _normalized(path: str) -> PurePath:
    if _WINDOWS_ABSOLUTE.match(path):
        return PureWindowsPath(ntpath.normpath(path))
    return PurePosixPath(posixpath.normpath(path))


def _outside_label(file: PurePath) -> str:
    parent = file.parent.name
    return f"…/{parent}/{file.name}" if parent else f"…/{file.name}"


def _graph(sessions: Sequence[_Session]) -> dict[str, Any]:
    files: dict[str, list[int]] = {}
    context: dict[str, list[int]] = {}
    for index, session in enumerate(sessions):
        for identity in session.files:
            files.setdefault(identity, []).append(index)
        for context_id in session.context:
            context.setdefault(context_id, []).append(index)
    edits = {
        identity: _edits_of(identity, [sessions[i] for i in users])
        for identity, users in _shared(files, sessions)
    }
    overlapping = {identity for identity, states in edits.items() if "overlap" in states}
    shared_files, omitted_files = _most_shared(files, sessions, first=overlapping)
    shared_context, omitted_context = _most_shared(context, sessions, first=frozenset())
    return {
        "sessions": [_session_entry(session) for session in sessions],
        "threads": _threads(sessions),
        "files": [
            {
                "label": _file_label([sessions[i].files[identity] for i in users]),
                "sessions": users,
                "edits": edits[identity],
            }
            for identity, users in shared_files
        ],
        "context": [
            _context_entry(context_id, users, sessions) for context_id, users in shared_context
        ],
        "omitted": {"files": omitted_files, "context": omitted_context},
    }


def _session_entry(session: _Session) -> dict[str, Any]:
    return {
        "harness": session.harness,
        "session_id": session.session_id,
        "started_at": session.started_at,
        "ended_at": session.ended_at,
        "exchanges": session.exchanges,
        "repository": session.repository,
        "usage": _usage_entry(session.usage),
        "models": None if session.models is None else list(session.models),
    }


def _usage_entry(usage: TranscriptUsage | None) -> dict[str, int | None] | None:
    if usage is None:
        return None
    return {
        "output_tokens": usage.output_tokens,
        "new_input_tokens": usage.new_input_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
    }


def _context_entry(
    context_id: str, users: list[int], sessions: Sequence[_Session]
) -> dict[str, Any]:
    uses = [sessions[i].context[context_id] for i in users]
    return {
        "id": context_id,
        "models": sorted(frozenset().union(*(use.models for use in uses))),
        "scopes": sorted(frozenset().union(*(use.scopes for use in uses))),
        "sessions": users,
        "cited_by": [i for i, use in zip(users, uses, strict=True) if use.cited],
    }


def _file_label(labels: Sequence[str]) -> str:
    """One label for a file its sessions may each have named differently: a path
    inside a project says more than one outside it."""
    return min(labels, key=lambda label: (label.startswith("…"), len(label), label))


@dataclass(frozen=True)
class _Spans:
    """Exchanges as sorted starts and ends, to count those that meet a time."""

    starts: Sequence[datetime]
    ends: Sequence[datetime]

    @classmethod
    def of(cls, spans: Sequence[tuple[datetime, datetime]]) -> _Spans:
        return cls(sorted(start for start, _ in spans), sorted(end for _, end in spans))

    def meeting(self, start: datetime, end: datetime) -> int:
        """How many share a moment with `start`..`end`, leaving out any that
        began at the same instant. Two sessions do not send a prompt in the same
        millisecond: that is one exchange, copied into a second document when
        Claude Code continues a session under a new id."""
        begun = bisect_right(self.starts, end)
        over = bisect_left(self.ends, start)
        same = bisect_right(self.starts, start) - bisect_left(self.starts, start)
        return begun - over - same


def _edits_of(identity: str, users: Sequence[_Session]) -> list[Edit]:
    """What each of `users` did to one file, in order. Threads of one session
    do not overlap with each other: a fork repeats its parent's history."""
    grouped: dict[tuple[str, str], list[tuple[datetime, datetime]]] = defaultdict(list)
    for session in users:
        if identity in session.edits:
            grouped[session.whole_session].extend(session.edits[identity].spans)
    every = _Spans.of([span for spans in grouped.values() for span in spans])
    own = {group: _Spans.of(spans) for group, spans in grouped.items()}

    def state(session: _Session) -> Edit:
        edits = session.edits.get(identity)
        if edits is None:
            return "none" if session.edits_recorded else "unrecorded"
        mine = own[session.whole_session]
        if any(every.meeting(*span) > mine.meeting(*span) for span in edits.spans):
            return "overlap"
        return "untimed" if edits.untimed else "edited"

    return [state(session) for session in users]


def _shared(
    users: Mapping[str, list[int]], sessions: Sequence[_Session]
) -> list[tuple[str, list[int]]]:
    """What more than one session used, the most shared first."""
    counted = [
        (len({sessions[i].whole_session for i in indexes}), key, indexes)
        for key, indexes in users.items()
    ]
    counted.sort(key=lambda item: (-item[0], item[1]))
    return [(key, indexes) for count, key, indexes in counted if count > 1]


def _most_shared(
    users: Mapping[str, list[int]], sessions: Sequence[_Session], *, first: AbstractSet[str]
) -> tuple[list[tuple[str, list[int]]], int]:
    """What more than one session used, within the limits, and how many were
    left out: `first` before the rest, each the most shared first."""
    shared = sorted(_shared(users, sessions), key=lambda item: item[0] not in first)
    kept: list[tuple[str, list[int]]] = []
    edges = 0
    for key, indexes in shared[:SHARED_LIMIT]:
        edges += len(indexes)
        if edges > EDGE_LIMIT:
            break
        kept.append((key, indexes))
    return kept, len(shared) - len(kept)


def _threads(sessions: Sequence[_Session]) -> list[dict[str, Any]]:
    """Each session with a subagent or forked thread. `main` is null when the
    main thread is not among the documents read, never a stand-in for it."""
    groups: dict[tuple[str, str], list[int]] = {}
    for index, session in enumerate(sessions):
        if session.session_group_id is not None:
            groups.setdefault(session.whole_session, []).append(index)
    found: list[dict[str, Any]] = []
    # A Claude Code session's own document names no group. A Codex document
    # without one is older than v1.4 and may hold any of its session's threads.
    claude_sessions = {
        session.session_id: index
        for index, session in enumerate(sessions)
        if session.harness == "claude-code" and session.session_group_id is None
    }
    for (_, group_id), indexes in groups.items():
        main = next((i for i in indexes if sessions[i].session_id == group_id), None)
        if main is None:
            main = claude_sessions.get(group_id)
        others = [i for i in indexes if i != main]
        if others:
            found.append({"session_group_id": group_id, "main": main, "threads": others})
    return found
