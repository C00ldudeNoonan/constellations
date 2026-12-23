"""The newest run-event file, folded into what the live page shows (ALE-1009, ADR-0076).

This is the read side of `run_events.py`. The file is treated as untrusted:
every field is type-checked before use, a line that does not fit is skipped, a
linked `runs/` or event file is never followed, a half-written last line is
ignored until the writer finishes it, and a line past `MAX_LINE_BYTES` is
dropped. `LiveRunReader` reads each poll from where the last one stopped.

`RunHistoryReader` folds the same way every event file `run_events.py` kept
(at most `RUN_EVENTS_KEEP`), for the history page and each run's detail page
(ALE-1056). Those files are the whole of the history: the UI keeps no record of
its own, so the retention bound and `stel clean` are the writer's.

A run with no `run_finished` is either still going or crashed, and the file
cannot say which. On the host that wrote it the writer's pid can be asked, so
the page shows "process alive" or "process gone" next to how long the file has
been quiet. That answer is for display only (ADR-0019): nothing here acts on
it, and a reused pid can make a dead run look alive.
"""

from __future__ import annotations

import ctypes
import json
import os
import socket
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, Literal

from .paths import is_link
from .run_events import (
    RUN_EVENTS_DIRNAME,
    RUN_EVENTS_KEEP,
    RUN_EVENTS_SCHEMA_VERSION,
    run_event_files,
)

Liveness = Literal["alive", "dead", "unknown"]

# Past this, the quiet is worth pointing out. Display only.
QUIET_AFTER_SECONDS = 60.0

# Windows pids are a DWORD; POSIX pids are far smaller.
_MAX_PID = 2**32 - 1

# A line longer than this is dropped and counted unreadable. The writer's lines
# are far shorter: the longest, `run_started`, names each selected model once.
MAX_LINE_BYTES = 1024 * 1024
_READ_CHUNK_BYTES = 1024 * 1024
# Compared on every poll to notice a file rewritten in place under the same name.
_HEAD_BYTES = 4096


class LiveRunError(Exception):
    pass


def process_liveness(pid: int) -> Liveness:
    """Whether a process with this pid exists on this host, without touching it.

    `os.kill(pid, 0)` asks that on POSIX. On Windows it does not: any signal
    number other than the console events terminates the process, so Windows
    waits on a handle that has only the right to be waited on.
    """
    # 0 and negatives name process groups to `kill`; never pass one on.
    if not 0 < pid <= _MAX_PID:
        return "unknown"
    if sys.platform == "win32":
        return _windows_liveness(pid)
    return _posix_liveness(pid)


def _posix_liveness(pid: int) -> Liveness:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return "dead"
    except PermissionError:
        return "alive"  # it exists and belongs to someone else
    except (OSError, OverflowError):
        return "unknown"
    return "alive"


if sys.platform == "win32":

    def _windows_liveness(pid: int) -> Liveness:
        from ctypes import wintypes

        synchronize = 0x00100000
        error_access_denied = 5
        error_invalid_parameter = 87  # no process has this pid
        wait_object_0 = 0
        wait_timeout = 0x102

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            error = ctypes.get_last_error()
            if error == error_invalid_parameter:
                return "dead"
            return "alive" if error == error_access_denied else "unknown"
        try:
            # A process handle is signalled once the process has exited.
            waited = kernel32.WaitForSingleObject(handle, 0)
        finally:
            kernel32.CloseHandle(handle)
        if waited == wait_timeout:
            return "alive"
        return "dead" if waited == wait_object_0 else "unknown"


@dataclass
class _Model:
    name: str
    kind: str = ""
    status: str = "pending"
    started_at: datetime | None = None
    done: int | None = None
    total: int | None = None
    rows: int | None = None
    duration_seconds: float | None = None
    detail: str = ""


@dataclass
class _Run:
    invocation_id: str = ""
    command: str = ""
    target: str = ""
    warehouse: str = ""
    host: str = ""
    pid: int | None = None
    started_at: datetime | None = None
    last_event_at: datetime | None = None
    models_selected: int | None = None
    sources: dict[str, int] = field(default_factory=dict)
    models: dict[str, _Model] = field(default_factory=dict)
    finished: dict[str, int] | None = None

    def model(self, name: str) -> _Model:
        return self.models.setdefault(name, _Model(name))


def _text(event: dict[str, Any], key: str) -> str:
    value = event.get(key)
    return value if isinstance(value, str) else ""


def _count(event: dict[str, Any], key: str) -> int | None:
    value = event.get(key)
    # `bool` is an `int` subclass and is not a count.
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _seconds(event: dict[str, Any], key: str) -> float | None:
    value = event.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    # Compared before `float()`: JSON integers are unbounded, and `10**400`
    # overflows a float (issue #1021, ALE-1068). The bound also excludes inf.
    return float(value) if 0 <= value <= sys.float_info.max else None


def _timestamp(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    # The writer always stamps an offset; a naive time cannot be subtracted.
    return parsed if parsed.tzinfo is not None else None


def _run_started(run: _Run, event: dict[str, Any]) -> None:
    run.invocation_id = _text(event, "invocation_id")
    run.command = _text(event, "command")
    run.target = _text(event, "target")
    run.warehouse = _text(event, "warehouse")
    run.host = _text(event, "host")
    run.pid = _count(event, "pid")
    run.started_at = _timestamp(event.get("started_at"))
    run.models_selected = _count(event, "models_selected")
    names = event.get("model_names")
    if isinstance(names, list):
        for name in names:
            if isinstance(name, str):
                run.model(name)


def _source_discovered(run: _Run, event: dict[str, Any]) -> None:
    count = _count(event, "documents")
    if count is not None:
        run.sources[_text(event, "source")] = count


def _model_started(run: _Run, event: dict[str, Any]) -> None:
    model = run.model(_text(event, "model"))
    model.kind = _text(event, "kind")
    model.status = "running"
    model.started_at = _timestamp(event.get("ts"))


def _model_progress(run: _Run, event: dict[str, Any]) -> None:
    model = run.model(_text(event, "model"))
    model.done = _count(event, "done")
    model.total = _count(event, "total")


def _model_finished(run: _Run, event: dict[str, Any]) -> None:
    model = run.model(_text(event, "model"))
    model.kind = _text(event, "kind")
    model.status = "failed" if event.get("failed") is True else "done"
    model.rows = _count(event, "rows")
    model.duration_seconds = _seconds(event, "duration_seconds")
    model.detail = _text(event, "status")


def _model_skipped(run: _Run, event: dict[str, Any]) -> None:
    model = run.model(_text(event, "model"))
    model.status = "skipped"
    model.detail = _text(event, "reason")


def _run_finished(run: _Run, event: dict[str, Any]) -> None:
    run.finished = {key: _count(event, key) or 0 for key in ("ok", "errored", "skipped")}


# An event this version does not know is additive within schema 1: ignored.
_FOLD: dict[str, Callable[[_Run, dict[str, Any]], None]] = {
    "run_started": _run_started,
    "source_discovered": _source_discovered,
    "model_started": _model_started,
    "model_progress": _model_progress,
    "model_finished": _model_finished,
    "model_skipped": _model_skipped,
    "run_finished": _run_finished,
}


def _parse_line(line: bytes) -> dict[str, Any] | None:
    try:
        event = json.loads(line.decode("utf-8"))
    except (ValueError, RecursionError):
        return None
    if not isinstance(event, dict) or event.get("schema_version") != RUN_EVENTS_SCHEMA_VERSION:
        return None
    return event


def _fold_line(run: _Run, line: bytes) -> bool:
    """Apply one complete line to the run; False if the line is unreadable."""
    event = _parse_line(line)
    if event is None:
        return False
    kind = event.get("event")
    handler = _FOLD.get(kind) if isinstance(kind, str) else None
    if handler is not None:
        handler(run, event)
    run.last_event_at = _timestamp(event.get("ts")) or run.last_event_at
    return True


@dataclass
class _Followed:
    """How far one event file has been read, and what its lines folded into."""

    path: Path
    identity: tuple[int, int]
    run: _Run = field(default_factory=_Run)
    # Bytes consumed: every complete line before this offset is in `run`.
    offset: int = 0
    # The file's first bytes as first read; a file rewritten in place differs here.
    head: bytes = b""
    unreadable: int = 0
    # Inside a line longer than `MAX_LINE_BYTES`, dropped until its newline.
    skipping: bool = False


def _event_files(target_dir: Path) -> list[Path]:
    """The event files under `target/runs/`, oldest first. A linked `runs/` is refused."""
    runs_dir = target_dir / RUN_EVENTS_DIRNAME
    if is_link(runs_dir):
        raise LiveRunError(f"target/{RUN_EVENTS_DIRNAME} is a link; stel reads only its own")
    # Linked and foreign-named entries are already left out of the listing.
    return run_event_files(runs_dir)


def _newest_file(target_dir: Path) -> Path | None:
    files = _event_files(target_dir)
    return files[-1] if files else None


def _follow(path: Path, previous: _Followed | None) -> _Followed:
    """`path` folded up to its last complete line, reading on from `previous` when
    it is still the same file. Raises `OSError`; the caller drops `previous` then."""
    with path.open("rb") as handle:
        stat = os.fstat(handle.fileno())
        identity = (stat.st_dev, stat.st_ino)
        followed = previous
        if followed is None or not _same_file(followed, path, identity, handle, stat):
            followed = _Followed(path=path, identity=identity)
        _read_new(followed, handle)
    return followed


def _read_error(error: OSError) -> LiveRunError:
    # The errno class only: the message carries the path.
    return LiveRunError(f"cannot read the run-event file: {type(error).__name__}")


def _elapsed(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None:
        return None
    return max(0.0, (end - start).total_seconds())


def _model_payload(model: _Model, until: datetime | None) -> dict[str, Any]:
    running = model.status == "running"
    elapsed = _elapsed(model.started_at, until) if running else model.duration_seconds
    return {
        "name": model.name,
        "kind": model.kind,
        "status": model.status,
        "elapsed_seconds": elapsed,
        "done": model.done,
        "total": model.total,
        "rows": model.rows,
        "detail": model.detail,
    }


def _state(run: _Run, *, this_host: str) -> tuple[str, Liveness]:
    """('finished' | 'running' | 'stopped' | 'unknown', liveness of the writer)."""
    if run.finished is not None:
        return "finished", "unknown"
    if run.pid is None or run.host != this_host:
        return "unknown", "unknown"
    liveness = process_liveness(run.pid)
    state = {"alive": "running", "dead": "stopped", "unknown": "unknown"}[liveness]
    return state, liveness


class LiveRunReader:
    """Follows the newest event file across polls, reading only bytes it has not seen.

    The UI polls every two seconds. Rereading the whole file each time made a
    poll's cost grow with the run (issue #1021, ALE-1068), so the fold is kept
    and each poll reads from the remembered offset. A different newest file, a
    different file under the same name, a file shorter than the offset, or one
    whose first bytes changed is read again from the start. One lock: the
    server answers requests on threads.
    """

    def __init__(self, target_dir: Path) -> None:
        self._target_dir = target_dir
        self._followed: _Followed | None = None
        self._lock = threading.Lock()

    def read(self, *, now: datetime) -> dict[str, Any] | None:
        """The newest run as the live page and `/api/live` show it, or None if there is none."""
        with self._lock:
            followed = self._advance()
            if followed is None:
                return None
            return _payload(followed, now=now)

    def _advance(self) -> _Followed | None:
        path = _newest_file(self._target_dir)
        if path is None:
            self._followed = None
            return None
        try:
            followed = _follow(path, self._followed)
        except FileNotFoundError:
            self._followed = None
            return None  # pruned or cleaned between the listing and the read
        except OSError as error:
            self._followed = None
            raise _read_error(error) from error
        self._followed = followed
        return followed


def _same_file(
    followed: _Followed, path: Path, identity: tuple[int, int], handle: BinaryIO,
    stat: os.stat_result,
) -> bool:
    """Whether `handle` is still the file `followed` has been reading, grown or not."""
    if followed.path != path or followed.identity != identity or stat.st_size < followed.offset:
        return False
    handle.seek(0)
    return handle.read(len(followed.head)) == followed.head


def _read_new(followed: _Followed, handle: BinaryIO) -> None:
    """Fold the complete lines past `followed.offset`; leave a partial last line for later.

    Memory is bounded by `_READ_CHUNK_BYTES` plus `MAX_LINE_BYTES`, whatever the
    file's size, and an unterminated line is read again on the next poll.
    """
    handle.seek(followed.offset)
    pending = b""
    while chunk := handle.read(_READ_CHUNK_BYTES):
        if not followed.head:
            followed.head = chunk[:_HEAD_BYTES]
        pending += chunk
        *lines, pending = pending.split(b"\n")
        for line in lines:
            followed.offset += len(line) + 1
            if followed.skipping:
                followed.skipping = False
                followed.unreadable += 1
            elif len(line) > MAX_LINE_BYTES or not _fold_line(followed.run, line):
                followed.unreadable += 1
        if followed.skipping or len(pending) > MAX_LINE_BYTES:
            # No writer line is this long; drop it rather than hold it.
            followed.skipping = True
            followed.offset += len(pending)
            pending = b""


def _payload(followed: _Followed, *, now: datetime) -> dict[str, Any]:
    run = followed.run
    state, liveness = _state(run, this_host=socket.gethostname())
    quiet = _elapsed(run.last_event_at, now)
    # A run that has ended, cleanly or not, stops the clock at its last event.
    until = run.last_event_at if state in ("finished", "stopped") else now
    models = [_model_payload(model, until) for model in run.models.values()]
    return {
        "invocation_id": run.invocation_id,
        "command": run.command,
        "target": run.target,
        "warehouse": run.warehouse,
        "host": run.host,
        "pid": run.pid,
        "state": state,
        "process": liveness,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "elapsed_seconds": _elapsed(run.started_at, until),
        "seconds_since_event": quiet,
        "quiet": run.finished is None and quiet is not None and quiet >= QUIET_AFTER_SECONDS,
        "models_selected": run.models_selected,
        "models_completed": sum(m["status"] in ("done", "failed", "skipped") for m in models),
        "models": models,
        "sources": [{"name": name, "documents": count} for name, count in run.sources.items()],
        "finished": run.finished,
        "unreadable_lines": followed.unreadable,
    }


def _file_invocation_id(path: Path) -> str:
    """The id in the file's name, which `is_run_event_name` checked is 32 hex digits.

    A link or row names a run by this, never by the `invocation_id` inside the
    file, which is untrusted text.
    """
    return path.stem.rpartition("-")[2]


def _file_started_at(path: Path) -> str | None:
    """The start time the file's name carries, for a file whose `run_started` is unreadable."""
    try:
        stamp = datetime.strptime(path.stem.partition("-")[0], "%Y%m%dT%H%M%SZ")
    except ValueError:
        return None
    return stamp.replace(tzinfo=UTC).isoformat()


def _outcome(payload: dict[str, Any]) -> str:
    """'succeeded' | 'failed' for a finished run; otherwise its live state."""
    finished = payload["finished"]
    if finished is None:
        return payload["state"]
    return "failed" if finished["errored"] else "succeeded"


def _history_row(followed: _Followed, *, now: datetime) -> dict[str, Any]:
    payload = _payload(followed, now=now)
    finished = payload["finished"]
    statuses = [model["status"] for model in payload["models"]]
    # `run_finished` is the runner's own count; an unfinished run has only the fold.
    built, failed, skipped = (
        (finished["ok"], finished["errored"], finished["skipped"])
        if finished is not None
        else (statuses.count("done"), statuses.count("failed"), statuses.count("skipped"))
    )
    return {
        "invocation_id": _file_invocation_id(followed.path),
        "command": payload["command"],
        "target": payload["target"],
        "started_at": payload["started_at"] or _file_started_at(followed.path),
        "elapsed_seconds": payload["elapsed_seconds"],
        "outcome": _outcome(payload),
        "models_built": built,
        "models_failed": failed,
        "models_skipped": skipped,
        "unreadable_lines": payload["unreadable_lines"],
    }


class RunHistoryReader:
    """Every kept event file, folded, newest first; and one of them in full.

    Only the newest `RUN_EVENTS_KEEP` files are read, however many a hand or
    another tool left in `target/runs/`, so a request's cost has the same bound
    as the writer's retention. A finished file is folded once: later requests
    find it unchanged and read nothing past its first bytes.
    """

    def __init__(self, target_dir: Path) -> None:
        self._target_dir = target_dir
        self._followed: dict[Path, _Followed] = {}
        self._lock = threading.Lock()

    def runs(self, *, now: datetime) -> list[dict[str, Any]]:
        """One summary row per kept run, newest first."""
        with self._lock:
            files = _event_files(self._target_dir)[-RUN_EVENTS_KEEP:]
            # Forget what was pruned or cleaned, so the cache has the listing's bound.
            self._followed = {p: f for p, f in self._followed.items() if p in files}
            rows = []
            for path in reversed(files):
                followed = self._advance(path)
                if followed is not None:
                    rows.append(_history_row(followed, now=now))
            return rows

    def run(self, invocation_id: str, *, now: datetime) -> dict[str, Any] | None:
        """The detail of the kept run with this id, as the live page shows a run; None if none."""
        with self._lock:
            files = _event_files(self._target_dir)[-RUN_EVENTS_KEEP:]
            # Matched against the listing, never joined into a path.
            path = next((p for p in files if _file_invocation_id(p) == invocation_id), None)
            if path is None:
                return None
            followed = self._advance(path)
            return None if followed is None else _payload(followed, now=now)

    def _advance(self, path: Path) -> _Followed | None:
        try:
            followed = _follow(path, self._followed.get(path))
        except FileNotFoundError:
            self._followed.pop(path, None)
            return None  # pruned or cleaned between the listing and the read
        except OSError as error:
            self._followed.pop(path, None)
            raise _read_error(error) from error
        self._followed[path] = followed
        return followed


def live_run(target_dir: Path, *, now: datetime) -> dict[str, Any] | None:
    """One read of the newest run, from the start of its file. The UI keeps a reader."""
    return LiveRunReader(target_dir).read(now=now)
