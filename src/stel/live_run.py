"""The newest run-event file, folded into what the live page shows (ALE-1009, ADR-0076).

This is the read side of `run_events.py`. The file is treated as untrusted:
every field is type-checked before use, a line that does not fit is skipped, a
linked `runs/` or event file is never followed, and a half-written last line is
ignored until the writer finishes it.

A run with no `run_finished` is either still going or crashed, and the file
cannot say which. On the host that wrote it the writer's pid can be asked, so
the page shows "process alive" or "process gone" next to how long the file has
been quiet. That answer is for display only (ADR-0019): nothing here acts on
it, and a reused pid can make a dead run look alive.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import socket
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from .paths import is_link
from .run_events import RUN_EVENTS_DIRNAME, RUN_EVENTS_SCHEMA_VERSION, run_event_files

Liveness = Literal["alive", "dead", "unknown"]

# Past this, the quiet is worth pointing out. Display only.
QUIET_AFTER_SECONDS = 60.0

# Windows pids are a DWORD; POSIX pids are far smaller.
_MAX_PID = 2**32 - 1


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
    return float(value) if 0 <= value < math.inf else None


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


def _fold(data: bytes) -> tuple[_Run, int]:
    """The run the lines describe, and how many complete lines were unreadable."""
    run = _Run()
    unreadable = 0
    # The last piece has no newline yet: empty, or a line still being written.
    for line in data.split(b"\n")[:-1]:
        event = _parse_line(line)
        if event is None:
            unreadable += 1
            continue
        kind = event.get("event")
        handler = _FOLD.get(kind) if isinstance(kind, str) else None
        if handler is not None:
            handler(run, event)
        run.last_event_at = _timestamp(event.get("ts")) or run.last_event_at
    return run, unreadable


def _newest_file(target_dir: Path) -> Path | None:
    runs_dir = target_dir / RUN_EVENTS_DIRNAME
    if is_link(runs_dir):
        raise LiveRunError(f"target/{RUN_EVENTS_DIRNAME} is a link; stel reads only its own")
    # Linked and foreign-named entries are already left out of the listing.
    files = run_event_files(runs_dir)
    return files[-1] if files else None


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


def live_run(target_dir: Path, *, now: datetime) -> dict[str, Any] | None:
    """The newest run as the live page and `/api/live` show it, or None if there is none."""
    path = _newest_file(target_dir)
    if path is None:
        return None
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None  # pruned or cleaned between the listing and the read
    except OSError as error:
        raise LiveRunError(f"cannot read the run-event file: {type(error).__name__}") from error
    run, unreadable = _fold(data)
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
        "unreadable_lines": unreadable,
    }
