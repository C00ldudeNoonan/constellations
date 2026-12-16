"""The per-run event file (ALE-1007, ADR-0076).

``stel run`` and ``stel build`` write ``target/runs/<started_at>-<invocation_id>.jsonl``
while they go: one JSON object per line, flushed as it is written, so another
process can follow a run that has not finished. Nothing else is durable until a
run ends -- ``run_results.json`` and the warehouse run log are both written
after the last model, and on DuckDB the warehouse cannot be opened while the run
holds it.

The file is a second :class:`~stel.progress.ProgressReporter`, fanned out beside
the terminal one, so it records what the ledger shows and no more: names, kinds,
counts, durations and statuses. It never receives ``detail()`` text (forwarded
log records), publication messages, or error message text, and the writer has no
field to put them in. The default stderr ledger is unchanged by it.

``schema_version`` is on every line. Adding a field to an event is additive
within version 1; removing or renaming one is version 2.

The pid and host in the ``run_started`` event let a reader on the same machine
ask whether the writer is still alive. That is for display only (ADR-0019): a
reader shows "no longer running", it never acts on the answer.

A write failure never fails a run: the file stops, one warning is logged, and
the run carries on, the same contract as the warehouse run log.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import socket
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Self

from .config import load_project
from .paths import is_link, resolve_within_project
from .progress import ProgressTask, also_report_to

log = logging.getLogger(__name__)

RUN_EVENTS_SCHEMA_VERSION = 1
# Directory under `target/` holding the event files. `target/runs/` is a name a
# project may already use for something else, so only files named the way
# `run_event_path` names them are ever pruned or cleaned.
RUN_EVENTS_DIRNAME = "runs"
# Event files kept; the oldest are removed when a new one is created.
RUN_EVENTS_KEEP = 20
# At most one progress event per model per this many seconds. A bar advances
# once per document; the file would otherwise grow by a line per document.
PROGRESS_INTERVAL_SECONDS = 1.0

_FILENAME = re.compile(r"^\d{8}T\d{6}Z-[0-9a-f]{32}\.jsonl$")


def new_invocation_id() -> str:
    """The id a run shares between the event file, run_results and the run log."""
    return uuid.uuid4().hex


def is_run_event_name(filename: str) -> bool:
    """Whether a file is named the way :func:`run_event_path` names its output."""
    return _FILENAME.fullmatch(filename) is not None


def run_event_path(target_dir: Path, *, started_at: datetime, invocation_id: str) -> Path:
    """``<target>/runs/<started_at>-<invocation_id>.jsonl``.

    The timestamp is UTC and fixed-width, so a lexical sort is chronological.
    """
    stamp = started_at.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    return target_dir / RUN_EVENTS_DIRNAME / f"{stamp}-{invocation_id}.jsonl"


def run_event_files(runs_dir: Path) -> list[Path]:
    """Regular, non-linked files in ``runs_dir`` that this module named, oldest first."""
    if is_link(runs_dir) or not runs_dir.is_dir():
        return []
    return sorted(
        entry
        for entry in runs_dir.iterdir()
        if is_run_event_name(entry.name) and entry.is_file() and not is_link(entry)
    )


def prune_run_events(target_dir: Path, *, keep: int) -> None:
    """Remove all but the newest ``keep`` event files."""
    files = run_event_files(target_dir / RUN_EVENTS_DIRNAME)
    for stale in files[: max(0, len(files) - keep)]:
        stale.unlink(missing_ok=True)


def clean_run_events(target_dir: Path) -> None:
    """Remove every event file, then ``runs/`` if nothing else is in it.

    A linked ``runs/`` is left alone; the caller refuses it, as it does ``docs/``.
    """
    runs_dir = target_dir / RUN_EVENTS_DIRNAME
    for entry in run_event_files(runs_dir):
        entry.unlink()
    if runs_dir.is_dir() and not is_link(runs_dir):
        with contextlib.suppress(OSError):
            runs_dir.rmdir()  # something that is not ours lives there; leave it


class _EventTask:
    """Counts advances for one model and emits a throttled progress event."""

    def __init__(self, writer: RunEventWriter, model_name: str, kind: str, total: int) -> None:
        self._writer = writer
        self._model_name = model_name
        self._kind = kind
        self._total = total
        self._done = 0

    def advance(self, n: int = 1) -> None:
        self._done += n
        self._writer.progress(self._model_name, self._kind, self._done, self._total)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return


class RunEventWriter:
    """A :class:`~stel.progress.ProgressReporter` that appends each event to one JSONL file.

    The file is created on ``run_started``, so a command that fails validation
    before any model runs leaves nothing behind.
    """

    def __init__(
        self,
        target_dir: Callable[[], Path],
        *,
        command: str,
        invocation_id: str,
        clock: Callable[[], float],
    ) -> None:
        # Resolved when the run starts, not when the writer is built: a command
        # that never gets that far (no project, bad configuration) must fail
        # with its own error, not with one from here.
        self._resolve_target_dir = target_dir
        self._command = command
        self._invocation_id = invocation_id
        self._clock = clock
        self._stream: IO[str] | None = None
        self._failed = False
        self._last_progress: dict[str, float] = {}
        # Models run on worker threads under `--threads N`, and providers report
        # progress from a pool, so the line writes are serialized.
        self._lock = threading.Lock()

    def _emit(self, event: str, **fields: Any) -> None:
        record = {
            "schema_version": RUN_EVENTS_SCHEMA_VERSION,
            "event": event,
            "invocation_id": self._invocation_id,
            "ts": datetime.now(UTC).isoformat(),
            **fields,
        }
        line = json.dumps(record, separators=(",", ":"), ensure_ascii=True) + "\n"
        with self._lock:
            stream = self._stream
            if stream is None or self._failed:
                return
            try:
                stream.write(line)
                stream.flush()
            except OSError as error:
                self._stop(error)

    def _stop(self, error: OSError) -> None:
        if self._failed:
            return  # one warning per file, however many writes fail after it
        self._failed = True
        # The errno class only: the message can carry a path, and the run is
        # not worth a diagnostic that leaks one.
        log.warning("run event file stopped: %s", type(error).__name__)

    def _open(self, started_at: datetime) -> IO[str] | None:
        target_dir = self._resolve_target_dir()
        runs_dir = target_dir / RUN_EVENTS_DIRNAME
        if is_link(runs_dir):
            log.warning("run event file not written: runs/ is a symbolic link")
            return None
        path = run_event_path(
            target_dir, started_at=started_at, invocation_id=self._invocation_id
        )
        try:
            runs_dir.mkdir(parents=True, exist_ok=True)
            # "x": never opens a path that already exists, so a pre-placed link
            # is not followed.
            stream = path.open("x", encoding="utf-8", newline="\n")
        except OSError as error:
            self._stop(error)
            return None
        try:
            prune_run_events(target_dir, keep=RUN_EVENTS_KEEP)
        except OSError as error:
            # Retention is part of writing the file: failing it must not abort
            # the run, and the stream just opened must not be left dangling.
            self._stop(error)
            self._close_stream(stream)
            return None
        return stream

    def close(self) -> None:
        with self._lock:
            stream, self._stream = self._stream, None
        if stream is not None:
            self._close_stream(stream)

    def _close_stream(self, stream: IO[str]) -> None:
        # Closing flushes what a failed write left buffered, so a full disk
        # raises here too; the run is not worth that.
        try:
            stream.close()
        except OSError as error:
            self._stop(error)

    def progress(self, model_name: str, kind: str, done: int, total: int) -> None:
        now = self._clock()
        with self._lock:
            last = self._last_progress.get(model_name)
            if last is not None and now - last < PROGRESS_INTERVAL_SECONDS:
                return
            self._last_progress[model_name] = now
        self._emit("model_progress", model=model_name, kind=kind, done=done, total=total)

    def run_started(
        self,
        total: int,
        *,
        target: str,
        warehouse: str,
        project_total: int,
        model_names: Sequence[str],
    ) -> None:
        started_at = datetime.now(UTC)
        with self._lock:
            if self._stream is not None:
                return
        stream = self._open(started_at)
        with self._lock:
            self._stream = stream
        self._emit(
            "run_started",
            command=self._command,
            started_at=started_at.isoformat(),
            pid=os.getpid(),
            host=socket.gethostname(),
            target=target,
            warehouse=warehouse,
            models_selected=total,
            models_in_project=project_total,
            model_names=list(model_names),
        )

    def source_discovered(self, source_name: str, count: int) -> None:
        self._emit("source_discovered", source=source_name, documents=count)

    def model_task(self, model_name: str, kind: str, total: int) -> ProgressTask:
        return _EventTask(self, model_name, kind, total)

    def model_started(self, model_name: str, kind: str) -> None:
        self._emit("model_started", model=model_name, kind=kind)

    def model_finished(
        self,
        model_name: str,
        kind: str,
        rows: int,
        duration: float,
        status: str | None,
        *,
        failed: bool,
    ) -> None:
        self._emit(
            "model_finished",
            model=model_name,
            kind=kind,
            rows=rows,
            duration_seconds=duration,
            status=status,
            failed=failed,
        )

    def model_skipped(self, model_name: str, reason: str) -> None:
        self._emit("model_skipped", model=model_name, reason=reason)

    def run_finished(self, *, ok: int, errored: int, skipped: int) -> None:
        self._emit("run_finished", ok=ok, errored=errored, skipped=skipped)
        self.close()

    def publication(self, message: str) -> None:
        # Publication telemetry is free text from the adapter; the file carries
        # only structured fields.
        return

    def detail(self, message: str) -> None:
        # Forwarded log records are free-form and can carry anything a library
        # logged; they are the reason this file has no text field at all.
        return


@contextlib.contextmanager
def record_run_events(project_dir: Path, *, command: str, invocation_id: str) -> Iterator[None]:
    """Write the event file for one ``run``/``build`` invocation while the body runs.

    Enters before the run so the file exists as soon as ``run_started`` fires,
    and closes it on the way out even when the run raises, leaving a file with
    no ``run_finished`` for a reader to treat as a crashed run.
    """

    def target_dir() -> Path:
        project, _, _ = load_project(project_dir)
        return resolve_within_project(
            project.target_path, project_dir, surface="`target-path`"
        )

    writer = RunEventWriter(
        target_dir,
        command=command,
        invocation_id=invocation_id,
        clock=time.monotonic,
    )
    try:
        with also_report_to(writer):
            yield
    finally:
        writer.close()

