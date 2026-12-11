"""The per-run event file's contract (ALE-1007, ADR-0076).

A second reporter fanned out beside the terminal one writes one JSON object per
line to ``target/runs/``. These pin the shape a reader can rely on, that it
carries nothing the ledger does not, and the rules for keeping and cleaning it.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from stel.progress import (
    OutputLevel,
    _NullReporter,
    _TerminalReporter,
    also_report_to,
    configure_progress,
    get_reporter,
    reporter_is_active,
    set_reporter,
)
from stel.run_events import (
    PROGRESS_INTERVAL_SECONDS,
    RUN_EVENTS_DIRNAME,
    RUN_EVENTS_KEEP,
    RUN_EVENTS_SCHEMA_VERSION,
    RunEventWriter,
    clean_run_events,
    is_run_event_name,
    new_invocation_id,
    prune_run_events,
)

INVOCATION = "a" * 32


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def _restore_reporter() -> Iterator[None]:
    yield
    set_reporter(None)


def _writer(target: Path, clock: Callable[[], float] | None = None) -> RunEventWriter:
    return RunEventWriter(
        lambda: target,
        command="build",
        invocation_id=INVOCATION,
        clock=clock if clock is not None else _Clock(),
    )


def _events(target: Path) -> list[dict[str, object]]:
    [path] = sorted((target / RUN_EVENTS_DIRNAME).iterdir())
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _start(writer: RunEventWriter) -> None:
    writer.run_started(
        2,
        target="dev",
        warehouse="duckdb",
        project_total=3,
        model_names=["a", "b"],
    )


def test_schema_v1_event_shapes_are_pinned(tmp_path: Path) -> None:
    """The keys of every event are the contract a reader parses. A new key is
    additive within v1; a removed or renamed one is v2, and must fail here."""
    writer = _writer(tmp_path)
    _start(writer)
    writer.source_discovered("docs", 4)
    writer.model_started("a", "extraction")
    with writer.model_task("a", "extraction", 4) as task:
        task.advance()
    writer.model_finished("a", "extraction", 4, 1.5, None, failed=False)
    writer.model_skipped("b", "upstream failed")
    writer.run_finished(ok=1, errored=0, skipped=1)

    events = _events(tmp_path)

    common = {"schema_version", "event", "invocation_id", "ts"}
    shapes = {event["event"]: set(event) - common for event in events}
    assert shapes == {
        "run_started": {
            "command", "started_at", "pid", "host", "target", "warehouse",
            "models_selected", "models_in_project", "model_names",
        },
        "source_discovered": {"source", "documents"},
        "model_started": {"model", "kind"},
        "model_progress": {"model", "kind", "done", "total"},
        "model_finished": {
            "model", "kind", "rows", "duration_seconds", "status", "failed",
        },
        "model_skipped": {"model", "reason"},
        "run_finished": {"ok", "errored", "skipped"},
    }
    assert [event["event"] for event in events] == [
        "run_started", "source_discovered", "model_started", "model_progress",
        "model_finished", "model_skipped", "run_finished",
    ]
    assert RUN_EVENTS_SCHEMA_VERSION == 1
    assert {event["schema_version"] for event in events} == {1}
    assert {event["invocation_id"] for event in events} == {INVOCATION}
    assert isinstance(events[0]["pid"], int) and events[0]["pid"] > 0
    assert events[0]["host"]


def test_the_file_carries_no_detail_publication_or_error_text(tmp_path: Path) -> None:
    """The ledger shows names, counts, durations and statuses. `detail()` forwards
    free-form log records and `publication()` adapter text; a prompt, a document
    snippet or a provider error in either must never reach the file."""
    writer = _writer(tmp_path)
    _start(writer)
    writer.model_started("a", "extraction")
    writer.detail("SECRET-PROMPT sk-live-123 document body")
    writer.publication("job SECRET-JOB wrote 3 rows to secret_table")
    writer.model_finished("a", "extraction", 0, 0.1, None, failed=True)
    writer.run_finished(ok=0, errored=1, skipped=0)

    text = next((tmp_path / RUN_EVENTS_DIRNAME).iterdir()).read_text(encoding="utf-8")

    assert "SECRET" not in text and "sk-live" not in text and "document body" not in text


def test_progress_is_throttled_to_one_event_per_second_per_model(tmp_path: Path) -> None:
    clock = _Clock()
    writer = _writer(tmp_path, clock)
    _start(writer)
    with writer.model_task("a", "embed", 100) as a, writer.model_task("b", "embed", 100) as b:
        for _ in range(10):
            a.advance()
            clock.now += PROGRESS_INTERVAL_SECONDS / 20
        # Another model has its own budget: it is not starved by the first.
        b.advance()
        clock.now += PROGRESS_INTERVAL_SECONDS
        a.advance()

    progress = [e for e in _events(tmp_path) if e["event"] == "model_progress"]

    assert [(e["model"], e["done"]) for e in progress] == [("a", 1), ("b", 1), ("a", 11)]


def test_nothing_is_written_before_a_run_starts(tmp_path: Path) -> None:
    """A command refused by validation never reaches `run_started`, so it must
    not leave a file that would crowd a real run out of the kept twenty."""
    writer = _writer(tmp_path)
    writer.model_started("a", "extraction")
    writer.run_finished(ok=0, errored=0, skipped=0)

    assert not (tmp_path / RUN_EVENTS_DIRNAME).exists()


def test_a_write_failure_stops_the_file_and_never_raises(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / RUN_EVENTS_DIRNAME).write_text("a file where the directory goes", encoding="utf-8")
    writer = _writer(tmp_path)

    _start(writer)
    writer.model_started("a", "extraction")
    writer.run_finished(ok=1, errored=0, skipped=0)

    assert "run event file stopped" in caplog.text
    assert str(tmp_path) not in caplog.text


class _FullDisk(io.StringIO):
    """A stream whose writes land in the buffer but whose flush and close fail."""

    def flush(self) -> None:
        raise OSError(28, "No space left on device /secret/path")

    def close(self) -> None:
        raise OSError(28, "No space left on device /secret/path")


def test_a_flush_failure_does_not_make_the_final_close_raise(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Closing flushes what a failed write left buffered, so it fails the same
    way; that must neither abort a successful run nor repeat the warning."""
    writer = _writer(tmp_path)
    _start(writer)
    writer._stream = _FullDisk()  # the disk fills after the file was opened

    writer.model_started("a", "extraction")
    writer.run_finished(ok=1, errored=0, skipped=0)
    writer.close()

    assert caplog.text.count("run event file stopped") == 1
    assert "/secret/path" not in caplog.text


def test_a_retention_failure_disables_the_file_instead_of_aborting_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise OSError(13, "denied /secret/path")

    monkeypatch.setattr("stel.run_events.prune_run_events", refuse)
    writer = _writer(tmp_path)

    _start(writer)
    writer.model_started("a", "extraction")
    writer.run_finished(ok=1, errored=0, skipped=0)

    assert caplog.text.count("run event file stopped") == 1
    assert "/secret/path" not in caplog.text
    # The stream opened for this run was closed, not left behind.
    [path] = (tmp_path / RUN_EVENTS_DIRNAME).iterdir()
    path.unlink()


def _touch_event_files(target: Path, count: int) -> list[Path]:
    runs = target / RUN_EVENTS_DIRNAME
    runs.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(count):
        path = runs / f"20260101T0000{index:02d}Z-{index:032x}.jsonl"
        path.write_text("{}\n", encoding="utf-8")
        paths.append(path)
    return paths


def test_only_the_newest_twenty_are_kept_and_foreign_files_are_not_ours(
    tmp_path: Path,
) -> None:
    paths = _touch_event_files(tmp_path, RUN_EVENTS_KEEP + 3)
    foreign = tmp_path / RUN_EVENTS_DIRNAME / "notes.jsonl"
    foreign.write_text("mine", encoding="utf-8")

    prune_run_events(tmp_path, keep=RUN_EVENTS_KEEP)

    assert [p.exists() for p in paths] == [False] * 3 + [True] * RUN_EVENTS_KEEP
    assert foreign.exists()


def test_a_new_file_counts_toward_the_twenty(tmp_path: Path) -> None:
    _touch_event_files(tmp_path, RUN_EVENTS_KEEP)

    _start(_writer(tmp_path))

    names = [p.name for p in (tmp_path / RUN_EVENTS_DIRNAME).iterdir()]
    assert len(names) == RUN_EVENTS_KEEP and any(INVOCATION in n for n in names)


def test_clean_removes_event_files_and_the_directory_only_when_nothing_else_is_there(
    tmp_path: Path,
) -> None:
    _touch_event_files(tmp_path, 2)
    clean_run_events(tmp_path)
    assert not (tmp_path / RUN_EVENTS_DIRNAME).exists()

    _touch_event_files(tmp_path, 2)
    foreign = tmp_path / RUN_EVENTS_DIRNAME / "keep.txt"
    foreign.write_text("not stel's", encoding="utf-8")
    clean_run_events(tmp_path)

    assert [p.name for p in (tmp_path / RUN_EVENTS_DIRNAME).iterdir()] == ["keep.txt"]


def test_clean_and_prune_leave_a_linked_file_alone(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("precious", encoding="utf-8")
    runs = tmp_path / "target" / RUN_EVENTS_DIRNAME
    runs.mkdir(parents=True)
    link = runs / f"20260101T000000Z-{'b' * 32}.jsonl"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable")

    clean_run_events(tmp_path / "target")

    assert outside.read_text(encoding="utf-8") == "precious"
    assert link.is_symlink()


def test_event_names_are_recognised_by_shape() -> None:
    assert is_run_event_name(f"20261210T031500Z-{new_invocation_id()}.jsonl")
    assert not is_run_event_name("notes.jsonl")
    assert not is_run_event_name(f"20261210T031500Z-{'z' * 32}.jsonl")


def test_a_symlinked_runs_directory_is_not_written_through(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    target = tmp_path / "target"
    target.mkdir()
    try:
        (target / RUN_EVENTS_DIRNAME).symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")

    _start(_writer(target))

    assert list(elsewhere.iterdir()) == []


# ─── the fan-out leaves the terminal alone ─────────────────────────────────


class _Spy(_NullReporter):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def model_started(self, model_name: str, kind: str) -> None:
        self.calls.append(f"started {model_name}")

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
        self.calls.append(f"finished {model_name}")


def test_the_second_reporter_receives_what_the_first_does_and_is_removed_after() -> None:
    primary, secondary = _Spy(), _Spy()
    set_reporter(primary)

    with pytest.raises(RuntimeError), also_report_to(secondary):
        get_reporter().model_started("a", "embed")
        get_reporter().model_finished("a", "embed", 1, 0.1, None, failed=False)
        raise RuntimeError

    assert primary.calls == secondary.calls == ["started a", "finished a"]
    assert get_reporter() is primary


def test_a_second_reporter_does_not_make_a_quiet_run_look_rendered() -> None:
    """`--json` installs no terminal reporter, so log records that a reporter
    would render must keep printing; the event file renders nothing."""
    configure_progress(OutputLevel.QUIET)
    assert not reporter_is_active()

    with also_report_to(_Spy()):
        assert not reporter_is_active()

    configure_progress(OutputLevel.NORMAL)
    with also_report_to(_Spy()):
        assert reporter_is_active()


def test_the_ledger_text_is_identical_with_and_without_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The footer prints elapsed time; hold it still so only the text is compared.
    monkeypatch.setattr("stel.progress.now_monotonic", lambda: 5.0)

    def render(extra: bool) -> str:
        stream = io.StringIO()
        set_reporter(_TerminalReporter(stream, level=OutputLevel.NORMAL, bars=False))
        def script() -> None:
            reporter = get_reporter()
            reporter.run_started(
                1, target="dev", warehouse="duckdb", project_total=1, model_names=["a"]
            )
            reporter.model_started("a", "embed")
            reporter.model_finished("a", "embed", 3, 1.0, None, failed=False)
            reporter.run_finished(ok=1, errored=0, skipped=0)

        if extra:
            with also_report_to(_writer(tmp_path)):
                script()
        else:
            script()
        return stream.getvalue()

    assert render(extra=True) == render(extra=False)
    assert "started" not in render(extra=False).lower()
