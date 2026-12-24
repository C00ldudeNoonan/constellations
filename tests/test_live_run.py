"""The live run page's reader and routes (ALE-1009, ADR-0076).

Event files here are hand-written so the crashed, quiet, foreign and hostile
cases are exact; `test_live_run_e2e.py` follows a real run.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

import pytest

import stel.live_run as live_run_module
from stel.live_run import LiveRunReader, live_run, process_liveness
from stel.ui import ui_server

_NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)


def _ago(seconds: float) -> str:
    return (_NOW - timedelta(seconds=seconds)).isoformat()


def _event(event: str, seconds_ago: float, **fields: Any) -> dict[str, Any]:
    return {"schema_version": 1, "event": event, "invocation_id": "a" * 32,
            "ts": _ago(seconds_ago), **fields}


def _started(seconds_ago: float, **overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "command": "run", "started_at": _ago(seconds_ago), "pid": os.getpid(),
        "host": socket.gethostname(), "target": "dev", "warehouse": "duckdb",
        "models_selected": 2, "models_in_project": 2, "model_names": ["a", "b"],
    }
    return _event("run_started", seconds_ago, **{**fields, **overrides})


def _write(target: Path, events: list[dict[str, Any]], *, stamp: str = "20261216T115000Z",
           tail: str = "") -> Path:
    runs = target / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / f"{stamp}-{'a' * 32}.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in events) + tail,
                    encoding="utf-8", newline="\n")
    return path


def _dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def _read(target: Path) -> dict[str, Any]:
    run = live_run(target, now=_NOW)
    assert run is not None
    return run


def test_no_event_file_is_no_run(tmp_path: Path) -> None:
    assert live_run(tmp_path, now=_NOW) is None


def test_a_running_model_shows_progress_and_elapsed_time(tmp_path: Path) -> None:
    _write(tmp_path, [
        _started(30),
        _event("model_started", 20, model="a", kind="embed"),
        _event("model_progress", 5, model="a", kind="embed", done=3, total=10),
    ])
    run = _read(tmp_path)
    assert (run["state"], run["process"], run["quiet"]) == ("running", "alive", False)
    assert (run["elapsed_seconds"], run["seconds_since_event"]) == (30, 5)
    a, b = run["models"]
    assert (a["status"], a["done"], a["total"], a["elapsed_seconds"]) == ("running", 3, 10, 20)
    assert (b["name"], b["status"]) == ("b", "pending")


def test_a_slow_run_and_a_crashed_run_are_told_apart(tmp_path: Path) -> None:
    """Both are quiet for ten minutes with no `run_finished`; only the writer differs."""
    events = [_started(700), _event("model_started", 600, model="a", kind="llm")]
    _write(tmp_path, events)
    slow = _read(tmp_path)
    events[0]["pid"] = _dead_pid()
    _write(tmp_path, events)
    crashed = _read(tmp_path)

    assert (slow["state"], slow["process"], slow["quiet"]) == ("running", "alive", True)
    assert (crashed["state"], crashed["process"], crashed["quiet"]) == ("stopped", "dead", True)
    assert slow["seconds_since_event"] == crashed["seconds_since_event"] == 600
    # The slow run's clock keeps going; the crashed one's stopped at its last event.
    assert slow["models"][0]["elapsed_seconds"] == 600
    assert crashed["models"][0]["elapsed_seconds"] == 0


def test_another_hosts_pid_is_never_asked_about(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(pid: int) -> str:
        raise AssertionError("asked about a pid from another host")

    monkeypatch.setattr(live_run_module, "process_liveness", refuse)
    _write(tmp_path, [_started(10, host="some-other-host")])
    assert (_read(tmp_path)["state"], _read(tmp_path)["process"]) == ("unknown", "unknown")


def test_a_finished_run_reports_its_totals_and_is_not_quiet(tmp_path: Path) -> None:
    _write(tmp_path, [
        _started(900),
        _event("model_finished", 800, model="a", kind="llm", rows=4, duration_seconds=2.5,
               status=None, failed=False),
        _event("model_skipped", 800, model="b", reason="upstream failed"),
        _event("run_finished", 800, ok=1, errored=0, skipped=1),
    ])
    run = _read(tmp_path)
    assert (run["state"], run["quiet"], run["elapsed_seconds"]) == ("finished", False, 100)
    assert run["finished"] == {"ok": 1, "errored": 0, "skipped": 1}
    assert [m["status"] for m in run["models"]] == ["done", "skipped"]
    assert run["models_completed"] == 2


def test_the_newest_file_is_followed(tmp_path: Path) -> None:
    _write(tmp_path, [_started(10, command="old")], stamp="20261215T000000Z")
    _write(tmp_path, [_started(10, command="new")], stamp="20261216T000000Z")
    assert _read(tmp_path)["command"] == "new"


def test_bad_and_half_written_lines_are_skipped_not_fatal(tmp_path: Path) -> None:
    hostile = [
        "not json",
        "[1, 2]",
        json.dumps({**_started(10), "schema_version": 2}),
        "[" * 100_000,
    ]
    path = _write(tmp_path, [
        _started(10),
        _event("model_progress", 5, model="a", done=True, total=-1),
        _event("model_finished", 5, model="b", rows="9", duration_seconds=float("inf")),
        _event("a_later_addition", 1, anything=1),
    ])
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(hostile) + "\n" + '{"schema_version": 1, "event": "run_fin')
    run = _read(tmp_path)
    assert run["unreadable_lines"] == len(hostile)
    assert run["finished"] is None  # the unterminated line was not read
    a, b = run["models"]
    assert (a["done"], a["total"], b["rows"], b["elapsed_seconds"]) == (None, None, None, None)


@pytest.mark.parametrize("change", ["truncated", "rewritten in place"])
def test_a_file_replaced_under_the_same_name_is_read_from_the_start(
    tmp_path: Path, change: str
) -> None:
    """Issue #1021 (ALE-1068): a reader that resumes from its offset must notice
    the bytes before it are no longer the ones it folded."""
    reader = LiveRunReader(tmp_path)
    # Past the bytes the reader compares, so a truncation keeps them unchanged.
    padding = [_event("model_progress", 6, model="b", done=i, total=99) for i in range(60)]
    kept = [_started(10, command="old"), *padding]
    path = _write(tmp_path, [*kept, _event("model_finished", 5, model="a", rows=1)])
    assert path.stat().st_size > 8192
    assert reader.read(now=_NOW) is not None
    old_size = path.stat().st_size
    if change == "truncated":
        new = kept
    else:
        # Longer than before, so only the first bytes can tell it apart.
        new = [_started(10, command="new"), *padding, *[_event("model_skipped", 5, model="b")] * 2]
    path.write_text("".join(json.dumps(e) + "\n" for e in new), encoding="utf-8",
                    newline="\n")
    assert (path.stat().st_size < old_size) == (change == "truncated")
    run = reader.read(now=_NOW)
    assert run is not None
    assert run["command"] == ("old" if change == "truncated" else "new")
    assert run["models"][0]["status"] == "pending"  # `a` finished only in the old file


def test_a_half_written_line_is_read_once_it_is_finished(tmp_path: Path) -> None:
    """Issue #1021 (ALE-1068): the offset stops before an unterminated line, so
    the next poll reads all of it rather than its second half."""
    reader = LiveRunReader(tmp_path)
    finished = json.dumps(_event("run_finished", 1, ok=2, errored=0, skipped=0))
    path = _write(tmp_path, [_started(10)], tail=finished[:20])
    first = reader.read(now=_NOW)
    assert first is not None and first["finished"] is None
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(finished[20:] + "\n")
    run = reader.read(now=_NOW)
    assert run is not None and run["unreadable_lines"] == 0
    assert run["finished"] == {"ok": 2, "errored": 0, "skipped": 0}


@pytest.mark.parametrize("polls", [1, 2])
def test_a_line_past_the_cap_is_dropped_not_held(
    tmp_path: Path, polls: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #1021 (ALE-1068): the reader holds at most `MAX_LINE_BYTES` of one
    line, so a huge line is counted unreadable even when it is valid JSON, whether
    it arrives whole or across polls."""
    cap = 64 * 1024  # below the read chunk, so both the whole and the split path run
    monkeypatch.setattr(live_run_module, "MAX_LINE_BYTES", cap)
    reader = LiveRunReader(tmp_path)
    huge = json.dumps(_event("run_finished", 1, ok=9, pad="x" * (3 * cap)))
    after = json.dumps(_event("model_finished", 1, model="a", rows=3)) + "\n"
    if polls == 1:
        _write(tmp_path, [_started(10)], tail=huge + "\n" + after)
    else:
        path = _write(tmp_path, [_started(10)], tail=huge[: cap + 10])
        reader.read(now=_NOW)
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(huge[cap + 10 :] + "\n" + after)
    run = reader.read(now=_NOW)
    assert run is not None and run["unreadable_lines"] == 1
    assert run["finished"] is None
    assert run["models"][0]["rows"] == 3


@pytest.mark.parametrize("pid", [0, -1, 2**40])
def test_a_pid_that_is_not_a_process_is_never_passed_to_the_os(
    pid: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "kill", lambda *args: pytest.fail("os.kill was called"))
    assert process_liveness(pid) == "unknown"


def test_asking_whether_a_process_is_alive_does_not_end_it() -> None:
    """On Windows `os.kill(pid, 0)` terminates the process it was asked about."""
    child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                             stdin=subprocess.PIPE)
    try:
        assert process_liveness(child.pid) == "alive"
        with pytest.raises(subprocess.TimeoutExpired):
            child.wait(timeout=1)
    finally:
        child.communicate(timeout=30)
    assert child.returncode == 0
    assert process_liveness(child.pid) == "dead"


# --- routes ----------------------------------------------------------------


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "target").mkdir()
    (tmp_path / "stel_project.yml").write_text("name: live\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def get(project: Path) -> Iterator[Any]:
    httpd = ui_server(project, port=0, sentences=False, previews=False, sessions=None)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    def _get(path: str, *, fetch_site: str = "same-origin") -> tuple[int, str]:
        conn = HTTPConnection("127.0.0.1", httpd.server_port, timeout=10)
        try:
            conn.request("GET", path, headers={"Sec-Fetch-Site": fetch_site})
            response = conn.getresponse()
            return response.status, response.read().decode("utf-8")
        finally:
            conn.close()

    try:
        yield _get
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_page_before_any_run_says_how_to_start_one(get: Any) -> None:
    status, page = get("/live.html")
    assert status == 200 and "No run has written an event file yet" in page
    assert json.loads(get("/api/live")[1]) == {"run": None}
    assert 'src="/static/live.js"' in page
    assert get("/static/live.js")[0] == 200


def test_event_text_is_escaped_and_never_becomes_a_link(get: Any, project: Path) -> None:
    attack = '<script>alert(1)</script><a href="javascript:x">'
    _write(project / "target", [
        _started(10, command=attack, target=attack, host=attack, invocation_id=attack,
                 model_names=[attack]),
        _event("source_discovered", 5, source=attack, documents=1),
        _event("model_finished", 5, model=attack, kind=attack, status=attack),
    ])
    status, page = get("/live.html")
    assert status == 200
    assert "<script>alert" not in page and "javascript:x\">" not in page
    assert "&lt;script&gt;" in page


def test_quiet_and_dead_reach_the_page(get: Any, project: Path) -> None:
    _write(project / "target", [_started(100_000, pid=_dead_pid())])
    page = get("/live.html")[1]
    assert "stopped without finishing" in page
    assert "No event for" in page and "process dead" in page


def test_live_data_requires_same_origin(get: Any) -> None:
    assert get("/api/live", fetch_site="cross-site")[0] == 403


def test_a_linked_runs_directory_is_refused(get: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live_run_module, "is_link", lambda path: path.name == "runs")
    status, body = get("/api/live")
    assert status == 500 and "link" in body


def test_an_out_of_range_duration_is_an_invalid_field_not_a_dropped_connection(
    get: Any, project: Path
) -> None:
    """Issue #1021 (ALE-1068): JSON integers are unbounded, and `float(10**400)`
    raised `OverflowError` past the error boundary, closing the connection."""
    _write(project / "target", [
        _started(10),
        _event("model_finished", 5, model="a", duration_seconds=10**400),
    ])
    assert get("/live.html")[0] == 200
    status, body = get("/api/live")
    assert status == 200 and json.loads(body)["run"]["models"][0]["elapsed_seconds"] is None


class _CountingReads:
    """A binary handle that records how many bytes each read returned."""

    def __init__(self, handle: Any, counts: list[int]) -> None:
        self._handle = handle
        self._counts = counts

    def __enter__(self) -> _CountingReads:
        return self

    def __exit__(self, *exc: object) -> None:
        self._handle.close()

    def fileno(self) -> int:
        return self._handle.fileno()

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._handle.seek(offset, whence)

    def read(self, size: int = -1) -> bytes:
        data = self._handle.read(size)
        self._counts.append(len(data))
        return data


def test_a_poll_reads_what_was_appended_not_the_whole_file(
    get: Any, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #1021 (ALE-1068): every poll reread and refolded the whole file; an
    82 MB one took 13 s and 183 MB a request."""
    progress = [_event("model_progress", 5, model="a", done=i, total=10**6)
                for i in range(10_000)]
    path = _write(project / "target", [_started(10), *progress])
    assert path.stat().st_size > 1_000_000
    counts: list[int] = []
    real_open = Path.open

    def counting_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        handle = real_open(self, *args, **kwargs)
        return _CountingReads(handle, counts) if self.suffix == ".jsonl" else handle

    monkeypatch.setattr(Path, "open", counting_open)
    assert get("/api/live")[0] == 200
    with real_open(path, "a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(_event("model_finished", 1, model="a", rows=7)) + "\n")
    counts.clear()
    run = json.loads(get("/api/live")[1])["run"]
    assert run["models"][0]["rows"] == 7
    assert 0 < sum(counts) < 16_384
