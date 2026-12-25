"""The run history page and each kept run's page (ALE-1056, ADR-0076).

The history is the event files `run_events.py` keeps under `target/runs/`; the
retention bound and `stel clean` are pinned in `test_run_events.py`. Files here
are hand-written so the outcomes and the hostile cases are exact.
"""

from __future__ import annotations

import json
import os
import socket
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

import pytest

from stel.live_run import RunHistoryReader
from stel.run_events import RUN_EVENTS_KEEP
from stel.ui import ui_server

_NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)


def _ago(seconds: float) -> str:
    return (_NOW - timedelta(seconds=seconds)).isoformat()


def _event(event: str, seconds_ago: float, **fields: Any) -> dict[str, Any]:
    return {"schema_version": 1, "event": event, "invocation_id": "f" * 32,
            "ts": _ago(seconds_ago), **fields}


def _started(seconds_ago: float, **overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "command": "run", "started_at": _ago(seconds_ago), "pid": os.getpid(),
        "host": socket.gethostname(), "target": "dev", "warehouse": "duckdb",
        "models_selected": 2, "models_in_project": 2, "model_names": ["a", "b"],
    }
    return _event("run_started", seconds_ago, **{**fields, **overrides})


def _write(target: Path, run_id: str, stamp: str, events: list[dict[str, Any]]) -> Path:
    runs = target / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / f"{stamp}-{run_id}.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8",
                    newline="\n")
    return path


def _succeeded() -> list[dict[str, Any]]:
    return [
        _started(900),
        _event("model_finished", 850, model="a", kind="llm", rows=4, duration_seconds=50,
               status=None, failed=False),
        _event("model_skipped", 850, model="b", reason="upstream failed"),
        _event("run_finished", 800, ok=1, errored=0, skipped=1),
    ]


def _failed() -> list[dict[str, Any]]:
    return [
        _started(600, command="build"),
        _event("model_finished", 590, model="a", kind="llm", rows=0, duration_seconds=10,
               status=None, failed=True),
        _event("run_finished", 590, ok=0, errored=1, skipped=1),
    ]


def _unfinished() -> list[dict[str, Any]]:
    return [_started(30), _event("model_finished", 20, model="a", kind="llm", rows=1,
                                 duration_seconds=10, status=None, failed=False)]


def test_runs_are_newest_first_with_their_outcome_and_counts(tmp_path: Path) -> None:
    _write(tmp_path, "1" * 32, "20261216T100000Z", _succeeded())
    _write(tmp_path, "3" * 32, "20261216T115930Z", _unfinished())
    _write(tmp_path, "2" * 32, "20261216T110000Z", _failed())
    rows = RunHistoryReader(tmp_path).runs(now=_NOW)
    assert [r["invocation_id"] for r in rows] == ["3" * 32, "2" * 32, "1" * 32]
    running, failed, succeeded = rows
    assert (running["outcome"], running["models_built"], running["elapsed_seconds"]) == (
        "running", 1, 30)
    assert (failed["outcome"], failed["command"], failed["models_failed"],
            failed["models_skipped"]) == ("failed", "build", 1, 1)
    assert (succeeded["outcome"], succeeded["elapsed_seconds"], succeeded["models_built"],
            succeeded["models_skipped"]) == ("succeeded", 100, 1, 1)


def test_only_the_kept_number_of_files_is_read(tmp_path: Path) -> None:
    """Files past the writer's bound (left by hand or another tool) are not folded,
    so a request costs no more than retention allows."""
    for i in range(RUN_EVENTS_KEEP + 5):
        _write(tmp_path, f"{i:032x}", f"20261216T{i // 60:02d}{i % 60:02d}00Z", _succeeded())
    rows = RunHistoryReader(tmp_path).runs(now=_NOW)
    assert len(rows) == RUN_EVENTS_KEEP
    assert rows[0]["invocation_id"] == f"{RUN_EVENTS_KEEP + 4:032x}"
    assert rows[-1]["invocation_id"] == f"{5:032x}"


def test_a_file_with_no_readable_start_still_has_a_row(tmp_path: Path) -> None:
    path = _write(tmp_path, "4" * 32, "20261216T090000Z", [])
    path.write_text("not json\n", encoding="utf-8", newline="\n")
    (row,) = RunHistoryReader(tmp_path).runs(now=_NOW)
    assert row["started_at"] == "2026-12-16T09:00:00+00:00"  # from the file's name
    assert (row["unreadable_lines"], row["command"]) == (1, "")


def test_a_finished_file_is_not_read_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write(tmp_path, "1" * 32, "20261216T100000Z",
                  [*_succeeded(), *[_event("model_progress", 850, model="a", done=i, total=9)
                                    for i in range(2000)]])
    reader = RunHistoryReader(tmp_path)
    reader.runs(now=_NOW)
    reads: list[int] = []
    real_open = Path.open

    class _Counting:
        def __init__(self, handle: Any) -> None:
            self._handle = handle

        def __enter__(self) -> _Counting:
            return self

        def __exit__(self, *exc: object) -> None:
            self._handle.close()

        def fileno(self) -> int:
            return self._handle.fileno()

        def seek(self, offset: int, whence: int = 0) -> int:
            return self._handle.seek(offset, whence)

        def read(self, size: int = -1) -> bytes:
            data = self._handle.read(size)
            reads.append(len(data))
            return data

    def counting_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        handle = real_open(self, *args, **kwargs)
        return _Counting(handle) if self.suffix == ".jsonl" else handle

    monkeypatch.setattr(Path, "open", counting_open)
    assert path.stat().st_size > 100_000
    assert reader.runs(now=_NOW)[0]["outcome"] == "succeeded"
    assert sum(reads) <= 4096


# --- routes ----------------------------------------------------------------


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "target").mkdir()
    (tmp_path / "stel_project.yml").write_text("name: history\n", encoding="utf-8")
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


def test_history_before_any_run_says_how_to_start_one(get: Any) -> None:
    status, page = get("/history.html")
    assert status == 200 and "No run has written an event file yet" in page
    assert json.loads(get("/api/runs")[1]) == {"runs": []}


def test_a_row_opens_that_run_not_the_newest(get: Any, project: Path) -> None:
    old, new = "1" * 32, "2" * 32
    _write(project / "target", old, "20261216T100000Z", _failed())
    _write(project / "target", new, "20261216T110000Z", _succeeded())
    page = get("/history.html")[1]
    assert page.index(f'href="/runs/{new}.html"') < page.index(f'href="/runs/{old}.html"')
    status, detail = get(f"/runs/{old}.html")
    assert status == 200 and "<code>stel build</code>" in detail
    assert json.loads(get(f"/api/runs/{old}")[1])["run"]["command"] == "build"
    assert json.loads(get(f"/api/runs/{new}")[1])["run"]["command"] == "run"
    # An ended run does not move, so its page is not refetched; the live page is.
    assert "live.js" not in detail
    assert 'src="/static/live.js"' in get("/live.html")[1]


def test_a_run_that_may_still_be_going_refetches_its_own_page(get: Any, project: Path) -> None:
    run_id = "3" * 32
    _write(project / "target", run_id, "20261216T115930Z", _unfinished())
    assert 'src="/static/live.js"' in get(f"/runs/{run_id}.html")[1]
    script = get("/static/live.js")[1]
    assert "window.location.pathname" in script and '"/live.html"' not in script


@pytest.mark.parametrize("path", [
    f"/runs/{'9' * 32}.html", f"/api/runs/{'9' * 32}",  # no such run
    "/runs/../manifest.html", f"/runs/{'A' * 32}.html", "/api/runs/..%2Fmanifest",
])
def test_an_unknown_or_malformed_run_id_is_404(get: Any, project: Path, path: str) -> None:
    _write(project / "target", "1" * 32, "20261216T100000Z", _succeeded())
    assert get(path)[0] == 404


def test_event_text_is_escaped_and_the_link_uses_the_file_name(get: Any, project: Path) -> None:
    """The `invocation_id` inside a file is untrusted text; only the id the file's
    name carries, which is 32 hex digits, ever reaches an href."""
    attack = '"><script>alert(1)</script><a href="javascript:x">'
    run_id = "5" * 32
    _write(project / "target", run_id, "20261216T100000Z", [
        _started(10, command=attack, target=attack, invocation_id=attack, model_names=[attack],
                 started_at=attack),
        _event("model_finished", 5, model=attack, kind=attack, status=attack, failed=False),
    ])
    for path in ("/history.html", f"/runs/{run_id}.html"):
        status, page = get(path)
        assert status == 200
        assert "<script>alert" not in page and 'href="javascript:x"' not in page
        assert "&lt;script&gt;" in page
    hrefs = [part.split('"', 1)[0] for part in get("/history.html")[1].split('href="')[1:]]
    assert f"/runs/{run_id}.html" in hrefs and all("script" not in h for h in hrefs)


def test_run_data_requires_same_origin(get: Any) -> None:
    assert get("/api/runs", fetch_site="cross-site")[0] == 403
    assert get(f"/api/runs/{'1' * 32}", fetch_site="cross-site")[0] == 403
