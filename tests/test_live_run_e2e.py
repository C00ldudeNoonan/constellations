"""`stel ui` follows a `stel run` in another process on DuckDB (ALE-1009).

The run is a real subprocess, held mid-model by a transform that waits for a
file, so the page is read while the run holds the warehouse.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

import pytest

from stel.ui import ui_server

pytestmark = pytest.mark.e2e

_WAIT_SECONDS = 120

_TRANSFORM = """\
import time
from pathlib import Path


def run(deps):
    gate = Path(__file__).resolve().parent.parent / "gate"
    deadline = time.monotonic() + 120
    while not gate.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    return deps["notes"]
"""


def _project(root: Path) -> Path:
    files = {
        "stel_project.yml": "name: live\nversion: '0.1.0'\nprofile: live\n",
        "profiles.yml": "live:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
        "        type: duckdb\n        path: ./target/db.duckdb\n        schema: main\n",
        "sources/src.yml": "version: 2\nsources:\n  - name: docs\n    path: data/docs\n"
        "    file_pattern: '*.json'\n",
        "models/m.yml": "version: 2\nmodels:\n  - name: notes\n    source: ref('docs')\n"
        "    extraction:\n      backend: json\n      options:\n        fields: [note_id]\n"
        "  - name: held\n    depends_on: [ref('notes')]\n    transform:\n"
        "      type: python\n      module: transforms.held\n",
        "transforms/held.py": _TRANSFORM,
        "data/docs/d0.json": json.dumps({"note_id": "n0"}),
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    (root / "target").mkdir()
    return root


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return _project(tmp_path / "proj")


@pytest.fixture
def live(project: Path) -> Iterator[Callable[[], tuple[dict[str, Any] | None, str]]]:
    """The UI, served before the run starts: (`/api/live`'s run, `/live.html`)."""
    httpd = ui_server(project, port=0, sentences=False, previews=False, sessions=None)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    def _get(path: str) -> str:
        conn = HTTPConnection("127.0.0.1", httpd.server_port, timeout=10)
        try:
            conn.request("GET", path, headers={"Sec-Fetch-Site": "same-origin"})
            response = conn.getresponse()
            body = response.read().decode("utf-8")
            assert response.status == 200, body
            return body
        finally:
            conn.close()

    try:
        yield lambda: (json.loads(_get("/api/live"))["run"], _get("/live.html"))
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture
def stel_run(project: Path) -> Iterator[subprocess.Popen[bytes]]:
    log = project / "run.log"
    with log.open("wb") as stream:
        child = subprocess.Popen(
            [sys.executable, "-m", "stel.cli", "--project-dir", str(project), "run"],
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    try:
        yield child
    finally:
        (project / "gate").touch()  # lets a held run end however the test did
        child.wait(timeout=_WAIT_SECONDS)


def _until_held(
    read: Callable[[], tuple[dict[str, Any] | None, str]],
    child: subprocess.Popen[bytes],
    project: Path,
) -> tuple[dict[str, Any], str]:
    deadline = time.monotonic() + _WAIT_SECONDS
    while time.monotonic() < deadline:
        run, page = read()
        running = [m["name"] for m in run["models"] if m["status"] == "running"] if run else []
        if running == ["held"]:
            assert run is not None
            return run, page
        assert child.poll() is None, (project / "run.log").read_text(encoding="utf-8")
        time.sleep(0.1)
    pytest.fail("the run never reached the held model")


def test_the_page_follows_a_run_in_another_process_to_its_end(
    project: Path,
    live: Callable[[], tuple[dict[str, Any] | None, str]],
    stel_run: subprocess.Popen[bytes],
) -> None:
    during, page = _until_held(live, stel_run, project)
    assert (during["state"], during["process"]) == ("running", "alive")
    assert (during["models_completed"], during["models_selected"]) == (1, 2)
    assert "process alive (this host)" in page and "held" in page

    (project / "gate").touch()
    assert stel_run.wait(timeout=_WAIT_SECONDS) == 0
    after, page = live()
    assert after is not None
    assert after["invocation_id"] == during["invocation_id"]
    assert (after["state"], after["models_completed"]) == ("finished", 2)
    assert "2 ok, 0 errored, 0 skipped" in page


def test_a_killed_run_is_shown_as_stopped_not_slow(
    project: Path,
    live: Callable[[], tuple[dict[str, Any] | None, str]],
    stel_run: subprocess.Popen[bytes],
) -> None:
    during, _ = _until_held(live, stel_run, project)
    # The pid the run wrote, not the Popen one: a venv's python can be a launcher.
    os.kill(during["pid"], signal.SIGTERM if os.name == "nt" else signal.SIGKILL)
    stel_run.wait(timeout=_WAIT_SECONDS)

    after, page = live()
    assert after is not None
    assert (after["state"], after["process"]) == ("stopped", "dead")
    assert "stopped without finishing" in page
