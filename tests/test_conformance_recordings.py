"""The recordings the orchestrator conformance suite replays (issue #1113, ADR-0096).

`integrations/conformance` tests an integration against a stub `stel` that
replays these files. They are only worth replaying while they are what stel
prints, so every situation is run here with real stel and compared. After a
deliberate change to a result or to the manifest, rewrite them and review the diff:

    STEL_UPDATE_CONFORMANCE_RECORDINGS=1 uv run pytest -q tests/test_conformance_recordings.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import duckdb
import pytest
from click.testing import CliRunner
from stel_conformance import project, recordings

from stel.cli import cli

pytestmark = pytest.mark.e2e

_UPDATE = os.environ.get("STEL_UPDATE_CONFORMANCE_RECORDINGS") == "1"
_MAIN = "from stel.cli import main; main()"
_HOLDER = """\
import sys

import duckdb

connection = duckdb.connect(sys.argv[1])
print("ready", flush=True)
sys.stdin.read()
"""


@pytest.mark.parametrize("name", sorted(recordings.SEQUENCES))
def test_a_recorded_sequence_is_what_stel_prints(name: str, tmp_path: Path) -> None:
    sequence = recordings.SEQUENCES[name]
    root = tmp_path / "project"
    project.write_project(root, guard=sequence.guard, failing_test=sequence.failing_test)

    steps: list[dict[str, Any]] = []
    approval: list[str] = []
    for step in sequence.steps:
        step.arrange(root)
        extra = ["--approve-source-deletions", *approval] if step.how == "approved" else []
        exit_code, payload = _build(root, step.how, extra)
        steps.append({"name": step.name, "exit_code": exit_code, "payload": payload})
        error = payload["metadata"]["error"]
        found = recordings.APPROVAL.search(error["action"]) if error else None
        if found:
            approval = [found.group(1)]

    _compare(recordings.path_of(name), recordings.render(steps, root))


@pytest.mark.parametrize("search", [False, True], ids=["plain", "search"])
def test_a_recorded_manifest_is_what_stel_compiles(search: bool, tmp_path: Path) -> None:
    root = tmp_path / "project"
    project.write_project(root)
    if search:
        project.add_search_model(root)
    compiled = CliRunner().invoke(cli, ["--project-dir", str(root), "compile"])
    assert compiled.exit_code == 0, compiled.output

    manifest = json.loads((root / "target" / "manifest.json").read_text(encoding="utf-8"))
    _compare(recordings.manifest_path(search=search), recordings.render_manifest(manifest))


def test_the_approval_a_case_reads_is_in_the_refusal() -> None:
    """Cases 6 and 7 take the approval from `action`, as a person would."""
    refused = recordings.load("guarded")["deletion_refused"].payload
    assert recordings.APPROVAL.search(refused["metadata"]["error"]["action"])


def _build(root: Path, how: str, extra: list[str]) -> tuple[int, dict[str, Any]]:
    arguments = ["--project-dir", str(root), "build", "--json", *extra]
    if how == "signalled":
        # A signal has to arrive in a process of its own.
        done = subprocess.run(
            [sys.executable, "-c", _MAIN, *arguments],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            timeout=120,
            check=False,
        )
        return done.returncode, json.loads(done.stdout)
    with _held(root) if how == "held" else _free():
        result = CliRunner().invoke(cli, arguments)
    return result.exit_code, json.loads(result.stdout)


@contextmanager
def _free() -> Iterator[None]:
    yield


@contextmanager
def _held(root: Path) -> Iterator[None]:
    """The warehouse, open in another process."""
    database = root / "target" / "db.duckdb"
    database.parent.mkdir()
    duckdb.connect(str(database)).close()
    with subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(database)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as process:
        try:
            assert process.stdout is not None
            assert process.stdout.readline().strip() == "ready"
            yield
        finally:
            process.kill()
            process.wait(timeout=30)


def _compare(path: Path, text: str) -> None:
    if _UPDATE:
        path.write_text(text, encoding="utf-8", newline="\n")
    assert path.exists(), f"{path.name} is not recorded; see this file's docstring"
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(text), (
        f"{path.name} is no longer what stel prints; see this file's docstring"
    )
