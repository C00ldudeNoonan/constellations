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
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pytest
from click.testing import CliRunner
from stel_conformance import project, recordings

from stel.cli import cli
from stel.sharing import redaction
from stel.sharing.submission import ShareSubmission, ShareWithdrawal, share_content_hash
from tests.support_group_template import offered_hash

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
_ORIGIN = "0123456789abcdef0123456789abcdef"
_TITLE, _BODY = "Retry budgets", "Raise the payments limit slowly."
_SHARE = ShareSubmission(
    kind="document",
    origin_id=_ORIGIN,
    prepared_at=datetime(2026, 1, 1, tzinfo=UTC),
    title=_TITLE,
    body=_BODY,
    access_groups=("team",),
    source_context_ids=None,
    content_hash=share_content_hash(
        title=_TITLE, body=_BODY, access_groups=("team",), source_context_ids=None
    ),
)
_WITHDRAWAL = ShareWithdrawal(
    kind="document", origin_id=_ORIGIN, prepared_at=datetime(2026, 1, 2, tzinfo=UTC)
)


@pytest.mark.parametrize("name", sorted(recordings.SEQUENCES))
def test_a_recorded_sequence_is_what_stel_prints(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blank_pipeline: str
) -> None:
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    sequence = recordings.SEQUENCES[name]
    root = tmp_path / "project"
    project.write_project(root, guard=sequence.guard, failing_test=sequence.failing_test)
    if sequence.shares:
        project.read_shares(root)
        _intake(root, _SHARE)

    steps: list[dict[str, Any]] = []
    approval: list[str] = []
    for step in sequence.steps:
        step.arrange(root)
        extra = ["--approve-source-deletions", *approval] if step.how == "approved" else []
        if step.how == "withdrawn":
            _intake(root, _WITHDRAWAL)
        if step.how in ("withdrawn", "revoke"):
            exit_code, payload = _revoke(root)
        else:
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


def test_the_recorded_revoke_deleted_something_and_the_next_had_nothing_to_do() -> None:
    """Case 21 means nothing if the first revoke found nothing due."""
    revoked = recordings.load("revoked")
    counts = [revoked[name].payload["metadata"]["counts"] for name in ("revoke", "revoke_again")]
    assert [(count["due"], count["finished"]) for count in counts] == [(1, 1), (0, 0)]
    ready = {
        entry["name"]: entry["ready"] for entry in revoked["revoke"].payload["downstream"]
    }
    assert ready == dict.fromkeys(project.DOWNSTREAMS, True)
    assert revoked["revoke_again"].payload["downstream"] == []


def _intake(root: Path, file: ShareSubmission | ShareWithdrawal) -> None:
    """What an operator does with a file a person sent: review it, then accept it."""
    path = root / "handover.json"
    path.write_text(file.model_dump_json(), encoding="utf-8")
    arguments = [
        "--project-dir", str(root), "intake", str(path), "--from", "ana",
        "--target", project.TARGET,
    ]  # fmt: skip
    reviewed = CliRunner().invoke(cli, arguments)
    assert reviewed.exit_code == 0, reviewed.output
    accepted = CliRunner().invoke(cli, [*arguments, "--accept", offered_hash(reviewed.output)])
    assert accepted.exit_code == 0, accepted.output


def _revoke(root: Path) -> tuple[int, dict[str, Any]]:
    result = CliRunner().invoke(
        cli, ["--project-dir", str(root), "--target", project.TARGET, "revoke", "--json"]
    )
    return result.exit_code, json.loads(result.stdout)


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
