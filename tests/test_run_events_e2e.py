"""`run`, `build` and `run --watch` write the run-event file (ALE-1007).

Done-when: the file exists at the default, `-v` and `--json` levels; its
invocation id is the one in `run_results.json` and in the warehouse run log; a
model's start precedes its finish; `stel clean` removes it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pytest
from click.testing import CliRunner

from stel.cli import cli
from stel.runner import clean_project, run_project

pytestmark = pytest.mark.e2e


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "proj"
    (project / "models").mkdir(parents=True)
    (project / "sources").mkdir()
    docs = project / "data" / "docs"
    docs.mkdir(parents=True)
    (project / "stel_project.yml").write_text(
        "name: events\nversion: '0.1.0'\nprofile: events\n", encoding="utf-8"
    )
    (project / "profiles.yml").write_text(
        "events:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
        "        type: duckdb\n        path: ./target/db.duckdb\n"
        "        schema: main\n      run_log:\n        enabled: true\n",
        encoding="utf-8",
    )
    (project / "sources" / "src.yml").write_text(
        "version: 2\nsources:\n  - name: docs\n    path: data/docs\n"
        "    file_pattern: '*.json'\n",
        encoding="utf-8",
    )
    (project / "models" / "m.yml").write_text(
        "version: 2\nmodels:\n  - name: notes\n    source: ref('docs')\n"
        "    extraction:\n      backend: json\n      options:\n"
        "        fields: [note_id, body]\n    materialization: incremental\n",
        encoding="utf-8",
    )
    for index in range(3):
        (docs / f"d{index}.json").write_text(
            json.dumps({"note_id": f"n{index}", "body": f"text {index}"}),
            encoding="utf-8",
        )
    return project


def _event_file(project: Path) -> Path:
    [path] = sorted((project / "target" / "runs").glob("*.jsonl"))
    return path


def _events(project: Path) -> list[dict[str, Any]]:
    lines = _event_file(project).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _run_results_id(project: Path) -> str:
    payload = json.loads((project / "target" / "run_results.json").read_text(encoding="utf-8"))
    return payload["metadata"]["invocation_id"]


def _assert_complete_run(project: Path) -> list[dict[str, Any]]:
    events = _events(project)
    kinds = [e["event"] for e in events]
    assert kinds[0] == "run_started" and kinds[-1] == "run_finished"
    assert kinds.index("model_started") < kinds.index("model_finished")
    invocation_id = _run_results_id(project)
    assert {e["invocation_id"] for e in events} == {invocation_id}
    assert invocation_id in _event_file(project).name
    return events


@pytest.mark.parametrize(
    "flags",
    [[], ["-v"], ["--json"], ["--json", "-v"]],
    ids=["default", "verbose", "json", "json-verbose"],
)
def test_run_writes_the_event_file_at_every_output_level(
    tmp_path: Path, flags: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("STEL_VERBOSE", raising=False)
    project = _project(tmp_path)

    result = CliRunner().invoke(cli, ["--project-dir", str(project), "run", *flags])

    assert result.exit_code == 0, (result.stdout, result.stderr)
    events = _assert_complete_run(project)
    assert [e["model"] for e in events if e["event"] == "model_started"] == ["notes"]


def test_build_writes_the_event_file_and_names_the_command(tmp_path: Path) -> None:
    project = _project(tmp_path)

    result = CliRunner().invoke(cli, ["--project-dir", str(project), "build"])

    assert result.exit_code == 0, (result.stdout, result.stderr)
    events = _assert_complete_run(project)
    assert events[0]["command"] == "build"


def test_watch_writes_one_file_per_run_with_its_own_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project(tmp_path)

    def _stop(*_args: object, **_kwargs: object) -> Any:
        raise KeyboardInterrupt
        yield  # pragma: no cover

    monkeypatch.setattr("stel.cli_services.watch.watch_changes", _stop)

    result = CliRunner().invoke(cli, ["--project-dir", str(project), "run", "--watch"])

    assert result.exit_code == 0, (result.stdout, result.stderr)
    _assert_complete_run(project)


def test_the_run_log_and_run_results_share_the_event_files_invocation_id(
    tmp_path: Path,
) -> None:
    """The run log's id used to be minted when its rows were written, and
    run_results.json had none, so the two could not be joined."""
    project = _project(tmp_path)

    CliRunner().invoke(cli, ["--project-dir", str(project), "run"])

    con = duckdb.connect(str(project / "target" / "db.duckdb"), read_only=True)
    try:
        logged = con.execute("SELECT DISTINCT invocation_id FROM main.stel_run_log").fetchall()
    finally:
        con.close()
    assert logged == [(_run_results_id(project),)]


def test_a_run_refused_before_it_starts_leaves_no_event_file(tmp_path: Path) -> None:
    project = _project(tmp_path)

    result = CliRunner().invoke(
        cli, ["--project-dir", str(project), "run", "--select", "no_such_model"]
    )

    assert result.exit_code != 0
    assert not (project / "target" / "runs").exists()


def test_the_default_ledger_has_no_started_line(tmp_path: Path) -> None:
    """astrolabe parses the ledger; the started event is for the file only."""
    project = _project(tmp_path)

    result = CliRunner().invoke(cli, ["--project-dir", str(project), "run"])

    assert "start" not in result.stderr.lower()
    assert "[1/1] notes" in result.stderr


def test_a_library_run_without_an_id_still_logs_one_and_writes_no_file(
    tmp_path: Path,
) -> None:
    project = _project(tmp_path)

    run_project(project)

    con = duckdb.connect(str(project / "target" / "db.duckdb"), read_only=True)
    try:
        [(logged,)] = con.execute("SELECT DISTINCT invocation_id FROM main.stel_run_log").fetchall()
    finally:
        con.close()
    assert len(logged) == 32
    assert not (project / "target" / "runs").exists()


def test_forwarded_log_lines_on_a_terminal_never_reach_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a TTY, `-v` routes every INFO log record through `detail()`. The file
    must hold none of it, whatever the record says."""
    monkeypatch.delenv("STEL_VERBOSE", raising=False)
    monkeypatch.setattr("stel.progress._is_tty", lambda _stream: True)
    project = _project(tmp_path)

    result = CliRunner().invoke(cli, ["--project-dir", str(project), "run", "-v"])

    assert "scanning" in result.stderr  # the log line reached the operator
    assert "scanning" not in _event_file(project).read_text(encoding="utf-8")


def test_clean_removes_the_event_files(tmp_path: Path) -> None:
    project = _project(tmp_path)
    CliRunner().invoke(cli, ["--project-dir", str(project), "run"])
    assert _event_file(project).exists()

    clean_project(project)

    assert not (project / "target" / "runs").exists()
