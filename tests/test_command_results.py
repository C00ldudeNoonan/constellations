"""One JSON result on every exit of `build`, `plan`, `run`, `test` and `source
freshness` (issues #1104 and #1114, ADR-0096).

Each row of the ADR's outcome table has a case here for the payload and the exit
code. `test_command_result.py` holds the parts that need no project, and
`test_transcripts.py` the result of `transcripts sync`, which reads none.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
import weakref
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
import pytest
import yaml
from click.testing import CliRunner, Result

from stel import freshness, runner
from stel.adapters import WarehouseAdapter
from stel.cli import cli
from stel.cli_services.check_payloads import FRESHNESS_SCHEMA_VERSION
from stel.manifest import RUN_RESULTS_SCHEMA_VERSION
from stel.runner import BuildResult, RunError, build_project, run_project
from stel.sources import SourceError, SourceRootError, SourceRootProblem

pytestmark = pytest.mark.e2e

_FILES = {
    "stel_project.yml": "name: shop\nversion: '0.1.0'\nprofile: shop\n",
    "profiles.yml": (
        "shop:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
        "        type: duckdb\n        path: ./target/db.duckdb\n        schema: main\n"
        "        relation_schemas:\n          totals: marts\n"
    ),
    "sources/src.yml": (
        "version: 2\nsources:\n  - name: docs\n    path: data/docs\n    file_pattern: '*.json'\n"
    ),
    "models/notes.yml": (
        "version: 2\nmodels:\n  - name: notes\n    source: ref('docs')\n"
        "    materialization: incremental\n"
        "    extraction:\n      backend: json\n      options:\n        fields: [note_id]\n"
        "    tests:\n      - not_null: note_id\n"
    ),
    "models/totals.yml": (
        "version: 2\nmodels:\n  - name: totals\n    depends_on: [ref('notes')]\n"
        "    materialization: full\n"
        "    transform:\n      type: python\n      module: transforms.totals\n"
    ),
    "transforms/totals.py": (
        "def run(deps):\n    return deps['notes'].select('note_id')\n"
    ),
    "data/docs/d0.json": json.dumps({"note_id": "n0"}),
    "data/docs/d1.json": json.dumps({"note_id": "n1"}),
}

_BUILD = ("build", "--json")
_PLAN = ("plan", "--json")
_PENDING = ("plan", "--pending", "--json")
_TEST = ("test", "--json")
_FRESHNESS = ("source", "freshness", "--json")
_COMMANDS = [_BUILD, _PLAN, _PENDING, ("run", "--json")]
# The commands that only check (issue #1114). They share every failure that
# comes before a command's own work.
_CHECKS = [_TEST, _FRESHNESS]


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    for name, text in _FILES.items():
        _write(root, name, text)
    return root


def _write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _edit(root: Path, name: str, old: str, new: str) -> None:
    text = (root / name).read_text(encoding="utf-8")
    assert old in text
    _write(root, name, text.replace(old, new))


def _invoke(project: Path, *args: str) -> Result:
    return CliRunner().invoke(cli, ["--project-dir", str(project), *args])


def _result(project: Path, *args: str, exit_code: int) -> dict[str, Any]:
    """The one JSON document on stdout, checked for the shared envelope."""
    result = _invoke(project, *args)
    assert result.exit_code == exit_code, result.output
    return _envelope(result.stdout)


def _envelope(stdout: str) -> dict[str, Any]:
    payload = json.loads(stdout)
    metadata = payload["metadata"]
    assert isinstance(metadata["schema_version"], int)
    assert len(metadata["invocation_id"]) == 32
    if metadata["outcome"] == "success":
        assert metadata["error"] is None
    else:
        assert set(metadata["error"]) == {"code", "message", "retryable", "action"}
        assert metadata["error"]["message"]
        assert metadata["error"]["action"]
    return payload


def _on_disk(project: Path) -> dict[str, Any]:
    return json.loads((project / "target" / "run_results.json").read_text(encoding="utf-8"))


def _rows(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["model_name"]: row for row in payload["results"]}


# --- success ----------------------------------------------------------------


def test_a_successful_build_reports_its_tests_and_dbt_names(project: Path) -> None:
    payload = _result(project, *_BUILD, exit_code=0)

    assert payload["metadata"]["schema_version"] == RUN_RESULTS_SCHEMA_VERSION == 2
    assert payload["metadata"]["outcome"] == "success"
    rows = _rows(payload)
    assert rows["notes"]["tests"] == [
        {
            "name": "not_null",
            "column": "note_id",
            "status": "pass",
            "severity": "error",
            "message": "",
        }
    ]
    assert rows["totals"]["tests"] == []  # ran, and declares none
    assert _on_disk(project) == payload


def test_relation_and_dbt_source_follow_a_placed_schema(project: Path) -> None:
    """`relation` named the target's schema for a table placed elsewhere."""
    rows = _rows(_result(project, *_BUILD, exit_code=0))
    out = project / "emitted.yml"
    emitted = _invoke(project, "emit-dbt-sources", "--output", str(out))
    assert emitted.exit_code == 0, emitted.output

    sources = {
        table["name"]: source
        for source in yaml.safe_load(out.read_text(encoding="utf-8"))["sources"]
        for table in source["tables"]
    }
    assert sources["totals"]["schema"] == "marts"
    for name, row in rows.items():
        assert row["dbt_source"] == {"source": sources[name]["name"], "table": name}
        assert row["relation"]["schema"] == sources[name]["schema"]


def test_an_unchanged_model_is_not_counted_as_an_error(project: Path) -> None:
    """A model skipped because nothing moved made the file say `error` at exit 0."""
    from stel.execution import ModelRunResult
    from stel.manifest import build_run_results

    row = ModelRunResult("notes", "incremental", "extraction", status="unchanged")
    payload = build_run_results(project, [row])

    assert payload["metadata"]["outcome"] == "success"
    assert payload["metadata"]["status"] == "success"
    assert payload["metadata"]["counts"]["error"] == 0
    assert payload["results"][0]["status"] == "unchanged"


def test_plan_reports_success(project: Path) -> None:
    payload = _result(project, *_PLAN, exit_code=0)
    assert payload["metadata"]["schema_version"] == 5
    assert payload["metadata"]["outcome"] == "success"
    assert payload["refusals"] == []
    on_disk = json.loads((project / "target" / "plan.json").read_text(encoding="utf-8"))
    assert on_disk == payload


def test_pending_exits_3_with_work_and_0_without(project: Path) -> None:
    _write(
        project,
        "models/chunks.yml",
        "version: 2\nmodels:\n  - name: pieces\n    depends_on: [ref('notes')]\n"
        "    materialization: incremental\n    chunk:\n      text_field: note_id\n",
    )
    built = _invoke(project, "build", "--select", "notes")
    assert built.exit_code == 0, built.output

    waiting = _result(project, *_PENDING, "--select", "pieces", exit_code=3)
    assert waiting["metadata"]["outcome"] == "success"
    assert waiting["metadata"]["has_pending"] is True

    built = _invoke(project, "build", "--select", "pieces")
    assert built.exit_code == 0, built.output
    done = _result(project, *_PENDING, "--select", "pieces", exit_code=0)
    assert done["metadata"]["outcome"] == "success"
    assert done["metadata"]["has_pending"] is False


# --- failed -----------------------------------------------------------------


def test_a_failed_model_names_itself_and_keeps_its_text_out_of_error(project: Path) -> None:
    """Transform text stays on the row, as ADR-0096 says, and nowhere else."""
    _write(
        project, "transforms/totals.py", "def run(deps):\n    raise ValueError('raw text sk-1')\n"
    )
    payload = _result(project, *_BUILD, exit_code=1)

    metadata = payload["metadata"]
    assert metadata["outcome"] == "failed"
    assert metadata["error"]["code"] == "model_failed"
    assert metadata["error"]["retryable"] is False
    assert "totals" in metadata["error"]["message"]
    assert "raw text" not in json.dumps(metadata)
    rows = _rows(payload)
    assert rows["notes"]["status"] == "success"
    assert rows["totals"]["status"] == "error"
    assert rows["totals"]["tests"] is None  # never ran
    assert "raw text" in rows["totals"]["errors"][0]


def test_a_failed_test_skips_what_depends_on_it(project: Path) -> None:
    _edit(
        project,
        "models/notes.yml",
        "- not_null: note_id",
        "- matches_regex: {column: note_id, pattern: '^z'}",
    )
    payload = _result(project, *_BUILD, exit_code=1)

    assert payload["metadata"]["outcome"] == "failed"
    assert payload["metadata"]["error"]["code"] == "test_failed"
    assert payload["metadata"]["error"]["retryable"] is False
    rows = _rows(payload)
    assert rows["totals"]["status"] == "skipped"
    assert rows["totals"]["tests"] is None
    (test,) = rows["notes"]["tests"]
    assert test["status"] == "fail"
    # The terminal shows sample values; the result, which is kept, does not.
    assert "2 values" in test["message"]
    assert "n0" not in json.dumps(rows["notes"]["tests"] + rows["notes"]["test_failures"])
    assert "'n0'" in _invoke(project, "build").output


def test_a_test_that_raises_keeps_the_rows_that_finished(project: Path) -> None:
    """The build stops, so nothing after it ran, but `notes` was published."""
    _write(project, "checks/bad.py", "def run(con, ref):\n    raise KeyError('raw text sk-1')\n")
    _edit(project, "models/notes.yml", "- not_null: note_id", "- python: checks.bad")
    payload = _result(project, *_BUILD, exit_code=1)

    assert payload["metadata"]["error"]["code"] == "internal_error"
    assert "raw text" not in json.dumps(payload)
    rows = _rows(payload)
    assert set(rows) == {"notes"}
    assert rows["notes"]["rows_written"] == 2
    assert rows["notes"]["tests"] is None


def test_a_failed_run_prints_the_model_it_stopped_at(project: Path) -> None:
    """`run` used to print nothing and leave the last file in place."""
    _write(project, "transforms/totals.py", "def run(deps):\n    raise ValueError('no')\n")
    payload = _result(project, "run", "--json", exit_code=1)

    assert payload["metadata"]["error"]["code"] == "model_failed"
    rows = _rows(payload)
    assert (rows["notes"]["status"], rows["totals"]["status"]) == ("success", "error")
    assert _on_disk(project) == payload


# --- busy -------------------------------------------------------------------

_HOLDER = """\
import sys

import duckdb

connection = duckdb.connect(sys.argv[1])
print("ready", flush=True)
sys.stdin.read()
"""


@pytest.fixture
def held(project: Path) -> Iterator[Path]:
    """The project, with its warehouse open in another process."""
    database = project / "target" / "db.duckdb"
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
            yield project
        finally:
            process.kill()
            process.wait(timeout=30)


@pytest.mark.parametrize("command", [*_COMMANDS, _TEST], ids=" ".join)
def test_a_held_warehouse_is_busy(held: Path, command: tuple[str, ...]) -> None:
    payload = _result(held, *command, exit_code=1)

    assert payload["metadata"]["outcome"] == "busy"
    assert payload["metadata"]["error"]["code"] == "duckdb_warehouse_locked"
    assert payload["metadata"]["error"]["retryable"] is True


# --- a source that is not there (issue #1105) ------------------------------


@pytest.mark.parametrize("command", ["build", "run"])
def test_a_missing_source_folder_keeps_its_own_code(project: Path, command: str) -> None:
    (project / "data" / "docs").rename(project / "data" / "moved")

    error = _result(project, command, "--json", exit_code=1)["metadata"]["error"]

    assert error["code"] == "source_root_missing"
    assert "folder does not exist" in error["message"]
    assert error["retryable"] is False


# --- needs_approval ---------------------------------------------------------


def test_a_refused_source_deletion_needs_approval(project: Path) -> None:
    _edit(
        project, "models/notes.yml", "    extraction:\n",
        "    extraction:\n      on_source_deletion: guard\n",
    )
    _result(project, *_BUILD, exit_code=0)
    (project / "data" / "docs" / "d1.json").unlink()

    metadata = _result(project, *_BUILD, exit_code=1)["metadata"]

    assert metadata["outcome"] == "needs_approval"
    assert metadata["error"]["code"] == "source_deletion_refused"
    assert metadata["error"]["retryable"] is False
    # The action is the approval itself, ready for the person who reviews it.
    approval = metadata["error"]["action"].rstrip(".").split()[-1]
    approved = _invoke(project, "build", "--approve-source-deletions", approval)
    assert approved.exit_code == 0, approved.output


def test_one_action_approves_every_model_over_its_limit(project: Path) -> None:
    _edit(
        project, "models/notes.yml", "    extraction:\n",
        "    extraction:\n      source_deletion_limit: {max_share: 0.1}\n",
    )
    model = (project / "models" / "notes.yml").read_text(encoding="utf-8")
    (project / "models" / "copies.yml").write_text(
        model.replace("name: notes", "name: copies"), encoding="utf-8"
    )
    _result(project, *_BUILD, "--select", "notes copies", exit_code=0)
    (project / "data" / "docs" / "d1.json").unlink()

    selected = ("--select", "notes copies")
    metadata = _result(project, *_BUILD, *selected, exit_code=1)["metadata"]

    assert metadata["outcome"] == "needs_approval"
    assert metadata["error"]["code"] == "source_deletion_refused"
    action = metadata["error"]["action"]
    options = action[action.index("--approve-source-deletions"):].split()
    assert len(options) == 4
    approved = _invoke(project, "build", *selected, *options)
    assert approved.exit_code == 0, approved.output


def test_a_guarded_full_refresh_needs_approval(project: Path) -> None:
    _edit(
        project, "models/notes.yml", "    extraction:\n",
        "    extraction:\n      on_source_deletion: guard\n",
    )
    metadata = _result(project, *_BUILD, "--full-refresh", exit_code=1)["metadata"]
    assert metadata["outcome"] == "needs_approval"
    assert metadata["error"]["code"] == "guarded_full_refresh"


# The reprocess and cost guards are asserted where they are set up, in
# `test_reprocess_guard.py` and `test_cost_guard.py`.


# --- interrupted ------------------------------------------------------------


_MAIN = "from stel.cli import main; main()"


def _process(project: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _MAIN, "--project-dir", str(project), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=120,
        check=False,
    )


@pytest.mark.parametrize("signal_name", ["SIGINT", "SIGTERM"])
def test_a_signal_reports_interrupted_and_frees_the_warehouse(
    project: Path, signal_name: str
) -> None:
    _write(
        project,
        "transforms/totals.py",
        f"import signal\n\n\ndef run(deps):\n    signal.raise_signal(signal.{signal_name})\n",
    )
    done = _process(project, *_BUILD)
    assert done.returncode == 1, done.stderr

    payload = _envelope(done.stdout)
    assert payload["metadata"]["outcome"] == "interrupted"
    assert payload["metadata"]["error"]["retryable"] is False
    assert set(_rows(payload)) == {"notes"}  # published before the signal
    assert _on_disk(project) == payload
    # The lock is free and the next build finishes the work.
    _write(project, "transforms/totals.py", _FILES["transforms/totals.py"])
    assert _result(project, *_BUILD, exit_code=0)["metadata"]["outcome"] == "success"


# --- config_error -----------------------------------------------------------


@pytest.mark.parametrize("command", [*_COMMANDS, *_CHECKS], ids=" ".join)
def test_a_broken_model_file_is_a_config_error(project: Path, command: tuple[str, ...]) -> None:
    _write(project, "models/notes.yml", "version: 2\nmodels:\n  - nme: notes\n")
    metadata = _result(project, *command, exit_code=2)["metadata"]
    assert metadata["outcome"] == "config_error"
    assert metadata["error"]["code"] == "invalid_project"
    assert metadata["error"]["retryable"] is False


@pytest.mark.parametrize("command", [*_COMMANDS, *_CHECKS], ids=" ".join)
def test_an_unknown_option_is_a_config_error(project: Path, command: tuple[str, ...]) -> None:
    metadata = _result(project, *command, "--no-such-option", exit_code=2)["metadata"]
    assert metadata["outcome"] == "config_error"
    assert metadata["error"]["code"] == "invalid_usage"


@pytest.mark.parametrize("after", [False, True], ids=["group option", "command option"])
def test_a_missing_project_directory_is_a_config_error(tmp_path: Path, after: bool) -> None:
    where = ("--project-dir", str(tmp_path / "absent"))
    args = [*_PENDING, *where] if after else [*where, *_PENDING]
    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 2
    payload = _envelope(result.stdout)
    assert payload["metadata"]["invocation"] == "plan --pending"
    assert payload["metadata"]["outcome"] == "config_error"
    assert "does not exist" in result.stderr


def test_a_failed_dry_run_still_says_it_was_one(project: Path) -> None:
    _write(project, "models/notes.yml", "version: 2\nmodels:\n  - nme: notes\n")
    metadata = _result(project, *_PENDING, "--dry-run", exit_code=2)["metadata"]
    assert metadata["dry_run"] is True


def test_a_usage_error_from_the_command_itself_is_a_config_error(project: Path) -> None:
    metadata = _result(project, *_PLAN, "--dry-run", exit_code=2)["metadata"]
    assert metadata["error"]["code"] == "invalid_usage"


def test_an_unset_variable_is_not_named_in_the_result(project: Path) -> None:
    """The person at the terminal needs the name; a stored result must not have it."""
    _edit(project, "profiles.yml", "./target/db.duckdb", "\"{{ env_var('SHOP_SECRET_TOKEN') }}\"")
    result = _invoke(project, *_BUILD)

    assert result.exit_code == 2
    payload = _envelope(result.stdout)
    assert payload["metadata"]["error"]["code"] == "invalid_profile"
    assert "SHOP_SECRET_TOKEN" not in result.stdout
    assert "SHOP_SECRET_TOKEN" not in json.dumps(_on_disk(project))
    assert "SHOP_SECRET_TOKEN" in result.stderr


# --- stdout holds one document ----------------------------------------------


def test_what_a_transform_prints_goes_to_stderr(project: Path) -> None:
    """Also from a program it starts, which writes to the descriptor directly."""
    _write(
        project,
        "transforms/totals.py",
        "import subprocess\nimport sys\n\n\ndef run(deps):\n"
        "    print('from python')\n"
        "    subprocess.run([sys.executable, '-c', \"print('from a child')\"], check=True)\n"
        "    return deps['notes'].select('note_id')\n",
    )
    done = _process(project, *_BUILD)

    assert done.returncode == 0, done.stderr
    assert _envelope(done.stdout)["metadata"]["outcome"] == "success"
    assert "from python" in done.stderr
    assert "from a child" in done.stderr


def test_without_json_a_failure_prints_no_document(project: Path) -> None:
    _write(project, "models/notes.yml", "version: 2\nmodels:\n  - nme: notes\n")
    result = _invoke(project, "build")
    assert result.exit_code == 2
    assert result.stdout == ""
    assert result.stderr.startswith("Error: ")


# --- a stale run_results.json -----------------------------------------------


@pytest.mark.parametrize("command", ["build", "run"])
@pytest.mark.parametrize("broken", ["models/notes.yml", "profiles.yml", "stel_project.yml"])
def test_a_command_that_fails_early_replaces_the_last_result(
    project: Path, command: str, broken: str
) -> None:
    first = _result(project, *_BUILD, exit_code=0)
    _write(project, broken, "name: [unclosed\n")
    result = _invoke(project, command)

    assert result.exit_code == 2, result.output
    now = _on_disk(project)
    assert now["metadata"]["invocation_id"] != first["metadata"]["invocation_id"]
    assert now["metadata"]["outcome"] == "config_error"
    assert now["results"] == []


def test_the_last_result_is_gone_while_a_build_runs(project: Path) -> None:
    """So a killed build leaves no file, rather than the previous build's."""
    _result(project, *_BUILD, exit_code=0)
    results = project / "target" / "run_results.json"
    _write(
        project,
        "transforms/totals.py",
        "import os\nimport pathlib\n\n\ndef run(deps):\n"
        f"    assert not pathlib.Path({str(results)!r}).exists()\n"
        "    os._exit(9)\n",
    )
    done = _process(project, *_BUILD)
    assert done.returncode == 9, done.stderr
    assert not results.exists()


def test_a_dbt_project_keeps_its_own_run_results(tmp_path: Path) -> None:
    """`stel build` in the wrong directory must not touch dbt's artifact."""
    theirs = json.dumps({"metadata": {"dbt_version": "1.9.0"}, "results": []})
    _write(tmp_path, "target/run_results.json", theirs)
    metadata = _result(tmp_path, *_BUILD, exit_code=2)["metadata"]
    assert metadata["outcome"] == "config_error"
    assert (tmp_path / "target" / "run_results.json").read_text(encoding="utf-8") == theirs


def test_an_artifact_that_cannot_be_written_fails_with_its_rows(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stel import atomic_file
    from stel.cli_services import run_record

    def refuse(path: Path, text: str) -> None:
        raise atomic_file.ArtifactWriteError(f"Could not replace {path.name} [PermissionError]")

    monkeypatch.setattr(run_record, "replace_text", refuse)
    payload = _result(project, *_BUILD, exit_code=1)

    assert payload["metadata"]["outcome"] == "failed"
    assert payload["metadata"]["error"]["code"] == "artifact_write_failed"
    assert set(_rows(payload)) == {"notes", "totals"}
    assert not (project / "target" / "run_results.json").exists()


def test_a_watch_rerun_that_fails_replaces_the_last_result(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def one_change(*_args: object, **_kwargs: object) -> Iterator[None]:
        assert _on_disk(project)["metadata"]["outcome"] == "success"
        _write(project, "models/notes.yml", "version: 2\nmodels:\n  - nme: notes\n")
        yield

    monkeypatch.setattr("stel.cli_services.watch.watch_changes", one_change)
    result = _invoke(project, "run", "--watch")

    assert result.exit_code == 0, result.output
    assert _on_disk(project)["metadata"]["outcome"] == "config_error"


def test_clean_removes_the_temporary_file_of_a_killed_command(project: Path) -> None:
    target = project / "target"
    _result(project, *_BUILD, exit_code=0)
    ours = target / f".run_results.json.{'a' * 32}.tmp"
    (manifest,) = (target / "manifests").iterdir()
    per_target = manifest.with_name(f".{manifest.name}.{'b' * 32}.tmp")
    theirs = target / ".notes.tmp"
    for path in (ours, per_target, theirs):
        path.write_text("{", encoding="utf-8")

    cleaned = _invoke(project, "clean")

    assert cleaned.exit_code == 0, cleaned.output
    assert not ours.exists()
    assert not per_target.exists()
    assert theirs.exists()


@pytest.mark.parametrize("command", ["run", "build"])
def test_a_failed_model_does_not_keep_the_warehouse_open(
    project: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """The record of a failure must not hold the frames it passed through: with
    DuckDB 2 the file stayed open after the run (PR #1109)."""
    _write(project, "transforms/totals.py", "def run(deps):\n    raise ValueError('no')\n")
    adapters: list[weakref.ref[WarehouseAdapter]] = []
    create = runner.create_adapter

    def tracked(*args: Any, **kwargs: Any) -> WarehouseAdapter:
        adapter = create(*args, **kwargs)
        adapters.append(weakref.ref(adapter))
        return adapter

    monkeypatch.setattr(runner, "create_adapter", tracked)
    record = BuildResult()
    # Off, so that only reference counts can free the adapter.
    gc.disable()
    try:
        if command == "run":
            with pytest.raises(RunError):
                run_project(project, record=record)
        else:
            build_project(project, record=record)
        alive = [ref for ref in adapters if ref() is not None]
    finally:
        gc.enable()

    assert [row.model_name for row in record.run_results if row.errors] == ["totals"]
    assert adapters
    assert not alive


# --- `stel test --json` (issue #1114) ---------------------------------------


def test_a_passing_test_run_lists_every_test(project: Path) -> None:
    assert _invoke(project, "build").exit_code == 0

    payload = _result(project, *_TEST, exit_code=0)

    assert payload["metadata"]["schema_version"] == 1
    assert payload["metadata"]["invocation"] == "test"
    assert payload["metadata"]["outcome"] == "success"
    assert payload["metadata"]["counts"] == {
        "pass": 1, "warn": 0, "fail": 0, "skipped": 0, "total": 1
    }
    assert payload["results"] == [
        {
            "model_name": "notes",
            "name": "not_null",
            "column": "note_id",
            "status": "pass",
            "severity": "error",
            "message": "",
            "failures_table": None,
            "failure_count": None,
        }
    ]


def test_a_failed_test_run_says_which_model_and_quotes_no_value(project: Path) -> None:
    assert _invoke(project, "build").exit_code == 0
    _edit(
        project,
        "models/notes.yml",
        "- not_null: note_id",
        "- matches_regex: {column: note_id, pattern: '^z'}",
    )

    payload = _result(project, *_TEST, exit_code=1)

    assert payload["metadata"]["outcome"] == "failed"
    error = payload["metadata"]["error"]
    assert error["code"] == "test_failed"
    assert error["message"] == "1 test(s) failed on: notes."
    assert error["retryable"] is False
    (test,) = payload["results"]
    assert test["status"] == "fail"
    # The terminal shows sample values; the result, which is kept, does not.
    assert "n0" not in json.dumps(payload)
    assert "'n0'" in _invoke(project, "test").output


def test_a_test_run_with_nothing_to_test_succeeds_with_no_rows(project: Path) -> None:
    assert _invoke(project, "build").exit_code == 0

    payload = _result(project, *_TEST, "--select", "totals", exit_code=0)

    assert payload["metadata"]["outcome"] == "success"
    assert payload["results"] == []


def test_without_json_the_test_table_is_what_it_was(project: Path) -> None:
    assert _invoke(project, "build").exit_code == 0

    result = _invoke(project, "test")

    assert result.exit_code == 0
    assert "1 passed, 0 failed (of 1)" in result.stdout
    assert "invocation_id" not in result.stdout


# --- `stel source freshness --json` (issue #1114) ---------------------------

_THRESHOLDS = (
    "    freshness:\n"
    "      warn_after: {count: 1, period: hour}\n"
    "      error_after: {count: 1, period: day}\n"
)


def _aged(project: Path, seconds: float) -> None:
    """Give the source thresholds, and make its newest document this old."""
    pattern = "file_pattern: '*.json'\n"
    _edit(project, "sources/src.yml", pattern, pattern + _THRESHOLDS)
    then = time.time() - seconds
    for document in (project / "data" / "docs").iterdir():
        os.utime(document, (then, then))


def test_a_late_source_that_only_warns_is_a_success(project: Path) -> None:
    _aged(project, 2 * 3600)

    payload = _result(project, *_FRESHNESS, exit_code=0)

    assert payload["metadata"]["schema_version"] == FRESHNESS_SCHEMA_VERSION == 2
    assert payload["metadata"]["invocation"] == "source freshness"
    assert payload["metadata"]["outcome"] == "success"
    assert payload["metadata"]["counts"] == {
        "pass": 0, "warn": 1, "fail": 0, "no_data": 0, "missing": 0, "total": 1
    }
    (source,) = payload["sources"]
    # No document is named: the result is kept longer than the terminal's text.
    assert set(source) == {"source_name", "status", "newest_age_seconds", "file_count", "message"}
    assert source["source_name"] == "docs"
    assert source["status"] == "warn"
    assert source["file_count"] == 2
    assert 7000 < source["newest_age_seconds"] < 8000


def _second_source(project: Path) -> None:
    """`more`, which no model reads, beside `docs`."""
    _write(
        project,
        "sources/more.yml",
        "version: 2\nsources:\n  - {name: more, path: data/more, file_pattern: '*.json'}\n",
    )


def test_a_missing_source_fails_and_the_other_rows_are_still_there(project: Path) -> None:
    """Exit 0 and `no_data` told a scheduler to go ahead with a run that refuses
    (issue #1139)."""
    _aged(project, 60)
    _second_source(project)

    payload = _result(project, *_FRESHNESS, exit_code=1)

    metadata = payload["metadata"]
    assert metadata["outcome"] == "failed"
    assert metadata["counts"] == {
        "pass": 1, "warn": 0, "fail": 0, "no_data": 0, "missing": 1, "total": 2
    }
    assert metadata["error"]["code"] == "source_root_missing"
    assert metadata["error"]["message"].startswith("1 source(s) are missing: more.")
    assert metadata["error"]["retryable"] is False
    rows = {row["source_name"]: row for row in payload["sources"]}
    assert rows["docs"]["status"] == "pass"
    assert rows["more"]["status"] == "missing"
    assert rows["more"]["newest_age_seconds"] is None

    text = _invoke(project, "source", "freshness")
    assert text.exit_code == 1
    assert "1 pass, 1 missing" in text.stdout


def test_an_empty_source_is_still_a_success(project: Path) -> None:
    _second_source(project)
    (project / "data" / "more").mkdir()

    payload = _result(project, *_FRESHNESS, exit_code=0)

    assert payload["metadata"]["outcome"] == "success"
    assert payload["metadata"]["counts"]["no_data"] == 1
    assert _invoke(project, "source", "freshness").exit_code == 0


def test_a_missing_source_and_a_stale_one_are_both_named(project: Path) -> None:
    _aged(project, 3 * 86400)
    _second_source(project)

    error = _result(project, *_FRESHNESS, exit_code=1)["metadata"]["error"]

    assert error["code"] == "source_root_missing"
    assert "missing: more." in error["message"]
    assert "older than `error_after`: docs." in error["message"]


def test_a_stale_source_fails_and_is_not_worth_a_retry(project: Path) -> None:
    _aged(project, 3 * 86400)

    payload = _result(project, *_FRESHNESS, exit_code=1)

    assert payload["metadata"]["outcome"] == "failed"
    error = payload["metadata"]["error"]
    assert error["code"] == "source_stale"
    assert error["message"] == "1 source(s) are older than `error_after`: docs."
    assert error["retryable"] is False
    assert payload["sources"][0]["status"] == "fail"


@pytest.mark.parametrize(
    ("raised", "code", "in_result"),
    [
        (
            SourceRootError("Source 'docs': denied", problem=SourceRootProblem.UNREADABLE),
            "source_root_unreadable",
            True,
        ),
        (SourceError("provider said: raw text sk-1"), "source_unreadable", False),
    ],
    ids=["root", "other"],
)
def test_a_source_that_cannot_be_read_fails_with_a_code(
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    raised: SourceError,
    code: str,
    in_result: bool,
) -> None:
    """stel wrote a root error's text, so it is passed on. Any other source
    error can quote a provider, so only its type is."""

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise raised

    monkeypatch.setattr(freshness, "check_freshness", refuse)
    result = _invoke(project, *_FRESHNESS)

    assert result.exit_code == 1
    error = _envelope(result.stdout)["metadata"]["error"]
    assert error["code"] == code
    assert (str(raised) in error["message"]) is in_result
    assert "raw text" not in result.stdout
    assert str(raised) in result.stderr


@pytest.mark.parametrize("before", ["stel", "source"])
def test_a_group_option_that_is_refused_still_gives_a_result(tmp_path: Path, before: str) -> None:
    """`stel` and `source` each take --project-dir, and refuse it before
    `freshness`, two groups down, is reached."""
    where = ["--project-dir", str(tmp_path / "absent")]
    args = [*where, "source"] if before == "stel" else ["source", *where]
    result = CliRunner().invoke(cli, [*args, "freshness", "--json"])

    assert result.exit_code == 2
    metadata = _envelope(result.stdout)["metadata"]
    assert metadata["invocation"] == "source freshness"
    assert metadata["outcome"] == "config_error"
