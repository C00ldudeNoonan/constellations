"""`downstream:` and what `build` reports about it (issue #1111, ADR-0096).

An orchestrator refreshes a downstream when it is ready and its inputs' versions
differ from the ones it last delivered. Ready too early delivers half a build;
a version left out loses a change.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pytest
from click.testing import CliRunner

from stel.adapters import WarehouseAdapter
from stel.cli import cli
from stel.config import ConfigError, load_project
from stel.docs import generate_docs
from stel.execution import data_version
from stel.manifest import build_manifest
from tests.support_retrieval import write_project

pytestmark = pytest.mark.e2e

_PROJECT = "name: shop\nversion: '0.1.0'\nprofile: shop\n"
_DOWNSTREAM = (
    "downstream:\n"
    "  - name: board\n    type: dashboard\n    depends_on: [ref('notes'), ref('totals')]\n"
    "  - name: marts\n    type: dbt\n    depends_on: [ref('notes')]\n"
    "  - name: mailer\n    type: other\n    depends_on: [ref('after')]\n"
)
_BROKEN = "def run(deps):\n    raise ValueError('no')\n"
_TOTALS = "def run(deps):\n    return deps['notes'].select('note_id')\n"


def _python_model(name: str, upstream: str) -> str:
    return (
        f"version: 2\nmodels:\n  - name: {name}\n    depends_on: [ref('{upstream}')]\n"
        "    materialization: full\n"
        f"    transform:\n      type: python\n      module: transforms.{name}\n"
    )


def _notes(tests: str = "") -> str:
    return (
        "version: 2\nmodels:\n  - name: notes\n    source: ref('docs')\n"
        "    materialization: incremental\n"
        "    extraction:\n      backend: json\n      options:\n        fields: [note_id, body]\n"
        + tests
    )


_FILES = {
    "stel_project.yml": _PROJECT + _DOWNSTREAM,
    "profiles.yml": (
        "shop:\n  target: dev\n  outputs:\n    dev:\n      warehouse:\n"
        "        type: duckdb\n        path: ./target/db.duckdb\n        schema: main\n"
    ),
    "sources/src.yml": (
        "version: 2\nsources:\n  - name: docs\n    path: data/docs\n    file_pattern: '*.json'\n"
    ),
    "models/notes.yml": _notes(),
    "models/totals.yml": _python_model("totals", "notes"),
    "models/after.yml": _python_model("after", "totals"),
    "transforms/totals.py": _TOTALS,
    "transforms/after.py": "def run(deps):\n    return deps['totals']\n",
    "data/docs/d0.json": json.dumps({"note_id": "n0", "body": "alpha"}),
}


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


def _payload(project: Path, *args: str, exit_code: int = 0) -> dict[str, Any]:
    command, *options = args or ("build",)
    result = CliRunner().invoke(
        cli, ["--project-dir", str(project), command, "--json", *options]
    )
    assert result.exit_code == exit_code, result.output
    return json.loads(result.stdout)


def _downstream(project: Path, *args: str, exit_code: int = 0) -> dict[str, dict[str, Any]]:
    payload = _payload(project, *args, exit_code=exit_code)
    return {entry["name"]: entry for entry in payload["downstream"]}


# --- readiness ---------------------------------------------------------------


def test_each_downstream_is_ready_with_the_versions_of_its_inputs(project: Path) -> None:
    payload = _payload(project)
    versions = {row["model_name"]: row["data_version"] for row in payload["results"]}
    assert all(versions.values())
    assert payload["downstream"] == [
        {
            "name": "board",
            "type": "dashboard",
            "ready": True,
            "inputs": {"notes": versions["notes"], "totals": versions["totals"]},
        },
        {"name": "marts", "type": "dbt", "ready": True, "inputs": {"notes": versions["notes"]}},
        {"name": "mailer", "type": "other", "ready": True, "inputs": {"after": versions["after"]}},
    ]
    written = json.loads((project / "target/run_results.json").read_text(encoding="utf-8"))
    assert written["downstream"] == payload["downstream"]


def test_a_failed_or_skipped_input_is_not_ready(project: Path) -> None:
    before = _downstream(project)
    _write(project, "transforms/totals.py", _BROKEN)
    after = _downstream(project, exit_code=1)

    assert {name: entry["ready"] for name, entry in after.items()} == {
        "board": False,  # reads the model that failed
        "marts": True,  # reads only the one that passed
        "mailer": False,  # reads the one that was skipped
    }
    # A skipped model still holds what it held.
    assert after["mailer"]["inputs"] == before["mailer"]["inputs"]


def test_a_failed_test_is_not_ready_until_it_passes(project: Path) -> None:
    """The version moved in the failed build and stays put in the good one, so a
    reader that compares with what it delivered refreshes once, after the second."""
    before = _downstream(project)
    _write(project, "data/docs/d1.json", json.dumps({"note_id": "n1", "body": "new"}))
    _write(
        project,
        "models/notes.yml",
        _notes("    tests:\n      - accepted_values:\n          column: body\n"
               "          values: [alpha]\n"),
    )
    failed = _downstream(project, exit_code=1)
    _write(project, "models/notes.yml", _notes())
    fixed = _downstream(project)

    assert (failed["marts"]["ready"], fixed["marts"]["ready"]) == (False, True)
    assert fixed["marts"]["inputs"] == failed["marts"]["inputs"] != before["marts"]["inputs"]


def test_a_warning_test_does_not_hold_a_downstream_back(project: Path) -> None:
    _write(
        project,
        "models/notes.yml",
        _notes("    tests:\n      - accepted_values:\n          column: body\n"
               "          values: [beta]\n        severity: warn\n"),
    )
    assert _downstream(project)["marts"]["ready"] is True


def test_a_retry_that_writes_nothing_still_reports_the_change(project: Path) -> None:
    """Why this is not "refresh what the run wrote": the retry reports 0 rows for
    the model that published before the first attempt failed."""
    delivered = _downstream(project)["board"]["inputs"]
    _write(project, "data/docs/d1.json", json.dumps({"note_id": "n1", "body": "new"}))
    _write(project, "transforms/totals.py", _BROKEN)
    assert _downstream(project, exit_code=1)["board"]["ready"] is False
    _write(project, "transforms/totals.py", _TOTALS)

    retry = _payload(project)
    rows = {row["model_name"]: row for row in retry["results"]}
    board = retry["downstream"][0]
    assert rows["notes"]["rows_written"] == 0
    assert board["ready"] is True
    assert board["inputs"]["notes"] != delivered["notes"]


# --- a build of part of the project ------------------------------------------


def test_a_partial_build_reports_the_downstreams_it_touched(project: Path) -> None:
    full = _downstream(project)
    part = _downstream(project, "build", "--select", "notes")
    assert set(part) == {"board", "marts"}
    # `totals` was not built here: its recorded version stands in for a row.
    assert part["board"] == full["board"]


def test_an_input_that_was_never_built_is_not_ready(project: Path) -> None:
    board = _downstream(project, "build", "--select", "notes")["board"]
    assert board["ready"] is False
    assert board["inputs"]["totals"] is None


def test_unreadable_versions_hold_back_only_what_needs_them(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _payload(project)

    def refuse(_adapter: WarehouseAdapter) -> dict[str, str]:
        raise duckdb.Error("SELECT secret-sql")

    monkeypatch.setattr("stel.downstream.read_data_versions", refuse)
    result = CliRunner().invoke(
        cli, ["--project-dir", str(project), "build", "--json", "--select", "notes"]
    )
    ready = {entry["name"]: entry["ready"] for entry in json.loads(result.stdout)["downstream"]}
    assert result.exit_code == 0
    assert ready == {"board": False, "marts": True}
    assert "secret-sql" not in result.output


def test_a_stopped_build_does_not_call_a_model_it_never_reached_ready(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _downstream(project)
    mint = data_version.mint_data_version

    def stop_at_totals(adapter: WarehouseAdapter, model_name: str) -> str:
        if model_name == "totals":
            raise KeyboardInterrupt
        return mint(adapter, model_name)

    monkeypatch.setattr(data_version, "mint_data_version", stop_at_totals)
    payload = _payload(project, exit_code=1)
    stopped = {entry["name"]: entry for entry in payload["downstream"]}

    assert payload["metadata"]["outcome"] == "interrupted"
    assert [row["model_name"] for row in payload["results"]] == ["notes"]
    assert {name: entry["ready"] for name, entry in stopped.items()} == {
        "board": False,
        "marts": True,
        "mailer": False,
    }
    assert stopped["mailer"]["inputs"] == before["mailer"]["inputs"]


def test_only_a_build_that_started_reports_downstreams(project: Path) -> None:
    """`run` tests nothing, so it cannot say that anything is ready."""
    assert _payload(project, "run")["downstream"] is None
    assert _payload(project, "build", "--select", "nope", exit_code=2)["downstream"] is None
    assert _payload(project, "build", "--select", "tag:none")["downstream"] == []


# --- the declaration ---------------------------------------------------------


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ("name: board\n    type: other\n    depends_on: [ref('nope')]", "unknown model 'nope'"),
        ("name: board\n    type: other\n    depends_on: [ref('docs')]", "source 'docs'"),
        (
            "name: board\n    type: other\n    depends_on: [ref('notes'), ref('notes')]",
            "names model 'notes' twice",
        ),
        ("name: notes\n    type: other\n    depends_on: [ref('totals')]", "name of a source or"),
        (
            "name: board\n    type: other\n    depends_on: [ref('notes')]\n"
            "  - name: board\n    type: dbt\n    depends_on: [ref('notes')]",
            "'board' is declared twice",
        ),
        ("name: board\n    type: other\n    depends_on: []", "depends_on"),
        ("name: board\n    type: looker\n    depends_on: [ref('notes')]", "type"),
        ("name: board\n    type: other\n    depends_on: [ref('notes')]\n    url: x", "url"),
        ("name: 'a board'\n    type: other\n    depends_on: [ref('notes')]", "'a board'"),
    ],
)
def test_compile_refuses_a_bad_declaration(project: Path, entry: str, message: str) -> None:
    _write(project, "stel_project.yml", f"{_PROJECT}downstream:\n  - {entry}\n")
    result = CliRunner().invoke(cli, ["--project-dir", str(project), "compile"])
    assert result.exit_code != 0
    assert message in result.output
    assert "stel_project.yml" in result.output
    assert not (project / "target/manifest.json").exists()


def test_writing_a_manifest_without_compiling_refuses_it_too(project: Path) -> None:
    _write(project, "stel_project.yml", _PROJECT + _DOWNSTREAM.replace("'after'", "'nope'"))
    with pytest.raises(ConfigError, match="unknown model 'nope'"):
        build_manifest(project)


def test_a_declaration_moves_no_code_version(project: Path) -> None:
    with_block = build_manifest(project)
    _write(project, "stel_project.yml", _PROJECT)
    without = build_manifest(project)
    assert [m["code_version"] for m in with_block["models"]] == [
        m["code_version"] for m in without["models"]
    ]
    assert load_project(project)[0].downstream == ()
    assert without["downstream"] == []


# --- the manifest ------------------------------------------------------------


def test_both_manifests_have_one_shape_of_graph(project: Path, tmp_path: Path) -> None:
    plain = build_manifest(project)
    serving_dir = tmp_path / "serving"
    serving_dir.mkdir()
    write_project(serving_dir)
    config = serving_dir / "stel_project.yml"
    config.write_text(
        config.read_text(encoding="utf-8")
        + "\ndownstream:\n  - name: assistant\n    type: other\n"
        "    depends_on: [ref('context_search')]\n",
        encoding="utf-8",
    )
    serving = build_manifest(serving_dir)

    assert (plain["manifest_version"], serving["manifest_version"]) == (7, 6)
    for manifest in (plain, serving):
        dag = manifest["dag"]
        assert {frozenset(node) for node in dag["nodes"]} == {
            frozenset({"name", "kind", "unique_id"})
        }
        ids = {node["unique_id"] for node in dag["nodes"]}
        assert {end for edge in dag["edges"] for end in edge} <= ids
        assert set(dag["execution_order"]) <= ids
        assert {i for d in manifest["downstream"] for i in d["depends_on"]} <= ids

    assert ["model.shop.notes", "model.shop.totals"] in plain["dag"]["edges"]
    assert plain["downstream"][0] == {
        "name": "board",
        "type": "dashboard",
        "depends_on": ["model.shop.notes", "model.shop.totals"],
    }
    assert serving["downstream"][0]["depends_on"][0].startswith("search_index.")


def test_the_docs_site_still_draws_the_graph_by_name(project: Path) -> None:
    out = generate_docs(project).output_dir
    lineage = (out / "lineage.html").read_text(encoding="utf-8")
    assert "    notes --> totals" in lineage
    assert "model.shop" not in lineage + (out / "index.html").read_text(encoding="utf-8")
