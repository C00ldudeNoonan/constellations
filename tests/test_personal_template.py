"""`stel init --template personal`: a local store over a notes folder (ALE-1145).

The template is where a personal context store starts, so what its README
promises is pinned here: it builds and answers a search with no credentials,
it has no target that could reach a shared warehouse, a note needs no
frontmatter or heading, and every `stel` command the README shows runs.
"""
from __future__ import annotations

import asyncio
import json
import re
import shlex
from pathlib import Path
from typing import Any

import duckdb
import pytest
import yaml
from click.testing import CliRunner
from mcp import Client

from stel.checks import run_project_tests
from stel.cli import cli
from stel.mcp_server.authorization import (
    ClaimAuthorizationProvider,
    Principal,
    StaticPrincipalResolver,
)
from stel.mcp_server.server import create_mcp_server
from stel.mcp_server.service import ContextService
from stel.runner import run_project
from tests.support_mcp_client import in_process

# Runs a whole project, so it belongs to the `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e

NAME = "mine"


def _scaffold(root: Path) -> Path:
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=root) as cwd:
        result = runner.invoke(cli, ["init", NAME, "--template", "personal"])
        assert result.exit_code == 0, result.output
        return Path(cwd) / NAME


def _rows(project: Path, sql: str) -> list[tuple[Any, ...]]:
    con = duckdb.connect(str(project / "target" / "personal.duckdb"), read_only=True)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def _search(project: Path, query: str) -> list[dict[str, Any]]:
    result = CliRunner().invoke(
        cli,
        [
            "--project-dir", str(project),
            "search",
            "--model", "notes_search",
            "--query", query,
            "--mode", "text",
            "--output", "json",
        ],
    )
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Scaffolded and run once; tests that change the project build their own."""
    project = _scaffold(tmp_path_factory.mktemp("personal"))
    # Through the CLI, as the README says to: `stel run` also writes the
    # target's manifest, which `stel mcp serve` reads and `run_project` alone
    # does not write.
    result = CliRunner().invoke(cli, ["--project-dir", str(project), "run"])
    assert result.exit_code == 0, result.output
    return project


def test_init_names_every_file_after_the_project(tmp_path: Path) -> None:
    project = _scaffold(tmp_path)
    leftovers = [
        path.name
        for path in project.rglob("*")
        if path.is_file() and "__PROJECT_NAME__" in path.read_text(encoding="utf-8")
    ]
    assert leftovers == []
    assert f"select title from {NAME}.document_registry" in (project / "README.md").read_text(
        encoding="utf-8"
    )


def test_the_profile_has_one_local_target_and_no_shared_warehouse(tmp_path: Path) -> None:
    """The scaffold's whole point: nothing in it can write a group warehouse.
    The demo template ships a commented MotherDuck target; this one must not."""
    project = _scaffold(tmp_path)
    text = (project / "profiles.yml").read_text(encoding="utf-8")
    outputs = yaml.safe_load(text)[NAME]["outputs"]
    assert list(outputs) == ["local"]
    assert outputs["local"]["warehouse"] == {
        "type": "duckdb",
        "path": "./target/personal.duckdb",
        "schema": NAME,
    }
    assert outputs["local"]["retrieval"]["stores"] == {
        "local": {"type": "duckdb", "path": "./target/personal.duckdb"}
    }
    for shared in ("md:", "motherduck", "bigquery", "snowflake"):
        assert shared not in text.lower(), shared


def test_the_project_is_declared_personal_so_a_shared_target_is_refused(
    tmp_path: Path,
) -> None:
    """The template sets `personal: true` (issue #1037): repointing its one
    target at MotherDuck is refused at compile, not discovered after a run."""
    project = _scaffold(tmp_path)
    assert yaml.safe_load((project / "stel_project.yml").read_text(encoding="utf-8"))[
        "personal"
    ] is True
    profiles = project / "profiles.yml"
    profiles.write_text(
        profiles.read_text(encoding="utf-8").replace(
            "path: ./target/personal.duckdb\n        schema:", "path: md:group\n        schema:", 1
        ),
        encoding="utf-8",
    )

    result = CliRunner().invoke(cli, ["--project-dir", str(project), "compile"])

    assert result.exit_code != 0
    assert "declares `personal: true`" in result.output


def test_it_builds_passes_its_tests_and_answers_a_search_with_no_credentials(
    built: Path,
) -> None:
    """ALE-1145's done-when: init, run, search, on the offline provider."""
    failed = [r for r in run_project_tests(built) if not r.passed]
    assert failed == [], [(r.test_name, r.message) for r in failed]
    assert _rows(built, f"select distinct embedding_provider from {NAME}.chunk_embeddings") == [
        ("deterministic",)
    ]

    hits = _search(built, "drafts shared index")

    assert hits
    assert hits[0]["metadata"]["title"] == "Decision: drafts stay local"
    # The sample notes are long enough to split, so a later passage names
    # the section it starts in.
    sections = {hit["metadata"]["section"] for hit in _search(built, "headings optional")}
    assert "What a note needs" in sections


def _call(project: Path, tool: str, arguments: dict[str, Any], *, tenant: str) -> dict[str, Any]:
    async def go() -> dict[str, Any]:
        service = ContextService.from_project(
            project,
            principal_resolver=StaticPrincipalResolver(
                Principal(subject_id="me", tenant_id=tenant)
            ),
            authorization=ClaimAuthorizationProvider(),
        )
        async with Client(in_process(create_mcp_server(service)), raise_exceptions=True) as session:
            result = await session.call_tool(tool, arguments)
            assert result.structured_content is not None
            return result.structured_content

    return asyncio.run(go())


_QUERY = {"model": "notes_search", "query": "drafts", "mode": "text", "limit": 5}


def test_an_agent_holding_the_personal_tenant_gets_cited_notes(built: Path) -> None:
    """The README's `stel mcp serve` step, with the identity it tells you to set."""
    found = _call(built, "search_context", _QUERY, tenant="personal")
    assert found["results"]
    assert {hit["citation"]["source_uri"] for hit in found["results"]} <= {
        "notes/decision-drafts-stay-local.md",
        "notes/how-this-store-works.md",
    }


def test_a_caller_without_the_personal_tenant_reads_no_note(built: Path) -> None:
    """Rows are `is_public: false` under tenant `personal`, so a server reached
    by any other identity returns nothing even though the index has no policy
    filter of its own."""
    found = _call(built, "search_context", _QUERY, tenant="someone-else")
    assert found["results"] == []


def test_a_note_needs_no_heading_and_same_named_notes_stay_apart(tmp_path: Path) -> None:
    """What a real notes folder looks like: subfolders, a file with no `# `
    title, two files that share a name, and frontmatter with an unquoted
    date."""
    project = _scaffold(tmp_path)
    notes = project / "notes"
    (notes / "work").mkdir()
    (notes / "home").mkdir()
    (notes / "work" / "todo.md").write_text("Renew the staging certificate.\n", encoding="utf-8")
    (notes / "home" / "todo.md").write_text(
        "---\ntags: [house]\ndate: 2026-12-01\n---\n\n# Home list\n\nDescale the kettle.\n",
        encoding="utf-8",
    )

    assert [r.model_name for r in run_project(project) if r.errors] == []

    rows = _rows(
        project,
        f"select source_uri, title from {NAME}.document_registry "
        "where source_key like '%todo' order by source_uri",
    )
    assert rows == [("notes/home/todo.md", "Home list"), ("notes/work/todo.md", "todo")]
    assert _search(project, "certificate")[0]["metadata"]["title"] == "todo"
    # Frontmatter is stripped, not indexed as text.
    assert _search(project, "house") == []

    # The README's "a deleted note's passages leave the index on the next run".
    (notes / "work" / "todo.md").unlink()
    run_project(project)
    assert _search(project, "certificate") == []


def test_changing_one_note_reprocesses_only_that_note(tmp_path: Path) -> None:
    """The README's "Keeping it current", with the counts it states."""
    project = _scaffold(tmp_path)
    run_project(project)
    note = project / "notes" / "decision-drafts-stay-local.md"
    with note.open("a", encoding="utf-8") as handle:
        handle.write("\n## Update\n\nProposed the Q3 note to the team.\n")

    results = {r.model_name: r for r in run_project(project)}

    raw = results["raw_notes"]
    assert (raw.documents_processed, raw.documents_skipped) == (1, 1)
    for name in ("chunk_embeddings", "notes_search"):
        result = results[name]
        assert (result.documents_processed, result.documents_skipped) == (2, 2), name
    assert "Proposed the Q3 note" in _search(project, "proposed")[0]["text"]["text"]


def test_changing_the_embedding_stops_the_run_until_a_full_refresh(tmp_path: Path) -> None:
    """The README's provider switch, stood in for by a different vector size:
    a plain run refuses before sending anything, and the one command the
    README gives re-embeds and rebuilds the index."""
    project = _scaffold(tmp_path)
    runner = CliRunner()
    assert runner.invoke(cli, ["--project-dir", str(project), "run"]).exit_code == 0
    for name in ("chunk_embeddings.yml", "notes_search.yml"):
        model = project / "models" / name
        text = model.read_text(encoding="utf-8")
        assert text.count("dimensions: 8") == 1, name
        model.write_text(text.replace("dimensions: 8", "dimensions: 16"), encoding="utf-8")

    refused = runner.invoke(cli, ["--project-dir", str(project), "run"])

    assert refused.exit_code == 1
    assert "4 of 4 published rows would reprocess" in refused.output
    assert "--full-refresh" in refused.output

    rebuilt = runner.invoke(cli, ["--project-dir", str(project), "run", "--full-refresh"])

    assert rebuilt.exit_code == 0, rebuilt.output
    assert _rows(project, f"select distinct embedding_dimensions from {NAME}.chunk_embeddings") == [
        (16,)
    ]
    assert _search(project, "drafts")


def _readme_commands(readme: str) -> list[list[str]]:
    """Every `stel` command in the README's bash blocks. Commands that serve
    until interrupted are left out."""
    commands: list[list[str]] = []
    for block in re.findall(r"```bash\n(.*?)```", readme, flags=re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            argv = shlex.split(line)
            if argv and argv[0] == "stel" and "serve" not in argv:
                commands.append(argv[1:])
    return commands


def test_every_stel_command_in_the_readme_runs(tmp_path: Path) -> None:
    project = _scaffold(tmp_path)
    commands = _readme_commands((project / "README.md").read_text(encoding="utf-8"))
    assert ["run"] in commands
    assert any(argv[0] == "search" for argv in commands)

    runner = CliRunner()
    for argv in commands:
        result = runner.invoke(cli, ["--project-dir", str(project), *argv])
        assert result.exit_code == 0, (argv, result.output)
