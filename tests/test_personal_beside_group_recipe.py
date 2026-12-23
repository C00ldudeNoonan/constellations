"""The two-server recipe in `docs/mcp.md` runs as written (issue #986, ALE-1144).

"A personal project beside a group server" claims something works today with no
new feature: a personal stel project on local DuckDB served over stdio, attached
to one MCP client beside a group project on a network transport. The section's
own `stel` commands, its note and its two client configurations are read out of
the document and run here, against real `stel mcp serve` processes, so the page
cannot drift from what the commands do. Its limits are pinned too, because a
reader decides what to put in a personal project from them.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import anyio
import duckdb
import httpx2
import pytest
from anyio import to_thread
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

# Builds whole projects and opens their retrieval stores, so it belongs to the
# `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e

REPO_ROOT = Path(__file__).resolve().parents[1]
SECTION_HEADING = "## A personal project beside a group server"
DOCUMENTED_PORT = "8000"
QUESTION = "connection pool exhausted"
NOTE_TITLE = "Draft: pool sizing idea"
STARTUP_SECONDS = 90.0
# The console script the recipe names, from the environment running the tests.
# Not `python -m stel.cli`: a Windows venv's `python.exe` is a launcher, and
# terminating it leaves the real server holding the group's warehouse file.
STEL = shutil.which("stel", path=str(Path(sys.executable).parent))
# The group's query log flushes on an interval; stopping the server flushes it
# too, but a killed process (Windows `terminate`) does not, so wait it out.
LOG_FLUSH_SECONDS = 7.0
RELEASE_SECONDS = 30.0


def _section() -> str:
    text = (REPO_ROOT / "docs" / "mcp.md").read_text(encoding="utf-8")
    start = text.index(SECTION_HEADING)
    following = re.search(r"^## ", text[start + len(SECTION_HEADING) :], flags=re.MULTILINE)
    assert following is not None
    return text[start : start + len(SECTION_HEADING) + following.start()]


def _blocks(section: str, language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)```", section, flags=re.DOTALL)


def _stel_commands(section: str) -> list[list[str]]:
    commands = [
        shlex.split(line)
        for block in _blocks(section, "bash")
        for line in block.splitlines()
        if line.startswith("stel ")
    ]
    return [command[1:] for command in commands]


def _stel(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    assert STEL is not None, "no `stel` console script beside the test interpreter"
    return subprocess.run(
        [STEL, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _wait_for_port(port: int, process: subprocess.Popen[Any]) -> None:
    deadline = time.monotonic() + STARTUP_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail("the group `stel mcp serve` exited before listening")
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.2)
    pytest.fail("the group `stel mcp serve` never listened")


def _stdio_parameters(entry: dict[str, Any], project: Path) -> StdioServerParameters:
    """The documented stdio entry, run from this checkout against `project`."""
    assert entry["command"] == "stel"
    args = [str(project) if arg == "/path/to/notes" else arg for arg in entry["args"]]
    assert str(project) in args, "the documented args no longer carry the project path"
    assert STEL is not None
    return StdioServerParameters(
        command=STEL,
        args=args,
        env={**os.environ, **entry["env"]},
    )


def _titles(structured: Any) -> list[str]:
    assert structured["error"] is None, structured["error"]
    return [hit["attributes"]["title"] for hit in structured["results"]]


def _open_when_released(path: Path) -> duckdb.DuckDBPyConnection:
    """Open a warehouse a just-stopped server was holding.

    On Windows `terminate` returns when the `stel` launcher is gone, and the
    interpreter it started lets go of the file a moment later. DuckDB offers no
    way to ask whether a file is held, so the open is retried.
    """
    deadline = time.monotonic() + RELEASE_SECONDS
    while True:
        try:
            return duckdb.connect(str(path), read_only=True)
        except duckdb.IOException:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def _query_log_rows(project: Path, schema: str) -> list[dict[str, Any]] | None:
    """The project's MCP query log, or None when it has never written one."""
    connection = _open_when_released(project / "target" / "warehouse.duckdb")
    try:
        tables = connection.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = ?", [schema]
        ).fetchall()
        if ("stel_mcp_query_log",) not in tables:
            return None
        cursor = connection.execute(
            f'SELECT tool, transport, principal_id, query_fingerprint, query_text, '
            f'returned_chunk_ids FROM "{schema}".stel_mcp_query_log'
        )
        names = [column[0] for column in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]
    finally:
        connection.close()


@dataclass(frozen=True)
class Outcome:
    """What running the recipe once produced; each test reads one part of it."""

    personal_titles: list[str]
    group_titles: list[str]
    personal_tools: list[str]
    group_tools: list[str]
    rebuild_while_served: subprocess.CompletedProcess[str]
    rebuild_after_disconnect: subprocess.CompletedProcess[str]
    group_log: list[dict[str, Any]] | None
    personal_log: list[dict[str, Any]] | None


async def _ask_both(
    personal: StdioServerParameters, group_url: str, group_headers: dict[str, str], notes: Path
) -> tuple[list[str], list[str], list[str], list[str], subprocess.CompletedProcess[str]]:
    arguments = {"model": "knowledge_search", "query": QUESTION, "mode": "text"}
    async with (
        Client(stdio_client(personal)) as mine,
        httpx2.AsyncClient(headers=group_headers, timeout=60.0) as http,
        Client(streamable_http_client(group_url, http_client=http)) as theirs,
    ):
        mine_tools = [tool.name for tool in (await mine.list_tools()).tools]
        their_tools = [tool.name for tool in (await theirs.list_tools()).tools]
        mine_hits = await mine.call_tool("search_context", arguments)
        their_hits = await theirs.call_tool("search_context", arguments)
        # Still attached, and one search answered: the state the limit describes.
        rebuild = await to_thread.run_sync(_stel, ["run"], notes)
        return (
            _titles(mine_hits.structured_content),
            _titles(their_hits.structured_content),
            mine_tools,
            their_tools,
            rebuild,
        )


def _add_the_note(project: Path, note: str) -> None:
    (project / "data" / "docs" / "draft-pool-sizing.md").write_text(note, encoding="utf-8")


def _turn_on_the_query_log(project: Path) -> None:
    """The group's operator, not the recipe, decides to log queries."""
    profile = project / "profiles.yml"
    marker = "      retrieval:\n"
    text = profile.read_text(encoding="utf-8")
    assert marker in text
    profile.write_text(
        text.replace(marker, "      mcp_query_log:\n        enabled: true\n" + marker, 1),
        encoding="utf-8",
    )


def _prepare(root: Path, commands: list[list[str]], after_init: Callable[[], None]) -> None:
    """Run one project's documented commands in order, editing it after `init`."""
    for command in commands:
        done = _stel(command, root)
        assert done.returncode == 0, f"stel {' '.join(command)}\n{done.stdout}\n{done.stderr}"
        if command[0] == "init":
            after_init()


@pytest.fixture(scope="module")
def outcome(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Outcome]:
    section = _section()
    root = tmp_path_factory.mktemp("two_servers")
    notes, group = root / "notes", root / "group"
    (note,) = _blocks(section, "markdown")
    personal_config, group_config = (json.loads(block) for block in _blocks(section, "json"))
    port = _free_port()
    group_entry = group_config["mcpServers"]["group"]
    assert f":{DOCUMENTED_PORT}/" in group_entry["url"]

    # Every command names its project second: `init notes`, `--project-dir notes`.
    commands = _stel_commands(section)
    (serve,) = [command for command in commands if "serve" in command]
    builds = [command for command in commands if command is not serve]
    assert {command[1] for command in builds} == {"notes", "group"}
    assert DOCUMENTED_PORT in serve
    # The two projects share nothing, so their builds run side by side.
    with ThreadPoolExecutor(max_workers=2) as pool:
        prepared = [
            pool.submit(
                _prepare,
                root,
                [command for command in builds if command[1] == project.name],
                after_init,
            )
            for project, after_init in (
                (notes, partial(_add_the_note, notes, note)),
                (group, partial(_turn_on_the_query_log, group)),
            )
        ]
        for future in prepared:
            future.result()

    assert STEL is not None
    server = subprocess.Popen(
        [STEL, *(str(port) if arg == DOCUMENTED_PORT else arg for arg in serve)],
        cwd=root,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for_port(port, server)
        personal_titles, group_titles, personal_tools, group_tools, rebuild = anyio.run(
            _ask_both,
            _stdio_parameters(personal_config["mcpServers"]["notes"], notes),
            group_entry["url"].replace(f":{DOCUMENTED_PORT}/", f":{port}/"),
            group_entry["headers"],
            notes,
        )
        rebuild_after = _stel(["run"], notes)
        time.sleep(LOG_FLUSH_SECONDS)
    finally:
        server.terminate()
        server.wait(30)

    yield Outcome(
        personal_titles=personal_titles,
        group_titles=group_titles,
        personal_tools=personal_tools,
        group_tools=group_tools,
        rebuild_while_served=rebuild,
        rebuild_after_disconnect=rebuild_after,
        group_log=_query_log_rows(group, "group"),
        personal_log=_query_log_rows(notes, "notes"),
    )


def test_each_server_answers_from_its_own_documents(outcome: Outcome) -> None:
    """The recipe's point, and its first limit: two lists, nothing merged.

    The note exists only in the personal project. It is that server's first
    hit, and the group server, asked the same question, never returns it.
    """
    assert outcome.personal_titles[0] == NOTE_TITLE
    assert outcome.group_titles
    assert NOTE_TITLE not in outcome.group_titles


def test_both_servers_offer_the_same_tools_so_the_client_must_choose(outcome: Outcome) -> None:
    """Nothing in either tool list names the other server or routes to it."""
    assert outcome.personal_tools == outcome.group_tools
    assert "search_context" in outcome.personal_tools


def test_the_group_logs_the_question_and_the_personal_project_logs_nothing(
    outcome: Outcome,
) -> None:
    """What leaves the machine: who asked and a fingerprint, not the text.

    The row names the principal the client's header stated, so a question sent
    to the group is attributable there. The personal project, with the
    template's defaults, has no query log at all.
    """
    assert outcome.group_log is not None
    (row,) = [row for row in outcome.group_log if row["tool"] == "search_context"]
    assert row["principal_id"] == "me@example.com"
    assert row["transport"] == "streamable-http"
    assert row["query_fingerprint"]
    assert row["returned_chunk_ids"]
    assert row["query_text"] is None
    assert outcome.personal_log is None


def test_a_served_demo_project_cannot_be_rebuilt_until_the_client_disconnects(
    outcome: Outcome,
) -> None:
    """The documented limit of keeping the index in the warehouse file.

    The refusal is stel's, against the real server rather than a stand-in
    holder: a code and no traceback, with DuckDB's message, which names the
    file, left out (#996).

    If the first assertion starts failing, the limit is gone: delete that
    bullet from `docs/mcp.md` rather than loosening this.
    """
    assert outcome.rebuild_while_served.returncode == 1
    refusal = outcome.rebuild_while_served.stderr
    assert "code=duckdb_warehouse_locked" in refusal
    assert "stel mcp serve" in refusal
    assert "Traceback" not in refusal
    assert "warehouse.duckdb" not in refusal
    assert outcome.rebuild_after_disconnect.returncode == 0, (
        outcome.rebuild_after_disconnect.stderr
    )


def test_a_served_lancedb_project_can_be_rebuilt(tmp_path: Path) -> None:
    """The alternative the same bullet names: an index outside the warehouse file."""
    project = tmp_path / "agent_context_from_builtin_pipeline"
    shutil.copytree(
        REPO_ROOT / "examples" / "agent_context_from_builtin_pipeline",
        project,
        ignore=shutil.ignore_patterns("target", "__pycache__"),
    )
    first = _stel(["run"], project)
    assert first.returncode == 0, first.stderr
    assert STEL is not None
    parameters = StdioServerParameters(
        command=STEL,
        args=["--project-dir", str(project), "mcp", "serve"],
        env={
            **os.environ,
            "STEL_MCP_PRINCIPAL_ID": "me",
            "STEL_MCP_TENANT_ID": "economic-data",
        },
    )

    async def search_then_rebuild() -> tuple[list[str], subprocess.CompletedProcess[str]]:
        async with Client(stdio_client(parameters)) as session:
            hits = await session.call_tool(
                "search_context",
                {"model": "context_search", "query": "payroll growth", "mode": "text"},
            )
            rebuild = await to_thread.run_sync(_stel, ["run"], project)
            return _titles(hits.structured_content), rebuild

    titles, rebuild = anyio.run(search_then_rebuild)
    assert titles
    assert rebuild.returncode == 0, rebuild.stderr
