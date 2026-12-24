"""A project that ships its DuckDB file is served as `docs/mcp.md` says (#1065).

The first live deploy to the FastMCP Gateway (ALE-1182) failed at startup: the
gateway's copy of the repository is read-only and stel opens a DuckDB file to
write. The page's `server.py` serves a writable copy, and its `identity:` line
keeps the copy's search index the one that was published. Both are read out of
the page and run here through FastMCP's own loader, the gateway's code path,
each beside the failure it exists to prevent.

The read-only file stands in for the gateway's read-only folder, which cannot
be reproduced portably: Windows ignores the mode of a directory.
"""
from __future__ import annotations

import asyncio
import contextlib
import re
import shutil
import stat
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

pytest.importorskip("fastmcp")

from starlette.testclient import TestClient

from stel.adapters import AdapterError
from stel.cli import cli
from stel.env import ENV_VARS
from stel.mcp_server.authorization import GATEWAY_USER_HEADER
from stel.mcp_server.gateway import GATEWAY_ENV_VARS

# Builds whole projects and opens their retrieval stores, so it belongs to the
# `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e

REPO_ROOT = Path(__file__).resolve().parents[1]
SECTION_HEADING = "### A project that ships its DuckDB file"
ONE_LINE_SERVER = "from stel.mcp_server.gateway import create_server\n"


def _block(language: str) -> str:
    text = (REPO_ROOT / "docs" / "mcp.md").read_text(encoding="utf-8")
    section = text.split(SECTION_HEADING, 1)[1].split("\n### ", 1)[0]
    (block,) = re.findall(rf"```{language}\n(.*?)```", section, flags=re.DOTALL)
    return block


def _build(root: Path, *, store: dict[str, Any] | None) -> Path:
    """Build the demo project, then move it, as committing and deploying does."""
    built = root / "built"
    root.mkdir()
    with contextlib.chdir(root):
        result = CliRunner().invoke(cli, ["init", built.name, "--template", "demo"])
    assert result.exit_code == 0, result.output
    if store is not None:
        profile = built / "profiles.yml"
        parsed = yaml.safe_load(profile.read_text(encoding="utf-8"))
        (output,) = parsed[built.name]["outputs"].values()
        output["retrieval"]["stores"] = store
        profile.write_text(yaml.safe_dump(parsed), encoding="utf-8")
    grant = "grants grant someone@example.com tenant_id acme --target dev"
    for command in (["run"], grant.split()):
        result = CliRunner().invoke(cli, ["--project-dir", str(built), *command])
        assert result.exit_code == 0, result.output
    deployed = root / "deployed"
    shutil.move(built, deployed)
    (deployed / "target" / "warehouse.duckdb").chmod(stat.S_IREAD)
    return deployed


@dataclass(frozen=True)
class Deployed:
    documented: Path
    without_identity: Path


@pytest.fixture(scope="module")
def deployed(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Deployed]:
    root = tmp_path_factory.mktemp("gateway")
    projects = Deployed(
        documented=_build(root / "a", store=yaml.safe_load(_block("yaml"))),
        without_identity=_build(root / "b", store=None),
    )
    yield projects
    for project in (projects.documented, projects.without_identity):
        (project / "target" / "warehouse.duckdb").chmod(stat.S_IREAD | stat.S_IWRITE)


@pytest.fixture
def load(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path, str], Any]:
    """Load a project's `server.py` the way the gateway does."""
    from fastmcp.utilities.mcp_server_config.v1.sources.filesystem import (
        FileSystemSource,
    )

    # `setenv` first: the documented server.py assigns STEL_PROJECT_DIR itself,
    # and only a name monkeypatch has touched is put back afterwards.
    for name in (*ENV_VARS, *GATEWAY_ENV_VARS):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("STEL_MCP_TRUST_GATEWAY_IDENTITY", "true")
    monkeypatch.setenv("STEL_MCP_GRANTS_RELATION", "stel_grants")

    def load_server(project: Path, server: str) -> Any:
        # The gateway starts the server in the deployed folder.
        monkeypatch.chdir(project)
        server_file = project / "server.py"
        server_file.write_text(server, encoding="utf-8")
        return asyncio.run(
            FileSystemSource(path=f"{server_file}:create_server").load_server()
        )

    return load_server


def _search(app: Any) -> dict[str, Any]:
    with TestClient(
        app.http_app(stateless_http=True, json_response=True), base_url="http://localhost"
    ) as client:
        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "search_context",
                    "arguments": {
                        "model": "knowledge_search",
                        "query": "connection pool exhausted",
                        "mode": "text",
                    },
                },
            },
            headers={
                "accept": "application/json, text/event-stream",
                "mcp-protocol-version": "2025-06-18",
                GATEWAY_USER_HEADER: "someone@example.com",
            },
        )
    assert response.status_code == 200, response.text
    return response.json()["result"]["structuredContent"]


def test_the_documented_server_searches_a_project_it_cannot_write_to(
    deployed: Deployed, load: Callable[[Path, str], Any]
) -> None:
    before = (deployed.documented / "target" / "warehouse.duckdb").read_bytes()

    answer = _search(load(deployed.documented, _block("python")))

    assert answer["error"] is None
    assert answer["results"]
    assert (deployed.documented / "target" / "warehouse.duckdb").read_bytes() == before


def test_the_one_line_server_fails_at_startup_on_the_same_project(
    deployed: Deployed, load: Callable[[Path, str], Any]
) -> None:
    """If this starts passing, the copy is no longer needed: fix the page."""
    app = load(deployed.documented, ONE_LINE_SERVER)

    with pytest.raises(AdapterError, match="code=duckdb_connect_failed"):
        _search(app)


def test_without_an_identity_the_copy_is_a_store_never_published(
    deployed: Deployed, load: Callable[[Path, str], Any]
) -> None:
    """The same server and the template's own profile, which declares none."""
    answer = _search(load(deployed.without_identity, _block("python")))

    assert not answer["results"]
    assert "has not been published" in answer["error"]["message"]
