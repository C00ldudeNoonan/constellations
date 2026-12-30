"""A person's project and their group's, scaffolded from the two templates, for
tests that take a share all the way through (issue #1086, issue #1127)."""
from __future__ import annotations

import asyncio
import re
from datetime import timedelta
from pathlib import Path
from typing import Any

import duckdb
import yaml
from click.testing import CliRunner, Result
from mcp import Client

from stel.adapters import create_adapter, parse_warehouse_config
from stel.cli import cli
from stel.mcp_server.authorization import (
    ClaimAuthorizationProvider,
    Principal,
    StaticPrincipalResolver,
)
from stel.mcp_server.server import create_mcp_server
from stel.mcp_server.service import ContextService
from tests.support_mcp_client import in_process
from tests.support_share import Clock

RETRIES = """\
---
owner: private-frontmatter
---
# Retry budgets

Raise the payments limit slowly. Ask ops@example.com first.

## Why

Marisol found that three attempts exhaust the connection pool.
"""
ROLLOUTS = "# Rollout order\n\nDeploy the canary region before the others.\n"


def offered_hash(output: str) -> str:
    """The hash a dry run or a review tells the reader to accept."""
    found = re.search(r"--accept ([0-9a-f]{32})\b", output)
    assert found is not None, output
    return found.group(1)


class World:
    """A person's project and their group's."""

    # Set where the group's tables are in BigQuery, and not in its DuckDB file.
    warehouse: dict[str, Any] | None = None

    def __init__(self, root: Path, clock: Clock) -> None:
        self.root = root
        self.clock = clock
        self.mine = root / "mine"
        self.group = root / "ours"
        self.stel("init", str(self.mine), "--template", "personal")
        self.stel("init", str(self.group), "--template", "group")
        (self.mine / "sharing.yml").write_text(
            "version: sharing_policy/v1\nrules: []\n", encoding="utf-8"
        )

    def stel(self, *args: str, project: Path | None = None) -> Result:
        where = [] if project is None else ["--project-dir", str(project)]
        result = CliRunner().invoke(cli, [*where, *args])
        assert result.exit_code == 0, (args, result.output)
        return result

    def share(self, name: str, text: str) -> None:
        """Propose, wait out the hold, send, review and accept."""
        note = self.mine / "notes" / f"{name}.md"
        note.write_text(text, encoding="utf-8")
        propose = (
            "share", "propose", str(note), "--access-group", "team",
            "--org-policy", str(self.group / "sharing.yml"),
        )
        shown = self.stel(*propose, project=self.mine)
        self.stel(*propose, "--accept", offered_hash(shown.output), project=self.mine)
        self.clock.now += timedelta(hours=24)
        file = self.root / f"{name}.json"
        self.stel(
            "share", "send", str(note), "--output", str(file),
            "--org-policy", str(self.group / "sharing.yml"), project=self.mine,
        )
        self.intake(file)

    def withdraw(self, name: str) -> None:
        self.clock.now += timedelta(hours=1)
        file = self.root / f"{name}-withdrawal.json"
        self.stel(
            "share", "withdraw", str(self.mine / "notes" / f"{name}.md"),
            "--output", str(file), project=self.mine,
        )
        self.intake(file)

    def intake(self, file: Path) -> None:
        args = ("intake", str(file), "--from", "ana", "--target", "local")
        shown = self.stel(*args, project=self.group)
        self.stel(*args, "--accept", offered_hash(shown.output), project=self.group)

    def build(self) -> str:
        return self.stel("run", project=self.group).output

    def move_to(self, warehouse: dict[str, Any] | None) -> None:
        """Keep the group's index in LanceDB, and its tables in `warehouse` if there
        is one. Call this before the first share."""
        self.warehouse = warehouse
        profiles = self.group / "profiles.yml"
        content = yaml.safe_load(profiles.read_text(encoding="utf-8"))
        local = content["ours"]["outputs"]["local"]
        local["retrieval"]["stores"]["local"] = {"type": "lancedb", "path": "./target/lance"}
        if warehouse is not None:
            local["warehouse"] = warehouse
        profiles.write_text(yaml.safe_dump(content), encoding="utf-8")

    def _there(self, sql: str) -> str:
        assert self.warehouse is not None
        return sql.replace("ours.", f"{self.warehouse['dataset']}.")

    def execute(self, sql: str) -> None:
        if self.warehouse is not None:
            with create_adapter(parse_warehouse_config(self.warehouse)) as adapter:
                adapter.execute(self._there(sql))
            return
        with duckdb.connect(str(self.group / "target" / "group.duckdb")) as connection:
            connection.execute(sql)

    def rows(self, sql: str) -> list[tuple[Any, ...]]:
        """`sql` names the group's tables as `ours.<table>`, wherever they are."""
        if self.warehouse is not None:
            with create_adapter(parse_warehouse_config(self.warehouse)) as adapter:
                return adapter.query_df(self._there(sql)).rows()
        with duckdb.connect(str(self.group / "target" / "group.duckdb")) as connection:
            return connection.execute(sql).fetchall()

    def landed(self) -> list[str]:
        return [title for (title,) in self.rows("SELECT title FROM ours.stel_shares ORDER BY 1")]

    def ask(self, query: str, *, groups: tuple[str, ...]) -> dict[str, Any]:
        """What a member of `groups` gets from the group's MCP server."""

        async def call() -> dict[str, Any]:
            service = ContextService.from_project(
                self.group,
                principal_resolver=StaticPrincipalResolver(
                    Principal(subject_id="ben", access_groups=groups)
                ),
                authorization=ClaimAuthorizationProvider(),
            )
            app = in_process(create_mcp_server(service))
            async with Client(app, raise_exceptions=True) as session:
                result = await session.call_tool(
                    "search_context",
                    {"model": "shares_search", "query": query, "mode": "text", "limit": 5},
                )
                assert result.structured_content is not None
                return result.structured_content

        return asyncio.run(call())

    def find(self, query: str, *, groups: tuple[str, ...] = ("team",)) -> list[dict[str, Any]]:
        found = self.ask(query, groups=groups)
        assert found["error"] is None, found["error"]
        return found["results"]

    def titles(self, query: str) -> list[str]:
        return sorted({hit["attributes"]["title"] for hit in self.find(query)})
