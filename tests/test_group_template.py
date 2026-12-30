"""`stel init --template group`: from a personal note to a group search hit
(issue #1086, ADR-0083 and ADR-0087).

Two real projects, each scaffolded from its template, and the commands a person
and an operator would type. Redaction is the real analyzer over a blank spaCy
pipeline, and time is a clock the test moves.
"""
from __future__ import annotations

import asyncio
import os
import re
import shlex
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import duckdb
import pytest
import yaml
from click.testing import CliRunner, Result
from mcp import Client

from stel.adapters import create_adapter, parse_warehouse_config
from stel.adapters.bigquery import BigQueryAdapter
from stel.cli import cli
from stel.mcp_server.authorization import (
    ClaimAuthorizationProvider,
    Principal,
    StaticPrincipalResolver,
)
from stel.mcp_server.server import create_mcp_server
from stel.mcp_server.service import ContextService
from stel.sharing import redaction
from tests.support_mcp_client import in_process
from tests.support_share import START, Clock, install_clock
from tests.support_share_sessions import document, exchange

# Runs a whole project, so it belongs to the `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e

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


def _offered_hash(output: str) -> str:
    """The hash a dry run or a review tells the reader to accept."""
    found = re.search(r"--accept ([0-9a-f]{32})\b", output)
    assert found is not None, output
    return found.group(1)


class World:
    """A person's project and their group's."""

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
        self.stel(*propose, "--accept", _offered_hash(shown.output), project=self.mine)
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
        self.stel(*args, "--accept", _offered_hash(shown.output), project=self.group)

    def build(self) -> str:
        return self.stel("run", project=self.group).output

    def rows(self, sql: str) -> list[tuple[Any, ...]]:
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


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blank_pipeline: str) -> World:
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    clock = install_clock(monkeypatch)
    clock.now = START
    return World(tmp_path, clock)


def _readme_commands(readme: str) -> list[list[str]]:
    """Every `stel` command in the README's bash blocks, in order."""
    return [
        shlex.split(line)[1:]
        for block in re.findall(r"```bash\n(.*?)```", readme, flags=re.DOTALL)
        for line in block.splitlines()
        if line.startswith("stel ")
    ]


def test_the_readme_takes_a_personal_note_to_a_group_search_hit(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs the README as written: its commands, in its order, from the folder
    each reader works in. HASH is whatever the command before it printed."""
    (world.mine / "notes" / "retries.md").write_text(RETRIES, encoding="utf-8")
    commands = _readme_commands((world.group / "README.md").read_text(encoding="utf-8"))
    withdrawal = commands.index(
        ["share", "withdraw", "notes/retries.md", "--output", "../withdrawal.json"]
    )

    def follow(steps: list[list[str]]) -> None:
        output = ""
        for step in steps:
            monkeypatch.chdir(world.mine if step[0] == "share" else world.group)
            if step[:2] in (["share", "send"], ["share", "withdraw"]):
                world.clock.now += timedelta(hours=24)
            if "HASH" in step:
                step = [_offered_hash(output) if word == "HASH" else word for word in step]
            output = world.stel(*step).output

    follow(commands[:withdrawal])

    assert world.titles("payments limit") == ["Retry budgets"]
    text = str(world.find("payments limit"))
    assert "[EMAIL_ADDRESS]" in text and "ops@example.com" not in text
    assert "private-frontmatter" not in text
    # The owner is a column of the registry, and not of what a search returns.
    assert "'ana'" not in text
    assert world.find("payments limit", groups=("sales",)) == []
    assert world.ask("payments limit", groups=())["error"]["code"] == "not_found_or_denied"

    # The index filters on the groups. These decide a read of the document by id.
    for table in ("document_registry", "document_chunks"):
        policy = world.rows(f"SELECT DISTINCT is_public, access_groups FROM ours.{table}")
        assert policy == [(False, ["team"])]

    follow(commands[withdrawal:])

    assert world.landed() == []
    assert world.titles("payments limit") == []


def test_the_readme_states_the_limits_before_its_first_command(world: World) -> None:
    before = (world.group / "README.md").read_text(encoding="utf-8").split("```", 1)[0]
    for limit in (
        "Withdrawing a share waits for the operator",
        "Delete share files by hand",
        "Redaction misses things",
        "The operator vouches for the sender",
    ):
        assert limit in before


def test_a_withdrawn_share_leaves_search_after_the_next_build(world: World) -> None:
    world.share("retries", RETRIES)
    world.share("rollouts", ROLLOUTS)
    world.build()
    assert world.titles("canary region") == ["Rollout order"]

    world.withdraw("rollouts")
    # Taken out of the landing relation, and still served: the docs say so.
    assert world.landed() == ["Retry budgets"]
    assert world.titles("canary region") == ["Rollout order"]

    world.build()
    assert world.titles("canary region") == []
    assert world.titles("payments limit") == ["Retry budgets"]

    # The last share leaves an empty index, not a failed build.
    world.withdraw("retries")
    world.build()
    assert world.titles("payments limit") == []


def test_a_tightened_policy_unpublishes_a_share_and_keeps_its_row(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    """The row itself has not changed, which is why the model must be `full`.
    The other reasons to refuse are in test_permitted_shares.py."""
    world.share("retries", RETRIES)
    world.build()
    path = world.group / "sharing.yml"
    original = path.read_text(encoding="utf-8")
    path.write_text(original.replace("[team]", "[leads]"), encoding="utf-8")

    world.build()

    assert world.titles("payments limit") == []
    assert world.landed() == ["Retry budgets"]
    assert "is not published: the audience is wider than the org's rules allow" in caplog.text

    path.write_text(original, encoding="utf-8")
    world.build()
    assert world.titles("payments limit") == ["Retry budgets"]


def test_a_sessions_findings_reach_a_group_search_hit_and_leave_with_the_session(
    world: World,
) -> None:
    """Issue #1115's done-when: findings shared from a session are found by a
    reader in the group, and one withdrawal of the session takes them out."""
    session = "0f5a2c1e-0000-4aaa-8bbb-000000000001"
    # The personal template has the source that makes this a landed transcript.
    landed = world.mine / "transcripts" / f"claude-code-{session}.json"
    landed.write_text(document(session, exchange(0), exchange(1)).model_dump_json(), "utf-8")
    findings = world.mine / "notes" / "stall.md"
    findings.write_text(
        "# Why the nightly build stalled\n\n## The lock is held for the whole run\n"
        "Exchanges: 0, 1\n\nAsk ops@example.com before changing the quorum timeout.\n",
        encoding="utf-8",
    )
    policy = world.group / "sharing.yml"
    policy.write_text(
        policy.read_text(encoding="utf-8")
        + "  - id: team-sessions\n    direction: out\n    match:\n      kind: [session]\n"
        "    action: allow\n    access_groups: [team]\n",
        encoding="utf-8",
    )
    propose = (
        "share", "propose", str(findings), "--session", str(landed), "--access-group", "team",
        "--org-policy", str(policy),
    )
    shown = world.stel(*propose, project=world.mine)
    world.stel(*propose, "--accept", _offered_hash(shown.output), project=world.mine)
    world.clock.now += timedelta(hours=24)
    file = world.root / "stall.json"
    world.stel(
        "share", "send", "--session", str(landed), "--output", str(file),
        "--org-policy", str(policy), project=world.mine,
    )
    world.intake(file)
    world.build()

    assert world.titles("quorum timeout") == ["Why the nightly build stalled"]
    text = str(world.find("quorum timeout"))
    # Each finding keeps the exchanges it rests on, and nothing unredacted.
    assert "Exchanges: 0, 1" in text
    assert "[EMAIL_ADDRESS]" in text and "ops@example.com" not in text
    assert world.find("quorum timeout", groups=("sales",)) == []
    assert world.rows("SELECT kind, origin_id FROM ours.stel_shares") == [("findings", session)]

    world.clock.now += timedelta(hours=1)
    withdrawal = world.root / "stall-withdrawal.json"
    world.stel("share", "withdraw", session, "--output", str(withdrawal), project=world.mine)
    world.intake(withdrawal)
    world.build()

    assert world.landed() == []
    assert world.titles("quorum timeout") == []


_BQ_PROJECT = os.environ.get("STEL_BQ_TEST_PROJECT")


@pytest.fixture
def bigquery_dataset() -> Iterator[dict[str, Any]]:
    if not _BQ_PROJECT:
        pytest.skip("set STEL_BQ_TEST_PROJECT to run BigQuery integration")
    config = {
        "type": "bigquery",
        "project": _BQ_PROJECT,
        "dataset": "stel_it_" + os.urandom(3).hex(),
    }
    yield config
    adapter = create_adapter(parse_warehouse_config(config))
    assert isinstance(adapter, BigQueryAdapter)
    adapter._reset_storage_for_test()


def test_integration_a_group_builds_and_searches_its_shares(
    bigquery_dataset: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blank_pipeline: str,
) -> None:
    """Issue #1134: it did not build. A share has no `source_uri`, and a column
    that is empty in every row was refused. The index is a local LanceDB store."""
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    clock = install_clock(monkeypatch)
    clock.now = START
    world = World(tmp_path, clock)
    profiles = world.group / "profiles.yml"
    content = yaml.safe_load(profiles.read_text(encoding="utf-8"))
    content["ours"]["outputs"]["local"] = {
        "warehouse": bigquery_dataset,
        "retrieval": {
            "default": "local",
            "stores": {"local": {"type": "lancedb", "path": "./target/lance"}},
        },
    }
    profiles.write_text(yaml.safe_dump(content), encoding="utf-8")

    # Twice: the second build writes to tables that are there.
    for name, text in (("retries", RETRIES), ("rollouts", ROLLOUTS)):
        world.share(name, text)
        world.build()

    assert world.titles("payments limit") == ["Retry budgets"]
    assert world.titles("canary region") == ["Rollout order"]
    # `ask` answers what the policy allows, and another group is not allowed.
    assert world.find("canary region", groups=("other",)) == []
