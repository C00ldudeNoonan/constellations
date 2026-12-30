"""`stel init --template group`: from a personal note to a group search hit
(issue #1086, ADR-0083 and ADR-0087).

Two real projects, each scaffolded from its template, and the commands a person
and an operator would type. Redaction is the real analyzer over a blank spaCy
pipeline, and time is a clock the test moves.
"""
from __future__ import annotations

import os
import re
import shlex
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml

from stel.adapters import create_adapter, parse_warehouse_config
from stel.adapters.bigquery import BigQueryAdapter
from stel.sharing import redaction
from tests.support_group_template import RETRIES, ROLLOUTS, World, offered_hash
from tests.support_share import START, install_clock
from tests.support_share_sessions import document, exchange

# Runs a whole project, so it belongs to the `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e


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
                step = [offered_hash(output) if word == "HASH" else word for word in step]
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


def test_a_withdrawn_share_leaves_search_at_once_and_tables_at_the_next_build(
    world: World,
) -> None:
    world.share("retries", RETRIES)
    world.share("rollouts", ROLLOUTS)
    world.build()
    assert world.titles("canary region") == ["Rollout order"]

    world.withdraw("rollouts")
    # Taken out of the landing relation. What was built from it is there, and hidden.
    assert world.landed() == ["Retry budgets"]
    built = "SELECT DISTINCT title FROM ours.document_chunks ORDER BY 1"
    assert world.rows(built) == [("Retry budgets",), ("Rollout order",)]
    assert world.titles("canary region") == []

    world.build()
    assert world.rows(built) == [("Retry budgets",)]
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
    world.stel(*propose, "--accept", offered_hash(shown.output), project=world.mine)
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


def test_a_rule_on_a_repository_follows_a_session_into_the_index(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #1137: what the sender stated is asked about again at every build."""
    session = "0f5a2c1e-0000-4aaa-8bbb-000000000001"
    landed = world.mine / "transcripts" / f"claude-code-{session}.json"
    worked = {
        "repository": {
            "identity": "github.com/acme/platform", "status": "known", "source": "checkout"
        },
        "workflows": [],
    }
    landed.write_text(document(session, exchange(0), **worked).model_dump_json(), "utf-8")
    findings = world.mine / "notes" / "stall.md"
    findings.write_text(
        "# Why it stalled\n\n## The lock\nExchanges: 0\n\nRaise the quorum timeout.\n",
        encoding="utf-8",
    )
    policy = world.group / "sharing.yml"
    original = policy.read_text(encoding="utf-8")
    rule = (
        "  - id: platform-sessions\n    direction: out\n    match:\n      kind: [session]\n"
        "      repo: [github.com/acme/platform]\n    action: allow\n    access_groups: [team]\n"
    )
    policy.write_text(original + rule, encoding="utf-8")
    propose = (
        "share", "propose", str(findings), "--session", str(landed), "--access-group", "team",
        "--org-policy", str(policy),
    )
    shown = world.stel(*propose, project=world.mine)
    world.stel(*propose, "--accept", offered_hash(shown.output), project=world.mine)
    world.clock.now += timedelta(hours=24)
    file = world.root / "stall.json"
    world.stel(
        "share", "send", "--session", str(landed), "--output", str(file),
        "--org-policy", str(policy), project=world.mine,
    )
    world.intake(file)
    world.build()
    assert world.titles("quorum timeout") == ["Why it stalled"]
    # The operator's tables hold what was stated, and no reader's hit does.
    assert "github.com/acme" not in str(world.find("quorum timeout"))

    deny = rule.replace("platform-sessions", "no-platform").replace("allow", "deny")
    deny = deny.replace("    access_groups: [team]\n", "")
    policy.write_text(original + rule + deny, encoding="utf-8")
    world.build()
    assert world.titles("quorum timeout") == []
    assert "a `deny` rule applies" in caplog.text
    assert world.landed() == ["Why it stalled"]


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
