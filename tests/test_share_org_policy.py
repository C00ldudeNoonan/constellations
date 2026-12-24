"""`stel share` with the org policy the group's MCP server serves (issue #1070,
ADR-0083).

The group is stel's own server on a loopback port, or a scripted one where it
has to misbehave. Whatever goes wrong, the note is still shown, nothing is
written for the group, and the reason is stel's own words.
"""
from __future__ import annotations

import json
import os
import stat
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastmcp")

from click.testing import Result

from stel.config.sharing import SharingPolicy, parse_sharing_policy, sharing_policy_document
from stel.mcp_server.contracts import GetSharingPolicyResponse
from stel.mcp_server.service import OrgPolicyProblem
from stel.mcp_server.upstream import HttpGroupContext
from stel.optional_dependencies import OptionalDependencyError
from stel.sharing import org_policy, redaction
from stel.sharing.org_policy import CACHE_PATH, MAX_POLICY_BYTES
from tests.support_group_context import (
    GROUP_TOKEN,
    ScriptedServer,
    group_server,
    rpc_result,
    send_body,
    send_json,
    tool_result,
)
from tests.support_share import (
    AFTER_HOLD,
    START,
    Clock,
    Project,
    allow,
    assert_refused,
    install_clock,
    line_of,
    save_blank_pipeline,
    shown_hash,
)

TOKEN_ENV = "DISTINCTIVE_GROUP_TOKEN_NAME"
SENTINEL = "distinctive-group-server-text"


def _policy(*rules: dict[str, Any]) -> SharingPolicy:
    document = {"version": "sharing_policy/v1", "rules": list(rules)}
    return parse_sharing_policy(json.dumps(document), layer="org", origin=Path("sharing.yml"))


ALLOWS = _policy(allow())


class Upstreamed:
    """A personal project whose profile names a group server."""

    def __init__(self, base: Project, monkeypatch: pytest.MonkeyPatch) -> None:
        self.project = base
        self.cache = base.dir / CACHE_PATH
        monkeypatch.setenv(TOKEN_ENV, GROUP_TOKEN)
        (base.dir / "stel_project.yml").write_text(
            "name: mine\nversion: '0.1.0'\npersonal: true\nprofile: mine\n", encoding="utf-8"
        )

    def reads(self, url: str) -> None:
        (self.project.dir / "profiles.yml").write_text(
            "mine:\n  target: dev\n  outputs:\n    dev:\n"
            "      warehouse: {type: duckdb, path: ./w.duckdb}\n"
            f"      mcp-upstream: {{url: '{url}', token_env: {TOKEN_ENV}}}\n",
            encoding="utf-8",
        )

    def propose(self, *args: str) -> Result:
        return self.project.propose(*args, org=False)

    def send(self) -> Result:
        return self.project.run(
            "send", str(self.project.note), "--output", str(self.project.out)
        )

    def refused(self, result: Result, *reasons: str) -> None:
        """Refused, with the text still shown and nothing of the server's in it."""
        for reason in reasons:
            assert_refused(result, reason, self.project)
        assert line_of(result.output, "Org:") == "unknown"
        assert "| # Retry budgets" in result.output
        for secret in (SENTINEL, GROUP_TOKEN, TOKEN_ENV):
            assert secret not in result.output


@pytest.fixture(scope="session")
def blank_pipeline(tmp_path_factory: pytest.TempPathFactory) -> str:
    return save_blank_pipeline(tmp_path_factory.mktemp("spacy"))


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    return install_clock(monkeypatch)


@pytest.fixture
def project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blank_pipeline: str, clock: Clock
) -> Project:
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    return Project(tmp_path)


@pytest.fixture
def mine(project: Project, monkeypatch: pytest.MonkeyPatch) -> Upstreamed:
    return Upstreamed(project, monkeypatch)


@pytest.fixture
def scripted() -> Iterator[ScriptedServer]:
    server = ScriptedServer()
    try:
        yield server
    finally:
        server.close()


def _fetch_a_copy(mine: Upstreamed) -> None:
    """Propose while the group is up; it is gone when this returns."""
    with group_server(json_response=True, org_policy=ALLOWS) as (url, _):
        mine.reads(url)
        shown = mine.propose()
        assert shown.exit_code == 0, shown.output
        accepted = mine.propose("--accept", shown_hash(shown))
        assert accepted.exit_code == 0, accepted.output
    assert mine.cache.exists()


def _answers(scripted: ScriptedServer, structured: Any) -> None:
    scripted.tools = ("get_sharing_policy",)
    scripted.on_call = lambda handler, message: send_json(
        handler, 200, rpc_result(message, tool_result(structured))
    )


def _served(org: SharingPolicy, /, **changes: Any) -> dict[str, Any]:
    return {
        "schema_version": "mcp_context/v2",
        "policy_version": org.policy_version,
        "policy": sharing_policy_document(org),
    } | changes


# --- the server's policy decides ---------------------------------------------


def test_a_note_is_shared_under_the_policy_the_group_serves(
    mine: Upstreamed, clock: Clock
) -> None:
    with group_server(json_response=True, org_policy=ALLOWS) as (url, repository):
        mine.reads(url)
        shown = mine.propose()
        assert shown.exit_code == 0, shown.output
        assert line_of(shown.output, "Org:") == (
            f"allow (org:notes), policy {ALLOWS.policy_version}"
        )
        assert line_of(shown.output, "Org policy:") == "the group's server"
        assert mine.propose("--accept", shown_hash(shown)).exit_code == 0
        clock.now = AFTER_HOLD
        sent = mine.send()
        assert sent.exit_code == 0, sent.output
    assert mine.project.submission().access_groups == ("eng",)
    # All the group learns: that this person asked, not what for.
    assert {row["tool"] for row in repository.logged} == {"get_sharing_policy"}
    assert {row["principal_id"] for row in repository.logged} == {"alice"}


def test_a_tightened_policy_applies_at_once_while_the_group_answers(
    mine: Upstreamed, clock: Clock, scripted: ScriptedServer
) -> None:
    """The copy is for when nothing answers, never instead of asking."""
    mine.reads(scripted.url)
    _answers(scripted, _served(ALLOWS))
    assert mine.propose("--accept", shown_hash(mine.propose())).exit_code == 0
    clock.now = AFTER_HOLD
    _answers(scripted, _served(_policy(allow(access_groups=["platform"]))))
    assert_refused(mine.send(), "wider than the org's rules allow", mine.project)


def test_a_path_wins_over_the_server_which_is_not_asked(
    mine: Upstreamed, scripted: ScriptedServer
) -> None:
    mine.reads(scripted.url)
    result = mine.project.propose()
    assert result.exit_code == 0, result.output
    assert line_of(result.output, "Org policy:") == f"the file {mine.project.org}"
    mine.project.org.unlink()
    assert_refused(mine.project.propose(), "org: there is no sharing policy", mine.project)
    assert scripted.requests == []
    assert not mine.cache.exists()


# --- no answer: the copy -----------------------------------------------------


def test_a_copy_stands_in_for_24_hours_and_no_longer(
    mine: Upstreamed, clock: Clock
) -> None:
    _fetch_a_copy(mine)
    clock.now = START + timedelta(hours=24, seconds=1)
    result = mine.send()
    assert_refused(result, "The copy on this machine is from 2026-12-24 09:00 UTC", mine.project)
    assert_refused(result, "org: the copy of the sharing policy", mine.project)
    assert_refused(result, "side is too old", mine.project)
    dry = mine.propose()
    mine.refused(dry, "more than 24 hours ago")
    accepted = mine.propose("--accept", shown_hash(dry))
    assert_refused(accepted, "more than 24 hours ago", mine.project)

    clock.now = START + timedelta(hours=24)
    sent = mine.send()
    assert sent.exit_code == 0, sent.output
    assert "a copy from 2026-12-24 09:00 UTC" in line_of(sent.output, "Org policy:")


def test_a_copy_from_the_future_is_too_old(
    mine: Upstreamed, clock: Clock
) -> None:
    """A clock that went back would otherwise keep a copy fresh for as long as
    it was wrong."""
    _fetch_a_copy(mine)
    clock.now = START - timedelta(seconds=1)
    mine.refused(mine.propose(), "its age is not known", "is too old")


def test_with_no_copy_the_dry_run_still_shows_the_note(mine: Upstreamed) -> None:
    gone = ScriptedServer()
    gone.close()
    mine.reads(gone.url)
    mine.refused(mine.propose(), "could not be reached", "no earlier copy")


def test_a_copy_of_another_groups_policy_is_not_used(mine: Upstreamed) -> None:
    _fetch_a_copy(mine)
    other = ScriptedServer()
    other.close()
    mine.reads(other.url)
    mine.refused(mine.propose(), "no earlier copy")


@pytest.mark.parametrize("damage", ["not json", "widened"])
def test_a_damaged_copy_is_not_used(mine: Upstreamed, damage: str) -> None:
    _fetch_a_copy(mine)
    if damage == "not json":
        mine.cache.write_text("{", encoding="utf-8")
        reason = "no earlier copy"
    else:
        text = mine.cache.read_text(encoding="utf-8")
        assert '"platform"' in text
        mine.cache.write_text(text.replace('"platform"', '"everyone"'), encoding="utf-8")
        reason = "does not match the `policy_version`"
    mine.refused(mine.propose(), reason)


def test_the_copy_is_private_and_holds_no_token_or_address(mine: Upstreamed) -> None:
    _fetch_a_copy(mine)
    text = mine.cache.read_text(encoding="utf-8")
    for private in (GROUP_TOKEN, TOKEN_ENV, "127.0.0.1", "alice"):
        assert private not in text
    assert (mine.cache.parent / ".gitignore").read_text(encoding="utf-8") == "*\n"
    if os.name == "posix":
        assert stat.S_IMODE(mine.cache.stat().st_mode) == 0o600


# --- an answer, and no usable policy in it -----------------------------------


def test_an_older_server_without_the_tool_counts_as_no_org_policy(mine: Upstreamed) -> None:
    _fetch_a_copy(mine)
    with group_server(
        json_response=True, org_policy=ALLOWS, without_tool="get_sharing_policy"
    ) as (url, _):
        mine.reads(url)
        mine.refused(
            mine.propose(), "may run an older stel", "org: there is no sharing policy"
        )
    # It answered. Going offline must not bring the earlier policy back.
    assert not mine.cache.exists()


@pytest.mark.parametrize(
    ("problem", "reason"),
    [
        ("missing", "org: there is no sharing policy"),
        ("invalid", "org: the sharing policy on this side is not valid"),
        ("unreadable", "org: the sharing policy on this side could not be read"),
    ],
)
def test_a_group_whose_own_policy_is_unusable(
    mine: Upstreamed, problem: OrgPolicyProblem, reason: str
) -> None:
    _fetch_a_copy(mine)
    with group_server(json_response=True, org_policy=problem) as (url, _):
        mine.reads(url)
        mine.refused(mine.propose(), "The group's", reason)
    assert not mine.cache.exists()


def _with_rule(**rule: Any) -> dict[str, Any]:
    document = sharing_policy_document(ALLOWS)
    extra = {"id": "extra", "direction": "out", "action": "deny", **rule}
    return document | {"rules": [*document["rules"], extra]}


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        # Read leniently, each of these would be a `deny` that is dropped.
        (_served(ALLOWS, policy=_with_rule(match={"repo": [SENTINEL]})), "matching on `repo`"),
        (_served(ALLOWS, policy=_with_rule(match={"kind": ["session"], SENTINEL: ["x"]})),
         "[rules.1.match]"),
        (_served(ALLOWS, policy=_with_rule()), "does not match the `policy_version`"),
        (_served(ALLOWS, policy_version=SENTINEL), "does not match the `policy_version`"),
        (_served(ALLOWS, policy={"version": SENTINEL, "rules": []}), "`version` must be"),
        (_served(ALLOWS, policy=None), "`version` must be"),
    ],
    ids=["newer-matcher", "unknown-key", "extra-rule", "other-version", "other-schema", "empty"],
)
def test_an_invalid_policy_is_refused_not_read_around(
    mine: Upstreamed, scripted: ScriptedServer, answer: dict[str, Any], reason: str
) -> None:
    mine.reads(scripted.url)
    _answers(scripted, _served(ALLOWS))
    assert mine.propose().exit_code == 0
    assert mine.cache.exists()
    _answers(scripted, answer)
    mine.refused(mine.propose(), reason, "org: the sharing policy on this side is not valid")
    assert not mine.cache.exists()


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (_served(ALLOWS, padding="x" * MAX_POLICY_BYTES), "more than 256,000 bytes"),
        ({"note": SENTINEL}, "was not a mcp_context/v2 response"),
        (_served(ALLOWS, problem=SENTINEL), "was not a mcp_context/v2 response"),
        (
            GetSharingPolicyResponse().model_dump()
            | {"error": {"code": "internal", "message": SENTINEL}},
            "could not give its sharing policy (internal)",
        ),
    ],
    ids=["too-large", "not-the-contract", "unknown-problem", "server-error"],
)
def test_a_reply_that_is_no_answer_does_not_fall_back_on_the_copy(
    mine: Upstreamed, scripted: ScriptedServer, answer: dict[str, Any], reason: str
) -> None:
    mine.reads(scripted.url)
    _answers(scripted, _served(ALLOWS))
    assert mine.propose().exit_code == 0
    _answers(scripted, answer)
    mine.refused(mine.propose(), reason, "org: the sharing policy on this side could not be read")


def test_a_refused_token_does_not_fall_back_on_the_copy(
    mine: Upstreamed, scripted: ScriptedServer
) -> None:
    """The group said no, which is not the same as saying nothing."""
    mine.reads(scripted.url)
    _answers(scripted, _served(ALLOWS))
    assert mine.propose().exit_code == 0

    def refuse(handler: Any) -> bool:
        send_body(handler, 401, SENTINEL.encode())
        return True

    scripted.on_request = refuse
    mine.refused(mine.propose(), "refused your token")


def test_a_caller_who_may_read_nothing_is_not_shown_the_policy(mine: Upstreamed) -> None:
    with group_server(json_response=True, org_policy=ALLOWS, subject="mallory") as (url, _):
        mine.reads(url)
        mine.refused(mine.propose(), "access to none of its context models")


def test_a_missing_extra_says_what_to_install(
    mine: Upstreamed, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(self: HttpGroupContext) -> None:
        raise OptionalDependencyError("Install it with: pip install 'stel[mcp]'")

    monkeypatch.setattr(HttpGroupContext, "get_sharing_policy", missing)
    mine.reads("https://context.example.com/mcp")
    mine.refused(mine.propose(), "pip install 'stel[mcp]'")


def test_a_broken_profile_is_a_configuration_error(mine: Upstreamed) -> None:
    mine.reads("http://context.example.com/mcp")
    result = mine.propose()
    assert result.exit_code == 2
    assert "url must be https" in result.output


def test_no_copy_is_kept_through_a_link(
    mine: Upstreamed, scripted: ScriptedServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`.stel` could be made to point elsewhere. The share itself still works."""
    monkeypatch.setattr(org_policy, "is_link", lambda path: path.name == ".stel")
    mine.reads(scripted.url)
    _answers(scripted, _served(ALLOWS))
    assert mine.propose().exit_code == 0
    assert not mine.cache.exists()
