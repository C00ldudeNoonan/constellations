"""Sharing rules that match on a session's repositories and workflows (issue
#1137, ADR-0107): the policy file, the decision, and where the facts come from.

Each guarantee here was watched to fail with its rule taken out.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from stel.config.sharing import (
    PolicyLayer,
    SharingPolicy,
    SharingPolicyError,
    parse_sharing_policy,
)
from stel.sharing.evaluate import PersonPolicyNotHeld, ShareFacts, ShareVerdict, evaluate_share
from stel.sharing.session_facts import MAX_FACTS, session_facts
from tests.support_share_sessions import AGENT, document

PLATFORM, BILLING = "github.com/acme/platform", "github.com/acme/billing"
SESSIONS = {"kind": ["session"]}


def _policy(*rules: dict[str, Any], layer: PolicyLayer = "org") -> SharingPolicy:
    content = {
        "version": "sharing_policy/v1",
        "rules": [
            {"id": f"r{number}", "direction": "out", **rule} for number, rule in enumerate(rules)
        ],
    }
    return parse_sharing_policy(json.dumps(content), layer=layer, origin=Path("sharing.yml"))


def _rule(action: str, **match: list[str]) -> dict[str, Any]:
    groups = {"access_groups": ["eng"]} if action == "allow" else {}
    return {"action": action, "match": {**SESSIONS, **match}, **groups}


ALLOW_ALL = _rule("allow")


def _facts(**changes: Any) -> ShareFacts:
    facts: dict[str, Any] = {
        "kind": "session", "content": "findings", "session_id": "s-1", "session_group_id": None,
        "repositories": (PLATFORM,), "workflows": ("release",), "explicit_consent": True,
        "is_public": False, "access_groups": ("eng",), "sources": (), **changes,
    }
    return ShareFacts(**facts)


def _at_the_group(facts: ShareFacts, *rules: dict[str, Any]) -> ShareVerdict:
    return evaluate_share(facts, person=PersonPolicyNotHeld(), org=_policy(*rules))


# --- each action, and strictest wins ---------------------------------------------


@pytest.mark.parametrize("match", [{"repo": [PLATFORM]}, {"workflow": ["release"]}])
def test_each_action_applies_to_the_session_it_names(match: dict[str, list[str]]) -> None:
    allowed = _at_the_group(_facts(), _rule("allow", **match))
    assert (allowed.decision, allowed.org.allowed_by) == ("allow", ("org:r0",))
    assert _at_the_group(_facts(), ALLOW_ALL, _rule("hold", **match)).decision == "hold"
    assert _at_the_group(_facts(), ALLOW_ALL, _rule("deny", **match)).decision == "deny"

    # A session known to be another's is not touched by any of the three.
    other = _facts(repositories=(BILLING,), workflows=("triage",))
    assert _at_the_group(other, _rule("allow", **match)).refusals[0].code == "no_permission"
    for action in ("hold", "deny"):
        assert _at_the_group(other, ALLOW_ALL, _rule(action, **match)).decision == "allow"


def test_a_matching_rule_adds_its_redaction_and_its_notice() -> None:
    settings = {"redact": ["PERSON"], "notify": ["admin"]}
    rule = {**_rule("hold", repo=[PLATFORM]), **settings}
    verdict = _at_the_group(_facts(), ALLOW_ALL, rule)
    assert (verdict.redact, verdict.notify) == (("PERSON",), ("admin",))
    verdict = _at_the_group(_facts(repositories=(BILLING,)), ALLOW_ALL, rule)
    assert (verdict.redact, verdict.notify) == ((), ())


@pytest.mark.parametrize("action", ["redact", "notify"])
def test_redact_and_notify_are_settings_and_not_actions(action: str) -> None:
    with pytest.raises(SharingPolicyError, match=r"rules\.0\.action"):
        _policy({"action": action, "match": {"repo": [PLATFORM]}})


def test_either_side_can_only_tighten() -> None:
    release = {"workflow": ["release"]}
    for person, org, decision in (
        ("deny", "allow", "deny"),
        ("allow", "deny", "deny"),
        ("hold", "allow", "hold"),
        ("allow", "hold", "hold"),
        ("hold", "deny", "deny"),
    ):
        own = _rule(person, **release)
        own.pop("access_groups", None)
        verdict = evaluate_share(
            _facts(),
            person=_policy(own, layer="person"),
            org=_policy(ALLOW_ALL, _rule(org, **release)),
        )
        assert verdict.decision == decision, (person, org)


def test_fields_combine_with_and() -> None:
    rule = _rule("deny", repo=[PLATFORM], workflow=["release"])
    assert _at_the_group(_facts(), ALLOW_ALL, rule).decision == "deny"
    assert _at_the_group(_facts(workflows=("x",)), ALLOW_ALL, rule).decision == "allow"
    # Known to be another repository, so what it ran does not matter.
    unknown = _facts(repositories=(BILLING,), workflows=None)
    assert _at_the_group(unknown, ALLOW_ALL, rule).decision == "allow"


# --- several facts in one session --------------------------------------------------


def test_a_deny_needs_one_of_a_sessions_values_and_an_allow_needs_all() -> None:
    """What was done in the other repository is in the share too."""
    both = _facts(repositories=(BILLING, PLATFORM), workflows=("release", "triage"))
    for match in ({"repo": [PLATFORM]}, {"workflow": ["release"]}):
        assert _at_the_group(both, ALLOW_ALL, _rule("deny", **match)).decision == "deny"
        assert _at_the_group(both, ALLOW_ALL, _rule("hold", **match)).decision == "hold"
        partly = _at_the_group(both, _rule("allow", **match))
        assert [refusal.code for refusal in partly.refusals] == ["no_permission"]
        assert "not every" in partly.rules[0].message
    # Two rules that each name one of them do not add up to one that names both.
    halves = (_rule("allow", repo=[PLATFORM]), _rule("allow", repo=[BILLING]))
    assert _at_the_group(both, *halves).decision == "deny"
    whole = _rule("allow", repo=[BILLING, PLATFORM], workflow=["release", "triage"])
    assert _at_the_group(both, whole).decision == "allow"


def test_an_allow_that_names_part_of_a_session_still_limits_its_audience() -> None:
    both = _facts(repositories=(BILLING, PLATFORM), access_groups=("eng", "sales"))
    wide = {**ALLOW_ALL, "access_groups": ["eng", "sales"]}
    codes = [r.code for r in _at_the_group(both, wide, _rule("allow", repo=[BILLING])).refusals]
    assert codes == ["audience_exceeds_org"]


# --- a fact that is missing ----------------------------------------------------------


@pytest.mark.parametrize(
    ("match", "missing"),
    [
        ({"repo": [PLATFORM]}, {"repositories": None}),
        ({"workflow": ["release"]}, {"workflows": None}),
    ],
)
def test_a_missing_fact_goes_the_strict_way(
    match: dict[str, list[str]], missing: dict[str, None]
) -> None:
    facts = _facts(**missing)
    denied = _at_the_group(facts, ALLOW_ALL, _rule("deny", **match))
    assert denied.refusals[0].refs == ("org:r1",)
    assert "cannot be checked" in denied.rules[1].message
    assert _at_the_group(facts, ALLOW_ALL, _rule("hold", **match)).decision == "hold"
    allowed = _at_the_group(facts, _rule("allow", **match))
    assert [refusal.code for refusal in allowed.refusals] == ["no_permission"]
    assert allowed.rules[0].message.startswith("permits nothing")


def test_a_session_that_ran_nothing_is_known_and_satisfies_no_allow() -> None:
    nothing = _facts(workflows=())
    assert _at_the_group(nothing, ALLOW_ALL, _rule("deny", workflow=["*"])).decision == "allow"
    assert _at_the_group(nothing, _rule("allow", workflow=["*"])).decision == "deny"
    # No repository is never an answer: a session worked somewhere.
    with pytest.raises(ValidationError):
        _facts(repositories=())


def test_a_note_has_neither_so_a_deny_without_kind_covers_it() -> None:
    note = _facts(kind="document", content=None, session_id=None, repositories=None, workflows=None)
    allow = {"action": "allow", "match": {"kind": ["document"]}, "access_groups": ["eng"]}
    deny = {"action": "deny", "match": {"repo": [PLATFORM]}}
    assert _at_the_group(note, allow, deny).decision == "deny"
    assert _at_the_group(note, allow, _rule("deny", repo=[PLATFORM])).decision == "allow"
    with pytest.raises(ValidationError):
        _facts(kind="document", content=None, session_id=None, workflows=None)


# --- how a value matches ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("pattern", "identity", "matches"),
    [
        ("GitHub.com/Acme/Platform", PLATFORM, True),
        (PLATFORM, "github.com/acme/platform-tools", False),
        ("github.com/acme/*", PLATFORM, True),
        ("github.com/acme/*", "github.com/acme-labs/platform", False),
        ("gitlab.com/acme/*", "gitlab.com/acme/data/etl", True),
        ("github.com/*", "gitlab.com/acme/platform", False),
        # An SSH alias can stand for any server, so only the path can clear it.
        (PLATFORM, "github-work/acme/platform", True),
        (PLATFORM, "github-work/me/dotfiles", False),
        ("github-work/acme/platform", PLATFORM, True),
    ],
)
def test_a_deny_on_a_repository(pattern: str, identity: str, matches: bool) -> None:
    verdict = _at_the_group(
        _facts(repositories=(identity,)), ALLOW_ALL, _rule("deny", repo=[pattern])
    )
    assert verdict.decision == ("deny" if matches else "allow")


def test_an_ssh_alias_does_not_satisfy_an_allow() -> None:
    aliased = _facts(repositories=("github-work/acme/platform",))
    assert _at_the_group(aliased, _rule("allow", repo=[PLATFORM])).decision == "deny"
    named = _rule("allow", repo=["github-work/acme/platform"])
    assert _at_the_group(aliased, named).decision == "allow"


@pytest.mark.parametrize(
    ("pattern", "name", "matches"),
    [
        ("Release", "release", True),
        ("release", "RELEASE", True),
        ("release", "release-notes", False),
        ("release*", "release-notes", True),
        ("acme:*", "acme:release", True),
        ("release", "acme:release", False),
        ("*", "anything", True),
    ],
)
def test_a_deny_on_a_workflow(pattern: str, name: str, matches: bool) -> None:
    verdict = _at_the_group(
        _facts(workflows=(name,)), ALLOW_ALL, _rule("deny", workflow=[pattern])
    )
    assert verdict.decision == ("deny" if matches else "allow")


@pytest.mark.parametrize(
    "value",
    [
        "C:\\work\\platform", "C:/work/platform", "\\\\server\\share\\platform",
        "github.com\\acme\\platform", "/home/ana/platform", "./platform",
        "https://github.com/acme/platform", "git@github.com:acme/platform",
        "github.com/acme/platform.git", "github.com/acme/platform/", "acme/platform",
        "acme/*", "platform", "github.com", "github.com*", "*", "*/acme/platform",
        "github.com/*/platform", "github.com/acme/plat?", "github.com/[a]/platform", "",
        # KELVIN SIGN, which `lower()` turns into a plain `k`.
        "github.com/acme/\u212aube",
    ],
)
def test_a_repository_that_no_session_could_have_is_refused(value: str) -> None:
    """A `deny` that can match nothing looks like one that works."""
    with pytest.raises(SharingPolicyError) as caught:
        _policy(_rule("deny", repo=[value]))
    assert "name a repository as `host/owner/name`" in str(caught.value)
    assert not value or value not in str(caught.value).split("name a repository")[0]


@pytest.mark.parametrize("value", ["/release", "a b", "re*se", "**", "C:\\x", "", "release/x"])
def test_a_workflow_that_no_session_could_have_is_refused(value: str) -> None:
    with pytest.raises(SharingPolicyError, match="name a workflow as a transcript does"):
        _policy(_rule("deny", workflow=[value]))


def test_a_project_folder_is_refused_with_what_to_use() -> None:
    with pytest.raises(SharingPolicyError, match=r"does not match on `project`.*Use `repo`"):
        _policy(_rule("deny", project=["C:\\work\\platform"]))


def test_how_a_value_is_written_does_not_change_the_policy_version() -> None:
    written = _policy(_rule("deny", repo=[BILLING, PLATFORM.upper()], workflow=["Release"]))
    plain = _policy(_rule("deny", repo=[PLATFORM, BILLING], workflow=["release"]))
    assert written.policy_version == plain.policy_version
    assert plain.policy_version != _policy(_rule("deny", repo=[PLATFORM])).policy_version


# --- where the facts come from -----------------------------------------------------------


def _repository(identity: str | None = PLATFORM, status: str = "known") -> dict[str, Any]:
    return {"identity": identity, "status": status, "source": "checkout"}


def _ran(*names: str | None) -> list[dict[str, Any]]:
    return [{"kind": "slash_command", "name": name, "exchange_ordinal": 0} for name in names]


def test_the_facts_are_the_whole_sessions_with_its_subagents() -> None:
    facts = session_facts(
        [
            document(repository=_repository(), workflows=_ran("Release", "clear")),
            document(AGENT, repository=_repository(BILLING), workflows=_ran("release")),
        ]
    )
    assert facts.repositories == (BILLING, PLATFORM)
    assert facts.workflows == ("clear", "release")
    assert (facts.repository_gap, facts.workflow_gap) == (None, None)


@pytest.mark.parametrize(
    ("fields", "gap"),
    [
        # A document older than v1.3 records neither.
        ({}, "before `transcript/v1.3`"),
        (
            {"repository": _repository(None, "missing_directory"), "workflows": _ran(None)},
            "gone when the transcript was converted",
        ),
        (
            {"repository": _repository(None, "several_repositories"), "workflows": _ran(None)},
            "not all in one repository",
        ),
    ],
)
def test_one_document_with_a_gap_leaves_the_whole_fact_unknown(
    fields: dict[str, Any], gap: str
) -> None:
    """Even a subagent's: a shorter list would get past a `deny`."""
    session = document(repository=_repository(), workflows=_ran("release"))
    facts = session_facts([session, document(AGENT, **fields)])
    assert (facts.repositories, facts.workflows) == (None, None)
    assert facts.repository_gap is not None and gap in facts.repository_gap
    assert facts.workflow_gap is not None


def test_more_facts_than_a_file_carries_are_not_cut_short() -> None:
    names = [f"w{number}" for number in range(MAX_FACTS + 1)]
    facts = session_facts([document(repository=_repository(), workflows=_ran(*names))])
    assert facts.workflows is None and facts.repositories == (PLATFORM,)
