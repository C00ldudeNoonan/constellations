"""Whether a share is allowed (issue #1057, ADR-0083 and ADR-0087)."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from stel.config.sharing import PolicyLayer, PolicyProblem, SharingPolicy, parse_sharing_policy
from stel.sharing.evaluate import (
    PersonPolicyNotHeld,
    PolicyUnavailable,
    ResolvedSource,
    ShareFacts,
    ShareVerdict,
    UnresolvedSource,
    evaluate_share,
)

GROUPS = ["eng", "platform"]


def _load(layer: PolicyLayer, *rules: dict[str, Any]) -> SharingPolicy:
    document = {
        "version": "sharing_policy/v1",
        "rules": [
            {"id": f"r{index}", "direction": "out", **rule} for index, rule in enumerate(rules)
        ],
    }
    return parse_sharing_policy(json.dumps(document), layer=layer, origin=Path("sharing.yml"))


def _person(*rules: dict[str, Any]) -> SharingPolicy:
    return _load("person", *rules)


def _org(*rules: dict[str, Any]) -> SharingPolicy:
    return _load("org", *rules)


ALLOW: dict[str, Any] = {"action": "allow"}
ORG_ALLOW: dict[str, Any] = {"action": "allow", "access_groups": GROUPS}
BOTH_KINDS = {"kind": ["session", "document"]}


def _session(**changes: Any) -> ShareFacts:
    facts: dict[str, Any] = {
        "kind": "session",
        "content": "findings",
        "session_id": "s-1",
        "session_group_id": None,
        "repositories": None,
        "workflows": None,
        "explicit_consent": False,
        "is_public": False,
        "access_groups": ("eng",),
        "sources": (),
    }
    return ShareFacts(**{**facts, **changes})


def _document(**changes: Any) -> ShareFacts:
    facts: dict[str, Any] = {
        "kind": "document", "content": None, "session_id": None, "sources": None
    }
    return _session(**{**facts, **changes})


def _codes(verdict: ShareVerdict) -> list[str]:
    assert (verdict.decision == "deny") == bool(verdict.refusals)
    return [refusal.code for refusal in verdict.refusals]


# --- two keys ----------------------------------------------------------------


def test_both_sides_must_permit() -> None:
    allowed = evaluate_share(_session(), person=_person(ALLOW), org=_org(ORG_ALLOW))
    assert (allowed.decision, _codes(allowed)) == ("allow", [])
    assert allowed.person.policy_refs == ("person:r0",)
    assert allowed.org.policy_refs == ("org:r0",)
    assert allowed.org.policy_version == _org(ORG_ALLOW).policy_version

    no_org = evaluate_share(_session(), person=_person(ALLOW), org=_org())
    assert _codes(no_org) == ["no_permission"]
    no_person = evaluate_share(_session(), person=_person(), org=_org(ORG_ALLOW))
    assert _codes(no_person) == ["no_consent"]
    neither = evaluate_share(_session(), person=_person(), org=_org())
    assert _codes(neither) == ["no_consent", "no_permission"]


def test_a_hold_is_not_permission() -> None:
    hold = {"action": "hold"}
    verdict = evaluate_share(_session(), person=_person(hold), org=_org(hold))
    assert _codes(verdict) == ["no_consent", "no_permission"]


def test_explicit_consent_is_the_persons_key_only() -> None:
    facts = _session(explicit_consent=True)
    verdict = evaluate_share(facts, person=_person(), org=_org(ORG_ALLOW))
    assert (verdict.decision, verdict.person.outcome) == ("allow", "allow")
    assert verdict.person.policy_refs == ()
    assert _codes(evaluate_share(facts, person=_person(), org=_org())) == ["no_permission"]


def test_explicit_consent_does_not_get_past_the_persons_own_rules() -> None:
    facts = _session(explicit_consent=True)
    denied = evaluate_share(facts, person=_person({"action": "deny"}), org=_org(ORG_ALLOW))
    assert _codes(denied) == ["denied_by_rule"]
    assert denied.refusals[0].refs == ("person:r0",)
    held = evaluate_share(facts, person=_person({"action": "hold"}), org=_org(ORG_ALLOW))
    assert held.decision == "hold"


# --- strictest wins ----------------------------------------------------------


@pytest.mark.parametrize("layer", ["person", "org"])
@pytest.mark.parametrize(
    ("actions", "decision"),
    [(("allow", "hold", "deny"), "deny"), (("allow", "hold", "hold"), "hold")],
)
def test_the_strictest_rule_wins_in_any_order(
    layer: PolicyLayer, actions: tuple[str, ...], decision: str
) -> None:
    rules = [
        {
            "id": f"{action}-{n}",
            "action": action,
            "redact": [f"TYPE_{n}"],
            **({"access_groups": GROUPS} if layer == "org" and action == "allow" else {}),
        }
        for n, action in enumerate(actions)
    ]
    verdicts = []
    for order in itertools.permutations(rules):
        policy = _load(layer, *order)
        verdicts.append(
            evaluate_share(
                _session(),
                person=policy if layer == "person" else _person(ALLOW),
                org=policy if layer == "org" else _org(ORG_ALLOW),
            )
        )
    assert verdicts[0].decision == decision
    assert verdicts[0].redact == ("TYPE_0", "TYPE_1", "TYPE_2")
    assert all(verdict == verdicts[0] for verdict in verdicts)


def test_redactions_and_notices_combine_across_sides() -> None:
    verdict = evaluate_share(
        _session(),
        person=_person({**ALLOW, "redact": ["PERSON"], "notify": ["person"]}),
        org=_org(
            {**ORG_ALLOW, "redact": ["US_SSN", "PERSON"], "notify": ["admin"]},
            {"action": "deny", "match": {"session": ["other"]}, "redact": ["LOCATION"]},
        ),
    )
    assert verdict.decision == "allow"
    assert verdict.redact == ("PERSON", "US_SSN")
    assert verdict.notify == ("admin", "person")


# --- matching: known, unknown and the two kinds ------------------------------

S1 = {"session": ["s-1"]}
UNKNOWN_KIND = {"kind": None, "content": None}


@pytest.mark.parametrize(
    ("match", "facts", "allows", "denies"),
    [
        # A rule with no `match`: every session; a document only for a `deny`.
        (None, _session(), True, True),
        (None, _document(), False, True),
        (None, _session(session_id=None), True, True),
        (None, _session(**UNKNOWN_KIND), False, True),
        # `session` alone. A document has none, so it is unknown.
        (S1, _session(), True, True),
        (S1, _session(session_id="s-2"), False, False),
        (S1, _session(session_id=None), False, True),
        (S1, _document(), False, True),
        (S1, _session(**UNKNOWN_KIND), False, True),
        (S1, _session(session_id="s-2", **UNKNOWN_KIND), False, False),
        # `kind` alone.
        ({"kind": ["session"]}, _session(), True, True),
        ({"kind": ["session"]}, _document(), False, False),
        ({"kind": ["document"]}, _document(), True, True),
        ({"kind": ["document"]}, _session(), False, False),
        ({"kind": ["document"]}, _session(**UNKNOWN_KIND), False, True),
        (BOTH_KINDS, _session(), True, True),
        (BOTH_KINDS, _document(), True, True),
        # Both. A known mismatch settles it, even beside an unknown session.
        ({**S1, "kind": ["session"]}, _session(), True, True),
        ({**S1, "kind": ["session"]}, _session(session_id=None), False, True),
        ({**S1, "kind": ["session"]}, _document(), False, False),
        ({**S1, "kind": ["document"]}, _document(), False, True),
        ({**S1, "kind": ["document"]}, _session(), False, False),
        ({**S1, **BOTH_KINDS}, _document(), False, True),
    ],
)
def test_what_a_rule_applies_to(
    match: dict[str, Any] | None, facts: ShareFacts, allows: bool, denies: bool
) -> None:
    named = {} if match is None else {"match": match}
    consented = facts.model_copy(update={"explicit_consent": True})

    allow = evaluate_share(consented, person=_person(), org=_org({**ORG_ALLOW, **named}))
    assert (allow.org.outcome == "allow") is allows

    for action, outcome in (("deny", "deny"), ("hold", "hold")):
        permits_all = {"action": "allow", "match": BOTH_KINDS}
        restricted = evaluate_share(
            consented,
            person=_person(permits_all, {"action": action, **named}),
            org=_org(ORG_ALLOW),
        )
        assert (restricted.person.outcome == outcome) is denies


def test_a_policy_written_for_sessions_permits_no_document() -> None:
    facts = _document(explicit_consent=True)
    verdict = evaluate_share(facts, person=_person(ALLOW), org=_org(ORG_ALLOW))
    assert _codes(verdict) == ["no_permission"]

    documents = _org({**ORG_ALLOW, "match": {"kind": ["document"]}})
    permitted = evaluate_share(facts, person=_person(), org=documents)
    assert permitted.decision == "allow"
    assert permitted.sources_recorded is False


def test_denying_a_codex_session_covers_its_threads_and_allowing_it_does_not() -> None:
    """A subagent's thread has its own `session_id` and the session's group id."""
    thread = _session(session_id="s-9", session_group_id="s-1")
    denied = evaluate_share(
        thread, person=_person(ALLOW, {"action": "deny", "match": S1}), org=_org(ORG_ALLOW)
    )
    assert _codes(denied) == ["denied_by_rule"]
    allowed = evaluate_share(
        thread, person=_person({"action": "allow", "match": S1}), org=_org(ORG_ALLOW)
    )
    assert _codes(allowed) == ["no_consent"]


@pytest.mark.parametrize(
    ("permitted", "shared", "allowed"),
    [
        (None, "findings", True),
        (None, "transcript", False),
        ("findings", "transcript", False),
        ("transcript", "transcript", True),
        ("transcript", "findings", True),
        ("transcript", None, False),
    ],
)
def test_a_transcript_needs_a_rule_that_says_so(
    permitted: str | None, shared: str | None, allowed: bool
) -> None:
    content = {} if permitted is None else {"content": permitted}
    verdict = evaluate_share(
        _session(content=shared),
        person=_person({**ALLOW, **content}),
        org=_org({**ORG_ALLOW, "content": "transcript"}),
    )
    assert (verdict.person.outcome == "allow") is allowed
    assert (verdict.decision == "allow") is allowed


# --- a policy that cannot be used --------------------------------------------


@pytest.mark.parametrize("problem", ["missing", "invalid", "stale", "unreadable"])
def test_an_unusable_policy_on_either_side_shares_nothing(problem: PolicyProblem) -> None:
    facts = _session(explicit_consent=True)
    unavailable = PolicyUnavailable(problem)

    no_org = evaluate_share(facts, person=_person(ALLOW), org=unavailable)
    assert _codes(no_org) == [f"policy_{problem}"]
    assert (no_org.refusals[0].layer, no_org.org.outcome) == ("org", "unknown")
    assert no_org.refusals[0].message

    # Consent included: with no readable policy, a `deny` could be in it.
    no_person = evaluate_share(facts, person=unavailable, org=_org(ORG_ALLOW))
    assert _codes(no_person) == [f"policy_{problem}"]
    assert no_person.refusals[0].layer == "person"


def test_the_groups_side_checks_its_own_key_and_claims_nothing_about_the_other() -> None:
    held = PersonPolicyNotHeld()
    verdict = evaluate_share(_session(), person=held, org=_org(ORG_ALLOW))
    assert (verdict.decision, verdict.person.outcome) == ("allow", "not_checked")
    consented = _session(explicit_consent=True)
    assert _codes(evaluate_share(consented, person=held, org=_org())) == ["no_permission"]
    missing = PolicyUnavailable("missing")
    assert _codes(evaluate_share(consented, person=held, org=missing)) == ["policy_missing"]


def test_swapped_policies_are_an_error() -> None:
    with pytest.raises(ValueError, match="loaded as the org layer"):
        evaluate_share(_session(), person=_org(ORG_ALLOW), org=_org(ORG_ALLOW))
    with pytest.raises(ValueError, match="loaded as the person layer"):
        evaluate_share(_session(), person=_person(ALLOW), org=_person(ALLOW))


# --- audience ----------------------------------------------------------------


def _audience(facts: ShareFacts, *org_rules: dict[str, Any]) -> list[str]:
    return _codes(
        evaluate_share(facts, person=_person(ALLOW), org=_org(*(org_rules or (ORG_ALLOW,))))
    )


def _source(context_id: str, *groups: str, **changes: Any) -> ResolvedSource:
    facts: dict[str, Any] = {"is_public": False, "restricted_beyond_groups": False}
    return ResolvedSource(context_id=context_id, access_groups=groups, **{**facts, **changes})


def test_an_audience_must_exist_and_never_be_public() -> None:
    assert _audience(_session(access_groups=())) == ["audience_empty"]
    assert _audience(_session(is_public=True)) == ["audience_public"]


def test_an_audience_wider_than_the_org_rule_is_refused_not_trimmed() -> None:
    assert _audience(_session(access_groups=("eng", "platform"))) == []
    assert _audience(_session(access_groups=("eng", "sales"))) == ["audience_exceeds_org"]
    assert _audience(_session(access_groups=("ENG",))) == ["audience_exceeds_org"]


def test_every_applicable_org_rule_limits_the_audience() -> None:
    """Neither the union, which no rule permits, nor the widest rule, which
    would make a narrower one for this session worthless."""
    eng = {"action": "allow", "access_groups": ["eng"]}
    sales = {"action": "allow", "access_groups": ["sales"]}
    both = _session(access_groups=("eng", "sales"))
    assert _audience(both, eng, sales) == ["audience_exceeds_org"]

    narrower = {**eng, "match": S1}
    platform = _session(access_groups=("platform",))
    assert _audience(platform, ORG_ALLOW, narrower) == ["audience_exceeds_org"]
    unrelated = {**eng, "match": {"session": ["s-2"]}}
    assert _audience(platform, ORG_ALLOW, unrelated) == []


def test_an_undecided_allow_keeps_its_limits() -> None:
    """The session might be the one the narrower rule names."""
    narrower = {"action": "allow", "access_groups": ["eng"], "match": S1, "redact": ["PERSON"]}
    facts = _session(session_id=None, access_groups=("platform",))
    verdict = evaluate_share(facts, person=_person(ALLOW), org=_org(ORG_ALLOW, narrower))
    assert _codes(verdict) == ["audience_exceeds_org"]
    assert verdict.redact == ("PERSON",)
    assert verdict.org.policy_refs == ("org:r0",)


def test_every_reader_of_a_share_must_be_able_to_read_each_source() -> None:
    wide = _source("c-wide", "eng", "platform")
    narrow = _source("c-narrow", "eng")
    assert _audience(_session(sources=(wide, narrow))) == []

    facts = _session(access_groups=("eng", "platform"), sources=(wide, narrow))
    verdict = evaluate_share(facts, person=_person(ALLOW), org=_org(ORG_ALLOW))
    assert _codes(verdict) == ["audience_exceeds_source"]
    assert verdict.refusals[0].refs == ("c-narrow",)


def test_a_public_source_limits_nothing() -> None:
    public = _source("c-1", is_public=True, restricted_beyond_groups=True)
    assert _audience(_session(sources=(public, _source("c-2", "eng")))) == []


def test_sources_that_leave_no_legal_audience_say_so() -> None:
    pair = (_source("c-1", "eng"), _source("c-2", "platform"))
    assert _audience(_session(sources=pair)) == ["sources_share_no_group"]
    # Restricted by something else entirely, with no groups of its own.
    assert _audience(_session(sources=(_source("c-1"),))) == ["sources_share_no_group"]


def test_a_source_groups_alone_do_not_govern_is_refused() -> None:
    """A tenant's row carries groups too. Another tenant's member of the same
    group cannot read it, and could read the share."""
    tenant = _source("c-1", "eng", restricted_beyond_groups=True)
    assert _audience(_session(sources=(tenant,))) == ["source_restricted_beyond_groups"]


def test_an_unresolvable_source_refuses_the_share() -> None:
    gone = UnresolvedSource(context_id="c-gone")
    facts = _session(sources=(_source("c-1", "eng"), gone))
    verdict = evaluate_share(facts, person=_person(ALLOW), org=_org(ORG_ALLOW))
    assert _codes(verdict) == ["source_unresolved"]
    assert verdict.refusals[0].refs == ("c-gone",)


def test_unrecorded_sources_refuse_a_session_and_are_reported_for_a_document() -> None:
    assert _audience(_session(sources=None)) == ["sources_not_recorded"]
    documents = {**ORG_ALLOW, "match": {"kind": ["document"]}}
    org = _org(documents)
    person = _person({"action": "allow", "match": {"kind": ["document"]}})
    for sources, recorded in ((None, False), ((), False), ((_source("c-1", "eng"),), True)):
        verdict = evaluate_share(_document(sources=sources), person=person, org=org)
        assert (verdict.decision, verdict.sources_recorded) == ("allow", recorded)
    declared = _document(sources=(_source("c-1", "platform"),))
    assert _codes(evaluate_share(declared, person=person, org=org)) == ["audience_exceeds_source"]


def test_every_reason_is_reported() -> None:
    facts = _session(is_public=True, access_groups=("sales",), sources=(_source("c-1", "eng"),))
    verdict = evaluate_share(
        facts, person=_person({"action": "deny"}), org=_org(ORG_ALLOW, {"action": "deny"})
    )
    assert _codes(verdict) == [
        "denied_by_rule",
        "denied_by_rule",
        "audience_public",
        "audience_exceeds_org",
        "audience_exceeds_source",
    ]


# --- the facts ---------------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [{"content": "findings"}, {"session_id": "s-1"}, {"session_group_id": "s-1"}],
)
def test_a_document_cannot_claim_a_session(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="a document has no session"):
        _document(**changes)


def test_facts_are_strict_and_have_no_defaults() -> None:
    # A bare string would otherwise be read as a group per letter.
    with pytest.raises(ValidationError):
        _session(access_groups="eng")
    with pytest.raises(ValidationError) as caught:
        _session(explicit_consent="falcon-acquisition")
    assert "falcon-acquisition" not in str(caught.value)
    with pytest.raises(ValidationError) as caught:
        ShareFacts.model_validate({})
    assert caught.value.error_count() == len(ShareFacts.model_fields)
