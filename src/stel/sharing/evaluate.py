"""Whether one share may leave a personal store (issue #1057, ADR-0083 and
ADR-0087).

`evaluate_share` is the only place this is decided. The dry run, the send and
the group's arrival check are to call it, so they cannot drift. It is pure: no
file, clock, network or warehouse. A caller that cannot load a policy, or whose
copy is too old, passes `PolicyUnavailable` and gets a refusal.

Three rules hold throughout:

- Neither side permits anything by default. A share needs an `allow` from the
  org and one from the person, or the person's explicit consent.
- The strictest applicable rule wins, wherever it sits in the file.
- A missing fact never loosens the result. A `deny` or `hold` it leaves
  undecided applies, an `allow` permits nothing, and the limits that `allow`
  carries (its audience and redactions) are kept.

A session can have worked in several repositories and run several workflows
(ADR-0107). A `deny` or `hold` applies when it names any of them. An `allow`
permits only when it names all of them: the rest of the session is in the
share too, and nothing allowed it.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from ..config.sharing import (
    DEFAULT_CONTENT,
    AccessGroup,
    MatchField,
    NoticeRecipient,
    PolicyLayer,
    PolicyProblem,
    SessionContent,
    SessionId,
    ShareKind,
    SharingPolicy,
    SharingRule,
)
from ..transcripts.contract import REPOSITORY_IDENTITY_PATTERN, WORKFLOW_NAME_PATTERN

RepositoryIdentity = Annotated[str, StringConstraints(pattern=REPOSITORY_IDENTITY_PATTERN)]
WorkflowName = Annotated[str, StringConstraints(pattern=WORKFLOW_NAME_PATTERN)]

Decision = Literal["allow", "hold", "deny"]
# `no_allow`: nothing refused it, and nothing permitted it either.
# `unknown`: there was no usable policy to ask.
# `not_checked`: the person's side, evaluated where their policy is not held.
LayerOutcome = Literal["allow", "hold", "deny", "no_allow", "unknown", "not_checked"]

RefusalCode = Literal[
    "policy_missing",
    "policy_invalid",
    "policy_stale",
    "policy_unreadable",
    "denied_by_rule",
    "no_consent",
    "no_permission",
    "audience_public",
    "audience_empty",
    "audience_exceeds_org",
    "audience_exceeds_source",
    "sources_not_recorded",
    "source_unresolved",
    "source_restricted_beyond_groups",
    "sources_share_no_group",
]

_MESSAGES: dict[RefusalCode, str] = {
    "policy_missing": "there is no sharing policy on this side",
    "policy_invalid": "the sharing policy on this side is not valid",
    "policy_stale": "the copy of the sharing policy on this side is too old",
    "policy_unreadable": "the sharing policy on this side could not be read",
    "denied_by_rule": (
        "a `deny` rule applies; one also applies when a fact it matches on is not "
        "known, as a document's session, repository and workflow never are"
    ),
    "no_consent": "the person has not shared this, and no rule of theirs allows it",
    "no_permission": (
        "no org rule allows this; a document needs one with `kind: [document]`, a "
        "session's findings one with `kind: [session]`, and its transcript one with "
        "`content: transcript`"
    ),
    "audience_public": "a share is never public",
    "audience_empty": "a share needs at least one access group",
    "audience_exceeds_org": "the audience is wider than the org's rules allow",
    "audience_exceeds_source": (
        "the audience includes a group that cannot read a source this share used"
    ),
    "sources_not_recorded": "it is not recorded which group context this session read",
    "source_unresolved": "a source this share used can no longer be found",
    "source_restricted_beyond_groups": (
        "a source this share used is restricted by more than its access groups, which "
        "a share cannot carry"
    ),
    "sources_share_no_group": "no access group can read every source this share used",
}


class _Fact(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, hide_input_in_errors=True
    )


class ResolvedSource(_Fact):
    """A group context record the share used, as the group holds it now."""

    context_id: str
    is_public: bool
    access_groups: tuple[AccessGroup, ...]
    # Whether anything but `access_groups` decides who reads the record: a
    # `tenant_id`, or a policy attribute the group's grants bind. A share
    # carries groups only, so its readers could not be held to the rest.
    restricted_beyond_groups: bool


class UnresolvedSource(_Fact):
    """A context id with no record behind it now, or one whose access is not
    resolved (`authorization_resolved` is not true)."""

    context_id: str


class ShareFacts(_Fact):
    """One proposed share. None means not known, never "does not apply", except
    in `session_group_id`. No field has a default: a caller has to say what it
    does not know."""

    kind: ShareKind | None
    # Which form of a session is shared. Always None for a document.
    content: SessionContent | None
    # Always None for a document, which leaves every `session` rule undecided.
    session_id: SessionId | None
    # `TranscriptDocument.session_group_id`: the id a Codex session's threads
    # share. A `deny` or `hold` that names it covers each of those threads.
    # None is no match, not an unknown: every Claude Code session has None here,
    # so reading it as unknown would let a `deny` on one session refuse them all.
    session_group_id: SessionId | None
    # Every repository the session and its subagents worked in, and every workflow
    # they ran. A list that may be short is None, never the part that is known.
    # No workflows is an answer; no repository is not one. Always None for a
    # document.
    repositories: Annotated[tuple[RepositoryIdentity, ...], Field(min_length=1)] | None
    workflows: tuple[WorkflowName, ...] | None
    # The person shared exactly this: this item, this `content`, this audience.
    # Choosing findings is not consent to the transcript.
    explicit_consent: bool
    is_public: bool
    access_groups: tuple[AccessGroup, ...]
    # Every group context record the share used, an id of unknown scope
    # included. Empty means it used none; None means not recorded.
    sources: tuple[ResolvedSource | UnresolvedSource, ...] | None

    @model_validator(mode="after")
    def _a_document_has_no_session(self) -> Self:
        if self.kind == "document" and (
            self.content is not None
            or self.session_id is not None
            or self.session_group_id is not None
            or self.repositories is not None
            or self.workflows is not None
        ):
            raise ValueError("a document has no session id, content, repository or workflow")
        return self


@dataclass(frozen=True)
class PolicyUnavailable:
    """No usable policy for a side. Shares nothing."""

    problem: PolicyProblem


@dataclass(frozen=True)
class PersonPolicyNotHeld:
    """For the group's side only, which cannot see the person's policy.

    The group checks its own key and leaves the person's to their machine, so
    the verdict says nothing about consent and marks that side `not_checked`.
    Never pass it on the personal side: it is not a way to say the person has
    no policy, which is `PolicyUnavailable("missing")`."""


@dataclass(frozen=True)
class Refusal:
    """One reason a share is refused. `refs` are the policy refs or the source
    context ids it is about."""

    code: RefusalCode
    layer: PolicyLayer | None
    refs: tuple[str, ...]

    @property
    def message(self) -> str:
        return _MESSAGES[self.code]


_FIELD_NAMES: dict[MatchField, str] = {
    "kind": "kind",
    "session": "session",
    "repo": "repository",
    "workflow": "workflow",
}


@dataclass(frozen=True)
class RuleFinding:
    """Why one rule bears on the share: what it matches on, field by field."""

    policy_ref: str
    action: Literal["allow", "hold", "deny"]
    matched: tuple[MatchField, ...]
    # The fact is missing, or does not settle whether the rule matches.
    unchecked: tuple[MatchField, ...]
    # An `allow` that names some of the session's values and not all.
    partly: tuple[MatchField, ...]
    # False for an `allow` of findings when the transcript is what is shared.
    permits_content: bool

    @property
    def message(self) -> str:
        if self.action != "allow":
            if self.unchecked:
                return f"applies, because its {_named(self.unchecked)} cannot be checked"
            return f"applies: {self._what_matched}"
        if self.unchecked:
            return f"permits nothing: its {_named(self.unchecked)} cannot be checked"
        if self.partly:
            return f"permits nothing: not every {_named(self.partly)} of the session is in it"
        if not self.permits_content:
            return "permits findings only"
        return f"permits this: {self._what_matched}"

    @property
    def _what_matched(self) -> str:
        return f"{_named(self.matched)} matched" if self.matched else "it has no `match`"


def _named(fields: tuple[MatchField, ...]) -> str:
    return " and ".join(_FIELD_NAMES[field] for field in fields)


@dataclass(frozen=True)
class LayerVerdict:
    outcome: LayerOutcome
    policy_version: str | None
    # The rules behind `outcome`. Empty for an `allow` that rests on explicit
    # consent alone.
    policy_refs: tuple[str, ...]
    # The `allow` rules that permit the share, also when a `hold` is the
    # outcome. The group records them beside what it lands.
    allowed_by: tuple[str, ...]


@dataclass(frozen=True)
class ShareVerdict:
    """`hold` means every key is present and a `hold` rule applies: it must not
    be sent until the person releases it. The 24-hour wait every share has is
    the caller's, and so is remembering a release."""

    decision: Decision
    person: LayerVerdict
    org: LayerVerdict
    # Every reason, not only the first. Empty unless `decision` is `deny`.
    refusals: tuple[Refusal, ...]
    # Entity types to redact on top of the baseline, which always runs.
    redact: tuple[str, ...]
    notify: tuple[NoticeRecipient, ...]
    # False when a document declares no source: the reviewer has to be told
    # that nothing checked the audience against what its author read.
    sources_recorded: bool
    # Every rule that matches or cannot be checked, the person's first.
    rules: tuple[RuleFinding, ...]


def evaluate_share(
    facts: ShareFacts,
    *,
    person: SharingPolicy | PolicyUnavailable | PersonPolicyNotHeld,
    org: SharingPolicy | PolicyUnavailable,
) -> ShareVerdict:
    """Decide one share from its facts and both policies."""
    _require_layer(person, "person")
    _require_layer(org, "org")

    if isinstance(person, PersonPolicyNotHeld):
        person_side = _Side(LayerVerdict("not_checked", None, (), ()))
    else:
        person_side = _evaluate_side(facts, person, "person", consented=facts.explicit_consent)
    org_side = _evaluate_side(facts, org, "org", consented=False)

    refusals = (
        *person_side.refusals,
        *org_side.refusals,
        *_audience_refusals(facts, org_side.audience_limit),
        *_source_refusals(facts),
    )
    decision: Decision = "allow"
    if refusals:
        decision = "deny"
    elif "hold" in (person_side.verdict.outcome, org_side.verdict.outcome):
        decision = "hold"
    applicable = (*person_side.applicable, *org_side.applicable)
    return ShareVerdict(
        decision=decision,
        person=person_side.verdict,
        org=org_side.verdict,
        refusals=refusals,
        redact=_combined(rule.redact for rule in applicable),
        notify=_combined(rule.notify for rule in applicable),
        sources_recorded=(
            facts.sources is not None if facts.kind == "session" else bool(facts.sources)
        ),
        rules=(*person_side.findings, *org_side.findings),
    )


class _Match(Enum):
    YES = "yes"
    NO = "no"
    # An `allow` that names some of the session's values: it permits nothing.
    PARTLY = "partly"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class _Side:
    verdict: LayerVerdict
    refusals: tuple[Refusal, ...] = ()
    # Rules that match, or that a missing fact leaves undecided.
    applicable: tuple[SharingRule, ...] = ()
    # The groups every applicable `allow` lists. None when no `allow` applies.
    audience_limit: frozenset[str] | None = None
    findings: tuple[RuleFinding, ...] = ()


def _require_layer(
    policy: SharingPolicy | PolicyUnavailable | PersonPolicyNotHeld, layer: PolicyLayer
) -> None:
    # Swapped policies would let one side's rules stand in for the other's.
    if isinstance(policy, SharingPolicy) and policy.layer != layer:
        raise ValueError(f"the {layer} policy was loaded as the {policy.layer} layer")


def _evaluate_side(
    facts: ShareFacts,
    policy: SharingPolicy | PolicyUnavailable,
    layer: PolicyLayer,
    *,
    consented: bool,
) -> _Side:
    if isinstance(policy, PolicyUnavailable):
        code = _UNAVAILABLE_CODES[policy.problem]
        return _Side(LayerVerdict("unknown", None, (), ()), (Refusal(code, layer, ()),))

    fields = [(rule, _match_fields(rule, facts)) for rule in policy.rules]
    matches = [(rule, _combine(found.values())) for rule, found in fields]
    applicable = tuple(rule for rule, match in matches if match is not _Match.NO)

    denies = _refs(policy, (rule for rule in applicable if rule.action == "deny"))
    holds = _refs(policy, (rule for rule in applicable if rule.action == "hold"))
    allows = _refs(
        policy,
        (
            rule
            for rule, match in matches
            if rule.action == "allow" and match is _Match.YES and _permits_content(rule, facts)
        ),
    )

    refusals: tuple[Refusal, ...] = ()
    if denies:
        verdict = LayerVerdict("deny", policy.policy_version, denies, ())
        refusals = (Refusal("denied_by_rule", layer, denies),)
    elif not allows and not consented:
        # Before `hold`: a rule that delays a share does not permit it.
        verdict = LayerVerdict("no_allow", policy.policy_version, (), ())
        code: RefusalCode = "no_consent" if layer == "person" else "no_permission"
        refusals = (Refusal(code, layer, ()),)
    elif holds:
        verdict = LayerVerdict("hold", policy.policy_version, holds, allows)
    else:
        verdict = LayerVerdict("allow", policy.policy_version, allows, allows)
    findings = sorted(
        (
            _finding(policy.policy_ref(rule), rule, found, facts)
            for rule, found in fields
            if _combine(found.values()) is not _Match.NO
        ),
        key=lambda finding: finding.policy_ref,
    )
    return _Side(verdict, refusals, applicable, _audience_limit(applicable), tuple(findings))


_UNAVAILABLE_CODES: dict[PolicyProblem, RefusalCode] = {
    "missing": "policy_missing",
    "invalid": "policy_invalid",
    "stale": "policy_stale",
    "unreadable": "policy_unreadable",
}


def _match_fields(rule: SharingRule, facts: ShareFacts) -> dict[MatchField, _Match]:
    return {
        "kind": _match_kind(rule, facts),
        "session": _match_session(rule, facts),
        "repo": _match_names(rule, rule.repositories, facts.repositories, _match_repository),
        "workflow": _match_names(rule, rule.workflows, facts.workflows, _match_workflow),
    }


def _combine(results: Iterable[_Match]) -> _Match:
    """AND over the fields: one that is known not to match settles it, even
    beside an unknown one. That is what lets `kind: [session]` keep a rule
    about a session away from documents."""
    found = set(results)
    for result in (_Match.NO, _Match.UNKNOWN, _Match.PARTLY):
        if result in found:
            return result
    return _Match.YES


def _finding(
    policy_ref: str, rule: SharingRule, found: Mapping[MatchField, _Match], facts: ShareFacts
) -> RuleFinding:
    def named(result: _Match) -> tuple[MatchField, ...]:
        return tuple(
            field
            for field, match in found.items()
            # A field the rule does not name matches, and is no reason for anything.
            if match is result and (result is not _Match.YES or _names_field(rule, field))
        )

    return RuleFinding(
        policy_ref=policy_ref,
        action=rule.action,
        matched=named(_Match.YES),
        unchecked=named(_Match.UNKNOWN),
        partly=named(_Match.PARTLY),
        permits_content=_permits_content(rule, facts),
    )


def _match_kind(rule: SharingRule, facts: ShareFacts) -> _Match:
    if facts.kind is None:
        return _Match.UNKNOWN
    return _Match.YES if facts.kind in rule.kinds else _Match.NO


def _match_session(rule: SharingRule, facts: ShareFacts) -> _Match:
    if rule.sessions is None:
        return _Match.YES
    if facts.session_id in rule.sessions:
        return _Match.YES
    # Refusing a Codex session refuses its subagent and forked threads.
    # Allowing one does not allow them: they are separate shares.
    if rule.action != "allow" and facts.session_group_id in rule.sessions:
        return _Match.YES
    return _Match.UNKNOWN if facts.session_id is None else _Match.NO


def _names_field(rule: SharingRule, field: MatchField) -> bool:
    return rule.match is not None and getattr(rule.match, field) is not None


def _match_names(
    rule: SharingRule,
    patterns: tuple[str, ...] | None,
    names: tuple[str, ...] | None,
    match_one: Callable[[str, str], _Match],
) -> _Match:
    """One field that a session can have several values of."""
    if patterns is None:
        return _Match.YES
    if names is None:
        return _Match.UNKNOWN
    results = {_any_of(match_one(pattern, name) for pattern in patterns) for name in names}
    if rule.action != "allow":
        return _any_of(results)
    # Not `all()`: a session that ran nothing is not one that ran only this.
    if results == {_Match.YES}:
        return _Match.YES
    if _Match.UNKNOWN in results:
        return _Match.UNKNOWN
    return _Match.PARTLY if _Match.YES in results else _Match.NO


def _any_of(results: Iterable[_Match]) -> _Match:
    found = set(results)
    return next(
        (result for result in (_Match.YES, _Match.UNKNOWN) if result in found), _Match.NO
    )


def _match_repository(pattern: str, identity: str) -> _Match:
    if _covers(pattern, identity):
        return _Match.YES
    pattern_host, _, pattern_path = pattern.partition("/")
    host, _, path = identity.partition("/")
    # `git@github-work:acme/platform` names a `Host` of the person's SSH config,
    # which can stand for any server. Only the path can settle that it differs.
    is_alias = "." not in host or "." not in pattern_host
    return _Match.UNKNOWN if is_alias and _covers(pattern_path, path) else _Match.NO


def _match_workflow(pattern: str, name: str) -> _Match:
    return _Match.YES if _covers(pattern, name.lower()) else _Match.NO


def _covers(pattern: str, value: str) -> bool:
    if pattern.endswith("*"):
        return value.startswith(pattern[:-1])
    return value == pattern


def _permits_content(rule: SharingRule, facts: ShareFacts) -> bool:
    if facts.kind == "document":
        return True
    if facts.content is None:
        return False
    # The findings are distilled from the transcript, so a rule that permits
    # the transcript permits them.
    return facts.content == "findings" or (rule.content or DEFAULT_CONTENT) == "transcript"


def _audience_limit(applicable: tuple[SharingRule, ...]) -> frozenset[str] | None:
    """The groups that every applicable `allow` lists. An intersection: adding
    up several rules would permit an audience that none of them does, and
    picking the widest would make a narrower rule for one session worthless."""
    limits = [frozenset(rule.access_groups or ()) for rule in applicable if rule.action == "allow"]
    return frozenset.intersection(*limits) if limits else None


def _audience_refusals(
    facts: ShareFacts, org_limit: frozenset[str] | None
) -> tuple[Refusal, ...]:
    refusals: list[Refusal] = []
    if facts.is_public:
        refusals.append(Refusal("audience_public", None, ()))
    if not facts.access_groups:
        refusals.append(Refusal("audience_empty", None, ()))
    if org_limit is not None and not org_limit.issuperset(facts.access_groups):
        refusals.append(Refusal("audience_exceeds_org", "org", ()))
    return tuple(refusals)


def _source_refusals(facts: ShareFacts) -> tuple[Refusal, ...]:
    """A share must not widen access to what it was made from. Readers hold any
    one of its groups, so each of them has to be a group of every source."""
    if facts.sources is None:
        # Expected of a document, whose author's reading is never recorded.
        if facts.kind == "document":
            return ()
        return (Refusal("sources_not_recorded", None, ()),)

    resolved = [source for source in facts.sources if isinstance(source, ResolvedSource)]
    # Every reader the group's server admits can read a public record,
    # whatever else it carries (`grants.py`).
    limiting = [source for source in resolved if not source.is_public]
    groups = [frozenset(source.access_groups) for source in limiting]
    refusals = [
        _about(
            "source_unresolved",
            (source for source in facts.sources if isinstance(source, UnresolvedSource)),
        ),
        _about(
            "source_restricted_beyond_groups",
            (source for source in limiting if source.restricted_beyond_groups),
        ),
    ]
    if groups and not frozenset.intersection(*groups):
        refusals.append(_about("sources_share_no_group", limiting))
    else:
        refusals.append(
            _about(
                "audience_exceeds_source",
                (
                    source
                    for source in limiting
                    if not frozenset(source.access_groups).issuperset(facts.access_groups)
                ),
            )
        )
    return tuple(refusal for refusal in refusals if refusal.refs)


def _refs(policy: SharingPolicy, rules: Iterable[SharingRule]) -> tuple[str, ...]:
    return tuple(sorted(policy.policy_ref(rule) for rule in rules))


def _about(
    code: RefusalCode, sources: Iterable[ResolvedSource | UnresolvedSource]
) -> Refusal:
    return Refusal(code, None, tuple(sorted({source.context_id for source in sources})))


def _combined[T: str](settings: Iterable[tuple[T, ...] | None]) -> tuple[T, ...]:
    return tuple(sorted({value for setting in settings for value in setting or ()}))
