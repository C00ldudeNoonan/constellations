"""Checking a share on the group's side and landing it (issue #1068, ADR-0087).

`receive_share` is the one way in. It takes the bytes of a file from someone who
is not trusted, and who sent it from whoever verified that. `stel intake` calls
it, and another front door can. It must not become an MCP tool.

The default writes nothing and returns what would land. Landing takes a second
call that names the review hash of exactly that. The checks run again on that
call, under the adapter's writer claim, so what is written is what was checked.

A withdrawal leaves a tombstone, and what has one is refused (ADR-0103).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import TypeAdapter, ValidationError

from ..adapters import create_adapter
from ..config.sharing import AccessGroup, SharingPolicy
from ..dag import DAGError
from ..hashing import canonical_fingerprint
from .credentials import CredentialError, CredentialFinding, screen_share
from .evaluate import (
    PersonPolicyNotHeld,
    PolicyUnavailable,
    ResolvedSource,
    ShareFacts,
    ShareVerdict,
    UnresolvedSource,
    evaluate_share,
)
from .findings import FindingsError, parse_findings
from .group_sources import context_indexes, resolve_sources
from .landing import (
    REQUIRED_CAPABILITIES,
    LandedShare,
    LandingRow,
    land,
    read_landed,
    remove,
    share_id_for,
)
from .reach import Found, reach_of, trace
from .redaction import RedactedText, ShareRedactionError, redact_share
from .revocations import (
    Revocation,
    blocking,
    read_revocations,
    write_revocations,
)
from .submission import (
    MAX_SOURCES,
    ClearedFindings,
    SessionSubmission,
    SessionWithdrawal,
    ShareFileError,
    ShareSubmission,
    ShareWithdrawal,
    StatedFacts,
    Submission,
    parse_share_file,
    session_share_content_hash,
    share_content_hash,
    text_problem,
)
from .warehouse_access import ShareWarehouseError, reading, writing

if TYPE_CHECKING:
    from ..adapters.base import WarehouseAdapter
    from ..config.model import ModelConfig
    from ..config.profile import WarehouseConfig
    from ..config.project import ProjectConfig
    from ..config.source import SourceConfig

_REVIEW_HASH_DOMAIN = "stel-share-review"

# How far ahead a sender's clock may be. A file dated further on would make
# every later one from the same person, a withdrawal included, look older.
CLOCK_SKEW = timedelta(hours=1)

# A subject is compared exactly, as a group name is, so the same shape applies:
# not blank, no space at either end, nothing invisible.
_SUBJECT: TypeAdapter[str] = TypeAdapter(AccessGroup)


class IntakeError(ShareWarehouseError):
    """The file could not be reviewed. The message never quotes it."""


@dataclass(frozen=True)
class Sender:
    """Who sent the file, and who says so. Never read from the file."""

    subject: str
    verified_by: Literal["operator", "token"]

    def __post_init__(self) -> None:
        try:
            _SUBJECT.validate_python(self.subject)
        except ValidationError:
            raise ValueError(
                "a subject must not be blank, start or end with a space, or hold a hidden "
                "character"
            ) from None


@dataclass(frozen=True)
class Group:
    """The group's own project, warehouse and policy."""

    project: ProjectConfig
    project_dir: Path
    sources: list[SourceConfig]
    models: list[ModelConfig]
    warehouse: WarehouseConfig
    policy: SharingPolicy | PolicyUnavailable
    # Why the policy cannot be used, in the loader's words.
    policy_error: str | None


Outcome = Literal["reviewed", "landed", "removed", "unchanged", "refused"]


@dataclass(frozen=True)
class SubmissionReview:
    # What would land, or did. `accepted_at` and `accepted_by` are this call's.
    row: LandingRow
    replaced: Mapping[str, int]
    # What looks like a credential and this operator said is not one.
    cleared: tuple[CredentialFinding, ...]
    # The same from the sender, by their claim. None if they made none.
    cleared_by_sender: ClearedFindings | None
    # What the sender said of a session's repositories and workflows.
    stated: StatedFacts | None
    verdict: ShareVerdict
    previous: LandedShare | None
    review_hash: str
    refusals: tuple[str, ...]
    outcome: Outcome


@dataclass(frozen=True)
class WithdrawalReview:
    share_id: str
    owner_subject: str
    origin_id: str
    previous: LandedShare | None
    review_hash: str
    refusals: tuple[str, ...]
    outcome: Outcome


@dataclass(frozen=True)
class LandedForm:
    """One form of a session that has landed: its findings or its transcript."""

    kind: str
    share_id: str
    landed: LandedShare


@dataclass(frozen=True)
class SessionWithdrawalReview:
    """Taking back a session: every form of it this sender has landed."""

    owner_subject: str
    origin_id: str
    forms: tuple[LandedForm, ...]
    review_hash: str
    refusals: tuple[str, ...]
    outcome: Outcome


_STILL_WAITING = "If the share's own file has not been accepted yet, delete that file"

# Every `kind` a session lands as. A withdrawal of the session covers them all.
SESSION_KINDS = ("findings", "transcript")

AnySubmission = Submission | SessionSubmission


def receive_share(
    data: bytes,
    *,
    sender: Sender,
    group: Group,
    accept: str | None,
    not_a_credential: str | None,
    accepted_by: str,
    now: datetime,
) -> SubmissionReview | WithdrawalReview | SessionWithdrawalReview:
    """Check a share file, and act on it only when `accept` names this review."""
    if group.project.personal:
        raise IntakeError(
            "this is a personal project (`personal: true`), and a share lands in a group's"
        )
    adapter = create_adapter(group.warehouse, project_dir=group.project_dir)
    for capability in REQUIRED_CAPABILITIES:
        adapter.require_capability(capability, operation="landing a share")
    try:
        document = parse_share_file(data)
    except ShareFileError as error:
        raise IntakeError(f"this is not a usable share file: {error}") from None
    if isinstance(document, SessionWithdrawal):
        return _receive_session_withdrawal(
            document, sender=sender, group=group, accept=accept, accepted_by=accepted_by, now=now
        )
    if isinstance(document, ShareWithdrawal):
        return _receive_withdrawal(
            document, sender=sender, group=group, accept=accept, accepted_by=accepted_by, now=now
        )
    return _receive_submission(
        document,
        sender=sender,
        group=group,
        accept=accept,
        not_a_credential=not_a_credential,
        accepted_by=accepted_by,
        now=now,
    )


def _receive_submission(
    submission: AnySubmission,
    *,
    sender: Sender,
    group: Group,
    accept: str | None,
    not_a_credential: str | None,
    accepted_by: str,
    now: datetime,
) -> SubmissionReview:
    declared = submission.source_context_ids or ()
    if len(declared) > MAX_SOURCES:
        raise IntakeError(f"the file declares more than {MAX_SOURCES:,} sources")
    # Which entity types to redact does not depend on the sources.
    redacted = _redact(submission, _evaluate(submission, None, group).redact)
    # Before a review exists, so that nothing can print the text it refused.
    cleared = _screen(submission, redacted, not_a_credential)

    def review(adapter: WarehouseAdapter | None) -> SubmissionReview:
        return _review_submission(
            submission,
            redacted,
            cleared=cleared,
            verdict=_evaluate(
                submission,
                _resolved_sources(
                    adapter,
                    declared,
                    group,
                    is_session=isinstance(submission, SessionSubmission),
                ),
                group,
            ),
            adapter=adapter,
            sender=sender,
            group=group,
            accept=accept,
            accepted_by=accepted_by,
            now=now,
        )

    with _reading(group) as adapter:
        reviewed = review(adapter)
    if accept is None or reviewed.outcome != "reviewed":
        return reviewed
    with _writing(group) as adapter:
        current = review(adapter)
        if current.outcome != "reviewed":
            return current
        land(adapter, current.row)
    return replace(current, outcome="landed")


def _receive_withdrawal(
    withdrawal: ShareWithdrawal,
    *,
    sender: Sender,
    group: Group,
    accept: str | None,
    accepted_by: str,
    now: datetime,
) -> WithdrawalReview:
    """Needs no policy and no redaction: a person can always take a share back."""

    def review(adapter: WarehouseAdapter | None) -> WithdrawalReview:
        return _review_withdrawal(
            withdrawal, adapter=adapter, sender=sender, accept=accept, now=now
        )

    with _reading(group) as adapter:
        reviewed = review(adapter)
    if accept is None or reviewed.outcome != "reviewed":
        return reviewed
    with _writing(group) as adapter:
        current = review(adapter)
        if current.outcome != "reviewed":
            return current
        assert current.previous is not None
        _take_back(
            adapter,
            group,
            {current.share_id: current.previous},
            kinds=(withdrawal.kind,),
            owner_subject=sender.subject,
            origin_id=withdrawal.origin_id,
            revoked_by=accepted_by,
            now=now,
        )
    return replace(current, outcome="removed")


def _receive_session_withdrawal(
    withdrawal: SessionWithdrawal,
    *,
    sender: Sender,
    group: Group,
    accept: str | None,
    accepted_by: str,
    now: datetime,
) -> SessionWithdrawalReview:
    """One file takes back the findings and the transcript, whichever landed."""

    def review(adapter: WarehouseAdapter | None) -> SessionWithdrawalReview:
        return _review_session_withdrawal(
            withdrawal, adapter=adapter, sender=sender, accept=accept, now=now
        )

    with _reading(group) as adapter:
        reviewed = review(adapter)
    if accept is None or reviewed.outcome != "reviewed":
        return reviewed
    with _writing(group) as adapter:
        current = review(adapter)
        if current.outcome != "reviewed":
            return current
        _take_back(
            adapter,
            group,
            {form.share_id: form.landed for form in current.forms},
            kinds=SESSION_KINDS,
            owner_subject=sender.subject,
            origin_id=withdrawal.origin_id,
            revoked_by=accepted_by,
            now=now,
        )
    return replace(current, outcome="removed")


def _take_back(
    adapter: WarehouseAdapter,
    group: Group,
    landed: Mapping[str, LandedShare],
    *,
    kinds: Iterable[str],
    owner_subject: str,
    origin_id: str,
    revoked_by: str,
    now: datetime,
) -> None:
    """Record what is taken back, then remove its landed rows.

    In that order: a command that stops between the two leaves a request that
    `stel revoke` finishes, and never a removal that nothing remembers. A
    tombstone is written for every kind, so a transcript that is still on its
    way does not land after the findings were taken back.
    """
    shares = {share_id: Found({share_id}) for share_id in landed}
    try:
        reach = reach_of(group.sources, group.models)
    except DAGError as error:
        raise IntakeError(f"what was built from the share cannot be found: {error}") from error
    trace(adapter, reach, shares)
    earlier = {revocation.share_id: revocation for revocation in read_revocations(adapter)}
    tombstones: list[Revocation] = []
    for kind in kinds:
        share_id = share_id_for(owner_subject=owner_subject, kind=kind, origin_id=origin_id)
        row = landed.get(share_id)
        known = earlier.get(share_id)
        if row is None and known is not None:
            continue
        tombstone = Revocation(
            share_id=share_id,
            kind=kind,
            owner_subject=owner_subject,
            origin_id=origin_id,
            submitted_content_hash=None if row is None else row.submitted_content_hash,
            content_hash=None if row is None else row.content_hash,
            traced_ids=() if known is None else known.traced_ids,
            mixed_ids=() if known is None else known.mixed_ids,
            rows_found="{}" if known is None else known.rows_found,
            revoked_at=now,
            revoked_by=revoked_by,
            # There is nothing to delete of a kind that never landed.
            completed_at=now if row is None else None,
        )
        found = shares.get(share_id)
        tombstones.append(
            tombstone if found is None else tombstone.with_trace(found)
        )
    write_revocations(adapter, tombstones)
    for share_id in landed:
        remove(adapter, share_id)


def _taken_back(adapter: WarehouseAdapter | None, share_ids: Iterable[str]) -> bool:
    known = set() if adapter is None else {item.share_id for item in read_revocations(adapter)}
    return not known.isdisjoint(share_ids)


def _review_session_withdrawal(
    withdrawal: SessionWithdrawal,
    *,
    adapter: WarehouseAdapter | None,
    sender: Sender,
    accept: str | None,
    now: datetime,
) -> SessionWithdrawalReview:
    forms: list[LandedForm] = []
    share_ids = {
        kind: share_id_for(
            owner_subject=sender.subject, kind=kind, origin_id=withdrawal.origin_id
        )
        for kind in SESSION_KINDS
    }
    for kind, share_id in share_ids.items():
        landed = None if adapter is None else read_landed(adapter, share_id)
        if landed is not None:
            forms.append(LandedForm(kind=kind, share_id=share_id, landed=landed))
    # The owner is in every `share_id`, and the rows reviewed are the content:
    # a form that lands after the review needs a new one.
    review_hash = _review_hash(
        action="withdraw-session",
        share_id=",".join(form.share_id for form in forms),
        content=tuple(form.landed.content_hash for form in forms),
        policy_version="",
    )
    prepared_at = _in_utc(withdrawal.prepared_at)
    refusals: tuple[str, ...]
    outcome: Outcome = "reviewed"
    if not forms and _taken_back(adapter, share_ids.values()):
        refusals, outcome = (), "unchanged"
    elif not forms:
        refusals = (
            "this sender has no landed share of that session, so there is nothing to remove. "
            f"{_STILL_WAITING}",
        )
    else:
        refusals = (
            *dict.fromkeys(
                refusal
                for form in forms
                for refusal in _time_refusals(prepared_at, form.landed, now)
            ),
            *_accept_refusals(accept, review_hash),
        )
    return SessionWithdrawalReview(
        owner_subject=sender.subject,
        origin_id=withdrawal.origin_id,
        forms=tuple(forms),
        review_hash=review_hash,
        refusals=refusals,
        outcome="refused" if refusals else outcome,
    )


def _review_submission(
    submission: AnySubmission,
    redacted: RedactedText,
    *,
    cleared: tuple[CredentialFinding, ...],
    verdict: ShareVerdict,
    adapter: WarehouseAdapter | None,
    sender: Sender,
    group: Group,
    accept: str | None,
    accepted_by: str,
    now: datetime,
) -> SubmissionReview:
    access_groups = tuple(sorted(set(submission.access_groups)))
    source_ids = (
        None
        if submission.source_context_ids is None
        else tuple(sorted(set(submission.source_context_ids)))
    )
    stated = _stated(submission)
    row = LandingRow(
        share_id=share_id_for(
            owner_subject=sender.subject, kind=submission.kind, origin_id=submission.origin_id
        ),
        kind=submission.kind,
        owner_subject=sender.subject,
        owner_verified_by=sender.verified_by,
        origin_id=submission.origin_id,
        origin_locator=None,
        title=redacted.title,
        body=redacted.body,
        submitted_content_hash=submission.content_hash,
        content_hash=_landed_content_hash(
            submission, redacted, access_groups=access_groups, source_ids=source_ids
        ),
        access_groups=access_groups,
        policy_ref=",".join(verdict.org.allowed_by),
        policy_version=verdict.org.policy_version or "",
        source_context_ids=source_ids,
        prepared_at=_in_utc(submission.prepared_at),
        accepted_at=now,
        accepted_by=accepted_by,
        session_facts=None if stated is None else stated.model_dump_json(),
    )
    _refuse_what_was_taken_back(adapter, row)
    previous = None if adapter is None else read_landed(adapter, row.share_id)
    claim = None if isinstance(submission, ShareSubmission) else submission.not_a_credential
    # The owner is in `share_id`. The policy is here so that a rule added after
    # the review, a `hold` above all, is seen before anyone accepts past it.
    review_hash = _review_hash(
        action="land",
        share_id=row.share_id,
        # The claim is outside the content hash, so a file that gained or lost one
        # since the review has to be read again.
        content=(
            row.submitted_content_hash,
            row.content_hash,
            *(() if claim is None else (claim.model_dump_json(),)),
        ),
        policy_version=row.policy_version,
    )
    refusals = (
        *_policy_refusals(verdict, group),
        *_time_refusals(row.prepared_at, previous, now),
        *_reused_time_refusals(row, previous),
        *_accept_refusals(accept, review_hash),
    )
    outcome: Outcome = "reviewed"
    if refusals:
        outcome = "refused"
    elif previous is not None and (previous.submitted_content_hash, previous.content_hash) == (
        row.submitted_content_hash,
        row.content_hash,
    ):
        outcome = "unchanged"
    return SubmissionReview(
        row=row,
        replaced=redacted.replaced,
        cleared=cleared,
        cleared_by_sender=claim,
        stated=stated,
        verdict=verdict,
        previous=previous,
        review_hash=review_hash,
        refusals=refusals,
        outcome=outcome,
    )


def _refuse_what_was_taken_back(adapter: WarehouseAdapter | None, row: LandingRow) -> None:
    """Raised, and not a refusal in the review, so that the text is not shown."""
    if adapter is None:
        return
    revocation = blocking(
        read_revocations(adapter),
        share_id=row.share_id,
        content_hashes=(row.submitted_content_hash, row.content_hash),
    )
    if revocation is None:
        return
    what = (
        "its sender took this share back"
        if revocation.share_id == row.share_id
        else "it holds what another sender took back"
    )
    raise IntakeError(
        f"this share cannot be accepted: {what} on {revocation.revoked_at:%Y-%m-%d}, and that "
        "is final. Delete the file"
    )


def _review_withdrawal(
    withdrawal: ShareWithdrawal,
    *,
    adapter: WarehouseAdapter | None,
    sender: Sender,
    accept: str | None,
    now: datetime,
) -> WithdrawalReview:
    share_id = share_id_for(
        owner_subject=sender.subject, kind=withdrawal.kind, origin_id=withdrawal.origin_id
    )
    previous = None if adapter is None else read_landed(adapter, share_id)
    review_hash = _review_hash(
        action="withdraw",
        share_id=share_id,
        content=() if previous is None else (previous.content_hash,),
        policy_version="",
    )
    refusals: tuple[str, ...]
    outcome: Outcome = "reviewed"
    if previous is None and _taken_back(adapter, (share_id,)):
        refusals, outcome = (), "unchanged"
    elif previous is None:
        # Another person's row has another `share_id`, so it is not found either.
        refusals = (
            "this sender has no landed share with that id, so there is nothing to remove. "
            f"{_STILL_WAITING}",
        )
    else:
        refusals = (
            *_time_refusals(_in_utc(withdrawal.prepared_at), previous, now),
            *_accept_refusals(accept, review_hash),
        )
    return WithdrawalReview(
        share_id=share_id,
        owner_subject=sender.subject,
        origin_id=withdrawal.origin_id,
        previous=previous,
        review_hash=review_hash,
        refusals=refusals,
        outcome="refused" if refusals else outcome,
    )


def _landed_content_hash(
    submission: AnySubmission,
    redacted: RedactedText,
    *,
    access_groups: tuple[str, ...],
    source_ids: tuple[str, ...] | None,
) -> str:
    if isinstance(submission, SessionSubmission):
        return session_share_content_hash(
            content=submission.kind,
            session_id=submission.origin_id,
            session_group_id=submission.session_group_id,
            title=redacted.title,
            body=redacted.body,
            access_groups=access_groups,
            source_context_ids=source_ids or (),
            stated=submission.stated_facts(),
        )
    return share_content_hash(
        title=redacted.title,
        body=redacted.body,
        access_groups=access_groups,
        source_context_ids=source_ids,
    )


def _evaluate(
    submission: AnySubmission,
    sources: tuple[ResolvedSource | UnresolvedSource, ...] | None,
    group: Group,
) -> ShareVerdict:
    session = submission if isinstance(submission, SessionSubmission) else None
    stated = _stated(submission)
    return evaluate_share(
        ShareFacts(
            kind="document" if session is None else "session",
            content=None if session is None else session.kind,
            # The file's own claim. A sender who names another session escapes a
            # `deny` on this one, as a sender who declares no source escapes
            # that check: the reviewer and the person's own side are the rest.
            session_id=None if session is None else session.origin_id,
            session_group_id=None if session is None else session.session_group_id,
            # Claims too. A file that states none, from a sender who skipped the
            # check or whose copy of the policy did not ask, leaves them unknown.
            repositories=None if stated is None else stated.repositories,
            workflows=None if stated is None else stated.workflows,
            # The person's side is not checked here, so this decides nothing.
            explicit_consent=False,
            is_public=False,
            access_groups=submission.access_groups,
            sources=sources,
        ),
        person=PersonPolicyNotHeld(),
        org=group.policy,
    )


def _stated(submission: AnySubmission) -> StatedFacts | None:
    return submission.stated_facts() if isinstance(submission, SessionSubmission) else None


def _resolved_sources(
    adapter: WarehouseAdapter | None,
    declared: tuple[str, ...],
    group: Group,
    *,
    is_session: bool,
) -> tuple[ResolvedSource | UnresolvedSource, ...] | None:
    if not declared:
        # A note that declares none says nothing about its sources. A session's
        # file always carries its whole set, so an empty one means it used none.
        return () if is_session else None
    if adapter is None:
        return tuple(UnresolvedSource(context_id=value) for value in declared)
    try:
        indexes = context_indexes(group.sources, group.models)
    except DAGError as error:
        raise IntakeError(f"the declared sources cannot be looked up: {error}") from error
    return resolve_sources(adapter, declared, indexes)


def _screen(
    submission: AnySubmission, redacted: RedactedText, not_a_credential: str | None
) -> tuple[CredentialFinding, ...]:
    """The sender's claim is not consulted: only this operator can clear a finding."""
    try:
        return screen_share(
            original=(submission.title, submission.body),
            redacted=(redacted.title, redacted.body),
            content_hash=submission.content_hash,
            not_a_credential=not_a_credential,
            body_name="body",
            lines_before_body=0,
        )
    except CredentialError as error:
        raise IntakeError(f"this share cannot be accepted: {error}") from None


def _redact(submission: AnySubmission, extra: tuple[str, ...]) -> RedactedText:
    try:
        redacted = redact_share(submission.title, submission.body, extra=extra)
    except ShareRedactionError as error:
        raise IntakeError(str(error)) from None
    problem = text_problem(redacted.title, redacted.body)
    if problem is None and submission.kind == "findings":
        problem = _findings_problem(redacted.body)
    if problem is not None:
        raise IntakeError(f"after the group's redaction, {problem}")
    return redacted


def _findings_problem(body: str) -> str | None:
    """Why what would land no longer says which exchanges each finding rests on."""
    try:
        parse_findings(body)
    except FindingsError as error:
        return str(error)
    return None


def _policy_refusals(verdict: ShareVerdict, group: Group) -> tuple[str, ...]:
    if not verdict.refusals:
        return ()
    loader = () if group.policy_error is None else (group.policy_error,)
    return loader + tuple(
        f"{'' if refusal.layer is None else f'{refusal.layer}: '}{refusal.message}"
        f"{f' ({", ".join(refusal.refs)})' if refusal.refs else ''}"
        for refusal in verdict.refusals
    )


def _time_refusals(
    prepared_at: datetime, previous: LandedShare | None, now: datetime
) -> tuple[str, ...]:
    if prepared_at > now + CLOCK_SKEW:
        return ("the file is dated in the future. Check the clocks on both machines",)
    if previous is not None and prepared_at < previous.prepared_at:
        return ("the file is older than what has landed, so it may be a replay",)
    return ()


def _reused_time_refusals(row: LandingRow, previous: LandedShare | None) -> tuple[str, ...]:
    """Neither of two different submissions with one time is the newer."""
    if (
        previous is not None
        and row.prepared_at == previous.prepared_at
        and row.submitted_content_hash != previous.submitted_content_hash
    ):
        return ("the file has the same time as what has landed, and other content",)
    return ()


def _accept_refusals(accept: str | None, review_hash: str) -> tuple[str, ...]:
    if accept is None or accept == review_hash:
        return ()
    return (
        "--accept names another review than this one. The content, the sender or the policy is "
        "not what was reviewed. Read it again before accepting it",
    )


def _review_hash(
    *, action: str, share_id: str, content: tuple[str, ...], policy_version: str
) -> str:
    return canonical_fingerprint(
        {
            "action": action,
            "share_id": share_id,
            "content": list(content),
            "policy_version": policy_version,
        },
        domain=_REVIEW_HASH_DOMAIN,
    )


def _in_utc(moment: datetime) -> datetime:
    try:
        return moment.astimezone(UTC)
    except OverflowError:
        raise IntakeError("this is not a usable share file: its time is out of range") from None


def _reading(group: Group) -> AbstractContextManager[WarehouseAdapter | None]:
    return reading(group.warehouse, group.project_dir)


def _writing(group: Group) -> AbstractContextManager[WarehouseAdapter]:
    return writing(group.warehouse, group.project_dir)
