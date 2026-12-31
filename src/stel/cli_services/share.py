"""`stel share` operations (issue #1064, ADR-0083 and ADR-0087; sessions:
issue #1115, ADR-0093).

A share leaves this machine as one file that the person hands over. Every path
to that file goes through `_prepare`, which evaluates both policies, redacts and
looks for credentials, so the dry run and the file cannot differ.

A session is shared as its findings, a note the person wrote, or as its landed
transcript. Either way its sources are read from the landed documents by
`session_sources`, and a gap there refuses the share. Nothing here calls a
model.

These are CLI steps and must not become MCP tools: an agent that has read a
hostile document could then submit whatever it holds (ADR-0087).
"""
from __future__ import annotations

import os
import posixpath
import secrets
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import click
from pydantic import BaseModel, TypeAdapter, ValidationError

from ..adapters import AdapterError, create_adapter
from ..agent_context import is_stable_id
from ..config import load_project
from ..config.project import ProjectConfig
from ..config.sharing import (
    SHARING_POLICY_FILENAME,
    AccessGroup,
    SessionContent,
    SharingPolicy,
    SharingPolicyError,
    load_sharing_policy,
)
from ..config.source import SourceConfig
from ..profile import ProfileError, resolve_profile
from ..sharing.credentials import CredentialError, CredentialFinding, screen_share
from ..sharing.evaluate import PolicyUnavailable, ShareFacts, ShareVerdict, evaluate_share
from ..sharing.findings import FindingsError, check_exchanges, parse_findings
from ..sharing.ledger import (
    Ledger,
    LedgerError,
    Proposal,
    Sent,
    SessionRecord,
    ShareRecord,
    read_ledger,
    write_ledger,
)
from ..sharing.notes import Note, NoteError, NoteId, discover_notes, note_id_for, read_note
from ..sharing.org_policy import OrgPolicy, org_policy_from_file, org_policy_from_server
from ..sharing.redaction import ShareRedactionError, redact_share
from ..sharing.session_facts import SessionFacts, unknown_facts
from ..sharing.session_sources import SourcesNotRecorded, session_sources
from ..sharing.submission import (
    MAX_SOURCES,
    ClearedFindings,
    ClearedShareSubmission,
    SessionFactsSubmission,
    SessionShareSubmission,
    SessionWithdrawal,
    ShareSubmission,
    ShareWithdrawal,
    StatedFacts,
    session_share_content_hash,
    share_content_hash,
    text_problem,
)
from ..sources import DocumentRef, LocalDocumentSource, SourceError, SourceRootError
from ..transcripts.contract import TranscriptDocument
from .context import ConfigClickError

# ADR-0083's starting point, not a measurement.
HOLD = timedelta(hours=24)

_ACCESS_GROUPS = TypeAdapter(tuple[AccessGroup, ...])


class ShareRefused(click.ClickException):
    """A share that may not go ahead. Exits 1; nothing was written."""


@dataclass(frozen=True)
class SessionShare:
    """Which session a share is of, and what is known of its sources."""

    session_id: str
    session_group_id: str | None
    content: SessionContent
    # The landed transcript, as the project names it.
    transcript: NoteId
    # The findings file. None for a transcript.
    findings: NoteId | None
    # How many landed documents the sources were read from. None with a `gap`.
    documents: int | None
    # Why the sources are not known. With one the share is refused, and
    # nothing overrides it.
    gap: str | None
    # Its repositories and workflows, for the rules that match on them.
    facts: SessionFacts


@dataclass(frozen=True)
class Preview:
    """One share as it would leave: `title` and `body` are what the file holds."""

    # The text that is shared: a note, a session's findings file, or a landed
    # transcript under the title it was given.
    note: Note
    # None for a note.
    session: SessionShare | None
    title: str
    body: str
    access_groups: tuple[str, ...]
    source_context_ids: tuple[str, ...] | None
    # The part of a session's facts that leaves with it: what the org's rules
    # match on. None when they match on neither, or neither is known.
    stated: StatedFacts | None
    content_hash: str
    replaced: Mapping[str, int]
    # What looks like a credential and the person said is not one.
    cleared: tuple[CredentialFinding, ...]
    verdict: ShareVerdict
    org_policy_source: str
    # Why a policy could not be used, in the loader's words.
    policy_errors: tuple[str, ...]

    @property
    def body_name(self) -> str:
        """What a line number counts lines of."""
        transcript = self.session is not None and self.session.content == "transcript"
        return "transcript" if transcript else "note"

    @property
    def refusals(self) -> tuple[str, ...]:
        if not self.verdict.refusals:
            return ()
        return self.policy_errors + tuple(
            f"{'' if refusal.layer is None else f'{refusal.layer}: '}{refusal.message}"
            f"{f' ({", ".join(refusal.refs)})' if refusal.refs else ''}"
            for refusal in self.verdict.refusals
        )


@dataclass(frozen=True)
class SentShare:
    preview: Preview
    output: Path


@dataclass(frozen=True)
class Withdrawn:
    cancelled_proposal: bool
    # The withdrawal file, or None when nothing had been shared or none was asked for.
    output: Path | None
    still_shared: bool


@dataclass(frozen=True)
class ShareStatus:
    record: ShareRecord | SessionRecord
    # What was shared, as the project names it, and the id the group has it by.
    name: str
    origin_id: str
    # `unchanged`, `changed`, `gone` or `unreadable`, against the newest proposal.
    original: str
    ready_at: datetime | None


@dataclass(frozen=True)
class _Project:
    project_dir: Path
    config: ProjectConfig
    sources: list[SourceConfig]


@dataclass(frozen=True)
class OrgPolicyOptions:
    """Where the command line says to find the org policy. A `path` wins; without
    one, the target's `mcp-upstream` is asked."""

    path: Path | None
    target: str | None
    profiles_dir: Path | None


def preview_share(
    project_dir: Path,
    *,
    note: Path,
    access_groups: tuple[str, ...],
    source_context_ids: tuple[str, ...],
    title: str | None,
    org_policy: OrgPolicyOptions,
    not_a_credential: str | None,
    now: datetime,
) -> Preview:
    """The dry run. Saves nothing about the share."""
    project = _personal_project(project_dir)
    return _prepare(
        project,
        _require_note(project, _note_id(project, note), title=title),
        session=None,
        access_groups=_checked_groups(access_groups),
        source_context_ids=_checked_sources(source_context_ids),
        org_policy=org_policy,
        not_a_credential=not_a_credential,
        now=now,
    )


def preview_session_share(
    project_dir: Path,
    *,
    session: Path,
    findings: Path | None,
    access_groups: tuple[str, ...],
    title: str | None,
    org_policy: OrgPolicyOptions,
    not_a_credential: str | None,
    now: datetime,
) -> Preview:
    """The dry run for a session: its `findings` file, or without one the
    landed transcript itself. Saves nothing about the share."""
    project = _personal_project(project_dir)
    return _prepare_session(
        project,
        _discover(project),
        transcript=_note_id(project, session),
        findings=None if findings is None else _note_id(project, findings),
        title=title,
        access_groups=_checked_groups(access_groups),
        org_policy=org_policy,
        not_a_credential=not_a_credential,
        now=now,
    )


def propose_share(
    project_dir: Path, preview: Preview, *, title: str | None, accept: str, now: datetime
) -> ShareRecord | SessionRecord:
    """Start the hold for exactly what `accept` names."""
    _require_allowed(preview)
    if accept != preview.content_hash:
        raise ShareRefused(
            f"--accept names other content than this. The hash of what is shown now is "
            f"{preview.content_hash}. Read it again before accepting it"
        )
    ledger = _ledger(project_dir)
    proposal = Proposal(
        content_hash=preview.content_hash,
        original_hash=preview.note.original_hash,
        title_option=title,
        access_groups=preview.access_groups,
        source_context_ids=preview.source_context_ids,
        proposed_at=now,
    )
    if preview.session is not None:
        session_record = _session_record(ledger, preview.session, proposal)
        _save(project_dir, ledger.with_session(session_record))
        return session_record
    known = ledger.find(preview.note.id)
    _refuse_withdrawn(known)
    record = ShareRecord(
        origin_id=secrets.token_hex(16) if known is None else known.origin_id,
        source=preview.note.id.source,
        relative_path=preview.note.id.relative_path,
        pending=proposal,
        sent=None if known is None else known.sent,
    )
    _save(project_dir, ledger.with_record(record))
    return record


def _refuse_withdrawn(known: ShareRecord | SessionRecord | None) -> None:
    """The group would refuse it on arrival, after the hold (ADR-0103)."""
    if known is not None and known.sent is not None and known.sent.withdrawn_at is not None:
        raise ShareRefused(
            "you have taken this back, and the group does not accept the same share again. To "
            "share what you know now, write it in a new note"
        )


def _session_record(ledger: Ledger, session: SessionShare, proposal: Proposal) -> SessionRecord:
    known = ledger.find_session(session.session_id, session.content)
    _refuse_withdrawn(known)
    findings = session.findings
    return SessionRecord(
        session_id=session.session_id,
        session_group_id=session.session_group_id,
        content=session.content,
        source=session.transcript.source,
        relative_path=session.transcript.relative_path,
        findings_source=None if findings is None else findings.source,
        findings_path=None if findings is None else findings.relative_path,
        pending=proposal,
        sent=None if known is None else known.sent,
    )


def send_share(
    project_dir: Path,
    *,
    note: Path,
    org_policy: OrgPolicyOptions,
    output: Path,
    release_hold: bool,
    not_a_credential: str | None,
    now: datetime,
) -> SentShare:
    """Check everything again, then write the submission file."""
    project = _personal_project(project_dir)
    note_id = _note_id(project, note)
    ledger = _ledger(project_dir)
    record = ledger.find(note_id)
    if record is None or record.pending is None:
        raise ShareRefused(f"{note_id} has no proposal waiting. Start with `stel share propose`")
    proposal = record.pending

    current = _require_note(project, note_id, title=proposal.title_option)
    _require_unedited_and_ready(current, proposal, now=now)
    preview = _prepare(
        project,
        current,
        session=None,
        access_groups=proposal.access_groups,
        source_context_ids=proposal.source_context_ids,
        org_policy=org_policy,
        # Asked for again, not remembered: the ledger holds no such decision.
        not_a_credential=not_a_credential,
        now=now,
    )
    _require_as_accepted(preview, proposal, release_hold=release_hold)

    _write_new(output, _submission(preview, origin_id=record.origin_id, now=now))
    # After the file: if this fails, sending again writes the same content.
    sent = Sent(proposal=proposal, sent_at=now, withdrawn_at=None)
    _save(
        project_dir, ledger.with_record(record.model_copy(update={"pending": None, "sent": sent}))
    )
    return SentShare(preview=preview, output=output)


def send_session_share(
    project_dir: Path,
    *,
    session: Path,
    content: SessionContent,
    org_policy: OrgPolicyOptions,
    output: Path,
    release_hold: bool,
    not_a_credential: str | None,
    now: datetime,
) -> SentShare:
    """Check everything again, the session's sources included, then write the
    submission file."""
    project = _personal_project(project_dir)
    refs = _discover(project)
    transcript = _note_id(project, session)
    document = _landed_document(refs, transcript)
    ledger = _ledger(project_dir)
    record = ledger.find_session(document.session_id, content)
    if record is None or record.pending is None:
        raise ShareRefused(
            f"the {content} of this session has no proposal waiting. Start with "
            "`stel share propose --session`"
        )
    proposal = record.pending
    # Built from the landed documents as they are now. The sources are part of
    # the hash, so a session that has read more since is caught below.
    preview = _prepare_session(
        project,
        refs,
        transcript=transcript,
        findings=record.findings_id,
        title=proposal.title_option,
        access_groups=proposal.access_groups,
        org_policy=org_policy,
        not_a_credential=not_a_credential,
        now=now,
    )
    _require_unedited_and_ready(preview.note, proposal, now=now)
    _require_as_accepted(preview, proposal, release_hold=release_hold)
    assert preview.session is not None

    _write_new(output, _session_submission(preview, preview.session, now=now))
    # After the file: if this fails, sending again writes the same content.
    sent = Sent(proposal=proposal, sent_at=now, withdrawn_at=None)
    _save(
        project_dir, ledger.with_session(record.model_copy(update={"pending": None, "sent": sent}))
    )
    return SentShare(preview=preview, output=output)


def _require_unedited_and_ready(note: Note, proposal: Proposal, *, now: datetime) -> None:
    if note.original_hash != proposal.original_hash:
        raise ShareRefused(
            f"{note.id} was edited after you proposed it. Propose it again to share the new text"
        )
    ready_at = proposal.proposed_at + HOLD
    if now < ready_at:
        raise ShareRefused(
            f"{note.id} is on hold until {format_time(ready_at)}. Run this again after that, "
            "or `stel share withdraw` to cancel it"
        )


def _require_as_accepted(preview: Preview, proposal: Proposal, *, release_hold: bool) -> None:
    _require_allowed(preview)
    if preview.content_hash != proposal.content_hash:
        why = (
            "is redacted differently now than when you proposed it"
            if preview.session is None
            else "is redacted differently now than when you proposed it, or its session has "
            "used other group records since, or the group's rules now ask for other facts "
            "about it"
        )
        raise ShareRefused(
            f"{preview.note.id} {why}, so this is not what you accepted. Propose it again"
        )
    if preview.verdict.decision == "hold" and not release_hold:
        held_by = [
            ref
            for side in (preview.verdict.person, preview.verdict.org)
            if side.outcome == "hold"
            for ref in side.policy_refs
        ]
        raise ShareRefused(
            f"a `hold` rule applies ({', '.join(held_by)}). Add --release-hold to send it anyway"
        )


def _session_submission(
    preview: Preview, session: SessionShare, *, now: datetime
) -> SessionShareSubmission | SessionFactsSubmission:
    assert preview.source_context_ids is not None  # a session with a gap is refused
    if preview.stated is not None:
        return SessionFactsSubmission(
            kind=session.content,
            origin_id=session.session_id,
            session_group_id=session.session_group_id,
            prepared_at=now,
            title=preview.title,
            body=preview.body,
            access_groups=preview.access_groups,
            source_context_ids=preview.source_context_ids,
            content_hash=preview.content_hash,
            not_a_credential=_cleared_claim(preview),
            stated=preview.stated,
        )
    return SessionShareSubmission(
        kind=session.content,
        origin_id=session.session_id,
        session_group_id=session.session_group_id,
        prepared_at=now,
        title=preview.title,
        body=preview.body,
        access_groups=preview.access_groups,
        source_context_ids=preview.source_context_ids,
        content_hash=preview.content_hash,
        not_a_credential=_cleared_claim(preview),
    )


def _cleared_claim(preview: Preview) -> ClearedFindings | None:
    if not preview.cleared:
        return None
    lines = {found.line for found in preview.cleared if found.line is not None}
    return ClearedFindings(
        title=any(found.line is None for found in preview.cleared),
        body_lines=tuple(sorted(lines)),
    )


def _submission(
    preview: Preview, *, origin_id: str, now: datetime
) -> ShareSubmission | ClearedShareSubmission:
    plain = ShareSubmission(
        kind="document",
        origin_id=origin_id,
        prepared_at=now,
        title=preview.title,
        body=preview.body,
        access_groups=preview.access_groups,
        source_context_ids=preview.source_context_ids,
        content_hash=preview.content_hash,
    )
    claim = _cleared_claim(preview)
    if claim is None:
        return plain
    return ClearedShareSubmission(**plain.model_dump(exclude={"version"}), not_a_credential=claim)


def withdraw_share(
    project_dir: Path, *, share: str, output: Path | None, now: datetime
) -> Withdrawn:
    """Cancel a proposal, and take back what was shared when `output` is given."""
    project = _personal_project(project_dir)
    ledger = _ledger(project_dir)
    # By id too: a note's source may have left the project since.
    record = next((item for item in ledger.shares if item.origin_id == share), None)
    sessions = tuple(item for item in ledger.sessions if item.session_id == share)
    if record is None and sessions:
        return _withdraw_session(project_dir, ledger, sessions, output=output, now=now)
    if record is None:
        record = ledger.find(_note_id(project, Path(share)))
    if record is None:
        raise ShareRefused("this note has not been proposed or shared")

    if record.sent is None:
        _save(project_dir, ledger.without(record))
        return Withdrawn(cancelled_proposal=True, output=None, still_shared=False)

    cancelled = record.pending is not None
    sent = record.sent
    if output is not None:
        _write_new(
            output, ShareWithdrawal(kind="document", origin_id=record.origin_id, prepared_at=now)
        )
        sent = sent.model_copy(update={"withdrawn_at": now})
    elif not cancelled:
        raise ConfigClickError(
            "this note has already been shared. Pass --output to write a withdrawal file "
            "for the group"
        )
    _save(
        project_dir, ledger.with_record(record.model_copy(update={"pending": None, "sent": sent}))
    )
    return Withdrawn(
        cancelled_proposal=cancelled, output=output, still_shared=sent.withdrawn_at is None
    )


def _withdraw_session(
    project_dir: Path,
    ledger: Ledger,
    records: tuple[SessionRecord, ...],
    *,
    output: Path | None,
    now: datetime,
) -> Withdrawn:
    """One withdrawal covers every form of the session that was sent."""
    session_id = records[0].session_id
    cancelled = any(record.pending is not None for record in records)
    shared = [record for record in records if record.sent is not None]
    remaining = ledger.without_session(session_id)
    if not shared:
        _save(project_dir, remaining)
        return Withdrawn(cancelled_proposal=True, output=None, still_shared=False)
    if output is None and not cancelled:
        raise ConfigClickError(
            "this session has already been shared. Pass --output to write a withdrawal file "
            "for the group"
        )
    if output is not None:
        _write_new(output, SessionWithdrawal(kind="session", origin_id=session_id, prepared_at=now))
    for record in shared:
        assert record.sent is not None
        sent = record.sent if output is None else record.sent.model_copy(
            update={"withdrawn_at": now}
        )
        remaining = remaining.with_session(
            record.model_copy(update={"pending": None, "sent": sent})
        )
    return _saved_withdrawal(
        project_dir, remaining, cancelled=cancelled, output=output, still_shared=output is None
    )


def _saved_withdrawal(
    project_dir: Path, ledger: Ledger, *, cancelled: bool, output: Path | None, still_shared: bool
) -> Withdrawn:
    _save(project_dir, ledger)
    return Withdrawn(cancelled_proposal=cancelled, output=output, still_shared=still_shared)


def share_status(project_dir: Path) -> list[ShareStatus]:
    project = _personal_project(project_dir)
    ledger = _ledger(project_dir)
    if not ledger.shares and not ledger.sessions:
        return []
    refs = _discover(project)
    statuses: list[ShareStatus] = []
    for record in sorted(ledger.shares, key=lambda item: (item.source, item.relative_path)):
        proposal = _newest_proposal(record)
        statuses.append(
            ShareStatus(
                record=record,
                name=str(record.note_id),
                origin_id=record.origin_id,
                original=_original(refs, record, proposal),
                ready_at=_ready_at(record),
            )
        )
    for session in sorted(ledger.sessions, key=lambda item: (item.session_id, item.content)):
        proposal = _newest_proposal(session)
        statuses.append(
            ShareStatus(
                record=session,
                name=f"{session.content} of {session.findings_id or session.transcript_id}",
                origin_id=session.session_id,
                original=_original(refs, session, proposal),
                ready_at=_ready_at(session),
            )
        )
    return statuses


def _newest_proposal(record: ShareRecord | SessionRecord) -> Proposal:
    proposal = record.pending or (None if record.sent is None else record.sent.proposal)
    assert proposal is not None  # a record is dropped with its last proposal
    return proposal


def _ready_at(record: ShareRecord | SessionRecord) -> datetime | None:
    return None if record.pending is None else record.pending.proposed_at + HOLD


def _original(
    refs: Mapping[NoteId, DocumentRef], record: ShareRecord | SessionRecord, proposal: Proposal
) -> str:
    try:
        if isinstance(record, SessionRecord):
            note = _session_text_now(refs, record, proposal)
        else:
            note = _note_now(refs, record.note_id, proposal)
    except (NoteError, SourceError):
        return "unreadable"
    if note is None:
        return "gone"
    return "unchanged" if note.original_hash == proposal.original_hash else "changed"


def _note_now(
    refs: Mapping[NoteId, DocumentRef], note_id: NoteId, proposal: Proposal
) -> Note | None:
    ref = refs.get(note_id)
    return None if ref is None else read_note(note_id, ref, title=proposal.title_option)


def _session_text_now(
    refs: Mapping[NoteId, DocumentRef], session: SessionRecord, proposal: Proposal
) -> Note | None:
    """The text a session share was made from, as it is now."""
    findings = session.findings_id
    if findings is not None:
        return _note_now(refs, findings, proposal)
    ref = refs.get(session.transcript_id)
    if ref is None:
        return None
    document = _read_transcript(ref)
    if document is None or proposal.title_option is None:
        raise NoteError("the landed transcript cannot be read")
    return _transcript_note(session.transcript_id, document, proposal.title_option)


DRAFT_COLUMN = "findings_markdown"


@dataclass(frozen=True)
class DraftWritten:
    session_id: str
    # Why `stel share propose` would refuse the draft as it is, or None.
    problem: str | None


def write_findings_draft(
    project_dir: Path,
    *,
    session: Path,
    model: str,
    output: Path,
    target: str | None,
    profiles_dir: Path | None,
) -> DraftWritten:
    """Copy a session's drafted findings out of the warehouse into a new file
    (issue #1115, ADR-0093). No model is called here: the draft was written by
    the project's own `llm:` model on a run, and this only reads its row. The
    text is never printed, and an existing file is never replaced, because
    from here on it is the person's note."""
    project = _personal_project(project_dir)
    document = _landed_document(_discover(project), _note_id(project, session))
    draft = _stored_draft(project, model, document.session_id, target, profiles_dir)
    _write_new_bytes(output, (draft.rstrip("\n") + "\n").encode("utf-8"))
    try:
        check_exchanges(
            parse_findings(draft), [exchange.ordinal for exchange in document.exchanges]
        )
    except FindingsError as error:
        return DraftWritten(document.session_id, str(error))
    return DraftWritten(document.session_id, None)


def _stored_draft(
    project: _Project,
    model: str,
    session_id: str,
    target: str | None,
    profiles_dir: Path | None,
) -> str:
    try:
        resolved = resolve_profile(
            project.config, project.project_dir, target=target, profiles_dir=profiles_dir
        )
        with create_adapter(resolved.warehouse, project_dir=project.project_dir) as adapter:
            if model not in adapter.list_tables():
                raise ShareRefused(
                    f"there is no `{model}` table. Drafting is off until you turn it on "
                    "(models/findings_draft.yml says how) and run `stel run`"
                )
            rows = adapter.read_table(model)
    except ProfileError as error:
        raise ConfigClickError(str(error)) from error
    except AdapterError as error:
        raise ConfigClickError(str(error)) from error
    if "session_id" not in rows.columns or DRAFT_COLUMN not in rows.columns:
        raise ShareRefused(
            f"`{model}` is not a findings draft: it needs the columns `session_id` and "
            f"`{DRAFT_COLUMN}`"
        )
    drafts = [
        text
        for found, text in zip(rows["session_id"], rows[DRAFT_COLUMN], strict=True)
        if found == session_id
    ]
    if not drafts:
        raise ShareRefused(
            f"`{model}` has no draft for session {session_id}. Add its id to "
            "sql/findings_draft_inputs.sql and run `stel run`"
        )
    draft = drafts[0]
    if not isinstance(draft, str) or not draft.strip():
        raise ShareRefused(f"the model wrote nothing for session {session_id}")
    return draft


def format_time(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d %H:%M UTC")


def _personal_project(project_dir: Path) -> _Project:
    config, sources, _models = load_project(project_dir)
    if not config.personal:
        raise ConfigClickError(
            "`stel share` proposes notes from a personal project, one with `personal: true` "
            "in stel_project.yml. In a group's project, `sharing.yml` is the group's own policy"
        )
    return _Project(project_dir=project_dir, config=config, sources=sources)


def _prepare_session(
    project: _Project,
    refs: Mapping[NoteId, DocumentRef],
    *,
    transcript: NoteId,
    findings: NoteId | None,
    title: str | None,
    access_groups: tuple[str, ...],
    org_policy: OrgPolicyOptions,
    not_a_credential: str | None,
    now: datetime,
) -> Preview:
    document = _landed_document(refs, transcript)
    if findings is None:
        if title is None:
            raise ConfigClickError(
                "sharing a transcript needs --title: it has no heading to take one from"
            )
        note = _transcript_note(transcript, document, title)
    else:
        note = _read_note(refs, findings, title=title)
        _require_findings(note, document)
    sources, share = _session_share(refs, transcript, findings, document)
    return _prepare(
        project,
        note,
        session=share,
        access_groups=access_groups,
        source_context_ids=sources,
        org_policy=org_policy,
        not_a_credential=not_a_credential,
        now=now,
    )


def _transcript_note(transcript: NoteId, document: TranscriptDocument, title: str) -> Note:
    return Note(id=transcript, title=title.strip(), body=document.text, lines_before_body=0)


def _require_findings(note: Note, document: TranscriptDocument) -> None:
    try:
        check_exchanges(
            parse_findings(note.body), [exchange.ordinal for exchange in document.exchanges]
        )
    except FindingsError as error:
        counted = (
            f". Lines are counted below the note's frontmatter, which is "
            f"{note.lines_before_body} line(s)"
            if note.lines_before_body
            else ""
        )
        raise ShareRefused(f"{note.id} cannot be shared: {error}{counted}") from None


def _landed_document(refs: Mapping[NoteId, DocumentRef], transcript: NoteId) -> TranscriptDocument:
    ref = refs.get(transcript)
    if ref is None:
        raise ShareRefused(
            f"{transcript} is not there, or its source's `file_pattern` does not match it"
        )
    document = _read_transcript(ref)
    if document is None:
        raise ShareRefused(
            f"{transcript} is not a landed transcript that this stel can read. "
            "`stel transcripts sync` writes them"
        )
    return document


def _read_transcript(ref: DocumentRef) -> TranscriptDocument | None:
    """One landed document, through the source's no-follow read. None when it
    cannot be read as one; why is not said, because the reason could quote it."""
    with tempfile.TemporaryDirectory(prefix="stel-share-") as work_dir:
        try:
            copy = LocalDocumentSource().fetch(ref, Path(work_dir))
            return TranscriptDocument.model_validate_json(copy.read_bytes())
        except (SourceError, OSError, ValidationError):
            return None


def _session_share(
    refs: Mapping[NoteId, DocumentRef],
    transcript: NoteId,
    findings: NoteId | None,
    document: TranscriptDocument,
) -> tuple[tuple[str, ...], SessionShare]:
    """The session's sources, or the gap that refuses the share."""
    folder = posixpath.dirname(transcript.relative_path)

    def named(session_id: str) -> NoteId:
        # `sync` names a landed document by its harness and session id.
        name = f"{document.harness}-{session_id}.json"
        return NoteId(transcript.source, posixpath.join(folder, name))

    def landed(session_id: str) -> TranscriptDocument | None:
        ref = refs.get(named(session_id))
        return None if ref is None else _involved_document(ref)

    def share(documents: int | None, gap: str | None, facts: SessionFacts) -> SessionShare:
        return SessionShare(
            session_id=document.session_id,
            session_group_id=document.session_group_id,
            content="transcript" if findings is None else "findings",
            transcript=transcript,
            findings=findings,
            documents=documents,
            gap=gap,
            facts=facts,
        )

    # A subagent's document found by its name joins in even if the session does
    # not name it, so the union can only grow.
    subagents = named(f"{document.session_id}-agent-").relative_path.removesuffix(".json")
    try:
        also = [
            _involved_document(ref)
            for note_id, ref in sorted(refs.items(), key=lambda item: item[0].relative_path)
            if note_id.source == transcript.source
            and note_id.relative_path.startswith(subagents)
            and note_id.relative_path.endswith(".json")
        ]
        found = session_sources(document, landed=landed, also=also)
    except SourcesNotRecorded as error:
        # The same documents hold the facts, so a gap in one is a gap in both.
        return (), share(None, str(error), unknown_facts("see Sources"))
    if len(found.context_ids) > MAX_SOURCES:
        raise ShareRefused(
            f"this session used {len(found.context_ids):,} group records, and a share carries "
            f"at most {MAX_SOURCES:,}"
        )
    return found.context_ids, share(found.documents, None, found.facts)


def _involved_document(ref: DocumentRef) -> TranscriptDocument:
    document = _read_transcript(ref)
    if document is None:
        raise SourcesNotRecorded(
            "the landed document of a subagent or thread of this session cannot be read, so "
            "what it read is not on record. Run `stel transcripts sync --include-subagents` "
            "and build the project"
        )
    return document


def _prepare(
    project: _Project,
    note: Note,
    *,
    session: SessionShare | None,
    access_groups: tuple[str, ...],
    source_context_ids: tuple[str, ...] | None,
    org_policy: OrgPolicyOptions,
    not_a_credential: str | None,
    now: datetime,
) -> Preview:
    _require_shareable_text(note.id, note.title, note.body)
    errors: list[str] = []
    person = _load_person_policy(project.project_dir / SHARING_POLICY_FILENAME, errors)
    org = _org_policy(project, org_policy, now=now)
    if org.reason is not None:
        errors.append(org.reason)
    if session is not None and session.gap is not None:
        errors.append(session.gap)
    verdict = evaluate_share(
        ShareFacts(
            kind="document" if session is None else "session",
            content=None if session is None else session.content,
            session_id=None if session is None else session.session_id,
            session_group_id=None if session is None else session.session_group_id,
            repositories=None if session is None else session.facts.repositories,
            workflows=None if session is None else session.facts.workflows,
            # Running this command for this note or session, in this form, is
            # the consent. The person's own `deny` and `hold` rules still apply.
            explicit_consent=True,
            is_public=False,
            access_groups=access_groups,
            sources=_sources_known_here(session),
        ),
        person=person,
        org=org.policy,
    )
    try:
        redacted = redact_share(note.title, note.body, extra=verdict.redact)
    except ShareRedactionError as error:
        raise ShareRefused(str(error)) from error
    _require_shareable_text(note.id, redacted.title, redacted.body)
    stated = None if session is None else _facts_to_state(session.facts, org.policy)
    content_hash = _content_hash(
        session,
        title=redacted.title,
        body=redacted.body,
        access_groups=access_groups,
        source_context_ids=source_context_ids,
        stated=stated,
    )
    # Before a `Preview` exists, so that nothing can print the text it refused.
    try:
        cleared = screen_share(
            original=(note.title, note.body),
            redacted=(redacted.title, redacted.body),
            content_hash=content_hash,
            not_a_credential=not_a_credential,
            body_name=_body_name(session),
            lines_before_body=note.lines_before_body,
        )
    except CredentialError as error:
        raise ShareRefused(f"{note.id} cannot be shared: {error}") from None
    return Preview(
        note=note,
        session=session,
        title=redacted.title,
        body=redacted.body,
        access_groups=access_groups,
        source_context_ids=source_context_ids,
        stated=stated,
        content_hash=content_hash,
        replaced=redacted.replaced,
        cleared=cleared,
        verdict=verdict,
        org_policy_source=org.source,
        policy_errors=tuple(errors),
    )


def _facts_to_state(
    facts: SessionFacts, org: SharingPolicy | PolicyUnavailable
) -> StatedFacts | None:
    """What the group needs to check its own rules, and nothing it does not ask
    for: a repository or a command can be the person's own business."""
    if isinstance(org, PolicyUnavailable):
        return None
    repositories = facts.repositories if org.sessions_matched_on("repo") else None
    workflows = facts.workflows if org.sessions_matched_on("workflow") else None
    if repositories is None and workflows is None:
        return None
    return StatedFacts(repositories=repositories, workflows=workflows)


def _sources_known_here(session: SessionShare | None) -> tuple[()] | None:
    """What this side tells the evaluator about sources. Ids are not resolved
    on a person's machine: the group checks them against its own records.

    None for a note, which claims nothing, and for a session with a gap, which
    the evaluator then refuses. Empty for a session whose set is complete, so
    that the evaluator does not refuse it for a gap it does not have.
    """
    if session is None or session.gap is not None:
        return None
    return ()


def _body_name(session: SessionShare | None) -> str:
    return "transcript" if session is not None and session.content == "transcript" else "note"


def _content_hash(
    session: SessionShare | None,
    *,
    title: str,
    body: str,
    access_groups: tuple[str, ...],
    source_context_ids: tuple[str, ...] | None,
    stated: StatedFacts | None,
) -> str:
    if session is None:
        return share_content_hash(
            title=title,
            body=body,
            access_groups=access_groups,
            source_context_ids=source_context_ids,
        )
    if session.content == "findings":
        try:
            parse_findings(body)
        except FindingsError:
            raise ShareRefused(
                "redaction changed a line that names a finding's exchanges, so the file would "
                "no longer say what each finding rests on. Reword that line"
            ) from None
    return session_share_content_hash(
        content=session.content,
        session_id=session.session_id,
        session_group_id=session.session_group_id,
        title=title,
        body=body,
        access_groups=access_groups,
        source_context_ids=source_context_ids or (),
        stated=stated,
    )


def _load_person_policy(
    path: Path, errors: list[str]
) -> SharingPolicy | PolicyUnavailable:
    try:
        return load_sharing_policy(path, layer="person")
    except SharingPolicyError as error:
        errors.append(str(error))
        return PolicyUnavailable(error.problem)


def _org_policy(project: _Project, options: OrgPolicyOptions, *, now: datetime) -> OrgPolicy:
    if options.path is not None:
        return org_policy_from_file(options.path)
    try:
        profile = resolve_profile(
            project.config,
            project.project_dir,
            target=options.target,
            profiles_dir=options.profiles_dir,
        )
    except ProfileError as error:
        raise ConfigClickError(str(error)) from error
    if profile.mcp_upstream is None:
        return OrgPolicy(
            policy=PolicyUnavailable("missing"),
            source="none",
            reason=(
                "No org policy. Pass the group's own `sharing.yml` with --org-policy, or "
                "name the group's server as `mcp-upstream` in profiles.yml"
            ),
        )
    return org_policy_from_server(
        profile.mcp_upstream, project_dir=project.project_dir, now=now
    )


def _require_allowed(preview: Preview) -> None:
    if preview.refusals:
        reasons = "\n".join(f"  {reason}" for reason in preview.refusals)
        raise ShareRefused(f"{preview.note.id} cannot be shared:\n{reasons}")


def _require_shareable_text(note_id: NoteId, title: str, body: str) -> None:
    problem = text_problem(title, body)
    if problem is not None:
        raise ShareRefused(f"{note_id} cannot be shared: {problem}")


def _discover(project: _Project) -> dict[NoteId, DocumentRef]:
    try:
        return discover_notes(project.sources, project.project_dir)
    except SourceRootError as error:
        raise ShareRefused(str(error)) from error


def _note_id(project: _Project, note: Path) -> NoteId:
    note_id = note_id_for(note, project.sources, project.project_dir)
    if note_id is None:
        raise ShareRefused(f"{note} is not in the folder of any local source of this project")
    return note_id


def _require_note(project: _Project, note_id: NoteId, *, title: str | None) -> Note:
    return _read_note(_discover(project), note_id, title=title)


def _read_note(refs: Mapping[NoteId, DocumentRef], note_id: NoteId, *, title: str | None) -> Note:
    ref = refs.get(note_id)
    if ref is None:
        raise ShareRefused(
            f"{note_id} is not there, or its source's `file_pattern` does not match it"
        )
    try:
        return read_note(note_id, ref, title=title)
    except (NoteError, SourceError) as error:
        raise ShareRefused(f"{note_id} cannot be shared: {error}") from error


def _checked_groups(access_groups: tuple[str, ...]) -> tuple[str, ...]:
    try:
        return tuple(sorted(set(_ACCESS_GROUPS.validate_python(access_groups))))
    except ValidationError:
        raise ConfigClickError(
            "--access-group must not be blank, or start or end with a space"
        ) from None


def _checked_sources(source_context_ids: tuple[str, ...]) -> tuple[str, ...] | None:
    if not all(is_stable_id(value) for value in source_context_ids):
        raise ConfigClickError(
            "--source takes a context id, 32 lowercase hexadecimal characters, as "
            "`search_context` returns it"
        )
    return tuple(sorted(set(source_context_ids))) or None


def _ledger(project_dir: Path) -> Ledger:
    try:
        return read_ledger(project_dir)
    except LedgerError as error:
        raise ConfigClickError(str(error)) from error


def _save(project_dir: Path, ledger: Ledger) -> None:
    try:
        write_ledger(project_dir, ledger)
    except (LedgerError, OSError) as error:
        detail = str(error) if isinstance(error, LedgerError) else type(error).__name__
        raise click.ClickException(f"Could not save the share ledger: {detail}") from error


def _write_new(output: Path, document: BaseModel) -> None:
    _write_new_bytes(output, document.model_dump_json(indent=2).encode("utf-8") + b"\n")


def _write_new_bytes(output: Path, content: bytes) -> None:
    """Create the file, owner-only. Refuses an existing path, a link included."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        descriptor = os.open(output, flags, 0o600)
    except FileExistsError:
        raise ConfigClickError(f"{output} already exists. Choose another --output") from None
    except OSError as error:
        raise ConfigClickError(f"Could not create {output} ({type(error).__name__})") from error
    try:
        with os.fdopen(descriptor, "wb") as target:
            target.write(content)
    except BaseException:
        output.unlink(missing_ok=True)
        raise
