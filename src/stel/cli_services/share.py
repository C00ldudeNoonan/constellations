"""`stel share` operations (issue #1064, ADR-0083 and ADR-0087).

A share leaves this machine as one file that the person hands over. Every path
to that file goes through `_prepare`, which evaluates both policies, redacts and
looks for credentials, so the dry run and the file cannot differ.

These are CLI steps and must not become MCP tools: an agent that has read a
hostile document could then submit whatever it holds (ADR-0087).
"""
from __future__ import annotations

import os
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import click
from pydantic import TypeAdapter, ValidationError

from ..agent_context import is_stable_id
from ..config import load_project
from ..config.project import ProjectConfig
from ..config.sharing import (
    SHARING_POLICY_FILENAME,
    AccessGroup,
    SharingPolicy,
    SharingPolicyError,
    load_sharing_policy,
)
from ..config.source import SourceConfig
from ..profile import ProfileError, resolve_profile
from ..sharing.credentials import CredentialError, CredentialFinding, screen_share
from ..sharing.evaluate import PolicyUnavailable, ShareFacts, ShareVerdict, evaluate_share
from ..sharing.ledger import (
    Ledger,
    LedgerError,
    Proposal,
    Sent,
    ShareRecord,
    read_ledger,
    write_ledger,
)
from ..sharing.notes import Note, NoteError, NoteId, discover_notes, note_id_for, read_note
from ..sharing.org_policy import OrgPolicy, org_policy_from_file, org_policy_from_server
from ..sharing.redaction import ShareRedactionError, redact_share
from ..sharing.submission import (
    ClearedFindings,
    ClearedShareSubmission,
    ShareSubmission,
    ShareWithdrawal,
    share_content_hash,
    text_problem,
)
from ..sources import DocumentRef, SourceError, SourceRootError
from .context import ConfigClickError

# ADR-0083's starting point, not a measurement.
HOLD = timedelta(hours=24)

_ACCESS_GROUPS = TypeAdapter(tuple[AccessGroup, ...])


class ShareRefused(click.ClickException):
    """A share that may not go ahead. Exits 1; nothing was written."""


@dataclass(frozen=True)
class Preview:
    """One share as it would leave: `title` and `body` are what the file holds."""

    note: Note
    title: str
    body: str
    access_groups: tuple[str, ...]
    source_context_ids: tuple[str, ...] | None
    content_hash: str
    replaced: Mapping[str, int]
    # What looks like a credential and the person said is not one.
    cleared: tuple[CredentialFinding, ...]
    verdict: ShareVerdict
    org_policy_source: str
    # Why a policy could not be used, in the loader's words.
    policy_errors: tuple[str, ...]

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
    record: ShareRecord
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
        access_groups=_checked_groups(access_groups),
        source_context_ids=_checked_sources(source_context_ids),
        org_policy=org_policy,
        not_a_credential=not_a_credential,
        now=now,
    )


def propose_share(
    project_dir: Path, preview: Preview, *, title: str | None, accept: str, now: datetime
) -> ShareRecord:
    """Start the hold for exactly what `accept` names."""
    _require_allowed(preview)
    if accept != preview.content_hash:
        raise ShareRefused(
            f"--accept names other content than this. The hash of what is shown now is "
            f"{preview.content_hash}. Read it again before accepting it"
        )
    ledger = _ledger(project_dir)
    known = ledger.find(preview.note.id)
    record = ShareRecord(
        origin_id=secrets.token_hex(16) if known is None else known.origin_id,
        source=preview.note.id.source,
        relative_path=preview.note.id.relative_path,
        pending=Proposal(
            content_hash=preview.content_hash,
            original_hash=preview.note.original_hash,
            title_option=title,
            access_groups=preview.access_groups,
            source_context_ids=preview.source_context_ids,
            proposed_at=now,
        ),
        sent=None if known is None else known.sent,
    )
    _save(project_dir, ledger.with_record(record))
    return record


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
    if current.original_hash != proposal.original_hash:
        raise ShareRefused(
            f"{note_id} was edited after you proposed it. Propose it again to share the new text"
        )
    ready_at = proposal.proposed_at + HOLD
    if now < ready_at:
        raise ShareRefused(
            f"{note_id} is on hold until {format_time(ready_at)}. Run this again after that, "
            "or `stel share withdraw` to cancel it"
        )
    preview = _prepare(
        project,
        current,
        access_groups=proposal.access_groups,
        source_context_ids=proposal.source_context_ids,
        org_policy=org_policy,
        # Asked for again, not remembered: the ledger holds no such decision.
        not_a_credential=not_a_credential,
        now=now,
    )
    _require_allowed(preview)
    if preview.content_hash != proposal.content_hash:
        raise ShareRefused(
            f"{note_id} is redacted differently now than when you proposed it, so this is not "
            "the text you accepted. Propose it again"
        )
    if preview.verdict.decision == "hold" and not release_hold:
        held_by = (*preview.verdict.person.policy_refs, *preview.verdict.org.policy_refs)
        raise ShareRefused(
            f"a `hold` rule applies ({', '.join(held_by)}). Add --release-hold to send it anyway"
        )

    _write_new(output, _submission(preview, origin_id=record.origin_id, now=now))
    # After the file: if this fails, sending again writes the same content.
    sent = Sent(proposal=proposal, sent_at=now, withdrawn_at=None)
    _save(
        project_dir, ledger.with_record(record.model_copy(update={"pending": None, "sent": sent}))
    )
    return SentShare(preview=preview, output=output)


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
    if not preview.cleared:
        return plain
    lines = {found.line for found in preview.cleared if found.line is not None}
    return ClearedShareSubmission(
        **plain.model_dump(exclude={"version"}),
        not_a_credential=ClearedFindings(
            title=any(found.line is None for found in preview.cleared),
            body_lines=tuple(sorted(lines)),
        ),
    )


def withdraw_share(
    project_dir: Path, *, share: str, output: Path | None, now: datetime
) -> Withdrawn:
    """Cancel a proposal, and take back what was shared when `output` is given."""
    project = _personal_project(project_dir)
    ledger = _ledger(project_dir)
    # By id too: a note's source may have left the project since.
    record = next((item for item in ledger.shares if item.origin_id == share), None)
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


def share_status(project_dir: Path) -> list[ShareStatus]:
    project = _personal_project(project_dir)
    ledger = _ledger(project_dir)
    if not ledger.shares:
        return []
    refs = _discover(project)
    statuses: list[ShareStatus] = []
    for record in sorted(ledger.shares, key=lambda item: (item.source, item.relative_path)):
        proposal = record.pending or (None if record.sent is None else record.sent.proposal)
        assert proposal is not None  # a record is dropped with its last proposal
        ref = refs.get(record.note_id)
        if ref is None:
            original = "gone"
        else:
            try:
                note = read_note(record.note_id, ref, title=proposal.title_option)
            except (NoteError, SourceError):
                original = "unreadable"
            else:
                same = note.original_hash == proposal.original_hash
                original = "unchanged" if same else "changed"
        ready_at = None if record.pending is None else record.pending.proposed_at + HOLD
        statuses.append(ShareStatus(record=record, original=original, ready_at=ready_at))
    return statuses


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


def _prepare(
    project: _Project,
    note: Note,
    *,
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
    verdict = evaluate_share(
        ShareFacts(
            kind="document",
            content=None,
            session_id=None,
            session_group_id=None,
            # Running this command for this note is the consent. The person's
            # own `deny` and `hold` rules still apply.
            explicit_consent=True,
            is_public=False,
            access_groups=access_groups,
            # Declared ids are not resolved here, so nothing is claimed about
            # them. The group checks them against its own records on arrival.
            sources=None,
        ),
        person=person,
        org=org.policy,
    )
    try:
        redacted = redact_share(note.title, note.body, extra=verdict.redact)
    except ShareRedactionError as error:
        raise ShareRefused(str(error)) from error
    _require_shareable_text(note.id, redacted.title, redacted.body)
    content_hash = share_content_hash(
        title=redacted.title,
        body=redacted.body,
        access_groups=access_groups,
        source_context_ids=source_context_ids,
    )
    # Before a `Preview` exists, so that nothing can print the text it refused.
    try:
        cleared = screen_share(
            original=(note.title, note.body),
            redacted=(redacted.title, redacted.body),
            content_hash=content_hash,
            not_a_credential=not_a_credential,
            body_name="note",
            lines_before_body=note.lines_before_body,
        )
    except CredentialError as error:
        raise ShareRefused(f"{note.id} cannot be shared: {error}") from None
    return Preview(
        note=note,
        title=redacted.title,
        body=redacted.body,
        access_groups=access_groups,
        source_context_ids=source_context_ids,
        content_hash=content_hash,
        replaced=redacted.replaced,
        cleared=cleared,
        verdict=verdict,
        org_policy_source=org.source,
        policy_errors=tuple(errors),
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
    ref = _discover(project).get(note_id)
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


def _write_new(
    output: Path, document: ShareSubmission | ClearedShareSubmission | ShareWithdrawal
) -> None:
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
            target.write(document.model_dump_json(indent=2).encode("utf-8") + b"\n")
    except BaseException:
        output.unlink(missing_ok=True)
        raise
