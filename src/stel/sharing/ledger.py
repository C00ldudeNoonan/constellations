"""What this person has proposed and shared (issue #1064, ADR-0087).

One JSON file in the personal project, outside `target/`: `stel clean` deletes
what is there, and a lost `origin_id` would make the next share of a note a
second document that the first cannot be withdrawn through. It holds names,
hashes, titles given with `--title`, and times, never a note's text.

A shared session is kept beside the notes (issue #1115, ADR-0093). The file is
`share_ledger/v2` once it holds one, so a stel that knows only notes refuses it
and does not drop the session by writing the file back.
"""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from ..config.sharing import SessionContent, SessionId
from ..paths import is_link
from .notes import NoteId
from .private_files import PRIVATE_DIR, write_private
from .submission import HexId

LEDGER_VERSION = "share_ledger/v1"
SESSION_LEDGER_VERSION = "share_ledger/v2"
LEDGER_PATH = PRIVATE_DIR / "shares.json"


class LedgerError(Exception):
    pass


class _LedgerModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, hide_input_in_errors=True)


class Proposal(_LedgerModel):
    """The exact content the person accepted, by its hashes."""

    content_hash: str
    original_hash: str
    title_option: str | None
    access_groups: Annotated[tuple[str, ...], Field(min_length=1)]
    source_context_ids: tuple[str, ...] | None
    proposed_at: AwareDatetime


class Sent(_LedgerModel):
    proposal: Proposal
    sent_at: AwareDatetime
    withdrawn_at: AwareDatetime | None


class ShareRecord(_LedgerModel):
    origin_id: HexId
    source: str
    relative_path: str
    pending: Proposal | None
    sent: Sent | None

    @property
    def note_id(self) -> NoteId:
        return NoteId(self.source, self.relative_path)


class SessionRecord(_LedgerModel):
    """One form of one session: its findings, or its transcript."""

    session_id: SessionId
    session_group_id: SessionId | None
    content: SessionContent
    # The landed transcript, as the project names it.
    source: str
    relative_path: str
    # The findings file. None for a transcript, which is its own text.
    findings_source: str | None
    findings_path: str | None
    pending: Proposal | None
    sent: Sent | None

    @model_validator(mode="after")
    def _findings_name_their_file(self) -> Self:
        named = self.findings_source is not None and self.findings_path is not None
        if named != (self.content == "findings"):
            raise ValueError("findings name their file, and a transcript names none")
        return self

    @property
    def transcript_id(self) -> NoteId:
        return NoteId(self.source, self.relative_path)

    @property
    def findings_id(self) -> NoteId | None:
        if self.findings_source is None or self.findings_path is None:
            return None
        return NoteId(self.findings_source, self.findings_path)


class Ledger(_LedgerModel):
    version: Literal["share_ledger/v1", "share_ledger/v2"] = LEDGER_VERSION
    shares: tuple[ShareRecord, ...] = ()
    sessions: tuple[SessionRecord, ...] = ()

    @model_validator(mode="after")
    def _sessions_need_their_version(self) -> Self:
        if self.sessions and self.version != SESSION_LEDGER_VERSION:
            raise ValueError(f"sessions need {SESSION_LEDGER_VERSION}")
        return self

    def find(self, note_id: NoteId) -> ShareRecord | None:
        return next((record for record in self.shares if record.note_id == note_id), None)

    def with_record(self, record: ShareRecord) -> Ledger:
        """This ledger with `record` in place of the one for the same share."""
        return _ledger((*self.without(record).shares, record), self.sessions)

    def without(self, record: ShareRecord) -> Ledger:
        return _ledger(
            tuple(item for item in self.shares if item.origin_id != record.origin_id),
            self.sessions,
        )

    def find_session(self, session_id: str, content: SessionContent) -> SessionRecord | None:
        return next(
            (
                record
                for record in self.sessions
                if record.session_id == session_id and record.content == content
            ),
            None,
        )

    def with_session(self, record: SessionRecord) -> Ledger:
        """This ledger with `record` in place of the one for the same form of
        the same session."""
        kept = tuple(
            item
            for item in self.sessions
            if (item.session_id, item.content) != (record.session_id, record.content)
        )
        return _ledger(self.shares, (*kept, record))

    def without_session(self, session_id: str) -> Ledger:
        """This ledger with no form of the session in it."""
        return _ledger(
            self.shares, tuple(item for item in self.sessions if item.session_id != session_id)
        )


def _ledger(shares: tuple[ShareRecord, ...], sessions: tuple[SessionRecord, ...]) -> Ledger:
    # v1 while it holds notes only, so an older stel still reads it.
    return Ledger(
        version=SESSION_LEDGER_VERSION if sessions else LEDGER_VERSION,
        shares=shares,
        sessions=sessions,
    )


def read_ledger(project_dir: Path) -> Ledger:
    path = project_dir / LEDGER_PATH
    _refuse_links(path)
    if not path.exists():
        return Ledger()
    try:
        return Ledger.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        # Never replaced with an empty one: that would lose every origin_id.
        raise LedgerError(
            f"Could not read the share ledger {path} ({type(error).__name__}). Restore it "
            "from a backup; without it stel cannot tell what you have shared"
        ) from None


def write_ledger(project_dir: Path, ledger: Ledger) -> None:
    """Replace the ledger in one step, readable by its owner only."""
    path = project_dir / LEDGER_PATH
    _refuse_links(path)
    write_private(path, ledger.model_dump_json(indent=2).encode("utf-8"))


def _refuse_links(path: Path) -> None:
    for part in (path.parent, path):
        if is_link(part):
            raise LedgerError(f"Refusing to use the share ledger through a link: {part}")
