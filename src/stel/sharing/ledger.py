"""What this person has proposed and shared (issue #1064, ADR-0087).

One JSON file in the personal project, outside `target/`: `stel clean` deletes
what is there, and a lost `origin_id` would make the next share of a note a
second document that the first cannot be withdrawn through. It holds names,
hashes, titles given with `--title`, and times, never a note's text.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from ..paths import is_link
from .notes import NoteId
from .submission import HexId

LEDGER_VERSION = "share_ledger/v1"
LEDGER_PATH = Path(".stel") / "shares.json"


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


class Ledger(_LedgerModel):
    version: Literal["share_ledger/v1"] = LEDGER_VERSION
    shares: tuple[ShareRecord, ...] = ()

    def find(self, note_id: NoteId) -> ShareRecord | None:
        return next((record for record in self.shares if record.note_id == note_id), None)

    def with_record(self, record: ShareRecord) -> Ledger:
        """This ledger with `record` in place of the one for the same share."""
        return Ledger(shares=(*self.without(record).shares, record))

    def without(self, record: ShareRecord) -> Ledger:
        return Ledger(
            shares=tuple(item for item in self.shares if item.origin_id != record.origin_id)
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
    path.parent.mkdir(mode=0o700, exist_ok=True)
    ignore = path.parent / ".gitignore"
    if not ignore.exists(follow_symlinks=False):
        # It names private notes, and a personal project may be a git repository.
        ignore.write_text("*\n", encoding="utf-8")
    # `mkstemp` creates the file with owner-only permissions.
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix="shares-", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(ledger.model_dump_json(indent=2).encode("utf-8"))
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _refuse_links(path: Path) -> None:
    for part in (path.parent, path):
        if is_link(part):
            raise LedgerError(f"Refusing to use the share ledger through a link: {part}")
