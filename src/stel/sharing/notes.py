"""The notes a personal project can share, read through its own sources
(issue #1064, ADR-0087).

Only a file one of the project's local sources matches can be shared. That
keeps `stel share` from being a way to send any file on the machine, and the
read goes through the source's no-follow walk and verified copy.
"""
from __future__ import annotations

import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..config.source import SourceConfig
from ..hashing import canonical_fingerprint
from ..paths import resolve_within_project
from ..sources import DocumentRef, LocalDocumentSource, SourceRootError, SourceRootProblem

_SUFFIXES = (".md", ".markdown", ".txt")
_TITLE_HEADING = re.compile(r"^# (.+)$", re.MULTILINE)
# Frozen: kept in the person's ledger, so a changed domain makes every share
# read as edited. Pinned in tests/test_frozen_names.py.
_ORIGINAL_HASH_DOMAIN = "stel-share-original"


class NoteError(Exception):
    """A note that cannot be shared. The message never quotes it."""


@dataclass(frozen=True)
class NoteId:
    """Which note, as the project names it. Stays on this machine."""

    source: str
    relative_path: str

    def __str__(self) -> str:
        return f"{self.source}/{self.relative_path}"


@dataclass(frozen=True)
class Note:
    id: NoteId
    title: str
    body: str
    # Lines of the file above the body, so a line number can be the file's.
    lines_before_body: int

    @property
    def original_hash(self) -> str:
        """The text before redaction, to tell whether the note was edited."""
        return canonical_fingerprint(
            {"title": self.title, "body": self.body}, domain=_ORIGINAL_HASH_DOMAIN
        )


def note_id_for(path: Path, sources: Sequence[SourceConfig], project_dir: Path) -> NoteId | None:
    """The id a path has in this project, whether or not the file still exists."""
    # Resolved to compare names only. The read never follows a link.
    resolved = path.resolve()
    for source in _local(sources):
        root = resolve_within_project(
            source.path,
            project_dir,
            surface=f"Source '{source.name}' path",
            external=source.external,
        )
        if resolved.is_relative_to(root) and resolved != root:
            return NoteId(source.name, resolved.relative_to(root).as_posix())
    return None


def discover_notes(
    sources: Sequence[SourceConfig], project_dir: Path
) -> dict[NoteId, DocumentRef]:
    """Every note in the project's local sources. A source whose folder is not
    there has none: a share names one note, and deletes nothing by absence."""
    notes: dict[NoteId, DocumentRef] = {}
    for source in _local(sources):
        try:
            refs = LocalDocumentSource().discover(source, project_dir)
        except SourceRootError as error:
            if error.problem is not SourceRootProblem.MISSING:
                raise
            continue
        notes.update({NoteId(ref.source_name, ref.relative_path): ref for ref in refs})
    return notes


def read_note(note_id: NoteId, ref: DocumentRef, *, title: str | None) -> Note:
    """Read one note. `title` overrides its first `# ` heading."""
    if Path(ref.relative_path).suffix.lower() not in _SUFFIXES:
        raise NoteError(f"only {', '.join(_SUFFIXES)} notes can be shared")
    with tempfile.TemporaryDirectory(prefix="stel-share-") as work_dir:
        copy = LocalDocumentSource().fetch(ref, Path(work_dir))
        try:
            # `-sig`: a byte order mark would hide the frontmatter fence, and
            # the frontmatter would be shared as body text.
            text = copy.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            raise NoteError("the note is not UTF-8 text") from None
    body = _without_frontmatter(text)
    if title is None:
        heading = _TITLE_HEADING.search(body)
        if heading is None or not heading.group(1).strip():
            # Never the file name: a share does not carry the note's path.
            raise NoteError("the note has no `# ` heading to use as its title; pass --title")
        title = heading.group(1)
    return Note(
        id=note_id,
        title=title.strip(),
        body=body,
        lines_before_body=text.count("\n") - body.count("\n"),
    )


def _local(sources: Sequence[SourceConfig]) -> list[SourceConfig]:
    return [source for source in sources if "://" not in source.path]


def _without_frontmatter(text: str) -> str:
    """The body, by the markdown backend's rule: a `---` first line opens it.

    Unlike the backend, an opened block that never closes is refused. There it
    costs a warning; here it would share the frontmatter.
    """
    lines = text.split("\n")
    fence = lines[0].strip()
    if fence not in ("---", "+++"):
        return text
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == fence:
            return "\n".join(lines[index + 1 :]).lstrip("\n")
    raise NoteError(
        f"the note opens a `{fence}` frontmatter block and never closes it, so stel "
        "cannot tell what to leave out"
    )
