"""Wrap every extracted note in an agent_context/v1 registry row.

The contract carries what an agent needs to cite a passage: a stable document
id, a version, dates, and an access policy. `project_document_registry_row`
computes the ids and fingerprints; this file decides what a note's title, date
and policy are.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import PurePath
from typing import Any

import polars as pl

from stel.agent_context import empty_agent_context_frame, project_document_registry_row

# The directory `sources/notes.yml` reads, as citations should name it.
_NOTES_DIR = "notes"

# Every row belongs to this tenant and is not public. `stel search` on this
# machine reads the index directly. A caller of `stel mcp serve` has to hold
# the same tenant (`STEL_MCP_TENANT_ID=personal`) to read a note, so a server
# started without it, or reached by someone else, returns nothing.
TENANT_ID = "personal"

_TITLE_HEADING = re.compile(r"^# (.+)$", re.MULTILINE)

# Columns added on top of the contract. `text` is what `passages` chunks.
_EXTRA_FIELDS: dict[str, pl.DataType] = {
    "title": pl.String(),
    "text": pl.String(),
}


def _schema() -> dict[str, pl.DataType]:
    # Built from the contract rather than inferred, so an optional column
    # that happens to be all-null keeps its declared type.
    return {
        **dict(empty_agent_context_frame("document_registry").schema),
        **_EXTRA_FIELDS,
    }


def _instant(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _title(body: str, relative_path: PurePath) -> str:
    """The first `# ` heading, or the file name for a note without one."""
    heading = _TITLE_HEADING.search(body)
    if heading is not None and heading.group(1).strip():
        return heading.group(1).strip()
    return relative_path.stem


def run(deps: dict[str, pl.DataFrame]) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for note in deps["raw_notes"].iter_rows(named=True):
        # `source_path` is the note's path within `notes/`. The whole path,
        # not the file name, is the key: two folders may each hold a
        # `todo.md`.
        relative_path = PurePath(PurePath(str(note["source_path"])).as_posix())
        source_key = relative_path.with_suffix("").as_posix()
        body = str(note["body"])
        # A note carries no date of its own, so the row is dated from when
        # stel read this version of it. An unchanged note is not re-read, so
        # the date does not move between runs.
        at = _instant(str(note["extracted_at"]))
        row = project_document_registry_row(
            text=body,
            source_system="notes",
            source_key=source_key,
            source_version=str(note["content_hash"]),
            source_uri=f"{_NOTES_DIR}/{relative_path.as_posix()}",
            upstream_unique_id="model.__PROJECT_NAME__.raw_notes",
            invocation_id="personal-v1",
            recorded_from=at,
            ingested_at=at,
            materialized_at=at,
            valid_from=at,
            tenant_id=TENANT_ID,
            is_public=False,
            authorization_resolved=True,
            classification="personal",
            policy_ref=f"notes:{source_key}",
            policy_version="v1",
            source_observed_at=at,
            parser_identity="notes:v1",
            transform_identity="personal-registry:v1",
            schema_fingerprint="personal-registry-v1",
        )
        row.update(title=_title(body, relative_path), text=body)
        rows.append(row)
    return pl.DataFrame(rows, schema=_schema())
