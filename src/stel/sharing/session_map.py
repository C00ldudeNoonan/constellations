"""The group's session map: which shared sessions used which group records
(issue #1146, ADR-0108).

A share of a session carries every group record the session used. Those lists are
the whole map: a share holds no file, repository or time of the session, so the
map has none either, and two sessions are joined only by a record both used.

The rows go out through `get_entity_neighbors`, which decides again for each
reader and each request. An edge is asserted by the share's first passage, so it
needs the share, and its other end is a `context_record`, so it needs that too.

Nothing here filters by how many sessions used a record. A record that appeared
only when a second session used it would tell a reader that there is a session
they cannot see.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from ..agent_context import (
    CONTEXT_RECORD_NAME,
    CONTEXT_RECORD_NAMESPACE,
    context_record_key,
    project_context_entity_edge,
    project_entity_link,
)
from ..hashing import canonical_fingerprint
from .reach import SOURCES_COLUMN

log = logging.getLogger(__name__)

SESSION_NAMESPACE = "stel"
SESSION_NAME = "shared_session"

_SESSION_KINDS = ("findings", "transcript")
_SESSION_KEY_DOMAIN = "stel-shared-session"


@dataclass(frozen=True)
class _Session:
    key: str
    sources: tuple[str, ...]
    # The share's passages in order, as `document_chunks` holds them.
    passages: tuple[Mapping[str, Any], ...]


def session_link_rows(
    landed: Iterable[Mapping[str, Any]],
    *,
    published: Iterable[Mapping[str, Any]],
    passages: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """`context_entity_links` rows that name the session of each passage, so that
    a search hit says where a walk of the map can start.

    `landed` is every landed share, `published` the document registry built with
    `permitted_shares`, and `passages` the chunks of that registry. A landed share
    that is not in the registry is left out: the policy refuses it.
    """
    return [
        project_entity_link(
            context_id=str(passage["context_id"]),
            entity_namespace=SESSION_NAMESPACE,
            entity_name=SESSION_NAME,
            canonical_id=session.key,
            relationship_type="found_in",
            link_method="share:v1",
            recorded_from=passage["recorded_from"],
        )
        for session in _sessions(landed, published, list(passages))
        for passage in session.passages
    ]


def session_edge_rows(
    landed: Iterable[Mapping[str, Any]],
    *,
    published: Iterable[Mapping[str, Any]],
    passages: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """`context_entity_edges` rows: a session `used` a record. Takes what
    `session_link_rows` takes.

    A source that is not in `passages` now is left out. It was taken back, is no
    longer allowed, or was edited and so has another id.
    """
    chunks = list(passages)
    present = {str(chunk["context_id"]) for chunk in chunks}
    return [
        project_context_entity_edge(
            context_id=str(session.passages[0]["context_id"]),
            relation_id=f"used:{source}",
            relation_type="used",
            directed=True,
            subject_namespace=SESSION_NAMESPACE,
            subject_name=SESSION_NAME,
            subject_canonical_id=session.key,
            object_namespace=CONTEXT_RECORD_NAMESPACE,
            object_name=CONTEXT_RECORD_NAME,
            object_canonical_id=context_record_key(source),
            # No `valid_from`: a share does not say when the session used it.
            recorded_from=session.passages[0]["recorded_from"],
        )
        for session in _sessions(landed, published, chunks)
        for source in session.sources
        if source in present
    ]


def _sessions(
    landed: Iterable[Mapping[str, Any]],
    published: Iterable[Mapping[str, Any]],
    passages: Iterable[Mapping[str, Any]],
) -> Iterator[_Session]:
    documents = {str(row["source_key"]): str(row["document_id"]) for row in published}
    by_document: dict[str, list[Mapping[str, Any]]] = {}
    for passage in passages:
        by_document.setdefault(str(passage["document_id"]), []).append(passage)
    for row in landed:
        if row["kind"] not in _SESSION_KINDS:
            continue
        document_id = documents.get(str(row["share_id"]))
        own = by_document.get(document_id or "")
        if not own:
            continue
        yield _Session(
            key=_session_key(row),
            sources=_sources(row),
            passages=tuple(sorted(own, key=lambda passage: passage["chunk_index"])),
        )


def _session_key(row: Mapping[str, Any]) -> str:
    # Not the session's own id, which readers have no use for. The owner is in it
    # because the id is the sender's claim: nobody can attach their share to
    # another person's session by naming it.
    return canonical_fingerprint(
        {"owner_subject": str(row["owner_subject"]), "session_id": str(row["origin_id"])},
        domain=_SESSION_KEY_DOMAIN,
    )


def _sources(row: Mapping[str, Any]) -> tuple[str, ...]:
    value = row.get(SOURCES_COLUMN)
    if value is None:
        # A session's row always has the list, so the model did not read it.
        log.warning(
            "share %s is on the session map without the records it used: its row has no `%s`. "
            "Add it to the fields of the model that reads `stel_shares`, and build that model "
            "with --full-refresh",
            row["share_id"],
            SOURCES_COLUMN,
        )
        return ()
    # Extraction stores a list as its JSON text.
    values = json.loads(value) if isinstance(value, str) else value
    return tuple(sorted(set(values)))
