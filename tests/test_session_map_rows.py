"""The rows of the group's session map, from the rows they are made of (issue
#1146, ADR-0108). What a reader is told of them is in test_group_session_map.py."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import polars as pl
import pytest

from stel.agent_context import (
    AgentContextGrain,
    empty_agent_context_frame,
    validate_agent_context_frame,
)
from stel.sharing.session_map import session_edge_rows, session_link_rows

RECORD, GONE = "a" * 32, "b" * 32


def _share(share_id: str, **changes: Any) -> dict[str, Any]:
    return {
        "share_id": share_id,
        "kind": "findings",
        "origin_id": "session-1",
        "owner_subject": "ana",
        "source_context_ids": json.dumps([RECORD]),
        **changes,
    }


def _map(*landed: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Links and edges when every landed share is published, two passages each,
    listed last first."""
    published = [
        {"source_key": row["share_id"], "document_id": f"doc-{row['share_id']}"} for row in landed
    ]
    passages = [
        {
            "document_id": f"doc-{row['share_id']}",
            "context_id": f"{number:031x}{index}",
            "chunk_index": index,
            "recorded_from": datetime(2026, 12, 30, tzinfo=UTC),
        }
        for number, row in enumerate(landed, start=1)
        for index in (1, 0)
    ]
    passages.append({"document_id": "doc-note", "context_id": RECORD, "chunk_index": 0})
    given: dict[str, Any] = {"published": published, "passages": passages}
    return session_link_rows(landed, **given), session_edge_rows(landed, **given)


def test_every_passage_is_linked_and_the_first_asserts_each_edge_once() -> None:
    links, edges = _map(_share("1", source_context_ids=json.dumps([RECORD, GONE, RECORD])))
    assert len(links) == 2 and len({row["entity_id"] for row in links}) == 1
    # `GONE` is no passage of the group now, so nothing names it.
    [edge] = edges
    assert edge["context_id"] == f"{1:031x}0"
    assert edge["object_entity_key"] == f'["string","context:{RECORD}"]'
    assert edge["subject_entity_id"] == links[0]["entity_id"]
    for grain, rows in (
        (AgentContextGrain.CONTEXT_ENTITY_LINKS, links),
        (AgentContextGrain.CONTEXT_ENTITY_EDGES, edges),
    ):
        schema = empty_agent_context_frame(grain).schema
        validate_agent_context_frame(pl.DataFrame(rows, schema=schema), grain)


def test_a_session_is_its_owners_whatever_id_another_sender_claims() -> None:
    links, _ = _map(
        _share("1"),
        _share("2", kind="transcript"),
        _share("3", owner_subject="mallory"),
    )
    findings, transcript, claimed = (links[at]["entity_id"] for at in (0, 2, 4))
    assert findings == transcript != claimed


def test_a_note_and_a_share_that_is_not_published_are_not_sessions_of_the_map() -> None:
    assert _map(_share("1", kind="document")) == ([], [])
    given: dict[str, Any] = {"published": [], "passages": []}
    assert session_link_rows([_share("1")], **given) == []
    assert session_edge_rows([_share("1")], **given) == []


def test_a_row_read_without_its_sources_is_said_and_not_taken_for_none(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A project scaffolded before the map, whose `raw_shares` skips the column."""
    row = _share("1")
    del row["source_context_ids"]
    links, edges = _map(row)
    assert len(links) == 2 and edges == []
    assert "source_context_ids" in caplog.text and "--full-refresh" in caplog.text
    caplog.clear()
    _map(_share("1", source_context_ids="[]"))
    assert caplog.text == ""
