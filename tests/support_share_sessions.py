"""Landed transcript documents for the tests of session sharing: what a
session read, and which other documents it involved."""
from __future__ import annotations

from typing import Any

from stel.transcripts.contract import TranscriptDocument

SESSION = "0f5a2c1e-0000-4aaa-8bbb-000000000001"
AGENT = f"{SESSION}-agent-a0000000000000001"
NESTED = f"{SESSION}-agent-a0000000000000002"


def call(ids: list[str], scopes: list[str] | None, status: str | None = "complete") -> Any:
    return {
        "model": "notes",
        "query_fingerprint": "f" * 32,
        "query_text": None,
        "returned_context_ids": ids,
        "returned_chunk_ids": [],
        "cited_context_ids": [],
        "zero_results": not ids,
        "returned_context_scopes": scopes,
        "returned_chunk_scopes": None if scopes is None else [],
        "ids_status": status,
    }


def read(ids: list[str], scope: str, status: str = "complete") -> Any:
    return {
        "tool": "get_document",
        "model": "notes",
        "requested_document_id": None,
        "requested_document_version_id": None,
        "returned_document_ids": [],
        "returned_document_version_ids": [],
        "returned_context_ids": ids,
        "returned_chunk_ids": [],
        "scope": scope,
        "ids_status": status,
        "error_code": None,
    }


def exchange(ordinal: int, *, calls: Any = (), reads: Any = ()) -> Any:
    return {
        "ordinal": ordinal,
        "heading": f"[{ordinal}] Go",
        "started_at": None,
        "ended_at": None,
        "prompt_chars": 2,
        "prompt_truncated": False,
        "assistant_chars": 0,
        "tool_calls": 0,
        "tool_errors": 0,
        "tools_used": [],
        "files_touched": [],
        "context_calls": list(calls),
        "context_reads": None if reads is None else list(reads),
    }


def document(session_id: str = SESSION, *exchanges: Any, **fields: Any) -> TranscriptDocument:
    payload = {
        "harness": "claude-code",
        "session_id": session_id,
        "source_path": "x.jsonl",
        "project_path": None,
        "git_branch": None,
        "started_at": None,
        "ended_at": None,
        "exchange_count": len(exchanges),
        "tools_used": [],
        "files_touched": [],
        "involved_session_ids": [],
        "automatic_review": False,
        "text": "## [0] Go\n",
        "exchanges": list(exchanges) or [exchange(0)],
        **fields,
    }
    return TranscriptDocument.model_validate(payload)
