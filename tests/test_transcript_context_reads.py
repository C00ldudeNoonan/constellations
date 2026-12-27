"""What a converted transcript records about the context a session saw (#1017).

ADR-0083 refuses a share whose readers could not read the group context the
session used. That check has only the transcript to go on, so each case here
defends one way the record could mislead it: a read that leaves no trace, a
scope that was guessed, or a gap that looks like a complete record.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import polars as pl
import pytest
from pydantic import ValidationError

from stel.mcp_server.contracts import SearchContextRequest
from stel.transcripts import build_document, parse_transcript
from stel.transcripts.contract import TranscriptDocument, TranscriptExchange
from stel.transcripts.transforms import correction_inputs, retrieval_judgments

_HARNESSES = ("claude-code", "codex")
_SID = "0f5a2c1e-1111-4aaa-8bbb-000000000001"
_DOC, _VERSION = "d" * 32, "e" * 32
_CTX_A, _CTX_B = "a" * 32, "b" * 32
_CHUNK_A, _CHUNK_B = "1" * 32, "2" * 32
_SECRET = "text that must never land"
_NO_RESULT = object()

type Call = tuple[str, dict[str, Any], Any]


def _claude_lines(calls: list[Call], prose: str) -> list[dict[str, Any]]:
    def line(role: str, content: Any) -> dict[str, Any]:
        return {
            "sessionId": _SID,
            "type": role,
            "timestamp": "2026-12-20T14:00:00Z",
            "message": {"role": role, "content": content},
        }

    lines = [line("user", "Why is it so?")]
    for index, (tool, args, result) in enumerate(calls):
        use = {"type": "tool_use", "id": f"t{index}", "name": tool, "input": args}
        lines.append(line("assistant", [use]))
        if result is not _NO_RESULT:
            block = {"type": "tool_result", "tool_use_id": f"t{index}", "content": result}
            lines.append(line("user", [block]))
    lines.append(line("assistant", [{"type": "text", "text": prose}]))
    lines.append(line("user", "No, that is wrong."))
    return lines


def _codex_lines(calls: list[Call], prose: str) -> list[dict[str, Any]]:
    def line(payload: dict[str, Any], kind: str = "response_item") -> dict[str, Any]:
        return {"timestamp": "2026-12-20T14:00:00Z", "type": kind, "payload": payload}

    def message(role: str, kind: str, text: str) -> dict[str, Any]:
        content = [{"type": kind, "text": text}]
        return line({"type": "message", "role": role, "content": content})

    lines = [
        line({"session_id": _SID}, "session_meta"),
        message("user", "input_text", "Why is it so?"),
    ]
    for index, (tool, args, result) in enumerate(calls):
        call = {"call_id": f"c{index}", "name": tool, "arguments": json.dumps(args)}
        lines.append(line({"type": "function_call", **call}))
        if result is not _NO_RESULT:
            output = {"call_id": f"c{index}", "output": result}
            lines.append(line({"type": "function_call_output", **output}))
    lines.append(message("assistant", "output_text", prose))
    lines.append(message("user", "input_text", "No, that is wrong."))
    return lines


def _convert(
    tmp_path: Path, harness: str, *calls: Call, prose: str = "Because."
) -> TranscriptDocument:
    build = _claude_lines if harness == "claude-code" else _codex_lines
    path = tmp_path / "session.jsonl"
    path.write_text(
        "\n".join(json.dumps(line) for line in build(list(calls), prose)) + "\n",
        encoding="utf-8",
    )
    session = parse_transcript(path)
    assert session is not None
    assert session.harness == harness
    document = build_document(session)
    assert document is not None
    return document


def _first(document: TranscriptDocument) -> TranscriptExchange:
    return document.exchanges[0]


def _read(document: TranscriptDocument) -> Any:
    reads = _first(document).context_reads
    assert reads is not None
    assert len(reads) == 1
    return reads[0]


def _response(**fields: Any) -> str:
    return json.dumps({"schema_version": "mcp_context/v2", **fields})


def _error(code: str) -> dict[str, Any]:
    return {"code": code, "message": _SECRET, "retryable": False}


def _get_document(result: Any, **args: Any) -> Call:
    asked = {"model": "notes", "document_id": _DOC, "document_version_id": _VERSION}
    return "mcp__any-name__get_document", {**asked, **args}, result


def _document_response(**overrides: Any) -> str:
    chunk = {
        "context_id": _CTX_A,
        "chunk_id": _CHUNK_A,
        "chunk_index": 0,
        "text": _SECRET,
        "citation": {"section_path": [_SECRET]},
        "entities": [{"name": _SECRET}],
    }
    fields: dict[str, Any] = {
        "document_id": _DOC,
        "document_version_id": _VERSION,
        "source": {"source_uri": _SECRET, "source_key": _SECRET},
        "chunks": [chunk],
        "error": None,
    }
    return _response(**{**fields, **overrides})


def _search(result: Any, **args: Any) -> Call:
    asked = {"model": "notes", "query": "why", **args}
    return "mcp__any-name__search_context", asked, result


def _hit(context_id: str, chunk_id: str, **label: Any) -> dict[str, Any]:
    ids = {"document_id": _DOC, "context_id": context_id, "chunk_id": chunk_id}
    return {**ids, "snippet": _SECRET, **label}


# ─── what is recorded ───────────────────────────────────────────────────────


@pytest.mark.parametrize("harness", _HARNESSES)
def test_get_document_is_recorded_without_its_body(tmp_path: Path, harness: str) -> None:
    document = _convert(
        tmp_path, harness, _get_document(_document_response(scope="group"))
    )

    read = _read(document)
    assert (read.tool, read.model) == ("get_document", "notes")
    assert read.requested_document_id == _DOC
    assert read.requested_document_version_id == _VERSION
    assert read.returned_document_ids == (_DOC,)
    assert read.returned_document_version_ids == (_VERSION,)
    assert read.returned_context_ids == (_CTX_A,)
    assert read.returned_chunk_ids == (_CHUNK_A,)
    assert (read.scope, read.ids_status, read.error_code) == ("group", "complete", None)
    assert _SECRET not in document.model_dump_json()


@pytest.mark.parametrize("harness", _HARNESSES)
def test_a_merged_search_keeps_the_scope_of_each_id(tmp_path: Path, harness: str) -> None:
    hits = [
        _hit(_CTX_A, _CHUNK_A, scope="personal"),
        _hit(_CTX_B, _CHUNK_B, scope="group"),
    ]
    exchange = _first(_convert(tmp_path, harness, _search(_response(results=hits))))

    (call,) = exchange.context_calls
    assert call.returned_context_ids == (_CTX_A, _CTX_B)
    assert call.returned_context_scopes == ("personal", "group")
    assert call.returned_chunk_ids == (_CHUNK_A, _CHUNK_B)
    assert call.returned_chunk_scopes == ("personal", "group")
    assert call.ids_status == "complete"
    assert exchange.context_reads == ()


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize(
    "label", [{}, {"scope": None}, {"scope": "Group"}, {"scope": ["group"]}]
)
def test_a_missing_or_strange_scope_is_unknown(
    tmp_path: Path, harness: str, label: dict[str, Any]
) -> None:
    """Even when the request or a neighbouring hit names a scope."""
    hits = [_hit(_CTX_A, _CHUNK_A, scope="personal"), _hit(_CTX_B, _CHUNK_B, **label)]
    document = _convert(
        tmp_path,
        harness,
        _search(_response(results=hits)),
        _get_document(_document_response(**label), scope="personal"),
    )

    assert _first(document).context_calls[0].returned_context_scopes == (
        "personal",
        "unknown",
    )
    assert _read(document).scope == "unknown"


@pytest.mark.parametrize("harness", _HARNESSES)
def test_a_failed_read_keeps_its_error_code_and_no_message(
    tmp_path: Path, harness: str
) -> None:
    denied = _response(document_id=None, chunks=[], error=_error("not_found_or_denied"))
    document = _convert(tmp_path, harness, _get_document(denied))

    read = _read(document)
    assert read.error_code == "not_found_or_denied"
    assert read.requested_document_id == _DOC
    assert (read.returned_document_ids, read.returned_context_ids) == ((), ())
    # It returned nothing, and the record knows it did: not a gap.
    assert read.ids_status == "complete"
    assert _SECRET not in document.model_dump_json()


def test_lineage_and_neighbors_are_recorded(tmp_path: Path) -> None:
    """Both show the session a record's source, citation and entities."""
    ids = {"document_id": _DOC, "document_version_id": _VERSION, "context_id": _CTX_A}
    record = {**ids, "chunk_id": _CHUNK_A, "source": _SECRET, "scope": "group"}
    edge = {**ids, "relation_type": _SECRET, "citation": {"source_uri": _SECRET}}
    document = _convert(
        tmp_path,
        "claude-code",
        (
            "mcp__s__get_context_lineage",
            {"model": "notes", "reference_type": "context", "reference_id": _CTX_A},
            _response(record=record),
        ),
        (
            "mcp__s__get_entity_neighbors",
            {"model": "notes", "term": _SECRET},
            _response(edges=[edge, edge], scope="personal"),
        ),
    )

    reads = _first(document).context_reads
    assert reads is not None
    lineage, neighbors = reads
    assert (lineage.tool, lineage.scope) == ("get_context_lineage", "group")
    assert lineage.returned_chunk_ids == (_CHUNK_A,)
    assert (neighbors.tool, neighbors.scope) == ("get_entity_neighbors", "personal")
    for read in (lineage, neighbors):
        assert read.returned_document_ids == (_DOC,)
        assert read.returned_context_ids == (_CTX_A,)
        assert read.ids_status == "complete"
    assert _SECRET not in document.model_dump_json()


# ─── gaps are visible ───────────────────────────────────────────────────────


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("call", [_get_document, _search])
@pytest.mark.parametrize(
    ("result", "status"),
    [
        (_NO_RESULT, "no_result"),
        (_document_response()[:-20], "unreadable"),
        (f"Error: result too large, saved to {_SECRET}", "unreadable"),
        ('{"schema_version": "mcp_context/v3"}', "unreadable"),
        ('{"a":' * 100_000, "unreadable"),
    ],
    ids=["no-result", "truncated", "plain-text", "newer-contract", "deeply-nested"],
)
def test_a_result_that_cannot_be_read_is_a_visible_gap(
    tmp_path: Path, harness: str, call: Any, result: Any, status: str
) -> None:
    document = _convert(tmp_path, harness, call(result))

    read = _read(document)
    assert read.ids_status == status
    assert read.scope == "unknown"
    assert read.returned_context_ids == ()
    # An unread search is not a retrieval to judge, so it is only a read.
    assert _first(document).context_calls == ()
    assert _SECRET not in document.model_dump_json()


@pytest.mark.parametrize(
    "response",
    [
        _document_response(document_id=_SECRET),
        _document_response(chunks=[{"context_id": _SECRET, "chunk_id": _CHUNK_A}]),
        _document_response(chunks=[_SECRET]),
        _document_response(chunks={"context_id": _CTX_A}),
        _response(),
    ],
)
def test_a_refused_id_makes_the_read_partial(tmp_path: Path, response: str) -> None:
    document = _convert(tmp_path, "claude-code", _get_document(response))

    assert _read(document).ids_status == "partial"
    assert _SECRET not in document.model_dump_json()


def test_a_refused_id_makes_the_search_partial(tmp_path: Path) -> None:
    """The scopes stay aligned with the ids that were kept."""
    hits = [_hit(_SECRET, _CHUNK_A, scope="personal"), _hit(_CTX_B, _CHUNK_B, scope="group")]
    document = _convert(tmp_path, "claude-code", _search(_response(results=hits)))

    (call,) = _first(document).context_calls
    assert call.ids_status == "partial"
    assert (call.returned_context_ids, call.returned_context_scopes) == ((_CTX_B,), ("group",))
    assert call.returned_chunk_scopes == ("personal", "group")


def test_requested_values_that_are_not_stel_names_do_not_land(tmp_path: Path) -> None:
    """The arguments are the agent's own text, not the server's."""
    failed = _response(chunks=[], error=_error("invalid_request"))
    document = _convert(
        tmp_path,
        "claude-code",
        _get_document(failed, model=_SECRET, document_id=_SECRET),
    )

    read = _read(document)
    assert (read.model, read.requested_document_id) == (None, None)
    assert read.requested_document_version_id == _VERSION
    assert _SECRET not in document.model_dump_json()


@pytest.mark.parametrize(
    ("args", "result"),
    [
        ({"id": "x"}, "a page from some other server"),
        (
            {"model": "m", "document_id": "x", "document_version_id": "y"},
            '{"schema_version": "other/v1"}',
        ),
    ],
    ids=["other-arguments", "other-contract"],
)
def test_another_servers_get_document_is_not_recorded(
    tmp_path: Path, args: dict[str, Any], result: str
) -> None:
    document = _convert(tmp_path, "claude-code", ("mcp__drive__get_document", args, result))
    assert _first(document).context_reads == ()


# ─── judgments, and older documents ─────────────────────────────────────────


def _transform(module: Any, document: TranscriptDocument) -> pl.DataFrame:
    row = {"document_id": "doc-1", **document.model_dump(mode="json")}
    row["exchanges"] = json.dumps(row["exchanges"])

    context = SimpleNamespace(options={"transcripts": "raw"})
    return module.run({"raw": pl.DataFrame([row])}, cast(Any, context))


@pytest.mark.parametrize("harness", _HARNESSES)
def test_reads_do_not_change_judgments(tmp_path: Path, harness: str) -> None:
    """The reads come first and return an id the answer names, so counting one
    as a call would renumber the searches or add a cited candidate."""
    searches = [
        _search(_response(results=[_hit(_CTX_A, _CHUNK_A)])),
        _search(_response(results=[])),
    ]
    other_chunk = [{"context_id": _CTX_B, "chunk_id": _CHUNK_B}]
    reads = [
        _get_document(_document_response(chunks=other_chunk)),
        _get_document(_NO_RESULT),
        _search(_NO_RESULT),
    ]
    prose = f"See {_CTX_A} and {_CTX_B}."
    without = _convert(tmp_path, harness, *searches, prose=prose)
    with_reads = _convert(tmp_path, harness, *reads, *searches, prose=prose)
    assert len(_first(with_reads).context_reads or ()) == len(reads)

    before = _transform(retrieval_judgments, without)
    assert before["judgment"].to_list() == ["cited", "zero_result"]
    assert _transform(retrieval_judgments, with_reads).equals(before)

    # `exchange_text` lists every tool call by name, so only the ids compare.
    ids = _transform(correction_inputs, without)["candidate_context_ids"].to_list()
    assert ids == [json.dumps([_CTX_A])]
    after = _transform(correction_inputs, with_reads)["candidate_context_ids"].to_list()
    assert after == ids


def test_a_v1_1_document_still_validates_with_the_new_fields_null() -> None:
    """Null, not empty: an older document did not record these, and a reader
    must not take that for a session that read nothing."""
    call = {
        "model": "notes",
        "query_fingerprint": "f" * 32,
        "query_text": None,
        "returned_context_ids": [_CTX_A],
        "returned_chunk_ids": [_CHUNK_A],
        "cited_context_ids": [],
        "zero_results": False,
        "error_code": None,
    }
    exchange = {
        "ordinal": 0,
        "heading": "[0] hi",
        "started_at": None,
        "ended_at": None,
        "prompt_chars": 2,
        "prompt_truncated": False,
        "assistant_chars": 0,
        "tool_calls": 1,
        "tool_errors": 0,
        "tools_used": ["search_context"],
        "files_touched": [],
        "context_calls": [call],
    }
    document = TranscriptDocument.model_validate(
        {
            "schema_version": "transcript/v1.1",
            "harness": "codex",
            "session_id": _SID,
            "source_path": "s.jsonl",
            "project_path": None,
            "git_branch": None,
            "started_at": None,
            "ended_at": None,
            "exchange_count": 1,
            "tools_used": ["search_context"],
            "files_touched": [],
            "text": "## [0] hi\n",
            "exchanges": [exchange],
        }
    )

    assert document.schema_version == "transcript/v1.1"
    loaded = _first(document)
    assert loaded.context_reads is None
    assert loaded.context_calls[0].returned_context_ids == (_CTX_A,)
    assert loaded.context_calls[0].returned_context_scopes is None
    assert loaded.context_calls[0].ids_status is None


# ─── what a search asked for (#1056, ALE-1208) ──────────────────────────────


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ({}, ("omitted", None, "omitted")),
        ({"scope": "personal"}, ("personal", None, "omitted")),
        ({"scope": "group"}, ("group", None, "omitted")),
        ({"group_model": "runbooks"}, ("omitted", "runbooks", "named")),
        ({"group_model": None}, ("omitted", None, "omitted")),
        ({"scope": _SECRET, "group_model": _SECRET}, ("unrecognized", None, "unrecognized")),
        ({"scope": ["group"], "group_model": 7}, ("unrecognized", None, "unrecognized")),
        ({"group_model": "g" * 129}, ("omitted", None, "unrecognized")),
        ({"group_model": "runbooks\n"}, ("omitted", None, "unrecognized")),
    ],
)
def test_a_search_records_the_sides_it_asked_for(
    tmp_path: Path, harness: str, args: dict[str, Any], expected: tuple[Any, ...]
) -> None:
    """An argument left out and one that is not stel's are told apart, and
    neither the odd value nor its text lands."""
    document = _convert(tmp_path, harness, _search(_response(results=[]), **args))

    [call] = _first(document).context_calls
    assert (
        call.requested_scope,
        call.requested_group_model,
        call.requested_group_model_status,
    ) == expected
    assert _SECRET not in document.model_dump_json()


def test_the_servers_default_scope_is_the_one_omitted_stands_for() -> None:
    """`retrieval_judgments` reads `omitted` as a search of the personal store."""
    assert SearchContextRequest(model="notes", query="why").scope == "personal"


def test_unreadable_arguments_are_not_recorded_as_omitted(tmp_path: Path) -> None:
    """Codex arguments that do not parse arrive empty. The server answered, so
    they were sent: `omitted` would claim a personal search nobody can see."""
    lines = _codex_lines([_search(_response(results=[]))], "Because.")
    lines[2]["payload"]["arguments"] = '{"model": "notes", "scope": "gro'
    path = tmp_path / "session.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    session = parse_transcript(path)
    assert session is not None
    document = build_document(session)
    assert document is not None

    [call] = _first(document).context_calls
    assert call.requested_scope is None
    assert call.requested_group_model_status is None


@pytest.mark.parametrize("version", ["transcript/v1.2", "transcript/v1.4"])
def test_an_older_document_validates_with_no_request_recorded(
    tmp_path: Path, version: str
) -> None:
    document = _convert(tmp_path, "codex", _search(_response(results=[]), scope="group"))
    payload = document.model_dump(mode="json")
    assert payload["schema_version"] == "transcript/v1.8"
    call = payload["exchanges"][0]["context_calls"][0]
    for name in [name for name in call if name.startswith("requested_")]:
        del call[name]
    # An older document cannot have these (see the contract).
    del payload["involved_session_ids"], payload["automatic_review"]

    older = TranscriptDocument.model_validate({**payload, "schema_version": version})
    [loaded] = _first(older).context_calls
    assert loaded.requested_scope is None
    assert loaded.requested_group_model is None
    assert loaded.requested_group_model_status is None


@pytest.mark.parametrize(
    "fields",
    [
        {"requested_scope": None},
        {"requested_group_model": None},
        {"requested_group_model": "not a model"},
        {"requested_group_model_status": "omitted"},
    ],
)
def test_the_contract_refuses_a_request_recorded_in_part(
    tmp_path: Path, fields: dict[str, Any]
) -> None:
    call = _search(_response(results=[]), group_model="runbooks")
    payload = _convert(tmp_path, "codex", call).model_dump(mode="json")
    payload["exchanges"][0]["context_calls"][0].update(fields)
    with pytest.raises(ValidationError):
        TranscriptDocument.model_validate(payload)


@pytest.mark.parametrize("harness", _HARNESSES)
def test_a_converted_merged_search_is_judged_by_what_it_asked(
    tmp_path: Path, harness: str
) -> None:
    """Converter to judgment: the group answered, the personal store did not."""
    result = _response(results=[_hit(_CTX_A, _CHUNK_A, scope="group")])
    document = _convert(tmp_path, harness, _search(result, group_model="runbooks"))
    row = {**document.model_dump(mode="json"), "document_id": "doc-1"}
    frame = pl.DataFrame([{**row, "exchanges": json.dumps(row["exchanges"])}])
    context = cast(Any, SimpleNamespace(options={"transcripts": "t"}))

    judged = retrieval_judgments.run({"t": frame}, context)
    assert judged.select("context_id", "scope", "context_model", "judgment").rows() == [
        (_CTX_A, "group", "runbooks", "returned_not_cited"),
        (None, "personal", "notes", "zero_result"),
    ]
