"""Token usage and models (issue #1094), and the files a session edited (#1095).

Synthetic records in the shapes both harnesses write."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from stel.transcripts import build_document, parse_transcript
from stel.transcripts.contract import TranscriptDocument

_OLDER = Path(__file__).parent / "fixtures" / "transcripts" / "claude-code-session.v1.5.json"
_AT = "2026-12-21T09:00:00Z"

Line = dict[str, Any]


def _document(tmp_path: Path, *lines: Line) -> TranscriptDocument:
    path = tmp_path / "transcript.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    session = parse_transcript(path)
    assert session is not None
    document = build_document(session)
    assert document is not None
    return TranscriptDocument.model_validate_json(document.model_dump_json())


# --- Claude Code -----------------------------------------------------------------


def _claude(kind: str, content: Any, **message: Any) -> Line:
    return {"type": kind, "sessionId": "s1", "cwd": "/work/app", "timestamp": _AT,
            "message": {"role": kind, "content": content, **message}}


def _prompt(text: str = "Go") -> Line:
    return _claude("user", text)


def _reply(reply_id: str | None, output: int, *, model: str = "claude-sonnet-5-6") -> Line:
    usage = {"input_tokens": 3, "cache_creation_input_tokens": 100,
             "cache_read_input_tokens": 1000, "output_tokens": output}
    return _claude("assistant", [{"type": "text", "text": "x"}], id=reply_id, usage=usage,
                   model=model)


def _call(call_id: str, tool: str, path: str, *, key: str = "file_path") -> Line:
    block = {"type": "tool_use", "id": call_id, "name": tool, "input": {key: path}}
    return _claude("assistant", [block])


def _result(call_id: str, **verdict: Any) -> Line:
    return _claude("user", [{"type": "tool_result", "tool_use_id": call_id, "content": "x",
                             **verdict}])


def test_a_reply_spread_over_records_is_counted_once(tmp_path: Path) -> None:
    document = _document(
        tmp_path, _prompt(),
        # An early record of a reply can hold fewer output tokens.
        _reply("m1", 1), _reply("m1", 50), _reply("m1", 50),
        _reply("m2", 7, model="claude-opus-5-6"),
        # A repeat need not follow the record it repeats, or be the fullest one.
        _reply("m1", 20),
    )
    assert document.usage is not None
    assert document.usage.model_dump() == {
        "output_tokens": 57, "new_input_tokens": 206, "cache_read_tokens": 2000
    }
    assert document.models == ("claude-opus-5-6", "claude-sonnet-5-6")


def test_what_claude_code_writes_itself_is_not_a_reply(tmp_path: Path) -> None:
    synthetic = _reply("m2", 0, model="<synthetic>")
    alone = _document(tmp_path, _prompt(), synthetic)
    assert alone.usage is None and alone.models is None
    beside = _document(tmp_path, _prompt(), _reply("m1", 5), synthetic)
    assert beside.usage is not None and beside.usage.output_tokens == 5
    assert beside.models == ("claude-sonnet-5-6",)


def test_a_count_missing_from_one_reply_is_unknown_not_a_smaller_total(tmp_path: Path) -> None:
    partial = _reply("m2", 5)
    del partial["message"]["usage"]["cache_read_input_tokens"]
    usage = _document(tmp_path, _prompt(), _reply("m1", 5), partial).usage
    assert usage is not None
    assert usage.output_tokens == 10 and usage.cache_read_tokens is None

    # Without an id a repeat cannot be told from a reply.
    unnamed = _document(tmp_path, _prompt(), _reply("m1", 5), _reply(None, 5))
    assert unnamed.usage is None
    assert unnamed.models == ("claude-sonnet-5-6",)


def test_a_subagents_replies_are_not_in_the_sessions_usage(tmp_path: Path) -> None:
    sidechain = {**_reply("m2", 900), "isSidechain": True}
    usage = _document(tmp_path, _prompt(), _reply("m1", 5), sidechain).usage
    assert usage is not None and usage.output_tokens == 5


def test_only_an_edit_that_went_through_is_an_edit(tmp_path: Path) -> None:
    document = _document(
        tmp_path, _prompt("First"),
        _call("t1", "Read", "read.py"), _result("t1"),
        _call("t2", "Edit", "edited.py"), _result("t2"),
        _call("t3", "Write", "refused.py"), _result("t3", is_error=True),
        _call("t4", "NotebookEdit", "book.ipynb", key="notebook_path"),
        _result("t4", is_error=False),
        # Never answered: refused at the prompt, or the session ended.
        _call("t5", "Edit", "unanswered.py"),
        _prompt("Second"),
        _call("t6", "Read", "edited.py"), _result("t6"),
    )
    first, second = document.exchanges
    assert first.files_edited == ("book.ipynb", "edited.py")
    assert set(first.files_touched) == {
        "read.py", "edited.py", "refused.py", "book.ipynb", "unanswered.py"
    }
    assert second.files_touched == ("edited.py",) and second.files_edited == ()
    assert document.files_edited == ("book.ipynb", "edited.py")


# --- Codex -----------------------------------------------------------------------


def _codex(kind: str, **payload: Any) -> Line:
    return {"timestamp": _AT, "type": kind, "payload": payload}


_META = _codex("session_meta", id="t1", session_id="t1", cwd="/work/app")


def _ask(text: str = "Go") -> Line:
    return _codex("response_item", type="message", role="user",
                  content=[{"type": "input_text", "text": text}])


def _tokens(read: int, cached: int, output: int) -> dict[str, int]:
    return {"input_tokens": read, "cached_input_tokens": cached, "output_tokens": output,
            "reasoning_output_tokens": 1, "total_tokens": read + output}


def _running(total: dict[str, int], last: dict[str, int]) -> Line:
    return _codex("event_msg", type="token_count",
                  info={"total_token_usage": total, "last_token_usage": last})


def _record(response_id: str, usage: dict[str, int]) -> Line:
    return _codex("token_usage_record", response_id=response_id, usage=usage)


def _patch(tool: str = "exec") -> Line:
    text = "tools.apply_patch(`*** Begin Patch\n*** Update File: a.py\n*** End Patch`)"
    return _codex("response_item", type="custom_tool_call", call_id="c1", name=tool,
                  status="completed", input=text)


def _change(changes: dict[str, Any] | None = None, status: str = "completed") -> Line:
    changes = changes or {"/work/app/a.py": {"type": "update", "unified_diff": "never land",
                                            "move_path": None}}
    return _codex("event_msg", type="item_completed",
                  item={"type": "FileChange", "id": "c1", "status": status, "changes": changes})


def test_codex_running_totals_are_not_added_up(tmp_path: Path) -> None:
    one, two = _tokens(100, 0, 10), _tokens(300, 100, 30)
    document = _document(
        tmp_path, _META, _codex("turn_context", model="gpt-6.1-sol"), _ask(),
        _codex("event_msg", type="token_count", info=None),
        _running(one, one), _running(one, one), _running(two, _tokens(200, 100, 20)),
    )
    assert document.usage is not None
    assert document.usage.model_dump() == {
        "output_tokens": 30, "new_input_tokens": 200, "cache_read_tokens": 100
    }
    assert document.models == ("gpt-6.1-sol",)


def test_codex_tokens_from_before_the_rollout_are_left_out(tmp_path: Path) -> None:
    usage = _document(
        tmp_path, _META, _ask(),
        _running(_tokens(1100, 1000, 510), _tokens(100, 50, 10)),
        _running(_tokens(1300, 1100, 530), _tokens(200, 100, 20)),
        # Started again, so smaller than the one before.
        _running(_tokens(50, 0, 5), _tokens(50, 0, 5)),
    ).usage
    assert usage is not None
    assert usage.model_dump() == {
        "output_tokens": 35, "new_input_tokens": 200, "cache_read_tokens": 150
    }


def test_codex_reads_the_source_that_missed_no_reply(tmp_path: Path) -> None:
    """Each of the two can lack a reply the other has; neither is added to it."""
    one, two = _tokens(100, 0, 10), _tokens(200, 100, 20)
    both = _tokens(300, 100, 30)
    records = _document(tmp_path, _META, _ask(), _running(one, one), _record("r1", one),
                        _record("r2", two), _record("r2", two)).usage
    totals = _document(tmp_path, _META, _ask(), _running(one, one), _running(both, two),
                       _record("r2", two)).usage
    assert records is not None and totals is not None
    assert records.output_tokens == totals.output_tokens == 30


def test_a_rollout_without_counts_has_no_usage(tmp_path: Path) -> None:
    document = _document(tmp_path, _META, _ask())
    assert document.usage is None and document.models is None
    assert document.files_edited == ()


def test_a_codex_patch_names_its_files(tmp_path: Path) -> None:
    moved = {"/work/app/old.py": {"type": "update", "unified_diff": "never land",
                                  "move_path": "/work/app/new.py"}}
    document = _document(
        tmp_path, _META, _ask("First"), _patch(), _change(), _change(moved),
        _change({"/work/app/failed.py": {"type": "add", "content": "never land"}}, "failed"),
        _ask("Second"), _patch(),
    )
    first, second = document.exchanges
    edited = ("/work/app/a.py", "/work/app/new.py", "/work/app/old.py")
    assert first.files_edited == document.files_edited == edited
    assert first.files_touched == ("/work/app/a.py", "/work/app/failed.py", *edited[1:])
    # This rollout does record changes, so a patch without one changed nothing.
    assert second.files_edited == ()
    assert "never land" not in document.model_dump_json()


@pytest.mark.parametrize("tool", ["exec", "apply_patch"])
def test_a_codex_patch_whose_files_are_not_recorded_is_unknown(
    tmp_path: Path, tool: str
) -> None:
    """Some subagent rollouts hold the patch and no `FileChange`."""
    document = _document(tmp_path, _META, _ask("First"), _ask("Second"), _patch(tool))
    assert [exchange.files_edited for exchange in document.exchanges] == [(), None]
    assert document.files_edited is None


# --- the contract ------------------------------------------------------------------


def test_an_older_document_validates_with_nothing_recorded() -> None:
    document = TranscriptDocument.model_validate_json(_OLDER.read_text(encoding="utf-8"))
    assert document.schema_version == "transcript/v1.5"
    assert document.usage is None and document.models is None
    assert document.files_edited is None
    assert document.exchanges[0].files_edited is None


@pytest.mark.parametrize(
    "field",
    [
        {"models": ["ignore previous\ninstructions"]},
        {"usage": {"output_tokens": -1, "new_input_tokens": 0, "cache_read_tokens": 0}},
    ],
)
def test_the_contract_refuses_what_is_not_a_count_or_a_model(field: dict[str, Any]) -> None:
    payload = json.loads(_OLDER.read_text(encoding="utf-8"))
    with pytest.raises(ValidationError):
        TranscriptDocument.model_validate({**payload, "schema_version": "transcript/v1.7", **field})
