"""A document records the other threads its transcript involved (issue #1115).

ADR-0093 needs this before a session can be shared: a check over everything a
session read has to know which other documents hold reads of its own. A list
that left one out would pass for a complete one, so each way of not knowing is
null, and each has a test here.

Synthetic files in the layouts the harnesses write.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from stel.transcripts import convert_file
from stel.transcripts.contract import TranscriptDocument

_SESSION = "0f5a2c1e-0000-4aaa-8bbb-000000000001"
_FIRST_SESSION = "0f5a2c1e-0000-4aaa-8bbb-000000000002"
_AGENT = "a0000000000000001"
_NESTED = "a0000000000000002"
_THREAD = "0199aaaa-0000-7bbb-8ccc-000000000001"
_CHILD = "0199aaaa-0000-7bbb-8ccc-000000000002"
_OTHER = "0199aaaa-0000-7bbb-8ccc-000000000003"

Line = dict[str, Any]


def _write(path: Path, lines: list[Line]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return path


def _landed(path: Path, tmp_path: Path, *, include_subagents: bool = False) -> dict[str, Any]:
    out = convert_file(path, tmp_path / "landing", include_subagents=include_subagents)
    assert out is not None
    return json.loads(out.read_text(encoding="utf-8"))


# --- Claude Code -----------------------------------------------------------


def _record(kind: str, content: Any, *, sidechain: bool = False, **extra: Any) -> Line:
    return {
        "type": kind,
        "sessionId": _SESSION,
        "isSidechain": sidechain,
        "cwd": "/work/app",
        "timestamp": "2026-12-21T09:00:00Z",
        "message": {"role": kind, "content": content},
        **extra,
    }


def _launch(call: str, *, tool: str = "Agent", sidechain: bool = False) -> Line:
    block = {"type": "tool_use", "id": call, "name": tool, "input": {"prompt": "never land"}}
    return _record("assistant", [block], sidechain=sidechain)


def _launched(call: str, result: Any, *, sidechain: bool = False, **extra: Any) -> Line:
    block = {"type": "tool_result", "tool_use_id": call, "content": "never land"}
    return _record("user", [block], sidechain=sidechain, toolUseResult=result, **extra)


def _session(tmp_path: Path, *lines: Line) -> dict[str, Any]:
    path = tmp_path / "projects" / "app" / f"{_SESSION}.jsonl"
    return _landed(_write(path, [_record("user", "Why is it slow?"), *lines]), tmp_path)


def _subagent(tmp_path: Path, *lines: Line, metas: dict[str, Any]) -> dict[str, Any]:
    directory = tmp_path / "projects" / "app" / _SESSION / "subagents"
    path = _write(
        directory / f"agent-{_AGENT}.jsonl",
        [_record("user", "Profile it", sidechain=True), *lines],
    )
    for agent, meta in metas.items():
        text = meta if isinstance(meta, str) else json.dumps(meta)
        (directory / f"agent-{agent}.meta.json").write_text(text, encoding="utf-8")
    return _landed(path, tmp_path, include_subagents=True)


def test_a_session_that_started_nothing_says_so(tmp_path: Path) -> None:
    document = _session(tmp_path)
    assert document["schema_version"] == "transcript/v1.8"
    assert document["involved_session_ids"] == []
    assert document["automatic_review"] is False


def test_a_session_names_the_document_of_each_subagent_it_started(tmp_path: Path) -> None:
    """Found by the result, not by the tool's name: Claude Code has renamed the
    tool before, and a list that missed a launch would pass for a whole one."""
    document = _session(
        tmp_path,
        _launch("t1", tool="SomeLaterName"),
        _launched("t1", {"agentId": _AGENT, "status": "async_launched"}),
        _launch("t2"),
        _launched("t2", {"agentId": _NESTED, "status": "completed"}),
    )
    assert document["involved_session_ids"] == [
        f"{_SESSION}-agent-{_AGENT}",
        f"{_SESSION}-agent-{_NESTED}",
    ]
    # The launch's prompt and the subagent's answer are tool exhaust.
    assert "never land" not in json.dumps(document)


def test_a_subagent_of_a_copied_exchange_is_named_under_its_own_session(
    tmp_path: Path,
) -> None:
    """A continued session opens with a copy of the first one's records, which
    keep the first one's id (#1099). A subagent lands once, under the session
    it ran in (ADR-0094), so that is the document to look for."""
    document = _session(
        tmp_path,
        _launch("t1"),
        _launched("t1", {"agentId": _AGENT}, sessionId=_FIRST_SESSION),
    )
    assert document["session_id"] == _SESSION
    assert document["involved_session_ids"] == [f"{_FIRST_SESSION}-agent-{_AGENT}"]


@pytest.mark.parametrize(
    "result",
    [
        pytest.param("Error: the launch was refused", id="a-failed-launch"),
        pytest.param({"status": "completed"}, id="a-result-without-an-agent"),
        pytest.param(None, id="no-result"),
    ],
)
def test_a_launch_that_names_no_subagent_leaves_the_list_unknown(
    tmp_path: Path, result: Any
) -> None:
    """On one machine a failed `Agent` call had started a subagent all the
    same. One named launch beside it does not make the list whole."""
    lines = [_launch("t1"), _launched("t1", {"agentId": _AGENT}), _launch("t2", tool="Task")]
    if result is not None:
        lines.append(_launched("t2", result))
    assert _session(tmp_path, *lines)["involved_session_ids"] is None


@pytest.mark.parametrize(
    ("agent", "session"),
    [
        pytest.param("../../etc/passwd", _SESSION, id="a-hostile-agent-id"),
        pytest.param(_AGENT, "not a plain id", id="a-hostile-session-id"),
        pytest.param(_AGENT, None, id="no-session-id"),
    ],
)
def test_a_subagent_that_cannot_be_named_plainly_leaves_the_list_unknown(
    tmp_path: Path, agent: str, session: str | None
) -> None:
    """The ids come from inside the file. One that is no plain identifier names
    no document, and is not copied into the landing file."""
    document = _session(
        tmp_path, _launch("t1"), _launched("t1", {"agentId": agent}, sessionId=session)
    )
    assert document["involved_session_ids"] is None
    assert "passwd" not in json.dumps(document)


def test_a_subagent_names_the_subagents_it_started(tmp_path: Path) -> None:
    """A subagent's file has no result that names what it started. The
    `.meta.json` of each one it started names it instead."""
    document = _subagent(
        tmp_path,
        _launch("t1", sidechain=True),
        _launched("t1", None, sidechain=True),
        metas={
            _NESTED: {"spawnDepth": 2, "parentAgentId": _AGENT, "toolUseId": "t1"},
            "a0000000000000003": {"spawnDepth": 2, "parentAgentId": "someone-else"},
            "a0000000000000004": "{ not json",
        },
    )
    assert document["session_id"] == f"{_SESSION}-agent-{_AGENT}"
    assert document["involved_session_ids"] == [f"{_SESSION}-agent-{_NESTED}"]


def test_a_subagents_launch_that_no_file_claims_leaves_the_list_unknown(
    tmp_path: Path,
) -> None:
    document = _subagent(
        tmp_path,
        _launch("t1", sidechain=True),
        _launch("t2", sidechain=True),
        metas={_NESTED: {"spawnDepth": 2, "parentAgentId": _AGENT, "toolUseId": "t1"}},
    )
    assert document["involved_session_ids"] is None


# --- Codex -----------------------------------------------------------------


def _meta(**payload: Any) -> Line:
    return {"type": "session_meta", "payload": {"cwd": "/work/app", **payload}}


def _prompt(text: str) -> Line:
    content = [{"type": "input_text", "text": text}]
    payload = {"type": "message", "role": "user", "content": content}
    return {"type": "response_item", "payload": payload}


def _activity(thread: Any, kind: str) -> Line:
    item = {"type": "SubAgentActivity", "agent_thread_id": thread, "kind": kind}
    return {"type": "event_msg", "payload": {"type": "item_completed", "item": item}}


def _spawn(call: str) -> Line:
    payload = {"type": "function_call", "name": "spawn_agent", "call_id": call, "arguments": "{}"}
    return {"type": "response_item", "payload": payload}


def _settings(**settings: Any) -> Line:
    payload = {"type": "thread_settings_applied", "thread_settings": settings}
    return {"type": "event_msg", "payload": payload}


def _thread(tmp_path: Path, *lines: Line, **meta: Any) -> dict[str, Any]:
    path = tmp_path / f"rollout-{_THREAD}.jsonl"
    first = _meta(id=_THREAD, session_id=_THREAD, **meta)
    return _landed(_write(path, [first, _prompt("Plan the ETL"), *lines]), tmp_path)


def test_a_codex_thread_names_the_threads_it_started_or_messaged(tmp_path: Path) -> None:
    document = _thread(
        tmp_path,
        _spawn("c1"),
        _activity(_CHILD, "started"),
        _activity(_CHILD, "completed"),
        _activity(_OTHER, "interacted"),
    )
    assert document["schema_version"] == "transcript/v1.8"
    assert document["involved_session_ids"] == [_CHILD, _OTHER]
    assert document["parent_session_id"] is None


def test_a_codex_thread_that_started_nothing_says_so(tmp_path: Path) -> None:
    assert _thread(tmp_path)["involved_session_ids"] == []


@pytest.mark.parametrize(
    "lines",
    [
        pytest.param([_spawn("c1")], id="a-spawn-with-no-thread"),
        pytest.param(
            [_spawn("c1"), _spawn("c2"), _activity(_CHILD, "started")],
            id="more-spawns-than-threads",
        ),
        pytest.param(
            [_spawn("c1"), _activity(_CHILD, "interacted")], id="a-message-is-not-a-start"
        ),
        pytest.param([_activity("../x", "started")], id="a-hostile-thread-id"),
        pytest.param([_activity(None, "started")], id="an-activity-with-no-thread"),
    ],
)
def test_a_codex_launch_that_names_no_thread_leaves_the_list_unknown(
    tmp_path: Path, lines: list[Line]
) -> None:
    """Older rollouts have the `spawn_agent` call and no activity item."""
    assert _thread(tmp_path, *lines)["involved_session_ids"] is None


def test_a_codex_thread_names_the_thread_that_started_it(tmp_path: Path) -> None:
    assert _thread(tmp_path, parent_thread_id=_OTHER)["parent_session_id"] == _OTHER
    hostile = _thread(tmp_path, parent_thread_id="../../outside")
    assert hostile["parent_session_id"] is None
    assert "outside" not in json.dumps(hostile)


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        pytest.param([], None, id="no-settings"),
        pytest.param([_settings(model="m")], None, id="settings-without-a-reviewer"),
        pytest.param([_settings(approvals_reviewer="user")], False, id="the-person"),
        pytest.param([_settings(approvals_reviewer="auto_review")], True, id="automatic"),
        pytest.param(
            [_settings(approvals_reviewer="user"), _settings(approvals_reviewer="auto_review")],
            True,
            id="automatic-for-a-while",
        ),
        pytest.param([_settings(approvals_reviewer="a_later_kind")], True, id="an-unknown-kind"),
    ],
)
def test_a_codex_thread_says_whether_reviews_ran_in_threads_it_cannot_name(
    tmp_path: Path, lines: list[Line], expected: bool | None
) -> None:
    """Each automatic review is a thread of its own, and the rollout it reviews
    shows only the setting. A value this does not know is not read as "no"."""
    assert _thread(tmp_path, *lines)["automatic_review"] is expected


# --- the contract ----------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    [{"involved_session_ids": []}, {"automatic_review": False}],
)
def test_an_older_document_cannot_claim_to_know(tmp_path: Path, field: dict[str, Any]) -> None:
    """A document written before v1.8 was never checked for launches, so an
    empty list in one would be a claim nothing made."""
    payload = _session(tmp_path)
    del payload["involved_session_ids"], payload["automatic_review"]
    older = TranscriptDocument.model_validate({**payload, "schema_version": "transcript/v1.7"})
    assert older.involved_session_ids is None and older.automatic_review is None
    with pytest.raises(ValidationError, match=r"need transcript/v1\.8"):
        TranscriptDocument.model_validate(
            {**payload, "schema_version": "transcript/v1.7", **field}
        )


def test_the_contract_refuses_an_involved_id_that_is_not_plain(tmp_path: Path) -> None:
    payload = _session(tmp_path)
    with pytest.raises(ValidationError):
        TranscriptDocument.model_validate({**payload, "involved_session_ids": ["../x"]})
