"""Claude Code subagents land as their own documents, on request (issue #1088).

Synthetic files in the layout Claude Code writes: `<project>/<session>.jsonl`,
and beside it `<project>/<session>/subagents/agent-<id>.jsonl` with an
`agent-<id>.meta.json` that names what started it."""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from stel.cli import cli
from stel.transcripts import CopiedSubagentError, convert_file, sync_transcripts
from stel.transcripts.contract import TranscriptDocument
from stel.transcripts.convert import SyncResult

_FIXTURES = Path(__file__).parent / "fixtures" / "transcripts"

_SESSION = "0f5a2c1e-0000-4aaa-8bbb-000000000001"
_OTHER_SESSION = "0f5a2c1e-0000-4aaa-8bbb-000000000002"
_AGENT = "a0000000000000001"
_NESTED = "a0000000000000002"
_CONTEXT = "a" * 32
_DOCUMENT = "b" * 32

Line = dict[str, Any]


def _record(kind: str, content: Any, *, session: str, sidechain: bool, **extra: Any) -> Line:
    return {
        "type": kind,
        "sessionId": session,
        "isSidechain": sidechain,
        "cwd": "/work/app",
        "gitBranch": "main",
        "timestamp": "2026-12-21T09:00:00Z",
        "message": {"role": kind, "content": content},
        **extra,
    }


def _conversation(prompt: str, *, session: str = _SESSION, sidechain: bool = True) -> list[Line]:
    """A prompt, a stel search, a stel read, and an answer naming the hit."""
    search = {
        "schema_version": "mcp_context/v2",
        "results": [{"context_id": _CONTEXT, "chunk_id": "c" * 32}],
    }
    read = {
        "schema_version": "mcp_context/v2",
        "document_id": _DOCUMENT,
        "document_version_id": "d" * 32,
        "chunks": [{"context_id": _CONTEXT, "chunk_id": "c" * 32, "text": "never land"}],
    }

    def use(call: str, tool: str, args: dict[str, Any]) -> Line:
        block = {"type": "tool_use", "id": call, "name": f"mcp__stel__{tool}", "input": args}
        return _record("assistant", [block], session=session, sidechain=sidechain)

    def result(call: str, payload: dict[str, Any]) -> Line:
        block = {"type": "tool_result", "tool_use_id": call, "content": json.dumps(payload)}
        return _record("user", [block], session=session, sidechain=sidechain)

    answer = [{"type": "text", "text": f"It is in {_CONTEXT}."}]
    return [
        _record("user", prompt, session=session, sidechain=sidechain),
        use("t1", "search_context", {"model": "notes", "query": "lock"}),
        result("t1", search),
        use("t2", "get_document", {"model": "notes", "document_id": _DOCUMENT}),
        result("t2", read),
        _record("assistant", answer, session=session, sidechain=sidechain),
    ]


def _no_sessions(tmp_path: Path) -> str:
    """A harness folder that is there and holds nothing. One that is missing
    fails the sync (issue #1114)."""
    folder = tmp_path / "none"
    folder.mkdir(exist_ok=True)
    return str(folder)


def _write(path: Path, lines: list[Line]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    old = time.time() - 3600
    os.utime(path, (old, old))
    return path


def _main(root: Path, session: str = _SESSION, project: str = "app") -> Path:
    lines = _conversation("Why is it slow?", session=session, sidechain=False)
    return _write(root / project / f"{session}.jsonl", lines)


def _subagent(
    root: Path,
    agent: str = _AGENT,
    *,
    meta: Any = None,
    session: str = _SESSION,
    under: str | None = None,
    lines: list[Line] | None = None,
) -> Path:
    directory = root / "app" / (under or session) / "subagents"
    path = directory / f"agent-{agent}.jsonl"
    _write(path, lines or _conversation(f"Task of {agent}", session=session))
    if meta is not None:
        text = meta if isinstance(meta, str) else json.dumps(meta)
        path.with_suffix(".meta.json").write_text(text, encoding="utf-8")
    return path


def _sync(tmp_path: Path, *, include: bool = True) -> SyncResult:
    return sync_transcripts(
        out_dir=tmp_path / "landing",
        claude_dir=tmp_path / "projects",
        codex_dir=None,
        min_idle_seconds=60,
        include_subagents=include,
    )


def _landed(tmp_path: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in (tmp_path / "landing").iterdir()}


def _document(tmp_path: Path, agent: str = _AGENT, session: str = _SESSION) -> dict[str, Any]:
    return json.loads(_landed(tmp_path)[f"claude-code-{session}-agent-{agent}.json"])


def test_a_corpus_that_does_not_opt_in_is_unchanged(tmp_path: Path) -> None:
    """The fixture pins a landed document's bytes, because a change to them
    re-embeds every session: it takes a new schema version. Without the flag
    nothing else lands, and with it the session's own document does not move."""
    main = _main(tmp_path / "projects")
    _subagent(tmp_path / "projects", meta={"spawnDepth": 1})
    expected = (_FIXTURES / "claude-code-session.v1.8.json").read_text(encoding="utf-8")
    expected = expected.replace('"<source>"', json.dumps(str(main)))

    _sync(tmp_path, include=False)
    before = _landed(tmp_path)
    assert list(before) == [f"claude-code-{_SESSION}.json"]
    [landed] = (tmp_path / "landing").iterdir()
    assert landed.read_text(encoding="utf-8") == expected

    _sync(tmp_path, include=True)
    after = _landed(tmp_path)
    assert len(after) == 2
    assert {name: after[name] for name in before} == before


def test_a_subagent_lands_under_its_session_with_its_reads(tmp_path: Path) -> None:
    _main(tmp_path / "projects")
    _subagent(tmp_path / "projects", meta={"spawnDepth": 1})
    _sync(tmp_path)

    document = _document(tmp_path)
    assert document["schema_version"] == "transcript/v1.8"
    assert document["session_id"] == f"{_SESSION}-agent-{_AGENT}"
    assert document["session_group_id"] == document["parent_session_id"] == _SESSION
    # The same reduction as the session's: only the prompt differs.
    main = json.loads(_landed(tmp_path)[f"claude-code-{_SESSION}.json"])
    assert document["text"] == main["text"].replace("Why is it slow?", f"Task of {_AGENT}")
    assert "never land" not in json.dumps(document)
    [exchange], [main_exchange] = document["exchanges"], main["exchanges"]
    assert exchange["context_calls"] == main_exchange["context_calls"]
    assert exchange["context_calls"][0]["cited_context_ids"] == [_CONTEXT]
    assert exchange["context_reads"] == main_exchange["context_reads"]
    assert exchange["context_reads"][0]["requested_document_id"] == _DOCUMENT


def test_a_nested_subagent_names_the_subagent_that_started_it(tmp_path: Path) -> None:
    _subagent(tmp_path / "projects", meta={"spawnDepth": 1})
    _subagent(tmp_path / "projects", _NESTED, meta={"spawnDepth": 2, "parentAgentId": _AGENT})
    _sync(tmp_path)

    nested = _document(tmp_path, _NESTED)
    assert nested["parent_session_id"] == _document(tmp_path)["session_id"]
    assert nested["session_group_id"] == _SESSION


@pytest.mark.parametrize(
    "meta",
    [
        None,
        "{torn",
        [],
        {},
        {"spawnDepth": 2},
        {"spawnDepth": 1, "parentAgentId": "../../victim"},
        {"spawnDepth": 1, "parentAgentId": 7},
    ],
)
def test_a_parent_the_files_do_not_name_is_unknown(tmp_path: Path, meta: Any) -> None:
    _subagent(tmp_path / "projects", meta=meta)
    _sync(tmp_path)
    document = _document(tmp_path)
    assert document["parent_session_id"] is None
    assert document["session_group_id"] == _SESSION


def test_one_agent_id_in_two_sessions_is_two_documents(tmp_path: Path) -> None:
    for session in (_SESSION, _OTHER_SESSION):
        _main(tmp_path / "projects", session)
        _subagent(tmp_path / "projects", session=session, meta={"spawnDepth": 1})
    _sync(tmp_path)
    first = _landed(tmp_path)
    assert len(first) == 4
    _sync(tmp_path)
    assert _landed(tmp_path) == first


def test_a_copy_under_a_continued_session_is_skipped(tmp_path: Path) -> None:
    """Claude Code copies a session's subagents under the id that continues it,
    without the file naming their parent. Read as its own, the copy would be
    counted twice or replace the original's parent with an unknown one."""
    _subagent(tmp_path / "projects", meta={"spawnDepth": 1})
    copy = _subagent(tmp_path / "projects", under=_OTHER_SESSION)
    result = _sync(tmp_path)

    assert result.copied == (copy,)
    assert len(_landed(tmp_path)) == 1
    assert _document(tmp_path)["parent_session_id"] == _SESSION
    with pytest.raises(CopiedSubagentError):
        convert_file(copy, tmp_path / "landing", include_subagents=True)


def test_a_subagent_keeps_the_first_session_id_it_carries(tmp_path: Path) -> None:
    """A session takes the id its last records carry (issue #1099), but a
    subagent keeps its first: `is_copied_subagent` compares it with the folder
    the file sits in, so taking the last would skip the original as a copy."""
    projects = tmp_path / "projects"
    _main(projects)
    lines = _conversation("Task", session=_SESSION) + _conversation("More", session=_OTHER_SESSION)
    _subagent(projects, lines=lines)
    result = _sync(tmp_path)

    assert result.copied == ()
    assert _document(tmp_path)["session_group_id"] == _SESSION


def test_a_forked_subagents_prompt_is_read_past_the_result_beside_it(tmp_path: Path) -> None:
    """A fork opens with a copy of its parent's call, and its prompt shares a
    record with that call's result. Dropped as a tool-result carrier, the prompt
    took the whole document with it."""
    task, *rest = _conversation("Fork task")
    task["message"]["content"] = [
        {"type": "tool_result", "tool_use_id": "p1", "content": "parent output"},
        {"type": "text", "text": "Fork task"},
    ]
    parents = _record(
        "assistant",
        [{"type": "tool_use", "id": "p1", "name": "Agent", "input": {}}],
        session=_SESSION,
        sidechain=True,
    )
    reference = {"type": "fork-context-ref", "agentId": _AGENT, "parentSessionId": _SESSION}
    # A later one is a tool's result again, whatever stands beside it.
    later = _record(
        "user",
        [
            {"type": "tool_result", "tool_use_id": "t2", "content": "x"},
            {"type": "text", "text": "beside a result"},
        ],
        session=_SESSION,
        sidechain=True,
    )
    lines = [reference, parents, task, *rest, later]
    _subagent(tmp_path / "projects", meta={"spawnDepth": 1, "isFork": True}, lines=lines)
    _sync(tmp_path)

    document = _document(tmp_path)
    assert [e["heading"] for e in document["exchanges"]] == ["[0] Fork task"]
    assert len(document["exchanges"][0]["context_calls"]) == 1
    assert "parent output" not in json.dumps(document)
    assert "Agent" not in document["tools_used"]


def test_only_agent_files_in_a_subagents_directory_are_read(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    session = projects / "app" / _SESSION
    for name in ("subagents/other.jsonl", "tool-results/agent-1.jsonl",
                 "subagents/deeper/agent-1.jsonl"):
        _write(session / name, _conversation("Not a subagent's file"))
    assert _sync(tmp_path).written == ()


def test_a_linked_subagents_directory_is_not_followed(
    tmp_path: Path, make_junction: Callable[[Path, Path], None]
) -> None:
    outside = _subagent(tmp_path / "elsewhere", meta={"spawnDepth": 1}).parent
    session = tmp_path / "projects" / "app" / _SESSION
    session.mkdir(parents=True)
    make_junction(session / "subagents", outside)
    assert _sync(tmp_path).written == ()


def test_a_linked_file_is_neither_a_subagent_nor_its_parent_record(tmp_path: Path) -> None:
    outside = _subagent(tmp_path / "elsewhere", meta={"spawnDepth": 1})
    path = _subagent(tmp_path / "projects")
    try:
        path.with_suffix(".meta.json").symlink_to(outside.with_suffix(".meta.json"))
        path.with_name(f"agent-{_NESTED}.jsonl").symlink_to(outside)
    except OSError:
        # WinError 1314: creating a symlink needs a privilege Windows withholds.
        pytest.skip("symlinks are unavailable on this platform")
    assert len(_sync(tmp_path).written) == 1
    assert _document(tmp_path)["parent_session_id"] is None


def test_a_document_older_than_v16_cannot_name_a_parent(tmp_path: Path) -> None:
    _subagent(tmp_path / "projects", meta={"spawnDepth": 1})
    _sync(tmp_path)
    landed = _document(tmp_path)
    # An older document cannot have these (see the contract).
    del landed["involved_session_ids"], landed["automatic_review"]
    TranscriptDocument.model_validate({**landed, "schema_version": "transcript/v1.6"})
    payload = {**landed, "schema_version": "transcript/v1.5"}
    with pytest.raises(ValidationError, match=r"needs transcript/v1\.6"):
        TranscriptDocument.model_validate(payload)


def test_the_commands_take_subagents_only_with_the_flag(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    _main(projects)
    agent = _subagent(projects, meta={"spawnDepth": 1})
    _subagent(projects, under=_OTHER_SESSION)
    out = ["--out", str(tmp_path / "landing")]
    sync = ["transcripts", "sync", *out, "--claude-dir", str(projects), "--codex-dir",
            _no_sessions(tmp_path)]
    convert = ["transcripts", "convert", str(agent), *out]

    refused = CliRunner().invoke(cli, convert)
    assert refused.exit_code == 1
    assert "Pass --include-subagents" in refused.output
    synced = CliRunner().invoke(cli, sync)
    assert "wrote 1 transcript document(s)" in synced.output
    assert "copied" not in synced.output

    assert CliRunner().invoke(cli, [*convert, "--include-subagents"]).exit_code == 0
    synced = CliRunner().invoke(cli, [*sync, "--include-subagents"])
    assert "wrote 2 transcript document(s)" in synced.output
    assert "skipped 1 subagent transcript(s) copied from another session" in synced.output
