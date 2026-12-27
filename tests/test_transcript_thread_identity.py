"""One landing document per Codex thread (issue #1052, ALE-1209).

A Codex session's main thread, subagents and forks each write their own rollout
under one shared `session_id`. Keyed on that id they overwrote each other: 621
documents landed in 173 files."""
from __future__ import annotations

import json
import os
import re
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from stel.transcripts import convert_file, sync_transcripts
from stel.transcripts.contract import TranscriptDocument
from stel.transcripts.convert import SyncResult

_REFERENCE = Path(__file__).resolve().parents[1] / "docs" / "reference.md"

_SESSION = "0199aaaa-0000-7bbb-8ccc-000000000001"
_SUBAGENT = "0199aaaa-0000-7bbb-8ccc-000000000002"
_FORK = "0199aaaa-0000-7bbb-8ccc-000000000003"


def _meta(**payload: Any) -> dict[str, Any]:
    return {
        "timestamp": "2026-12-21T09:00:00Z",
        "type": "session_meta",
        "payload": {"cwd": "/work/app", **payload},
    }


def _prompt(text: str) -> dict[str, Any]:
    return {
        "timestamp": "2026-12-21T09:00:02Z",
        "type": "response_item",
        "payload": {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": text}],
        },
    }


def _write_jsonl(path: Path, *lines: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    old = time.time() - 3600
    os.utime(path, (old, old))
    return path


def _sync(tmp_path: Path) -> SyncResult:
    return sync_transcripts(
        out_dir=tmp_path / "landing",
        claude_dir=tmp_path / "projects",
        codex_dir=tmp_path / "sessions",
        min_idle_seconds=60,
    )


def _landed(tmp_path: Path) -> dict[str, dict[str, Any]]:
    return {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in (tmp_path / "landing").glob("*.json")
    }


def _converted(tmp_path: Path, *lines: dict[str, Any]) -> dict[str, Any]:
    landed = convert_file(_write_jsonl(tmp_path / "rollout-x.jsonl", *lines), tmp_path / "out")
    assert landed is not None
    return json.loads(landed.read_text(encoding="utf-8"))


def _codex_session(sessions: Path) -> None:
    """One session's three rollouts. The fork repeats its parent's records
    after its own `session_meta`."""
    main = _meta(id=_SESSION, session_id=_SESSION)
    _write_jsonl(sessions / f"rollout-a-{_SESSION}.jsonl", main, _prompt("Plan the ETL"))
    _write_jsonl(
        sessions / f"rollout-b-{_SUBAGENT}.jsonl",
        _meta(id=_SUBAGENT, session_id=_SESSION),
        _prompt("Profile the insert loop"),
    )
    _write_jsonl(
        sessions / f"rollout-c-{_FORK}.jsonl",
        _meta(id=_FORK, session_id=_SESSION),
        main,
        _prompt("Plan the ETL"),
        _prompt("Try it in batches"),
    )


def test_each_codex_thread_of_a_session_lands_its_own_document(tmp_path: Path) -> None:
    _codex_session(tmp_path / "sessions")
    result = _sync(tmp_path)

    landed = _landed(tmp_path)
    assert set(landed) == {f"codex-{sid}.json" for sid in (_SESSION, _SUBAGENT, _FORK)}
    assert len(set(result.written)) == len(result.written) == 3
    for name, document in landed.items():
        assert name == f"codex-{document['session_id']}.json"
        assert document["session_group_id"] == _SESSION
    # History a fork's rollout repeats is kept, not deduplicated: each document
    # is what its own rollout holds.
    assert [
        exchange["heading"] for exchange in landed[f"codex-{_FORK}.json"]["exchanges"]
    ] == ["[0] Plan the ETL", "[1] Try it in batches"]


@pytest.mark.parametrize("missing", [{}, {"id": None}, {"id": ""}, {"id": 7}])
def test_a_rollout_without_a_thread_id_falls_back_to_the_session_id(
    tmp_path: Path, missing: dict[str, Any]
) -> None:
    document = _converted(tmp_path, _meta(session_id=_SESSION, **missing), _prompt("Go"))
    assert document["session_id"] == document["session_group_id"] == _SESSION


@pytest.mark.parametrize("shared", [{}, {"session_id": "x/../../victim"}])
def test_an_absent_or_hostile_shared_id_is_unrecorded(
    tmp_path: Path, shared: dict[str, Any]
) -> None:
    """The shared id names no file, so a hostile one costs the field and not
    the document, and its text never lands (issue #966)."""
    document = _converted(tmp_path, _meta(id=_FORK, **shared), _prompt("Go"))
    assert document["session_id"] == _FORK
    assert document["session_group_id"] is None
    assert "victim" not in json.dumps(document)


def test_a_claude_code_subagent_file_leaves_the_sessions_document_alone(
    tmp_path: Path,
) -> None:
    """A Claude Code subagent's file carries its session's `sessionId` too, but
    every record in it is a sidechain one, so it converts to no document."""

    def user(text: str, *, sidechain: bool) -> dict[str, Any]:
        return {
            "type": "user",
            "sessionId": _SESSION,
            "isSidechain": sidechain,
            "message": {"role": "user", "content": text},
        }

    project = tmp_path / "projects" / "app"
    _write_jsonl(project / f"{_SESSION}.jsonl", user("Plan the ETL", sidechain=False))
    # Sorted before and after the session's own file, and in its own folder.
    for name in ("00-agent", "agent-1", f"{_SESSION}/subagents/agent-2"):
        _write_jsonl(project / f"{name}.jsonl", user("Subagent task", sidechain=True))

    assert len(_sync(tmp_path).written) == 1
    document = _landed(tmp_path)[f"claude-code-{_SESSION}.json"]
    assert "Plan the ETL" in document["text"]
    assert "Subagent task" not in document["text"]
    assert document["session_group_id"] is None


@pytest.mark.parametrize(
    "version", ["transcript/v1", "transcript/v1.1", "transcript/v1.2", "transcript/v1.3"]
)
def test_an_older_document_validates_with_no_group_recorded(
    tmp_path: Path, version: str
) -> None:
    payload = _converted(tmp_path, _meta(id=_FORK, session_id=_SESSION), _prompt("Go"))
    assert payload["schema_version"] == "transcript/v1.8"
    del payload["session_group_id"]
    # An older document cannot have these (see the contract).
    del payload["involved_session_ids"], payload["automatic_review"]
    document = TranscriptDocument.model_validate({**payload, "schema_version": version})
    assert document.session_group_id is None


def test_the_contract_refuses_a_hostile_group_id(tmp_path: Path) -> None:
    payload = _converted(tmp_path, _meta(id=_FORK, session_id=_SESSION), _prompt("Go"))
    with pytest.raises(ValidationError):
        TranscriptDocument.model_validate({**payload, "session_group_id": "x/../victim"})


def test_the_documented_script_lists_only_superseded_documents(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Upgrading: sync never deletes, so a document named by a shared id no
    remaining thread has stays behind. The script in docs/reference.md lists it,
    and leaves out a document whose rollout is gone: that is the only copy."""
    orphan_session = "0199aaaa-0000-7bbb-8ccc-000000000009"
    rollout = _write_jsonl(
        tmp_path / "sessions" / f"rollout-b-{_SUBAGENT}.jsonl",
        _meta(id=_SUBAGENT, session_id=orphan_session),
        _prompt("Profile the insert loop"),
    )
    landing = tmp_path / "landing"
    old = _converted(tmp_path, _meta(id=orphan_session), _prompt("Go"))
    del old["session_group_id"]
    old["schema_version"] = "transcript/v1.3"
    landing.mkdir()
    superseded = landing / f"codex-{orphan_session}.json"
    superseded.write_text(
        json.dumps({**old, "source_path": f"{rollout}.zst"}), encoding="utf-8"
    )
    only_copy = landing / f"codex-{_FORK}.json"
    only_copy.write_text(
        json.dumps({**old, "session_id": _FORK, "source_path": "rollout-gone.jsonl"}),
        encoding="utf-8",
    )

    _sync(tmp_path)
    assert superseded.exists()
    assert only_copy.exists()

    blocks = re.findall(
        r"```python\n(.*?)```", _REFERENCE.read_text(encoding="utf-8"), re.S
    )
    [source] = [
        textwrap.dedent(block)
        for block in blocks
        if "session_group_id" in block and "<landing-dir>" in block
    ]
    exec(source.replace("<landing-dir>", landing.as_posix()), {})
    assert capsys.readouterr().out.split() == [str(superseded)]
