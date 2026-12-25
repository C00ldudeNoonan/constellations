"""A continued Claude Code session lands under its own id (issue #1099, ALE-1262).

Continuing a session under a new id can open the new transcript with a copy of
the first one's records, `sessionId` included. Named by the first id read, both
landed as one document, and the one converted last replaced the other."""
from __future__ import annotations

import json
import os
import re
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

from stel.transcripts import convert_file, sync_transcripts

_REFERENCE = Path(__file__).resolve().parents[1] / "docs" / "reference.md"
_FIRST = "0199aaaa-0000-4bbb-8ccc-000000000001"
_CONTINUED = "0199aaaa-0000-4bbb-8ccc-000000000002"


def _turn(session_id: str, text: str) -> dict[str, Any]:
    return {
        "type": "user",
        "sessionId": session_id,
        "isSidechain": False,
        "timestamp": "2026-12-21T09:00:00Z",
        "message": {"role": "user", "content": text},
    }


_SHARED = _turn(_FIRST, "Plan the ETL")
_FIRST_LINES = (_SHARED, _turn(_FIRST, "Build it in the first session"))
_CONTINUED_LINES = (_SHARED, _turn(_CONTINUED, "Profile it in the second session"))


def _write(path: Path, *lines: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    old = time.time() - 3600
    os.utime(path, (old, old))
    return path


def _sync(tmp_path: Path) -> dict[str, dict[str, Any]]:
    landing = tmp_path / "landing"
    sync_transcripts(
        out_dir=landing, claude_dir=tmp_path / "projects", codex_dir=None, min_idle_seconds=60
    )
    return {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in landing.glob("*.json")
    }


# Files are converted in path order, so the folder decides which comes last.
@pytest.mark.parametrize("continued_in", ["a-before", "z-after"])
def test_a_continued_session_and_the_one_it_came_from_both_land(
    tmp_path: Path, continued_in: str
) -> None:
    projects = tmp_path / "projects"
    _write(projects / "m-first" / f"{_FIRST}.jsonl", *_FIRST_LINES)
    _write(projects / continued_in / f"{_CONTINUED}.jsonl", *_CONTINUED_LINES)

    landed = _sync(tmp_path)

    assert set(landed) == {f"claude-code-{_FIRST}.json", f"claude-code-{_CONTINUED}.json"}
    first, continued = (landed[f"claude-code-{sid}.json"] for sid in (_FIRST, _CONTINUED))
    assert (first["session_id"], continued["session_id"]) == (_FIRST, _CONTINUED)
    assert "Build it in the first session" in first["text"]
    assert "Profile it in the second session" in continued["text"]
    assert "Build it" not in continued["text"]


def test_a_transcript_that_is_only_a_copy_so_far_leaves_the_first_alone(
    tmp_path: Path,
) -> None:
    projects = tmp_path / "projects"
    _write(projects / "app" / f"{_FIRST}.jsonl", *_FIRST_LINES)
    _write(projects / "z" / f"{_CONTINUED}.jsonl", _SHARED)

    landed = _sync(tmp_path)

    assert "Build it" in landed[f"claude-code-{_FIRST}.json"]["text"]
    assert landed[f"claude-code-{_CONTINUED}.json"]["session_id"] == _CONTINUED


@pytest.mark.parametrize(
    ("lines", "expected"), [(_FIRST_LINES, _FIRST), (_CONTINUED_LINES, _CONTINUED)]
)
def test_a_renamed_transcript_takes_the_id_its_last_records_carry(
    tmp_path: Path, lines: tuple[dict[str, Any], ...], expected: str
) -> None:
    """A copied prefix comes first, so the last id is the session's own."""
    landed = convert_file(_write(tmp_path / "backup.jsonl", *lines), tmp_path / "out")
    assert landed is not None
    assert landed.name == f"claude-code-{expected}.json"


def test_the_documented_script_lists_only_misnamed_documents_landed_again(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first session's transcript is gone, so sync does not rewrite its
    name, which still holds the continued session. A misnamed document that has
    not landed again may be the only copy, and is not listed."""
    source = _write(
        tmp_path / "projects" / "app" / f"{_CONTINUED}.jsonl", *_CONTINUED_LINES
    )
    landing = tmp_path / "landing"
    document = _sync(tmp_path)[f"claude-code-{_CONTINUED}.json"]
    misnamed = landing / f"claude-code-{_FIRST}.json"
    misnamed.write_text(json.dumps({**document, "session_id": _FIRST}), encoding="utf-8")
    gone = "0199aaaa-0000-4bbb-8ccc-000000000003"
    only_copy = landing / "claude-code-0199aaaa-0000-4bbb-8ccc-000000000004.json"
    only_copy.write_text(
        json.dumps({**document, "source_path": str(source.with_name(f"{gone}.jsonl"))}),
        encoding="utf-8",
    )

    blocks = re.findall(r"```python\n(.*?)```", _REFERENCE.read_text(encoding="utf-8"), re.S)
    [script] = [textwrap.dedent(block) for block in blocks if "claude-code-{source}" in block]
    exec(script.replace("<landing-dir>", landing.as_posix()), {})
    assert capsys.readouterr().out.split() == [str(misnamed)]
