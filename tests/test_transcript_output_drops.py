"""Output that reaches a Claude Code transcript as a user turn is dropped like a
tool result (issue #972, audit PARSE-02).

The reduction contract drops tool result bodies, but Claude Code also writes
some output as an ordinary user record: `!` shell mode, a slash command's
output, a background task's completion notice, and the summary compaction
writes. Each record below copies the shape of a real one: its flags, and its
tags in their order. The text inside is synthetic. Every record carries a
canary that must not reach the landing document.

The `!` shell shape is the one this machine's transcripts had no example of. It
follows Claude Code's own format: a `<bash-input>` record, then a record that
holds `<bash-stdout>` and `<bash-stderr>`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from stel.transcripts import convert_file

_SID = "0f5a2c1e-1111-4aaa-8bbb-000000000009"
_CANARY = "CANARY7d31a0"
_PROMPT = "Fix the rounding test"
_PROSE = "Reading the formatter first."


def _record(content: Any, **flags: Any) -> dict[str, Any]:
    return {
        "type": "user",
        "sessionId": _SID,
        "cwd": "/work/app",
        "gitBranch": "main",
        "isSidechain": False,
        "userType": "external",
        "timestamp": "2026-12-21T10:00:01Z",
        "message": {"role": "user", "content": content},
        **flags,
    }


_OUTPUT_RECORDS: dict[str, list[dict[str, Any]]] = {
    "shell": [
        _record(f"<bash-input>cat ~/.netrc {_CANARY}</bash-input>"),
        _record(
            f"<bash-stdout>machine example.com password {_CANARY}</bash-stdout>"
            f"<bash-stderr>{_CANARY}</bash-stderr>"
        ),
    ],
    "slash-command": [
        _record(f"<local-command-stdout>Config: token={_CANARY}</local-command-stdout>"),
    ],
    "slash-command-stderr": [
        _record(f"<local-command-stderr>{_CANARY}</local-command-stderr>"),
    ],
    "task-notification": [
        _record(
            "<task-notification>\n<task-id>b9y6253ks</task-id>\n"
            "<tool-use-id>toolu_01</tool-use-id>\n"
            "<output-file>/tmp/tasks/b9y6253ks.output</output-file>\n"
            "<status>completed</status>\n"
            f"<summary>Background command finished: {_CANARY}</summary>\n"
            f"<result>{_CANARY}</result>\n</task-notification>"
        ),
    ],
    "compact-summary": [
        _record(
            "This session is being continued from a previous conversation. "
            f"The test printed {_CANARY}.",
            isCompactSummary=True,
            isVisibleInTranscriptOnly=True,
        ),
    ],
    "compact-summary-as-blocks": [
        _record(
            [{"type": "text", "text": f"Summary: {_CANARY}"}],
            isCompactSummary=True,
            isVisibleInTranscriptOnly=True,
        ),
    ],
    "unclosed-wrapper": [
        _record(f"<bash-stdout>{_CANARY} cut off mid-write"),
    ],
    # Output is arbitrary text, so it can print a closing tag of its own; that
    # must not end the wrapper early and leak what follows.
    "output-printing-a-closing-tag": [
        _record(f"<bash-stdout>grep: </bash-stdout> {_CANARY}</bash-stdout>"),
    ],
    "result-quoting-the-wrapper": [
        _record(
            "<task-notification>\n<result>The parser drops "
            f"`</task-notification>` records. {_CANARY}</result>\n"
            "</task-notification>"
        ),
    ],
}


def _session(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    assistant = {
        "type": "assistant",
        "sessionId": _SID,
        "timestamp": "2026-12-21T10:00:02Z",
        "message": {"role": "assistant", "content": [{"type": "text", "text": _PROSE}]},
    }
    return [_record(_PROMPT), *records, assistant]


def _landed(tmp_path: Path, lines: list[dict[str, Any]]) -> dict[str, Any]:
    source = tmp_path / "session.jsonl"
    source.write_text(
        "\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8"
    )
    landed = convert_file(source, tmp_path / "out")
    assert landed is not None
    return json.loads(landed.read_text(encoding="utf-8"))


@pytest.mark.parametrize("kind", sorted(_OUTPUT_RECORDS))
def test_output_carried_as_a_user_turn_never_lands(tmp_path: Path, kind: str) -> None:
    document = _landed(tmp_path, _session(_OUTPUT_RECORDS[kind]))

    assert _CANARY not in json.dumps(document)
    # The output opened no exchange of its own: the prose that followed it
    # still belongs to the prompt before it.
    assert [exchange["heading"] for exchange in document["exchanges"]] == [
        f"[0] {_PROMPT}"
    ]
    assert _PROSE in document["text"]


def test_a_prompt_around_a_wrapper_keeps_its_own_words(tmp_path: Path) -> None:
    """Only the wrapper goes. A prompt that quotes output inside one keeps the
    words typed around it, as a prompt that mentions a tool result would."""
    turn = _record(
        f"Why does this fail?\n<bash-stdout>{_CANARY}</bash-stdout>\nIt used to pass."
    )
    document = _landed(tmp_path, [turn])

    assert _CANARY not in json.dumps(document)
    assert document["exchanges"][0]["heading"] == "[0] Why does this fail?"
    assert "It used to pass." in document["text"]
