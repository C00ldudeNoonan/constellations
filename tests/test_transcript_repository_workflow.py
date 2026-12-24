"""A converted transcript records the session's repository and workflows
(issue #1038, ALE-1169), so a sharing rule (ADR-0083) can match on them.

The workflow records below copy the shape of real ones: their flags, keys and
tags in order, as Claude Code and Codex wrote them on this machine in
2026-12. Every value inside is synthetic: no prompt, path, name or id comes
from a real session.

The repository is a normalized identity. A remote URL can carry a token, so
every test that puts one in checks that no part of it reaches the landing
document.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from stel.transcripts import TranscriptDocument, build_document, convert_file, parse_transcript
from stel.transcripts.repository import normalize_remote

_SID = "0f5a2c1e-1111-4aaa-8bbb-00000000a038"
_CANARY = "ghp_CANARY0a1b2c3d"
_IDENTITY = "github.com/acme/platform"


def _write_jsonl(path: Path, lines: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    return path


def _claude_user(cwd: str, content: Any, **extra: Any) -> dict[str, Any]:
    return {
        "parentUuid": None,
        "isSidechain": False,
        "userType": "external",
        "entrypoint": "claude-desktop",
        "cwd": cwd,
        "sessionId": _SID,
        "gitBranch": "main",
        "type": "user",
        "message": {"role": "user", "content": content},
        "timestamp": "2026-12-21T09:00:00Z",
        **extra,
    }


def _claude_assistant(cwd: str, content: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "isSidechain": False,
        "cwd": cwd,
        "sessionId": _SID,
        "gitBranch": "main",
        "type": "assistant",
        "message": {"role": "assistant", "content": content},
        "timestamp": "2026-12-21T09:00:05Z",
    }


def _claude_session(tmp_path: Path, *cwds: str) -> Path:
    lines = [_claude_user(cwd, f"Prompt in directory {i}") for i, cwd in enumerate(cwds)]
    return _write_jsonl(tmp_path / "session.jsonl", lines)


def _codex_session(tmp_path: Path, meta: dict[str, Any], *prompts: str) -> Path:
    lines: list[dict[str, Any]] = [
        {
            "timestamp": "2026-12-21T09:00:00Z",
            "type": "session_meta",
            "payload": {"session_id": _SID, "id": _SID, "cwd": str(tmp_path), **meta},
        }
    ]
    for prompt in prompts or ("Profile the ETL job",):
        lines.append(
            {
                "timestamp": "2026-12-21T09:00:02Z",
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": prompt}],
                },
            }
        )
    return _write_jsonl(tmp_path / "rollout-x.jsonl", lines)


def _checkout(root: Path, config: str) -> Path:
    (root / ".git").mkdir(parents=True)
    (root / ".git" / "config").write_text(config, encoding="utf-8")
    return root


def _remote_config(url: str, name: str = "origin") -> str:
    return (
        "[core]\n\trepositoryformatversion = 0\n"
        f'[remote "{name}"]\n\turl = {url}\n\tfetch = +refs/heads/*:refs/remotes/{name}/*\n'
        '[branch "main"]\n\tremote = origin\n'
    )


def _document(path: Path) -> TranscriptDocument:
    session = parse_transcript(path)
    assert session is not None
    document = build_document(session)
    assert document is not None
    return document


# --- repository identity ---------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/acme/platform.git",
        "https://github.com/acme/platform",
        "https://GitHub.com/Acme/Platform.git/",
        "http://github.com/acme/platform",
        "git@github.com:acme/platform.git",
        "github.com:acme/platform",
        "ssh://git@github.com/acme/platform.git",
        "ssh://git@github.com:22/acme/platform",
        "git+ssh://git@github.com/acme/platform.git",
        "git://github.com/acme/platform.git",
    ],
)
def test_https_and_ssh_remotes_of_one_repository_give_one_identity(url: str) -> None:
    assert normalize_remote(url) == _IDENTITY


@pytest.mark.parametrize(
    "url",
    [
        f"https://x-access-token:{_CANARY}@github.com/acme/platform.git",
        f"https://{_CANARY}@github.com/acme/platform.git",
        f"https://user:p@ss{_CANARY}@github.com/acme/platform.git",
        f"ssh://{_CANARY}@github.com:2222/acme/platform.git",
    ],
)
def test_credentials_in_a_remote_never_reach_the_document(tmp_path: Path, url: str) -> None:
    """Both routes: the remote Codex recorded, and the one a checkout holds."""
    assert normalize_remote(url) == _IDENTITY

    codex = _document(_codex_session(tmp_path / "codex", {"git": {"repository_url": url}}))
    repo = _checkout(tmp_path / "repo", _remote_config(url))
    claude = _document(_claude_session(tmp_path / "claude", str(repo)))

    assert codex.repository is not None and codex.repository.source == "transcript"
    assert claude.repository is not None and claude.repository.source == "checkout"
    for document in (codex, claude):
        assert document.repository is not None
        assert document.repository.identity == _IDENTITY
        dumped = document.model_dump_json()
        assert _CANARY not in dumped
        assert "x-access-token" not in dumped


@pytest.mark.parametrize(
    "url",
    [
        "/home/someone/repos/platform",
        "C:\\Users\\someone\\platform",
        "C:/Users/someone/platform",
        "file:///home/someone/platform.git",
        "../platform",
        f"https://github.com/acme/platform.git?access_token={_CANARY}",
        "https://github.com/acme/%2e%2e/platform",
        "https://github.com/acme/../platform",
        "https://[::1]/acme/platform",
        "https://github.com",
        "",
    ],
)
def test_a_remote_that_is_not_a_plain_host_and_path_is_never_stored(
    tmp_path: Path, url: str
) -> None:
    """A local path names a person's directories; anything else unusual may
    carry a secret. Neither is stored as written."""
    assert normalize_remote(url) is None
    if not url:
        return
    document = _document(_codex_session(tmp_path, {"git": {"repository_url": url}}))
    assert document.repository is not None
    assert document.repository.status == "unrecognized_remote"
    assert document.repository.identity is None
    assert _CANARY not in document.model_dump_json()


def test_a_codex_rollout_without_a_remote_records_no_remote(tmp_path: Path) -> None:
    document = _document(_codex_session(tmp_path, {"git": {"commit_hash": "ab" * 20}}))
    assert document.repository is not None
    assert document.repository.model_dump() == {
        "identity": None,
        "status": "no_remote",
        "source": "transcript",
    }


def test_a_checkout_without_a_remote_records_no_remote(tmp_path: Path) -> None:
    repo = _checkout(tmp_path / "repo", "[core]\n\tbare = false\n")
    document = _document(_claude_session(tmp_path, str(repo)))
    assert document.repository is not None
    assert document.repository.status == "no_remote"
    assert document.repository.source == "checkout"


def test_a_remote_in_an_included_file_is_unknown_not_absent(tmp_path: Path) -> None:
    repo = _checkout(tmp_path / "repo", "[include]\n\tpath = remotes.inc\n")
    document = _document(_claude_session(tmp_path, str(repo)))
    assert document.repository is not None
    assert document.repository.status == "unreadable"


def test_a_missing_directory_is_unknown(tmp_path: Path) -> None:
    document = _document(_claude_session(tmp_path, str(tmp_path / "moved-away")))
    assert document.repository is not None
    assert document.repository.model_dump() == {
        "identity": None,
        "status": "missing_directory",
        "source": "checkout",
    }


def test_a_directory_outside_any_repository(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    document = _document(_claude_session(tmp_path, str(plain)))
    assert document.repository is not None
    # tmp_path is never inside a git checkout on CI or here; if it were, the
    # answer would be that checkout's and this test would say so.
    assert document.repository.status == "not_a_repository"


def test_no_recorded_directory_reads_nothing(tmp_path: Path) -> None:
    line = _claude_user("/unused", "A prompt")
    del line["cwd"]
    document = _document(_write_jsonl(tmp_path / "session.jsonl", [line]))
    assert document.repository is not None
    assert document.repository.model_dump() == {
        "identity": None,
        "status": "no_directory",
        "source": None,
    }


def test_a_subdirectory_and_a_linked_worktree_find_their_repository(tmp_path: Path) -> None:
    repo = _checkout(tmp_path / "repo", _remote_config("git@github.com:acme/platform.git"))
    sub = repo / "src" / "pkg"
    sub.mkdir(parents=True)
    worktree_git = repo / ".git" / "worktrees" / "wt"
    worktree_git.mkdir(parents=True)
    (worktree_git / "commondir").write_text("../..\n", encoding="utf-8")
    worktree = tmp_path / "wt"
    worktree.mkdir()
    (worktree / ".git").write_text(f"gitdir: {worktree_git}\n", encoding="utf-8")

    document = _document(_claude_session(tmp_path, str(sub), str(worktree)))
    assert document.repository is not None
    assert document.repository.identity == _IDENTITY


def test_origin_is_preferred_and_several_other_remotes_are_unknown(tmp_path: Path) -> None:
    fork = _checkout(
        tmp_path / "fork",
        _remote_config("https://github.com/acme/platform.git", "upstream")
        + _remote_config("https://github.com/someone/platform.git", "origin"),
    )
    # A fork's checkout records the fork: `origin` is what it was cloned from.
    forked = _document(_claude_session(tmp_path / "a", str(fork))).repository
    assert forked is not None and forked.identity == "github.com/someone/platform"

    two = _checkout(
        tmp_path / "two",
        _remote_config("https://github.com/acme/platform.git", "upstream")
        + _remote_config("https://gitlab.com/acme/platform.git", "mirror"),
    )
    several = _document(_claude_session(tmp_path / "b", str(two))).repository
    assert several is not None and several.status == "several_remotes"


def test_a_session_across_two_repositories_is_unknown(tmp_path: Path) -> None:
    first = _checkout(tmp_path / "one", _remote_config("https://github.com/acme/platform"))
    second = _checkout(tmp_path / "two", _remote_config("https://github.com/acme/other"))
    document = _document(_claude_session(tmp_path, str(first), str(second)))
    assert document.repository is not None
    assert document.repository.status == "several_repositories"
    assert document.repository.identity is None


def test_the_transcript_remote_wins_over_the_checkout(tmp_path: Path) -> None:
    """A re-pointed checkout must not rewrite what Codex saw at session time."""
    _checkout(tmp_path, _remote_config("https://github.com/acme/re-pointed"))
    document = _document(
        _codex_session(tmp_path, {"git": {"repository_url": "https://github.com/acme/platform"}})
    )
    assert document.repository is not None
    assert document.repository.identity == _IDENTITY
    assert document.repository.source == "transcript"


# --- workflows --------------------------------------------------------------


def test_a_claude_code_scheduled_task_is_a_workflow(tmp_path: Path) -> None:
    """Shape of a real scheduled run: a `scheduled-trigger` origin, a reminder
    ahead of the tag, and a `file` attribute holding a local path."""
    text = (
        "<system-reminder>\nInjected context.\n</system-reminder>\n"
        '<scheduled-task name="nightly-triage" file="/home/someone/.claude/'
        'scheduled-tasks/nightly-triage/SKILL.md">\n'
        "Goal: synthetic.\n</scheduled-task>"
    )
    line = _claude_user(
        "/work/app",
        text,
        promptSource="system",
        origin={"kind": "task-notification", "subkind": "scheduled-trigger"},
    )
    document = _document(_write_jsonl(tmp_path / "s.jsonl", [line]))
    assert document.workflows is not None
    assert [w.model_dump() for w in document.workflows] == [
        {"kind": "scheduled", "name": "nightly-triage", "exchange_ordinal": 0}
    ]


def test_a_slash_command_and_a_skill_are_workflows(tmp_path: Path) -> None:
    lines = [
        _claude_user("/work/app", "Look at the failing test"),
        _claude_user(
            "/work/app",
            "<command-message>start-issue</command-message>\n"
            "<command-name>/start-issue</command-name>\n"
            "<command-args>synthetic arguments</command-args>",
        ),
        _claude_assistant(
            "/work/app",
            [
                {
                    "type": "tool_use",
                    "id": "tu_1",
                    "name": "Skill",
                    "input": {"skill": "plugin:code-review", "args": "synthetic"},
                },
                {
                    "type": "tool_use",
                    "id": "tu_2",
                    "name": "Skill",
                    "input": {"skill": "plugin:code-review"},
                },
            ],
        ),
    ]
    document = _document(_write_jsonl(tmp_path / "s.jsonl", lines))
    assert document.workflows is not None
    assert [w.model_dump() for w in document.workflows] == [
        {"kind": "slash_command", "name": "start-issue", "exchange_ordinal": 1},
        {"kind": "skill", "name": "plugin:code-review", "exchange_ordinal": 1},
    ]
    assert "synthetic arguments" not in json.dumps(
        [w.model_dump() for w in document.workflows]
    )


def test_a_session_without_a_workflow_records_none(tmp_path: Path) -> None:
    """A prompt that only quotes a command's tags is not a command."""
    lines = [
        _claude_user("/work/app", "Why does <command-name>/deploy</command-name> appear here?"),
        _claude_user("/work/app", 'Explain <scheduled-task name="x"> please'),
    ]
    document = _document(_write_jsonl(tmp_path / "s.jsonl", lines))
    assert document.workflows == ()


def test_a_workflow_name_that_is_not_an_identifier_is_unknown(tmp_path: Path) -> None:
    line = _claude_user(
        "/work/app",
        '<scheduled-task name="../../etc passwd" file="x">body</scheduled-task>',
        origin={"kind": "task-notification", "subkind": "scheduled-trigger"},
    )
    document = _document(_write_jsonl(tmp_path / "s.jsonl", [line]))
    assert document.workflows is not None
    assert [(w.kind, w.name) for w in document.workflows] == [("scheduled", None)]


def test_a_codex_automation_is_a_scheduled_workflow(tmp_path: Path) -> None:
    """Codex puts its injected AGENTS.md text in a user message first, then
    the automation's own prompt."""
    path = _codex_session(
        tmp_path,
        {"thread_source": "automation", "source": "vscode", "git": {"commit_hash": "ab"}},
        "# AGENTS.md instructions for the workspace\n\nSynthetic.",
        "Automation: Nightly triage\nAutomation ID: nightly-triage\n"
        "Automation memory: synthetic\nLast run: synthetic\n\nSynthetic body.",
    )
    document = _document(path)
    assert document.workflows is not None
    assert [w.model_dump() for w in document.workflows] == [
        {"kind": "scheduled", "name": "nightly-triage", "exchange_ordinal": 1}
    ]


def test_codex_workflows_are_unknown_when_the_rollout_cannot_show_them(
    tmp_path: Path,
) -> None:
    interactive = _document(_codex_session(tmp_path / "a", {"thread_source": "user"}))
    assert interactive.workflows == ()
    older = _document(_codex_session(tmp_path / "b", {}))
    assert older.workflows is None


# --- contract ---------------------------------------------------------------


def _v12_document() -> dict[str, Any]:
    return {
        "schema_version": "transcript/v1.2",
        "harness": "claude-code",
        "session_id": _SID,
        "source_path": "s.jsonl",
        "project_path": "/work/app",
        "git_branch": "main",
        "started_at": None,
        "ended_at": None,
        "exchange_count": 0,
        "tools_used": [],
        "files_touched": [],
        "text": "",
        "exchanges": [],
    }


def test_an_older_document_still_loads_with_both_fields_unrecorded() -> None:
    for version in ("transcript/v1", "transcript/v1.1", "transcript/v1.2"):
        document = TranscriptDocument.model_validate(
            {**_v12_document(), "schema_version": version}
        )
        assert document.repository is None
        assert document.workflows is None


@pytest.mark.parametrize(
    "repository",
    [
        {"identity": f"x:{_CANARY}@github.com/acme/platform", "status": "known",
         "source": "transcript"},
        {"identity": "https://github.com/acme/platform", "status": "known",
         "source": "transcript"},
        {"identity": _IDENTITY, "status": "no_remote", "source": "checkout"},
        {"identity": None, "status": "known", "source": "checkout"},
        {"identity": None, "status": "missing_directory", "source": None},
    ],
)
def test_the_contract_refuses_an_inconsistent_repository(repository: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TranscriptDocument.model_validate(
            {**_v12_document(), "schema_version": "transcript/v1.3", "repository": repository}
        )


def test_a_landed_document_is_the_current_version_and_validates(tmp_path: Path) -> None:
    landed = convert_file(_claude_session(tmp_path, "/work/app"), tmp_path / "out")
    assert landed is not None
    payload = json.loads(landed.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "transcript/v1.5"
    TranscriptDocument.model_validate(payload)
