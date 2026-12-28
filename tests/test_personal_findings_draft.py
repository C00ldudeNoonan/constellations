"""The personal template's findings draft (issue #1115, ADR-0093).

A language model can write the first draft of a session's findings. The
template ships that model switched off, so what is pinned here is: a new
project builds with no provider and calls none; turning it on is the two
comment blocks the template names; only the sessions the person listed are
sent; the draft reaches a file only through `stel share draft`, which calls no
model and replaces nothing; and neither the transcript nor the draft reaches
a log or an artifact.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import ClassVar

import duckdb
import pytest
from click.testing import CliRunner, Result

from stel.cli import cli
from stel.providers import (
    InferenceProvider,
    InferenceRequest,
    InferenceResult,
    ProviderCredential,
    ProviderRuntimeOptions,
    ProviderUsage,
    register_inference_provider,
)
from stel.providers import registry as provider_registry
from stel.sharing import redaction
from tests.support_credentials import everything_printed
from tests.support_share import write_policy
from tests.support_share_sessions import document, exchange

# Runs a whole project, so it belongs to the `e2e` tier (issue #518).
pytestmark = pytest.mark.e2e

NAME = "mine"
CHOSEN = "0f5a2c1e-0000-4aaa-8bbb-000000000001"
OTHER = "0f5a2c1e-0000-4aaa-8bbb-000000000002"
# Words that appear only in a transcript, and only in a draft.
SAID = "TRANSCRIPTCANARY_7f31 the quorum timeout was forty seconds"
DRAFTED = "DRAFTCANARY_2c90 the lock is held for the whole run"
DRAFT = f"# Why the nightly build stalled\n\n## {DRAFTED}\nExchanges: 0, 1\n\nRaise the timeout.\n"


@register_inference_provider
class _Drafter(InferenceProvider):
    """Stands in for the provider the person would choose."""

    provider_name = "drafter-fake-1115"
    implementation_version = "1"
    requires_credentials = False
    default_model = "fake-model"

    seen: ClassVar[list[str]] = []
    draft: ClassVar[str] = DRAFT

    def complete(
        self,
        request: InferenceRequest,
        *,
        credential: ProviderCredential | None,
        runtime: ProviderRuntimeOptions,
    ) -> InferenceResult:
        del credential, runtime
        type(self).seen.append(request.content)
        return InferenceResult(
            {"findings_markdown": type(self).draft},
            usage=ProviderUsage(input_tokens=10, output_tokens=5),
        )


@pytest.fixture(autouse=True)
def _reset_drafter() -> None:
    _Drafter.seen = []
    _Drafter.draft = DRAFT


def _stel(project: Path, *args: str) -> Result:
    return CliRunner().invoke(cli, ["--project-dir", str(project), *args])


def _ran(project: Path, *args: str) -> Result:
    result = _stel(project, *args)
    assert result.exit_code == 0, everything_printed(result)
    return result


@pytest.fixture
def project(tmp_path: Path) -> Path:
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path) as cwd:
        result = runner.invoke(cli, ["init", NAME, "--template", "personal"])
        assert result.exit_code == 0, result.output
        return Path(cwd) / NAME


def _land(project: Path, session_id: str) -> Path:
    landed = project / "transcripts" / f"claude-code-{session_id}.json"
    text = f"## [0] Go\n\n{SAID}\n\n## [1] Go\n\nDone.\n"
    landed.write_text(
        document(session_id, exchange(0), exchange(1), text=text).model_dump_json(),
        encoding="utf-8",
    )
    return landed


def _choose(project: Path, session_id: str) -> None:
    path = project / "sql" / "findings_draft_inputs.sql"
    sql = path.read_text(encoding="utf-8")
    assert sql.count("'no-session-chosen-yet'") == 1
    path.write_text(sql.replace("'no-session-chosen-yet'", f"'{session_id}'"), encoding="utf-8")


def _uncommented(text: str, first_line: str, *, through_blank_lines: bool) -> str:
    """`text` with the comment block that starts at `first_line` switched on,
    the way the template's own comments tell the person to."""
    lines = text.split("\n")
    start = lines.index(first_line)
    indent = first_line[: first_line.index("#")]
    end = start
    while end < len(lines) and lines[end].startswith(f"{indent}#"):
        if lines[end] == f"{indent}#" and not through_blank_lines:
            break
        lines[end] = (indent + lines[end][len(indent) + 2 :]).rstrip()
        end += 1
    assert end > start + 2, "the block was not found"
    return "\n".join(lines)


def _turn_on(project: Path, *, provider: str) -> None:
    model = project / "models" / "findings_draft.yml"
    model.write_text(
        _uncommented(model.read_text(encoding="utf-8"), "  # - name: findings_draft",
                     through_blank_lines=True),
        encoding="utf-8",
    )
    profile = project / "profiles.yml"
    on = _uncommented(
        profile.read_text(encoding="utf-8"), "      # llm:", through_blank_lines=False
    )
    # The test's stand-in for the hosted provider the block names.
    assert on.count("provider: anthropic") == 1
    on = on.replace("provider: anthropic", f"provider: {provider}")
    on = re.sub(r"\n +model: claude-[a-z0-9-]+\n +api_key_env: ANTHROPIC_API_KEY", "", on)
    profile.write_text(on, encoding="utf-8")


def _tables(project: Path) -> set[str]:
    with duckdb.connect(str(project / "target" / "personal.duckdb"), read_only=True) as con:
        found = con.execute("select table_name from information_schema.tables").fetchall()
    return {row[0] for row in found}


def test_a_new_project_builds_with_no_provider_and_calls_no_model(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drafting is off as scaffolded, even with a session chosen for it."""

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a new personal project asked for an inference provider")

    monkeypatch.setattr(provider_registry, "get_inference_provider", refuse)
    _land(project, CHOSEN)
    _choose(project, CHOSEN)

    _ran(project, "build")

    assert "findings_draft_inputs" in _tables(project)
    assert "findings_draft" not in _tables(project)
    assert _Drafter.seen == []
    result = _stel(project, "share", "draft", "--session",
                   str(project / "transcripts" / f"claude-code-{CHOSEN}.json"),
                   "--output", str(project / "notes" / "stall.md"))
    assert result.exit_code == 1
    assert "Drafting is off until you turn it on" in result.output
    assert not (project / "notes" / "stall.md").exists()


def test_the_commented_model_is_valid_as_written(project: Path) -> None:
    """A block nobody runs rots. With the built-in offline provider in place of
    a real one, the model the template ships compiles and runs."""
    _land(project, CHOSEN)
    _choose(project, CHOSEN)
    _turn_on(project, provider="deterministic")

    _ran(project, "run")

    assert "findings_draft" in _tables(project)


def test_only_a_chosen_session_is_sent_and_its_draft_becomes_a_note_to_share(
    project: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    blank_pipeline: str,
) -> None:
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    landed = _land(project, CHOSEN)
    _land(project, OTHER)
    _choose(project, CHOSEN)
    _turn_on(project, provider=_Drafter.provider_name)
    note = project / "notes" / "stall.md"

    with caplog.at_level(logging.DEBUG):
        ran = _ran(project, "run")
        wrote = _ran(project, "share", "draft", "--session", str(landed), "--output", str(note))

    # One call, for the one session listed, with its whole reduced text.
    assert len(_Drafter.seen) == 1
    assert SAID in _Drafter.seen[0]
    assert note.read_text(encoding="utf-8") == DRAFT
    assert "would refuse" not in wrote.output

    # Neither the transcript nor the draft is printed, logged, or written to
    # anything but the warehouse, the provider cache and the note.
    printed = everything_printed(ran) + everything_printed(wrote) + caplog.text
    assert "CANARY" not in printed
    kept = {"personal.duckdb", "llm_cache.duckdb"}
    for artifact in (project / "target").rglob("*"):
        if artifact.is_file() and artifact.name not in kept and artifact.suffix != ".wal":
            assert b"CANARY" not in artifact.read_bytes(), artifact.name

    # A second run sends nothing again, and the note is never replaced.
    _ran(project, "run")
    assert len(_Drafter.seen) == 1
    again = _stel(project, "share", "draft", "--session", str(landed), "--output", str(note))
    assert again.exit_code == 2 and "already exists" in again.output
    assert note.read_text(encoding="utf-8") == DRAFT

    # The draft is an ordinary findings note: `stel share` reads it as one.
    org = tmp_path / "org.yml"
    rule = {"id": "sessions", "direction": "out", "action": "allow",
            "match": {"kind": ["session"]}, "access_groups": ["team"]}
    write_policy(org, rule)
    write_policy(
        project / "sharing.yml",
        {key: value for key, value in rule.items() if key != "access_groups"},
    )
    shown = _ran(project, "share", "propose", str(note), "--session", str(landed),
                 "--access-group", "team", "--org-policy", str(org))
    assert DRAFTED in shown.output
    assert len(_Drafter.seen) == 1


def test_a_draft_that_is_not_yet_findings_is_written_and_said_to_need_work(
    project: Path,
) -> None:
    """A model can cite an exchange the session does not have. The person gets
    the draft anyway, and is told what `stel share propose` would refuse."""
    _Drafter.draft = DRAFT.replace("Exchanges: 0, 1", "Exchanges: 0, 9")
    landed = _land(project, CHOSEN)
    _choose(project, CHOSEN)
    _turn_on(project, provider=_Drafter.provider_name)
    _ran(project, "run")
    note = project / "notes" / "stall.md"

    wrote = _ran(project, "share", "draft", "--session", str(landed), "--output", str(note))

    assert note.exists()
    assert "`stel share propose` would refuse it" in wrote.output
    assert "CANARY" not in wrote.output


def test_a_session_with_no_draft_is_named_and_nothing_is_written(project: Path) -> None:
    _land(project, CHOSEN)
    other = _land(project, OTHER)
    _choose(project, CHOSEN)
    _turn_on(project, provider=_Drafter.provider_name)
    _ran(project, "run")
    note = project / "notes" / "other.md"

    result = _stel(project, "share", "draft", "--session", str(other), "--output", str(note))

    assert result.exit_code == 1
    assert f"has no draft for session {OTHER}" in result.output
    assert "sql/findings_draft_inputs.sql" in result.output
    assert not note.exists()
