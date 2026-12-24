"""`stel share`: a note leaves a personal project as one file (issue #1064,
ADR-0083 and ADR-0087).

Redaction is the real Presidio analyzer over a blank spaCy pipeline: every
baseline entity type is found by pattern, so no model has to be installed.
"""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner, Result

import stel.cli as cli_module
from stel import mcp_server
from stel.cli import cli
from stel.sharing import redaction
from stel.sharing.ledger import LEDGER_PATH, read_ledger
from stel.sharing.submission import (
    MAX_TEXT_BYTES,
    ShareSubmission,
    ShareWithdrawal,
    share_content_hash,
    visible_text,
)

START = datetime(2026, 12, 24, 9, 0, tzinfo=UTC)
AFTER_HOLD = START + timedelta(hours=24)
SOURCE_ID = "0123456789abcdef0123456789abcdef"
NOTE = """\
---
owner: private-frontmatter
---
# Retry budgets

Ask ops@example.com before raising the limit.
"""


@pytest.fixture(scope="session")
def blank_pipeline(tmp_path_factory: pytest.TempPathFactory) -> str:
    import spacy

    path = tmp_path_factory.mktemp("spacy") / "blank_en"
    spacy.blank("en").to_disk(path)
    return str(path)


class Clock:
    now = START


class _Datetime(datetime):
    clock: Clock

    @classmethod
    def now(cls, tz: Any = None) -> datetime:
        return cls.clock.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    _Datetime.clock = clock
    monkeypatch.setattr(cli_module, "datetime", _Datetime)
    return clock


def _allow(**settings: Any) -> dict[str, Any]:
    return {
        "id": "notes", "direction": "out", "action": "allow",
        "match": {"kind": ["document"]}, "access_groups": ["eng", "platform"], **settings,
    }


def _write_policy(path: Path, *rules: dict[str, Any]) -> None:
    path.write_text(
        yaml.safe_dump({"version": "sharing_policy/v1", "rules": list(rules)}), encoding="utf-8"
    )


class Project:
    def __init__(self, root: Path) -> None:
        self.dir = root / "mine"
        self.note = self.dir / "notes" / "secret-folder" / "retries.md"
        self.org = root / "group" / "sharing.yml"
        self.out = root / "handover.json"
        self.note.parent.mkdir(parents=True)
        self.org.parent.mkdir()
        (self.dir / "sources").mkdir()
        self.configure(personal=True)
        (self.dir / "sources" / "notes.yml").write_text(
            "version: 2\nsources:\n  - name: notes\n    path: ./notes/\n"
            "    file_pattern: '*.*'\n    recursive: true\n",
            encoding="utf-8",
        )
        self.note.write_text(NOTE, encoding="utf-8")
        _write_policy(self.dir / "sharing.yml")
        _write_policy(self.org, _allow())

    def configure(self, *, personal: bool) -> None:
        (self.dir / "stel_project.yml").write_text(
            f"name: mine\nversion: '0.1.0'\npersonal: {str(personal).lower()}\n", encoding="utf-8"
        )

    def run(self, *args: str) -> Result:
        return CliRunner().invoke(cli, ["--project-dir", str(self.dir), "share", *args])

    def propose(self, *args: str, org: bool = True) -> Result:
        policy = ["--org-policy", str(self.org)] if org else []
        return self.run("propose", str(self.note), "--access-group", "eng", *policy, *args)

    def accept(self, *args: str) -> str:
        """Propose what the dry run shows, and return its output."""
        shown = self.propose(*args)
        assert shown.exit_code == 0, shown.output
        accepted = self.propose(*args, "--accept", _hash(shown))
        assert accepted.exit_code == 0, accepted.output
        return shown.output

    def send(self, *args: str) -> Result:
        return self.run(
            "send", str(self.note), "--org-policy", str(self.org), "--output", str(self.out), *args
        )

    def submission(self) -> ShareSubmission:
        return ShareSubmission.model_validate_json(self.out.read_bytes())


@pytest.fixture
def project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blank_pipeline: str, clock: Clock
) -> Project:
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    return Project(tmp_path)


def _hash(result: Result) -> str:
    return _line(result.output, "Hash:")


def _line(output: str, label: str) -> str:
    return next(
        line.removeprefix(label).strip()
        for line in output.splitlines()
        if line.startswith(label)
    )


def _refused(result: Result, reason: str, project: Project) -> None:
    assert result.exit_code == 1, result.output
    assert reason in result.output
    assert not project.out.exists()


# --- what leaves -------------------------------------------------------------


def test_the_file_holds_exactly_what_the_dry_run_showed(project: Project, clock: Clock) -> None:
    shown = project.accept("--source", SOURCE_ID)
    clock.now = AFTER_HOLD
    sent = project.send()
    assert sent.exit_code == 0, sent.output

    submission = project.submission()
    body = [line[4:] for line in shown.splitlines() if line.startswith("  | ")]
    assert "\n".join(body) == submission.body
    assert submission.body == "# Retry budgets\n\nAsk [EMAIL_ADDRESS] before raising the limit.\n"
    assert _line(shown, "Title:") == submission.title == "Retry budgets"
    assert _line(shown, "Audience:") == ", ".join(submission.access_groups) == "eng"
    assert submission.source_context_ids == (SOURCE_ID,)
    assert SOURCE_ID in _line(shown, "Sources:")
    assert _line(shown, "Hash:") == submission.content_hash
    assert _line(shown, "Redacted:") == "1 EMAIL_ADDRESS"
    assert submission.prepared_at == AFTER_HOLD
    assert "delete it" in sent.output


def test_the_file_carries_no_path_frontmatter_or_personal_id(
    project: Project, clock: Clock
) -> None:
    project.accept()
    clock.now = AFTER_HOLD
    assert project.send().exit_code == 0
    text = project.out.read_text(encoding="utf-8")
    assert set(json.loads(text)) == {
        "version", "kind", "origin_id", "prepared_at", "title", "body", "access_groups",
        "source_context_ids", "content_hash",
    }
    for private in ("private-frontmatter", "secret-folder", "retries", "ops@example.com", "mine"):
        assert private not in text


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("---\nowner: private-frontmatter\n# Title\n\nBody\n", "never closes it"),
        ("+++\nowner = 'private-frontmatter'\n# Title\n\nBody\n", "never closes it"),
        ("No heading here\n", "pass --title"),
        ("# Only a title\n", None),
        ("# Big\n" + "x" * MAX_TEXT_BYTES, "does not cut a share short"),
    ],
    ids=["open-yaml", "open-toml", "no-heading", "title-only", "too-big"],
)
def test_text_that_cannot_be_shared_whole_and_clean(
    project: Project, text: str, reason: str | None
) -> None:
    project.note.write_text(text, encoding="utf-8")
    result = project.propose()
    if reason is None:
        assert result.exit_code == 0
        return
    _refused(result, reason, project)
    assert "private-frontmatter" not in result.output


def test_a_note_that_is_only_frontmatter_has_nothing_to_share(project: Project) -> None:
    project.note.write_text("---\nowner: x\n---\n\n", encoding="utf-8")
    _refused(project.propose("--title", "T"), "no body text", project)


def test_a_byte_order_mark_does_not_let_frontmatter_through(project: Project) -> None:
    project.note.write_bytes(b"\xef\xbb\xbf" + NOTE.encode("utf-8"))
    result = project.propose()
    assert result.exit_code == 0
    assert "private-frontmatter" not in result.output


def test_hidden_characters_are_shown(project: Project) -> None:
    project.note.write_text("# T\n\nsafe\u202etxet neddih\x1b[8m\n", encoding="utf-8")
    result = project.propose()
    assert "safe\\u202etxet neddih\\x1b[8m" in result.output
    assert "2 hidden or unprintable character(s)" in result.output


def test_a_console_that_lacks_a_character_still_shows_it() -> None:
    assert visible_text("a\u4e2db\tc\n", encoding="cp1252") == ("a\\u4e2db\tc\n", 1)
    assert visible_text("a\u4e2d", encoding="utf-8") == ("a\u4e2d", 0)


def test_a_note_the_console_cannot_print_does_not_fail(project: Project) -> None:
    """A Windows pipe is often cp1252, and a crash there stops the share."""
    project.note = project.note.with_name("\u4e2d.md")
    project.note.write_text("# T \u4e2d\n\nr\u00e9seau \u4e2d\n", encoding="utf-8")

    def run(*args: str) -> Result:
        return CliRunner(charset="cp1252").invoke(
            cli, ["--project-dir", str(project.dir), "share", *args]
        )

    command = (
        "propose", str(project.note), "--access-group", "eng", "--org-policy", str(project.org)
    )
    shown = run(*command)
    assert shown.exit_code == 0, shown.exception
    assert b"| r\xe9seau \\u4e2d" in shown.stdout_bytes
    accepted = run(*command, "--accept", _hash(shown))
    assert accepted.exit_code == 0, accepted.exception
    status = run("status")
    assert status.exit_code == 0, status.exception
    assert "\\u4e2d.md" in status.output


def test_only_a_note_of_this_project_can_be_shared(project: Project, tmp_path: Path) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text(NOTE, encoding="utf-8")
    result = project.run("propose", str(outside), "--access-group", "eng")
    _refused(result, "not in the folder of any local source", project)

    pdf = project.note.with_suffix(".pdf")
    pdf.write_bytes(b"%PDF-1.4")
    _refused(
        project.run("propose", str(pdf), "--access-group", "eng"), "notes can be shared", project
    )


def test_a_project_that_is_not_personal_is_refused(project: Project) -> None:
    project.configure(personal=False)
    result = project.propose()
    assert result.exit_code == 2
    assert "personal: true" in result.output


# --- consent and policy ------------------------------------------------------


def test_the_dry_run_writes_nothing(project: Project) -> None:
    before = sorted(project.dir.rglob("*"))
    result = project.propose()
    assert result.exit_code == 0
    assert "nothing was saved" in result.output
    assert sorted(project.dir.rglob("*")) == before


def test_accepting_is_for_the_content_and_the_audience_shown(project: Project) -> None:
    shown = _hash(project.propose())
    wider = project.propose("--access-group", "platform", "--accept", shown)
    _refused(wider, "names other content", project)
    project.note.write_text(NOTE + "One more line.\n", encoding="utf-8")
    _refused(project.propose("--accept", shown), "names other content", project)
    assert read_ledger(project.dir).shares == ()


def test_a_missing_policy_on_either_side_refuses(project: Project) -> None:
    _refused(project.propose(org=False), "org: there is no sharing policy", project)
    (project.dir / "sharing.yml").unlink()
    result = project.propose()
    _refused(result, "person: there is no sharing policy", project)
    # The text is still shown, so the person can see what they were about to share.
    assert "| # Retry budgets" in result.output
    _refused(project.propose("--accept", _hash(result)), "person:", project)
    assert read_ledger(project.dir).shares == ()


def test_the_persons_own_deny_beats_their_command(project: Project) -> None:
    _write_policy(project.dir / "sharing.yml", {"id": "no", "direction": "out", "action": "deny"})
    _refused(project.propose(), "person:no", project)


def test_policies_are_read_again_before_the_file_is_written(
    project: Project, clock: Clock
) -> None:
    project.accept()
    clock.now = AFTER_HOLD
    _write_policy(project.org, _allow(access_groups=["platform"]))
    _refused(project.send(), "wider than the org's rules allow", project)
    _refused(
        project.run("send", str(project.note), "--output", str(project.out)),
        "No org policy", project,
    )


def test_a_hold_rule_waits_for_the_person(project: Project, clock: Clock) -> None:
    project.accept()
    _write_policy(project.org, _allow(), {"id": "wait", "direction": "out", "action": "hold"})
    _refused(project.send("--release-hold"), "is on hold until", project)
    clock.now = AFTER_HOLD
    _refused(project.send(), "org:wait", project)
    assert project.send("--release-hold").exit_code == 0


# --- redaction ---------------------------------------------------------------


def test_missing_redaction_refuses(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(redaction, "SPACY_MODEL", "no_such_model")
    result = project.propose()
    _refused(result, "redaction cannot run", project)
    assert "ops@example.com" not in result.output


def test_a_policy_type_nothing_recognizes_refuses(project: Project) -> None:
    _write_policy(project.org, _allow(redact=["PERSONS"]))
    _refused(project.propose(), "no recognizer for PERSONS", project)


def test_a_policy_adds_to_the_baseline(project: Project) -> None:
    project.note.write_text(
        "# T\n\nops@example.com and https://intranet.example.com/x\n", encoding="utf-8"
    )
    assert "https://intranet" in project.propose().output
    _write_policy(project.org, _allow(redact=["URL"]))
    result = project.propose()
    assert "intranet" not in result.output
    assert "[EMAIL_ADDRESS]" in result.output


def test_a_redaction_error_does_not_quote_the_note(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(text: str, **_: Any) -> None:
        raise ValueError(f"cannot parse {text}")

    monkeypatch.setattr(redaction, "redact_pii", fail)
    result = project.propose()
    _refused(result, "redaction failed (ValueError)", project)
    assert "Retry budgets" not in result.output


def test_redaction_that_changed_during_the_hold_refuses(project: Project, clock: Clock) -> None:
    project.note.write_text("# T\n\nSee https://example.com/x\n", encoding="utf-8")
    project.accept()
    _write_policy(project.org, _allow(redact=["URL"]))
    clock.now = AFTER_HOLD
    _refused(project.send(), "redacted differently now", project)


# --- the hold ----------------------------------------------------------------


def test_nothing_is_written_before_24_hours(project: Project, clock: Clock) -> None:
    project.accept()
    clock.now = AFTER_HOLD - timedelta(seconds=1)
    _refused(project.send(), "is on hold until 2026-12-25 09:00 UTC", project)


@pytest.mark.parametrize("when", [START, AFTER_HOLD])
def test_an_edit_or_deletion_during_the_hold_refuses(
    project: Project, clock: Clock, when: datetime
) -> None:
    project.accept()
    clock.now = when
    project.note.write_text(NOTE.replace("Ask", "Do not ask"), encoding="utf-8")
    _refused(project.send(), "was edited after you proposed it", project)
    project.note.unlink()
    _refused(project.send(), "is not there", project)


def test_an_edit_redaction_hides_is_still_an_edit(project: Project, clock: Clock) -> None:
    project.accept()
    clock.now = AFTER_HOLD
    project.note.write_text(NOTE.replace("ops@", "cfo@"), encoding="utf-8")
    _refused(project.send(), "was edited", project)


def test_withdrawing_during_the_hold_leaves_nothing(project: Project, clock: Clock) -> None:
    project.accept()
    result = project.run("withdraw", str(project.note))
    assert result.exit_code == 0
    assert "never written to a file" in result.output
    clock.now = AFTER_HOLD
    _refused(project.send(), "has no proposal waiting", project)
    assert read_ledger(project.dir).shares == ()


# --- after it was shared -----------------------------------------------------


def _share(project: Project, clock: Clock) -> ShareSubmission:
    project.accept()
    clock.now += timedelta(hours=24)
    result = project.send()
    assert result.exit_code == 0, result.output
    submission = project.submission()
    project.out.unlink()
    return submission


def test_a_new_version_keeps_the_origin_id_and_waits_again(
    project: Project, clock: Clock
) -> None:
    first = _share(project, clock)
    _refused(project.send(), "has no proposal waiting", project)
    project.note.write_text(NOTE + "More.\n", encoding="utf-8")
    second = _share(project, clock)
    assert second.origin_id == first.origin_id
    assert second.content_hash != first.content_hash
    assert second.prepared_at > first.prepared_at


def test_two_notes_with_the_same_text_have_unrelated_ids(project: Project, clock: Clock) -> None:
    first = _share(project, clock)
    project.note = project.note.with_name("copy.md")
    project.note.write_text(NOTE, encoding="utf-8")
    assert _share(project, clock).origin_id != first.origin_id


def test_withdrawing_what_was_shared_writes_a_file(project: Project, clock: Clock) -> None:
    submission = _share(project, clock)
    needs_output = project.run("withdraw", str(project.note))
    assert needs_output.exit_code == 2
    assert "--output" in needs_output.output

    clock.now += timedelta(hours=1)
    # By id, because the note's folder may no longer be a source.
    result = project.run("withdraw", submission.origin_id, "--output", str(project.out))
    assert result.exit_code == 0, result.output
    withdrawal = ShareWithdrawal.model_validate_json(project.out.read_bytes())
    assert withdrawal.origin_id == submission.origin_id
    assert withdrawal.prepared_at == clock.now
    assert "keeps its copy until" in result.output
    assert "withdrawal written 2026-12-25 10:00 UTC" in project.run("status").output


def test_cancelling_an_update_says_the_first_version_is_still_out(
    project: Project, clock: Clock
) -> None:
    _share(project, clock)
    project.note.write_text(NOTE + "More.\n", encoding="utf-8")
    project.accept()
    result = project.run("withdraw", str(project.note))
    assert result.exit_code == 0
    assert "An earlier version is still shared" in result.output
    [record] = read_ledger(project.dir).shares
    assert record.pending is None and record.sent is not None


def test_status_tells_the_states_apart(project: Project, clock: Clock) -> None:
    assert "Nothing has been proposed" in project.run("status").output
    project.accept()
    assert "on hold until 2026-12-25 09:00 UTC" in project.run("status").output
    clock.now = AFTER_HOLD
    assert "ready to send since" in project.run("status").output
    assert project.send().exit_code == 0
    shared = project.run("status").output
    assert "file written 2026-12-25 09:00 UTC for eng" in shared
    assert "changed" not in shared
    project.note.write_text(NOTE + "More.\n", encoding="utf-8")
    assert "the note has changed since" in project.run("status").output
    project.note.unlink()
    assert "the note is gone or was moved" in project.run("status").output


# --- files on this machine ---------------------------------------------------


def test_an_existing_file_is_never_replaced(project: Project, clock: Clock) -> None:
    project.accept()
    clock.now = AFTER_HOLD
    project.out.write_text("mine", encoding="utf-8")
    result = project.send()
    assert result.exit_code == 2
    assert project.out.read_text(encoding="utf-8") == "mine"
    project.out.unlink()
    # The proposal was not used up by the failure.
    assert project.send().exit_code == 0


def test_the_ledger_holds_no_note_text_and_survives_clean(project: Project) -> None:
    project.accept()
    text = (project.dir / LEDGER_PATH).read_text(encoding="utf-8")
    assert "Retry" not in text and "example.com" not in text
    assert (project.dir / ".stel" / ".gitignore").read_text(encoding="utf-8") == "*\n"
    result = CliRunner().invoke(cli, ["--project-dir", str(project.dir), "clean"])
    assert result.exit_code == 0, result.output
    assert len(read_ledger(project.dir).shares) == 1


def test_a_damaged_ledger_is_not_replaced(project: Project) -> None:
    project.accept()
    ledger = project.dir / LEDGER_PATH
    ledger.write_text("{}x", encoding="utf-8")
    shown = _hash(project.propose())
    result = project.propose("--accept", shown)
    assert result.exit_code == 2
    assert "Could not read the share ledger" in result.output
    assert ledger.read_text(encoding="utf-8") == "{}x"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_files_are_readable_by_their_owner_only(project: Project, clock: Clock) -> None:
    project.accept()
    clock.now = AFTER_HOLD
    assert project.send().exit_code == 0
    for path in (project.out, project.dir / LEDGER_PATH):
        assert path.stat().st_mode & 0o077 == 0


# --- the file format ---------------------------------------------------------


def _submission(**changes: Any) -> str:
    content: dict[str, Any] = {
        "title": "T", "body": "B", "access_groups": ("eng",), "source_context_ids": None
    }
    return json.dumps(
        {
            "version": "share_submission/v1", "kind": "document", "origin_id": SOURCE_ID,
            "prepared_at": "2026-12-25T09:00:00Z", **content,
            "content_hash": share_content_hash(**content), **changes,
        }
    )


def test_a_submission_is_strict() -> None:
    assert ShareSubmission.model_validate_json(_submission()).title == "T"
    for change in (
        {"owner": "someone"},
        {"version": "share_submission/v2"},
        {"body": "other"},
        {"access_groups": ["eng", "platform"]},
        {"access_groups": []},
        {"prepared_at": "2026-12-25T09:00:00"},
        {"origin_id": "not-random"},
    ):
        with pytest.raises(ValueError, match="validation error"):
            ShareSubmission.model_validate_json(_submission(**change))


# --- not an MCP tool ---------------------------------------------------------


def test_the_mcp_server_cannot_reach_sharing() -> None:
    """ADR-0087 rules out a write tool: an agent that read a hostile document
    could submit whatever it holds. `test_mcp_server.py` pins the five tools."""
    files = list(Path(mcp_server.__file__).parent.rglob("*.py"))
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        for module in ("cli_services.share", "cli_services import share", "..sharing"):
            assert module not in text, f"{path} uses {module}"
