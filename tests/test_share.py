"""`stel share`: a note leaves a personal project as one file (issue #1064,
ADR-0083 and ADR-0087).

Redaction is the real Presidio analyzer over a blank spaCy pipeline: every
baseline entity type is found by pattern, so no model has to be installed.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import requests
from click.testing import CliRunner, Result

from stel import mcp_server
from stel.cli import cli
from stel.sharing import redaction
from stel.sharing.ledger import LEDGER_PATH, read_ledger
from stel.sharing.submission import (
    CLEARED_SUBMISSION_VERSION,
    MAX_TEXT_BYTES,
    SUBMISSION_VERSION,
    ClearedShareSubmission,
    ShareSubmission,
    ShareWithdrawal,
    parse_share_file,
    share_content_hash,
    visible_text,
)
from tests.support_credentials import (
    HALF_REDACTED,
    HALF_REDACTED_URL,
    SHAPES,
    Shape,
    every_shape,
    everything_printed,
)
from tests.support_share import (
    AFTER_HOLD,
    NOTE,
    SOURCE_ID,
    START,
    Clock,
    Project,
    allow,
    assert_refused,
    install_clock,
    line_of,
    shown_hash,
    write_policy,
)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    return install_clock(monkeypatch)


@pytest.fixture
def project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blank_pipeline: str, clock: Clock
) -> Project:
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    return Project(tmp_path)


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
    assert line_of(shown, "Title:") == submission.title == "Retry budgets"
    assert line_of(shown, "Audience:") == ", ".join(submission.access_groups) == "eng"
    assert submission.source_context_ids == (SOURCE_ID,)
    assert SOURCE_ID in line_of(shown, "Sources:")
    assert line_of(shown, "Hash:") == submission.content_hash
    assert line_of(shown, "Redacted:") == "1 EMAIL_ADDRESS"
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
    assert_refused(result, reason, project)
    assert "private-frontmatter" not in result.output


def test_a_note_that_is_only_frontmatter_has_nothing_to_share(project: Project) -> None:
    project.note.write_text("---\nowner: x\n---\n\n", encoding="utf-8")
    assert_refused(project.propose("--title", "T"), "no body text", project)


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
    accepted = run(*command, "--accept", shown_hash(shown))
    assert accepted.exit_code == 0, accepted.exception
    status = run("status")
    assert status.exit_code == 0, status.exception
    assert "\\u4e2d.md" in status.output


def test_only_a_note_of_this_project_can_be_shared(project: Project, tmp_path: Path) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text(NOTE, encoding="utf-8")
    result = project.run("propose", str(outside), "--access-group", "eng")
    assert_refused(result, "not in the folder of any local source", project)

    pdf = project.note.with_suffix(".pdf")
    pdf.write_bytes(b"%PDF-1.4")
    assert_refused(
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
    shown = shown_hash(project.propose())
    wider = project.propose("--access-group", "platform", "--accept", shown)
    assert_refused(wider, "names other content", project)
    project.note.write_text(NOTE + "One more line.\n", encoding="utf-8")
    assert_refused(project.propose("--accept", shown), "names other content", project)
    assert read_ledger(project.dir).shares == ()


def test_a_missing_policy_on_either_side_refuses(project: Project) -> None:
    assert_refused(project.propose(org=False), "org: there is no sharing policy", project)
    (project.dir / "sharing.yml").unlink()
    result = project.propose()
    assert_refused(result, "person: there is no sharing policy", project)
    # The text is still shown, so the person can see what they were about to share.
    assert "| # Retry budgets" in result.output
    assert_refused(project.propose("--accept", shown_hash(result)), "person:", project)
    assert read_ledger(project.dir).shares == ()


def test_the_persons_own_deny_beats_their_command(project: Project) -> None:
    write_policy(project.dir / "sharing.yml", {"id": "no", "direction": "out", "action": "deny"})
    assert_refused(project.propose(), "person:no", project)


def test_policies_are_read_again_before_the_file_is_written(
    project: Project, clock: Clock
) -> None:
    project.accept()
    clock.now = AFTER_HOLD
    write_policy(project.org, allow(access_groups=["platform"]))
    assert_refused(project.send(), "wider than the org's rules allow", project)
    assert_refused(
        project.run("send", str(project.note), "--output", str(project.out)),
        "No org policy", project,
    )


def test_a_hold_rule_waits_for_the_person(project: Project, clock: Clock) -> None:
    project.accept()
    write_policy(project.org, allow(), {"id": "wait", "direction": "out", "action": "hold"})
    assert_refused(project.send("--release-hold"), "is on hold until", project)
    clock.now = AFTER_HOLD
    assert_refused(project.send(), "org:wait", project)
    assert project.send("--release-hold").exit_code == 0


# --- redaction ---------------------------------------------------------------


def test_missing_redaction_refuses(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(redaction, "SPACY_MODEL", "no_such_model")
    result = project.propose()
    assert_refused(result, "redaction cannot run", project)
    assert "ops@example.com" not in result.output


def test_a_policy_type_nothing_recognizes_refuses(project: Project) -> None:
    write_policy(project.org, allow(redact=["PERSONS"]))
    assert_refused(project.propose(), "no recognizer for PERSONS", project)


def test_a_policy_adds_to_the_baseline(project: Project) -> None:
    project.note.write_text(
        "# T\n\nops@example.com and https://intranet.example.com/x\n", encoding="utf-8"
    )
    assert "https://intranet" in project.propose().output
    write_policy(project.org, allow(redact=["URL"]))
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
    assert_refused(result, "redaction failed (ValueError)", project)
    assert "Retry budgets" not in result.output


def test_redaction_that_changed_during_the_hold_refuses(project: Project, clock: Clock) -> None:
    project.note.write_text("# T\n\nSee https://example.com/x\n", encoding="utf-8")
    project.accept()
    write_policy(project.org, allow(redact=["URL"]))
    clock.now = AFTER_HOLD
    assert_refused(project.send(), "redacted differently now", project)


def test_redaction_makes_no_request(
    project: Project, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Presidio's email recognizer would download the public suffix list."""
    from tldextract import tldextract

    # A new one, because the shared one may have its list already.
    fresh = tldextract.TLDExtract(cache_dir=str(tmp_path / "tld"))
    monkeypatch.setattr(tldextract, "TLD_EXTRACTOR", fresh)
    requested: list[str] = []

    def record(_self: requests.Session, url: str, **_: Any) -> None:
        requested.append(url)
        raise requests.ConnectionError

    monkeypatch.setattr(requests.Session, "get", record)
    assert "[EMAIL_ADDRESS]" in project.propose().output
    assert requested == []
    assert tldextract.TLD_EXTRACTOR is fresh


# --- credentials -------------------------------------------------------------


def _files(root: Path) -> bytes:
    return b"".join(path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file())


@every_shape
def test_a_note_with_a_credential_is_refused_and_not_shown(
    project: Project, shape: Shape, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    project.note.write_text(f"# T\n\nBefore\n{shape.written}\n", encoding="utf-8")
    result = project.propose()
    assert_refused(result, shape.kind, project)
    # The refusal prints the hash, so accepting without the override is reachable.
    refused = project.propose("--accept", _override_hash(result))
    assert_refused(refused, shape.kind, project)

    project.note.unlink()
    assert shape.value not in everything_printed(result) + everything_printed(refused) + caplog.text
    assert "Before" not in result.output
    assert shape.value.encode() not in _files(project.dir)
    assert read_ledger(project.dir).shares == ()


def test_the_line_is_the_one_in_the_file(project: Project) -> None:
    written = SHAPES["github"].written
    project.note.write_text(f"---\na: b\n---\n\n# T\n\n{written}\n", encoding="utf-8")
    assert "GitHub token, line 7 of the note" in project.propose().output


def test_a_credential_in_the_title_is_refused(project: Project) -> None:
    shape = SHAPES["github"]
    result = project.propose("--title", shape.written)
    assert_refused(result, "GitHub token, in the title", project)
    assert shape.value not in everything_printed(result)


def test_redaction_cannot_hide_half_a_password(project: Project) -> None:
    project.note.write_text(f"# T\n\n{HALF_REDACTED_URL}\n", encoding="utf-8")
    redacted = redaction.redact_share("T", HALF_REDACTED_URL, extra=())
    assert HALF_REDACTED + "[EMAIL_ADDRESS]" in redacted.body

    result = project.propose()
    assert_refused(result, "password in a URL, line 3 of the note", project)
    assert HALF_REDACTED not in everything_printed(result)


def test_a_proposal_from_before_the_check_is_refused_at_send(
    project: Project, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    project.note.write_text(f"# T\n\n{SHAPES['github'].written}\n", encoding="utf-8")
    with monkeypatch.context() as patched:
        patched.setattr("stel.cli_services.share.screen_share", lambda **_: ())
        project.accept()
    clock.now = AFTER_HOLD
    result = project.send()
    assert_refused(result, "GitHub token, line 3", project)
    assert SHAPES["github"].value not in everything_printed(result)


def _override_hash(result: Result) -> str:
    return line_of(result.output, "  --not-a-credential")


def test_an_override_is_for_one_text_and_is_asked_for_again_at_send(
    project: Project, clock: Clock
) -> None:
    text = f"# T\n\n{SHAPES['assignment'].written}\n"
    project.note.write_text(text, encoding="utf-8")
    cleared = _override_hash(project.propose())

    # Another text or another audience is not what was cleared.
    project.note.write_text(text + "More.\n", encoding="utf-8")
    assert_refused(project.propose("--not-a-credential", cleared), "names other content", project)
    project.note.write_text(text, encoding="utf-8")
    wider = project.propose("--access-group", "platform", "--not-a-credential", cleared)
    assert_refused(wider, "names other content", project)

    shown = project.accept("--not-a-credential", cleared)
    assert "you said these are NOT credentials" in shown
    assert f"| {SHAPES['assignment'].written}" in shown
    assert f"--not-a-credential {cleared}" in shown

    clock.now = AFTER_HOLD
    assert_refused(project.send(), SHAPES["assignment"].kind, project)
    assert_refused(project.send("--not-a-credential", "0" * 32), "names other content", project)
    sent = project.send("--not-a-credential", cleared)
    assert sent.exit_code == 0, sent.output

    submission = parse_share_file(project.out.read_bytes())
    assert isinstance(submission, ClearedShareSubmission)
    assert submission.version == CLEARED_SUBMISSION_VERSION
    assert submission.not_a_credential.model_dump() == {"title": False, "body_lines": (3,)}
    assert submission.content_hash == cleared


def test_an_ordinary_share_is_still_version_1(project: Project, clock: Clock) -> None:
    """So a group on an older stel can read every share nobody had to override."""
    assert "Credentials: nothing was found" in project.accept()
    clock.now = AFTER_HOLD
    assert project.send().exit_code == 0
    assert project.submission().version == SUBMISSION_VERSION




# --- the hold ----------------------------------------------------------------


def test_nothing_is_written_before_24_hours(project: Project, clock: Clock) -> None:
    project.accept()
    clock.now = AFTER_HOLD - timedelta(seconds=1)
    assert_refused(project.send(), "is on hold until 2026-12-25 09:00 UTC", project)


@pytest.mark.parametrize("when", [START, AFTER_HOLD])
def test_an_edit_or_deletion_during_the_hold_refuses(
    project: Project, clock: Clock, when: datetime
) -> None:
    project.accept()
    clock.now = when
    project.note.write_text(NOTE.replace("Ask", "Do not ask"), encoding="utf-8")
    assert_refused(project.send(), "was edited after you proposed it", project)
    project.note.unlink()
    assert_refused(project.send(), "is not there", project)


def test_an_edit_redaction_hides_is_still_an_edit(project: Project, clock: Clock) -> None:
    project.accept()
    clock.now = AFTER_HOLD
    project.note.write_text(NOTE.replace("ops@", "cfo@"), encoding="utf-8")
    assert_refused(project.send(), "was edited", project)


def test_withdrawing_during_the_hold_leaves_nothing(project: Project, clock: Clock) -> None:
    project.accept()
    result = project.run("withdraw", str(project.note))
    assert result.exit_code == 0
    assert "never written to a file" in result.output
    clock.now = AFTER_HOLD
    assert_refused(project.send(), "has no proposal waiting", project)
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
    assert_refused(project.send(), "has no proposal waiting", project)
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


def test_a_note_that_was_taken_back_cannot_be_proposed_again(
    project: Project, clock: Clock
) -> None:
    """The group would refuse it, and only after the hold (issue #1127)."""
    _share(project, clock)
    assert project.run("withdraw", str(project.note), "--output", str(project.out)).exit_code == 0
    project.note.write_text(NOTE + "More.\n", encoding="utf-8")
    again = project.propose("--accept", shown_hash(project.propose()))
    assert again.exit_code != 0
    assert "you have taken this back" in again.output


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
    shown = shown_hash(project.propose())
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
    could submit whatever it holds. `test_mcp_server.py` pins the tools, and
    `get_sharing_policy` only reads."""
    files = list(Path(mcp_server.__file__).parent.rglob("*.py"))
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        for module in ("cli_services.share", "cli_services import share", "..sharing"):
            assert module not in text, f"{path} uses {module}"
