"""`stel share --session`: an agent session leaves a personal project as its
findings or its transcript (issue #1115, ADR-0093).

Each fail-closed rule here was watched to fail with the rule taken out.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import Result
from pydantic import ValidationError

from stel.cli_services import share as share_service
from stel.sharing import redaction
from stel.sharing.ledger import LEDGER_PATH, Ledger, read_ledger
from stel.sharing.submission import (
    SESSION_SUBMISSION_VERSION,
    SessionFactsSubmission,
    SessionShareSubmission,
    SessionWithdrawal,
    ShareFileError,
    parse_share_file,
    session_share_content_hash,
)
from stel.transcripts import convert_file
from stel.transcripts.contract import TranscriptDocument
from tests.support_credentials import SHAPES, everything_printed
from tests.support_share import (
    AFTER_HOLD,
    START,
    Clock,
    Project,
    assert_refused,
    install_clock,
    line_of,
    shown_hash,
    write_policy,
)
from tests.support_share_sessions import AGENT, SESSION, call, document, exchange, read

_GROUP_ID, _OTHER_ID, _PERSONAL_ID = "a" * 32, "b" * 32, "d" * 32
_FINDINGS = """\
# Why the nightly build stalled

## The lock is held for the whole run
Exchanges: 0, 1

Ask ops@example.com before changing it.
"""
_TEXT = "## [0] Go\n\nWrite to ops@example.com.\n\n## [1] Again\n"


def _allow(content: str | None = None) -> dict[str, Any]:
    rule: dict[str, Any] = {
        "id": f"sessions-{content or 'findings'}", "direction": "out", "action": "allow",
        "match": {"kind": ["session"]}, "access_groups": ["eng"],
    }
    return rule if content is None else {**rule, "content": content}


class Sessions:
    """A personal project with one landed session and a findings file."""

    def __init__(self, project: Project) -> None:
        self.project = project
        self.landing = project.dir / "notes" / "landing"
        self.landing.mkdir()
        self.findings = project.dir / "notes" / "findings.md"
        self.findings.write_text(_FINDINGS, encoding="utf-8")
        write_policy(project.org, _allow())
        self.land(self.session())

    def session(self, *exchanges: Any, **fields: Any) -> TranscriptDocument:
        """The session: by default it searched once and found one group record."""
        exchanges = exchanges or (
            exchange(0, calls=[call([_GROUP_ID, _PERSONAL_ID], ["group", "personal"])]),
            exchange(1),
        )
        return document(SESSION, *exchanges, **{"text": _TEXT, **fields})

    def land(self, landed: TranscriptDocument) -> Path:
        path = self.landing / f"{landed.harness}-{landed.session_id}.json"
        path.write_text(landed.model_dump_json(), encoding="utf-8")
        return path

    @property
    def landed(self) -> Path:
        return self.landing / f"claude-code-{SESSION}.json"

    def propose(self, *args: str, transcript: bool = False) -> Result:
        subject = ["--transcript", "--title", "The build"] if transcript else [str(self.findings)]
        return self.project.run(
            "propose", *subject, "--session", str(self.landed), "--access-group", "eng",
            "--org-policy", str(self.project.org), *args,
        )

    def accept(self, *, transcript: bool = False) -> str:
        shown = self.propose(transcript=transcript)
        assert shown.exit_code == 0, shown.output
        accepted = self.propose("--accept", shown_hash(shown), transcript=transcript)
        assert accepted.exit_code == 0, accepted.output
        return shown.output

    def send(self, *args: str, transcript: bool = False) -> Result:
        return self.project.run(
            "send", "--session", str(self.landed), *(["--transcript"] if transcript else []),
            "--org-policy", str(self.project.org), "--output", str(self.project.out), *args,
        )

    def submission(self) -> SessionShareSubmission:
        parsed = parse_share_file(self.project.out.read_bytes())
        assert isinstance(parsed, SessionShareSubmission)
        return parsed

    def ledger(self) -> Ledger:
        return read_ledger(self.project.dir)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    return install_clock(monkeypatch)


@pytest.fixture
def sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blank_pipeline: str, clock: Clock
) -> Sessions:
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    return Sessions(Project(tmp_path))


# --- what leaves -------------------------------------------------------------


def test_findings_leave_as_one_file_with_the_whole_sessions_sources(
    sessions: Sessions, clock: Clock
) -> None:
    """One row's worth: every finding, under the session's id, with every group
    record the session and its subagent used."""
    sessions.land(sessions.session(involved_session_ids=[AGENT]))
    sessions.land(
        document(
            AGENT, exchange(0, reads=[read([_OTHER_ID], "unknown")]), parent_session_id=SESSION
        )
    )
    shown = sessions.accept()
    clock.now = AFTER_HOLD
    sent = sessions.send()
    assert sent.exit_code == 0, sent.output

    submission = sessions.submission()
    assert json.loads(sessions.project.out.read_text(encoding="utf-8")).keys() == {
        "version", "kind", "origin_id", "session_group_id", "prepared_at", "title", "body",
        "access_groups", "source_context_ids", "content_hash", "not_a_credential",
    }
    assert (submission.version, submission.kind) == (SESSION_SUBMISSION_VERSION, "findings")
    assert submission.origin_id == SESSION
    assert submission.session_group_id is None
    # The personal id is not a source. The subagent's read is one.
    assert submission.source_context_ids == (_GROUP_ID, _OTHER_ID)
    assert submission.title == "Why the nightly build stalled"
    assert submission.body == _FINDINGS.replace("ops@example.com", "[EMAIL_ADDRESS]")
    body = [line[4:] for line in shown.splitlines() if line.startswith("  | ")]
    assert "\n".join(body) == submission.body
    assert line_of(shown, "Hash:") == submission.content_hash
    assert line_of(shown, "Session:") == f"{SESSION} (findings)"
    assert "2 landed document(s)" in line_of(shown, "Sources:")
    # Nothing of the transcript, and no path, travels with findings.
    text = sessions.project.out.read_text(encoding="utf-8")
    for private in ("Write to", "landing", "findings.md", "x.jsonl"):
        assert private not in text


def test_a_session_that_used_no_group_record_says_so(sessions: Sessions, clock: Clock) -> None:
    sessions.land(sessions.session(exchange(0), exchange(1)))
    shown = sessions.accept()
    assert line_of(shown, "Sources:").startswith("none:")
    clock.now = AFTER_HOLD
    assert sessions.send().exit_code == 0
    assert sessions.submission().source_context_ids == ()


def test_a_transcript_is_shared_only_when_asked_for_and_allowed(
    sessions: Sessions, clock: Clock
) -> None:
    """Choosing findings is not consent to the transcript, on either side."""
    sessions.accept()
    clock.now = AFTER_HOLD
    assert_refused(sessions.send(transcript=True), "no proposal waiting", sessions.project)

    # The org's rule for findings does not permit it either.
    assert_refused(sessions.propose(transcript=True), "no org rule allows", sessions.project)

    write_policy(sessions.project.org, _allow(), _allow("transcript"))
    clock.now = START
    sessions.accept(transcript=True)
    clock.now = AFTER_HOLD
    assert sessions.send(transcript=True).exit_code == 0
    submission = sessions.submission()
    assert (submission.kind, submission.title) == ("transcript", "The build")
    assert submission.body == _TEXT.replace("ops@example.com", "[EMAIL_ADDRESS]")
    assert submission.source_context_ids == (_GROUP_ID,)
    assert {record.content for record in sessions.ledger().sessions} == {"findings", "transcript"}


def test_a_transcript_needs_a_title(sessions: Sessions) -> None:
    result = sessions.project.run(
        "propose", "--transcript", "--session", str(sessions.landed), "--access-group", "eng",
        "--org-policy", str(sessions.project.org),
    )
    assert result.exit_code == 2
    assert "needs --title" in result.output


# --- findings name their exchanges ---------------------------------------------


@pytest.mark.parametrize(
    ("findings", "reason"),
    [
        (_FINDINGS.replace("0, 1", "0, 7"), "names exchange 7"),
        (_FINDINGS.replace("Exchanges: 0, 1\n", ""), "does not say which exchanges"),
        ("# Title\n\nNo sections here.\n", "above the first `## ` section"),
    ],
)
def test_findings_that_do_not_name_real_exchanges_are_refused(
    sessions: Sessions, findings: str, reason: str
) -> None:
    sessions.findings.write_text(findings, encoding="utf-8")
    result = sessions.propose()
    assert_refused(result, reason, sessions.project)
    # Refused before anything is shown.
    assert "Body:" not in result.output


# --- a gap in the sources refuses ----------------------------------------------


def _incomplete(sessions: Sessions) -> None:
    sessions.land(sessions.session(exchange(0, calls=[call([], [], "unreadable")]), exchange(1)))


def _subagent_not_landed(sessions: Sessions) -> None:
    sessions.land(sessions.session(involved_session_ids=[AGENT]))


def _subagent_unreadable(sessions: Sessions) -> None:
    sessions.land(sessions.session(involved_session_ids=[AGENT]))
    (sessions.landing / f"claude-code-{AGENT}.json").write_text("{", encoding="utf-8")


def _older_document(sessions: Sessions) -> None:
    sessions.land(
        sessions.session(
            schema_version="transcript/v1.7", involved_session_ids=None, automatic_review=None
        )
    )


def _unnamed_subagent_with_a_gap(sessions: Sessions) -> None:
    """Its file is there under the session's name, though the session does not
    name it. What it read still counts."""
    sessions.land(document(AGENT, exchange(0, reads=None), parent_session_id=SESSION))


@pytest.mark.parametrize(
    ("gap", "reason"),
    [
        (_incomplete, "could not be read in full"),
        (_subagent_not_landed, "stel transcripts sync --include-subagents"),
        (_subagent_unreadable, "cannot be read"),
        (_older_document, "transcript/v1.8"),
        (_unnamed_subagent_with_a_gap, "transcript/v1.2"),
    ],
)
def test_a_gap_in_the_sources_refuses_the_share_and_nothing_overrides_it(
    sessions: Sessions, gap: Any, reason: str
) -> None:
    gap(sessions)
    shown = sessions.propose()
    assert_refused(shown, reason, sessions.project)
    assert "not recorded which group context" in shown.output
    assert line_of(shown.output, "Sources:") == "not known, so this session cannot be shared"
    # Accepting the hash it showed starts nothing, and no option declares them.
    assert_refused(sessions.propose("--accept", shown_hash(shown)), reason, sessions.project)
    declared = sessions.propose("--source", _GROUP_ID)
    assert declared.exit_code == 2
    assert "--source is for a note" in declared.output
    assert not (sessions.project.dir / LEDGER_PATH).exists()


def test_a_gap_that_opens_during_the_hold_stops_the_send(sessions: Sessions, clock: Clock) -> None:
    sessions.accept()
    _incomplete(sessions)
    clock.now = AFTER_HOLD
    assert_refused(sessions.send(), "could not be read in full", sessions.project)
    assert not sessions.project.out.exists()


def test_a_session_that_used_more_since_the_dry_run_needs_a_new_one(
    sessions: Sessions, clock: Clock
) -> None:
    """The sources are worked out again at send, and are part of the hash."""
    sessions.accept()
    sessions.land(
        sessions.session(
            exchange(0, calls=[call([_GROUP_ID, _OTHER_ID], ["group", "group"])]), exchange(1)
        )
    )
    clock.now = AFTER_HOLD
    assert_refused(sessions.send(), "used other group records since", sessions.project)
    assert not sessions.project.out.exists()


def test_a_subagents_document_is_not_shared_as_a_session(sessions: Sessions) -> None:
    agent = sessions.land(document(AGENT, exchange(0), exchange(1), parent_session_id=SESSION))
    result = sessions.project.run(
        "propose", str(sessions.findings), "--session", str(agent), "--access-group", "eng",
        "--org-policy", str(sessions.project.org),
    )
    assert_refused(result, "Share the session it ran in", sessions.project)


def test_a_session_with_more_sources_than_a_share_carries_is_refused(
    sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(share_service, "MAX_SOURCES", 0)
    assert_refused(sessions.propose(), "a share carries at most 0", sessions.project)


def test_a_file_that_is_not_a_landed_transcript_is_refused(sessions: Sessions) -> None:
    sessions.landed.write_text(json.dumps({"session_id": SESSION}), encoding="utf-8")
    assert_refused(sessions.propose(), "not a landed transcript", sessions.project)


# --- policy --------------------------------------------------------------------


def test_a_deny_on_the_session_holds_for_its_findings(sessions: Sessions) -> None:
    write_policy(
        sessions.project.dir / "sharing.yml",
        {"id": "keep", "direction": "out", "action": "deny", "match": {"session": [SESSION]}},
    )
    result = sessions.propose()
    assert_refused(result, "a `deny` rule applies", sessions.project)
    # The refusal names the rule.
    assert "(person:keep)" in result.output


@pytest.mark.parametrize(
    ("policy", "reason"),
    [
        (None, "there is no sharing policy on this side"),
        ("version: sharing_policy/v1\n", "the sharing policy on this side is not valid"),
        ("version: sharing_policy/v1\nrules: []\n", "no org rule allows this"),
    ],
    ids=["missing", "invalid", "empty"],
)
def test_without_a_usable_org_policy_no_session_is_proposed(
    sessions: Sessions, policy: str | None, reason: str
) -> None:
    if policy is None:
        sessions.project.org.unlink()
    else:
        sessions.project.org.write_text(policy, encoding="utf-8")
    shown = sessions.propose()
    assert shown.exit_code == 1, shown.output
    assert reason in shown.output
    assert_refused(sessions.propose("--accept", shown_hash(shown)), reason, sessions.project)
    assert not (sessions.project.dir / LEDGER_PATH).exists()


def test_nothing_is_written_for_a_session_nobody_proposed_or_that_was_cancelled(
    sessions: Sessions, clock: Clock
) -> None:
    clock.now = AFTER_HOLD
    assert_refused(sessions.send(), "no proposal waiting", sessions.project)

    clock.now = START
    sessions.accept()
    # Still on hold: nothing leaves yet.
    assert_refused(sessions.send(), "is on hold until", sessions.project)
    assert sessions.project.run("withdraw", SESSION).exit_code == 0
    clock.now = AFTER_HOLD
    assert_refused(sessions.send(), "no proposal waiting", sessions.project)
    assert not sessions.project.out.exists()


# --- credentials ---------------------------------------------------------------


def test_a_transcript_that_holds_a_credential_is_refused_and_not_shown(
    sessions: Sessions,
) -> None:
    """Transcripts are where credentials get pasted (ADR-0095)."""
    secret = SHAPES["github"].value
    sessions.land(sessions.session(text=f"## [0] Go\n\nUse {secret} for the deploy.\n"))
    write_policy(sessions.project.org, _allow(), _allow("transcript"))
    result = sessions.propose(transcript=True)
    assert_refused(result, "it looks like it holds a credential", sessions.project)
    assert "GitHub token, line 3 of the transcript" in result.output
    assert secret not in everything_printed(result)


def test_a_secret_in_shell_output_never_reaches_the_file(
    sessions: Sessions, clock: Clock, tmp_path: Path
) -> None:
    """Conversion drops what a command printed, so the landed transcript, and a
    share of it, cannot hold a secret that only a tool's output showed."""
    secret = SHAPES["github"].value
    base = {"sessionId": SESSION, "cwd": "/work/app", "gitBranch": "main"}
    raw = tmp_path / f"{SESSION}.jsonl"
    lines: list[dict[str, Any]] = [
        {**base, "type": "user", "timestamp": "2026-08-20T14:00:00Z",
         "message": {"role": "user", "content": "Print the deploy settings"}},
        {**base, "type": "assistant", "timestamp": "2026-08-20T14:00:10Z",
         "message": {"role": "assistant", "content": [
             {"type": "text", "text": "Reading them now."},
             {"type": "tool_use", "id": "tu_1", "name": "Bash", "input": {"command": "env"}},
         ]}},
        {**base, "type": "user", "timestamp": "2026-08-20T14:00:12Z",
         "message": {"role": "user", "content": [
             {"type": "tool_result", "tool_use_id": "tu_1", "is_error": False,
              "content": f"GITHUB_TOKEN={secret}"},
         ]}},
        {**base, "type": "assistant", "timestamp": "2026-08-20T14:00:20Z",
         "message": {"role": "assistant", "content": [
             {"type": "text", "text": "They are set."},
         ]}},
    ]
    raw.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    assert convert_file(raw, sessions.landing) == sessions.landed
    write_policy(sessions.project.org, _allow(), _allow("transcript"))

    shown = sessions.accept(transcript=True)
    clock.now = AFTER_HOLD
    assert sessions.send(transcript=True).exit_code == 0

    assert "Reading them now." in sessions.submission().body
    assert secret not in shown
    assert secret not in sessions.project.out.read_text(encoding="utf-8")


# --- taking it back ------------------------------------------------------------


def test_one_withdrawal_takes_back_every_form_of_the_session(
    sessions: Sessions, clock: Clock, tmp_path: Path
) -> None:
    write_policy(sessions.project.org, _allow(), _allow("transcript"))
    sessions.accept()
    sessions.accept(transcript=True)
    clock.now = AFTER_HOLD
    assert sessions.send().exit_code == 0
    sessions.project.out.unlink()
    assert sessions.send(transcript=True).exit_code == 0

    status = sessions.project.run("status")
    assert f"findings of notes/findings.md  [{SESSION}]" in status.output
    assert f"transcript of notes/landing/claude-code-{SESSION}.json  [{SESSION}]" in status.output

    needs_file = sessions.project.run("withdraw", SESSION)
    assert needs_file.exit_code != 0
    assert "--output" in needs_file.output
    taken_back = tmp_path / "withdrawal.json"
    assert sessions.project.run("withdraw", SESSION, "--output", str(taken_back)).exit_code == 0
    withdrawal = parse_share_file(taken_back.read_bytes())
    assert isinstance(withdrawal, SessionWithdrawal)
    assert (withdrawal.kind, withdrawal.origin_id) == ("session", SESSION)
    for record in sessions.ledger().sessions:
        assert record.sent is not None
        assert record.sent.withdrawn_at == AFTER_HOLD


def test_cancelling_before_anything_was_sent_forgets_the_session(sessions: Sessions) -> None:
    sessions.accept()
    assert sessions.ledger().version == "share_ledger/v2"
    cancelled = sessions.project.run("withdraw", SESSION)
    assert cancelled.exit_code == 0, cancelled.output
    assert "Cancelled the proposal" in cancelled.output
    # With notes only again, an older stel can read the ledger.
    assert sessions.ledger() == Ledger()


def test_a_ledger_of_notes_cannot_hold_a_session(sessions: Sessions) -> None:
    sessions.accept()
    path = sessions.project.dir / LEDGER_PATH
    older = json.loads(path.read_text(encoding="utf-8")) | {"version": "share_ledger/v1"}
    with pytest.raises(ValidationError, match="sessions need share_ledger/v2"):
        Ledger.model_validate(older, strict=False)


# --- rules on its repositories and workflows (issue #1137, ADR-0107) -----------------

_PLATFORM, _BILLING = "github.com/acme/platform", "github.com/acme/billing"


def _worked(identity: str | None, *workflows: str, status: str = "known") -> dict[str, Any]:
    return {
        "repository": {"identity": identity, "status": status, "source": "checkout"},
        "workflows": [
            {"kind": "slash_command", "name": name, "exchange_ordinal": 0} for name in workflows
        ],
    }


def _on(action: str, **match: list[str]) -> dict[str, Any]:
    return {
        "id": f"{action}-it", "direction": "out", "action": action,
        "match": {"kind": ["session"], **match},
    }


def test_the_dry_run_says_which_rule_applies_and_only_what_is_asked_is_sent(
    sessions: Sessions, clock: Clock
) -> None:
    sessions.land(sessions.session(**_worked(_BILLING, "Release", "hiring-plan")))
    write_policy(sessions.project.dir / "sharing.yml", _on("hold", workflow=["hiring-*"]))
    write_policy(sessions.project.org, _allow(), _on("deny", repo=[_PLATFORM]))

    shown = sessions.accept()

    assert f"Repository: {_BILLING} (sent, because an org rule matches on it)" in shown
    assert "Workflows:  hiring-plan, release (not sent)" in shown
    assert "person:hold-it (hold) applies: kind and workflow matched" in shown
    assert "org:sessions-findings (allow) permits this: kind matched" in shown
    assert "org:deny-it" not in shown
    clock.now = AFTER_HOLD
    assert_refused(sessions.send(), "a `hold` rule applies (person:hold-it)", sessions.project)
    sent = sessions.send("--release-hold")
    assert sent.exit_code == 0, sent.output
    file = sessions.project.out.read_text(encoding="utf-8")
    submission = parse_share_file(file.encode("utf-8"))
    assert isinstance(submission, SessionFactsSubmission)
    assert submission.stated.repositories == (_BILLING,)
    assert submission.stated.workflows is None
    assert "hiring" not in file


@pytest.mark.parametrize(
    ("worked", "said"),
    [
        (_worked(_PLATFORM), "applies: kind and repository matched"),
        # Its folder, on Windows or not, was gone when the transcript was converted.
        (
            {**_worked(None, status="missing_directory"), "project_path": "C:\\work\\platform"},
            "applies, because its repository cannot be checked",
        ),
        ({}, "applies, because its repository cannot be checked"),
    ],
    ids=["matched", "folder-gone", "older-transcript"],
)
@pytest.mark.parametrize("side", ["person", "org"])
def test_a_deny_on_a_repository_stops_the_share_on_this_machine(
    sessions: Sessions, worked: dict[str, Any], said: str, side: str
) -> None:
    sessions.land(sessions.session(**worked))
    deny = _on("deny", repo=[_PLATFORM])
    if side == "person":
        write_policy(sessions.project.dir / "sharing.yml", deny)
    else:
        write_policy(sessions.project.org, _allow(), deny)

    refused = sessions.propose()

    assert_refused(refused, "a `deny` rule applies", sessions.project)
    assert f"{side}:deny-it (deny) {said}" in refused.output
    if not worked:
        assert "Repository: not known: a landed transcript was converted before" in refused.output


def test_a_subagent_in_another_repository_counts(sessions: Sessions) -> None:
    sessions.land(sessions.session(involved_session_ids=[AGENT], **_worked(_BILLING)))
    sessions.land(document(AGENT, parent_session_id=SESSION, **_worked(_PLATFORM)))
    write_policy(sessions.project.org, _allow(), _on("deny", repo=[_PLATFORM]))
    assert_refused(sessions.propose(), "a `deny` rule applies", sessions.project)

    write_policy(
        sessions.project.org, {**_allow(), "match": {"kind": ["session"], "repo": [_BILLING]}}
    )
    refused = sessions.propose()
    assert_refused(refused, "no org rule allows this", sessions.project)
    assert "permits nothing: not every repository of the session is in it" in refused.output


def test_a_group_that_starts_to_ask_during_the_hold_needs_a_new_proposal(
    sessions: Sessions, clock: Clock
) -> None:
    """What would now leave was not in the dry run the person accepted."""
    sessions.land(sessions.session(**_worked(_BILLING)))
    sessions.accept()
    write_policy(sessions.project.org, _allow(), _on("deny", repo=[_PLATFORM]))
    clock.now = AFTER_HOLD
    assert_refused(sessions.send(), "now ask for other facts", sessions.project)


# --- the file ------------------------------------------------------------------


def _file(**changes: Any) -> dict[str, Any]:
    content: dict[str, Any] = {
        "content": "findings", "session_id": SESSION, "session_group_id": None,
        "title": "T", "body": _FINDINGS, "access_groups": ("eng",),
        "source_context_ids": (_GROUP_ID,), "stated": None,
    }
    content.update({key: changes.pop(key) for key in list(changes) if key in content})
    return {
        "version": SESSION_SUBMISSION_VERSION,
        "kind": content["content"],
        "origin_id": content["session_id"],
        "session_group_id": content["session_group_id"],
        "prepared_at": START.isoformat(),
        "title": content["title"],
        "body": content["body"],
        "access_groups": list(content["access_groups"]),
        "source_context_ids": list(content["source_context_ids"]),
        "content_hash": session_share_content_hash(**content),
        "not_a_credential": None,
        **changes,
    }


def _parse(file: dict[str, Any]) -> Any:
    return parse_share_file(json.dumps(file).encode("utf-8"))


def test_the_hash_covers_the_form_and_both_ids() -> None:
    """The hash of a session's findings cannot send its transcript, another
    session, or the same session under another group."""
    assert isinstance(_parse(_file()), SessionShareSubmission)
    accepted = _file()["content_hash"]
    for claim in (
        {"kind": "transcript"},
        {"origin_id": "another-session"},
        {"session_group_id": "a-group"},
        {"source_context_ids": []},
    ):
        with pytest.raises(ShareFileError, match="content_hash does not match"):
            _parse(_file() | claim)
        changed = {
            {"kind": "content", "origin_id": "session_id"}.get(key, key): value
            for key, value in claim.items()
        }
        assert _file(**changed)["content_hash"] != accepted


def test_findings_in_a_file_keep_their_shape_and_a_session_has_sources() -> None:
    with pytest.raises(ShareFileError, match="does not say which exchanges"):
        _parse(_file(body="# T\n\n## A finding\n\nNo exchanges named.\n"))
    # A transcript is not held to that shape.
    assert _parse(_file(content="transcript", body="## [0] Go\n")).kind == "transcript"
    # Null would be "not recorded", which a session share never is.
    with pytest.raises(ShareFileError, match="source_context_ids"):
        _parse(_file() | {"source_context_ids": None})


def test_a_version_this_stel_does_not_read_is_named_as_that() -> None:
    with pytest.raises(ShareFileError, match=r"share_submission/v3.*the only ones this stel reads"):
        _parse(_file() | {"version": "share_submission/v9"})
