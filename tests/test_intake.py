"""`stel intake`: a share file is checked and landed on the group's side (issue
#1068, ADR-0087).

Redaction is the real Presidio analyzer over a blank spaCy pipeline, and the
warehouse is a real DuckDB file. What BigQuery is sent is pinned in
test_bigquery_adapter.py, through its fake client.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pytest
import yaml
from click.testing import CliRunner, Result

import stel.adapters.duckdb as duckdb_adapter
import stel.cli as cli_module
from stel import mcp_server
from stel.cli import cli
from stel.cli_services.intake import read_share_file
from stel.config import load_project
from stel.config.sharing import load_sharing_policy
from stel.config.source import SourceConfig
from stel.env import INTAKE_ACTOR_ENV
from stel.profile import resolve_profile
from stel.sharing import intake, landing, redaction
from stel.sharing.landing import LANDING_RELATION, landing_schema, share_id_for
from stel.sharing.revocations import REVOCATION_RELATION
from stel.sharing.submission import (
    MAX_FILE_BYTES,
    MAX_TEXT_BYTES,
    ShareFileError,
    StatedFacts,
    parse_share_file,
    session_share_content_hash,
    share_content_hash,
)
from stel.sources.warehouse import WarehouseDocumentSource
from tests.support_credentials import (
    HALF_REDACTED,
    HALF_REDACTED_URL,
    SHAPES,
    Shape,
    every_shape,
    everything_printed,
)

NOW = datetime(2026, 12, 24, 9, 0, tzinfo=UTC)
ORIGIN = "a" * 32
SOURCE = "1" * 32
SECRET = "zanzibar-secret"


class _Datetime(datetime):
    @classmethod
    def now(cls, tz: Any = None) -> datetime:
        return NOW


def _rule(**settings: Any) -> dict[str, Any]:
    return {
        "id": "notes", "direction": "out", "action": "allow",
        "match": {"kind": ["document"]}, "access_groups": ["eng", "platform"], **settings,
    }


def _submission(**changes: Any) -> dict[str, Any]:
    """A file whose hash matches it, unless `content_hash` says otherwise."""
    fields: dict[str, Any] = {
        "kind": "document",
        "origin_id": ORIGIN,
        "prepared_at": (NOW - timedelta(hours=2)).isoformat(),
        "version": "share_submission/v1",
        "title": "Retry budgets",
        "body": "Raise the limit slowly.",
        "access_groups": ["platform", "eng"],
        "source_context_ids": None,
        **changes,
    }
    sources = fields["source_context_ids"]
    fields.setdefault(
        "content_hash",
        share_content_hash(
            title=fields["title"],
            body=fields["body"],
            access_groups=tuple(fields["access_groups"]),
            source_context_ids=None if sources is None else tuple(sources),
        ),
    )
    return fields


def _cleared(content: dict[str, Any] | None = None, **claim: Any) -> dict[str, Any]:
    """What `stel share` writes when its sender cleared a finding."""
    return _submission(version="share_submission/v2", not_a_credential=claim, **(content or {}))


def _withdrawal(**changes: Any) -> dict[str, Any]:
    return {
        "kind": "document",
        "origin_id": ORIGIN,
        "prepared_at": (NOW - timedelta(hours=1)).isoformat(),
        "version": "share_withdrawal/v1",
        **changes,
    }


def _model(name: str, upstream: str, grain: str) -> dict[str, Any]:
    return {
        "name": name,
        "depends_on": [f"ref('{upstream}')"],
        "transform": {"type": "python", "module": f"transforms.{name}"},
        "agent_context": {"contract": "agent_context/v1", "grain": grain},
    }


class GroupProject:
    def __init__(self, root: Path) -> None:
        self.dir = root / "group"
        self.file = root / "handover.json"
        self.database = self.dir / "target" / "group.duckdb"
        for folder in ("sources", "models", "target", "docs"):
            (self.dir / folder).mkdir(parents=True)
        self.configure()
        self.policy(_rule())
        self.write(_submission())

    def configure(self, **settings: Any) -> None:
        self._yaml(
            "stel_project.yml",
            {
                "name": "group", "version": "0.1.0",
                "duckdb": {"path": "./target/group.duckdb", "schema": "main"}, **settings,
            },
        )

    def policy(self, *rules: dict[str, Any]) -> None:
        self._yaml("sharing.yml", {"version": "sharing_policy/v1", "rules": list(rules)})

    def _yaml(self, name: str, content: Any) -> None:
        (self.dir / name).write_text(yaml.safe_dump(content), encoding="utf-8")

    def write(self, document: Any) -> None:
        self.file.write_text(json.dumps(document), encoding="utf-8")

    def index(self, *extra_attributes: str) -> None:
        """A registry, its chunks and an index over them, declared and not built."""
        self._yaml(
            "sources/docs.yml",
            {
                "version": 2,
                "sources": [{"name": "docs", "path": "./docs/", "file_pattern": "*.md"}],
            },
        )
        attributes = [
            {"name": "access_groups", "data_type": "array[string]", "filter_role": "policy"},
            *(
                {"name": name, "data_type": "string", "filter_role": "policy"}
                for name in extra_attributes
            ),
        ]
        self._yaml(
            "models/context.yml",
            {
                "version": 2,
                "models": [
                    _model("registry", "docs", "document_registry"),
                    _model("chunks", "registry", "document_chunks"),
                    {
                        "name": "docs_search",
                        "depends_on": ["ref('chunks')"],
                        "materialization": "full",
                        "search": {
                            "access": "governed", "store": "local", "id_field": "context_id",
                            "document_id_field": "document_id", "chunk_id_field": "chunk_id",
                            "text_fields": ["text"], "full_text": {"fields": ["text"]},
                            "attributes": attributes,
                            "query": {"modes": ["text"], "consistency": "strong"},
                        },
                    },
                ],
            },
        )

    def record(
        self,
        context_id: str,
        *,
        chunk: Mapping[str, Any] | None = None,
        document: Mapping[str, Any] | None = None,
    ) -> None:
        """One served record: its chunk row and its registry row."""
        shared: dict[str, Any] = {
            "document_id": context_id, "document_version_id": context_id, "is_public": False,
            "access_groups": ["eng", "platform"], "tenant_id": None,
            "authorization_resolved": True,
        }
        with duckdb.connect(str(self.database)) as connection:
            for table, row in (
                ("chunks", {"context_id": context_id, **shared, **(chunk or {})}),
                ("registry", {**shared, **(document or {})}),
            ):
                first = "context_id VARCHAR, " if table == "chunks" else ""
                connection.execute(
                    f"CREATE TABLE IF NOT EXISTS {table} ({first}document_id VARCHAR, "
                    "document_version_id VARCHAR, is_public BOOLEAN, access_groups VARCHAR[], "
                    "tenant_id VARCHAR, authorization_resolved BOOLEAN)"
                )
                marks = ", ".join("?" for _ in row)
                connection.execute(
                    f"INSERT INTO {table} ({', '.join(row)}) VALUES ({marks})", list(row.values())
                )

    def run(self, *args: str, sender: str = "ana", target: bool = True) -> Result:
        return CliRunner().invoke(
            cli,
            [
                "--project-dir", str(self.dir), "intake", str(self.file), "--from", sender,
                *(["--target", "prod"] if target else []), *args,
            ],
        )

    def accept(self, document: Any = None, *, sender: str = "ana") -> Result:
        """Review the file, then accept exactly that review."""
        if document is not None:
            self.write(document)
        shown = self.run(sender=sender)
        assert shown.exit_code == 0, shown.output
        done = self.run("--accept", _hash(shown), sender=sender)
        assert done.exit_code == 0, done.output
        return done

    def rows(self) -> list[dict[str, Any]]:
        if not self.database.exists():
            return []
        with duckdb.connect(str(self.database)) as connection:
            connection.execute("SET TimeZone='UTC'")
            if not connection.execute(
                "SELECT 1 FROM information_schema.tables WHERE table_name = ?", [LANDING_RELATION]
            ).fetchall():
                return []
            return connection.sql(f"SELECT * FROM {LANDING_RELATION}").pl().to_dicts()


def _hash(result: Result) -> str:
    found = re.search(r"--accept ([0-9a-f]{32})$", result.output, re.MULTILINE)
    assert found is not None, result.output
    return found.group(1)


@pytest.fixture
def group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blank_pipeline: str) -> GroupProject:
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    monkeypatch.setattr(cli_module, "datetime", _Datetime)
    monkeypatch.setenv(INTAKE_ACTOR_ENV, "operator-1")
    return GroupProject(tmp_path)


def _refused(result: Result, *reasons: str) -> None:
    assert result.exit_code == 1, result.output
    for reason in reasons:
        assert reason in result.output


# --- a session (issue #1115, ADR-0093) ------------------------------------------

SESSION = "0f5a2c1e-0000-4aaa-8bbb-000000000001"
FINDINGS = "# T\n\n## A finding\nExchanges: 0\n\nRaise the limit slowly.\n"
NARROW_TO_PLATFORM = {"access_groups": ["platform"]}


def _session_rule(**settings: Any) -> dict[str, Any]:
    return {
        "id": "sessions", "direction": "out", "action": "allow",
        "match": {"kind": ["session"]}, "access_groups": ["eng"], **settings,
    }


def _session(**changes: Any) -> dict[str, Any]:
    """What `stel share send --session` writes, with a hash that matches it."""
    fields: dict[str, Any] = {
        "version": "share_submission/v3", "kind": "findings", "origin_id": SESSION,
        "session_group_id": None, "prepared_at": (NOW - timedelta(hours=2)).isoformat(),
        "title": "Why it stalled", "body": FINDINGS, "access_groups": ["eng"],
        "source_context_ids": [], "not_a_credential": None, **changes,
    }
    fields.setdefault(
        "content_hash",
        session_share_content_hash(
            content=fields["kind"],
            session_id=fields["origin_id"],
            session_group_id=fields["session_group_id"],
            title=fields["title"],
            body=fields["body"],
            access_groups=tuple(fields["access_groups"]),
            source_context_ids=tuple(fields["source_context_ids"]),
            stated=(
                StatedFacts.model_validate_json(json.dumps(fields["stated"]))
                if "stated" in fields
                else None
            ),
        ),
    )
    return fields


def _stating(
    repositories: list[str] | None = None, workflows: list[str] | None = None, **changes: Any
) -> dict[str, Any]:
    """The same with what an org rule asked about (issue #1137, ADR-0107)."""
    stated = {"repositories": repositories, "workflows": workflows}
    return _session(version="share_submission/v4", stated=stated, **changes)


def _session_withdrawal(**changes: Any) -> dict[str, Any]:
    return {
        "version": "share_withdrawal/v2", "kind": "session", "origin_id": SESSION,
        "prepared_at": (NOW - timedelta(hours=1)).isoformat(), **changes,
    }


def test_a_sessions_findings_land_as_one_row_under_the_sessions_id(group: GroupProject) -> None:
    group.policy(_session_rule())
    group.write(_session())
    shown = group.run()
    assert shown.exit_code == 0, shown.output
    assert f"Session:    {SESSION} (findings)" in shown.output
    assert "Sources:    none (as the sender's stel read them" in shown.output

    group.accept()

    (row,) = group.rows()
    assert (row["kind"], row["origin_id"], row["origin_locator"]) == ("findings", SESSION, None)
    assert row["body"] == FINDINGS
    assert row["policy_ref"] == "org:sessions"
    # Sharing again replaces the row: a finding that was removed is gone.
    again = FINDINGS.replace("Raise the limit slowly.", "Lower it.")
    group.accept(_session(body=again, prepared_at=(NOW - timedelta(hours=1)).isoformat()))
    assert [row["body"] for row in group.rows()] == [again]


@pytest.mark.parametrize(
    ("rules", "file", "reason"),
    [
        # A rule for notes permits no session, and one for findings no transcript.
        ([_rule()], {}, "no org rule allows this"),
        ([_session_rule()], {"kind": "transcript", "body": "## [0] Go\n"}, "no org rule allows"),
        (
            [_session_rule(), {"id": "no", "direction": "out", "action": "deny",
                               "match": {"session": [SESSION]}}],
            {},
            "a `deny` rule applies",
        ),
        # The id a Codex session's threads share is checked too.
        (
            [_session_rule(), {"id": "no", "direction": "out", "action": "deny",
                               "match": {"session": ["the-group"]}}],
            {"session_group_id": "the-group"},
            "a `deny` rule applies",
        ),
    ],
    ids=["a-rule-for-notes", "a-rule-for-findings", "deny-the-session", "deny-its-group"],
)
def test_the_org_decides_about_a_session_as_a_session(
    group: GroupProject, rules: list[dict[str, Any]], file: dict[str, Any], reason: str
) -> None:
    group.policy(*rules)
    group.write(_session(**file))
    _refused(group.run(), reason)
    assert group.rows() == []


PLATFORM, BILLING = "github.com/acme/platform", "github.com/acme/billing"


def _on(action: str, **match: list[str]) -> dict[str, Any]:
    return {
        "id": f"{action}-it", "direction": "out", "action": action,
        "match": {"kind": ["session"], **match},
    }


def test_the_org_checks_what_the_sender_stated_and_the_row_keeps_it(group: GroupProject) -> None:
    group.policy(_session_rule(), _on("deny", repo=[PLATFORM]), _on("hold", workflow=["release"]))
    group.write(_stating([PLATFORM], []))
    _refused(group.run(), "a `deny` rule applies", "(org:deny-it)")

    group.write(_stating([BILLING], ["release"]))
    shown = group.run()
    assert shown.exit_code == 0, shown.output
    assert f"Repository: {BILLING} (the sender says so; nothing here can check it)" in shown.output
    assert "org:hold-it (hold) applies: kind and workflow matched" in shown.output
    assert "On hold:    org:hold-it" in shown.output
    assert group.rows() == []

    group.accept()
    (row,) = group.rows()
    assert json.loads(row["session_facts"]) == {
        "repositories": [BILLING], "workflows": ["release"]
    }


def test_a_sender_who_skipped_the_check_is_refused_here(group: GroupProject) -> None:
    """A file that states nothing, as an older stel or an edited one writes it.
    A sender who states something false is not caught, and the review says so."""
    group.policy(_session_rule(), _on("deny", repo=[PLATFORM]))
    group.write(_session())
    refused = group.run()
    _refused(refused, "a `deny` rule applies")
    assert "Repository: not stated" in refused.output
    assert "org:deny-it (deny) applies, because its repository cannot be checked" in refused.output

    # Stating the other fact does not stand in for the one that was asked.
    group.write(_stating(workflows=["release"]))
    _refused(group.run(), "a `deny` rule applies")

    group.policy(_session_rule(match={"kind": ["session"], "workflow": ["release"]}))
    group.write(_session())
    _refused(group.run(), "no org rule allows this")
    assert group.rows() == []


def test_what_is_stated_is_covered_by_the_hash_and_held_to_its_shape(group: GroupProject) -> None:
    group.policy(_session_rule())
    file = _stating([PLATFORM], ["release"])
    for stated, reason in (
        ({"repositories": [BILLING], "workflows": ["release"]}, "content_hash does not match"),
        ({"repositories": [], "workflows": []}, "`stated.repositories`"),
        ({"repositories": ["C:\\work"], "workflows": None}, "`stated.repositories.0`"),
        ({"repositories": None, "workflows": None}, "states neither"),
    ):
        group.write(file | {"stated": stated})
        _refused(group.run(), reason)
    # A v3 file cannot carry them: a stel that reads v3 would not check them.
    group.write(file | {"version": "share_submission/v3"})
    _refused(group.run(), "a key that this kind of file does not have")


@pytest.mark.parametrize("asked", [False, True])
def test_a_landing_relation_from_an_earlier_stel_keeps_its_rows(
    group: GroupProject, asked: bool
) -> None:
    """It gains the column only when a row needs it."""
    group.policy(_session_rule(), _rule())
    group.accept(_submission())
    with duckdb.connect(str(group.database)) as connection:
        connection.execute(f"ALTER TABLE {LANDING_RELATION} DROP COLUMN session_facts")

    group.accept(_stating([PLATFORM]) if asked else _session())

    rows = {row["kind"]: row for row in group.rows()}
    assert set(rows) == {"document", "findings"}
    assert ("session_facts" in rows["document"]) is asked
    if asked:
        assert rows["document"]["session_facts"] is None
        assert PLATFORM in rows["findings"]["session_facts"]
    group.accept(_session_withdrawal())
    assert [row["kind"] for row in group.rows()] == ["document"]


def test_a_sessions_sources_are_checked_and_none_is_an_answer(group: GroupProject) -> None:
    """An empty set says the session used no group record, so it is not refused
    as a session whose sources were never recorded. One that does not resolve is."""
    group.policy(_session_rule())
    group.index()
    group.record(SOURCE, chunk=NARROW_TO_PLATFORM)
    group.write(_session(source_context_ids=[SOURCE]))
    _refused(group.run(), "a group that cannot read a source")

    group.write(_session(source_context_ids=["2" * 32]))
    _refused(group.run(), "can no longer be found")

    group.write(_session())
    assert group.run().exit_code == 0


def test_findings_that_lose_their_exchanges_to_redaction_do_not_land(
    group: GroupProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    group.policy(_session_rule())
    group.write(_session())
    real = intake.redact_share

    def redact(title: str, body: str, *, extra: tuple[str, ...]) -> Any:
        return real(title, body.replace("Exchanges: 0", "Exchanges: [PHONE_NUMBER]"), extra=extra)

    monkeypatch.setattr(intake, "redact_share", redact)
    _refused(group.run(), "after the group's redaction", "does not say which exchanges")


def test_a_session_file_that_holds_a_credential_is_refused_and_not_shown(
    group: GroupProject,
) -> None:
    """The sender's stel refuses it too. This is for a file that did not come
    from one."""
    secret = SHAPES["github"].value
    group.policy(_session_rule())
    group.write(_session(body=FINDINGS + f"\nUse {secret} for the deploy.\n"))
    result = group.run()
    _refused(result, "it looks like it holds a credential", "GitHub token")
    assert secret not in everything_printed(result)
    assert group.rows() == []


def test_one_withdrawal_removes_every_form_of_the_senders_session(group: GroupProject) -> None:
    group.policy(_rule(), _session_rule(), _session_rule(id="whole", content="transcript"))
    group.accept(_session())
    group.accept(_session(kind="transcript", body="## [0] Go\n\nHello.\n"))
    group.accept(_submission())
    assert sorted(row["kind"] for row in group.rows()) == ["document", "findings", "transcript"]

    # Another person's withdrawal of the same session finds nothing of theirs.
    group.write(_session_withdrawal())
    _refused(group.run(sender="ben"), "no landed share of that session")
    assert len(group.rows()) == 3

    shown = group.run()
    assert shown.output.count("Removes:") == 2
    group.accept()
    assert [row["kind"] for row in group.rows()] == ["document"]

    # Again, and it is already done.
    again = group.run()
    assert again.exit_code == 0 and "already taken back" in again.output
    # The owner's own copies are blocked in both forms, and the note is not theirs.
    group.write(_session(prepared_at=NOW.isoformat()))
    _refused(group.run(), "its sender took this share back")


def test_a_form_that_never_landed_is_blocked_too(group: GroupProject) -> None:
    """The findings were taken back while the transcript was still on its way."""
    group.policy(_session_rule(), _session_rule(id="whole", content="transcript"))
    group.accept(_session())
    group.accept(_session_withdrawal())
    group.write(_session(kind="transcript", body="## [0] Go\n\nHello.\n"))
    result = group.run()
    _refused(result, "its sender took this share back")
    assert "Hello." not in everything_printed(result)
    assert group.rows() == []


def test_what_was_taken_back_cannot_land_again(group: GroupProject) -> None:
    """From the old file, or as a newer copy, or under another person's name."""
    group.accept()
    group.accept(_withdrawal())

    group.write(_submission())
    result = group.run()
    _refused(result, "its sender took this share back")
    assert "Raise the limit slowly" not in everything_printed(result)
    group.write(_submission(body="Something new.", prepared_at=NOW.isoformat()))
    _refused(group.run(), "its sender took this share back")
    group.write(_submission())
    _refused(group.run(sender="ben"), "another sender took back")
    assert group.rows() == []

    # Another person's own note with the same id is theirs, and lands.
    group.accept(_submission(body="Ben's own words."), sender="ben")
    assert [row["owner_subject"] for row in group.rows()] == ["ben"]


def test_a_tombstone_written_after_the_review_still_blocks(
    group: GroupProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is read again under the writer claim, not only for the review."""
    group.accept()
    group.accept(_withdrawal())
    group.write(_submission())
    real = intake.read_revocations
    calls: list[int] = []

    def late(adapter: Any) -> Any:
        calls.append(1)
        return () if len(calls) == 1 else real(adapter)

    monkeypatch.setattr(intake, "read_revocations", late)
    accept = _hash(group.run())
    calls.clear()
    _refused(group.run("--accept", accept), "its sender took this share back")
    assert group.rows() == []


def test_a_tombstone_holds_no_content(group: GroupProject) -> None:
    group.accept()
    group.accept(_withdrawal())
    with duckdb.connect(str(group.database)) as connection:
        [row] = connection.sql(f"SELECT * FROM {REVOCATION_RELATION}").pl().to_dicts()
    assert set(row) == {
        "share_id", "kind", "owner_subject", "origin_id", "submitted_content_hash",
        "content_hash", "traced_ids", "mixed_ids", "rows_found", "revoked_at", "revoked_by",
        "completed_at",
    }
    assert row["revoked_by"] == "operator-1" and row["completed_at"] is None
    assert "Retry budgets" not in str(row) and "Raise the limit" not in str(row)


def test_a_session_withdrawal_older_than_what_landed_is_refused(group: GroupProject) -> None:
    group.policy(_session_rule())
    group.accept(_session())
    group.write(_session_withdrawal(prepared_at=(NOW - timedelta(hours=3)).isoformat()))
    _refused(group.run(), "older than what has landed")
    assert len(group.rows()) == 1


# --- the review --------------------------------------------------------------


def test_the_review_shows_what_would_land_and_writes_nothing(group: GroupProject) -> None:
    result = group.run(target=False)

    assert result.exit_code == 0, result.output
    assert not group.database.exists()
    for shown in (
        "Title:      Retry budgets", "Owner:      ana (you vouch for this)",
        "Audience:   eng, platform", "Sources:    not recorded", "Allowed by: org:notes",
        "  | Raise the limit slowly.", "Nothing was written.",
        "Revoked:    no",
    ):
        assert shown in result.output


def test_the_review_creates_nothing_in_a_warehouse_that_exists(group: GroupProject) -> None:
    with duckdb.connect(str(group.database)) as connection:
        connection.execute("CREATE TABLE other (x INTEGER)")

    assert group.run().exit_code == 0

    with duckdb.connect(str(group.database)) as connection:
        names = connection.execute("SELECT table_name FROM information_schema.tables").fetchall()
    assert names == [("other",)]


def test_accepting_lands_every_column(group: GroupProject) -> None:
    body = "Ask ops@example.com first."
    submission = _submission(body=body, prepared_at="2026-12-24T09:30:00+02:00")

    done = group.accept(submission)

    assert "Landed." in done.output
    (row,) = group.rows()
    policy = load_sharing_policy(group.dir / "sharing.yml", layer="org")
    landed_body = "Ask [EMAIL_ADDRESS] first."
    assert row == {
        "share_id": share_id_for(owner_subject="ana", kind="document", origin_id=ORIGIN),
        "kind": "document",
        "owner_subject": "ana",
        "owner_verified_by": "operator",
        "origin_id": ORIGIN,
        "origin_locator": None,
        "title": "Retry budgets",
        "body": landed_body,
        "submitted_content_hash": submission["content_hash"],
        "content_hash": share_content_hash(
            title="Retry budgets", body=landed_body, access_groups=("eng", "platform"),
            source_context_ids=None,
        ),
        "access_groups": ["eng", "platform"],
        "policy_ref": "org:notes",
        "policy_version": policy.policy_version,
        "source_context_ids": None,
        "prepared_at": datetime(2026, 12, 24, 7, 30, tzinfo=UTC),
        "accepted_at": NOW,
        "accepted_by": "operator-1",
        "session_facts": None,
    }
    assert list(row) == list(landing_schema())


def test_hidden_characters_are_shown_as_escapes(group: GroupProject) -> None:
    group.write(_submission(body="safe\u202etxt\x1b[2K\r\nTitle: forged"))

    result = group.run()

    assert "safe\\u202etxt\\x1b[2K\\r" in result.output
    assert "\n  | Title: forged" in result.output
    assert "3 hidden or unprintable character(s)" in result.output
    assert "\u202e" not in result.output and "\x1b" not in result.output


def test_accept_needs_an_explicit_target(group: GroupProject) -> None:
    accepted = group.run("--accept", _hash(group.run()), target=False)

    assert accepted.exit_code != 0
    assert "explicit --target" in accepted.output
    assert group.rows() == []


# --- what an accept is bound to ----------------------------------------------


@pytest.mark.parametrize("changed", ["content", "audience", "sender", "policy", "redaction"])
def test_a_stale_accept_is_refused(group: GroupProject, changed: str) -> None:
    body = "The host is build.example.org today."
    group.write(_submission(body=body))
    reviewed = _hash(group.run())
    sender = "ana"
    if changed == "content":
        group.write(_submission(body=body + " And more."))
    elif changed == "audience":
        group.write(_submission(body=body, access_groups=["eng"]))
    elif changed == "sender":
        sender = "bo"
    elif changed == "policy":
        group.policy(_rule(), {"id": "wait", "direction": "out", "action": "hold"})
    else:
        group.policy(_rule(redact=["URL"]))

    result = group.run("--accept", reviewed, sender=sender)

    _refused(result, "--accept names another review", "Nothing was written")
    assert not group.database.exists()


def test_the_row_is_checked_again_under_the_writer_claim(
    group: GroupProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another operator lands a newer version between the review and the write."""
    reviewed = _hash(group.run())
    newer = _submission(body="Newer.", prepared_at=NOW.isoformat())
    real = intake._writing
    raced = False

    def writing(target: intake.Group) -> Any:
        nonlocal raced
        if not raced:
            raced = True
            mine = group.file.read_text(encoding="utf-8")
            group.accept(newer)
            group.file.write_text(mine, encoding="utf-8")
        return real(target)

    monkeypatch.setattr(intake, "_writing", writing)

    _refused(group.run("--accept", reviewed), "older than what has landed")
    assert [row["body"] for row in group.rows()] == ["Newer."]


# --- owner, replay and repeat ------------------------------------------------


@pytest.mark.parametrize("claim", ["owner_subject", "owner", "authorization_resolved"])
def test_a_file_cannot_claim_an_owner(group: GroupProject, claim: str) -> None:
    group.write(_submission(**{claim: SECRET}))

    result = group.run()

    _refused(result, "it has a key that this kind of file does not have")
    assert SECRET not in result.output and claim not in result.output


def test_one_person_cannot_overwrite_anothers_row(group: GroupProject) -> None:
    group.accept()

    group.accept(_submission(body="Mine now.", prepared_at=NOW.isoformat()), sender="bo")

    assert {row["owner_subject"]: row["body"] for row in group.rows()} == {
        "ana": "Raise the limit slowly.", "bo": "Mine now.",
    }


def test_new_content_replaces_the_row_after_a_new_review(group: GroupProject) -> None:
    group.accept()
    group.write(_submission(body="Raise it fast.", prepared_at=NOW.isoformat()))

    assert "Replaces:   what landed 2026-12-24 09:00 UTC" in group.run().output
    group.accept()

    assert [row["body"] for row in group.rows()] == ["Raise it fast."]


def test_an_older_submission_is_refused(group: GroupProject) -> None:
    older = _submission(body="First.", prepared_at=(NOW - timedelta(days=2)).isoformat())
    group.accept(older)
    group.accept(_submission())

    group.write(older)

    _refused(group.run(), "older than what has landed")
    assert [row["body"] for row in group.rows()] == ["Raise the limit slowly."]


def test_two_contents_with_one_time_are_refused(group: GroupProject) -> None:
    group.accept()
    group.write(_submission(body="Other."))

    _refused(group.run(), "has the same time as what has landed")


@pytest.mark.parametrize("document", [_submission, _withdrawal])
def test_a_file_from_the_future_is_refused(group: GroupProject, document: Any) -> None:
    """It would make every later file from that person look like a replay."""
    group.accept()
    group.write(document(prepared_at=(NOW + timedelta(hours=1, seconds=1)).isoformat()))

    _refused(group.run(), "dated in the future")


def test_repeating_an_accepted_submission_changes_nothing(
    group: GroupProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    reviewed = _hash(group.run())
    assert "Landed." in group.run("--accept", reviewed).output
    before = group.rows()
    monkeypatch.setenv(INTAKE_ACTOR_ENV, "operator-2")

    again = group.run("--accept", reviewed)

    assert again.exit_code == 0, again.output
    assert "already landed. Nothing was written." in again.output
    assert group.rows() == before


def test_the_same_file_lands_again_when_the_group_redacts_more(group: GroupProject) -> None:
    group.accept(_submission(body="See https://build.example.org/x now."))
    group.policy(_rule(redact=["URL"]))

    group.accept()

    assert [row["body"] for row in group.rows()] == ["See [URL] now."]


# --- withdrawal --------------------------------------------------------------


def test_a_withdrawal_removes_the_senders_row_on_accept(group: GroupProject) -> None:
    group.accept()
    group.accept(sender="bo")
    group.write(_withdrawal())

    shown = group.run()
    assert "Nothing was written." in shown.output
    assert len(group.rows()) == 2
    done = group.run("--accept", _hash(shown))

    assert "Removed from `stel_shares`, and blocked" in done.output
    assert [row["owner_subject"] for row in group.rows()] == ["bo"]


def test_one_person_cannot_withdraw_anothers_row(group: GroupProject) -> None:
    group.accept()
    group.write(_withdrawal())
    reviewed = _hash(group.run())

    _refused(group.run(sender="bo"), "no landed share with that id")
    _refused(group.run("--accept", reviewed, sender="bo"), "no landed share with that id")
    assert len(group.rows()) == 1


def test_a_replayed_withdrawal_is_refused(group: GroupProject) -> None:
    group.accept(_submission(prepared_at=NOW.isoformat()))
    group.write(_withdrawal())

    _refused(group.run(), "older than what has landed")


def test_a_withdrawal_accept_is_bound_to_the_row_reviewed(group: GroupProject) -> None:
    group.accept()
    group.write(_withdrawal(prepared_at=NOW.isoformat()))
    reviewed = _hash(group.run())
    group.accept(_submission(body="Newer.", prepared_at=(NOW - timedelta(minutes=5)).isoformat()))
    group.write(_withdrawal(prepared_at=NOW.isoformat()))

    _refused(group.run("--accept", reviewed), "--accept names another review")


def test_a_withdrawal_needs_no_policy_and_no_redaction(
    group: GroupProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    group.accept()
    (group.dir / "sharing.yml").unlink()
    monkeypatch.setattr(redaction, "SPACY_MODEL", "no_such_model")

    group.accept(_withdrawal())

    assert group.rows() == []


# --- the policy --------------------------------------------------------------


def test_no_policy_lands_nothing(group: GroupProject) -> None:
    (group.dir / "sharing.yml").unlink()

    _refused(group.run(), "No sharing policy at", "org: there is no sharing policy")


def test_an_audience_wider_than_the_rules_is_refused(group: GroupProject) -> None:
    group.write(_submission(access_groups=["eng", "everyone"]))

    _refused(group.run(), "the audience is wider than the org's rules allow")


def test_accepting_releases_an_org_hold(group: GroupProject) -> None:
    group.policy(_rule(), {"id": "wait", "direction": "out", "action": "hold"})

    assert "On hold:    org:wait. Accepting it releases the hold" in group.run().output
    group.accept()

    assert [row["policy_ref"] for row in group.rows()] == ["org:notes"]


def test_policy_ref_names_every_rule_that_allows_it(group: GroupProject) -> None:
    group.policy(_rule(id="z-rule"), _rule(id="a-rule"))

    group.accept()

    assert [row["policy_ref"] for row in group.rows()] == ["org:a-rule,org:z-rule"]


# --- declared sources --------------------------------------------------------


def _declared(*ids: str) -> dict[str, Any]:
    return _submission(source_context_ids=list(ids or (SOURCE,)))


def test_a_source_everyone_in_the_audience_can_read_is_accepted(group: GroupProject) -> None:
    group.index()
    group.record(SOURCE)

    group.accept(_declared())

    assert [row["source_context_ids"] for row in group.rows()] == [[SOURCE]]


def test_a_source_that_does_not_resolve_is_refused(group: GroupProject) -> None:
    group.index()
    group.write(_declared())
    _refused(group.run(), f"can no longer be found ({SOURCE})")  # no warehouse yet

    group.record("2" * 32)
    _refused(group.run(), f"can no longer be found ({SOURCE})")


NARROW = {"access_groups": ["eng"]}


@pytest.mark.parametrize(
    ("chunk", "document", "attributes", "reason"),
    [
        (NARROW, None, (), "a group that cannot read a source"),
        (None, NARROW, (), "a group that cannot read a source"),
        ({"access_groups": None}, None, (), "no access group can read every source"),
        ({"tenant_id": "t1"}, None, (), "restricted by more than its access groups"),
        (None, None, ("classification",), "restricted by more than its access groups"),
        ({"authorization_resolved": None}, None, (), "can no longer be found"),
        (None, {"authorization_resolved": False}, (), "can no longer be found"),
        (None, {"document_version_id": "9" * 32}, (), "can no longer be found"),
    ],
)
def test_a_source_the_audience_may_not_read_is_refused(
    group: GroupProject,
    chunk: Mapping[str, Any] | None,
    document: Mapping[str, Any] | None,
    attributes: tuple[str, ...],
    reason: str,
) -> None:
    group.index(*attributes)
    group.record(SOURCE, chunk=chunk, document=document)
    group.write(_declared())

    _refused(group.run(), reason)


def test_a_public_source_limits_nobody(group: GroupProject) -> None:
    group.index()
    public = {"is_public": True, "access_groups": []}
    group.record(SOURCE, chunk=public, document=public)
    group.write(_declared())

    assert group.run().exit_code == 0


# --- refusing the file -------------------------------------------------------


def test_a_personal_project_is_refused(group: GroupProject) -> None:
    group.configure(personal=True)

    _refused(group.run(), "this is a personal project")


@pytest.mark.parametrize("columns", ["x INTEGER", None])
def test_a_landing_relation_something_else_made_is_refused(
    group: GroupProject, columns: str | None
) -> None:
    if columns is None:
        columns = ", ".join(f"{name} VARCHAR" for name in landing_schema())
    with duckdb.connect(str(group.database)) as connection:
        connection.execute(f"CREATE TABLE {LANDING_RELATION} ({columns})")

    _refused(group.run(), "something else made it")


def test_unavailable_redaction_is_refused(
    group: GroupProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(redaction, "SPACY_MODEL", "no_such_model")

    result = group.run()

    _refused(result, "redaction")
    assert "Raise the limit" not in result.output


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"x" * (MAX_FILE_BYTES + 1), "larger than 2,097,152 bytes"),
        (b"\xff\xfe" + SECRET.encode(), "not valid JSON"),
        (b"[" * 200_000, "not valid JSON"),
        (b'["zanzibar-secret"]', "`version` must be"),
        (b'{"version": "zanzibar-secret"}', "`version` must be"),
        (b'{"version": "a", "zanzibar-secret": 1, "zanzibar-secret": 2}', "key appears twice"),
        (_submission(body="x" * MAX_TEXT_BYTES), "the limit is 262,144"),
        (_submission(content_hash="0" * 32), "content_hash does not match"),
        (_submission(content_hash=SECRET), "content_hash does not match"),
        (_submission(access_groups=[]), "access_groups"),
        (_submission(origin_id=SECRET), "origin_id"),
        (_submission(prepared_at=SECRET), "prepared_at"),
        (_submission(prepared_at="2026-12-24T09:00:00"), "prepared_at"),
        (_submission(source_context_ids=[SECRET]), "source_context_ids.0"),
        (_submission(kind=SECRET), "kind"),
        (_submission(**{SECRET: 1}), "a key that this kind of file does not have"),
        (_cleared(title=False, body_lines=[]), "names neither the title nor a line"),
        (_cleared(title=False, body_lines=[0]), "not_a_credential.body_lines.0"),
        (_cleared(title=False, body_lines=[SECRET]), "not_a_credential.body_lines.0"),
        (_cleared(title=False, body_lines=[1], why=SECRET), "a key that this kind of file"),
        (_submission(not_a_credential={"title": True, "body_lines": []}), "a key that this kind"),
        (_submission(version="share_submission/v2"), "not_a_credential"),
        (_withdrawal(title=SECRET), "a key that this kind of file does not have"),
        (
            json.dumps(_submission(body="?")).replace("?", f"{SECRET}\\ud800").encode(),
            "not a usable share file",
        ),
    ],
    # Not from the values: two of these files are megabytes long.
    ids=lambda value: value.replace(" ", "-") if isinstance(value, str) else "file",
)
def test_a_bad_file_is_refused_without_quoting_it(
    group: GroupProject, data: Any, reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    group.file.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())

    result = group.run()

    _refused(result, reason)
    assert SECRET not in result.output + caplog.text
    assert len(result.output) < 2_000


def test_the_size_limit_comes_before_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(json, "loads", lambda *_a, **_k: pytest.fail("parsed an oversized file"))

    with pytest.raises(ShareFileError, match="larger than"):
        parse_share_file(b"{}" + b" " * MAX_FILE_BYTES)


def test_no_more_than_the_limit_is_read(tmp_path: Path) -> None:
    big = tmp_path / "big.json"
    big.write_bytes(b" " * (MAX_FILE_BYTES + 100))

    assert len(read_share_file(big)) == MAX_FILE_BYTES + 1


def test_a_time_with_no_utc_equivalent_is_refused(group: GroupProject) -> None:
    group.write(_submission(prepared_at="0001-01-01T00:00:00+14:00"))

    _refused(group.run(), "its time is out of range")


def test_too_many_sources_are_refused(group: GroupProject) -> None:
    group.write(_declared(*(f"{number:032x}" for number in range(intake.MAX_SOURCES + 1))))

    _refused(group.run(), "more than 1,000 sources")


def test_a_linked_file_is_refused(group: GroupProject, tmp_path: Path) -> None:
    link = tmp_path / "link.json"
    try:
        link.symlink_to(group.file)
    except OSError:
        pytest.skip("this account cannot create symlinks")
    group.file = link

    result = group.run()

    assert result.exit_code != 0
    assert "is a link" in result.output


def test_a_link_is_refused_where_symlinks_cannot_be_made(
    group: GroupProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("stel.cli_services.intake.is_link_stat", lambda _info: True)

    assert "is a link" in group.run().output


@pytest.mark.parametrize("subject", ["", "  ", " ana", "ana\u200b", "ana\nbo"])
def test_a_subject_nobody_could_mean_is_refused(group: GroupProject, subject: str) -> None:
    result = group.run(sender=subject)

    assert result.exit_code != 0
    assert "--from: a subject must not be blank" in result.output


def test_a_failed_write_does_not_quote_the_share(
    group: GroupProject, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A driver's message can hold the value it failed on."""
    caplog.set_level(logging.DEBUG)
    group.write(_submission(body=SECRET))
    reviewed = _hash(group.run())

    def fail(*_args: Any, **_kwargs: Any) -> int:
        raise duckdb.ConversionException(f"Could not convert '{SECRET}'")

    monkeypatch.setattr(duckdb_adapter.DuckDBAdapter, "materialize_incremental", fail)
    result = group.run("--accept", reviewed)

    _refused(result, "could not write to the group's warehouse (ConversionException)")
    assert SECRET not in result.output + caplog.text


# --- credentials -------------------------------------------------------------


@every_shape
def test_a_share_with_a_credential_is_refused_and_not_shown(
    group: GroupProject, shape: Shape, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    group.write(_submission(body=f"Before\n{shape.written}"))

    result = group.run()

    _refused(result, f"{shape.kind}, line ")
    assert shape.value not in everything_printed(result) + caplog.text
    assert "Before" not in result.output
    assert not group.database.exists()


def test_a_credential_in_the_title_is_refused(group: GroupProject) -> None:
    shape = SHAPES["github"]
    group.write(_submission(title=shape.written))

    result = group.run()

    _refused(result, "GitHub token, in the title")
    assert shape.value not in everything_printed(result)


def test_the_groups_redaction_cannot_hide_half_a_password(group: GroupProject) -> None:
    group.write(_submission(body=HALF_REDACTED_URL))

    result = group.run()

    _refused(result, "password in a URL, line 1 of the body")
    assert HALF_REDACTED not in everything_printed(result)


def test_the_senders_claim_clears_nothing(group: GroupProject) -> None:
    shape = SHAPES["assignment"]
    group.write(_cleared({"body": shape.written}, title=False, body_lines=[1]))

    result = group.run()

    _refused(result, shape.kind)
    assert shape.value not in everything_printed(result)


def test_the_operator_clears_a_finding_for_one_text(group: GroupProject) -> None:
    shape = SHAPES["assignment"]
    submission = _submission(body=shape.written)
    group.write(submission)
    clear = ("--not-a-credential", submission["content_hash"])
    assert " ".join(clear) in group.run().output

    shown = group.run(*clear)
    assert shown.exit_code == 0, shown.output
    assert "you said these are NOT credentials" in shown.output
    assert f"  | {shape.written}" in shown.output
    assert " ".join(clear) in shown.output

    # Accepting does not carry the override with it.
    _refused(group.run("--accept", _hash(shown)), shape.kind)
    assert group.rows() == []
    group.write(_submission(body=shape.written + " and more"))
    _refused(group.run(*clear), "names other content")

    group.write(submission)
    landed = group.run(*clear, "--accept", _hash(shown))
    assert landed.exit_code == 0, landed.output
    assert [row["body"] for row in group.rows()] == [shape.written]


def test_the_reviewer_sees_a_claim_the_group_finds_nothing_for(group: GroupProject) -> None:
    """The sender's redaction can leave half a secret, which only they could see."""
    group.write(_submission())
    unclaimed = _hash(group.run())
    group.write(_cleared(title=True, body_lines=[1]))

    result = group.run()

    assert result.exit_code == 0, result.output
    assert "Credentials: nothing was found" in result.output
    assert "Sender says:" in result.output
    assert "in the title and line 1 of the body" in result.output
    # A review of the file without the claim is not a review of this one.
    _refused(group.run("--accept", unclaimed), "--accept names another review")




# --- landing as an array -----------------------------------------------------


def test_access_groups_reach_the_groups_build_as_an_array(group: GroupProject) -> None:
    """The next step reads the row through a `warehouse://` source (ADR-0087)."""
    group.accept()
    project, _sources, _models = load_project(group.dir)
    source = SourceConfig(
        name="shares", path=f"warehouse://{LANDING_RELATION}", key_column="share_id"
    )
    reader = WarehouseDocumentSource(resolve_profile(project, group.dir).warehouse, group.dir)

    (document,) = reader.discover(source, group.dir)

    with duckdb.connect(str(group.database)) as connection:
        types = dict(
            connection.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_name = ?",
                [LANDING_RELATION],
            ).fetchall()
        )
    assert types["access_groups"] == types["source_context_ids"] == "VARCHAR[]"
    assert json.loads(reader.fetch_bytes(document))["access_groups"] == ["eng", "platform"]


def test_an_adapter_that_cannot_upsert_is_refused() -> None:
    """Snowflake's adapter declares nothing yet (ADR-0075)."""
    from stel.adapters.snowflake import SnowflakeAdapter

    assert not SnowflakeAdapter.capabilities() & set(landing.REQUIRED_CAPABILITIES)


def test_missing_capabilities_are_refused_before_the_warehouse_opens(
    group: GroupProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    group.database.write_bytes(b"not a database, so opening it would fail")
    monkeypatch.setattr(
        duckdb_adapter.DuckDBAdapter, "capabilities", classmethod(lambda _cls: frozenset())
    )

    _refused(group.run(), "does not support landing a share")


# --- not an MCP tool ---------------------------------------------------------


def test_the_mcp_server_cannot_reach_intake() -> None:
    """ADR-0087 rules out a write tool on the group's server."""
    files = list(Path(mcp_server.__file__).parent.rglob("*.py"))
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        for name in ("cli_services.intake", "import intake", "sharing.intake", "sharing.landing",
                     "sharing.revocations", "cli_services.revoke"):
            assert name not in text, f"{path} uses {name}"
