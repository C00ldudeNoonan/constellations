"""Which landed shares a build may publish (issue #1086, ADR-0083). The build
itself is in test_group_template.py."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from stel.sharing import redaction
from stel.sharing.permitted import PermittedShare, permitted_shares

RULE: dict[str, Any] = {
    "id": "notes", "direction": "out", "action": "allow",
    "match": {"kind": ["document"]}, "access_groups": ["eng", "platform"],
}
TEXT = "See https://wiki.example.com/pool first."


def _policy(root: Path, *rules: dict[str, Any]) -> None:
    (root / "sharing.yml").write_text(
        # JSON is YAML, and `safe_dump` would write a repeated list as an alias.
        json.dumps({"version": "sharing_policy/v1", "rules": list(rules)}), encoding="utf-8"
    )


def _row(**changes: Any) -> dict[str, Any]:
    """A row of the template's `raw_shares`, as extraction writes it."""
    return {
        "share_id": "a" * 32, "kind": "document", "owner_subject": "ana",
        "title": "Pool", "body": TEXT, "access_groups": '["platform", "eng"]',
        "policy_version": "an-older-one", "prepared_at": "2026-12-24T09:30:00+02:00",
        "accepted_at": "2026-12-24T09:00:00+00:00", **changes,
    }


def _permitted(root: Path, **changes: Any) -> list[PermittedShare]:
    return permitted_shares([_row(**changes)], project_dir=root)


def test_a_permitted_share_carries_the_policy_that_allows_it_now(tmp_path: Path) -> None:
    _policy(tmp_path, RULE, {**RULE, "id": "also"})

    (share,) = _permitted(tmp_path)

    assert share.access_groups == ("eng", "platform")
    assert share.policy_ref == "org:also,org:notes"
    assert share.policy_version != "an-older-one"
    assert share.prepared_at.isoformat() == "2026-12-24T07:30:00+00:00"
    assert share.body == TEXT


@pytest.mark.parametrize(
    ("policy", "reason"),
    [
        (None, "there is no sharing policy on this side"),
        ("version: sharing_policy/v1\n", "the sharing policy on this side is not valid"),
        ("version: sharing_policy/v1\nrules: []\n", "no org rule allows this"),
    ],
    ids=["missing", "invalid", "empty"],
)
def test_without_a_usable_policy_nothing_is_published_and_the_build_goes_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, policy: str | None, reason: str
) -> None:
    if policy is not None:
        (tmp_path / "sharing.yml").write_text(policy, encoding="utf-8")

    assert _permitted(tmp_path) == []

    assert reason in caplog.text
    assert TEXT not in caplog.text


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"access_groups": '["eng", "sales"]'}, "the audience is wider"),
        ({"access_groups": "[]"}, "at least one access group"),
        ({"access_groups": None}, "at least one access group"),
        ({"access_groups": '[" eng"]'}, "its access groups are not valid"),
        ({"kind": "something-newer"}, "does not publish this kind of share"),
    ],
    ids=["wider", "none", "null", "malformed", "another kind"],
)
def test_one_refused_row_does_not_stop_the_others(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, changes: dict[str, Any], reason: str
) -> None:
    _policy(tmp_path, RULE)
    rows = [_row(**changes), _row(share_id="b" * 32)]

    with caplog.at_level(logging.WARNING):
        shares = permitted_shares(rows, project_dir=tmp_path)

    assert [share.share_id for share in shares] == ["b" * 32]
    assert f"share {'a' * 32} is not published" in caplog.text and reason in caplog.text


def test_a_deny_refuses_and_a_hold_does_not(tmp_path: Path) -> None:
    """Accepting a share released its hold."""
    later = {"id": "later", "direction": "out"}
    _policy(tmp_path, RULE, {**later, "action": "hold"})
    assert len(_permitted(tmp_path)) == 1
    _policy(tmp_path, RULE, {**later, "action": "deny"})
    assert _permitted(tmp_path) == []


def test_a_new_redaction_rule_reaches_a_share_that_already_landed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blank_pipeline: str
) -> None:
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    _policy(tmp_path, {**RULE, "redact": ["URL"]})

    (share,) = _permitted(tmp_path)
    assert share.body == "See [URL] first."

    # Accepted under this very policy, so `stel intake` has done it already.
    (again,) = _permitted(tmp_path, policy_version=share.policy_version)
    assert again.body == TEXT


def test_a_share_that_cannot_be_redacted_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    blank_pipeline: str,
) -> None:
    monkeypatch.setattr(redaction, "SPACY_MODEL", blank_pipeline)
    _policy(tmp_path, {**RULE, "redact": ["NOT_A_TYPE"]})

    assert _permitted(tmp_path) == []
    assert "redaction has no recognizer for NOT_A_TYPE" in caplog.text


# --- a session's findings or transcript (issue #1115, ADR-0093) -------------------

SESSION = "0f5a2c1e-0000-4aaa-8bbb-000000000001"
SESSION_RULE: dict[str, Any] = {
    "id": "sessions", "direction": "out", "action": "allow",
    "match": {"kind": ["session"]}, "access_groups": ["eng", "platform"],
}


def test_a_sessions_findings_are_published_as_that_session(tmp_path: Path) -> None:
    _policy(tmp_path, SESSION_RULE)

    (share,) = _permitted(tmp_path, kind="findings", origin_id=SESSION)

    assert (share.kind, share.policy_ref) == ("findings", "org:sessions")


@pytest.mark.parametrize(
    ("rules", "changes", "reason"),
    [
        # The rule for notes that let a document through says nothing of a session.
        ([RULE], {"kind": "findings", "origin_id": SESSION}, "no org rule allows this"),
        ([SESSION_RULE], {"kind": "transcript", "origin_id": SESSION}, "no org rule allows this"),
        (
            [SESSION_RULE, {"id": "no", "direction": "out", "action": "deny",
                            "match": {"session": [SESSION]}}],
            {"kind": "findings", "origin_id": SESSION},
            "a `deny` rule applies",
        ),
        # A project made before sessions could be shared does not read the id.
        ([SESSION_RULE], {"kind": "findings"}, "has no `origin_id`"),
        ([SESSION_RULE], {"kind": "findings", "origin_id": "not an id"}, "are not valid"),
    ],
    ids=["notes-rule", "findings-rule", "denied-later", "no-id", "bad-id"],
)
def test_a_session_the_policy_does_not_allow_now_is_left_out(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    rules: list[dict[str, Any]],
    changes: dict[str, Any],
    reason: str,
) -> None:
    _policy(tmp_path, *rules)

    assert _permitted(tmp_path, **changes) == []

    assert reason in caplog.text


@pytest.mark.parametrize(
    ("facts", "reason"),
    [
        ('{"repositories": ["github.com/acme/billing"], "workflows": null}', None),
        ('{"repositories": ["github.com/acme/platform"], "workflows": null}', "`deny` rule"),
        # Accepted before the rule, or read by a model without the field.
        (None, "`session_facts` among its fields"),
        ('{"repositories": null, "workflows": ["release"]}', "has to be sent again"),
        ("{}", "its `session_facts` are not valid"),
    ],
    ids=["another-repository", "denied", "none", "the-other-fact", "malformed"],
)
def test_a_rule_on_a_repository_is_asked_again_at_every_build(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, facts: str | None, reason: str | None
) -> None:
    """Issue #1137, ADR-0107."""
    _policy(
        tmp_path,
        SESSION_RULE,
        {"id": "no", "direction": "out", "action": "deny",
         "match": {"kind": ["session"], "repo": ["github.com/acme/platform"]}},
    )

    shares = _permitted(tmp_path, kind="findings", origin_id=SESSION, session_facts=facts)

    assert bool(shares) is (reason is None)
    assert (reason or "") in caplog.text
    assert "github.com" not in caplog.text
