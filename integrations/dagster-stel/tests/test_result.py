"""Reading stel's result, and the command line an integration may run."""

from __future__ import annotations

import json

import pytest
from dagster_stel.result import (
    NO_APPROVALS,
    Approvals,
    Launch,
    NoResultError,
    UnsupportedResultError,
    build_command,
    parse_result,
    parse_revoke_result,
)
from stel_conformance import recordings

_LAUNCH = Launch(command=("uv", "run", "stel"), project_dir="/p", profiles_dir=None, target=None)


def _first() -> dict:
    return recordings.load("chain")["first"].changed()


def test_the_build_command_selects_by_name_and_says_where() -> None:
    launch = Launch(("stel",), project_dir="/p", profiles_dir="/profiles", target="prod")
    command = build_command(
        launch,
        models=["notes", "totals"],
        approvals=NO_APPROVALS,
        source_filters=["AAPL/*"],
        read_filters=[["year", "eq", "2026"]],
    )

    assert command == [
        "stel", "build", "--json", "--select", "notes totals",
        "--source-filter", "AAPL/*", "--read-filter", "year", "eq", "2026",
        "--project-dir", "/p", "--profiles-dir", "/profiles", "--target", "prod",
    ]  # fmt: skip


def test_an_approval_is_added_only_when_a_person_gave_it() -> None:
    def options(approvals: Approvals) -> list[str]:
        command = build_command(
            _LAUNCH, models=["notes"], approvals=approvals, source_filters=[], read_filters=[]
        )
        return command[command.index("notes") + 1 : command.index("--project-dir")]

    assert options(NO_APPROVALS) == []
    given = Approvals(source_deletions=("notes=abc",), accept_reprocess=True, accept_cost=True)
    assert options(given) == [
        "--approve-source-deletions", "notes=abc", "--accept-reprocess", "--accept-cost",
    ]  # fmt: skip


def test_a_revoke_is_read_by_its_own_schema_version() -> None:
    revoked = recordings.load("revoked")["revoke"].changed()

    result = parse_revoke_result(json.dumps(revoked))

    assert result.counts == {"due": 1, "finished": 1, "unfinished": 0, "unverified": 0}
    # Each payload counts its versions alone: neither may be read as the other.
    with pytest.raises(UnsupportedResultError, match="schema_version 1"):
        parse_result(json.dumps(revoked))
    with pytest.raises(UnsupportedResultError, match="schema_version 2"):
        parse_revoke_result(json.dumps(_first()))


@pytest.mark.parametrize("stdout", ["", '{"metadata": {"outcome": "succ', "[]", '{"results": []}'])
def test_anything_but_one_whole_document_is_no_result(stdout: str) -> None:
    with pytest.raises(NoResultError):
        parse_result(stdout)


def test_an_outcome_this_release_does_not_know_is_refused() -> None:
    """A new outcome must not be read as a failure that might be retried."""
    payload = _first()
    payload["metadata"]["outcome"] = "paused"
    with pytest.raises(UnsupportedResultError, match="paused"):
        parse_result(json.dumps(payload))


@pytest.mark.parametrize(
    ("outcome", "retryable", "wanted"),
    [
        ("busy", False, True),
        ("failed", True, True),
        ("failed", False, False),
        # Never, whatever the flag says: a person decides, or stel was stopped.
        ("needs_approval", True, False),
        ("interrupted", True, False),
        ("config_error", True, False),
    ],
)
def test_a_retry_is_wanted_only_where_the_contract_allows_one(
    outcome: str, retryable: bool, wanted: bool
) -> None:
    payload = recordings.load("recovery")["totals_raises"].changed()
    payload["metadata"]["outcome"] = outcome
    payload["metadata"]["error"]["retryable"] = retryable

    assert parse_result(json.dumps(payload)).wants_retry is wanted


def test_a_missing_retryable_flag_means_do_not_retry() -> None:
    payload = recordings.load("recovery")["totals_raises"].changed()
    del payload["metadata"]["error"]["retryable"]

    assert parse_result(json.dumps(payload)).wants_retry is False


def test_a_test_that_only_warns_does_not_fail_its_model() -> None:
    payload = _first()
    (test,) = payload["results"][0]["tests"]
    test.update(status="fail", severity="warn")

    row = parse_result(json.dumps(payload)).rows["notes"]

    assert row.passed
    assert row.tests is not None and not row.tests[0].failed


def test_a_row_keeps_counts_and_drops_the_text_of_errors() -> None:
    payload = _first()
    payload["results"][0]["errors"] = ["ValueError: the text of a document"]
    payload["results"][0]["warnings"] = {"empty_source": 2}
    payload["results"][0]["metrics"] = {"input_tokens": 12, "prompt": "the text of a prompt"}

    details = parse_result(json.dumps(payload)).rows["notes"].details

    assert details["failed_documents"] == 1
    assert details["warnings"] == 2
    assert details["input_tokens"] == 12
    assert details["relation"] == "db.main.notes"
    assert "text of" not in json.dumps(details)


def test_the_same_inputs_have_the_same_digest_in_any_order() -> None:
    payload = _first()
    payload["downstream"] = [
        {"name": "one", "type": "other", "ready": True, "inputs": {"a": "1", "b": "2"}},
        {"name": "two", "type": "other", "ready": True, "inputs": {"b": "2", "a": "1"}},
        {"name": "three", "type": "other", "ready": True, "inputs": {"a": "1", "b": None}},
    ]

    one, two, three = parse_result(json.dumps(payload)).downstream

    assert one.digest == two.digest != three.digest


def test_a_search_model_s_row_has_no_relation_and_still_parses() -> None:
    """The recipe this package replaces read `relation` of every row and
    crashed on a search model, whose `relation` and `dbt_source` are null."""
    payload = _first()
    payload["results"][0].update(relation=None, dbt_source=None)

    row = parse_result(json.dumps(payload)).rows["notes"]

    assert row.passed
    assert "relation" not in row.details
