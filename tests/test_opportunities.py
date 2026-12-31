"""Proposals from searches that found nothing (issue #1129, ADR-0105).

Every log here is made up. The rules under test are about what a report may
show: a question too few people share is left out without a trace, one person's
signals are marked personal, and an unclear answer is never read as an empty one.
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml
from click.testing import CliRunner, Result
from pydantic import ValidationError

from stel.adapters import create_adapter, parse_warehouse_config
from stel.append_log import QUERY_LOG_SCHEMA, query_fingerprint
from stel.cli import cli
from stel.cli_services.opportunities import LATER_COLUMNS, REQUIRED_COLUMNS, TEXT_COLUMN
from stel.opportunities import (
    DO_NOTHING,
    MAX_PROPOSALS,
    Evidence,
    LoggedSearch,
    OpportunityReport,
    Option,
    Proposal,
    Review,
    Window,
    build_report,
    parse_log_row,
)

TODAY = datetime.now(UTC).date()
SECRET = "Is Project Heron being cancelled?"


def _row(
    question: str = SECRET, person: str | None = "ana", *, ago: int = 1, **overrides: Any
) -> dict[str, Any]:
    """One served search that found nothing, unless overridden."""
    row: dict[str, Any] = dict.fromkeys(QUERY_LOG_SCHEMA)
    row |= {
        "logged_at": f"{TODAY - timedelta(days=ago)}T12:00:00.000001+00:00",
        "tool": "search_context",
        "principal_id": person,
        "model_name": "context_search",
        "mode": "text",
        "query_fingerprint": query_fingerprint(question),
        "query_text": question,
        "result_count": 0,
        "zero_results": True,
        "returned_chunk_ids": [],
    }
    return row | overrides


def _answered(question: str = SECRET, person: str = "ana", **overrides: Any) -> dict[str, Any]:
    return _row(question, person, **({"result_count": 2, "zero_results": False} | overrides))


def _report(rows: list[dict[str, Any]], *, personal: bool = False) -> OpportunityReport:
    searches = [search for row in rows if (search := parse_log_row(row)) is not None]
    return build_report(
        searches,
        window=Window(since=TODAY - timedelta(days=29), until=TODAY),
        created_on=TODAY,
        relation="stel_mcp_query_log",
        personal=personal,
        min_people=3,
        notes=(),
    )


# ─── the floor ──────────────────────────────────────────────────────────────


def test_a_question_three_people_share_is_proposed_with_its_evidence() -> None:
    rows = [_row(person=who, ago=day) for day, who in enumerate(("ana", "bo", "cy", "cy"))]
    report = _report([*rows, _answered(person="di")])

    assert report.visibility == "group"
    (proposal,) = report.proposals
    (evidence,) = proposal.evidence
    assert evidence.query_fingerprint == query_fingerprint(SECRET)
    assert (evidence.people, evidence.distinct_queries) == (3, 1)
    assert (evidence.empty_searches, evidence.clear_searches, evidence.days) == (4, 5, 4)
    assert evidence.last_empty == TODAY
    assert {option.id for option in proposal.options} > {DO_NOTHING}
    assert len(proposal.explanations) >= 2
    assert proposal.review.due == TODAY + timedelta(days=30)
    # A question that drops under the floor vanishes from a group report, which
    # must not read as fixed at the review date.
    assert "too few people" in proposal.review.measure


def test_a_question_below_the_floor_leaves_no_trace() -> None:
    """The report must be the same whether two people's searches came back
    empty or were answered: a count, a note or an id would say one exists."""
    others = [_answered("what is in stock", who) for who in ("ana", "bo", "cy", "di")]
    withheld = _report([*others, _row(person="ana"), _row(person="bo")])
    nothing = _report([*others, _answered(person="ana"), _answered(person="bo")])

    assert withheld == nothing
    assert withheld.proposals == ()
    assert "for 3 or more people" in withheld.summary


def test_a_withheld_question_does_not_show_beside_a_listed_one() -> None:
    listed = [_row("where are the invoices", who) for who in ("ana", "bo", "cy")]
    hidden = _report([*listed, _row(person="ana"), _row(person="bo")])
    answered = _report([*listed, _answered(person="ana"), _answered(person="bo")])

    assert hidden == answered
    assert len(hidden.proposals) == 1


def test_a_group_report_does_not_say_that_a_search_was_unclear() -> None:
    """Whether one person's search failed is theirs, like whether it was empty."""
    others = [_answered("what is in stock", who) for who in ("ana", "bo", "cy")]
    failed = _report([*others, _row(person="ana", error_code="timeout")])
    assert failed == _report([*others, _answered(person="ana")])


def test_one_person_asking_often_is_still_one_person() -> None:
    """Spellings of one identity are one person, so they cannot reach the floor."""
    rows = [_row(person=who) for who in ("ana@x.test", "Ana@x.test", " ANA@x.test ", "bo", "di")]
    assert _report(rows[:4]).proposals == ()
    assert _report(rows).proposals[0].evidence[0].people == 3


def test_a_group_with_too_few_searchers_does_not_say_how_many() -> None:
    one, two = (
        _report([_answered(person=who) for who in people]) for people in (["ana"], ["ana", "bo"])
    )
    assert one == two == _report([])
    assert (one.people, one.searches) == (None, None)
    assert "Fewer than 3 people searched" in one.summary


def test_a_search_that_names_nobody_counts_toward_nobody() -> None:
    rows = [_row(person=who) for who in ("ana", "bo", None, "", " ")]
    report = _report(rows)
    assert report.proposals == ()
    assert report.notes == ("Searches that name nobody were left out.",)
    assert _report([_row(person=None)], personal=True).proposals == ()


# ─── one person's own signals ───────────────────────────────────────────────


def test_one_persons_signals_show_only_as_personal() -> None:
    rows = [_row(), _row(ago=2)]
    assert _report(rows).proposals == ()

    report = _report(rows, personal=True)
    assert report.visibility == "personal"
    assert report.proposals[0].evidence[0].people == 1


def test_a_personal_report_refuses_a_second_person() -> None:
    with pytest.raises(ValidationError, match="one person's signals"):
        _report([_row(person="ana"), _row("something else", person="bo")], personal=True)


# ─── what counts as finding nothing ─────────────────────────────────────────


@pytest.mark.parametrize(
    ("overrides", "outcome"),
    [
        ({}, "empty"),
        ({"tool": None}, "empty"),  # written before the column existed
        ({"group_result_count": 0}, "empty"),
        ({"group_result_count": 4}, "answered"),
        ({"result_count": 2, "zero_results": False}, "answered"),
        ({"error_code": "TIMEOUT", "zero_results": None, "result_count": None}, "unclear"),
        ({"error_code": "TIMEOUT"}, "unclear"),
        ({"served_degraded": True}, "unclear"),
        ({"group_error_code": "TIMEOUT"}, "unclear"),
        ({"zero_results": None}, "unclear"),
        ({"result_count": None}, "unclear"),
        ({"result_count": 3}, "unclear"),
    ],
)
def test_only_a_healthy_served_empty_answer_is_a_signal(
    overrides: dict[str, Any], outcome: str
) -> None:
    search = parse_log_row(_row(**overrides))
    assert search is not None
    assert search.outcome == outcome


@pytest.mark.parametrize("overrides", [{"tool": "get_document"}, {"scope": "group"}])
def test_a_row_that_is_not_a_search_of_this_index_is_skipped(overrides: dict[str, Any]) -> None:
    assert parse_log_row(_row(**overrides)) is None


def test_an_unclear_search_is_neither_a_signal_nor_a_chance_for_one() -> None:
    rows = [_row(), _row(error_code="TIMEOUT"), _row(served_degraded=True)]
    evidence = _report(rows, personal=True).proposals[0].evidence[0]
    assert (evidence.empty_searches, evidence.clear_searches) == (1, 1)

    only_unclear = _report(rows[1:], personal=True)
    assert only_unclear.proposals == ()
    assert "left out" in only_unclear.notes[0]


# ─── ranking ────────────────────────────────────────────────────────────────


def test_the_order_is_people_then_days_then_searches_and_never_the_input_order() -> None:
    shared = [_row("shared", who, ago=9) for who in ("ana", "bo", "cy", "di")]
    recurring = [_row("recurring", who, ago=day) for day, who in enumerate(("ana", "bo", "cy"), 5)]
    # An agent retrying: many searches on one day are one need.
    retried = [_row("retried", who) for who in ("ana", "bo", "cy") for _ in range(20)]
    once = [_row("once", who) for who in ("ana", "bo", "cy")]
    rows = [*once, *retried, *recurring, *shared]

    report = _report(rows)
    assert [each.question for each in report.proposals] == [
        "shared",
        "recurring",
        "retried",
        "once",
    ]
    assert _report(rows[::-1]) == report


def test_a_long_list_is_cut_and_says_so() -> None:
    rows = [_row(f"question {n}") for n in range(MAX_PROPOSALS + 2)]
    report = _report(rows, personal=True)
    assert len(report.proposals) == MAX_PROPOSALS
    assert report.not_listed == 2


@pytest.mark.parametrize(
    ("overrides", "kind"),
    [
        ({"mode": "text"}, "new_source"),
        ({"mode": "text", "filters": '[{"field": "team"}]'}, "processing"),
        ({"mode": "hybrid"}, "processing"),
    ],
)
def test_the_kind_follows_how_the_search_was_made(overrides: dict[str, Any], kind: str) -> None:
    assert _report([_row(**overrides)], personal=True).proposals[0].kind == kind


# ─── the contract ───────────────────────────────────────────────────────────


def _proposal(**overrides: Any) -> Proposal:
    fields = _report([_row()], personal=True).proposals[0].model_dump() | overrides
    return Proposal.model_validate(fields)


def test_a_proposal_without_evidence_is_refused() -> None:
    assert _proposal().evidence
    with pytest.raises(ValidationError, match="must cite evidence"):
        _proposal(evidence=())


def test_a_proposal_that_offers_only_one_choice_is_refused() -> None:
    change = Option(id="add-source", change="Add one.")
    nothing = Option(id=DO_NOTHING, change="Nothing.")
    for options in ((change,), (nothing,), (nothing, nothing)):
        with pytest.raises(ValidationError, match="do-nothing"):
            _proposal(options=[option.model_dump() for option in options])


def test_evidence_that_does_not_add_up_is_refused() -> None:
    good = _proposal().evidence[0].model_dump()
    for bad in ({"empty_searches": 0}, {"clear_searches": 0}, {"people": 2}):
        with pytest.raises(ValidationError):
            Evidence.model_validate(good | bad)


def test_a_group_report_below_the_floor_is_refused_however_it_was_built() -> None:
    fields = _report([_row()], personal=True).model_dump()
    group = {"visibility": "group", "min_people": 3, "people": None, "searches": None}
    with pytest.raises(ValidationError, match="fewer than min_people"):
        OpportunityReport.model_validate(fields | group)
    with pytest.raises(ValidationError, match="at least 3"):
        OpportunityReport.model_validate(fields | group | {"min_people": 1})


def test_a_review_date_must_come_after_the_report() -> None:
    fields = _report([_row()], personal=True).model_dump()
    fields["proposals"][0]["review"]["due"] = TODAY
    with pytest.raises(ValidationError, match="review date"):
        OpportunityReport.model_validate(fields)


def test_neither_people_nor_text_appear_in_a_repr_or_an_error() -> None:
    search = parse_log_row(_row(person="ana@x.test"))
    assert isinstance(search, LoggedSearch)
    assert "ana" not in repr(search)
    assert "Heron" not in repr(search)
    with pytest.raises(ValidationError) as refused:
        _proposal(question={"text": SECRET})
    assert "Heron" not in str(refused.value)
    assert Review.model_config["hide_input_in_errors"]


def test_the_columns_read_are_ones_the_log_declares() -> None:
    """`test_mcp_server.py` feeds a row the service wrote through the parser."""
    assert {*REQUIRED_COLUMNS, *LATER_COLUMNS, TEXT_COLUMN} <= set(QUERY_LOG_SCHEMA)


# ─── the command ────────────────────────────────────────────────────────────


def _project(
    tmp_path: Path, rows: list[dict[str, Any]] | None, *, personal: bool = False, log: str = ""
) -> Path:
    project = tmp_path / "project"
    (project / "sources").mkdir(parents=True)
    (project / "models").mkdir()
    (project / "stel_project.yml").write_text(
        f"name: demo\nprofile: demo\npersonal: {str(personal).lower()}\n", encoding="utf-8"
    )
    (project / "profiles.yml").write_text(
        "demo:\n  target: dev\n  outputs:\n    dev:\n"
        "      warehouse: {type: duckdb, path: ./log.duckdb}\n"
        + (log or "      mcp_query_log: {enabled: true, capture_query_text: true}\n"),
        encoding="utf-8",
    )
    if rows is not None:
        with create_adapter(
            parse_warehouse_config({"type": "duckdb", "path": str(project / "log.duckdb")})
        ) as adapter:
            adapter.append_rows(
                "stel_mcp_query_log", pl.DataFrame(rows, schema=QUERY_LOG_SCHEMA)
            )
    return project


def _run(project: Path, *args: str) -> Result:
    return CliRunner().invoke(
        cli,
        ["suggest", "opportunities", "--project-dir", str(project),
         "--profiles-dir", str(project), *args],
    )


def _shared(question: str = SECRET, **overrides: Any) -> list[dict[str, Any]]:
    return [_row(question, who, **overrides) for who in ("ana", "bo", "cy")]


def test_the_command_prints_a_group_report_without_text_or_names(tmp_path: Path) -> None:
    rows = [_row(person=f"{who}@x.test") for who in ("ana", "bo", "cy")]
    result = _run(_project(tmp_path, [*rows, _row("a private worry", "di@x.test")]))

    assert result.exit_code == 0, result.output
    report = yaml.safe_load(result.stdout)
    assert report["version"] == "opportunity_report/v1"
    assert report["visibility"] == "group"
    assert report["people"] == 4
    assert [each["question"] for each in report["proposals"]] == [None]
    assert "# GROUP:" in result.stdout
    for private in ("heron", "worry", query_fingerprint("a private worry")[:12], "x.test"):
        assert private not in result.output.lower()


def test_text_goes_to_the_file_and_nowhere_else(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    project = _project(tmp_path, [*_shared(), _row("a private worry", "di")])
    with caplog.at_level(logging.DEBUG):
        result = _run(project, "--include-query-text", "--output", "found/december.yml")

    assert result.exit_code == 0, result.output
    written = (project / "found" / "december.yml").read_text(encoding="utf-8")
    assert yaml.safe_load(written)["proposals"][0]["question"] == SECRET.casefold()
    assert "worry" not in written
    assert "heron" not in (result.output + caplog.text).lower()
    assert "Wrote 1 proposal(s)" in result.output


def test_text_is_never_printed(tmp_path: Path) -> None:
    result = _run(_project(tmp_path, _shared()), "--include-query-text")
    assert result.exit_code == 2
    assert "needs --output" in result.output
    assert "heron" not in result.output.lower()


def test_text_the_log_never_held_is_reported_as_missing(tmp_path: Path) -> None:
    project = _project(tmp_path, _shared(query_text=None))
    result = _run(project, "--include-query-text", "--output", "found.yml")
    assert result.exit_code == 0, result.output
    assert "Some questions have no text" in result.output


def test_a_personal_project_reports_its_own_signals_as_personal(tmp_path: Path) -> None:
    result = _run(_project(tmp_path, [_row()], personal=True))
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(result.stdout)["visibility"] == "personal"
    assert "# PERSONAL:" in result.stdout


def test_one_person_must_say_they_are_alone_in_a_shared_project(tmp_path: Path) -> None:
    """A shared project one person has used so far is not a personal one."""
    project = _project(tmp_path, [_row()])
    assert yaml.safe_load(_run(project).stdout)["proposals"] == []
    alone = yaml.safe_load(_run(project, "--personal").stdout)
    assert (alone["visibility"], len(alone["proposals"])) == ("personal", 1)


@pytest.mark.parametrize("declared", [True, False])
def test_personal_is_ignored_when_the_log_ever_named_someone_else(
    tmp_path: Path, declared: bool
) -> None:
    """The other person's search is outside the window, and still counts."""
    rows = [_row(), _answered("old", "bo", ago=200)]
    result = _run(
        _project(tmp_path, rows, personal=declared), *([] if declared else ["--personal"])
    )
    assert result.exit_code == 0, result.output
    report = yaml.safe_load(result.stdout)
    assert report["visibility"] == "group"
    assert report["proposals"] == []
    assert "names more than one person" in report["notes"][0]


def test_a_period_with_no_signal_says_so(tmp_path: Path) -> None:
    project = _project(tmp_path, [_answered(), _row(ago=100)], personal=True)
    result = _run(project)
    assert result.exit_code == 0, result.output
    report = yaml.safe_load(result.stdout)
    assert report["proposals"] == []
    assert report["summary"].startswith("No signal from ")
    assert report["searches"] == 1

    empty = _run(project, "--since", str(TODAY - timedelta(days=60)),
                 "--until", str(TODAY - timedelta(days=50)))
    assert "no searches were logged" in yaml.safe_load(empty.stdout)["summary"]


def test_the_window_includes_both_of_its_days(tmp_path: Path) -> None:
    rows = [_row(f"day {ago}", ago=ago) for ago in (4, 5, 6, 7, 8)]
    project = _project(tmp_path, rows, personal=True)
    result = _run(project, "--since", str(TODAY - timedelta(days=7)),
                  "--until", str(TODAY - timedelta(days=5)))
    proposals = yaml.safe_load(result.stdout)["proposals"]
    days = {each["evidence"][0]["last_empty"] for each in proposals}
    assert days == {str(TODAY - timedelta(days=ago)) for ago in (5, 6, 7)}


def test_a_window_that_cannot_be_read_is_refused(tmp_path: Path) -> None:
    project = _project(tmp_path, [_row()])
    late = _run(project, "--until", str(TODAY + timedelta(days=1)))
    backwards = _run(project, "--since", str(TODAY), "--until", str(date(2020, 1, 1)))
    assert (late.exit_code, backwards.exit_code) == (2, 2)
    assert "in the future" in late.output
    assert "is after --until" in backwards.output


def test_the_floor_can_be_raised_and_never_lowered(tmp_path: Path) -> None:
    project = _project(tmp_path, _shared())
    assert yaml.safe_load(_run(project, "--min-people", "4").stdout)["proposals"] == []
    assert _run(project, "--min-people", "2").exit_code == 2


def test_a_reviewed_file_is_not_overwritten_unless_told_to(tmp_path: Path) -> None:
    project = _project(tmp_path, _shared())
    reviewed = project / "found.yml"
    reviewed.write_text("decision: add-source\n", encoding="utf-8")

    refused = _run(project, "--output", "found.yml")
    assert refused.exit_code == 2
    assert "already exists" in refused.output
    assert reviewed.read_text(encoding="utf-8") == "decision: add-source\n"

    assert _run(project, "--output", "found.yml", "--force").exit_code == 0
    assert "opportunity_report/v1" in reviewed.read_text(encoding="utf-8")
    assert _run(project, "--output", "../outside.yml").exit_code == 2
    assert not (tmp_path / "outside.yml").exists()


def test_a_log_that_was_never_kept_is_an_error_and_not_a_quiet_period(tmp_path: Path) -> None:
    unwritten = _run(_project(tmp_path / "a", None))
    assert unwritten.exit_code == 2
    assert "does not exist" in unwritten.output

    unset = _run(_project(tmp_path / "b", None, log="\n"))
    assert unset.exit_code == 2
    assert "has no `mcp_query_log`" in unset.output

    off = _run(_project(tmp_path / "c", [_row()], log="      mcp_query_log: {enabled: false}\n"))
    assert "turned off" in yaml.safe_load(off.stdout)["notes"][0]


def test_a_log_from_an_older_release_is_still_read(tmp_path: Path) -> None:
    project = _project(tmp_path, None, personal=True)
    old = pl.DataFrame([_row()], schema=QUERY_LOG_SCHEMA).select(REQUIRED_COLUMNS)
    with create_adapter(
        parse_warehouse_config({"type": "duckdb", "path": str(project / "log.duckdb")})
    ) as adapter:
        adapter.append_rows("stel_mcp_query_log", old)
    assert len(yaml.safe_load(_run(project).stdout)["proposals"]) == 1
