"""Proposals from searches that found nothing (issue #1129, ADR-0105).

A question the index could not answer is the cheapest sign that a source or a
processing step is missing. The MCP query log already records it, so this
module turns those rows into a ranked file a person reviews. It calls no model,
changes nothing and files nothing.

**What a reader of the file may learn** is the hard part, because a search
belongs to whoever typed it:

- In a *group* report a question appears only when enough different people had
  it come back empty. Anything below that is left out, and nothing in the report
  depends on whether there was any: no "3 withheld", no total of empty searches.
- In a *personal* report the signals are the one person's own, and it says so.
- Query text is carried only when the caller asks for it, and no message or
  exception here quotes it.

**What counts as "found nothing"** is a search that was served, by a healthy
index, and returned no rows. A refusal, a degraded index or a contradictory row
is *unclear*: neither a signal nor a time the signal could have appeared.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

REPORT_VERSION = "opportunity_report/v1"

# The fewest different people whose shared signal a group report may show. A
# caller can ask for more and never for fewer: at two, each of the two knows
# who the other is.
DEFAULT_MIN_PEOPLE = 3

DEFAULT_WINDOW_DAYS = 30
REVIEW_AFTER_DAYS = 30

# One reader has to get through the list. The report says how many it left off.
MAX_PROPOSALS = 20
MAX_QUESTION_CHARS = 300

DO_NOTHING = "do-nothing"

Outcome = Literal["empty", "answered", "unclear"]
Kind = Literal["new_source", "processing"]


# ─── what the log says ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class LoggedSearch:
    """One `search_context` call against this project's own index."""

    day: date
    # Never written to a report: people are counted, not named.
    person: str | None = field(repr=False)
    model: str | None
    fingerprint: str | None
    outcome: Outcome
    keyword_only: bool
    filtered: bool
    text: str | None = field(repr=False)


def normalize_person(principal_id: object) -> str | None:
    """The identity to count, or None when the row names nobody.

    Folded on case, because two spellings of one address counted as two people
    would show a signal the floor exists to hold back.
    """
    if principal_id is None:
        return None
    return str(principal_id).strip().casefold() or None


def _outcome(row: Mapping[str, Any]) -> Outcome:
    if row.get("error_code") is not None or row.get("served_degraded") is True:
        # A degraded index answers "nothing matched" exactly as a healthy one
        # does (issue #617), so its empty answers say nothing about coverage.
        return "unclear"
    empty, count = row.get("zero_results"), row.get("result_count")
    if empty is False and count:
        return "answered"
    if empty is not True or count != 0:
        return "unclear"
    if row.get("group_error_code") is not None:
        return "unclear"
    # A merged search the group answered is a question that got an answer.
    return "answered" if row.get("group_result_count") else "empty"


def parse_log_row(row: Mapping[str, Any]) -> LoggedSearch | None:
    """One query-log row, or None when it is not a search of this index.

    A null `tool` is a search: the column arrived after the log did, and until
    then only searches were logged. A `scope: group` row is the group's
    retrieval, not this index's.
    """
    if row.get("tool") not in (None, "search_context") or row.get("scope") == "group":
        return None
    return LoggedSearch(
        day=datetime.fromisoformat(str(row["logged_at"])).date(),
        person=normalize_person(row.get("principal_id")),
        model=row.get("model_name"),
        fingerprint=row.get("query_fingerprint"),
        outcome=_outcome(row),
        keyword_only=row.get("mode") == "text",
        filtered=row.get("filters") is not None,
        text=row.get("query_text"),
    )


# ─── the report ─────────────────────────────────────────────────────────────


class _Strict(BaseModel):
    # Input is hidden because a report can hold text someone typed.
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class Window(_Strict):
    since: date
    until: date  # inclusive

    @model_validator(mode="after")
    def _in_order(self) -> Self:
        if self.since > self.until:
            raise ValueError("the window must not end before it starts")
        return self


class Evidence(_Strict):
    """Counts, and what to look up in the log to count them again."""

    relation: str = Field(min_length=1)
    model: str = Field(min_length=1)
    query_fingerprint: str = Field(min_length=1)
    people: int = Field(ge=1)
    distinct_queries: int = Field(ge=1)
    empty_searches: int = Field(ge=1)
    # Exposure (ADR-0098): how often it could have come back empty.
    clear_searches: int = Field(ge=1)
    days: int = Field(ge=1)
    last_empty: date

    @model_validator(mode="after")
    def _counts_agree(self) -> Self:
        if self.clear_searches < self.empty_searches:
            raise ValueError("clear_searches must include every empty search")
        if max(self.people, self.days, self.distinct_queries) > self.empty_searches:
            raise ValueError("people, days and queries cannot outnumber the searches")
        return self


class Option(_Strict):
    id: str = Field(min_length=1)
    change: str = Field(min_length=1)


class Review(_Strict):
    due: date
    measure: str = Field(min_length=1)
    gone_if: str = Field(min_length=1)
    cannot_tell_if: str = Field(min_length=1)


class Proposal(_Strict):
    id: str = Field(min_length=1)
    kind: Kind
    proposal: str = Field(min_length=1)
    question: str | None
    evidence: tuple[Evidence, ...]
    explanations: tuple[str, ...] = Field(min_length=2)
    options: tuple[Option, ...]
    review: Review
    # For the reviewer. stel never fills them in.
    decision: str | None = None
    useful: bool | None = None

    @model_validator(mode="after")
    def _can_be_reviewed(self) -> Self:
        if not self.evidence:
            raise ValueError("a proposal must cite evidence")
        ids = [option.id for option in self.options]
        if DO_NOTHING not in ids or len(set(ids)) < 2:
            raise ValueError("a proposal must offer a change and do-nothing")
        return self


class OpportunityReport(_Strict):
    version: Literal["opportunity_report/v1"] = REPORT_VERSION
    created_on: date
    window: Window
    signal: Literal["zero_result_search"] = "zero_result_search"
    visibility: Literal["personal", "group"]
    min_people: int | None
    # Everyone who searched and every search they made, whatever came back.
    # Null in a group report when fewer than `min_people` searched.
    people: int | None
    searches: int | None
    summary: str
    notes: tuple[str, ...]
    not_listed: int = Field(ge=0)
    proposals: tuple[Proposal, ...]

    @model_validator(mode="after")
    def _respects_the_floor(self) -> Self:
        """Refuse a report that would show too few people, however it was built."""
        if any(each.review.due <= self.created_on for each in self.proposals):
            raise ValueError("a review date must be after the report's date")
        cited = [item.people for each in self.proposals for item in each.evidence]
        if self.visibility == "personal":
            if any(count != 1 for count in cited) or (self.people or 0) > 1:
                raise ValueError("a personal report holds one person's signals")
            return self
        if self.min_people is None or self.min_people < DEFAULT_MIN_PEOPLE:
            raise ValueError(f"min_people must be at least {DEFAULT_MIN_PEOPLE}")
        shown = [*cited, *([] if self.people is None else [self.people])]
        if any(count < self.min_people for count in shown):
            raise ValueError("a group report must not show fewer than min_people")
        return self


# ─── building it ────────────────────────────────────────────────────────────

_EXPLANATIONS: dict[Kind, tuple[str, ...]] = {
    "new_source": (
        "Nothing in the index covers this question.",
        "The answer is there in other words: at least one of these searches "
        "matched words, not meaning.",
        "The answer is there, and the people asking are not allowed to see it.",
    ),
    "processing": (
        "The search was narrowed too far, by a filter or by an entity scope (the "
        "log does not record a scope).",
        "The index was empty or incomplete when it was asked.",
        "The answer is there, and the people asking are not allowed to see it.",
        "Nothing in the index covers this question.",
    ),
}


def _options(kind: Kind, model: str) -> tuple[Option, ...]:
    source = Option(id="add-source", change=f"Add a source to '{model}' that answers it.")
    look = Option(
        id="fix-processing",
        change=f"Correct the filters, chunks or grants behind '{model}'.",
    )
    nothing = Option(
        id=DO_NOTHING, change="Nothing. The question may be out of scope or already answered."
    )
    return (source, look, nothing) if kind == "new_source" else (look, source, nothing)


def _kind(empty: list[LoggedSearch]) -> Kind:
    """A starting point for the reviewer, from how the searches were made.

    A search by meaning ranks whatever it can read and has no cut-off, so an
    empty answer points at what it was allowed to read. A keyword search with
    no filter is empty when the words are not there.
    """
    if any(search.keyword_only and not search.filtered for search in empty):
        return "new_source"
    return "processing"


def _proposal_text(kind: Kind, model: str) -> str:
    if kind == "new_source":
        return (
            f"Check whether a source is missing from '{model}': the words of this "
            "question match nothing in it."
        )
    return (
        f"Check how '{model}' is filtered, filled and granted before adding a "
        "source: these searches were filtered or went by meaning, so an empty "
        "answer may not mean that a source is missing."
    )


def _review(created_on: date, evidence: Evidence, *, group: bool) -> Review:
    due = created_on + timedelta(days=REVIEW_AFTER_DAYS)
    absent = (
        " A later group report that does not list it only says that too few "
        "people had it, so count in the log."
        if group
        else ""
    )
    return Review(
        due=due,
        measure=(
            f"Searches for this query_fingerprint on '{evidence.model}' from "
            f"{created_on + timedelta(days=1)} to {due}, and how many came back empty."
            + absent
        ),
        gone_if="None came back empty.",
        cannot_tell_if=(
            f"It was searched fewer than {evidence.clear_searches} times: nobody "
            "asking again is not a fix."
        ),
    )


def _question(empty: list[LoggedSearch]) -> str | None:
    """The question's text, in the form the fingerprint was taken from.

    Every spelling behind one fingerprint folds to the same string, so this
    shows none of the people's own typing.
    """
    for search in empty:
        if search.text:
            text = " ".join(search.text.split()).casefold()
            if len(text) <= MAX_QUESTION_CHARS:
                return text
            return text[: MAX_QUESTION_CHARS - 3] + "..."
    return None


def _propose(
    model: str,
    fingerprint: str,
    asked: list[LoggedSearch],
    *,
    relation: str,
    created_on: date,
    floor: int,
) -> Proposal | None:
    empty = [search for search in asked if search.outcome == "empty"]
    people = {search.person for search in empty}
    if not empty or len(people) < floor:
        return None
    evidence = Evidence(
        relation=relation,
        model=model,
        query_fingerprint=fingerprint,
        people=len(people),
        distinct_queries=1,
        empty_searches=len(empty),
        clear_searches=len(asked),
        days=len({search.day for search in empty}),
        last_empty=max(search.day for search in empty),
    )
    kind = _kind(empty)
    return Proposal(
        id=f"{model}-{fingerprint[:12]}",
        kind=kind,
        proposal=_proposal_text(kind, model),
        question=_question(empty),
        evidence=(evidence,),
        explanations=_EXPLANATIONS[kind],
        options=_options(kind, model),
        review=_review(created_on, evidence, group=floor > 1),
    )


def _rank(proposal: Proposal) -> tuple[int, int, int, int, str]:
    """More people, then more days, then more searches, then the most recent.

    Days come before searches because an agent retrying one question makes many
    searches in a minute, and that is one need rather than many. The id settles
    a tie, so the same log always gives the same order.
    """
    item = proposal.evidence[0]
    return (
        -item.people,
        -item.days,
        -item.empty_searches,
        -item.last_empty.toordinal(),
        proposal.id,
    )


def _summary(
    visibility: str, window: Window, *, found: int, searches: int, people: int, floor: int
) -> str:
    period = f"from {window.since} to {window.until}"
    if visibility == "group" and people < floor:
        return f"Fewer than {floor} people searched {period}, so there is nothing to show."
    if found:
        return f"{found} question(s) came back empty {period}."
    if visibility == "group":
        return (
            f"No signal {period}: no question came back empty for {floor} or more "
            "people. This report never says whether one did for fewer."
        )
    if not searches:
        return f"No signal {period}: no searches were logged."
    return f"No signal {period}: no search is known to have come back empty."


def build_report(
    searches: Iterable[LoggedSearch],
    *,
    window: Window,
    created_on: date,
    relation: str,
    personal: bool,
    min_people: int,
    notes: tuple[str, ...],
) -> OpportunityReport:
    """Turn a window of searches into ranked proposals.

    `personal` is the caller's word that one person uses this project; the
    report model refuses it when the searches name more than one.
    """
    logged = list(searches)
    named = [search for search in logged if search.person is not None]
    people = len({search.person for search in named})
    floor = 1 if personal else min_people

    asked: dict[tuple[str, str], list[LoggedSearch]] = defaultdict(list)
    for search in named:
        if search.outcome != "unclear" and search.model and search.fingerprint:
            asked[search.model, search.fingerprint].append(search)
    candidates = (
        _propose(
            model, fingerprint, group, relation=relation, created_on=created_on, floor=floor
        )
        for (model, fingerprint), group in asked.items()
    )
    proposals = sorted((each for each in candidates if each is not None), key=_rank)

    if len(named) < len(logged):
        notes = (*notes, "Searches that name nobody were left out.")
    if personal and any(search.outcome == "unclear" for search in named):
        # Personal only: in a group this would depend on what came back.
        notes = (
            *notes,
            "Searches that failed, or that a degraded index answered, were left out: "
            "the log cannot tell whether they would have found something.",
        )
    visibility = "personal" if personal else "group"
    countable = personal or people >= floor
    return OpportunityReport(
        created_on=created_on,
        window=window,
        visibility=visibility,
        min_people=None if personal else min_people,
        people=people if countable else None,
        searches=len(named) if countable else None,
        summary=_summary(
            visibility,
            window,
            found=len(proposals),
            searches=len(named),
            people=people,
            floor=floor,
        ),
        notes=notes,
        not_listed=max(len(proposals) - MAX_PROPOSALS, 0),
        proposals=tuple(proposals[:MAX_PROPOSALS]),
    )
