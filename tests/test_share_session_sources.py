"""A session's sources are the whole session's, or they are not known
(issue #1115, ADR-0093).

Every gap refuses, and nothing overrides one. Each test here was watched to fail
with its rule taken out of `session_sources`.
"""
from __future__ import annotations

from typing import Any

import pytest

from stel.sharing.session_sources import SourcesNotRecorded, session_sources
from stel.transcripts.contract import TranscriptDocument
from tests.support_share_sessions import AGENT as _AGENT
from tests.support_share_sessions import NESTED as _NESTED
from tests.support_share_sessions import SESSION as _SESSION
from tests.support_share_sessions import call as _call
from tests.support_share_sessions import document as _document
from tests.support_share_sessions import exchange as _exchange
from tests.support_share_sessions import read as _read

_GROUP_ID, _OTHER_GROUP_ID, _UNKNOWN_ID, _PERSONAL_ID = "a" * 32, "b" * 32, "c" * 32, "d" * 32


def _sources(session: TranscriptDocument, *others: TranscriptDocument, also: Any = ()) -> Any:
    landed = {document.session_id: document for document in others}
    return session_sources(session, landed=landed.get, also=also)


def test_the_sources_are_every_group_or_unlabelled_id_of_every_exchange() -> None:
    session = _document(
        _SESSION,
        _exchange(
            0,
            calls=[
                _call([_GROUP_ID, _PERSONAL_ID, _UNKNOWN_ID], ["group", "personal", "unknown"])
            ],
            reads=[_read([_PERSONAL_ID], "personal")],
        ),
        _exchange(1, reads=[_read([_OTHER_GROUP_ID], "group"), _read(["e" * 32], "unknown")]),
    )
    found = _sources(session)
    # A personal id is not a source. One of unknown scope may be the group's.
    assert found.context_ids == (_GROUP_ID, _OTHER_GROUP_ID, _UNKNOWN_ID, "e" * 32)
    assert found.documents == 1


def test_a_session_that_read_nothing_has_no_sources_and_that_is_known() -> None:
    assert _sources(_document()).context_ids == ()


def test_what_a_subagent_read_joins_the_sessions_sources_however_deep() -> None:
    session = _document(involved_session_ids=[_AGENT])
    agent = _document(
        _AGENT,
        _exchange(0, reads=[_read([_GROUP_ID], "group")]),
        involved_session_ids=[_NESTED],
        session_group_id=_SESSION,
        parent_session_id=_SESSION,
    )
    nested = _document(
        _NESTED,
        _exchange(0, calls=[_call([_OTHER_GROUP_ID], ["group"])]),
        session_group_id=_SESSION,
        parent_session_id=_AGENT,
    )
    found = _sources(session, agent, nested)
    assert found.context_ids == (_GROUP_ID, _OTHER_GROUP_ID)
    assert found.documents == 3


def test_threads_that_name_each_other_are_read_once() -> None:
    session = _document(involved_session_ids=[_AGENT])
    agent = _document(_AGENT, involved_session_ids=[_SESSION], parent_session_id=_SESSION)
    assert _sources(session, agent).documents == 2


def test_a_document_found_by_other_means_joins_and_must_be_complete() -> None:
    stray = _document(
        _AGENT, _exchange(0, reads=[_read([_GROUP_ID], "group")]), parent_session_id=_SESSION
    )
    assert _sources(_document(), also=[stray]).context_ids == (_GROUP_ID,)
    gap = _document(_AGENT, _exchange(0, reads=None), parent_session_id=_SESSION)
    with pytest.raises(SourcesNotRecorded, match=r"v1\.2"):
        _sources(_document(), also=[gap])
    # What it started is followed too.
    parent = _document(_AGENT, involved_session_ids=[_NESTED], parent_session_id=_SESSION)
    with pytest.raises(SourcesNotRecorded, match="--include-subagents"):
        _sources(_document(), also=[parent])


def test_a_subagent_that_was_not_landed_refuses_the_share() -> None:
    with pytest.raises(SourcesNotRecorded, match="--include-subagents"):
        _sources(_document(involved_session_ids=[_AGENT]))


def test_a_nested_subagent_that_was_not_landed_refuses_the_share() -> None:
    session = _document(involved_session_ids=[_AGENT])
    agent = _document(_AGENT, involved_session_ids=[_NESTED], parent_session_id=_SESSION)
    with pytest.raises(SourcesNotRecorded, match="--include-subagents"):
        _sources(session, agent)


@pytest.mark.parametrize("where", ["session", "subagent"])
def test_a_document_that_cannot_say_what_it_started_refuses_the_share(where: str) -> None:
    """Null is "not recorded": an older document, or a launch that named no
    thread. It is never read as an empty list."""
    older: dict[str, Any] = {"schema_version": "transcript/v1.7", "involved_session_ids": None}
    if where == "session":
        session, others = _document(**older, automatic_review=None), []
    else:
        session = _document(involved_session_ids=[_AGENT])
        others = [_document(_AGENT, **older, automatic_review=None, parent_session_id=_SESSION)]
    with pytest.raises(SourcesNotRecorded, match=r"v1\.8"):
        _sources(session, *others)


@pytest.mark.parametrize("review", [True, None])
def test_codex_reviews_that_cannot_be_counted_refuse_the_share(review: bool | None) -> None:
    session = _document(harness="codex", session_group_id=_SESSION, automatic_review=review)
    with pytest.raises(SourcesNotRecorded, match="automatic approval reviewer"):
        _sources(session)


def test_an_exchange_older_than_recorded_reads_refuses_the_share() -> None:
    session = _document(_SESSION, _exchange(0), _exchange(1, reads=None))
    with pytest.raises(SourcesNotRecorded, match=r"v1\.2"):
        _sources(session)


@pytest.mark.parametrize("status", ["partial", "unreadable", "no_result", None])
def test_a_search_whose_ids_are_not_all_on_record_refuses_the_share(status: str | None) -> None:
    """Even one that looks harmless: `ids_status` exists to rule out "probably"."""
    scopes = None if status is None else ["personal"]
    session = _document(_SESSION, _exchange(0, calls=[_call([_PERSONAL_ID], scopes, status)]))
    with pytest.raises(SourcesNotRecorded, match="search"):
        _sources(session)


def test_a_search_with_no_scopes_refuses_the_share_whatever_its_status_says() -> None:
    session = _document(_SESSION, _exchange(0, calls=[_call([], None, "complete")]))
    with pytest.raises(SourcesNotRecorded, match="search"):
        _sources(session)


@pytest.mark.parametrize("status", ["partial", "unreadable", "no_result"])
def test_a_read_whose_ids_are_not_all_on_record_refuses_the_share(status: str) -> None:
    session = _document(_SESSION, _exchange(0, reads=[_read([], "personal", status)]))
    with pytest.raises(SourcesNotRecorded, match="read"):
        _sources(session)


def test_a_source_that_is_not_a_context_id_refuses_the_share() -> None:
    session = _document(_SESSION, _exchange(0, reads=[_read(["not-an-id"], "group")]))
    with pytest.raises(SourcesNotRecorded, match="not a context id") as refused:
        _sources(session)
    assert "not-an-id" not in str(refused.value)


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"parent_session_id": _SESSION}, id="a-subagent"),
        pytest.param({"session_group_id": _SESSION}, id="one-thread-of-a-session"),
    ],
)
def test_only_a_whole_session_can_be_shared(fields: dict[str, Any]) -> None:
    """A subagent's own reads leave out what its session read around it."""
    with pytest.raises(SourcesNotRecorded, match="Share the session it ran in"):
        _sources(_document(_AGENT, **fields))
