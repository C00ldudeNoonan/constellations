"""Every group context record a session used, or why that is not known
(issue #1115, ADR-0093).

A share of a session carries the sources of the whole session: every exchange,
and every subagent or thread the session involved. The set is either complete or
it is not built at all. `session_sources` raises `SourcesNotRecorded` for each
gap, and there is no argument that turns a gap into a shorter list: a caller
that passed on the ids it happened to find would turn "not known" into a clean
answer, and the audience check would trust it.

Pure: the caller reads the landed documents and hands them over.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ..transcripts.contract import TranscriptDocument, TranscriptExchange
from .session_facts import SessionFacts, session_facts

_CONTEXT_ID = re.compile(r"[0-9a-f]{32}")

_SYNC = "Run `stel transcripts sync` again and build the project"


class SourcesNotRecorded(Exception):
    """The session's sources cannot be known. The message says which gap, and
    what would close it. It never holds an id or text from a transcript."""


@dataclass(frozen=True)
class SessionSources:
    # Sorted, without repeats. Ids the transcript labelled `group`, and those
    # it could not label: the group refuses one it cannot resolve.
    context_ids: tuple[str, ...]
    # How many landed documents the ids were read from, the session's included.
    documents: int
    # Where the same documents say it worked, and what they say it ran.
    facts: SessionFacts


def session_sources(
    session: TranscriptDocument,
    *,
    landed: Callable[[str], TranscriptDocument | None],
    also: Iterable[TranscriptDocument],
) -> SessionSources:
    """The sources of `session` and of every document it involved.

    `landed` returns the landed document with a `session_id`, or None. `also`
    holds documents known to belong to the session by other means, such as a
    subagent's file found by its name: they join the union, and each has to be
    as complete as the rest.
    """
    if session.parent_session_id is not None or session.session_group_id not in (
        None,
        session.session_id,
    ):
        raise SourcesNotRecorded(
            "this is the document of a subagent or of one thread of a session. Share the "
            "session it ran in, which carries what all of its threads read"
        )
    documents = {session.session_id: session}
    pending = [session, *also]
    documents.update({document.session_id: document for document in also})
    while pending:
        document = pending.pop()
        for involved in _involved(document):
            if involved in documents:
                continue
            other = landed(involved)
            if other is None:
                raise SourcesNotRecorded(
                    "the session started a subagent or thread whose document is not landed, "
                    "so what it read is not on record. Run `stel transcripts sync "
                    "--include-subagents` and build the project"
                )
            documents[involved] = other
            pending.append(other)
    context_ids: set[str] = set()
    for document in documents.values():
        for exchange in document.exchanges:
            context_ids.update(_exchange_sources(exchange))
    if not all(_CONTEXT_ID.fullmatch(context_id) for context_id in context_ids):
        raise SourcesNotRecorded(
            "a landed transcript records a source whose id is not a context id, so the "
            "group could not look it up"
        )
    return SessionSources(
        context_ids=tuple(sorted(context_ids)),
        documents=len(documents),
        facts=session_facts(documents.values()),
    )


def _involved(document: TranscriptDocument) -> tuple[str, ...]:
    """The documents `document` says it involved, once it can say so."""
    if document.involved_session_ids is None:
        raise SourcesNotRecorded(
            "a landed transcript does not record which subagents or threads it started: it "
            "was converted before `transcript/v1.8`, or a launch in it names no thread. "
            f"{_SYNC}; a session whose transcript is gone cannot be shared as a session"
        )
    # None is "not recorded". True is Codex's reviewer, whose threads the
    # document cannot name, so they cannot be shown to be on record.
    if document.automatic_review is not False:
        raise SourcesNotRecorded(
            "Codex's automatic approval reviewer was on, or the transcript does not say. Its "
            "reviews run in threads the session does not name, so what they read cannot be "
            "shown to be on record"
        )
    return document.involved_session_ids


def _exchange_sources(exchange: TranscriptExchange) -> set[str]:
    if exchange.context_reads is None:
        raise SourcesNotRecorded(
            "a landed transcript was converted before `transcript/v1.2`, which could not "
            f"record what a session read. {_SYNC}"
        )
    found: set[str] = set()
    for call in exchange.context_calls:
        scopes = call.returned_context_scopes
        if call.ids_status != "complete" or scopes is None:
            raise SourcesNotRecorded(_incomplete("search"))
        found.update(
            context_id
            for context_id, scope in zip(call.returned_context_ids, scopes, strict=True)
            if scope != "personal"
        )
    for read in exchange.context_reads:
        if read.ids_status != "complete":
            raise SourcesNotRecorded(_incomplete("read"))
        if read.scope != "personal":
            found.update(read.returned_context_ids)
    return found


def _incomplete(what: str) -> str:
    return (
        f"the result of a {what} in this session could not be read in full, so the ids it "
        "returned are not all on record. Nothing can add them afterwards"
    )
