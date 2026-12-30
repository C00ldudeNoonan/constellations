"""Which repositories a session worked in and which workflows it ran, for the
rules that match on them (issue #1137, ADR-0107).

Read from every document of the session, its subagents' and other threads'
included, because what they did is in the session too. Each fact is a whole list
or it is not known: a list that is short would let a session past a `deny` that
names what is missing from it.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ..transcripts.contract import RepositoryStatus, TranscriptDocument

# More than a session plausibly has, and a bound on what a share file can carry.
MAX_FACTS = 1_000

_OLD = "a landed transcript was converted before `transcript/v1.3`, which does not record it"

_REPOSITORY_GAPS: dict[RepositoryStatus, str] = {
    "no_directory": "the transcript names no working directory",
    "missing_directory": "a working directory was gone when the transcript was converted",
    "not_a_repository": "a working directory is not in a git repository",
    "no_remote": "a repository it worked in has no remote",
    "several_remotes": "a repository it worked in has several remotes and none is `origin`",
    "unrecognized_remote": "a repository's remote is not a plain host and path",
    "unreadable": "a repository's git config could not be read",
    "several_repositories": (
        "its working directories are not all in one repository, and the transcript does not "
        "say which they are"
    ),
}


@dataclass(frozen=True)
class SessionFacts:
    # Sorted, without repeats. None when the list may not be whole, and then the
    # gap says why, without naming anything from the transcript.
    repositories: tuple[str, ...] | None
    repository_gap: str | None
    workflows: tuple[str, ...] | None
    workflow_gap: str | None


def unknown_facts(gap: str) -> SessionFacts:
    return SessionFacts(None, gap, None, gap)


def session_facts(documents: Iterable[TranscriptDocument]) -> SessionFacts:
    """The facts of one session, from all of its landed documents."""
    documents = tuple(documents)
    repositories, repository_gap = _whole(_repositories(document) for document in documents)
    workflows, workflow_gap = _whole(_workflows(document) for document in documents)
    return SessionFacts(repositories, repository_gap, workflows, workflow_gap)


def _whole(
    parts: Iterable[tuple[str, ...] | str],
) -> tuple[tuple[str, ...] | None, str | None]:
    """Every document's values together, or the first reason there is a gap."""
    values: set[str] = set()
    for part in parts:
        if isinstance(part, str):
            return None, part
        values.update(part)
    if len(values) > MAX_FACTS:
        return None, f"there are more than {MAX_FACTS:,}"
    return tuple(sorted(values)), None


def _repositories(document: TranscriptDocument) -> tuple[str, ...] | str:
    if document.repository is None:
        return _OLD
    if document.repository.identity is None:
        return _REPOSITORY_GAPS[document.repository.status]
    return (document.repository.identity,)


def _workflows(document: TranscriptDocument) -> tuple[str, ...] | str:
    if document.workflows is None:
        return f"{_OLD}, or its harness does not show it"
    names = [workflow.name for workflow in document.workflows]
    if None in names:
        return "the session ran a workflow whose name is not a plain identifier"
    # A person's `/Release` and `/release` are one command to a rule.
    return tuple(name.lower() for name in names if name is not None)
