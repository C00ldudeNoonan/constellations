"""The files a share travels in: `share_submission/v1` to `v4`, and
`share_withdrawal/v1` or `v2` (issue #1064, ADR-0087, ADR-0095; issue #1115,
ADR-0093; issue #1137, ADR-0107).

A note travels as v1 or v2. A session travels as v3, or as v4 when the group's
rules match on its repositories or workflows, and is taken back with a
`share_withdrawal/v2`.

`stel share` writes them on the person's machine and the group's side reads
them, so the shape, the content hash and the size limit are defined once, here.
Everything in a file is the sender's claim. It carries no owner, no path and no
policy verdict: the group decides those itself.
"""
from __future__ import annotations

import json
import unicodedata
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from ..config.sharing import AccessGroup, SessionContent, SessionId
from ..hashing import canonical_fingerprint
from .evaluate import RepositoryIdentity, WorkflowName
from .findings import FindingsError, parse_findings
from .session_facts import MAX_FACTS

SUBMISSION_VERSION = "share_submission/v1"
# Written only for a share whose sender cleared a credential finding. A stel that
# cannot show the reviewer that claim cannot read the file either.
CLEARED_SUBMISSION_VERSION = "share_submission/v2"
# A session: its findings or its transcript. A new version, so a stel that
# knows only notes says it cannot read the file and does not call it malformed.
SESSION_SUBMISSION_VERSION = "share_submission/v3"
# A session with what the group's rules asked about it. A stel that cannot check
# those rules cannot read the file either.
SESSION_FACTS_SUBMISSION_VERSION = "share_submission/v4"
WITHDRAWAL_VERSION = "share_withdrawal/v1"
# Takes back every kind that was shared of one session.
SESSION_WITHDRAWAL_VERSION = "share_withdrawal/v2"

# Title and body together, as UTF-8. ADR-0087's starting point, not a
# measurement. Text over it is refused, never cut.
MAX_TEXT_BYTES = 256 * 1024
# The whole file, checked before it is parsed. JSON writes a control character
# as six bytes, so a file `stel share` wrote can be six times its text.
MAX_FILE_BYTES = 2 * 1024 * 1024
_MAX_PROBLEMS_SHOWN = 10
# The sources one share may carry. The group looks each one up on arrival.
MAX_SOURCES = 1000

# Frozen: a person accepts this hash and the group compares it, so a changed
# domain orphans every share in flight. Pinned in tests/test_frozen_names.py.
_CONTENT_HASH_DOMAIN = "stel-share-content"

# A random id, 128 bits as lowercase hex. Context ids have the same shape.
HexId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]


class StatedFacts(BaseModel):
    """What the sender's stel read from the session's transcripts, sent because
    a rule of the group matches on it. The group cannot check it.

    None is "not stated", because no rule asked or because it is not known."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, hide_input_in_errors=True)

    repositories: (
        Annotated[tuple[RepositoryIdentity, ...], Field(min_length=1, max_length=MAX_FACTS)]
        | None
    )
    workflows: Annotated[tuple[WorkflowName, ...], Field(max_length=MAX_FACTS)] | None

    @model_validator(mode="after")
    def _states_something(self) -> Self:
        if self.repositories is None and self.workflows is None:
            raise ValueError("it states neither the repositories nor the workflows")
        return self


def share_content_hash(
    *,
    title: str,
    body: str,
    access_groups: tuple[str, ...],
    source_context_ids: tuple[str, ...] | None,
) -> str:
    """What a person accepts: the text, who may read it and what it used.

    The audience is part of it, so the hash of one audience cannot be used to
    send another. `origin_id` and the time are not: neither exists yet when the
    dry run shows the hash.
    """
    return canonical_fingerprint(
        {
            "kind": "document",
            "title": title,
            "body": body,
            "access_groups": sorted(set(access_groups)),
            "source_context_ids": (
                None if source_context_ids is None else sorted(set(source_context_ids))
            ),
        },
        domain=_CONTENT_HASH_DOMAIN,
    )


def session_share_content_hash(
    *,
    content: SessionContent,
    session_id: str,
    session_group_id: str | None,
    title: str,
    body: str,
    access_groups: tuple[str, ...],
    source_context_ids: tuple[str, ...],
    stated: StatedFacts | None,
) -> str:
    """What a person accepts when they share a session.

    It covers which session and which form of it, so the hash of a session's
    findings cannot be used to send its transcript, or another session's. The
    sources are always a set here: a session whose sources are not known is
    not shared. What is stated of the session is covered too, because it leaves
    with the share. Without any the hash is what it was before facts existed.
    """
    facts = (
        {}
        if stated is None
        else {
            "repositories": _sorted_or_none(stated.repositories),
            "workflows": _sorted_or_none(stated.workflows),
        }
    )
    return canonical_fingerprint(
        {
            "kind": content,
            "session_id": session_id,
            "session_group_id": session_group_id,
            "title": title,
            "body": body,
            "access_groups": sorted(set(access_groups)),
            "source_context_ids": sorted(set(source_context_ids)),
            **facts,
        },
        domain=_CONTENT_HASH_DOMAIN,
    )


def _sorted_or_none(values: tuple[str, ...] | None) -> list[str] | None:
    return None if values is None else sorted(set(values))


def text_problem(title: str, body: str) -> str | None:
    """Why this text cannot be shared, or None. Never quotes it."""
    if not title.strip() or len(title.splitlines()) != 1:
        return "the title must be one line of text"
    if not body.strip():
        return "the note has no body text"
    size = len(title.encode("utf-8")) + len(body.encode("utf-8"))
    if size > MAX_TEXT_BYTES:
        return (
            f"the title and body are {size:,} bytes and the limit is {MAX_TEXT_BYTES:,}; "
            "stel does not cut a share short"
        )
    return None


class _File(BaseModel):
    # `hide_input_in_errors`: a validation error must not print the content.
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, hide_input_in_errors=True)

    # The group refuses a file older than the one it has, so a replay cannot
    # roll a share back.
    prepared_at: AwareDatetime


class _ShareFile(_File):
    kind: Literal["document"]
    origin_id: HexId


class _Submission(_ShareFile):
    title: str
    body: str
    access_groups: Annotated[tuple[AccessGroup, ...], Field(min_length=1)]
    # The group's context ids the author declared. None means none declared,
    # which is not a statement that none were used.
    source_context_ids: Annotated[tuple[HexId, ...], Field(min_length=1)] | None
    content_hash: str

    @model_validator(mode="after")
    def _content_is_whole(self) -> Self:
        problem = text_problem(self.title, self.body)
        if problem is not None:
            raise ValueError(problem)
        expected = share_content_hash(
            title=self.title,
            body=self.body,
            access_groups=self.access_groups,
            source_context_ids=self.source_context_ids,
        )
        if self.content_hash != expected:
            raise ValueError("content_hash does not match the content")
        return self


class ShareSubmission(_Submission):
    version: Literal["share_submission/v1"] = SUBMISSION_VERSION


class ClearedFindings(BaseModel):
    """Where the sender's stel found what they say is not a credential."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, hide_input_in_errors=True)

    title: bool
    # Counted from 1. No kind: what the file says is shown to the reviewer.
    body_lines: tuple[Annotated[int, Field(ge=1, le=MAX_TEXT_BYTES)], ...]

    @model_validator(mode="after")
    def _names_a_place(self) -> Self:
        if not self.title and not self.body_lines:
            raise ValueError("it names neither the title nor a line")
        return self


class ClearedShareSubmission(_Submission):
    version: Literal["share_submission/v2"] = CLEARED_SUBMISSION_VERSION
    # The sender's claim. It clears nothing on the group's side.
    not_a_credential: ClearedFindings


Submission = ShareSubmission | ClearedShareSubmission


class SessionSubmission(_File):
    """A session's findings, or its transcript (ADR-0093)."""

    kind: SessionContent
    # The session's id, which is why this is not a `HexId`.
    origin_id: SessionId
    # The id a Codex session's threads share, so that an org `deny` on it holds
    # on arrival. None for a session with one thread.
    session_group_id: SessionId | None
    title: str
    body: str
    access_groups: Annotated[tuple[AccessGroup, ...], Field(min_length=1)]
    # Every group record the whole session used. Never None: a session whose
    # sources are not known is not shared. Empty means it used none.
    source_context_ids: Annotated[tuple[HexId, ...], Field(max_length=MAX_SOURCES)]
    content_hash: str
    # The sender's claim, or None. It clears nothing on the group's side.
    not_a_credential: ClearedFindings | None

    def stated_facts(self) -> StatedFacts | None:
        """What the sender said of the session, or None when nothing was said."""
        return None

    @model_validator(mode="after")
    def _content_is_whole(self) -> Self:
        problem = text_problem(self.title, self.body)
        if problem is not None:
            raise ValueError(problem)
        if self.kind == "findings":
            try:
                parse_findings(self.body)
            except FindingsError as error:
                raise ValueError(str(error)) from None
        expected = session_share_content_hash(
            content=self.kind,
            session_id=self.origin_id,
            session_group_id=self.session_group_id,
            title=self.title,
            body=self.body,
            access_groups=self.access_groups,
            source_context_ids=self.source_context_ids,
            stated=self.stated_facts(),
        )
        if self.content_hash != expected:
            raise ValueError("content_hash does not match the content")
        return self


class SessionShareSubmission(SessionSubmission):
    version: Literal["share_submission/v3"] = SESSION_SUBMISSION_VERSION


class SessionFactsSubmission(SessionSubmission):
    version: Literal["share_submission/v4"] = SESSION_FACTS_SUBMISSION_VERSION
    stated: StatedFacts

    def stated_facts(self) -> StatedFacts | None:
        return self.stated


class ShareWithdrawal(_ShareFile):
    version: Literal["share_withdrawal/v1"] = WITHDRAWAL_VERSION


class SessionWithdrawal(_File):
    """Takes back everything shared of one session, findings and transcript."""

    version: Literal["share_withdrawal/v2"] = SESSION_WITHDRAWAL_VERSION
    kind: Literal["session"]
    origin_id: SessionId


ShareFile = (
    Submission
    | SessionShareSubmission
    | SessionFactsSubmission
    | ShareWithdrawal
    | SessionWithdrawal
)

_MODELS: dict[str, type[ShareFile]] = {
    SUBMISSION_VERSION: ShareSubmission,
    CLEARED_SUBMISSION_VERSION: ClearedShareSubmission,
    SESSION_SUBMISSION_VERSION: SessionShareSubmission,
    SESSION_FACTS_SUBMISSION_VERSION: SessionFactsSubmission,
    WITHDRAWAL_VERSION: ShareWithdrawal,
    SESSION_WITHDRAWAL_VERSION: SessionWithdrawal,
}


class ShareFileError(Exception):
    """A share file that cannot be used. The message never quotes the file."""


class _RepeatedKey(ValueError):
    pass


def parse_share_file(data: bytes) -> ShareFile:
    """Read either kind of file, from someone who is not trusted."""
    if len(data) > MAX_FILE_BYTES:
        raise ShareFileError(f"the file is larger than {MAX_FILE_BYTES:,} bytes")
    try:
        document = json.loads(data.decode("utf-8"), object_pairs_hook=_without_repeated_keys)
    except _RepeatedKey:
        raise ShareFileError("a key appears twice in it") from None
    except (ValueError, RecursionError):
        raise ShareFileError("it is not valid JSON") from None
    version = document.get("version") if isinstance(document, dict) else None
    if not isinstance(version, str) or version not in _MODELS:
        raise ShareFileError(
            f"its `version` must be one of {', '.join(_MODELS)}, the only ones this stel reads"
        )
    try:
        return _MODELS[version].model_validate_json(data)
    except ValidationError as error:
        problems = dict.fromkeys(_file_problem(detail) for detail in error.errors(
            include_url=False, include_context=False, include_input=False
        ))
        raise ShareFileError("; ".join(list(problems)[:_MAX_PROBLEMS_SHOWN])) from None


def _without_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # JSON readers disagree on which of the two counts.
    document = dict(pairs)
    if len(document) != len(pairs):
        raise _RepeatedKey
    return document


def _file_problem(detail: Any) -> str:
    if detail["type"] == "extra_forbidden":
        # The key is the sender's text. An owner or `authorization_resolved`
        # ends here: the group decides those.
        return "it has a key that this kind of file does not have"
    path = ".".join(str(part) for part in detail["loc"])
    return f"`{path}`: {detail['msg']}" if path else detail["msg"]


# Shown as escapes: control, format (bidirectional overrides, zero-width),
# surrogate, private-use and unassigned characters, and the two Unicode line
# breaks. Any of them could make the shown text differ from the text sent.
_HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})


def visible_text(text: str, *, encoding: str) -> tuple[str, int]:
    """`text` with nothing invisible in it, and how many characters were escaped.

    A character `encoding` cannot represent is escaped too, so a console that
    lacks it still shows that it is there. Newlines and tabs are kept.
    """
    shown: list[str] = []
    escaped = 0
    for character in text:
        if character in "\n\t" or (
            unicodedata.category(character) not in _HIDDEN_CATEGORIES
            and _encodable(character, encoding)
        ):
            shown.append(character)
            continue
        shown.append(character.encode("unicode_escape").decode("ascii"))
        escaped += 1
    return "".join(shown), escaped


def _encodable(character: str, encoding: str) -> bool:
    if character.isascii():
        return True
    return character.encode(encoding, errors="ignore") != b""
