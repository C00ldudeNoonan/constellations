"""The files a share travels in: `share_submission/v1` or `v2`, and
`share_withdrawal/v1` (issue #1064, ADR-0087, ADR-0095).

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

from ..config.sharing import AccessGroup
from ..hashing import canonical_fingerprint

SUBMISSION_VERSION = "share_submission/v1"
# Written only for a share whose sender cleared a credential finding. A stel that
# cannot show the reviewer that claim cannot read the file either.
CLEARED_SUBMISSION_VERSION = "share_submission/v2"
WITHDRAWAL_VERSION = "share_withdrawal/v1"

# Title and body together, as UTF-8. ADR-0087's starting point, not a
# measurement. Text over it is refused, never cut.
MAX_TEXT_BYTES = 256 * 1024
# The whole file, checked before it is parsed. JSON writes a control character
# as six bytes, so a file `stel share` wrote can be six times its text.
MAX_FILE_BYTES = 2 * 1024 * 1024
_MAX_PROBLEMS_SHOWN = 10

# Frozen: a person accepts this hash and the group compares it, so a changed
# domain orphans every share in flight. Pinned in tests/test_frozen_names.py.
_CONTENT_HASH_DOMAIN = "stel-share-content"

# A random id, 128 bits as lowercase hex. Context ids have the same shape.
HexId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]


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


class _ShareFile(BaseModel):
    # `hide_input_in_errors`: a validation error must not print the content.
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, hide_input_in_errors=True)

    kind: Literal["document"]
    origin_id: HexId
    # The group refuses a file older than the one it has, so a replay cannot
    # roll a share back.
    prepared_at: AwareDatetime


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


class ShareWithdrawal(_ShareFile):
    version: Literal["share_withdrawal/v1"] = WITHDRAWAL_VERSION


class ShareFileError(Exception):
    """A share file that cannot be used. The message never quotes the file."""


class _RepeatedKey(ValueError):
    pass


def parse_share_file(data: bytes) -> Submission | ShareWithdrawal:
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
    model: type[Submission | ShareWithdrawal]
    if version == SUBMISSION_VERSION:
        model = ShareSubmission
    elif version == CLEARED_SUBMISSION_VERSION:
        model = ClearedShareSubmission
    elif version == WITHDRAWAL_VERSION:
        model = ShareWithdrawal
    else:
        raise ShareFileError(
            f"its `version` must be {SUBMISSION_VERSION}, {CLEARED_SUBMISSION_VERSION} or "
            f"{WITHDRAWAL_VERSION}, the only ones this stel reads"
        )
    try:
        return model.model_validate_json(data)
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
