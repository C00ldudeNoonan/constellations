"""Which landed shares a group's build may publish (issue #1086, ADR-0083 and
ADR-0087).

Accepting a share checks the policy once. The policy can be tightened after
that, so the group's build asks again for every landed row, every time. A row
that is refused stays in the landing relation and is left out of the result, so
restoring the rule brings it back.

Call this from a `materialization: full` model. An incremental one skips a row
that has not changed, and would keep publishing it under a policy that no longer
allows it.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..config.sharing import (
    SHARING_POLICY_FILENAME,
    SharingPolicy,
    SharingPolicyError,
    load_sharing_policy,
)
from .evaluate import (
    PersonPolicyNotHeld,
    PolicyUnavailable,
    ShareFacts,
    ShareVerdict,
    evaluate_share,
)
from .redaction import ShareRedactionError, redact_share

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PermittedShare:
    """A landed share the policy allows now, with the text to publish."""

    share_id: str
    owner_subject: str
    title: str
    body: str
    access_groups: tuple[str, ...]
    # The rules and the policy that allow it now, not when it was accepted.
    policy_ref: str
    policy_version: str
    prepared_at: datetime
    accepted_at: datetime


def permitted_shares(
    landed: Iterable[Mapping[str, Any]], *, project_dir: Path
) -> list[PermittedShare]:
    """The rows of `stel_shares` that the project's `sharing.yml` allows today.

    With no usable policy that is none of them: the build publishes nothing
    rather than failing, which would leave the last index being served. Every
    row left out is logged as a warning with the reason.

    An org `hold` does not stop a landed share, because accepting it released
    the hold. The records a share declared as sources are not looked up again:
    a context id changes when its document is edited, so that would withdraw
    shares nobody meant to withdraw.
    """
    path = project_dir / SHARING_POLICY_FILENAME
    policy: SharingPolicy | PolicyUnavailable
    try:
        policy = load_sharing_policy(path, layer="org")
    except SharingPolicyError as error:
        log.warning("no landed share can be published: %s", error)
        policy = PolicyUnavailable(error.problem)

    permitted: list[PermittedShare] = []
    for row in landed:
        share = _permitted(row, policy)
        if isinstance(share, PermittedShare):
            permitted.append(share)
        else:
            log.warning(
                "share %s is not published: %s. Its row stays in the warehouse",
                row["share_id"],
                share,
            )
    return permitted


def _permitted(
    row: Mapping[str, Any], policy: SharingPolicy | PolicyUnavailable
) -> PermittedShare | str:
    """The share, or why it is refused."""
    if row["kind"] != "document":
        return "this version of stel publishes documents only"
    access_groups = _groups(row["access_groups"])
    try:
        verdict = _evaluate(access_groups, policy)
    except ValidationError:
        # Not something `stel intake` writes. An error is a refusal.
        return "its access groups are not valid"
    if verdict.refusals:
        return "; ".join(refusal.message for refusal in verdict.refusals)

    title, body = str(row["title"]), str(row["body"])
    version = verdict.org.policy_version or ""
    # What landed was redacted under the policy of that day.
    if verdict.redact and row["policy_version"] != version:
        try:
            redacted = redact_share(title, body, extra=verdict.redact)
        except ShareRedactionError as error:
            return str(error)
        title, body = redacted.title, redacted.body
    return PermittedShare(
        share_id=str(row["share_id"]),
        owner_subject=str(row["owner_subject"]),
        title=title,
        body=body,
        access_groups=access_groups,
        policy_ref=",".join(verdict.org.allowed_by),
        policy_version=version,
        prepared_at=_instant(row["prepared_at"]),
        accepted_at=_instant(row["accepted_at"]),
    )


def _evaluate(
    access_groups: tuple[str, ...], policy: SharingPolicy | PolicyUnavailable
) -> ShareVerdict:
    return evaluate_share(
        ShareFacts(
            kind="document",
            content=None,
            session_id=None,
            session_group_id=None,
            # The person's side is not checked here, so this decides nothing.
            explicit_consent=False,
            is_public=False,
            access_groups=access_groups,
            sources=None,
        ),
        person=PersonPolicyNotHeld(),
        org=policy,
    )


def _groups(value: Any) -> tuple[str, ...]:
    # Extraction stores a list as its JSON text.
    values = json.loads(value) if isinstance(value, str) else value
    return tuple(sorted(set(values or ())))


def _instant(value: Any) -> datetime:
    moment = datetime.fromisoformat(value) if isinstance(value, str) else value
    return moment.astimezone(UTC)
