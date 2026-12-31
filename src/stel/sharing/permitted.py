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
from .submission import StatedFacts

log = logging.getLogger(__name__)

_SESSION_KINDS = ("findings", "transcript")
_KINDS = ("document", *_SESSION_KINDS)


@dataclass(frozen=True)
class PermittedShare:
    """A landed share the policy allows now, with the text to publish."""

    share_id: str
    # `document`, `findings` or `transcript`.
    kind: str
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

    A session's findings or transcript are asked about as that session, by the
    `origin_id` of its row, so a `deny` on the session added later takes it out
    of the next build. A rule that names only the id a Codex session's threads
    share is checked when the share arrives and not here: the row does not
    keep that id. A rule on a repository or workflow is asked with what the
    sender stated, which the row keeps in `session_facts`. A session that stated
    nothing, because no rule asked then, is refused by a `deny` that asks now.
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
    kind = row["kind"]
    if kind not in _KINDS:
        return "this version of stel does not publish this kind of share"
    session_id = row.get("origin_id") if kind in _SESSION_KINDS else None
    if kind in _SESSION_KINDS and not session_id:
        return (
            "it is a session's, and its row has no `origin_id` to ask the policy about. Add "
            "`origin_id` to the fields of the model that reads `stel_shares`"
        )
    access_groups = _groups(row["access_groups"])
    try:
        stated = _stated_facts(row) if session_id else None
    except ValidationError:
        return "its `session_facts` are not valid"
    try:
        verdict = _evaluate(kind, session_id, access_groups, stated, policy)
    except ValidationError:
        # Not something `stel intake` writes. An error is a refusal.
        return (
            "its access groups or its session id are not valid"
            if session_id
            else "its access groups are not valid"
        )
    if verdict.refusals:
        reasons = "; ".join(refusal.message for refusal in verdict.refusals)
        by_rule = {"denied_by_rule", "no_permission"}
        if session_id and by_rule.intersection(refusal.code for refusal in verdict.refusals):
            reasons += _facts_hint(stated, policy)
        return reasons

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
        kind=kind,
        owner_subject=str(row["owner_subject"]),
        title=title,
        body=body,
        access_groups=access_groups,
        policy_ref=",".join(verdict.org.allowed_by),
        policy_version=version,
        prepared_at=_instant(row["prepared_at"]),
        accepted_at=_instant(row["accepted_at"]),
    )


def _stated_facts(row: Mapping[str, Any]) -> StatedFacts | None:
    """What the sender said of the session. None when the row does not say, as
    one from before facts were stated does not."""
    value = row.get("session_facts")
    return None if value is None else StatedFacts.model_validate_json(value)


def _facts_hint(stated: StatedFacts | None, policy: SharingPolicy | PolicyUnavailable) -> str:
    if isinstance(policy, PolicyUnavailable):
        return ""
    missing = [
        name
        for name, asked, value in (
            (
                "repositories",
                policy.sessions_matched_on("repo"),
                None if stated is None else stated.repositories,
            ),
            (
                "workflows",
                policy.sessions_matched_on("workflow"),
                None if stated is None else stated.workflows,
            ),
        )
        if asked and value is None
    ]
    if not missing:
        return ""
    return (
        f". A rule matches on the session's {' and '.join(missing)}, which its row does not "
        "hold. The model that reads `stel_shares` needs `session_facts` among its fields, and "
        "a share accepted before the rule has to be sent again"
    )


def _evaluate(
    kind: str,
    session_id: Any,
    access_groups: tuple[str, ...],
    stated: StatedFacts | None,
    policy: SharingPolicy | PolicyUnavailable,
) -> ShareVerdict:
    is_session = kind in _SESSION_KINDS
    return evaluate_share(
        ShareFacts(
            kind="session" if is_session else "document",
            content=kind if is_session else None,
            session_id=session_id,
            session_group_id=None,
            repositories=None if stated is None else stated.repositories,
            workflows=None if stated is None else stated.workflows,
            # The person's side is not checked here, so this decides nothing.
            explicit_consent=False,
            is_public=False,
            access_groups=access_groups,
            # Checked when the share arrived, and not looked up again. For a
            # session that is said as "none to check": None would refuse it as
            # a session whose sources were never recorded.
            sources=() if is_session else None,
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
