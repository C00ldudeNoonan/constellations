"""Snapshot-bound authorization for extraction deletions (#741), and the limit
above which a deletion needs it (#1105).

Three callers ask the same question of the same function: the runner before the
first model runs, the extraction executor just before it deletes, and
`stel plan`. A refusal therefore reads the same in all three."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from ..adapters.base import StateScope, StateValue, WarehouseAdapter
from ..config.model import ExtractionConfig, ModelConfig, SourceDeletionLimitConfig
from ..sources import DocumentRef
from .contracts import RunError, SourceDeletionRefused


def deletion_approval_token(
    *,
    project: str,
    target: str,
    model: str,
    state: Mapping[str, StateValue],
    documents: Sequence[DocumentRef],
) -> str:
    """Bind approval to the complete discovered snapshot and prior state.

    Only the digest is returned; raw keys and content are never emitted.
    """
    payload = {
        "domain": "stel-extraction-deletions/v1",
        "project": project,
        "target": target,
        "model": model,
        "state": sorted(
            (key, value.input_fingerprint, value.code_version) for key, value in state.items()
        ),
        "source": sorted((doc.document_id, doc.content_hash) for doc in documents),
    }
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def is_valid_approval(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def approval_matches(expected: str, supplied: str | None) -> bool:
    return supplied is not None and hmac.compare_digest(expected, supplied)


@dataclass(frozen=True)
class DeletionReview:
    """The published documents this run's source no longer lists, cleared to go."""

    removed: tuple[str, ...]
    #: Cleared by a person's approval of an exact snapshot, so the delete has to
    #: confirm that snapshot still holds in its own transaction (ADR-0047).
    approved: bool


def exceeds_limit(limit: SourceDeletionLimitConfig, *, removed: int, published: int) -> bool:
    """Whether a run removing `removed` of `published` documents is over `limit`.

    Exactly at the limit is not over it. The share is compared as the decimal
    the YAML spells: as floats, 0.29 * 100 is below 29."""
    if limit.max_documents is not None and removed > limit.max_documents:
        return True
    return limit.max_share is not None and removed > Fraction(repr(limit.max_share)) * published


def review_source_deletions(
    model: ModelConfig,
    *,
    project: str,
    target: str,
    state: Mapping[str, StateValue],
    documents: Sequence[DocumentRef],
    approval: str | None,
) -> DeletionReview:
    """Clear the documents an unfiltered run of `model` would remove, or raise.

    A supplied approval must match even under the limit: a mismatch means the
    snapshot is not the one that was reviewed."""
    extraction = model.extraction
    assert extraction is not None
    listed: Collection[str] = {doc.document_id for doc in documents}
    removed = tuple(key for key in state if key not in listed)
    if not removed:
        if approval is not None:
            raise RunError(f"Extraction model '{model.name}' has no source deletions to approve.")
        return DeletionReview(removed=(), approved=False)
    limit = extraction.source_deletion_limit
    over_limit = limit is not None and exceeds_limit(
        limit, removed=len(removed), published=len(state)
    )
    if extraction.on_source_deletion != "guard" and not over_limit and approval is None:
        return DeletionReview(removed=removed, approved=False)
    token = deletion_approval_token(
        project=project, target=target, model=model.name, state=state, documents=documents
    )
    if approval_matches(token, approval):
        return DeletionReview(removed=removed, approved=True)
    raise SourceDeletionRefused(
        f"Extraction model '{model.name}' refused source deletion: "
        f"{len(removed):,} of {len(state):,} previously published document(s) are "
        f"absent{_reason(extraction, over_limit=over_limit)}. "
        "If the source is incomplete, restore it and run again. If the removal is "
        f"intended, review the deletion set, then approve snapshot {token}: "
        f"`--approve-source-deletions {model.name}={token}`, on a run without "
        "`--full-refresh` or a filter.",
        approvals=[f"{model.name}={token}"],
    )


def _reason(extraction: ExtractionConfig, *, over_limit: bool) -> str:
    limit = extraction.source_deletion_limit
    if limit is None:
        return ""
    if not over_limit:
        return ", and the approval given is for a different snapshot"
    parts = []
    if limit.max_documents is not None:
        parts.append(f"max_documents: {limit.max_documents}")
    if limit.max_share is not None:
        parts.append(f"max_share: {limit.max_share}")
    return f", over its source_deletion_limit ({', '.join(parts)})"


def refused_source_deletions(
    models: Sequence[ModelConfig],
    *,
    project: str,
    target: str,
    adapter: WarehouseAdapter,
    documents: Mapping[str, Sequence[DocumentRef]],
    approvals: Mapping[str, str],
) -> list[SourceDeletionRefused]:
    """Every refusal among `models`, so one run reports them all and one set of
    approvals can answer them. Reads state only; `documents` is by model name."""
    refusals = []
    for model in models:
        try:
            review_source_deletions(
                model,
                project=project,
                target=target,
                state=adapter.fetch_state(StateScope(model.name)),
                documents=documents[model.name],
                approval=approvals.get(model.name),
            )
        except SourceDeletionRefused as refusal:
            refusals.append(refusal)
    return refusals
