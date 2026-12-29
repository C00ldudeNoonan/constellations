"""Work that rests on a share and that taking the share back does not undo
(issue #1127, ADR-0103). It is listed for a person to read.

stel can name only what it has a record of: a share that cites the revoked one,
the same content landed by another sender, and a promoted golden query. A merged
pull request, a filed proposal or an answer somebody read leaves no record here.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..promotion import golden_set
from .landing import LANDING_RELATION
from .reach import GOLDEN_SET_MODULE

if TYPE_CHECKING:
    from ..adapters.base import WarehouseAdapter
    from ..config.model import ModelConfig
    from .revocations import Revocation


@dataclass(frozen=True)
class Derived:
    type: Literal["citing_share", "same_content", "golden_query", "golden_set_unreadable"]
    # A share's id, or the name of the golden set's model.
    name: str
    query_id: str | None = None


def derived_work(
    adapter: WarehouseAdapter,
    revocations: Sequence[Revocation],
    *,
    models: Sequence[ModelConfig],
    project_dir: Path,
) -> dict[str, tuple[Derived, ...]]:
    """What to look at for each revocation, by `share_id`."""
    landed = _landed(adapter)
    promoted = _promoted(models, project_dir)
    return {
        revocation.share_id: (*_shares(revocation, landed), *_goldens(revocation, promoted))
        for revocation in revocations
    }


def _shares(revocation: Revocation, landed: Sequence[Mapping[str, Any]]) -> list[Derived]:
    ids = set(revocation.traced_ids)
    hashes = {revocation.submitted_content_hash, revocation.content_hash} - {None}
    found: list[Derived] = []
    for row in landed:
        if row["share_id"] == revocation.share_id:
            continue
        if not ids.isdisjoint(row["source_context_ids"] or ()):
            found.append(Derived("citing_share", row["share_id"]))
        if not hashes.isdisjoint((row["submitted_content_hash"], row["content_hash"])):
            found.append(Derived("same_content", row["share_id"]))
    return found


def _landed(adapter: WarehouseAdapter) -> list[dict[str, Any]]:
    if not adapter.relation_exists(LANDING_RELATION):
        return []
    rows: list[dict[str, Any]] = []
    with adapter.table_snapshot(
        LANDING_RELATION,
        columns=("share_id", "submitted_content_hash", "content_hash", "source_context_ids"),
    ) as snapshot:
        for batch in snapshot:
            rows.extend(batch.to_pylist())
    return sorted(rows, key=lambda row: row["share_id"])


@dataclass(frozen=True)
class _Promoted:
    model: str
    # Query id to every id it judges and every session it came from. None when
    # the file cannot be read.
    queries: Mapping[str, tuple[frozenset[str], frozenset[str]]] | None


def _promoted(models: Sequence[ModelConfig], project_dir: Path) -> list[_Promoted]:
    found: list[_Promoted] = []
    for model in models:
        transform = model.transform
        if transform is None or transform.module != GOLDEN_SET_MODULE:
            continue
        try:
            golden = golden_set.promoted_file(transform.options, project_dir)
        except (golden_set.PromotionError, ValueError, OSError):
            # It cannot be ruled out, and its error can quote the file.
            found.append(_Promoted(model.name, None))
            continue
        found.append(
            _Promoted(
                model.name,
                {
                    query.query_id: (
                        frozenset(
                            (*query.relevant_ids, *query.required_ids, *query.excluded_ids)
                        ),
                        frozenset(query.evidence.sessions),
                    )
                    for query in golden.queries
                },
            )
        )
    return found


def _goldens(revocation: Revocation, promoted: Sequence[_Promoted]) -> list[Derived]:
    ids = set(revocation.traced_ids)
    found: list[Derived] = []
    for file in promoted:
        if file.queries is None:
            found.append(Derived("golden_set_unreadable", file.model))
            continue
        found.extend(
            Derived("golden_query", file.model, query_id)
            for query_id, (judged, sessions) in file.queries.items()
            if ids & judged or revocation.origin_id in sessions
        )
    return found
