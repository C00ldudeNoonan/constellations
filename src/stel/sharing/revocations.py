"""What was taken back, so that it is deleted everywhere and never lands again
(issue #1127, ADR-0103).

One row for each share: a tombstone. `stel intake` writes it when it accepts a
withdrawal, before it removes the landed row, so nothing that stops the command
half way can lose the request. `stel revoke` finishes it. The row is kept for
good: it is what refuses the same share when an old file comes back.

It holds ids, hashes, times and counts, and never a title or any text.
"""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from .landing import require_columns, share_id_for

if TYPE_CHECKING:
    import polars as pl

    from ..adapters.base import WarehouseAdapter
    from .reach import Found

# Frozen: under another name every tombstone would be gone, and what was taken
# back could land again. Pinned in tests/test_frozen_names.py.
REVOCATION_RELATION = "stel_share_revocations"
_KEY = "share_id"


@dataclass(frozen=True)
class Revocation:
    """One share that was taken back. The fields are the relation's columns."""

    share_id: str
    kind: str
    owner_subject: str
    origin_id: str
    # Null for a form of a session that never landed. It is blocked all the same.
    submitted_content_hash: str | None
    content_hash: str | None
    # Every id the project's models gave to something built from the share alone.
    # Found while the rows were still there: once they are gone, nothing says
    # which vectors and index entries were the share's.
    traced_ids: tuple[str, ...]
    # The ids of what was built from it and other shares. Hidden while this is due,
    # and not looked for afterwards: a summary keeps its id when it is made again.
    mixed_ids: tuple[str, ...]
    # Rows that held it, by relation, as JSON.
    rows_found: str
    revoked_at: datetime
    revoked_by: str
    # Null until `stel revoke` has looked everywhere and found nothing. Until then
    # every read of the project leaves the share out (`hidden.py`).
    completed_at: datetime | None

    @property
    def found(self) -> dict[str, int]:
        return json.loads(self.rows_found)

    @property
    def key_matches_owner(self) -> bool:
        """Whether the key is the one this owner, kind and origin give."""
        return self.share_id == share_id_for(
            owner_subject=self.owner_subject, kind=self.kind, origin_id=self.origin_id
        )

    def with_trace(self, found_now: Found) -> Revocation:
        """Add what a trace found. Nothing found before is dropped: a build may
        have removed the rows that led there since."""
        rows = dict(self.found)
        for relation, count in found_now.rows.items():
            rows[relation] = max(count, rows.get(relation, 0))
        return dataclasses.replace(
            self,
            traced_ids=tuple(sorted({*self.traced_ids, *found_now.ids})),
            mixed_ids=tuple(sorted({*self.mixed_ids, *found_now.mixed})),
            rows_found=json.dumps(rows, sort_keys=True),
        )


def revocation_schema() -> dict[str, pl.DataType]:
    import polars as pl

    types: dict[str, pl.DataType] = {
        "traced_ids": pl.List(pl.String),
        "mixed_ids": pl.List(pl.String),
        "revoked_at": pl.Datetime("us", "UTC"),
        "completed_at": pl.Datetime("us", "UTC"),
    }
    return {
        field.name: types.get(field.name, pl.String()) for field in dataclasses.fields(Revocation)
    }


def read_revocations(adapter: WarehouseAdapter) -> tuple[Revocation, ...]:
    """Every tombstone, the oldest first."""
    if not adapter.relation_exists(REVOCATION_RELATION):
        return ()
    require_columns(
        adapter, REVOCATION_RELATION, revocation_schema(), "traced_ids", optional=frozenset()
    )
    rows: list[dict[str, Any]] = []
    with adapter.table_snapshot(
        REVOCATION_RELATION, columns=tuple(revocation_schema())
    ) as snapshot:
        for batch in snapshot:
            rows.extend(batch.to_pylist())
    for row in rows:
        for column in ("traced_ids", "mixed_ids"):
            row[column] = tuple(row[column] or ())
    revocations = [Revocation(**row) for row in rows]
    return tuple(sorted(revocations, key=lambda item: (item.revoked_at, item.share_id)))


def write_revocations(adapter: WarehouseAdapter, revocations: Iterable[Revocation]) -> None:
    """Add or replace these tombstones, all of them or none."""
    import polars as pl

    rows = [
        {
            field.name: getattr(revocation, field.name)
            for field in dataclasses.fields(revocation)
        }
        | {
            "traced_ids": list(revocation.traced_ids),
            "mixed_ids": list(revocation.mixed_ids),
        }
        for revocation in revocations
    ]
    if not rows:
        return
    adapter.materialize_incremental(
        REVOCATION_RELATION,
        pl.DataFrame(rows, schema=revocation_schema()),
        key_col=_KEY,
        on_schema_change="fail",
    )


def blocking(
    revocations: Iterable[Revocation], *, share_id: str, content_hashes: Iterable[str]
) -> Revocation | None:
    """The tombstone that refuses this share: by who shared what, or by content.

    The second one refuses the same content from another sender too, or a file
    that was taken back could land again under someone else's name.
    """
    hashes = set(content_hashes)
    return next(
        (
            revocation
            for revocation in revocations
            if revocation.share_id == share_id
            or hashes & {revocation.submitted_content_hash, revocation.content_hash}
        ),
        None,
    )
