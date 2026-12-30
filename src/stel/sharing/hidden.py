"""What was taken back is left out of every read from the moment its withdrawal is
accepted, before `stel revoke` has deleted anything (issue #1127, ADR-0106).

The tombstones say what to leave out: each one holds the ids `reach` found when
the withdrawal was accepted. `SearchSession.withdrawn` is the only reader of them
that serving uses. A project that is not built from landed shares never asks.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Any, Protocol

from ..adapters.base import ReadPredicate, ReadPredicateOperator
from .landing import LandingError, share_id_for
from .reach import Found, Reach, names_any, trace
from .revocations import (
    REVOCATION_RELATION,
    Revocation,
    read_revocations,
    write_revocations,
)
from .warehouse_access import content_free_errors

if TYPE_CHECKING:
    from ..adapters.base import WarehouseAdapter

# How old the list may be when a read uses it. It is also the longest time for
# which a server that is already running can still find what was taken back.
MAX_AGE_SECONDS = 5.0

UNREADABLE = (
    f"The record of withdrawn shares (`{REVOCATION_RELATION}`) could not be read, so nothing "
    "of this project is returned. Try again. If it keeps failing, check that the table is "
    "intact and that the profile's own warehouse identity can read it"
)

_COLUMNS = ("owner_subject", "kind", "origin_id", "traced_ids", "mixed_ids")


@dataclass(frozen=True)
class Withdrawn:
    """The ids of what was taken back and is not deleted yet."""

    ids: frozenset[str]

    def hides(self, row: Mapping[str, Any]) -> bool:
        return bool(self.ids) and names_any(row, self.ids)


NOTHING_WITHDRAWN = Withdrawn(frozenset())


def read_withdrawn(adapter: WarehouseAdapter) -> Withdrawn:
    """The due tombstones' ids. A finished one hides nothing: `stel revoke` has
    looked for its ids in every table and index and found none."""
    if not adapter.relation_exists(REVOCATION_RELATION):
        return NOTHING_WITHDRAWN
    ids: set[str] = set()
    with adapter.table_snapshot(
        REVOCATION_RELATION,
        columns=_COLUMNS,
        predicate=ReadPredicate("completed_at", ReadPredicateOperator.IS_NULL),
    ) as snapshot:
        for batch in snapshot:
            for row in batch.to_pylist():
                # Worked out and not read: `stel revoke` will not touch the share
                # that a tombstone with a wrong key names, so nor does this.
                ids.add(
                    share_id_for(
                        owner_subject=row["owner_subject"],
                        kind=row["kind"],
                        origin_id=row["origin_id"],
                    )
                )
                for column in ("traced_ids", "mixed_ids"):
                    ids.update(_id_list(row[column]))
    return Withdrawn(frozenset(ids))


def _id_list(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        # A string here would be read as its letters, and hide nothing.
        raise LandingError(f"`{REVOCATION_RELATION}` does not have the columns stel gave it")
    return value


class OpenWarehouse(Protocol):
    def __call__(self) -> AbstractContextManager[WarehouseAdapter]: ...


class WithdrawnList:
    """The list a long-lived server keeps, read again when it is too old.

    One read at a time: a request that arrives during one waits for it. Its age
    counts from before the read started, or a slow read would add to the delay.
    A failed read is not kept, and is the caller's to refuse.
    """

    def __init__(self, open_warehouse: OpenWarehouse) -> None:
        self._open = open_warehouse
        self._lock = Lock()
        self._kept: tuple[float, Withdrawn] | None = None

    def current(self) -> Withdrawn:
        with self._lock:
            started = monotonic()
            if self._kept is not None and started - self._kept[0] < MAX_AGE_SECONDS:
                return self._kept[1]
            self._kept = None
            with self._open() as adapter:
                withdrawn = read_withdrawn(adapter)
            self._kept = (started, withdrawn)
            return withdrawn


class RebuiltRows:
    """Keeps the tombstones true during a build that comes before the revoke.

    A build of only some models can make a summary again from tables that still
    hold the share, under a new id that no tombstone has. It is looked for as soon
    as each table is written, so the ids are there before an index can publish it.
    """

    def __init__(self, reach: Reach) -> None:
        self._reach = reach
        self._lock = Lock()
        # Read once: the run holds the writer claim, and `stel intake` needs it.
        self._due: list[Revocation] | None = None

    def after(self, adapter: WarehouseAdapter, model: str) -> None:
        if model not in self._reach.tables:
            return
        with self._lock, content_free_errors("read"):
            if self._due is None:
                self._due = [
                    revocation
                    for revocation in read_revocations(adapter)
                    if revocation.completed_at is None and revocation.key_matches_owner
                ]
            if self._due:
                self._due = self._followed(adapter, model, self._due)

    def _followed(
        self, adapter: WarehouseAdapter, model: str, due: list[Revocation]
    ) -> list[Revocation]:
        found = {
            item.share_id: Found({item.share_id, *item.traced_ids}, mixed=set(item.mixed_ids))
            for item in due
        }
        trace(adapter, dataclasses.replace(self._reach, tables=(model,)), found)
        followed = [item.with_trace(found[item.share_id]) for item in due]
        write_revocations(
            adapter,
            [
                new
                for old, new in zip(due, followed, strict=True)
                if (old.traced_ids, old.mixed_ids) != (new.traced_ids, new.mixed_ids)
            ],
        )
        return followed
