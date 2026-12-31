"""The relation accepted shares land in, on the group's side (issue #1068,
ADR-0087).

Only `stel intake` writes it. The group's project reads it as a `warehouse://`
source keyed on `share_id`. Everything goes through the adapter's own upsert,
read and delete, so no SQL is built here.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from ..adapters.base import (
    ReadPredicate,
    ReadPredicateOperator,
    WarehouseCapability,
)
from ..hashing import canonical_fingerprint

if TYPE_CHECKING:
    import polars as pl

    from ..adapters.base import WarehouseAdapter

# Frozen: the group's source names it, and a renamed relation would look like
# one with no shares in it. No model can take the name: `stel_` is reserved.
# Pinned in tests/test_frozen_names.py.
LANDING_RELATION = "stel_shares"
_KEY = "share_id"

# Frozen: `share_id` is the key of every landed row.
_SHARE_ID_DOMAIN = "stel-share-id"

REQUIRED_CAPABILITIES = (
    WarehouseCapability.TABULAR_READS,
    WarehouseCapability.STREAMING_TABULAR_READS,
    WarehouseCapability.TABULAR_PREDICATE_PUSHDOWN,
    WarehouseCapability.ATOMIC_KEYED_UPSERT,
)


class LandingError(Exception):
    """The landing relation could not be used. Never quotes a share."""


@dataclass(frozen=True)
class LandingRow:
    """One share, one row. The fields are the relation's columns, in order."""

    share_id: str
    # `document` for a note. `findings` or `transcript` for a session, whose
    # `origin_id` is then the session's id (ADR-0093).
    kind: str
    owner_subject: str
    owner_verified_by: str
    origin_id: str
    # Always null: a note is one row, and so are all of a session's findings.
    origin_locator: str | None
    title: str
    body: str
    submitted_content_hash: str
    content_hash: str
    access_groups: tuple[str, ...]
    # Every org `allow` rule that permits it, sorted and joined by commas. A
    # rule id cannot hold a comma.
    policy_ref: str
    policy_version: str
    # For a note, None means none were declared. BigQuery has no null array, so
    # there it reads back as an empty one, which a note can never declare. A
    # session always carries its set, and an empty one means it used none.
    source_context_ids: tuple[str, ...] | None
    prepared_at: datetime
    accepted_at: datetime
    accepted_by: str
    # The `StatedFacts` of a session as JSON text, so that a build can ask the
    # policy again. One column and not two arrays: BigQuery has no null array,
    # and "ran no workflow" is not "not stated". None for everything else.
    session_facts: str | None


# Added in ADR-0107. A relation made before it does not have it until a row
# needs it, so a group whose rules never ask for a fact keeps the relation it has.
_FACTS_COLUMN = "session_facts"


@dataclass(frozen=True)
class LandedShare:
    """What a decision about a newer file needs from the row already there."""

    kind: str
    owner_subject: str
    origin_id: str
    submitted_content_hash: str
    content_hash: str
    prepared_at: datetime
    accepted_at: datetime


def share_id_for(*, owner_subject: str, kind: str, origin_id: str) -> str:
    """The key. The owner is in it, so nobody's file can name another person's row."""
    return canonical_fingerprint(
        {"owner_subject": owner_subject, "kind": kind, "origin_id": origin_id},
        domain=_SHARE_ID_DOMAIN,
    )


def landing_schema() -> dict[str, pl.DataType]:
    # Written out rather than inferred: a first row whose `source_context_ids`
    # is null must still create an array column.
    import polars as pl

    types: dict[str, pl.DataType] = {
        "access_groups": pl.List(pl.String),
        "source_context_ids": pl.List(pl.String),
        "prepared_at": pl.Datetime("us", "UTC"),
        "accepted_at": pl.Datetime("us", "UTC"),
    }
    return {
        field.name: types.get(field.name, pl.String()) for field in dataclasses.fields(LandingRow)
    }


def read_landed(adapter: WarehouseAdapter, share_id: str) -> LandedShare | None:
    if not adapter.relation_exists(LANDING_RELATION):
        return None
    require_columns(
        adapter,
        LANDING_RELATION,
        landing_schema(),
        "access_groups",
        optional=frozenset({_FACTS_COLUMN}),
    )
    rows: list[dict[str, Any]] = []
    with adapter.table_snapshot(
        LANDING_RELATION,
        columns=tuple(field.name for field in dataclasses.fields(LandedShare)),
        predicate=ReadPredicate(_KEY, ReadPredicateOperator.EQUAL, share_id),
    ) as snapshot:
        for batch in snapshot:
            rows.extend(batch.to_pylist())
    if len(rows) > 1:
        raise LandingError(
            f"`{LANDING_RELATION}` has {len(rows)} rows for share {share_id}. Something other "
            "than `stel intake` wrote to it"
        )
    if not rows:
        return None
    landed = LandedShare(**rows[0])
    if share_id != share_id_for(
        owner_subject=landed.owner_subject, kind=landed.kind, origin_id=landed.origin_id
    ):
        # Everything that replaces or removes a row reads it here first.
        raise LandingError(
            f"share {share_id} in `{LANDING_RELATION}` does not belong to the owner its row "
            "names. Something other than `stel intake` wrote to it, so it is left alone"
        )
    return landed


def land(adapter: WarehouseAdapter, row: LandingRow) -> None:
    import polars as pl

    values = {field.name: getattr(row, field.name) for field in dataclasses.fields(row)}
    schema = landing_schema()
    lacks_facts = (
        adapter.relation_exists(LANDING_RELATION)
        and _FACTS_COLUMN not in adapter.read_table_schema(LANDING_RELATION).schema
    )
    if lacks_facts and row.session_facts is None:
        del schema[_FACTS_COLUMN], values[_FACTS_COLUMN]
    values["access_groups"] = list(row.access_groups)
    if row.source_context_ids is not None:
        values["source_context_ids"] = list(row.source_context_ids)
    adapter.materialize_incremental(
        LANDING_RELATION,
        pl.DataFrame([values], schema=schema),
        key_col=_KEY,
        # The relation's columns were checked when its row was read.
        on_schema_change=(
            "append_new_columns" if lacks_facts and row.session_facts is not None else "fail"
        ),
    )


def remove(adapter: WarehouseAdapter, share_id: str) -> None:
    deleted = adapter.delete_rows(LANDING_RELATION, key_col=_KEY, keys=[share_id])
    if deleted != 1:
        raise LandingError(f"expected to remove one row and removed {deleted}")


def require_columns(
    adapter: WarehouseAdapter,
    relation: str,
    schema: dict[str, pl.DataType],
    array: str,
    *,
    optional: frozenset[str],
) -> None:
    """Refuse a relation that has not exactly the columns stel gave it. `array`
    is one that has to be a real array, and `optional` are those a relation made
    by an earlier stel may lack."""
    import polars as pl

    present = dict(adapter.read_table_schema(relation).schema)
    if set(present) | optional != set(schema) or not isinstance(present[array], pl.List):
        raise LandingError(
            f"`{relation}` does not have the columns `stel intake` writes, so something "
            "else made it. Rename or drop it"
        )
