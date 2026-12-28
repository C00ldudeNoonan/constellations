"""Where the version of each model's output is kept (ADR-0096).

Not methods on `WarehouseAdapter`, though they read like some. The identity of
the `llm` backend hashes the whole of `adapters/base.py`, so a line added there
makes every operator reprocess every `llm` extraction, at provider cost, for no
change in the rows. `tests/test_release_identity_gate.py` fails on it.
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from .base import WarehouseAdapter

# One row a model, replaced before stel changes that model's output. Created by
# the first run that writes. Losing the table makes every model look changed
# once, never unchanged. Like the names in `base.INTERNAL_TABLE_NAMES` it is
# stel's own, so each adapter's `list_tables` leaves it out.
DATA_VERSION_TABLE = "stel_data_version"


def mint_data_version(adapter: WarehouseAdapter, model_name: str) -> str:
    """Record a new, never-used version for `model_name`'s output and return it.

    Call it before changing the output, never after, and on BigQuery inside a
    writer claim: a run holds one throughout. The old row goes first, so a crash
    between the two statements leaves no version, which reads as "may have
    changed". One row a model means no reader has to order versions by a clock.
    """
    table = _table(adapter)
    if adapter.table_column_names(DATA_VERSION_TABLE) is None:
        adapter.execute(
            f"CREATE TABLE IF NOT EXISTS {table} (model_name STRING NOT NULL, "
            "data_version STRING NOT NULL, minted_at TIMESTAMP NOT NULL)"
        )
    version = uuid4().hex
    adapter.execute(f"DELETE FROM {table} WHERE model_name = ?", [model_name])
    adapter.execute(
        f"INSERT INTO {table} (model_name, data_version, minted_at) VALUES (?, ?, ?)",
        [model_name, version, datetime.now(UTC)],
    )
    return version


def read_data_version(adapter: WarehouseAdapter, model_name: str) -> str | None:
    """The version of `model_name`'s output, or None when none is recorded."""
    if adapter.table_column_names(DATA_VERSION_TABLE) is None:
        return None
    found = adapter.rows(
        f"SELECT data_version FROM {_table(adapter)} WHERE model_name = ?", [model_name]
    )
    return str(found[0][0]) if found else None


def read_data_versions(adapter: WarehouseAdapter) -> dict[str, str]:
    """The version of every model that has one, by model name."""
    if adapter.table_column_names(DATA_VERSION_TABLE) is None:
        return {}
    found = adapter.rows(f"SELECT model_name, data_version FROM {_table(adapter)}")
    return {str(name): str(version) for name, version in found}


def _table(adapter: WarehouseAdapter) -> str:
    return f"{adapter.schema_ref}.{adapter.quote_ident(DATA_VERSION_TABLE)}"
