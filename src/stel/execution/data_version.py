"""Record a model's `data_version` before anything changes its output (ADR-0096).

An orchestrator refreshes what reads a model when the model's `data_version`
differs from the one it last delivered. So the version has to be recorded before
the write: a crash between the two then reports a change that did not happen,
which costs a refresh. The other order loses a change that did.

The stages write through a dozen adapter methods, and one that forgot to record
a version would lose changes silently. `VersionedAdapter` therefore sits between
a stage and its adapter and does it for all of them. A search model publishes to
an index instead, so its stage calls `before_output_change` itself.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

import polars as pl

from ..adapters import WarehouseAdapter
from ..adapters.data_version import mint_data_version, read_data_version
from .contracts import RunError

log = logging.getLogger(__name__)


def _always(*_args: Any, **_kwargs: Any) -> bool:
    return True


def _has_rows(_table: str, df: pl.DataFrame, **_kwargs: Any) -> bool:
    return df.height > 0


def _has_keys(_table: str, *, keys: Any, **_kwargs: Any) -> bool:
    return len(keys) > 0


def _has_children(_table: str, *, parent_ids: Any, new_rows: pl.DataFrame, **_kw: Any) -> bool:
    return len(parent_ids) > 0 or new_rows.height > 0


# Every adapter method that can change a model's rows, and whether this call
# will. A call with nothing in it is a no-op on every adapter, and has to stay
# one here: a build with no work must not report a change.
# `tests/test_data_version.py` fails when an adapter method is not classified.
OUTPUT_WRITES: dict[str, Callable[..., bool]] = {
    "materialize_full": _always,
    "materialize_full_chunks": _always,
    "materialize_sql_full": _always,
    "materialize_sql_incremental": _always,
    "materialize_incremental": _has_rows,
    "materialize_incremental_with_state": _has_rows,
    "replace_children": _has_children,
    "delete_rows": _has_keys,
    "delete_rows_and_state": _has_keys,
    "delete_guarded_extraction_rows": _has_keys,
    "append_rows": _has_rows,
    "drop_table": _always,
    "rename_table": _always,
}


class VersionedAdapter:
    """One model's view of its adapter, for one run.

    The version is recorded once, before the first write, and covers the rest of
    the run: nothing reports it until the model ends, and a run that dies part
    way is followed by one that records a new version before it writes more.
    """

    def __init__(self, adapter: WarehouseAdapter, model_name: str) -> None:
        self._adapter = adapter
        self._model_name = model_name
        self._lock = threading.Lock()
        self._minted: str | None = None

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._adapter, name)
        changes_output = OUTPUT_WRITES.get(name)
        if changes_output is None:
            return attr

        def versioned(*args: Any, **kwargs: Any) -> Any:
            if changes_output(*args, **kwargs):
                self.record_version()
            return attr(*args, **kwargs)

        return versioned

    def record_version(self) -> str:
        """Record this run's version, the first time it is asked for."""
        with self._lock:
            if self._minted is None:
                try:
                    self._minted = mint_data_version(self._adapter, self._model_name)
                except Exception as error:
                    # The class only: a driver's message can quote SQL. The
                    # model fails here because writing anyway would publish a
                    # change that no reader is told about.
                    raise RunError(
                        f"Model '{self._model_name}' was not written: its data version "
                        f"could not be recorded in the warehouse ({type(error).__name__}). "
                        "Check that stel may create and write tables in the target schema."
                    ) from None
            return self._minted

    def reported_version(self, *, clean: bool) -> str | None:
        """The version for this model's result row.

        A model with no version yet, because it was published by an older stel
        and had nothing to do, gets its first one when its run was clean. The
        output is already in place, so a failure here only leaves the row
        without a version, which a reader treats as "may have changed".
        """
        if self._minted is not None:
            return self._minted
        try:
            recorded = read_data_version(self._adapter, self._model_name)
            if recorded is None and clean:
                recorded = self.record_version()
        except Exception as error:
            log.warning(
                "%s: could not read its data version [%s]; its result has none",
                self._model_name,
                type(error).__name__,
            )
            return None
        return recorded


def before_output_change(adapter: WarehouseAdapter) -> None:
    """For a stage whose output is not a table: call it before each change. An
    embedded build has no versions, because dbt owns its output."""
    if isinstance(adapter, VersionedAdapter):
        adapter.record_version()
