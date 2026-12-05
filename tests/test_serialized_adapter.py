"""`SerializedAdapter` holds its lock for everything it says it serializes
(issue #923; audit PUB-07).

`__getattr__` guards a call, not work done afterwards. Two operations return a
context manager or an object whose work runs later on the shared connection:
`state_page_reader` opened its cursor at `__enter__`, and an explicit
`snapshot.validate_unchanged()` opened one inside the block. Neither held the
lock, so correctness under `--threads N` rested on an engine property nothing
stated or tested. Each test asks whether the lock is *held* at the moment the
shared connection is touched, which is deterministic where a stress run is not.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from stel.adapters import (
    StateRecord,
    StateScope,
    create_adapter,
    parse_warehouse_config,
)
from stel.adapters.serialized import SerializedAdapter


def _adapter(tmp_path: Path) -> Any:
    return create_adapter(
        parse_warehouse_config(
            {"type": "duckdb", "path": str(tmp_path / "w.duckdb"), "schema": "s"}
        )
    )


def _spy(adapter: Any, name: str, lock: threading.Lock, held: list[bool]) -> None:
    real = getattr(adapter, name)

    def spy(*args: Any, **kwargs: Any) -> Any:
        held.append(lock.locked())
        return real(*args, **kwargs)

    setattr(adapter, name, spy)


def test_state_page_reader_opens_under_the_lock(tmp_path: Path) -> None:
    with _adapter(tmp_path) as adapter:
        scope = StateScope("m")
        adapter.upsert_state(scope, [StateRecord("a", "f", "c")])
        lock = threading.Lock()
        held: list[bool] = []
        _spy(adapter, "_open_state_page_reader", lock, held)

        with SerializedAdapter(adapter, lock).state_page_reader(
            scope, page_size=10
        ) as reader:
            assert [r.record_key for r in reader.fetch_page(None).records] == ["a"]

    assert held == [True], (
        "the reader's cursor was opened on the shared connection without the lock"
    )


def test_state_page_reader_does_not_hold_the_lock_while_paging(tmp_path: Path) -> None:
    """The fix must not recreate #432: a reader stays open for a whole stage."""
    with _adapter(tmp_path) as adapter:
        scope = StateScope("m")
        adapter.upsert_state(scope, [StateRecord("a", "f", "c")])
        lock = threading.Lock()
        with SerializedAdapter(adapter, lock).state_page_reader(
            scope, page_size=10
        ):
            assert lock.acquire(blocking=False), "the lock is held while the reader is open"
            lock.release()


def test_state_page_reader_closes_under_the_lock_and_releases_it(
    tmp_path: Path,
) -> None:
    with _adapter(tmp_path) as adapter:
        scope = StateScope("m")
        adapter.upsert_state(scope, [StateRecord("a", "f", "c")])
        lock = threading.Lock()
        guarded = SerializedAdapter(adapter, lock)
        with pytest.raises(RuntimeError, match="deliberate"):
            with guarded.state_page_reader(scope, page_size=10):
                raise RuntimeError("deliberate")
        assert lock.acquire(blocking=False)
        lock.release()


def test_an_explicit_validate_unchanged_holds_the_lock(tmp_path: Path) -> None:
    with _adapter(tmp_path) as adapter:
        adapter.materialize_full("rows", pl.DataFrame({"id": ["a", "b"]}))
        lock = threading.Lock()
        held: list[bool] = []
        _spy(adapter, "_current_table_digest", lock, held)

        with SerializedAdapter(adapter, lock).table_snapshot("rows") as snapshot:
            assert sum(batch.num_rows for batch in snapshot) == 2
            snapshot.validate_unchanged()
            explicit = list(held)

    assert explicit == [True], (
        "validate_unchanged opened a cursor on the shared connection without the lock"
    )
    # The check the context manager runs on exit already held it; both ran.
    assert held == [True, True]


def test_validating_inside_the_block_does_not_deadlock_the_exit(
    tmp_path: Path,
) -> None:
    """A plain `Lock` is not reentrant, and the base `table_snapshot` validates
    on exit under the lock the wrapper already holds."""
    outcome: list[str] = []

    def run() -> None:
        with _adapter(tmp_path) as adapter:
            adapter.materialize_full("rows", pl.DataFrame({"id": ["a"]}))
            guarded = SerializedAdapter(adapter, threading.Lock())
            with guarded.table_snapshot("rows") as snapshot:
                list(snapshot)
                snapshot.validate_unchanged()
            outcome.append("done")

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=30)
    assert outcome == ["done"], "table_snapshot deadlocked on its own lock"
