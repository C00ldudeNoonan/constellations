"""One warehouse connection shared across threads, one statement at a time.

Neither DuckDB connection is thread-safe, and a BigQuery client is safest
treated the same way, so every caller that hands one adapter to concurrent
threads wraps it here: the runner under `--threads N` (one connection, one
model per thread) and a serving session holding its connection across MCP
requests (issue #523), whose tools run on the SDK's worker threads.
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from .base import (
    StateAbsenceProbe,
    StatePageReader,
    StateScope,
    StateScopeAbsenceProbe,
    TableReadSnapshot,
    WarehouseAdapter,
)


class SerializedAdapter:
    """Serializes every adapter method call behind a lock so independent callers
    can run on separate threads while sharing one warehouse connection. Property
    access (schema_ref, catalog, …) passes through untouched; only callables are
    guarded, which covers all the read/write paths the runner and the serving
    path use.

    A call that *returns* something used later is guarded only for the call. The
    two that do (`table_snapshot` and `state_page_reader`) are wrapped
    explicitly below, so everything they do on the shared connection holds the
    lock; what runs afterwards on the object's own dedicated cursor does not
    (issue #923).

    The engine property that unlocked cursor work relies on: a DuckDB cursor made
    by `connection.cursor()` is its own session, so executing on it never touches
    the parent's state, and the engine permits concurrent use of distinct
    cursors from different threads. It is why `--threads N` can stream one
    model's snapshot while another publishes. Creating that cursor does touch the
    shared connection, so it is what the lock covers
    (`tests/test_serialized_adapter.py`); using it afterwards is the engine's
    guarantee, not this class's."""

    def __init__(self, adapter: WarehouseAdapter, lock: threading.Lock) -> None:
        self._adapter = adapter
        self._lock = lock
        self._held = threading.local()

    @contextmanager
    def _hold(self) -> Iterator[None]:
        """Take the lock unless this thread already holds it.

        The base `table_snapshot` calls `validate_unchanged` on exit, which the
        wrapper below runs under the lock; the same check called from inside
        the block must take it too, and a plain `Lock` is not reentrant."""
        if getattr(self._held, "owned", False):
            yield
            return
        with self._lock:
            self._held.owned = True
            try:
                yield
            finally:
                self._held.owned = False

    @contextmanager
    def table_snapshot(
        self,
        table: str,
        *,
        columns: Sequence[str] | None = None,
        batch_size: int = 10_000,
        predicate: Any = None,
        key_column: str | None = None,
        order_by: Sequence[str] | None = None,
    ) -> Iterator[TableReadSnapshot]:
        """Guard the open; stream unlocked (issue #432).

        Holding the lock across the whole context serialized `--threads N` down
        to one model at a time, because a streaming stage keeps its snapshot
        open for its entire run — provider calls and publishes included. That is
        not serialized I/O, it is serialized execution, and it arrived with the
        bounded-memory work: before #411 and #423, embed and chunk read through
        `read_table`, which takes the generic per-call lock and releases it.

        Streaming unlocked is safe for the same reason `state_page_reader` has
        always been: both adapters open a **dedicated cursor** for the snapshot
        (`DuckDBAdapter._cursor()`, BigQuery's own query job), so the read does
        not share the session the lock protects. Creating that cursor does touch
        the shared connection, so the open stays guarded.
        """
        with self._hold():
            manager = self._adapter.table_snapshot(
                table,
                columns=columns,
                batch_size=batch_size,
                predicate=predicate,
                key_column=key_column,
                order_by=order_by,
            )
            snapshot = manager.__enter__()
        # `validate_unchanged` opens another cursor on the shared connection, and
        # the caller may call it inside the block, after the lock is released.
        snapshot.guard_validation(self._guarded_validation)
        yield from self._stream(manager, snapshot)

    @contextmanager
    def state_page_reader(
        self,
        scope: StateScope,
        *,
        page_size: int,
        absent_from: StateAbsenceProbe | StateScopeAbsenceProbe | None = None,
    ) -> Iterator[StatePageReader]:
        """Guard the open and the close; page unlocked.

        The call alone is guarded by `__getattr__`, but this is a context
        manager: its body, which opens the reader's dedicated cursor on the
        shared connection, runs at `__enter__`, after that guard is gone
        (issue #923). Pages are read through the dedicated cursor, as a
        table snapshot's batches are."""
        with self._hold():
            manager = self._adapter.state_page_reader(
                scope, page_size=page_size, absent_from=absent_from
            )
            reader = manager.__enter__()
        yield from self._stream(manager, reader)

    def _guarded_validation(self, check: Callable[[], None]) -> None:
        with self._hold():
            check()

    def _stream[T](self, manager: Any, resource: T) -> Iterator[T]:
        try:
            yield resource
        except BaseException as error:
            with self._hold():
                if not manager.__exit__(type(error), error, error.__traceback__):
                    raise
        else:
            with self._hold():
                manager.__exit__(None, None, None)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._adapter, name)
        if not callable(attr):
            return attr

        def guarded(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return attr(*args, **kwargs)

        return guarded
