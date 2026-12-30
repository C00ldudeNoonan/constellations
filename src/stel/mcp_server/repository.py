from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from threading import Lock
from typing import Any, Protocol

from ..adapters import create_adapter
from ..adapters.base import (
    OPERATOR_IDENTITY,
    AdapterError,
    ReadPredicate,
    WarehouseIdentity,
)
from ..append_log import QUERY_LOG_SCHEMA, write_rows
from ..search import SearchSession
from .query_log import BufferedQueryLog

log = logging.getLogger(__name__)


class ContextRepositoryError(Exception):
    pass


class ContextRepositoryLimitError(ContextRepositoryError):
    pass


class ContextRepository(Protocol):
    def read_rows(
        self,
        relation: str,
        *,
        identity: WarehouseIdentity,
        predicates: Sequence[ReadPredicate],
        max_rows: int,
        columns: Sequence[str] | None = None,
    ) -> tuple[Mapping[str, Any], ...]:
        """Read rows, connecting as `identity` (issue #395, ADR-0010).

        `identity` is required and has no default on purpose. Governed context
        passes the caller's warehouse identity; stel's own infrastructure —
        the grants relation, the query log, the serving ledger — passes
        `OPERATOR_IDENTITY` explicitly. A default would make the operator's
        credentials the answer for any call site that forgot to think about
        it, which is the silent downgrade this seam exists to prevent.
        """
        ...

    def read_admitted_rows(
        self,
        relation: str,
        *,
        identity: WarehouseIdentity,
        predicates: Sequence[ReadPredicate],
        max_rows: int,
        admit: Callable[[Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]],
    ) -> tuple[Mapping[str, Any], ...]:
        """`read_rows`, but `max_rows` counts only rows `admit` lets through.

        `admit` receives each batch as it arrives and returns the rows the
        caller may read. A scan limit that counted rows before authorization
        would answer "too many" for a hidden entity and "nothing" for an unknown
        one, which tells a caller the hidden one exists (issue #874). Counting
        only what the caller can read makes a hidden row cost nothing and
        reveal nothing.
        """
        ...

    def read_owned_rows(
        self,
        relation: str,
        *,
        predicates: Sequence[ReadPredicate],
        max_rows: int,
        columns: Sequence[str],
    ) -> tuple[Mapping[str, Any], ...]:
        """Read one of stel's own persisted tables, as the operator.

        Separate from `read_rows` because the model namespace deliberately
        hides these: `list_tables()` excludes every internal table, so
        `read_rows` can only ever report one as absent (issue #682). There is
        no `identity` parameter for the same reason there is no choice to
        make -- a caller holds no grant on stel's infrastructure, so these
        reads are the operator's by definition.

        `columns` is required, and a relation missing any of them reads as
        absent rather than failing: these tables are created with CREATE
        TABLE IF NOT EXISTS and gain columns across releases, so a projection
        naming a newer one must not turn an older table into an error.
        """
        ...

    def log_query(self, row: Mapping[str, Any]) -> None:
        """Append one served query to the MCP query log (issue #329).

        A default no-op, so an in-memory or test repository needs no logging
        implementation to satisfy the protocol.
        """
        return None

    def query_log_captures_text(self) -> bool:
        """Whether this target opted into storing raw query text (issue #329)."""
        return False

    def warm_up(self) -> None:
        """Eagerly validate warehouse access at server startup (issue #365).

        A default no-op, so an in-memory or test repository needs no warm-up
        implementation to satisfy the protocol.
        """
        return None

    def close(self) -> None:
        """Flush anything buffered and release resources (issue #528).

        A default no-op, for the same reason as `warm_up`: a repository that
        buffers nothing has nothing to flush.
        """
        return None


class WarehouseContextRepository:
    """Warehouse reads for the MCP service, through the serving session.

    The session is shared with `PortableContextSearch` so the re-read of each
    hit's row, the query-log write and the query's own lease all use one
    warehouse connection when the adapter allows one to be held (issue
    #523); before that, every one of them opened its own.
    """

    def __init__(self, session: SearchSession) -> None:
        self._session = session
        # Resolved now, not on first request: a bad profile should fail the
        # service's construction, before a transport starts.
        self._resolved = session.resolve(None).profile
        self._query_log_lock = Lock()
        self._query_log_buffer: BufferedQueryLog | None = None

    def query_log_captures_text(self) -> bool:
        config = self._resolved.mcp_query_log
        return config is not None and config.enabled and config.capture_query_text

    def warm_up(self) -> None:
        """Open the warehouse once, exactly as a request would.

        Credentials resolve lazily inside the adapter open; under stdio
        serving a hang or failure there surfaces only as a per-call "timeout"
        with no diagnostics (issue #365). Warming up at startup makes a broken
        auth setup fail loudly at boot instead. When the session holds its
        connection, this is the open the first request would otherwise pay.
        """
        with self._session.warehouse(None):
            pass

    def log_query(self, row: Mapping[str, Any]) -> None:
        """Queue a served query for the log, if this target enabled one.

        Returns as soon as the row is buffered (issue #528). #523 took the
        per-query *connect* out of this path by sharing the session's
        warehouse; the append itself was still one write per query, inline
        before the response returned, and on BigQuery a write is a Parquet
        load job. Batching removes the rest.

        Best-effort by contract (see `append_log`): serving an answer must
        never fail, or wait, because its log line could not be written.
        """
        config = self._resolved.mcp_query_log
        if config is None or not config.enabled:
            return
        self._query_log().submit(row)

    def _query_log(self) -> BufferedQueryLog:
        """The buffer for this target, created on first use."""
        config = self._resolved.mcp_query_log
        assert config is not None
        with self._query_log_lock:
            if self._query_log_buffer is None:
                self._query_log_buffer = BufferedQueryLog(
                    self._write_query_log_batch,
                    max_rows_per_flush=config.flush_max_rows,
                    flush_interval_seconds=config.flush_interval_seconds,
                )
            return self._query_log_buffer

    def _write_query_log_batch(self, rows: list[Mapping[str, Any]]) -> None:
        """Append one batch. Runs on the drain thread, so it never raises.

        Opens its own adapter rather than borrowing the session's held
        connection. The session guards that connection, so a batch written
        through it would block whichever request wanted it next for the length
        of a load job -- moving the cost off the logging call and onto an
        unrelated query, which is the problem this is here to remove. One
        connect per batch is the price of not contending, and a batch covers
        many queries.
        """
        config = self._resolved.mcp_query_log
        if config is None or not config.enabled:
            return
        try:
            with create_adapter(
                self._resolved.warehouse,
                project_dir=self._session.project_dir,
                # The query log is stel's own table, never a caller's.
                identity=OPERATOR_IDENTITY,
            ) as adapter:
                write_rows(
                    adapter,
                    config,
                    [dict(row) for row in rows],
                    schema=QUERY_LOG_SCHEMA,
                    what="the MCP query log",
                )
        except Exception as error:
            log.warning(
                "Could not open the warehouse to write the MCP query log [%s]; "
                "%d row(s) discarded, responses unaffected",
                type(error).__name__,
                len(rows),
            )

    def close(self) -> None:
        """Flush any buffered query-log rows. Safe to call more than once."""
        with self._query_log_lock:
            buffer = self._query_log_buffer
        if buffer is not None:
            buffer.close()

    def has_relation(self, relation: str) -> bool:
        """Whether `relation` is a table in the model namespace, as the operator.

        The same lookup `read_rows` makes before reading, asked on its own: a
        caller that must tell "no rows" from "no table" cannot get that from
        `read_rows`, which answers both with nothing (issue #698).
        """
        try:
            with self._session.warehouse(None, identity=OPERATOR_IDENTITY) as adapter:
                return relation in adapter.list_tables()
        except AdapterError:
            raise ContextRepositoryError(
                "The governed context relation could not be read"
            ) from None

    def read_rows(
        self,
        relation: str,
        *,
        identity: WarehouseIdentity,
        predicates: Sequence[ReadPredicate],
        max_rows: int,
        columns: Sequence[str] | None = None,
    ) -> tuple[Mapping[str, Any], ...]:
        return self._read(
            relation,
            identity=identity,
            predicates=predicates,
            max_rows=max_rows,
            columns=columns,
            admit=None,
        )

    def read_admitted_rows(
        self,
        relation: str,
        *,
        identity: WarehouseIdentity,
        predicates: Sequence[ReadPredicate],
        max_rows: int,
        admit: Callable[[Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]],
    ) -> tuple[Mapping[str, Any], ...]:
        return self._read(
            relation,
            identity=identity,
            predicates=predicates,
            max_rows=max_rows,
            columns=None,
            admit=admit,
        )

    def _read(
        self,
        relation: str,
        *,
        identity: WarehouseIdentity,
        predicates: Sequence[ReadPredicate],
        max_rows: int,
        columns: Sequence[str] | None,
        admit: Callable[[Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]] | None,
    ) -> tuple[Mapping[str, Any], ...]:
        if max_rows < 1:
            raise ValueError("max_rows must be positive")
        rows: list[Mapping[str, Any]] = []
        # Every governed row this server returns is read here, so what was taken
        # back is dropped here (ADR-0106), before it can count towards `max_rows`:
        # the limit's own error would otherwise say that something is there.
        withdrawn = self._session.withdrawn(None)
        try:
            with self._session.warehouse(None, identity=identity) as adapter:
                if relation not in adapter.list_tables():
                    return ()
                with adapter.table_snapshot(
                    relation,
                    columns=columns,
                    batch_size=min(max_rows + 1, 1000),
                    predicate=predicates,
                ) as snapshot:
                    for batch in snapshot:
                        batch_rows = [
                            row for row in batch.to_pylist() if not withdrawn.hides(row)
                        ]
                        admitted = batch_rows if admit is None else admit(batch_rows)
                        rows.extend(admitted)
                        if len(rows) > max_rows:
                            raise ContextRepositoryLimitError(
                                "The governed context read exceeded its scan limit"
                            )
        except ContextRepositoryLimitError:
            raise
        except AdapterError:
            raise ContextRepositoryError(
                "The governed context relation could not be read"
            ) from None
        return tuple(rows)

    def read_owned_rows(
        self,
        relation: str,
        *,
        predicates: Sequence[ReadPredicate],
        max_rows: int,
        columns: Sequence[str],
    ) -> tuple[Mapping[str, Any], ...]:
        if max_rows < 1:
            raise ValueError("max_rows must be positive")
        rows: list[Mapping[str, Any]] = []
        try:
            with self._session.warehouse(None, identity=OPERATOR_IDENTITY) as adapter:
                # Checked, not caught: `table_column_names` answers both
                # "is it there" and "does it have these columns" for a
                # stel-owned table, which is what it exists for.
                present = adapter.table_column_names(relation)
                if present is None:
                    return ()
                if not {column.lower() for column in columns} <= present:
                    return ()
                with adapter.table_snapshot(
                    relation,
                    columns=columns,
                    batch_size=min(max_rows + 1, 1000),
                    predicate=predicates,
                ) as snapshot:
                    for batch in snapshot:
                        for row in batch.to_pylist():
                            rows.append(row)
                            if len(rows) > max_rows:
                                raise ContextRepositoryLimitError(
                                    "A stel-owned relation exceeded its scan limit"
                                )
        except ContextRepositoryLimitError:
            raise
        except AdapterError:
            raise ContextRepositoryError(
                "A stel-owned relation could not be read"
            ) from None
        return tuple(rows)
