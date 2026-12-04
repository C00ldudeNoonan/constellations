"""MCP robustness gaps found by the 2026-11 audit (ALE-881, issue #892).

The JWKS fetch bound and the fractional `exp` are pinned beside the verifiers
in `test_mcp_tokens.py` and `test_mcp_introspection.py`. These two have no
other natural home.
"""
from __future__ import annotations

import base64
import queue
import threading
from collections.abc import Mapping
from typing import Any

import pytest

from stel.mcp_server.query_log import BufferedQueryLog
from stel.mcp_server.service import ContextServiceError, _decode_cursor


def _cursor(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii").rstrip("=")


@pytest.mark.parametrize(
    "cursor",
    [
        _cursor("[" * 3000),
        "!!!not-base64!!!",
        _cursor("not json"),
        _cursor("[1, 2]"),
    ],
    ids=["deeply-nested", "bad-base64", "bad-json", "not-an-object"],
)
def test_an_undecodable_cursor_is_invalid_request_whatever_the_decoder_raised(
    cursor: str,
) -> None:
    """MCP-17: nested `[` inside the 4,096-character limit raises
    RecursionError from the JSON parser; the caller was told `internal`,
    `retryable: true` rather than that the cursor is invalid."""
    with pytest.raises(ContextServiceError) as excinfo:
        _decode_cursor(cursor)

    assert excinfo.value.code.value == "invalid_request"


class _RacingQueue(queue.Queue[Any]):
    """Closes the log from another thread at the instant a row is enqueued.

    That is the interleaving the audit's MCP-20 script forces: `submit` has
    passed its closed check and is about to enqueue when `close` runs.
    """

    def __init__(self, maxsize: int, close: Any) -> None:
        super().__init__(maxsize=maxsize)
        self._close = close
        self._raced = False
        self.closer: threading.Thread | None = None

    def put_nowait(self, item: Any) -> None:
        if item is not None and not self._raced:
            self._raced = True
            self.closer = threading.Thread(target=self._close)
            self.closer.start()
            # Unfixed, `close` completes here and its sentinel goes in first.
            # Fixed, it blocks on the lock `submit` holds until the row is in.
            self.closer.join(timeout=0.3)
        super().put_nowait(item)


def test_a_row_submit_accepted_is_written_or_counted_when_close_races_it() -> None:
    """MCP-20: a row that passed the closed check landed behind the sentinel,
    so it was neither written nor counted in `dropped_rows`."""
    written: list[Mapping[str, Any]] = []

    def record(rows: list[Mapping[str, Any]]) -> None:
        written.extend(rows)

    log = BufferedQueryLog(
        record, max_rows_per_flush=100, flush_interval_seconds=60.0
    )
    racing = _RacingQueue(10, lambda: log.close(timeout_seconds=5))
    log._queue = racing

    log.submit({"logged_at": "raced"})
    assert racing.closer is not None
    racing.closer.join(timeout=10)

    assert len(written) + log.dropped_rows == 1
