"""Token counts and model names, shared by the harness parsers (issue #1094).

A count that was not recorded is None and stays None through every sum: a total
that left a reply out would read as a smaller session, not as an unknown one.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from typing import NamedTuple

from .contract import LANGUAGE_MODEL_PATTERN, TranscriptUsage

_LANGUAGE_MODEL = re.compile(LANGUAGE_MODEL_PATTERN)


class ReplyTokens(NamedTuple):
    """The tokens of one reply; see `contract.TranscriptUsage`."""

    output: int | None
    new_input: int | None
    cache_read: int | None

    def largest(self, other: ReplyTokens) -> ReplyTokens:
        """The larger of each count, for two records of one reply."""
        return ReplyTokens(*(_larger(a, b) for a, b in zip(self, other, strict=True)))

    def since(self, earlier: ReplyTokens) -> ReplyTokens | None:
        """What this running total added to `earlier`, or None when a count
        went down, which means the total was started again."""
        added = [
            None if now is None or before is None else now - before
            for now, before in zip(self, earlier, strict=True)
        ]
        if any(count is not None and count < 0 for count in added):
            return None
        return ReplyTokens(*added)


def token_count(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def total_usage(replies: Iterable[ReplyTokens]) -> TranscriptUsage | None:
    """The sum of `replies`, or None when nothing was recorded."""
    counted = list(replies)
    if not counted:
        return None
    output, new_input, cache_read = (_sum(column) for column in zip(*counted, strict=True))
    if output is None and new_input is None and cache_read is None:
        return None
    return TranscriptUsage(
        output_tokens=output, new_input_tokens=new_input, cache_read_tokens=cache_read
    )


def language_models(names: Iterable[str]) -> tuple[str, ...] | None:
    """The names shaped like a model's, sorted, or None when there are none."""
    return tuple(sorted(name for name in names if _LANGUAGE_MODEL.fullmatch(name))) or None


def _larger(a: int | None, b: int | None) -> int | None:
    known = [count for count in (a, b) if count is not None]
    return max(known, default=None)


def _sum(column: Iterable[int | None]) -> int | None:
    total = 0
    for count in column:
        if count is None:
            return None
        total += count
    return total
