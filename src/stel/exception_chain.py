"""Walking the exceptions behind an exception."""

from __future__ import annotations

from collections.abc import Iterator


def exception_chain(error: BaseException) -> Iterator[BaseException]:
    """`error` and every exception behind it, including one hidden by `from None`."""
    pending: list[BaseException] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.extend(
            link for link in (current.__cause__, current.__context__) if link is not None
        )


def release_frames(error: BaseException) -> None:
    """Drop the tracebacks behind `error`, so that keeping it keeps nothing else.

    A traceback holds every frame it passed through, and a frame its locals: an
    adapter among them leaves a DuckDB file open after the run has ended.
    """
    for link in exception_chain(error):
        link.__traceback__ = None
