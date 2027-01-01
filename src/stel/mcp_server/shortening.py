"""Making a search response shorter because its caller asked (issue #1154).

Pure, and always last: rows are shortened and dropped only after authorization,
withdrawal, entity scope and `limit` have decided which rows there are, so
nothing here can change that, or count a row the caller may not see.

A group's hits are shortened here too, on the server that received the call,
and the group is never told (ADR-0109).
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Mapping

from .contracts import (
    JsonValue,
    SearchContextRequest,
    SearchContextResponse,
    SearchContextResult,
)

# The declared attribute a `titles` row takes its title from.
TITLE_ATTRIBUTE = "title"


def shortened(
    hit: SearchContextResult, request: SearchContextRequest
) -> SearchContextResult:
    """`hit` with no more in it than `request` asked for."""
    if request.detail == "titles":
        return SearchContextResult(
            rank=hit.rank,
            score=hit.score,
            document_id=hit.document_id,
            document_version_id=hit.document_version_id,
            context_id=hit.context_id,
            chunk_id=hit.chunk_id,
            title=_title(hit.attributes),
            citation=hit.citation,
            scope=hit.scope,
            scope_rank=hit.scope_rank,
            more_chunks_matched=hit.more_chunks_matched,
        )
    # Sliced as text, so a character is never split; the server's byte cap has
    # been applied already and still holds.
    snippet = hit.snippet[: request.snippet_chars]
    return hit.model_copy(
        update={
            "snippet": snippet,
            "snippet_truncated": hit.snippet_truncated or snippet != hit.snippet,
            "entities": hit.entities[: request.max_entities],
        }
    )


def _title(attributes: Mapping[str, JsonValue]) -> str | None:
    """The title the model declares `returned: true`, or None. Never one read
    from the row behind the hit, which the model may have withheld (ADR-0008)."""
    title = attributes.get(TITLE_ATTRIBUTE)
    return title if isinstance(title, str) and title.strip() else None


def with_rows_dropped(
    response: SearchContextResponse, *, fits: Callable[[SearchContextResponse], bool]
) -> SearchContextResponse:
    """`response` without as few of its last rows as make it fit.

    With no row left it may still not fit: what is around the rows is not cut.
    """
    rows = response.results

    def without_last(count: int) -> SearchContextResponse:
        return response.model_copy(
            update={
                "results": rows[: len(rows) - count],
                "truncated": count > 0,
                "rows_dropped": count,
            }
        )

    dropped = bisect_left(
        range(len(rows)), True, key=lambda count: fits(without_last(count))
    )
    return without_last(dropped)
