"""Merging a personal and a group result list into one (issue #1020, ADR-0082).

Pure: no service, store or upstream is reached from here, and no score is read.
Two indexes' scores do not share a scale, so position is all the merge uses.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from .contracts import ContextScope, SearchContextResult


def interleave(
    personal: Sequence[SearchContextResult],
    group: Sequence[SearchContextResult],
    *,
    limit: int,
) -> tuple[SearchContextResult, ...]:
    """Personal 1, group 1, personal 2, ... up to `limit`.

    This is reciprocal rank fusion over lists that share no hit: nothing sums,
    so the order is position in a hit's own list and then the tie rule,
    personal first. When one side runs out the other fills the rest.

    Each hit keeps its `score`, takes its side's `scope` whatever it carried,
    and moves its position to `scope_rank`; `rank` becomes the merged position.
    A hit cut here joins its document's `more_chunks_matched`, where counted.
    """
    merged = sorted(
        (*_positioned(personal, "personal"), *_positioned(group, "group")),
        key=_merged_order,
    )
    cut = Counter((hit.scope, hit.document_id) for hit in merged[limit:])
    return tuple(
        hit.model_copy(
            update={
                "rank": rank,
                "more_chunks_matched": (
                    None
                    if hit.more_chunks_matched is None
                    else hit.more_chunks_matched + cut[(hit.scope, hit.document_id)]
                ),
            }
        )
        for rank, hit in enumerate(merged[:limit], start=1)
    )


def _merged_order(hit: SearchContextResult) -> tuple[int, bool]:
    assert hit.scope_rank is not None  # `_positioned` set it
    return hit.scope_rank, hit.scope == "group"


def _positioned(
    hits: Sequence[SearchContextResult], scope: ContextScope
) -> list[SearchContextResult]:
    """One side's hits in its own rank order, numbered from 1.

    Numbered by position, not copied from `rank`: a server drops hits its
    caller may not read and leaves the gap, and another server's numbers are
    not to be trusted to start at 1 or to differ.
    """
    return [
        hit.model_copy(update={"scope": scope, "scope_rank": position})
        for position, hit in enumerate(sorted(hits, key=lambda hit: hit.rank), start=1)
    ]
