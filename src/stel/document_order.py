"""Ordering ranked chunks so that one long document does not fill the page.

Pure, and generic over the item: index search orders store rows with it, and the
MCP service orders the hits that are left after it dropped some (ADR-0036,
ADR-0110). `key` says which document an item belongs to; `document_key` builds one.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Sequence


def document_key(document_id: object, record_id: str) -> tuple[str, str]:
    """Which document a chunk belongs to. One without a document id is its own.

    Tagged so a record id can never collide with a document id.
    """
    if isinstance(document_id, str) and document_id:
        return ("document", document_id)
    return ("record", record_id)


def take_turns[T](documents: Sequence[Sequence[T]]) -> list[T]:
    """Every document's best chunk, then every document's second, and so on."""
    return [
        chunks[depth]
        for depth in range(max(map(len, documents), default=0))
        for chunks in documents
        if depth < len(chunks)
    ]


def interleave_documents[T](ranked: Sequence[T], key: Callable[[T], Hashable]) -> list[T]:
    """`ranked` with documents in the order of their best chunk, taking turns."""
    documents: dict[Hashable, list[T]] = {}
    for item in ranked:
        documents.setdefault(key(item), []).append(item)
    return take_turns(list(documents.values()))


def page_by_document[T](
    ranked: Sequence[T],
    key: Callable[[T], Hashable],
    *,
    limit: int,
    max_chunks_per_document: int | None,
) -> tuple[list[T], list[T]]:
    """The first `limit` items, at most so many of one document, and the items
    of the documents on that page that did not get on it."""
    page: list[T] = []
    rest: list[T] = []
    taken: Counter[Hashable] = Counter()
    for item in ranked:
        document = key(item)
        full = (
            max_chunks_per_document is not None
            and taken[document] >= max_chunks_per_document
        )
        if len(page) == limit or full:
            rest.append(item)
            continue
        page.append(item)
        taken[document] += 1
    return page, [item for item in rest if taken[key(item)]]
