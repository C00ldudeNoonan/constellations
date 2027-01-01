"""One long document does not fill a text or vector page (issue #1156, ADR-0110)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pyarrow as pa
import pytest

from stel.config.model import (
    ModelConfig,
    SearchConfig,
    SearchFullTextConfig,
    SearchQueryConfig,
    SearchVectorConfig,
)
from stel.search import (
    SearchError,
    SearchGrouping,
    SearchMode,
    SearchOutcome,
    SearchProvenance,
    SearchRequest,
    SearchResult,
    _execute_query,
    _group_page,
    _member_outcome,
    _page_of_results,
    _ScoredRow,
    _search_group,
    _to_result,
)
from stel.sharing.hidden import NOTHING_WITHDRAWN, Withdrawn
from stel.timing import PhaseTimings

# One long report ranks first seven times over, as in the issue.
CROWDED = ["a1", "a2", "a3", "a4", "b1", "a5", "a6", "a7", "b2", "c1"]
SINGLE = [SearchMode.TEXT, SearchMode.VECTOR]


class _Store:
    """Both legs return `chunks`, best first; a chunk's document is its letter."""

    def __init__(self, chunks: Sequence[str]) -> None:
        self.chunks = chunks
        self.limits: list[int] = []

    def _page(self, limit: int, predicates: Sequence[Any], column: str) -> pa.Table:
        self.limits.append(limit)
        excluded = {value for item in predicates for value in item.value}
        rows = [c for c in self.chunks if c not in excluded and c[0] not in excluded]
        return pa.Table.from_pylist(
            [
                {"chunk_id": chunk, "document_id": chunk[0], column: float(position)}
                for position, chunk in enumerate(rows[:limit])
            ]
        )

    def vector_search(
        self, collection: str, vector: Any, *, limit: int, predicates: Sequence[Any], **_: Any
    ) -> pa.Table:
        return self._page(limit, predicates, "_distance")

    def text_search(
        self, collection: str, query: str, *, limit: int, predicates: Sequence[Any], **_: Any
    ) -> pa.Table:
        return self._page(limit, predicates, "_score")


def _model(document_id_field: str | None = "document_id") -> ModelConfig:
    return ModelConfig(
        name="chunk_search",
        materialization="incremental",
        search=SearchConfig(
            id_field="chunk_id",
            document_id_field=document_id_field,
            text_fields=("text",),
            vector=SearchVectorConfig(field="embedding", dimensions=2, embedding="inherit"),
            full_text=SearchFullTextConfig(fields=("text",)),
            query=SearchQueryConfig(modes=frozenset({"hybrid", "text", "vector"})),
        ),
    )


def _ranked(
    request: SearchRequest,
    store: _Store,
    *,
    document_id_field: str | None = "document_id",
    withdrawn: Withdrawn = NOTHING_WITHDRAWN,
    candidates: int = 50,
) -> list[_ScoredRow]:
    return _execute_query(
        _model(document_id_field),
        store,
        "chunk_search",
        request,
        (1.0, 0.0),
        (),
        candidates,
        ("chunk_id", "document_id"),
        PhaseTimings(),
        withdrawn,
    )


def _request(mode: SearchMode, **fields: Any) -> SearchRequest:
    return SearchRequest(model="chunk_search", query="q", vector=(1.0, 0.0), mode=mode, **fields)


def _provenance(model: str = "chunk_search") -> SearchProvenance:
    return SearchProvenance(
        project="p", model=model, unique_id=model, target="t", store_type="fake",
        logical_collection=model, physical_collection=model, generation="g",
        upstream="u", embedding=None,
    )


def _results(rows: Sequence[_ScoredRow], document_id_field: str | None) -> list[SearchResult]:
    return [
        _to_result(
            _model(document_id_field), row, rank=rank,
            included_fields=("chunk_id", "document_id"), provenance=_provenance(),
        )
        for rank, row in enumerate(rows, 1)
    ]


def _page(
    request: SearchRequest, *, document_id_field: str | None = "document_id", **kwargs: Any
) -> list[tuple[str, int | None]]:
    rows = _ranked(request, _Store(CROWDED), document_id_field=document_id_field, **kwargs)
    page, _ = _page_of_results(_results(rows, document_id_field), (), request)
    assert [hit.rank for hit in page] == list(range(1, len(page) + 1))
    return [(hit.record_id, hit.more_chunks_matched) for hit in page]


@pytest.mark.parametrize("mode", SINGLE)
def test_every_document_shows_its_best_chunk_before_any_shows_a_second(mode: SearchMode) -> None:
    rows = _ranked(_request(mode), _Store(CROWDED))

    assert [row.record_id for row in rows] == [
        "a1", "b1", "c1", "a2", "b2", "a3", "a4", "a5", "a6", "a7",
    ]
    # The store's own score and place stay with the chunk: only the order moved.
    assert rows[1].contributing_ranks == {("text:text" if mode == "text" else "vector"): 5}
    assert rows[1].score == 1 / 5
    assert rows[1].raw_score == 4.0


@pytest.mark.parametrize("mode", SINGLE)
def test_group_by_chunk_and_an_index_without_documents_keep_the_store_order(
    mode: SearchMode,
) -> None:
    by_chunk = _request(mode, group_by=SearchGrouping.CHUNK)
    assert [row.record_id for row in _ranked(by_chunk, _Store(CROWDED))] == CROWDED

    assert _page(_request(mode, limit=3), document_id_field=None) == [
        ("a1", None), ("a2", None), ("a3", None),
    ]


def test_a_single_leg_search_asks_the_store_for_what_one_leg_of_hybrid_does() -> None:
    legs: dict[SearchMode, list[int]] = {}
    for mode in SearchMode:
        store = _Store(CROWDED)
        _ranked(_request(mode), store, candidates=40)
        legs[mode] = store.limits
    assert legs == {
        SearchMode.TEXT: [40], SearchMode.VECTOR: [40], SearchMode.HYBRID: [40, 40],
    }


def test_a_hit_says_how_many_chunks_of_its_document_were_left_out() -> None:
    assert _page(_request(SearchMode.TEXT, limit=4)) == [
        ("a1", 5), ("b1", 1), ("c1", 0), ("a2", 5),
    ]
    assert _page(_request(SearchMode.TEXT, limit=2, group_by=SearchGrouping.CHUNK)) == [
        ("a1", 5), ("a2", 5),
    ]


@pytest.mark.parametrize("mode", list(SearchMode))
def test_the_cap_holds_in_every_mode_and_may_shorten_the_page(mode: SearchMode) -> None:
    assert _page(_request(mode, limit=10, max_chunks_per_document=1)) == [
        ("a1", 6), ("b1", 1), ("c1", 0),
    ]
    assert [name for name, _ in _page(_request(mode, max_chunks_per_document=2))] == [
        "a1", "b1", "c1", "a2", "b2",
    ]


def test_the_cap_fills_the_page_from_other_documents_in_chunk_order() -> None:
    request = _request(
        SearchMode.TEXT, limit=4, max_chunks_per_document=2, group_by=SearchGrouping.CHUNK
    )
    assert [name for name, _ in _page(request)] == ["a1", "a2", "b1", "b2"]


def test_a_withdrawn_chunk_is_not_counted() -> None:
    request = _request(SearchMode.TEXT, limit=1)
    assert _page(request) == [("a1", 6)]
    assert _page(request, withdrawn=Withdrawn(frozenset({"a3", "a5"}))) == [("a1", 4)]


def test_hybrid_ranks_scores_and_returns_what_it_did() -> None:
    """The exact rows of 0.36.0 for these legs."""
    rows = _ranked(_request(SearchMode.HYBRID), _Store(CROWDED))

    assert [(row.record_id, round(row.score, 9)) for row in rows] == [
        ("a1", 1.0), ("b1", 0.983870968), ("c1", 0.968253968),
        ("a2", 1.0), ("b2", 0.983870968),
        ("a3", 1.0), ("a4", 1.0), ("a5", 1.0), ("a6", 1.0), ("a7", 1.0),
    ]
    assert rows[2].contributing_ranks == {"text": 10, "vector": 10}


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"max_chunks_per_document": 0}, "at least 1"),
        ({"max_chunks_per_document": True}, "at least 1"),
        ({"group_by": "page"}, "group_by is invalid"),
        ({"group_by": "chunk", "mode": SearchMode.HYBRID}, "hybrid search always ranks documents"),
    ],
)
def test_a_request_that_makes_no_sense_is_refused(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _request(**({"mode": SearchMode.TEXT} | fields))


# --- search groups ------------------------------------------------------------


def _member(*chunks: str, held_back: Sequence[str] = ()) -> SearchOutcome:
    def hits(names: Sequence[str]) -> tuple[SearchResult, ...]:
        rows = [_ScoredRow(name, {"document_id": name[0]}, 1.0, None, None, {}) for name in names]
        return tuple(_results(rows, "document_id"))

    return SearchOutcome(hits(chunks), False, None, held_back=hits(held_back))


def test_a_group_counts_and_caps_over_its_members_together() -> None:
    outcomes = {
        "old": _member("a1", "b1", held_back=["a2", "a3"]),
        "new": _member("a4", "a2", "c1"),
    }

    def page(**fields: Any) -> tuple[list[tuple[str, int | None]], list[str]]:
        results, held_back = _group_page(outcomes, _request(SearchMode.TEXT, **fields))
        return (
            [(hit.record_id, hit.more_chunks_matched) for hit in results],
            sorted(hit.record_id for hit in held_back),
        )

    # `a2` is one chunk, though one member returned it and the other held it back.
    first_page = [("a4", 3), ("b1", 0), ("c1", 0)]
    assert page(limit=3) == (first_page, ["a1", "a2", "a3"])
    assert page(limit=10, max_chunks_per_document=1) == (first_page, ["a1", "a2", "a3"])


@pytest.mark.parametrize("mode", list(SearchMode))
def test_a_group_asks_its_members_as_it_did_before(
    monkeypatch: pytest.MonkeyPatch, mode: SearchMode
) -> None:
    """Its fusion orders a document's chunks by their place in the store's own
    ranking, and only its merged page may be capped."""
    asked: list[SearchRequest] = []

    def answer(session: Any, request: SearchRequest, **_: Any) -> SearchOutcome:
        asked.append(request)
        return _member("a1")

    monkeypatch.setattr("stel.search._search", answer)
    nothing: Any = None
    _member_outcome(
        nothing, _request(mode, max_chunks_per_document=1),
        policy_filters=(), timings=nothing, pinned=nothing,
    )
    grouping = SearchGrouping.DOCUMENT if mode == SearchMode.HYBRID else SearchGrouping.CHUNK
    assert [(item.max_chunks_per_document, item.group_by) for item in asked] == [(None, grouping)]


def test_a_group_refuses_to_rank_by_chunk() -> None:
    nothing: Any = None
    with pytest.raises(SearchError, match="search group, which always ranks documents"):
        _search_group(
            nothing, _request(SearchMode.TEXT, group_by=SearchGrouping.CHUNK), [nothing],
            max_fanout=1, policy_filters=(), timings=PhaseTimings(),
        )
