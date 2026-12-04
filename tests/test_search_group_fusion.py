"""Group results are fused by document rank, not by native score (#778)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from stel.search import (
    SearchError,
    SearchMode,
    SearchOutcome,
    SearchProvenance,
    SearchRequest,
    SearchResult,
    _fuse_group_results,
    _member_outcome,
)


def _result(record: str, document: str, member: str, score: float) -> SearchResult:
    return SearchResult(
        record_id=record,
        document_id=document,
        chunk_id=record,
        rank=1,
        score=score,
        raw_score=score,
        raw_score_kind="distance",
        text={},
        metadata={},
        display={},
        contributing_ranks={},
        provenance=SearchProvenance(
            project="p", model=member, unique_id=member, target="t", store_type="fake",
            logical_collection=member, physical_collection=member, generation=member,
            upstream="upstream", embedding=None,
        ),
    )


def test_document_rank_fusion_is_stable_and_preserves_member_generation() -> None:
    ranked = {
        "a": [_result("a1", "doc-a", "a", 0.01), _result("a2", "doc-a", "a", 99)],
        "b": [_result("b1", "doc-b", "b", 999), _result("b2", "doc-a", "b", 9999)],
    }
    result = _fuse_group_results(ranked, limit=3)
    assert [item.record_id for item in result] == ["a1", "b1", "a2"]
    assert [item.rank for item in result] == [1, 2, 3]
    assert [item.provenance.generation for item in result] == ["a", "b", "a"]
    assert all(item.raw_score is None for item in result)
    reversed_input = dict(reversed(list(ranked.items())))
    assert result == _fuse_group_results(reversed_input, limit=3)


def test_missing_document_id_fails_instead_of_fusing_at_chunk_grain() -> None:
    hit = replace(_result("a1", "doc-a", "a", 1), document_id=None)
    with pytest.raises(SearchError, match="without a document ID"):
        _fuse_group_results({"a": [hit]}, limit=1)


class _ChunkMember:
    """A member whose ranking is chunk grain: `_search` cut at the caller's limit."""

    def __init__(self, member: str, chunks: list[tuple[str, str]]) -> None:
        self.member = member
        self.chunks = chunks
        self.limits: list[int] = []

    def search(self, session: object, request: SearchRequest, **_: object) -> SearchOutcome:
        self.limits.append(request.limit)
        rows = self.chunks[: request.limit]
        return SearchOutcome(
            tuple(_result(record, document, self.member, 1.0) for record, document in rows),
            False,
            None,
        )


def _member_results(
    monkeypatch: pytest.MonkeyPatch, member: _ChunkMember, mode: SearchMode, limit: int
) -> tuple[SearchResult, ...]:
    monkeypatch.setattr("stel.search._search", member.search)
    request = SearchRequest(model=member.member, vector=(1.0,), mode=mode, limit=limit)
    nothing: Any = None
    outcome = _member_outcome(
        nothing, request, policy_filters=(), timings=nothing, pinned=nothing
    )
    return outcome.results


@pytest.mark.parametrize("mode", [SearchMode.VECTOR, SearchMode.TEXT])
def test_clustered_chunks_do_not_hide_a_members_second_document(
    monkeypatch: pytest.MonkeyPatch, mode: SearchMode
) -> None:
    """Issue #883: a member whose best chunks all sit in document A showed
    ['A', 'C', 'A'] at limit 3, and its document B never reached the fusion."""
    first = _ChunkMember("m1", [("a1", "A"), ("a2", "A"), ("a3", "A"), ("b1", "B")])
    second = _ChunkMember("m2", [("c1", "C")])
    ranked = {
        "m1": _member_results(monkeypatch, first, mode, 3),
        "m2": _member_results(monkeypatch, second, mode, 3),
    }
    fused = _fuse_group_results(ranked, limit=3)
    assert [item.document_id for item in fused] == ["A", "C", "B"]


def test_a_member_is_asked_again_only_until_it_is_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    member = _ChunkMember("m1", [("a1", "A"), ("a2", "A"), ("a3", "A"), ("a4", "A")])
    results = _member_results(monkeypatch, member, SearchMode.VECTOR, 2)
    assert len(results) == 4
    assert member.limits == [2, 8]


def test_hybrid_member_is_queried_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hybrid already returns a document-interleaved list (#883)."""
    member = _ChunkMember("m1", [("a1", "A"), ("a2", "A"), ("a3", "A"), ("b1", "B")])
    _member_results(monkeypatch, member, SearchMode.HYBRID, 3)
    assert member.limits == [3]
