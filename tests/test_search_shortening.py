"""What a caller can ask `search_context` to leave out (issue #1154, ADR-0109).

Every argument here only shortens. So the tests are about what must not move: the
response to a call that asks for nothing, which rows a caller gets, and what a row
of any level still says about where it came from.
"""
from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import Any

import pytest

pytest.importorskip("fastmcp")

from stel.config.profile import McpUpstreamConfig
from stel.mcp_server.contracts import (
    CitationDescriptor,
    ContextEntity,
    GetDocumentRequest,
    MCPErrorCode,
    SearchContextRequest,
    SearchContextResponse,
)
from stel.mcp_server.service import ContextServerSettings, ContextService
from stel.mcp_server.upstream import HttpGroupContext
from stel.search import SearchOutcome
from tests.support_group_context import (
    CONTEXT_ALLOWED_1,
    CONTEXT_ALLOWED_2,
    GROUP_TOKEN,
    FakeGroupContext,
    ScriptedServer,
    TwoHitSearch,
    group_hit,
    personal_service,
    rpc_result,
    send_json,
    tool_result,
)
from tests.support_mcp_wire import FakeRepository, _fixture_rows

TITLED = {"title": "Prices in July", "section": "Économie"}

# Recorded from the code before these arguments existed, plus the two fields that
# every response has gained since: `text_no_match_reason` (#1157) and
# `more_chunks_matched` (#1156).
DEFAULT_RESPONSE = (
    '{"schema_version":"mcp_context/v2","results":[{"rank":1,"score":1.0,'
    '"document_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",'
    '"document_version_id":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",'
    '"context_id":"cccccccccccccccccccccccccccccccc",'
    '"chunk_id":"dddddddddddddddddddddddddddddddd",'
    '"snippet":"Consumer prices slowed while inflation remained above target. '
    'The release also revised the prior month.","snippet_truncated":false,'
    '"source_version":"v2","entities":[{"namespace":"economic_data","name":"series",'
    '"entity_id":"99999999999999999999999999999999",'
    '"entity_key":[["string","CPIAUCSL"]],'
    '"dbt_unique_id":"semantic_model.economic_data.series",'
    '"relationship_type":"applies_to","confidence":null}],'
    '"citation":{"source_uri":'
    '"https://example.test/releases/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",'
    '"chunk_index":0,"page_number":1,"section_path":["Economic releases"],'
    '"char_start":0,"char_end":103,"speaker":null,"start_seconds":null,'
    '"end_seconds":null,"extra":{"format":"release"}},"interval":null,'
    '"freshness":null,"lineage":null,'
    '"attributes":{"title":"Prices in July","section":"Économie"},'
    '"matched_terms":[],"served_model":"context_search","served_generation":"g-test",'
    '"scope":null,"scope_rank":null,"more_chunks_matched":1}],"detail":"lean",'
    '"degraded":false,'
    '"entity_scope_applied":null,"safe_error_code":null,'
    '"text_no_match_reason":null,"error":null,"scopes":[]}'
)


class _Found(TwoHitSearch):
    """Both readable chunks, with these declared attributes."""

    def __init__(self, attributes: Mapping[str, Any]) -> None:
        super().__init__()
        self._attributes = attributes
        self.searches = 0

    def execute(self, *args: Any, **kwargs: Any) -> SearchOutcome:
        self.searches += 1
        outcome = super().execute(*args, **kwargs)
        return replace(
            outcome,
            results=tuple(
                replace(hit, metadata=dict(self._attributes)) for hit in outcome.results
            ),
        )


def _search(service: ContextService, **fields: Any) -> SearchContextResponse:
    try:
        return service.search_context(
            SearchContextRequest.model_validate(
                {"model": "context_search", "query": "inflation", "mode": "text"} | fields
            )
        )
    finally:
        service.close()


def _personal(
    *,
    attributes: Mapping[str, Any] = TITLED,
    text: str | None = None,
    **options: Any,
) -> ContextService:
    rows = dict(_fixture_rows())
    if text is not None:
        rows = {
            relation: tuple(
                {**row, "text": text} if "text" in row else row for row in relation_rows
            )
            for relation, relation_rows in rows.items()
        }
    return personal_service(
        None, repository=FakeRepository(rows), context_search=_Found(attributes), **options
    )


def _size(response: SearchContextResponse) -> int:
    return len(response.model_dump_json())


def _rows(response: SearchContextResponse) -> list[dict[str, Any]]:
    return json.loads(response.model_dump_json())["results"]


# ─── asking for nothing ────────────────────────────────────────────────────


def test_a_call_that_asks_for_nothing_gets_the_bytes_it_always_did() -> None:
    assert _search(_personal(), limit=1).model_dump_json() == DEFAULT_RESPONSE


# ─── snippets and entities ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("chars", "snippet", "truncated"),
    [
        (0, "", True),
        (3, "né🙂", True),
        (6, "né🙂 ok", False),
        (60, "né🙂 ok", False),
        (None, "né🙂 ok", False),
    ],
)
def test_a_snippet_is_cut_in_characters_never_inside_one(
    chars: int | None, snippet: str, truncated: bool
) -> None:
    (hit, _) = _search(_personal(text="né🙂 ok"), snippet_chars=chars).results

    assert (hit.snippet, hit.snippet_truncated) == (snippet, truncated)


def test_the_servers_byte_cap_holds_under_a_longer_snippet_chars() -> None:
    service = _personal(
        text="🙂" * 100, settings=ContextServerSettings(max_snippet_bytes=66)
    )

    hit = _search(service, snippet_chars=60).results[0]

    # 66 bytes is 16 and a half of these.
    assert (hit.snippet, hit.snippet_truncated) == ("🙂" * 16, True)


@pytest.mark.parametrize(
    "asked",
    [{"snippet_chars": 65}, {"max_entities": 3}, {"response_budget_chars": 5001}],
    ids=lambda asked: next(iter(asked)),
)
def test_more_than_the_servers_own_cap_is_refused_before_searching(
    asked: dict[str, int],
) -> None:
    found = _Found(TITLED)
    service = personal_service(
        None,
        context_search=found,
        settings=ContextServerSettings(
            max_snippet_bytes=64, max_entities_per_context=2, max_response_bytes=5000
        ),
    )

    response = _search(service, **asked)

    ((name, value),) = asked.items()
    assert response.error is not None
    assert response.error.code is MCPErrorCode.INVALID_REQUEST
    assert response.error.message == f"{name} must not exceed {value - 1}"
    assert found.searches == 0


# ─── titles ────────────────────────────────────────────────────────────────


def test_a_titles_row_is_what_opens_the_document_and_nothing_else() -> None:
    service = _personal()
    response = service.search_context(
        SearchContextRequest(
            model="context_search", query="inflation", mode="text", detail="titles"
        )
    )
    row = _rows(response)[0]
    document = service.get_document(
        GetDocumentRequest(
            model="context_search",
            document_id=row["document_id"],
            document_version_id=row["document_version_id"],
        )
    )
    service.close()

    assert response.detail == "titles"
    assert set(row) == {
        "rank", "score", "document_id", "document_version_id", "context_id", "chunk_id",
        "title", "citation", "more_chunks_matched",
    }  # fmt: skip
    assert row["title"] == "Prices in July"
    assert None not in row["citation"].values()
    assert row["citation"]["source_uri"].startswith("https://example.test/releases/")
    assert document.error is None
    assert row["chunk_id"] in {chunk.chunk_id for chunk in document.chunks}


@pytest.mark.parametrize("attributes", [{}, {"title": " "}, {"title": 7}, {"title": None}])
def test_a_model_with_no_usable_title_answers_null_not_a_made_up_one(
    attributes: dict[str, Any],
) -> None:
    row = _rows(_search(_personal(attributes=attributes), detail="titles"))[0]

    assert row["title"] is None
    assert row["citation"]["source_uri"]


# ─── the budget ────────────────────────────────────────────────────────────


def test_a_budget_drops_rows_from_the_end_and_says_how_many() -> None:
    whole = _search(_personal(), response_budget_chars=200_000)
    assert (len(whole.results), whole.truncated, whole.rows_dropped) == (2, False, 0)

    exact = _search(_personal(), response_budget_chars=_size(whole))
    short = _search(_personal(), response_budget_chars=_size(whole) - 1)
    none = _search(_personal(), response_budget_chars=1)

    assert exact == whole
    assert [hit.context_id for hit in short.results] == [CONTEXT_ALLOWED_1]
    assert (short.truncated, short.rows_dropped) == (True, 1)
    assert (none.results, none.truncated, none.rows_dropped) == ((), True, 2)
    assert none.error is None


def test_a_row_the_caller_may_not_see_is_not_counted_as_dropped() -> None:
    """The index finds three; one is another tenant's."""

    class WithHidden(TwoHitSearch):
        def execute(self, *args: Any, **kwargs: Any) -> SearchOutcome:
            outcome = super().execute(*args, **kwargs)
            first = outcome.results[0]
            hidden = [
                row["context_id"]
                for rows in _fixture_rows().values()
                for row in rows
                if row.get("tenant_id") != "research" and "text" in row
            ]
            assert hidden
            return replace(
                outcome,
                results=(
                    *outcome.results,
                    *(replace(first, record_id=context_id) for context_id in hidden),
                ),
            )

    response = _search(
        personal_service(None, context_search=WithHidden()), response_budget_chars=1
    )

    assert response.rows_dropped == 2


def test_with_a_budget_a_response_over_the_servers_size_limit_is_cut_not_refused() -> None:
    settings = ContextServerSettings(max_response_bytes=3000)

    refused = _search(_personal(text="é" * 400, settings=settings))
    cut = _search(_personal(text="é" * 400, settings=settings), response_budget_chars=3000)

    assert refused.error is not None
    assert refused.error.code is MCPErrorCode.RESPONSE_LIMIT
    assert cut.error is None
    assert (len(cut.results), cut.rows_dropped) == (1, 1)
    assert len(cut.model_dump_json().encode()) <= 3000


def test_the_query_log_says_what_was_asked_and_keeps_what_was_found() -> None:
    def logged(**fields: Any) -> dict[str, Any]:
        repository = FakeRepository(_fixture_rows())
        _search(
            personal_service(None, repository=repository, context_search=_Found(TITLED)),
            **fields,
        )
        (row,) = repository.logged
        return dict(row)

    names = (
        "detail", "snippet_chars", "max_entities", "response_budget_chars", "rows_dropped",
    )  # fmt: skip
    plain = logged()
    short = logged(
        detail="titles", snippet_chars=160, max_entities=0, response_budget_chars=1
    )

    assert [plain[name] for name in names] == ["lean", None, None, None, None]
    assert [short[name] for name in names] == ["titles", 160, 0, 1, 2]
    # Not a question the index could not answer.
    assert short["zero_results"] is False
    for name in ("result_count", "returned_chunk_ids", "top_score"):
        assert short[name] == plain[name], name
    assert TITLED["title"] not in json.dumps(short, default=str)


# ─── a group's rows ────────────────────────────────────────────────────────

# What `search_context` took before these arguments did.
OLDER_ARGUMENTS = {
    "model", "query", "mode", "limit", "candidate_limit", "filters", "entity_scope",
    "detail", "scope", "group_model", "schema_version",
}  # fmt: skip

ENTITY = ContextEntity(
    namespace="n",
    name="e",
    entity_id="9" * 32,
    entity_key="k",
    dbt_unique_id=None,
    relationship_type="mentions",
    confidence=None,
)


def _long_group_hit(number: int, **fields: Any) -> Any:
    return group_hit(
        number,
        snippet="g" * 900,
        entities=(ENTITY, ENTITY),
        attributes={"title": f"Group note {number}"},
        citation=CitationDescriptor(source_uri=f"notes/{number}.md"),
        **fields,
    )


@pytest.fixture
def older_group(monkeypatch: pytest.MonkeyPatch) -> Iterator[HttpGroupContext]:
    """A group server that refuses what an older stel refuses, over HTTP."""
    server = ScriptedServer()

    def answer(handler: Any, message: Any) -> None:
        arguments = message["params"]["arguments"]
        known = set(arguments) <= OLDER_ARGUMENTS and arguments["detail"] in {"lean", "full"}
        found = SearchContextResponse(results=(_long_group_hit(1), _long_group_hit(2)))
        result = (
            tool_result(json.loads(found.model_dump_json()))
            if known
            else {"content": [{"type": "text", "text": "invalid"}], "isError": True}
        )
        send_json(handler, 200, rpc_result(message, result))

    server.on_call = answer
    monkeypatch.setenv("GROUP_TOKEN_FOR_THIS_TEST", GROUP_TOKEN)
    try:
        yield HttpGroupContext(
            McpUpstreamConfig.model_validate(
                {"url": server.url, "token_env": "GROUP_TOKEN_FOR_THIS_TEST"}
            ),
            max_response_bytes=256_000,
        )
    finally:
        server.close()


@pytest.mark.parametrize(
    "side",
    [{"group_model": "filings"}, {"scope": "group", "model": "filings"}],
    ids=["merged", "alone"],
)
def test_an_older_group_still_answers_and_its_rows_are_short(
    older_group: HttpGroupContext, side: dict[str, str]
) -> None:
    def group_rows(**fields: Any) -> list[dict[str, Any]]:
        service = personal_service(older_group, context_search=_Found(TITLED))
        response = _search(service, **side, **fields)
        assert response.error is None
        assert response.scopes[-1].status == "answered"
        assert response.detail == fields.get("detail", "lean")
        return [row for row in _rows(response) if row["scope"] == "group"]

    lean = group_rows(snippet_chars=20, max_entities=1, response_budget_chars=50_000)
    titles = group_rows(detail="titles")

    assert [(r["snippet"], r["snippet_truncated"], len(r["entities"])) for r in lean] == [
        ("g" * 20, True, 1)
    ] * 2
    assert [row["title"] for row in titles] == ["Group note 1", "Group note 2"]
    assert titles[0]["citation"] == {"source_uri": "notes/1.md"}
    assert not {"snippet", "entities", "attributes"} & set(titles[0])


def test_a_budget_is_spent_on_the_merged_list_from_its_end() -> None:
    """Over the server's own size limit too, which without a budget costs the
    whole of the group's half."""
    group = FakeGroupContext(
        search=SearchContextResponse(results=(_long_group_hit(1), _long_group_hit(2)))
    )

    def merged(**fields: Any) -> SearchContextResponse:
        service = personal_service(
            group,
            context_search=_Found(TITLED),
            settings=ContextServerSettings(max_response_bytes=5000),
        )
        return _search(service, group_model="filings", **fields)

    without = merged()
    within = merged(response_budget_chars=5000)

    assert without.scopes[1].status == "missing"
    assert within.scopes[1].status == "answered"
    assert [hit.scope for hit in within.results] == ["personal", "group", "personal"]
    assert within.results[2].context_id == CONTEXT_ALLOWED_2
    assert (within.truncated, within.rows_dropped) == (True, 1)
