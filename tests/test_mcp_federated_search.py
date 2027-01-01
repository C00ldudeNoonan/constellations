"""One search over a personal store and its group's server (issue #1020, ADR-0082).

`test_mcp_upstream.py` covers the client and the catalog. This covers the calls
that ask the group something: the merged search, the calls addressed to the
group alone, what is sent, what is not, and what the personal log keeps.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest

pytest.importorskip("fastmcp")

from mcp import Client

from stel.append_log import QUERY_LOG_SCHEMA
from stel.config.profile import McpUpstreamConfig
from stel.mcp_server.authorization import TrustedHeaderPrincipalResolver
from stel.mcp_server.contracts import (
    AppliedEntityScope,
    BusinessFilter,
    EntityScope,
    GetContextLineageRequest,
    GetDocumentRequest,
    GetDocumentResponse,
    GetEntityNeighborsRequest,
    GetEntityNeighborsResponse,
    LineageReferenceType,
    MCPErrorCode,
    ScopeReport,
    SearchContextRequest,
    SearchContextResponse,
    SearchContextResult,
    ToolError,
)
from stel.mcp_server.federation import interleave
from stel.mcp_server.server import create_mcp_server
from stel.mcp_server.service import ContextServerSettings, ContextService
from stel.mcp_server.upstream import HttpGroupContext, UpstreamFailure
from stel.search import SearchError
from stel.transcripts.context_calls import parse_context_call
from stel.transcripts.events import ContextCall, ContextRead
from tests.support_group_context import (
    CHUNK_ALLOWED_1,
    CONTEXT_ALLOWED_1,
    CONTEXT_ALLOWED_2,
    DOC_ALLOWED,
    GROUP_TOKEN,
    VERSION_ALLOWED,
    FakeGroupContext,
    ScriptedServer,
    TwoHitSearch,
    group_hit,
    group_server,
    personal_service,
    rpc_result,
    send_json,
    tool_result,
)
from tests.support_mcp_client import in_process
from tests.support_mcp_wire import FakeRepository, _fixture_rows

TOKEN_ENV = "DISTINCTIVE_GROUP_TOKEN_NAME"
ENTITY = "9" * 32
UNREACHABLE = ToolError(
    code=MCPErrorCode.CAPABILITY_UNAVAILABLE, message="unreachable", retryable=True
)

# ─── the merge ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("personal", "group", "limit", "order"),
    [
        (3, 3, 6, "p1 g1 p2 g2 p3 g3"),
        (3, 3, 3, "p1 g1 p2"),
        (1, 3, 10, "p1 g1 g2 g3"),
        (3, 1, 10, "p1 g1 p2 p3"),
        (0, 2, 10, "g1 g2"),
        # A group that ignores the limit still only fills what is left of it.
        (1, 9, 4, "p1 g1 g2 g3"),
    ],
)
def test_two_lists_alternate_and_the_longer_one_fills_the_rest(
    personal: int, group: int, limit: int, order: str
) -> None:
    merged = interleave(
        [group_hit(number) for number in range(1, personal + 1)],
        [group_hit(number) for number in range(1, group + 1)],
        limit=limit,
    )

    assert " ".join(f"{(hit.scope or '?')[0]}{hit.scope_rank}" for hit in merged) == order
    assert [hit.rank for hit in merged] == list(range(1, len(merged) + 1))


def test_no_score_moves_a_hit_and_personal_wins_a_tie() -> None:
    merged = interleave(
        [group_hit(1, score=0.01)], [group_hit(2, score=9000.0)], limit=2
    )

    assert [(hit.scope, hit.score) for hit in merged] == [
        ("personal", 0.01),
        ("group", 9000.0),
    ]


def test_a_groups_own_ranks_order_its_hits_and_number_nothing() -> None:
    """Out of order, repeated and starting at 0: none of it may put a second
    group hit before the first personal one."""
    merged = interleave(
        [group_hit(1, rank=3), group_hit(2, rank=7)],
        [group_hit(12, rank=5), group_hit(10, rank=0), group_hit(11, rank=0)],
        limit=10,
    )

    assert [(hit.snippet, hit.scope_rank) for hit in merged] == [
        ("hit 1", 1),
        ("hit 10", 1),
        ("hit 2", 2),
        ("hit 11", 2),
        ("hit 12", 3),
    ]


def test_a_hit_the_merge_cut_is_counted_with_its_document() -> None:
    def hit(number: int, document: int, more: int | None) -> SearchContextResult:
        return group_hit(number, document_id=f"{document:032x}", more_chunks_matched=more)

    merged = interleave(
        [hit(1, 1, 4), hit(2, 1, 4), hit(3, 1, 4)],
        # The same document id on the other side is another document, and an
        # older group server counts nothing.
        [hit(1, 1, None), hit(2, 1, None)],
        limit=2,
    )
    assert [(item.scope, item.more_chunks_matched) for item in merged] == [
        ("personal", 6), ("group", None),
    ]


# ─── a merged search ───────────────────────────────────────────────────────


def _search(service: ContextService, **fields: Any) -> SearchContextResponse:
    try:
        return service.search_context(
            SearchContextRequest.model_validate(
                {"model": "context_search", "query": "inflation"} | fields
            )
        )
    finally:
        service.close()


def _order(response: SearchContextResponse) -> list[tuple[str | None, str]]:
    return [(hit.scope, hit.context_id) for hit in response.results]


def test_a_merged_search_labels_each_hit_and_reports_each_side() -> None:
    applied = AppliedEntityScope(requested_term="Bank", results_excluded=2)
    group = FakeGroupContext(
        search=SearchContextResponse(
            results=(
                # What a group server with an upstream of its own would send.
                group_hit(1, scope="personal", scope_rank=40),
                group_hit(2),
                group_hit(3),
            ),
            degraded=True,
            entity_scope_applied=applied,
            safe_error_code="store_error",
            scopes=(ScopeReport(scope="personal", status="answered"),),
        )
    )
    service = personal_service(group, context_search=TwoHitSearch())

    response = _search(
        service,
        group_model="filings",
        mode="text",
        limit=4,
        candidate_limit=40,
        filters=(BusinessFilter(field="category", value="release"),),
        detail="full",
    )

    assert response.error is None
    assert [
        (hit.rank, hit.scope, hit.scope_rank, hit.context_id) for hit in response.results
    ] == [
        (1, "personal", 1, CONTEXT_ALLOWED_1),
        (2, "group", 1, group_hit(1).context_id),
        (3, "personal", 2, CONTEXT_ALLOWED_2),
        (4, "group", 2, group_hit(2).context_id),
    ]
    own, theirs = response.scopes
    assert own == ScopeReport(
        scope="personal", model="context_search", status="answered", result_count=2
    )
    assert theirs == ScopeReport(
        scope="group",
        model="filings",
        status="answered",
        result_count=3,
        degraded=True,
        entity_scope_applied=applied,
    )
    # The top level describes the personal half, as it did before there was a group.
    assert (response.degraded, response.entity_scope_applied, response.safe_error_code) == (
        False,
        None,
        None,
    )
    # The same question, of the group's model.
    (sent,) = group.asked
    assert sent == SearchContextRequest(
        model="filings",
        query="inflation",
        mode="text",
        limit=4,
        candidate_limit=40,
        filters=(BusinessFilter(field="category", value="release"),),
        detail="full",
    )


def test_a_search_that_names_no_group_model_sends_nothing() -> None:
    group = FakeGroupContext(search=SearchContextResponse(results=(group_hit(1),)))

    response = _search(personal_service(group, context_search=TwoHitSearch()))

    assert group.asked == []
    assert _order(response) == [
        ("personal", CONTEXT_ALLOWED_1),
        ("personal", CONTEXT_ALLOWED_2),
    ]
    assert [hit.scope_rank for hit in response.results] == [None, None]
    assert [(entry.scope, entry.status) for entry in response.scopes] == [
        ("personal", "answered")
    ]


@pytest.mark.parametrize(
    ("fields", "code"),
    [
        ({"model": "no_such_model"}, "not_found_or_denied"),
        ({"limit": 21}, "invalid_request"),
        ({"limit": 5, "candidate_limit": 4}, "invalid_request"),
        ({"filters": (BusinessFilter(field="symbol", value="A"),)}, "capability_unavailable"),
        ({"entity_scope": EntityScope(term="Nowhere")}, "capability_unavailable"),
        ({"scope": "group"}, "invalid_request"),
    ],
    ids=["model", "limit", "candidates", "filter", "entity-scope", "both-forms"],
)
def test_a_request_the_personal_server_refuses_is_not_sent(
    fields: dict[str, Any], code: str
) -> None:
    group = FakeGroupContext()

    response = _search(personal_service(group), group_model="filings", **fields)

    assert response.error is not None
    assert response.error.code.value == code
    assert group.asked == []


def test_a_personal_search_that_fails_sends_nothing() -> None:
    group = FakeGroupContext()
    service = personal_service(
        group, context_search=TwoHitSearch(error=SearchError("not serving"))
    )

    response = _search(service, group_model="filings")

    assert response.error is not None
    assert group.asked == []


@pytest.mark.parametrize(
    "reason",
    [
        UNREACHABLE,
        ToolError(code=MCPErrorCode.MISSING_PRINCIPAL, message="refused the token"),
        # The group's own refusal, of a filter the personal model does declare.
        ToolError(code=MCPErrorCode.INVALID_REQUEST, message="unknown filter 'category'"),
    ],
    ids=["down", "refuses-the-caller", "refuses-a-filter"],
)
def test_a_group_that_does_not_answer_leaves_the_personal_hits_and_says_why(
    reason: ToolError,
) -> None:
    service = personal_service(
        FakeGroupContext(error=reason), context_search=TwoHitSearch()
    )

    response = _search(
        service,
        group_model="filings",
        filters=(BusinessFilter(field="category", value="release"),),
    )

    assert response.error is None
    assert _order(response) == [
        ("personal", CONTEXT_ALLOWED_1),
        ("personal", CONTEXT_ALLOWED_2),
    ]
    assert response.scopes[1] == ScopeReport(
        scope="group", model="filings", status="missing", error=reason
    )


# ─── the personal server's own limits ──────────────────────────────────────


def _limited(group: FakeGroupContext, max_response_bytes: int) -> ContextService:
    return personal_service(
        group,
        context_search=TwoHitSearch(),
        settings=ContextServerSettings(max_response_bytes=max_response_bytes),
    )


def test_two_halves_too_big_together_keep_the_personal_one() -> None:
    """Each fits alone. An error would lose the personal hits, and a cut list
    would be a partial nobody marked."""
    big = SearchContextResponse(results=(group_hit(1, snippet="x" * 4000),))

    response = _search(_limited(FakeGroupContext(search=big), 5000), group_model="filings")

    assert response.error is None
    assert _order(response) == [
        ("personal", CONTEXT_ALLOWED_1),
        ("personal", CONTEXT_ALLOWED_2),
    ]
    assert response.scopes[1].status == "missing"
    assert response.scopes[1].error is not None
    assert response.scopes[1].error.code is MCPErrorCode.RESPONSE_LIMIT


def test_a_reason_that_does_not_fit_costs_its_text_not_the_personal_hits() -> None:
    small = _search(_limited(FakeGroupContext(error=UNREACHABLE), 50_000), group_model="g")
    wordy = ToolError(code=MCPErrorCode.INVALID_REQUEST, message="é" * 500)
    limit = len(small.model_dump_json().encode()) + 400

    response = _search(_limited(FakeGroupContext(error=wordy), limit), group_model="g")

    assert response.error is None
    assert len(response.results) == 2
    assert response.scopes[1].error is not None
    assert response.scopes[1].error.code is MCPErrorCode.INVALID_REQUEST
    assert "é" not in response.scopes[1].error.message


def test_a_personal_half_with_no_room_for_a_group_is_refused_before_it_is_sent() -> None:
    alone = _search(_limited(FakeGroupContext(), 50_000))
    group = FakeGroupContext()

    response = _search(
        _limited(group, len(alone.model_dump_json().encode()) + 10), group_model="g"
    )

    assert response.error is not None
    assert response.error.code is MCPErrorCode.RESPONSE_LIMIT
    assert group.asked == []


def test_the_group_gets_only_the_time_the_personal_half_left() -> None:
    """The request's deadline covers both halves, and expiring loses both."""
    group = FakeGroupContext(timeout_seconds=1.9)
    service = personal_service(
        group,
        context_search=TwoHitSearch(delay=0.5),
        settings=ContextServerSettings(timeout_seconds=2),
    )

    assert _search(service, group_model="filings").error is None

    (within,) = group.within
    assert 0 < within <= 1.3


def test_a_personal_half_that_used_the_time_is_still_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group = FakeGroupContext()
    service = personal_service(group, context_search=TwoHitSearch())
    monkeypatch.setattr(service, "_seconds_to_ask_the_group", lambda _: -0.1)

    response = _search(service, group_model="filings")

    assert response.error is None
    assert len(response.results) == 2
    assert response.scopes[1].error is not None
    assert response.scopes[1].error.code is MCPErrorCode.TIMEOUT
    assert group.asked == []


# ─── a call addressed to the group ─────────────────────────────────────────

Call = Callable[[ContextService], Any]
GROUP_CALLS: dict[str, Call] = {
    "search_context": lambda service: service.search_context(
        SearchContextRequest(model="filings", query="inflation", scope="group")
    ),
    "get_document": lambda service: service.get_document(
        GetDocumentRequest(
            model="filings",
            document_id=DOC_ALLOWED,
            document_version_id=VERSION_ALLOWED,
            cursor="the-groups-own",
            scope="group",
        )
    ),
    "get_context_lineage": lambda service: service.get_context_lineage(
        GetContextLineageRequest(
            model="filings",
            reference_type=LineageReferenceType.CHUNK,
            reference_id=CHUNK_ALLOWED_1,
            scope="group",
        )
    ),
    "get_entity_neighbors": lambda service: service.get_entity_neighbors(
        GetEntityNeighborsRequest(model="filings", entity_id=ENTITY, scope="group")
    ),
}
every_tool = pytest.mark.parametrize("call", GROUP_CALLS.values(), ids=GROUP_CALLS)


def _called(service: ContextService, call: Call) -> Any:
    try:
        return call(service)
    finally:
        service.close()


@every_tool
def test_a_group_failure_is_the_error_of_a_call_with_nothing_else_to_return(
    call: Call,
) -> None:
    assert _called(personal_service(FakeGroupContext(error=UNREACHABLE)), call).error == (
        UNREACHABLE
    )


@every_tool
def test_without_an_upstream_a_group_call_is_refused(call: Call) -> None:
    response = _called(personal_service(None), call)

    assert response.error is not None
    assert response.error.code is MCPErrorCode.CAPABILITY_UNAVAILABLE


def test_without_an_upstream_group_model_is_refused() -> None:
    response = _search(personal_service(None), group_model="filings")

    assert response.error is not None
    assert response.error.code is MCPErrorCode.CAPABILITY_UNAVAILABLE


@every_tool
def test_a_group_call_with_no_local_caller_is_not_sent(call: Call) -> None:
    group = FakeGroupContext()
    service = personal_service(group, principal_resolver=TrustedHeaderPrincipalResolver())

    response = _called(service, call)

    assert response.error is not None
    assert response.error.code is MCPErrorCode.MISSING_PRINCIPAL
    assert group.asked == []


def test_a_group_call_spends_the_local_rate_limit() -> None:
    group = FakeGroupContext()
    service = personal_service(group, settings=ContextServerSettings(max_requests_per_minute=1))

    GROUP_CALLS["search_context"](service)
    response = _called(service, GROUP_CALLS["search_context"])

    assert response.error is not None
    assert response.error.code is MCPErrorCode.BUSY
    assert len(group.asked) == 1


def test_each_side_says_why_its_own_text_channel_matched_nothing() -> None:
    """Two indexes may keep different words, so neither answers for the other
    (issue #1157). A group server from before the field leaves it null."""
    group = FakeGroupContext(
        search=SearchContextResponse(text_no_match_reason="no_searchable_terms")
    )
    service = personal_service(group)
    merged = _search(service, group_model="filings", mode="text")
    older = _search(
        personal_service(FakeGroupContext()), group_model="filings", mode="text"
    )

    assert merged.text_no_match_reason is None
    assert [report.text_no_match_reason for report in merged.scopes] == [
        None, "no_searchable_terms",
    ]
    assert [report.text_no_match_reason for report in older.scopes] == [None, None]


def test_whatever_a_group_calls_its_own_answer_it_is_labelled_group() -> None:
    """A group server may have an upstream itself, and label by its own lights."""
    group = FakeGroupContext(
        search=SearchContextResponse(
            results=(
                group_hit(1, scope="personal", scope_rank=1),
                group_hit(2, scope="group", scope_rank=1),
            ),
            scopes=(
                ScopeReport(scope="personal", status="answered", result_count=1),
                ScopeReport(scope="group", status="answered", result_count=1),
            ),
        ),
        document=GetDocumentResponse(next_cursor="more-of-the-groups", scope="personal"),
        neighbors=GetEntityNeighborsResponse(scope="personal"),
    )
    service = personal_service(group)
    try:
        found = GROUP_CALLS["search_context"](service)
        document = GROUP_CALLS["get_document"](service)
        neighbors = GROUP_CALLS["get_entity_neighbors"](service)
    finally:
        service.close()

    assert [(hit.scope, hit.scope_rank, hit.rank) for hit in found.results] == [
        ("group", None, 1),
        ("group", None, 2),
    ]
    assert found.scopes == (
        ScopeReport(scope="group", model="filings", status="answered", result_count=2),
    )
    assert (document.scope, neighbors.scope) == ("group", "group")
    # The group's cursors go through untouched, in both directions.
    assert document.next_cursor == "more-of-the-groups"
    assert group.asked[1].cursor == "the-groups-own"


# ─── the wire ──────────────────────────────────────────────────────────────


@pytest.fixture
def scripted() -> Iterator[ScriptedServer]:
    server = ScriptedServer()
    try:
        yield server
    finally:
        server.close()


def _client(
    monkeypatch: pytest.MonkeyPatch, url: str, *, timeout_seconds: float = 20
) -> HttpGroupContext:
    monkeypatch.setenv(TOKEN_ENV, GROUP_TOKEN)
    config = McpUpstreamConfig.model_validate(
        {"url": url, "token_env": TOKEN_ENV, "timeout_seconds": timeout_seconds}
    )
    return HttpGroupContext(config, max_response_bytes=256_000)


def test_the_new_arguments_are_never_on_the_wire(
    scripted: ScriptedServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A group server from before them refuses an argument it does not know."""
    scripted.on_call = lambda handler, message: send_json(
        handler, 200, rpc_result(message, tool_result({"schema_version": "mcp_context/v2"}))
    )
    client = _client(monkeypatch, scripted.url)
    service = personal_service(client)
    try:
        # The client keeps the rule itself, whatever a caller hands it.
        client.search_context(
            SearchContextRequest(
                model="filings",
                query="inflation",
                scope="group",
                group_model="other",
                detail="titles",
                snippet_chars=160,
                max_entities=0,
                response_budget_chars=4000,
            ),
            within_seconds=20,
        )
        service.search_context(
            SearchContextRequest(
                model="context_search", query="inflation", group_model="filings"
            )
        )
        for call in GROUP_CALLS.values():
            call(service)
    finally:
        service.close()

    sent = [call["message"]["params"] for call in scripted.calls()]
    assert [params["name"] for params in sent] == [
        "search_context", "search_context", *GROUP_CALLS,
    ]
    assert [sorted(params["arguments"]) for params in sent] == [
        ["detail", "filters", "limit", "mode", "model", "query", "schema_version"],
        ["detail", "filters", "limit", "mode", "model", "query", "schema_version"],
        ["detail", "filters", "limit", "mode", "model", "query", "schema_version"],
        [
            "cursor", "document_id", "document_version_id", "limit", "model",
            "schema_version",
        ],
        ["model", "reference_id", "reference_type", "schema_version"],
        ["entity_id", "hops", "limit", "model", "relation_types", "schema_version"],
    ]
    assert {params["arguments"]["model"] for params in sent} == {"filings"}
    # `titles` is newer than some groups too (ADR-0109).
    assert sent[0]["arguments"]["detail"] == "lean"


def test_grouping_is_sent_only_when_asked_for(
    scripted: ScriptedServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older group server refuses both arguments, so a search that uses
    neither must not carry them (#1156)."""
    scripted.on_call = lambda handler, message: send_json(
        handler, 200, rpc_result(message, tool_result({"schema_version": "mcp_context/v2"}))
    )
    client = _client(monkeypatch, scripted.url)
    request = SearchContextRequest(model="filings", query="q", mode="text")
    for update in (
        {}, {"max_chunks_per_document": 1}, {"group_by": "chunk"},
    ):
        assert client.search_context(
            request.model_copy(update=update), within_seconds=20
        ).error is None

    sent = [call["message"]["params"]["arguments"] for call in scripted.calls()]
    names = ("max_chunks_per_document", "group_by")
    assert [{name: item[name] for name in names if name in item} for item in sent] == [
        {}, {"max_chunks_per_document": 1}, {"group_by": "chunk"},
    ]


class _NewerRequest(SearchContextRequest):
    """A request with an argument that this version's own server does not know."""

    from_the_future: int = 1


def test_an_older_group_server_refuses_and_the_personal_hits_stay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stel's real server, asked with an argument it does not know, stands for a
    group server older than `max_chunks_per_document`."""
    with group_server(json_response=True) as (url, _):
        client = _client(monkeypatch, url)
        request = _NewerRequest(model="context_search", query="inflation")
        unexplained = client.search_context(request, within_seconds=20)
        capped = request.model_copy(update={"max_chunks_per_document": 1})
        explained = client.search_context(capped, within_seconds=20)
        service = personal_service(client, context_search=TwoHitSearch())
        try:
            merged = service.search_context(
                capped.model_copy(update={"group_model": "context_search"})
            )
        finally:
            service.close()

    assert unexplained.error == UpstreamFailure.NOT_THE_CONTRACT.value
    assert explained.error == UpstreamFailure.ARGUMENTS_REFUSED.value
    assert explained.error is not None and not explained.error.retryable
    assert merged.error is None
    assert [hit.scope for hit in merged.results] == ["personal"]
    assert merged.scopes[-1].status == "missing"
    assert merged.scopes[-1].error == UpstreamFailure.ARGUMENTS_REFUSED.value


def test_the_client_keeps_to_the_time_it_is_given(
    scripted: ScriptedServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripted.on_call = lambda *_: time.sleep(8)
    client = _client(monkeypatch, scripted.url)
    started = time.monotonic()

    response = client.search_context(
        SearchContextRequest(model="filings", query="inflation"), within_seconds=1
    )

    assert time.monotonic() - started < 5
    assert response.error is not None
    assert response.error.code is MCPErrorCode.TIMEOUT


# ─── the query log ─────────────────────────────────────────────────────────

GROUP_COLUMNS = ("scope", "group_model", "group_result_count", "group_error_code")


def _logged(
    group: FakeGroupContext | None, call: Call, *, search: Any = None
) -> dict[str, Any]:
    repository = FakeRepository(_fixture_rows(), capture_query_text=True)
    _called(
        personal_service(
            group, repository=repository, context_search=search or TwoHitSearch()
        ),
        call,
    )
    (row,) = repository.logged
    assert set(row) == set(QUERY_LOG_SCHEMA)
    return dict(row)


def _merged_call(service: ContextService) -> Any:
    return service.search_context(
        SearchContextRequest(
            model="context_search", query="inflation", group_model="filings"
        )
    )


def _personal_call(service: ContextService) -> Any:
    return service.search_context(
        SearchContextRequest(model="context_search", query="inflation")
    )


def test_the_group_columns_say_what_the_group_did() -> None:
    answering = FakeGroupContext(search=SearchContextResponse(results=(group_hit(1),)))
    failing = FakeGroupContext(error=UNREACHABLE)

    def columns(group: FakeGroupContext | None, call: Call) -> tuple[Any, ...]:
        row = _logged(group, call)
        return tuple(row[name] for name in GROUP_COLUMNS)

    forwarded = GROUP_CALLS["search_context"]
    assert columns(None, _personal_call) == (None, None, None, None)
    assert columns(answering, _personal_call) == ("personal", None, None, None)
    assert columns(answering, _merged_call) == ("personal", "filings", 1, None)
    assert columns(failing, _merged_call) == (
        "personal", "filings", None, "capability_unavailable",
    )
    assert columns(answering, forwarded) == ("group", "filings", 1, None)
    assert columns(failing, forwarded) == (
        "group", "filings", None, "capability_unavailable",
    )


def test_the_other_columns_of_a_merged_search_are_the_personal_half() -> None:
    varying = {*GROUP_COLUMNS, "logged_at", "elapsed_ms"}
    group = FakeGroupContext(search=SearchContextResponse(results=(group_hit(1),)))

    alone = _logged(None, _personal_call)
    merged = _logged(group, _merged_call)

    assert {k: v for k, v in merged.items() if k not in varying} == {
        k: v for k, v in alone.items() if k not in varying
    }


@pytest.mark.parametrize("error", [None, UNREACHABLE], ids=["no-hits", "failed"])
@every_tool
def test_a_group_call_is_no_evidence_about_this_index(
    call: Call, error: ToolError | None
) -> None:
    """Nothing here was searched, so the row is not a zero-result question, not
    a failure of this server's, and names none of the group's ids."""
    row = _logged(FakeGroupContext(error=error), call)

    assert row["model_name"] is None
    assert row["group_model"] == "filings"
    for outcome in ("result_count", "zero_results", "error_code", "target_id", "elapsed_ms"):
        assert row[outcome] is None, outcome
    assert row["returned_chunk_ids"] == []


def test_a_group_call_this_server_refuses_is_logged_as_its_own_refusal() -> None:
    row = _logged(
        FakeGroupContext(),
        lambda service: service.search_context(
            SearchContextRequest(
                model="filings", query="inflation", scope="group", group_model="other"
            )
        ),
    )

    assert row["error_code"] == "invalid_request"
    assert (row["scope"], row["model_name"], row["group_model"]) == ("group", None, "filings")
    assert (row["group_result_count"], row["group_error_code"]) == (None, None)


def test_nothing_the_group_said_reaches_the_log() -> None:
    said = "distinctive-group-text"
    hit = group_hit(7, snippet=said)
    for group in (
        FakeGroupContext(search=SearchContextResponse(results=(hit,))),
        FakeGroupContext(error=UNREACHABLE.model_copy(update={"message": said})),
    ):
        for call in (_merged_call, GROUP_CALLS["search_context"]):
            written = json.dumps(_logged(group, call), default=str)
            assert said not in written
            assert hit.chunk_id not in written


# ─── end to end ────────────────────────────────────────────────────────────


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_a_real_group_server_answers_every_tool_and_the_converter_reads_the_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An MCP client, a personal server, and stel's own server on loopback as
    the group. What came back is then read as a transcript would hold it: the
    labels are what tells the two sides' ids apart there (#1017)."""
    search = {"model": "context_search", "query": "inflation"}
    document = {
        "model": "context_search",
        "document_id": DOC_ALLOWED,
        "document_version_id": VERSION_ALLOWED,
        "limit": 1,
    }
    calls: list[tuple[str, dict[str, Any]]] = [
        ("search_context", search | {"group_model": "context_search"}),
        ("get_document", document),
        ("get_document", document | {"scope": "group"}),
        (
            "get_context_lineage",
            {
                "model": "context_search",
                "reference_type": "chunk",
                "reference_id": CHUNK_ALLOWED_1,
                "scope": "group",
            },
        ),
        (
            "get_entity_neighbors",
            {"model": "context_search", "entity_id": ENTITY, "scope": "group"},
        ),
    ]
    with group_server(json_response=True) as (url, group_repository):
        service = personal_service(
            _client(monkeypatch, url), context_search=TwoHitSearch()
        )
        try:
            app = in_process(create_mcp_server(service, transport="stdio"))
            async with Client(app, raise_exceptions=True) as session:
                replies = [
                    (tool, arguments, (await session.call_tool(tool, arguments)).structured_content)
                    for tool, arguments in calls
                ]
                # The group's cursor is accepted back by the group.
                rest = (
                    await session.call_tool(
                        "get_document",
                        document
                        | {"scope": "group", "cursor": replies[2][2]["next_cursor"]},
                    )
                ).structured_content
        finally:
            service.close()

    merged = replies[0][2]
    assert merged is not None and merged["error"] is None
    # The group's grants decided its half: its index also holds a hidden hit.
    assert [
        (hit["rank"], hit["scope"], hit["scope_rank"], hit["context_id"])
        for hit in merged["results"]
    ] == [
        (1, "personal", 1, CONTEXT_ALLOWED_1),
        (2, "group", 1, CONTEXT_ALLOWED_1),
        (3, "personal", 2, CONTEXT_ALLOWED_2),
    ]
    assert rest is not None
    assert [chunk["context_id"] for chunk in rest["chunks"]] == [CONTEXT_ALLOWED_2]
    # Six calls, one of which asked only the personal side.
    assert {row["principal_id"] for row in group_repository.logged} == {"alice"}
    assert len(group_repository.logged) == 5

    read = [
        parse_context_call(f"mcp__notes__{tool}", arguments, reply, capture_query=False)
        for tool, arguments, reply in replies
    ]
    assert isinstance(read[0], ContextCall)
    assert read[0].returned_context_scopes == ("personal", "group", "personal")
    assert [record.scope for record in read[1:] if isinstance(record, ContextRead)] == [
        "personal", "group", "group", "group",
    ]
