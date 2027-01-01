# No `from __future__ import annotations`: FastMCP reads a tool's type hints to
# find its injected `Context`, and `Context` is imported inside
# `create_mcp_server` (the `mcp` extra is optional), so the annotations have to
# be evaluated where it is in scope rather than looked up later by name.
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from ..interactive_auth import refuse_interactive_auth
from ..optional_dependencies import import_optional_dependency
from .authorization import serving_request
from .contracts import (
    MCP_CONTEXT_SCHEMA_VERSION,
    BusinessFilter,
    EntityScope,
    GetContextLineageRequest,
    GetContextLineageResponse,
    GetDocumentRequest,
    GetDocumentResponse,
    GetEntityNeighborsRequest,
    GetEntityNeighborsResponse,
    GetSharingPolicyRequest,
    GetSharingPolicyResponse,
    LineageReferenceType,
    ListContextModelsRequest,
    ListContextModelsResponse,
    SearchContextRequest,
    SearchContextResponse,
)
from .grants import DEFAULT_GRANT_TTL_SECONDS
from .service import CallerInfo, ContextServerSettings, ContextService


def _caller_info(context: Any, transport: str | None) -> CallerInfo:
    """Identify the caller of the request being served (issue #528).

    Read from the `Context` the SDK injects into the tool: in SDK v2 that is
    the only route to the request, the ambient contextvar v1 offered being
    gone. `Context` parameters are excluded from a tool's input schema, so the
    tool contract is untouched.

    Best-effort by construction, and absent stays absent. The client's identity
    is optional in the protocol -- the handshake's `clientInfo` on older
    protocol versions, nothing at all from a client that does not send it --
    and every field here is nullable. A log row that cannot say who called is
    still worth more than a failed query, and inventing a name for a client
    that gave none would poison the one column #528 exists to measure.
    """
    request_context = context.request_context
    params = request_context.session.client_params
    info = None if params is None else params.client_info
    request_id = request_context.request_id
    return CallerInfo(
        request_id=None if request_id is None else str(request_id),
        client_name=None if info is None else info.name,
        client_version=None if info is None else info.version,
        transport=transport,
    )


SERVER_INSTRUCTIONS = (
    "Read-only governed document context. Use dbt MCP, not this server, "
    "for semantic-layer metrics."
)


def create_mcp_server(
    service: ContextService,
    token_verifier: Any = None,
    *,
    issuer_url: str | None = None,
    public_url: str | None = None,
    transport: str | None = None,
    lifespan: Any = None,
) -> Any:
    """Build the FastMCP server for `service` (ALE-960).

    A `fastmcp.FastMCP` rather than the SDK's own `MCPServer`, so the same
    object `stel mcp serve` runs is one the FastMCP Gateway can import and
    serve (see `gateway.py`). Both sit on the official SDK v2 underneath; the
    tool surface and the wire contract are pinned by `test_mcp_wire_compat.py`.

    `lifespan` is the server-lifetime hook; `gateway.py` passes one that warms
    the service at startup and closes it at shutdown, which `_run` does around
    the transport instead.
    """
    fastmcp = import_optional_dependency(
        "fastmcp",
        extra="mcp",
        feature="stel MCP serving",
    )
    # Local on purpose, and named `Context` so the tool signatures below read
    # as FastMCP documents them; see the note at the top of this module.
    Context = fastmcp.Context
    lowlevel = import_optional_dependency(
        "mcp.server.lowlevel.server", extra="mcp", feature="stel MCP serving"
    )
    app = fastmcp.FastMCP(
        "stel",
        instructions=SERVER_INSTRUCTIONS,
        # When present, the bearer token is verified before any tool runs and
        # the result exposed to `AccessTokenPrincipalResolver` (issue #392).
        # Absent, the server is unauthenticated and only a trusted proxy in
        # front can supply identity. It is also the source of the RFC 9728
        # discovery metadata (issue #464). See `_auth_provider`.
        auth=_auth_provider(
            token_verifier, issuer_url=issuer_url, public_url=public_url
        ),
        lifespan=lifespan,
        # Keep each tool's `$defs` and `$ref`s, as the SDK's server published
        # them: FastMCP inlines them by default, which changes every input
        # schema on the wire (`test_mcp_wire_compat.py`).
        dereference_schemas=False,
        # A crash in a tool reaches the client as `Error calling tool <name>`
        # and nothing of the exception, as on the SDK's server: native
        # exception text can carry warehouse or provider detail, which must not
        # cross the boundary (AGENTS.md). FastMCP's default sends `str(error)`.
        # A deliberate `ToolError` and a bad argument still say what is wrong.
        mask_error_details=True,
    )
    # FastMCP advertises `listChanged` for tools, prompts and resources because
    # its components can change at run time. stel's never do and it sends no
    # change notification, so the handshake says so, as it did on the SDK's
    # server: a client should not wait on a notification that cannot come.
    app._mcp_server.notification_options = lowlevel.NotificationOptions()

    @app.tool()
    def list_context_models(
        ctx: Context,
        limit: int = 20,
        cursor: str | None = None,
        schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION,
    ) -> ListContextModelsResponse:
        """List only the governed context models available to the caller.

        When this server also reads a group's context server, its own models
        come first and then the group's, each labelled by `scope` (`personal`
        or `group`), and `scopes` says whether each side answered.
        """
        with serving_request(ctx.request_context):
            return service.list_context_models(
                ListContextModelsRequest(
                    schema_version=schema_version,
                    limit=limit,
                    cursor=cursor,
                ),
                caller=_caller_info(ctx, transport),
            )

    @app.tool()
    def search_context(
        ctx: Context,
        model: str,
        query: str,
        mode: Literal["vector", "text", "hybrid"] = "hybrid",
        limit: int = 10,
        candidate_limit: int | None = None,
        filters: list[BusinessFilter] | None = None,
        entity_scope: EntityScope | None = None,
        detail: Literal["titles", "lean", "full"] = "lean",
        snippet_chars: Annotated[int, Field(ge=0)] | None = None,
        max_entities: Annotated[int, Field(ge=0)] | None = None,
        response_budget_chars: Annotated[int, Field(ge=1)] | None = None,
        scope: Literal["personal", "group"] = "personal",
        group_model: str | None = None,
        max_chunks_per_document: int | None = None,
        group_by: Literal["document", "chunk"] = "document",
        schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION,
    ) -> SearchContextResponse:
        """Search an available context model with caller-derived authorization.

        `candidate_limit` is how many candidates each retrieval mode fetches
        before fusion, not how many results come back — that stays `limit`.
        Unset, it scales with `limit`.

        Results give every document's best chunk before any document's second.
        `max_chunks_per_document` caps how many one document may take; 1 is one
        result per document, and a page can then be shorter than `limit`.
        `more_chunks_matched` on a hit says at least how many more chunks of its
        document matched and were left out: read them with `get_document`.
        `group_by: "chunk"` turns the alternation off for a `text` or `vector`
        search, so the best chunks come first whatever document they are in.

        `filters` use the operators advertised by `list_context_models`.
        An `array[string]` field accepts only `array_contains_any`, with a
        nonempty array of values; a row matches if it shares any value.

        `entity_scope` restricts results to chunks linked to declared
        vocabulary terms: `{"class": "central_bank"}` for every term of a
        class or its subclasses, or `{"term": "Federal Reserve", "expand": "narrower"}` for one
        term and the terms beneath it. A model's declared terms are published
        as its `entity_types`. Expansion is off unless asked for, and every
        scoped response reports what the scope resolved to in
        `entity_scope_applied`, with each result's `matched_terms` naming the
        term it actually matched — so a hit reached through the hierarchy is
        never indistinguishable from an exact one.

        `detail` is `titles`, `lean` (the default) or `full`. Lean results
        carry the passage, its ids, `citation`, `entities` and `attributes`;
        `full` adds each result's `interval`, `freshness` and `lineage`. For
        one chunk's lineage without paying for it on every result, call
        `get_context_lineage`. `titles` is for choosing what to open with
        `get_document`: rank, score, ids, `title` and `citation`. `title` is
        null when the model declares none; go by `citation.source_uri` then.

        Rough cost of one result, in characters: `titles` 400; `lean` 850, plus
        its snippet (up to 2,000), plus 200 for each entity (up to 50); `full`
        900 more than `lean`. To pay for less of a `lean` or `full` result:

        - `snippet_chars` cuts each snippet to that many characters; 0 sends
          none. 300 is usually enough to pick a document.
        - `max_entities` keeps at most that many entities on each result; 0
          sends none.
        - `response_budget_chars` drops results from the end until the whole
          response has at most that many characters. `truncated` then says
          whether any were dropped and `rows_dropped` how many.

        Each can only ask for less than the server would send; one above the
        server's own limit is an `invalid_request`.

        `scope` and `group_model` are for a personal server that also reads a
        group's context server; `list_context_models` labels each model with
        its `scope`. By default the question stays on this server, and a server
        with no group refuses both as `capability_unavailable`.
        Either of these sends the query text, the filters and `entity_scope` to
        the group's server, which may record them:

        - `group_model` names a group model to ask the same question of. The
          two lists come back as one, alternating personal and group by rank
          with personal first, so about half of it is personal however strong
          either side's hits are. Each hit says its `scope` and its
          `scope_rank` there; a `score` compares only with scores of the same
          `scope`. Filters must be valid for `model` too.
        - `scope: "group"` says that `model` is the group's, and searches the
          group alone, in the group's own ranking.

        `scopes` says whether each side answered. When the group did not, its
        entry is `missing` with the reason and the hits are personal only.
        """
        with serving_request(ctx.request_context):
            return service.search_context(
                SearchContextRequest(
                    schema_version=schema_version,
                    model=model,
                    query=query,
                    mode=mode,
                    limit=limit,
                    candidate_limit=candidate_limit,
                    filters=tuple(filters or ()),
                    entity_scope=entity_scope,
                    detail=detail,
                    snippet_chars=snippet_chars,
                    max_entities=max_entities,
                    response_budget_chars=response_budget_chars,
                    scope=scope,
                    group_model=group_model,
                    max_chunks_per_document=max_chunks_per_document,
                    group_by=group_by,
                ),
                caller=_caller_info(ctx, transport),
            )

    @app.tool()
    def get_document(
        ctx: Context,
        model: str,
        document_id: str,
        document_version_id: str,
        limit: int = 20,
        cursor: str | None = None,
        scope: Literal["personal", "group"] = "personal",
        schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION,
    ) -> GetDocumentResponse:
        """Fetch one authorized document version as bounded, paginated chunks.

        For a hit or model labelled `scope: "group"`, pass `scope: "group"`:
        the ids are sent to the group's context server, which answers. Pass a
        `cursor` back with the same `scope`.
        """
        with serving_request(ctx.request_context):
            return service.get_document(
                GetDocumentRequest(
                    schema_version=schema_version,
                    model=model,
                    document_id=document_id,
                    document_version_id=document_version_id,
                    limit=limit,
                    cursor=cursor,
                    scope=scope,
                ),
                caller=_caller_info(ctx, transport),
            )

    @app.tool()
    def get_context_lineage(
        ctx: Context,
        model: str,
        reference_type: LineageReferenceType,
        reference_id: str,
        scope: Literal["personal", "group"] = "personal",
        schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION,
    ) -> GetContextLineageResponse:
        """Trace one authorized document, context, chunk, or search result.

        For a hit or model labelled `scope: "group"`, pass `scope: "group"`:
        the id is sent to the group's context server, which answers.
        """
        with serving_request(ctx.request_context):
            return service.get_context_lineage(
                GetContextLineageRequest(
                    schema_version=schema_version,
                    model=model,
                    reference_type=reference_type,
                    reference_id=reference_id,
                    scope=scope,
                ),
                caller=_caller_info(ctx, transport),
            )

    @app.tool()
    def get_entity_neighbors(
        ctx: Context,
        model: str,
        entity_id: str | None = None,
        term: str | None = None,
        hops: int = 1,
        relation_types: list[str] | None = None,
        as_of: datetime | None = None,
        limit: int = 25,
        scope: Literal["personal", "group"] = "personal",
        schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION,
    ) -> GetEntityNeighborsResponse:
        """What an entity is related to, and through which cited passages.

        Name the start entity with exactly one of `entity_id` (the id
        `search_context` and `get_context_lineage` return in `entities`) or
        `term` (a declared vocabulary label; one declared in two vocabularies is
        refused). Returns typed edges up to `hops` (1 to 3) away. Each edge names
        its `source` (where the walk reached it from) and `target` (where it
        leads), whether the fact points `outgoing`, `incoming` or is
        `undirected`, its validity `interval`, and the `citation` of the passage
        that asserts it.

        `relation_types` keeps only those relation types. `as_of` (a
        timezone-aware instant) keeps only edges whose interval holds then,
        `valid_from <= as_of < valid_to`; an edge with unknown validity is left
        out when `as_of` is set and reported with its unknown interval when not.

        An edge is returned, and walked through, only if the caller may read the
        passage that asserts it, and any passage it names as an end
        (a `stel`/`context_record`, keyed `context:<context_id>`, which
        `get_context_lineage` takes). `limit` caps the edges across all hops;
        `truncated` is true when authorized edges were withheld to honor it, and
        a hub entity too large to scan is refused with a limit error rather than
        returned incomplete.

        For a hit or model labelled `scope: "group"`, pass `scope: "group"`:
        the entity id or term is sent to the group's context server, which
        answers from its own edges. A walk never crosses from one side to the
        other.
        """
        with serving_request(ctx.request_context):
            return service.get_entity_neighbors(
                GetEntityNeighborsRequest(
                    schema_version=schema_version,
                    model=model,
                    entity_id=entity_id,
                    term=term,
                    hops=hops,
                    relation_types=tuple(relation_types or ()),
                    as_of=as_of,
                    limit=limit,
                    scope=scope,
                ),
                caller=_caller_info(ctx, transport),
            )

    @app.tool()
    def get_sharing_policy(
        ctx: Context,
        schema_version: Literal["mcp_context/v2"] = MCP_CONTEXT_SCHEMA_VERSION,
    ) -> GetSharingPolicyResponse:
        """The rules this group has set for what people may share with it.

        Read-only, and about sharing only: it does not say what you may search
        or read, and nothing can be shared through this server. `stel share`
        calls it on a person's own machine.

        `policy` is the `sharing_policy/v1` document the server was started
        with and `policy_version` its hash. When there is none to use, both are
        null and `problem` says why: `missing`, `invalid` or `unreadable`.
        """
        with serving_request(ctx.request_context):
            return service.get_sharing_policy(
                GetSharingPolicyRequest(schema_version=schema_version),
                caller=_caller_info(ctx, transport),
            )

    return app


NETWORK_TRANSPORTS = ("streamable-http", "sse")


def serve_stdio(
    project_dir: Path,
    *,
    target: str | None = None,
    profiles_dir: Path | None = None,
    grants_relation: str | None = None,
    grant_ttl_seconds: float | None = None,
    enforce_warehouse_identity: bool = False,
    settings: ContextServerSettings | None = None,
) -> None:
    # Nobody can complete a browser sign-in for a served process (#365).
    refuse_interactive_auth()
    service = ContextService.from_project(
        project_dir,
        target=target,
        profiles_dir=profiles_dir,
        grants_relation=grants_relation,
        grant_ttl_seconds=(
            DEFAULT_GRANT_TTL_SECONDS if grant_ttl_seconds is None else grant_ttl_seconds
        ),
        enforce_warehouse_identity=enforce_warehouse_identity,
        settings=settings,
    )
    try:
        _reject_slow_upstream(service)
    except ValueError:
        service.close()
        raise
    _run(service, transport="stdio")


def serve_network(
    project_dir: Path,
    *,
    transport: str,
    host: str,
    port: int,
    principal_resolver: Any,
    token_verifier: Any = None,
    issuer_url: str | None = None,
    public_url: str | None = None,
    target: str | None = None,
    profiles_dir: Path | None = None,
    grants_relation: str | None = None,
    grant_ttl_seconds: float | None = None,
    enforce_warehouse_identity: bool = False,
    settings: ContextServerSettings | None = None,
) -> None:
    """Serve over a network transport with a per-request principal resolver.

    `principal_resolver` is required and has no default, deliberately. The
    environment resolver is correct for stdio — the operator running the
    process *is* the principal — and inverted over a network, where it would
    collapse every caller into whichever identity the process started with.
    The failure is silent: policy filters still apply, just the wrong ones, so
    the server answers confidently out of someone else's tenant. Making the
    parameter required means that mistake cannot be made by omission
    (issue #392).
    """
    service = network_service(
        project_dir,
        transport=transport,
        principal_resolver=principal_resolver,
        token_verifier=token_verifier,
        target=target,
        profiles_dir=profiles_dir,
        grants_relation=grants_relation,
        grant_ttl_seconds=grant_ttl_seconds,
        enforce_warehouse_identity=enforce_warehouse_identity,
        settings=settings,
    )
    _run(
        service,
        transport=transport,
        token_verifier=token_verifier,
        issuer_url=issuer_url,
        public_url=public_url,
        host=host,
        port=port,
    )


def network_service(
    project_dir: Path,
    *,
    transport: str,
    principal_resolver: Any,
    token_verifier: Any,
    target: str | None,
    profiles_dir: Path | None,
    grants_relation: str | None,
    grant_ttl_seconds: float | None,
    enforce_warehouse_identity: bool,
    settings: ContextServerSettings | None,
) -> ContextService:
    """The service a network transport serves, after refusing a wrong identity.

    Shared by `serve_network` and the gateway entrypoint (`gateway.py`), so
    neither can build a many-caller server whose identity is process-wide,
    whose tokens are verified and then ignored, or that opens a browser for a
    sign-in nobody is watching.
    """
    if transport not in NETWORK_TRANSPORTS:
        raise ValueError(
            f"Unknown network transport {transport!r}; expected one of "
            f"{', '.join(NETWORK_TRANSPORTS)}"
        )
    _reject_process_wide_identity(principal_resolver, transport)
    _reject_unverified_token_identity(principal_resolver, token_verifier)
    # Nobody can complete a browser sign-in for a served process (#365). Here
    # rather than in each caller, so the gateway, which reaches this without
    # `stel mcp serve`, refuses it too (ALE-1069).
    refuse_interactive_auth()
    service = ContextService.from_project(
        project_dir,
        target=target,
        profiles_dir=profiles_dir,
        grants_relation=grants_relation,
        grant_ttl_seconds=(
            DEFAULT_GRANT_TTL_SECONDS if grant_ttl_seconds is None else grant_ttl_seconds
        ),
        enforce_warehouse_identity=enforce_warehouse_identity,
        settings=settings,
        principal_resolver=principal_resolver,
    )
    try:
        _reject_upstream_over_network(service, transport)
    except ValueError:
        service.close()
        raise
    return service


def _reject_slow_upstream(service: ContextService) -> None:
    """Refuse an upstream timeout the server's own deadline would cut short.

    The group half failing is reported beside the personal half (ADR-0082).
    With a longer upstream timeout the whole request would expire first, and
    the personal half would be lost with it.
    """
    group = service.group_context
    if group is None:
        return
    limit = service.settings.timeout_seconds
    if group.timeout_seconds >= limit:
        raise ValueError(
            f"mcp-upstream timeout_seconds ({group.timeout_seconds:g}) must be less "
            f"than the server's --timeout-seconds ({limit:g}): otherwise a slow "
            "group server ends the whole request, and the personal results with it."
        )


def _reject_upstream_over_network(service: ContextService, transport: str) -> None:
    """Refuse `mcp-upstream` where one token would answer many callers.

    The same mistake as a process-wide principal (issue #392), one hop away:
    every caller would read the group's context as the token's owner.
    """
    if service.group_context is not None:
        raise ValueError(
            f"This target sets mcp-upstream, which transport {transport!r} cannot "
            "serve: its one token would answer every caller as its owner. Serve "
            "it over stdio, or remove mcp-upstream from the target."
        )


def _reject_process_wide_identity(principal_resolver: Any, transport: str) -> None:
    """Refuse a network transport whose identity is process-wide.

    A refusal rather than a warning: the symptom of getting this wrong is
    correct-looking answers scoped to the wrong tenant, which no operator
    would notice from the outside.
    """
    from .authorization import EnvironmentPrincipalResolver, StaticPrincipalResolver

    if isinstance(
        principal_resolver, EnvironmentPrincipalResolver | StaticPrincipalResolver
    ):
        raise ValueError(
            f"Transport {transport!r} serves many callers, but "
            f"{type(principal_resolver).__name__} resolves one identity for the "
            "whole process — every caller would be served as that principal, "
            "with that principal's tenant filters. Use a per-request resolver."
        )


def _reject_unverified_token_identity(
    principal_resolver: Any, token_verifier: Any
) -> None:
    """Refuse a token-derived identity with nothing verifying the tokens.

    `AccessTokenPrincipalResolver` reads whatever the SDK put in the auth
    context. With no verifier configured the SDK puts nothing there, so every
    call resolves to None and the server refuses everything — noisy, and not a
    security hole. The hole is the shape this guards against instead: a
    verifier that exists but was never handed to the transport, where the
    resolver silently sees nothing while the operator believes tokens are
    being checked.

    Both directions are refused, because both mean the deployment is not the
    one the operator configured.
    """
    from .authorization import AccessTokenPrincipalResolver

    resolves_from_token = isinstance(principal_resolver, AccessTokenPrincipalResolver)
    if resolves_from_token and token_verifier is None:
        raise ValueError(
            "The principal is taken from a verified bearer token, but no token "
            "verifier is configured — nothing would verify anything, and every "
            "call would arrive unauthenticated."
        )
    if token_verifier is not None and not resolves_from_token:
        raise ValueError(
            "A token verifier is configured, but the principal is resolved "
            f"by {type(principal_resolver).__name__} rather than from the "
            "verified token — the tokens would be checked and then ignored."
        )


def _auth_provider(
    token_verifier: Any, *, issuer_url: str | None, public_url: str | None
) -> Any:
    """FastMCP's resource-server auth provider, or None when nothing is verified.

    stel is a **resource server**: it validates tokens somebody else issued.
    It is not an authorization server, so an OAuth provider that issues tokens
    -- the seam #464 first named -- is the wrong one. What a resource server
    declares instead is its public URL and its issuer, which become the RFC
    9728 protected-resource metadata document and the `resource_metadata`
    parameter of every `WWW-Authenticate` challenge (`resource_server.py`).

    Both URLs are **required** with a verifier, and refused here rather than
    defaulted. On the SDK's own server their absence was a startup crash that
    shipped unnoticed in every release with token verification, because the
    only test that built a server built the unauthenticated one.

    The token's `resource` is not checked against the public URL, as
    `validate_token_resource=False` stated on the SDK: stel's verifiers check
    the token's audience against the operator's `--*-audience` themselves, and
    the audience is configured separately from the public URL, so the two need
    not be equal. Both verifiers fail closed on a missing or mismatched
    audience (`tokens.py`, `introspection.py`).
    """
    if token_verifier is None:
        # Unauthenticated, or identity from a trusted proxy.
        return None
    if not issuer_url or not public_url:
        raise ValueError(
            "A token verifier needs both an issuer URL and this deployment's "
            "own public URL: the first names who may issue tokens, the second "
            "is what the discovery metadata publishes and what a client is "
            "told to ask about in a WWW-Authenticate challenge."
        )
    resource_server = import_optional_dependency(
        "stel.mcp_server.resource_server",
        extra="mcp",
        feature="stel MCP serving",
    )
    return resource_server.StelResourceServerAuth(
        token_verifier, issuer_url=issuer_url, public_url=public_url
    )


def loopback_host_security() -> dict[str, Any]:
    """`run` arguments that refuse a `Host` or `Origin` that is not loopback.

    SDK 1.x built its server with the default host `127.0.0.1`, which turned
    this protection on whatever `--host` later said, so every bind refused a
    foreign `Host` (421). SDK 2 and FastMCP turn it on only for a loopback
    bind. `True` (FastMCP's strict mode) keeps the 1.x behaviour on `0.0.0.0`
    and LAN binds, which DNS rebinding would otherwise reach through a name
    that resolves to loopback. The allowed names are FastMCP's defaults --
    loopback, plus the literal address bound when it is not a wildcard, which
    no rebinding name resolves through. A proxy in front must forward one of
    them as `Host`.
    """
    return {"host_origin_protection": True}


def _run(
    service: ContextService,
    *,
    transport: str,
    token_verifier: Any = None,
    issuer_url: str | None = None,
    public_url: str | None = None,
    **network: Any,
) -> None:
    """Warm the service, build the server and run its transport.

    `network` is `host` and `port` for a network transport and empty for stdio.
    They are arguments to `run`, not settings on the server, and the stdio
    transport rejects a keyword it does not know, so they are passed only where
    they exist.
    """
    try:
        # Resolve credentials and open the warehouse once before the transport
        # starts, so auth problems fail loudly at boot rather than as per-call
        # "timeout" errors mid-session (issue #365).
        service.warm_up()
        app = create_mcp_server(
            service,
            token_verifier=token_verifier,
            issuer_url=issuer_url,
            public_url=public_url,
            transport=transport,
        )
        if network:
            network.update(loopback_host_security())
        if transport == "streamable-http":
            # Plain JSON replies rather than an SSE stream per call: every
            # tool returns one result, and clients that do not read SSE
            # still work.
            network["json_response"] = True
        # No banner: on stdio, stdout is the protocol stream, and on every
        # transport the operator already got stel's own startup line.
        app.run(transport=transport, show_banner=False, **network)
    finally:
        service.close()
