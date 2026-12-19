"""Serve one concept-cloud artifact on loopback, so its cards can reach the
source (issue #678).

The artifact is a static file and the governed MCP is a separate process
speaking JSON-RPC; this module is the join. It serves exactly one HTML file
and exactly one data endpoint from the same origin, which is what lets the
page call a relative path with no token in it and no CORS on the governed
server. The sentence itself comes from `sentences.concept_sentence`, so it is
`ContextService` answering -- the same object `stel mcp serve` wraps.

**The process is the operator.** Identity here is the stdio model: whoever
started the command is the principal, and `ContextService`'s default
`EnvironmentPrincipalResolver` is correct for exactly that reason. It is
therefore a single-operator tool and not a multi-user server, and the
boundary is enforced rather than documented: the bind address is loopback and
cannot be configured, the `Host` header must name loopback, a cross-origin
`Origin` is refused, the lookup answers only a request the browser labels
`Sec-Fetch-Site: same-origin`, and no CORS header is ever emitted. That
boundary lives in `stel.loopback`, which `stel docs serve` shares.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Literal
from urllib.parse import ParseResult, parse_qs

from ..loopback import LOOPBACK_HOST, LoopbackHandler, bind_loopback, serve_until_interrupted
from ..mcp_server.service import ContextService
from .schema import ConceptCloudExport
from .sentences import (
    Sentence,
    SentenceService,
    SentenceUnavailable,
    concept_sentence,
    declared_labels,
)

log = logging.getLogger(__name__)

_HEALTH_PATH = "/_stel/source/health"
_SOURCE_PATH = "/_stel/source"

# Preference order for the retrieval mode. Resolved once at startup against
# what the model actually declares, rather than per request: a model that
# cannot do `hybrid` would otherwise refuse every click with
# `capability_unavailable` on a request the server could have asked correctly.
_MODE_PREFERENCE: tuple[Literal["hybrid", "vector", "text"], ...] = (
    "hybrid",
    "vector",
    "text",
)


class ConceptCloudServeError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class _Endpoint:
    """Everything a request needs, resolved before the socket opens."""

    service: SentenceService
    model: str
    mode: Literal["vector", "text", "hybrid"]
    declared: frozenset[str]
    # canonical_id -> display, from the bundle being served. The viewer sends
    # an id and nothing else: the search text is this map's value, never a
    # parameter, so the endpoint cannot be driven as a general search proxy by
    # anything else that reaches loopback, and an unknown id is a 404 rather
    # than a query.
    displays: Mapping[str, str]

    def sentence(self, canonical_id: str) -> Sentence | None:
        return concept_sentence(
            self.service,
            model=self.model,
            canonical_id=canonical_id,
            display=self.displays[canonical_id],
            declared=self.declared,
            mode=self.mode,
        )


def _resolve_mode(
    modes: tuple[str, ...], *, model: str
) -> Literal["vector", "text", "hybrid"]:
    for candidate in _MODE_PREFERENCE:
        if candidate in modes:
            return candidate
    raise ConceptCloudServeError(
        f"Context model '{model}' declares no retrieval mode this viewer can "
        f"use (declared: {', '.join(modes) or '(none)'})."
    )


def _model_of(export: ConceptCloudExport) -> str:
    if export.source_access is None:
        raise ConceptCloudServeError(
            "This bundle declares no context model, so there is no source to "
            "reach. Re-export with `--context-model <model>`."
        )
    return export.source_access.model


def endpoint_for(export: ConceptCloudExport, service: ContextService) -> _Endpoint:
    """The endpoint one bundle's concepts are answered through.

    The bundle names a context model but does not promise it exists (see
    `SourceAccess`): the viewer may be served against a different target from
    the one it was exported from. Checking here means a typo or a wrong target
    fails with the available names, not on a reader's first click.
    """
    model = _model_of(export)
    catalog = service.catalog
    resource = catalog.get(model)
    if resource is None:
        available = ", ".join(sorted(item.name for item in catalog.all())) or "(none)"
        raise ConceptCloudServeError(
            f"The bundle names context model '{model}', which this project "
            f"does not serve. Available context models: {available}"
        )
    return _Endpoint(
        service=service,
        model=model,
        mode=_resolve_mode(resource.modes, model=model),
        declared=declared_labels(catalog.vocabularies),
        displays={c.canonical_id: c.display for c in export.concepts},
    )


def _prepare(
    export: ConceptCloudExport,
    *,
    project_dir: Path,
    target: str | None,
    profiles_dir: Path | None,
) -> tuple[_Endpoint, ContextService]:
    """Verify the bundle and the project agree, before the socket opens."""
    _model_of(export)  # before a project loads: a bundle with no model cannot be served
    with ExitStack() as startup:
        service = ContextService.from_project(
            project_dir, target=target, profiles_dir=profiles_dir
        )
        startup.callback(service.close)
        endpoint = endpoint_for(export, service)
        # Surface credential errors at startup, before the first click (#365).
        service.warm_up()
        startup.pop_all()
    return endpoint, service


def answer_health(handler: LoopbackHandler, endpoint: _Endpoint) -> None:
    handler.send_json(HTTPStatus.OK, {"ok": True, "model": endpoint.model})


def answer_sentence(
    handler: LoopbackHandler, endpoint: _Endpoint, query: Mapping[str, list[str]]
) -> None:
    """Answer one `?concept=<id>` lookup. The caller has checked the origin.

    Shared by `--serve` and `stel ui --sentences`, so the two cannot disagree on
    what a lookup accepts or reveals.
    """
    concepts = query.get("concept", ())
    if len(concepts) != 1:
        handler.refuse(HTTPStatus.BAD_REQUEST, "pass exactly one `concept` id")
        return
    canonical_id = concepts[0]
    if canonical_id not in endpoint.displays:
        handler.refuse(HTTPStatus.NOT_FOUND, "no such concept in this bundle")
        return
    # The error boundary for a click: `ContextService` already turns a
    # refusal into a sanitized `ToolError`, and `SentenceUnavailable`
    # carries that pair through. Anything else is a defect and is
    # reported as one without its text, which may name a relation or
    # a credential.
    try:
        sentence = endpoint.sentence(canonical_id)
    except SentenceUnavailable as refusal:
        handler.send_json(
            HTTPStatus.OK,
            {"error": {"code": refusal.code, "message": refusal.message}},
        )
        return
    except Exception:
        log.exception("concept-cloud sentence lookup failed")
        handler.send_json(
            HTTPStatus.INTERNAL_SERVER_ERROR,
            {
                "error": {
                    "code": "internal",
                    "message": "The sentence lookup failed; see the server log.",
                }
            },
        )
        return
    handler.send_json(
        HTTPStatus.OK,
        {"sentence": sentence.as_payload()} if sentence else {"sentence": None},
    )


def _handler_class(endpoint: _Endpoint, html: bytes) -> type[LoopbackHandler]:
    class _Handler(LoopbackHandler):
        # No `directory` and no file lookup anywhere below: the one artifact
        # is held in memory and every other path is a 404, so there is no
        # path to traverse.
        server_version = "stel-concept-cloud"

        def handle_get(self, parsed: ParseResult) -> None:
            if parsed.path in ("/", "/index.html"):
                self.send_body(HTTPStatus.OK, "text/html; charset=utf-8", html)
                return
            if parsed.path == _HEALTH_PATH:
                answer_health(self, endpoint)
                return
            if parsed.path == _SOURCE_PATH:
                if self.require_same_origin_fetch():
                    return
                self._serve_sentence(parse_qs(parsed.query))
                return
            self.refuse(HTTPStatus.NOT_FOUND, "no such path")

        def _serve_sentence(self, query: Mapping[str, list[str]]) -> None:
            answer_sentence(self, endpoint, query)

    return _Handler


def serve_concept_cloud(
    export: ConceptCloudExport,
    artifact: Path,
    *,
    project_dir: Path,
    target: str | None = None,
    profiles_dir: Path | None = None,
    port: int = 8081,
) -> None:
    """Serve `artifact` and its source endpoint on loopback. Ctrl-C to stop.

    `export` is the bundle that produced the file: the server reads concept
    ids and display names from it, and the file from disk, so what a reader
    sees is what was written rather than a second rendering of it.
    """
    html = artifact.read_bytes()
    endpoint, service = _prepare(
        export, project_dir=project_dir, target=target, profiles_dir=profiles_dir
    )
    # Threading so one slow retrieval cannot stall the page itself.
    # `ContextService` is built for concurrent callers -- it is what the MCP
    # transports serve through -- and bounds them in its own limiter.
    httpd = bind_loopback(_handler_class(endpoint, html), port)
    try:
        serve_until_interrupted(
            httpd,
            f"Serving {artifact.name} at http://{LOOPBACK_HOST}:{port}/  "
            f"(sentences from '{endpoint.model}' via {endpoint.mode}; Ctrl-C to stop)",
        )
    finally:
        # Flushes the query log the clicks wrote (issue #528).
        service.close()
