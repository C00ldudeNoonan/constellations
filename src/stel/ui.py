"""`stel ui`: a read-only loopback view of what a run left under `target/` (ADR-0076).

Server-rendered pages (the docs templates, plus a few of its own) and a JSON
endpoint per artifact, all served through `loopback.py`. Two things it
deliberately does not do: it never runs anything, and it never opens the
warehouse. Every byte it shows comes from `manifest.json`, `run_results.json`,
`plan.json`, `pending.json` and the run-event files, which the operator's own
commands wrote.

Pages refresh by polling `/api/status`, which reports each artifact's
modification time; the vendored `static/poll.js` reloads when it moves. The
live run page is different: elapsed and quiet time move when no file does, so
`static/live.js` refetches the server-rendered page and swaps its body
(`live_run.py` reads the events). The history page lists every run whose event
file `run_events.py` kept, and each opens to the same view as the live page.

A star map is served as `stel concept-cloud` wrote it into `target/star_map/`,
and only beside a bundle that validates (`star_map.py`). The UI never runs the
export.

Imports of the context service are lazy: only `--sentences` pays for them.
`--previews` is the one other warehouse read: a model page then shows sample
rows through the active adapter (`model_preview.py`, ADR-0086), and only that
flag imports the adapter and the profile. `--sessions` is the one read outside
the project: the sessions page draws the transcript documents in the landing
directory the operator named (`session_map.py`, ADR-0092). The page itself
carries none of it; its script asks `/api/sessions`.
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import ParseResult, parse_qs, unquote

from jinja2 import ChoiceLoader, Environment, FileSystemLoader, select_autoescape

from .config import load_project
from .docs import DocsError, read_json, read_manifest, read_run_results
from .live_run import LiveRunError, LiveRunReader, RunHistoryReader
from .loopback import (
    LOOPBACK_HOST,
    LoopbackHandler,
    LoopbackServer,
    StaticTree,
    serve_until_interrupted,
)
from .manifest import MANIFEST_FILENAME, RUN_RESULTS_FILENAME
from .paths import is_link, resolve_within_project
from .pending import PENDING_FILENAME
from .plan import PLAN_FILENAME
from .star_map import (
    STAR_MAP_DIRNAME,
    StarMap,
    StarMapError,
    list_star_maps,
    read_star_map,
    stamps,
)

if TYPE_CHECKING:
    from .mcp_server.service import ContextService
    from .model_preview import PreviewReader
    from .session_map import SessionMapReader

log = logging.getLogger(__name__)

_TEMPLATES = Path(__file__).parent / "templates"
_STATIC_DIR = _TEMPLATES / "ui" / "static"

#: Every artifact the UI reads, in the order `/api/status` reports them.
_ARTIFACTS = (MANIFEST_FILENAME, RUN_RESULTS_FILENAME, PLAN_FILENAME, PENDING_FILENAME)

# Which command writes each artifact, for the "not there yet" notice.
_PRODUCED_BY = {
    MANIFEST_FILENAME: "stel compile",
    RUN_RESULTS_FILENAME: "stel run",
    PLAN_FILENAME: "stel plan",
    PENDING_FILENAME: "stel plan --pending",
}

_MODEL_PAGE = re.compile(r"/model_([^/]+)\.html")
_MODEL_API = re.compile(r"/api/models/([^/]+)")
_STAR_MAP_PAGE = re.compile(r"/star_map/([^/]+)\.html")
_STAR_MAP_API = re.compile(r"/api/star_maps/([^/]+)")
# A run is named by the 32 hex digits of its event file's name, and nothing else
# reaches the lookup.
_RUN_PAGE = re.compile(r"/runs/([0-9a-f]{32})\.html")
_RUN_API = re.compile(r"/api/runs/([0-9a-f]{32})")
# The sentence endpoint of one map, which is how a request names its map: the
# viewer asks the path of the page it was served at (ADR-0079).
_STAR_MAP_SOURCE = re.compile(r"/star_map/([^/]+)/_stel/source(/health)?")

# A star map is one self-contained page that draws bundle text. It may run its
# own inline script and talk to this server, and load nothing from anywhere else
# (ADR-0076), which also turns off the viewer's CDN fallback.
_STAR_MAP_POLICY = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "img-src data: blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    )
}

# The sessions page draws text from transcripts in a script. Only the vendored
# script runs, no inline one, and nothing loads from anywhere else.
_SESSIONS_POLICY = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )
}

# The `Sec-Fetch-Site` values a model page reads a preview for: a link inside
# the UI, or the operator typing the address. A page on another site can still
# load the URL (pages are not same-origin only), but not make it query the
# warehouse, which on BigQuery bills bytes (ADR-0086).
_PREVIEW_FETCH_SITES = frozenset({"same-origin", "none"})


class UiError(Exception):
    pass


@dataclass(frozen=True)
class UiState:
    """The project the UI shows: a name, the directory its artifacts live in, the
    reader that follows its newest run between polls, and the one that folds the
    runs kept before it."""

    project_name: str
    target_dir: Path
    live_reader: LiveRunReader
    history_reader: RunHistoryReader

    def artifact_path(self, filename: str) -> Path | None:
        """The artifact file, or None if it does not exist. A link is refused."""
        path = self.target_dir / filename
        if is_link(path):
            raise UiError(f"target/{filename} is a link; stel reads only files it wrote")
        return path if path.is_file() else None

    def read(self, filename: str) -> Any | None:
        """The artifact parsed, or None if it has not been written yet."""
        path = self.artifact_path(filename)
        if path is None:
            return None
        try:
            if filename == MANIFEST_FILENAME:
                return read_manifest(path)
            if filename == RUN_RESULTS_FILENAME:
                return self._read_run(path)
            return self._read_report(path)
        except DocsError as error:
            raise UiError(str(error)) from error

    def _read_run(self, path: Path) -> dict[str, Any]:
        results = read_run_results(path.parent)
        data = read_json(path)
        metadata = data.get("metadata") if isinstance(data, dict) else None
        return {"metadata": metadata if isinstance(metadata, dict) else {}, "results": results}

    def _read_report(self, path: Path) -> dict[str, Any]:
        data = read_json(path)
        if not (
            isinstance(data, dict)
            and isinstance(data.get("metadata"), dict)
            and isinstance(data.get("models"), list)
            and all(isinstance(m, dict) for m in data["models"])
        ):
            raise DocsError(f"{path} is malformed; re-run the command that writes it")
        return data

    def live(self) -> dict[str, Any] | None:
        """The newest run-event file, or None if no run has written one."""
        try:
            return self.live_reader.read(now=datetime.now(UTC))
        except LiveRunError as error:
            raise UiError(str(error)) from error

    def history(self) -> list[dict[str, Any]]:
        """One row per kept run-event file, newest first."""
        try:
            return self.history_reader.runs(now=datetime.now(UTC))
        except LiveRunError as error:
            raise UiError(str(error)) from error

    def past_run(self, invocation_id: str) -> dict[str, Any] | None:
        """One kept run in full, or None if no kept file has this id."""
        try:
            return self.history_reader.run(invocation_id, now=datetime.now(UTC))
        except LiveRunError as error:
            raise UiError(str(error)) from error

    @property
    def star_map_dir(self) -> Path:
        return self.target_dir / STAR_MAP_DIRNAME

    def star_maps(self) -> list[dict[str, Any]]:
        try:
            return [asdict(entry) for entry in list_star_maps(self.star_map_dir)]
        except StarMapError as error:
            raise UiError(str(error)) from error

    def star_map(self, name: str) -> StarMap | None:
        try:
            return read_star_map(self.star_map_dir, name)
        except StarMapError as error:
            raise UiError(str(error)) from error

    def status(self) -> dict[str, Any]:
        """Each artifact's modification time (ns), None when absent, and a digest of both."""
        found: dict[str, int | None] = {}
        for filename in _ARTIFACTS:
            path = self.artifact_path(filename)
            found[filename] = path.stat().st_mtime_ns if path is not None else None
        for filename, mtime in stamps(self.star_map_dir).items():
            found[f"{STAR_MAP_DIRNAME}/{filename}"] = mtime
        digest = hashlib.sha256(repr(sorted(found.items())).encode("utf-8")).hexdigest()[:16]
        return {"token": digest, "artifacts": found}


def _jinja_env() -> Environment:
    return Environment(
        loader=ChoiceLoader(
            [
                FileSystemLoader(str(_TEMPLATES / "ui")),
                FileSystemLoader(str(_TEMPLATES / "docs")),
                # Gives `ui/base.html` its parent by the name `docs/base.html`.
                FileSystemLoader(str(_TEMPLATES)),
            ]
        ),
        autoescape=select_autoescape(["html"]),
    )


def _ui_handler(
    state: UiState,
    static: StaticTree,
    sentences: ContextService | None,
    previews: PreviewReader | None,
    sessions: SessionMapReader | None,
) -> type[LoopbackHandler]:
    env = _jinja_env()

    class _Handler(LoopbackHandler):
        server_version = "stel-ui"

        def handle_get(self, parsed: ParseResult) -> None:
            path = parsed.path
            try:
                if path.startswith("/static/"):
                    static.respond(self, path.removeprefix("/static"))
                elif path.startswith("/api/"):
                    self._api(path)
                else:
                    self._page(path, parsed.query)
            except UiError as error:
                self.refuse(HTTPStatus.INTERNAL_SERVER_ERROR, str(error))
            except ConnectionError:
                raise  # the client went away; there is no one to answer
            except Exception as error:
                # The error boundary for whatever an artifact's shape can still
                # break (issue #1021, ALE-1068). Its text can quote the artifact,
                # so neither the reply nor the log carries it: the type only.
                log.warning("stel ui could not answer a request: %s", type(error).__name__)
                self.refuse(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    "stel ui could not read target/; re-run the command that wrote it",
                )

        def _api(self, path: str) -> None:
            if self.require_same_origin_fetch():
                return
            if path == "/api/sessions":
                self._sessions()
                return
            payload = _api_payload(state, path)
            if isinstance(payload, tuple):
                self.refuse(*payload)
                return
            self.send_json(HTTPStatus.OK, payload)

        def _sessions(self) -> None:
            if sessions is None:
                self.refuse(
                    HTTPStatus.NOT_FOUND,
                    "sessions are off; restart with `stel ui --sessions <landing-dir>`",
                )
                return
            from .session_map import SessionMapError

            try:
                payload = sessions.payload()
            except SessionMapError as error:
                raise UiError(str(error)) from error
            self.send_json(HTTPStatus.OK, payload)

        def _page(self, path: str, query: str) -> None:
            map_match = _STAR_MAP_PAGE.fullmatch(path)
            if map_match is not None:
                self._star_map(unquote(map_match.group(1)))
                return
            source_match = _STAR_MAP_SOURCE.fullmatch(path)
            if source_match is not None and sentences is not None:
                self._source(
                    unquote(source_match.group(1)),
                    query,
                    health=bool(source_match.group(2)),
                )
                return
            page = _page_context(state, path)
            if page is None:
                self.refuse(HTTPStatus.NOT_FOUND, "no such path")
                return
            template, context = page
            if template == "model.html":
                context = {**context, **self._preview(context["model"]["name"])}
            headers = None
            if template == "sessions.html":
                context = {"sessions_on": sessions is not None}
                headers = _SESSIONS_POLICY
            body = env.get_template(template).render(
                ui_project=state.project_name, ui_token=state.status()["token"], **context
            )
            self.send_body(
                HTTPStatus.OK, "text/html; charset=utf-8", body.encode("utf-8"), headers
            )

        def _preview(self, name: str) -> dict[str, Any]:
            # Imported here: only `--previews` pays for the preview module's caps.
            if previews is None:
                return {"preview_state": "off"}
            from .model_preview import PREVIEW_CELL_CHARS, PREVIEW_ROW_LIMIT

            limits = {"preview_rows": PREVIEW_ROW_LIMIT, "preview_cell_chars": PREVIEW_CELL_CHARS}
            if self.headers.get("Sec-Fetch-Site") not in _PREVIEW_FETCH_SITES:
                return {"preview_state": "not_same_origin", **limits}
            found = previews.preview(name, state.status()["token"])
            return {"preview_state": "on", "preview": found, **limits}

        def _source(self, name: str, query: str, *, health: bool) -> None:
            # Imported here: only an operator who asked for sentences pays for
            # the context service and the catalog.
            from .concept_cloud.serve import (
                ConceptCloudServeError,
                answer_health,
                answer_sentence,
                endpoint_for,
            )

            assert sentences is not None
            # The page and health probe are open to `none`, as in ADR-0031; the
            # lookup is not, since it reads the warehouse and writes a query-log
            # row as the operator.
            if not health and self.require_same_origin_fetch():
                return
            found = state.star_map(name)
            if found is None:
                self.refuse(HTTPStatus.NOT_FOUND, "no such star map")
                return
            try:
                endpoint = endpoint_for(found.bundle, sentences)
            except ConceptCloudServeError:
                # Same answer as a path that does not exist, so the viewer shows
                # no affordance for a map whose model this project does not serve.
                self.refuse(HTTPStatus.NOT_FOUND, "no sentence source for this star map")
                return
            if health:
                answer_health(self, endpoint)
            else:
                answer_sentence(self, endpoint, parse_qs(query))

        def _star_map(self, name: str) -> None:
            found = state.star_map(name)
            if found is None:
                self.refuse(HTTPStatus.NOT_FOUND, "no such star map")
                return
            self.send_body(
                HTTPStatus.OK, "text/html; charset=utf-8", found.html, _STAR_MAP_POLICY
            )

    return _Handler


def _missing(filename: str) -> tuple[HTTPStatus, str]:
    return HTTPStatus.NOT_FOUND, f"target/{filename} does not exist; run `{_PRODUCED_BY[filename]}`"


def _find_model(manifest: dict[str, Any], name: str) -> dict[str, Any] | None:
    # Looked up by name in the manifest, never joined into a path.
    return next((m for m in manifest["models"] if m["name"] == name), None)


def _api_payload(state: UiState, path: str) -> dict[str, Any] | tuple[HTTPStatus, str]:
    """The JSON for `path`, or the (status, message) to refuse it with."""
    if path == "/api/status":
        return state.status()
    if path == "/api/live":
        return {"run": state.live()}
    if path == "/api/runs":
        return {"runs": state.history()}
    run_match = _RUN_API.fullmatch(path)
    if run_match is not None:
        run = state.past_run(run_match.group(1))
        if run is None:
            return HTTPStatus.NOT_FOUND, "no such run"
        return {"run": run}
    if path == "/api/star_maps":
        return {"star_maps": state.star_maps()}
    map_match = _STAR_MAP_API.fullmatch(path)
    if map_match is not None:
        found = state.star_map(unquote(map_match.group(1)))
        if found is None:
            return HTTPStatus.NOT_FOUND, "no such star map"
        return found.bundle.model_dump(mode="json", by_alias=True)
    filename = {
        "/api/project": MANIFEST_FILENAME,
        "/api/models": MANIFEST_FILENAME,
        "/api/lineage": MANIFEST_FILENAME,
        "/api/run": RUN_RESULTS_FILENAME,
        "/api/plan": PLAN_FILENAME,
        "/api/pending": PENDING_FILENAME,
    }.get(path)
    model_match = _MODEL_API.fullmatch(path)
    if model_match is not None:
        filename = MANIFEST_FILENAME
    if filename is None:
        return HTTPStatus.NOT_FOUND, "no such path"
    data = state.read(filename)
    if data is None:
        return _missing(filename)
    if path == "/api/project":
        keys = ("project", "target", "generated_at", "sources")
        return {key: data[key] for key in keys if key in data}
    if path == "/api/models":
        return {"models": data["models"]}
    if path == "/api/lineage":
        return {"dag": data.get("dag", {})}
    if model_match is not None:
        model = _find_model(data, unquote(model_match.group(1)))
        if model is None:
            return HTTPStatus.NOT_FOUND, "no such model"
        last = state.read(RUN_RESULTS_FILENAME)
        runs = last["results"] if last else []
        last_run = next((r for r in runs if r["model_name"] == model["name"]), None)
        return {"model": model, "last_run": last_run}
    return dict(data)


def _page_context(state: UiState, path: str) -> tuple[str, dict[str, Any]] | None:
    """The (template, context) for a page path, or None if no page has that path."""
    if path == "/live.html":
        return "live.html", {"run": state.live(), "follow": True}
    if path == "/history.html":
        return "history.html", {"runs": state.history()}
    run_match = _RUN_PAGE.fullmatch(path)
    if run_match is not None:
        run = state.past_run(run_match.group(1))
        if run is None:
            return None
        # A run that has ended does not change; only one that may still be
        # going is refetched.
        follow = run["state"] not in ("finished", "stopped")
        return "live.html", {"run": run, "follow": follow, "past": True}
    if path == "/sessions.html":
        return "sessions.html", {}
    if path == "/star_map.html":
        return "star_map.html", {"star_maps": state.star_maps()}
    report = {"/run.html": RUN_RESULTS_FILENAME, "/plan.html": PLAN_FILENAME,
              "/pending.html": PENDING_FILENAME}
    manifest_pages = {"/", "/index.html", "/lineage.html"}
    model_match = _MODEL_PAGE.fullmatch(path)
    if path not in manifest_pages and path not in report and model_match is None:
        return None
    filename = report.get(path, MANIFEST_FILENAME)
    data = state.read(filename)
    if data is None:
        if model_match is not None:
            return None
        heading = {"/run.html": "Last run", "/plan.html": "Plan", "/pending.html": "Pending"}
        return "missing.html", {
            "heading": heading.get(path, "Project"),
            "filename": filename,
            "command": _PRODUCED_BY[filename],
        }
    if path in report:
        return path.removeprefix("/"), {
            path.removeprefix("/").removesuffix(".html"): data,
            "model_names": _model_names(state),
        }
    if model_match is not None:
        model = _find_model(data, unquote(model_match.group(1)))
        if model is None:
            return None
        last = state.read(RUN_RESULTS_FILENAME)
        runs = {r["model_name"]: r for r in last["results"]} if last else {}
        return "model.html", {**data, "model": model, "last_run": runs.get(model["name"])}
    template = "lineage.html" if path == "/lineage.html" else "index.html"
    return template, dict(data)


def _model_names(state: UiState) -> set[str]:
    manifest = state.read(MANIFEST_FILENAME)
    return {m["name"] for m in manifest["models"]} if manifest else set()


class _UiServer(LoopbackServer):
    """The UI's server, which owns the `ContextService` it was given."""

    def __init__(
        self,
        address: tuple[str, int],
        handler: type[LoopbackHandler],
        service: ContextService | None,
    ) -> None:
        super().__init__(address, handler)
        self._service = service

    def server_close(self) -> None:
        super().server_close()
        # Flushes the query log the clicks wrote (issue #528).
        if self._service is not None:
            self._service.close()
            self._service = None


def ui_server(
    project_dir: Path,
    *,
    port: int,
    sentences: bool,
    previews: bool,
    sessions: Path | None,
    target: str | None = None,
    profiles_dir: Path | None = None,
) -> LoopbackServer:
    """Bind the UI on loopback. Reads the project config, opens no warehouse
    unless `sentences` is set, which builds the governed `ContextService` (ADR-0079),
    or `previews`, which reads sample rows on a model page (ADR-0086). `sessions`
    is a transcript landing directory for the sessions page to draw (ADR-0092).

    `target` and `profiles_dir` only matter with `sentences` or `previews`.
    """
    project, _, models = load_project(project_dir)
    target_dir = resolve_within_project(
        project.target_path, project_dir, surface="The target directory"
    )
    if not target_dir.is_dir():
        raise UiError(f"No {target_dir}. Run `stel compile` first.")
    state = UiState(
        project_name=project.name,
        target_dir=target_dir,
        live_reader=LiveRunReader(target_dir),
        history_reader=RunHistoryReader(target_dir),
    )
    static = StaticTree(_STATIC_DIR)
    reader: PreviewReader | None = None
    if previews:
        from .model_preview import preview_reader

        # Resolves the profile now, so a bad target fails here; connects to nothing.
        reader = preview_reader(
            project_dir, project, models, target=target, profiles_dir=profiles_dir
        )

    session_reader: SessionMapReader | None = None
    if sessions is not None:
        from .session_map import SessionMapError, SessionMapReader

        try:
            session_reader = SessionMapReader(sessions)
        except SessionMapError as error:
            raise UiError(str(error)) from error

    def handler_for(service: ContextService | None) -> type[LoopbackHandler]:
        return _ui_handler(state, static, service, reader, session_reader)

    if not sentences:
        return _UiServer((LOOPBACK_HOST, port), handler_for(None), None)
    from .mcp_server.service import ContextService

    service = ContextService.from_project(project_dir, target=target, profiles_dir=profiles_dir)
    try:
        # Credential errors surface now, not on a reader's first click (#365).
        service.warm_up()
        return _UiServer((LOOPBACK_HOST, port), handler_for(service), service)
    except BaseException:
        service.close()
        raise


def serve_ui(
    project_dir: Path,
    *,
    port: int,
    sentences: bool,
    previews: bool,
    sessions: Path | None,
    target: str | None,
    profiles_dir: Path | None,
) -> None:
    """Serve the operator UI on loopback. Blocking; Ctrl-C to stop."""
    httpd = ui_server(
        project_dir,
        port=port,
        sentences=sentences,
        previews=previews,
        sessions=sessions,
        target=target,
        profiles_dir=profiles_dir,
    )
    note = "; sentences on, reads the warehouse and writes the query log" if sentences else ""
    if previews:
        note += "; previews on, model pages read sample rows from the warehouse"
    if sessions is not None:
        note += "; sessions on, reads the transcript landing directory"
    serve_until_interrupted(
        httpd,
        f"stel ui at http://{LOOPBACK_HOST}:{httpd.server_port}/  "
        f"(read-only{note}; Ctrl-C to stop)",
    )
