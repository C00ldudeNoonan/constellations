"""Render a static docs site from manifest.json + run_results.json."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .config import load_project
from .config.identifiers import validate_node_name
from .loopback import (
    LOOPBACK_HOST,
    LoopbackServer,
    StaticTree,
    bind_loopback,
    serve_until_interrupted,
    static_handler,
)
from .manifest import (
    MANIFEST_FILENAME,
    RUN_RESULTS_FILENAME,
    write_manifest,
)
from .paths import is_link, resolve_within_project


class DocsError(Exception):
    pass


@dataclass
class DocsResult:
    output_dir: Path
    pages_written: int


def generate_docs(
    project_dir: Path,
    *,
    target: str | None = None,
    profiles_dir: Path | None = None,
    output_dir: Path | None = None,
) -> DocsResult:
    """Generate target/docs/ (or `output_dir`) from the project's manifest."""
    project, _, _ = load_project(project_dir)
    target_dir = (project_dir / project.target_path).resolve()
    out_dir = output_dir or (target_dir / "docs")

    manifest_path = target_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        # Generate the manifest on the fly if missing.
        write_manifest(project_dir, target=target, profiles_dir=profiles_dir)

    # target/ artifacts are read back from disk and a repository can ship them, so
    # every name that reaches a path is validated, and every page path is checked,
    # before the first byte is written (ALE-885).
    manifest = read_manifest(target_dir / MANIFEST_FILENAME)
    last_run_by_model = {r["model_name"]: r for r in read_run_results(target_dir)}
    model_pages = [_page_path(out_dir, model["name"]) for model in manifest["models"]]
    out_dir.mkdir(parents=True, exist_ok=True)

    env = _jinja_env()
    pages = 0

    pages += _write(out_dir / "index.html", env.get_template("index.html"), {
        **manifest,
        "generated_at": manifest["generated_at"],
    })
    pages += _write(out_dir / "lineage.html", env.get_template("lineage.html"), {
        **manifest,
        "generated_at": manifest["generated_at"],
    })
    for model, page in zip(manifest["models"], model_pages, strict=True):
        pages += _write(
            page,
            env.get_template("model.html"),
            {
                **manifest,
                "generated_at": manifest["generated_at"],
                "model": model,
                "last_run": last_run_by_model.get(model["name"]),
            },
        )

    return DocsResult(output_dir=out_dir, pages_written=pages)


def docs_server(project_dir: Path, *, port: int) -> LoopbackServer:
    """Bind the generated docs on loopback, refusing a directory stel does not own.

    `target/docs` must exist, resolve inside the project, and not itself be a
    link: a project that ships `target/docs` as a link to somewhere else would
    otherwise have `docs serve` publish that place to the browser.
    """
    project, _, _ = load_project(project_dir)
    docs_dir = project_dir / project.target_path / "docs"
    if is_link(docs_dir):
        raise DocsError(f"{docs_dir} is a link; stel serves only a docs directory it owns")
    out_dir = resolve_within_project(
        project.target_path / "docs", project_dir, surface="The docs directory"
    )
    if not out_dir.is_dir():
        raise DocsError(f"No docs at {out_dir}. Run `stel docs generate` first.")
    handler = static_handler(StaticTree(out_dir), name="stel-docs")
    return bind_loopback(handler, port)


def serve_docs(project_dir: Path, *, port: int = 8080) -> None:
    """Serve the generated docs on loopback. Blocking; Ctrl-C to stop."""
    httpd = docs_server(project_dir, port=port)
    serve_until_interrupted(
        httpd,
        f"Serving target/docs at http://{LOOPBACK_HOST}:{httpd.server_port}/  (Ctrl-C to stop)",
    )


def _jinja_env() -> Environment:
    template_dir = Path(__file__).parent / "templates" / "docs"
    return Environment(
        loader=FileSystemLoader(str(template_dir)),
        autoescape=select_autoescape(["html"]),
    )


def _write(path: Path, template: Any, context: dict[str, Any]) -> int:
    path.write_text(template.render(**context), encoding="utf-8")
    return 1


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DocsError(f"{path} is not readable JSON; run `stel compile` to rebuild it") from error


def read_manifest(path: Path) -> dict[str, Any]:
    """Read target/manifest.json, refusing a shape or model name the pages cannot trust."""
    data = read_json(path)
    if not (
        isinstance(data, dict)
        and isinstance(data.get("generated_at"), str)
        # Every page's title and footer read it (issue #1021, ALE-1068).
        and isinstance(data.get("project"), dict)
        and isinstance(data.get("models"), list)
    ):
        raise DocsError(f"{path} is malformed; run `stel compile` to rebuild it")
    for model in data["models"]:
        name = model.get("name") if isinstance(model, dict) else None
        if not isinstance(name, str):
            raise DocsError(f"{path} has a model entry without a name; rebuild it")
        try:
            validate_node_name(name, kind="Model", reserve_internal=True)
        except ValueError as error:
            # The message would echo the untrusted name, so say only where it was.
            raise DocsError(f"{path} names a model that is not a valid model name") from error
    return cast(dict[str, Any], data)


def _page_path(out_dir: Path, name: str) -> Path:
    """The model page for `name`, which must resolve directly inside `out_dir`."""
    page = out_dir / f"model_{name}.html"
    if page.parent.resolve() != out_dir.resolve() or page.is_symlink():
        raise DocsError("a model page would be written outside the docs directory")
    return page


def read_run_results(target_dir: Path) -> list[dict[str, Any]]:
    p = target_dir / RUN_RESULTS_FILENAME
    if not p.exists():
        return []
    data = read_json(p)
    results = data.get("results", []) if isinstance(data, dict) else None
    if not (
        isinstance(results, list)
        and all(isinstance(r, dict) and isinstance(r.get("model_name"), str) for r in results)
    ):
        raise DocsError(f"{p} is malformed; run `stel run` to rebuild it")
    return cast(list[dict[str, Any]], results)
