"""`target/star_map/`: where star maps live so `stel ui` can show them again (ADR-0076).

`stel concept-cloud` writes each map as `<name>.html` with its bundle,
`<name>.json`, beside it. The UI serves a map only when both are regular files
directly inside this directory and the bundle validates against this build's
schema; it never runs the export, which reads the warehouse.

The bundle contract is imported where it is used: `stel clean` needs only the
file layout, and `stel.concept_cloud` loads the export job with it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import load_project
from .config.identifiers import PROJECT_FILENAME
from .loopback import StaticTree
from .paths import is_link, resolve_within_project

if TYPE_CHECKING:
    from .concept_cloud.schema import ConceptCloudExport

STAR_MAP_DIRNAME = "star_map"

# Characters that would let a map's name mean something else in a URL or a path.
_NOT_IN_A_NAME = frozenset('/\\:%?#\x00')


class StarMapError(Exception):
    pass


@dataclass(frozen=True)
class StarMapEntry:
    """One map in the listing. `problem` is set when it cannot be shown."""

    name: str
    project: str | None
    generated_at: str | None
    concepts: int | None
    problem: str | None


@dataclass(frozen=True)
class StarMap:
    html: bytes
    bundle: ConceptCloudExport


def star_map_dir(project_dir: Path) -> Path | None:
    """The project's `target/star_map/`, or None when there is no project here
    (`concept-cloud --demo` needs none)."""
    project_file = project_dir / PROJECT_FILENAME
    if not project_file.exists(follow_symlinks=False):
        return None
    project, _, _ = load_project(project_dir)
    target = resolve_within_project(
        project.target_path, project_dir, surface="The target directory"
    )
    return target / STAR_MAP_DIRNAME


def bundle_destination(output: Path, directory: Path | None) -> Path | None:
    """Where `output`'s bundle goes: beside it when it is a map inside
    `directory`, and nowhere otherwise, so an export to any other path cannot
    overwrite a `.json` of the operator's. Links are refused before a write."""
    if directory is None or output.suffix != ".html":
        return None
    if output.parent.resolve() != directory.resolve():
        return None
    bundle = output.with_suffix(".json")
    for path in (directory, output, bundle):
        if is_link(path):
            raise StarMapError(f"{path} is a link; stel writes star maps only to files of its own")
    return bundle


def stamps(directory: Path) -> dict[str, int]:
    """Modification time (ns) of each file in the directory, links left out."""
    return {path.name: path.stat().st_mtime_ns for path in _files(directory)}


def list_star_maps(directory: Path) -> list[StarMapEntry]:
    """Every `<name>.html` in the directory, shown or not, with the reason."""
    _refuse_linked_directory(directory)
    if not directory.is_dir():
        return []
    names = sorted(path.stem for path in directory.iterdir() if path.suffix == ".html")
    return [_entry(directory, name) for name in names if _is_name(name)]


def _entry(directory: Path, name: str) -> StarMapEntry:
    try:
        found = read_star_map(directory, name)
    except StarMapError as error:
        return StarMapEntry(name, None, None, None, str(error))
    if found is None:
        problem = "no bundle beside it; run `stel concept-cloud` again"
        return StarMapEntry(name, None, None, None, problem)
    bundle = found.bundle
    return StarMapEntry(name, bundle.project, bundle.generated_at, len(bundle.concepts), None)


def read_star_map(directory: Path, name: str) -> StarMap | None:
    """The map called `name`, or None if there is no such pair of files.

    Raises `StarMapError` for a link and for a bundle this build does not read.
    """
    _refuse_linked_directory(directory)
    if not _is_name(name) or not directory.is_dir():
        return None
    for filename in (f"{name}.html", f"{name}.json"):
        if is_link(directory / filename):
            raise StarMapError(f"{filename} is a link; stel serves only files it wrote")
    tree = StaticTree(directory)
    html = tree.lookup(f"/{name}.html")
    bundle = tree.lookup(f"/{name}.json")
    if html is None or bundle is None:
        return None
    try:
        return StarMap(html.read_bytes(), _read_bundle(bundle))
    except OSError as error:
        raise StarMapError(f"{name} could not be read") from error


def _read_bundle(path: Path) -> ConceptCloudExport:
    from .concept_cloud.schema import CONCEPT_CLOUD_SCHEMA_VERSION, parse_concept_cloud_export

    try:
        return parse_concept_cloud_export(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, RecursionError) as error:
        # The validator's message quotes bundle text; a fixed one does not.
        raise StarMapError(
            f"{path.name} is not a star map bundle this stel reads (schema_version "
            f"{CONCEPT_CLOUD_SCHEMA_VERSION}); run `stel concept-cloud` again"
        ) from error


def clean_star_maps(directory: Path) -> None:
    """Remove the maps stel wrote, identified by their bundle, and the directory
    when nothing else is in it. A bundle of an older schema version is still ours."""
    for path in _files(directory):
        if path.suffix != ".json" or not _is_bundle(path):
            continue
        page = path.with_suffix(".html")
        if page.is_file() and not is_link(page):
            page.unlink()
        path.unlink()
    if directory.is_dir() and not is_link(directory):
        try:
            directory.rmdir()
        except OSError:
            pass  # something that is not ours lives there; leave it


def _is_bundle(path: Path) -> bool:
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return False
    return isinstance(data, dict) and {"schema_version", "dag_plane", "concepts"} <= data.keys()


def _files(directory: Path) -> list[Path]:
    if is_link(directory) or not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if not is_link(p) and p.is_file())


def _refuse_linked_directory(directory: Path) -> None:
    if is_link(directory):
        raise StarMapError(
            f"target/{STAR_MAP_DIRNAME} is a link; stel reads only files it wrote"
        )


def _is_name(name: str) -> bool:
    return bool(name) and not name.startswith(".") and not _NOT_IN_A_NAME & set(name)
