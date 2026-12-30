"""The asset graph, read from the `manifest.json` that `stel compile` writes.

Both manifests stel writes give the graph in one shape (`dag.nodes` and
`dag.edges`, by unique id), so a project with a search model and one without
are read the same way. Nothing here imports an orchestrator or stel.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# 7 is a project with no search model, 6 the serving manifest. Earlier ones
# named the graph differently and are refused rather than guessed at.
SUPPORTED_MANIFEST_VERSIONS = frozenset({6, 7})
_ASSET_KINDS = frozenset({"model", "search_index"})


class ManifestError(Exception):
    """The manifest is missing, or is not one this release can read."""


@dataclass(frozen=True)
class Model:
    name: str
    kind: str
    """`model`, or `search_index` for a search model."""
    upstream: tuple[str, ...]
    """The models this one reads, by name."""
    has_tests: bool
    description: str | None
    tags: tuple[str, ...]


@dataclass(frozen=True)
class Downstream:
    name: str
    type: str
    inputs: tuple[str, ...]
    """The models it reads, by name."""


@dataclass(frozen=True)
class Graph:
    project: str
    models: tuple[Model, ...]
    """In the order stel builds them."""
    downstream: tuple[Downstream, ...]

    def edges(self) -> frozenset[tuple[str, str]]:
        return frozenset((parent, model.name) for model in self.models for parent in model.upstream)


def load_graph(path: Path) -> Graph:
    if not path.is_file():
        raise ManifestError(
            f"No manifest at {path}. Run `stel compile` for the project first; "
            "`StelProject.compile()` does that."
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    version = manifest.get("manifest_version")
    if version not in SUPPORTED_MANIFEST_VERSIONS:
        supported = ", ".join(str(known) for known in sorted(SUPPORTED_MANIFEST_VERSIONS))
        raise ManifestError(
            f"{path} has manifest_version {version!r}; this release of the integration "
            f"reads {supported}. Run `stel compile` with a current stel, or upgrade the "
            "integration."
        )
    return _graph(manifest)


def _graph(manifest: dict[str, Any]) -> Graph:
    dag = manifest["dag"]
    names = {
        node["unique_id"]: node["name"] for node in dag["nodes"] if node["kind"] in _ASSET_KINDS
    }
    kinds = {node["name"]: node["kind"] for node in dag["nodes"]}
    upstream: dict[str, list[str]] = {name: [] for name in names.values()}
    for parent, child in dag["edges"]:
        # An edge from a source is not between two assets stel builds.
        if parent in names and child in names:
            upstream[names[child]].append(names[parent])
    declared = {model["name"]: model for model in manifest["models"]}
    ordered = [names[unique_id] for unique_id in dag["execution_order"] if unique_id in names]
    return Graph(
        project=manifest["project"]["name"],
        models=tuple(
            Model(
                name=name,
                kind=kinds[name],
                upstream=tuple(sorted(upstream[name])),
                has_tests=bool(declared[name].get("tests")),
                description=declared[name].get("description"),
                tags=tuple(declared[name].get("tags") or ()),
            )
            for name in ordered
        ),
        downstream=tuple(
            Downstream(
                name=entry["name"],
                type=entry["type"],
                inputs=tuple(names[unique_id] for unique_id in entry["depends_on"]),
            )
            for entry in manifest.get("downstream") or []
        ),
    )
