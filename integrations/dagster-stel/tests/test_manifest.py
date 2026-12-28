"""Reading the asset graph from `manifest.json`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from dagster_stel.manifest import ManifestError, load_graph
from stel_conformance import recordings


def test_models_come_in_build_order_with_their_tests_and_downstreams() -> None:
    graph = load_graph(recordings.manifest_path(search=True))

    assert graph.project == "shop"
    assert [model.name for model in graph.models] == ["notes", "notes_search", "totals", "digest"]
    kinds = {model.name: model.kind for model in graph.models}
    assert kinds["notes_search"] == "search_index"
    assert [model.name for model in graph.models if model.has_tests] == ["notes"]
    assert {entry.name: entry.inputs for entry in graph.downstream} == {
        "notes_board": ("notes",),
        "totals_mart": ("totals",),
        "digest_mail": ("digest",),
    }


def test_a_manifest_version_this_release_does_not_know_is_refused(tmp_path: Path) -> None:
    """Version 1 named the graph's edges differently; guessing would lose them."""
    manifest = json.loads(recordings.manifest_path(search=False).read_text(encoding="utf-8"))
    manifest["manifest_version"] = 1
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ManifestError, match="manifest_version 1"):
        load_graph(path)


def test_a_missing_manifest_says_how_to_make_one(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="stel compile"):
        load_graph(tmp_path / "manifest.json")
