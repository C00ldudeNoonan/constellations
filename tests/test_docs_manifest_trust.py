"""`stel docs generate` reads target/ artifacts back from disk (ALE-885, #865).

A repository can ship `target/manifest.json`, so a model name in it must not choose
where a page is written, and a malformed artifact is a `DocsError` with nothing written.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from stel.docs import DocsError, generate_docs
from stel.manifest import MANIFEST_FILENAME, RUN_RESULTS_FILENAME, write_manifest


@pytest.fixture
def project(tmp_path: Path, example_project_dir: Path) -> Path:
    dst = tmp_path / "outer" / "project"
    shutil.copytree(
        example_project_dir,
        dst,
        ignore=shutil.ignore_patterns("data", "target", "__pycache__"),
    )
    write_manifest(dst)
    return dst


def _edit_manifest(project: Path, mutate: Any) -> None:
    path = project / "target" / MANIFEST_FILENAME
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _html_files(root: Path) -> set[Path]:
    return {p.relative_to(root) for p in root.rglob("*.html")}


BACKSLASH = chr(92)
HOSTILE_NAMES = [
    "x/../../../../ESCAPED",
    f"x{BACKSLASH}..{BACKSLASH}..{BACKSLASH}ESCAPED",
    "../ESCAPED",
    "",
    "a b",
    "stel_internal",
]


@pytest.mark.parametrize("name", HOSTILE_NAMES)
def test_hostile_model_name_is_refused_and_nothing_is_written(project: Path, name: str) -> None:
    """The traversal name fails before any page, including index.html, is written."""
    _edit_manifest(project, lambda d: d["models"][0].update(name=name))
    outer = project.parent
    before = _html_files(outer)

    with pytest.raises(DocsError) as excinfo:
        generate_docs(project)

    assert _html_files(outer) == before
    assert not (project / "target" / "docs").exists()
    assert "ESCAPED" not in str(excinfo.value)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(models="nope"),
        lambda d: d.pop("generated_at"),
        lambda d: d["models"].append("not-a-dict"),
        lambda d: d["models"][0].pop("name"),
        lambda d: d["models"][0].update(name=7),
    ],
)
def test_malformed_manifest_is_a_docs_error(project: Path, mutate: Any) -> None:
    _edit_manifest(project, mutate)
    with pytest.raises(DocsError):
        generate_docs(project)
    assert not (project / "target" / "docs").exists()


def test_unreadable_manifest_is_a_docs_error(project: Path) -> None:
    (project / "target" / MANIFEST_FILENAME).write_text("{not json", encoding="utf-8")
    with pytest.raises(DocsError):
        generate_docs(project)


@pytest.mark.parametrize(
    "payload",
    [{"results": [{"status": "ok"}]}, {"results": "x"}, {"results": [3]}, [1]],
)
def test_malformed_run_results_is_a_docs_error(project: Path, payload: object) -> None:
    """An entry without `model_name` used to raise a bare KeyError."""
    (project / "target" / RUN_RESULTS_FILENAME).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DocsError):
        generate_docs(project)
    assert not (project / "target" / "docs").exists()


def test_valid_manifest_still_renders_every_model_page(project: Path) -> None:
    result = generate_docs(project)
    names = {p.name for p in result.output_dir.glob("model_*.html")}
    assert names
    assert "index.html" in {p.name for p in result.output_dir.glob("*.html")}
