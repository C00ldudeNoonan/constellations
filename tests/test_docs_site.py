"""The docs site's link rewriting (issue #974, ADR-0080).

`scripts/docs_site.py` lets the Markdown under `docs/` stay written for GitHub
while the site serves it. If a rewrite is wrong, a link breaks on the site and
nowhere else. These tests pin each kind of link. The strict `mkdocs build` in
the docs workflow catches a link to a page that does not exist, but not a link
sent to the wrong place.
"""
from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/C00ldudeNoonan/constellations"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("docs_site", ROOT / "scripts" / "docs_site.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


docs_site = _load()


def _rewrite(markdown: str, page: str) -> str:
    return docs_site.rewrite_links(markdown, page, is_dir=lambda p: (ROOT / p).is_dir())


@pytest.mark.parametrize(
    ("page", "link", "expected"),
    [
        # The README is the home page: its links into docs/ lose the prefix.
        ("README.md", "docs/reference.md#security-notes", "reference.md#security-notes"),
        ("README.md", "docs/adr/README.md", "adr/README.md"),
        # A link out of docs/ goes to GitHub: a file as a blob, a directory as a tree.
        ("README.md", "CONTRIBUTING.md", f"{GITHUB}/blob/master/CONTRIBUTING.md"),
        ("README.md", "examples/", f"{GITHUB}/tree/master/examples"),
        ("docs/mcp.md", "../src/stel/cli.py", f"{GITHUB}/blob/master/src/stel/cli.py"),
        # Between pages, relative to where the page is served.
        ("docs/architecture/sql-models.md", "../reference.md#tests", "../reference.md#tests"),
        ("docs/adr/README.md", "../../README.md", "../index.md"),
        # Excluded from the site, so it points at GitHub, where it still exists.
        (
            "docs/adr/README.md",
            "0000-template.md",
            f"{GITHUB}/blob/master/docs/adr/0000-template.md",
        ),
        # Left alone: absolute URLs, anchors, mailto.
        ("README.md", "https://pypi.org/project/stel/", "https://pypi.org/project/stel/"),
        ("docs/reference.md", "#selectors", "#selectors"),
        ("README.md", "mailto:x@example.com", "mailto:x@example.com"),
    ],
)
def test_a_link_points_where_it_does_on_github(page: str, link: str, expected: str) -> None:
    assert _rewrite(f"See [it]({link}).\n", page) == f"See [it]({expected}).\n"


def test_images_titles_and_reference_definitions_are_rewritten() -> None:
    markdown = (
        '![diagram](../examples/a.png "A diagram")\n'
        "[ref]: ../CHANGELOG.md#unreleased\n"
    )
    assert _rewrite(markdown, "docs/reference.md") == (
        f'![diagram]({GITHUB}/blob/master/examples/a.png "A diagram")\n'
        f"[ref]: {GITHUB}/blob/master/CHANGELOG.md#unreleased\n"
    )


def test_fenced_code_is_not_rewritten() -> None:
    """A link-shaped string in a code block is an example, not a link."""
    markdown = "```markdown\n[x](CONTRIBUTING.md)\n```\n[y](CONTRIBUTING.md)\n"
    assert _rewrite(markdown, "README.md") == (
        f"```markdown\n[x](CONTRIBUTING.md)\n```\n[y]({GITHUB}/blob/master/CONTRIBUTING.md)\n"
    )


def test_the_home_page_is_the_readme() -> None:
    class _File:
        src_uri = "index.md"

    class _Page:
        file = _File()

    config = {"docs_dir": str(ROOT / "docs")}
    assert docs_site.on_page_read_source(_Page(), config) == (ROOT / "README.md").read_text(
        encoding="utf-8"
    )
    _File.src_uri = "reference.md"
    assert docs_site.on_page_read_source(_Page(), config) is None


def test_the_project_links_to_its_docs_site_from_pypi() -> None:
    """The PyPI page's sidebar is built from `[project.urls]`."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert set(project["urls"]) >= {"Documentation", "Source", "Changelog", "Issues"}
    assert project["urls"]["Homepage"] == "https://c00ldudenoonan.github.io/constellations/"
