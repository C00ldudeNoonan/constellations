"""The docs site's staging: link rewriting and the reference split (issues #974, #976,
#978, #981, ADR-0080).

`scripts/docs_site.py` lets the Markdown under `docs/` stay written for GitHub
while the site serves it. If a rewrite is wrong, a link breaks on the site and
nowhere else. These tests pin each kind of link. The strict `zensical build` in
the docs workflow catches a link to a page that does not exist, but not a link
sent to the wrong place.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/C00ldudeNoonan/constellations"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("docs_site", ROOT / "scripts" / "docs_site.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered first: dataclasses look their module up while being defined.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


docs_site = _load()


REFERENCE = (ROOT / "docs" / "reference.md").read_text(encoding="utf-8")
SPLIT = docs_site.split_reference(REFERENCE)


def _rewrite(markdown: str, page: str, site_page: str | None = None) -> str:
    if site_page is None:
        site_page = "index.md" if page == "README.md" else page.removeprefix("docs/")
    return docs_site.rewrite_links(
        markdown,
        page,
        site_page=site_page,
        is_dir=lambda p: (ROOT / p).is_dir(),
        anchors=SPLIT.anchors,
    )


@pytest.mark.parametrize(
    ("page", "link", "expected"),
    [
        # The README is the home page: its links into docs/ lose the prefix.
        ("README.md", "docs/adr/README.md", "adr/README.md"),
        # A link out of docs/ goes to GitHub: a file as a blob, a directory as a tree.
        ("README.md", "CONTRIBUTING.md", f"{GITHUB}/blob/master/CONTRIBUTING.md"),
        ("README.md", "examples/", f"{GITHUB}/tree/master/examples"),
        ("docs/mcp.md", "../src/stel/cli.py", f"{GITHUB}/blob/master/src/stel/cli.py"),
        # Between pages, relative to where the page is served.
        ("docs/architecture/sql-models.md", "../mcp.md#tools", "../mcp.md#tools"),
        ("docs/adr/README.md", "../../README.md", "../index.md"),
        # Excluded from the site, so it points at GitHub, where it still exists.
        (
            "docs/adr/README.md",
            "0000-template.md",
            f"{GITHUB}/blob/master/docs/adr/0000-template.md",
        ),
        # Left alone: absolute URLs, anchors, mailto.
        ("README.md", "https://pypi.org/project/stel/", "https://pypi.org/project/stel/"),
        ("docs/mcp.md", "#tools", "#tools"),
        ("README.md", "mailto:x@example.com", "mailto:x@example.com"),
    ],
)
def test_a_link_points_where_it_does_on_github(page: str, link: str, expected: str) -> None:
    assert _rewrite(f"See [it]({link}).\n", page) == f"See [it]({expected}).\n"


def test_images_titles_and_reference_definitions_are_rewritten() -> None:
    markdown = '![diagram](../examples/a.png "A diagram")\n[ref]: ../CHANGELOG.md#unreleased\n'
    assert _rewrite(markdown, "docs/mcp.md") == (
        f'![diagram]({GITHUB}/blob/master/examples/a.png "A diagram")\n'
        f"[ref]: {GITHUB}/blob/master/CHANGELOG.md#unreleased\n"
    )


def test_fenced_code_is_not_rewritten() -> None:
    """A link-shaped string in a code block is an example, not a link."""
    markdown = "```markdown\n[x](CONTRIBUTING.md)\n```\n[y](CONTRIBUTING.md)\n"
    assert _rewrite(markdown, "README.md") == (
        f"```markdown\n[x](CONTRIBUTING.md)\n```\n[y]({GITHUB}/blob/master/CONTRIBUTING.md)\n"
    )


def test_the_project_links_to_its_docs_site_from_pypi() -> None:
    """The PyPI page's sidebar is built from `[project.urls]`."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert set(project["urls"]) >= {"Documentation", "Source", "Changelog", "Issues"}
    assert project["urls"]["Homepage"] == "https://c00ldudenoonan.github.io/constellations/"


# -- the reference, one page per section (issue #976) ------------------------


def _top_level_sections(markdown: str) -> list[str]:
    """The `## ` headings outside fenced code, counted independently of the hook."""
    found, fence = [], None
    for line in markdown.splitlines():
        marker = line.lstrip()[:3]
        if marker in ("```", "~~~"):
            fence = None if fence == marker else (fence or marker)
            continue
        if fence is None and line.startswith("## "):
            found.append(line[3:].strip())
    return found


def test_the_reference_is_one_page_per_top_level_section() -> None:
    sections = _top_level_sections(REFERENCE)
    assert len(SPLIT.sections) == len(sections) > 30
    assert SPLIT.overview.src_uri == "reference/index.md"
    security = next(page for page in SPLIT.sections if page.title == "Security Notes")
    assert security.src_uri == "reference/security-notes.md"
    # Its heading is the page's title, and its subsections move up a level.
    assert security.markdown.startswith("# Security Notes\n")
    assert "\n## Trust model & filesystem boundaries\n" in security.markdown
    lines = security.markdown.splitlines(keepends=True)
    assert [
        line
        for n, line in enumerate(lines)
        if _is_heading(security.markdown, n, line) and line.startswith("# ")
    ] == ["# Security Notes\n"]


def test_splitting_the_reference_loses_and_reorders_nothing() -> None:
    """Every line of reference.md is on exactly one page, in order: the
    overview's head, then each section with its headings put back a level."""
    head = SPLIT.overview.markdown.split("\n\n## Sections\n\n")[0]
    body = "".join(
        "".join(
            "#" + line if _is_heading(page.markdown, number, line) else line
            for number, line in enumerate(page.markdown.splitlines(keepends=True))
        )
        for page in SPLIT.sections
    )
    assert REFERENCE.endswith(body)
    assert REFERENCE[: len(REFERENCE) - len(body)].rstrip("\n") == head


def _is_heading(markdown: str, line_number: int, line: str) -> bool:
    return re.match(r"#{1,6} ", line) is not None and not _in_fence(markdown, line_number)


def _in_fence(markdown: str, line_number: int) -> bool:
    fence = None
    for line in markdown.splitlines()[:line_number]:
        marker = line.lstrip()[:3]
        if marker in ("```", "~~~"):
            fence = None if fence == marker else (fence or marker)
    return fence is not None


def test_the_overview_lists_every_section_page() -> None:
    links = _rewrite(SPLIT.overview.markdown, "docs/reference.md", "reference/index.md")
    for page in SPLIT.sections:
        assert f"- [{page.title}]({page.src_uri.removeprefix('reference/')})\n" in links


@pytest.mark.parametrize(
    ("page", "site_page", "link", "expected"),
    [
        # A section's own anchor is its page.
        ("README.md", None, "docs/reference.md#security-notes", "reference/security-notes.md"),
        (
            "docs/mcp.md",
            None,
            "reference.md#warehouse-table-sources",
            "reference/warehouse-table-sources.md",
        ),
        # A subsection's anchor is its page, at that heading.
        (
            "docs/architecture/sql-models.md",
            None,
            "../reference.md#bounding-duckdbs-memory",
            "../reference/profiles.md#bounding-duckdbs-memory",
        ),
        # The reference with no anchor is its overview.
        ("README.md", None, "docs/reference.md", "reference/index.md"),
        # Inside the reference, an anchor on another page now crosses pages...
        ("docs/reference.md", "reference/the-cli.md", "#selectors", "selectors.md"),
        # ...and one on the same page stays on it.
        ("docs/reference.md", "reference/the-cli.md", "#the-cli", "the-cli.md"),
        # An anchor the reference does not have keeps its name, on the
        # overview, where the strict build reports it.
        (
            "README.md",
            None,
            "docs/reference.md#no-such-heading",
            "reference/index.md#no-such-heading",
        ),
    ],
)
def test_a_link_into_the_reference_reaches_the_page_that_holds_its_heading(
    page: str, site_page: str | None, link: str, expected: str
) -> None:
    assert _rewrite(f"See [it]({link}).\n", page, site_page) == f"See [it]({expected}).\n"


def test_a_repeated_heading_keeps_the_anchor_its_links_use() -> None:
    """The single file numbers a repeated heading `example_1`; on its own
    page it is the first, so `example`. A link written for GitHub still says
    `example_1`."""
    split = docs_site.split_reference(
        "# Ref\n\n## A\n\n### Example\n\n## B\n\n### Example\n\n```md\n## Not a section\n```\n"
    )
    assert [page.src_uri for page in split.sections] == ["reference/a.md", "reference/b.md"]
    assert split.anchors["example"] == "reference/a.md#example"
    assert split.anchors["example_1"] == "reference/b.md#example"
    assert split.sections[1].markdown.endswith("```md\n## Not a section\n```\n")


@pytest.mark.parametrize(
    ("heading", "anchor"),
    [
        ("Planning a change (`stel plan`)", "planning-a-change-stel-plan"),
        ("`on_index_change: online`", "on_index_change-online"),
        ("`kind:` \u2014 select by what a step *is*", "kind-select-by-what-a-step-is"),
        ("Trust model & filesystem boundaries", "trust-model-filesystem-boundaries"),
        ("Bounding DuckDB's memory", "bounding-duckdbs-memory"),
        # Code is literal: underscores there are not emphasis.
        ("Ignoring `_scratch_` folders", "ignoring-_scratch_-folders"),
        ("A [linked](https://example.com) __strong__ word", "a-linked-strong-word"),
    ],
)
def test_a_heading_gets_the_anchor_the_toc_extension_gives_it(heading: str, anchor: str) -> None:
    """The ids must match what Python-Markdown renders, or a remapped link
    names an anchor the page does not have. The strict build checks every
    real link; these pin the cases the reference's headings exercise."""
    assert docs_site.slugify(docs_site.heading_text(heading)) == anchor


def test_every_link_to_the_reference_names_a_heading_it_has() -> None:
    """The docs workflow's strict build checks this too, but only where the
    docs dependency group is installed; this runs in the default suite."""
    pages = [ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]
    link = re.compile(r"\]\(([^)\s]*reference\.md)#([^)\s]+)\)|\]\(#([^)\s]+)\)")
    missing = []
    for path in pages:
        if {"research", "private", "_scratch"} & set(path.relative_to(ROOT).parts):
            continue
        for match in link.finditer(path.read_text(encoding="utf-8")):
            fragment = match.group(2) or match.group(3)
            if match.group(3) and path.name != "reference.md":
                continue
            if fragment not in SPLIT.anchors:
                missing.append(f"{path.relative_to(ROOT)}: #{fragment}")
    assert not missing


def _mkdocs_nav() -> list[object]:
    return yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))["nav"]


def _nav_of_every_page() -> list[object]:
    return [{"Home": "index.md"}, {"Reference": [page.src_uri for page in SPLIT.pages]}]


def test_the_site_nav_places_every_reference_page_exactly_once() -> None:
    """mkdocs.yml files each split page by topic (#978); staging checks it
    before every build, and this checks it without the docs dependency group."""
    assert docs_site.check_nav(_mkdocs_nav(), SPLIT) == []


def test_the_site_nav_is_organized_by_diataxis() -> None:
    """ALE-1129: learn, do, look up, understand, then the project's own pages."""
    tops = [next(iter(entry)) for entry in _mkdocs_nav() if isinstance(entry, dict)]
    assert tops == [
        "Home",
        "Get started",
        "How-to guides",
        "Reference",
        "Concepts",
        "Decisions",
        "Contributing",
    ]


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        # A new `## ` section builds a page that no menu reaches.
        (
            lambda nav: nav[1]["Reference"].remove("reference/tests.md"),
            "reference/tests.md is in no nav entry",
        ),
        (
            lambda nav: nav[1]["Reference"].append({"Again": "reference/tests.md"}),
            "reference/tests.md is in the nav 2 times",
        ),
        # A renamed heading leaves its nav entry pointing at nothing.
        (
            lambda nav: nav[1]["Reference"].append("reference/renamed-heading.md"),
            "reference/renamed-heading.md is in the nav, "
            "but docs/reference.md has no section for it",
        ),
        (
            lambda nav: nav.append({"Old": "reference.md"}),
            "reference.md is in the nav, but the site serves it as reference/",
        ),
    ],
)
def test_the_nav_check_reports_a_page_the_nav_gets_wrong(
    change: Callable[[list[Any]], None], problem: str
) -> None:
    nav: list[Any] = _nav_of_every_page()
    assert docs_site.check_nav(nav, SPLIT) == []
    change(nav)
    assert docs_site.check_nav(nav, SPLIT) == [problem]


def test_the_nav_check_requires_a_nav() -> None:
    """Without one, MkDocs lists every page alphabetically and the topics are lost."""
    assert docs_site.check_nav(None, SPLIT) == [
        "mkdocs.yml has no nav; it must place each page under reference/"
    ]


# -- staging (issue #981) ------------------------------------------------------


def _repository(tmp_path: Path, nav: list[Any] | None = None) -> Path:
    """A copy of what staging reads: the README, docs/ and mkdocs.yml, with
    `nav` in place of the real one when given."""
    root = tmp_path / "repo"
    root.mkdir()
    shutil.copyfile(ROOT / "README.md", root / "README.md")
    shutil.copytree(
        ROOT / "docs",
        root / "docs",
        ignore=shutil.ignore_patterns(*docs_site.EXCLUDED_DIRS),
    )
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    if nav is not None:
        config["nav"] = nav
    (root / "mkdocs.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return root


def test_staging_writes_the_site_as_the_nav_expects(tmp_path: Path) -> None:
    # The real repository: a directory link (`examples/`) becomes a GitHub
    # tree only where the directory exists.
    out = tmp_path / "out"
    (out / "stale").mkdir(parents=True)
    count = docs_site.stage(ROOT, out)

    staged = {path.relative_to(out).as_posix() for path in out.rglob("*.md")}
    assert count == len(staged)
    # The README is the home page, with its links rewritten for the site.
    home = (out / "index.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert home == _rewrite(readme, "README.md", "index.md")
    # The reference is its split pages, and not the single file.
    assert "reference.md" not in staged
    assert {page.src_uri for page in SPLIT.pages} <= staged
    security = (out / "reference/security-notes.md").read_text(encoding="utf-8")
    assert security.startswith("# Security Notes\n")
    # Every other page under docs/ is staged, except those kept off the site.
    kept = {
        path.relative_to(ROOT / "docs").as_posix()
        for path in (ROOT / "docs").rglob("*.md")
        if path.relative_to(ROOT / "docs").parts[0] not in docs_site.EXCLUDED_DIRS
    } - {"reference.md", "adr/0000-template.md"}
    assert kept <= staged
    assert "adr/0000-template.md" not in staged
    # Nothing from an earlier run survives.
    assert not (out / "stale").exists()


def test_every_nav_entry_is_a_staged_page(tmp_path: Path) -> None:
    """The nav names staged paths, so a page it names that staging does not
    write is a nav entry that leads nowhere."""
    out = tmp_path / "out"
    docs_site.stage(ROOT, out)
    missing = [path for path in docs_site._nav_paths(_mkdocs_nav()) if not (out / path).is_file()]
    assert missing == []


def test_a_kept_off_folder_is_not_staged(tmp_path: Path) -> None:
    root, out = _repository(tmp_path), tmp_path / "out"
    (root / "docs" / "research").mkdir()
    (root / "docs" / "research" / "notes.md").write_text("private\n", encoding="utf-8")
    docs_site.stage(root, out)
    assert not (out / "research").exists()


def test_a_nav_that_misses_a_reference_page_stops_staging(tmp_path: Path) -> None:
    nav: list[Any] = _nav_of_every_page()
    nav[1]["Reference"].remove("reference/selectors.md")
    root, out = _repository(tmp_path, nav), tmp_path / "out"
    with pytest.raises(ValueError, match=re.escape("reference/selectors.md is in no nav entry")):
        docs_site.stage(root, out)
    assert not out.exists()


def test_a_real_file_under_docs_reference_stops_staging(tmp_path: Path) -> None:
    """The split pages are written there; a real page would be overwritten."""
    root, out = _repository(tmp_path), tmp_path / "out"
    (root / "docs" / "reference").mkdir()
    (root / "docs" / "reference" / "extra.md").write_text("# Extra\n", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape("reference/extra.md")):
        docs_site.stage(root, out)
    assert not out.exists()


def test_the_docs_build_runs_staging_then_a_strict_zensical_build() -> None:
    """The workflow is what publishes the site; staging must run before the
    build, and the build must be strict so a broken link fails the PR."""
    steps = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text(encoding="utf-8"))[
        "jobs"
    ]["build"]["steps"]
    commands = [step["run"] for step in steps if "run" in step]
    stage = commands.index("uv run --no-sync python scripts/docs_site.py")
    assert commands.index("uv run --no-sync zensical build --strict") > stage
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    assert config["docs_dir"] == docs_site.STAGED
    assert "hooks" not in config
