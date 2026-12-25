"""The docs site's staging: link rewriting, the reference split and the nav check.

Issues #974, #976, #978 and #980; ADR-0080 and ADR-0081.

`scripts/docs_site.py` lets the Markdown under `docs/` stay written for GitHub
while the site serves a staged copy of it. If a rewrite is wrong, a link
breaks on the site and nowhere else. These tests pin each kind of link. The
strict `zensical build` in the docs workflow catches a link to a page or
anchor that does not exist, but not a link sent to the wrong place.
"""

from __future__ import annotations

import importlib.util
import json
import re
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


def test_a_link_whose_text_wraps_is_still_rewritten() -> None:
    """Issue #984: a wrapped link into the reference went unrewritten once its
    heading moved to another page, and the strict build failed on it."""
    markdown = "Switching is [a compatible\nchange](#selectors): under\n"
    assert _rewrite(markdown, "docs/reference.md", "reference/the-cli.md") == (
        "Switching is [a compatible\nchange](selectors.md): under\n"
    )


def test_a_link_never_spans_a_paragraph_break() -> None:
    """Text in square brackets that a later paragraph happens to close is not
    a link, so its target is left alone."""
    markdown = "A [note\n\nthen](CONTRIBUTING.md) here.\n"
    assert _rewrite(markdown, "README.md") == markdown


def test_the_project_links_to_its_docs_site_from_pypi() -> None:
    """The PyPI page's sidebar is built from `[project.urls]`."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert set(project["urls"]) >= {"Documentation", "Source", "Changelog", "Issues"}
    assert project["urls"]["Homepage"] == "https://stel-docs.vercel.app/"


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
    docs dependency group is installed; this runs in the default suite.
    The file name is matched whole: `mcp-reference.md` is another page."""
    pages = [ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]
    link = re.compile(r"\]\(((?:[^)\s]*/)?reference\.md)#([^)\s]+)\)|\]\(#([^)\s]+)\)")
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
    """mkdocs.yml files each split page by topic (#978); the hook checks it at
    build time, and this checks it without the docs dependency group."""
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
    """Without one, the generator lists every page by file name and the topics are lost."""
    assert docs_site.check_nav(None, SPLIT) == [
        "mkdocs.yml has no nav; it must place each page under reference/"
    ]


# -- staging (issue #980): Zensical runs no hooks, so the build reads a copy --


@pytest.fixture(scope="module")
def staged(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("staging") / "site-src"
    docs_site.stage(ROOT, out, _mkdocs_nav())
    return out


def _staged_pages(out: Path) -> set[str]:
    return {path.relative_to(out).as_posix() for path in out.rglob("*.md")}


def test_staging_serves_the_readme_as_the_home_page(staged: Path) -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    home = (staged / "index.md").read_text(encoding="utf-8")
    assert home == _rewrite(readme, "README.md")
    assert "](reference/security-notes.md)" in home


def test_staging_serves_the_reference_as_its_pages(staged: Path) -> None:
    pages = _staged_pages(staged)
    assert "reference.md" not in pages
    assert {uri for uri in pages if uri.startswith("reference/")} == {
        page.src_uri for page in SPLIT.pages
    }
    selectors = next(page for page in SPLIT.sections if page.src_uri == "reference/selectors.md")
    assert (staged / selectors.src_uri).read_text(encoding="utf-8") == _rewrite(
        selectors.markdown, "docs/reference.md", selectors.src_uri
    )


def test_staging_writes_every_other_page_with_its_links_rewritten(staged: Path) -> None:
    published = {
        path.relative_to(ROOT / "docs").as_posix()
        for path in (ROOT / "docs").rglob("*.md")
        if not {"research", "private", "_scratch"} & set(path.relative_to(ROOT / "docs").parts)
    } - {"reference.md", "adr/0000-template.md"}
    assert _staged_pages(staged) == published | {page.src_uri for page in SPLIT.pages}
    mcp = (ROOT / "docs" / "mcp.md").read_text(encoding="utf-8")
    assert (staged / "mcp.md").read_text(encoding="utf-8") == _rewrite(mcp, "docs/mcp.md")


def _repository(root: Path, nav: list[Any] | None = None) -> list[Any]:
    """A minimal repository to stage, and a nav that places its reference."""
    (root / "docs" / "adr").mkdir(parents=True)
    (root / "README.md").write_text("# Home\n\nSee [A](docs/reference.md#a).\n", encoding="utf-8")
    (root / "docs" / "index.md").write_text("stub\n", encoding="utf-8")
    (root / "docs" / "reference.md").write_text("# Ref\n\n## A\n\nText.\n", encoding="utf-8")
    (root / "docs" / "adr" / "0000-template.md").write_text("# Template\n", encoding="utf-8")
    return nav if nav is not None else [{"Ref": ["reference/index.md", "reference/a.md"]}]


def test_staging_leaves_unpublished_docs_off_the_site(tmp_path: Path) -> None:
    """docs/research/ and docs/private/ are never committed (AGENTS.md); a
    local copy must not reach a public site. The ADR template's placeholder
    links are meant to be broken."""
    nav = _repository(tmp_path)
    for folder in ("research", "private", "_scratch", "adr/_scratch"):
        (tmp_path / "docs" / folder).mkdir(parents=True)
        (tmp_path / "docs" / folder / "notes.md").write_text("# Secret\n", encoding="utf-8")
    pages = docs_site.stage(tmp_path, tmp_path / "site-src", nav)
    assert pages == ["index.md", "reference/a.md", "reference/index.md"]
    assert _staged_pages(tmp_path / "site-src") == set(pages)
    assert (tmp_path / "site-src" / "index.md").read_text(encoding="utf-8") == (
        "# Home\n\nSee [A](reference/a.md).\n"
    )


def test_staging_stops_on_a_nav_that_misses_a_reference_page(tmp_path: Path) -> None:
    nav = _repository(tmp_path, [{"Ref": ["reference/index.md"]}])
    with pytest.raises(ValueError, match=re.escape("reference/a.md is in no nav entry")):
        docs_site.stage(tmp_path, tmp_path / "site-src", nav)
    assert not (tmp_path / "site-src").exists()


def test_staging_refuses_a_real_page_where_the_reference_pages_go(tmp_path: Path) -> None:
    nav = _repository(tmp_path)
    (tmp_path / "docs" / "reference").mkdir()
    (tmp_path / "docs" / "reference" / "extra.md").write_text("# Extra\n", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape("move reference/extra.md")):
        docs_site.stage(tmp_path, tmp_path / "site-src", nav)


def test_staging_only_ever_clears_a_folder_it_made(tmp_path: Path) -> None:
    """Restaging replaces the last stage, stale pages included, but a folder
    staging did not write is never deleted (AGENTS.md: cleanup removes only
    stel-owned artifacts)."""
    nav = _repository(tmp_path)
    out = tmp_path / "site-src"
    docs_site.stage(tmp_path, out, nav)
    (out / "stale.md").write_text("# Old\n", encoding="utf-8")
    docs_site.stage(tmp_path, out, nav)
    assert not (out / "stale.md").exists()

    foreign = tmp_path / "elsewhere"
    foreign.mkdir()
    (foreign / "keep.md").write_text("# Mine\n", encoding="utf-8")
    with pytest.raises(ValueError, match="was not made by staging"):
        docs_site.stage(tmp_path, foreign, nav)
    assert (foreign / "keep.md").read_text(encoding="utf-8") == "# Mine\n"


def test_the_command_stages_into_the_folder_the_config_names(tmp_path: Path) -> None:
    nav = _repository(tmp_path)
    config = tmp_path / "mkdocs.yml"
    config.write_text(yaml.safe_dump({"docs_dir": "site-src", "nav": nav}), encoding="utf-8")
    assert docs_site.main(["--config", str(config)]) == 0
    assert (tmp_path / "site-src" / "reference" / "a.md").is_file()
    # Any other docs_dir is refused: `docs` would mean deleting the sources.
    config.write_text(yaml.safe_dump({"docs_dir": "docs", "nav": nav}), encoding="utf-8")
    with pytest.raises(ValueError, match="must set docs_dir: site-src"):
        docs_site.main(["--config", str(config)])
    assert (tmp_path / "docs" / "reference.md").is_file()


def test_the_site_builds_from_the_staged_copy_and_runs_no_hooks() -> None:
    """Zensical accepts `hooks:` and never calls them (#980), so a hook added
    to mkdocs.yml would silently do nothing. The workflow must stage first."""
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    assert config["docs_dir"] == "site-src" and "hooks" not in config
    workflow = (ROOT / ".github" / "workflows" / "docs.yml").read_text(encoding="utf-8")
    stage_at = workflow.index("python scripts/docs_site.py")
    assert stage_at < workflow.index("zensical build --strict")


# -- the site's look (issue #1048) --------------------------------------------


def test_the_site_draws_mermaid_and_wears_the_ui_stylesheet(staged: Path) -> None:
    """The docs' diagrams are ```mermaid fences, which GitHub draws and the site
    draws only through superfences' custom fence. Dropping the fence, or the
    stylesheet, from mkdocs.yml still builds: it just renders every diagram as
    code, or the stock theme. The staged copy must carry what the theme names."""
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    superfences = next(
        ext["pymdownx.superfences"]
        for ext in config["markdown_extensions"]
        if isinstance(ext, dict) and "pymdownx.superfences" in ext
    )
    assert {"name": "mermaid", "class": "mermaid"}.items() <= superfences["custom_fences"][
        0
    ].items()
    named = [*config["extra_css"], config["theme"]["logo"], config["theme"]["favicon"]]
    for asset in named:
        assert (staged / asset).read_bytes() == (ROOT / "docs" / asset).read_bytes(), asset
    stylesheet = (ROOT / "docs" / "assets" / "stel.css").read_text(encoding="utf-8")
    ui = (ROOT / "src" / "stel" / "templates" / "docs" / "base.html").read_text(encoding="utf-8")
    for color in ("#fafafa", "#1a1a1a", "#2563eb"):
        assert color in stylesheet and color in ui, color


# -- another host (issue #1031): Vercel serves the site from its domain's root --


def test_a_build_for_another_host_changes_only_the_site_url(tmp_path: Path) -> None:
    """The URL's path prefixes every asset link, so a build made for GitHub
    Pages' `/constellations/` loads no styles on its 404 page at a Vercel root.
    The copy changes that line alone: the nav and comments are the real ones."""
    config = tmp_path / "mkdocs.yml"
    original = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    config.write_text(original, encoding="utf-8")
    written = docs_site.write_site_config(config, "https://docs.example.org")
    assert written == tmp_path / "mkdocs.site.yml"
    copy = written.read_text(encoding="utf-8")
    assert yaml.safe_load(copy)["site_url"] == "https://docs.example.org/"
    changed = [
        (old, new)
        for old, new in zip(original.splitlines(), copy.splitlines(), strict=True)
        if old != new
    ]
    assert changed == [
        (
            "site_url: https://stel-docs.vercel.app/",
            "site_url: https://docs.example.org/",
        )
    ]


@pytest.mark.parametrize(
    "url",
    ["http://stel-docs.vercel.app/", "stel-docs.vercel.app", "https://", "https://a.app/ x"],
)
def test_a_build_for_another_host_needs_an_https_address(tmp_path: Path, url: str) -> None:
    config = tmp_path / "mkdocs.yml"
    config.write_text("site_url: https://example.org/\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be an https:// address"):
        docs_site.write_site_config(config, url)
    assert not (tmp_path / "mkdocs.site.yml").exists()


def test_the_command_writes_the_other_hosts_config_only_when_asked(tmp_path: Path) -> None:
    nav = _repository(tmp_path)
    config = tmp_path / "mkdocs.yml"
    config.write_text(
        "site_url: https://example.org/docs/\n"
        + yaml.safe_dump({"docs_dir": "site-src", "nav": nav}),
        encoding="utf-8",
    )
    assert docs_site.main(["--config", str(config)]) == 0
    assert not (tmp_path / "mkdocs.site.yml").exists()
    assert docs_site.main(["--config", str(config), "--site-url", "https://x.vercel.app/"]) == 0
    site = yaml.safe_load((tmp_path / "mkdocs.site.yml").read_text(encoding="utf-8"))
    assert site["site_url"] == "https://x.vercel.app/" and site["nav"] == nav


def test_vercel_deploys_master_only() -> None:
    """Every deployment, a skipped build included, counts toward the plan's 100
    a day, and branch pushes used them up (issue #1102). The pattern is `**`
    because `*` stops at the slash in `feat/1-name`."""
    vercel = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    assert vercel["git"]["deploymentEnabled"] == {"**": False, "master": True}


def test_vercel_builds_the_site_the_way_the_docs_workflow_does() -> None:
    """Vercel runs vercel.json's commands, never the workflow, so the two
    could drift: this pins that both stage, then build strictly, from the
    docs group alone, and that Vercel serves what the build writes."""
    vercel = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    assert vercel["installCommand"] == "sh scripts/vercel_docs.sh install"
    assert vercel["buildCommand"] == "sh scripts/vercel_docs.sh build"
    assert vercel["outputDirectory"] == "site"
    script = (ROOT / "scripts" / "vercel_docs.sh").read_text(encoding="utf-8")
    assert "sync --only-group docs --locked" in script
    stage_at = script.index("python scripts/docs_site.py")
    assert "--site-url" in script[stage_at:]
    assert stage_at < script.index("zensical build --strict --config-file mkdocs.site.yml")
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "/mkdocs.site.yml" in ignored
