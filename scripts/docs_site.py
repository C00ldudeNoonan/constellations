"""MkDocs hooks for the docs site (issues #974, #976 and #978, ADR-0080).

The site is built from `docs/`, but the Markdown there is written to be read
on GitHub: it links with repository-relative paths, often to files outside
`docs/` (`../examples/...`, `../src/...`, `../CONTRIBUTING.md`), and the
README links into `docs/`. These hooks keep that Markdown the single source.
They do not fork it into a site-only copy:

* the home page is the README, read in place of the `docs/index.md` stub;
* `docs/reference.md` is served as one page per top-level (`## `) section
  under `reference/`, plus an overview at `reference/`, so a search result or
  a search engine lands on the topic rather than on one 8,000-line page. The
  file stays one file in the repository; the pages exist only in the build.
  `mkdocs.yml` files each page by topic, and the build fails if one is left
  out of the nav;
* every relative link is resolved against the page's *repository* path. A
  target inside `docs/` stays a relative link, which MkDocs checks and turns
  into a site URL; a link to an anchor of the reference goes to the page that
  holds that heading. A target anywhere else becomes a link to GitHub, so the
  strict build fails only on a link that is broken on GitHub too.

This module imports no MkDocs API. Hooks receive MkDocs objects and build new
files through the class of one they were given, so ty checks this file
without the docs dependency group installed.
"""

from __future__ import annotations

import html
import posixpath
import re
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

REPOSITORY = "https://github.com/C00ldudeNoonan/constellations"
BRANCH = "master"
DOCS = "docs"
# The stub MkDocs serves as the site root. Its source is replaced by README.md.
HOME = "index.md"
# The long reference, and the folder its per-section pages are served from.
REFERENCE = "reference.md"
REFERENCE_PAGES = "reference"
REFERENCE_OVERVIEW = f"{REFERENCE_PAGES}/index.md"
# Files under docs/ that mkdocs.yml's `exclude_docs` keeps off the site. A link
# to one points at GitHub instead, where it still exists.
GITHUB_ONLY = frozenset({"docs/adr/0000-template.md"})

# An inline Markdown link or image: `[text](target)` or `![alt](target "title")`.
# Reference-style definitions (`[id]: target`) are matched separately.
_INLINE = re.compile(r"(!?\[[^\]]*\]\()([^)\s]+)((?:\s+\"[^\"]*\")?\))")
_DEFINITION = re.compile(r"^(\s*\[[^\]]+\]:\s*)(\S+)", re.MULTILINE)
_FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})")
_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
_CODE_SPAN = re.compile(r"(`+)(.+?)\1")
_LINK_TEXT = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_STAR_EMPHASIS = re.compile(r"(\*{1,3})(\S(?:.*?\S)?)\1")
# Python-Markdown leaves an underscore inside a word alone (`on_index_change`).
_UNDERSCORE_EMPHASIS = re.compile(r"(?<!\w)(_{1,3})(\S(?:.*?\S)?)\1(?!\w)")
_TAG = re.compile(r"<[^>]+>")
_ID_COUNT = re.compile(r"^(.*)_([0-9]+)$")

# The reference as split for this build, set by `on_config`.
_split: ReferenceSplit | None = None


@dataclass(frozen=True)
class ReferencePage:
    """One page of the split reference."""

    src_uri: str
    title: str
    markdown: str


@dataclass(frozen=True)
class ReferenceSplit:
    """`docs/reference.md` as the site serves it.

    `anchors` maps each heading id the single file has (what a link written
    for GitHub names) to `src_uri#id` on the page that now holds the heading;
    a section's own heading maps to its page alone.
    """

    overview: ReferencePage
    sections: tuple[ReferencePage, ...]
    anchors: dict[str, str]

    @property
    def pages(self) -> tuple[ReferencePage, ...]:
        return (self.overview, *self.sections)


# -- hooks ------------------------------------------------------------------


def on_config(config: Any, **_: Any) -> Any:
    """Split the reference, and check that `mkdocs.yml` places every page of
    it in the nav exactly once."""
    global _split
    source = (Path(config["docs_dir"]) / REFERENCE).read_text(encoding="utf-8")
    _split = split_reference(source)
    problems = check_nav(config["nav"], _split)
    if problems:
        raise ValueError("docs_site: the nav does not match the reference:\n" + "\n".join(problems))
    return config


def on_files(files: Any, config: Any, **_: Any) -> Any:
    """Serve the split pages in place of `reference.md`."""
    split = _require_split()
    single = files.get_file_from_path(REFERENCE)
    taken = [f.src_uri for f in files if f.src_uri.startswith(f"{REFERENCE_PAGES}/")]
    if single is None or taken:
        raise ValueError(
            f"docs_site: expected docs/{REFERENCE} and nothing under docs/{REFERENCE_PAGES}/, "
            f"which the build writes; found {taken or 'no reference'}"
        )
    files.remove(single)
    for page in split.pages:
        generated = type(single).generated(config, page.src_uri, content=page.markdown)
        # "Edit this page" opens the one file the page was cut from.
        generated.edit_uri = single.edit_uri
        files.append(generated)
    return files


def on_page_read_source(page: Any, config: Any, **_: Any) -> str | None:
    """Serve README.md as the home page. MkDocs reads every other page
    itself."""
    if page.file.src_uri != HOME:
        return None
    return (_repository_root(config) / "README.md").read_text(encoding="utf-8")


def on_page_markdown(markdown: str, page: Any, config: Any, **_: Any) -> str:
    root = _repository_root(config)
    src_uri = page.file.src_uri
    return rewrite_links(
        markdown,
        repository_path(src_uri),
        site_page=src_uri,
        is_dir=lambda p: (root / p).is_dir(),
        anchors=_require_split().anchors,
    )


# -- splitting the reference -------------------------------------------------


def split_reference(markdown: str) -> ReferenceSplit:
    """Cut the reference at each `## ` heading.

    Each section becomes a page whose `## ` heading is its title (`# `), with
    every deeper heading raised one level to match. What precedes the first
    section is the overview, followed by a list of the sections. Heading ids
    are computed the way the toc extension computes them, once over the single
    file (the ids its links use) and once per page (the ids the site has), so
    a link to any heading can be sent to the right page.
    """
    lines = markdown.splitlines(keepends=True)
    headings = list(_headings(lines))
    starts = [index for index, level, _ in headings if level == 2]
    if not starts:
        raise ValueError(f"docs_site: docs/{REFERENCE} has no `## ` section to split at")

    single_ids: set[str] = set()
    text_of = {index: heading_text(text) for index, _, text in headings}
    slug_of = {index: slugify(text) for index, text in text_of.items()}
    original = {index: _unique(slug, single_ids) for index, slug in slug_of.items()}

    bounds = [0, *starts, len(lines)]
    sections: list[ReferencePage] = []
    anchors: dict[str, str] = {}
    for start, end in pairwise(bounds[1:]):
        src_uri = f"{REFERENCE_PAGES}/{original[start]}.md"
        page_ids: set[str] = set()
        body: list[str] = []
        for offset, line in enumerate(lines[start:end]):
            index = start + offset
            if index in original:
                local = _unique(slug_of[index], page_ids)
                anchors[original[index]] = src_uri if index == start else f"{src_uri}#{local}"
                line = line[1:]  # `## X` -> `# X`, `### Y` -> `## Y`
            body.append(line)
        sections.append(ReferencePage(src_uri, text_of[start], "".join(body)))

    overview_ids: set[str] = set()
    for index, _, _ in headings:
        if index < starts[0]:
            anchors[original[index]] = (
                f"{REFERENCE_OVERVIEW}#{_unique(slug_of[index], overview_ids)}"
            )
    contents = "".join(
        f"- [{page.title}](#{original[start]})\n"
        for page, start in zip(sections, starts, strict=True)
    )
    head = "".join(lines[: starts[0]]).rstrip("\n")
    overview = ReferencePage(REFERENCE_OVERVIEW, "Overview", f"{head}\n\n## Sections\n\n{contents}")
    return ReferenceSplit(overview, tuple(sections), anchors)


def check_nav(nav: list[Any] | None, split: ReferenceSplit) -> list[str]:
    """What is wrong with where `nav` puts the reference's pages: one missing
    from the nav, listed twice, or named but not produced by the split. Empty
    when the nav is right.

    The nav files reference pages by topic (ADR-0080, #978), so a new `## `
    section needs a place in it. MkDocs reports a page left out of the nav
    only at INFO level, which `--strict` lets through: without this check a
    new section would build into a page no menu reaches."""
    if nav is None:
        return [f"mkdocs.yml has no nav; it must place each page under {REFERENCE_PAGES}/"]
    named = [path for path in _nav_paths(nav) if path.startswith(f"{REFERENCE_PAGES}/")]
    produced = [page.src_uri for page in split.pages]
    problems = [f"{uri} is in no nav entry" for uri in produced if uri not in named]
    problems += [
        f"{uri} is in the nav {named.count(uri)} times" for uri in produced if named.count(uri) > 1
    ]
    problems += [
        f"{uri} is in the nav, but docs/{REFERENCE} has no section for it"
        for uri in dict.fromkeys(named)
        if uri not in produced
    ]
    if REFERENCE in _nav_paths(nav):
        problems.append(f"{REFERENCE} is in the nav, but the site serves it as {REFERENCE_PAGES}/")
    return problems


def _nav_paths(item: Any) -> Iterator[str]:
    """Every entry in a nav that names a page or link: sections are dicts
    and lists, entries are strings."""
    if isinstance(item, str):
        yield item
    elif isinstance(item, dict):
        for value in item.values():
            yield from _nav_paths(value)
    elif isinstance(item, list):
        for child in item:
            yield from _nav_paths(child)


def heading_text(source: str) -> str:
    """A heading's Markdown source as the text the toc extension slugifies:
    code spans keep their content, links their text, emphasis loses its
    markers."""
    parts: list[str] = []
    cursor = 0
    for match in _CODE_SPAN.finditer(source):
        parts.append(_plain(source[cursor : match.start()]))
        parts.append(match.group(2).strip())
        cursor = match.end()
    parts.append(_plain(source[cursor:]))
    return "".join(parts)


def slugify(value: str) -> str:
    """`markdown.extensions.toc.slugify` with its default separator."""
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^\w\s-]", "", value).strip().lower()
    return re.sub(r"[-\s]+", "-", value)


def _plain(source: str) -> str:
    text = _LINK_TEXT.sub(r"\1", source)
    for _ in range(3):  # nested emphasis: ***x***, **_x_**
        text = _STAR_EMPHASIS.sub(r"\2", text)
        text = _UNDERSCORE_EMPHASIS.sub(r"\2", text)
    return html.unescape(_TAG.sub("", text))


def _unique(slug: str, taken: set[str]) -> str:
    """`markdown.extensions.toc.unique`: `x`, then `x_1`, `x_2`, ..."""
    if slug in taken or not slug:
        match = _ID_COUNT.match(slug)
        base, count = (match.group(1), int(match.group(2))) if match else (slug, 0)
        while slug in taken or not slug:
            count += 1
            slug = f"{base}_{count}"
    taken.add(slug)
    return slug


def _headings(lines: list[str]) -> Iterator[tuple[int, int, str]]:
    """(line index, level, text) of each ATX heading outside fenced code."""
    fence: str | None = None
    for index, line in enumerate(lines):
        opened = _FENCE.match(line)
        if fence is not None:
            if opened and opened.group(2).startswith(fence):
                fence = None
            continue
        if opened:
            fence = opened.group(2)
            continue
        heading = _HEADING.match(line.rstrip("\n"))
        if heading:
            yield index, len(heading.group(1)), heading.group(2)


def _require_split() -> ReferenceSplit:
    if _split is None:
        raise RuntimeError("docs_site: on_config has not split the reference")
    return _split


# -- links -------------------------------------------------------------------


def repository_path(src_uri: str) -> str:
    """Where a site page's Markdown lives in the repository."""
    if src_uri == HOME:
        return "README.md"
    if src_uri.startswith(f"{REFERENCE_PAGES}/"):
        return f"{DOCS}/{REFERENCE}"
    return f"{DOCS}/{src_uri}"


def rewrite_links(
    markdown: str,
    page_path: str,
    *,
    site_page: str,
    is_dir: Callable[[str], bool],
    anchors: dict[str, str],
) -> str:
    """`markdown`, as written at repository path `page_path` and served at
    `site_page`, with each relative link rewritten for the site. `anchors` is
    `ReferenceSplit.anchors`. Fenced code is left alone, since a link-shaped
    string there is an example, not a link."""
    here = posixpath.dirname(site_page)

    def target(link: str) -> str:
        return _target(link, page_path, here, is_dir, anchors)

    out: list[str] = []
    fence: str | None = None
    for line in markdown.splitlines(keepends=True):
        opened = _FENCE.match(line)
        if fence is not None:
            if opened and opened.group(2).startswith(fence):
                fence = None
            out.append(line)
            continue
        if opened:
            fence = opened.group(2)
            out.append(line)
            continue
        line = _INLINE.sub(lambda m: m.group(1) + target(m.group(2)) + m.group(3), line)
        line = _DEFINITION.sub(lambda m: m.group(1) + target(m.group(2)), line)
        out.append(line)
    return "".join(out)


def _target(
    target: str,
    page_path: str,
    here: str,
    is_dir: Callable[[str], bool],
    anchors: dict[str, str],
) -> str:
    if not target or target.startswith("/") or _SCHEME.match(target):
        return target
    path, hash_mark, fragment = target.partition("#")
    if not path and page_path != f"{DOCS}/{REFERENCE}":
        return target
    resolved = (
        page_path
        if not path
        else posixpath.normpath(posixpath.join(posixpath.dirname(page_path), path))
    )
    if resolved.startswith("../") or resolved == "..":
        # Above the repository root: nothing to point at, so leave it for the
        # strict build to report.
        return target
    suffix = f"{hash_mark}{fragment}"
    site_page = None if resolved in GITHUB_ONLY else _site_path(resolved)
    if site_page == REFERENCE:
        # An unknown anchor keeps its name, on the overview, for the strict
        # build to report.
        site_page, suffix = anchors.get(fragment, f"{REFERENCE_OVERVIEW}{suffix}"), ""
    if site_page is not None:
        return posixpath.relpath(site_page, here or ".") + suffix
    kind = "tree" if is_dir(resolved) else "blob"
    return f"{REPOSITORY}/{kind}/{BRANCH}/{resolved}{suffix}"


def _site_path(resolved: str) -> str | None:
    """The page's path inside the site, or None when it is not in the site."""
    if resolved == "README.md":
        return HOME
    if resolved.startswith(f"{DOCS}/"):
        return resolved[len(DOCS) + 1 :]
    return None


def _repository_root(config: Any) -> Path:
    return Path(config["docs_dir"]).parent
