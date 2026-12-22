"""MkDocs hooks for the docs site (issue #974, ADR-0080).

The site is built from `docs/`, but the Markdown there is written to be read
on GitHub: it links with repository-relative paths, often to files outside
`docs/` (`../examples/...`, `../src/...`, `../CONTRIBUTING.md`), and the
README links into `docs/`. These hooks keep that Markdown the single source.
They do not fork it into a site-only copy:

* the home page is the README, read in place of the `docs/index.md` stub;
* every relative link is resolved against the page's *repository* path. A
  target inside `docs/` stays a relative link, which MkDocs checks and turns
  into a site URL. A target anywhere else becomes a link to GitHub, so the
  strict build fails only on a link that is broken on GitHub too.

This module imports no MkDocs API. Hooks receive MkDocs objects but read only
`page.file.src_uri` and `config["docs_dir"]`, so ty checks this file without
the docs dependency group installed.
"""
from __future__ import annotations

import posixpath
import re
from pathlib import Path
from typing import Any

REPOSITORY = "https://github.com/C00ldudeNoonan/constellations"
BRANCH = "master"
DOCS = "docs"
# The stub MkDocs serves as the site root. Its source is replaced by README.md.
HOME = "index.md"
# Files under docs/ that mkdocs.yml's `exclude_docs` keeps off the site. A link
# to one points at GitHub instead, where it still exists.
GITHUB_ONLY = frozenset({"docs/adr/0000-template.md"})

# An inline Markdown link or image: `[text](target)` or `![alt](target "title")`.
# Reference-style definitions (`[id]: target`) are matched separately.
_INLINE = re.compile(r"(!?\[[^\]]*\]\()([^)\s]+)((?:\s+\"[^\"]*\")?\))")
_DEFINITION = re.compile(r"^(\s*\[[^\]]+\]:\s*)(\S+)", re.MULTILINE)
_FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})")
_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


def on_page_read_source(page: Any, config: Any, **_: Any) -> str | None:
    """Serve README.md as the home page. MkDocs reads every other page
    itself."""
    if page.file.src_uri != HOME:
        return None
    return (_repository_root(config) / "README.md").read_text(encoding="utf-8")


def on_page_markdown(markdown: str, page: Any, config: Any, **_: Any) -> str:
    root = _repository_root(config)
    return rewrite_links(
        markdown, repository_path(page.file.src_uri), is_dir=lambda p: (root / p).is_dir()
    )


def repository_path(src_uri: str) -> str:
    """Where a site page's Markdown lives in the repository."""
    if src_uri == HOME:
        return "README.md"
    return f"{DOCS}/{src_uri}"


def rewrite_links(markdown: str, page_path: str, *, is_dir: Any) -> str:
    """`markdown`, as written at repository path `page_path`, with each
    relative link rewritten for the site. Fenced code is left alone, since a
    link-shaped string there is an example, not a link."""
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
        line = _INLINE.sub(
            lambda m: m.group(1) + _target(m.group(2), page_path, is_dir) + m.group(3), line
        )
        line = _DEFINITION.sub(
            lambda m: m.group(1) + _target(m.group(2), page_path, is_dir), line
        )
        out.append(line)
    return "".join(out)


def _target(target: str, page_path: str, is_dir: Any) -> str:
    if not target or target.startswith(("#", "/")) or _SCHEME.match(target):
        return target
    path, hash_mark, fragment = target.partition("#")
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(page_path), path))
    if resolved.startswith("../") or resolved == "..":
        # Above the repository root: nothing to point at, so leave it for the
        # strict build to report.
        return target
    suffix = f"{hash_mark}{fragment}"
    site_page = None if resolved in GITHUB_ONLY else _site_path(resolved)
    if site_page is not None:
        here = posixpath.dirname(_site_path(page_path) or HOME)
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
