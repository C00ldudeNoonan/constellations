# ADR-0080: The docs site is MkDocs Material over the GitHub Markdown, with no site-only copy

- **Status:** accepted
- **Date:** 2026-12-21
- **Prompted by:** #974 (ALE-1125, theme ALE-1124)

## Context

stel's documentation lived only as Markdown in the repository. Nothing was
indexed by search engines, and the PyPI page linked nowhere. In the 60 days to
2026-12-20, pypistats counted 1,653 downloads. Of those, 86% reported no OS or
Python version and arrived on release days, and nearly all the rest were the
maintainer's own installs. A site is the cheapest way to be found.

Three constraints shaped the choice:

* **The Markdown is written for GitHub,** and its links depend on that. They are
  repository-relative, often leave `docs/` (`../examples/`, `../src/`,
  `../CONTRIBUTING.md`), and the README links into `docs/`.
* **Tests pin that Markdown.** Many tests read `docs/reference.md` and the
  README, so they must stay the source.
* **The toolchain must not reach users.** The base install is pinned
  (ADR-0077), and the dev sync CI runs should not grow for a site.

## Decision

Build `docs/` with MkDocs and the Material theme, from a `docs` dependency
group that only the docs workflow syncs. The Markdown stays as it is.

`scripts/docs_site.py` adapts it at build time:

* the README is served as the home page, in place of a `docs/index.md` stub;
* every relative link is resolved against the page's repository path. A link
  into `docs/` stays a site link, which MkDocs checks. A link anywhere else
  becomes a GitHub URL.

The build is strict, so a link broken on the site is broken on GitHub too, and
it fails the PR. A push to `master` deploys to GitHub Pages.

## Alternatives considered

### Zensical

Zensical is from the Material team, who now recommend it over MkDocs 2.0, and
it reads `mkdocs.yml`. It lost on maturity: version 0.1.7 on 2026-12-17, with
hooks support still described as partial. This configuration is the migration
path. When Zensical runs `scripts/docs_site.py` unchanged, switching is a
change to the build command, not a rewrite.

### Sphinx with MyST

Sphinx is long-lived and stable. It lost because MyST resolves links
differently from GitHub, so the same link-rewriting layer would still be
needed, plus a theme and search extension to configure. That is more moving
parts for the same output.

### Move or copy the docs into a site-only tree

A site-only tree would need no hook, but it forks the source. Either the tests
pin a copy that nobody reads, or the copy drifts from what the tests pin. The
hook is about 100 lines with its own test; a fork is a standing maintenance
cost.

### Split `docs/reference.md` into one page per topic now

Splitting would rank better and read better. It is deferred to its own issue
under ALE-1124, because the tests and in-document anchors that point into the
single file would all move with it. (Done at build time instead: see
Amendments.)

## Consequences

* **MkDocs 1.x is effectively frozen** (1.6.1, 2024-08-30), and
  mkdocs-material prints an advisory about it on every build. The docs
  workflow silences it with `NO_MKDOCS_2_WARNING`. If Material stops
  supporting 1.x, the exit is Zensical (above), not a fork.
* **Only the docs workflow audits the `docs` group.** CI's `pip-audit` covers
  the dev environment, and the docs group is not in it. The group ships nothing
  to users, and the site is static.
* **A file excluded from the site must be listed twice:** in `exclude_docs` in
  `mkdocs.yml`, and in `GITHUB_ONLY` in `scripts/docs_site.py`. The second
  sends its links to GitHub. Forget it, and the strict build passes while the
  link 404s on the site.
* **Publishing needs one repository setting:** GitHub Pages must use "GitHub
  Actions" as its source.

## Evidence

* PyPI JSON API, read 2026-12-21:
  * mkdocs 1.6.1, uploaded 2024-08-30;
  * mkdocs-material 9.8.3, uploaded 2026-12-17;
  * zensical 0.1.7, uploaded 2026-12-17.
* The first strict build of the unchanged `docs/` found one broken link. It
  was in `adr/0000-template.md`, whose `nnnn-slug.md` placeholder is meant to
  be broken, so the template is excluded from the site.

## Amendments

- **#976 (ALE-1126) — the reference is served one page per section, cut at
  build time.** `docs/reference.md` stays one file, because the tests read it
  and its links are written against its anchors. The hook cuts it at each
  `## ` heading into pages under `reference/`, raises each page's headings one
  level so the section's heading is the page title, puts what precedes the
  first section on an overview at `reference/` with a list of the sections, and
  expands the `Reference` nav entry into those pages. A link to
  `reference.md#anchor`, from anywhere including the reference itself, goes
  to the page that holds that heading. The hook computes heading ids the way
  the toc extension does, once over the single file (the ids links use) and
  once per page (the ids the site has), so a repeated heading's `_1` suffix
  is mapped too. Splitting the file in the repository was the alternative; it
  would move every test and anchor for a gain only the site sees. Two
  consequences: `docs/reference/` is reserved for the generated pages, and the
  build stops if a real file appears there; and a heading id the hook does
  not reproduce (an explicit `{#id}`, say) makes the strict build fail on the
  links to it rather than send them somewhere wrong.
- **#978 (ALE-1129) — the nav follows Diátaxis, and each reference page is
  placed by hand.** The site's top level is Get started, How-to guides,
  Reference and Concepts (learn, do, look up, understand), then Decisions and
  Contributing, shown as Material tabs. `mkdocs.yml` now names each split
  reference page in the section its content belongs to, so the hook no
  longer expands the `Reference` entry into a flat list in file order (the
  #976 amendment above). Instead the hook fails the build when a split page
  is missing from the nav, listed twice, or named without a section to cut it
  from. It has to: MkDocs reports a page left out of the nav only at INFO
  level, which `--strict` lets through, so a new `## ` section would
  otherwise build into a page no menu reaches. Phase 1 of ALE-1129 moves no
  content. A section that mixes kinds sits where most of it belongs until
  later phases split it.
