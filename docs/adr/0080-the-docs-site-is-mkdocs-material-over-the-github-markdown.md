# ADR-0080: The docs site is MkDocs Material over the GitHub Markdown, with no site-only copy

- **Status:** accepted; its choice of generator is superseded by
  [ADR-0081](0081-the-docs-site-builds-with-zensical-from-a-staged-copy.md)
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
it fails the PR. A push to `master` deploys to GitHub Pages (Vercel since
#1042: see the amendments).

## Alternatives considered

### Zensical

Zensical is from the Material team, who now recommend it as Material's
successor, and it reads `mkdocs.yml`. It lost on maturity: version 0.1.7 on
2026-12-17.

It is still the migration path, but moving to it is more than a new build
command. A trial build of these docs on 2026-12-22 showed that Zensical
accepts the `hooks:` setting and never runs it. Without the hook there is no
README home page and no GitHub link rewriting, and the strict build fails on 7
links.

What worked in the trial was a pre-build step of about 45 lines. It applies
`scripts/docs_site.py`'s functions to a copy of `docs/`, and Zensical builds
the copy. That gave a clean strict build, with the navigation, tabs, search
and anchor checks all working. So the hook's pure functions are what carry
over, and its MkDocs event wrappers do not.

Chosen on 2026-12-22, with that pre-build step: ADR-0081.

### VitePress

Tried against these docs on 2026-12-22. It reached the same site, but only
after a port of the hook to about 250 lines of JavaScript and a separate
anchor checker. VitePress does not check anchors itself.

Vue also evaluates `{{ }}` in inline code, and these docs use it in 12 places:
* one broke the build;
* the other 11 would render as the value of the expression, not the text, with
  no error.

Its stable line had no release in 16 months, and 2.0 is still alpha.

### Starlight (Astro)

Tried against these docs on 2026-12-22. It reached the same site, and its
heading anchors already match GitHub's. It lost on cost:
* it needs a Node newer than the maintainer's machine has;
* the hook would become a 254-line JavaScript loader, because no page has
  frontmatter to give it a title;
* it is pre-1.0, with a breaking release every two or three months.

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

* **This choice has an end date. Material for MkDocs reaches end of life on
  2027-05-05,** with only critical fixes and security updates until then.
  MkDocs 1.x itself is frozen (1.6.1, 2024-08-30). The docs workflow silences
  Material's advisory with `NO_MKDOCS_2_WARNING`. Move to Zensical before May
  2027, using the pre-build step described above, or sooner if Zensical starts
  running hooks. *Done in #980, the same day: ADR-0081.*
* **Nothing audits the `docs` group.** CI's `pip-audit` covers the dev
  environment, which does not include it, and the docs workflow does not run
  `pip-audit`. The group ships nothing to users, and the site is static.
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
* mkdocs-material's PyPI description, read 2026-12-22: "Material for MkDocs
  reaches end of life on May 5, 2027."
* Trial builds of these docs on 2026-12-22, made outside the repository:
  * Zensical 0.1.7: about 5 s for a clean build;
  * VitePress 1.6.4: 9 to 13 s;
  * Starlight 0.43.4: 7 to 8 s.

  Each reached a clean strict build only with the adaptations described under
  Alternatives considered.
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
- **#980 (ALE-1131) — the site builds with Zensical.** Zensical 0.1.7,
  VitePress 1.6.4 and Starlight 0.43.4 were each built against these docs on
  2026-12-22, and Zensical was chosen. It reads this `mkdocs.yml` but does not
  run hooks, so `scripts/docs_site.py` became a staging step that writes the
  site's sources into a git-ignored `site-src/` before each build. The rule
  above still holds: the Markdown is written for GitHub and nobody edits a
  site-only copy. The measurements and alternatives are in
  [ADR-0081](0081-the-docs-site-builds-with-zensical-from-a-staged-copy.md).
- **Correction to the #976 amendment (ALE-1129):** only
  `tests/test_docs_site.py` reads `docs/reference.md`. Four other tests cite
  it in docstrings, and about seven docs pages link into it. Splitting the
  file in the repository would therefore cost less than that amendment
  said. The build-time cut stays, because it already gives the site every
  benefit.
- **#1031 (ALE-1194): Vercel hosts the site too, and builds it itself.**
  Vercel's Git integration builds from `vercel.json`, which runs the docs
  workflow's staging step and strict build through `scripts/vercel_docs.sh`.
  The alternative was to keep building in GitHub Actions and push the
  finished `site/` with the Vercel CLI. That keeps one build environment, but
  it needs a Vercel token stored as a repository secret, and preview
  deployments would have to be wired up by hand. Letting Vercel build gives
  every branch a preview for free and stores no credential in the repository.
  Two builds can drift, so `tests/test_docs_site.py` pins that both stage and
  then build strictly from the docs group alone. Vercel serves from its
  domain's root, so its build takes its own `site_url`. With GitHub Pages'
  `/constellations/` prefix, every asset link on the 404 page would miss.
- **#1042 (ALE-1203): Vercel is the canonical host, and Pages only
  redirects.** `site_url`, the README, CONTRIBUTING and the PyPI project URLs
  name https://stel-docs.vercel.app/. Switching Pages off was the
  alternative, but it would break every link already out there, including the
  released package's PyPI page until the next release. Instead the docs
  workflow keeps deploying to Pages, but publishes what
  `scripts/docs_redirects.py` writes from the build. That is one stub per
  page, sending the reader to the same path on Vercel with its `#anchor`
  (canonical link, meta refresh, `noindex`), plus a 404 page that maps any
  other `/constellations/...` path the same way.
