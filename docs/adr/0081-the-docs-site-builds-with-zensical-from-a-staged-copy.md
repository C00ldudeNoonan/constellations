# ADR-0081: The docs site builds with Zensical, from a copy staged before each build

- **Status:** accepted
- **Date:** 2026-12-22
- **Prompted by:** #980 (ALE-1131, theme ALE-1124); supersedes ADR-0080's
  choice of generator

## Context

ADR-0080 built the docs site with MkDocs 1.6 and Material for MkDocs. A hook,
`scripts/docs_site.py`, adapted the GitHub-written Markdown at build time. It
served the README as the home page, rewrote links that leave `docs/` to
GitHub, cut `docs/reference.md` into one page per section (#976), and checked
that the nav places each of those pages (#978).

ADR-0080 named Zensical as the exit, because MkDocs 1.x has had no release
since 2024-08-30 and Material's 1.x support is announced to end on
2027-05-05. On 2026-12-22 three replacements were built against these docs, in
scratch folders outside the repository. Each one had to reproduce the current
site: home page, link rewrite, reference split, Diátaxis nav, search, and a
strict build that fails on a broken page or anchor.

## Decision

Build with Zensical, pinned exactly (`zensical==0.1.7` in the `docs` group).
It reads `mkdocs.yml` unchanged apart from two settings.

Zensical accepts `hooks:` but never calls them, so `scripts/docs_site.py` is
now a command that runs before the build. It writes the site's sources into
`site-src/`: the README as `index.md`, the reference as its pages, and every
other published page, each with its links rewritten. It fails if the nav
misses a reference page. `mkdocs.yml` sets `docs_dir: site-src` and has no
`hooks:`. The docs workflow runs `python scripts/docs_site.py`, then
`zensical build --strict`.

The staged copy is not the site-only tree ADR-0080 rejected. That tree was
a fork that people would edit and that tests would have to pin. `site-src/`
is regenerated from `docs/` on every build. It is git-ignored, and a marker
file stops staging from ever deleting a folder it did not write. The source
of truth is still the Markdown that GitHub renders.

## Alternatives considered

### Stay on MkDocs Material until its 1.x support ends

This needs no work now, but the move is still coming. The experiment showed
it costs one staging step, and the staging functions already existed as the
hook's. Moving while the site is new means no deployed URLs depend on the old
build. The pin and the strict build are what protect us from Zensical being
pre-1.0.

### VitePress 1.6.4

A clean build took about 250 lines of JavaScript: a markdown-it port of the
link rewrite, a pre-build split, and a post-build anchor checker, because
VitePress checks pages but not anchors. Vue compiles `{{ }}` inside inline
code. One of the 12 such spans stopped the build, and the other 11 would have
rendered evaluated instead of as text, with no error. Its default heading
ids differ from GitHub's. It has had no stable release since 2025-08-05, and
2.0 is still alpha.

### Starlight 0.43.4 (Astro 7.5)

A 254-line content loader replaced the hook. It derives titles from the first
H1, because Starlight requires a frontmatter `title` and no file here has
one. Its link validator catches broken anchors, and its heading ids already
match GitHub's. But it needs Node 22.23 or later (this machine had 22.14) and
162 MB of dependencies, and it ships a breaking minor every two to three
months.

Both JavaScript options would add a second toolchain to a Python-only
repository and a port of the hook to maintain, for no measured gain in
output, search or build time.

### Keep the hooks and wait for Zensical to run them

Zensical describes hook support as partial. Waiting would leave the exit
blocked on someone else's roadmap. Staging works today, and the functions
are the same either way: if Zensical starts running hooks, nothing forces a
change back.

## Consequences

* **Build in two steps,** locally and in CI: stage, then build.
  `zensical serve` watches `site-src/`, not `docs/`, so after editing a page,
  run the staging command again to see the change.
* **A hook in `mkdocs.yml` would silently do nothing.** A test pins that
  `mkdocs.yml` has no `hooks:` and that the workflow stages before it builds.
* **Unpublished folders are left out by staging,** not by `exclude_docs`:
  `docs/research/`, `docs/private/`, `_scratch/` and the ADR template are never
  written to `site-src/`. ADR-0080's "list an excluded file twice" consequence
  becomes once, in `GITHUB_ONLY`, which both skips the file and sends links
  to it to GitHub.
* **Zensical builds a page left out of the nav without a word,** even in
  strict mode. The staging step's nav check is the only guard for the
  reference pages. The ADRs remain outside the nav, reached from the ADR
  index, as before.
* **No "edit this page" link.** The site never enabled one. `edit_uri` is
  removed, because staged paths such as `index.md` and `reference/*.md` do
  not exist in `docs/`.
* **Pre-1.0 dependency.** Zensical moves fast, so it is pinned exactly.
  Raising the pin is a PR, and the strict build in the docs workflow is its
  check.

## Evidence

* Zensical 0.1.7, read 2026-12-22. `hooks` is accepted as a configuration
  key (`zensical/config.py`), and nothing in the package calls a hook event.
  The first build of the unchanged repository failed strict mode on 7 links
  that `docs_site.py` would have rewritten.
* After staging, the strict build was clean: 138 pages, about 4–5 s. MkDocs
  took about 6 s on the same machine. Search indexes all 38 reference pages,
  and a planted broken anchor and a planted missing page each failed the
  build.
* VitePress and Starlight figures come from the 2026-12-22 prototypes:
  VitePress built in 9–13 s with 99 MB of `node_modules`, Starlight in 7–8 s
  with 162 MB.
