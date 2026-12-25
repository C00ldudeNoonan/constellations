# Contributing to stel

stel is a small, focused Python project. Contributions welcome.

## Setup

```bash
git clone https://github.com/C00ldudeNoonan/dbt-ml constellations
cd constellations/stel
uv sync --all-extras --dev --locked
uv run pytest -q
```

## Local checks (required before opening a PR)

```bash
uv run pip-audit --skip-editable  # dependency advisories
uv run ruff check                 # lint
uv run ty check                   # type checking
uv run pytest -q                  # tests
```

ty is the required and only static type checker, and it checks the whole
project — `src/stel`, `tests`, `examples`, `scripts`, and the focused static
compatibility fixtures in `typecheck/`. Ruff's ANN and PYI rules enforce
annotation *presence* on package source only (tests and examples are exempt so
fixture code needn't be fully annotated, but ty still type-checks their bodies).
Explicit `Any` remains permitted at validated dynamic, SDK, and
optional-dependency boundaries; in test doubles, prefer `cast(Any, obj)` over a
suppression comment. Do not add broad suppressions to keep the command clean. CI
and release validation run the same checks; the workflows live in the
repository-level `.github/workflows/` directory.

One CI check has no local equivalent. The `codeql` workflow runs GitHub's code
scanning over the `python` and `actions` sources and reports to the Security
tab, so a finding there arrives on the pull request rather than from the list
above — `actions` in particular covers workflow injection and unpinned-action
classes that ruff, ty and pip-audit cannot see.

## Adding a new backend

1. New file in `src/stel/backends/` inheriting from `BaseBackend`.
2. Decorate the class with `@register`.
3. Implement `name()`, `supported_formats()`, `extract(path, options)`.
   If extraction is built on a third-party parsing library, override
   `version()` to report that library's version and `parser_identity()` to
   return it as well — a library upgrade must re-key incremental extraction
   state, and stel's own source digests cannot see it (issue #363).
   A provider-backed backend that participates in execution budgets must also
   override `extract_with_budget(...)`, perform cache lookup before admission,
   and reserve and settle each real provider call through the supplied guard.
   The inherited method retains legacy check-and-charge accounting, but cannot
   make cache-aware admission atomic around code it does not control.
4. Register the import in `src/stel/backends/__init__.py` (the side-effect
   import is what triggers `@register`).
5. Add a synth generator under `src/stel/synth/` if you want to support
   `stel seed --type <name>`.
6. Add tests under `tests/test_<backend>_backend.py`.
7. Add an init template under `src/stel/templates/<backend>/` if a fresh-
   project starter makes sense.

## Adding a project-local post-extract hook

Use `extraction.post_extract` when a backend can parse the source envelope but
the useful warehouse representation must be derived before publication (for
example, JSON containing a large HTML field). Put the dotted module path in
model YAML and the matching `.py` file inside the project.

1. Expose `run(fields)` or `run(fields, ctx)` and return a mapping whose keys are
   strings. The returned mapping replaces the backend fields, so explicitly
   retain every field that belongs in the output and omit raw payloads.
2. Treat `fields` as untrusted document data. Do not log it or interpolate it
   into exceptions. Hook failures are intentionally surfaced without their raw
   exception detail.
3. Use `ctx.local_path` only when the verified fetched bytes are needed;
   `ctx.document_id`, `source_name`, `source_path`, `source_uri`,
   `source_metadata`, and configured `options` carry safe execution context.
4. Expose `validate_options(options) -> None` when the hook takes options. The
   compiler calls it before source discovery, credentials, or warehouse access.
   Option values affect incremental code identity but are omitted from generated
   manifests; validation failures surface only a stable, value-free diagnostic.
5. Keep imports needed only by the hook lazy and document the required stel
   extra. The hook is trusted project code, not a sandbox or provider boundary.
6. Test that the raw input field is absent from the materialized schema, hook
   source/options change `code_version`, and native batch mode applies the hook
   before fetched-file cleanup when the model supports batching.

Backend warnings and metrics are preserved by the runner; hooks only own the
field mapping. Use a built-in backend plus this hook for project/domain-specific
derivation. Add a package backend only when the parser is reusable and belongs
in stel's installed backend registry.

## Adding a built-in Python transform

1. Put the module under the appropriate package, such as
   `src/stel/text/transforms/`, and expose `run(deps, ctx)` with one or two
   positional arguments.
2. For transforms with options, expose `validate_options(options) -> None`.
   The compiler calls this hook before source discovery, credentials, optional
   SDK initialization, model loading, or warehouse mutation. When the options
   name a file in the project, take the two-argument form
   `validate_options(options, project_dir) -> None` instead and validate that
   file here: by execution the upstream models have already spent provider
   calls and written to the warehouse, so a bad file found then costs all of
   it. The form is chosen by arity, the same way `run(deps)` and
   `run(deps, ctx)` are.
3. When options name the transform's upstream models, also expose
   `declared_dependencies(options) -> Iterable[str]` returning the complete set
   of model names those options require. Implementing it asserts that the
   options fully determine the inputs, so the compiler enforces that
   `depends_on` matches exactly and rejects a misspelled or stale reference
   before any model is materialized. Omit the hook when a transform accepts a
   variable dependency set.
4. A one-to-many transform (many stable child rows per input parent) may opt
   into `materialization: incremental` by exposing
   `declared_incremental_contract(options) -> IncrementalContract`. The contract
   names the output `parent_key` (delete scope) and `child_key` (upsert scope),
   the `parent_source` dependency (and its key column) whose rows define the
   parents, and any `reference_deps`. A reference named as a plain string is
   table-scoped: any change to it invalidates every parent. When the transform
   derives a parent's children from a reference only through rows joined to
   that parent, declare it as `ReferenceDep(name, join_key=...)` — the join-key
   column holds parent identities, and invalidation then scopes to each
   parent's joined rows instead of the whole corpus (issue #364). The runner
   skips unchanged parents, invokes the transform only on changed and new
   parents, and replaces a changed parent's children by deleting on the parent
   key and upserting on the child key. Emit the same deterministic `child_key` for the
   same input, carry the `parent_key` on every output row, and process parents
   independently (a transform needing cross-parent state cannot be incremental).
   Without the hook a transform stays `full`; declaring it for
   `materialization: incremental` is required and validated against `depends_on`
   at compile time.
5. Parse runtime options with the same strict Pydantic model used by the
   validation hook. Keep optional dependencies lazy and provide an actionable
   extra-install command when they are absent.
6. Use a provider protocol when execution depends on an external SDK or model.
   Unit tests must use a deterministic fake and must not require downloads,
   credentials, or network access. A transform that calls an LLM resolves the
   provider from `ctx.llm` (the profile's `llm:` block) — reuse
   `backends.llm_backend.extract_fields_with_usage` so caching/retries/credential
   resolution match the `llm:` kind — and should expose `requires_llm(options) ->
   bool`. The compiler enforces `transform.uses_llm: true` for such a model, and
   `versioning.py` then folds the resolved provider identity into its code
   version. The `extract_relations` `model_assertion` extractor is the reference.
7. A transform that loads a model may expose `check_models(options) ->
   list[ModelCheck]` (`stel.model_checks`): one entry per model its options
   will load, `ready`, `problem` (with the fix) or `unchecked`. Only `stel
   compile --check-models` calls it, never plain compile, so it may import an
   optional extra; it must not load the model or install anything. The NLP
   transforms are the reference.
8. Document the input and output schemas, sensitive-field behavior, optional
   extra, and a runnable example whenever the transform is public.

### Adding an entity-linking resolver

The `link_entities` transform dispatches to a resolver selected by its
`resolver:` option. To add one:

1. Add a strict options model in `src/stel/entity_link_options.py` (it imports
   no resolver, so the compiler can validate options without loading
   `stel.text`) that subclasses
   `EntityLinkBaseOptions` (shared mention identity, privacy, and projection
   fields) with a `resolver: Literal["<name>"]` discriminator, then add it to
   the `EntityLinkConfig` union.
2. Implement an `EntityResolver` (declaring the mention columns it reads and how
   to extract a per-mention match signal) whose `build_reference` validates and
   indexes the alias frame and exposes a `fingerprint` for `alias_set_version`.
   Register the instance in `RESOLVERS` and give it a `version` constant that is
   bumped whenever its matching semantics change.
3. Keep resolution deterministic and offline. Reuse existing model kinds for
   anything needing credentials or a provider — the vector-similarity resolver
   consumes vectors produced by the `embed` kind rather than embedding text
   itself — so the transform seam stays credential-free and unit-testable with
   hand-authored inputs.
4. The shared driver in `text/transforms/_linking.py` owns row shaping,
   ambiguity policy, and the fixed output schema; resolvers only return
   per-namespace `NamespaceResolution` outcomes, so `match_score` and the status
   columns stay consistent across resolvers.

### Adding an NLP provider

`nlp_tokens` and `nlp_entities` reach their analyzer only through the registry in
`src/stel/text/nlp_registry.py` (ADR-0064); never branch on a vendor name in
`_nlp.py` or the runner.

1. Implement the `NLPProvider` protocol (`identity` and a batched `pipe` that
   yields exactly one `NLPDocument` per input text, in order) and a loader
   `(NLPModelSpec) -> NLPProvider`. Import the optional dependency lazily and
   raise `NLPError` with a `pip install 'stel[...]'` or model-install command
   when it is absent. Never download a model.
2. Build an `NLPProviderRegistration(name, loader, capabilities, languages)`.
   Declare only the capabilities the provider really emits, and `languages` when
   they are known without loading a model (`None` otherwise). The loaded
   provider's `identity.provider` must equal `name`. Optionally pass
   `check=(NLPModelSpec) -> str | None`, which `stel compile --check-models`
   calls: answer without loading the model, `None` when it is installed and
   reports `spec.language`, else one sentence with the fix (the install
   command). It may import the extra, since plain compile never calls it, and
   must never install anything. The spaCy hook is the reference.
3. Register it with `register_nlp_provider` (a built-in) or, from a separate
   package, expose the registration as an entry point in the
   `stel.nlp_providers.v1` group whose name is the provider name.
4. Add it to the contract test in `tests/test_nlp_routing.py` using a
   deterministic fake, with no network.

## Adding a new model kind

Model kinds are `ModelConfig` sub-blocks; exactly one per model. To add one
(the native `llm:` map model, issue #144, is the reference):

1. Add a strict Pydantic block to `src/stel/config/model.py`, wire it into
   `ModelConfig`, `_validate_single_kind`, `kind_block_count`, and the
   `ModelFile` missing-kind message.
2. Add an execution function in `src/stel/runner.py` and a dispatch branch in
   `_run_model`. Reuse warehouse-neutral adapter primitives (`read_table`,
   `materialize_full`/`materialize_incremental`, `delete_rows`, state helpers);
   advance state only after a successful publish.
3. Preflight the kind in `src/stel/compiler.py` (`_kind_label`, dependency and
   provider validation, warehouse capability requirements).
4. Fold its code identity into `src/stel/versioning.py` and surface it in
   `src/stel/manifest.py`, `src/stel/cli.py`, and the docs template.
5. Keep provider/cache/retry logic in one shared core rather than duplicating it
   — `llm:` and `backend: llm` both route through
   `llm_backend.extract_fields_with_usage`.
6. Add tests: config validation, the runner path (credential-free via the
   `deterministic` provider), compiler failures, versioning, and manifest.

## Adding a new schema test

1. Add the name to `SUPPORTED_TESTS` in `src/stel/checks/schema.py`.
2. Implement a helper function returning `TestResult`(s).
3. Wire into `_run_named_test`.
4. Add tests under `tests/test_checks.py`.

## Adding a new CLI command

1. Add the click subcommand in `src/stel/cli.py`.
2. Wire through `ctx.obj["project_dir"]` / `profiles_dir` / `target` like the
   existing commands do.
3. Raise `click.ClickException` from any `*Error` exception you catch.
4. **Import the command's dependencies inside its body**, not at the top of
   `cli.py`: the module's docstring states the convention. `stel --help` and
   `stel --version` must not load the runner, compiler, adapters or a dataframe
   library, and a Click option that needs a constant carries it as a literal
   that `tests/test_cli_literals.py` pins. `tests/test_cli_import_budget.py`
   fails, naming the module, when a module-level import breaks the budget;
   `--help` on your new command is covered without a new row.
5. Update README's CLI section.
6. **Test at least one complete, valid invocation end to end**, not only the
   refusals. Refusal tests are easy to write and easy to make exhaustive, so a
   command can end up with thorough coverage of every way it says no and none
   of the one path an operator actually takes. `stel mcp serve` had exactly
   that: every flag combination's rejection was tested, the verifier classes
   were tested alone, and the assembled server raised `ValueError` at startup
   in every release that shipped token verification (#488). See
   `tests/test_mcp_serve_wiring.py` for the shape — stub the outermost edges
   only, and assert the command reached the thing it exists to do.

## Changing a persisted name or a fingerprint domain

Some strings stel uses are data, not code: warehouse table names and prefixes,
the default schema, LanceDB collection metadata, artifact keys, the fingerprint
prefix, and every `canonical_fingerprint(domain=...)` value. They are written
into places that outlive a run, so changing one does not fail — it points the
tool at something that is not there, and the next run reprocesses the corpus at
provider cost while reporting success.

`tests/test_frozen_names.py` pins them, including a real digest per fingerprint
domain. If it fails, read the `why_frozen` text in the assertion message before
updating the table.

1. Adding a fingerprint domain: add a golden digest row. The completeness scan
   fails until you do.
2. Changing a persisted name: it needs a migration that carries the existing
   objects over, in the same change. Updating the pin alone strands the data.
   `stel migrate` (`adapters/migration.py`) is the worked example — a
   `(legacy, current)` pair in `adapters.base.MIGRATED_TABLE_NAMES`, a guard in
   `WarehouseAdapter._guard_legacy_names` so an unmigrated warehouse fails loudly
   instead of starting over, and pins for *both* spellings. Keep the legacy pin
   forever: it is what the migration and the guard look for.
3. Naming a new internal warehouse table: add it to
   `adapters.base.INTERNAL_TABLE_NAMES`, or derive it from
   `INTERNAL_TABLE_PREFIXES`, so `list_tables()` hides it. If it is persisted
   rather than in-flight, it also needs a migration path.
4. Reading an environment variable: declare it in `src/stel/env.py` and read
   it with `read_env`. A bare `STEL_*` literal fails the scan.

## Security and correctness invariants

- Route paths from project YAML through the boundary helpers in `paths.py`.
  External access must be an explicit, reviewable opt-in.
- Local document discovery and fetch must not follow symlinks. Preserve the
  no-follow walk and verified scratch-copy boundary in `sources/local.py`.
- Parse credentials into the shared protected reference/value types before
  generic interpolation. Neither credential values nor environment-variable
  names may enter reprs, dumps, equality/hashing, artifacts, or diagnostics;
  reveal a value only at the native SDK boundary. Do not log secrets or raw
  document content.
- Validate incremental keys before mutation and keep each adapter write atomic.
- Raw PII evidence is opt-in. A redacted output does not make retained input
  columns safe; tests and examples must project sensitive originals away.
- User-facing cleanup commands remove owned local artifacts only. Warehouse-wide
  reset behavior must not hide behind a familiar dbt command name.

## Scope discipline

External vocabulary resolution belongs to `vocabulary_sources.py`. CSV paths
use the project path/config-file boundary. Warehouse reads use the active
adapter's bounded `read_relation()` and `preflight_reads()` lifecycle before
discovery or schema/state initialization. Keep unresolved references out of
provider schemas and code identities; compiled declarations contain resolved
terms, preserving the existing artifact contract (ADR-0044).

The current implementation boundaries are:

- Python 3.12+ only; no Rust or PyO3.
- DuckDB and BigQuery are the implemented warehouse adapters. State follows the
  active adapter; do not introduce new DuckDB assumptions into orchestration.
- Local filesystem and GCS are the implemented document-source types.
- Anthropic, vllm, Vertex, and the offline deterministic provider implement
  inference through the provider registry. Anthropic uses native JSON output;
  single and batch requests share a schema and sampling contract.
- stel is dbt-shaped but standalone. Its artifacts and test semantics must be
  documented explicitly rather than assumed to be dbt-core contracts.

Extend these boundaries through the existing adapter/provider seams and include
contract tests for every supported implementation.

A retrieval store's config answers `is_local()`: `True` only when every byte
the store writes, a mirror included, stays on this machine. It defaults to
`False`, so a project declared `personal: true` refuses a store type that has
not said (issue #1037, ADR-0085); override it when the type can be local.

Validating a project is configuration work and imports no dataframe library and
only the active implementations (issue #823, ADR-0066). Three habits keep it so,
and `tests/test_cli_import_budget.py` fails, naming the module, when one slips:

- A built-in warehouse adapter or retrieval store is a row in `_BUILTIN_ADAPTERS`
  (`adapters/registry.py`) or `_BUILTIN_STORES` (`retrieval/registry.py`), and its
  module is imported the first time its type is named. Neither package `__init__`
  imports an implementation module.
- What the configuration layer and the compiler validate against, such as the
  `AgentContextGrain` enum or the `link_entities` and relation option models,
  lives in a module that imports no implementation (`agent_context_grain.py`,
  `entity_link_options.py`, `relation_options.py`). Import it from there; the
  implementation modules do not re-export it.
- A module the compiler reaches imports polars and pyarrow only under
  `TYPE_CHECKING` or inside the function that builds a frame.

Warehouse consumers that can scale with relation size must use the typed
`table_snapshot()` contract rather than assembling SQL or collecting
`read_table()`. Keep projection, predicates, snapshot consistency, generation
validation, and key-domain checks inside the adapter. Add explicit capabilities
only after contract tests cover empty schemas, multi-batch reads, early close,
mid-stream failure, and source-generation changes; never derive an adapter's
capabilities from every enum member.

Publication-state consumers that can scale with scope size must use the
bounded reconciliation contract (`fetch_state_subset()`, `state_page_reader()`,
`replace_state_scope()`) rather than `fetch_state()`. Keep key ordering,
snapshot consistency across pages, opaque cursor validation, and fence
verification inside the adapter, and advertise
`paged_state_reconciliation` / `atomic_state_scope_replace` only after
contract tests cover multi-page domains, empty scopes, cursor misuse,
interleaved deletions, and fenced-replacement rollback.

## Recording a decision

When a change makes a call that had a real alternative — one a competent
contributor would plausibly try — write a decision record in `docs/adr/`.
Start from `docs/adr/0000-template.md`, add a row to the index, and link it
from the issue or PR that prompted it.

The section that pays for the practice is **Alternatives considered**: each
option that was genuinely on the table, ending in the specific reason it lost.
A measured negative result — "we tried it and it cost X" — is the highest-value
thing in the repository and the first thing lost to time, so cite the number
and say where it came from.

Records are numbered and immutable. Superseding one means writing the next and
marking the old superseded, never editing a decision in place; how the thinking
changed is the record's value. Not every change needs one, and a change with no
rejected alternative is just the code.

## The docs site

The site at https://stel-docs.vercel.app/ is built by
Zensical from `docs/` and the README (ADR-0080, ADR-0081). Write links as they
work on GitHub. `scripts/docs_site.py` stages a copy for the site into
`site-src/`, with the links rewritten; never edit that folder. Preview it with:

```bash
uv sync --only-group docs --locked
uv run --no-sync python scripts/docs_site.py   # again after each edit
uv run --no-sync zensical serve
uv sync --all-extras --dev --locked   # back to the dev environment afterwards
```

The docs workflow stages and builds every PR that touches the docs in strict
mode, so a broken link or anchor fails review. Staging leaves out
`docs/research/`, `docs/private/` and `_scratch/`. To keep another file off the
site, add it to `GITHUB_ONLY` in `scripts/docs_site.py`; links to it then go
to GitHub.

The site's look is stel's own UI (#1048): `docs/assets/stel.css` takes the
light scheme from the `stel ui` pages and the dark one from the star map, and
says which template each color comes from. Staging copies `docs/assets/` as it
is. Draw a diagram as a ```` ```mermaid ```` fence, which GitHub and the site
both render. Color a node by what it is with the classes the tutorials
declare, `source`, `extraction`, `transform` and `serve`, copying their
`classDef` lines: Mermaid draws inside a shadow root the stylesheet can't
reach, so each diagram carries its own colors, chosen to read in both schemes.

Vercel also builds and hosts the site (ALE-1194, #1031), from its own Git
integration: `vercel.json` runs `scripts/vercel_docs.sh`, which installs a
pinned uv and then runs the same staging step and strict build. One thing
differs. Vercel serves the site from the root of its domain, not from
`/constellations/`, so staging gets `--site-url` and writes
`mkdocs.site.yml`, a git-ignored copy of `mkdocs.yml` with only `site_url`
changed, and Zensical builds from that. Only `master` deploys
(`git.deploymentEnabled` in `vercel.json`, #1102): the plan allows 100
deployments a day across the team's projects, and a branch's pushes, even ones
whose build is skipped, used them up. To see a branch's site, preview it as
above. A commit on `master` that touches none of the docs inputs skips the
build (`ignoreCommand`), and the last deployment stays up.

The Vercel project is `stel-docs`, in the Astrolabe team, and serves
production at https://stel-docs.vercel.app/ from `master`. Change the build in `vercel.json`, not in the dashboard: the file
overrides the project's settings.

GitHub Pages, which served the site first, now publishes only redirects
(#1042): `scripts/docs_redirects.py` writes a stub for every page the build
made, sending it to the same path on Vercel with its `#anchor`, and a 404 page
that does the same for any other path. Links already out there, and the
released package's PyPI page, keep working. Pages needs no settings of its
own, since the redirects read `site_url` from `mkdocs.yml`.

`docs/reference.md` is served as one page per `## ` section, cut when the
site is staged, so a new top-level section is a new page. Give it an entry in the
`mkdocs.yml` nav, as `reference/<heading-id>.md`, in the section its content
belongs to: Get started, How-to guides, Reference or Concepts. Staging fails,
naming the page, if a section has no entry, has two, or an entry names a
section that no longer exists (after a heading is renamed, say). Link
to its headings as `reference.md#anchor`, as on GitHub; staging sends the link
to the right page. `docs/reference/` is reserved for those pages.

## Commit style

Conventional commits not required, but tight subject lines please:

```
add html backend
fix: pdf backend silent failure on scanned PDFs
test: cover profile lookup with $STEL_PROFILES_DIR
docs: rewrite README quickstart for end users
```

## Releasing

Follow [`docs/release.md`](docs/release.md). Update `pyproject.toml` and the
changelog, then push a matching `vX.Y.Z` tag. The release workflow verifies the
tag, audits, lints, type-checks, tests, builds the distributions, publishes to
PyPI, and creates the matching GitHub Release. Do not publish manually from a
developer workstation.
