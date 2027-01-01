# Constellations (`stel`)

**Tested, governed context for AI agents, built from your own documents.**
Declarative YAML pipelines turn folders of documents (PDFs, markdown, HTML,
JSON, email, free-form text) into warehouse tables, search indexes and the
context an agent reads over MCP. Incremental processing, schema tests,
selectors, profiles, and a manifest artifact you can wire into other tools.

stel is an active, pure-Python preview. It supports DuckDB, MotherDuck and
BigQuery warehouses; local, GCS and Google Drive sources; document chunk
models; executable classic text-ML providers; native warehouse-materialized
embedding models, with a deterministic offline provider and Google Vertex AI;
and incremental search indexes stored in DuckDB or LanceDB. Additional
warehouse, embedding and retrieval work follows the focused platform scope
below. Rust and PyO3 are out of scope.

### Supported and planned platforms

| Role | Shipped | Active roadmap |
|------|---------|----------------|
| Warehouse | DuckDB, MotherDuck, BigQuery | [Snowflake](https://github.com/C00ldudeNoonan/constellations/issues/187) (`type: snowflake` is registered, not yet usable) |
| Document source | local files, GCS | improvements within the same local/GCP scope |
| Retrieval store | local LanceDB | production hardening of the portable LanceDB contract |
| Embedded dbt execution | dbt-duckdb preview | remaining dbt-duckdb integration work |

Additional warehouse, cloud, and hosted retrieval integrations are not on the
current roadmap. Shipped inference providers and extraction backends remain
supported; this table narrows new platform work rather than removing existing
features. BigQuery and future Snowflake projects compose with dbt through the
standalone CLI and `emit-dbt-sources`, not warehouse-hosted Python execution.

## Where stel fits

The 2026 landscape for unstructured document pipelines has two stable poles:

- **Managed RAG-as-a-Service** (Vectara, Bedrock Knowledge Bases, Vertex AI
  Search, Snowflake Cortex Search, Glean) — best when time-to-value matters
  and the team can't dedicate ML engineers.
- **Compose best-of-breed Python components** (LlamaParse → contextual
  chunking → Voyage embeddings → Qdrant → Cohere Rerank → Ragas) — best when
  retrieval quality, multi-tenant isolation, or unusual document types
  matter and you have ≥2 ML engineers.

stel is the **opinionated, declarative path through the second lane**.
Where LlamaIndex is imperative Python, stel is YAML + a manifest + tests +
lineage. Where Snowflake Cortex Search hides everything, stel makes every
stage inspectable and reproducible: a dependency graph of declared models,
with selectors, tests and artifacts, from documents through to the context an
agent reads.

---

## Start a personal context store

`stel init <name> --template personal` scaffolds a search index over your own
notes: every markdown file under the project's `notes/` folder, built into one
local DuckDB file and served to your own agent with `stel mcp serve`.

```bash
stel init mine --template personal
cd mine
stel run
stel search --model notes_search --query "drafts" --mode text
```

It runs with no credentials. Embeddings come from the offline `deterministic`
provider, which sends nothing off the machine and costs nothing, so text
search carries relevance until you switch to a hosted provider; the project's
`README.md` says what that switch sends to the provider and how it is billed.
A note needs no frontmatter and no headings.

The profile has one target, `target/personal.duckdb`, and names no shared
warehouse. `stel_project.yml` sets `personal: true`, so it stays that way: a
target pointed at a shared warehouse or store is
[refused](#a-personal-project-keeps-its-data-local) before stel reads a note.
Every row is marked not public under the tenant `personal`, so the
MCP server returns notes only to a caller started with
`STEL_MCP_TENANT_ID=personal`. The search index itself has no per-row policy
filter (`access: public`, which is why `stel search` needs no identity), so
serve it over stdio only. The warehouse file is created with your account's
default permissions; stel forces owner-only mode on its cache files, not on
the warehouse. The index lives in the warehouse file, and a server that has
answered a search keeps that file open, so stop the server before `stel run`;
until then the run is [refused](#duckdb-native-search).

This template is also the quickest way to a project of your own notes served
next to a group's governed context: see [A personal project beside a group
server](mcp.md#a-personal-project-beside-a-group-server).

## Optional dependencies

The core install stays lean. Add only the feature groups a project uses:

| Extra | Features |
|-------|----------|
| `anthropic` | Anthropic inference (the default LLM provider) |
| `pdf` | PDF extraction (`pypdf`) |
| `html` | HTML extraction (`beautifulsoup4`) |
| `text` | Token counting, encoding cleanup, language detection, and near-duplicate detection |
| `pii` | Presidio PII detection and redaction; a spaCy language model is still installed separately |
| `bigquery` | BigQuery warehouse adapter |
| `gcs` | Google Cloud Storage document sources |
| `vertex` | Google Vertex AI text embeddings (`google-genai`) |
| `lancedb` | Local LanceDB search-index publication and queries (the `duckdb` search store needs no extra) |
| [`mcp`](mcp.md) | Read-only governed context server over MCP (stdio or HTTP), on FastMCP; includes the [FastMCP Gateway entrypoint](mcp.md#deploying-to-the-fastmcp-gateway) |
| `zstd` | Reading compressed Codex rollouts (`.jsonl.zst`) in [agent transcripts](#agent-transcripts), on Python before 3.14 (`backports-zstd`); 3.14's standard library needs no extra |
| `all` | Every optional feature above |

For example, `uv add 'stel[pdf,text]'` installs PDF and text processing,
while `uv add 'stel[all]'` provides the complete development/runtime feature
set. Invoking a feature whose extra is absent raises an error with the exact
installation command.

For `run` and `build` with a state selector and a warehouse-backed vocabulary,
stel reads the vocabulary to determine the selection before checking the selected
models' inference dependencies. The check still precedes source discovery and
warehouse publication.

`build` and `test` also check the profile provider's extra when a selected
model declares an `llm_judge` test, so a model that runs no inference itself is
not published before its judge fails.

## What stel actually does

```mermaid
flowchart LR
    src[("source<br/><i>a glob over a folder</i>")]:::source
    ext["extraction model<br/><i>one row per file</i>"]:::extraction
    tf["transform model<br/><i>Python or SQL</i>"]:::transform
    chunk["chunk model"]:::transform
    embed["embed model"]:::transform
    search["search index"]:::serve
    mcp(["MCP server"])
    src --> ext --> chunk --> embed --> search --> mcp
    ext --> tf
    classDef source fill:#d9770622,stroke:#d97706,stroke-width:2px
    classDef extraction fill:#10b98122,stroke:#10b981,stroke-width:2px
    classDef transform fill:#8b5cf622,stroke:#8b5cf6,stroke-width:2px
    classDef serve fill:#3b82f622,stroke:#3b82f6,stroke-width:2px
```

| Concept            | What it means                                                                  |
|--------------------|--------------------------------------------------------------------------------|
| **Source**         | A glob over a folder. `*.pdf`, `*.json`, `*.html`, `*.md` — your choice.        |
| **Extraction model** | One row per source file, produced by a backend (JSON, Markdown, PDF, HTML, email, or LLM). |
| **Transform model**  | A Python module returning a Polars DataFrame, depends on other models via `ref()`. |
| **Chunk model**      | An executable `chunk:` model producing stable, lineage-carrying retrieval units. |
| **Embed model**      | An executable `embed:` model producing canonical, provider-identified vectors in the warehouse. |
| **Classic ML model** | An executable `ml:` model for deterministic features and classifiers, with persisted artifacts. |
| **Materialization**  | `full` (always replace) or `incremental` (skip unchanged input on re-runs).      |
| **Tests**          | `not_null`, `unique`, `min_rows`, custom Python — with `severity: warn` if you want.|
| **Profile**        | Warehouse + LLM + embedding-provider config, swappable per `--target dev|prod`. No credentials in models. |
| **Artifacts**      | `target/manifest.json` (latest compile, run, or build) and `target/manifests/` (one per target, used by MCP), `target/run_results.json`, `target/runs/*.jsonl` (one event file per `run`/`build`), `target/sources.yml` (for dbt). |

## Backends

| Backend    | Reads             | Notes                                                                                     |
|------------|-------------------|-------------------------------------------------------------------------------------------|
| `json`     | `*.json`          | Projects keys per `options.fields`. Deterministic, no API.                                |
| `markdown` | `*.md`            | YAML frontmatter + `body` + optional `word_count`. Invalid or cyclic frontmatter is dropped with a warning. [Dates are ISO 8601 text](#frontmatter-value-types). Deterministic, no API. |
| `pdf`      | `*.pdf`           | Per-page text via pypdf. Warns on empty extracts (likely scanned). Deterministic, no API. |
| `html`     | `*.html`/`*.htm`  | Body text + CSS selectors + OpenGraph/meta via BeautifulSoup. Deterministic, no API.      |
| `email`    | `*.eml`           | from/to/subject/date/body via stdlib `email`; a raw 8-bit header byte reads as U+FFFD. Deterministic, no API. |
| `llm`      | `*.txt`/`*.md`    | Registered inference provider → structured fields. Provider, model, and protected credential reference come from the active profile. |

A document its parser cannot read is reported by type and position, never by
its content: a PDF pypdf rejects fails with `UnreadablePdfError: pypdf could not
parse the PDF (PdfReadError)` (pypdf's exception type in the parentheses), and
invalid frontmatter warns `Invalid frontmatter YAML (ScannerError) at line 2,
column 20`, counting lines in the file with the opening `---` as line 1. pypdf's
own log records quote the file too and are discarded. pypdf's native message
is available only through `--diagnostics-file`; a frontmatter failure keeps
only its type and position, so it writes nothing there.

Add a new backend by inheriting from `BaseBackend`, defining a strict Pydantic
option model, and decorating it with `@register(options_model=...)`. Bare
`@register` remains a pass-through compatibility path for existing third-party
backends, but new backends should publish a typed option contract so compile
and runtime enforce the same configuration.

### Frontmatter value types

The `markdown` backend writes an unquoted YAML date or timestamp as ISO 8601
text, so the column is a string column (`VARCHAR`/`STRING`) whether the other
documents hold a date, a timestamp, a quoted date or any other text:

| Frontmatter | Value |
|---|---|
| `2026-12-01` | `2026-12-01` |
| `2026-12-01 10:00:00` | `2026-12-01T10:00:00` (no offset is added) |
| `2026-12-01T10:00:00+02:00` | `2026-12-01T10:00:00+02:00` (the offset is kept, not converted to UTC) |
| `2026-12-01T10:00:00Z` | `2026-12-01T10:00:00+00:00` |

Fractional seconds are cut to microseconds. The same holds for a date inside a
list or mapping, and for a mapping key. A quoted value is text already and is
kept exactly as written.

For a typed column, [declare the field](#declared-extraction-schema) as `date`
or `timestamp`; both accept quoted and unquoted values:

- `date` takes dates only. A value with a time fails the model rather than
  losing its time; declare `timestamp` for it.
- `timestamp` reads a date as midnight UTC and a time without an offset as UTC.
  A field where some documents give an offset and others do not fails the model.

Other values keep their YAML type, and an undeclared column takes a type that
fits the documents built together: numbers mixed with text become text, integers
mixed with floats become floats, and booleans mixed with integers become `1` and
`0`. Declare `data_type` where documents may disagree. A list or mapping is
stored as JSON text.

A column name is text, so the `markdown` backend keeps only frontmatter keys
that are strings. YAML reads an unquoted number, boolean or null key (`2026:`,
`1.5:`, `true:`, `~:`) as that type (an unquoted date key is already text, as
above); with no `frontmatter_fields` projection
such a key is dropped with the warning `Frontmatter key is not a string (an
unquoted number, boolean or null) and is dropped; quote it to keep it`, and
the document's other fields and body are kept. Quote the key (`"2026": x`) to
keep it as a column. The key is dropped rather than turned into text because
`1` and `"1"` would then be one column; with both present, the quoted key
keeps its value. A projected model never reads such a key and is not warned.
Keys inside a nested list or mapping are written to its JSON text as JSON
writes them.

YAML aliases (`*name`) and merge keys (`<<: *name`) repeat a value without
writing it out again, so a few hundred bytes of frontmatter can stand for
gigabytes. The `markdown` backend counts the frontmatter with every alias
written out before it builds it, and refuses one that comes to more than ten
times its own length or 100,000 characters, whichever is larger: the
frontmatter is dropped, as invalid YAML is, with the warning `Frontmatter YAML
aliases expand past the size limit (10 times the frontmatter, or 100,000
characters) and are dropped`, and the body is kept. Frontmatter without
aliases never reaches the limit. The check covers the whole frontmatter, so a
`frontmatter_fields` projection does not exempt a key it leaves out.

## Security Notes

stel projects are local code-and-data projects. Only run projects you trust:
Python transforms and custom Python tests execute in your Python process, and
project configuration controls source globs, generated paths, and executable
modules. The discovered profile controls warehouse, cache, and protected
credential references. Reference names and values are omitted from artifacts
and user-facing diagnostics.

Document parsers process local files with third-party libraries. Keep
dependencies current before running stel over untrusted PDFs, HTML, email, or
other documents, since malformed files can trigger parser CPU or memory bugs.

The `llm` backend and hosted embedding providers send document text to the
configured model service. The LLM backend stores cached structured responses
in plaintext in the configured cache database. New
POSIX cache databases and transient write-ahead logs are forced to owner-only
mode (`0600`), but the files still contain extracted document data and must be
handled as sensitive. Use
deterministic local backends for sensitive documents unless remote processing is
intended.

Local LanceDB collections contain the projected chunk text, embeddings, and
returned/filter attributes in plaintext beneath the operator-configured profile
path. Public indexes require the active profile to set
`retrieval.allow_public_indexes: true`. Governed indexes require a trusted
calling service to supply complete mandatory `policy_filters`; the interactive
CLI cannot manufacture that authorization context and serves public indexes
only. Profiles select resources but are not an identity or authorization
service.

### Local servers assume a single-user machine

`stel ui`, `stel docs serve` and `stel concept-cloud --serve` bind
`127.0.0.1` and check `Host`, `Origin` and, on data endpoints,
`Sec-Fetch-Site`. Those checks stop a web page in your browser from reading
them. They do not identify the caller: there is no token, cookie or
password, so **any process on the machine can call them**, as the operator
who started the command. On a single-user workstation that is the same trust
the operator's own files already have. On a shared host (a multi-user server,
a jump box, a container with other tenants) another account can read
whatever the server shows: `target/` artifacts, the warehouse path and last
run's errors, and, under `stel ui --sentences` or `concept-cloud --serve`,
governed sentences fetched with the operator's credentials (and logged under
their name where the query log is on), under `stel ui --previews`, sample rows of every model, and under
`stel ui --sessions`, which agent sessions ran, when, and the files and context they share. Run these servers only on a machine whose other users you would
let read those, or not at all there.

### Trust model & filesystem boundaries

Paths declared in **project YAML** ship with a repo, so they are confined to
the project directory — a path that resolves outside it (via `..`, an absolute
path, or a symlink) is a configuration error (exit 2):

| Path | Confined | Opt-out |
|---|---|---|
| `source.path` | yes | `external: true` on the source |
| `source.file_pattern` | relative only; absolute paths and `..` are rejected | none |
| matched local source files | must stay below the resolved source root; symlinks and Windows junctions are not followed | none |
| `ml.artifact.path` | yes | `external: true` on the artifact block |
| `source-paths` / `model-paths` / `transform-paths` / `target-path` | always | none |
| model-level llm `cache_path` | always | put it in profiles.yml instead |
| legacy inline `duckdb.path` | always | move external paths into profiles.yml |

```yaml
sources:
  - name: filings
    path: "D:/corpora/filings/"   # outside the repo — reviewable opt-in:
    external: true
```

`external: true` permits the declared source root outside the project. It does
not permit pattern traversal or symlinked source files. A Windows directory
junction (any reparse point that redirects to another path) counts as a symlink:
it is refused where a symlink is refused and skipped where one is skipped. The same
holds wherever a directory is walked or written through: `stel clean`'s target
path and its `docs/`, `artifacts/`, `manifests/` and `star_map/` directories, prompt
directories, the golden-set and `stel promote` output paths, graph export and
`graph-load` shard directories, ML artifact publication, and the dbt `models/`
tree `stel suggest` edits. A guard on a single file needs no such check, because
a junction is a directory and fails the regular-file test beside it. Local discovery hashes
through no-follow file descriptors where the platform supports them; fetches
are verified snapshots in per-run scratch space, so a path swap after discovery
does not change the bytes sent to a parser or remote model.

Project, source, and model YAML must be regular files under their configured
roots. Configuration discovery does not follow symlinked files or directories.

**profiles.yml paths** (warehouse `path:`, llm `cache_path:`) are operator
configuration, like dbt's, and are trusted as-is. An implicit project-local
profiles file must be a regular file; pass `--profiles-dir` when intentionally
using an operator-managed symlink.

`stel clean` removes only known local artifacts under `target-path`
(`manifest.json`, `run_results.json`, generated `sources.yml`, `docs/`, the
`runs/*.jsonl` event files, the `star_map/` HTML and bundle pairs, and classic-ML
`artifacts/`), and the temporary copies of them that a killed command can leave.
It preserves configured warehouse/cache files and
unknown files, never calls an adapter-level database/schema/dataset reset,
rejects project-root or source/model/transform overlap, and refuses symlinked
paths. There is no `--force` option.

Running a third-party project still executes its Python transforms, custom
tests, and post-extract hooks, and remote sources (`gs://…`, `gdrive://…`) reach whatever
your ambient credentials allow — review projects you didn't write before
running them.

## Derive fields before warehouse publication

When a source object is an envelope around a large payload, use a project-local
`post_extract` hook to derive the useful representation before stel builds a
warehouse row. The hook replaces the backend's field mapping; fields it omits
never enter the staging frame or target table. This avoids a raw-payload table
and a second warehouse transform pass:

```yaml
extraction:
  backend: json
  options:
    fields: [accession_number, content]
  post_extract:
    module: post_extract.sec_text
    options:
      html_field: content
      output_field: text
```

The dotted module is a `.py` file inside the project. For the configuration
above, create `post_extract/sec_text.py`:

```python
from collections.abc import Mapping
from typing import Any


def validate_options(options: Mapping[str, Any]) -> None:
    required = {"html_field", "output_field"}
    if set(options) != required:
        raise ValueError(f"options must be exactly {sorted(required)}")


def run(fields: dict[str, Any], ctx: Any) -> dict[str, Any]:
    from bs4 import BeautifulSoup  # stel[html]

    html = fields[ctx.options["html_field"]]
    return {
        "accession_number": fields["accession_number"],
        ctx.options["output_field"]: BeautifulSoup(
            html, "html.parser"
        ).get_text("\n", strip=True),
    }
```

`run` may accept `(fields)` or `(fields, ctx)` and must return a mapping with
string field names. `fields` is a copy of the backend output. `ctx` exposes the
document/source identity, source metadata, configured hook options, and the
verified local snapshot path. Backend warnings and numeric usage metrics are
preserved automatically. A shorthand without options is also valid:
`post_extract: post_extract.sec_text`.

stel imports the module and calls its optional `validate_options(options)`
(or `validate_options(options, project_dir)`, when the options name a file)
during compilation, before source discovery, credentials, or warehouse access.
The hook runs once per successful backend result, including native-batch
results, while the verified source snapshot still exists. Its module source and
options participate in `code_version`, so an incremental model reprocesses
documents when derivation logic changes. Hook failure details are sanitized
because the hook may be holding raw document content or sensitive options.
Hook option values are omitted from generated manifests; the artifact records
the module and resulting `code_version`, not arbitrary project configuration.

For scheduled/orchestrated runs, the `llm` backend can route uncached documents
through a provider's native batch API. The built-in Anthropic provider applies
its 50% batch multiplier, at the price of minutes-scale latency (the run blocks
until the batch completes). Cache hits still resolve locally, and the cost
estimate in run results applies the selected provider's batch multiplier.
Keep it off for dev loops:

```yaml
extraction:
  backend: llm
  options:
    batch: true                  # provider-native batch; higher latency, often cheaper
    batch_size: 1000             # deterministic partition size (capped by the provider)
    batch_poll_seconds: 30       # initial poll interval; backs off toward the max
    batch_poll_max_seconds: 300  # poll backoff ceiling
    batch_timeout_seconds: 86400 # cancel the provider job past this deadline
    on_partial_batch: fail       # or publish_successful (per-doc errors, successes kept)
```

Uncached documents stream through deterministic partitions of at most
`batch_size` requests (never above the provider's own limit), so memory stays
bounded regardless of corpus size. Each partition's provider job identifier is
persisted in the response cache database before polling: a crashed or
interrupted run resumes the submitted job on the next invocation instead of
resubmitting it, so the work is billed exactly once. Batch mode without
`cache_path` still runs, but cannot resume — `compile` warns about it. By
default a partition containing a failed document publishes nothing further
(`on_partial_batch: fail`); opt into `publish_successful` to record
per-document failures and keep the successes, advancing state only for
published documents.

Execution budgets cap what a run may consume before the next provider call is
made. Per-model caps live in the model's extraction options; run-wide caps are
operator policy in profiles.yml:

```yaml
# model YAML
extraction:
  backend: llm
  options:
    budget:
      max_documents: 5000
      max_api_calls: 5000
      max_cost_usd: 25.0

# profiles.yml
llm:
  budget:               # shared by every model in one invocation
    max_total_bytes: 500000000
    max_cost_usd: 100.0
```

Available caps: `max_documents`, `max_file_bytes`, `max_total_bytes`,
`max_input_tokens`, `max_output_tokens`, `max_api_calls`, and `max_cost_usd`
(provider-reported spend wins over the pricing-table estimate). An `embed:`
model charges the run budget too, and `max_cost_usd` reaches it once the
profile sets `embedding.pricing`. A tripped
budget stops the model with the distinct `budget_exceeded` status: `full`
materializations publish nothing, and incremental runs keep only chunks that
already committed with their state. Token and spend caps are measured from
responses, so the stopping call may overshoot the cap by at most one response.
When a failed inference response carries provider usage, its tokens and reported
or estimated cost are charged before another call is admitted. A failure with
no usage metadata cannot be priced by stel; check provider billing for charges
that were not reported, including any SDK-internal retries.
Native `llm:` workers reserve uncached calls before submitting them, so
`max_concurrent` cannot multiply an API-call cap. When an input-token,
output-token, or spend cap is active, provider admission on that ledger is
serialized until the preceding response is charged; ledgers without those caps
keep their configured concurrency. Admission belongs to the ledger, so the
run-scope cap coordinates every model and provider stage sharing it, including
LLM extraction, native batches, embeddings, LLM checks, and model-assertion
relations. A run-wide API cap therefore cannot admit one extra call per model,
and a response-measured cap overshoots by at most one response across the whole
run. Cache hits consume no call budget.

The built-in `vllm` provider supports local, Docker, Kubernetes, and remote
OpenAI-compatible endpoints. See the [vLLM provider guide](vllm.md) for
server startup, profile configuration, authentication, timeout, model-name,
and concurrency recommendations.

## LLM credentials

`api_key_env` selects an environment-variable reference, never a secret.
Runtime resolves the exact profile-owned reference and passes an opaque value
to the selected provider. It never substitutes a different provider's default.
Model YAML cannot choose a credential reference. Missing credentials fail with
the provider and field policy—not the private reference name—before a provider
request is submitted, and `compile` applies the same redacted warning policy.

Provider integration authors upgrading to provider contract v2 should accept
`ProviderCredential(value)` and call `reveal()` only at SDK construction. The
old two-argument constructor and `.env_var` attribute are removed, and
`resolve_llm_credential()` returns a protected value (or `None`) instead of a
tuple.

Reusable transform helpers are not profile-ambient. A transform that calls one
must declare the dependency so profile changes invalidate state and provider
provenance appears in artifacts:

```yaml
transform:
  type: python
  module: transforms.enrich
  uses_llm: true
```

Pass the effective `ctx.llm.provider`, `model`, `api_key_env`, `base_url`, and
`timeout_seconds` to `extract_fields_from_text()`; when
`ctx.llm.system_prompt` is set, pass it as the helper's `system=` argument.
This keeps provider selection, routing, and credentials operator-governed. LLM
extraction models preflight credentials even if their response cache is warm.

## The CLI

```
stel init <path> [--template {json,pdf,markdown,html,demo,personal,group}]  # scaffold a fresh project, named after the path's last folder
stel seed [--count N] [--type {invoices,posts,...,tickets,emails}]
stel compile                                             # parse YAML, validate DAG, write manifest.json
stel compile --check-models                              # also check each NLP route's model is installed and reports its language
stel graph                                               # Mermaid DAG to stdout
stel run [--select EXPR] [--exclude EXPR] [--full-refresh] [--reprocess-all] [--accept-reprocess] [--accept-cost] [--threads N] [--watch] [--state DIR] [--source-filter GLOB] [-v] [--diagnostics-file PATH]
stel test [--select EXPR] [--exclude EXPR] [--store-failures] [--state DIR] [--json]
stel eval [--select EXPR] [--exclude EXPR] [--json]      # golden-set retrieval evaluation (recall/precision/MRR/NDCG@k)
stel eval --compare EXPR [--baseline MODEL] [--max-group-fanout N] [--json]  # score variants on one golden set: deltas, and the queries that moved
stel eval --against PATH [--tolerance FALL] [--json]     # compare with a recorded retrieval_eval.json; exit 1 on a fall past FALL
stel build [--select EXPR] [--exclude EXPR] [--full-refresh] [--reprocess-all] [--accept-reprocess] [--accept-cost] [--threads N] [--store-failures] [--state DIR] [--source-filter GLOB] [-v] [--diagnostics-file PATH]
stel ls [--select EXPR] [--resource-type {model,source,search_index,all}] [--output {name,json}] [--orphans]
stel plan [--select EXPR] [--exclude EXPR] [--reprocess-all] [--json]  # what the next run would reprocess, before it spends anything
stel adopt --select EXPR [--exclude EXPR] [--dry-run]  # record that a code_version change left the output unchanged (restamps stel_state only)
stel plan --pending [--select EXPR] [--json] [--dry-run] [--include-changed]  # upstream rows waiting for a run; exit 3 when any, 0 when none
stel show <model> [--limit N]                            # peek at a materialized table
stel search --model NAME --query TEXT [--mode {vector,text,hybrid}] [--filter FIELD OP VALUE] [--output {table,json}] [-v]
stel serving status <search-index>                       # publication ledger: status, fence, counts, leases
stel serving recover <search-index> --target T --owner-terminated  # explicit authority reassignment after a crash
stel serving migrate-scope <search-index>                # one-time move onto the logical-collection serving key
stel serving sync <search-index>                         # copy the served generation to the store's mirror
stel serving restore <search-index> --target T           # bring the served generation back from the mirror
stel grants list [--subject S] [--relation R]            # what the governed MCP server authorizes from
stel grants show <subject>                               # one subject's grants, and what it reads as
stel grants history [--subject S] [--limit N]            # recorded changes, newest first: who changed what, when
stel grants grant <subject> <attribute> <value> --target T    # permit one policy value; idempotent
stel grants grant <subject> <attribute> --interval L/U --target T  # permit a closed range (.. for an open end)
stel grants revoke <subject> <attribute> [value] --target T   # remove one value, or every value of the attribute
stel grants identity set <subject> <principal> --target T     # the warehouse principal the subject reads as
stel grants identity clear <subject> --target T               # remove it; denies under --enforce-warehouse-identity
stel suggest dbt --from RELATION --dbt-project DIR       # propose `description:` for under-documented dbt models
stel suggest opportunities [--since D] [--until D] [--output FILE]  # propose sources and processing from searches that found nothing
stel share propose NOTE --access-group G [--org-policy PATH] [--source ID] [--title T] [--accept HASH]  # dry run of sharing a personal note; --accept starts the 24-hour hold
stel share send NOTE --output FILE [--org-policy PATH] [--release-hold]  # after the hold: check again, write the submission file
stel share propose FINDINGS --session LANDED --access-group G [--accept HASH]  # dry run of sharing an agent session's findings, with every group record the session used
stel share propose --session LANDED --transcript --title T --access-group G [--accept HASH]  # the same for the conversation itself
stel share send --session LANDED [--transcript] --output FILE  # after the hold: work the session's sources out again, write the file
stel share draft --session LANDED --output NOTE [--model M]  # copy a model's draft of a session's findings into a new note; calls no model
stel share status                                        # what you proposed and shared, and whether each note changed
stel share withdraw NOTE [--output FILE]                 # cancel a proposal; --output writes a withdrawal for what was shared; NOTE can be a session id
stel intake FILE --from SUBJECT --target T [--accept HASH] [--not-a-credential HASH]  # group side: review a share or withdrawal file; --accept lands or removes it
stel revoke --target T [--json]                          # group side: delete everything built from shares that were taken back, and check that it is gone
stel providers list [--output {table,json}]              # built-in + entry-point providers, incompatible plugins flagged
stel source freshness [--json]                           # mtime vs warn_after/error_after; exit 1 for a source that is too old or missing
stel docs generate [--output DIR]                        # static HTML site from manifest.json
stel ui [--port N] [--sentences] [--previews] [--sessions DIR]   # read-only loopback operator view of target/ (no warehouse connection, runs nothing; --sentences opts in to star map sentences, --previews to sample rows on model pages, --sessions to a map of the agent sessions landed in DIR)
stel docs serve [--port N]                               # loopback-only server over target/docs/ (Host/Origin checked, no listings, links refused)
stel graph-export --linking-model M --relation-model M --entity-name NAME [-o DIR] [--format jsonl|jsonld|turtle|graphiti]  # per-document nodes/ + edges/ shards a graph store can load; incremental
stel graph-load EXPORT_DIR --neo4j-uri URI [--neo4j-database NAME]  # load a `--format graphiti` export into a Graphiti (Neo4j) store; NEO4J_USER / NEO4J_PASSWORD from the environment
stel emit-dbt-sources [--output PATH]                    # write dbt-compatible sources.yml
stel codegen --output DIR                                # generate dbt Python-model shims + schema.yml (embedded path)
stel clean                                               # remove known target artifacts; preserve warehouses
stel migrate [--dry-run]                                 # one-time: rename pre-#313 internal warehouse tables

# Global flags (work on every command):
stel --project-dir <dir> --profiles-dir <dir> --target <name> <command>
```

Project, source, model, and profile models reject unknown keys; source/model
YAML accepts schema `version: 2`. Before profile resolution, source discovery,
or warehouse mutation, `compile`, `run`, and `build` validate registered
backend names, source/model edge kinds, supported materializations, transform
and custom-test modules/call signatures, built-in test option shapes, and
relationship targets. Relationship tests add a DAG predecessor so their target
relation is built first. Every shipped extraction backend has a strict,
backend-specific option schema; unknown options, wrong types, invalid LLM field
schemas, and out-of-range execution settings fail before source discovery.
Executable classic-ML tasks, providers, provider options, metrics, and artifact
paths are checked by the same preflight. YAML schema diagnostics include the
file, one-based line and column, and full configuration path without echoing
the rejected input value; duplicate mapping keys are rejected at their second
declaration. Configuration failures exit 2.

### Useful flags

- `--watch` on `run` polls the source paths once a second and re-runs when a
  file under them is created, modified or deleted, once the tree has been quiet
  for one interval. Symlinks and Windows junctions inside a watched path are not
  followed. The baseline is taken before the first run starts, so a file saved
  during that run triggers a re-run. A change is detected by a file's modified
  time or size, so a rewrite that keeps both (a same-length edit whose mtime does
  not move, such as an mtime-preserving copy or two writes inside one clock tick
  on a coarse-mtime filesystem) is not noticed; touch the file to force a re-run.
  Ctrl-C to stop.
- `--threads N` parallelizes per-document extraction within an extraction
  model. Most useful for PDF / LLM / HTML (I/O- or API-bound). The LLM cache
  is lock-serialized so threading is safe.
- `--approve-source-deletions MODEL=FINGERPRINT` approves one reviewed source
  snapshot for an incremental extraction model with a guard or a deletion limit.
  It can be repeated for distinct models; see [when source documents
  disappear](#when-source-documents-disappear).
- `--select` / `--exclude` limit source discovery as well as model execution;
  an unrelated GCS branch is never listed or authenticated.
- `--source-filter GLOB` (repeatable) on `run`/`build` scopes a run to the
  *documents* whose source-relative path matches the glob (`*` spans `/`, so
  `--source-filter 'AAPL/*'` selects a whole prefix) — distinct from `--select`,
  which chooses models. It's the seam for orchestrator-driven **partitioned**
  processing (one ticker/partition per run, parallelized, backfillable). A
  filtered run is **additive/upsert-only**: it never deletes, requires
  incremental extraction models, and is rejected with `--full-refresh`. Deletion
  of removed documents is reconciled by a periodic unfiltered full run.
  On object-store sources each glob's leading static segment narrows the
  listing itself, and **several filters list one narrowed prefix each rather
  than falling back to the whole bucket prefix** — so K filters cost K cheap
  listings and batch size stays an orchestration knob. A glob with no static
  segment (`'*/2024*'`) has nothing to narrow on and lists everything.
- `--read-filter FIELD OP VALUE` (repeatable) extends the same partitioned-run
  seam past extraction to `ref()`-based models (issue #417). It builds a typed
  predicate pushed down to the warehouse and narrows what **python transform
  parent reads** and **embed source reads** see — ops are `eq`, `ne`, `lt`,
  `le`, `gt`, `ge`, and `in` (a JSON array of strings):

  ```bash
  stel build --select document_embeddings --read-filter cik eq 0000320193
  stel build --select sec_document_text --read-filter filing_date ge 2024-01-01
  ```

  Either filter flag makes the **whole invocation** a subset run: chunk,
  transform, embed, and search-index models all skip their removed-row
  reconciliation, because absence from a deliberately narrowed run is not
  removal — a partitioned invocation must never delete every other
  partition's rows. Reconciliation is deferred, not lost: the next unfiltered
  run performs it. Like `--source-filter`, a read filter is rejected with
  `--full-refresh`, and every selected transform/embed model must be
  incremental — a full materialization would replace its whole table with
  the slice. Values are passed as strings; a filter on a typed column relies
  on the warehouse's comparison semantics for string literals against that
  type, so prefer string partition keys.

## When source documents disappear

An unfiltered `stel run` or `stel build` removes the published documents its
source no longer lists. Their chunks, embeddings and index entries go with them.
Three settings decide how much can go without a person saying so:

| On the extraction model | A run that would remove documents |
| --- | --- |
| nothing (the default, `on_source_deletion: delete`) | removes them, however many |
| `source_deletion_limit:` | removes them up to the limit, and is refused over it |
| `on_source_deletion: guard` | is refused until each removal is approved |

**A missing source is an error under all three.** If the folder is not there
(its drive is not mounted, or it was renamed), the run stops before its first
model, changes nothing and exits 1. A folder that is really a file, or that
cannot be read, is refused the same way. This includes a first run, so create
the folder, or run `stel seed`, before the first `stel run`. Only sources that a
selected model extracts from are required.

**An empty folder is not a missing one.** A folder that is there and holds
nothing matching `file_pattern` lists no documents, so everything published from
it is removed, with a warning. That is how to remove a whole source on purpose:
empty the folder, keep it, and run. git does not keep an empty folder; commit a
file that `file_pattern` does not match, such as `.gitkeep`. It is also a
remaining risk: on Linux and macOS an unmounted drive often leaves an empty
folder behind. A `source_deletion_limit` covers that case, and a renamed
subfolder or a changed `file_pattern`, which also look like deletions.

What counts as missing, by source:

| Source | Refused as missing or unreadable | Read as empty |
| --- | --- | --- |
| Local folder | not there, a file, or unreadable, in whole or in part | there, with nothing that matches |
| `gs://bucket/prefix` | no such bucket, no access, or **no object at all under the prefix** | the prefix holds an object, even just its own `prefix/` folder object, and none match |
| `gs://bucket` | no such bucket, or no access | the bucket is empty, or nothing matches |
| `gdrive://` | the folder is gone, not shared, in the trash, or not a folder | there, with nothing that matches |
| `warehouse://` (tables, views, object tables) | no such relation, or it cannot be read | the relation has no rows |

GCS has no folders, so it cannot say whether a prefix is empty or was never
there. stel takes it as missing, because the other answer deletes. For a prefix
that is empty on purpose, create the folder object ("Create folder" in the
console). A `--source-filter` run deletes nothing, so one that lists no object
is not refused.

`stel plan` reports the same refusals, without changing its exit code; with
`--json` they are in [`refusals`](#what-a-run-would-refuse-plan). `stel source
freshness` gives a missing source the status `missing` and exits 1. `stel plan
--pending` reads no source, and reports an
extraction model as `unsupported`. Under `run --watch`, a refused re-run prints
the error, changes nothing and keeps watching. An embedded dbt build raises.

### Limiting source deletions

```yaml
source: ref('my_documents')
extraction:
  backend: json
  source_deletion_limit:
    max_documents: 50   # and/or
    max_share: 0.1      # of the model's published documents
materialization: incremental
```

Off unless you set it. It counts **documents**, not rows or chunks: the ones
this model has published that its source no longer lists. A run that removes
exactly the limit goes ahead, and one more is refused. With both set, going over
either refuses. `max_documents` is a whole number from 1, and `max_share` is
between 0 and 1.

The limit is per model and per run. All selected models are checked before the
first one runs, so a refusal leaves every table and index as it was. The error
names each model over its limit, with the counts and an approval. If the source
is incomplete, restore it and run again. If the removal is right, review it and
approve it:

```bash
stel build --approve-source-deletions my_model=FINGERPRINT
```

This is the approval described under [guarding source
deletions](#guarding-source-deletions), with the same binding: it covers one
exact listing against one exact published state, and the deletion checks that
state again in its own transaction, which needs DuckDB, MotherDuck or BigQuery.
An approval that does not match is refused even when the removal is under the
limit.

`--full-refresh` is checked too, and cannot be approved: approve on an ordinary
run first, then refresh. Runs with `--source-filter`, `--read-filter` or
`--new-only` delete nothing and are not checked. The limit does not see slow
loss: ten runs that each remove 9% all pass a `max_share` of 0.1. It requires
`materialization: incremental`; a `full` model is still protected from a missing
source. Embedded dbt builds refuse a model that sets it, because stel keeps no
record there of what was published. Changing the limit reprocesses nothing.

## Guarding source deletions

To require an explicit review before any removal, opt in on the model:

```yaml
source: ref('my_documents')
extraction:
  backend: json
  on_source_deletion: guard
materialization: incremental
```

The default is `delete`. With `guard`, an
unfiltered run refuses when previously published documents are absent, before
deleting or extracting any documents for that model. The error gives the count
and a fingerprint, not the document identifiers. Compare the source listing
and the model's published state independently, using the access controls
appropriate for those records. Once the exact removals are confirmed, rerun:

```bash
stel build --approve-source-deletions my_model=FINGERPRINT
```

`stel run` accepts the same option. The fingerprint binds the project, target,
model, previous state and complete discovered source snapshot. If either state
or listing changes, the approval no longer matches and the run refuses again.
On a continuously changing source, even an added or updated document changes
the fingerprint, so review and approval may require a quiet source window.
The fingerprint is a snapshot identifier, not authentication; warehouse and
source access must still be restricted. The target and state must agree before
the run and again within the guarded deletion transaction. A mismatch requires
investigation and repair before retrying; the guard does not repair state.

On BigQuery, every `run`, `build` and writing `adopt` holds the
dataset's `stel_writer_claim` table from before discovery until publication
finishes. Model publication and state mutation APIs also acquire this claim
when called independently. Acquisition uses the table-creation API, so two
writers cannot both acquire an empty dataset. The claim uses the physical data
project and dataset; profile aliases, billing projects and service accounts do
not create separate locks. Different datasets can run concurrently. Read-only
source discovery uses a connection that does not initialize schema or state.

This is a cooperative boundary. Stop old writers and upgrade every stel writer
before enabling the guard. Restrict writes to model targets and `stel_state` to
participating writers. Older stel versions, direct SDK clients, and trusted raw
SQL executed outside a claimed run can bypass the protocol; the transaction
alone cannot exclude BigQuery append loads or insert-only writes. Do not run
such writers concurrently with guarded extraction. A claim is not an IAM fence.

The claim never expires or gets stolen automatically. Every query and load
submitted while it is held carries a `stel_writer` job label and a job ID
prefix tied to the claim's run ID. Transparent query-job retries are disabled
while claimed. A normal return or confirmed terminal job failure permits release.
A lost submission response, unfinished job or failed ownership check retains
the claim and refuses further publication. A failed run may therefore require
operator recovery even if the warehouse job later finishes successfully.
Ambiguous table metadata API mutations also retain the claim. These are not
jobs; use warehouse audit records to establish that their requests completed.

Guarded models cannot be full-refreshed: use an approved incremental run for
intentional source removals. An approval cannot be combined with a source or
read filter, a state selector, full refresh, or watch mode. Filtered runs retain
their additive behavior and do not reconcile removals, including downstream
removals. Do not rely on a filtered run to remove obsolete sensitive content;
run an unfiltered build after reviewing the source instead. The guard protects
the extraction deletion decision; it does not verify source completeness or
guarantee later models complete successfully.

## BigQuery writer claim recovery

On `run`, `build` and `adopt`, SIGINT and SIGTERM unwind the command. stel
stops new BigQuery submissions. Once in-flight work unwinds, claim cleanup
attempts to cancel outstanding jobs and allows up to 10 seconds for them to
report terminal status, then releases the claim and re-raises the interrupt.
An interrupt that lands while a job is being submitted waits until the submission
returns, so the job is recorded and cancelled with the rest; no job is ever
unknown to the cleanup. If a job is not confirmed finished in that time, stel
retains the claim and the error says cancellation was requested but not
confirmed; follow the checklist below. It also retains the claim if any request
remains uncertain. If BigQuery refuses to delete the claim because the table was
changed too often, as after several short writes in a row, stel retries for up to
30 seconds. A hard kill, such as an OOM kill, requires operator recovery.

1. Run `stel writer-claim status --target prod`. The JSON shows the claim's
   run ID, BigQuery creation time, hostname, PID, start time and execution
   project. The hostname and PID describe the holder's process namespace.
2. Stop the old writer and prevent it from resuming. Pause competing writers
   while investigating. Use BigQuery audit records to account for all API
   requests from the holder, including job submissions whose responses were
   lost and table metadata requests that have no job ID. Wait for completion
   or cancel outstanding jobs and confirm terminal status. Inspect target and
   state consistency and repair it if needed. Leave the claim in place if any
   request cannot be accounted for.
3. Use `stel writer-claim release --target prod --run-id RUN_ID
   --confirm-quiescent`. The confirmation covers the stopped writer and its
   API requests. The command independently checks all pages of the BigQuery
   job listing across locations in the recorded execution project and
   requires every matching job to be `DONE`. Use credentials that can list
   jobs submitted by all users in that project. The command checks the
   specified claim again before deleting it.
4. Start a fresh process and rerun without approval first. Review the newly
   discovered deletion fingerprint before authorizing removals.

For a legacy claim with missing recovery metadata, use the `stel_writer`
label to identify its jobs in every execution project and location used by
the holder. For an uncertain recovery attempt, also account for its claim
update and deletion requests. After verifying the same quiescence and
terminal-job conditions above, an operator can delete the claim through the
BigQuery console or API. Claim age alone is insufficient evidence for release.

See [ADR-0048](adr/0048-bigquery-writers-hold-a-non-expiring-claim.md) for the
claim protocol and [ADR-0058](adr/0058-bigquery-writer-recovery-requires-quiescence.md)
for recovery.

## Upgrading a warehouse built before the rename

stel's internal warehouse objects are named after the tool, so renaming the
tool renamed them: `dbt_ml_state` became `stel_state`, the serving ledger and
leases followed, the default schema went from `dbt_ml` to `stel`, and the
zero-config DuckDB file from `target/dbt_ml.duckdb` to `target/stel.duckdb`.

Those tables are data. `stel_state` holds every incremental fingerprint, so a
run that cannot find it concludes that every document is new and reprocesses
the whole corpus at provider cost — with no error, because that is exactly
what a genuine first run looks like. Nothing is allowed to reach that state
silently, so each way of arriving at it is a hard stop with the fix named.

The rename also moved two files you own, and both come *before* the warehouse
in the order things fail.

**The project file.** `dbt_ml_project.yml` is now `stel_project.yml`. This is
the first thing an upgrading project hits, so the missing-file error looks for
the old name beside it and gives you the rename:

```
git mv dbt_ml_project.yml stel_project.yml
```

**A global profile.** If yours lives in your home directory rather than the
project, it moved from `~/.dbt_ml/profiles.yml` to `~/.stel/profiles.yml`. The
"no profiles.yml was found" error names the old path when it is still there.

Neither old name is ever loaded — only reported. Two spellings that both work
is how the old one never dies, so these stay one-time, visible steps.

**Internal tables under their old names.** Run the migration once per target:

```
stel migrate --dry-run   # what would be renamed
stel migrate             # rename in place, rows preserved
```

It renames only the tables stel owns, only inside the schema the target
already points at. If it finds both spellings of the same object it refuses
rather than choosing which one holds the live rows.

**A schema you never named.** A project with no `schema:` in its profile used
to get `dbt_ml` and now gets `stel`. If the old schema still holds your data,
say so explicitly — moving a whole schema is your call, not the migration's:

```yaml
warehouse:
  type: duckdb
  path: ./target/stel.duckdb
  schema: dbt_ml
```

An explicit `schema:` is never second-guessed, so a project that already had
one is unaffected either way.

**A zero-config project.** Same shape: a project with no `profile:` that never
set `duckdb.path` now defaults to `target/stel.duckdb`. Config load refuses to
open it while `target/dbt_ml.duckdb` exists; point `path:` at the existing file
(then `stel migrate`), or delete it if you meant to start over.

Model names beginning with `stel_` are now reserved alongside `dbt_ml_`, which
stays reserved even though no internal table uses it any more.

## Selectors

Whitespace-separated tokens, optional `+` modifiers, and the `tag:`,
`kind:` and `state:` prefixes, in the syntax dbt users already know.

```bash
stel run --select raw_pdf_text       # one model
stel run --select 'raw_pdf_text+'    # plus all downstream
stel run --select '+invoice_summary' # plus all upstream
stel run --select 'tag:raw+'         # all models tagged "raw" + their downstream
stel run --select kind:search        # every search publish
stel run --select '+kind:embed'      # every embed, plus everything it needs
stel run --exclude tag:expensive
stel run --select 'state:modified+' --state ./main-manifest/
                                       # only models whose config or transform
                                       # code changed vs a previous manifest,
                                       # plus their downstream
```

### `kind:` — select by what a step *is*

`kind:` matches models by the config block they declare, so a class of steps
can be run without naming each one or having tagged them in advance:

| | |
|---|---|
| `kind:extraction` | `kind:ml` |
| `kind:transform` | `kind:chunk` |
| `kind:embed` | `kind:llm` |
| `kind:search` | `kind:eval` |

These are the same labels a run result reports for each model, from the same
source, so the two cannot disagree about what a model is.

It exists for the operations tags handle badly, because a tag has to be applied
before anyone knows it will be wanted: re-running only the search publishes
after a failed index build, or only the embeds after a provider change.

```bash
stel run --select kind:search --full-refresh
stel ls --select kind:embed
```

An unrecognized kind is refused and the message names the valid set. A
selector that silently matched nothing would be indistinguishable from a
project that has no models of that kind — which is exactly the case a typo has
to be told apart from. A *recognized* kind matching nothing is not an error.

`kind:` is a different axis from `--resource-type`, which chooses what `stel
ls` lists rather than what runs.

`state:modified` compares each model's `code_version` (a hash of its
extraction/transform/ml config and transform module source) against a
manifest written by a previous `compile` or `run`. Transform, hook and SQL
model source is hashed with CRLF and lone CR folded to LF, so a CRLF checkout
and an LF checkout of the same code share one `code_version`; source documents
are still hashed byte for byte. The first run after upgrading to a stel with
this rule sees a one-time `code_version` change for any model whose file is
stored with CRLF (see `stel adopt` to restamp without reprocessing). The CI
recipe: store
`target/manifest.json` from main, then on PRs run
`stel build --select 'state:modified+' --state path/to/main-manifest/`.

## Planning a change (`stel plan`)

`state:modified` says *which* models a change touched. `stel plan` says what
that costs: for every selected model, whether its `code_version` still matches
the rows its published state records, how many rows the next run would
reprocess, which downstream models the change reaches, roughly how many
provider requests that implies, and — when the target keeps a run log — what
those rows cost. It reads stel's own state table and run log, and lists the
warehouse's tables. It checks that each selected source is there, and lists a
source only for a model with a [deletion limit or
guard](#when-source-documents-disappear). It makes no provider call and reads no
model table's rows, so it is safe to run against production before a change is.

```
$ stel plan --select 'document_registry+'   # the rag_chunks_pipeline example, after changing chunk_size
model              kind        mater.       status      state_rows  reprocess  est_calls    est_cost
----------------------------------------------------------------------------------------------------
document_registry  extraction  incremental  unchanged            2          0          -           -
document_chunks    chunk       incremental  changed              2          2          -           -
  code_version differs for 2 of 2 published rows
chunk_embeddings   embed       incremental  cascade              2        <=2        <=1           -
  upstream document_chunks changed: this model's input re-keys or re-fingerprints, up to every published row
chunk_entities     llm         incremental  cascade              2        <=2        <=2           -
  upstream document_chunks changed: this model's input re-keys or re-fingerprints, up to every published row
chunk_facts        llm         incremental  cascade              2        <=2        <=2           -
  upstream document_chunks changed: this model's input re-keys or re-fingerprints, up to every published row
chunk_search       search      incremental  cascade              2        <=2          -           -
  upstream document_chunks changed: this model's input re-keys or re-fingerprints, up to every published row

6 model(s) planned: 1 unchanged, 1 changed, 4 downstream of a change, 0 new, 0 rebuilt every run, 0 with a missing table. Rows to reprocess: 2 from code changes, up to 8 more downstream, 0 to rebuild missing tables. Provider cost is not estimated: a plan prices rows from the run log's history, and this target has no run-log enabled. No source was discovered and no provider was called; changed inputs are found by the run itself.
```

The statuses:

| Status | Meaning |
| --- | --- |
| `unchanged` | Every published row carries the current `code_version`. Only an input that changed will run, and the run finds those itself. |
| `changed` | Some published rows carry a different `code_version`. `reprocess` is exact: those rows. Cadence-only settings (`flush_every`, `batch_size`, `refine_factor`, `nprobes`, `warehouse_options`, …) never produce this, for the same reason they never invalidate state. |
| `cascade` | This model's own configuration is unchanged, but a planned upstream model is `changed` (or is itself downstream of one). A re-keyed chunk model gives its embed child new ids; a re-run transform gives its child new input fingerprints. The exact count needs the upstream output the run will produce, so `reprocess` is a ceiling: every published row, written `<=N`. |
| `new` | No published state. The first run processes every input. |
| `rebuild` | State describes rows but the model's table is gone — dropped, or moved to another dataset with `relation_datasets` / `relation_schemas` — so the run builds it again and every published row reprocesses, whatever its `code_version`. Vectors are not reused: an embed model reads them back from the table that is missing. A downstream model is a `cascade` only if the rebuild can produce different output (an `llm:` or provider-backed parent, or a `code_version` that also moved). An extraction model with `on_source_deletion: guard` is refused by the run instead. A `search:` model has no table and is never `rebuild`. |
| `full` | `materialization: full` rebuilds from its input every run; nothing is skipped or reprocessed incrementally. Listed so a changed upstream is still seen to reach it. |

A plan's `unchanged` status is necessarily conservative: it is a state-table
query, so it cannot know whether new or changed input is waiting upstream, and
says so ("the run finds those itself"). The run itself knows more, once it is
under way: a **sync watermark** (issue #573) lets a model skip that scan
entirely when it can prove, from two signals read fresh every time rather than
trusted blindly, that nothing it would find has changed — see `run_log`'s
`status: unchanged`, below.

`est_calls` is the provider request count those rows imply, for the kinds
that spend money: an `embed:` model priced against its provider's own batch
split, and one request per row for an `llm:` model or per document for
`backend: llm` extraction. It is `-` for kinds with no provider, and for a
`uses_llm` transform, whose fan-out per parent is the transform's own code.
Batch submission is not modeled; a provider whose extra is not installed on
the planning host leaves the count unknown rather than failing the plan.

`est_cost` is what those rows would cost (issue #665). A plan cannot know what
a row costs before reading it — an embed bills by the characters in its text,
an llm call by its tokens — so it prices each reprocessing model from history:
its last five priced runs in the [run log](#append-only-logs), pooled as
`estimated_cost_usd` over the rows that reached the provider
(`rows_processed - cache_hits`), times the rows to reprocess. It needs
`run-log:` enabled and a `pricing:` block (`llm.pricing` or
`embedding.pricing`) the model's earlier runs were priced under; without
either the column is `-` and the footer says why, so a blank never reads as
free. The figure is written `~$N` because it is an estimate, not a cap, and
it can miss in either direction. It prices every row as though it reaches the
provider, so vector reuse, the response caches and duplicate text make the run
cheaper; rows longer than the history's, a costlier prompt or model, or a
price rise since those runs make it dearer. It uses the rates those earlier
runs were priced at, so a price change shows up after the next run, not
before it. Under `--reprocess-all`, an embed model is priced only at the rows
whose `code_version` moved, or at every row when an upstream model's code
changed. The rows the flag alone puts back through the stage reuse their
vectors and cost nothing (see below). Set a run budget's `max_cost_usd` when
you need a cap. `plan.json` carries the estimate per model as
`estimated_cost_usd`, the rows it was priced at as `priced_rows`, the run log it was read from as `metadata.cost_source`,
and the target's [cost threshold](#asking-before-a-costly-run-confirm_cost_above_usd)
as `metadata.confirm_cost_above_usd` (plan schema version 5). A refusal under
`on_code_change: fail` names the estimate.

A plan connects to the warehouse the way a run does — the same profile,
target, and preflight — and writes `target/plan.json`, which `--json` prints
to stdout for an orchestrator gate. `stel plan` itself never fails on a large
reprocess; it reports, and its footer names the models a run would refuse
under the guard below. In the JSON, that is
[`refusals`](#what-a-run-would-refuse-plan).

### What moved, and adopting a change that changed nothing

When a model is `changed`, the reason line names the identity fields behind its
`code_version` that differ from the version most stale rows carry, as short
digests (never values: a prompt or an option can be sensitive):

```
raw_documents  extraction  incremental  changed  20281  20281
  code_version differs for 20281 of 20281 published rows; moved: extraction.backend_implementation (505f19ab42c0d7e1 to f0b7a39c6d2e5b48)
```

`plan.json` carries the same as `identity_changes` (`field`, `before`, `after`),
with `identity_recorded: false` when the old fields were never on record. stel
records them after each clean run (`stel_code_identity`), so a release that
moves a version can be explained from the run before it; rows published before
that run are reported as "not recorded" instead of guessed at.

If the field that moved is one you have checked cannot change this model's
output -- a release that edited a module the backend never reads -- record that
instead of paying for a rewrite:

```bash
stel plan  --select raw_documents
stel adopt --select raw_documents --dry-run   # rows and versions, nothing written
stel adopt --select raw_documents
```

`stel adopt` rewrites `code_version` in `stel_state` for the selected models to
the current value, and nothing else: no source is discovered, no provider is
called, no model table is read or written. Each restamp is appended to
`stel_adoption_log` (model, old and new `code_version`, rows, who, when).
`--select` is required; select a model and its descendants (`raw_documents+`)
only if you checked each. Adopting is your statement that the output is
unchanged; stel does not verify it. An output column that copies `code_version`
keeps its old value until that row is next rewritten for another reason.

### Asking whether there is work: `stel plan --pending`

`stel plan` compares code versions against rows already published, so it
cannot see rows that arrived upstream since the last run. `--pending` asks that
question, for an orchestrator deciding whether to start a run. Per selected
embed, chunk or incremental transform model it reports, from the data and
`stel_state` alone:

- **`new_rows`**: distinct upstream keys with no state row. Exact. A NULL key
  is never counted (no run publishes one). The key column must be a string or
  an integer: state keys are stored as text, and only those types print the
  same in every warehouse, so any other key type reports `unsupported`.
- **`partition_min` / `partition_max` / `oldest_pending`**: the span of the
  pending rows in the model's partition column, and the oldest value, so a
  caller can build a `--read-filter` that narrows the run or alert on
  staleness. **`cluster_distinct`** is the distinct count of the first cluster
  column. These need the target to declare `partition_by` / `cluster_by`
  columns that the upstream also carries; otherwise they are null.
- **`deleted_rows`**: state rows whose upstream row is gone, counted
  separately from `new_rows`, since a subset run never deletes them. A full run
  does delete them, so a model with deleted rows is `pending`.
- **`changed_rows`** is null unless you pass `--include-changed`, and
  `changed_reason` says why. A changed row has a state row, and telling it from
  an unchanged one needs the row's content fingerprint, which reads every
  column of the upstream. The default report reads the key, partition and
  cluster columns only, so it can run at sensor frequency; `--include-changed`
  streams the whole upstream for embed and chunk models and counts rows whose
  input fingerprint differs from the one state recorded (the runners' own
  fingerprint, so it cannot drift). Price it first with `--dry-run`. A
  transform's fingerprint also covers its reference tables, so it stays null.
  A row whose only change is the model's `code_version` is `stel plan`'s
  business, not this count.

Pass `--read-filter FIELD OP VALUE` to scope the pending report. Repeat the
option to combine predicates with AND. The same filters apply to the new-row
count and the optional changed-row scan or dry-run estimate. The report leaves
`deleted_rows` null because a filtered run defers deletion reconciliation.

```bash
stel plan --pending --dry-run --select document_embeddings --read-filter filing_date ge 2026-10-01
stel run --new-only --select document_embeddings --read-filter filing_date ge 2026-10-01
```

`stel run --new-only` processes keys with no state row in selected incremental
embed models. It skips keys with state even if their input fingerprint or code
version changed, and defers deletions and the sync watermark to a normal run.
A missing target with existing state requires recovery before using this mode.
`--new-only` is incompatible with `--full-refresh`, `--reprocess-all`,
`--watch`, and deletion approvals.

Any other kind reports `unsupported`; an upstream that does not exist yet
reports `upstream_missing`. The exit code is **3** when any model has pending
rows and **0** when none do (1 is an error), so a sensor can branch without
parsing. `--dry-run` reads nothing, so it exits 0 whatever is waiting, and
`upstream_missing` and `unsupported` models are not pending; read the `status`
in the JSON when that distinction matters. `--json` prints the payload of `target/pending.json`
(`schema_version: 1`), and prints one on a failure too: see [JSON results](#json-results).
`--dry-run` reads nothing and, on BigQuery, prints the warehouse's byte estimate for the pending report queries. DuckDB
does not bill by bytes, so it reports null.

### Refusing to spend: `on_code_change`

A search index refuses a rebuild-required change by default. Embed and llm
models now do the same for the thing that costs them money — reprocessing
rows they already published:

```yaml
- name: chunk_embeddings
  depends_on: [ref('document_chunks')]
  embed:
    provider: vertex
    model: text-embedding-005
    ...
    on_code_change: fail      # fail (default) | reprocess
    reprocess_limit: 0        # published rows a `fail` model tolerates reprocessing
```

Before the first model runs, `stel run` and `stel build` plan the whole
selection exactly as `stel plan` does, and any embed or llm model under
`on_code_change: fail` whose plan says more than `reprocess_limit` published
rows would reprocess — its own configuration changed (`changed`), or a model
above it did (`cascade`, including a `materialization: full` model whose code
changed since it last ran, even when that run was a separate selection), or its table is gone (`rebuild`) — stops the run with every refused model and every
way forward named:

```
Refusing to start: 1 model(s) would reprocess published rows at provider cost (on_code_change: fail).
  chunk_embeddings (embed, vertex/text-embedding-005): up to 3,613,979 of 3,613,979 published rows would reprocess; about 28,235 provider request(s); reprocess_limit is 0. upstream document_chunks changed: this model's input re-keys or re-fingerprints, up to every published row.
Run `stel plan` for the whole picture. To proceed: `--accept-reprocess` (reprocess these rows incrementally), `--full-refresh` (rebuild), or set `on_code_change: reprocess` or a higher `reprocess_limit` on the model.
```

The cascade is also found when the parent is **not** in the selection. Teams
that run the chunk transforms and the embed model as two jobs would otherwise
see the first job re-key the chunks (no embed model selected, nothing to
refuse) and the second find its own configuration unchanged. So an embed model
under `on_code_change: fail` that looks `unchanged` also compares what it last
published with its upstream: when published ids are gone from the upstream *and*
the upstream holds ids the model never published, the smaller of the two counts
is the rows an upstream change replaced. When that is a majority of the
published rows the model is reported as `cascade`
with that exact count (`published ids were replaced upstream since this model
last ran`). Appended or deleted documents, or an edit that replaces a minority of
rows, are ordinary churn and never trip it; a re-key that keeps half the ids
is not caught. The probe reads only the id column, before any provider call, and only in
`stel run` / `stel build`; `stel plan` does not read upstream tables. An id column
whose type does not cast to text identically in Python and the warehouse
(floats, booleans, timestamps) is not probed.

Nothing has run when this fires: no source was discovered into the warehouse,
no model table was touched, no provider was called. The ways forward:

- **`--accept-reprocess`** proceeds with the incremental run as planned. This
  is the flag for "yes, I changed the embedding model on purpose".
- **`--full-refresh`** rebuilds, and was always an explicit request to
  reprocess everything, so the guard never applies to it.
- **`--reprocess-all`** reprocesses every published row while keeping what the
  target holds, and the guard never applies to it *for an embed model* —
  reusing a vector costs nothing, so there is nothing left to refuse. An llm
  model is still guarded under it, because nothing gives an llm model its old
  answers back. See below.
- **`on_code_change: reprocess`** on the model restores the old behaviour for
  that model. **`reprocess_limit: N`** keeps `fail` but tolerates up to `N`
  rows, which is what a small model or a resume of an interrupted, already
  accepted reprocess wants.

What the guard does not do: a `new` model (no published state) and a `full`
model never trip it, since a first build and a declared rebuild are not
surprises; a selection with no guarded model skips the planning queries
entirely; and `backend: llm` extraction and `uses_llm` transforms are not
guarded yet, because their state is document-keyed and their per-parent
fan-out is their own code. Both are on the theme this shipped under. A
`--source-filter` or `--read-filter` run is still guarded against the whole
published state, which is the right conservatism for a partition run over a
changed model.

The policy fields are not part of `code_version`, for the same reason
`on_index_change` is not: relaxing a guard must never itself be a reprocess.
ADR [0008](adr/0008-reprocess-guard-defaults-to-fail.md) records why `fail` is
the default rather than a warning.

### Asking before a costly run: `confirm_cost_above_usd`

The reprocess guard counts rows, and it is out of the way once you have said
yes: under `on_code_change: reprocess`, `--accept-reprocess` or
`--full-refresh`. A target can also set a dollar threshold, so that a run
that would cost more than it asks first:

```yaml
my_project:
  outputs:
    prod:
      warehouse: { type: bigquery, ... }
      embedding: { provider: vertex, pricing: { input_usd_per_mchar: 0.025 } }
      run_log: { enabled: true }        # required: the projection is priced from it
      confirm_cost_above_usd: 25
```

Before the first model runs, `stel run` and `stel build` plan the selection,
price it the way [`stel plan`](#planning-a-change-stel-plan) does (each
model's cost per provider row in the run log, times the rows it would
reprocess), and add it up. If the total is over the threshold, the run stops:

```
Projected provider cost: about $91.80, over confirm_cost_above_usd ($25.00).
  chunk_embeddings (embed): ~$91.80 for 3,613,979 row(s). --full-refresh reprocesses every published row.
Priced at each model's cost per provider row over its last 5 priced runs in stel_run_log; an estimate, not a cap. New input since the last run is not in it.
Proceed? [y/N]:
```

- **At a terminal it asks.** `y` runs; anything else, Enter included, stops
  before any provider call.
- **Anywhere else it refuses**: piped, scheduled, `--json`, or `run_project`
  called as a library. The error carries the same projection. No answer is
  never taken as yes.
- **`--accept-cost`** is yes in advance, for a run you have already priced
  with `stel plan`. Raising the threshold is the other way forward.
- **`--full-refresh` and `--accept-reprocess` do not release it.** They say
  yes to a reprocess, not to its price, and a full refresh is priced at every
  published row of each paid model.
- **An embed model under `--reprocess-all` is priced at what it pays.** That
  is nothing when only the flag reprocesses its rows, so the recovery run is
  never questioned.

What it projects is what a plan can see without reading a source: published
rows that would reprocess. New input, a first build and a `full` model's
per-run rebuild are not in it, so a large new ingest passes under the
threshold. `stel run --new-only` skips published keys, so it has no
reprocessing cost to project. The run budget's `max_cost_usd` also covers new
input. A paid model with no priced history
is named in a warning and left out of the total rather than blocking every
run. A run log that cannot be read is different: it refuses the run, because
pricing nothing would project $0, and `--accept-cost` runs without the check. The threshold needs `run_log` enabled on the target and is rejected at
profile resolution without it. Inside the threshold, the projection is logged
at `-v`. `stel plan` says when a run would ask.
ADR [0034](adr/0034-a-run-over-its-cost-threshold-asks-and-refuses-without-a-terminal.md)
records why it refuses rather than warns without a terminal.

### Reprocessing without re-paying: `--reprocess-all`

`--full-refresh` is not the only reason to put every published row back
through a stage. After a bad publish — a column that went missing, a
transform that wrote the wrong thing — what you want is every row
reprocessed and every vector *kept*, because the vectors were never the
problem and re-computing them is what costs money. On a 3.6M-row corpus
`--full-refresh` of an embed model is about 28k provider requests.

```bash
stel plan --select chunk_embeddings --reprocess-all   # price it first
stel run  --select chunk_embeddings --reprocess-all
```

What it does, and does not do:

- **Nothing is cleared.** Incremental state is read as usual and simply not
  skipped on, so removals still reconcile, a transform stays incremental, and
  an interrupted run leaves the baseline intact for the next ordinary one.
  This is why there is no `stel state clear`: the useful behaviour is only
  reachable from inside a run.
- **Both skip tiers are declined**: per-record state, and the unchanged-parent
  skip that would otherwise not enter the stage at all. No watermark is
  touched.
- **`update_when_changed` is ignored too.** That fingerprint normally spares a
  matched row from being rewritten when none of its listed columns moved, so
  re-publishing does not rewrite large payloads. Under a forced reprocess it
  would do the opposite of what you asked: a column corrupted by a bad publish
  is outside the fingerprint by construction, so every listed column matches,
  the row is filtered out of the write, and the corruption survives a run that
  reports it processed. Skipping a record and skipping its write are two
  optimizations, and this turns off both.
- **An embed model pays nothing** while its inputs are unchanged — vectors
  come back out of its own target by `embedding_input_hash`, reported as
  `cache_hits` with `provider_calls: 0`. If its table is missing there is
  nothing to read back: the plan says `rebuild`, every row is priced, and the
  reprocess guard applies despite the flag.
- **An llm model pays in full.** There is no warehouse-side reuse for llm
  output; the only cache is the optional local `llm_cache.duckdb`, which a
  clean or a different machine does not have. The reprocess guard still
  refuses it, and `--accept-reprocess` is how you say yes.
- **A SQL transform is unaffected.** It keeps no per-record state — its skip
  is the `is_incremental()` branch in its own SQL, and turning that off is
  `--full-refresh`.
- **A `search:` model is unaffected**, and `stel plan --reprocess-all` says so
  rather than claiming otherwise. A search publish chooses between rebuilding
  an index and extending it; it has no per-record skip for this flag to
  decline, and `--full-refresh` is how you force the rebuild
  (`stel run --select chunk_search --full-refresh`).
- **Refused with `--full-refresh`**, which does not fetch state and drops the
  target, so there would be nothing to reuse and the flag would silently cost
  a full corpus. Refused with `--watch`, which would reprocess everything on
  every saved file.

`stel plan --reprocess-all` reports `changed` with every published row, rather
than the `unchanged`/0 that an ordinary plan reports for a model whose
`code_version` has not moved. ADR
[0024](adr/0024-a-forced-reprocess-ignores-incremental-state-rather-than-clearing-it.md)
records why ignoring state beat clearing it.

## Progress output

`stel run` and `stel build` narrate as they go. By default they stream a
**ledger** to stderr — a header, one line per model as it completes, and a
footer — before the summary table lands on stdout:

```
Running 3 models (target: dev, duckdb)
[1/3] raw_invoices            extraction         40 rows     1.0s  OK
[2/3] invoice_summary         transform          38 rows     0.0s  OK
[3/3] monthly_totals          transform          13 rows     0.0s  OK
Completed in 1.1s: 3 ok
```

The counter tracks completions, not launch order, so `--threads N` finishing
out of order still counts up. `stel build` also prints a `SKIPPED (upstream
failed)` line for each model it blocks. The ledger is not TTY-gated: a CI log
wants it as much as a terminal does.

Pass `-v` for detail on top of that — per-source discovery lines, the phases
(profile resolution, warehouse connect, the incremental to-process/unchanged
split, publication telemetry, test execution), and a live per-model progress
bar on a TTY. Bars cover the model kinds with a countable unit of work:
extraction, `llm:`, `embed:`, `chunk:`, and an incremental `transform:` batched
over changed parents. `search:` reports indexed batches as lines instead,
because its read is a one-shot bounded stream with no row count to render a
bar against.

A long-running transform reports progress the same way extraction does, so
silence is never the only signal for whether a run is working or hung (issue
#469): an incremental transform logs each batch as it commits (`published N
rows (i/total parents) for <model>`), and its whole-table classification scan
logs a heartbeat every 5,000 rows or 15 seconds, whichever comes first — a
count-only signal would go quiet for the whole scan if a single warehouse
batch of large rows took long enough to look hung. The one case that stays a
single opaque step is a full-refresh baseline: `--full-refresh`, or a target
that already exists with no per-parent state (a model switched from
`materialization: full`, or an interrupted first run). Neither can be batched
without exposing a partially built table, so both log only their phase
boundaries — fetching, transforming, publishing — rather than per-row
progress. A plain first run, with no pre-existing target, is not this case:
every parent is new, so it goes through classification and the batched commit
loop like any other incremental run.

On a TTY the log channel and the bar run together: records are routed through
the progress reporter, which holds them while a bar is live and prints them
once it finishes, so the bar is never written over. Events the reporter renders
itself — source discovery, model completion, publication telemetry — are
emitted once, not once per channel. A bar that stays live for a long time caps
how many lines it holds; if any are dropped, the count is printed before the
rest rather than silently swallowed. `run --threads N` runs independent models
concurrently, so it falls back to the plain log-line channel even on a TTY
(parallel bars on one terminal would interleave).

Under `--threads N` models share one warehouse connection behind a lock. The
lock covers every adapter call, the opening and closing of a table snapshot or
a paged state reader, and an explicit `validate_unchanged()` on a snapshot.
Reading pages and batches afterwards runs on the reader's own DuckDB cursor, a
separate session that the engine lets another thread use concurrently, so a
long streaming stage does not block other models (issue #923).

`--json` is the machine path and goes quiet: the payload on stdout is the whole
output, with no ledger on stderr. Add `-v` alongside it to get the log channel
back while keeping stdout a single parseable payload. Anything a transform, or a
program it starts, writes to stdout goes to stderr instead. [JSON results](#json-results)
describes the payload, which is printed on a failure too.

With `--source-filter`, the reported per-source count is the post-filter
selected count, so it always reflects what is actually processed. For runs
launched by an orchestrator, `STEL_VERBOSE=1` enables verbose output without
changing the CLI invocation. `-v` is also available on `stel eval` and
`stel concept-cloud`.

The verbose flag is deliberately capped at INFO. DEBUG-level log sites
(transform failures, store failures) carry unsanitized exception text and
traceback frames that the user-facing error path scrubs but a raw log stream
would not. An in-process caller who needs them can attach a DEBUG handler; an
operator running the CLI names a file instead, below.

A LanceDB store failure is reported with the operation, the step it was on,
and the native exception's type, for example
`LanceDB operation 'index creation' failed on BTree index for 'category'
[ObjectStoreError] (code=lancedb_index_failed)`. The native message itself
never reaches the CLI or `run_results.json`, because LanceDB quotes
object-store URIs and response bodies verbatim; the error's cause chain holds
only `Native retrieval error type: …`. The full native exception is logged at
DEBUG on the `stel.retrieval.lancedb` logger.

**`--diagnostics-file PATH`** (or `STEL_DIAGNOSTICS_FILE=PATH` for a run an
orchestrator launches) is how a CLI operator reaches that detail (issue #590,
[ADR-0012](adr/0012-native-failure-detail-goes-to-an-operator-named-file.md)).
When set, every record that carries an exception, and every warning, is
appended to that file with its full native message and traceback; nothing
else changes, so the CLI, `run_results.json`, the `-v` stream and any
orchestrator's log capture stay exactly as sanitized as before. The file is
created on the first such record, readable by its owner only (a file that
already exists is tightened to the same mode), so a run that fails nowhere
leaves nothing behind; a destination that cannot be written is refused before
the run starts, and a write that fails anyway costs one line on stderr and
never the failure it was recording. When a `stel run` or `stel build` failure
did write to it, the error message ends by naming the file. Treat it as the
sensitive thing it is: it holds what every other channel exists to withhold.
One channel sits outside all of this (issue #648,
[ADR-0020](adr/0020-a-native-panics-stderr-write-is-documented-not-intercepted.md)):
a Rust panic inside LanceDB's native extension prints to the process's
**stderr** through Rust's default panic hook before any Python handler runs. The exception Python then
receives is sanitized as usual, and the panic text observed so far names the
thread, the crate's source location and the panic message rather than the
store path, but stel does not intercept that write, so an orchestrator that
captures stderr should treat it as native output.
It covers the failures stel logs natively before sanitizing — store
operations and index-build retries, warehouse table-snapshot reads, document
fetch and extraction, transform code. Provider errors are sanitized before
any logger sees them, so no native
text exists for this file to carry; `STEL_DEBUG_PROVIDER_ERRORS=1` is their
separate hatch and emits an allowlist instead — exception types, stel frame
locations, an external frame count. Setting it is enough on its own: the
allowlist goes to this file when one is configured and to stderr otherwise
(issue #599). It never carries native text, whichever destination it takes.

Under verbose, each incremental publication also emits safe telemetry
(issue #292) — the progress reporter renders it on a TTY, the INFO log carries
it on a captured/orchestrator run. DuckDB reports the relation, row count and
key; BigQuery adds the job-level statistics below: the output relation, the
BigQuery **job id**, bytes processed, and DML-affected row count. The job id
lets you match stel's own jobs against BigQuery job history /
`INFORMATION_SCHEMA.JOBS`, so many tiny stel flushes can be told apart from an
overlapping orchestrator run. Only job-level statistics and the table name are
surfaced — never SQL text or row values.

## Matrix model expansion (`for_each`)

Declare `for_each` on any model to turn it into a template. stel expands
it into one concrete model per cartesian-product combination of the axis
values before the DAG is built, so selectors, lineage, incremental state,
and the manifest all see ordinary models.

```yaml
models:
  - name: ticket_tfidf
    depends_on: [ref('raw_tickets')]
    for_each:
      min_df:    [1, 2, 5]
      ngram_range: [[1, 1], [1, 2]]
    ml:
      task: features
      mode: fit_transform
      provider: builtin.tfidf
      text_field: body
      artifact:
        path: target/artifacts/ticket_tfidf
      options:
        min_df:      ${matrix.min_df}
        ngram_range: ${matrix.ngram_range}
```

This produces six models named
`ticket_tfidf__min_df_1__ngram_range_1_1`,
`ticket_tfidf__min_df_1__ngram_range_1_2`, …,
`ticket_tfidf__min_df_5__ngram_range_1_2`.

**Placeholder syntax** — write `${matrix.<axis>}` anywhere in a string value
in the model config:

- An **exact-match** placeholder (`"${matrix.min_df}"`) substitutes the axis
  value type-preservingly: an integer axis value produces an integer, a list
  produces a list. Typed config fields such as `chunk_size` or `dimensions`
  work correctly.
- A placeholder **embedded** in a longer string
  (`"artifacts/${matrix.label}"`) is interpolated as a string.

**Naming** — variant names are `<base>__<axis>_<slug>__…`. Slugs are
identifier-safe (letters, digits, underscores; `.` and spaces become `_`).
Long values are truncated with an 8-character SHA-256 suffix.

**Selecting variants** — every variant is automatically tagged with the base
model name, so `--select tag:ticket_tfidf` (or `--select tag:ticket_tfidf+`)
runs all six variants and their downstream:

```bash
stel run --select 'tag:ticket_tfidf+'
stel run --select ticket_tfidf__min_df_1__ngram_range_1_2
```

**Limits and errors** — a template may expand to at most 256 variants.
Axis names must be valid identifiers. Empty axis lists and slug collisions
(two combinations that produce the same name) are rejected at project load
time with a clear error.

## Experimenting with variants

`for_each` is also the way to try a change without touching the model that
is serving. The pattern, worked on the chain where the cost lives:

```yaml
# models/document_chunks.yml -- the step under test
- name: document_chunks
  depends_on: [ref('document_registry')]
  for_each:
    chunk_size: [800, 1200]          # one axis: the question being asked
  chunk:
    strategy: recursive
    chunk_size: ${matrix.chunk_size}
  materialization: incremental
```

That expands to `document_chunks__chunk_size_800` and
`document_chunks__chunk_size_1200`, each with its own table and its own
incremental state, both tagged `document_chunks`. The models below it need a
variant to point at, so the embed and search models get the same axis and
reference their own variant:

```yaml
- name: chunk_embeddings
  for_each:
    chunk_size: [800, 1200]
  depends_on: ["ref('document_chunks__chunk_size_${matrix.chunk_size}')"]
  embed: { ... }

- name: chunk_search
  for_each:
    chunk_size: [800, 1200]
  depends_on: ["ref('chunk_embeddings__chunk_size_${matrix.chunk_size}')"]
  search:
    collection: document_chunks_${matrix.chunk_size}   # two collections, no cutover
    ...
```

Then:

```bash
stel plan --select 'tag:document_chunks+'   # the new variants are `new`; nothing existing re-keys
stel run  --select 'tag:document_chunks+'   # both branches build side by side
stel eval --compare 'tag:chunk_search'      # score every variant on one golden set, side by side
```

The selector deliberately stops at the step under test: the models above it
are the serving pipeline and already exist. On a fresh warehouse, or to pick
up a source change at the same time, `'+tag:document_chunks+'` builds them
too.

Three properties make this safe. The serving variant is untouched: a new
variant has no published state, so it is `new` in the plan and trips no
guard, and the original's state is not re-keyed. Nothing is shared: each
variant owns a table, a state scope, and a collection. And every variant
carries its own `code_version`, so a number can always be tied back to the
configuration that produced it.

**Eval is advisory, never a gate.** `retrieval_tests` are scored only by `stel eval`. `stel run` and `stel build` publish and activate a search index without consulting them, so a rebuilt index serves queries before its golden set has been run. When a publish changes the index of a model that declares `retrieval_tests`, the run says so under that model's row (`WARNING: search model 'X': the index was published and is serving, and its golden set has not been run against it. `stel eval --select X` scores it; ...`) and in `run_results.json` under `warnings`. A rerun that changed nothing, and a search model with no `retrieval_tests`, stay silent. The line names the model only: no test name, golden-set reference, prompt or credential. It never changes the exit code, and nothing holds activation back; a gate that keeps the previous generation serving until the golden set passes is deferred (ALE-1074) and would need its own decision record first.

**Which one is better.** `stel eval --compare` runs the ordinary per-model
evaluation for every selected variant and lines the results up against one
baseline: a column per model, a row per metric at each cutoff, each variant's
cell carrying its delta from the baseline, and then, per variant, the queries
whose score moved with the ranking on both sides, so a regression is
traceable to examples rather than to a number.

```
$ stel eval --compare 'release_search__chunk_size_1000 release_search__chunk_size_60'
quality: golden_set=search_golden (2 queries, granularity=document); baseline release_search__chunk_size_1000
metric        release_search__chunk_size_1000  release_search__chunk_size_60
-----------------------------------------------------------------------------
recall@1      1.000                            0.500 (-0.500) [-1.000, +0.000]
precision@1   1.000                            0.500 (-0.500) [-1.000, +0.000]
hit_rate@1    1.000                            0.500 (-0.500) [-1.000, +0.000]
mrr@1         1.000                            0.500 (-0.500) [-1.000, +0.000]
ndcg@1        1.000                            0.500 (-0.500) [-1.000, +0.000]
status        pass                             fail
p50 ms        219.8                            187.8
p95 ms        238.5                            213.5
  release_search__chunk_size_60: 1 query(ies) moved
    q_labor: hit_rate@1 -1.000, mrr@1 -1.000, ndcg@1 -1.000, precision@1 -1.000, recall@1 -1.000
      ranked [2c03cf70873f77779d678a51e095a4be] -> [a8ef16df98f67c48d4175fe5b0ddad96]

1 variant(s) compared against release_search__chunk_size_1000 on 1 test(s): fail
Wrote target/retrieval_compare.json
```

The interval is a paired percentile bootstrap over per-query metric deltas
(variant minus baseline), resampled by query ID. It defaults to 1,000 draws,
95% confidence, and seed 0; pass `--bootstrap-seed N` to choose and record a
different seed. The first-named model is the baseline; with a tag or graph selector the
models sort by name, so pass `--baseline` to choose. Every compared model
must carry the same tests on the same golden set, at the same cutoffs and
granularity, or the comparison is refused naming both models before a query
runs. The exit code is the plain form's: 1 if any side's status is `fail`.
`p50 ms` and `p95 ms` are each side's per-query latency: the wall clock of the
requests a query took, query embedding included, less compiling the project,
opening the store and connecting to the warehouse, which a running server pays
once. A `mode` row appears when the sides ran different query modes.
`--json` prints `target/retrieval_compare.json` (artifact version 3), which
carries the bootstrap settings, each variant's metric/cutoff confidence
intervals, each side's `code_version` and `latency_ms`, and query ids with the ids each side ranked, and
never chunk text or anything from a profile; the per-model
`retrieval_eval.json` is written alongside. A side can also be a
[segmented search group](#score-a-group-and-compare-it-with-one-index).

**Did this edit make search worse.** The thresholds on a `retrieval_tests` entry
are absolute floors, so a rebuild that takes recall@10 from 0.94 to 0.81 still
passes a loose one. `stel eval --against PATH` compares the run with an earlier
`retrieval_eval.json`: per test and metric@k the prior and current value, the
delta, the same paired-bootstrap interval `--compare` reports, and the queries
that moved with the ranking on both sides.

```
stel eval                                           # the run you accept
cp target/retrieval_eval.json eval_baseline.json    # keep it outside target/
# ...change chunk.size, the embedding model or the index type, rebuild...
stel eval --against eval_baseline.json --tolerance 0.02
```

`--tolerance FALL` is an absolute amount: the run exits 1 when any metric@k is
lower than the recorded run by more than `FALL` (`0` fails on any fall), and
marks those rows `REGRESSED`. Without it the comparison only reports and the
exit code is the plain form's. A metric that rose never fails. The flag is on
the command, not on `retrieval_tests`, so the same golden set can be held to a
strict tolerance in CI and a loose one by hand.

The comparison is refused, with nothing written, when it would measure two
things: the golden set's content hash differs (a label, query or filter
changed), the `query_id` sets differ, or `granularity` or the metrics and
cutoffs (`at`) differ. Record a new baseline with a plain `stel eval` after
such a change. Every test evaluated now must exist in the recorded file; a
recorded test you did not select (`--select`) is ignored. The file is read
before the run, because `target/retrieval_eval.json` is overwritten each time:
pointing `--against` at it compares with the previous run, which a failing run
then replaces, so copy an accepted run elsewhere for a lasting baseline.
`--against` does not combine with `--compare`, and it reads only artifacts of
version 2 or later. With `--against`, `retrieval_eval.json` (version 4) gains
an `against` block (tolerance, whether anything regressed, bootstrap settings,
and per test the deltas, intervals, regressions and moved query ids with their
rankings); runs without it are unchanged.

One thing to know about the golden set: its `relevant_ids` name records by
the index's `id_field`, and chunk ids are content-hashed, so two chunk sizes
of one corpus share no ids. A test that judges a chunking change labels
documents instead, with `granularity: document` on the retrieval test: hits
collapse to their `document_id_field` in rank order, at the rank of their
best chunk, and the golden set's ids are document ids. Variants that keep
the record ids (embedding model, index type, search mode, `refine_factor`,
`nprobes`) compare fine at the default `granularity: record`.

**Context assembly experiments.** The experimental Python library can compare
relevance/document order, exact-offset overlap removal and bounded neighbors
on frozen governed evidence under one complete prompt token budget. It is
separate from `stel eval` and does not change MCP serving. See the runnable
[offline example](../examples/context_assembly/README.md) and
[experiment/review contract](architecture/context-assembly.md). Missing answer
reviews remain null; synthetic packing results do not establish a model-quality
winner or select a production policy.

**Summary page experiments.** The experimental library can build one
source-linked extractive page per document version, inside one authorization
scope, and compare passages against pages plus passages under one token
budget. There is no `page:` model type and MCP serving is unchanged; the
recorded decision is to defer. See the runnable
[offline example](../examples/summary_pages/README.md),
[contract](architecture/summary-pages.md) and
[ADR 0067](adr/0067-summary-pages-are-an-offline-experiment-and-adoption-is-deferred.md).

**When the experiment ends.** Keep the winner by dropping the axis and
writing its value into the base model. That is a `code_version` change, so
run `stel plan` first: the base model's own state is stale and reprocesses,
and everything below it cascades; on a paid kind the guard will ask. The
losers are now unreferenced, and stel does not delete what a project no longer
names:

```
$ stel ls --orphans     # the invoice example, after deleting monthly_totals.yml and renaming raw_invoices
name                            kind               rows  detail
---------------------------------------------------------------
monthly_totals                  table                 4
raw_invoices                    table                 5
raw_invoices                    state_scope           5  stage=materialization code_versions=1 last_run_at=2026-09-07T12:12:23

2 table(s) and 1 state scope(s) in schema stel are claimed by no model in this project. Nothing was removed; drop what you no longer need explicitly.
```

lists every table in the target schema and every `stel_state` scope that no
model in the project claims, with row counts, so the leftovers are noticed
rather than discovered in a storage bill. It is read-only and connects to the
warehouse the way a run does; `--output json` is the machine form. Dropping
them is a separate, explicit act.

The same listing catches the other two ways state gets stranded: a renamed
model (its old table and scope stay behind, and the new name starts from
nothing, which is why `stel plan` reports it as `new`), and a model file
deleted from the project. A shared schema shows anything else living in it
too, which is what "unclaimed" means; the report names the schema it looked
in.

**A target per experiment** is the other shape, for a change that must
re-key the serving model itself (a new embedding model, a different
`id_field`): point a second profile target at its own dataset and store,
`stel run --target experiment`, and compare across targets. It costs a full
build; it never touches production state.

### Selecting a variant by quality, cost and latency

`stel.variant_selection` turns a variant experiment into a reviewable
recommendation. It is a Python API over evidence you supply, not a command: it
makes no provider call, reads no document, and writes only its artifact, so a
live experiment stays an explicit, budgeted act you run yourself.

1. Run each candidate (a model choice x an extraction strategy) over the same
   development documents under a run budget (`max_cost_usd`), and score it with
   your reviewed judgments. Build one `Candidate` each: per-document
   `found`/`emitted`/`gold` counts, the identities of its model, provider
   implementation, prompt, schema and config, the corpus and judgment versions,
   the pricing assumption, and a `Measurement` for each of the cold build, the
   warm cached rebuild and the changed-document rebuild. A measurement's cost
   includes billed failures and retries (counted separately) and is `measured`,
   `estimated` or `unknown`, never silently zero.
2. `compare_development` reports each candidate's precision and recall with
   document-level bootstrap intervals, the observed Pareto frontier over
   precision, recall, cold cost and elapsed time, and which candidates clear
   the quality floors on their **lower** bound. It selects the cheapest of
   those; equal cost is broken by higher precision, then higher recall, then
   shorter cold elapsed time, then the name, so the selection is always a
   frontier member. Frontier members whose intervals overlap are listed as `tied`: the
   frontier describes the sample and is not evidence that one is better.
3. `validate_holdout` scores only that frozen selection on sources absent from
   development. It never picks a replacement; a failure is reported as failed.
4. `recommend` returns `adopt` only for a feasible selection that passed the
   holdout on at least `min_documents` documents; otherwise `defer` with the
   reasons. An adopt carries a unified diff between the current and selected
   config for a person to review. Nothing applies it, and configs naming
   credentials or credential variables are refused.

`variant_selection.json` (artifact version 1, written under the target path)
records the identities, counts, usage, money and its basis, the experiment's
spend against its budget, the frontier, ties, holdout and recommendation. Hold
the holdout back until the selection is frozen: the module cannot tell whether
you looked at it first.

## Profiles

Warehouse and LLM config live in `profiles.yml`, *not* in `stel_project.yml`.
Project YAML says `profile: my_project`; profile says where to write and which
LLM to call. Swap `--target prod` to switch environments.

```yaml
# profiles.yml — sits next to stel_project.yml, or in ~/.stel/profiles.yml
my_project:
  target: dev
  outputs:
    dev:
      warehouse:
        type: duckdb
        path: ./target/stel.duckdb
        schema: my_project
      source_paths:
        filings: ./data/dev/filings
      llm:
        provider: anthropic
        model: claude-haiku-4-5
        api_key_env: ANTHROPIC_API_KEY
        cache_path: ./target/llm_cache.duckdb
        pricing:                       # optional — enables estimated_cost_usd
          input_usd_per_mtok: 1.00     # in run summaries + run_results.json.
          output_usd_per_mtok: 5.00    # USD per million tokens; you own these
          cache_read_usd_per_mtok: 0.10   # numbers, stel ships no price table.
    prod:
      warehouse:
        type: duckdb
        path: "{{ env_var('STEL_PROD_DB', '/data/prod/stel.duckdb') }}"
        schema: my_project_prod
      source_paths:
        filings: "{{ env_var('STEL_FILINGS_ROOT', '/data/prod/filings') }}"
      llm:
        model: claude-sonnet-4-6
        cache_path: /data/prod/llm_cache.duckdb
```

Lookup order: `--profiles-dir` flag → `$STEL_PROFILES_DIR` →
`<project>/profiles.yml` → `~/.stel/profiles.yml`.

An `env_var('NAME', 'default')` applies its default when the variable is unset
**or set to an empty string**. This diverges from dbt, which returns the empty
string, and it is deliberate: `docker compose` forwards an unset variable as
`${NAME:-}`, so a container sees `""` and the default never applies. That
rendered a store path of `gs:///lancedb` and failed validation with nothing
pointing at the empty variable (issue #511). `env_var('NAME')` with no default
still returns an empty value verbatim, so a deliberately-empty variable keeps
working and only a genuinely unset one is an error.

Set `api_key_env` to the name of the credential variable itself, as above; do
not wrap it in `env_var()`. stel deliberately rejects secret-value
interpolation in this field so validation errors and resolved configuration
cannot contain the key.

A target may also name one group MCP server to read beside its own context,
under `mcp-upstream` (`url`, `token_env`, `timeout_seconds`), which only a stdio
`stel mcp serve` uses: its catalog lists both sides, and one search can cover
both. `stel search` stays local. `token_env` follows the same rule as `api_key_env`. See
[One server that reads the group too](mcp.md#one-server-that-reads-the-group-too).

### A personal project keeps its data local

`personal: true` in `stel_project.yml` declares that the project's data stays
on this machine. The `personal` template sets it.

```yaml
# stel_project.yml
name: mine
profile: mine
personal: true
```

With it set, every command that resolves the profile refuses the target, with
a configuration error (exit 2), when:

- its warehouse is not a local DuckDB file: a MotherDuck `md:` path, BigQuery,
  Snowflake or any other adapter; or
- any retrieval store on the target, not only `default`, is not local: a
  LanceDB `path` on an object store (`s3://`, `gs://`, ...), or a LanceDB
  `mirror` on one, since a mirror copies every served generation. A store type
  that does not declare itself local is refused too.

The check runs when the profile is resolved, before sources are read,
credentials are looked up, or a warehouse or store is opened, so nothing is
written to the shared target. The message names `personal: true`, the profile
and target, and the adapter or store type; it never prints a path or a
credential. The inline `duckdb:` block of a project with no `profile:` is
checked the same way.

The setting lives in project YAML rather than in the profile because it
describes the project's data, while the profile is the per-target file that
gets repointed; a guard kept there is lost in the same edit that adds a shared
target (ADR-0085). It governs storage only: an LLM or embedding provider the
profile names still receives text, and a local file on a synced or network
folder is outside what stel can see. To share the project, remove the line.

### Bounding DuckDB's memory

DuckDB sizes its buffer pool from **host** RAM — about 80% of it. Inside a
container that is the wrong number in the dangerous direction: the cgroup
ceiling is invisible to DuckDB, so it will grow past the limit the kernel
actually kills the process at, and a read that is bounded on stel's side still
gets OOM-killed.

stel therefore detects a container ceiling and hands DuckDB 75% of it, leaving
the remainder for the Python process — the frames, provider buffers, and flush
window, all of which are bounded by design. Detection is advisory: it only
supplies a limit where DuckDB would otherwise size itself from the host, never
raises one, and does nothing at all outside a container, so a workstation run
is unaffected.

Override it per target when you know better:

```yaml
warehouse:
  type: duckdb
  path: ./target/stel.duckdb
  memory_limit: 4GB           # a DuckDB size string; wins over detection
  temp_directory: /var/tmp/stel   # where a bounded DuckDB spills
```

`memory_limit: none` opts out of both the setting and the detection, restoring
DuckDB's own host-sized default. A malformed size is rejected when the profile
is validated rather than from inside the driver partway through a run.

Set `temp_directory` when the default — a directory beside the database file —
is on a volume too small to spill into. A bounded DuckDB spills rather than
failing, so it needs somewhere to go.

### Provider plugins and provider options

Separately packaged inference/embedding providers install as normal Python
distributions and are discovered through versioned entry-point groups
(`stel.inference_providers.v3` / `stel.embedding_providers.v3`) — no
wrapper import needed. Discovery is deterministic and fails closed before any
source or provider I/O: duplicate or built-in-shadowing names, broken plugins,
and name mismatches are configuration errors, and a plugin built against a
different provider contract version is reported as incompatible rather than
"not found". `stel providers list` shows every provider with its
distribution and implementation identity.

A provider may publish a strict options model; operators configure it under
`llm.provider_options:` or `embedding.provider_options:` in the profile
(opaque to core, validated by the selected provider, rejected in model YAML).
Every provider option field is
classified: `credential` fields are protected references that never enter
artifacts or fingerprints, `semantic` fields join the response-cache key and
model identity, `execution` fields never invalidate state, and
`artifact-safe` fields may appear in manifest descriptors. See
[docs/architecture/provider-abstraction.md](architecture/provider-abstraction.md).

## MotherDuck

MotherDuck is the managed deployment of DuckDB — the same `type: duckdb`
adapter and the same capability contract, reached over the network instead of a
local file. Point `path:` at a `md:` database and supply the service token:

```yaml
      warehouse:
        type: duckdb
        path: md:economic_data            # or "md:" (quoted) for the account default
        token: "{{ env_var('MOTHERDUCK_TOKEN') }}"
        schema: analytics
```

- `path` forms: `"md:"` (account-default database — quote it, or YAML reads the
  bare trailing colon as mapping syntax) or `md:<database>`. Credential-bearing
  query parameters (`?motherduck_token=…`) are rejected; the token belongs only
  in the protected `token:` field.
- `token` must be an exact `{{ env_var('NAME') }}` reference — literal tokens
  are rejected. It is never written to `manifest.json`, `run_results.json`,
  logs, or generated dbt sources, and is revealed only at connection. If you
  omit it, DuckDB reads its own `motherduck_token` environment variable.
- `token` is only valid on a `md:` path; a local DuckDB file needs none.
- A connection MotherDuck refuses stops the command with
  `code=motherduck_connect_failed` and what to check: that the token is set and
  valid, that the database in `path` exists in that account, and that the
  machine can reach MotherDuck. DuckDB's own message is not shown, because it
  can carry the database name, account detail or authentication text.

Because MotherDuck runs the DuckDB engine, the full capability set
(transactions, atomic replace, incremental merge, paged state, SQL models,
bounded snapshots) is advertised unchanged. Behavior against the live service is
exercised by a credential-gated integration test (`MOTHERDUCK_TOKEN`); the
default suite covers it with deterministic unit tests.

**One writer at a time.** A MotherDuck database has no file to lock, and stel
holds no writer claim on it, so nothing keeps two overlapping `stel run`,
`stel build` or `stel adopt` processes apart: both read state at the start, both
process the same documents (provider calls are paid twice), and their publishes
interleave. Each publish is transactional, so no table is half-written, and
MotherDuck refuses one of two runs that publish the same rows at the same moment.
It does not refuse runs that overlap otherwise. Two results were seen on
MotherDuck on 2026-12-30:

- A slower run overwrites newer rows, or a `--full-refresh` drops a row that the
  other run added. The next run repairs both.
- **A model keeps old rows, and later runs skip it as unchanged.** This happens
  when the slower run publishes a model just before the other run records that
  model as up to date. It stays wrong until its parent changes again or you
  rebuild it with `stel run --select <model> --full-refresh`.

Serialize writers yourself, for example with one CI concurrency
group per database. Queries and `stel serve` are not writers. `stel writer-claim`
is BigQuery only and says so on an `md:` target. The decision and the claim
design that was set aside are in ADR-0074.

## BigQuery

Install the extra, then point a target at a GCP project. Non-secret profile
fields mirror dbt-bigquery. Authentication supports ADC (`method: oauth`, the
default), a literal or environment-backed `keyfile:` (service account), an
environment-backed `keyfile_json:`, or environment-backed `token` /
`refresh_token` / `client_secret` fields (`oauth-secrets`), plus
`impersonate_service_account`, `scopes`, `execution_project`,
`quota_project`, `priority`, `maximum_bytes_billed`, and the
`job_retries` / `job_retry_deadline_seconds` /
`job_creation_timeout_seconds` / `job_execution_timeout_seconds` knobs.
`method:` may be omitted — it's inferred from which credential fields are
set. (dbt's `dataproc_*` fields don't apply: stel transforms run
in-process, not on Dataproc.)

For gcloud user ADC, stel preserves the scopes granted by
`gcloud auth application-default login`; it does not replace them with the
profile's dbt-compatible default list. Credential types that require scoping,
including service-account and external-account ADC, still receive the
configured `scopes`. This matches Google Auth's normal discovery behavior
while retaining stel's no-subprocess ADC loading on Windows.

```
pip install 'stel[bigquery]'
```

The extra includes both the BigQuery query client and the BigQuery Storage
Read client. The Storage API is enabled with the BigQuery API, but the runtime
principal needs roles/bigquery.readSessionUser (or equivalent
bigquery.readsessions permissions) on the query execution project
(execution_project when set, otherwise project), plus its existing table
access on the data project. Bounded snapshot payloads use that API so wide
vectors and document text do not pass through the REST result endpoint.

### Compressing the read (issue #454)

Read sessions transfer uncompressed by default. On a wide corpus that is real
volume: a 768-float vector plus full chunk text is roughly 6KB a row, so a
3.6M-row read moves about 21GB. `storage_read_compression` compresses the
Arrow buffers on the wire:

```yaml
      warehouse:
        type: bigquery
        project: my-gcp-project
        storage_read_compression: zstd   # none (default), lz4, or zstd
```

**Measure before setting it.** Compression trades wire bytes for client CPU,
so a read already dominated by decode gets *slower* under it. The run metrics
answer this directly: compare `seconds_read_transfer` against
`seconds_read_decode` on a real read (see Artifacts below). Transfer-dominated
reads have headroom to trade; decode-dominated reads do not. Which one you are
depends on the network between the client and BigQuery and on the client's CPU
headroom, neither of which stel can know, which is why there is no inferred
default.

A worked example, so the numbers above have something to sit against. Reading
120,000 rows of a 768-float-vector-plus-chunk-text relation from BigQuery US to
a developer machine, three runs per codec, seconds:

| codec | wall | transfer | decode |
|---|---:|---:|---:|
| `none` | 20.7 | 13.2 | 1.0 |
| `lz4` | 14.4 | 8.0 | 1.5 |
| `zstd` | 15.0 | 7.3 | 2.5 |

Transfer runs about **13x** decode uncompressed, so this read has room to
trade and either codec takes roughly 30% off the wall clock. Which codec is
not decidable from these numbers: the wall-clock gap between them is inside
run-to-run variance, and `lz4` won two of three runs. The structural
difference is what to reason from — `zstd` consistently moves fewer bytes
(7.3s against 8.0s) and consistently costs more CPU to unpack (2.5s against
1.5s), so it pulls ahead as the network gets slower and falls behind as it
gets faster. A client colocated with the data is a different regime again, and
may not be transfer-bound at all.

`zstd` is Google's own recommendation and compresses harder; `lz4` trades
ratio for throughput and is the better pick when the client is closer to
CPU-bound. Both are decoded by pyarrow transparently.

This is Arrow-native buffer compression rather than the API's separate
`response_compression_codec`, which compresses the whole response envelope and
offers LZ4 only. stel exposes one mechanism deliberately: the service rejects a
session that asks for both.

```yaml
my_project:
  target: prod
  outputs:
    prod:
      warehouse:
        type: bigquery
        project: my-gcp-project
        dataset: stel                  # `schema:` works too
        location: US                   # optional
        # Omit auth fields for ADC, or choose exactly one auth family:
        # keyfile: ./secrets/service-account.json
        # keyfile: "{{ env_var('STEL_BQ_KEYFILE') }}"
        # keyfile_json: "{{ env_var('STEL_BQ_SERVICE_ACCOUNT_JSON') }}"
        # token: "{{ env_var('STEL_BQ_ACCESS_TOKEN') }}"
```

Secret-bearing BigQuery fields accept only an exact, quoted
`{{ env_var('NAME') }}` reference with no default or surrounding text. The
reference is preserved without reading the environment—even on an inactive
target—and is resolved only while constructing Google credentials. The value
of `keyfile_json` may still be JSON or base64-encoded JSON; the serialized value
belongs in the environment variable, never inline in YAML. Refresh-token auth
requires all of `refresh_token`, `client_id`, `client_secret`, and `token_uri`;
an access token may be supplied alone or with that complete refresh set.
Credential fields from different auth methods cannot be combined, and
`token_uri` must be an absolute URL without URL user-info.

Migration is intentionally narrow: existing exact `env_var()` references keep
working. Move inline `keyfile_json` mappings/JSON/base64 and literal OAuth
secrets into environment variables, then replace the YAML value with one exact
reference. Replace mixed interpolation such as
`Bearer {{ env_var('TOKEN') }}` and credential defaults with an environment
variable containing the complete value. Literal `keyfile` paths remain valid.
`keyfile` is a path unless it is an exact `{{ env_var('NAME') }}`, which
names a variable holding the path; a bare word such as `keyfile: sa` is the
file `sa` in the project directory, never a variable named `sa`.

Materialized tables, `--store-failures` tables, and incremental state all
live in the configured dataset — no DuckDB involved. `stel clean` does not
drop or mutate the BigQuery dataset; it only removes known local target
artifacts. `emit-dbt-sources` emits `database: <project>` / `schema: <dataset>`
so a dbt-bigquery project can consume the tables directly.

### Writing a model or log to another dataset

A target can place a model, the run log or the MCP query log in a dataset other
than its own, so it can carry its own grants (issue #941, ADR-0078). The key
is `relation_datasets` on BigQuery and `relation_schemas` on DuckDB and
MotherDuck (BigQuery accepts both). It is per target, so dev and prod can name
different datasets:

```yaml
economics:
  target: prod
  outputs:
    prod:
      warehouse:
        type: bigquery
        project: my-project
        dataset: economics_documents
        relation_datasets:            # relation name -> dataset
          session_context_chunks: economics_sessions
          stel_mcp_query_log: economics_sessions
      mcp_query_log:
        enabled: true
```

- A name is a model, or this target's `run_log` or `mcp_query_log` relation.
  An unknown name, a search model (it publishes to a retrieval store) or an
  adapter that cannot place (Snowflake) is refused before anything runs.
- `ref()`, incremental runs, tests, logs and serving follow the placement. So
  do the relation's staging tables, `--store-failures` tables and
  `<model>__<suffix>` side tables. A model named `<placed>__something` must be
  placed too.
- A model is **not** placed because its parent is: a downstream model that
  copies a placed model's text needs its own entry.
- stel's state and ledger tables, which hold keys and hashes, stay in the
  target's dataset.
- **Create the BigQuery dataset first, in the target dataset's location, with
  the grants you intend.** stel never creates a placed dataset, because a new
  one inherits the project's grants. DuckDB and MotherDuck schemas are created.
- The writer claim covers only the target's dataset: do not let two targets
  with different datasets place relations in the same one.
- **Moving a relation moves no data.** To keep it, copy the table into the new
  dataset before the next run. Otherwise the model is rebuilt there, paid
  provider calls included: `stel plan` reports it `rebuild`, and a paid model
  under `on_code_change: fail` needs `--accept-reprocess`. Either way, drop the
  old table yourself.

### Partitioning & clustering (`warehouse_options`)

Models may declare adapter-specific physical layout under
`warehouse_options:` (issue #91), mirroring dbt-bigquery's `partition_by` /
`cluster_by` resource configs:

```yaml
- name: filings_chunks
  materialization: incremental
  warehouse_options:
    partition_by:
      field: filing_date        # omit for ingestion-time partitioning
      data_type: date           # timestamp | date (default) | datetime | int64
      granularity: day          # hour | day (default) | month | year
      # int64 instead takes: range: {start: 0, end: 100, interval: 10}
    cluster_by: [cik, form_type] # up to 4 columns; a single string works too
    require_partition_filter: true
    partition_expiration_days: 365
    hours_to_expiration: 72      # whole-table TTL
    labels: {team: econ, env: prod}   # table labels + job labels
    kms_key_name: projects/p/locations/us/keyRings/r/cryptoKeys/k
    incremental_strategy: merge  # or insert_overwrite (see below)
```

The block is validated by the *active* adapter: BigQuery rejects unknown or
malformed keys at run time, while adapters with no layout knobs (DuckDB
today) ignore it entirely — so one project can run DuckDB in dev and
BigQuery in prod. Layout applies when the table is created or fully
rebuilt (`full` models rebuild every run); an existing incremental table
keeps its layout, so adding or changing `partition_by` on an incremental
model needs one `--full-refresh`. Rebuilds are staged and swapped: the
replacement table is built and validated first, so a bad layout
declaration fails the run without touching the last good table.
`warehouse_options` never changes `code_version` — declaring it does not
reprocess documents. `labels` are applied to the table and to the load /
query jobs the run issues for that model (for cost attribution).

**`incremental_strategy: insert_overwrite`** replaces every partition
present in the incoming batch instead of merging by `document_id` —
dbt-bigquery semantics, with partition pruning instead of a full-table
key scan. Two contracts come with it: documents sharing a partition must
always re-extract together (unchanged documents in a touched partition
are dropped, because incremental batches contain only changed documents),
and one run's changed documents must fit in a single flush
(`flush_every`, default 5000) so a partition is never split across
flushes. Time partitioning with a `field` is required. When in doubt,
stay on `merge` — it is always correct.

### Incremental change detection (`update_when_changed`)

By default an incremental merge rewrites every column of a matched row,
including large payload columns, even when the row is byte-identical to
what is already stored. Declare a change-detection fingerprint to skip
those no-op rewrites (issue #281):

```yaml
  materialization: incremental
  update_when_changed: [content_hash, code_version]
```

A matched row is updated only when at least one listed column differs
(NULL-safe) between the batch and the target; unchanged rows are left in
place, so re-publishing them does not rewrite payload columns — on
BigQuery that is far fewer bytes billed for the `MERGE`. New rows still
insert and changed rows still update. The listed columns must exist in
both the batch and the target; `content_hash` and `code_version` are the
natural fingerprint for extraction models. Leaving it unset keeps the
always-overwrite behavior. It is a publication optimization, so it does
not change `code_version` — enabling it never reprocesses documents.

### Reducing the incremental MERGE scan (clustering)

`update_when_changed` bounds how much a MERGE *writes*; clustering the target on
the incremental/merge key can reduce how much it *reads*. Each incremental
publication issues a `MERGE` joining the target to a staging table on the key;
against a large target that join can scan a lot of data. Clustering the target
on the merge key gives BigQuery's optimizer the option to prune that scan to the
blocks holding the batch's keys (issue #294). Declare it in `warehouse_options`,
listing the model's key first:

```yaml
  materialization: incremental          # keyed on document_id (chunk_id, …)
  warehouse_options:
    cluster_by: [document_id]           # merge key first
  update_when_changed: [content_hash, code_version]
```

Notes and boundaries:

- **Clustering on the key helps the read; it is not a guaranteed bound.** For
  the key itself stel emits a column-to-column join (`ON target.key =
  source.key`), not a static `WHERE key IN (…)` predicate, so pruning on it is
  an optimizer decision, not a guarantee — a small batch can still scan more
  than its keys. Treat clustering on the key as a likely optimization and
  confirm the win with the bytes-processed telemetry below rather than
  assuming it. `update_when_changed` (the write side) composes with it. The
  *other* layout columns are a different matter: see the next section, which
  adds constant predicates on them.
- **A layout change needs a rebuild.** Like all `warehouse_options`, `cluster_by`
  applies when the table is created; an existing table keeps its physical layout
  until `--full-refresh` rebuilds it. Adding or changing `cluster_by` on a table
  that already exists is silently inert on the incremental path until you
  `--full-refresh` (which routes through the full-materialization path and
  recreates the table with the new clustering).
- **A layout change is not a format change.** Re-clustering never trips the #289
  storage-format fail-fast — that guard fires only on an Iceberg-vs-standard
  mismatch, not on a partition/cluster change.
- **`cluster_by` is a general layout knob.** stel does not force it to include
  the merge key; cluster for your query patterns as well. Pruning of the MERGE
  scan is only possible when the key is among the clustering columns (BigQuery
  prunes left-to-right, so list the key first).
- **Run count and overlap stay project responsibilities.** For **extraction**
  models, `flush_every` (default 5000) splits a run into flush-sized batches and
  `publish_every` (default 1, issue #293) coalesces that many flushes per `MERGE`,
  so together they govern how many MERGEs an extraction run issues. Other model
  kinds use their own checkpoint cadence and do not read `publish_every`. Neither
  clustering nor
  `update_when_changed` coordinates overlapping orchestrator runs against the
  same target. The publication telemetry from issue #292 (`-v` /
  `STEL_VERBOSE`) surfaces each MERGE's job id and bytes processed so you can
  measure all of this against real cost.

### Pruning the MERGE and the reuse read to the batch (partitioning and clustering)

A MERGE joined only on the key reads every partition and every block of the
target that *might* hold one of the batch's keys — on a table partitioned by
date and clustered by attributes the key says nothing about, that is most of
the table. astrolabe's 3.67M-row, 28.5 GiB embeddings table (partitioned by
filing month, clustered by `symbol, form_type`, keyed on a hash) billed
4.45 GiB per flush and 4 TiB over one backfill that way, and the embed resume's
keyed read of the same table billed 21 GiB per lookup, almost all of it the
vector column (issue #664).

So when a model declares `partition_by` with a `field` and/or `cluster_by`,
the incremental publish and the embed reuse read also carry **the batch's own
values on those columns**, which is the form BigQuery prunes on:

- the partition column as a closed range — the batch's `MIN` and `MAX`;
- each clustering column as a value list — the batch's distinct values.

The key is never repeated this way; it is already the join. A layout column is
left out of a given batch's predicate when the batch does not carry it, when
any batch row has it NULL (NULL matches no range and no list), or, for a
clustering column, when the batch holds more than 1,000 distinct values (a
per-row id clustered beside the key would make the list the size of the batch
and skip nothing). Left out means that column prunes nothing for that batch;
the publish is otherwise unchanged.

**The MERGE proves the pruning safe first.** A target row whose key is in the
batch but whose layout values are *not* — a filing re-dated into another
month, say — would be unmatched by the pruned join and inserted a second time.
dbt leaves that hazard to the operator (`incremental_predicates`). stel's
publish is one script: it reads the batch's values from the staging table into
script variables, asks whether any matched target row falls outside them (one
join over the key and layout columns only, a narrow projection), and runs the
pruned MERGE when none does and the unpruned MERGE when one does. Either way
every key ends with one row. The guard is itself a read of the key and layout
columns across the whole target, so on a table whose MERGE was already cheap it
is the visible cost: a few hundred MiB on the SEC table against the 4.45 GiB it
replaces.

**Unfiltered reuse reads are scoped to the target rows they fetch.** The embed resume
resolves each window's text to target rows in memory, then fetches those rows
by id. Its layout predicates come from *those rows'* values, read once in the
same key pass as the ids, not from the window's: reuse is keyed by text, so a
hit is often another row under other layout values (a re-keyed corpus, the
same boilerplate under another symbol), and predicates built from the window
would prune away exactly the rows reuse exists to find. Built from the fetched
rows they cannot exclude one, so no guard is needed. A layout column the
target does not have (declared after the table was built) is dropped from the
lookup rather than failing it. A `DATETIME` layout column is bound as
`DATETIME`, not as the `TIMESTAMP` a Python `datetime` otherwise binds as.

**With `--read-filter`, warehouse reuse stays inside the slice.** The target
key scan uses the same filters. Each vector read also uses the current
window's partition range and distinct clustering values wherever the window
can supply those bounds. A matching vector outside those bounds can trigger
a provider call if the local response cache has no copy. An older target
missing a filter column cannot serve scoped warehouse reuse.

**An `embed:` model reads its upstream in layout order** (issue #749). The
batch's own values prune only as far as the batch is *local* in them, and an
upstream read in whatever order the warehouse returns it spans the whole corpus:
on astrolabe's table a 128-row window covered nearly every month and dozens of
symbols, the range and the list were true of almost every block, and each window
billed about 46 GiB before the provider was called. So when the target declares a
layout, embed reads the upstream sorted by the partition column, then each
clustering column, then the id (ascending, NULLs first), and a window becomes a
few symbols in a few months. Only layout columns the upstream carries are used,
and a target with no layout reads as before.

- **The id ends the order**, so ties break the same way on every read and a
  resumed run cuts the windows the failed run had left from the rows still to
  do. This holds on BigQuery because a one-stream Storage Read session returns a
  sorted query result in the order it was written; the Storage Read API does not
  promise that, and a credential-gated test (`STEL_BQ_TEST_PROJECT`) checks it
  against the real service. If it ever failed, windows would lose their locality
  and the run would cost what it did before, with the same rows published.
- **It costs a sort.** On BigQuery the ordered read is a query that sorts the
  upstream, billed on the columns it reads, and on DuckDB the table is sorted
  once to stream and once to validate the snapshot. Embed's upstream read was
  already a `SELECT *` query on BigQuery, so the bytes read do not change.
- **A warehouse that refuses the sort does not end the run.** A result this wide
  and this large can fail to sort (BigQuery's "resources exceeded"). Ordering
  only buys pruning, so embed logs a warning and reads the upstream unordered:
  every window is still correct, the publish prunes less, and the bill for that
  run is the pre-#749 one. Only a failure to *open* the ordered read falls back;
  one that breaks while streaming ends the run.
- **It needs the `ordered_tabular_reads` adapter capability**, which DuckDB and
  BigQuery have. An adapter without it reads unordered. `transform:` merges are
  not covered: they share the pruned MERGE, not this read.

Both apply to the *declared* layout. An incremental target keeps its physical
layout until `--full-refresh`, so a predicate on a column the table is not
actually partitioned or clustered on skips nothing, and excludes nothing
either. Confirm the saving the same way as clustering: the bytes-processed
telemetry per publication (`-v`), and `INFORMATION_SCHEMA.JOBS` for the run.
The SQL-model MERGE (`transform:` models with `materialization: incremental`)
takes the same path, answering the NULL and cardinality questions with one
aggregate over its staging table first.

**BigLake managed Apache Iceberg tables** (issue #163) — set
`table_format: iceberg` to store a model as Iceberg in Cloud Storage, queryable
through BigQuery and external Iceberg readers:

```yaml
  warehouse_options:
    table_format: iceberg
    connection: my-project.us.my-biglake-conn   # Cloud Resource connection, or DEFAULT
    storage_uri: gs://my-bucket/filings_chunks   # gs:// location for the table data
    partition_by: {field: filing_date}           # time partitioning only
    cluster_by: [cik]
```

Set a BigQuery storage policy once per profile target with
`warehouse_defaults` inside its `warehouse:` block (issue #284). Defaults can
carry any BigQuery warehouse option except `storage_uri`; model-level top-level
keys override them:

```yaml
# profiles.yml
economic_data:
  target: prod
  outputs:
    prod:
      warehouse:
        type: bigquery
        project: my-project
        dataset: economics_marts
        warehouse_defaults:
          table_format: iceberg
          connection: "{{ env_var('BQ_CONNECTION') }}"
          external_volume: "gs://{{ env_var('ICEBERG_BUCKET') }}/stel"
          labels: {managed_by: stel}
```

For Iceberg defaults, stel derives each model's location as
`{external_volume}/{target}/{dataset}/{model}`. That keeps dev/staging/prod and
every model on distinct prefixes without templating model YAML. A literal
`storage_uri` is rejected in `warehouse_defaults` because it would send every
model to one location; a model may still declare its own `storage_uri`, which
overrides the derived path. To opt one model out completely (for example, a
plain native scratch table), start its options from an empty policy:

```yaml
warehouse_options:
  inherit: false
```

An opted-out model can add its own options below `inherit`. Merging is shallow:
each top-level model option replaces the corresponding target default. Effective
options are validated before source discovery, credential resolution, or any
warehouse mutation. Targets without `warehouse_defaults` retain the existing
behavior.

Iceberg targets are created with explicit column DDL derived from the model's
output schema (`List` columns — including embedding vectors — become
`ARRAY<T>`); `connection` and `storage_uri` are required. Because BigQuery
Iceberg tables support neither `CREATE OR REPLACE` nor a truncating load, a
`full` model is replaced by drop → create → append and is therefore **not
atomic** (a failed run leaves the table empty and the next run repopulates it);
this path is gated by the adapter's `iceberg_table_format` capability rather than
`atomic_full_replace`. `incremental` models `MERGE`/`insert_overwrite` in place.
SQL (`transform.type: sql`) models materialize Iceberg too (issue #290): the
query is staged once, an explicit Iceberg `CREATE TABLE` is built from its
schema, and the rows are `INSERT…SELECT`ed across — the same non-atomic
drop → create → insert shape — so a project can adopt Iceberg as a uniform
storage policy without carving out its SQL models. Because an incremental merge
cannot change a table's storage format, declaring `table_format: iceberg`
against a target that already exists as a standard table (or the reverse) fails
fast rather than silently leaving the format unchanged; `--full-refresh`
rebuilds the table in the declared format (issue #289).
Current limits: time partitioning only (no `int64` range), no `kms_key_name`, and
BigQuery's unsupported Iceberg column types (`JSON`, `GEOGRAPHY`, `BIGNUMERIC`,
`INTERVAL`) are rejected before any warehouse call.

String values support `{{ env_var('NAME') }}` and
`{{ env_var('NAME', 'default') }}` — the one piece of dbt's Jinja grammar
profiles need for non-secret routing and per-environment paths. Protected
BigQuery credential fields are the deliberate exception: they require one
exact reference with no default and resolve only at native SDK construction.
`api_key_env` remains a literal variable name rather than an `env_var()` call.
An unset ordinary interpolated variable with no default is a load-time error. Each
`warehouse:` block is validated against the config schema of the adapter named
by `type:`; unknown types and typo'd fields fail at resolve time with the
adapter named.
Use target-level `source_paths:` when the same source should read from
different local roots or `gs://` prefixes in dev/staging/prod. Keys are source
names from project YAML; values replace only `source.path`, leaving
`document_id` and incremental identity based on the source-relative object path
and content/generation hash.

## Vertex AI embeddings

Install the extra and authenticate with
[Application Default Credentials](https://cloud.google.com/docs/authentication/provide-credentials-adc).
User ADC and service-account ADC follow the same path; the provider deliberately
rejects `api_key_env` during profile resolution. stel splits runner batches at
Vertex model limits—one input for Gemini embedding models and five for other
text embedding models—while preserving input order and reporting the actual
API-call count.

```bash
pip install 'stel[vertex]'
gcloud auth application-default login
```

Bind the model's provider to operator-owned project and location settings in
the active target:

```yaml
my_project:
  target: prod
  outputs:
    prod:
      warehouse:
        type: bigquery
        project: my-gcp-project
        dataset: stel
      embedding:
        provider: vertex
        timeout_seconds: 60
        provider_options:
          project: my-gcp-project       # optional if ADC can infer it
          location: us-central1         # a region, not `global` -- see below
          task_type: RETRIEVAL_DOCUMENT
          query_task_type: RETRIEVAL_QUERY
          auto_truncate: false
          max_tokens_per_request: 18000  # estimated tokens; tune for your corpus
```

**Prefer a regional location to `global` for embeddings that serve queries.**
Both work, and `location` is execution routing rather than embedding
semantics, so changing it does not alter the embedding identity and needs no
republish. But an embedding request on a connection that is not already warm
was measured at ~10.2s against `global`, and ~0.27s against `us-central1`
(issue #536).

The cost is **the server's time to first byte on a new connection**, and
nothing on the client. An httpcore trace of a cold call puts 81ms in the TCP
connect, 47ms in the TLS handshake and 1ms in sending the request, then
10.327s waiting for the first response byte; a second call on the same
connection answers in 0.168s. It is not DNS, TLS, credential refresh, retry
backoff, or connection-pool settings — raising httpx's `keepalive_expiry`
changes nothing, because the connection is closed either way before the next
request.

It is also specific to embeddings rather than to `global` as such: a
`gemini-2.5-flash-lite` inference call over the same `global` endpoint answers
in 0.48s after the same idle gap. Only the embedding service shows it.

That means it bites exactly one request pattern: a sparse one. A bulk `embed:`
backfill issues requests back to back, keeps its connection warm, and barely
notices. An agent querying a served index a few seconds apart pays it on every
query, and it dominated the query profile until it was found. `global` remains
the right choice when a model or quota is only available there.

The model ID and output dimensionality remain reviewable model semantics:

```yaml
- name: document_embeddings
  depends_on: [ref('document_chunks')]
  embed:
    provider: vertex
    model: gemini-embedding-001         # or text-embedding-005 /
                                        # text-multilingual-embedding-002
    text_field: text
    id_field: chunk_id
    dimensions: 768
    batch_size: 128
    max_retries: 4
  materialization: incremental
```

stel passes `dimensions` as Vertex `output_dimensionality`, splits each runner
batch by the profile's request budgets, and configures the SDK with the model's
retry count and the profile timeout. Document and query task types are separate
so an inherited search identity uses `RETRIEVAL_QUERY` at query time. Vertex model
availability, input limits, supported dimensions, and locations can change;
check the current
[Vertex text embeddings documentation](https://cloud.google.com/vertex-ai/generative-ai/docs/embeddings/get-text-embeddings)
before choosing production settings.

**A request token budget is an estimate, not a tokenizer.** `gemini-embedding*`
models carry one text per request. For other text embedding models,
`max_tokens_per_request` defaults to 18000, `max_texts_per_request` to
250, and `max_concurrent_requests` to 8. The local estimate uses three characters
per token. Numeric tables and unusual text can contain more tokens than this
estimate predicts, even when each individual text fits its model's input limit.
Vertex's aggregate input token limit is separate from the per-text limit.

When Vertex reports the recognized aggregate token-limit rejection (HTTP 400),
stel raises a non-retryable `ProviderRequestError` with code `request_token_limit`
and emits a warning with the request's text count, estimated tokens, actual tokens
and limit, plus the packing settings to reduce.
The native message, response body and input text are omitted. Other HTTP 400
errors retain the usual sanitized HTTP classification; they are not assumed to
be packing failures. This diagnostic is local to Vertex embeddings.

Reduce `embedding.provider_options.max_tokens_per_request` in the active target's
profile and rerun. **6000 is a measured starting point for numeric SEC chunks,
not a universal safe limit.** If that still fails, reduce it further or lower
`max_texts_per_request`. An individual text over its own model limit needs a
smaller upstream chunk; changing the request budget cannot repair that case.
stel does not automatically truncate text or split and retry a rejected request.
Hidden extra calls would exceed the request count reserved before execution.
The SDK's configured retries still apply to transient statuses, not this HTTP 400.

Packing settings are execution-only: tuning them preserves embedding/config
identity and permits an incremental rerun using the existing response cache and
completed publication checkpoints. No full refresh is needed. Model, dimensions,
task types and `auto_truncate` still affect embedding identity.

## Warehouse-table sources

A `warehouse://` source treats each **row** of a relation as a document, so
text that arrived in the warehouse — Fivetran/Airbyte/dlt loads, upstream dbt
models — enters an `extraction:` pipeline the same way files do:

```yaml
sources:
  - name: reddit_rows
    path: warehouse://economics_raw.reddit_comments_raw
    key_column: comment_id          # the row's identity across runs
    path_columns: [subreddit]       # optional: prefix the document path
```

The relation is read through the **active adapter**, so warehouse dialect
stays behind `adapters/`, and per-target `source_paths` overrides point each
target at its own copy — dev at a sampled table, prod at the real one. The
name may be `table`, `schema.table`, or `project.dataset.table`; each part is
validated at config load and quoted per dialect.

**Identity.** `key_column` is the row-grain analogue of an object path: its
value becomes the final segment of the document's source-relative path
(prefixed by `path_columns` values), and `document_id` derives from that path
exactly as it does for files. The content hash fingerprints the whole row, so
the incremental machinery works unchanged: a changed row re-extracts, an
unchanged row skips, a deleted row prunes its documents — and its chunks.
Null keys and duplicate keys are hard errors, not guesses: a row without a
key has no identity, and which duplicate became the document would depend on
warehouse row order. Filter with a view when the raw table is imperfect.

**`--source-filter` composes unchanged.** The globs address the document
path, so with `path_columns: [subreddit]`, `--source-filter 'economics/*'`
scopes a run to those rows the way `'AAPL/*'` scopes an object prefix — the
same partition seam orchestrators already use.

**Fetch and extraction.** Each discovered row is served to the backend as a
plain JSON object (timestamps as ISO strings, decimals as strings at their
declared scale, binary as base64), so `backend: json` with declared `fields:`
is the natural pairing. Discovery snapshots the relation once and extraction
consumes that snapshot, never a re-query of a table that may have moved —
the row-grain analogue of the object sources' verified-snapshot rule.
`max_objects` (default 5000) bounds the read and refuses rather than
truncates; narrow with a view or raise it deliberately.

For sensitive warehouse rows, choose `backend: json_memory` with the same
`options.fields` as `json`. It reads the discovered snapshot in memory without
writing a local document payload file. It requires a `warehouse://` source and
does not support path-based `post_extract` hooks. Existing `json` models keep
their file-backed behavior; switching backends reprocesses the model while
preserving document IDs and row fingerprints. Source filters and incremental
deletion rules are unchanged.

This boundary covers stel's document staging, not the warehouse, operating
system memory or swap, or downstream outputs and caches. The active warehouse
may itself be local, and extracted fields are written to the target warehouse.
Keys and path columns become document paths and metadata, so do not put raw
sensitive content in them. Configure downstream models and caches accordingly.

**Not `dbt_ref()`.** The two answer different questions: `dbt_ref('model')`
lets a *transform* consume a dbt-built table, resolved by dbt in embedded
(dbt-duckdb) mode. A `warehouse://` source starts a *document pipeline* from
rows, resolved by the active adapter in standalone mode. Source freshness
reports row counts but no modification time — rows carry none a listing could
read; a declared watermark column is future work.

### Snowflake (registered, not yet usable)

`type: snowflake` validates a profile block and nothing more: the adapter
declares no capabilities, so every model that targets it is refused at compile
time, and no connection is opened. Do not point a project at it yet. It is the
first of a series of changes (ADR-0075) that each add a capability with its
tests. The extra is `pip install 'stel[snowflake]'`; without it the profile
still validates and the install hint appears only when a connection is built.

```yaml
warehouse:
  type: snowflake
  account: myorg-myaccount        # an identifier, not a URL
  user: STEL_SERVICE
  database: ANALYTICS
  schema: stel                    # optional
  warehouse: STEL_WH              # optional
  role: STEL_ROLE                 # optional
  private_key: "{{ env_var('SNOWFLAKE_PRIVATE_KEY') }}"   # PEM text
```

Authentication is `method: key-pair` (`private_key`, or `private_key_path`,
and an optional `private_key_passphrase`), `pat` (a programmatic access token
in `token`, or `token_file_path`), `oauth` (a bearer `token`) or
`externalbrowser`. `method:` is inferred for a key and for `token_file_path`;
a bare `token` needs `method: pat` or `oauth`, and `externalbrowser` must be
named. Secret fields accept only an exact `{{ env_var('NAME') }}` reference.
`private_key_path` and `token_file_path` are paths, resolved against the
project directory when relative, unless the value is an exact
`{{ env_var('NAME') }}`, which names a variable holding the path; a bare
word such as `rsa_key` is the file `rsa_key`, never a variable.
`externalbrowser` opens a browser, so it is refused without an interactive
terminal, under `stel mcp serve` and under the FastMCP Gateway entrypoint.
Password and MFA authentication are not
supported and are refused by name. The session `QUERY_TAG` is `stel:run=<id>`
and carries nothing else. Identity-scoped serving is refused on this adapter.

**Browser sign-in caches its token.** With `externalbrowser`, stel sets the
connector's `client_store_temporary_credential` on, so the ID token Snowflake
returns is cached for your OS account (the connector uses the OS credential
store, or its own `credential_cache_v2.json` file under the user cache
directory, which `SF_TEMPORARY_CREDENTIAL_CACHE_DIR` moves), and later runs
reuse it instead of opening a browser each time. Anyone who can act as your OS
account can use that token until it expires; remove the cache entry to drop it
sooner. Every other method sets it off: a key, a PAT or an OAuth token is
already a credential you hold, so the connector writes nothing for it.

**The host comes from `account`, nothing else.** The connector derives the host
it sends credentials to from `account`. It also reads `connections.toml` (under
`SNOWFLAKE_HOME`) and the `SNOWFLAKE_DEFAULT_CONNECTION_NAME` variable, but only
when it is given a connection name, a connections-file path, or no options at
all. stel passes none of those, nor a `host` or `server_url`, and the profile
cannot set them. Checked against `snowflake-connector-python` 5.3.0, with a
local proxy recording where it connected: a `connections.toml` default naming
another host, `SNOWFLAKE_DEFAULT_CONNECTION_NAME`, and `SNOWFLAKE_HOST` or
`SNOWFLAKE_ACCOUNT` in the environment all left the target at
`<account>.snowflakecomputing.com`. Proxy variables (`HTTPS_PROXY`) still
apply, as they do to every HTTP client; they are the operator's environment.

### SaaS context: land, then render

Notion, Confluence, Linear, Slack, and Drive are not sources stel fetches: your
EL tool lands them as tables, and stel reads those with `warehouse://`.
`stel.text.transforms.render_blocks` turns landed block rows back into one
markdown document per page. The recipe and the reasoning are in
[SaaS context: land, then render](saas-context.md).

## GCS sources

Sources can point at Google Cloud Storage instead of local directories —
raw documents stay in the bucket, stel materializes into the warehouse:

```
pip install 'stel[gcs]'
```

```yaml
# sources/documents.yml
version: 2
sources:
  - name: report_html
    path: gs://my-raw-bucket/reports   # bucket + prefix
    project: my-gcp-project             # optional when ADC cannot infer it
    file_pattern: "*.html"             # basename match; "2026/*.html" matches paths
    max_objects: 20000                 # listing bound (default 5000)

  - name: meeting_transcripts
    path: gs://my-raw-bucket/transcripts
    file_pattern: "*.pdf"
    freshness:
      warn_after: { count: 45, period: day }
```

**`max_objects` counts matching documents.** The cap is about the documents
the source reads, so objects the `file_pattern` discards do not consume it — a
sibling pipeline writing `.json` sidecars under the same prefix cannot fail a
`*.htm` source. A prefix broad enough to keep scanning far past the cap without
finishing still fails, so a typo'd prefix crawls loudly rather than quietly.

**`--source-filter` narrows the listing.** When every glob shares a static
leading path segment, that segment is pushed into the listing prefix, so
`--source-filter 'AMAT/*'` lists one ticker's objects instead of the whole
prefix and then discarding the rest. Only whole segments qualify: `AMAT*` does
not narrow (it would exclude `AMATX/…`, which the glob matches), and a glob
beginning with a wildcard narrows nothing. Document identity is unaffected —
the source-relative path still carries the segment the listing prefix absorbed.

**A prefix with no object at all is an error**, not an empty source; see [when
source documents disappear](#when-source-documents-disappear).

Incremental identity comes from the object listing (md5 → crc32c →
generation), so unchanged objects are skipped **without downloading
anything**; changed objects are fetched generation-pinned into a per-run
scratch directory. Extraction rows gain `source_uri`
(`gs://bucket/name#generation` — exact lineage to the raw object version)
and a `source_metadata` JSON column (size, updated, content type, hashes).
`source freshness` uses object `updated` timestamps, and reports such a prefix as
`missing`.

Auth is Application Default Credentials: `gcloud auth application-default
login` locally, or `GOOGLE_APPLICATION_CREDENTIALS` pointing at a
service-account JSON in CI. User ADC may not carry a default Google Cloud
project; set `GOOGLE_CLOUD_PROJECT` or add `project:` to the GCS source when
project inference is unavailable.

## Google Drive sources

A source can point at a Google Drive folder. Drive is the one SaaS system
with a first-party source, because it is file-grained and fits the object
shape; everything else lands through an EL tool first (see the position on
SaaS context above).

```
pip install 'stel[gdrive]'
```

```yaml
sources:
  - name: handbook
    path: gdrive://1AbCdEfGhIjKlMnOpQrStUvWxYz   # a folder id, or a shared drive's id
    file_pattern: "*.md"                          # Docs and Slides
    max_objects: 2000
  - name: handbook_pdfs
    path: gdrive://1AbCdEfGhIjKlMnOpQrStUvWxYz
    file_pattern: "*.pdf"                         # uploaded binaries
```

**Auth** is Application Default Credentials with the Drive read-only scope,
the same posture as `gs://`. Locally:

```bash
gcloud auth application-default login \
  --scopes=https://www.googleapis.com/auth/drive.readonly,https://www.googleapis.com/auth/cloud-platform
```

In CI, `GOOGLE_APPLICATION_CREDENTIALS` names a service-account key and the
folder is shared with that account. `project:` on the source sets the quota
project when ADC cannot. Missing credentials, or a login without the scope,
fail at discovery with the command to run.

**What is a document.** The folder is walked recursively (`recursive: false`
lists the top level); shortcuts and trashed files are skipped. Native files
are fetched in the format they render to and their source-relative path
carries that extension: a Doc exports as markdown (`Name.md`) and a Slides
deck renders to markdown with `#` for the deck and `##` per slide
(`Name.md`), so `file_pattern: "*.md"` selects both and `headings:` on a
`chunk:` model attributes every chunk to its section or slide. Uploaded
files keep their names. Sheets, Forms, Drawings and other native types are
skipped and counted in the run log. Two files with the same name in one
folder are refused with both ids, since the path is the identity.
`--source-filter 'Runbooks/*'` scopes by folder path and prunes the walk.

**Identity: an md5, or a change token named as such.** Uploaded binaries
list an md5, so `content_hash` is `md5:<checksum>` and the downloaded bytes
are verified against it. Native Docs and Slides have no content hash in any
listing; their `content_hash` is `mtime:<modifiedTime>`, a **change token**:
every content edit moves it, so it never under-triggers on content, and a
no-op save also moves it, so it can over-trigger and re-extract an unchanged
document. `source_metadata.identity` says which kind a row has, and Drive's
monotonic `version` rides beside it. `source_uri` is
`gdrive://<fileId>#v<version>`.

**Fetch pins what discovery saw.** Before exporting or downloading, the
source re-reads the file's listing fields and refuses with "changed after
discovery" if they moved, so a run extracts the documents it discovered or
fails loudly. Docs use the `text/markdown` export; Slides use the Slides API
and are rendered slide by slide (title, body with nested bullets, tables,
speaker notes as a quoted block); binaries download and are md5-checked.
Retryable statuses get a bounded backoff; errors carry the status and the
operation, never a response body.

See [`examples/google_drive_context/`](../examples/google_drive_context/) for
the full path from `gcloud` sign-in to a question answered through the stel
MCP server.

## Document extraction contract

Every extraction row carries identity, lineage, and parser provenance:
`document_id`, `source_path`, `source_uri` (local `file://` URI, or
`gs://bucket/name#generation` for GCS, `gdrive://<fileId>#v<version>` for
Drive), `content_hash`, `code_version`,
`backend_name`, `backend_version` (the parsing library's version, e.g.
`pypdf/6.1`), and `extracted_at` (one UTC timestamp per run). Remote
sources populate the nullable `source_metadata` JSON column.

> Upgrading note: these columns are new — existing *incremental*
> extraction models will report a schema change on their next reprocess;
> run once with `--full-refresh` (or set
> `on_schema_change: append_new_columns`).

### Declared extraction schema

Top-level model `fields:` is the warehouse output contract for extraction
payload columns. Lineage columns above are automatic; when `fields:` is
non-empty, undeclared backend payload fields are dropped before materialization.

```yaml
fields:
  - name: invoice_id
    data_type: string
  - name: total
    data_type: float
  - name: paid
    data_type: boolean
```

Supported types are `string`, `integer`, `float`, `boolean`, `date`,
`timestamp`, `json`, and `enum` (`type:` and `dtype:` are accepted input
aliases for `data_type:`). A successful zero-document run materializes a typed, zero-row
relation from this contract, so downstream tests and models see a real table.
Type changes participate in `code_version`; invalid casts fail without
publishing a full-model staging table. A declared field without `data_type`
is not cast: it keeps the type inferred from the extracted values (an integer
column when every value is an integer), and is a string only where the model
has no value to infer from (a zero-row relation). Declare `data_type` for any
column whose values can change type between runs. Omitting `fields:` retains
legacy dynamic backend output, but cannot type payload columns for an
initially empty corpus.

#### Type changes on an incremental target

`on_schema_change` compares column types as well as names. Before an
incremental publish touches the target, each column both sides share is
compared: the same type under any alias (`VARCHAR`/`TEXT`, `TIMESTAMP` at any
precision) and a lossless widening (integers into a float or decimal column, a
date into a timestamp) pass; anything else is a type change. An all-null column
in the batch is not compared, since it carries no value to coerce; it is written
as nulls whatever the target column's type is. The same goes for a list that is
empty in every row, and for a struct field with no value in any row. A column
created from such a batch is text (`VARCHAR`/`STRING`, or a list of it), so the
first text can be loaded later without `--full-refresh`. A list of another type
still needs one. On DuckDB a scalar batch column (number, boolean,
date, timestamp) into a text column is not reported as a type change for a non-key column;
it is stored as text. The key column is still refused.

| Policy | A non-key column changes type | The key column changes type |
|---|---|---|
| `fail` (default) | Refused before any write; the error names the column, the target's type and the batch's type | Refused |
| `ignore` | The target's type is kept and the batch is coerced into it (a float `2.5` into a `BIGINT` column is stored as `2`) | Refused |
| `append_new_columns` | Same as `ignore`; only new columns are added | Refused |

The key is refused under every policy because a key compared across two types
matches differently than it was stored (`'01'` and `1`), so the replace step
would leave duplicates or delete a row the batch did not name. Run with
`--full-refresh` to rebuild the target under the new type. DuckDB and
BigQuery compare DataFrame and SQL incremental batches alike, before any write.

On BigQuery a DataFrame batch's type comes from its polars dtype (integers are
`INT64`, floats `FLOAT64`, a decimal `NUMERIC`). It is the type a load creates:
a datetime is `TIMESTAMP` with or without a time zone, one without a zone being
read as UTC, and a time of day or a nanosecond datetime is stored as `INT64`.
Cast a nanosecond datetime to microseconds to store it as `TIMESTAMP`. A datetime
batch into an existing `DATETIME` column is a type change, because BigQuery
rejects that write. The batch's type is compared with the target's column type under
the same rules as above, with one difference from DuckDB: a scalar batch column
into a `STRING` column is a type change, not stored as text. What the
comparison leaves out is left to BigQuery: a nested (`STRUCT`) or repeated
column, and a dtype with no BigQuery type (a `BIGNUMERIC`-sized decimal, a
duration). BigQuery rejects a changed shape on those at load or MERGE time,
after the staging load, with its own error.

#### Enum fields: declare the label set once

A classification field is a closed set of values, and writing that set out in
several places is how a taxonomy rots — add a label to the prompt and forget
the test and invented labels pass silently; add it to the test and forget the
prompt and the model never produces it.

`type: enum` declares the set once:

```yaml
fields:
  - name: signal
    type: enum
    values: [churn_risk, expansion, pricing, support, none]
  - name: evidence
    type: string
```

Three things derive from that one declaration:

1. **The provider's output schema** carries a real `enum` constraint, so the
   model is constrained at the API boundary rather than asked politely for one
   of the labels.
2. **An `accepted_values` check** runs on the column, with no hand-typed list
   to drift. It needs no `tests:` entry — the field is the declaration. An
   explicit `accepted_values` on the same column is honoured instead (yours
   runs, not two), and a disagreement between the two lists is reported at
   compile time: the declared set is what the schema and prompt use, so a
   test allowing something else is checking a different taxonomy.
3. **The prompt, as a portability fallback.** Where a provider's structured
   output cannot carry an enum, the constraint is stripped from the schema and
   the labels are rendered into the system prompt instead, so the taxonomy is
   enforced as far as the provider allows and communicated regardless. Every
   shipped provider carries enums natively, so this is for third-party
   providers; a provider declares its ability with `supports_schema_enum`.

`values:` requires `type: enum`, and an `enum` with no `values:` is rejected —
it would constrain nothing. The column materializes as a string; `enum` is
stel's declaration, not a warehouse column type, and `emit-dbt-sources`
exports it as `string`.

#### Shared vocabularies: declare the set once, use it on several fields

`type: enum` solves drift within one field's three consumers. It does not
stop two *fields* — in the same model or different ones — from independently
declaring the same label set and drifting from each other, which is the same
problem one level up (issue #625).

A project-level `vocabularies:` block declares a label set once:

```yaml
# stel_project.yml
vocabularies:
  sector:
    terms:
      - label: financials
        description: Banks, insurers, and other financial firms
      - label: technology
      - label: energy
```

A field points at it instead of listing `values:` inline:

```yaml
fields:
  - name: sector
    type: enum
    values_from: vocab.sector
```

This is resolved when the project loads — before source discovery,
credentials, or any provider call — into the same `values:` a field would
have declared inline, so every consumer downstream of `#304` (the provider
schema, the `accepted_values` test, the prompt fallback) sees an ordinary
enum field and needs no awareness of vocabularies. `values:` and
`values_from:` are mutually exclusive; an unknown vocabulary name fails to
load.

### Sourcing vocabulary terms

A vocabulary can read a UTF-8 CSV seed instead of repeating labels in YAML:

```yaml
vocabularies:
  competitor_id:
    from:
      path: seeds/competitors.csv
      label_column: competitor_id
      description_column: name
      max_terms: 10000
    extra_terms:
      - {label: none, description: No listed company}
```

Use `from.relation: warehouse://main.dim_competitors` **instead of** `from.path`
to read an existing relation through the active target's warehouse adapter.
One-part names address the target schema; two- and three-part names address
the named schema/dataset and catalog/project, as with warehouse document sources.
The relation must already exist before the invocation; it cannot be a model
built later in the same run. Both forms feed `values_from: vocab.competitor_id`
on top-level `fields:` and on `backend: llm` extraction option fields.

`terms:` and `from:` are mutually exclusive. `extra_terms:` is available only
with `from:` and appends ordinary authored terms after the sourced terms.
`description_column` is optional. CSV paths stay inside the project and must
be regular, non-symlink files with no symlink directory components. CSV headers
must be unique and rows must match the header. Labels must be non-empty strings
(CSV preserves identifiers' leading zeros); descriptions must be strings or
null. Empty sets and duplicate labels, including collisions with `extra_terms`,
fail. A source is bounded by `max_terms` (default 10,000, including extra terms);
warehouse reads request at most that limit plus one row to detect overflow.

CSV seeds resolve when the project loads. Warehouse vocabularies resolve during
`compile`, `plan`, `run`, and `build`, after structural validation and before
document discovery, provider calls, or stel schema/state initialization.
These commands require access to the active warehouse for a warehouse-backed
vocabulary, including `compile`. Each invocation uses its resolved snapshot;
a new invocation reads the relation again. `run`, `build`, and each watch
iteration capture the manifest from this resolved configuration before
execution and write that same snapshot afterward; changes to the vocabulary
during execution cannot change the artifact describing the published rows.
Standalone `compile` always resolves a fresh snapshot. Reads do not build the
source relation or update it. Source rows sort by label so a row reorder alone does
not change identity; extra terms retain their authored order. Adding, changing,
or removing enum labels changes dependent LLM models' code identity, appears in
`stel plan`, and follows the existing incremental/reprocess policy.

Compiled artifacts carry resolved values in the existing schema, with no
live source instructions or unrelated source columns. Treat label sets as
artifact-visible configuration, just like inline enum values. An unresolved
warehouse vocabulary cannot supply a provider schema or a code version.
Offline dbt export, code generation, and embedded execution support CSV and
inline vocabularies; they reject unresolved warehouse vocabularies. See the
runnable [`vocabulary_sources` example](../examples/vocabulary_sources/README.md).

## Importing an ontology

An `ontologies:` block imports classes, relation types and vocabulary terms
from a SKOS or OWL file instead of retyping them (issue #767). It needs the
`rdf` extra: `pip install 'stel[rdf]'`.

```yaml
# stel_project.yml
ontologies:
  - path: ontologies/fibo_subset.ttl
    vocabulary: country          # receives the allow-listed terms
    include:                     # required; the whole import
      - https://spec.edmcouncil.org/fibo/ontology/BE/LegalEntities/LegalPersons/LegalEntity
      - https://www.omg.org/spec/LCC/Countries/CountryRepresentation/Country
      - https://spec.edmcouncil.org/fibo/ontology/FND/Relations/Relations/isDomiciledIn
      - https://www.omg.org/spec/LCC/Countries/ISO3166-1-CountryCodes/Germany
      - {iri: https://example.com/other#Org, name: OtherOrg}
```

`include:` lists full IRIs (prefixes are not expanded). Each allow-listed IRI
becomes one thing, by its `rdf:type` in the file:

| In the file | Becomes |
|---|---|
| `skos:Concept` or `owl:NamedIndividual` | a term in `vocabulary:`. Label from `skos:prefLabel`, else `rdfs:label`; `aliases` from `skos:altLabel`; `description` from `skos:definition`; `broader` from `skos:broader` (or an inverse `skos:narrower`); `class:` from an `rdf:type` that names an allow-listed class |
| `owl:Class` (or `rdfs:Class`) | a class named by the IRI's local name, with an allow-listed `rdfs:subClassOf` as its `subclass_of` |
| `owl:ObjectProperty` | one relation pairing per allow-listed `rdfs:domain` x `rdfs:range` class; an `owl:unionOf` domain or range counts each named member. Also typed `owl:FunctionalProperty`, every pairing is `functional: true` (see [supersession](#validity-intervals-and-supersession)), and a hand-written pairing of the same name must agree |

Every imported term, class and relation pairing keeps its source IRI as an
`iri:` field, so a downstream graph can join on it. A hand-written term,
class (`{name: ..., iri: ...}`) or relation may declare `iri:` too.

A class expression with more than one `owl:unionOf` list, or a union list that loops, is a
load error naming the file.

`name:` on an `include:` entry overrides the derived name: a class or relation
name otherwise comes from the IRI's local name, and a term label from its
preferred label. Two IRIs that derive the same name, or a local name that is
not a valid class name, need one. Labels, alternative labels and definitions
are read in `lang:` (default `en`), falling back to literals with no language
tag. `format:` is `turtle` or `xml` (RDF/XML) and defaults from the suffix:
`.ttl` is Turtle, and `.rdf`, `.owl` and `.xml` are RDF/XML.

The allow-list is the whole import. A `skos:broader` or `rdfs:subClassOf` link
to an IRI outside it is not followed, so the imported hierarchy is the part of
the file's hierarchy the allow-list covers. Its order is the order terms and
classes take: re-serializing or reformatting the file changes nothing, and
reordering the allow-list reorders an enum's values, as reordering inline
`terms:` does. Imported classes and relations are appended after hand-written
ones, and a hand-written relation, term `class:` or `subclass_of:` may name an
imported class. An imported vocabulary is owned by its ontology entry; a
vocabulary or class name declared twice fails.

The file resolves when the project loads, before source discovery, credentials
or any warehouse or provider call, and every failure names the file and the
IRI:

- an allow-listed IRI the file does not declare, or declares with none of the
  types above, or with two of them;
- a term with no label, or two labels or definitions in `lang:`;
- a class with two allow-listed parents or a term with two allow-listed
  broader terms (stel's are single-parent);
- a relation with no named `rdfs:domain` or `rdfs:range`, or none in the
  allow-list;
- a term in an entry with no `vocabulary:`, or a `vocabulary:` with no terms;
- a file that does not parse (the error names the line, not its text).

Ontology paths stay inside the project and must be regular, non-symlink files,
like CSV seeds. `owl:imports` is not followed and external XML entities are
not resolved. A relative IRI in the file resolves against
`https://stel.invalid/<path>` (the reserved `.invalid` domain), never against
the file's location on disk. Changing an imported label changes the code
identity of every model whose enum field uses the vocabulary, appears in
`stel plan` and follows the usual incremental policy. An MCP server reading a
project with `ontologies:` needs the `rdf` extra too, because it loads the live
project to warn about drift. See the runnable
[`ontology_import` example](../examples/ontology_import/README.md) and
[ADR-0057](adr/0057-an-ontology-import-is-an-allow-list-resolved-at-load.md).

A term's `description:` reaches the prompt fallback too, as a line of its
own, so a provider without schema-level enum support sees what a label means,
not only its name. A term may also declare `aliases:` (alternative names) and
`broader:` (another term's `label`, for a hierarchy); both are validated —
duplicate or dangling references and cyclic `broader` chains are rejected —
but neither affects extraction yet. Aliases exist for entity linking, not
classification: they never widen the set a field may output.

A term may also declare `class:`, naming an entity class from the project's
`classes:` list. The concept cloud reports it on that concept's node (issue
#629); the value must be declared, so a typo is a load error, not a node that
quietly belongs to nothing.

```yaml
classes: [institution]
vocabularies:
  central_banks:
    terms:
      - label: Federal Reserve
        description: The United States central bank
        class: institution
```

Relation types between classes, and reading this declaration from entity
linking and the concept cloud, are covered in the entity-linking and
relation-extraction sections; those are the separate pieces of work (issues
#626-#629) that build on this declaration.

**The governed MCP server reads it too.** A context model's descriptor
(`list_context_models`) reports `entity_types`, the entity names an agent may
ask about. With no `vocabularies:` block that list is discovered by scanning —
every entity-link row, then every chunk those rows name, filtered to what the
calling principal may read, and refused past `max_scan_rows`, so on a large
corpus the descriptor call fails rather than answering. When a project
declares a vocabulary, the list is the declared labels instead: constant time,
no scan, and the same answer for every caller.

That is a deliberate change of meaning, worth knowing if you read the field.
It becomes *schema* — what the project declares it is about, the same kind of
operator-authored fact as `schema_fields`, which the descriptor already
publishes to everyone — rather than *data*, what happens to be in the rows you
can see. An agent can no longer use `entity_types` to find out what the corpus
actually contains, and a caller authorized for nothing still sees the
vocabulary. In exchange the descriptor stops being a way to probe corpus
contents, and stops failing on a large one. A project with no declaration
keeps the scanned behaviour exactly.

**And an agent can search by it.** `search_context` takes an `entity_scope`
that restricts results to chunks linked to declared terms — the question
"every central bank", which was previously askable only as the exact entity
strings a project happened to write:

```json
{"model": "filings_search", "query": "balance sheet runoff",
 "entity_scope": {"class": "institution"}}

{"model": "filings_search", "query": "balance sheet runoff",
 "entity_scope": {"term": "Central bank", "expand": "narrower"}}
```

A scope names exactly one of `class` (every term declaring that class or a
subclass) or
`term` (one term). `expand` applies to a term scope only, and is `none`
unless asked for: `narrower` adds every term beneath it in the declared
`broader` hierarchy, transitively; `broader` adds the chain above it.
Expanding a `class` scope is refused — a class is already a set of terms.

**Expansion is never silent.** Every scoped response carries
`entity_scope_applied`, naming the requested class or term, the terms the
scope accepted, which of those came from expansion (`expanded_terms`, empty
when nothing was expanded), and `results_excluded`. Every result carries
`matched_terms`, naming the term it actually matched and whether that was the
requested term (`exact`), a member of the requested class (`class_member`), or
one reached through the hierarchy (`narrower` / `broader`). So a hit that
arrived because of expansion is always distinguishable from one that matched
directly — which matters when citing it, since "about the Federal Reserve" and
"about some central bank" are different claims.

**A scope filters after retrieval**, against the entity links a hit already
carries, so it costs no extra warehouse read. Because retrieval truncates its
ranking to the limit it is given, a scoped request retrieves a *pool* rather
than `limit` hits — `candidate_limit` when you set one, otherwise the same
default the search itself would have used — and your `limit` is applied to
what survives the scope. So `limit` counts scoped results, not retrieval hits,
and its truncation is never counted as an exclusion.

A narrow scope over a broad query can still return fewer than `limit` while
matching documents sit deeper in the corpus, since the pool is finite.
`results_excluded` is the signal: when it is large relative to what came back,
raise `candidate_limit` to deepen the pool the scope filters. ADR-0025 records
why this is not a store prefilter, and what making it one would cost.

A scope requires a declaration. Naming an undeclared class or term is
refused with `invalid_request`, listing what is declared, rather than
returning nothing — an undeclared class and an empty corpus are different
answers. A project with no `vocabularies:` at all refuses an `entity_scope`
with `capability_unavailable`. Matching is `(entity_namespace, entity_key)`
against `(vocabulary name, term label)`, so a link row written by a fuzzy or
hand-maintained resolver — which carries an `entity_namespace` too, but is not
a declaration — never satisfies a scope that names a declared class.

**The server reads the declaration the artifact was compiled with**, not the
project file it starts beside. The entity links a scope interprets were
published under one `vocabularies:` block; if the server read the live file, a
term moved between classes or renamed after the last run would silently change
which chunks a scope returns, or report `results_excluded` for chunks that do
qualify. So `stel compile`, `run` and `build` write the declaration into
`manifest.json`, `entity_types` and `entity_scope` resolve against that copy,
and an edit to the project file does nothing to a running or restarted server
until you recompile and republish. A server started beside a project file that
differs from its manifest logs a warning saying so. A manifest at any other
`manifest_version` than 6 is refused with "run `stel compile`" rather than read as
declaring nothing, since an empty declaration would downgrade `entity_types` to
the scan and refuse every scope for the wrong reason.

Structure-preserving options for document parsing:

```yaml
# Sectioned HTML (reports, filings): headings/tables as JSON with char
# offsets into `text`, so a downstream parser slices sections without
# touching HTML.
- name: raw_reports
  source: ref('report_html')
  extraction:
    backend: html
    options:
      include_structure: true   # emits `sections` and `tables`
  materialization: incremental

# Multi-page PDF (transcripts, reports): per-page char offsets into
# `text`, so e.g. speaker-turn parsing can attribute any match to a page.
- name: raw_transcripts
  source: ref('meeting_transcripts')
  extraction:
    backend: pdf
    options:
      include_pages: true       # emits `pages` [{page, char_start, char_end}]
  materialization: incremental
```

`sections` entries are `{level, heading, char_start, source, anchor?}`;
`tables` are `{index, char_start, n_rows, n_cols, cells}`. Domain-specific
logic (section taxonomy, speaker parsing) belongs in a transform layered
after extraction — the backends stay generic.

By default `sections` only sees semantic `<h1>`–`<h6>` tags
(`source: "tag"`). Corpora that style their headings instead — SEC
inline-XBRL filings render headings as bold `<div>`/`<span>` blocks — need
one of the opt-in detectors:

```yaml
- name: raw_filings
  source: ref('filing_html')
  extraction:
    backend: html
    options:
      include_structure: true
      styled_headings: true      # heuristic: short, fully-bold leaf blocks
      heading_selectors:         # and/or explicit CSS selectors
        - "div.doc-title"        # matches become level 1
        - "div[id^='item']"      # matches become level 2, and so on
  materialization: incremental
```

`styled_headings` treats a leaf block element whose text is short and
entirely bold as a heading, ranking levels by font size (largest = level 1);
entries carry `source: "style"`. `heading_selectors` names headings
explicitly (`source: "selector"`), with selector order setting the level;
its matches win over the heuristic, and semantic heading tags always work.
A selector that matches nothing logs a warning on the run.

A nested table is flattened into the cells of every table around it, so its
text is repeated once per enclosing level. With `include_structure` a document
whose tables nest more than 16 deep, or whose table cells come to more than ten
times the document's HTML or 1,000,000 characters (whichever is larger), fails
on its own with `HtmlStructureLimitError`; the other documents are extracted.
Without `include_structure` neither limit applies.

## Streaming large corpora

Extraction streams rows to the warehouse every `flush_every` documents
(default 5000), so corpus size is bounded by the flush size, not memory:

```yaml
- name: raw_filings
  source: ref('filing_html')
  extraction:
    backend: html
    flush_every: 1000   # smaller = lower memory, finer crash recovery
    publish_every: 20    # coalesce 20 flushes into one MERGE (issue #293)
  materialization: incremental
```

Incremental **transforms** get the same treatment through `commit_every`,
which sets how many changed parents are invoked and published per batch:

```yaml
- name: chunk_entities
  depends_on: [ref('document_chunks')]
  transform:
    type: python
    module: transforms.chunk_entities
    commit_every: 250   # smaller = finer crash recovery, more MERGEs
  materialization: incremental
```

Each batch reconciles `on_schema_change`, publishes its children, and advances
those parents' state before the next begins, so a run that fails partway keeps what committed and a relaunch
reprocesses only the parents whose state never advanced. Without it, a failure
at the last parent — or at the publish — re-pays the whole corpus, which on a
multi-million-row wrapper is tens of minutes and a multi-gigabyte republish.

The default (1000) is high enough that a run with fewer changed parents than
that is a single batch: identical behavior, one MERGE. Lower it when a run is
long enough that losing it hurts; raise it to cut MERGE count, and BigQuery
bytes billed, on runs that rarely fail.

**Embed models** flush the same way, and for them the argument is sharper. A
failed extraction or transform costs CPU to redo; a failed embed costs the
provider bill again. Embedded rows publish and advance state every
`flush_every` rows (default 5000):

```yaml
- name: chunk_embeddings
  depends_on: [ref('document_chunks')]
  embed:
    provider: vertex
    model: text-embedding-005
    dimensions: 768
    flush_every: 2000   # publish and bank 2000 embedded rows at a time
    overlap_publication: false  # opt in after measuring warehouse write time
  materialization: incremental
```

`embed.max_concurrent` (default 8) is how many provider batches are in flight
at once. It is the throughput knob: raising it overlaps provider latency, and
`batch_size` decides how much work each request carries. On Vertex the two
compose — a batch is split again by `max_texts_per_request` and
`max_tokens_per_request`, and those splits are issued concurrently, so a
`batch_size` too small to split leaves `provider_options.max_concurrent_requests`
with nothing to overlap. Neither setting is part of `code_version`, so tuning
throughput never re-embeds a corpus.

`embed.overlap_publication` defaults to `false`. When enabled, stel computes the
next embed window while the preceding window publishes. Publication and state
advancement still occur in window order; the adapter is never used concurrently
by those two activities. Peak work can reach two flush windows, and a failed
publication can leave up to one later window computed but unpublished. A
configured embedding response cache can retain those vectors for a retry;
without one, the retry may pay for that window again. Compare `seconds_publish`
with the model's duration before enabling it. `seconds_provider` sums time
across concurrent provider workers and can exceed the model duration. Switching
the option never changes `code_version` or re-embeds existing rows.
`prior_window_hits` counts vectors reused from the preceding in-flight window.

With serial publication, peak memory is one flush rather than the corpus. A
run that dies at hour 28 keeps every row it already paid for. The next run
resumes at the last flush instead of re-embedding everything (issue #401).

The input is bounded the same way. An embed run reads its upstream's schema
from a zero-row probe, streams the id column once to validate it and count the
corpus, then streams the rows themselves in batches to fill each flush window
— it never materializes the upstream as a single frame (issue #410). Before
that, a *fresh* run's peak was O(corpus) no matter how small `flush_every`
was, because the whole upstream was read before the first provider call.

The resume is bounded too: a resumed run reads the existing target's id and
`embedding_input_hash` columns once (streamed and projected — no vectors),
then looks up reuse candidates one window at a time, so resuming a large
corpus never costs more memory than running it. On a target with a
declared BigQuery layout each lookup also carries a range over the
partition column and value lists over the clustering columns, so the
warehouse reads the matched rows' storage rather than the whole vector
column (issue #664; see [Pruning the MERGE and the reuse read](#pruning-the-merge-and-the-reuse-read-to-the-batch-partitioning-and-clustering)).

**Reuse is keyed by the text, not by the row** (issue #665). A vector is
reusable when some row in the target recorded the same
`embedding_input_hash` under the same embedding configuration — not only
when *this* row did. So re-keying a corpus, or re-chunking it in a way that
preserves chunk text, keeps every vector already paid for. Keyed by row id,
as it was previously, an id-space change silently discarded the lot:
astrolabe's 3.67M-chunk SEC corpus moved its identity onto `context_id` and
was embedded about 1.9 times for it.

The configuration still decides: same text under a different provider, model,
dimensions, or implementation is a different vector and is recomputed. Only
rows carrying the current configuration are reuse candidates, so a target that
holds the same text under *both* an old and the current configuration — which
a config change interrupted partway leaves behind — reuses the current one
rather than being blocked by the stale row.

And because the hash index is consulted in memory, text the target does not
hold costs no vector read at all — which matters most where that column is
most of the table's bytes.

On BigQuery the reuse target is also the table each window just updated. If
table metadata advances while one of those immutable query results is being
consumed, stel discards that entire advisory lookup and retries a bounded
number of complete projected reads. This also lets a new run settle after a
server-side write left behind by an interrupted predecessor. Upstream snapshot
reads do not retry generation changes, and a continuously changing target still
fails the run.

Both paths need `streaming_tabular_reads` from the adapter. It is checked at
preflight, so a warehouse without it fails before credentials are resolved
rather than partway through a corpus.

Embed runs also charge the run-scope budget in `profiles.yml`. The
enforceable dimensions are `max_api_calls`, `max_input_tokens`, and
`max_documents` — embedding *cost* is not modeled, so `max_cost_usd` does not
gate embeds. A budget stop behaves exactly like a crash at the same point:
published windows stay, state covers exactly them, and the run reports
`budget_exceeded` so descendants are skipped rather than fed a partial
corpus. Raising the cap resumes for the remainder:

```yaml
      llm:
        budget:
          max_api_calls: 40000   # shared across every model in the invocation
```

**llm map models** flush the same way, on `flush_every` inputs (default
1000). This is the stage where an all-or-nothing write costs the most: one
provider call per input, so a failure — or a budget ceiling — near the end of
a long run used to discard every completion already paid for. Windows already
published now stay, with their state advanced, and only the partial window in
flight is re-called:

```yaml
- name: filing_facts
  depends_on: [ref('filing_registry')]
  llm:
    provider: vertex
    model: gemini-2.5-flash
    input_field: body
    prompt: extract_facts
    flush_every: 500
  materialization: incremental
```

Input memory is bounded independently of corpus size. Native llm models take
their schema from a zero-row probe, stream only the id and input columns to
validate ids and classify changed records before provider spend, then stream
those columns again to fill one `flush_every` work window at a time. On an
incremental resume, the existing generated target is projected to its id
column and streamed in fixed-size batches; generated text is never loaded just
to reconcile deletions (issue #424).

The preliminary classification scan is intentional. It preserves the
`max_documents` contract that an over-cap run stops before its first provider
call or publication, while still avoiding a corpus-sized list of input text.

For `output_cardinality: many` each window publishes through
`replace_children` scoped to that window's parents, so a later window never
disturbs children an earlier one published.

One consequence worth stating plainly: a **full refresh** of an embed or llm
model is
no longer a single atomic swap. The first flush replaces the target and later
flushes merge into it, so an interrupted rebuild leaves a partially rebuilt
table that the next run completes from state. That is a deliberate trade — the
alternative is the previous behavior, where a corpus large enough to matter
could not be rebuilt at all.

### Which stages checkpoint

| Stage | Cadence knob | Default | Why |
| --- | --- | --- | --- |
| `extraction` | `flush_every`, `publish_every` | 5000, 1 | Parser and backend cost |
| `transform` | `commit_every` | 1000 | CPU over changed parents |
| `chunk` | `flush_every` | 5000 | Chunk rows amplify the input |
| `embed` | `flush_every`, `max_concurrent` | 5000, 8 | **Metered provider spend** |
| `llm` | `flush_every` | 1000 | **One provider call per row** |
| `search` | per-batch upsert | — | Publishes and advances state per batch |
| `chunk`, `ml`, `eval` | none | — | CPU-only; a re-run costs time, not money |

The rule behind the table: a stage checkpoints when losing its work costs more
than the bookkeeping. `chunk`, `ml`, and `eval` publish once because redoing
them is cheap and deterministic. Everything that spends money, or runs long
enough that losing the run hurts, publishes as it goes and advances state only
for what it actually wrote.

Like `flush_every`, `commit_every` is excluded from `code_version` — it changes
execution cadence, never output content, so tuning it does not invalidate
existing state. The same holds for an embed model's `flush_every`: it must
not move `code_version`, because that would silently re-embed every existing
corpus at provider prices.

Incremental writes are atomic per publication: DuckDB uses a transaction and
BigQuery loads a unique staging table then executes one `MERGE`. Missing,
NULL, or duplicate incremental keys are rejected before mutation. A killed
run keeps successful earlier publications and their state, and the re-run picks
up the remainder. With BigQuery `append_new_columns`, schema addition happens
before the `MERGE`; a failed merge preserves all rows but can leave the new,
nullable column in place.
On DuckDB the schema addition runs inside the publish transaction for every
incremental kind, so a failed merge leaves neither rows nor columns behind
(issue #923). An extraction publish on an adapter with transactions
(DuckDB) commits its rows and their state in one transaction; a crash can no
longer leave published rows with no state, which source-deletion
reconciliation, reading state alone, could never remove. A warehouse error
while advancing or deleting extraction state fails the model, and `stel build`
skips its descendants, rather than aborting the invocation.

By default (`publish_every: 1`) every flush publishes on its own, so on
BigQuery a run of many small flushes issues one billed `MERGE` per flush.
`publish_every` coalesces that many flushes into a single upsert: chunks
accumulate and one combined `MERGE` scans the target once instead of per
flush, cutting BigQuery bytes billed roughly in proportion. It is a distinct
lever from `flush_every` — `flush_every` bounds memory, `publish_every` bounds
publication cost — so keep flushes small and raise `publish_every` to trade
memory for fewer merges. Only flushes that share one schema coalesce: a
schema-on-read model whose columns drift mid-run publishes at the boundary, so
`on_schema_change` still applies exactly as it did per flush and a later flush's
new column is never dropped — coalescing changes cadence, never output. The
costs: peak resident rows grow to about `publish_every × flush_every`, and crash
recovery is coarser — a crash or budget exhaustion with a partial buffer discards
those unpublished flushes and re-extracts them next run (already-published
batches always survive, and state never advances before publication). Like
`flush_every`, changing `publish_every` never invalidates incremental state.
Coordinating overlapping orchestrator runs against one target remains a project
responsibility.

Full models publish a unique staging table only after every document
succeeds. A parser/backend error preserves the previous target and state.
Backend warnings and zero-source-match warnings appear in the CLI and
`run_results.json`. Changing `flush_every` never invalidates incremental
state. One edge: with `on_schema_change: fail` and more than one flush, the
first flush is compared against the existing table — heterogeneous corpora
whose early documents lack a column can fail where a whole-run union carried
it; use `append_new_columns` there.

An embed model's output columns are its upstream's columns plus the generated
embedding fields, read once from a zero-row schema probe at the start of the
run and fixed for the whole run. That probe is never served from a query cache.
BigQuery does not evict a cached zero-row read when the table gains a column,
and stel built an output schema from a stale one: the run published every row
without the new column, reported success, and recorded itself caught up, so
every rerun skipped the model and the search model downstream failed on the
missing column (issue #653).

If the upstream gains a column *after* the probe anyway — a writer landing
between the probe and the read — the run fails and names the column instead of
publishing without it, at snapshot open, before the first provider call, so
nothing is paid for a run that cannot write what it reads. Re-running picks the
column up — unless its name is one an embed model generates (the vector field,
or one of the `embedding_*` / `embedded_at` columns). That is reported as a
collision instead, and re-running refuses it again, because a generated field
is written over whatever the upstream put there: the upstream column has to be
renamed.

## Bounded warehouse snapshots

Warehouse consumers that publish to a serving sink can use the adapter's
`table_snapshot()` context instead of eager `read_table()`. The context exposes
one immutable Arrow schema, opaque safe snapshot and generation fingerprints,
and one-shot record batches whose size is validated between 1 and 100,000 rows. Projection,
AND-combined typed predicates, and an optional same-snapshot NULL/uniqueness
check for a stable key all execute inside the adapter:

```python
from stel.adapters import ReadPredicate, ReadPredicateOperator

with adapter.table_snapshot(
    "document_chunks",
    columns=("chunk_id", "text", "embedding", "tenant_id"),
    batch_size=2_000,
    predicate=ReadPredicate(
        "tenant_id", ReadPredicateOperator.EQUAL, trusted_tenant_id
    ),
    key_column="chunk_id",
) as snapshot:
    for batch in snapshot:
        publish(batch)
```

DuckDB holds one MVCC read transaction through the context, derives a content
generation fingerprint while consuming it, and performs a second bounded scan
before successful close to reject a newer table version. BigQuery reads an
unfiltered, explicitly projected snapshot directly through the Storage Read
API's own column selection — no query job at all, and so no anonymous
destination table for BigQuery to materialize before the read can begin.
That materialization step is what a wide-enough projection actually exceeds
(a `responseTooLarge` job failure), upstream of any question about how a
result is fetched back; skipping it is what makes a snapshot over a
768-dimensional-vector-plus-document-text relation possible at all. A
predicated read still runs a query — translating predicates into the Storage
API's own row-restriction syntax remains unsupported — and streams that
finished job's destination table through the same Storage Read path instead.
Either way, the typed Arrow schema and the projection's column positions both
come from the read session itself, never from the request or a query's own
schema: the Storage Read API does not return the requested projection's
column order, so pairing a schema from anywhere else with its batches would
select the wrong columns by position. It rejects the read if the table
generation changes while the snapshot is opened or consumed. A read that
names a key column adds one further uncached aggregate over that column
alone, ahead of the payload read, so the key check never touches the
projection; it is cheap next to the payload, but it is its own query and
normal query billing and the profile's `maximum_bytes_billed` limit apply to
it. Both adapters push projection and predicates into the warehouse when a
query runs. Predicate values are bound parameters and
redacted from diagnostics.

Batch ordering is deliberately unspecified. Consumers must use stable row keys
and must keep the context open through their final snapshot validation. The
DuckDB `generation_fingerprint` becomes available only after full iteration;
an early close has no publishable generation. The
existing transform, chunk, and classic-ML runners still use eager
`read_table()`; this contract bounds serving-sink input reads rather than every
stel execution path.

Incremental state is keyed by a stable record identity within a model, stage,
and target scope. Extraction and chunk generation use `document_id` because a
whole document is their retry unit; downstream publication can independently
track every `chunk_id`. Serving-target descriptors are stored only as a
canonical fingerprint, so changing non-secret semantic target configuration
forces publication without persisting the descriptor itself. Target rows and
their scoped state are deleted together, and new state is recorded only after
the corresponding materialization succeeds.

Search publication reconciles its state scope in bounded memory (issue #153),
complementing the bounded upstream reads above: these are two separate memory
ceilings. Each upstream batch is classified new/changed/unchanged through
bounded state key lookups, state advances per batch only behind exact durable
store receipts, and stale IDs stream back in strict record-key order through
snapshot-consistent state pages filtered to keys absent upstream — so delete
discovery is complete even for an empty upstream, and publication memory does
not grow with total state size. DuckDB pins pages to one MVCC read
transaction; BigQuery pins them to one `FOR SYSTEM_TIME AS OF` timestamp.
Adapters advertise `paged_state_reconciliation` for this contract and
`atomic_state_scope_replace` for fenced, atomic replacement of a scope's
complete state snapshot; the eager `fetch_state()` remains for
materialization-scale callers. Warehouses without these capabilities are
rejected at compile preflight for search resources.

Existing state upgrades automatically on the first adapter connection. The
legacy `(model_name, document_id)` rows are preserved under the
`materialization` / `warehouse-v1` scope. DuckDB migrates in one transaction;
BigQuery rejects duplicate legacy keys, builds and verifies a v2 staging copy,
then atomically replaces the state table. An unrecognized state-table shape
fails closed with a recovery message instead of being guessed or discarded.
The first incremental chunk run after this migration performs one deliberate
rewrite because the metadata-aware fingerprint replaces the legacy text-only
hash. Chunk IDs remain stable wherever document ID, position, and text are
unchanged; budget for the one-time warehouse write on large corpora.

## Chunking (RAG)

A `chunk:` model splits an upstream document's text into one row per chunk —
the grain RAG and agent retrieval need. Chunk IDs are deterministic and
content-addressed, so an unchanged document re-runs to identical IDs (safe
for incremental MERGE into a warehouse or keyed publish to a retrieval store).

```yaml
- name: document_chunks
  depends_on: [ref('document_registry')]   # an extraction model
  chunk:
    strategy: recursive        # recursive (char splitter) | tokens (tiktoken)
    text_field: text           # upstream column to split
    chunk_size: 800            # chars (recursive) or tokens (tokens)
    chunk_overlap: 100
  materialization: incremental
```

`chunk_overlap` carries the tail of each chunk into the next, so a concept
straddling a boundary is findable from either side. The carried text **starts
on a separator boundary**: the splitter steps back approximately
`chunk_overlap` characters and snaps to the nearest break in the same
hierarchy it splits on (`

` → `
` → sentence → word), preferring the
strongest available. A fixed step back would land wherever the count fell —
mid-word for most chunks — which defeats the separator hierarchy for every
chunk after the first. Like `chunk_size`, `chunk_overlap` is therefore a
target rather than an exact count; snapping is bounded to between half and
twice the requested overlap, and falls back to an exact slice when no
boundary exists in that band (one very long token, say).

### Heading attribution

For a long structured document — a filing, a contract, a report — "which
section" is the most useful retrieval filter there is. The splitter is the
only place that sees both the full document and every boundary position, so
it can answer that exactly:

```yaml
  chunk:
    strategy: recursive
    chunk_size: 1600
    headings:
      pattern: '^(Item\s+\d{1,2}[A-C]?)[.:]'   # line-anchored on the source
      column: section                           # default
```

Each chunk gets a `section` column: **the last heading at or before the
chunk's start**. That column rides the embed step's passthrough onto the
search index like any other, turning "risk factors mentioning tariffs" into
`section = 'Item 1A'` plus similarity, rather than similarity alone.

The pattern is matched with `re.MULTILINE` against the source text. **A
capture group names the section**; without one the whole match is used — so
`^(Item\s+\d+[A-C]?)[.:]` yields `Item 1A` while `^Item\s+\d+[A-C]?[.:]`
yields `Item 1A.`. That keeps the choice about trailing punctuation with the
author instead of stel guessing.

Two behaviors worth knowing:

- **A chunk that straddles a boundary belongs to where it starts.** A chunk
  can carry the next section's heading in its tail and still be mostly the
  previous section's content; it is attributed to the previous one. (This is
  the case a downstream transform re-deriving sections from chunk text gets
  wrong — it sees the heading and claims the whole chunk.)
- **Text before the first heading has no section** (`NULL`), rather than being
  attributed to a heading that comes after it.

`headings:` requires `strategy: recursive`: attribution works from source
character offsets, which the token splitter does not produce. Declaring it
with `strategy: tokens` fails at config load rather than silently emitting
nulls. Naming a `column:` the upstream already has — or one the chunk model
generates itself, such as `chunk_id` — fails at config load rather than
overwriting it.

`strategy: tokens` cuts its windows on character boundaries. A character that
the tokenizer spells as several tokens (emoji, CJK, many accented letters) is
never split across two windows, so no chunk contains U+FFFD. A window can
therefore be a few tokens shorter than `chunk_size`, and when a single
character is wider than the whole window it grows to hold that character
rather than lose it. Releases up to 0.28.0 decoded each window on its own and
wrote U+FFFD for each half of a split character; the `chunk_id` of every chunk
of an affected document moves. Text that is plain ASCII, or whose windows
happened to land on character edges, chunks identically. To pick the repair up
on an existing warehouse, re-chunk the models that use `strategy: tokens` over
non-ASCII text (`stel run --full-refresh --select <model>`) and re-embed
what keys on them.

This complements [in-text metadata](#metadata-the-embedder-can-actually-see)
rather than overlapping it: that puts document context *into the embedded
text* so the vector carries identity; this is a structured, filterable
*attribute*. A corpus generally wants both — one helps unfiltered semantic
queries, the other makes scoped queries exact.

### Metadata the embedder can actually see

Carried columns serve SQL perfectly — filtering, joining, building a citation.
But the embedding model and the LLM read only what is inside the text field.
For them, metadata in a sibling column does not exist, and a chunk from the
middle of a document embeds with no idea which document it came from. That is
exactly the ambiguity that hurts retrieval on short chunks: "the rate rose 40
basis points" is far more findable when the vector also encodes which report
and which quarter it came from.

`in_text_metadata` renders upstream columns into the chunk text itself:

```yaml
  chunk:
    strategy: tokens
    text_field: text
    chunk_size: 800
    in_text_metadata: [title, published_date, source_uri]
```

producing

```text
title: Q3 Monetary Policy Report
published_date: 2026-03-14
source_uri: gs://raw/reports/q3.pdf
---
<original chunk text follows>
```

**Additive, never a mode switch.** The columns are still emitted on every chunk
row; the block is a second copy inside the text. The same metadata serves two
readers with different eyes, and a rendering aimed at one must never remove the
structured copy the other depends on — otherwise downstream SQL has to regex
values back out of prose.

Fields render in declared order, and null values are skipped rather than
written as `None`. Naming a column the upstream model does not have fails
before any document is processed.

**The block counts against `chunk_size`**, in whichever unit the strategy uses,
so it does not push chunks past the size the embedder was configured for. (The
recursive splitter's own overlap merging can still exceed `chunk_size` on a
hard cut, as it always could; the block does not add to that.) Providers
configured without truncation reject an oversized request rather than quietly
shortening it, so the alternative — adding the block on top — would turn a
retrieval-quality feature into a runtime failure. If the block leaves no room
for text, or pushes `chunk_overlap` to or past the remaining budget, the model
fails with the numbers named.

Because the block is part of the emitted `text`, `chunk_id` tracks it like any
other text change: turning `in_text_metadata` on, off, or editing its field
list re-keys that document's chunks and invalidates anything downstream keyed
on them (embeddings, retrieval-store rows). This is the documented rule, not an
exception to it — and it is why `chunk_id` stays consistent with the
`agent_context` `document_chunks` contract, which recomputes the id from the
stored text and rejects a mismatch.

Each chunk row carries `chunk_id`, `document_id`, `chunk_index`,
`chunk_count`, `text`, `chunk_strategy`, `chunked_at`, plus every upstream
column except the split text field — so document lineage (`source_uri`,
`content_hash`, parser provenance) flows onto every chunk for free.
Incremental chunk models skip unchanged documents, re-chunk changed ones
without leaving orphan chunks, and prune chunks of deleted documents.

Chunk identity and row invalidation are deliberately separate:

| upstream change | changes `chunk_id` | invalidates materialized chunk rows |
|---|---:|---:|
| `document_id`, chunk position, or chunk text | yes | yes |
| title, source URI, tenant, ACL/access groups, dates, or other carried metadata | no | yes |
| native nested mapping key order only | no | no |
| native nested/list value or list order | no | yes |
| splitter/code configuration | only if position or text changes | yes |

The invalidation fingerprint uses canonical typed serialization for mappings,
lists, nulls, timestamps, decimals, and binary values. It includes the split
text plus every upstream value that survives on the chunk row. Only fields
replaced by the chunk model (`chunk_id`, `chunk_index`, `chunk_count`, output
`text`, `chunk_strategy`, `code_version`, and `chunked_at`) are excluded;
`document_id` is included explicitly. As a result, an ACL-only change rewrites
the affected rows while preserving stable chunk IDs when their text and
positions are unchanged.

The recommended document-layer shape (GCS raw files → BigQuery tables):

| model | grain | kind |
|-------|-------|------|
| `document_registry` | one row per document/version | `extraction` (`include_structure`) |
| `document_chunks`   | one row per chunk            | `chunk` |
| `document_extractions` | one row per structured field set | `extraction` (llm) or `transform` |

See `examples/rag_chunks_pipeline/` for a runnable registry → chunks project.
Domain keys (symbol, filing date, …) belong in transforms or downstream dbt
models layered on top — the chunk grain stays generic.

## Embedding models

An `embed:` model batches one upstream text field through an
`EmbeddingProvider` and materializes one canonical row per stable upstream ID.
It preserves upstream text, document/chunk lineage, and filter metadata while
adding the vector and its safe provider identity.

```yaml
- name: document_embeddings
  depends_on: [ref('document_chunks')]
  embed:
    provider: deterministic
    model: contract-v1
    text_field: text
    id_field: chunk_id
    vector_field: embedding
    dimensions: 8
    batch_size: 128
  materialization: incremental
```

The built-in `deterministic` provider is offline and reproducible. It exists for
tests, examples, and pipeline integration—not semantic similarity quality. The
`vertex` provider implements the same contract for
`gemini-embedding-001`, `text-embedding-005`, and
`text-multilingual-embedding-002`; its project, location, task types, timeout,
and ADC behavior live under profile `embedding:` configuration.

Canonical output adds `embedding_provider`, `embedding_model`,
`embedding_dimensions`, `embedding_provider_implementation`,
`embedding_input_hash`, `embedding_config_hash`, and `embedded_at`. Vectors are
portable numeric list values. Manifest and run-results artifacts expose only
safe identity and aggregate usage metadata; input text and credentials are not
copied into artifacts.

Incremental runs distinguish three cases:

- unchanged rows are skipped;
- metadata-only changes reuse the existing vector and refresh the warehouse
  row, as does a row whose id changed while its text did not;
- text, model, provider, dimensions, or implementation changes recompute it.

Within one flush window, rows with identical text are sent to the provider
once and share the vector (`duplicate_text_hits` in the run metrics).

Removed upstream IDs are deleted downstream. Provider results are validated for
cardinality, dimensions, and finite numbers before any rows or state are
published. `stel.embedding.embed_query()` accepts the identity recorded in
the manifest so query-time vectors cannot silently use a different provider
implementation or configuration.

### Paying once: the embedding response cache

Reuse from the target only finds vectors the target still holds. Three cases
paid for the same text twice anyway (issue #665): a run that crashed after
embedding but before its next flush, text that repeats in later windows of
the same run, and a target that was rebuilt (`--full-refresh` turns target
reuse off) or lost the row. The profile's `embedding.cache_path` closes all
three:

```yaml
embedding:
  provider: vertex
  cache_path: ./target/embedding_cache.duckdb   # relative to the project
  pricing:                                      # optional
    input_usd_per_mchar: 0.025    # Vertex text embeddings bill characters
    # input_usd_per_mtok: 0.15    # a token-billed provider; both may be set
  provider_options: { ... }
```

- Every vector is written to the cache as soon as its provider batch returns,
  before its window publishes, keyed on `embedding_input_hash` plus
  `embedding_config_hash`. The next run, retry or rebuild looks the window up
  there first and sends only texts the cache has never seen under this
  configuration. A changed model, dimension or provider option is a different
  key, so it re-embeds.
- The cache is a local DuckDB file holding hashes, vectors and timestamps — no
  text, ids or credentials — kept owner-only like the `llm:` cache. It is
  operator-owned and outside `code_version`: deleting it costs provider calls,
  never correctness, and is how you force a re-embed, since `--full-refresh`
  alone now reuses cached vectors. Budget roughly 8 bytes per dimension per
  distinct text (about 6 KB at 768 dimensions, so ~22 GB for 3.67M chunks).
- A path that cannot hold a cache fails the run before the first provider
  call. A write that fails partway through (a full disk) logs one warning and
  turns the cache off for the rest of that model's run instead of failing it,
  because the vectors in hand are already paid for and about to publish.
- Run metrics split `cache_hits` by source: `response_cache_hits` from the
  file, `duplicate_text_hits` from the window, and the rest from the target.
- Two embed models that share a cache path and embedding configuration and
  run at the same time (`--threads` above 1) can both miss on the same text
  and both pay for it once each: a lookup does not reserve the texts it
  missed. Sequential runs, and models with different configurations, are
  unaffected.

`embedding.pricing` gives an embed the same `estimated_cost_usd` an `llm:`
model gets from `llm.pricing`: input tokens and input characters times
whichever rates are set, in USD per million. Characters are counted by stel
over the texts actually sent (`input_characters` in the metrics), so for a
provider that does not bill whitespace the estimate runs slightly high. With
it set, a run budget's `max_cost_usd` applies to embeds, the run log records
their cost, and `stel plan` can price them.

## LLM transformation models

An `llm:` model maps a prompt over one upstream warehouse relation, turning
unstructured text into typed, agent-ready rows — the first-class path for
transformations that need semantic interpretation, while SQL and Python stay
the deterministic surfaces. The model's `fields:` are the structured output
schema; the prompt is inline or a
[versioned reference](#versioned-prompts). It shares one execution core with `backend: llm`
extraction, so provider resolution, caching, retries, and usage accounting live
in one place. Credentials stay operator-owned in `profiles.yml`/environment —
the `llm:` block never carries an api key.

```yaml
- name: chunk_facts
  depends_on: [ref('document_chunks')]
  llm:
    mode: map
    input_field: text          # upstream column holding the content
    id_field: chunk_id         # stable upstream key, carried to the output
    output_cardinality: one    # one | many
    prompt: "Extract the key factual claim and its topic."
    provider: deterministic    # default -> the profile's LLM provider
    model: deterministic-v1
  fields:                      # the structured output schema (required)
    - {name: claim, type: string}
    - {name: topic, type: string}
  materialization: incremental
```

`output_cardinality: one` produces one row per input, keyed by `id_field`.
`output_cardinality: many` fans out a list of objects into one row each, keyed
by a deterministic `llm_row_id` (`f"{id}__{ordinal}"`) with the parent
`id_field` retained. Every output row gets provenance columns: `llm_provider`,
`llm_model`, `llm_provider_implementation`, `llm_input_hash`, `llm_config_hash`,
and `generated_at`.

Incremental runs skip inputs whose content and configuration are unchanged,
regenerate rows when the content or the prompt/schema/provider identity change,
and delete an input's rows when it is removed upstream (parent-scoped for
fan-out). The built-in `deterministic` provider runs offline for tests and
examples; production providers implement the same `InferenceProvider`
contract — `anthropic`, `vllm`, and `vertex` (Gemini models on Vertex AI via
`google-genai`, ADC-only, selecting the GCP project and location under profile
`llm:` configuration; install `stel[vertex]`). Gemini 2.5 models think by
default and bill reasoning tokens as output on every row, so `vertex` defaults
`thinking_budget` to `0` when the model declares `fields:` — a declared output
schema is extraction, not open-ended reasoning. That automatic default applies
only to models that accept a disabled budget (the Gemini 2.5 Flash family);
every other model keeps its own default and is sent no thinking configuration.
Set `provider_options: {thinking_budget: N}` to choose a budget explicitly,
which is always forwarded as configured. Reasoning tokens are reported as
`thinking_tokens` in run metrics when a provider bills them, and still count
toward `output_tokens` for budget enforcement.
Manifest and run-results
artifacts expose only the safe resolved
identity and aggregate usage — prompts, input text, and credentials are never
copied into artifacts. Native provider batch execution for `llm:` models is
deferred (issue #149 covers the batch machinery `backend: llm` already uses).

### Anthropic compatibility and sampling

The Anthropic provider requires `anthropic>=0.103.1` and supports the current
SDK, including 2.x. Single requests and document-extraction batches use native
JSON output (`output_config.format`) with the declared schema; stel parses the
text response and preserves enum constraints. The SDK transforms closed schemas
for the API, including `additionalProperties: false`. Schemas containing
free-form objects instead retain automatic, non-strict tool selection so their
undeclared nested keys are preserved. If the model returns no matching tool
result, the request fails safely. Forced tool selection is never sent.
Refusals and truncated or malformed JSON fail without publishing partial output;
reported usage still counts toward billing and budgets. Refusal text is never
included in the error.

For both `llm:` models and `backend: llm` options, omitted or `null`
`temperature` uses the provider default. Anthropic sends no sampling parameter;
the other built-in providers and existing v3 plugins retain `0.0`. An explicit
number, including `0.0`, remains a distinct cache and incremental identity for
Anthropic. Legacy sampling overrides are sent through the SDK's `extra_body`
for single requests and in each batch item's parameters. Use them only with
a model/API version that supports sampling; current models can reject them.

`llm:` models and `backend: llm` options share one set of limits, checked when
the project loads: `temperature` 0.0 to 1.0, `max_tokens` 1 to 65,536,
`max_concurrent` 1 to 100 and `max_retries` 0 to 20 (the runtime
limits in `backends/options.py`, which the config check reads). A value outside them is a configuration error before any
model builds, not a provider failure at the first row.

An `llm:` model's columns are checked just as early. `id_field`, `row_id_field`
and `ordinal_field` must name three different columns, and output `fields:`
names must be distinct from each other and from those columns, compared
case-insensitively because the warehouse folds case (`claim` and `Claim` would
otherwise publish as `claim` and `Claim_1`). A field name, `embed` column name
or eval label must not be empty or contain a NUL character, and no name,
description, enum value or prompt may contain an unpaired surrogate code point.

Anthropic's implementation identity advances to v2 for this request change.
Existing cached tool responses are not reused, and incremental `llm:` models
see a configuration change. Inspect `stel plan` and use the documented
reprocess guard before accepting paid reprocessing. Provider contract v3 stays
compatible: providers opt into a service-selected sampling default by setting
`default_temperature = None`; existing plugins continue to receive a number.

### Versioned prompts

A prompt is a program input that changes the output, exactly like the SQL in a
transform, so it can have what code has: a name, a version, and a diff in
review. Reference one instead of inlining it:

```yaml
  llm:
    prompt: { name: signal_classify, version: v3 }   # prompts/signal_classify/v3.md
```

The useful analogy is a database migration. Each version is a file, referenced
explicitly, and improving one means writing the next version rather than
editing a released one.

**Inline `prompt: "..."` keeps working** — it is right for quick projects and
examples. This is an additional form, not a replacement.

**Version resolution is explicit and required.** There is deliberately no
`latest` pointer: a moving reference would make two runs of the same committed
project resolve to different text, which is the mutable-prompt problem
versions exist to solve.

**Resolved at compile time.** A missing or misspelled version fails `compile`,
before source discovery, credentials, or any provider call — and the error
lists the versions that do exist:

```
Model 'classified' references prompt signal_classify/v9, but
prompts/signal_classify/v9.md does not exist. Available versions of
'signal_classify': v1, v2.
```

Name and version are path segments, so they are charset-validated at config
load; a traversal never parses. Prompt files must be regular, non-symlink
files inside the project, the same rule project configuration follows.

**Every row records which prompt produced it.** `prompt_name` and
`prompt_version` join the existing `llm_*` provenance columns, so a query can
group by them:

```sql
select prompt_version, count(*), avg(...) from classified group by 1
```

`llm_config_hash` records that *something* changed — prompt, schema, provider,
and model identity mixed into one opaque value. These columns say *what ran*.
An inline prompt leaves both null: there is no stable identity to record,
which is precisely the gap versioned prompts close, and the config hash omits
prompt identity entirely in that case so existing models are not re-keyed.

> **Upgrading an existing incremental `llm:` model.** The two columns change
> the target's schema the next time it publishes rows, which the default
> `on_schema_change: fail` rejects. Set `on_schema_change: append_new_columns`
> or run once with `--full-refresh` before it next reprocesses. The upgrade
> itself reprocesses nothing.

The [run log](#append-only-logs) carries the same two columns, which is what
makes "did v4 cost more per row than v3" a query rather than an investigation.

**Prompt text never enters an artifact.** `manifest.json` records the resolved
name and version only. Changing a version file still invalidates incremental
state, because the resolved text is part of the model's config hash.

#### The immutability gate

Versions are only immutable if something enforces it. `prompts/lock.json`
records what each released version contained, and is committed — its diff is
what makes a changed prompt visible in review:

```bash
stel prompts lock     # record every version; commit the result
stel prompts check    # CI gate: fails if a released version changed
```

`check` exits non-zero and names the offender:

```
Error: Prompt lock check failed:
  signal_classify/v1 was released and has since changed. Add the next version
  instead of editing this one.
```

It also reports a version present in the tree but not the lock (run `lock`),
and one in the lock whose file is gone — rows already produced under a version
record it, so deleting it strands their provenance.

**`lock` refuses to launder an edit.** Re-locking a released version whose
contents changed requires `--force`, and says what it re-locked. Without that
refusal, `lock` would be a one-command bypass and would teach exactly the
workflow the gate exists to prevent: the fix for a prompt that needs changing
is a new version, not a new hash.

The hash covers the stripped text, so an editor adding a trailing newline is
not a released-prompt edit.

Add it to CI beside the other checks:

```bash
uv run stel prompts check
```

## Search indexes (local proof of concept)

A `search:` resource publishes exactly one upstream warehouse model to an
independently configured retrieval store. It is a leaf serving resource, not a
warehouse relation. Two stores ship: `duckdb`, which needs no extra and can
live in the warehouse file itself, and `lancedb`, which needs
`stel[lancedb]`. Configure the operator-owned store in `profiles.yml` and
explicitly opt in to public indexes:

```yaml
my_project:
  target: dev
  outputs:
    dev:
      warehouse:
        type: duckdb
        path: ./target/stel.duckdb
        schema: my_project
      retrieval:
        default: local
        allow_public_indexes: true
        stores:
          local:
            type: lancedb
            path: ./target/lancedb
```

### What a cloud store costs to read from outside the cloud

A `gs://`, `s3://` or `az://` store is read over the network on every build and
every query. When the processes reading it run outside that provider's network
— a laptop, a CI runner, a container on another cloud — each of those reads is
billed as internet egress, and an index rebuild reads the whole corpus.

Measured on one real deployment over two months: 1.43 TB egress and 11.8M
ReadObject calls against a `gs://` store whose publisher and query processes
all ran on one machine outside GCP, which is roughly $150 at GCS egress rates,
about $70 of it for a single index rebuild (issue #666).

A cloud store earns that when readers are genuinely distributed — a builder and
servers in different containers that share no filesystem. When they are not,
the store wants to be local, with a copy to the bucket for durability and for
restoring onto another host. That is what `identity:` and `mirror:` below make
possible.

### A store's identity, and moving a store

A store is identified by a fingerprint, and the search model's publication
state, its serving-ledger row and its publisher lock are all keyed on it. By
default that fingerprint is derived from *where the store is* — the normalized
path, or the canonical cloud URI plus any non-secret routing. Two paths are two
stores, which is what keeps state written against one object store from being
read against another.

It also means a store cannot move. Copy a `gs://` store to local disk and the
copy is a different store: no ledger row, no publication state, so `stel mcp
serve` refuses it as never published and the next run re-embeds the corpus.

Declare an `identity:` to name the store independently of where it sits:

```yaml
          local:
            type: lancedb
            path: /srv/lancedb                 # where the bytes are today
            identity: econ-prod                # what the store *is*
```

With one declared, the location and its routing are excluded from the
fingerprint entirely, so the same store resolves to one scope whether it is
read from the bucket, from a local primary, or from a copy restored onto a
fresh host. It is a label, not a location: 1 to 128 characters of
`[A-Za-z0-9._:-]` starting with a letter or digit, so a pasted URI is refused
at the profile boundary rather than silently becoming a third identity. Keep it
secret-free — it is fingerprinted into every scope the store owns.

Declaring nothing keeps exactly the fingerprint that shipped, so adding the
field to a profile changes no existing index.

**An index published before the move needs its scope moved too**, because its
rows are keyed on the location the store had:

```bash
stel serving migrate-scope sec_search --target prod --from-path gs://bucket/lancedb
```

That moves the ledger row and the publication state onto the scope the profile
resolves now. It is idempotent: a second run reports zero rows moved. Give the
old `path` exactly as the profile carried it; a store that declares no
`identity:` will strand its scope again the next time it moves.

Two different stores given the same `identity:` are one store as far as stel
can tell — it will read one's publication state against the other. The derived
default is what protects a profile that declares nothing, which is why it stays
the default.

### A mirror: a copy of every served generation

A LanceDB store with a local primary can keep a second copy in object storage:

```yaml
          local:
            type: lancedb
            path: /srv/lancedb                 # builds and queries read this
            identity: econ-prod                # so a restored copy is the same store
            mirror: gs://bucket/lancedb        # never read by a query
```

Every successful publish and `stel serving activate` ends by syncing the
generation the serving ledger now serves to the mirror. The copy is a byte copy
of the Lance table's files -- the same versions and the same indices, so nothing
is rebuilt at the mirror or on restore -- and it copies only the files the
mirror lacks. Files land before the manifests that name them, so the mirror is
a readable table wherever a copy stops. Files the primary prunes leave the
mirror too, and a rebuild's superseded generation is retired from it.

`mirror:` takes a `gs://` or `s3://` URI or a local path, and reaches a bucket
with the environment's default credentials -- Application Default Credentials
for `gs://`, the AWS default chain for `s3://` -- the same ones `gcloud storage`
or the AWS CLI would use. It requires a local primary `path`. It does not change
the store's identity, so adding or moving a mirror re-keys nothing.

**A sync that fails fails the model, not the publication.** The generation is
already published and serving when the sync runs, so the ledger stays `ready`;
the model reports the failure and names the command that retries it:

```bash
stel serving sync sec_search --target prod
```

Run the same command to give an index published before its store had a mirror
its first copy. A sync holds a query lease while it copies, so an in-place
publish of the same index waits for it as it would for any reader. It mirrors a
collection only when that collection is the generation the ledger activated: an
in-place publish that failed and left the scope `degraded` is not mirrored until
a publish succeeds.

`stel serving status` reports the mirror on its own line -- whether it holds the
served generation and when it was synced, or that it is behind or was never
synced -- and names the store's declared `identity:`.

**Restoring onto a fresh host.** With the profile pointing at an empty primary
and the same `identity:`:

```bash
stel serving restore sec_search --target prod
```

copies the served generation from the mirror into the primary. The publication
state never left the warehouse, so the next run reconciles nothing and embeds
nothing. A restore requires `--target`; it is refused unless the mirror holds
exactly the generation the ledger serves, since an older copy would be served
under state that does not describe it; it never overwrites a file the primary
already has; and it checks that what it produced is the served generation
before reporting success. A store restored to a different path without a
declared `identity:` is a different store, and the restore says so.

### Bounding LanceDB's caches

LanceDB keeps an index cache and a metadata cache whose own defaults are large
— documented as equivalent to 6 GB and 1 GB. Nothing in a container makes those
numbers smaller, so on a memory-limited host they are budget the process never
asked for, on top of whatever the publish itself holds.

stel therefore picks a default from what the process is *doing* with the store:

| role | index cache | metadata cache | why |
|------|-------------|----------------|-----|
| publishing (`stel run`) | 256 MB | 64 MB | writing; the merge and the ANN index build need the ceiling, and caching an index being replaced buys nothing |
| serving (`stel search`, the MCP server) | LanceDB's default | LanceDB's default | ANN latency depends on the index staying resident |
| inspecting (compile, manifest, `stel serving`) | 32 MB | 16 MB | reads descriptors and row counts; never touches an index |

Either budget can be set explicitly, and an explicit setting wins in every
role — including serving, which is how you bound a query process that shares a
container:

```yaml
          local:
            type: lancedb
            path: gs://bucket/prefix
            index_cache_size_mb: 2048
            metadata_cache_size_mb: 256
```

Under a container memory limit, a *default* is scaled down to fit half that
ceiling, using the same cgroup detection `memory_limit` uses for DuckDB. This
mostly binds serving: LanceDB's ~7 GB of defaults is most of a 2 GiB container
before the query process holds anything, while a 20 GiB one allows 10 GiB and
nothing is clamped. An explicit setting is never scaled — the operator may
know something the cgroup does not.

These are execution settings, not identity: changing one does not alter the
store's descriptor, so it cannot reclassify a published collection or strand
its incremental state.

### Retrying the index build

The index build is the last step of a publish that may have been writing rows
for hours, and a single transient object-store error there would otherwise
discard the run. Each index build (BTree, FTS, vector) retries a native
failure with doubling backoff: three attempts, five seconds before the first
retry, by default. A retry is logged as a warning naming the index and the
native exception's type; when every attempt fails, the error says so
(`... failed on BTree index for 'category' after 3 attempts [...]`).

```yaml
          local:
            type: lancedb
            path: gs://bucket/prefix
            index_build_attempts: 5        # 1–10; 1 disables retry
            index_build_retry_seconds: 10  # 0–600; doubles after each attempt
```

Retrying is safe because `create_index(replace=True)` is idempotent and a
partially built index is re-entered on the next publish anyway. A refusal
stel raises itself (an `ivf_pq` corpus below the training floor, an unowned
collection) is never retried. Native schema or argument failures reported as
`ValueError` or `TypeError` also fail on the first attempt; repeating an
invalid index definition cannot fix it. Like the cache budgets, these are
execution settings and do not enter the store's identity.

Memory-pool exhaustion is also never retried, because retrying it cannot work.
Lance sorts the whole key column through a DataFusion memory pool when it
builds a scalar index, and that pool is neither of the caches above: a BTree
over 3.64 million keys exhausted it in under three seconds, and the same
build finished in forty once it was raised. `Resources exhausted` from that
pool depends on the pool size and not on timing, so stel surfaces it on the
first attempt with a message naming the fix rather than spending two
backoffs reaching the same place.

```yaml
          local:
            type: lancedb
            path: gs://bucket/prefix
            memory_pool_size_mb: 512       # 16+; Lance's DataFusion pool
```

`memory_pool_size_mb` sets `LANCE_MEM_POOL_SIZE` for the process, which is
the only lever the library exposes — `lancedb.Session` covers the index and
metadata caches and not this. A few hundred MB covers a corpus of several
million rows. Setting `LANCE_MEM_POOL_SIZE` yourself always wins: stel fills
the gap when nothing has decided, and never overrules a value you set, which
may be sized for a larger job in the same process. Left unset with no
environment variable, stel changes nothing and Lance uses its own default.

**An index only behind on rows is extended, not retrained.** An incremental
publish adds rows to a collection whose indices already exist, and
`create_index` replaces -- so the index was rebuilt over the whole corpus
every time, and a monthly increment of tens of thousands of rows into
millions paid for the millions. stel now asks Lance to add the new rows to
the indices it already has, which is what the engine is built for: measured
8-14x cheaper for a 10,000-row increment onto bases of 50,000 to 200,000
rows, with nothing left unindexed either way. The same call prunes table
versions older than Lance's own default window, which is the only pruning
stel does at all -- a publish never used to clean up after itself, and one
generation was found holding 395 versions.

An index that has to change *shape* is still built from scratch, because an
extension cannot change one: a newly declared `index:` type, or a switch to
`search: exact`, which is implemented by the *absence* of an ANN index. Both
arrive as a configuration change, so they land in a private generation and
train there. Extension is skipped where nothing is behind, which leaves an
unchanged rerun the metadata check it has always been.

The trade-off worth knowing: an extension assigns new vectors to centroids an
earlier build trained, so an approximate index that is only ever extended
drifts as the corpus moves away from that training sample. `--full-refresh`
retrains it from empty. There is no in-place retrain, because Lance
deprecated the `retrain` flag its `optimize()` once took.

How far an index has drifted from its training is recorded rather than
guessed. Each vector index build stamps the rows it trained on, and each
extension adds the vectors it placed, an updated row as well as a new one.
A search model's `serving_resource` in `run_results.json` carries both as
`vector_index_trained_rows` and `vector_index_extended_rows`. Once
extension passes 30% of the training sample, the publish warns and names
`stel run --select <model> --full-refresh`. It never retrains on its own,
because that would bring back the whole-corpus cost extension removed. 30%
is not a failure point: it is the largest extension measured on a 3.67M-row
SEC corpus (issue #683), where recall@20 stayed within the spread between
two fresh builds. Past it there is no data. An index built before this was
recorded starts counting at its next extension, from what it held then.

### Declaring how long an index stays fresh

`search: freshness: stale_after:` says how long the published contents stay
current enough to report as fresh over MCP:

```yaml
models:
  - name: sec_chunk_search
    search:
      freshness:
        stale_after: {count: 2, period: day}
```

`stale_after` takes the same `{count, period}` shape as source freshness, with
`period` one of `minute`, `hour`, `day`, or `week`. It is measured from the
moment the serving generation was **activated**, not from the last time a
publisher ran — a publish that fails and keeps serving its predecessor has
refreshed nothing, so it does not reset the clock. An index whose publishes
have been failing therefore reports `pipeline_stale` once it passes the
threshold, while still answering queries from the generation it has (issue
#682).

Declaring the block is optional. Without it `list_context_models` reports when
the index was last activated and leaves the age unjudged, as `fresh`; it
reports `unknown` only when there is no activation on record at all. Nothing
refuses a query on this basis — it is a signal for the caller, and
`stel serving status` is the operator's fuller view. See
[How current an index is](mcp-reference.md#how-current-an-index-is).

### Segmented search groups

One search index over a corpus too large to publish whole can be split into
**members** that each publish one slice of the same upstream, and declared as
one **group** that serves under one name. The motivating case is a 3.6M-row
filings corpus whose single publish cannot finish; cut by filing year, the
largest member is a few pages long.

A member says which rows it owns on its own `search:` block, and the project
file names the group. `for_each` can generate members, but a tag or a shared
name never makes a group; only the declaration does.

```yaml
# stel_project.yml
search_groups:
  - name: filings            # the one logical serving name
    members: [filings_old, filings_mid, filings_new, filings_unfiled]
```

```yaml
# models/filings.yml  (each member repeats the whole search block, bar these)
models:
  - name: filings_mid
    depends_on: [ref('filing_chunks')]
    materialization: incremental
    search:
      collection: filings_mid
      # ... the same store, vector, attributes and query as every member ...
      attributes:
        - {name: filing_year, data_type: integer, nullable: true, filter_role: user}
      partition:
        field: filing_year
        type: integer          # date, integer or string
        lower: 2023            # inclusive; omit to leave the start open
        upper: 2025            # exclusive; omit to leave the end open
  - name: filings_unfiled
    # ... same block ...
      partition: {field: filing_year, type: integer, nulls: true}
```

A member reads only its own rows, and reconciles stale keys against the same
rows, so a filing re-dated into another year leaves the member it left on the
next publish (issue #764). Each member keeps its own collection, state and
serving ledger, and publishes independently.

**What the compiler checks**, before source discovery, credentials or any
remote call:

- **Coverage.** Every value of the field belongs to exactly one member, and so
  does null. Ranges are half-open (`[lower, upper)`) and must meet end to end.
  The first range leaves its start open and the last leaves its end open, which
  is how the group takes values beyond any finite bound, and exactly one member
  declares `nulls: true`, since a range never selects a null. A gap, an
  overlap, a missing open end or a missing or second null member is refused,
  naming the members involved. (Predicates are conjunctive, so a catch-all is
  built from the open ends and the null member rather than from one
  disjunction.)
- **One corpus.** Members read one upstream relation, share one store, one
  embedding identity, the same query modes, access mode and policy filters, and
  the same schema; each publishes to its own collection. Only `collection`,
  `partition`, `freshness` and execution cadence may differ.
- **A routable field.** The partition field is a declared `search.attributes`
  entry on every member, so a query's filter on it is enforced inside each
  member, and it is `nullable: true` because the null member publishes those
  rows.
- **No stray partition.** A `search.partition` on a model that no group names,
  and a member with none, are both refused.

**Changing a bound is a membership migration.** The partition is part of each
member's identity: it reaches the collection descriptor and every fingerprint,
so a moved bound changes the member's `config_fingerprint` and is never reused
silently. Under the default `on_index_change: fail` the publish is refused and
the member keeps serving what it published. Under `on_index_change: rebuild`
the member builds a new generation from its new rows, and the rows that moved
out are simply not in it. Move both sides of a boundary, then republish every
member that changed.

**The manifest records the group.** `manifest.json` (serving manifest v6)
carries `search_groups`: each group's name, partition field and type, a
`version` that changes whenever any bound does, and each member's bounds,
logical collection and the `config_fingerprint` it must publish under. A
member's own serving resource carries its `partition`. A query reads
membership and bounds from this artifact, never from project YAML at query
time.

**A group is unavailable until every member has published under the manifest's
current bounds.** A member counts as published when its live serving generation
carries the manifest's `config_fingerprint` for it; one still holding rows cut
under old bounds, or none yet, keeps the whole group unavailable, because
serving the others would answer from a partial corpus without saying so.

The MCP catalog lists the group once. Its members remain individually accessible
by name. `search_context` routes validated partition filters to the matching
members, pins the group's members before reading, and fuses their results by
document rank. An unfiltered query searches every member. If the selected members
exceed `stel mcp serve --max-group-fanout` (default 16), the query fails with a
request to narrow the filter or raise the limit; it never silently omits members.
Every member must have a serving generation under the compiled group definition.
Each member must declare `document_id_field`, and every returned hit must have a
non-empty document ID; a group query fails rather than falling back to chunk-grain
fusion when an ID is missing.
Results include the member and generation that served them; the query log's
`served_generations` records the selected members, including those with no hits.
Group freshness is stale if any member is stale, and its last successful
materialization is the oldest member activation when all have one.

#### Score a group, and compare it with one index

Before replacing a monolithic index with a group, compare recall and latency on
held-out old, recent and unfiltered questions, as required by
[ADR-0037](adr/0037-a-segmented-search-group-declares-its-partitions.md).
Declare the same `retrieval_tests` on the group and on the monolithic model:

```yaml
# stel_project.yml
search_groups:
  - name: filings
    members: [filings_old, filings_mid, filings_new, filings_unfiled]
    retrieval_tests:
      - name: held_out
        golden_set: ref('filings_golden')
        at: [5, 10]
        granularity: document    # required on a group; ids are document ids
```

```
stel eval --select filings                      # the group alone
stel eval --compare 'filings_all filings'       # the monolithic index, then the group
```

Each golden query goes through the search the MCP server runs for a group, so
one whose `filters` bound the partition field is routed to the matching members
and one without searches them all. The comparison reports the deltas and
bootstrap intervals described under
[comparing variants](#experimenting-with-variants), each side's latency, and a
`members` row with how many members a query searched. It is refused, before
the golden set is read, when the two sides' tests differ in name, golden set,
`at` or `granularity`. Both sides are scored on one reading of the golden set.

- **Fan-out.** `--max-group-fanout N` (default 16, as on `stel mcp serve`)
  limits the members one query may search. A query past it fails the
  evaluation; no member is dropped.
- **Selection.** A group is selected or excluded by its exact name. It has no
  tags and is not in the graph, so `tag:`, `kind:` and `+` never select it, and
  building its members does not build the golden set.
- **Compile-time checks.** `stel compile` rejects a golden set that is not a
  model or is itself an index, a `granularity` other than `document` (the
  default is `record`, so write it), a member without `document_id_field`, a
  `mode` the members do not declare, and a repeated test name.
- **The artifact.** In `retrieval_eval.json` (version 4) a group's result has
  the group's name as `model`, a null `store`, and a `group` block: group
  `version`, `max_fanout`, `fanout` (`min` and `max` members searched), and per
  member its bounds, collection and the `generations` that answered. Two
  generations for one member mean it was republished during the test; run it
  again. Every query, on a group or a model, carries `latency_ms`, `requests`
  (more than one when the ranking had to be asked for again, wider) and
  `members_searched`. In `retrieval_compare.json` a group side's `code_version`
  is null and each member in its `group` block has its own.

The reasons are in
[ADR-0089](adr/0089-a-search-groups-retrieval-tests-are-declared-on-the-group.md).

## DuckDB-native search

When the warehouse is already DuckDB, a separate retrieval system is an extra
moving part for no reason. The `duckdb` store serves vector and full-text
search from a DuckDB file — optionally the same file as the warehouse — using
the `vss` and `fts` extensions:

```yaml
      retrieval:
        default: local
        stores:
          local:
            type: duckdb
            path: ./target/stel.duckdb
```

`duckdb` is a core dependency, so this needs no extra; the `vss` and `fts`
extensions are installed on first connect, which requires network access once
(an air-gapped host must have them pre-installed). The store opens its own
connection and closes only that connection, so pointing it at the warehouse
file does not close the database out from under the warehouse adapter.

Sharing the warehouse file has one cost: `stel mcp serve` keeps the store open
after its first search, so `stel run` and `stel build` are refused until the
server stops. Give the store its own `path` to keep the warehouse file free; a
run that publishes the index still needs the store's file, and is refused while
the server has it open.

Four behaviors are worth knowing before choosing it:

**Approximate vector search is opt-in.** DuckDB will not build a persistent
HNSW index unless `hnsw_experimental_persistence` is set, because that index
is not covered by the write-ahead log and a crash can leave it inconsistent
with the table. stel will not set that flag for you: declaring
`vector: {search: approximate}` without it fails at publish with an
explanation rather than silently accepting the risk. Exact search needs no
index and returns the same rows — the cost of declining is latency, not
correctness:

```yaml
          local:
            type: duckdb
            path: ./target/stel.duckdb
            hnsw_experimental_persistence: true
            hnsw_ef_construction: 128
            hnsw_m: 16
```

**Indexes are rebuilt at publish, not maintained.** DuckDB's HNSW index does
not compact on delete, so an incrementally churned index would grow without
bound; the BM25 index is a snapshot of the table at build time rather than a
live view. Both are rebuilt when a publish completes, which keeps publish cost
predictable and query cost flat.

**Text search drops digits by default.** The default `fts_ignore` pattern,
`(\.|[^a-z])+`, treats every character that is not a letter as a space, and
single letters are stop words. So `10-K`, `Q3` and `2024` have no searchable
terms, and `sp500` is searched as `sp`, which also finds `sp600`. To search for
such identifiers, keep the digits:

```yaml
          local:
            type: duckdb
            path: ./target/stel.duckdb
            fts_ignore: "[^a-z0-9]+"
```

The next `stel run` rebuilds the text index with the new pattern, even if no
row changed; until then the index keeps the old one. `10-K` is then searched as
`10`, because `k` is still a stop word. LanceDB keeps digits, and has no setting
for this.

**Hybrid search is composed, not native.** DuckDB has no operator that blends
`vss` and `fts` ranking, so hybrid runs both legs and stel fuses them with
RRF. This is a supported shape, not a limitation of the store's honesty about
itself.

Ownership is stamped in the table comment and read back through DuckDB's
catalog, so a table stel did not create is refused rather than published into.

### What is and is not atomic

Stating this explicitly because the guarantees differ from a remote store's,
and the difference is invisible until it matters:

- **One upsert batch is atomic.** It runs as a single statement inside a real
  transaction, so a partial batch is not a state any reader can observe.
- **A delete batch is atomic**, for the same reason.
- **A publish as a whole is not.** Creating the collection, writing rows, and
  rebuilding indexes are separate transactions. A crash between them leaves a
  collection that exists and is stamped but whose indexes lag its rows;
  re-running the publish converges it.
- **Index rebuilds are not atomic with the writes they follow.** Between the
  bulk mutation and the rebuild, full-text queries reflect the previous BM25
  snapshot. Vector queries are unaffected, since exact search reads the table
  directly.
- **Concurrent readers during a publish see the collection mid-update.** stel
  fences concurrent *publishers* on one host, but it does not snapshot the
  collection for readers, and DuckDB offers no rename-based swap that would
  give one without a second copy of the data.

The single-host publisher lock is the boundary from issue #152 and is unchanged
here: it excludes another publisher on the same machine and cannot fence one on
another machine sharing the file. DuckDB's own single-writer rule does catch
that case, but as a lock error rather than as coordination — stel reports it
as `duckdb_database_locked` so it reads as a concurrent publisher rather than
a misconfiguration.

The project model declares the portable serving contract:

```yaml
- name: chunk_search
  depends_on: [ref('chunk_embeddings')]
  materialization: incremental
  search:
    access: public
    store: local
    collection: document_chunks
    id_field: chunk_id
    text_fields: [text]
    return_text_fields: [text]
    vector:
      field: embedding
      dimensions: 768
      metric: cosine
      search: exact
      embedding: inherit
    full_text:
      fields: [text]
    attributes:
      - name: source_uri
        data_type: string
        filter_role: user
        returned: true
    query:
      modes: [vector, text, hybrid]
      consistency: strong
```

### `search: exact` does not scale, and stel now says so

`search: exact` is the default and builds **no vector index**, so every query
reads the entire vector column. That is the right choice for most collections
and quietly disqualifying for large ones: the cost is `rows x dimensions x 4`
bytes per query, and it does not improve with warming.

A measured example (issue #461): 3,613,979 rows at 768 dimensions is ~11 GB per
query, about **275 seconds** against an object-store-backed index. A governed
index is queryable only through a context server, whose `timeout_seconds`
defaults to 30s and cannot be set above 600s — so at that size the index
publishes, validates, reports `ready`, and answers nothing.

stel warns during publish once the estimated scan exceeds the default serving
timeout, naming the row count, the bytes, and the estimate. On a collection
that already exists the warning comes before the run spends its time; on a
first publish it comes as soon as the streamed row count crosses the
threshold, not at the end. Treat it as a prompt to declare `search:
approximate`, which builds an ANN index. Switching is [a compatible
change](#changing-a-published-indexs-configuration): under `on_index_change:
online` it is an index build over vectors that are already published — no
re-embed, and no new collection name.

The threshold is an estimate anchored to one measurement on object storage. A
local NVMe store is materially faster, so the warning errs toward arriving
early. It is a warning, not a refusal: `exact` returns the same rows at any
size, and paying for it is a decision you are entitled to make.

### Choosing the index `approximate` builds

`search: approximate` builds one of three structures, declared with
`vector: {index: ...}`. The choice matters most for the publisher's memory
during the index build, which is the last step of a publish — and, on a large
corpus, the step most likely to be the one that does not fit (issue #476):

```yaml
vector:
  field: embedding
  dimensions: 768
  metric: cosine
  search: approximate
  index: ivf_pq          # ivf_hnsw_flat (default) | ivf_hnsw_sq | ivf_pq
```

| `index` | what it stores | build peak, as a multiple of the vectors' raw bytes | build time trend |
| --- | --- | --- | --- |
| `ivf_hnsw_flat` (default) | raw vectors in an HNSW graph — highest recall | ~3.2x | grows with rows |
| `ivf_hnsw_sq` | scalar-quantized vectors in an HNSW graph | ~1.6x | grows with rows |
| `ivf_pq` | product-quantized codes; LanceDB's general-purpose default | 2.1x → 1.2x → 0.45x at 100k / 300k / 1M rows, still falling | nearly flat — the cost is training, not rows |

Those are local measurements on LanceDB 0.34 at 256 dimensions, not a contract,
and they sit on top of whatever the publish itself already holds. Read them as
scaling guidance: a 3.6M x 768 corpus is ~11 GB of vectors, so `ivf_hnsw_flat`
needs on the order of 35 GB to build, `ivf_hnsw_sq` ~18 GB, and `ivf_pq` a few
GB — the one that fits a 20 GiB publisher. `ivf_pq` is lossy; after switching,
run `stel eval` against your golden set so recall is a number rather than an
assumption, and prefer dimensions divisible by 16 (LanceDB warns otherwise).
It also needs a corpus to train on: LanceDB refuses to build it on fewer than
**256 rows** (one centroid per 8-bit code), and stel reports that as
`lancedb_pq_corpus_too_small` before the build rather than after — declare
`ivf_hnsw_sq` for a collection that small.

Three things follow from how the field is stamped:

- **The default is deliberately absent from the collection descriptor.** A
  collection published before this field existed was built with
  `ivf_hnsw_flat`, so a config that never mentions `index` — or spells out the
  default — produces byte-identical descriptors, fingerprints, and code
  versions: the config's own serializer omits the default, so no dump
  anywhere carries it. Nothing is reclassified on upgrade; only a deliberate
  choice is recorded.
- **Switching it is a compatible change**, the same class as `exact` <->
  `approximate`: an index build over vectors that are already published, no
  re-embed, applied under `on_index_change: online` into a private generation.
- **`index` applies only to `search: approximate`.** `exact` builds no index,
  so writing `index` under it — even the default — is refused at config time
  rather than accepted and ignored. The DuckDB store builds only `ivf_hnsw_flat` (its vss
  extension has one HNSW); declaring another type against it is refused at
  compile time, naming the LanceDB store.

### Re-ranking an approximate result — `refine_factor`

`ivf_pq` answers from compressed codes, so both the order it returns and the
`score` it reports are approximations of the true distance. On a 100k-row
collection a filtered query returned recall@10 of 0.49 against exact
ground truth, with the reported score off by 0.40 in cosine units — the same
row's true distance was 0.96 and the index called it 1.84.

`refine_factor` fetches `limit * refine_factor` candidates from the index,
recomputes their true distances against the stored vectors, and returns the
best `limit` of those:

```yaml
  vector:
    field: embedding
    dimensions: 768
    search: approximate
    index: ivf_pq
    refine_factor: 10       # unset by default
```

At `refine_factor: 10` the same measurement returned recall 1.00 with an exact
score. The cost is reading those extra vectors, which is small next to the
query itself — 10x a limit of 5 at 768 dimensions is about 150 KB — but it is
a read per query, so it is worth setting deliberately rather than everywhere.
It is inert for `ivf_hnsw_flat`, which keeps raw vectors and is already exact
on the candidates it visits, and it is refused under `search: exact`, which
computes true distances and has nothing to re-rank.

**It is a query-time knob, so turning it on costs nothing to adopt.** It is
absent from the collection descriptor and from `code_version`: changing it
neither rebuilds the collection, nor rebuilds its index, nor reprocesses a
single row. The collections that most need it are the ones large enough to
make a rebuild unaffordable, which is exactly why it is stamped this way.

**The ceiling is 1000, and the number to watch is the product.** A query
reads `limit * refine_factor` full vectors: at a limit of 20 and 768
dimensions, `refine_factor: 300` is 6,000 vectors, about 18 MB, once per
query. The cap was 100 when the knob shipped, from the 100k-row case above
where 10 sufficed; the measurement under `nprobes` below needed 300 on a
3.67M-row corpus, so it was raised (issue #684).

### Widening an approximate search — `nprobes`

Every `approximate` index is IVF-partitioned: the vectors are clustered into
about `sqrt(rows)` partitions by LanceDB's default — ~1,900 at 3.67M rows —
and a query visits only the `nprobes` partitions whose centroids are nearest
to it, **20 unless told otherwise**, so about 1% of that index. `refine_factor`
re-ranks what those partitions yielded; a neighbour in a partition the query
never visited is not a candidate at all, and no amount of re-ranking recovers
it.

How much that costs depends on where the query vector lands. A document's own
vector sits deep inside one partition, so chunk-as-query probes and a fixed
eval suite of broad topics both recall almost everything at the default. The
queries agents actually send are shorter and embed *between* partitions.
Measured on prod's own SEC vectors against an exact cosine top-20, with the
same `ivf_pq` index and `refine_factor: 30`:

| query set | recall@20 mean | p10 |
|---|---|---|
| 500 chunks used as queries | 0.99 | 0.95 |
| five fixed eval queries | 0.98 | — |
| 111 distinct agent queries from the MCP query log | **0.76** | **0.35** |

Probing more partitions is the first lever, and re-ranking wider is the
second; the two compound. On the same index and the same 116 real queries:

| `nprobes` | `refine_factor: 30` | `refine_factor: 100` | `refine_factor: 300` |
|---|---|---|---|
| 20 (default) | 0.758 (28 ms) | | |
| 50 | 0.844 (50 ms) | 0.888 (72 ms) | 0.910 (165 ms) |
| 100 | 0.862 (61 ms) | **0.917 (93 ms)** | 0.945 (167 ms) |
| 200 | 0.869 (95 ms) | | |
| 400 | 0.869 (157 ms) | | |

Probes alone plateau near 0.87: past 100 the missing neighbours are ones the
quantized ordering ranked outside the candidate window, which only a wider
`refine_factor` reaches. Pick the pair from a measurement on your own logged
queries rather than on a fixed suite, because the suite is the row that said
0.98.

```yaml
  vector:
    field: embedding
    dimensions: 768
    search: approximate
    index: ivf_pq
    nprobes: 100            # unset by default: LanceDB's 20
    refine_factor: 100
```

Four things to know:

- **It is the floor and the ceiling.** LanceDB can widen a search when a
  prefilter leaves too few rows in the probed partitions; `nprobes` sets both
  ends to one value, so a filtered query searches exactly this many
  partitions, no more and no fewer, and a short page under a selective filter
  means the knob should be higher rather than that LanceDB decided for you.
- **There is no cap.** A value above the partition count probes every
  partition, which is exact search at index cost rather than an unbounded
  read. Latency grows roughly linearly with the probes, so the table above is
  the budget to read it against.
- **It is stamped exactly like `refine_factor`.** A query-time knob: absent
  from the collection descriptor and from `code_version`, so setting it
  rebuilds nothing and reprocesses nothing; omitted from every dump when
  unset, so a collection published before it existed is not re-keyed; refused
  under `search: exact`, which scans every vector and has no partitions to
  choose among. It applies to every `approximate` index type, since all three
  are IVF-partitioned, and to the vector half of a hybrid query. A collection
  stamped before collection descriptors existed is not refused for it either:
  the knobs are left out of that older proof too.
- **It needs a partitioned store.** The `lancedb` store declares the
  `partition_probes` capability. The `duckdb` store does not, because its
  `approximate` index is HNSW, so `nprobes` there is refused at compile time
  rather than silently ignored. `refine_factor` stays advisory: a store that
  computes true distances ignores it.

**stel estimates the build before paying for the rows.** Inside a container,
a publish to a LanceDB store reads the cgroup memory ceiling and, from the row
count, the dimensions, and the ratios above, warns when the build would need
more than 75% of it — the same share the DuckDB adapter reserves for the same
reason: the ceiling also holds the Python process, and the build lands on top
of whatever the publish already has resident. It speaks only where a build is
certain: on a change that lands in a private generation, before the run spends
its time; and on a first publish, the moment the streamed row count crosses
the line. An in-place incremental is not warned, because it no longer builds:
its writes are absorbed by extending the existing index. An unchanged rerun of
an indexed collection writes nothing, builds nothing, and is told nothing. It
names the
type, the estimate, the ceiling, and the remedy (`index: ivf_pq`, or a larger
container when that is already the type). It is a warning, not a refusal: the
ratios are measurements, not a contract. Outside a container there is no
ceiling to compare against, and nothing is said; nor is anything said for the
DuckDB store, whose HNSW is a different implementation that builds inside
DuckDB's own `memory_limit` and offers no lower-memory type to recommend. The
per-batch memory line
(`publication memory ... rss_bytes=... limit_bytes=...`) carries the same
ceiling so a sample can be read against it.

`run` and `build` stream projected Arrow batches from the warehouse, validate
the declared row contract before each mutation, upsert changed rows, delete
stale rows, and advance warehouse state only after exact durable receipts,
index validation, and the snapshot generation check all succeed.
`ls --resource-type search_index` lists serving resources; `show` rejects them
because they have no warehouse table. The serving manifest exposes a non-secret
`serving_resource` descriptor with the resolved embedding identity.

Query the index from the CLI:

```bash
stel search --model chunk_search --query "latest inflation release" --mode hybrid
stel search --model chunk_search --query "inflation" \
  --filter source_uri eq reports/cpi.md --output json
stel search --model chunk_search --query "labor market" \
  --filter category in '["employment", "wages"]'
```

### Text queries are literal

A text query is never query syntax. Quotes, brackets, `*`, `-`, `:`, `AND`, `OR`
and `NOT` are read as they are in a document, so `COUNT(*)` finds a chunk that
contains it and `NOT revenue` still finds `revenue`. There is no phrase search:
quotes change nothing. A chunk matches if it has any of the query's words.

The index drops punctuation and stop words, so a query such as `(*)` or `the`
has nothing to search for. That is not an error. A text search returns no
results, a hybrid search returns the vector results alone, and `stel search`
says so on stderr with the code `no_searchable_terms`, also under
`--output json`. The MCP server returns the code as
[`text_no_match_reason`](mcp-reference.md#limits-and-errors). A query whose
words are in no document gets no code. Which words are dropped depends on the
store: see [DuckDB-native search](#duckdb-native-search) for identifiers such as
`10-K`.

### How hybrid ranks

Hybrid runs the vector and the text query separately, each returning up to
`candidate_limit` chunks, and fuses the two rankings with reciprocal rank
fusion (RRF, rank constant 60). **It fuses documents, not chunks**, when the
index declares a `document_id_field` (the default, `document_id`):

1. Each ranking collapses to documents, at the rank of their best chunk.
2. RRF combines the two document rankings.
3. The result expands back to chunks interleaved: every document's best chunk
   in document order, then every document's second chunk, and so on. Within
   a document, chunks keep their chunk-level RRF order.

So the first results span as many documents as the candidates do, and a
chunk's `score` is its document's fused score: a document's second chunk can
score above the next document's first. Order by `rank`, not `score`.
`contributing_ranks` still names where *this chunk* ranked in each leg.

An index with `document_id_field: null` fuses chunks directly, which was the
only behavior before issue #701. Chunk-level fusion lets a chunk ranked
middling in both legs outrank a chunk ranked first in only one. Over one
company's filings that put boilerplate above the filing that both legs ranked
first, through different chunks. On a 41-question SEC golden set, hybrid
recall@5 was 0.56, below text alone at 0.62; fusing documents raises it to
0.62 and nDCG@5 from 0.57 to 0.61. ADR-0036 records the measurement and the
alternatives.

### Text and vector searches also take turns between documents

A `text` or `vector` search has one ranking and nothing to fuse. When the index
declares a `document_id_field`, its results are interleaved the same way: every
document's best chunk, in the order the index ranked them, then every document's
second chunk. Each chunk keeps the `score`, `raw_score` and `contributing_ranks`
of the index's own ranking, so order by `rank` here too. It asks the index for
the same `candidate_limit` chunks as before.

```bash
stel search --model chunk_search --query "inflation" --mode text \
  --max-chunks-per-document 1
stel search --model chunk_search --query "inflation" --mode text --group-by chunk
```

- `--max-chunks-per-document N` caps one document's results, in every mode. The
  page can then be shorter than `--limit`; raise `--candidate-limit` to reach
  more documents. An index with `document_id_field: null` refuses it.
- `--group-by chunk` keeps the index's own order, which was the only one before
  issue #1156. Hybrid refuses it.
- `more_chunks_matched`, in `--output json`, is how many more chunks of the
  hit's document were among the candidates and are not in the results. There may
  be more of them in the index. It is null without a `document_id_field`.

A [search group](#score-a-group-and-compare-it-with-one-index) already returned its results this way and is
unchanged. **A `stel eval` baseline at `granularity: record` in `text` or
`vector` mode can move** on upgrade, so record a new one; at `granularity:
document`, documents keep their order and it does not. ADR-0110 has the reasons.

### Where a query's time goes

`-v` reports the query's wall clock by phase on stderr, so it composes with
`--output json` on stdout:

```bash
stel search --model chunk_search --query "inflation" -v
```

```
search chunk_search mode=hybrid: 39.812s total (compile=1.204s
warehouse_connect=0.850s lease=2.113s embed=0.402s store_open=6.221s
inspect=8.940s text_search=14.02s vector_search=5.83s fuse=0.004s)
```

The phases are deliberately not all "search": a query pays for compiling the
project, connecting to the warehouse, taking a query lease, opening the store
and inspecting the collection before any index is touched. An index that
answers in 40s with 22s of that spent in text-only mode is not necessarily
paying for the index, and there was previously no way to tell (issue #519).
Phase names and durations only — no query text or row values reach the log, so
it is safe at INFO where an orchestrator captures it.

**A CLI query pays setup a served query does not.** `stel mcp serve` keeps
one search session for the life of the server, so the project is compiled and
the retrieval store opened once rather than per request (issue #523). A CLI
invocation owns its session and closes it, so every run pays that setup again.

Holding the store open matters for more than the `store_open` phase it
removes. The store's connection carries the index cache budget, and an index
cache cannot stay resident across queries if the connection is dropped after
each one. Measured against a 3.6M-row collection over object storage, the
second and later queries on one session cost:

| phase | first query | later queries |
|---|---:|---:|
| compile | 0.34s | — |
| store_open | 1.68s | — |
| text_search | 4.68s | 0.96s |
| vector_search | 5.47s | 0.62s |
| **total** | **38.8s** | **24.2s** |

The lease is deliberately not cached: it pins the generation a query reads and
is what makes a concurrent publish safe.

The warehouse connection is held across requests when the adapter says one
may be: BigQuery and MotherDuck have no exclusive lock to hold, so one
connection serves every request, and the re-read of each hit's row and the
query-log write that follow a search share it rather than opening their own.
A served query used to open the warehouse three or more times, each a
credential resolution of about two seconds on BigQuery; on a session that
holds its connection, `warehouse_connect` appears on the first request only.
A file-backed DuckDB warehouse still connects per request, because an open
DuckDB file is an exclusive lock. A held connection that fails is discarded,
and the next request reconnects.

**Whether serving blocks `stel run` on a DuckDB warehouse depends on where the
index is.** The server keeps the retrieval store open, not the warehouse:

- **LanceDB store:** the index is a separate directory, so the warehouse file is
  free between requests and `stel run` works beside a running server. A run that
  starts while a request is using the warehouse is refused; run it again.
- **`duckdb` store in the warehouse file:** the index and the warehouse are one
  file. Once the server has answered a search it holds that file until it exits,
  and a rebuild needs the server stopped first.
- **`duckdb` store in a file of its own:** the server holds the index file in the
  same way. The run builds the models before the index, then stops at the search
  model with `code=duckdb_database_locked`. Stop the server and run again to
  publish the index.

A stel command that needs a DuckDB warehouse file another process has open exits
1 with `code=duckdb_warehouse_locked`. Stop the process that has it open (the MCP
server, another stel command or a DuckDB client) and run the command again. A
file that cannot be opened for another reason is reported as
`code=duckdb_connect_failed`.

Filters are repeatable `FIELD OP VALUE` triples. Operators are `eq`, `ne`,
`lt`, `le`, `gt`, `ge`, `in`, and `array_contains_any`; the last two take a
JSON array. Values are parsed against the attribute's declared type, and only
attributes with `filter_role: user` can be supplied by a caller. Multiple
filters are combined with AND.

Both retrieval stores answer a filter the same way (#922, ADR-0074). A float
`-0.0` is treated as `0.0`, so `score ge 0` keeps a row holding `-0.0` on
DuckDB and LanceDB alike. A string value may be empty but may not contain a NUL
character, and an integer value must fit in 64 bits; anything else is refused
before a store is queried, with the same message whichever store is configured.
An integer too large for a `float` attribute is the same invalid-value refusal.
Attribute names are quoted for the store, so one named `null`, `exists` or
`current_date` filters its own column.

An `array[string]` attribute holds a list per row, so it is filtered by
overlap and `array_contains_any` is the only operator accepted for it — the
scalar operators would compare a whole list against one value:

```bash
stel search --model chunk_search --query "inflation"   --filter access_groups array_contains_any '["analysts", "ops"]'
```

The row matches when its list shares at least one value with the array given.
LanceDB publishes array attributes without a BTree index and evaluates their
membership predicates without one. This applies to user and policy filters;
scalar filter and sort attributes still get BTree indexes. Array attributes
cannot declare `sortable: true`; configuration validation names the attribute
and rejects it before source access or publication.
The retrieval store must advertise the `array_containment_filters` capability;
one that cannot express overlap refuses the query rather than dropping the
filter.

The MCP `search_context` tool accepts the same overlap operator for user
attributes, with a nonempty JSON array in the filter's `value`.
`list_context_models` advertises only `array_contains_any` for an
`array[string]` field; scalar fields retain their scalar operators. See
[MCP filtering](mcp-reference.md#limits-and-errors) for a request example.

Every declared `data_type` is filterable, temporal types included:

```bash
stel search --model chunk_search --query "tariffs" --mode vector   --filter filing_date_dt ge 2020-01-01
```

Date and timestamp values are rendered as typed SQL literals (`DATE '…'`,
`TIMESTAMP '…'`) rather than quoted strings, because a quoted string is text
to the query engine and will not compare against a `date32` or timestamp
column. A round-trip test executes one filter per declared type against a real
store, so a filter that validates at authoring time cannot fail at query time
on the caller.

The same request is available as a provider-neutral Python API:

```python
from stel.search import SearchMode, SearchRequest, search

results = search(
    ".",
    SearchRequest(
        model="chunk_search",
        query="latest inflation release",
        mode=SearchMode.HYBRID,
        limit=10,
    ),
)
```

Vector queries can provide a precomputed `vector=` instead of query text. When
`embedding: inherit` points directly to a native `embed:` model, stel reuses
that model's exact provider identity for query-time embedding and rejects stale
or dimension-incompatible indexes. Externally generated vectors still declare
a complete embedding identity and require a precomputed query vector.

## Changing a published index's configuration

A published collection records a **semantic descriptor** of the configuration
it was built from. On the next publish stel compares the two and classifies the
difference, so a change is named rather than merely detected.

Fields that only affect execution cadence are not part of the descriptor and
never invalidate an index: **`batch_size`**, **`index_options`**, and
`on_index_change` itself. Tuning publish pacing is free. So are
**`vector: {refine_factor: ...}`** and **`vector: {nprobes: ...}`**, which
change how a query is answered rather than what was published, and
**`freshness`**, which only says how long the contents stay current enough to
report as fresh. The same six are outside the model's `code_version`, so
changing one does not reclassify a single published row:
`stel plan` reports the model `unchanged`, and the next publish touches only
rows whose input actually changed (issue #587). What *is* in `code_version`
for a `search:` model is exactly the descriptor's semantic projection plus
`store` and `collection`, so the two can never disagree about what a change
costs.

`batch_size` counts rows, and it sets the publish page: one page is one
ledger read pair and one state MERGE, so raising it cuts warehouse round
trips. It does **not** have to be sized against the retrieval store's own
memory limits. A LanceDB page whose Arrow payload would exceed what a single
`merge_insert` may reserve is split inside the store before it is sent, so a
large `batch_size` costs more writes to object storage rather than failing
the publish (issue #592,
[ADR-0013](adr/0013-a-merge-page-is-bounded-by-bytes-in-the-store.md)). Page
count, and therefore the warehouse round trips the setting is tuned against,
is unchanged by that split.

Everything that defines a row's shape or meaning is:

| Change | Classification |
| --- | --- |
| new attribute, wider `display_fields`/`return_text_fields` | compatible |
| `vector: {search: ...}` — `exact` <-> `approximate` | compatible |
| `vector: {index: ...}` — which ANN structure `approximate` builds | compatible |
| `vector` field, dimensions, metric, or embedding identity | rebuild required |
| `id_field`, `document_id_field`, `chunk_id_field` | rebuild required |
| `text_fields`, `full_text`, `access`, `query` modes | rebuild required |
| an existing attribute's `data_type` or `filter_role` | rebuild required |
| removing an attribute or a projected field | rebuild required |

`on_index_change: fail` is the default. A classified change stops the run, and
the error names the field that forced it and says whether the existing
collection could have served the change:

```
Search index configuration changed and requires a rebuild: vector: changed
from {...} to {...}. Rows already written were indexed under the previous
definition, so publish under a new collection name, validate it, and cut
consumers over.
```

### `on_index_change: online`

Set `on_index_change: online` to apply a change the table above calls
*compatible* — a new attribute, a wider `display_fields` /
`return_text_fields`, or a switch of `vector: {search: ...}` — to the live
collection instead of refusing it:

```yaml
search:
  on_index_change: online
```

Changed configurations are published into a **fresh private generation**, then
activated only after all rows, indexes, and publication state validate. The
previous collection is never widened, re-stamped, or merged into during the
update. Readers keep their generation pinned across cutover; a failed or
interrupted build leaves the old generation available under its old configuration.

**No embeddings are recomputed by search publication.** Where the rows come
from depends on what changed:

- **An index-only change** — `vector: {search: ...}` or `vector: {index: ...}`
  — reaches no row, so the fresh generation is **seeded from the collection it
  replaces** rather than re-read from the warehouse. The warehouse is still
  scanned once to reconcile rows that changed or disappeared meanwhile, but
  nothing is rewritten: `rows_written` is 0, and the cost is the copy plus the
  index build. This needs the store to advertise `collection_seeding` (LanceDB
  and DuckDB do) and a ledger that vouches for the source: an active, validated
  generation. A scope left `failed` by a stranded publisher rebuilds from the
  warehouse instead, retaining nothing.
- **Any other compatible change** — a new attribute, a wider projection — needs
  values the store does not have, so rows and vectors stream from the upstream
  warehouse table into the fresh generation.

Either way it is two generations on disk until activation, and the store's
index builder still needs its memory. Budget for both. Select only the search
model to avoid rerunning upstream models.

**A retry after a failed index build does not read the corpus again** when
nothing upstream has changed. A private build records, once every page is
reconciled, which upstream generation its rows are complete for; a later run
that adopts that generation and sees the same upstream generation skips the
read and goes straight to the index build, so the retry costs the build, not
the hours before it. This needs a warehouse that can state its table's
generation before a read — BigQuery does, from table metadata. DuckDB cannot,
and a DuckDB resume reads as before. Any upstream change, a subset run, or a
generation whose row loop never finished takes the full read, which is always
correct.

**A BigQuery read of a keyed table survives the six-hour session limit.** An
unfiltered read of a table whose `key_column` is an `INTEGER` or `STRING` is
cut into segments of 250,000 rows by key, and each segment is its own Storage
Read session. Every session
reads the table as of one instant, so the segments are one relation. Each
completed segment is recorded on the collection along with that instant. A
retry that adopts the collection continues from the first unfinished segment,
provided the instant is within 48 hours (time travel keeps 2 to 7 days,
depending on the table). Past that the read starts over. Predicated reads, and
keyless reads, keep the single-session path, so they still end at six hours.

The limits are deliberate:

- **It applies only to compatible changes.** A changed vector dimension,
  metric, id mapping, analyzer, or an existing attribute's type or filter role
  is still refused under `online`, because the rows already written really are
  invalid. A capability flag cannot make an incompatible change safe.
- **The store must advertise `private_generation_build`.** Unsupported stores
  are rejected at compile time, before publication.
- **Replacement needs an unfiltered run.** A subset invocation cannot replace
  the full collection; it is refused before claiming publication authority.
- **The store must be configured to build the index it is being asked for.**
  A DuckDB store without `hnsw_experimental_persistence` is refused at compile
  time when a model declares `search: approximate`.
- **An unchanged configuration still uses ordinary incremental publication.**
  That path mutates in place and excludes queries. Use a search-only
  `--full-refresh` when you want private replacement without a configuration change.

### `on_index_change: rebuild`

Set `on_index_change: rebuild` to absorb a change the table above calls
rebuild-required (or compatible), instead of stopping the run. stel builds a **new generation**
— a physical collection nothing is querying — validates it, and only then
points the logical collection at it. The previous generation keeps serving
every read until that switch, so there is no window in which the index is
empty, half-built, or serving rows from two configurations.

```yaml
search:
  on_index_change: rebuild
```

The same machinery backs a full replacement asked for directly:

```bash
stel run --select chunk_search --full-refresh
```

or, permanently, `materialization: full` on the search resource.

Three things follow from how activation works, and are worth knowing before
turning any of them on:

- **Search-only replacement does not re-embed.** It republishes stored upstream
  rows and vectors. Selecting upstream embedding models with `--full-refresh`
  can incur provider calls; select only the search resource for index maintenance.
- **The store must advertise `private_generation_build`.** A store that cannot
  build a collection under a private name cannot replace a live one
  atomically, and the run fails before touching anything.
- **The superseded generation is retired after activation**, once nothing can
  be reading it. A generation left behind by a publisher that died mid-build
  is reclaimed by the next successful publish.

Recovery is safe across all of this: `stel serving recover` preserves the
record of which generation is live, so recovering authority does not force a
re-embed. The one exception is a publisher killed between swapping a rebuild's
publication state in and activating the new generation: recovery clears that
state, and the next run rebuilds a private generation rather than publishing
incrementally against state that describes a collection nothing serves.

Changing `store` or `collection` is not an evolution at all — it selects a
different physical collection, published independently under its own state.

Collections published before descriptors existed carry only the older stamp.
The first publish after upgrading recomputes that older stamp to prove the
configuration is unchanged and rewrites it in place. Rows are untouched: there
is no rebuild, no re-embed, and nothing to run by hand.

## Suggesting context improvements

`stel suggest dbt` turns the agent-transcript corpus into a **reviewable
patch** against a dbt project. dbt keeps its context as files in git, so the
acceptance mechanism is a diff a human reads and merges — not a table of
recommendations nobody opens.

```bash
stel suggest dbt --from analytics.doc_suggestions --dbt-project ../analytics
```

It prints a unified diff and changes nothing. Re-run with `--write` to apply;
stel never commits.

### Where the analysis lives

Not in the command. Deciding *which* models are under-documented, and what
their descriptions should say, is an ordinary stel project over the transcript
corpus — the same provider, prompt-provenance, and incremental machinery every
other model uses. `stel suggest dbt` reads the relation those models produce.

That relation is the contract:

| column | meaning |
|---|---|
| `dbt_model` | the dbt model to document |
| `dbt_column` | column to document; null for a model-level description |
| `suggested_description` | the proposed prose |
| `evidence_count` | distinct sessions supporting the suggestion |
| `evidence_sessions` | which sessions — the provenance a reviewer asks for first |

`--min-evidence` (default 3) is the bar. One session is an anecdote: an agent
opens a model's SQL for all sorts of reasons. Repetition across sessions is
what separates "someone looked at this once" from "this keeps costing people
time".

### What it will not do

Each of these is a way a well-meaning suggestion could destroy work:

- **Never overwrites an existing description.** Only absent ones are filled —
  and a `description:` key that is present but empty or null counts as
  existing, because inserting a second one beside it produces a duplicate
  mapping key that loaders resolve back to the empty value.
- **Never touches any key but `description:`.** Tests, columns, and config are
  out of reach.
- **Never documents the wrong object.** The entry is located inside the
  `models:` block and at that sequence's own depth, so a source table or a
  column sharing the model's name cannot be edited in its place.
- **Never leaves `models/**/*.yml`.** `dbt_project.yml`, seeds, and snapshots
  are not searched, so they cannot be edited. Symlinks are refused rather than
  followed — including a symlinked `models/` or any symlinked directory
  beneath it, which would otherwise put files outside the project in reach.
- **Never applies without `--write`,** and never commits.

Descriptions are ordinary prose and may contain colons, quotes, or newlines.
They are emitted as quoted YAML scalars, so a description cannot introduce
keys into the file it lands in.

### Searches that found nothing

`stel suggest opportunities` reads the [MCP query log](#append-only-logs) and
ranks the questions that came back empty (issue #1129). Each becomes a proposal
to add a source or fix processing. It calls no model, changes nothing and files
nothing: the report is for you to decide on.

```bash
stel suggest opportunities                              # print the last 30 days
stel suggest opportunities --output opportunities/2026-12.yml
```

The target needs `mcp_query_log: {enabled: true}`. `--since` and `--until` choose
other days, both included, in UTC. An existing file is not overwritten without
`--force`, since it may hold your review. With a DuckDB warehouse, stop
`stel mcp serve` first: a server that has answered a search holds the file.

Each proposal in the `opportunity_report/v1` file has:

| Field | Meaning |
|---|---|
| `kind` | `new_source` when a keyword search without a filter found nothing, otherwise `processing`. A starting guess, not a finding |
| `evidence` | The log relation, model and `query_fingerprint` to look up, with `people`, `distinct_queries`, `empty_searches`, `days` and `last_empty`. `clear_searches` is how often the question was asked and got a clear result, so 4 of 5 reads differently from 4 of 40 |
| `explanations`, `options` | Why it may have been empty, and what could be done, always including `do-nothing` |
| `review` | A date 30 days out, what to count then, and when the count cannot tell you anything |
| `decision`, `useful` | Yours to fill in: the id of the option you chose, and whether the proposal was worth reading |

Proposals are ordered by most people, then most days, then most searches, then
the most recent, so the same log always gives the same order. At most 20 are
listed, and `not_listed` counts the rest. A period with no signal says so in
`summary`.

**Who sees whose searches** (ADR-0105):

- **A group report shows a question only when at least 3 different people had it
  come back empty.** `--min-people` can raise that and not lower it. The report
  never says whether anything was left out. If fewer than 3 people searched, it
  gives no totals. The same words must have been used, apart from case and
  spacing, so expect a group report to be short or empty.
- **A personal report shows your own signals and is marked `personal`.** You get
  one in a project with `personal: true`, or with `--personal` when you are the
  only person using a project. If the log ever named someone else, the group
  rules apply instead and the report says so.
- **Query text is left out.** `--include-query-text` adds it, in lower case, and
  only with `--output`: it is never printed. The log has text only while
  `capture_query_text` is on. A question can hold anything someone typed, so
  read the file before you commit or send it.
- **Nobody is named.** People are counted by `principal_id`, ignoring case. A
  service identity that several people share counts as one person. One person
  with two different identities counts as two.

**What counts as finding nothing.** A search that was served by a healthy index
and returned no result. Left out as unclear are failed searches, searches a
degraded index answered, rows that contradict themselves, and merged searches
where the group's half failed. A search the group answered counts as answered.
A search that names nobody counts for nobody. An empty result can also mean that
the person was not allowed to see the answer, which the log cannot show.

Not built yet: signals from shared sessions, such as repeated manual steps, and
a report at the review date on whether each accepted proposal worked.

## Serving readiness and coordination

Publication is generation-fenced (issue #152). The active warehouse owns a
per-index serving ledger plus publish/query leases: a publisher acquires an
exclusive fenced claim (and an OS-enforced per-collection lock on the LanceDB
store) before any store mutation, and marks the scope `ready` only after
receipts, index validation, the snapshot generation check, and state
advancement all succeed. Queries take a shared lease that pins the physical
generation and its configuration through query embedding, store search, and
result validation. Private-generation builds allow both existing and new readers
of the old generation, including across activation. In-place publication still
excludes queries and is blocked while any query lease is held.

On warehouses that support held operator connections (BigQuery and MotherDuck),
a serving session shares one durable pin per index across overlapping queries
and short idle periods. Every query validates the pin against the live ledger
before reuse and after store I/O, including current ready/degraded status.
Warm queries need two serving reads and no lease INSERT/DELETE. Initial
admission keeps its full protocol. File-backed DuckDB keeps per-query pins;
one-shot CLI sessions release their pins when they close.

An idle pin is released after 30 seconds, checked every 5 seconds. An in-place
publisher blocked by pins requests a 60-second admission pause and returns a
busy error: retry the run after readers drain. New and reused queries report a
retryable error asking them to wait during that pause; running queries finish
normally. Idle sessions normally release within 35 seconds of their last
completed query, plus warehouse I/O; active queries may take longer. If the
publisher abandons its retry, the pause expires automatically. This deadline
expires only the admission pause, never
a reader's durable pin. Session shutdown also waits for an in-flight worker
to release its own pin, including a worker whose caller already timed out.
See [ADR-0035](adr/0035-session-query-pins-drain-without-expiring-readers.md).

Superseded generations are retired only after query leases drain. If readers
still hold pins at cutover, cleanup is deferred to a later private build; a
stale lease is not silently expired. The unsuffixed legacy collection is never
automatically swept.

Upgrade publisher and serving processes together, after draining existing
leases. Do not mix older cleanup code (which assumes publication excludes all
readers) with the reader-pinning protocol introduced for #473.

There is no timeout-based lease stealing. Recovery clears every pin: terminate
the old publisher and stop or drain all previous query processes for this scope
before confirming `--owner-terminated`, then explicitly reassign authority:

```bash
stel serving status chunk_search     # ledger status, fence, counts, leases
stel serving recover chunk_search --target prod --owner-terminated
```

The claim records who holds it (issue #621): the publisher's host, PID,
process start time and a label, plus a heartbeat the page loop touches once a
page. `status` prints them as the `publisher:` line:

```
publisher:         active: host=dagster_user_code pid=4242, started=2026-10-01T16:02:11Z, label=run-7f3a, last heartbeat 40m00s ago (2026-10-01T16:46:03Z)
```

Set `STEL_PUBLISHER_LABEL` in the publisher's environment to tag the claim --
an orchestrator's run id is the intended value. It is written to the ledger
and printed here, so it is a name, never a secret. A silent heartbeat is not
proof of death: the index build after the last page is one long call with no
page to beat on, so `recover` displays the age and never acts on it.

`recover` proceeds without `--owner-terminated` in one case only: the row
names a publisher in *this* PID namespace on *this* kernel boot, and no
process with that PID and start time exists, which is provable (Linux, via
`/proc`). Every other case is refused, and the refusal says what the ledger
knows about the owner -- host, PID, label, last heartbeat -- so the
confirmation is informed. A matching hostname is not enough on its own, since
two containers can be configured with one; a build inside a container is in
its own PID namespace, so from the host it reads as unknown and the
confirmation stays required (ADR-0019).

**Both commands name what they resolved**, because the ledger alone does not
identify it:

```
target:            prod
warehouse:         bigquery my-proj.stel
store:             primary (lancedb) gs://my-bucket/lancedb
status:            ready
```

`--target` is **required** for `recover`. It advances the fencing token and
marks the scope failed, and a defaulted target is how that lands on the wrong
store: a production incident saw `status` report a clean `unpublished` and
`recover` report success, both against a dev target whose store is a local
directory, while the prod scope stayed stranded (issue #511). Without
`--target` the command refuses and names the target it would have used, so
confirming is one edit.

`status` also distinguishes "this index is unpublished" from "this warehouse
has no row for it". The second prints a `note:` line, because an empty result
rendered as `unpublished` reads as a settled fact about the index rather than
as a lookup against a store that has never heard of it.

Recovery advances the fencing token (so a surviving zombie fails its next
check) and clears leases. It grants nobody publication authority — a new
publisher still claims the scope in the ordinary way. After upgrading to this
contract, run `stel run` once per search index to establish its ledger before
querying.

Activation releases the publish claim in the same statement that names the new
generation, and the publisher then reads the row back. If another publisher
claims in between, the fencing token has moved, but the row still carries the
fencing token of the claim whose activation wrote it (`activated_by_token`), and
that is what tells a landed activation from one that never wrote: the first is reported as the success it
is. A publisher that fails while still holding its claim clears the swapped
publication state; one whose claim has moved on does not, because the state on
the scope may by then be another publisher's (`stel serving recover` clears a
dead claim's swap itself).

Publication logs include batch and index-build memory samples: Linux process
RSS (`rss_bytes`, including native allocations) and Arrow allocator usage
(`arrow_bytes`). RSS is unavailable on platforms without `/proc/self/status`.
Compare samples across batches when diagnosing memory growth. A caught Python
`MemoryError` records `memory_exhausted`; a kernel OOM kill cannot be caught or
write a final log line. Check the container's OOM status externally, terminate
the old owner before recovery, and use the surviving memory samples. Reducing
`batch_size` bounds row payloads, not the native index builder's memory.

A failed or recovered publication does not stop queries when the generation
that was serving them is still sound. A generation build writes to a
collection nothing is reading, so its failure leaves the previously-active
generation correct. An in-place publish writes into the collection the
activation pointer names, and on a store whose writes are each one transaction
over an immutable prior version -- LanceDB and DuckDB both declare this, as
`interruption_safe_mutation` -- an interrupted write leaves that collection
readable with every row either wholly old or wholly new, so the collection is
only staler than the publish meant it to be. In both cases the scope is left
`degraded`: it keeps answering queries, and the recorded
`safe_error_code` stays visible in `stel serving status` so a pipeline that
has been broken for days does not hide behind a working endpoint. The next
successful publish returns it to `ready` with no operator action. A failed
republish is a staleness event, not an outage (issue #617: one failed
incremental publish had refused every query for three weeks while the
generation sat intact).

What a reader gets differs by publish kind. After a failed *generation build*
it is the generation published before it, unchanged. After a failed *in-place*
publish it is the collection as the publish left it: rows whose write landed
carry the new content and the rest the old, and the next successful publish
reconciles the difference. The old generation itself cannot be handed back,
because the write changed it. A reader pins the store's identity for the
collection (LanceDB: table version and row count; DuckDB: row count and
columns), so a failure that landed writes re-pins the ledger's
`active_generation` to what the store now holds, and `stel serving recover`
does the same for a publisher that was killed after a write landed (issue
#850; before it, such a scope reported `degraded` and every query failed with
"does not match its ready generation"). If the collection cannot be read, or
is stamped for another configuration, the scope is left `failed` instead, so
`stel serving status` never reports serving that admission would refuse.

The exception is an in-place publish on a store that does not make that
promise: a failure there may have corrupted what was live, so both pointers
are cleared, the scope becomes `failed`, and queries are refused until a
successful republish. A publisher that is *killed* rather than failing cleanly
leaves no record of its intent, so the claim records it up front: an in-place
claim on such a store clears the activation pointer when it is taken, which is
what lets `stel serving recover` fail closed there while still serving through
a crashed rebuild or a crashed in-place publish on a store that keeps its
collections sound.

While an in-place publish holds the scope its status is `publishing_in_place`
and readers are refused with a retryable "reconciling" error, whatever the
store; `publishing` is the private-generation build, which readers of the live
generation run alongside. `stel serving status` and `stel serving recover`
print a `serving:` line that says in words what a reader gets right now --
which generation, from which collection, degraded or not -- or that they get
nothing, and why.

A generation retains the configuration fingerprint it was published under, so
a rebuild forced by a *configuration change* leaves the old generation
serving only the queries it can still answer correctly: a query issued under
the new configuration is refused (`published under a different
configuration`), because the retained index was never built for it. A
rebuild forced by `--full-refresh`, where the configuration is unchanged,
keeps serving normally.

### Migrating the serving scope

The serving scope is keyed on the *logical* collection. Earlier versions keyed
it on the physical collection, which cannot survive a logical collection having
more than one physical generation behind it: resolving the ledger row would
require already knowing the active generation that row names.

An index published before this change keeps its ledger row and publication
state under the old key, where nothing looks for it. stel treats an index with
unreachable publication state as unpublished, which has two consequences and
the first one bites immediately: **queries fail** ("still has its publication
state under the pre-0.13 serving key") until the index is moved, and the next
run would re-embed it in full. The rows and embeddings are intact throughout.
Move it — once per affected index:

```bash
stel serving migrate-scope chunk_search
```

The command is idempotent; a second run reports nothing to migrate. It is
refused while query leases are outstanding (let readers finish, or run
`stel serving recover`), and refused if the destination scope already holds a
published ledger row rather than picking a winner between two publications.

### Activating a complete generation without re-reading the corpus

A publish that writes every row and then cannot finish — an index build that
fails, a process killed before activation, a read session that ends before
the last page (issue #614) — leaves a private generation in the store that
holds the whole corpus and that nothing serves. The next `stel run` resumes
it (ADR-0005), which is right whenever that run can finish; when the resume
itself cannot finish, the generation stays unserved indefinitely (issue
#615). `stel serving activate` is the operator's way out:

```bash
stel serving activate chunk_search --target prod \
    --generation myproj__prod__chunk_search__g12fbc89e3823 --rows-verified
```

`--generation` names the physical collection, as `stel serving status` and
the store list it. The command reads nothing from the upstream but its schema
and row count. It refuses, before claiming anything, unless the collection
exists, carries this model's configuration fingerprint, and holds no more rows
than the upstream relation. It then assembles the generation's publication
state — its own scope's records, filled in from the serving scope's for keys
it never recorded — re-stamps every record at the current `code_version`, and
refuses, under its claim, if that state names more rows than the collection
holds or any of its keys is absent from the collection (a 1,000-key sample
first, then the exhaustive walk of the collection's ids described below). Only
then does it build any missing indices, swap the state into the serving scope
and activate.
A refusal after the claim is recorded as a failed publish and leaves whatever
was serving still served.

Fewer rows than the upstream, or rows the state does not describe, are not
refusals: both are what the next incremental run reconciles, and both are
reported on a `pending:` line so the operator knows the activated index is
behind. A collection that lacks this week's filings is what every index is
between runs; refusing it would send the operator back to a resume that
re-reads the corpus to add them. The first figure on that line is the upstream
row count minus the collection's — a net difference, since a deletion and an
insertion upstream cancel in it — so it is a lower bound on the staleness,
not a count of the rows the next run will write.

Rows the state does not describe get one piece of bookkeeping, because the
next run could not otherwise find them: stale discovery enumerates *state*
keys that no longer exist upstream, so a row with no state whose upstream key
was later deleted would be served for good. The command walks the collection's
ids and records every such row under a marker fingerprint
(`unverified-by-activation`) that no upstream row can match. The next run then
re-upserts the row, idempotently, if its key still exists upstream, and deletes
it as stale if not; either way the marker is gone after one run. The walk
happens on every activation, not only when the counts differ, because it is
also how the other direction is caught exhaustively: state vouching for rows
the collection does not hold is never tolerated, since the reconciler would
skip those rows for good, and a ghost key and an undescribed row cancel in a
row count. The walk visits every id, so after it the number of rows it marked
differs from the count shortfall by exactly the number of ghost keys, and any
ghost is a refusal.

`--target` is required, as for `recover`. `--rows-verified` is the one claim
the command cannot check and therefore will not make for you: that the rows in
the collection are what the current code would publish, so re-stamping their
state as current is correct. That is true after a release that changed only
what the `code_version` hash reads (the upgrade note under #587 is one), and
false after a change to how rows are embedded or chunked, where the next
incremental run would otherwise have rewritten them. Whatever the state says,
the next incremental run still reconciles against the upstream, so a wrong
assertion costs one cycle of serving stale rows, not a permanent divergence.

Governed indexes (`access: governed`) are supported on stores that declare
strong read-after-write consistency and metadata filtering. Changed governed
records are deleted before their replacement is upserted, so a failed policy
revocation leaves the old row absent rather than queryable. Governed queries
fail closed unless the calling service supplies trusted `policy_filters=` that
constrain every policy-role attribute; they are composed with user filters as
mandatory in-store prefilters and are rejected on public indexes. The
`stel search` CLI serves public indexes only — an interactive flag is not a
trusted authorization context.

This slice still deliberately rejects search-resource tests, full refresh,
online/rebuild schema changes, arbitrary predicate strings, and
adapter-specific index options. Bounded state paging is implemented. Atomic
full replacement and distributed-store fencing remain declared-but-unclaimed
capabilities for any future store that can prove them. These are unsupported
guarantees, not silent best-effort behavior.

## Built-in text preprocessing

Install optional NLP support and a spaCy language model before running the NLP
child-table transforms:

```bash
pip install 'stel[nlp]'
python -m spacy download en_core_web_sm
```

Reference any of these as a Python transform module — no project-local code
needed. Users can override by writing their own `transforms/<name>.py`
(project-local files win over installed packages).

```yaml
- name: post_text_stats
  depends_on: [ref('raw_posts')]
  transform:
    type: python
    module: stel.text.transforms.text_stats   # built-in, ships with stel
    options:
      text_field: body
      emit: [word_count, sentence_count]
```

| Module                                    | What it does                                                                   |
|-------------------------------------------|--------------------------------------------------------------------------------|
| `stel.text.transforms.text_stats`        | Adds `word_count` / `char_count` / `sentence_count` / `paragraph_count`         |
| `stel.text.transforms.clean_encoding`    | Fixes mojibake (UTF-8-as-Latin-1 confusion) via ftfy                            |
| `stel.text.transforms.detect_language`   | Adds a 2-letter ISO language code per row via langdetect                        |
| `stel.text.transforms.count_tokens`      | Adds `token_count` for an OpenAI / Claude-style tokenizer (tiktoken)            |
| `stel.text.transforms.find_duplicates`   | Flags near-duplicate rows via MinHash + LSH (Jaccard threshold configurable)    |
| `stel.text.transforms.redact_pii`        | Detects + redacts PII via Microsoft Presidio (requires `en_core_web_sm` spaCy model) |
| `stel.text.transforms.nlp_tokens`         | Emits one normalized child row per spaCy token                                 |
| `stel.text.transforms.nlp_entities`       | Emits one normalized child row per spaCy named entity                          |
| `stel.text.transforms.link_entities`      | Links entity mentions to canonical IDs by alias table, vector, or fuzzy match  |
| `stel.text.transforms.extract_relations`  | Emits typed relations between entity mentions (deterministic co-occurrence)     |
| `stel.text.transforms.supersede_relations` | Closes the validity interval of a `functional` relation a later, different fact replaced |
| `stel.text.transforms.nlp_document_features` | Rolls the NLP child tables up to one aggregate feature row per document     |
| `stel.text.transforms.document_tone`      | Scores per-document tone from the token table + an operator-owned lexicon      |
| `stel.text.transforms.extract_keyphrases` | Ranks keyphrases per document by n-gram frequency; child table with stable IDs |
| `stel.text.transforms.render_blocks`      | Renders landed block rows (Notion, Confluence, Linear via an EL tool) into one ordered markdown document per page |

All are pure functions importable via `from stel.text import …` if you'd
rather wire them into your own transforms.

The NLP transforms require one upstream table with unique, nonempty document
IDs and a string text column. They use spaCy's batched `nlp.pipe` API and
record provider, package, model, model-version, and language identity on every
output row. Configuration is validated during `stel compile`, before spaCy
or the configured model is loaded.

```yaml
- name: document_entities
  depends_on: [ref('raw_documents')]
  transform:
    type: python
    module: stel.text.transforms.nlp_entities
    options:
      document_id_field: document_id
      text_field: text
      model: en_core_web_sm
      language: en
      batch_size: 32
      include_fields: [publisher, published_at]
      include_text: false
```

`nlp_tokens` emits stable `token_id`, document/token/sentence indexes, character
offsets, token text, lemma, POS/tag values, and stop/alpha flags.
`nlp_entities` emits stable `entity_id`, document/entity/sentence indexes,
character offsets, label, and nullable confidence. Matched `entity_text` is
excluded unless `include_text: true` is explicit. Source columns are also
excluded unless named in `include_fields`, and the raw text and document-ID
source fields cannot be repeated through that option. See
`examples/economic_nlp/` for a complete economic-document pipeline.

### NLP providers and language routing

`provider:` names an entry in the NLP provider registry (`spacy` ships). Each
provider declares which capabilities it can emit (`tokens`, `lemmas`, `pos`,
`entities`, `sentences`, `confidence`) and, when known, which languages it
supports. `nlp_tokens` needs tokens, lemmas and POS; `nlp_entities` needs
entities. An unknown provider, a missing capability or an unsupported language
is a `stel compile` error, before any source is read or model loaded. Whether a
model is installed, and which language it reports, is checked when it loads,
with the install command in the error. stel never downloads a model.

To find that out before a run, `stel compile --check-models` asks each route's
provider, without loading the model, whether it is installed and reports the
route's language. spaCy reads the package's (or model directory's) `meta.json`.
Each route is listed as `ready`, `problem` or `unchecked` (a provider with no
model check, whose model is still checked when it loads); any `problem` exits 2:

```
Model preflight:
  problem   model 'document_tokens' route 'de': spacy model 'de_core_news_sm' (de): spaCy model 'de_core_news_sm' is not installed. Run: python -m spacy download de_core_news_sm
Error: 1 model(s) not ready; each line marked 'problem' under Model preflight says how to fix it
```

Plain `stel compile` does not run it, so it never imports spaCy or another
extra; the check needs the extra installed.

A separately packaged provider registers through the `stel.nlp_providers.v1`
entry-point group (the entry-point name is the provider name; the target is an
`NLPProviderRegistration`). Duplicate names, a plugin claiming `spacy`, and a
plugin that fails to import fail the run naming the distribution. See
[ADR-0064](adr/0064-nlp-providers-register-declared-capabilities-and-languages-route-explicitly.md).

For a mixed-language corpus, replace the single `provider`/`model`/`language`
with `language_routing`:

```yaml
options:
  document_id_field: document_id
  text_field: text
  language_routing:
    language_field: lang        # optional; omit to detect from the text
    routes:
      en: {provider: spacy, model: en_core_web_sm}
      de: {provider: spacy, model: de_core_news_sm}
      zh-cn: {provider: spacy, model: zh_core_web_sm, language: zh}
    on_undetected: skip         # fail (default) | skip | fallback
    on_unrouted: fallback       # fail (default) | skip | fallback
    fallback: {provider: spacy, model: xx_ent_wiki_sm, language: xx}
```

- A document's language is the `language_field` value (null or blank is
  undetected) or, without the field, `detect_language` (the `text` extra;
  deterministic, and text under 10 characters is undetected). Codes are
  lowercased with `-` as the separator.
- A route key matches the exact code, then its primary subtag (`zh-tw` uses the
  `zh` route when there is no `zh-tw`). `language` on a route is the language
  the model must report and defaults to the key's primary subtag; the fallback
  must state it.
- `fail` stops the run, naming the document ID and language but never its text,
  before any model loads. `skip` emits no rows for the document. `fallback`
  uses the one `fallback` route, which is required when either policy says
  `fallback` and rejected otherwise.
- `language_routing` cannot be combined with `provider`, `model`, `language` or
  `disable`: those live on each route.
- Each distinct route loads once and runs over its documents as one batch;
  output keeps input order. Rows carry the five identity columns of the model
  that analyzed them plus `nlp_route` (the matched key, or `fallback`),
  `nlp_input_language` (the language routing acted on, null when none) and
  `nlp_language_source` (`declared` or `detected`). Without `language_routing`
  those three columns are not added. A column of that name cannot be projected
  through `include_fields`.

### Entity linking to canonical identifiers

`link_entities` resolves entity mentions (for example `nlp_entities` output
with `include_text: true`) to canonical identifiers — CIK numbers, tickers,
agency IDs, country codes, or project-defined keys — through an operator-owned
alias table. It needs no optional extra, no network access, and no credentials.

```yaml
- name: entity_links
  depends_on: [ref('document_entities'), ref('entity_aliases')]
  transform:
    type: python
    module: stel.text.transforms.link_entities
    options:
      mentions: document_entities
      aliases: entity_aliases
      match_methods: [exact, normalized]
      on_ambiguity: keep
```

The alias model supplies `alias`, `entity_namespace`, and `canonical_id`
columns (names configurable). Matching is deterministic: `exact` compares the
mention text as-is; `normalized` applies NFKC + casefold + whitespace collapse.
Methods run in configured order and the first method that produces candidates
for a namespace wins that namespace. Every mention yields explicit rows —
`matched` (one canonical ID in a namespace), `ambiguous` (one row per
candidate, never a silent guess), or `unmatched` — and `on_ambiguity: error`
fails the run instead. Each row records a stable `entity_link_id`, the
resolver identity and version, a `match_score` reserved for future
score-producing resolvers, and an `alias_set_version` fingerprint of the whole
alias table so alias edits are visible downstream. Mention text is not
retained unless `include_mention_text: true` is explicit, and `include_fields`
follows the same allow-list rules as the NLP transforms. The `mentions:` and
`aliases:` values must name exactly the models in `depends_on`; a misspelled or
stale reference is rejected during `stel compile`, before any model is
materialized. See `examples/economic_entity_links/` for a runnable pipeline.

#### Sourcing the alias table from a declared vocabulary

`aliases: vocab.<name>` reads a project-declared vocabulary (issue #627)
instead of an upstream model — a preferred label becomes the canonical ID,
and both the label itself and every declared alternative label become
matchable alias text:

```yaml
- name: entity_links
  depends_on: [ref('document_entities')]   # no aliases model to depend on
  transform:
    type: python
    module: stel.text.transforms.link_entities
    options:
      mentions: document_entities
      aliases: vocab.sector
```

This is an additional source, not a replacement: a plain model name keeps
working exactly as before, and only `resolver: alias_table` accepts the
`vocab.` syntax — `vector_similarity` and `fuzzy` need vectors or free alias
text a vocabulary's closed term list cannot supply. The vocabulary's own name
becomes every row's `entity_namespace` (a `Vocabulary` has no namespace
concept of its own), and an unknown vocabulary name is rejected during `stel
compile`, the same as a misspelled model reference. Because a vocabulary is
project config rather than a warehouse table, there is no reference table to
detect an edit against: changing a vocabulary's terms requires
`--full-refresh` to re-link, where a hand-maintained alias table's edit is
picked up incrementally. `ALIAS_RESOLVER_VERSION` changed when this shipped,
so link rows already materialized against a hand-maintained table are
recomputed once regardless of which source a model uses.

#### Names that are also ordinary words

Some names are also common words. A ticker table with `LOW`, `NOW` or `ALL` in
it links every sentence that says "low", "now" or "all", because `normalized`
ignores case. `match_methods: [exact]` stops most of that and leaves an
upper-case heading such as `52-WEEK LOW REACHED`. Two groups of options deal
with it, for `resolver: alias_table` only. All are off unless declared.

```yaml
- name: entity_links
  depends_on: [ref('document_entities'), ref('entity_aliases'), ref('documents')]
  transform:
    type: python
    module: stel.text.transforms.link_entities
    options:
      mentions: document_entities
      aliases: entity_aliases
      namespace_rules:
        ticker:                    # an `entity_namespace` of the alias table
          match_methods: [exact]
          ordinary_word_guard: require_context
          min_alias_chars: 2
      context_markers:
        prefixes: ["$", "NYSE:", "NYSE: "]
        parentheses: true
        documents: documents       # the model the mentions were detected in
```

**Match rules per namespace.** `namespace_rules` sets `match_methods`,
`case_sensitive`, `ordinary_word_guard` and `min_alias_chars` for one
`entity_namespace`. Each may also be set on the model, and a namespace takes the
model's value for what its rule leaves out. `case_sensitive: true` keeps case in
`normalized`, which still folds width and whitespace. With `aliases:
vocab.<name>` the only namespace is the vocabulary's name, and a rule for another
is refused by `stel compile`. The namespaces of an alias table are rows, so a
misspelled one there has no effect.

**The guard.** An alias is flagged when the whole of it is in the word list, or
when it has fewer than `min_alias_chars` characters. `Now Foods` is not flagged.

| `ordinary_word_guard` | Effect |
|---|---|
| `off` (default) | None |
| `warn` | Changes no link. `stel plan` names the flagged aliases of a vocabulary, and a run that links documents names them in its log, for an alias table too |
| `require_context` | A mention of a flagged alias links only with one of the two kinds of evidence below. Otherwise it is held back |

Evidence is one of:

- **A marker you declared, beside this mention.** `prefixes` are compared as
  written, so `NYSE:` does not cover `NYSE: LOW`; declare both. `parentheses:
  true` accepts `(LOW)` directly after another detected mention that is not
  itself flagged, as in `Lowe's Companies (LOW)`.
- **Another name of the same entity, in the same document.** Another mention must
  resolve to the same `canonical_id` in the same namespace, through an alias
  that is not flagged and has one meaning. `Lowe's` anywhere in a document lets
  its `LOW` link, and with `normalized` its "low" too, so use `exact` for codes.

A flagged mention is never evidence for another one, even when a marker let it
link.

A marker inside the mention's own text (`$LOW`) needs nothing more, and is taken
off before the lookup. To read the text around a mention, `documents` names the
model that has it, one row per document (`documents_id_field`, default
`document_id`; `documents_text_field`, default `text`). It goes in `depends_on`.
`start_field` and `end_field` must be offsets into that text. If a mention is not
at its offsets, the run logs how many are not, and no marker is read for them.
The model is read whole, as an alias table is. In an incremental model, an edited
document re-links that document only.

**What a held-back mention looks like.** `require_context` adds two columns to
the table, `status_reason` and `held_canonical_id`:

| Column | Held back | Any other row |
|---|---|---|
| `status` | `ambiguous` | as before |
| `canonical_id` | null | as before |
| `status_reason` | `ordinary_word_without_context` or `short_alias_without_context` | null |
| `held_canonical_id` | the ID it would have linked to, one row per candidate | null |

`canonical_id` is null so that a reader that keeps `ambiguous` rows, such as a
star map or `link_namespace_counts`, does not count the entity. To count what was
held back, group by `status_reason`. `on_ambiguity: error` does not fail on these
rows; it is for a mention with several candidates.

**The word list.** The bundled list is English: about 1,500 words written by hand
for stel, under stel's MIT licence. `ordinary_words: words/de.txt` replaces it
with a UTF-8 file in the project, one entry per line, without regard to case; a
line that starts with `#` is a comment. The list is part of the model's
`code_version` under `require_context`, so an edited entry re-links the model.

Declaring any of these options changes the model's `code_version`, so it
re-links once. On an incremental table that already exists, `require_context`
also adds columns: run it with `--full-refresh`, or set `on_schema_change:
append_new_columns`. A model that declares none of them is unchanged.

`stel plan` prints one line for each model with a guard, and `plan.json` has the
same in `alias_guard`:

```
  ordinary-word guard (require_context): 2 of 4 aliases in vocab.ticker flagged: LOW, NOW
  ordinary-word guard (warn): aliases in entity_aliases not counted, because they are rows of a model and a plan reads no model table
```

#### Matching by similarity

The resolver is selected by the `resolver:` option, defaulting to `alias_table`
(above). Set `resolver: vector_similarity` to link by embedding similarity
instead: `mention_vector_field` and `alias_vector_field` name precomputed vector
columns — produced upstream by the ordinary `embed` model kind — and each
mention resolves to alias candidates whose `metric` similarity (`cosine`,
`dot`, or `euclidean`) is at or above `threshold`, with the score written to
`match_score`. Candidates within `ambiguity_margin` of a namespace's top score
are `ambiguous` rather than silently arg-maxed. Because the vectors are computed
by the `embed` kind, credentials and provider batching stay in that executor and
this resolver remains an offline transform; the mention/status/privacy contract
and output schema are identical to the alias-table resolver. Vectors from
different embedding models occupy unrelated spaces, so when both sides carry the
`embed` kind's `embedding_config_hash` a mismatch fails the run rather than
emitting meaningless links (`embedding_config_hash_field: null` bypasses the
check). See `examples/economic_entity_links_embeddings/` for a runnable,
credential-free pipeline using the built-in `deterministic` embedding provider.

Set `resolver: fuzzy` to match mention text against alias text by deterministic
string similarity — the option to reach for when surface forms vary (spelling
variants, legal suffixes, reordered words) but you have no embeddings. `metric`
selects `trigram_dice` (character-trigram Dice, default; robust to typos and
suffixes) or `jaccard_token` (whitespace-token Jaccard; suits reordered
multi-word names); both are in `[0, 1]`. A mention resolves to alias candidates
whose similarity is at or above the required `threshold`, with the score written
to `match_score`; `ambiguity_margin` and the `matched`/`ambiguous`/`unmatched`
statuses behave exactly as for `vector_similarity`. Matching is case- and
width-insensitive by default (`normalize: false` scores the raw surface forms).
Like `alias_table` it needs no optional extra, no network access, and no
credentials — the similarity math is pure and deterministic, so identical
inputs always produce identical links.

All three resolvers support `materialization: incremental`: parents are the
documents in the `mentions` model and the `aliases` model is a whole-table
reference input, so an unchanged corpus re-links nothing while any alias-table
edit re-links every document (child rows are keyed by `entity_link_id`). The
example projects materialize incrementally.

To join documentary evidence to governed structured metrics, project matched
links into the agent-context `context_entity_links` grain (see
[agent-context](architecture/agent-context-v1.md)) with
`stel.agent_context.project_entity_link`: the `canonical_id` becomes the row's
`entity_key`, so a governed metric keyed on the same namespace/name/canonical id
resolves to the identical `entity_id` — the cross-plane join key. Record the
resolver identity with `entity_link_method(resolver, resolver_version)`.

### Relation extraction

`extract_relations` emits a child table of relations between the entity mentions
in a document (for example `nlp_entities` output), one row per related pair. It
keeps three kinds of relationship strictly distinguishable via the `method`
column so a consumer never mistakes proximity for a semantic assertion:
`co_occurrence` (proximity), `rule` (deterministic typed rules), and
`model_assertion` (a learned/LLM extractor). All three ship: `co_occurrence` and
`rule` are deterministic and offline, and `model_assertion` calls a governed
inference provider through the same registry seam.

```yaml
- name: document_relations
  depends_on: [ref('document_entities')]
  transform:
    type: python
    module: stel.text.transforms.extract_relations
    options:
      mentions: document_entities
      scope: sentence          # or `window` with `max_char_gap`
      relation_type: co_occurs_with
      labels: [ORG, GPE]       # optional: only these labels participate
  materialization: incremental
```

Two mentions co-occur when they share a sentence (`scope: sentence`, requires a
non-null `sentence_index`) or fall within `max_char_gap` characters
(`scope: window`). Co-occurrence is symmetric, so each unordered pair yields one
row with `directed: false`; the subject is the earlier-positioned mention and
the object the later one, giving every pair a stable orientation and
`relation_id`. Every row records the `relation_type`, the `method`, a `status`
(`asserted` for the deterministic extractors; `ambiguous`/`no_relation` are
reserved for learned extractors), a `confidence` (null for the deterministic
extractors), the subject/object mention IDs and offsets, the participating
labels, and the extractor identity and version. Evidence text is withheld unless
`include_mention_text: true` (and then the mentions model must carry it via the
NLP transform's `include_text: true`).

Set `extractor: rule` for **directed, typed** relations instead of symmetric
proximity. Each rule asserts a `relation_type` from a subject mention of one
label to an object mention of another when the two co-occur in scope; the
distinct `relation_type` values across the rules are exactly the relations the
model can emit (schema-controlled), and the subject/object orientation follows
the rule rather than text position. The rules are deterministic and offline —
no provider, no network.

```yaml
- name: document_typed_relations
  depends_on: [ref('document_entities')]
  transform:
    type: python
    module: stel.text.transforms.extract_relations
    options:
      mentions: document_entities
      extractor: rule
      scope: sentence
      rules:
        - {subject_label: ORG, object_label: GPE, relation_type: references_geography}
        - {subject_label: ORG, object_label: MONEY, relation_type: references_amount}
  materialization: incremental
```

Set `extractor: model_assertion` for a **learned/LLM** extractor. Per document it
asks a governed inference provider whether one of the schema-controlled
`relation_types` holds between each in-scope candidate pair, with a `confidence`;
assertions at/above `threshold` are `asserted`, below are `no_relation`, and a
pair the model maps to conflicting types is `ambiguous`. The `relation_types`
list is the allow-list — the model may only assert those, enforced in the prompt
and re-validated (out-of-list or hallucinated mention pairs are dropped). It runs
through the same shared inference core as the `llm:` kind (caching, retries), so
the model requires `transform.uses_llm: true` and resolves provider, model, and
credentials from the profile's `llm:` block only — never from project YAML.
Switching the provider or model reprocesses the table (the model identity folds
into the code version). Evidence text and provider responses never enter
artifacts.

```yaml
- name: document_relations_llm
  depends_on: [ref('document_entities')]   # entities must carry text (include_text: true)
  transform:
    type: python
    module: stel.text.transforms.extract_relations
    uses_llm: true
    options:
      mentions: document_entities
      extractor: model_assertion
      relation_types: [acquired, subsidiary_of, references_geography]
      threshold: 0.6
  materialization: incremental
```

Relations materialize incrementally on the same one-to-many path as the other
child tables: a changed document re-derives exactly its relation rows. See
`examples/economic_nlp/` for runnable co-occurrence and rule pipelines.

#### Checking relation types against a declaration

`relation_type` is otherwise a free string: nothing stops two rules in one
project from asserting `owns` and `owned_by` for the same fact, or a
`model_assertion` model's `relation_types` from naming something no other
model agrees on (issue #626).

A project's `classes:`/`relations:` block — alongside `vocabularies:` — opts
a project into checking its `rule` and `model_assertion` models against a
declared domain/range:

```yaml
# stel_project.yml
classes:
  - company
  - country
  - {name: bank, subclass_of: company}
relations:
  - name: located_in
    subject_class: company
    object_class: country
```

At compile time, a `rule` extractor's `relation_type` and
`subject_label`/`object_label` must match a declared pairing, or be subclasses
of its corresponding domain and range;
a `model_assertion` model's `relation_types` must each be a declared relation
name. Either failure names the model and the declared alternatives. The same
`name` may repeat with a different pairing — `located_in` can hold for both
`company -> country` and `person -> country` — so a relation type is not
required to be monomorphic.

A class can declare one `subclass_of` parent, which must be another declared
class. Ancestry is transitive: a bank subclass of company is accepted anywhere
a company is allowed. Unknown parents, repeated names and cycles fail project
validation before discovery or warehouse access. Bare names retain their flat
behavior. Class ancestry is separate from a vocabulary term's `broader` chain;
the latter does not imply class inheritance. MCP class scopes include terms
declared in descendant classes, and concept-cloud nodes show the declared class
followed by its ancestors.

A relation may also declare `functional: true` (one current object per subject),
which `supersede_relations` acts on; every pairing of one name must agree. See
[Validity intervals and supersession](#validity-intervals-and-supersession).

##### Relation characteristics

`inverse_of`, `symmetric` and `transitive` say what a relation type means, so
`owns` and `owned_by` stop being two row types for one fact (issue #775):

```yaml
relations:
  - {name: owns, subject_class: company, object_class: asset}
  - {name: owned_by, subject_class: asset, object_class: company, inverse_of: owns}
  - {name: partners_with, subject_class: company, object_class: company, symmetric: true}
```

- `inverse_of: B` on `A` says `A(x, y)` holds exactly when `B(y, x)` does. Either
  side may declare it; the other is inferred, and a relation has at most one
  inverse. The first-declared name of the pair is canonical, so reordering the
  YAML keys never changes it, but reordering the `relations:` list does.
- Each pairing of `A` needs its mirror (subject and object classes swapped) under
  `B`. A pair that does not mirror fails compile, as does an inverse that names
  an undeclared relation, itself, or a second partner.
- `symmetric: true` says the fact reads the same either way; every pairing needs
  its mirror under the same name. It cannot be combined with `inverse_of`.
- `transitive: true` is metadata for a downstream graph or traversal; stel
  computes no closure. An inverse pair must agree on it.
- Like `functional`, each is a property of the name, so every pairing of one name
  must agree. A `functional` relation cannot be an inverse or symmetric, because
  re-orienting a row would move its subject, which supersession keys on.

`extract_relations` stores an inverse assertion as its canonical partner with
subject and object swapped, and a symmetric relation with the earlier mention as
subject and `directed: false`, so graph export treats it as undirected. When a project declares any inverse or symmetric relation, the relation
table gains an `asserted_type` column holding the type the extractor asserted,
beside the canonical `relation_type`. If one document asserts both `owns` and
`owned_by` for the same pair, they become one row (the higher `confidence` wins;
the first on a tie). A project declaring none gets neither the re-orientation nor
the column, so an incremental relation table sees no schema change.

The orientation (each inverse's canonical name and the symmetric set) is part of
an `extract_relations` model's `code_version`, so adding or changing `inverse_of`
or `symmetric`, or reordering an inverse pair, reprocesses that model's rows.
`transitive` changes no row and does not.

Orientation is per document, by mention position. Merging a symmetric fact
across documents by entity is a downstream step over the linked entities.

A project that declares neither `classes:` nor `relations:` is unaffected:
this adds a constraint only where one exists, never a new requirement, and
the `co_occurrence` extractor (whose `relation_type` is a single operator
label, not a typed pairing) is never checked against it.

That path classifies parents from a **streamed** read of the parent table,
keeping one digest per row rather than the row, and then reads back only the
parents that changed (issue #385). Peak memory therefore follows the change
set rather than the corpus, and an incremental transform requires its adapter
to advertise `STREAMING_TABULAR_READS`. What invalidates a parent is
unchanged — every column still participates, order still does not matter, and
repeated rows still count.

### Validity intervals and supersession

A fact is true for a window: "the Fed is in a hiking cycle", "the issuer
guides revenue up". Every relation row carries the interval it holds over, so
a later document that contradicts it is a different row with its own
interval, not an overwrite and not an unexplained duplicate (issue #766,
[ADR-0056](adr/0056-supersession-is-a-full-step-over-the-relation-table.md)).

**The extractor stamps the interval's start, when asked.** Naming a mentions
column makes `extract_relations` write the matching UTC timestamp columns:
`effective_date_field` adds `valid_from` and `valid_to`, and
`observed_at_field` adds `observed_at`.

```yaml
options:
  mentions: document_entities
  effective_date_field: filed_at   # the document's effective date -> valid_from
  observed_at_field: ingested_at   # when the document was observed -> observed_at
```

Each is read per document, never from the clock, so a rerun republishes
identical rows and `relation_id` does not change. A date reads as midnight UTC
and a naive datetime as UTC; a text column is refused, because `03/04` has two
readings. A document's mentions must agree on the value (a null on some rows
is filled from the others, two different values are an error that names the
column and the document). A document with no value on any mention gets a null
`valid_from`, meaning *unknown*: stel does not guess a start. `valid_to` is
always null from the extractor, because closing an interval needs a second
document. A model that names neither field writes none of these columns and is
unchanged by this feature.

Naming a field on an existing incremental model adds columns to its table,
which a run refuses ("Schema change on incremental table") rather than guess.
Rebuild it with `stel run --select <model> --full-refresh`, which reprocesses
every document and stamps them together; for a `model_assertion` model that is
a re-extraction, so check the provider cache and budget first.

**Supersession is a separate, full step.** Declare which relation types hold
one object per subject with `functional: true` on the relation, then add a
`supersede_relations` model over the relation table and the entity links:

```yaml
# stel_project.yml
classes: [company, city]
relations:
  - {name: headquartered_in, subject_class: company, object_class: city, functional: true}
```

```yaml
- name: current_relations
  depends_on: [ref('document_typed_relations'), ref('entity_links')]
  transform:
    type: python
    module: stel.text.transforms.supersede_relations
    options:
      relations: document_typed_relations
      entity_links: entity_links
  materialization: full
```

A functional fact is keyed by its relation type and the *entity* its subject
mention linked to (the matched link, so two spellings of one company are one
subject). It is closed at the earliest strictly later `valid_from` among facts
of the same key that name a *different* object entity: `valid_to` is set to
that instant and `superseded_by` to that row's `relation_id`. No row is ever
deleted. Details worth knowing:

- Restating the same object closes nothing (corroboration is not change), and
  every restatement before a change is closed by that change.
- Different objects asserted at the same `valid_from` stay open together,
  since nothing orders them; the run log counts them.
- Only `asserted` rows whose two mentions resolve to a matched entity take
  part. The rest pass through unchanged and are counted in the run log.
- It fails, rather than guess, when a mention is matched to two entities, when
  a functional row has no `valid_from`, when a column is missing, or when a
  functional relation type is emitted by the undirected `co_occurrence`
  extractor (also caught at compile). A `supersede_relations` model with no
  `functional: true` relation declared fails at compile.
- It recomputes from the whole table each run, so a forced reprocess of the
  extractor gives the same intervals, and incremental extractor runs keep the
  rows (and so the closed intervals) of unchanged documents. Read closed facts
  from this model's table: the extractor's own `valid_to` stays null.

**Reading as of an instant.** An interval is half-open, `[valid_from,
valid_to)`: at the instant a newer fact begins, only the newer fact holds.

```python
from datetime import UTC, datetime
from stel.relation_validity import relations_as_of

held = relations_as_of(
    frame,                       # current_relations read through the adapter
    datetime(2024, 6, 1, tzinfo=UTC),
    include_unknown_validity=False,  # rows with no valid_from claim no instant
)
```

Status is not filtered, so combine with `status == 'asserted'` for only the
facts an extractor stood behind. The same predicate in SQL is
`valid_from <= :t AND (valid_to IS NULL OR :t < valid_to)`.

`stel graph-export` carries the interval on each edge (see
[Graph export](#graph-export)). Bitemporal belief ("what did we think on date
X") is not asked of this table: `observed_at` is stamped but takes no part in
the interval logic.

### Document-level aggregate features

`nlp_document_features` rolls the token, entity, and entity-link child tables
back up to one row per document, so downstream dbt models and classic ML do not
each reimplement the same aggregation. It needs no optional extra — it reads
tables, not text.

```yaml
- name: document_features
  depends_on:
    [ref('document_tokens'), ref('document_entities'), ref('entity_links'),
     ref('raw_documents')]
  transform:
    type: python
    module: stel.text.transforms.nlp_document_features
    options:
      tokens: document_tokens        # required — the aggregation spine
      entities: document_entities    # optional
      links: entity_links            # optional
      documents: raw_documents       # optional — row universe + metadata
      documents_id_field: economic_id
      pos_counts: [NOUN, PROPN]
      entity_label_counts: [ORG, GPE]
      link_namespace_counts: [agency, iso3166]
      include_fields: [publisher, published_at]
```

Base features come from `emit:`, which defaults to every feature the configured
dependencies support: `token_count`, `sentence_count`, `entity_count`,
`unique_lemma_count`, `lexical_diversity`, `stop_ratio`, and `alpha_ratio`.
Naming a feature that its dependency is missing — `entity_count` with no
`entities:` — is a compile-time error rather than a silent null.

Every other rollup is an explicit list, so the output schema is fixed at compile
time and never depends on what happens to be in the warehouse:

| Option | Column pattern | Meaning |
|---|---|---|
| `pos_counts` | `pos_noun_count` | tokens with that POS |
| `pos_ratios` | `pos_noun_ratio` | that count over `token_count` |
| `entity_label_counts` | `entity_org_count` | entities with that label |
| `link_namespace_counts` | `linked_agency_count` | distinct canonical IDs in that namespace |
| `link_status_counts` | `link_ambiguous_count` | mentions with that link status |

Conventions worth knowing:

- Ratios divide by `token_count`, which counts the rows in the token table —
  space tokens are excluded unless that table was built with `include_space`.
- A document with no tokens has counts of `0` and ratios of `null`; ratios are
  undefined at a zero denominator, never `0` or `NaN`.
- `sentence_count` is `null`, not `0`, when the pipeline had no parser and every
  `sentence_index` is null. A configured POS or label a document never uses is
  `0`, not null.
- With a `documents:` dependency the parent table defines which documents get a
  row, so empty documents still appear and a stale child row for a document that
  no longer exists is excluded rather than resurrecting it. Without that
  dependency, only documents present in the token table get a row.
- Identity columns pass through per document. If one document's child rows
  disagree on `nlp_model`/`nlp_model_version` — or tokens and entities disagree
  with each other — the run fails rather than claim a single reproducible
  identity.

No document, token, or entity text reaches the output. Counting distinct lemmas
is not retaining them, and `include_fields` allow-lists parent metadata only.

### Document tone / sentiment

`document_tone` scores per-document tone by matching the token table against an
operator-owned tone lexicon. It is deterministic and reads tables, not text, so
it needs no optional extra and no LLM — a general sentiment score is never
presented as an economic fact. The lexicon is a normal upstream model (rows of
`term`, `category`, optional `weight`), exactly like the entity-linking alias
table.

```yaml
- name: document_tone
  depends_on: [ref('document_tokens'), ref('tone_lexicon')]
  transform:
    type: python
    module: stel.text.transforms.document_tone
    options:
      tokens: document_tokens      # the token child table
      lexicon: tone_lexicon        # operator-owned term/category/weight table
      match_field: lemma           # token column matched (case-insensitively)
      language: en
      emit: [positive, negative, uncertainty, hawkish, dovish]
      include_fields: [publisher, published_at]
```

`emit` is an explicit list of lexicon categories, so the output schema is fixed
at compile time regardless of the lexicon rows in the warehouse. Each emitted
category `c` produces `c_score` and `c_hits`; general polarity
(`positive`/`negative`) and domain signals (`uncertainty`, `hawkish`/`dovish`, …)
are just different categories in the lexicon, so they stay separate by
construction.

Conventions worth knowing:

- A category score is the sum of matched term weights normalized by
  `token_count`; `coverage` is `matched_token_count / token_count`. Both are
  `null` when there is too little text (below `min_tokens`, `status` is
  `insufficient_text`), never a misleading `0`.
- With `negation` on (the default), a matched term preceded by a negator within
  a bounded same-sentence window flips its contribution; `*_hits` still counts
  the raw match. Negators are configurable for non-English lexicons.
- The lexicon's content is fingerprinted as `lexicon_version`, so an edit is
  visible to downstream invalidation without retaining the lexicon. `scorer` and
  `scorer_version` identify the deterministic path so a future learned scorer can
  be added without a schema change.
- Tokens whose `nlp_language` disagrees with the configured `language` fail the
  run rather than being scored against the wrong lexicon.
- No document text or matched phrases reach the output; `include_fields`
  allow-lists parent metadata (publisher, release date) so tone joins to them on
  the same row.

### Keyphrase extraction

`extract_keyphrases` ranks per-document keyphrases by normalized n-gram
frequency from the NLP token child table. No IDF, no learned model, no optional
extra — the same token table and the same options always produce the same ranked
list.

```yaml
- name: document_keyphrases
  depends_on: [ref('document_tokens')]
  transform:
    type: python
    module: stel.text.transforms.extract_keyphrases
    options:
      tokens: document_tokens     # the token child table
      language: en
      min_phrase_length: 1        # minimum tokens per candidate phrase
      max_phrase_length: 3        # maximum tokens per candidate phrase
      top_k: 15                   # phrases to keep per document
      # include_phrase_text: true # opt-in: phrase text is a verbatim excerpt
```

The output is a child table with one row per `(document_id, phrase_lemma)`:

| column | notes |
|--------|-------|
| `phrase_id` | stable hash of `(document_id, phrase_lemma)` |
| `rank` | 1-indexed position within the document |
| `score` | occurrence count / total candidate n-grams in the document |
| `phrase_lemma` | space-joined lemmas |
| `phrase_length` | token count |
| `token_start` / `token_end` | first occurrence offsets (token indexes) |
| `sentence_index` | sentence of first occurrence |
| `phrase_text` | surface form — present only when `include_phrase_text: true` |
| `extractor` / `extractor_version` | `ngram_freq` / `1` |
| `nlp_provider` … `nlp_language` | 5 NLP identity columns from the token table |

Conventions worth knowing:

- Candidates are contiguous lemma n-grams within sentence boundaries. Boundary
  tokens (first and last) must not be stop words and must not carry a POS tag in
  the configurable `stop_pos` set (default: `PUNCT`, `SPACE`, `NUM`, `SYM`, `X`);
  interior tokens are unrestricted, so "rate of return" is a valid 3-gram.
- Score is normalized term frequency: occurrence count / total candidate n-gram
  count in the document. Rank tie-breaking is alphabetic on `phrase_lemma` for
  deterministic output regardless of corpus order.
- Multi-token extraction (`max_phrase_length > 1`) requires sentence boundaries
  (`sentence_index` non-null). Rebuild the token table with a spaCy pipeline that
  includes the sentencizer or dependency parser, or set `max_phrase_length: 1` to
  restrict to unigrams.
- **Phrase text is opt-in.** `include_phrase_text: true` emits the `phrase_text`
  column using the `token_text` values already in the token table. Phrase text is
  a verbatim excerpt of the source document and may contain sensitive content —
  the default keeps it out of the output.
- `extract_keyphrases` supports `declared_incremental_contract` with
  `parent_key="document_id"` and `child_key="phrase_id"`, consistent with
  `nlp_tokens` and `nlp_entities`.

**PII setup** — `redact_pii` uses spaCy under the hood. First-time install:

```bash
python -m spacy download en_core_web_sm
```

Without the model, calls into `redact_pii` raise a clear `PIIError` pointing
at this command. stel never downloads or installs the model itself, so a run
that is offline or locked down fails the same way.

For a customer-facing relation, use an allow-list projection:

```yaml
- name: redacted_tickets
  depends_on: [ref('raw_tickets')]
  transform:
    type: python
    module: stel.text.transforms.redact_pii
    options:
      text_field: summary
      output_field: summary_redacted
      entities_field: pii_entities
      keep_fields: [ticket_id, summary_redacted, pii_entities]
```

`entities_field` stores type, offsets, and confidence by default; it does not
store the matched substring. `include_raw_text: true` opts back into raw PII
evidence and makes that output sensitive. When `output_field` differs from
`text_field`, the original text is dropped unless `retain_input_text: true` is
set. `keep_fields` and `drop_fields` are mutually exclusive, and unknown
projection fields fail loudly. Other upstream columns are otherwise retained,
so use `keep_fields` for a relation that must exclude names, email addresses,
or other sensitive source columns.

## Classification eval models

An `eval:` model scores a classifier against labelled ground truth and
publishes metric rows. It reads two relations that already exist, so it costs
no inference and is cheap enough to run on every change.

It answers a different question from the surfaces beside it. `golden` compares
to expected rows and fails on any mismatch — "is this exactly right", a
pass/fail gate that cannot tell you *how* wrong. `stel eval` scores ranked
document lists for **retrieval**. This scores predicted labels, which is what a
prompt or model change actually raises: did per-label recall move, and which
labels regressed.

```yaml
- name: signal_eval
  eval:
    kind: classification
    predictions: ref('signals')          # the model under test
    predicted_field: signal
    expected: ref('signals_labeled')     # ground truth
    expected_field: expected_signal
    key: chunk_id                        # joins the two
  tests:
    - min_metric: { metric: recall, label: churn_risk, min: 0.70 }
```

`min_metric` reads the **latest evaluation only** (the rows sharing the newest
`evaluated_at`). An incremental eval keeps one metric set per predictions
version — that history is the point — but a gate must read the classifier's
current state, not the worst it has ever been: aggregating history would fail
forever after one bad version, and a stale row could satisfy the existence
check for a label the current version no longer reports. An absent metric row
in the latest evaluation fails the test.

Output is **long format** — one row per metric, so adding a metric never
changes the schema and `WHERE metric = 'recall'` works:

| metric | label | value |
|---|---|---|
| accuracy | | 0.87 |
| macro_f1 | | 0.71 |
| evaluated_rows | | 1430 |
| unmatched_rows | | 12 |
| unusable_expected_rows | | 3 |
| precision | churn_risk | 0.91 |
| recall | churn_risk | 0.72 |
| f1 | churn_risk | 0.80 |
| support | churn_risk | 143 |

`macro_f1` is the unweighted mean over labels: a collapsed rare label moves it
where accuracy hides that behind the majority class, so it is usually the
number worth gating on. `unmatched_rows` counts expected rows with no
prediction to join to — an inner join alone would report a model that stopped
emitting rows as a smaller but equally good one. `unusable_expected_rows`
counts ground-truth rows that could not be scored at all (a null key or a null
label): defects in the labelled set itself, reported rather than silently
inflating quality over the rows that survived. A duplicate `key` value in
either relation is a hard error — which duplicate would be scored depends on
warehouse row order, which silently corrupts an experiment.

Every row also carries `metric_id`, `predictions_version`, `code_version`, and
`evaluated_at`. With `materialization: incremental`, `metric_id` keys on the
metric, the label, and the version of the predictions scored — so re-running
the same predictions replaces the row and a new predictions version appends
one. That is a quality time series, and it makes a prompt change a measured
decision rather than a guess. (`predictions_version` reads the upstream
relation's `code_version`; it is null when the relation carries none, or
carries more than one.)

### Two conventions worth knowing

**Zero denominators score 0.0; they do not vanish.** A label nothing predicted
has no precision in the mathematical sense. Dropping those rows would make a
collapsed label disappear from the report exactly when it most needs reading,
so they are emitted as 0.0 and `support` tells you which kind of zero it is.
This matches scikit-learn's `zero_division=0`.

**The label universe is declared, not observed.** It comes from the predicted
field's `enum` values (see [enum fields](#enum-fields-declare-the-label-set-once)),
so a label the model stopped predicting reports `recall: 0.0` rather than
leaving the report. Set `labels:` explicitly when the predictions model does
not declare an enum.

The two relations become ordinary `depends_on` edges, so selectors, lineage,
and run ordering treat an eval like any other model. Declaring `depends_on:`
yourself is rejected — the edges have one source of truth.

Single-label classification only. Multi-label and regression are different
metric families and would get their own `kind:`.

## Relation extraction eval models

`eval: {kind: relations}` compares directed canonical triples against an
independent gold relation. It reads existing tables and makes no inference
calls. Both inputs use the configured column names; project a different schema
in an upstream transform when necessary.

```yaml
- name: relation_quality
  eval:
    kind: relations
    predictions: ref('linked_assertions')
    expected: ref('reviewed_relations')
    subject_field: subject_canonical_id
    relation_field: relation_type
    object_field: object_canonical_id
    document_field: document_id  # omit for corpus-level facts
    labels: [located_in, owns]   # optional; retains types absent from both inputs
  tests:
    - min_metric: {metric: f1, min: 0.85}
    - min_metric: {metric: recall, label: owns, min: 0.70}
```

`subject_field`, `relation_field`, and `object_field` are required and must name
distinct columns. `document_field` is optional and must name a fourth column
when set. All configured columns must exist even in empty input tables.
`predictions` and `expected` derive the DAG edges; do not set `depends_on`.
Classification-only options such as `key` and `predicted_field` are rejected.

Matching is exact and case-sensitive. Use namespaced canonical IDs when IDs
from different entity namespaces could collide. Direction matters: `(a, owns,
b)` differs from `(b, owns, a)`. With `document_field`, the same triple in two
documents is two facts; without it, repeated evidence anywhere in the corpus
collapses to one fact. Duplicate complete triples in either input count once.
Per-type output covers the union of observed types and explicit `labels`.
Relation characteristics, including inverse declarations, are not supported
yet; inverse assertions do not match automatically.

Output uses the same long metric schema and version/history behavior as
classification evals above. A null `label` identifies the overall **micro**
scores; each relation type also has its own rows:

| metric | meaning |
|---|---|
| precision | true positives / predicted triples |
| recall | true positives / gold triples |
| f1 | 2 × true positives / (2 × true positives + false positives + false negatives) |
| support, expected_triples | distinct gold triples |
| predicted_triples | distinct complete predictions plus unresolved prediction rows |
| true_positives | exact matches |
| false_positives | extra complete predictions plus unresolved prediction rows |
| false_negatives | gold triples without an exact prediction |
| unmatched_subject_rows | prediction rows with null or blank subject canonical IDs |
| unmatched_object_rows | prediction rows with null or blank object canonical IDs |
| unmatched_entity_rows | prediction rows with either endpoint unresolved, counted once per row |

Zero denominators produce 0.0. An empty predictions table therefore reports
zero recall against every gold type. An empty gold table is an error, as are
null/blank gold endpoints, null/blank relation types, non-string IDs/types,
and null/blank document IDs when document scope is configured. These errors
fail before metric publication and never include row values in diagnostics.

Unresolved prediction endpoints cannot match gold. Each such row counts as a
false positive, including repeated rows: unknown endpoints cannot safely be
assumed to denote the same entity. A wrong but nonempty canonical ID is an
ordinary mismatch; these diagnostics identify missing links, not every linking
error. Filter `status = 'asserted'` upstream when the extractor also emits
`ambiguous` or `no_relation` candidates. Retain unresolved asserted rows with
left joins so linking failures remain visible in precision.

Reads project only scoring columns and an optional predictions `code_version`,
in adapter snapshot batches. Exact deduplication retains O(distinct triples)
memory; this is an in-process benchmark evaluator, not a warehouse-scale join.
Run the credential-free fixture with the real rule extractor:

```bash
uv run stel --project-dir examples/economic_nlp build --select +relation_quality
```

The fixture contains four independently authored synthetic gold facts across
two types. Its perfect score checks mechanics, not real-world extraction
quality. A CI test deliberately breaks a rule and verifies that F1 drops and
the build gates fail.

## Tests

**Structural:**

```yaml
tests:
  - not_null: [vendor, total]            # column-level, fails the run
  - unique: invoice_id                   # single-column
  - unique: [a, b]                       # composite (compiled to dbt_utils on emit)
  - min_rows: 100
  - not_empty                            # bare-string form of min_rows: 1
  - not_null: total                      # warn doesn't fail the run
    severity: warn
  - relationships: { column: vendor_id, to: ref('vendors'), field: id }  # referential integrity
  - python: tests.my_check               # custom: tests/my_check.py defines run(con, table_ref) -> str | None
```

**Traditional ML / statistical data-quality checks** (deterministic, no LLM, no
sampling — see [issue #10](https://github.com/C00ldudeNoonan/constellations/issues/10)
for the full design including the optional LLM-judge tier):

```yaml
tests:
  - matches_regex: { column: arxiv_id, pattern: '^\d{4}\.\d{4,5}$' }
  - accepted_values: { column: primary_category, values: [cs.LG, cs.CL, stat.ML] }
  - accepted_range: { column: n_authors, min: 1, max: 30 }
  - min_metric: { metric: recall, label: churn_risk, min: 0.70 }   # classification eval only
  - null_rate: { column: title, max: 0.0 }       # silent-extraction-failure guard
  # deterministic faithfulness — extracted value must appear in the source text,
  # catching hallucinated values with zero LLM calls:
  - grounded_in: { value: title, source: abstract, method: exact }
```

`accepted_range` skips NULL (use `not_null` for those) and treats NaN as outside
every range: a NaN fails whether `min`, `max` or both are declared, on DuckDB and
BigQuery alike. `column_stat`, by contrast, skips non-finite values before it
computes its statistic.

`grounded_in` also supports `method: fuzzy` with a `min_score`. These run as
full-table aggregates, so they stay cheap and reproducible.

**A column test is a scan of that column, every invocation.** `not_null`,
`unique`, `null_rate` and the rest read the whole column they name on every
`stel test` or `stel build`, on a warehouse that bills by bytes scanned. On a
narrow column that is nothing; on a vector or long-text column it is the
largest read the model makes — `not_null: [text, embedding]` on a 3.67M-row
embeddings table was 20.9 GiB per invocation, every day (issue #664). Test the
id and hash columns, which are small and catch the same publication failures,
and reach for the embedding-quality checks below when the vectors themselves
are in question: they read the vector column once, deliberately.

**Distribution checks** (deterministic statistics over a single column):

```yaml
tests:
  # a summary statistic within bounds (stat: mean|min|max|sum|stddev|median|quantile)
  - column_stat: { column: n_authors, stat: mean, min: 1, max: 10 }
  - column_stat: { column: score, stat: quantile, quantile: 0.95, max: 1.0 }
  # distinct-value count and/or distinct ratio (distinct / total rows)
  - cardinality: { column: primary_category, min: 2 }
  - cardinality: { column: id, min_ratio: 1.0 }        # every row distinct
  # fraction of numeric outliers, by IQR (default, k·IQR) or z-score
  - outlier_rate: { column: n_authors, method: iqr, max_rate: 0.02 }
```

`column_stat` and `outlier_rate` operate on a numeric column (nulls and
non-finite values are skipped; a non-numeric column fails with an actionable
message). `outlier_rate` reads only the target column and supports
`--store-failures`.

**Drift checks** (run-over-run distribution change against a baseline model):

```yaml
tests:
  # distribution of `n_authors` vs the same field in a snapshot you maintain
  - drift: { column: n_authors, to: ref('papers_baseline'), metric: psi, max: 0.2 }
  - drift: { column: score, to: ref('scores_baseline'), metric: ks, max: 0.1 }
  # categorical proportion drift; `field` maps to a differently-named baseline col
  - drift:
      column: primary_category
      to: ref('papers_baseline')
      field: category
      metric: jensen_shannon
      max: 0.05
```

The baseline is an **ordinary model you snapshot and `ref()`** — an explicit,
git-reviewable run-over-run comparison, not an implicit last-run store — and
stel builds it before the check (same dependency path as `relationships`).
`metric` is `psi` (default), `ks` (numeric only), `jensen_shannon`, or
`chi_squared`; numeric columns are compared over baseline-quantile bins
(`bins`, default 10) and categoricals over their value proportions. The check
fails when the divergence exceeds `max`. (Note `chi_squared` is a raw statistic
that scales with sample size, so calibrate its `max` per corpus, unlike the
bounded PSI/KS/JS.)

**Golden-set checks** (compare a model to checked-in expected rows):

```yaml
tests:
  - golden:
      to: ref('extractions_golden')   # a model holding the expected output rows
      key: invoice_id                 # join key present in both
      columns: [vendor, total]        # default: all shared non-key columns
      tolerance: { total: 0.01 }      # per-column absolute numeric tolerance
      exhaustive: false               # true also fails on unexpected extra rows
```

The golden model is an ordinary model you `ref()` (a seed or a snapshot),
reviewable in git and built first as a dependency. Every golden key must appear
in the model and match each compared column exactly (or within `tolerance`);
`--store-failures` persists the offending keys and which columns diverged.

**LLM-judge check** (optional, sampled — the subjective escape hatch):

```yaml
tests:
  - llm_judge:
      column: summary
      criterion: "is a faithful, single-sentence summary of the source"
      sample_size: 20            # rows sampled per run (deterministic by `seed`)
      seed: 0
      min_pass_rate: 0.95        # fail if fewer than 95% of sampled rows pass
```

`llm_judge` samples rows deterministically (a stable sort before seeded
sampling, so the same `seed` selects the same rows regardless of warehouse row
order), asks the profile's `llm:` provider whether each `column` value meets
`criterion` (structured boolean verdict via the shared #144 inference path), and
fails when the pass rate drops below `min_pass_rate`. It honors the same
`llm.provider_options` and `llm.budget` caps as `llm:` models — each judge call
is charged to the run budget and stops at the run-wide `max_api_calls` /
`max_cost_usd`, and a project that declares `llm_judge` without an `llm:` profile
fails preflight before any model is built. It is a sampled, cost-bounded escape
hatch for subjective qualities — not a deterministic CI gate — so keep it off the
critical path and prefer the deterministic checks above. Tests run against the
offline `deterministic` provider.

**Embedding-quality checks** (deterministic, over the vector column of an
`embed` model — no provider call):

```yaml
tests:
  # dimensionality + finiteness + L2-norm bounds + zero-vector rate
  - embedding_valid: { column: embedding, dimensions: 1536, max_zero_rate: 0.0 }
  # collapse guard: mean per-dimension variance must stay above a floor
  - embedding_variance: { column: embedding, min_variance: 0.0001 }
  # exact-duplicate-vector rate (redundant copies / total) — usually a cache/join bug
  - embedding_duplicates: { column: embedding, max_rate: 0.0 }
  # fraction of vectors beyond `z` std-devs of the centroid distance
  - embedding_outliers: { column: embedding, z: 3.0, max_rate: 0.01 }
```

These read only the vector column (memory proportional to the embeddings, not
the whole relation) and compute norms, per-dimension variance, exact-duplicate
rates, and centroid-distance outliers in process. A zero or NaN embedding is a
common silent provider failure, and near-zero variance catches representation
collapse — both invisible to `not_null`.

**`embedding_canary`** covers the one failure every check above is blind to: a
hosted model alias re-resolving to a new snapshot under a pinned name, with
your code, config, and input text byte-identical. Config hashes are computed
from your own inputs and cannot observe the provider; the structural checks
pass on any well-formed vectors. The canary re-embeds a handful of frozen
probe strings and compares against a blessed, committed baseline by cosine
similarity — the measure retrieval already ranks by, so the threshold means
"would this difference change a search result":

```yaml
- name: chunk_embeddings
  embed:
    provider: vertex
    model: gemini-embedding-001
    ...
  tests:
    - embedding_canary:
        enabled: true                       # off by default; see below
        to: ref('embedding_canary_baseline')  # a committed model: text + vector
        min_similarity: 0.999                 # your provider's measured floor
```

The baseline is an ordinary model you `ref()` — probe text in a `text` column
and the blessed vector in an `embedding` column (`text_column` /
`vector_column` override the names; a JSON-encoded array string works, which
is how extraction stores one). Every probe re-embeds through the *tested
model's own* provider identity, and probes are capped at 64 rows: a canary is
a handful of frozen sentences, not a corpus.

Three deliberate behaviors:

- **`enabled: false` is the default, and the skip is visible.** `stel build`
  runs model tests automatically, every probe is a billed provider call, and
  drift happens on the provider's schedule rather than yours — so the canary
  belongs to a scheduled `stel test --select <model>` invocation, not to every
  ad-hoc build. A disabled canary reports `skipped`, never `pass`.
- **`min_similarity` has no default.** The right threshold is your provider's
  measured replica-noise floor, and any shipped number would be a guess
  wearing a default's authority. Measure it: embed the same probe N times
  across separate calls and take the worst pairwise cosine —

  ```python
  from stel.embedding import EmbeddingIdentity, embed_texts
  from stel.config.model import EmbedConfig

  identity = EmbeddingIdentity.from_config(EmbedConfig(
      provider="vertex", model="gemini-embedding-001", dimensions=768))
  runs = [embed_texts(["frozen probe sentence"], identity).vectors[0]
          for _ in range(20)]
  ```

  Set `min_similarity` with real margin *below* the observed floor.
- **Degenerate baselines fail rather than pass.** An empty baseline, a
  zero vector, or a dimension mismatch all fail the check — a monitor that
  can only pass is worse than none.

When the canary trips, the response is a human decision, not an automatic
re-embed: bless a new baseline (accepting the provider's new behavior), or
re-embed the corpus so index and queries agree again.

**Inspecting failures.** Pass `--store-failures` to `stel test` or `stel
build` to persist the offending rows of each failing test to a
`stel_test_failures__<model>__<test>[__<column>]` table (replaced each run).
The test output reports the table name and row count. These tables are
inspection artifacts and are kept out of the model namespace (they don't show up
in `stel ls` or `emit-dbt-sources`).

**`stel build`** runs and tests each model in dependency order, skipping a
model's descendants when it errors or fails a test — so a bad upstream extraction
stops before it pollutes everything downstream.

**`stel run`** skips a model's descendants too when it returns errors without
raising: a `budget_exceeded` or `cancelled` stop, or per-document extraction
errors (issue #893). A skipped model is reported `SKIPPED (upstream failed)`,
is absent from `run_results.json`, and gets a `skipped` row in the run log; the
run exits non-zero because of the model that errored. A model that raises
`RunError` still aborts the run. `run` has no tests, so only errors block.

## Examples in this repo

| Path                                | What it shows                                                          |
|-------------------------------------|------------------------------------------------------------------------|
| `examples/invoice_pipeline/`        | JSON extraction → per-vendor + monthly aggregations                    |
| `examples/blog_pipeline/`           | Markdown frontmatter → per-author word counts                          |
| `examples/pdf_invoice_pipeline/`    | PDFs → text via pypdf → LLM-extracted structured fields                |
| `examples/llm_invoice_pipeline/`    | Free-form invoice text → LLM extraction (no PDF stage)                 |
| `examples/support_tickets_pipeline/`| JSON tickets → open queue + SLA breaches + per-team workload (no LLM)  |
| `examples/arxiv_papers/`            | arXiv metadata → deterministic data-quality checks (incl. `grounded_in`) |
| `examples/dbt_consumer/`            | dbt-duckdb project consuming stel-materialized tables                 |
| `examples/dbt_embed_duckdb/`        | stel embedded in one `dbt build` via generated Python models (#177)   |
| `examples/classic_text_ml/`         | deterministic sparse text features + Naive Bayes classification        |
| `examples/document_clustering/`     | deterministic TF-IDF, K-means clustering, and NMF topics                |
| `examples/economic_nlp/`            | economic documents → normalized spaCy token and entity child tables    |
| `examples/economic_entity_links/`   | entity mentions → canonical CIK/ticker/agency IDs via an alias table   |
| `examples/rag_chunks_pipeline/`     | document registry → deterministic RAG chunks                           |
| `examples/sql_governed_chunks/`     | warehouse-native SQL model applying document permissions               |
| [`examples/metric_evidence_agent/`](../examples/metric_evidence_agent/) | dbt metric + governed, cited stel evidence over two MCP servers |
| `examples/agent_transcripts/`       | Claude Code / Codex sessions → exchange-attributed governed search (#360) |

The stel-native examples run with
`uv run stel --project-dir examples/<name> ...`. The two dbt composition
examples and the agent example include their own commands in local READMEs.

## Composing with dbt

stel does the unstructured→structured "E" and dbt does the SQL "T". There are
two ways to compose them, depending on whether you want a staged handoff or one
`dbt build`.

### Staged handoff — `emit-dbt-sources` (any adapter)

`emit-dbt-sources` targets the matching adapter: dbt-duckdb can share the
DuckDB file, and dbt-bigquery can read the configured BigQuery dataset. The
DuckDB bridge:

```bash
uv run stel --project-dir examples/invoice_pipeline run
uv run stel --project-dir examples/invoice_pipeline emit-dbt-sources \
  --output examples/dbt_consumer/models/sources/_stel_sources.yml

cd examples/dbt_consumer && uv sync && uv run dbt build --profiles-dir .
```

`emit-dbt-sources` translates stel tables into a dbt-compatible `sources.yml`.
Column tests carry over (`not_null`, single-column `unique`); composite unique
becomes a `dbt_utils.unique_combination_of_columns` macro test.
A dbt source has one schema, so models a target places in another one are
emitted as a second source named `<source>__<schema>`.

### Embedded in one `dbt build` — `codegen` (dbt-duckdb)

> Status: preview (issue #177). dbt-duckdb only; extraction and transform models.

`stel codegen` turns each stel model into a native dbt **Python model** so a
single `dbt build` runs stel and dbt in one DAG — dbt and stel models
`ref()` each other and share one `dbt docs` lineage graph, no orchestrator.

stel is **not** a dbt package (`packages.yml` / `dbt deps` can't install a
Python dependency). Instead it works through two surfaces:

1. **Python package** — `pip install stel` into the same environment as your
   dbt-duckdb project. This provides the `stel` CLI and the
   `stel.dbt_embed.materialize` engine the generated models call in-process.
   (`materialize` has no dbt dependency and needs no extra — it ships in the
   core install.)
2. **Generated dbt resources** — `stel codegen` writes one Python-model shim
   per model plus a `schema.yml` (fields + tests) **into** your dbt project's
   `models/` tree. You commit these like any other model; the stel YAML stays
   the source of truth and you regenerate when it changes.

```bash
# In your dbt project's environment (dbt-duckdb + stel installed):
stel --project-dir path/to/stel_project codegen --output models/stel
STEL_PROJECT_DIR=path/to/stel_project dbt build
```

Each generated Python model imports `stel.dbt_embed.materialize` lazily at run
time; dbt-duckdb executes it in-process, so extraction, LLM calls, and the LLM
response cache all run locally.

Embedded mode works against MotherDuck with no stel-side configuration: dbt
owns the target in this mode, so pointing the **dbt-duckdb profile** at
`md:<database>` (with dbt-duckdb's own `motherduck_token` handling) materializes
the generated models there. stel's internal capture database is a throwaway
local temp file either way and never touches the dbt target.

See
[`examples/dbt_embed_duckdb`](../examples/dbt_embed_duckdb) for a runnable
three-level DAG (extraction → transforms → SQL mart).

The direction can also reverse: a stel transform can declare
`source: dbt_ref('<dbt_model>')` to read a **dbt-built** table back into stel
— optionally alongside ordinary `depends_on:` stel models in the same
transform — closing the loop in one `dbt build`. See
[`examples/dbt_ref_roundtrip_dbt`](../examples/dbt_ref_roundtrip_dbt) for a
runnable stel → dbt → stel → dbt round trip.

## Graph export

`stel graph-export` writes the entities and relations a project extracted as a
graph a downstream store (Neo4j, Graphiti, a triple store) can load, so each
consumer does not write its own join of the links table to the relation table
and re-derive node identity (issue #762, [ADR-0055](adr/0055-graph-export-is-a-cli-over-per-fact-edges.md)).
This page is the detail of its formats, files and guarantees. For the steps from
a project to a loaded database, see
[Load a graph into Neo4j](load-a-graph-into-neo4j.md).

```bash
stel graph-export --linking-model entity_links --relation-model entity_relations \
  --entity-name system -o target/graph
```

### Shards and the manifest

It reads only the two models' output tables and writes one *shard* per
document, plus a manifest. A document's shard is two files, named by a hash of
its id (`nodes/<xx>/<shard>.jsonl` and `edges/<xx>/<shard>.jsonl`, where `<xx>`
is the first two hex characters of the hash; a document with no nodes or no
edges has no file of that kind):

- `nodes/` — one row per entity a matched link in that document resolved to: `entity_id`,
  `entity_namespace`, `entity_name`, `canonical_id`, `class` (from the
  vocabulary term, or null) and `class_ancestors` (nearest parent first).
  An entity linked in several documents is one row in each, identical every
  time: load nodes with a merge on `entity_id`, or deduplicate by it.
- `edges/` — one row per extracted fact, not an aggregate:
  `relation_id`, `subject_entity_id`, `object_entity_id`, `relation_type`,
  `directed`, `method`, `confidence`, `document_id`, `sentence_index`,
  `extractor`, `extractor_version`, the `*_resolver` / `*_resolver_version`
  that linked each end, and the interval the fact holds over (`valid_from`,
  `valid_to`, `observed_at`, `superseded_by`; UTC ISO-8601 with a `Z`, null when
  unknown or open, see [Validity intervals and supersession](#validity-intervals-and-supersession)).
  Every edge therefore names the document and extractor version it came from.
  Point `--relation-model` at the `supersede_relations` model to export closed
  intervals.
- `graph_manifest.json` — `stel.graph_export/v3`, the models read, totals, a
  count of relations left out by reason, and for each document that has a
  shard its `shard` name, node and edge row counts, and a `sha256`
  fingerprint of its two files' content. It is written last, so a directory
  that has one is complete.

### JSON-LD and Turtle

`--format jsonld` or `--format turtle` writes the same
graph as RDF instead of JSON Lines (issue #811, [ADR-0063](adr/0063-graph-export-rdf-is-a-shard-format-behind-the-rdf-extra.md)).
It needs the `rdf` extra, `pip install 'stel[rdf]'`; without it the command
exits 2 naming that install, before the project or warehouse is read. The
layout is unchanged except for the extension (`.jsonld`, `.ttl`), and
`graph_manifest.json` records `format`. Every shard parses on its own, with its
own prefixes or `@context`, and RDF is a set of triples, so load the directory
by loading each file: an entity linked in several documents is the same triples
in each and merges. An export directory keeps one format, and exporting another
format into it is refused with the directory untouched.

Until an imported ontology gives entities IRIs, identity is a `urn:` built from
the values above, percent-encoded: an entity is `urn:stel:entity:<entity_id>`, a
relation `urn:stel:relation:<relation_id>` and a document
`urn:stel:document:<document_id>`. Properties are `urn:stel:graph:<name>`
(`stel:` in Turtle), with the JSON Lines column names in camel case
(`entityNamespace`, `canonicalId`, `relationType`, `validFrom`, ...). A node is a
`stel:Entity`; its `class` and each `classAncestor` are string literals, not
IRIs, and the ancestors are an unordered set (the nearest-first order is only in
the JSON Lines array). An edge is a `stel:Relation` resource with `subject` and
`object` linking the two entities, `document` and `supersededBy` linking a
document or relation, and `confidence`, `directed`, `sentenceIndex` and the
validity instants typed `xsd:double`, `xsd:boolean`, `xsd:integer` and
`xsd:dateTime`. A null column has no triple. The edge is a resource, not a bare
predicate, so the fact keeps its provenance and interval.

### Graphiti records

`--format graphiti` writes the records graphiti-core's own models
take, and `stel graph-load` saves them, so an export loads into a Graphiti store
with no hand transformation (issue #815, [ADR-0065](adr/0065-graph-export-graphiti-is-a-record-format-with-a-loader-behind-the-graphiti-extra.md)).
It needs the `graphiti` extra, `pip install 'stel[graphiti]'`; without it either
command exits 2 naming that install, before the project, the warehouse or the
export is read. Both commands also check that the installed graphiti-core's models
have every field that stel writes. graphiti-core ignores a field it does not know,
so a release that renamed `invalid_at` would leave the end of every fact out of the
graph and report nothing. If a field is missing, the command exits 2 naming the
model, the field and the installed version, before any shard or graph write. An
alias that the model accepts counts as having the field, and the names inside
`attributes` are stel's own and are not checked. The check covers what the models
accept, not what graphiti-core then stores.

**`stel graph-load` does not work with graphiti-core 1.0 or later**, which removed
the `save` methods it calls, so the extra installs a release below 1.0
(`graphiti-core>=0.31.2,<1`). With a newer one in the environment, `graph-load`
exits 2 naming the missing methods, before it reads the export or connects.
`graph-export` only writes files and does not call `save`, so it accepts any release
whose models have the fields; load its files from an environment with a supported
one.

The layout is unchanged except for the extension
(`.graphiti.jsonl`); each line is one record with a `record` field:

- `nodes/` holds, per document, an `entity_node` for each linked entity (`name`
  is the `canonical_id`; `entity_id`, `entity_namespace`, `entity_name`,
  `canonical_id`, `entity_class` and `class_ancestors` are attributes), one
  `episodic_node` (the document is the episode; its content is the document id
  and the facts, never document text) and a `mentions` edge from the episode to
  each entity.
- `edges/` holds an `entity_edge` per fact: `name` is the `relation_type`,
  `fact` reads `<subject canonical id> <relation_type> <object canonical id>`,
  `episodes` names the document's episode, and `relation_id`, `confidence`,
  `method`, `extractor`, `extractor_version`, the resolvers and `superseded_by`
  are attributes (a null has no attribute).

Graphiti separates when a fact was true from when the graph learned it. The
file carries what stel measured, and the loader stamps the rest, so shards stay
byte-identical across exports:

| Graphiti field | Filled with |
|---|---|
| `EntityEdge.valid_at` | the relation's `valid_from`, null when unknown |
| `EntityEdge.invalid_at` | the relation's `valid_to`, null when open |
| `EntityEdge.reference_time` | the relation's `observed_at`, null when unknown |
| `EntityEdge.expired_at` | the load time for a fact `supersede_relations` closed, else null |
| `EpisodicNode.valid_at` | the earliest `observed_at` among the document's edges; the load time if none has one |
| `created_at`, any node or edge | the load time |

Every uuid is a `uuid5` of the group id (the project name, restricted to letters,
digits, `-` and `_`) and the same `urn:` the RDF formats use, so an entity linked
in several documents is one node and loading twice leaves one copy. No
embeddings are written: Graphiti's vector search needs a backfill with the
store's own embedder; text search over names and facts works without it.

```bash
stel graph-export --format graphiti --linking-model entity_links   --relation-model entity_relations --entity-name system -o target/graphiti
NEO4J_USER=neo4j NEO4J_PASSWORD=... stel graph-load target/graphiti   --neo4j-uri bolt://localhost:7687
```

`graph-load` reads the manifest's shard list (a stray file is not loaded),
checks each document's fingerprint before saving it, refuses symlinks, and holds
one shard at a time. The Neo4j credentials come from the environment, never a
flag, and a connection failure is reported by exception type alone. A record that cannot be
read fails the load naming its document and how many were saved; rerunning is safe because a load is idempotent. Use a
scratch database: the load writes Graphiti nodes and edges and nothing removes
them. Only Neo4j is wired into the command; the library function
`stel.graph_load.load_graphiti_export(export_dir, driver)` takes any
graphiti-core driver, and the test suite loads into an embedded Kuzu file.

### Node ids join to governed metrics

`entity_id` is the agent-context
`make_entity_id(entity_namespace, entity_name, canonical_id)`, the same id
`context_entity_links` carries. `--entity-name` is required because the links
table does not record it: it is whatever your governed metrics and context
models use (the demo uses `system`), and a different value gives ids that do
not join.

### What becomes an edge

A relation row whose `status` is `asserted` and
whose two mentions resolve to two different *matched* entities. Ambiguous and
unmatched links name no single entity, so relations touching them are left out,
as are non-asserted relations and relations between two mentions of one entity;
`graph_manifest.json` counts each (`not_asserted`, `unlinked_mention`,
`self_relation`). An undirected relation (co-occurrence) is written once with
its ends in `entity_id` order. A mention matched to two different entities, or
a repeated `relation_id`, fails the export rather than letting row order decide.

### Deterministic output

Rows are sorted, keys are sorted, and nothing carries a
timestamp, so two exports of unchanged tables are byte-identical. No mention
text is read, so nothing withheld upstream (`include_mention_text`) reaches the
files.

### Incremental re-export

Exporting again into the same directory rewrites only what
moved (issue #807, [ADR-0061](adr/0061-graph-export-is-incremental-by-document-shards.md)).
Both tables are streamed in batches, ordered by `document_id`, and joined one
document at a time, so memory follows one document and the manifest's
per-document entries rather than the corpus. A document whose fingerprint is
unchanged is not rewritten; one that changed has its shard and the manifest
rewritten; one that is no longer in either table (or has nothing left to
export) has its shards and manifest entry removed, so its edges leave the
export. Removal happens only after the whole read succeeded, and an export
that fails to read, or whose tables changed under the read, leaves the
previous export as it was; a failure while committing is recovered by the next
run, which rewrites every shard. An export of two empty tables removes every shard. The
command prints how many shards it wrote, left alone and removed, and a
re-export of unchanged tables writes nothing at all.

Both tables must carry `entity_link_id` and `relation_id` (unique and not
null, which is what orders the stream) and `document_id`. A relation's
mentions are resolved against the links of its own document. Rows must sort
the way a plain string comparison of `document_id` does; the export checks
this and fails rather than pair the wrong documents. Stale-shard removal
is bounded by what the manifest names, so after a crash that left no
manifest the next export removes files shaped like shards that nothing
names, and touches nothing else in the directory.

### An earlier export is protected

A directory holding a v1 or v2 export
(`nodes.jsonl`, `edges.jsonl`) is left untouched until the v3 export has
committed, then those two files are removed. A manifest that is unreadable,
malformed, or from a newer stel is refused, and nothing in the directory is
changed.

### Not exported yet

There is no `iri`. The manifest schema is versioned so adding it is a version
bump, not a column of nulls. v3 changed the layout from two whole files to shards:
a loader written for v1 or v2 reads `nodes/` and `edges/` instead.

### Loading the shards

Nothing in the JSON Lines export needs hand-transforming, and
[Load a graph into Neo4j](load-a-graph-into-neo4j.md) has the statements. A
loader may read one shard file at a time (list them from `nodes/` and `edges/`)
or several joined end to end. Load every `nodes/` file before any `edges/` file,
and merge on `entity_id` and `relation_id`: a shard loaded twice, or an entity
that appears in several, is then harmless.

## Star map (visualization)

`stel concept-cloud` renders extracted entities as an explorable 3D **star
map**: concepts positioned by meaning, colored by declared or usage-derived
dimensions, with a toggleable *lineage mode* that drops the dbt DAG plane in
beneath and ties each concept down to the model that produced it (issues
#255, #345).

This page is the detail of what the command takes and what the map shows. To
make a first one, see [Export a star map](export-a-star-map.md).

### Output file

The command writes a single **self-contained HTML file** (the rendering library
is inlined, so it opens offline in any browser — the inline preview panels in
some tools do not run WebGL, so open the file directly).

Inside a project, leaving `-o` off writes to `target/star_map/` with the bundle
beside the HTML (`concept_cloud.html` and `concept_cloud.json`; `demo` and
`placeholder` for the built-in bundles), and `stel ui` lists and opens it again
without re-running the export. Without a project the file goes to the current
directory. Each export replaces the map of the same name; to keep several, pass
`-o target/star_map/<name>.html`. A map written anywhere else gets no bundle and
is not shown by `stel ui`:

```bash
# Try it with built-in bundles — no project needed:
stel concept-cloud --demo -o cloud.html         # ~45-entity economic-data sample
stel concept-cloud --placeholder -o cloud.html  # minimal example

# Export a real project's concepts:
stel --project-dir path/to/stel_project concept-cloud \
  --linking-model link_entities \
  --relation-model extract_relations \
  --dbt-manifest path/to/dbt/target/manifest.json \
  -o cloud.html
```

### Title and subtitle

**`--title`** and **`--subtitle`** set the page heading and browser-tab title,
and the text after it, in place of the hardcoded "stel star map" and its
computed "· `<project>` · N of M concepts" caption (see *Built-in lenses*
below) — that pair names the tool, not the map it renders:

```bash
stel concept-cloud --demo -o cloud.html \
  --title "Risk factors" --subtitle "2010-2024, SEC 10-Ks"
```

### Where the data comes from

The export job is a three-way join over artifacts stel already produces: the
entity-linking output supplies canonical concepts (sized by mention frequency,
colored by entity type) and the mention→canonical map; the relation grain
supplies typed concept-to-concept edges; and the DAG plane comes from the
downstream dbt `manifest.json` (or stel's own if `--dbt-manifest` is omitted).

**The linking model has to appear in the manifest you pass.** The cross-layer
edges join stel's concepts to the dbt DAG through that one node, so the
consumer project must declare the linking model as a dbt source — run
`stel emit-dbt-sources --source-name <name>` and merge the result into that
project before exporting, and pass the same `--source-name` here. A project
that adds star-map models on the stel side has to re-run it; without that
step, the export refuses rather than rendering a cloud whose DAG join is
silently empty.

### The viewer

The viewer has orbit controls, a color-by picker over every dimension, a
text search, per-value legend toggles, an orphan highlight, a min-frequency
filter, and lineage mode (off by default) with click-to-trace beams. It opens
focused on the hottest retrieved concept — or the most frequent one — rather
than the whole graph.

**Constellation lines carry co-occurrence strength.** A line's thickness
follows the number of relation rows collapsed into that pair, log-scaled
because the distribution is long-tailed and a linear scale flattens everything
below the top pair. A **min edge strength** filter hides the faint pairs, which
is what turns "which regulator does this sector co-mention most" from a
reading exercise into a drag. The control appears only when the edges actually
carry different weights — with a time axis it filters on the pair's count *in
the selected period*, not its total.

### Time axis

**A time axis** (`--time-field <column> [--time-grain year|quarter|month]`).
Point the export at a column on the linking model carrying each mention's date
and every concept and edge gains per-period counts, with the bundle carrying
the period axis. One artifact then covers every period, rather than one export
per period: positions, dimensions and the layout are computed once, so a
concept stays where it is as the period changes and a star that grows is
recognisably the same star.

Absence is the signal, so a period a concept has no mentions in is **omitted**
rather than written as zero — "first named in 2019" is a fact the bundle
carries by not carrying anything. A mention whose date is null or unparseable
counts toward the concept's total and toward no period, so a total can exceed
the sum of its periods; bucketing an unreadable date would put mentions in a
period they are not from, which is worse. An edge is attributed to a period
only when **both** its mentions fall in the same one — a pair named in
different periods was not named together in either.

The axis is every period the corpus covers, taken before `--top-n` trimming: a
period whose only concepts were trimmed is still a period, and skipping it
would read a gap as missing data.

With an axis present, a selected concept's detail card draws its **history** —
one bar per period with the current one lit, and `first`/`peak` beneath it. A
period the concept was not named in draws no bar at all rather than a minimum
stub, on the same terms as the omission above: "named once" and "not named
yet" have to look different, because on a risk-factor map the difference is
usually the finding.

With two or more periods, a **"Compare periods"** control (issue #555 item 6)
shows what changed between any two of them: concepts that entered, concepts
that left, and the biggest movers by mention count, ranked and clickable —
selecting a row opens that concept's own card and flies the camera to it, the
same path the search box uses. Entirely viewer-only, from the same per-period
counts the history strip already reads; no export or schema change. For a
risk-factor map this is usually the headline a single frozen view hides most
completely: Ukraine and inflation entering in 2022, COVID-19 fading by 2024.

### Focus on a constellation

**"Focus on its constellation"** (issue #555 item 5) answers *what does X
name?* A selected concept's card offers it: every concept outside that star's
constellation is hidden rather than dimmed, and the camera re-frames on what
is left — on a dense map, dimming shows where a star is, but only hiding shows
what it is named with. The constellation is the one **in the current view**: a
pair not named together in the selected period, or below the min edge
strength, draws no line, so its far end is hidden too. Focus only ever hides
more — a neighbour the legend or the min-frequency filter has hidden stays
hidden. Clicking a neighbour moves the focus to it, so the graph can be walked
one constellation at a time; clicking empty space clears the selection and
brings the whole map back. Viewer-only; no export or schema change.

### Biggest concepts per period

**`--top-n-per-period N` keeps what mattered *within* a period.** `--top-n`
ranks on total frequency across the corpus, which trims exactly what a time
axis exists to show: a risk that enters, dominates one period, and is
unremarkable over fifteen years is out-totalled by every steady concept and
disappears before the slider can show it arriving. The flag adds the N biggest
concepts in each period to whatever `--top-n` kept — a union, not a swap, and
the ordering is unchanged.

It is off by default because it grows the bundle, and node count is what the
viewer's performance follows. It needs `--time-field`, and says so rather than
quietly doing nothing without one.

### Semantic positions

**Semantic positions** (`--embed-model <model>`). Point the export at an embed
model over the linking mentions and each concept is placed at the centroid of
its mention vectors, projected to 3D at export time (PCA; deterministic).
Proximity then means how the corpus uses a concept. Only coordinates enter the
bundle — never vectors or text — and concepts stay pinned to their positions
in the viewer, because position *is* the meaning. Without the flag, layout
falls back to the force simulation.

### Declared class, definition and broader term

**Declared class, definition and broader term** (issue #629). A concept whose
canonical id is a term in one of the project's `vocabularies:` carries what
that term declares: its `class` (a name from `classes:`), its `definition` (the
term's `description:`), and its `broader` term (another term's label). These
come only from the declaration, never from document text, and they are
separate from the `description` above, which comes from the names relation the
operator maintains. A concept nothing declares, or one that two vocabularies
declare differently, carries none of the three: the keys are absent from the
bundle, not null, because an absent key is the signal.

Scope: this carries what a declaration states about each concept. It does not
lay concepts out by class or by hierarchy (issue #345), and it does not add a
time-varying history of a concept's definition (issue #555).

### Entity type

**Entity type prefers the alias table's namespace** (issue #555). When a
concept was linked through an `alias_table` resolver sourced from a declared
vocabulary (`aliases: vocab.<name>`), the viewer's "type" is that vocabulary's
name — the most frequent namespace across the concept's mentions, ties broken
lexically. A concept with no such mention falls back to the mention's own
`label` column, then to the spaCy label on the entity table: a free-text NER
tag, which disagrees with itself across mentions of the same real-world thing
(a company tagged `PRODUCT` on one mention and `PERSON` on another) far more
often than an operator-declared namespace does. `entity_namespace` is on every
`link_entities` output row regardless of resolver (issue #627) — a
hand-maintained alias table or a fuzzy/vector-similarity match carries one
too, an identifier namespace like `ticker` or `cik`, never a type — so a
namespace counts here only when it, and the concept's own id, are a term this
project's `vocabularies:` actually declares.

### Who names a concept

**Who names a concept** (`--breakdown name=model.column`, repeatable; issue
#555 item 5). "Focus" above answers *what does X name?*; this answers *who
names X?* Point it at a **document-keyed** model, `document_id` plus a
categorical column, and each concept's documents are counted by that column.
The card then reads "named in 300 documents" with a bar and the top values:
*sector: Utilities 71% · Energy 18% · no sector 11%*.

```bash
stel --project-dir path/to/stel_project concept-cloud \
  --linking-model sec_starmap_links \
  --breakdown sector=filing_sectors.sector \
  -o cloud.html
```

- **Documents, not mentions.** A filing that names FERC forty times is one
  Utilities filing. The unit is the same one behind "named in N documents", so
  the shares are of that number. The linking model needs a `document_id`
  column.
- **No value is said, not guessed.** A document the model gives no value
  (no row, or a null or blank cell) appears in no count. The card shows it as
  "no sector" and as the bar's grey remainder.
- **One value per document.** Two rows giving one document two different
  values are refused, naming the documents: a warehouse read promises no row
  order, so picking one would change the shares between two exports of
  unchanged data. Two identical rows are fine.
- **Categorical, at most 50 values.** The card lists a concept's values, so a
  breakdown is a sector or a form type, not an identifier. A field with more
  than 50 distinct values (a ticker, say) is refused with the remedy: group
  the values in the model.
- **Counted over every period.** With a time axis the slider changes the
  stars, not the breakdown; the card labels it "(all periods)".

A *dimension* (below) gives a concept one value and colors the star by it. A
breakdown gives it a count per value, because a concept named across hundreds
of filings has no single sector of its own.

### Names and descriptions

**Names and descriptions** (`--names-model <model>`, issue #554). Without it a
concept is named by its **most frequent** mention text, ties broken lexically —
deterministic, but still whatever the corpus happens to call the thing, so a
real map ends up mixing tickers, acronyms, short names and legal names (`PNR`
beside `American Water Works Company, Inc.`). Nothing in the pipeline knows
what `FERC` *is*.

`--names-model` points at a concept-keyed relation the operator maintains:

| column | |
|---|---|
| `canonical_id` | required; the key the cloud is built on |
| `display_name` | required; what the node is called |
| `description` | optional; what the concept *is* |

The name replaces the mention-derived one and the description shows in the
click panel and the hover tooltip. A concept the relation does not name keeps
the mention-text fallback, and a blank cell falls back rather than blanking a
node. Column names are fixed — alias them in the model if your table calls
them something else. Two rows for one `canonical_id` is refused: a warehouse
read promises no row order, so picking one would let the map's labels change
between two exports of unchanged data.

```bash
stel --project-dir path/to/stel_project concept-cloud \
  --linking-model link_entities \
  --names-model concept_names \
  -o cloud.html
```

### Categorical dimensions

**Categorical dimensions** (issue #345). Beyond the built-in entity-type
coloring:

- `--with-query-log` derives a **retrieval heat** dimension
  (hot/warm/cold/never) from the MCP query log: how often agents' queries
  actually returned each concept's chunks. Aggregate-only — query text and
  principal ids never leave the warehouse. `never` is the value worth
  looking at first: well-covered concepts agents cannot reach.
- `--dimension name=model.column` (repeatable) turns any concept-keyed
  categorical column into a dimension. `llm:` enum fields fit directly: the
  label set is already declared and validated upstream.

### Built-in lenses

**Built-in lenses** (issue #345). Every export also carries four lenses,
listed in the picker after the declared dimensions, built from fields every
concept already has:

| lens | bands |
|---|---|
| `mentions` | mentions linked to the concept: `1`, `2–9`, `10–99`, `100–999`, `1,000+` |
| `documents` | distinct documents naming it, in the same decade bands |
| `link status` | `matched`, or `ambiguous` when the resolver could not choose between candidates for at least one of its mentions |
| `link score` | its best match score: `below 0.80`, `0.80–0.90`, `0.90–0.95`, `0.95 and up` |

They are worth switching between because they disagree. A concept in the top
`documents` band whose `link score` is `below 0.80` is named everywhere and
never linked confidently. Neither coloring shows that on its own.

- **The bands are fixed, not per-corpus quantiles.** A quantile ramp puts some
  concept in the top band even when every concept is rare, and gives one count
  two colors on two corpora. Every band is declared on every bundle, so a band
  keeps its color between exports. The legend lists only the bands that hold
  a concept.
- **Ordered lenses share one blue ramp**, getting lighter as the value
  rises, so the order still reads in greyscale and for the common
  colour-vision deficiencies.
- **A lens with no data is unavailable, not drawn.** An `alias_table`
  resolver scores nothing, so `link score` would show every concept in one
  band, as though they were all equal. The picker lists such a lens as
  unavailable and the panel says why. The same goes for `documents` when the
  linking rows carry no `document_id`. A concept that has no value in a lens
  that is otherwise available (an unscored link in a scored corpus) is drawn
  grey, never in the lowest band.
- These four names are reserved: `--dimension mentions=...` is refused before
  anything is read.

The caption counts what the cloud leaves out. A `--top-n` cap reads "200 of
4,318 concepts" rather than "200 concepts", and mentions entity linking left
unmatched, which have no node to draw, are given as a number: "1,204 unmatched
mentions not drawn".

### Reach the source

**Reach the source** (issue #678). The map is an aggregate: it says a concept
was named in 300 documents and by whom, never what was said. `--context-model`
plus `--serve` adds a **Show me a sentence** button to the detail card, which
fetches one chunk naming that concept through the project's governed context
service.

```bash
stel --project-dir path/to/stel_project concept-cloud \
  --linking-model link_entities \
  --context-model sec_context_chunks \
  --serve --port 8081 \
  -o cloud.html
# Serving cloud.html at http://127.0.0.1:8081/  (Ctrl-C to stop)
```

- **No sentence is in the artifact.** The bundle carries the model's *name*
  and nothing else from the serving side; the text is fetched on click while
  the server runs, and is cached only in the page for that view. An artifact
  you email to someone carries the aggregates it always did.
- **It is `ContextService` answering** — the same object `stel mcp serve`
  wraps — so a sentence has passed the same authorization and the same
  policy filter an agent's would, against the same pinned generation, and
  leaves a query-log row naming `stel concept-cloud` as the client.
- **The button only appears while stel is serving the page.** The viewer
  probes its own origin first, so an artifact opened from disk shows no
  affordance rather than one that cannot work.
- **The card says how the sentence was found.** A concept whose
  `canonical_id` is a declared `vocabularies:` term is fetched scoped to that
  term, so the chunk is one entity linking actually linked to it ("linked to
  Federal Reserve"). A concept no vocabulary declares can only be matched as
  text ("text match on its name") — a weaker claim, and it is labelled as
  one.
- **Single-operator, loopback only.** The process is the principal, exactly
  as over stdio, so the bind address is `127.0.0.1` and is not configurable.
  Requests that do not name this server — a foreign `Host`, a cross-origin
  `Origin`, or a lookup not labelled `Sec-Fetch-Site: same-origin` — are
  refused, and no CORS header is emitted; the endpoint also
  accepts only concept ids the served bundle contains, so it cannot be driven
  as a general search proxy. It is a tool for the operator at the keyboard,
  not a server to put in front of anyone else.

`--serve` serves the artifact it just wrote, so re-browsing means re-running
the export. `--context-model` without `--serve` is useful on its own: it
records the model in the bundle, ready for whenever it is served.

### Star map prerequisites

The cloud is keyed on `canonical_id`, so an entity-linking
(`link_entities`) model must have run; and human-readable node labels require the
NLP/linking models to set `include_text: true` (otherwise nodes show ids), or a
`--names-model` that supplies them directly.

### What the artifact contains

The artifact reads only exported/queried output tables — no
warehouse credentials ever enter it, and raw document text appears only when the
operator opted into it upstream. The bundle is a versioned contract
(`ConceptCloudExport`, `schema_version`), so the static viewer and the export job
evolve independently. The current version is 8. A bundle from any other version
is refused by the artifact rather than read as current.

## Append-only logs

Artifacts are per-run files, replaced each run, so any question spanning more
than one run means scraping a directory of JSON. Two opt-in warehouse tables
make those questions queries instead. Both are **append-only** (the history is
the artifact), both create their relation on first write, and both are **off by
default**.

```yaml
my_project:
  outputs:
    dev:
      warehouse: { type: duckdb, path: ./target/stel.duckdb }
      run_log:
        enabled: true
        relation: stel_run_log        # default
      mcp_query_log:
        enabled: true
        relation: stel_mcp_query_log  # default
        capture_query_text: false     # default — see below
        flush_max_rows: 100           # default
        flush_interval_seconds: 5.0   # default
```

**`run_log`** (issue #306) — one row per model per `stel run` or `stel build`
invocation: `invocation_id`, `model_name`, `kind`, `status`, resolved
`provider`/`provider_model`/`provider_implementation`,
`rows_processed`/`rows_skipped`/`rows_written`, `api_calls`, `cache_hits`,
`input_tokens`, `output_tokens`, `estimated_cost_usd` (when the profile sets
`llm.pricing` or `embedding.pricing`), `duration_seconds`, `started_at`,
`completed_at`. `stel plan` reads `estimated_cost_usd`, `rows_processed` and
`cache_hits` back to price a reprocess before it runs. This is a
durable sink for numbers stel already meters, not a second meter.
`started_at`/`completed_at` are the model's own span; a `skipped` row, which
the runner never started, carries the invocation's. A model that failed is
logged under its configured `kind` with the duration it actually spent and
the rows it had processed before the failure (issue #623) -- a search
publish that wrote 73 pages over six hours before its index build failed
shows six hours and 1.8 million rows, not zero of each. A `status:
budget_exceeded` row makes a tripped budget visible after the fact rather than
only in the terminal output of the run that hit it. `tests_passed`/
`tests_failed`/`tests_warned`/`tests_skipped` (issue #575) carry a build's
per-model test outcome. `tests_skipped` counts tests that were switched off on
purpose, such as a disabled `embedding_canary`, so a row that ran nothing is
not mistaken for one that had no tests. They are null on a `stel run` row,
which has no notion of tests, and on a `skipped` row: a build writes one for
each selected model that never ran because an upstream model errored or
hard-failed a test, so it can be told apart from a model that was not
selected. A `status: unchanged` row (issue #573) is a model whose sync
watermark proved its parent published nothing it had not already seen and
whose own `code_version` matches every row it has published: an ordinary
incremental model that had nothing to scan for and did not. `documents_skipped`
still reports the real published row count, matching what a full scan would
have found.

**`mcp_query_log`** (issues #329, #528) — one row per served tool call, for
every tool: `logged_at`, `tool`, `request_id`, `client_name`,
`client_version`, `transport`, `principal_id`, `tenant_id`, `model_name`,
`target_id`, `mode`, `query_fingerprint`, `requested_limit`,
`candidate_limit`, `filters`, `detail`, `snippet_chars`, `max_entities`,
`response_budget_chars`, `rows_dropped`, `result_count`, `zero_results`,
`returned_chunk_ids`, `top_score`, `served_generation`, `served_degraded`,
`served_safe_error_code`, `phase_ms`, `elapsed_ms`, `error_code`, `scope`,
`group_model`, `group_result_count`, `group_error_code`. Written **after** authorization and policy
filtering, so a row reflects what the caller was allowed to see — a log of
pre-filter hits would leak the existence of documents the principal cannot
read — and a denied request logs nothing. A refused request that is logged
(a timeout, an index that is not serving, a bad argument, an internal
failure) carries the `principal_id` identity resolved to, so the log can say
who was turned away (issue #622); its `tenant_id` stays null, because the
tenant comes from the policy filters authorization compiles and a refusal
compiled none.

`zero_results` is the cheapest retrieval-quality signal there is: a question
the index cannot answer is what a chunking or metadata gap looks like from
outside, so it is a column rather than something to reconstruct. On a
`list_context_models` row it says something different and equally useful — a
caller who can see no models at all is usually a grants misconfiguration.

`tool` names which tool served the call. A `get_sharing_policy` row has a time
and a principal, and names no model or target. The schema is search-shaped because
that is where it started, so the columns a tool has no answer for are **null
rather than zero**: a listing has no mode, no generation and no phases and
does not claim any. `target_id` is what a call asked for when that is one
thing — a document id, a lineage reference, or an entity id — and is null for
a search, whose subject is the query. A `get_entity_neighbors` call started
from a `term` is the same: `target_id` is null and the term is recorded as
`query_fingerprint`, with its text in `query_text` only under
`capture_query_text`. Every row carries the whole column set, so a
reader never has to know which release added which column.

`detail`, `snippet_chars`, `max_entities` and `response_budget_chars` are what a
search asked for, null where it did not say (`detail` is `lean` then), and
`rows_dropped` is how many results
[`response_budget_chars`](mcp-reference.md#asking-for-shorter-results) left out, null
without one. `result_count`, `zero_results` and `returned_chunk_ids` are from before
that, so a small budget never reads as a question the index could not answer.

`client_name` and `client_version` come from the MCP `initialize` handshake,
and are the only way to tell which client is querying an index: a desktop chat
client and a coding agent reach the same server over the same transport, and
neither writes a record the server can read. Both are null when a client sends
no `clientInfo`, as the protocol permits.

`phase_ms` is the same breakdown `stel search -v` prints, as JSON
milliseconds, per request rather than per run: `compile`, `warehouse_connect`,
`lease`, `embed`, `store_open`, `inspect`, the searches, and `fuse`. Phase
names and durations only — no query text and no row values, the same content
already considered safe to log at INFO. `filters` records the *user* filters
of the request, never the policy filters: those are the authorization context
the service computed, and logging them would record the shape of a tenant
boundary beside the principal it applies to. It records each filter's **field
and operator, and its value only under `capture_query_text`** — a filter value
is user-authored content exactly as a query is (`email eq
alice@example.com` is a person's address written by a caller), so it follows
the same opt-in. Field and operator are not: they name the index's own
declared attributes, already public in the catalog, and they are what answers
"how often do agents filter, and on which fields". `served_generation` names the
index build that answered, so latency and recall attach to a generation rather
than to a model name that outlives it. `served_degraded` is true when that
generation is the last one that served readers before a republish failed,
rather than the ready one — read from the query lease itself, not inferred
from `result_count`: a degraded index answers "nothing matched" exactly as a
ready one does, and a reader looking only at the results could not otherwise
tell a stale answer from a healthy one (issue #617, ask 3).
`served_safe_error_code` names why, mirroring the code `stel serving status`
already shows an operator. Both are null on a refused call, where there is no
lease to ask, and on every non-search tool.

`error_code` is null on a served answer and carries the contract code on a
refused one — a timeout, a size cap, an internal failure. A search that
succeeded and was then refused for exceeding `max_response_bytes` keeps its
row, stamped with the code: what the query did is the useful half of a
size-cap failure. `zero_results` is null on any row carrying an `error_code`,
because a refusal is not a question the index could not answer, and counting
one as such would inflate the very rate a chunking or recall decision rests
on. **Two codes are
never logged**: `missing_principal` and `not_found_or_denied`. Logging happens
after authorization, so a request refused there leaves no row at all and the
log cannot be used to probe which models exist. Every code that *is* logged
describes what the server did rather than what the caller was allowed to see.

`scope`, `group_model`, `group_result_count` and `group_error_code` are for a
personal server that [reads its group's
too](mcp.md#one-server-that-reads-the-group-too) (issue #1020), and are null on
any other. **Every other column describes this server's own retrieval**, so:

| Call | `scope` | Group columns | The rest of the row |
|---|---|---|---|
| A search that named no `group_model`, or any other call on this project | `personal` | null | as above |
| A merged search | `personal` | The model asked, and the hits the group answered with or the code it failed with | the personal half, exactly as if it had been searched alone |
| A call with `scope: group` | `group` | The same | What was asked (mode, limits, fingerprint, filters); `model_name`, `target_id`, `result_count`, `zero_results`, `elapsed_ms` and `error_code` are null |

So a group that found nothing is never a zero-result question for your index,
and `model_name` never counts a group model with one of yours that has the same
name. `error_code` is a refusal by this server and `group_error_code` one by
the group or on the way to it. The latter may be `missing_principal` or
`not_found_or_denied`: it is the group's answer to you, in your own log. A group
half left out for size or time is a `group_error_code` as well. Nothing else
from the group is logged: no id, text or message. The four columns are added to
an existing log relation by the first write after an upgrade, as null on the
rows already there.

**Rows are batched off the request path.** A served query hands its row to an
in-process buffer and returns; a background thread writes whole batches,
flushing after `flush_max_rows` rows or `flush_interval_seconds`, whichever
comes first, and again at shutdown. That matters more than it sounds: one
append per query means one warehouse connection and one write job per query,
which on BigQuery is seconds charged to the query that produced the row. The
interval is what makes a quiet server's last query land rather than waiting
for the next one.

The buffer is bounded and **lossy under pressure**: if writes fall behind far
enough to fill it, rows are dropped with a warning rather than queued without
limit or pushed back onto the caller. A log line must never cost an answer,
in failure or in latency.

### Two rules worth knowing

**A log never fails the thing it logs.** Writes are best-effort: a warehouse
that rejects one, a permission an operator forgot, a relation someone renamed
— none of that turns a successful run into a failed one, or a served MCP
answer into an error. Failures are a single warning naming the exception
class. The query-log write also happens *outside* the MCP request deadline —
and, since #528, off the request path entirely — so a stalled warehouse can
neither spend a caller's timeout budget nor slow a served answer.

Both relations are created with **explicit column types** rather than types
inferred from the first batch — otherwise a first run with no LLM model (or a
first query returning nothing) would fix a column as the wrong type and every
later row would fail to append, silently, given the best-effort rule above.

**`capture_query_text` is a second opt-in.** It stays off even when the query
log is on. The fingerprint is always recorded and answers "which questions
repeat, and which return nothing" without storing what anyone typed; turning
the text on records user-authored content in your warehouse, which is a
separate decision. Everything else written to either log follows the artifact
rules — resolved identity and aggregates only, no prompt text, no document
text, no credential values or environment-variable names.

Retention and pruning are yours: the tables are primitives, and anything
reading them is a downstream concern.

## Agent transcripts

`stel transcripts` converts Claude Code and Codex session transcripts into
`transcript/v1` landing documents — one reduced JSON file per session, or per
thread for Codex, plus [one per Claude Code subagent](#claude-code-subagents)
if you ask for them — that an ordinary local `json` source then consumes (issue #360). The session is
the document and the *exchange* (one user prompt plus every assistant and
tool turn it caused) is the unit chunks attribute to: each exchange renders
under a `## [<ordinal>] <prompt>` markdown heading, so a `chunk:` model with
`headings.pattern: '^## (\[\d+\] .+)$'` names every chunk's exchange in its
`section` column.

```bash
stel transcripts convert <transcript.jsonl> --out <landing-dir>   # e.g. from a SessionEnd hook
stel transcripts sync --out <landing-dir> [--json]                 # scan ~/.claude/projects and ~/.codex/sessions
```

**`sync` exits 1 when something did not land** (issue #1114), so a scheduler
sees it: a transcript that could not be read, one whose session id cannot name a
file, or a compressed rollout left unread for want of the `zstd` extra. The
other sessions still land. It also exits 1, and reads and writes nothing, when
a folder given to `--claude-dir` or `--codex-dir` does not exist, or when
neither default folder does: a drive that is not mounted must not pass for "no
sessions". Using one harness only is fine, since the other's default folder may
be absent. To leave a harness out, point its option at an empty folder. `--json`
prints the counts: see [JSON results](#checks-test-source-freshness-and-transcripts-sync).

**What `sync` reads** (issue #1045). Under the Claude Code directory, each
`<project>/<session>.jsonl`. Under the Codex directory, at any depth, both
`*.jsonl` and `*.jsonl.zst`: current Codex releases write their rollouts
zstd-compressed. Claude Code writes plain JSONL only, so its `.zst` files are
not looked for. Discovery follows no symlink or Windows junction, to a file or
a directory; a linked entry is skipped. `convert` reads either form of a file
it is given.

A compressed rollout converts to the same document as the plain file it
decompresses to; only `source_path` differs. It is read as a stream, never
decompressed whole, and refused once it decompresses past 256 MiB or holds a
line longer than 16 MiB (the largest real rollout seen was under 9 MB), so a
few kilobytes of zstd cannot cost gigabytes. A refused, corrupt or truncated
`.zst` is skipped and named on stderr with a fixed reason (`decompresses to
more than 256 MiB`, `has a line longer than 16 MiB`, `is not a valid zstd
stream`, `is not UTF-8 text`), never a line of its content; the other
sessions still convert and the command exits 1. On Python before 3.14,
reading `.zst` needs the `zstd` extra (`pip install 'stel[zstd]'`); without
it `sync` converts everything else and reports how many compressed rollouts
it left unread, with that command, and `convert` of a `.zst` stops with it.

Reduction is the contract, not a tuning knob: user prompts (truncated beyond
4,000 characters — pasted bulk content does not land whole) and assistant
prose are kept; thinking blocks, tool result bodies, and tool argument values
are dropped. Each tool call contributes one line — name, argument
fingerprint, ok/error, and the byte count of the output that was dropped —
and the file paths named by file-bearing arguments, or by Codex's own report of
a patch, become per-exchange `files_touched`, the corpus's best search filter.
Sidechain (subagent) records never land in the session's document, and meta
records and Codex instruction/environment messages never land at all.

Claude Code also writes some output as an ordinary user turn, and that is
dropped too (issue #972): a `!` shell command and its output
(`<bash-input>`, `<bash-stdout>`, `<bash-stderr>`), a slash command's output
(`<local-command-stdout>`, `<local-command-stderr>`), a background task's or
subagent's completion notice (`<task-notification>`), and the summary
compaction writes (a record flagged `isCompactSummary`). Everything from
the first wrapper's opening tag to the last wrapper's closing tag goes, to
the end of the text if none is closed, so output that prints a closing tag
cannot end its wrapper early; words a prompt types before and after are kept.

**stel's own MCP calls are the one exception** (issue #380). A
`search_context` call against stel's server carries the retrieval judgment
the feedback loop is built on, so each one lands in the exchange's
`context_calls` as structured fields — the context model queried, the
`query_fingerprint`, the returned `context_id`s and `chunk_id`s, whether the
call returned nothing, and which of the returned ids the assistant went on to
name in the prose that followed. A call that *failed* records its MCP
`error_code` and is never marked `zero_results`: a denied or timed-out search
returned nothing because it failed, and counting it as an empty retrieval
would corrupt the zero-result rate this corpus exists to measure. Only values
shaped like stel's own are copied out: an id that is not 32 lowercase hex
characters is dropped, and an error code that is not one of stel's MCP error
codes lands as `unknown`. The result body itself is still dropped, and
the fingerprint uses the same function and domain as the MCP query log, so a
transcript row joins directly to a served-side log row.

Recognition keys on the response's own `mcp_context/v2` marker rather than on
the MCP server's name, which is operator-chosen in client configuration: a
tool named like stel's that answers something else is not treated as one.
Query *text* stays out unless `--capture-context-queries` is passed, the same
separate opt-in `capture_query_text` is for the query log.

**Each returned id carries a scope** (issue #1017): `personal`, `group` or
`unknown`. `returned_context_scopes` and `returned_chunk_scopes` line up with
`returned_context_ids` and `returned_chunk_ids`, one scope per id. The value is
the response's own `scope` label (ADR-0082). A server that [reads its group's
too](mcp.md#one-server-that-reads-the-group-too) sends it on every answer; one
with no group server attached never does, and neither did any server before that
release. A label that is missing, null or anything else is recorded as
`unknown`. Treat an `unknown` id as one that may be the group's.

**Calls that read context without searching land in `context_reads`**, apart
from `context_calls`, so they are never judged as retrievals:

| Tool | Why it is recorded |
|---|---|
| `get_document` | Returns a document's text. The ids asked for land as `requested_document_id` and `requested_document_version_id`, null if they were not stel ids |
| `get_context_lineage` | Returns a record's source, citation and entities |
| `get_entity_neighbors` | Returns entities, relations and the citations behind them |
| `search_context` | Only when its result could not be read, so it cannot be a `context_calls` entry |

Each entry has the tool, the model, the returned document, version, context and
chunk ids, one `scope` for all of them (these responses carry one label), and
the `error_code` of a failed call. No text, title, attribute or search term
lands. `list_context_models` returns no context id and is not recorded.

`ids_status`, on both kinds of entry, says whether the record can be relied on
to name everything the call returned:

| `ids_status` | Meaning |
|---|---|
| `complete` | Every returned id is listed. A failed call that returned nothing is complete |
| `partial` | Something came back whose id was missing or not a stel id |
| `unreadable` | There was a result, but not a whole stel response: cut short, saved to a file by the harness, or a plain-text error |
| `no_result` | The transcript holds no result for the call |

An unreadable or missing result has no contract marker, so such a call is
recorded on its tool name, unless its arguments or its result's own
`schema_version` show it was another server's tool. A same-named tool from
another server can therefore appear as `unreadable`.

Two kinds of read leave no entry in a session's document. A Claude Code
subagent's calls are not there; the tool that started it is still in
`tools_used`, and its reads are recorded in [its own
document](#claude-code-subagents) if you land those. Neither is anything read
before the first prompt.

These fields make the document `transcript/v1.2`. The change is additive: `v1`
and `v1.1` documents remain valid, and there `context_reads`, `ids_status` and
the scopes are null, meaning not recorded. An empty `context_reads` means the
exchange made no such call.

**Each document records its repository and workflows** (issue #1038), so a sharing
rule (ADR-0083) can match a session by `repo` and `workflow`.

`repository.identity` is a lowercase host and path, such as
`github.com/acme/platform`. The HTTPS and SSH remotes of one repository give
the same value (`https://github.com/acme/platform.git`,
`git@github.com:acme/platform.git` and `ssh://git@github.com:22/acme/platform`
all do). Any user, password, token and port in the remote URL is dropped before
the value exists, and the URL itself never lands. A remote that is not a plain
host and path, such as a local path or a URL with a query string, is
`unrecognized_remote` rather than stored as written.

`repository.source` says how the value was obtained:

| `source` | Where it came from |
|---|---|
| `transcript` | The remote Codex recorded in `session_meta` when the session started |
| `checkout` | The git config of the session's working directory, read when the transcript was converted. A Claude Code transcript records no remote, so this is the only source for it. It describes the directory as it is now: one moved, deleted or re-pointed since gives a different answer |

The checkout read parses the repository's own `config` file, following a
worktree's `.git` file to it, and runs no git command, since the directory is
named by the transcript. It does not apply global config, `include` files or
`insteadOf` rewrites. With several remotes it takes `origin`, so a fork's
checkout records the fork.

`identity` is set only when `repository.status` is `known`. Every other status
is unknown, and a rule that matches on the repository treats it as possibly
any repository:

| `status` | Meaning |
|---|---|
| `known` | `identity` is set |
| `no_directory` | The transcript records no working directory; `source` is null |
| `missing_directory` | The directory no longer exists, or is not an absolute path on this machine |
| `not_a_repository` | The directory is in no git checkout |
| `no_remote` | The checkout, or Codex's record, has no remote |
| `several_remotes` | Several remotes and none is `origin` |
| `unrecognized_remote` | The remote is not a plain host and path |
| `unreadable` | The git config could not be read, is a symlink, or includes another file that may hold the remote |
| `several_repositories` | The session's working directories do not all give the same answer, including when one of them can no longer be read |

`workflows` lists what the session ran, each kind and name once, with the
`exchange_ordinal` it first appeared in:

| `kind` | Claude Code | Codex |
|---|---|---|
| `scheduled` | A scheduled task's prompt, `<scheduled-task name="...">`; its local `file` path is not kept | An automation's session (`thread_source: automation`), named by the prompt's `Automation ID` |
| `slash_command` | A prompt that opens with `<command-name>`. A skill the person runs by its slash name lands here: the transcript does not tell the two apart. The command's arguments are not kept | Not shown in rollouts |
| `skill` | The agent loading a skill with the `Skill` tool | Not shown in rollouts |

A `name` that is not a plain identifier (letters, digits, `:`, `.`, `_` and `-`)
is null: the workflow ran, under an unknown name. An empty `workflows` means
the transcript showed none. A Codex rollout without `thread_source` cannot show
an automation, so its `workflows` is null rather than empty.

These fields make the document `transcript/v1.3`. `v1` to `v1.2` documents
remain valid, with `repository` and `workflows` null, meaning not recorded.

**Each Codex thread is its own document** (issue #1052). A Codex session's main
thread, its subagents and its forks each write a rollout. A document's
`session_id` is the thread's own id (`session_meta.id`), so each lands in its
own file, and `session_group_id` is the id they share (`session_meta.session_id`):
group by it to put a session back together. On the main thread the two are
equal. A rollout with no `id` uses the shared id for both. `session_group_id`
is null when it was not recorded: in a document older than `transcript/v1.4`,
in a rollout with no usable `session_id`, and in a Claude Code session's own
document. A [Claude Code subagent's](#claude-code-subagents) has its session's
id there.

A fork's rollout can open with a copy of its parent's history. stel does not
remove it, so those exchanges are in both documents, and so are the
retrieval judgments and correction inputs derived from them, each under its own
`session_id`. A count over those rows counts a repeated exchange once per
document.

This field makes the document `transcript/v1.4`. `v1` to `v1.3` documents remain
valid.

**Each search records which sides it asked** (issue #1056). A `context_calls`
entry has the `scope` and `group_model` the call passed, which say whose model
`model` is and whether the personal store was searched:

| Field | Value |
|---|---|
| `requested_scope` | `personal` or `group` as passed; `omitted` when the call left it out, so the server's default, `personal`, applied; `unrecognized` for anything else |
| `requested_group_model` | The group model's name, or null |
| `requested_group_model_status` | `named`; `omitted` when the call left it out or passed null; `unrecognized` when the value was not a stel model name (letters, digits and `_`, at most 128 characters) |

All three are null when the request was not recorded: in a document older than
`transcript/v1.5`, or for a call whose arguments the transcript does not hold in
readable form. Do not read null as `omitted`. An unrecognized value is never
copied. A `search_context` call whose result could not be read is in
`context_reads`, which does not have these fields.

These fields make the document `transcript/v1.5`. `v1` to `v1.4` documents remain
valid. To record them for past sessions, run `stel transcripts sync` and then the
project as usual; no `--full-refresh` is needed. `sync` rewrites the document of
every session still on disk, so models built from them, embeddings included,
process those documents again. A session no longer on disk keeps its older
document and the rows it had.

**Token usage and models** (issue #1094). A document's `usage` has the tokens of
the replies in it, and `models` the language models that wrote them:

| Field | Value |
|---|---|
| `usage.output_tokens` | Tokens written, reasoning included |
| `usage.new_input_tokens` | Input not read from the prompt cache, including what was written to it |
| `usage.cache_read_tokens` | Input read from the prompt cache |
| `models` | Names as the harness recorded them, sorted |

- **Null means not recorded, never zero.** If one reply is missing a count, that
  total is null, because the sum of the others would be too low.
- **A reply is counted once.** Claude Code repeats its usage on every record the
  reply spans, and Codex reports running totals; neither is added up.
- **A document counts its own transcript.** A Claude Code session's `usage` leaves
  out its subagents, and each Codex thread has its own, so adding them together
  counts nothing twice. A session continued under a new id, or a fork, can open
  with a copy of earlier replies, and those are in both documents.

**Files edited** (issue #1095). `files_edited`, on each exchange and on the
document, lists the files of `files_touched` that the harness's own editing tool
changed: `Edit`, `MultiEdit`, `Write` or `NotebookEdit` in Claude Code, and
`apply_patch` in Codex. Paths are as the harness wrote them, as in
`files_touched`.

- An edit that failed, was refused, or has no result in the transcript is not
  listed.
- An edit made by a shell command or an MCP server's tool is not seen.
- **Null means not recorded.** Some Codex subagent rollouts hold a patch without
  saying which files it changed. That exchange's `files_edited` is null, and so
  is the document's. An empty list means no edit was seen.

These fields make the document `transcript/v1.7`. `v1` to `v1.6` documents
remain valid, with all of them null. Only Codex documents with patches changed
in `text` and `files_touched`, which now name the patched files.

**The other threads a document involved** (issue #1115, ADR-0102).
`involved_session_ids` lists the `session_id` of every other document whose
thread the transcript shows it started or exchanged messages with. It is what a
check over everything a session read needs, to know which other documents hold
reads of the same session:

| Harness | What is listed | How it is found |
|---|---|---|
| Claude Code session | Each subagent it started, as `<session id>-agent-<agent id>` | The result of the call that started it names the subagent (`toolUseResult.agentId`), whatever the tool is called |
| Claude Code subagent | Each subagent it started | The `agent-<id>.meta.json` of the one it started names it as the parent |
| Codex thread | Each thread it started or messaged | A `SubAgentActivity` item names the thread |

- **The list says what ran, not what landed.** A subagent is listed whether or
  not `--include-subagents` landed its document.
- **A subagent of a copied exchange is listed under the session it ran in.** A
  session continued under a new id opens with the first one's exchanges, and
  their subagents land under the first session's id.
- **Null means not recorded, and an empty list means none.** It is null in a
  document older than `transcript/v1.8`, and when a launch names no thread: a
  Claude Code `Agent` or `Task` call whose result names no subagent (a failed
  launch can still have started one), an id that is not a plain identifier, or
  more Codex `spawn_agent` calls than started threads. One launch that is not
  named makes the whole list null.
- **`automatic_review`** is true when Codex's automatic approval reviewer was on
  at any time in the thread. Each review runs in a thread of its own, which the
  reviewed thread neither names nor counts, so reviews are never in the list. It
  is false for Claude Code, and null when the rollout does not record the
  setting or the document is older than `transcript/v1.8`.
- **A Codex thread that another one started** now has that thread's id in
  `parent_session_id` (`session_meta.parent_thread_id`), review threads included.

These fields make the document `transcript/v1.8`, the version of every document
`sync` writes now, subagents included. `v1` to `v1.7` documents remain valid,
with both fields null; a document older than `v1.8` that sets either is refused.
**The next `sync` rewrites the document of every session still on disk**, so
models built from them, embeddings included, process those documents again; set
`embedding.cache_path` to avoid paying again for text that did not change. No
document's `text` changes. No `--full-refresh` is needed unless you add the new
fields to a model's `fields`.

**Upgrading Codex documents landed before v1.4.** They were named by the shared
id, so threads of one session overwrote each other and only the last one
converted was kept.

1. Run `stel transcripts sync`. Every thread whose rollout is still on disk
   lands under its own id, and a main thread's file is rewritten in place.
2. Remove the superseded files. `sync` never deletes one, and a file named by a
   shared id that no remaining thread has is not rewritten, so it stays as a
   second copy of one thread. This lists them:

   ```python
   import json
   from pathlib import Path

   landing = Path("<landing-dir>")
   documents = {
       path: json.loads(path.read_text(encoding="utf-8"))
       for path in landing.glob("codex-*.json")
   }


   def rollout(document):
       return Path(document["source_path"]).name.removesuffix(".zst")


   relanded = {rollout(d) for d in documents.values() if "session_group_id" in d}
   for path, document in documents.items():
       if "session_group_id" not in document and rollout(document) in relanded:
           print(path)
   ```

   Keep any other file without `session_group_id`: its rollout is gone or was
   not converted, so it may be the only copy.
3. Run the project as usual. Incremental models pick up the new, rewritten and
   removed files, and no `--full-refresh` is needed unless you add
   `session_group_id` to a model's `fields`. Golden sets already promoted are
   files and do not change; one drafted from Codex sessions may cite a shared id
   under `evidence.sessions`.

**Continued Claude Code sessions** (issue #1099). When Claude Code continues a
session under a new id, the new transcript can open with a copy of the first
one's records. Each lands under its own id, taken from the transcript's file
name, so the copied exchanges are in both documents. A file you renamed gets the
id its last records carry.

stel 0.35.0 and earlier named such a document after the first session, and
whichever of the two was converted last replaced the other. The next `sync` lands
both, for every transcript still on disk. If the first session's transcript is
gone, its document may hold the continued session instead, and `sync` leaves it
there as a second copy. This lists those, to delete:

```python
import json
from pathlib import Path

landing = Path("<landing-dir>")
for path in landing.glob("claude-code-*.json"):
    document = json.loads(path.read_text(encoding="utf-8"))
    source = Path(document["source_path"]).stem
    if source != document["session_id"] and (landing / f"claude-code-{source}.json").exists():
        print(path)
```

`sync` skips any transcript modified within `--min-idle-seconds`
(default 300): that file is a live session, and its sealed exchanges land on
a later pass. Landing writes are atomic and named `{harness}-{session_id}.json`,
so a grown session rewrites exactly one document and content-hash-based
extraction reprocesses only it. The session id is read from inside the
transcript, so it must be a plain identifier (letters, digits, `-` and `_`, at
most 128 characters; both harnesses write UUIDs): `convert` refuses any other
with an error naming the file, and `sync` skips that file, lists it on stderr
and carries on with the rest. Both parsers are tolerant by contract —
unknown record types and torn tail lines skip rather than fail, since neither
harness versions its transcript format.

`examples/agent_transcripts/` composes the full pipeline: landing files →
`json` extraction → heading-attributed chunks → `agent_context/v1` wrapper
transforms (incremental, with the registry as a keyed reference dep) →
deterministic embeddings → a governed search index with `harness`,
`exchange_heading`, `tools_used`, and `files_touched` attributes.

### Claude Code subagents

A Claude Code subagent writes its own transcript,
`<project>/<session>/subagents/agent-<id>.jsonl`. It lands only when you ask
(issue #1088, ADR-0094):

```bash
stel transcripts sync --out <landing-dir> --include-subagents
stel transcripts convert <subagent.jsonl> --out <landing-dir> --include-subagents
```

**The flag is per landing directory, and every model reading that directory gains
the new documents**: search, retrieval judgments, correction inputs and any count
of sessions or sum of tokens. Without it nothing changes. With it, the sessions' own documents
still do not change, so only the subagents are processed. To keep them out of
one corpus, use a second `--out` directory outside the first (a source reads
subdirectories by default), or give its source a `file_pattern`
that matches session ids only:
`claude-code-????????-????-????-????-????????????.json`.

Each subagent is reduced by the same rules as a session, and its stel searches
and reads are recorded in the same fields. Its document has:

| Field | Value |
|---|---|
| `session_id` | `<session id>-agent-<agent id>`, the same on every sync |
| `session_group_id` | The id of the session it ran in, however deeply nested. That session's own document has null here, so group by `coalesce(session_group_id, session_id)` |
| `parent_session_id` | The `session_id` of the document that started it: the session's, or another subagent's. Null when it is not known |
| `involved_session_ids` | The subagents it started itself; see [the other threads a document involved](#agent-transcripts) |
| `schema_version` | `transcript/v1.8`, as for every document; one landed before v1.7 is `transcript/v1.6` |

The parent comes from the `agent-<id>.meta.json` Claude Code writes beside the
transcript. Without that file, or when it does not say, `parent_session_id` is
null and not guessed. When a session is continued under a new id, Claude Code can
copy its subagents there. A copy is skipped, and `sync` says how many it
skipped, because it is the same subagent under a session that did not start it.

**To stop landing them**, drop the flag. `sync` deletes nothing, so the documents
already landed stay in the corpus and are no longer updated. Delete
`claude-code-*-agent-*.json` from the landing directory and run the project:
incremental models drop those rows and process nothing else.

### Candidate retrieval judgments

`stel.transcripts.transforms.retrieval_judgments` turns the captured context
calls into one candidate row per returned id (#329 phase 3, issue #380). Point
it at the model holding `transcript/v1.1` (or later) rows:

```yaml
transform:
  type: python
  module: stel.transcripts.transforms.retrieval_judgments
  options:
    transcripts: raw_transcripts
```

Each row carries its `judgment` — `cited`, `returned_not_cited`, or
`zero_result` — plus the `query_fingerprint` that joins it to the MCP query
log, the session and exchange it came from, and `id_space`, which names the id
space the candidate is expressed in (`search_context` results carry both a
`context_id` and a `chunk_id`, and an index keys on one or the other, so
promotion reconciles it against the target's `id_field` rather than assuming).

`returned_not_cited` is **not** a negative: an agent may use a chunk without
naming its id. `zero_result` is the one honest negative. Failed calls
contribute nothing at all.

Each row also carries `scope`, the transcript's label for the hit: `personal`
or `group` from a personal server that [reads its group's
too](mcp.md#one-server-that-reads-the-group-too), `unknown` from a server with
no `mcp-upstream`, and null in a document older than `transcript/v1.2`.
`context_model` names the index the hit came from. For a group hit that depends
on [what the call asked for](#agent-transcripts), which `transcript/v1.5`
records:

| `scope` of the hit | What the call asked for | `context_model` |
|---|---|---|
| `personal`, or null | anything | the call's `model` |
| `group` | `scope: group` | the call's `model`, which is then the group's |
| `group` | `scope: personal`, or no `scope` | the call's `group_model`; null if it was not a stel model name |
| `group` | not recorded (older than v1.5), or an unrecognized `scope` | null |
| `unknown`, and no hit of the call is labelled | anything | the call's `model`: an unlabelled server reads one store |
| `unknown` beside a labelled hit | anything | null: it could be either side |

A personal and a group model can have the same name, so filter on `scope` as
well as `context_model` when you need one index.

A `zero_result` row is about the call's `model`, and its `scope` says which side
that is:

| The call | `zero_result` rows |
|---|---|
| `scope: group`, nothing returned | One, `scope` `group`. The personal store was not searched |
| Named a `group_model`, nothing returned | One, `scope` `personal`. The group gets none: the transcript does not say whether it answered |
| Named a `group_model`, and only the group had hits | One, `scope` `personal`, beside the group's hits. Only when every returned id was recorded (`ids_status` `complete`) |
| Any other call that returned nothing, or a document older than v1.5 | One, with a null `scope` |

In a document older than v1.5 a search that only the group answered writes no
`zero_result`: it cannot be told from a `scope: group` one, which never searched
the personal store.

`candidate_id` includes the scope, so an id both sides returned is two rows on
two keys; an id repeated within one side is one row. `stel promote` drafts from
the rows of one context model, so a row with none never reaches a golden set.

`stel.transcripts.transforms.correction_inputs` lists the same scopes beside
its ids: `candidate_context_scopes` is a JSON array aligned with
`candidate_context_ids`, and an id both sides returned is listed once per
side.

These are candidates, never goldens: nothing here is read by
`retrieval_tests:` or `eval:`, and nothing promotes itself at any confidence
(#329 rule 2). Promotion is a separate human step.

### Promoting candidates into a golden set

A promotion is a human judgement, so the artifact is **a reviewed file in the
project**, not a warehouse write — it wants git review, blame, and revert, and
a table nobody opens gives you none of those. `golden_sets/<name>.yml`:

```yaml
version: 1
# Must match the target index's `id_field`.
id_space: context_id
queries:
  - query_id: refund_rounding
    query_text: "rounding policy for refunds"
    relevant_ids: ["11111111111111111111111111111111"]
    promoted_by: alex
    promoted_at: 2026-08-25
    evidence:
      sessions: ["0f5a2c1e-1111-4aaa-8bbb-000000000001"]
      harness: claude-code
      query_fingerprint: ed3b7566a129f02e9b61b2a32da0b58d
```

`stel.promotion.golden_set` materializes it into the relation
`retrieval_tests.golden_set` already refs, so **the evals need no changes**:

```yaml
  - name: promoted_goldens
    depends_on: [ref('retrieval_judgment_candidates')]
    transform:
      type: python
      module: stel.promotion.golden_set
      options:
        path: golden_sets/context_search.yml
        search_model: context_search
    materialization: full
```

Two rules the file enforces, each guarding a way a promotion could produce a
worthless test:

- **Every promoted query names its sessions.** The first question a reviewer
  asks is where a row came from; one that cannot answer is indistinguishable
  from an invented golden. A set written from scratch is a fine model — it is
  just not a promotion, and does not belong in this file.
- **`id_space` is checked against `search_model`'s `id_field`.** A set
  promoted in the wrong space matches nothing and reports zero recall, which
  reads as broken retrieval rather than a mislabelled golden set. The mismatch
  is a hard error naming both spaces.

`query_text` is required and human-owned. The corpus records only a query
fingerprint unless text capture was opted into, and `retrieval_tests` replays
each query through `search()` — so the reviewer supplying or confirming the
text is the step that turns an observation into a re-runnable test.

`depends_on` names the candidates the set was promoted from. Those rows are
not read: the file is the source of truth, and a promoted golden must survive
the sessions it came from being rotated away.

### Drafting a golden set from candidates

Writing that file by hand against a relation of candidate rows is tedious and
error-prone, so `stel promote` drafts it. It drafts; it does not promote —
the output is a file a human reads, edits and merges, and nothing becomes a
golden until that happens:

```bash
stel promote \
  --from-candidates transcripts.retrieval_judgment_candidates \
  --output golden_sets/context_search.yml \
  --promoted-by alex          # prints the draft; nothing is written
stel promote ... --write      # writes it, for review
```

Candidates are grouped by `query_fingerprint`, the identity the corpus and the
MCP query log agree on. That fingerprint hashes the query string alone, so the
same question asked of two context models shares one — candidates spanning
more than one index are **refused**, and `--context-model` narrows them to the
index the set is for. Merging them would put ids from one index into a set run
against another, which the `id_space` check cannot catch when both key on the
same space. The drafted file names its context model in the header.

A search that named a `group_model` gives rows for two models, so a corpus with
such searches needs `--context-model`. If the group's model has the same name as
yours, its rows (`scope` `group`) are left out, and each query that cited one is
reported as skipped. A model seen only in the group is drafted as it is: run
that set against the group's index.

What it does and does not do:

- **Only `cited` ids become `relevant_ids`.** An id that was returned and not
  cited is left out, because an agent may use a chunk without naming it: that
  is absence of evidence, not evidence of irrelevance. It never becomes an
  `excluded_id` either.
- **A query with no citation is skipped and reported**, not dropped. A
  zero-result query is a real signal, but only a human can say what should
  have matched it.
- **`query_text` is filled in from the corpus when it was captured**, and
  shown for confirmation — a transcribed query is more faithful than a
  remembered one. Where the corpus is fingerprint-only, which is the
  sensitivity default, the row carries a placeholder that `load_golden_set`
  **refuses**: an unreviewed draft fails loudly rather than running as a test
  that asks the wrong question.
- **An existing file is never overwritten** without `--force`. It is
  human-owned, and re-drafting over it would discard the review that is the
  point of the artifact. `--output` is confined to the project and refuses a
  path passing through a symlink, matching the loader, which will not read a
  golden set through one.

## Share a note with a group

`stel share` proposes a note from a
[personal project](#a-personal-project-keeps-its-data-local) to a group. The
result is one JSON file that you hand over. stel sends nothing itself. Whoever
runs the group's project checks it with
[`stel intake`](#accept-a-share-into-a-group). The design is
[ADR-0087](adr/0087-a-share-lands-through-a-group-side-command-not-an-mcp-write-tool.md).

You need the `pii` extra with its spaCy model, a
[`sharing.yml`](#sharing-policy) in your project, and the group's own policy
(see [below](#where-the-groups-policy-comes-from)). If you have no rules of your
own, yours can be two lines:

```yaml
version: sharing_policy/v1
rules: []
```

```bash
# 1. Dry run: shows the text, its audience and a hash. Proposes nothing.
stel share propose notes/retries.md --access-group platform

# 2. Accept exactly that text, by its hash. This starts a 24-hour hold.
stel share propose notes/retries.md --access-group platform --accept HASH

# 3. After the hold: check everything again and write the file.
stel share send notes/retries.md --output retries.json
```

Then give the file to whoever runs the group's project, and delete it. It is a
copy of the text, and withdrawing the share cannot reach it.

**What the file holds.** The title and body after redaction, the groups that may
read it, the context ids you declared, a hash of those, the time, and a random
`origin_id`. It has no frontmatter, attachments, file path or personal document
id. The title is the note's first `# ` heading or `--title`, never its file
name. The dry run prints hidden characters as escapes, so what you read is what
is there.

**What can be shared.** A `.md`, `.markdown` or `.txt` file that one of the
project's local sources matches, up to 256 KiB of title and body. A longer note
is refused, not cut. So is one with a frontmatter block that never closes.

**Redaction** always replaces email addresses, phone numbers, IP addresses, and
bank, card, crypto wallet, medical licence and US identity numbers. A policy's
`redact` adds [Presidio entity types](https://microsoft.github.io/presidio/supported_entities/),
such as `PERSON`. If any of it cannot run, the share is refused. It looks for
patterns and misses things. Read the dry run.

**[Credentials](#credentials-in-a-share)** are refused, not redacted.

**When `send` refuses.** Nothing is written if the note was edited or deleted
since you proposed it, if either policy is missing or now refuses it, or if it
is redacted differently than before. Propose it again to go on. Each new
proposal waits 24 hours. A `hold` rule needs `--release-hold` as well.

**`--source ID`** declares a group record you used, by its context id. This
machine does not check it. The group checks, on arrival, that everyone who may
read the share can also read that record. With none declared, nothing checks
it.

**`stel share status`** lists your shares, when each hold ends, and whether the
note has changed or gone since.

**`stel share withdraw NOTE`** cancels a proposal. If a file was already
written, add `--output FILE` to write a withdrawal for the group. The group
can find it until they accept that, and keeps a copy until they run [`stel revoke`](#delete-what-was-taken-back).
`NOTE` can also be the id that `status` shows. Taking a share back is final: the
group refuses it from then on, and `propose` refuses that note. To share what you
know now, write a new note.

stel remembers your shares in `.stel/shares.json`, in the project. It holds note
paths, hashes, any `--title` and times, never a note's text. `stel clean` leaves
it alone. Keep it: without it, sharing a note again makes a second document, and
the first can no longer be withdrawn.

`stel share` is a command and not an MCP tool, so an agent connected to a stel
server cannot share for you. An agent with a shell can run it. The hold is your
time to notice.

### Share an agent session

A session is shared as **findings**: a note you write about it, checked against
the session's [landed transcript](#agent-transcripts). `stel share` calls no
model for this. The design is
[ADR-0093](adr/0093-a-session-is-shared-as-one-findings-file-and-its-sources-are-the-whole-sessions.md).

The landed transcript has to be a file that one of the project's local sources
matches, as a note does. A project from `stel init --template personal` has
that source, over `./transcripts/`. In an older project, add it:

```yaml
# sources/transcripts.yml, after `stel transcripts sync --out ./transcripts/ --include-subagents`
version: 2
sources:
  - name: transcripts
    path: ./transcripts/
    file_pattern: "*.json"
```

The findings file is a note in one of the project's local sources: a title, then
one `## ` section per finding. The first line of each section names the
exchanges it rests on, by the numbers in the transcript's `## [n]` headings:

```markdown
# Why the nightly build stalled

## The lock is held for the whole run, not per model
Exchanges: 4, 7

What we saw, what fixed it, and what we ruled out.
```

```bash
# The landed transcript is a JSON file that `stel transcripts sync` wrote into
# one of this project's sources.
stel share propose notes/build-stall.md \
  --session transcripts/claude-code-0f5a2c1e-….json --access-group platform

stel share propose notes/build-stall.md \
  --session transcripts/claude-code-0f5a2c1e-….json --access-group platform --accept HASH

stel share send --session transcripts/claude-code-0f5a2c1e-….json --output build-stall.json
```

A section that names no exchange, or one the transcript does not have, is
refused. So is text above the first section, apart from the title. stel checks
that the exchange exists, not that the finding is true.

**All of a session's findings are one share.** They travel in one file under the
session's id, so sharing again replaces what the group has, and a finding you
removed is gone. The file is a `share_submission/v3`, or a `v4` when it
[states a repository or workflow](#rules-on-a-repository-or-workflow). It holds the redacted
findings, the audience, the session's id and its `session_group_id`, and the
sources. It holds nothing of the transcript and no path.

**The sources are the whole session's**, and you do not declare them. They are
every group record that any exchange searched for or read, in the session and
in every subagent or thread it [involved](#agent-transcripts). A record your
personal project returned is left out. One whose origin the transcript could
not tell is included, and the group refuses the share if it cannot find it.
`--source` is refused with `--session`. What an agent read early in a session is
still in its context later, so one narrow-audience record narrows who may read
every finding.

**A gap refuses the share, and nothing overrides it.** The dry run says
`Sources: not known` and why:

| The gap | What closes it |
| --- | --- |
| A document converted before `transcript/v1.8`, which cannot say which subagents it started, or before `v1.2`, which records no reads | `stel transcripts sync` again, if the transcript is still on disk |
| A subagent or thread whose document is not landed, or cannot be read | `stel transcripts sync --include-subagents` |
| A search or read whose result could not be read in full (`ids_status` is not `complete`) | nothing |
| A launch that names no thread, such as a failed `Agent` call | nothing |
| A Codex session with the automatic approval reviewer on, or one that does not say | nothing: each review runs in a thread the session does not name |
| More than 1,000 sources | nothing |

When nothing closes it, write what you learned as a note and
[share that](#share-a-note-with-a-group). A note tells the reviewer that nothing
checked its sources.

**`send` works the sources out again.** They are part of the hash, so a session
that has used another record since the dry run has to be proposed again. A
subagent's own document, or one thread of a Codex session, cannot be shared on
its own: share the session.

**`--transcript`** shares the conversation itself, as it was landed and then
redacted, under `--title`. It takes no findings file. Sharing findings is not
consent to it: it is proposed, held and sent on its own, and the org needs a
rule with `content: transcript`. A transcript over 256 KiB is refused, not cut.
Transcripts are where credentials get pasted, and the
[credential check](#credentials-in-a-share) applies.

**`stel share withdraw SESSION_ID`**, with the id that `status` shows, cancels
what is on hold. With `--output` it writes one `share_withdrawal/v2` that takes
back the findings and the transcript, whichever were sent. The group then refuses
both forms of that session for good.

#### A model's first draft

A language model can write the first draft of the findings note. This is a
model in your project and not part of `stel share`, which never calls one.
The personal template ships it **switched off**: the `findings_draft` model in
`models/findings_draft.yml` and the `llm:` block in `profiles.yml` are
commented out, so a new project builds with no provider and no key. Its
README, under "Draft findings with a model", gives the steps.

| Piece | What it does |
| --- | --- |
| `sql/findings_draft_inputs.sql` | Lists the session ids to draft. Only those sessions are sent |
| `findings_draft` | An ordinary [`llm:` model](#llm-transformation-models) over that list. One provider call per session, with its whole reduced transcript as input and one column out, `findings_markdown` |
| `stel share draft --session LANDED --output NOTE` | Copies that session's draft into a new note. Calls no model, prints none of the text, and refuses a path that already exists |

**The provider sees the transcript.** A hosted provider receives the prompts
and replies of every listed session. A model served on the same machine, such
as the `vllm` provider with a local `base_url`, does not send it anywhere.
The draft is stored in the warehouse and in the provider cache, both local
files, and is not written to logs or artifacts.

**The draft is a starting point.** `stel share draft` says so each time, and
tells you if `stel share propose` would refuse the draft as written, for
instance because it cites an exchange the session does not have. It gives the
line number and never the text. Nothing checks that a finding is true: that
is yours to read. `--model` names another `llm:` model, which must have the
columns `session_id` and `findings_markdown`.

**On the group's side** the file goes through
[`stel intake`](#accept-a-share-into-a-group) like any other. A group on stel
0.35.0 cannot read it. The group's `sharing.yml` needs a rule for sessions:

```yaml
  - id: team-sessions
    direction: out
    match:
      kind: [session]
    action: allow
    access_groups: [team]
```

That allows findings. A transcript needs a second rule with
`content: transcript`.

Once a session is proposed, `.stel/shares.json` is a `share_ledger/v2`, which
stel 0.35.0 and earlier refuse to read. It goes back to `v1` when it holds notes
only.

### Credentials in a share

A note that looks like it holds a credential is refused, by `stel share` and again
by `stel intake`. The refusal gives the kind and the line, and shows none of the
text, not even the dry run:

```text
Error: notes/retries.md cannot be shared: it looks like it holds a credential:
  GitHub token, line 7 of the note
```

**If it is real, replace it.** Revoke or rotate the key where it was issued, then
take it out of the note. Deleting it from the note is not enough: it has been in a
plain file, and perhaps in backups, a sync folder or an index of your notes. If a
group's `stel intake` found it, it has also been wherever the submission file has
been. Tell the sender, and delete the file.

**What is looked for**, in the title and the body, before and after redaction:

- Anthropic, OpenAI-style, Google, SendGrid and Stripe keys, and GitHub, GitLab,
  Hugging Face, npm, PyPI and Slack tokens
- AWS access key ids, and AWS secret keys near the word `aws` or `secret`
- Slack and Discord webhook URLs, and passwords inside any URL
- private key blocks, and the `private_key` of a service-account file
- JSON web tokens and `Bearer` tokens
- a value given to a name such as `password`, `secret`, `token` or `api_key`

**It misses things.** It knows these shapes and no others. It does not see a
password in a sentence ("the password is ..."), a key from another vendor on its
own, or a secret split over two lines. Finding nothing does not mean that there is
nothing, so read the dry run.

Commit hashes, UUIDs, context ids and placeholders such as `<your password>` or
`${DB_PASSWORD}` are not refused. A long id given to a name such as `token` is.

**If it is not a credential**, run the same command again with the
`--not-a-credential HASH` that the refusal prints. The text is then shown. The hash
covers that exact text and audience, so any change needs a new one. `propose
--accept` and `send` each ask for it again.

The file then says that you did this, and where. It is a `share_submission/v2`,
which a group on stel 0.35.0 cannot read. A share with nothing cleared is still a
`v1`. The design is
[ADR-0095](adr/0095-a-share-that-holds-a-credential-is-refused-and-an-override-travels-as-a-claim.md).

### Where the group's policy comes from

`propose` and `send` each need the group's `sharing.yml`, and get it from one of
two places:

1. **`--org-policy PATH`**, such as a file in a checkout of the group's repo. It
   is read afresh each time. **When you pass it, it wins**: the group's server is
   not asked, even if the file is missing or not valid.
2. **The group's MCP server**, when you do not. It is the one that
   [`mcp-upstream`](mcp.md#one-server-that-reads-the-group-too) names in your
   target, asked with your token. This needs the `mcp` extra. The group learns that
   you asked, and nothing about the note.

The dry run's `Org policy:` line says which was used. Either way the group
[checks the share against its own policy](#accept-a-share-into-a-group) on
arrival, and that verdict stands.

The server is asked every time, so a changed rule applies as soon as it serves
it. stel keeps
the last policy it got in `.stel/org_policy.json` and uses it only when the
server cannot be reached, does not reply in time or is too busy, and only for 24
hours. The file is readable by you only on Linux and macOS, holds no token or
address, and is safe to delete.

Without a policy the dry run still shows you the text, `Org:` says `unknown`,
and nothing can be proposed or sent:

| What happened | The share is refused because |
| --- | --- |
| No answer, and no copy | the policy could not be read |
| No answer, and the copy is over 24 hours old, or dated later than your clock | the copy is too old |
| The server has no such tool, as an older stel does not | there is no policy |
| The group's project has no `sharing.yml` | there is no policy |
| The policy is not valid, or uses something your version of stel does not know | it is not valid |
| The server refused your token, or you may read none of its models | the policy could not be read |

Only the first two rows look at the copy. An answer that there is no usable
policy also deletes it.

A clock that was set back by less than the copy's age makes the copy look
younger than it is. The group's check on arrival is what catches that.

## Accept a share into a group

`stel intake` is the group's side of [`stel share`](#share-a-note-with-a-group).
Run it in the group's project, with the group's own warehouse credential.

```bash
# 1. Review: shows exactly what would land, and a hash. Writes nothing.
stel intake retries.json --from ana --target prod

# 2. Accept exactly that.
stel intake retries.json --from ana --target prod --accept HASH
```

You need the `pii` extra with its spaCy model, and a
[`sharing.yml`](#sharing-policy) in the group's project with an `allow` for
`kind: [document]`, or for `kind: [session]` to accept
[agent sessions](#share-an-agent-session). A personal project is refused.

**You vouch for the sender.** `--from` is their subject, as in the group's
[grants](mcp.md), and it becomes the owner. Nothing in the file can set it: a
file that names an owner is refused. The row records that an operator, not a
token, verified it.

**Read the text as untrusted.** It will reach other people's agents, and it can
hold instructions meant for them, or for an agent running this command for you.
Hidden characters are shown as escapes. Errors never quote the file.

**What is checked.**

- The file: a regular file and not a link, at most 2 MiB, with no unknown or
  repeated key, up to 256 KiB of title and body, and a content hash that matches.
- Redaction, again. The title and body are redacted under the group's policy, and
  what lands is the result. If redaction cannot run, the file is refused.
- [Credentials](#credentials-in-a-share), again. If one is found, the file is
  refused and its text is not shown. If you know from the sender that it is not
  one, `--not-a-credential HASH` shows the text. You pass it again with `--accept`.
  That the sender cleared it on their side does not clear it here: the review
  shows that as `Sender says:`, and you decide.
- The group's `sharing.yml` as it is now, whatever the sender's copy said.
- Each record the sender declared as a source. It has to be behind one of this
  project's search indexes, and everyone in the audience must be able to read it
  by their groups alone. With none declared, only you check this.
- The time. A file older than what has landed is refused, so an old one cannot
  bring back an earlier version. So is one dated over an hour ahead.
- That nobody took it back. A withdrawn share is refused for good, from its old
  file or a newer one, and so is the same text from another sender. The text is
  not shown.

**`--accept HASH`** covers the text, the audience, the declared sources, the
sender and the policy version. If any of them changed since the review, it is
refused and you read it again. Accepting also releases an org `hold`, which the
review shows as `On hold`. Accepting the same file twice changes nothing.

**A withdrawal file** goes through the same two steps. It removes the row only if
the person named by `--from` owns it. There is nothing to approve, so process it
soon: the text can be found until you accept it. Then run
[`stel revoke`](#delete-what-was-taken-back), which deletes it. A withdrawal for a share that never landed is refused:
delete the share's own file.

**A session** arrives as a `share_submission/v3` or `v4`, and the review has a
`Session:` line with its id and whether it is `findings` or a `transcript`. It
differs from a note in five ways:

- The org rule has to be one for `kind: [session]`, and for a transcript one
  with `content: transcript`. A `deny` or `hold` that names the session's id, or
  the id its Codex threads share, applies.
- Its sources are always listed, and each is checked as above. `none` means the
  sender's stel found that the session used no group record. The list is the
  sender's: you cannot check that nothing is missing from it.
- `Repository:` and `Workflows:` show what a `v4` file states, for your rules
  that [match on them](#rules-on-a-repository-or-workflow). stel cannot check
  either. A file that does not state what a `deny` or `hold` asks is refused or
  held by that rule.
- Findings land as one row with `kind` `findings`, and a transcript as another
  with `kind` `transcript`. `origin_id` is the session's id. A newer file
  replaces the row, so a finding the sender removed is gone.
- Findings must still name their exchanges after the group's redaction, or the
  file is refused.

A session's withdrawal is a `share_withdrawal/v2`. It removes every row of that
session that the sender owns, and the review lists each one.

**Where it lands.** One row per share in `stel_shares`, in the target's schema,
keyed on `share_id`. Only `stel intake` should write to it. `policy_ref` names
every org rule that allows the share, separated by commas, and `accepted_by` is
`STEL_INTAKE_ACTOR` or the OS user. That name tells operators apart and does not
authenticate them. Nothing is published until the project reads the relation and
builds: see [Publish accepted shares](#publish-accepted-shares).

**Warehouses.** DuckDB is tested with real files. MotherDuck uses the same
adapter, but nothing keeps two writers apart there, so run one `stel intake` at a
time. BigQuery is supported and its writes are tested only against a fake client;
it has no null array, so a share with no declared sources reads back with an
empty `source_context_ids`. Snowflake is refused: its adapter cannot write yet.

Like `stel share`, this is a command and not an MCP tool.

### Delete what was taken back

```bash
stel intake withdrawal.json --from ana --target prod --accept HASH
stel revoke --target prod
```

Accepting a withdrawal records it in `stel_share_revocations` and removes the
landed row. `stel revoke` deletes the rest. stel knows what is due, so it takes no
list, and with nothing due it exits 0 and builds nothing. You can run it on a
schedule, from [Dagster](orchestration-dagster.md#delete-what-people-took-back) or
[Prefect](orchestration-prefect.md#delete-what-people-took-back) too. For each share taken back it:

1. checks that the record and the row belong to the same owner;
2. builds every model that is built from `stel_shares`, with its tests. Rows and
   index entries of the share go, and a summary of several shares is made again
   without it;
3. looks for the share's ids in the tables of those models, in stored test failures
   and staging tables, and in every collection of their search indexes;
4. writes a notice, and only then marks the share finished.

**It is finished only when nothing is found.** If the build fails, a copy is found or
the notice cannot be written, it exits 1 and the share stays due. If it is stopped,
run it again. Shares of other people are not touched.

**Search leaves it out before that**, from the moment the withdrawal is accepted.
So do `stel eval` and every tool of the [MCP server](mcp-reference.md#a-share-that-was-taken-back):
a server that is already running stops returning it within 5 seconds.

- **A summary built from the share is left out too**, whole, until `stel revoke`
  ends. Nothing in it says which part came from the share. If `stel revoke` keeps
  failing, it stays out.
- A share that only names this one as a source is still found.
- **If the record of withdrawals cannot be read, every search of the project is
  refused.** The error names `stel_share_revocations`.
- **`stel show`, `stel ui`, `stel concept-cloud`, `stel graph-export` and SQL still
  show the text**, and so does whatever else reads the tables. Only the revoke
  removes it there.
- If your search index is in the DuckDB warehouse file, a running `stel mcp serve`
  holds that file and `stel intake` is refused. Stop the server first.
- A dbt build that runs stel models does not check what it makes against the
  record, as `stel run` and `stel build` do. Run `stel revoke` first.

**What a person has to look at** is listed and not undone:

| Listed | Why |
| --- | --- |
| `citing_share` | Another landed share says it used this one |
| `same_content` | Another sender landed the same text. It stays |
| `golden_query` | A query of a [promoted golden set](#promoting-candidates-into-a-golden-set) judges its records, or came from the session. Edit the file |
| `golden_set_unreadable` | That file could not be checked |
| `downstream` | Each [declared asset](#downstream-assets) that reads a model this built |

stel has no record of pull requests, proposals or documents that used the share.

**A refresh is not a deletion.** A dashboard extract or a dbt snapshot that kept a
row keeps it after it is refreshed. stel names who reads its tables and cannot
prove their copy is gone.

**What stel cannot reach, and for how long it stays:**

| Copy | Kept |
| --- | --- |
| Share files, clones and exports | Until someone deletes them |
| BigQuery time travel, then fail-safe | 2 to 7 days, as the dataset is set, then 7 more |
| Free pages of a DuckDB file | Until the file reuses them or is written out again |
| Old versions of a LanceDB index | 7 days, and then until the next build that changes that index |
| A mirror of a search store, and warehouse backups | As long as you set |
| Embedding and extraction caches, query logs, transcripts | Until you delete them |
| What a model provider keeps | By its own terms |
| Answers already read, and what was done with them | For good |

stel also cannot find a copy that an earlier profile left in another schema or in a
search store it no longer names, a model
that copies the text of a share and none of its ids, or one that is not built from
`stel_shares` through `ref()`. Keep `document_id` or `share_id` in your own models.

**The notice** for the person is a text file in `.stel/revocations/`. It names the
note or session by its id and never quotes it. stel sends it to nobody: hand it
over the way the withdrawal reached you.

**`--json`** prints one result, as described under [JSON results](#json-results).
It names a share by `share_id`, with no owner, session id, title or text:

```json
{"metadata": {"counts": {"due": 1, "finished": 1, "unfinished": 0, "unverified": 0}, "...": "..."},
 "revocations": [{"share_id": "<id>", "kind": "findings", "status": "finished",
                  "found": {"raw_shares": 1, "document_chunks": 3}, "left": {},
                  "review": [{"type": "golden_query", "name": "promoted_goldens", "query_id": "q-1"}]}],
 "downstream": []}
```

`found` counts the rows that held the share, and `left` those that still do; it is
null when they were not looked for. `error.code` can be `revocation_incomplete`,
when the build passed and a copy is left, or `revocation_unverified`, when a row
names an owner its key does not belong to and so was left alone. Neither is
retryable. A build that fails gives the codes `stel build` does.

Like `stel intake`, this is a command and not an MCP tool. It is tested on a DuckDB
warehouse only, with the index in DuckDB and in LanceDB.

### Publish accepted shares

`stel init <name> --template group` scaffolds a group's project: a
`warehouse://` source over `stel_shares`, a model that checks every share
against the policy, and a governed search index over what is left.

**Before anyone shares, tell them this:**

- **Withdrawing waits for the operator.** The text can be found until they accept
  the withdrawal file, and is deleted when `stel revoke` ends.
- **Submission files must be deleted by hand.** Each one holds the full text, and
  stel cannot reach the copies.
- **Redaction misses things.** Someone has to read the text.
- **The operator vouches for the sender.** Nothing checks `--from`.

```bash
stel init ours --template group
cd ours
# edit sharing.yml, then for each share:
stel intake ../retries.json --from ana --target local
stel intake ../retries.json --from ana --target local --accept HASH
stel run
```

The project's `README.md` walks through the whole path, from a personal note to a
search. Until the first share is accepted there is no `stel_shares`, and
`stel run` stops and says it cannot read it.

**The policy is checked on every build.** `document_registry` calls
`stel.sharing.permitted.permitted_shares`, which evaluates each landed row
against `sharing.yml` as it is now. Keep that model `materialization: full`: an
incremental one skips rows that did not change, and would keep publishing a share
the policy has stopped allowing.

| What changed | What the next complete `stel run` does |
| --- | --- |
| The policy no longer allows a share | It leaves the index. The run warns with its `share_id` and the reason, and its row stays in `stel_shares` |
| The rule is restored | The share comes back |
| `sharing.yml` is missing or not valid | Nothing is published, and the run warns. It does not fail, because that would leave the old index in use |
| `redact` names a new type | It is applied to shares accepted under an older policy too, which needs the `pii` extra. A share it cannot run on is left out |
| A new `hold` | Nothing. Accepting a share released its hold |
| A withdrawal was accepted | Search already leaves the share out. The run deletes it from the index. Use [`stel revoke`](#delete-what-was-taken-back), which also checks |

A run with `--select` or `--source-filter` may not do any of this.

**What a build does not check.** The records a share declared with `--source`,
and the sources of a session, are checked when it is accepted and not again. If
one of them is restricted later, the share keeps its audience. Withdraw it, or
narrow the policy.

**A session's findings or transcript** are published by the same model, and the
policy is asked about that session at every build: a `deny` added for its id
takes it out. This needs `origin_id` among the fields `raw_shares` reads, which
a project scaffolded before sessions could be shared does not have. Until you
add it, a session's row is left out and the run says why. A rule that names only
the id a Codex session's threads share is checked on arrival and not at a build,
because the row does not keep that id.

**Rules on a repository or workflow** are asked again with what the sender
stated, which the row keeps in `session_facts`. Your `raw_shares` has to read
that field; a project scaffolded before it existed needs it added to the
`fields` of the extraction and of the model. A share accepted before a rule
asked holds nothing to ask about, so a new `deny` on a repository takes out
**every** session that does not state one. The run names each. Their senders can
send them again.

**Who can find a share.** Rows are never public, and the index filters on
`access_groups`, so a reader needs one of the share's groups. `stel search` has
no verified reader and refuses the index: search it through
[`stel mcp serve`](mcp.md). `stel_shares` and `raw_shares` hold every accepted
share, so do not give readers the warehouse itself. The owner is in
`document_registry.owner_subject`, and not in the index.

#### See which shared sessions used the same record

A session's share carries the group records the whole session used
([ADR-0093](adr/0093-a-session-is-shared-as-one-findings-file-and-its-sources-are-the-whole-sessions.md)).
The template turns those lists into a map that readers walk over MCP:

1. Search the group. A passage of a shared session has an entity named
   `shared_session` in the hit's `entities`.
2. Call `get_entity_neighbors` with its `entity_id` and `hops: 2`. The first hop is
   the records that session `used`, the second the other sessions that used them.

```json
{"model": "shares_search", "entity_id": "ENTITY_ID", "hops": 2}
```

Each edge cites a passage of the share it comes from. A record's key is
`context:` and its `context_id`, which `get_context_lineage` takes.

- **A reader needs both ends.** An edge is returned only to someone who may read the
  share and the record. Nothing says that something was left out.
- **A session that was not shared is not there**, and neither is one that
  `sharing.yml` no longer allows, from the next build.
- **What was taken back is gone at once**, a session or a record, as it is from
  search. The next build or `stel revoke` deletes it from the tables.
- **There are no files on it.** A share does not say which files a session touched,
  or when it ran, so two sessions are joined only by a record. An edited record has
  a new id, and loses the sessions that used the old text.

This is data for an agent to walk, and not a page. `stel ui --sessions` stays a map
of one person's own sessions
([ADR-0108](adr/0108-a-groups-session-map-is-two-models-served-through-get-entity-neighbors.md)).

A project scaffolded before this can add it: copy `session_map` and `session_links`
from a new one, both `models/` and `transforms/`, and add `source_context_ids` to the
two field lists of `raw_shares`. Then run
`stel run --select raw_shares --full-refresh`, and `stel run`.

The template is tested on DuckDB, and was run on BigQuery on 2026-12-30: publishing,
search, withdrawal and the session map. It has not been run on MotherDuck.

## Sharing policy

A `sharing.yml` decides what may leave a personal project for a group.
[`stel share`](#share-a-note-with-a-group) and
[`stel intake`](#accept-a-share-into-a-group) read it, for notes and for agent
sessions.

The design is [ADR-0083](adr/0083-a-share-needs-the-persons-consent-and-the-orgs-permission-checked-on-each-side.md),
and [ADR-0087](adr/0087-a-share-lands-through-a-group-side-command-not-an-mcp-write-tool.md)
adds documents.
There are two policies in the same format: the person's `sharing.yml` in their
personal project, and the org's in the group's project. A share needs both.

```yaml
# sharing.yml in the group's project
version: sharing_policy/v1
rules:
  - id: platform-sessions
    direction: out
    action: allow                   # allow | hold | deny
    content: findings               # findings (default) | transcript
    access_groups: [platform]       # the widest audience allowed
    redact: [PERSON]
    notify: [person, admin]
  - id: platform-notes
    direction: out
    match:
      kind: [document]
    action: allow
    access_groups: [platform]
  - id: incident-review
    direction: out
    match:
      session: [3f2a7c1e-5b0d-4c7e-9a55-0d5b1f7f2c11]
      kind: [session]
    action: deny
  - id: release-review
    direction: out
    match:
      kind: [session]
      repo: [github.com/acme/platform]
      workflow: [release, "release-*"]
    action: hold
```

**Rules.** `id`, `direction` and `action` are required. `match` takes `session`
(session ids), `kind` (`session`, `document`), and
[`repo` and `workflow`](#rules-on-a-repository-or-workflow); the fields combine with AND, a
field's values with OR, and a rule with no `match` applies to everything its
action covers. `content` and `access_groups` belong on an `allow`: an org
`allow` must list `access_groups`, and a personal policy cannot. `redact` adds
entity types to the baseline redaction and never removes any. `notify` prints who
to tell; stel tells nobody. Both go on an `allow`, `hold` or `deny`, and are not
actions themselves.

**The decision.**

- Neither side permits anything by default. The org needs an `allow` rule. The
  person needs one too, or their explicit consent to that one share.
- The strictest rule wins, `deny`, then `hold`, then `allow`, whatever the
  order in the file. Explicit consent does not get past the person's own `deny`
  or `hold`, and a `hold` alone permits nothing.
- An `allow` covers documents only with `kind: [document]`. A `deny` or `hold`
  without `kind` covers both.
- A fact that is not known is not a mismatch: a `deny` or `hold` that depends on
  it applies, and an `allow` does not. A document never has a session, so a
  `deny` that names a `session` also refuses every document unless it says
  `kind: [session]`, as above.
- The audience needs at least one access group and is never public. It must
  fit inside the `access_groups` of every org `allow` that applies, and of every
  non-public source the share used. A wider one is refused, not trimmed. A
  source that cannot be found refuses the share, and so does a session whose
  sources were not recorded.
- A missing, invalid, stale or unreadable policy on either side shares nothing,
  and the refusal names which.

**What the loader refuses.** Unknown keys, any other `version`, a setting left
empty, a setting with no effect where it is written, a repeated rule `id`, YAML
aliases, and anything but a regular, non-symlink file. The matcher `topic`, the
action `require` and `direction: in` are part of the design but not of this
version, and a policy that uses one is refused rather than read without it. So
is one with a `repo` or `workflow` read by stel 0.36.0 or earlier: upgrade
everyone who shares before adding such a rule. Errors give the file, line and setting, never the file's
own text.

`policy_version` is a hash of what the policy says: layout, comments, line
endings and the order of keys, rules and list values do not change it. A rule is
referred to as `<layer>:<rule id>`, such as `org:platform-sessions`.

### Rules on a repository or workflow

A rule can match on where a session worked (`repo`) and what it ran
(`workflow`). Both are read from the landed transcript, as
[`repository` and `workflows`](#agent-transcripts), of the session and of every
subagent or thread it involved. Nothing in the text is looked at. The design is
[ADR-0107](adr/0107-a-rule-matches-a-sessions-recorded-facts-and-the-sender-states-only-what-is-asked.md).

| | `repo` | `workflow` |
| --- | --- | --- |
| Names | `host/owner/name`, such as `github.com/acme/platform` | A slash command, skill or scheduled task, such as `release` or `acme:release`, without the `/` |
| Upper and lower case | The same | The same |
| A `*` at the end | Any ending, so `github.com/acme/*` covers every repository of `acme`, in subgroups too | Any ending. `"*"` alone is any workflow |

There is no other pattern. A URL, a folder such as `C:\work\platform` and a name
without its host are refused, because a rule that can match nothing looks like
one that works. There is no matcher for a project folder: a transcript keeps
only the first folder a session worked in.

**A session can have several.** A `deny` or `hold` applies if it names one of
them. An `allow` permits only if it names all of them, in one rule, because what
was done in the others is in the share too. Commands such as `/clear` count.

**A fact that is not known goes the strict way.** The `deny` or `hold` applies and
the `allow` permits nothing. A repository is not known when a folder has no
remote, is not in git or was gone when the transcript was converted, when the
session's folders are not all in one repository, or when the document is older
than `transcript/v1.3`. A session that ran no workflow is known to have run none:
a `deny` on a workflow does not apply to it, and an `allow` does not permit it.
A note has neither, so put `kind: [session]` on a `deny` or `hold` that should
leave notes alone.

**The dry run says why.** `Repository:` and `Workflows:` show the facts, or what is
missing. `Rules:` lists each rule that bears on the share, yours and the org's:

```text
Repository: github.com/acme/platform (sent, because an org rule matches on it)
Workflows:  release, triage (not sent)
You:        hold (person:release-review), policy 3f0c...
Org:        allow (org:platform-sessions), policy 91be...
Rules:      person:release-review (hold) applies: kind and workflow matched
            org:platform-sessions (allow) permits this: kind and repository matched
```

**What the group learns.** The file states a fact only if a rule in the org's
policy matches on it, and then states all of that fact: every repository, or
every workflow. The dry run marks which, and the hash you accept covers them.
Your own rules never leave your machine.

**What the group can check.** The same decision is made again by `stel intake`,
with the org's policy as it is then. The facts in the file are the sender's
word. A file without them is refused by a `deny`, so skipping the check does not
help, but a file that states something false is not caught. A name is also only
as good as the record:

- A Claude Code session's repository is the `origin` of its folder when the
  transcript was converted, not when the session ran.
- A fork is another repository, and so is the same one under another host name.
- A host that is an alias in someone's SSH config, such as
  `github-work/acme/platform`, can be any server. If the rest of the name fits, the
  rule cannot be checked, and goes the strict way.

**Serving it.** `stel mcp serve` reads the `sharing.yml` of the project it serves
once, at startup, and hands it out through the read-only
[`get_sharing_policy`](mcp-reference.md#the-sharing-policy) tool. Restart the
server to publish a change.

## JSON results

`stel build --json`, `stel run --json`, `stel plan --json`, `stel plan --pending
--json`, `stel test --json`, `stel source freshness --json`, `stel transcripts
sync --json` and [`stel revoke --json`](#delete-what-was-taken-back) print exactly one JSON document to stdout however they end, unless the
process is killed (ADR-0096). A bad option, a project that does not load, a locked
warehouse and a signal all give one. Without `--json` nothing changes: the same
text on stderr and the same exit codes. `run --watch` has no end to report and
prints no result.

An orchestrator should call `build`, which also tests, and read `metadata.outcome`
rather than match text. [`dagster-stel`](orchestration-dagster.md) does this for
Dagster, and [`prefect-stel`](orchestration-prefect.md) for Prefect:

| `outcome` | Exit | Meaning | Retry |
|---|---|---|---|
| `success` | 0 | Everything requested was built and passed. For `plan --pending`, no work | No |
| `success` | 3 | `plan --pending` only: there is work | No |
| `failed` | 1 | A model or test failed. Other rows may have published. For a check: a test failed, a source is too old or missing, or a transcript did not land | Only if `error.retryable` |
| `busy` | 1 | Another process holds the warehouse | Yes, a few times |
| `needs_approval` | 1 | A deletion, reprocess or cost guard refused | Never; a person decides |
| `interrupted` | 1 | Stopped by SIGINT or SIGTERM | When you want the work done |
| `config_error` | 2 | The command line, project or profile is wrong | Never |

No document, or one that does not parse, means the process was killed.

Every payload's `metadata` has:

| Field | Meaning |
|---|---|
| `schema_version` | An integer per payload: `run_results` 2, `plan` 5, `pending` 1, `source freshness` 2, and 1 for each of `test` and `transcripts sync`. Adding a field keeps it; removing or redefining one raises it |
| `invocation_id` | For `run` and `build`, also on the run-event file and the warehouse run log |
| `outcome` | One of the values above |
| `error` | Null on success, otherwise `code`, `message`, `retryable` and `action` |

`target` is null when the command ended before it read the profile. The three
checks have no `target`.

`error.code` is stable, and new codes can be added:

| `outcome` | Codes |
|---|---|
| `failed` | `model_failed`, `test_failed`, `model_skipped`, `command_refused`, `source_root_missing`, `source_root_not_a_folder`, `source_root_unreadable`, `source_unreadable`, `source_stale`, `transcript_not_landed`, `transcripts_dir_missing`, `warehouse_error`, `duckdb_connect_failed`, `motherduck_connect_failed`, `bigquery_writer_claim_retained`, `credential_not_set`, `artifact_write_failed`, `internal_error` |
| `busy` | `duckdb_warehouse_locked`, `bigquery_writer_claimed` |
| `needs_approval` | `source_deletion_refused`, `guarded_full_refresh`, `reprocess_refused`, `cost_refused` |
| `interrupted` | `interrupted`, or `bigquery_writer_claim_retained` when the signal left the writer claim in place |
| `config_error` | `invalid_usage`, `invalid_project`, `invalid_profile`, `invalid_selection`, `missing_dependency`, `invalid_configuration` |

`error.retryable` is true only when the kind of failure says that waiting helps: a
provider error marked retryable, a search index another process holds, or `busy`.
When several models failed it is true only if that holds for all of them. stel says
false when it does not know. `error.action` says what a person should do; for a
refused source deletion it holds the approval option and its token, one for each
model that refused.

#### What a run would refuse (`plan`)

`plan` reports `success` and exits 0 when it could make a plan, also when a run of
it would be refused. Read `refusals`, at the top level beside `models` (issue #1139):

```json
"refusals": [
  {"source": "invoices", "models": ["raw_invoices"], "outcome": "failed",
   "code": "source_root_missing", "message": "Source 'invoices' folder does not exist: ...",
   "retryable": false, "action": "Make the source's folder available or ..."}
]
```

**`[]` means that the plan found nothing that would stop a run of the same
selection. Any entry means that `run` and `build` would exit 1 or 2.** It is null when
the command ended before it had a plan.

| Field | Meaning |
|---|---|
| `source` | The source it is about. Null for the reprocess and cost guards |
| `models` | The selected models it is about: those that extract from a source that cannot be read, the one that would delete, those over their `reprocess_limit`, or those the projected cost comes from |
| `outcome`, `code`, `message`, `retryable`, `action` | What the run's own `metadata` would hold: `failed` with a `source_root_…` code, or `needs_approval` with `source_deletion_refused`, `reprocess_refused` or `cost_refused` |

A run stops at the first of these; the plan lists them all. `needs_approval` is for a
person, and passing its token on without one defeats the guard. The plan assumes an
unfiltered run with no approving option and nobody at a terminal, and reads no
document or model table, so a run can still refuse for a reason it did not see. stderr
has the source refusals too, with any detail that `message` leaves out.

Each row of a `run` or `build` result also has:

| Field | Meaning |
|---|---|
| `tests` | Every test with `name`, `column`, `status`, `severity` and `message`. `[]` when the model declares none, null when its tests did not run: `run` never runs them, and a skipped or failed model has none |
| `dbt_source` | The `source` and `table` names `stel emit-dbt-sources` gives the model by default. Null for a search model |
| `relation` | Where the table is, including a schema set by `relation_schemas`. Null for a search model |
| `data_version` | An opaque string that differs from the last one you saw when stel may have changed the model's table or search index |

**Refresh from `data_version`, not from `rows_written`.** Keep the value you last
delivered and refresh when it differs. If one model publishes and a later one
fails, the retry reports 0 rows for the first model, and its `data_version` still
shows the change.

- stel records a new version in the warehouse before a model's first write, and
  never uses one twice. A run that is killed can report a change that did not
  happen, and never hides one that did. If the version cannot be recorded, the
  model fails and nothing is written.
- It stays the same when a run finds nothing to do. It is new on every run for a
  `full` model, an incremental SQL model and an `eval` model, which write each time,
  even when the rows come out the same.
- `stel serving activate` moves it too: the next build reports the change.
- Null means unknown, so treat it as changed. A skipped model has none, nor does a
  model that failed before it ever had a version.
- A failed model can have a new version, because part of it may be published. Refresh
  only from models that passed.
- It covers what stel writes. An edit made to the table by hand does not move it, nor
  does a run of a stel release that has no `data_version`.

The versions are in `stel_data_version`, one row a model, beside `stel_state`. If
that table is dropped, every model reports one change.

### Downstream assets

A dbt project, a dashboard or a mailer that reads stel's tables goes stale when they
change. Declare it in `stel_project.yml`, and `build` says when it is ready to
refresh (ADR-0096):

```yaml
downstream:
  - name: support_marts
    type: dbt              # dbt | dashboard | other
    depends_on: [ref('tickets'), ref('ticket_summary')]
  - name: support_dashboard
    type: dashboard
    depends_on: [ref('ticket_summary')]
```

All three keys are required. `depends_on` names models, search indexes included. A
name that is not a model, a source, a model named twice, or a `name` that a model,
a source or another entry has, is refused by `stel compile` and every command that
runs models. A dbt project is one entry, because dbt knows which of its own models
read which source. stel never refreshes anything itself.

`stel build --json` has a top-level `downstream` list, with an entry for each
declared downstream that reads a model this build selected:

```json
{"name": "support_dashboard", "type": "dashboard", "ready": true,
 "inputs": {"ticket_summary": "<data_version>"}}
```

**Refresh it when `ready` is true and `inputs` differs from what you last delivered,
and record `inputs` after the refresh succeeds.** A retry, a fixed test and a build
of one model then each lead to the right refresh, and a refresh that failed is tried
again.

- `ready` is false when a model it reads failed, failed a test, was skipped, or was
  not reached before the build stopped. A test with `severity: warn` does not count.
- A model it reads that this build did not select is judged by its recorded version
  alone. stel does not look back at whether an earlier build of that model passed.
- An input is null, and `ready` false, when the model has no recorded version: it was
  never built, was last built by a stel release without `data_version`, or the
  versions could not be read. Building the model once fixes the first two.
- `downstream` is null from `stel run`, which tests nothing, and from a build that
  ended before its first model.

A downstream nobody declared is never reported.

### Checks: `test`, `source freshness` and `transcripts sync`

These three change no model. Each has its own payload under the same `metadata`,
with `invocation` naming the command and `counts` summing the rows (issue #1114).
A result that ended before the command's own work has the same keys, with zero
counts and no rows.

**`stel test --json`** has one entry in `results` for every test that ran:

```json
{"model_name": "tickets", "name": "not_null", "column": "ticket_id",
 "status": "pass", "severity": "error", "message": "",
 "failures_table": null, "failure_count": null}
```

`status` is `pass`, `warn`, `fail` or `skipped`, and `counts` has one key for each
plus `total`. A `fail` gives `failed` with `test_failed` and exit 1; a `warn` does
not. `message` leaves out sample values, as a `build` row's `tests` do. A model
that was never built has one failing `relation_exists` entry. `failures_table` and
`failure_count` are set under `--store-failures`. No tests selected is a `success`
with `results: []`.

**`stel source freshness --json`** has one entry in `sources` for every source:

```json
{"source_name": "invoices", "status": "warn", "newest_age_seconds": 7312.4,
 "file_count": 212, "message": "newest file is 2.0h old (threshold: 1 hour)"}
```

| `status` | Meaning | Exit |
|---|---|---|
| `pass` | Within its thresholds, or it has none | 0 |
| `warn` | Older than `warn_after` | 0 |
| `fail` | Older than `error_after`. `error.code` is `source_stale` | 1 |
| `no_data` | There, with no document that matches or no times to compare, as for a `warehouse://` source | 0 |
| `missing` | Not there: the same sources a run [refuses as missing](#when-source-documents-disappear). `error.code` is `source_root_missing`, also when another source is `fail` | 1 |

`counts` has one key for each, plus `total`. Read the rows if an empty source matters
to you. `newest_age_seconds` is null for `no_data` and `missing`. The newest document
is not named. Every source is checked, also one that no model reads.

A source that is there and cannot be read, for example without access to it, is not
`missing`. It ends the command with `failed`, `sources: []` and
`source_root_unreadable`, `source_root_not_a_folder` or `source_unreadable`. On
Snowflake a relation that is not there is one of these, because Snowflake gives one
answer for "not there" and "not authorized". Version 1 of this payload had no
`missing`, and gave a missing local folder as `no_data` with exit 0 (issue #1139).

**`stel transcripts sync --json`** has counts only. It names no file, session,
title or text; stderr names the files that failed.

```json
{"metadata": {"counts": {"landed": 3, "unchanged": 41, "failed": 1}, "...": "..."},
 "failures": {"unreadable": 1, "invalid_session_id": 0, "needs_zstd": 0},
 "skipped": {"copied_subagents": 0}}
```

| Field | Meaning |
|---|---|
| `counts.landed` | Documents written that are new, or differ from the file that was there |
| `counts.unchanged` | Documents whose landing file already held the same text. The file is written again with the same bytes |
| `counts.failed` | Transcripts that should have landed and did not: the sum of `failures` |
| `failures.unreadable` | Could not be read within its bounds: corrupt, truncated or too large |
| `failures.invalid_session_id` | Its session id cannot name a landing file |
| `failures.needs_zstd` | A compressed Codex rollout, with no zstd module installed |
| `skipped.copied_subagents` | Subagent files under a session they did not run in. Not a failure |

Any `failed` gives outcome `failed` with `transcript_not_landed` and exit 1; the
others still land. A missing folder gives `transcripts_dir_missing`, with nothing
read or written. Neither is retryable: the same file fails the same way until it is
fixed or removed. A session still being written is skipped and not counted, and
lands on a later sync.

### What a result can contain

`error` holds only text stel wrote. It names models
and settings, never a credential, the name of an environment variable, document
text or a provider's response. An error stel cannot vouch for is given by its type
and the detail stays on stderr. Test messages leave out sample values and the text
of exceptions; the terminal still shows them. Two things do carry project text:

- **A row's `errors` pass on the text of an exception that your Python transform
  raised.** Do not put document text or secrets in one, and do not copy `errors`
  into a system that more people can read.
- A custom Python test's returned message is that test's `message`.

`target/run_results.json` holds the same payload as `run` and `build` print,
including after a failure. Two cases leave the file as it was, because no run
started: an option Click refuses, and a `stel_project.yml` that cannot be read in a
project with its own `target-path`. Read stdout, not the file, when you started the
command yourself.

## Artifacts

`manifest.json`, `run_results.json`, `plan.json` and `pending.json` are replaced in
one step, so a reader sees the old file or the new one. On Windows a program that
keeps one open blocks that; stel retries for about two seconds, then fails with
`artifact_write_failed`.

`stel compile` writes the manifest; `run` and `build` write the manifest and
run results under `target-path`:

- **`manifest.json`** — project, sources, models, refs, tags, `code_version` per
  model, the declared [`downstream`](#downstream-assets) assets, and DAG
  nodes+edges+execution order. `dag` has one shape in every project: each node has
  `name`, `kind` and `unique_id`, and `edges`, `execution_order` and a downstream's
  `depends_on` hold unique ids such as `model.shop.tickets`. A project with no
  search or agent-context model writes `manifest_version: 7`; it was 1 while its
  graph used plain names (issue #1111). The shared copy reflects the most
  recent compile, run, or build across all targets. A project
  with a search or agent-context model writes the serving manifest
  (`manifest_version: 6`), which also carries `declarations`: the project's
  `classes:` and `vocabularies:` as compiled, because the MCP server reads the
  declaration from here rather than from the project file (issue #669). v5
  adds the optional `iri` an imported term or class carries (issue #767); a
  declaration with no IRIs is otherwise the same as v4's. v6 adds
  `search_groups`: each segmented search group's members and partition bounds
  as compiled (issue #771).
- **`manifests/<slug>-<digest>.json`** — a copy of the manifest for each
  compiled target. MCP and concept-cloud serving select the copy for their
  resolved warehouse target, including the profile default when `--target`
  is omitted. Manifest healthchecks can make the same selection with
  `ArtifactCatalog.load(project_dir, expected_target=target_name)`.
- **`run_results.json`** — run-level metadata (warehouse target, status, counts,
  elapsed, and `sources_considered`) plus per-model documents
  processed/skipped, rows written, duration, the model's own `started_at` and
  `completed_at` (null on a `skipped` row, which never started), warnings,
  errors, `status`, and the fully-qualified output `relation`. A model that
  failed keeps its configured `kind`, its real duration and the counters it
  reached before failing (issue #623). The payload's `dbt_ml_version` names
  the release that produced it; new row keys such as these two are added
  without a new `schema_version` (now 2), so a consumer
  reads the keys it knows. `outcome` and `error` in the metadata, and `tests`,
  `dbt_source` and `data_version` on each row, and the `downstream` list, are described under [JSON results](#json-results). LLM extraction models also carry
  token accounting in `metrics` (API calls, cache hits, input/output/cache
  tokens, and `estimated_cost_usd` when the profile sets `pricing:`).
  `run`/`build` also accept `--json` to print this payload to stdout. The file
  is removed when a `run` or `build` starts and written when it ends, also when
  it fails, so it never holds an older result than the last command's. After a
  killed command there is no file.
  `metadata.invocation_id` (additive, ALE-1007) is the id of the invocation
  that wrote it: the same id is on the run-event file's lines and in the
  warehouse run log's `invocation_id`, so the three can be joined. It is
  `null` only when a caller of `write_run_results` supplied none.

- **`runs/<started_at>-<invocation_id>.jsonl`** — the run-event file
  (`schema_version: 1`, ALE-1007, ADR-0076), written by `stel run`, `stel
  build` and each re-run of `run --watch`, at the default, `-v` and `--json`
  levels, one JSON object per line and flushed as it is written, so another
  process can follow a run that has not finished (nothing else is durable
  until it ends, and on DuckDB the warehouse cannot be opened while the run
  holds it). Every line carries `schema_version`, `event`, `invocation_id` and
  `ts`. Events: `run_started` (`command`, `started_at`, `pid`, `host`,
  `target`, `warehouse`, `models_selected`, `models_in_project`,
  `model_names`), `source_discovered` (`source`, `documents`),
  `model_started` (`model`, `kind`), `model_progress` (`model`, `kind`,
  `done`, `total`; at most one per model per second), `model_finished`
  (`model`, `kind`, `rows`, `duration_seconds`, `status`, `failed`),
  `model_skipped` (`model`, `reason`) and `run_finished` (`ok`, `errored`,
  `skipped`). It mirrors the ledger: names, kinds, counts, durations and
  statuses, and never `detail()` text, publication messages, error message
  text, credentials or document content. A run that crashes leaves a file
  with no `run_finished`; `pid` and `host` let a reader on the same machine
  show whether the writer is still alive, for display only (ADR-0019). The
  newest 20 files are kept (the oldest is removed when a new one is created),
  and are what `stel ui`'s run history shows, `stel clean` removes them, and a file is created only once a run actually
  starts, so a command refused by validation leaves none. A write failure
  stops the file with one warning and never fails the run. The default stderr
  ledger is unchanged (there is no "started" line). A new key on an event is
  additive within version 1; a removed or renamed one is version 2.

  `embed:` and `search:` models add **wall-clock attribution** to `metrics`,
  as `seconds_<phase>` — for embed, `provider` (time waiting on the embedding
  provider), `publish` (the warehouse write), `read` (pulling batches from
  the upstream snapshot), and `reuse` (reading the existing target to reclaim
  vectors, so it appears only on a resume); for search, `read`, `store_write`
  (the retrieval store upsert), `state` (the ledger reads and state MERGE each
  page costs), and `index_reconcile` (bringing the collection's indexes in line
  with the config — the ANN build when one is needed, a metadata check when
  not; the duration tells you which, and the memory log samples peak RSS at
  this same point). Use them to attribute a slow run rather than guess at it: a
  publish dominated by `state` is a per-page round-trip problem, one dominated
  by `read` is a warehouse or transfer problem, one dominated by
  `index_reconcile` is an ANN build the `index:` choice can move, and one
  dominated by `provider` is none of those.

  A phase absent from `metrics` did not happen — a first embed run has no
  `seconds_reuse` because it has nothing to reuse, which is different from
  reuse that cost nothing.

  On BigQuery the read is broken down further, because only the adapter can:
  `seconds_read_transfer` (waiting on the Storage Read stream),
  `seconds_read_decode` (Arrow decode), and `seconds_read_coalesce` (the
  projection and the copy that batches server pages up to `batch_size`). That
  split is the one that decides whether compression would help: it trades wire
  bytes for client CPU, so a read already dominated by decode gets *slower*
  under it. `seconds_read` is the total time blocked pulling, and the
  difference between it and those three is unattributed.

  These are **summed across threads**, so once provider batches overlap they
  can exceed the model's own `duration_seconds` — that ratio is the
  concurrency actually achieved, and is why both numbers are reported. A model
  that *fails* still reports what it measured: a slow failure is the one worth
  diagnosing.
- **`plan.json`** — written by `stel plan`: per selected model, status
  (`unchanged`, `changed`, `cascade`, `new`, `full`, `rebuild`), `code_version`, the
  state rows it holds and how many carry a stale code version, the rows the
  next run would reprocess (with `reprocess_is_upper_bound` when an upstream
  change makes that a ceiling), the upstream models that caused it, and the
  estimated provider calls. `refusals` lists [what a run would
  refuse](#what-a-run-would-refuse-plan). `alias_guard` on a `link_entities` model
  has `vocabulary`, `guard`, and the counts `aliases` and `flagged` with
  `flagged_aliases`, which are null when [the aliases are rows of a
  model](#names-that-are-also-ordinary-words). `schema_version: 5`. `--json` prints it. A plan that
  fails leaves the last successful one in place.
- **`pending.json`** — written by `stel plan --pending`: per selected model,
  status (`pending`, `none`, `unsupported`, `upstream_missing`, `dry_run`),
  `new_rows`, `deleted_rows`, the partition span and oldest pending value,
  the first cluster column's distinct count, and the bytes estimate.
  `changed_rows` is null unless `--include-changed`. `schema_version: 1`. `--json` prints it.
  A report that fails leaves the last successful one in place.
- **`sources.yml`** — only when you call `emit-dbt-sources`, in dbt's `sources.yml` format.
- **`docs/`** — static HTML site (`stel docs generate`) with project overview,
  Mermaid DAG, per-model pages. Serve locally with `stel docs serve`, which binds
  `127.0.0.1` only (the address is not configurable, and `--port` is the only
  option) and shares its boundary with `stel concept-cloud --serve`
  (`stel.loopback`): a request whose `Host` is not loopback or whose `Origin` is
  cross-origin is refused with 403, no CORS header is sent, and replies are
  `no-store` and `nosniff`. It serves a file by name from `target/docs/` and
  nothing else: a directory URL (other than `/`, which is `index.html`) has no
  listing and answers 404, as do a path with `..`, an encoded separator or a
  drive marker, and any file reached through a symlink or Windows junction. It
  refuses to start when `target/docs` is itself a link or resolves outside the
  project. The pages carry the warehouse path and the last run's errors, which is
  why a page on another origin must not be able to read them.
  `docs generate` re-validates `manifest.json` and `run_results.json` on read: a model
  name that is not a valid model name, or any malformed entry, is an error and nothing
  is written.
- **`stel ui`** — a live, read-only view of `target/` on `127.0.0.1` (default port
  8765; `--port`, `--sentences`, `--previews` and `--sessions` are its only options besides
  the project, profiles and target ones), served through the same `stel.loopback` core
  as `docs serve` (ADR-0076). [Watch a project in stel ui](stel-ui.md) shows how to use it. Pages: `/` (project, sources, models), `/lineage.html`,
  `/model_<name>.html`, `/run.html` (last run, from `run_results.json`),
  `/history.html` and `/runs/<invocation_id>.html` (past runs, below),
  `/plan.html` (`plan.json`) and `/pending.html` (`pending.json`); the docs
  templates are reused. JSON endpoints, each requiring `Sec-Fetch-Site: same-origin`:
  `/api/status`, `/api/project`, `/api/models`, `/api/models/<name>`,
  `/api/lineage`, `/api/run`, `/api/runs`, `/api/runs/<invocation_id>`,
  `/api/plan`, `/api/pending`, `/api/star_maps`,
  `/api/star_maps/<name>` (the bundle). A page whose artifact
  has not been written shows which command writes it, and an endpoint answers 404.
  Pages poll `/api/status` every two seconds and reload when an artifact's
  modification time moves; the script (`static/poll.js`) is vendored, and nothing
  loads from a CDN. It is read-only: no run button, nothing is executed, no
  warehouse connection is opened (so it works while a DuckDB run holds the file),
  and it reads artifacts only when they are regular files inside the project's
  `target/` (a link is refused). `stel docs generate` remains the shareable
  static artifact.

  `/star_map.html` lists the maps in `target/star_map/`, and
  `/star_map/<name>.html` serves one exactly as `stel concept-cloud` wrote it:
  no export runs and no warehouse is read. A map is served only when
  `<name>.html` and `<name>.json` are both regular files directly in that
  directory and the bundle validates against this build's `schema_version`;
  otherwise the list says why, and a linked file or directory is refused. The
  map page is sent with a `Content-Security-Policy` that lets it run its own
  inline script and talk only to this server, so it cannot load anything from
  another origin. "Show me a sentence" does not appear here unless you pass
  `--sentences` (below), or serve the map with `concept-cloud --serve`.

  **`stel ui --sentences`** mounts the ADR-0031 sentence endpoint for the maps
  that carry a context model (exported with `--context-model`). It is off by
  default, and the cost is the reason: it builds the project's governed
  `ContextService` (reading the profile and the warehouse or index, failing at
  startup on a credential error), and where the target enables `mcp-query-log`
  (off by default) every click writes a row naming `stel concept-cloud` as the
  client. The first click opens the search index and the UI keeps it open, so an
  index in a `duckdb` store blocks `stel run` until the UI stops (ADR-0084). Without the flag
  `/star_map/<name>/_stel/source` and `/star_map/<name>/_stel/source/health` are
  ordinary 404s and the viewer shows no button. With it, a map's page asks the
  paths under its own name, so each map is answered through its own bundle and
  model; the ADR-0031 rules hold unchanged: loopback only, `Host` and `Origin`
  checked, the lookup answers only `Sec-Fetch-Site: same-origin`, no CORS
  header, a concept id that is not on the map is a 404 and never a query, and no
  sentence is written into the artifact. A map whose model this project does not
  serve, or that was exported without one, answers 404 and shows no button. Maps
  exported before this flag existed ask the old root paths: re-run
  `stel concept-cloud` to get the button in the UI (ADR-0079).

  **`stel ui --previews`** adds a "Sample rows" section to each model page: the
  model's column names and types and up to 20 of its rows, in no particular
  order. It is off by default, and without it the section says how to turn it
  on and nothing connects to the warehouse. With it, the profile (`--target`,
  `--profiles-dir`) is resolved at startup, and each model page view reads
  through the profile's adapter: a zero-row schema probe, then one `SELECT`
  of the shown columns with a `LIMIT`, on a connection opened for the read
  and closed after it, creating no schema or state (ADR-0086). The rules:

  - **Withheld columns are never selected.** For a `redact_pii` model, only its
    `keep_fields` may be read, and never its raw `text_field` beside a redacted
    `output_field` (even with `retain_input_text: true`), an `entities_field`
    holding raw matches (`include_raw_text: true`) or a `drop_fields` column.
    The page names what it withheld. Nothing else declares a withheld column:
    a model that carries a raw sensitive column through shows it, so project
    or drop it in the model itself.
  - **Capped and escaped.** At most 20 rows, 50 columns (the rest are counted,
    not read) and 200 characters a cell (cut with `…`); `null` and binary
    values are labelled, never rendered. Every value is HTML-escaped, and no
    script touches it. Row values are never logged or written to `target/`.
  - **Read only for the operator's own page loads.** A request whose
    `Sec-Fetch-Site` is `same-origin` (a link in the UI) or `none` (the address
    typed in) reads; any other, a page on another site included, gets the
    model page without a read.
  - **Read once per change.** A model's preview is kept until an artifact
    under `target/` changes, so the page's reloads during a run do not query
    again.
  - **Where it does not work.** A search index has no warehouse table to
    preview. An adapter without table reads (Snowflake today) shows that
    previews are not supported on it, and connects nothing. A table that does
    not exist yet says to run `stel run`. On DuckDB a preview needs the file:
    while a run holds it the section shows the adapter's "held by another
    process" message, and a `stel run` started at the same instant as a preview
    can be refused the same way. On BigQuery the query bills the shown
    columns' bytes despite the `LIMIT`; the profile's `maximum_bytes_billed`
    applies. A failure shows the adapter's own message, or only the
    exception's type for a native error.

  **`stel ui --sessions <landing-dir>`** turns on `/sessions.html`, a map of the
  agent sessions [`stel transcripts sync`](#agent-transcripts) landed in that
  directory (ADR-0092). Without the flag the page says how to turn it on,
  `/api/sessions` answers 404 and no landing directory is read. It reads
  `transcript/v1.x` documents only: no raw transcript, warehouse or profile.
  The rules:

  - **What is drawn.** Every session read, each file more than one session
    touched, and each context record more than one session retrieved, by
    `search_context` or by a call in `context_reads`. A record is *cited* by a
    session when a reply there named an id its search had returned
    (`cited_context_ids`); otherwise it was only *returned*. A model is shown
    when the document says which one a record came from.
  - **Threads and subagents.** Codex threads with one `session_group_id` are
    linked to their main thread and count as one session, since a fork repeats
    its parent's history: a file only they touched is not shared. A [Claude Code
    subagent](#claude-code-subagents), if landed, is linked to its session the
    same way, not to the subagent that started it. If the main thread or session
    is not in the directory, the map shows that it was not found.
  - **What the browser gets.** Each session's harness, id, start and end time,
    exchange count, repository, token counts and language models; each shared
    file's path inside the session's project, or its folder and name when it is
    outside, with what each session did to it; and each shared record's id, models and scopes. Never the `text`, headings (the first line
    of each prompt), search text, branch, tool or workflow names, or an
    absolute path, so sessions have no titles. `/api/sessions` requires
    `Sec-Fetch-Site: same-origin` and reads nothing for any other request.
  - **Tokens.** A session's circle grows with its output tokens. The details give
    all three counts and the models, for that document only: a subagent or
    thread has its own. What was not recorded is said to be, and the page counts
    the sessions without an output count, which are drawn at the smallest size.
  - **Edits at the same time.** A file is marked when two sessions each edited it
    in an exchange, and the two exchanges overlap. That is as precise as it gets:
    an exchange runs from its prompt to its last recorded step, so the edits
    themselves can be some time apart. Threads of one session are not compared
    with each other, nor are two exchanges that began at the same instant, which
    are one exchange copied into a continued session. Where a document does not
    record its edits, or an edit has no times, the page says "not known" instead
    of "no". [What counts as an edit](#agent-transcripts) leaves out shell
    commands. Marked files are drawn first when there are too many to draw.
  - **Which files match.** Two sessions share a file when its absolute path is
    the same, ignoring case for Windows paths. The same file in two worktrees is
    two files. A relative path is placed under the session's project, and left
    out if the document records none. A Codex document landed before
    `transcript/v1.7` lists few files, because its patches were not recorded.
  - **Links and bad documents.** A landing directory that is a symlink or Windows
    junction is refused. A linked `*.json` is skipped, as is one over 16 MiB, one
    that cannot be opened, one that is not a `transcript/v1.x` document this
    version reads, and a second copy of a session. The page says how many of
    each, without naming them. Subdirectories are not read.
  - **Limits.** The newest 500 documents, up to 256 MiB together, and at most 300
    shared files and 300 shared records, the most shared first, with 3,000 lines
    to each. The page counts what it left out. The first load of a large
    directory can take several seconds; after that, a document is read again
    only when it changes. The page does not refresh by itself.

  `/live.html` (and `/api/live`) follows the newest file under `target/runs/`,
  so a `stel run` or `stel build` started in another terminal shows up without a
  reload: each model's status, elapsed time and progress, and how many are
  complete. The page refetches itself every two seconds (`static/live.js`). A
  run with no `run_finished` is shown as **running** while its pid is alive,
  **stopped without finishing** once it is gone, and "process state unknown"
  when another host wrote the file. After 60 seconds with no event it says
  "No event for N minute(s), process alive" or "dead", so a slow model and a
  crashed run look different. That liveness answer is display only (ADR-0019):
  nothing acts on it, a reused pid or a hostname shared by two containers can
  mislead it, and under
  `run --watch` a failed re-run stays "running" while the watcher lives. Lines
  that do not parse are skipped and counted, a half-written last line is
  left for the next poll, and a line over 1 MiB is dropped and counted. Each
  poll reads only what was appended since the last one, so following a long run
  costs the same every two seconds however large its file has grown; a file
  truncated or rewritten under the same name is read again from the start. A
  number in an event that is negative or too large for a float is shown as
  missing. A malformed artifact, the live file included, answers an error
  page, never a dropped connection or a traceback.

  `/history.html` (and `/api/runs`) lists past runs, newest first, one row per
  run-event file kept under `target/runs/`: start time, command, target,
  outcome (`succeeded`, `failed`, or for a run with no `run_finished` the live
  page's running / stopped without finishing / not finished), duration, and
  models built, failed and skipped (the run's own `run_finished` counts, or
  for an unfinished run the models' last statuses). Each row opens
  `/runs/<invocation_id>.html` (and `/api/runs/<invocation_id>`), the same view
  as the live page for that run; it refetches itself only while the run may
  still be going. The history is the event files and nothing else, so it is
  bounded the same way: the newest 20 runs (`run` and `build`, each re-run of
  `run --watch` included), the oldest removed when a new run starts, all of
  them removed by `stel clean`; the UI writes nothing of its own, and reads at
  most the newest 20 files even if more were placed there. A run is named by the
  32 hex digits in its file's name, never by the text inside the file, and
  every field is escaped. The page reads no warehouse, so it does not show runs
  older than the kept files or runs recorded only in the warehouse run log;
  those are the opt-in warehouse pages, not yet built (ALE-1012). It does not
  reload when a new run starts: reload it, or watch `/live.html`.

External tools (lineage viewers, CI dashboards, the dbt-consumer above)
consume these. `run`/`build` exit `0` on success, `1` on run failure, and `2` on
a configuration error, so an orchestrator can branch on the cause; with `--json`
the result says more than the code ([JSON results](#json-results)). For Dagster,
the `dagster-stel` package runs a project over that contract and keys its assets
like the dbt sources, so they line up with `dagster-dbt`: see
[`docs/orchestration-dagster.md`](orchestration-dagster.md). For Prefect, the
`prefect-stel` package does the same from a flow: see
[`docs/orchestration-prefect.md`](orchestration-prefect.md).

## Benchmarks

```bash
uv run python scripts/benchmark.py --count 5000
```

5000-doc benchmark on the JSON backend:

```
seed 5000 invoices                          0.8s    →   6.3k docs/sec
first run (cold)                            4.8s    →   1.0k docs/sec
second run (all skipped)                    0.3s    →  19.9k docs/sec
third run (1 changed)                       0.3s    →  18.2k docs/sec
full-refresh                                4.3s    →   1.2k docs/sec
```

These historical v0.1 numbers are a local baseline, not a service-level
guarantee. Current runs support `--threads` for per-document extraction and
parallel independent model batches; benchmark your own parser, warehouse, and
source mix.

## Layout

```
src/stel/
├── cli.py                 # click: init/seed/compile/graph/run/test/show/clean/source freshness/emit-dbt-sources
├── config/                # pydantic models for project/source/model/profile/sharing policy + loader
├── profile.py             # profile discovery + resolution (warehouse + llm)
├── dag.py                 # graphlib-based DAG, selectors (+ name +, tag:foo), Mermaid render
├── adapters/              # warehouse adapters + adapter-owned incremental state
├── runner.py              # extract → materialize orchestration
├── manifest.py            # target/manifest.json + run_results.json
├── command_result.py      # the one JSON result a command prints on every exit
├── atomic_file.py         # replaces an artifact in one step
├── dbt_export.py          # target/sources.yml, for a dbt project
├── freshness.py           # source mtime check
├── backends/              # json, markdown, pdf, html, email, llm
├── transforms/runner.py   # loads user Python transform modules + TransformContext
├── checks/                # schema tests + custom Python tests + severity
├── sharing/               # `stel share`, `stel intake` and `stel revoke`: the policy decision, redaction, the share file, the landed row, the tombstone
├── synth/                 # synthetic data generators per shape
└── templates/             # init scaffolds for {json,pdf,markdown,html,demo}
```

## Roadmap

The backlog is kept in Linear. Each piece of work gets a GitHub issue when it
starts, so [open issues](https://github.com/C00ldudeNoonan/constellations/issues)
show what is in flight, and the
[changelog](https://github.com/C00ldudeNoonan/constellations/blob/master/CHANGELOG.md)
shows what has shipped.

The scope new work stays inside:

- **Warehouses:** DuckDB and MotherDuck, BigQuery, and
  [Snowflake](https://github.com/C00ldudeNoonan/constellations/issues/187).
  Other warehouses are not planned.
- **Retrieval:** LanceDB is the reference store, beside the DuckDB store. No
  hosted retrieval adapter is planned.
- **Language:** Python only. Rust and PyO3 are out of scope.

Two accepted designs set the direction for serving: the
[semantic retrieval architecture](architecture/semantic-retrieval.md) and the
[agent context contract](architecture/agent-context-v1.md).
