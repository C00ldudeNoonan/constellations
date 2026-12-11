# ADR-0076: The operator web UI is a read-only loopback server over artifacts and a run-event file

- **Status:** proposed
- **Date:** 2026-12-10
- **Prompted by:** #588 (ALE-303, theme ALE-54)

## Context

ALE-303 asks for "a web UI for building and monitoring, with the star map as a
page". Three things stel already does constrain what that can be, and each was
checked against the code at `22b734b` rather than assumed:

- **Nothing durable describes a run until it ends.** `target/run_results.json`
  is written by the CLI after `run_project` returns (`cli.py`,
  `write_run_results`), and the warehouse `run_log` rows are written in one
  batch inside the adapter context after the last model (`runner.py`, both
  `write_rows(... resolved.run_log ...)` calls). While a run is going, the only
  record is the stderr ledger, and at the default level it has no "model
  started" line: a six-hour `embed:` shows the header and then nothing until it
  finishes, unless `-v` on a TTY draws a bar.
- **On DuckDB, nothing else can open the warehouse while a run holds it.**
  Reproduced on 2026-12-10 with duckdb from `uv.lock`: with one process holding
  `target/warehouse.duckdb` open, `duckdb.connect(path, read_only=True)` from a
  second process fails with `IO Error: Cannot open file ... File is already open
  in ... python.exe (PID n)`. So a monitor that reads the run log or the serving
  ledger from the warehouse cannot work during exactly the local run it would
  be watching. (BigQuery has no such lock, but there the production operator
  already watches through Dagster, below.)
- **stel already has one hardened loopback server, and one that is not.**
  `concept_cloud/serve.py` (ADR-0031) is stdlib `ThreadingHTTPServer`, binds
  `127.0.0.1` with no option to change it, checks `Host` against loopback
  names, refuses a cross-origin `Origin`, requires `Sec-Fetch-Site:
  same-origin` on its data endpoint, serves no file lookup at all and emits no
  CORS header. `stel docs serve` (`docs.py`, `serve_docs`) is a bare
  `SimpleHTTPRequestHandler` over `target/docs/`: on 2026-12-10 it answered a
  request carrying `Host: evil.example` with 200, and served a directory
  listing for a subdirectory. That handler also follows a symlink placed inside
  the directory. The docs pages carry the warehouse path, schema, model
  configuration and the last run's errors, so a DNS-rebinding page can read
  them.

The operator is one person. Production runs in astrolabe are launched by
Dagster as `stel build --json` subprocesses against BigQuery, and astrolabe
already streams stel's stderr into the Dagster log line by line
(`_run_stel_streaming`, written because "the UI showed nothing at all until
the process ended"), with sensors for serving and the writer claim. The web UI
is therefore for the operator's own machine: local and dogfood runs, and
browsing what a run left behind.

## Decision

Build the UI as **a read-only stdlib HTTP server on loopback, rendering
existing artifacts under `target/` plus one new versioned artifact: a per-run
event file.**

1. **One loopback server core**, extracted from `concept_cloud/serve.py` and
   shared by `stel docs serve`, the concept-cloud server and the UI: bind
   address fixed at `127.0.0.1`, `Host` and `Origin` checks, `Sec-Fetch-Site`
   on data endpoints, no CORS, `nosniff`, `no-store`, and no directory
   listing. Any file it serves is resolved through `paths.py` inside a
   stel-owned directory and refused if it is a link.
2. **A run-event file** (`schema_version: 1`) written by a second
   `ProgressReporter` fanned out beside the terminal one: run started (with an
   invocation id shared with `run_results.json` and the run log), source
   discovered, model started, throttled progress, model finished or skipped,
   run finished. It carries what the ledger carries (names, kinds, counts,
   durations, statuses) and nothing from `detail()`, which forwards free-form
   log records. It is a stel-owned artifact under `target/`, removed by
   `stel clean`.
3. **The UI never reads the warehouse by default and never starts a run.**
   Pages that need warehouse state (serving status, run history from the run
   log) are an explicit opt-in that says it will fail while a DuckDB run holds
   the file.
4. **No new dependency and no extra.** HTML comes from jinja2 (already core);
   pages refresh by polling a JSON endpoint; any JavaScript is vendored in the
   wheel, as the star map's `3d-force-graph` already is. Nothing loads from a
   CDN.
5. **The star map is a page by serving an exported star map from a stel-owned
   location**, with its bundle beside the HTML (the fix ADR-0031 names for
   "a slow export cannot be re-browsed"). The UI does not run the export, which
   reads the warehouse. The "Show me a sentence" endpoint is mounted only when
   the operator asks, because it constructs `ContextService` and writes
   query-log rows.

## Alternatives considered

### Extend the static docs site

`stel docs generate` already renders the manifest and the last run, needs no
server, and its output can be shared as files. It lost because a static page is
a snapshot: it cannot show a run in progress, which is the theme's whole
complaint, and every refresh is a re-generate. It stays useful as the shareable
artifact, and the UI can reuse its templates.

### A live monitor that reads the warehouse run log

The run log is the durable multi-run record, so it looks like the natural
source. Ruled out by both facts above: it is written only when the run ends,
and on DuckDB it cannot be read while the run holds the file. Making it the
live source would mean per-model writes during the run (a write job per model
on BigQuery) and still would not fix the lock.

### Scrape the stderr ledger

What astrolabe does in Dagster, and it works there. As a contract it is wrong:
the ledger is formatted for people (column widths moved in ALE-795), changes
with `-v`, and is silent under `--json`. A versioned file is what a second
consumer can rely on, and it would let astrolabe stop parsing text.

### A full build UI with a "run" button

The ALE-303 title says "building". A run started from an HTTP request executes
the project's transforms (trusted code) and spends provider money on the
strength of a browser request; on loopback that is exactly what a
cross-site or DNS-rebinding page would try to trigger. ADR-0034 also refuses a
run over its cost threshold when there is no terminal to ask at, so a browser
launch would be refused precisely when it matters. And in production Dagster
already launches and schedules runs. Deferred, not ruled out for ever: revisit
only with a design for request authentication that is stronger than the
same-origin checks and a cost confirmation the browser can carry.

### A web framework extra (Starlette/FastAPI and uvicorn)

The `mcp` extra already pulls Starlette and uvicorn, so the cost looks small.
It lost because nothing here needs it: the server is read-only, single-user and
low-traffic, polling is enough for a ledger that changes once per model, and
the concept-cloud server shows the stdlib server can carry the security checks.
Requiring an extra for the UI would also tie a core operator view to an
integration's dependency pins. Revisit if the UI needs streaming at a rate
polling cannot carry.

### A JavaScript single-page app with its own build

Richer interaction, but it brings a Node toolchain into the repository and a
build step into the release, for one operator. Server-rendered pages with a
small vendored script cover the jobs listed in the scope.

### A configurable bind address

Ruled out for the reason ADR-0031 gives: the process is the principal, so a
non-loopback bind would answer for an identity it cannot establish. A remote
view of a run is what the orchestrator's UI is for.

## Consequences

- `stel docs serve` changes behaviour in the first leaf: a foreign `Host`, a
  directory URL and a linked file are refused. Anyone relying on a directory
  listing loses it.
- The event file is a new contract. Its schema is versioned and pinned by
  tests; a field added later is additive within v1, a removed or renamed one is
  v2.
- The invocation id moves from "generated when the run log is written" to
  "generated at run start", so `run_results.json`, the run log and the event
  file can be joined. `run_results.json` gains a key (additive, as
  `prompt_name` was).
- A run that crashes leaves an event file with no `run_finished`. The UI shows
  it as "no event for N minutes" and, on the same host, can check whether the
  writing process is alive. Per ADR-0019 that check is for display only and
  never acts on anything.
- Run history across invocations stays in the warehouse run log, so the UI's
  history page is either opt-in warehouse reading or limited to retained event
  files.

## Evidence

- 2026-12-10, `origin/master` at `22b734b`: `stel init --template demo`,
  `stel run`, `stel docs generate`; `stel docs serve --port 8391`, then
  `curl -H 'Host: evil.example:8391' /index.html` returned 200, and `GET /sub/`
  returned `Directory listing for /sub/`.
- Same date: DuckDB second-process `read_only=True` open while another process
  held the file failed with `IO Error: Cannot open file ... File is already
  open in ...`.
- astrolabe `dagster_project/src/dagster_project/defs/transformation/stel.py`,
  `_run_stel_streaming`, read 2026-12-10.
