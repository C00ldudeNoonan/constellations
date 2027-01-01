# ADR-0096: stel reports what happened, the orchestrator decides when, and Dagster and Prefect are thin clients of one command contract

- **Status:** accepted; both integrations pass the conformance test, so the command contract is no longer provisional (see [Amendments](#amendments))
- **Date:** 2026-12-24
- **Prompted by:** #1089 (ALE-1161, theme ALE-1142); builds on
  [ADR-0015](0015-a-sync-watermark-needs-two-independent-signals.md),
  [ADR-0047](0047-source-deletion-approval-binds-the-discovered-snapshot.md),
  [ADR-0083](0083-a-share-needs-the-persons-consent-and-the-orgs-permission-checked-on-each-side.md) and
  [ADR-0087](0087-a-share-lands-through-a-group-side-command-not-an-mcp-write-tool.md)

Nothing under Decision is built unless it says so. "Today" means `master` at
22eca71 (0.35.0).

## Context

Shared context has to be rebuilt, expired and deleted on a schedule. The owner
settled two things on 2026-12-22: both Dagster and Prefect must be supported,
and policy and deletion logic live in neither.

**stel already has half a contract.** #87 gave `run` and `build` a `--json`
payload and exit codes 0, 1 and 2. [The Dagster page](../orchestration-dagster.md)
is a recipe to copy, not a package, and there is nothing for Prefect.

**The half that is missing shows in use.** A production Dagster deployment of
stel has had to add, in its own code:

- text matching on stel's errors, to decide what is worth a retry;
- a check that every table it asked for came back, because a tag that matches
  nothing exits 0;
- its own count of the deletions a build is about to make, and a limit on them;
- its own parser for the dependencies in `manifest.json`, which come in three
  spellings, with a hand-written fallback;
- its own way to stop the process, because an abandoned one kept writing.

The third is deletion policy inside an orchestrator, which is what the owner
ruled out. It is there because stel offers no limit to set.

**An earlier decision points the other way, for a different user.** #177 has dbt
drive stel: `stel codegen` writes dbt-duckdb Python models that call
`stel.dbt_embed`, so `dbt build` runs everything and no orchestrator is needed.
No ADR records it. That mode always rebuilds in full, writes no stel state and
hands the table to dbt. It therefore has no incremental deletion and no deletion
guard, so it cannot carry shared context that must be taken back.

## Decision

### 0. Where this leaves dbt

Both modes stay. **Embedded** (#177) is for a dbt-duckdb project with no
orchestrator, and is outside this contract. **Orchestrated** is for everything
else: the orchestrator runs stel, then dbt, and dbt reads stel's tables as
sources. stel itself stays orchestrator-free: it gains no scheduler, no Dagster
or Prefect import, and no knowledge of which one called it.

### 1. The contract

An integration starts `stel` as a subprocess, reads one JSON document from
stdout and streams stderr to its log. It never reads `target/run_results.json`,
imports stel or queries stel's tables.

#### Commands

| Command | Use | Repeat |
|---|---|---|
| `stel compile` | Write `manifest.json`, for the asset graph | Safe |
| `stel build --json --select <names>` | Build and test. The only command that publishes | Safe; paid `full` models are paid for again |
| `stel test --json` | Check between builds | Safe |
| `stel plan --json`, `stel plan --pending --json` | Ask whether there is work, and what it would cost | Safe, read-only |
| `stel source freshness --json` | Ask whether sources are late | Safe, read-only |
| `stel transcripts sync --json` | Land sessions, on the machine that holds them | Safe; same bytes |
| Session revoke (ALE-1165) and expiry | Delete, when stel's policy says so | Must be safe |

`--json` on `test`, `freshness` and `sync` does not exist today, nor does
anything in the last row.

Not in the contract:

- **`stel run`.** When a model raises, it stops with no JSON and leaves the
  previous result file in place, and it runs no tests. `build` does neither.
- **`stel share` and `stel intake`.** Both exist so that a person reads the text
  before it moves (ADR-0083, ADR-0087). Scheduling them would remove that.
- **`stel grants`.** Anyone who can start a job could then grant themselves
  access.
- **Recovery and overrides:** `writer-claim release`, `serving recover`,
  `serving activate`, `adopt`, `clean`.

#### Inputs

Project directory, `--target`, `--profiles-dir`, model names, and the existing
`--source-filter` and `--read-filter` for a partition. The integration selects by
model name, never by tag: an unknown name exits 2, while an unmatched tag exits 0
with no results.

Credentials stay in the profile and the process environment. The integration
does not accept them as options.

**Approvals are passed through, never made.** `--approve-source-deletions`,
`--accept-reprocess` and `--accept-cost` can be typed by a person into one
manual run. The integration gives them no default, does not offer them on a
schedule or sensor, and never adds one on a retry.

#### Result

The payloads that exist keep their shape. Every contract command's `metadata`
gains the same fields:

| Field | Meaning |
|---|---|
| `schema_version` | Integer, per payload. `plan` (5) and `pending` (1) have one. `run_results` has none and becomes 2 |
| `invocation_id` | Joins the result to the run event file and the run log |
| `outcome` | One of the six values below |
| `error` | Null, or `code`, `message`, `retryable` and `action` (what a person should do) |

Each row of a `build` result also gains:

| Field | Meaning |
|---|---|
| `data_version` | Opaque. Changes whenever stel publishes a change to that output |
| `tests` | Every test with name, column, status, severity and message. Today only failures appear, as text |
| `dbt_source` | The source and table names `emit-dbt-sources` uses |

Adding a field keeps the version. Removing or redefining one raises it, and an
integration refuses a version it does not know.

**`data_version` is minted before each write and never reused.** A crash
between the two then reports a change that did not happen, which costs a
refresh. The other order would lose a change that did.

#### Outcomes and exit codes

A result is printed on every path except a killed process. The exit codes keep
their meanings.

| `outcome` | Exit | Meaning | Retry |
|---|---|---|---|
| `success` | 0 | Everything requested was built and passed. For `plan --pending`, no work | No |
| `success` | 3 | `plan --pending` only: there is work | No |
| `failed` | 1 | A model or test failed. Other rows may have published | Only if `error.retryable` |
| `busy` | 1 | Another process holds the warehouse | Yes, a few times |
| `needs_approval` | 1 | A deletion, reprocess or cost guard refused | Never |
| `interrupted` | 1 | Stopped by SIGINT or SIGTERM | Not by the integration |
| `config_error` | 2 | The project or profile is wrong | Never |
| none | any | Killed, or the output does not parse | Not by the integration |

stel sets `retryable`, and says false when it does not know. Integrations match
no text. `busy` has to be bounded because a stranded BigQuery claim looks the
same as a live one (ADR-0048): when attempts run out, the failure says to run
`stel writer-claim status`.

A retry is the same command again. stel resumes from its own state (ADR-0005),
so the integration tracks no progress.

#### Stopping

One build at a time per target. On cancel the integration sends SIGINT once,
waits, then SIGTERM, then kills the whole process tree, and does not return while
any of it is alive.

### 2. Downstream assets stel does not own

**The project declares them, stel reports whether each is ready and what it is
based on, and the integration refreshes them.** A new `downstream:` block in the
project:

```yaml
downstream:            # proposed, not built
  - name: support_dashboard
    type: dashboard    # dbt | dashboard | other
    depends_on: [ref('shared_findings')]
```

It appears in `manifest.json`, and in each result that touched one of its
inputs:

```json
{"name": "support_dashboard", "type": "dashboard", "ready": true,
 "inputs": {"shared_findings": "<data_version>"}}
```

`ready` is false if an input failed, was skipped or failed a test in this run.
An integration refreshes a downstream when it is ready and `inputs` differs from
what it last delivered. It records delivery after the refresh succeeds.

**Why not "refresh what changed in this run".** Suppose A publishes and B
fails. The retry succeeds, and A now reports 0 rows written. Anything that reads
A would never be refreshed. The same happens after a kill, a failed test that is
later fixed, or a deletion approved from the command line. ADR-0015 found this
inside stel, and it holds outside too.

A dbt project is one entry, not one per model. dbt already knows which of its
models read which source, and the source names are the join
(`stel emit-dbt-sources`). For a deletion the same list says who may still hold
a copy.

### 3. Packaging

**Two separate distributions in this repository, `dagster-stel` and
`prefect-stel`, under `integrations/`.** Each has its own `pyproject.toml` and
lock file, and neither depends on `stel`. Each takes the command that starts
stel as a setting, so stel can live in another environment. Each supports a
stated range of `schema_version`.

They live here so that a change to the contract and to both clients is one pull
request.

### 4. Onboarding

**The admin, once:**

| | Dagster | Prefect |
|---|---|---|
| Install | `dagster-stel` in the code location | `prefect-stel` in the worker's environment |
| Point it at | The stel project, target and launch command | The same, on a block |
| Assets | Loaded from `manifest.json`, one per model, keyed `[source, table]` like the dbt sources | One flow per project; asset events when it reports |
| When | A schedule or sensor | A deployment with a schedule |
| One at a time | A pool with a limit of 1 | A global concurrency limit of 1 |
| Downstream | Give each declared name an asset; dbt's come from `dagster-dbt` | Map each declared name to a deployment |

**A new user does not touch the orchestrator and needs no account in it.** The
steps are the same under both, and all but the last exist today:

1. The admin runs `stel grants grant <subject> access_groups <group> --target <t>`.
2. The user runs `stel init <dir> --template personal`, names the group's server
   under `mcp-upstream` in the profile, and starts `stel mcp serve` (ADR-0082).
3. To contribute, the user runs `stel share`. An operator runs `stel intake`
   (ADR-0087), and the next scheduled build publishes it.
4. The user's own notes and sessions are refreshed on the user's machine, by
   `stel transcripts sync` and `stel build` from cron or a hook. The group's
   orchestrator cannot reach them, and must not.

Step 4 has no packaged schedule. Someone who runs an orchestrator locally can use
the same integration.

### 5. Dagster first

There is a real deployment to test against, and its workarounds are the list
above. Dagster also records each asset as the step reports it, so partial
success has somewhere to go. The contract stays provisional until the Prefect
integration passes the same tests, because one client cannot show that a contract
is neutral.

How each maps the contract:

- **Dagster.** One multi-asset step per build. It reports a materialization for
  a passing model whose `data_version` differs from the last one it reported, an
  observation if it is the same, and check results from `tests`. It then raises
  if the outcome is not `success`. A retry is requested only when stel says
  `retryable` or `busy`. It sets no `RetryPolicy`, because Dagster applies that
  to interrupts too.
- **Prefect.** One task runs the build. A Prefect task gives all its assets one
  state, so a second, small task per passing model reports that asset. Retries
  use `retry_condition_fn`. What was last delivered is kept in one Prefect
  variable per downstream.

### 6. The conformance test

One suite in `integrations/conformance/`, run in both packages' CI. Each package
supplies one function that runs a scenario and returns what it observed: the
stel command lines, the assets reported as published, the downstreams refreshed,
the final state and the log.

Most cases use a stub `stel` that replays recorded results. stel's own tests
generate those recordings, so the stub cannot drift. Cases marked **R** use real
stel on DuckDB.

| # | Case | Must hold |
|---|---|---|
| 1 | First build of A → B, both pass (**R**) | Both reported; downstream refreshed once |
| 2 | Same build again, nothing new (**R**) | Success; no refresh |
| 3 | A publishes, B raises, C depends on B (**R**) | A reported, B failed, C not reported; run fails; a downstream of B is not refreshed |
| 4 | Case 3, then a retry that passes, A unchanged | Downstream of A and of B each refreshed exactly once overall |
| 5 | A publishes and fails a test; the test is fixed with no new data | No refresh after the first run, one after the second |
| 6 | Deletion guard refuses (**R**) | One stel call; run fails and shows `action`; no approval flag in any command line |
| 7 | A person supplies the approval; then the same one again (**R**) | Passed through unchanged; the second is refused by stel and not retried |
| 8 | `busy` twice, then success | Three identical commands; one refresh |
| 9 | `busy` for ever | Stops at the limit; the failure names the recovery command |
| 10 | `failed` with `retryable: false`, then with `true` | One call; then up to the limit |
| 11 | `config_error` | One call; fails with stel's message |
| 12 | Exit 137 and cut-off JSON; the next build reports new versions | Fails as "no result", not a parse error; nothing reported; the next run refreshes |
| 13 | Cancel during a build (**R**) | One SIGINT; no child process left; not retried; the next build succeeds |
| 14 | Two builds of one target at once (**R**) | The second waits or is `busy`; neither corrupts the other's result |
| 15 | A requested model has no row | Fails, even at exit 0 |
| 16 | Unknown `schema_version` | Refused before anything is reported |
| 17 | The refresh itself fails, then the build runs again with no change | The refresh is tried again |
| 18 | Stale `target/run_results.json` present, stel prints `config_error` | The stale file is not read |
| 19 | A result with a marker in fields outside the allow-list, and a marker in the environment | Neither marker in orchestrator metadata |
| 20 | Graph from a manifest with a search model, and from one without | Same edges; no import of stel |
| 21 | Revoke of a session, run twice (once ALE-1165 exists) | Both succeed; downstreams refreshed after the first only |

### What has to exist first

| Gap | Needed for |
|---|---|
| A JSON result on every exit but a kill, with `outcome` and `error`, and an atomic result file | Everything |
| `data_version`, `tests` and `dbt_source` on each `build` row | Refreshing, checks |
| `relation` that is right for a placed model | Reporting |
| `downstream:`, and one shape of the graph in both manifest versions | Lineage |
| `--json` on `test`, `source freshness` and `transcripts sync` | Those commands |
| A limit on deletions in stel, between `delete` and `guard`, and a missing source folder that does not read as "delete everything" | Removing deletion logic from orchestrators |
| Session revoke (ALE-1165), and any command that expires content | Deletion on a schedule |

ALE-1165 has to meet the contract: `--json`, exit 0 when there is nothing left
to delete, the affected downstreams in the result, and stel deciding what is
due. The orchestrator passes no session list and no age.

## Alternatives considered

### Import stel in the orchestrator's process

No parsing, and real Python objects. It forces one environment on two large
dependency trees. An out-of-memory kill or a native panic would take the
orchestrator's worker with it. `stel.dbt_embed` does this and gives up stel's
state to do it.

### Dagster Pipes

Pipes streams events from a subprocess to Dagster. stel would have to speak
Dagster's protocol, Prefect would need a second one, and the two would drift.

### A distinct exit code for every outcome

Easy to branch on in a shell. A code cannot say which models published. Wrappers
also change codes: a killed stel under `uv run` was measured, in the deployment
described above, as 137 rather than a negative signal. Codes stay coarse and the
JSON carries the reason.

### Follow the run event files

`target/runs/*.jsonl` is versioned and written as the run goes. It leaves out
error text and test results on purpose (ADR-0076), only the newest 20 are kept,
and an integration would need a shared filesystem. It is right for a progress
display.

### Put the retry and deletion rules in a shared Python library

Both integrations could import one helper and match text there. The rules would
still live outside stel, and go stale each time a message changed.

### Report changes as rows written in this run

It needs nothing new. It loses changes across a retry, as described under
decision 2.

### Use the existing table fingerprint as `data_version`

`table_content_fingerprint` cannot miss a change, and also sees edits made
outside stel. It reads the whole table, which BigQuery bills on every build.

### Read dbt's manifest to find downstream models

No declaration to keep up to date. It ties stel to another project's artifact
format, and dashboards are not in it unless someone wrote dbt exposures.

### Let each orchestrator hold the downstream list

In Dagster it is just the asset graph. Prefect has no such graph, so the list
would be written twice, and a revoke could not say who may still hold a copy.

### Extras: `stel[dagster]` and `stel[prefect]`

This is the repository's usual pattern, for libraries that stel imports. Here the
import runs the other way. An extra would put all of stel into the
orchestrator's environment and tie each client's release to stel's.

### Separate repositories

The usual home for a community integration. With one maintainer, each contract
change becomes three pull requests, and the shared test needs a fourth place.

### An onboarding job in the orchestrator

A form that takes a user and a group is appealing. It makes permission to start a
job the same as permission to read everything.

### Prefect first, or both together

Prefect is the harder fit and would test neutrality sooner. Nobody runs stel
under it, so mistakes would be found last. Building both at once would make every
contract change twice, before either is used.

## Consequences

- **`build` becomes the public entry point.** Anything only `run` has, such as
  `--new-only`, is unavailable to an integration until `build` has it.
- **A refresh is not a deletion.** An incremental dbt model that copied a
  revoked row keeps it after a rebuild. stel can say who read the table, not
  prove the copy is gone. The docs for ALE-1165 have to say so.
- **A `full` model gets a new `data_version` on every build**, so its downstreams
  refresh every time, even when the rows are the same.
- **`downstream:` is a promise a person keeps.** A dashboard nobody declared is
  never refreshed and never listed in a revoke.
- **Error messages reach another store.** A Python transform's exception text is
  passed on as it is, and an orchestrator keeps its log for a long time.
  Integrations copy an allow-list of fields, and never the diagnostics file.
- **A green build can hide an empty source.** Until the deletion gap is closed,
  integrations must show `warnings`, which today is the only sign.
- **Two more packages to release**, each needing its own PyPI publisher and
  security updates.
- **The Dagster page stays as it is** until `dagster-stel` ships.

## Evidence

**Run on 2026-12-24**, stel 0.35.0 at 22eca71, Windows 10, DuckDB, on small
projects made with `stel init --template json`. The build project had three
models in a chain.

| Command and situation | Exit | stdout with `--json` |
|---|---|---|
| `run`, `build`: success | 0 | Payload, no `schema_version` |
| `run`: a transform raises | 1 | Empty; `run_results.json` still said `success` from the run before |
| `run`: one document fails to parse | 1 | Payload; the skipped descendants are missing from it |
| `build`: a transform raises | 1 | Payload with 1 success, 1 error, 1 skipped |
| `build`: a test fails | 1 | Payload; the row says `error` with 3 rows written |
| `run`, `build`: bad YAML, unknown target or unknown model name | 2 | Empty |
| `build --select tag:<unmatched>` | 0 | Payload, `success`, no results |
| `build`: deletion guard refuses | 1 | Payload; the approval token is only inside an error string |
| `build`: approval used, then used again | 0, 1 | Payload both times |
| `build --full-refresh` on a guarded model | 1 | Empty |
| `build`, `plan`, `test` while another build holds the file | 1 | Empty; `code=duckdb_warehouse_locked` on stderr |
| `build`: SIGINT or SIGTERM | 1 | Empty; `Aborted!`; no `run_finished` event |
| `build` after a kill | 0 | Payload; everything built |
| `plan`; `plan --pending` with no work, with work | 0; 0, 3 | Payload, versions 5 and 1 |
| `test`: pass, fail | 0, 1 | No `--json` option (exit 2) |
| `source freshness`: pass or no data, too old | 0, 1 | No `--json` option (exit 2) |
| `transcripts sync`: normal, one bad file, or a missing folder | 0 | No `--json`; a repeat rewrote the file with the same bytes |
| `intake`: review, accept, accept again | 0 | Text only |
| `intake`: wrong hash; second withdrawal | 1 | Text only |
| `grants revoke`: first and second time | 0 | Text only |
| `stel session revoke`, `stel share revoke`, `stel lineage` | 2 | No such command |

- Signals were raised inside the process with `signal.raise_signal`, not sent by
  another process.
- `intake` was run through the test suite's own group project, with a blank
  language model in place of the real one. With the model missing, `share
  propose` exits 1, not 2.
- With the source folder renamed, `build` exited 0, deleted all 3 published rows
  and reported one warning. `source freshness` then exited 0 with `no_data`.
- With `relation_schemas` placing a model, the table was in the placed schema
  and `run_results.json` named the target's schema. `emit-dbt-sources` was right.
- After a failed `build`, the retry reported 0 rows for the model that had
  published first.

**Read from source, not run:** the reprocess and cost guards raise before any
model, so they exit 1 with no payload (`runner.py`); the BigQuery writer claim
error carries no `code=` (`bigquery_writer.py`); `run_results.json` and
`manifest.json` are written in place, not atomically, and a second target
overwrites the first (`manifest.py`); manifest version 1 lists edges by name and
version 6 by unique id.

**Dagster.** Documentation for 1.13.35, and installed source 1.13.21, both on
2026-12-24. Events a step yields are recorded as they are yielded
(`execute_step.py`). A `RetryPolicy` also applies to interrupts, and
`Failure(allow_retries=False)` skips it (`plan/utils.py`). `eager()` counts any
parent materialization as an update; an observation counts only if its data
version changed. A pool caps an asset across runs; slots held by cancelled runs
are not freed unless `free_slots_after_run_end_seconds` is set.

**Prefect.** Documentation, and source at tag 3.9.9, both on 2026-12-24. An asset
event takes the state of its whole task (`context.py`). `retry_condition_fn`
receives the task, run and state. Asset keys are URIs of at most 512 characters.
Variables work on a self-hosted server and hold 5,000 characters. The
documentation does not say whether the assets view exists outside Prefect Cloud,
or whether a concurrency slot is freed after a crash, so this design relies on
neither.

**Not verified:** any integration code; BigQuery, MotherDuck or Snowflake; Linux
or macOS signals; that Dagster accepts a second set of asset events from a
retried step (case 4 tests it).

## Amendments

- **#1126 (ALE-1270), 2026-12-29: the contract is no longer provisional.**
  `dagster-stel` and `prefect-stel` run the same cases from
  `integrations/conformance/`, unchanged for the second client, and both pass
  every case that is there: 1 to 13 and 15 to 20, with the ones marked **R** also
  against real stel on DuckDB. Two are not there. Case 21 waits for ALE-1165.
  Case 14, two builds at once, is for the orchestrator's own limit, which the
  suite's driver does not start two builds to test; what stel answers, `busy`, is
  cases 8 and 9. Nothing in the commands, the result or the outcomes had to change
  for Prefect.

  What did not hold as written above is on the Prefect side of the line:

  - **One variable for each downstream is not enough.** Reporting a model only when
    its `data_version` differs from the last one reported needs that last one, and
    Prefect has no latest materialization to ask for. `prefect-stel` keeps one more
    variable for each model. A list of them all in one variable could outgrow its
    5,000 characters.
  - **The concurrency limit covers the refreshes too.** In Dagster a refresh is a
    run of its own, and the sensor sees that one is under way. Here the flow that
    builds also refreshes, so a second build let in between the two would start
    the same refresh again. Waiting for the limit has an end, because the
    documentation still does not say that a crashed run gives its slot back.
  - **There is no "observed, and unchanged".** An unchanged model is not reported
    at all.
  - **A downstream maps to a deployment or to a function.** A deployment needs
    something to run it, which is a lot to ask of a one-line refresh.
  - **An approval on an unattended run** is refused where Prefect can tell: a run
    from a schedule or an automation, a flow under one, and a flow run being tried
    again. A script that starts a deployment looks like a person.

  The two packages read the contract with the same three files, copied: decision 3
  gives them no common dependency, and a third distribution to hold 600 lines
  would be one more to release. A test in stel's own suite fails when the copies
  differ.

  Seen with Prefect 3.9.9 on Windows: cancelling a deployment's run through
  Prefect's own runner raised in the flow's main thread, stel got one Ctrl+Break,
  nothing was left running, and the run ended `Cancelled`. Neither package has
  run in a deployed orchestrator, on Prefect Cloud, or against a cloud warehouse.

- **#1113 and #1126 (ALE-1269, ALE-1270), 2026-12-31: cases 14 and 21 are in the
  suite**, and both integrations pass them.

  - **Case 14** runs with the orchestrator's limit and without it, against the stub
    and real stel. With the limit, stel is not started for the second build until the
    first has ended. Without it, stel answers `busy` and the second run fails.
  - **Case 21** runs against the stub, with results recorded from real stel. Neither
    package could run a revoke, so each gained the smallest thing that can:
    `build_stel_revoke_job` and `revoke_stel`. They take no session, age or approval.
    They need an explicit target, because `stel revoke` does. The revoke result has
    no row for each model, so the next build reports the models it changed.
  - **`dagster-stel` has run in one self-hosted Dagster** on a single Windows machine,
    with the webserver, the daemon and the code server as separate processes. That is
    not Dagster+ or a remote deployment. `prefect-stel` has run on neither Prefect Cloud
    nor a remote worker.
