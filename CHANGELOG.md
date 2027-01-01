# Changelog

## v0.37.0 - 2027-01-01

- **`link_entities` can hold back names that are also ordinary words** (#1158, ALE-1522, theme ALE-52; ADR-0112). With `ordinary_word_guard: require_context`, a mention of `LOW` or `NOW` links only beside a marker you declare (`$`, `NYSE:`, parentheses after a name) or when another name of the same entity is in the document. A mention it holds back gets status `ambiguous`, a `status_reason`, a null `canonical_id` and a `held_canonical_id`. `warn` changes no link and names the aliases. `namespace_rules` sets `match_methods`, `case_sensitive` and the guard for each `entity_namespace`, so one model can match companies `normalized` and tickers `exact`. A model that declares none of these options keeps its `code_version`, columns and links.

- `stel plan` says how many aliases of a declared vocabulary the guard flags, and says that it cannot count those of an alias table (#1158). `plan.json` has it as `alias_guard`; the schema version stays 5.

- A transform's `code_version_identity` hook may take `(options, project_dir)`, for an option that names a project file (#1158).

- **A search can ask for shorter results** (#1154, ALE-1519, theme ALE-48; ADR-0109). `search_context` takes `detail: titles` (rank, score, ids, title and citation, about 400 characters a result where the default was 1,600 on the demo), `snippet_chars`, `max_entities`, and `response_budget_chars`, which drops results from the end and says how many in `rows_dropped` instead of refusing. Each can only ask for less than the server allows, and a call that uses none gets the response it always did. They work on a group's results whatever version the group's server runs. `title` is the attribute the search model declares `returned: true`, and null without one. The query log has five new columns: `detail`, `snippet_chars`, `max_entities`, `response_budget_chars` and `rows_dropped`.

- **Fixed: on LanceDB, a text or hybrid search failed when the whole query was in double quotes** (#1157, ALE-1521, theme ALE-48), such as `"net interest margin"`, with `lancedb_text_search_failed`. LanceDB read it as a phrase query, which stel's index does not support. Quotes are now ignored, as in every other query. Nothing needs to be republished. A query of only spaces no longer fails on DuckDB.

- A search says when its query has no words the index keeps, such as `(*)` or `the` (#1157): `stel search` prints a note with `no_searchable_terms` on stderr, and `search_context` returns it in the new optional field `text_no_match_reason`. Hybrid search still returns vector results. The reference now says that a DuckDB store drops digits by default, so `10-K` and `Q3` are not found by text search, and which setting keeps them. See [Text queries are literal](docs/reference.md#text-queries-are-literal).

- **`dagster-stel` and `prefect-stel` can run `stel revoke`** (#1113, #1126, theme ALE-1142; ADR-0096), with `build_stel_revoke_job` and `revoke_stel`. They pass no list and no age, because stel knows what is due. They wait for the same limit as the builds, and refresh the declared downstreams of what was deleted. Both need `target` on the `StelProject`.

- **A long document no longer fills the page of a text or vector search** (#1156, ALE-1520, theme ALE-48; ADR-0110). `stel search` and `search_context` now show every document's best chunk before any document's second in those modes, as hybrid already did. `max_chunks_per_document` (`--max-chunks-per-document`) caps how many results one document may take, in every mode, and `more_chunks_matched` on a hit says at least how many more of its document's chunks matched, counting only what the caller may read. **The order of text and vector results changes on upgrade**, with no republish: `group_by: chunk` (`--group-by chunk`) gives the old order back, and a `stel eval` baseline at `granularity: record` in those modes can move, so record a new one. Hybrid results, search groups and indexes with `document_id_field: null` keep their order. A personal server sends the two new arguments to a group server only when you set them; an older group server refuses them, and you then get your own hits and the reason. See [Text and vector searches also take turns between documents](docs/reference.md#text-and-vector-searches-also-take-turns-between-documents).

- **Overlapping runs on MotherDuck can leave old rows that later runs skip** (#920, ALE-949; ADR-0074). This was suspected and has now been seen on the live service. stel does not prevent it, so run one writer at a time for each `md:` database. The MotherDuck section of the reference says what can go wrong and how to rebuild a model. New live tests cover two overlapping runs.

- `stel suggest opportunities` proposes sources and processing from searches that found nothing (#1129, ALE-1164, theme ALE-1142; ADR-0105). It reads the MCP query log, needs no model, and drafts a ranked `opportunity_report/v1` file: each proposal has its counts, at least two explanations, alternatives including doing nothing, and a review date. It changes nothing and files nothing. A question appears only when at least 3 different people had it come back empty, and the report never says whether anything was left out; in a personal project, or with `--personal`, it shows your own signals and is marked personal. Query text is left out unless you pass `--include-query-text` with `--output`, and is never printed. Signals from shared sessions are not read yet. See [Suggesting context improvements](docs/reference.md#searches-that-found-nothing).

- **Sharing rules can match on the repository a session worked in and the workflows it ran** (#1137, ALE-1166, theme ALE-1142; ADR-0107). In `sharing.yml`, `repo: [github.com/acme/platform]` and `workflow: [release, "release-*"]` go under `match`, in your own policy and in the group's, with `allow`, `hold` or `deny`. A `deny` or `hold` applies if it names any repository or workflow of the session or its subagents; an `allow` must name all of them. When the transcript does not record the fact, the `deny` or `hold` applies and the `allow` does not. The dry run of `stel share propose` and the review of `stel intake` now list each rule that bears on the share and why. If a rule of the group asks for one of these facts, the file states it and the dry run says so; the group cannot check that it is true. **Before a group adds such a rule**, everyone who shares with it has to upgrade, because stel 0.36.0 refuses the whole policy, and a project from the `group` template needs `session_facts` among the fields of `raw_shares`. A new `deny` on a repository also takes sessions accepted earlier out of the next build, since they state none. Policies that use neither are unaffected.

- Fixed: `stel share send` named the group's `allow` rules beside the `hold` that stopped it (#1137).

- **A group can see which shared sessions used the same records** (#1146, ALE-1238, theme ALE-1142; ADR-0108). The group template has two new models, `session_map` and `session_links`. A search hit from a shared session names it in `entities`, and `get_entity_neighbors` walks from there to the records it used and to the other sessions that used them. A reader is told only of sessions and records they may read, and a session or record that was taken back is left out at once. Sessions are joined by the group's records and not by files, because a share does not list files. An existing group project adds it by hand: see "See which shared sessions used the same record" in the reference.

- **`get_entity_neighbors` checks an end that is itself a context** (#1146; ADR-0108). An edge whose end has the namespace `stel` and the name `context_record` is returned only if the caller may read that context, as well as the one that asserts the edge. Other edges are served as before.

- **Fixed: `stel graph-load` does not work with graphiti-core 1.0 or later, and `pip install 'stel[graphiti]'` installed it** (#1148, ALE-1444, theme ALE-854). A fresh install since 2026-12-17 got 1.0.1, which no longer has the `save` methods that the load calls. Every load failed with "the load into Neo4j failed (AttributeError); check the URI, the credentials", though neither was wrong. The `graphiti` and `all` extras now need `graphiti-core` below 1.0. **Existing installs:** run `pip install --upgrade 'stel[graphiti]'`; upgrading `stel` without the extra leaves 1.0 in place, and `stel graph-load` then exits 2 and says what to install. Files that `stel graph-export` wrote with 1.0 are good: load them again. See [Graphiti records](docs/reference.md#graphiti-records).

- `stel graph-export --format graphiti` and `stel graph-load` now refuse a graphiti-core whose models lack a field stel writes (#1148). Those models ignore a field they do not know, so a renamed or removed one would have been left out of the graph without an error. The commands exit 2 naming the model, the field and the installed version, before they write anything. No release that does this is known.

- **A share that was taken back is no longer found once its withdrawal is accepted** (#1127, ALE-1165, theme ALE-1142; ADR-0106). It could be found until `stel revoke` had ended. Now `stel search`, `stel eval` and every tool of the MCP server leave it out as soon as `stel intake --accept` ends, and a server that is already running within 5 seconds. A summary built from the share is left out too, until `stel revoke` ends. Results are not shorter and nothing says that something was left out. If the record of withdrawals (`stel_share_revocations`) cannot be read, every search of that project is refused, so the warehouse identity your server runs as needs read access to it. `stel show`, `stel ui` and SQL still show the text until the revoke. Projects that take no shares are not affected.

- **`stel source freshness` now fails when a source is missing** (#1139, ALE-1427, theme ALE-854; ADR-0100). A local folder that was not there was reported as `no_data` with exit 0, though `stel run` and `stel build` refuse it. It now has the status `missing`, and the command exits 1 with `source_root_missing`. **A scheduled `stel source freshness` that passed may now fail**: every source is checked, also one that no model reads, so create the folder, correct its `path:` or remove the source. An empty source is still `no_data` and exits 0. A missing GCS prefix, Google Drive folder or `warehouse://` relation already failed the command; it is now a row too, and the other sources are still reported. The JSON payload is `schema_version: 2`, with `missing` as a status and a key of `counts`.

- `stel plan --json` lists what a run would refuse (#1139), in a new `refusals`: a source that is missing or cannot be read, a deletion over its limit or guard, and the reprocess and cost guards. Each entry has the source, the models, and the `outcome`, `code`, `message` and `action` that the run would report. The plan itself still exits 0 with `outcome: success`, so check that `refusals` is empty. `schema_version` stays 5. See [JSON results](docs/reference.md#what-a-run-would-refuse-plan).

- A missing `warehouse://` relation on DuckDB, MotherDuck or BigQuery gives `stel run --json` and `stel build --json` the code `source_root_missing`, as a missing folder does, instead of `command_refused` (#1139). A run whose models do not extract from that source now warns and continues.

- **Fixed: on DuckDB and MotherDuck, a batch whose lists were all empty was refused** (#1140, ALE-1426, theme ALE-854) with `type changes 'tags' (target VARCHAR[], batch INTEGER[])`. Any incremental model with a list column could hit this on an ordinary run. An empty list, and a struct field with no value in any row, now takes the type of the column it is written to. Where there is no column yet it becomes text, as a plain empty column already did when a table was created, and now does when `append_new_columns` adds one. **Existing tables do not change**: a column that an earlier stel created as `INTEGER[]` from empty lists still refuses text until one `--full-refresh`.

- **Security: stel now needs `pyarrow` 26.0.1 or later** (#1138, ALE-1425, theme ALE-625). Earlier versions bundle a Brotli decoder that a crafted file can use to write outside its memory (CVE-2026-111497, critical). stel does not read Brotli-compressed files itself, but your own transforms may. `pyarrow` was allowed from 16, so an upgrade of stel alone could leave an affected version installed. **Upgrade:** an environment that holds `pyarrow` below 26.0.1 for another package cannot install this version until that is lifted. `dagster-stel` and `prefect-stel`, neither yet on PyPI, now need Python 3.11, because no patched `filelock` supports 3.10.

- **`stel revoke --target T` deletes what people have taken back, and says when it did not** (#1127, ALE-1165, theme ALE-1142; ADR-0103). Accepting a withdrawal with `stel intake` now writes a tombstone to a new `stel_share_revocations` table before it removes the row, and `stel revoke` finishes it: it builds every model that reads the landed shares, then looks for the share's ids in their tables, stored test failures and search indexes. It reports success only when it finds nothing, exits 1 otherwise, and can be run again after any interruption. With nothing due it exits 0 and builds nothing, so it can run on a schedule. `--json` prints one result under the contract of `stel build --json`, with the declared `downstream:` that may still hold a copy. It lists what a person has to look at, such as a promoted golden query, and leaves a notice for the person in `.stel/revocations/`; stel sends nothing.

- **A share that was taken back can no longer be accepted again** (#1127), from its old file, as a newer copy, or as the same text under another sender's name. This is final. `stel share propose` refuses a note or session you have withdrawn, where it used to start a new hold. Accepting the same withdrawal twice now says so and exits 0, where it exited 1. **Withdrawals accepted by an earlier stel left no tombstone**: one of those shares can still land again from its old file, so delete those files. `stel orphans` no longer lists `stel_shares`.

- **Fixed: a project from the `group` template did not build on BigQuery** (#1134, ALE-1409, theme ALE-854). `stel run` stopped at `passages` with "the warehouse rejected the write". A shared note has no `source_uri`, so that column was empty in every row, and stel staged it as INT64, which BigQuery does not write to a text column. Any incremental model on BigQuery could fail the same way when a batch had a text, boolean, date, timestamp, bytes or list column with no value in any row. Such a column now takes the type of the column it is written to. On BigQuery, a table created from a batch whose list column is empty in every row now gets a list of text there instead of a list of integers. Existing tables do not change.

- The extras declare exactly what stel imports (#1080, ALE-1244, theme ALE-625). `pii` no longer installs `presidio-anonymizer`, or the `cryptography` it alone pulled: `redact_pii` always replaced the spans itself and nothing called the anonymizer, so detection and redaction are unchanged. `mcp` no longer installs `httpx`; token introspection uses `httpx2`, which the MCP SDK already installs. `mcp` now declares `httpx2`, `httpcore2`, `mcp-types` and `starlette`, which stel imports and got only through `mcp`. `pii` now declares `tldextract`, which share redaction imports and got only through `presidio-analyzer`. A test fails when stel imports a package no extra declares. **Upgrade:** `--introspection-*` now checks the authorization server's certificate against the operating system's trust store, not certifi's bundle, as the JWKS fetch already does. An image with no CA certificates refuses every introspected token until they are installed or `SSL_CERT_FILE` names a CA file, which is honoured as before. Code of your own that imports `httpx`, `presidio_anonymizer` or `cryptography` through these extras must now declare it.

- **`prefect-stel`, a Prefect integration** (#1126, ALE-1270, theme ALE-1142; ADR-0096), in `integrations/prefect-stel/`. It is a separate distribution that does not depend on stel: `build_stel`, called from a flow, starts `stel build --json` as a command and reads the result. It reports each model whose `data_version` is new as an asset, retries only when stel says `busy` or `retryable`, refuses an approval on a run that a schedule or an automation started, and stops the whole process tree when a run is cancelled. Each declared `downstream:` name maps to a deployment or a function, which is run when stel says it is ready and its inputs differ from its last successful refresh. **Not on PyPI yet, and not yet run in a deployed Prefect.** It passes the same conformance cases as `dagster-stel`, so ADR-0096 no longer calls the command contract provisional. Nothing in the `stel` package changes. See [Orchestrate stel with Prefect](docs/orchestration-prefect.md).
- Tests and workflows only; the package does not change (#1128, ALE-1343, theme ALE-854). The release workflow for 0.36.0 failed on 14 tests that pass in CI: a module-scoped test fixture ran `stel build -v`, and the logging it configured was kept for every later test in the same process. Logging is now reset around every test. The release workflow runs the suite in parallel, as CI does, and a new `serial` CI job runs it in one process on every commit to `master`.

## v0.36.0 - 2026-12-28

- Fixed: several short writes to one BigQuery dataset within a few seconds could leave stel's writer claim behind, and every later write was refused until `stel writer-claim release` (#1123, ALE-1325, theme ALE-854). BigQuery limits how often one table may change and refused the claim's delete. stel now retries that refusal for up to 30 seconds, checking each time that the claim is still its own; any other error still keeps the claim. `stel writer-claim release` does the same. See [BigQuery writer claim recovery](docs/reference.md#bigquery-writer-claim-recovery).

- The personal template can have a model write the first draft of a session's findings (#1115, ALE-1163, theme ALE-1142; ADR-0093). **It is off as scaffolded**: `stel init --template personal` followed by a build still names no language model, calls none and needs no key. Turning it on is uncommenting the `findings_draft` model in `models/findings_draft.yml` and one `llm:` block in `profiles.yml`; only the sessions listed in `sql/findings_draft_inputs.sql` are sent, each as its whole reduced transcript, and the template says beside the model that a hosted provider sees it and a model served locally does not send it anywhere. `stel share draft --session LANDED --output NOTE` copies a draft out of the warehouse into a new note: it calls no model, prints none of the text and never replaces a file. `stel share` itself still calls no model. The template also gains a `transcripts` source over `./transcripts/`, which starts empty, and a `raw_transcripts` model, so `stel share --session` works in a new project without adding a source by hand.

- Fixed: on BigQuery, the second incremental load of a time of day, a nanosecond datetime or a datetime without a time zone was refused as a type change, though stel had created the column itself (#1121, ALE-1322, theme ALE-854). Broken since 0.33.0. The check now expects the types a load really creates: `TIMESTAMP` for a datetime with or without a zone, `INT64` for a time or a nanosecond datetime. No standard table changes type. A new Iceberg table declares those types too, where it declared `DATETIME` or `TIME` before; that part is not tested against BigQuery.

- **`dagster-stel`, a Dagster integration** (#1113, ALE-1269, theme ALE-1142; ADR-0096), in `integrations/dagster-stel/`. It is a separate distribution that does not depend on stel: it starts `stel build --json` as a command and reads the result. One step builds every model and reports a materialization for a model whose `data_version` is new, an observation for one that is unchanged, and a check from its tests. It retries only when stel says `busy` or `retryable`, passes an approval through only from a run a person started, and stops the whole process tree when a run is cancelled. A sensor refreshes each declared `downstream:` asset when stel says it is ready and its inputs differ from its last successful refresh. **Not on PyPI yet, and not yet run in a deployed Dagster instance.** `docs/orchestration-dagster.md` now describes the package in place of the recipe, which crashed on a project with a search model. See [Orchestrate stel with Dagster](docs/orchestration-dagster.md).

- `integrations/conformance/` holds the cases every orchestrator integration must pass (#1113, ALE-1269; ADR-0096), written once and run by each package through one function it supplies. They run against a stub `stel` that replays results recorded from real stel, and `tests/test_conformance_recordings.py` fails when a recording is no longer what stel prints. Nothing in the `stel` package changes.
- `stel test --json`, `stel source freshness --json` and `stel transcripts sync --json` print one JSON result however they end, unless killed (#1114, ALE-1267, theme ALE-1142; ADR-0096), with the same `metadata` as `build`: `schema_version` (1 for each), `invocation_id`, `outcome` and `error`. `test` lists every test, without sample values; `source freshness` lists every source, without naming a document; `transcripts sync` gives counts only (`landed`, `unchanged`, `failed`), with no path, session id, title or text. New `error.code` values: `source_stale`, `source_unreadable`, `transcript_not_landed` and `transcripts_dir_missing`. See [JSON results](docs/reference.md#checks-test-source-freshness-and-transcripts-sync).

- **`stel transcripts sync` now exits 1 when something did not land** (#1114), with or without `--json`; it used to exit 0, so a scheduler could not see it. **What used to pass and now fails:** a transcript that cannot be read, one whose session id cannot name a file, a compressed Codex rollout when the `zstd` extra is missing, a `--claude-dir` or `--codex-dir` that does not exist, and a machine with neither default folder. The other sessions still land, except with a missing folder, where nothing is read or written. A harness you do not use is still fine when its default folder is absent; to leave one out by option, point it at an empty folder. A transcript that stays unreadable fails every sync until it is fixed or removed.

- `stel share --session` proposes an agent session to a group, from the person's side (#1115, ALE-1163, theme ALE-1142; ADR-0093). The findings are a note you write, one `## ` section per finding, each opening with `Exchanges: 4, 7`; a section that names no exchange, or one the landed transcript lacks, is refused. `--transcript --title T` shares the conversation itself, and is proposed and held separately. stel calls no model for either. The sources are not declared: they are every group record the session, its subagents and its threads searched for or read, taken from the landed documents and worked out again at `send`. Any gap refuses the share with no override: a document older than `transcript/v1.8`, a subagent that was not landed, a result that could not be read in full, or a Codex session with the automatic reviewer on. The file is a new `share_submission/v3`, a withdrawal of a session is a `share_withdrawal/v2`, and `.stel/shares.json` becomes `share_ledger/v2` while it holds a session. `stel intake` lands a session's findings and its transcript as one row each in `stel_shares`, with `kind` `findings` or `transcript` and the session's id as `origin_id`; it asks the org's policy about the share as a session, checks every source, and removes every row of a session on its withdrawal. `permitted_shares` publishes those rows and asks the policy about the session at each build. **A group project scaffolded earlier must add `origin_id` to the fields of `raw_shares`**, or a session's row is left out of the build with a warning; the group template has it. A group on stel 0.35.0 cannot read these files.

- Converted transcripts record the other threads a session involved (#1115, ALE-1163, theme ALE-1142; ADR-0102). `involved_session_ids` lists the document of every subagent a Claude Code session or subagent started, and of every thread a Codex thread started or messaged, whether or not those documents were landed. It is null, never a shorter list, when a launch names no thread, such as a failed `Agent` call or a Codex `spawn_agent` with no thread recorded. `automatic_review` says whether Codex's automatic approval reviewer was on: its reviews run in threads the reviewed thread does not name. A Codex thread that another one started now has `parent_session_id`. Sharing a session needs these, and nothing reads them yet. **Every document moves to `transcript/v1.8`, additively**: the next `stel transcripts sync` rewrites every session still on disk, so models built from them, embeddings included, process those documents again; no document's text changes, so `embedding.cache_path` avoids paying to embed it again. Older documents still validate.

- `stel build --json`, `stel plan --json`, `stel plan --pending --json` and `stel run --json` print one JSON result however they end, unless killed (#1104, ALE-1265, theme ALE-1142; ADR-0096). `metadata` gains `outcome` (`success`, `failed`, `busy`, `needs_approval`, `interrupted`, `config_error`) and `error` with a stable `code`, `message`, `retryable` and `action`; exit codes are unchanged. `run_results.json` is now `schema_version: 2`, and each row gains `tests` and `dbt_source`. The file is removed when a `run` or `build` starts and written on failure too, so an old result cannot pass for a new one, and it is replaced in one step. Anything a transform prints under `--json` goes to stderr. Test messages in the result no longer quote sample values; the terminal still does. See [JSON results](docs/reference.md#json-results).

- Each row of `stel build --json` and `stel run --json` has a `data_version` (#1104, ALE-1265, theme ALE-1142; ADR-0096): an opaque string that changes when stel may have changed that model's table or search index, for an orchestrator to decide what to refresh. It is recorded in the warehouse before the write, in a new `stel_data_version` table, so a killed run can report a change that did not happen but never hides one that did. A model that finds nothing to do keeps its version; `full`, incremental SQL and `eval` models get a new one on every run. If stel cannot create or write that table, the model fails before it writes. See [JSON results](docs/reference.md#json-results).

- `downstream:` in `stel_project.yml` declares the dbt projects, dashboards and other things that read stel's models (#1111, ALE-1268, theme ALE-1142; ADR-0096). `stel compile` checks it and writes it to `manifest.json`. `stel build --json` lists each one that reads a model it selected, with `ready` and the `data_version` of every input, so an orchestrator refreshes it when it is ready and those versions differ from what it last delivered. stel refreshes nothing itself. See [Downstream assets](docs/reference.md#downstream-assets).

- **`manifest.json` of a project with no search or agent-context model is now `manifest_version: 7`** (#1111). Its `dag` names nodes in `edges` and `execution_order` by unique id (`model.shop.tickets`), as the serving manifest already did, and each node gains `unique_id`. A script that reads plain names from there must use the node's `name`. The serving manifest stays at 6 and gains only `downstream`, so nothing has to be recompiled for `stel mcp serve`. The generated docs draw every project's graph by name.

- Fixed: `relation` in `run_results.json` named the target's schema for a model placed elsewhere by `relation_schemas`, and a model skipped because nothing changed was counted as an error, so the file said `error` for a run that exited 0 (#1104).

- **A missing source is now an error** (#1105, ALE-1266, theme ALE-1142; ADR-0100). `stel run` and `stel build` read a source folder that was not there, because its drive was not mounted or it was renamed, as "every document was deleted": they removed every row, chunk, embedding and index entry built from it and exited 0. They now stop before the first model, change nothing and exit 1. **What used to pass and now fails:** a local source folder that does not exist, also on a first run and with `--source-filter`; a `gs://bucket/prefix` that holds no object at all, which GCS cannot tell from a missing one; a Google Drive folder that is in the trash; and an embedded dbt build over any of these. Create the folder (or run `stel seed`) in a new project. To remove a whole source on purpose, leave its folder there and empty; on GCS, create the prefix's folder object. An empty folder still deletes, with a warning, and that includes the empty folder an unmounted drive can leave on Linux and macOS.

- `source_deletion_limit` on an extraction model caps how many published documents one run may remove (#1105, ALE-1266; ADR-0100): `max_documents`, `max_share`, or both. Off by default. Every selected model is checked before the first one runs; one over its limit refuses the run with the counts and a fingerprint to pass to `--approve-source-deletions`. `stel plan` reports these refusals, the guard's, and a missing source: it now makes up to one request per source, and lists the source of a model that has a limit or a guard. See "When source documents disappear" in `docs/reference.md`.

- Vercel deploys the docs site from `master` only (#1102, ALE-1263, theme ALE-1124). Branch pushes used up the plan's 100 deployments a day, which failed the `Vercel` check on unrelated PRs. Nothing in the package changes.

- Converted transcripts record token usage, models and edited files, and `stel ui --sessions` shows them (#1094, ALE-1235; #1095, ALE-1236; theme ALE-1142; ADR-0097). `usage` has a document's output, new input and cache-read tokens, with each reply counted once, and `models` names the language models. `files_edited`, on each exchange and the document, lists the files an editing tool changed, leaving out failed edits and those made through a shell. Each is null when not recorded, never zero or a partial sum. On the map a session's circle grows with its output tokens, and a file two sessions edited in overlapping exchanges is marked. Fixed: files patched by Codex were missing from `files_touched` and from the text's `Files:` line. **Every document moves to `transcript/v1.7`, additively**: the next `stel transcripts sync` rewrites every session still on disk, so models built from them, embeddings included, process those documents again; set `embedding.cache_path` to avoid paying again for unchanged text. Older documents still validate. This also moves subagent documents on from `transcript/v1.6`.

- Fixed: a Claude Code session continued under a new id could land under the id of the session it came from, and whichever of the two was converted last replaced the other (#1099, ALE-1262, theme ALE-1142). A session's document is now named after its transcript's file, which Claude Code names by the session's own id. The next `stel transcripts sync` lands both sessions; every other document keeps its id. If the first session's transcript is no longer on disk, its document may still hold the continued session: "Continued Claude Code sessions" in `docs/reference.md` has a script that lists those.

- `stel share` and `stel intake` refuse text that looks like it holds a credential (#1087, ALE-1246, theme ALE-1142; ADR-0095). Redaction never looked for API keys, tokens, database URLs with passwords, webhook URLs, private keys or `password = ...`, so all of them could be shared. Both commands now check the title and body, before and after redaction, and name the kind and the line without showing any of the text. **It knows a list of shapes and misses others**, so the dry run still has to be read. For a false positive, `--not-a-credential HASH` clears that exact text; each step asks for it again, and the group's reviewer is told. A share cleared this way is written as `share_submission/v2`, which stel 0.35.0 cannot read; every other share is still `v1`. A proposal already on hold is checked at `send`. Redaction during a share also no longer downloads the public suffix list: it uses the copy that tldextract ships.

- `stel transcripts sync --include-subagents` lands each Claude Code subagent as its own document, linked to the session that started it (#1088, ALE-1237, theme ALE-1142; ADR-0094); `convert` takes the flag too. The document is reduced like a session's, with its stel searches and reads recorded. `session_group_id` is the session, and the new `parent_session_id` is what started it: the session, or another subagent; null when Claude Code's files do not say. Off by default, because every model reading the landing directory gains the documents. The flag does not change the documents of sessions or Codex threads. `stel ui --sessions` links landed subagents to their session and counts them as one with it.

- `stel init --template group` publishes the shares a group accepted (#1086, ALE-1215, theme ALE-1142; ADR-0083, ADR-0087). It reads `stel_shares`, checks every row against the group's `sharing.yml` on every `stel run`, and builds a search index filtered by access group. A share the policy stops allowing leaves the index and keeps its row, and the run says which and why. With a missing or invalid policy nothing is published. New `redact` types also apply to shares accepted earlier. The records a share declared as sources are not checked again. Tested on DuckDB only. See "Publish accepted shares" in `docs/reference.md`.

- Fixed: an `embed:` model wrote NULL in place of every list column it passed through, such as `access_groups` (#1086). A search index that filters on one then refused to build, or matched no reader. Nobody could read more than they should. Rows embedded before this keep their NULLs until they are processed again, for example with `stel run --full-refresh --select <embed model>+`, which calls the embedding provider again unless `embedding.cache_path` is set.

## v0.35.0 - 2026-12-24

- **Upgrading.** Five built-in backends changed identity in this release: `llm` (#941, #1079), `email` (#970), `markdown` (#968, #970, #997, #1006, #1022), `html` (#1022) and `pdf` (#968). Run `stel plan` after upgrading. Rows are unchanged for all of them but one case, so `stel adopt --select <model>` is enough: the exception is a markdown model whose frontmatter has unquoted dates or timestamps, which are now written as ISO 8601 text (#997). Reprocess those, with `--full-refresh` where the column was typed by inference.

- pypdf is 7.2.0 or later (#992): the `pdf` extra's floor moves from 6.21.1, clearing CVE-2026-150312 in 6.21.4. No stel behaviour changes.

- `stel ui --sessions <landing-dir>` draws a map of your agent sessions (#1071, ALE-1234, theme ALE-1142; ADR-0092): the sessions `stel transcripts sync` landed there, the files more than one of them touched, and the context records more than one of them retrieved, with context a reply cited drawn differently from context that was only returned. A Codex session's subagent and forked threads are linked to their main thread and count as one session. Off by default: without the flag the page says how to turn it on and no landing directory is read. No prompt, reply, search text, session title, branch or absolute path is sent to the browser, and `/api/sessions` answers same-origin requests only. A linked directory is refused; a linked, oversized, unreadable or invalid document is skipped and counted. It reads the newest 500 documents, up to 256 MiB. No artifact schema moves.

- The FastMCP Gateway entrypoint logs a warning at every start with `STEL_MCP_TRUST_GATEWAY_IDENTITY=true` (#1074, ALE-1064, theme ALE-1058; ADR-0088). In that mode the caller comes from a header stel cannot verify, so with the gateway's Authentication off any caller can claim any subject and read what that subject was granted. The mode stays, as an opt-in that needs operator-owned grants. `docs/mcp.md` states the condition and recommends stel's own token verification first.

- `stel init` given a path names the project after its last folder (#1072, ALE-1239, theme ALE-1124). `stel init work/acme` used to write `name: work/acme`, and an absolute Windows path became the name and broke the demo template's transforms. A plain name behaves as before.

- `docs/mcp.md` describes a FastMCP Gateway deploy that works (#1065, ALE-1218, theme ALE-57). The first live deploy (ALE-1182) needed three things the page left out: `fastmcp` listed beside `stel[mcp]`, `target/manifests/` committed, and, for a project that ships its DuckDB file, a `server.py` that serves a writable copy, because the gateway's folder is read-only. The page now covers them, and the `identity:` a DuckDB search store needs for the copy to count as the published one; tests run its `server.py` and profile lines. It also records what that deploy showed: a `horizon-user-email` a caller sends itself did not reach stel, and token verification routes although the gateway's probes get a `401`. No behaviour changes.

- `stel eval` scores a segmented search group, and `--compare` puts one beside the monolithic index it would replace (#1069, ALE-1073, theme ALE-48; ADR-0089). A `search_groups:` entry takes `retrieval_tests`, which must set `granularity: document`; each golden query runs through the search the MCP server uses for a group, routed by its filters. `--max-group-fanout` (default 16) fails a query that selects more members. Comparisons now report each side's p50 and p95 query latency beside the recall deltas and intervals. `retrieval_eval.json` is version 4 (per-query `latency_ms`, `requests`, `members_searched`, and a `group` block with fan-out and each member's generations) and `retrieval_compare.json` version 3; `--against` still reads versions 2 and 3. Search-model scores are unchanged.

- `stel intake` accepts a share into a group's project (#1068, ALE-1214, theme ALE-1142; ADR-0087). `stel intake FILE --from SUBJECT --target T` checks the file `stel share` wrote, redacts it again, evaluates the group's own `sharing.yml` and the declared sources, and shows exactly what would land, writing nothing. `--accept HASH` lands that review as one row in `stel_shares`, and a hash from any other content, sender or policy is refused. A withdrawal file removes a row only for the person who owns it. The owner comes from `--from`, never from the file; an older file is refused; repeating an accepted one changes nothing. Works on DuckDB, MotherDuck and BigQuery (BigQuery not yet run live). **Revoked content is not checked** (ALE-1165), and there are no ready-made models to publish what lands (ALE-1215). `STEL_INTAKE_ACTOR` names the operator recorded in each row.

- The group's MCP server serves the org sharing policy, and `stel share` reads it from there (#1070, ALE-1217, theme ALE-1142; ADR-0083). The new read-only tool `get_sharing_policy` returns the `sharing.yml` the server was started with and its `policy_version`, to any caller who may read at least one of its context models. It shows the whole policy, so rule ids, access group names and session ids in it are visible to them. It is additive in `mcp_context/v2`. In a personal project whose target sets `mcp-upstream`, `stel share propose` and `send` now work without `--org-policy`; a path still wins when given. The server is asked each time, and a copy in `.stel/org_policy.json` stands in for at most 24 hours when it does not answer. An older server without the tool counts as having no policy, and a stale, missing or invalid policy refuses the share and says why, after showing the note. The dry run has a new `Org policy:` line that says where the policy came from.

- `stel share` proposes a note from a personal project to a group (#1064, ALE-1213, theme ALE-1142; ADR-0087). `propose` is a dry run that shows the exact redacted text, its audience and a hash; `--accept HASH` starts a 24-hour hold; `send` checks the note and both policies again and writes one `share_submission/v1` file, which you hand over. `status` lists your shares, and `withdraw` cancels a proposal or writes a `share_withdrawal/v1` file. A share is refused if the note was edited or deleted, a policy is missing or refuses it, or redaction cannot run. The file holds no path, frontmatter or personal document id. **The group's side is not built yet**: no stel command reads the file (ALE-1214). The org policy is read from `--org-policy PATH`; fetching it from the group's MCP server comes later (ALE-1217). It is not an MCP tool. Your shares are recorded in `.stel/shares.json` in the project, which `stel clean` keeps. See "Share a note with a group" in `docs/reference.md`.

- The docs have a how-to for `stel ui`, "Watch a project in stel ui" (#1059, ALE-1210, theme ALE-1124): starting it beside a run, what each page shows, and what `--sentences` and `--previews` cost, including what each does to DuckDB's file lock. `docs/reference.md` is corrected to match: a star map click writes a query-log row only where the target enables `mcp-query-log`, and with the index in a `duckdb` store `stel ui --sentences` blocks `stel run` from the first click until it stops. No behaviour changes.

- Converted transcripts record which sides a `search_context` call asked, and `retrieval_judgments` uses it (#1056, ALE-1208, theme ALE-1142). #1050 left `context_model` null on every group hit and wrote no `zero_result` for a personal store that matched nothing beside the group's hits, because the request was not in the transcript. Each `context_calls` entry now has `requested_scope` (`personal`, `group`, `omitted` when the server's default applied, or `unrecognized`), `requested_group_model` and `requested_group_model_status` (`named`, `omitted` or `unrecognized`), for Claude Code and Codex. The landing schema moves to `transcript/v1.5`, additively: older documents still validate, with all three null, meaning not recorded, which is not the same as `omitted`. In `retrieval_judgments` a group hit now names its model: the call's `group_model`, or its `model` when it asked for `scope: group`. A merged search only the group answered writes a `zero_result` with `scope` `personal`, and an empty `scope: group` search one with `scope` `group`, so a personal negative is written only when the personal store was searched. Rows from older documents do not change. **Behaviour change:** a corpus with merged searches now names two context models, so `stel promote` refuses it until you pass `--context-model`; it now reads the candidates' `scope` column, and leaves out and reports the group's rows when the group's model has the same name as yours. **After upgrading:** nothing is required to keep existing rows. To record this for past sessions, run `stel transcripts sync` and then the project; no `--full-refresh` is needed for this change, but models built from the re-landed documents, embeddings included, process them again. A candidates table built before `scope` existed needs the `--full-refresh` in the #1043 entry below before `stel promote` can read it. See "Candidate retrieval judgments" in `docs/reference.md`. No backend fingerprint moves.

- Groundwork for sharing: the `sharing_policy/v1` file and the function that decides a share (#1057, ALE-1212, theme ALE-1142; ADR-0083, ADR-0087). **Nothing is shared yet**: no command, MCP tool or run reads the file. `stel.config.sharing` loads a person's or an org's `sharing.yml` strictly. It refuses unknown keys, another version, emptied settings, YAML aliases, links, and what this version does not implement (`repo`, `workflow`, `topic`, `require`, `direction: in`), and its errors never repeat the file's text. `stel.sharing.evaluate` is one pure function from a share's facts and both policies to a verdict with its rule ids: both sides must permit, the strictest rule wins in any order, a missing fact never loosens the result, an `allow` covers documents only with `kind: [document]`, and an audience wider than the org's rules or any source is refused, not trimmed. See "Sharing policy (groundwork)" in `docs/reference.md`.

- Each Codex thread lands as its own transcript document (#1052, ALE-1209, theme ALE-1142). The converter named a Codex document by `session_meta.session_id`, which a session's main, subagent and forked threads share, so they overwrote each other's landing file and the last one written won: one real directory landed 621 documents in 173 files. A document's `session_id` is now the thread's own `session_meta.id`, falling back to the shared id only when a rollout has no `id`, and the new `session_group_id` holds the shared id. The landing schema moves to `transcript/v1.4`, additively: older documents still validate, with `session_group_id` null, meaning not recorded; it is always null for Claude Code, whose subagent files hold sidechain records only and never landed. A fork's rollout can repeat its parent's history, and those exchanges are kept in both documents. **Behaviour change:** landing names of Codex documents change from `codex-<shared id>.json` to `codex-<thread id>.json`. **Re-land after upgrading:** run `stel transcripts sync`, then remove the files left under a shared id that no thread has, which `sync` neither rewrites nor deletes; "Upgrading Codex documents landed before v1.4" in `docs/reference.md` has a script that lists them. The next run then picks up new, rewritten and removed files without `--full-refresh`. No backend fingerprint moves.

- Star map and Graph export each have a how-to and a reference page (#1058, ALE-1211, theme ALE-1124). "Export a star map" and "Load a graph into Neo4j" are the steps, on the demo project, and the tests run their commands. The option detail moves in the nav from How-to guides to Reference → Outputs, at the addresses it had, with a heading per option group. Two stale statements are corrected: the graph export is not JSON Lines only, and the star map bundle is `schema_version` 8, not 7.

- `stel transcripts sync` reads Codex rollouts stored as `rollout-*.jsonl.zst` (#1045, ALE-1204, theme ALE-1142). Current Codex releases write their rollouts zstd-compressed, and sync looked only for `*.jsonl`, so it found none of them and said nothing. Under the Codex directory it now reads both, and the document is the same as the plain file's but for `source_path`; Claude Code writes plain JSONL only and is unchanged. A compressed rollout is read as a stream and refused once it decompresses past 256 MiB or holds a line longer than 16 MiB; a refused, corrupt or truncated one is skipped and named on stderr with a fixed reason, never its content, and the rest of the sync goes on. Before Python 3.14 the standard library has no zstd: the new `zstd` extra installs `backports-zstd` (also in `all`), imported only when a `.zst` is read; without it sync converts the rest and reports the rollouts it left unread with `pip install 'stel[zstd]'`. **Behaviour change:** discovery now follows no symlink or Windows junction under either harness directory, where `glob` had followed them; a linked session file or folder is skipped. See "What `sync` reads" in `docs/reference.md`. No artifact schema or backend fingerprint moves.

- `retrieval_judgments` no longer lists a group hit as a candidate for the personal model (#1043, ALE-1200, theme ALE-1142). Since #1027 one `search_context` call on a personal server can return personal and group hits together; the transform ignored the transcript's per-id scope and put the call's `model`, which names the personal side, on every row, so a promoted group hit became a golden the personal index could never satisfy, and an id both sides returned wrote two rows on one `candidate_id`. Each row now carries `scope` (`personal`, `group`, `unknown`, or null when not recorded), and `context_model` is set only when the hit is certainly that model's: `personal`, a document older than `transcript/v1.2`, or `unknown` from a server that labels nothing. Group hits, and `unknown` beside a labelled hit, stay as rows with a null `context_model`, because the transcript does not record the group model and cannot tell a merged search from a `scope: group` one. For the same reason a merged search whose personal side matched nothing writes no `zero_result` for the personal model. `candidate_id` now includes the scope, so every key changes. `stel promote` drafts only from rows of the one model it resolved, so a row with no model never joins a golden set. `correction_inputs` gains `candidate_context_scopes`, a JSON array aligned with `candidate_context_ids`, and lists an id both sides returned once per side. **Reprocess:** both models gain a column and their module's `code_version` moves, so an incremental model under the default `on_schema_change: fail` stops on its next run; run them with `--full-refresh`. No golden set changes: promotion is a human step, but a set already promoted from a merged search may hold group ids and is worth rereading.

- The docs site looks like stel's own UI (#1048, ALE-1206, theme ALE-1124): the light scheme is the `stel ui` palette and system font, the dark scheme the star map's night sky, with a constellation logo. Mermaid diagrams now render on the site, and seven new ones show the first tutorial's project and how an incremental run skips unchanged documents, the agent-context tutorial's model graph and how the MCP server filters a search, a personal server beside a group's and one that reads the group, and the model kinds in What stel does. Nodes are colored by kind, as in the UI.

- `stel ui --previews` shows a model's sample rows on its page (#1036, ALE-1057, theme ALE-54; ADR-0086). Off by default: without the flag the page says how to turn it on and the UI still opens no warehouse. With it, each model page shows the column names and types and up to 20 rows, read through the profile's adapter by a zero-row schema probe and one projected `SELECT ... LIMIT`, on a connection opened for the read and closed after it. A `redact_pii` model's raw `text_field` beside its redacted copy (even with `retain_input_text`), an `entities_field` holding raw matches and its `drop_fields` are never selected, and only its `keep_fields` may be; the page names what it withheld. At most 50 columns and 200 characters a cell are shown, every value is escaped, and no row value is logged or written to `target/`. A page load from another site reads nothing (`Sec-Fetch-Site` must be `same-origin` or `none`), and a model's preview is read again only when an artifact under `target/` changes. An adapter without table reads, Snowflake today, says previews are not supported on it. `WarehouseAdapter` gains `read_table_sample(table, columns=, limit=)`, inherited by the DuckDB and BigQuery adapters. On BigQuery the query bills the shown columns' bytes despite the `LIMIT`. No artifact schema or backend fingerprint moves.

- Converted agent transcripts record the session's repository and workflows, so a sharing rule can match on them (#1038, ALE-1169, theme ALE-1142; ADR-0083). A document gains `repository`: an `identity` such as `github.com/acme/platform`, the same for the HTTPS and SSH remotes of one repository, with any user, password, token and port in the remote URL dropped before the value exists; a `status` that says why it is unknown when it is (`no_remote`, `missing_directory`, `several_remotes`, `several_repositories` and others); and a `source`, `transcript` for the remote Codex recorded when the session ran, `checkout` for the one read from the working directory's git config at conversion, which is all a Claude Code transcript allows. The checkout read parses the repository's own config and runs no git command. It also gains `workflows`: each scheduled task (Claude Code's `<scheduled-task>`, a Codex automation by its `Automation ID`), slash command and `Skill` tool call, with the exchange it first appeared in; a name that is not a plain identifier is null, never guessed. The landing schema moves to `transcript/v1.3`, additively: older documents still validate, with both fields null, meaning not recorded. **Re-land after upgrading:** run `stel transcripts sync` to record these for past sessions; the checkout of a session whose directory has since moved reads as `missing_directory`.

- The home page says what stel is for now: tested, governed context for AI agents, built from your own documents (#1046, ALE-1205, theme ALE-1124). It opens with a diagram of the path from documents to agent and the transcript loop back, names the three ways to use stel (a personal store, a group's governed server, learning from use), and compares stel with hand-written and managed RAG rather than with dbt. The "dbt for unstructured data" tagline is gone from the README, the PyPI summary, the site description and the reference; dbt compatibility is listed as a feature.

- A project declared `personal: true` refuses a shared warehouse or store (#1037, ALE-1146, theme ALE-1142; ADR-0085). A personal project's isolation was a convention: one edited target sent every note into MotherDuck or BigQuery. With the new `stel_project.yml` key set, every command that resolves the profile stops with a configuration error when the target's warehouse is not a local DuckDB file, or when any of its retrieval stores is not local (a LanceDB path or `mirror` on an object store, or a store type that does not declare itself local), before sources are read, credentials are looked up or anything is opened. The message names the setting, the profile and target, and the adapter or store type, never a path or credential. `stel init --template personal` now sets it. Projects without the key are unaffected. Store plugins gain `RetrievalStoreConfig.is_local()`, `False` unless overridden. See "A personal project keeps its data local" in `docs/reference.md`. No artifact schema or backend fingerprint moves.

- The docs live at https://stel-docs.vercel.app/ (#1042, ALE-1203, theme ALE-1124). `site_url`, the README, CONTRIBUTING and the PyPI project URLs name it, so the next release's PyPI page links there. GitHub Pages now publishes only redirects, written by `scripts/docs_redirects.py`: each page's old address sends the reader to the same page on Vercel with its `#anchor`, and an unknown path maps onto Vercel the same way.

- `stel compile --check-models` reports an NLP route whose model is not installed, or reports another language, before any run (#1030, ALE-801, theme ALE-52). Compile already rejected an unknown provider, a missing capability and an unsupported language; a missing model only surfaced when it loaded, after documents were read, so a project with many routes failed late and partly. The flag asks each route's provider, through a new optional `check` hook on `NLPProviderRegistration`, without loading the model; for spaCy that is the installed package, or model directory, and the `lang` in its `meta.json`. Each route is listed `ready`, `problem` or `unchecked`, a missing model with `python -m spacy download <model>`, and any problem exits 2. Nothing is installed. Plain `stel compile` does not run the check and still imports no extra. A transform opts in with a `check_models(options)` hook (see CONTRIBUTING.md). No artifact schema or backend fingerprint moves.

- The docs state three trust assumptions the 2026-11 audit left open, and the Snowflake adapter sets one it had left to the connector (#1028, ALE-1071, theme ALE-1058). `stel ui`, `stel docs serve` and `stel concept-cloud --serve` check `Host` and `Origin` but identify no caller, so any process on the machine can call them as the operator: run them only on a single-user machine ("Local servers assume a single-user machine" in `docs/reference.md`). The Snowflake adapter now passes `client_store_temporary_credential` explicitly: on for `externalbrowser`, so its ID token is cached for the OS account and later runs do not open a browser, and off for every other method, where the connector's default had been on. SF-10 is traced: against `snowflake-connector-python` 5.3.0, neither a `connections.toml` default, `SNOWFLAKE_DEFAULT_CONNECTION_NAME`, nor `SNOWFLAKE_HOST` or `SNOWFLAKE_ACCOUNT` moved the host away from the profile's `account`, because the connector reads them only for a connection name, a connections-file path or a bare `connect()`, none of which stel passes; a test now pins that it never passes one, nor `host` or `server_url`. Latent only, since the adapter opens no connection yet. No artifact schema or backend fingerprint moves.

- `stel ui` has a run history page, `/history.html`, listing past runs newest first (#1029, ALE-1056, theme ALE-54; ADR-0076): start time, command, target, outcome, duration and models built, failed and skipped, each opening `/runs/<invocation_id>.html`, the live page's view of that run. `/api/runs` and `/api/runs/<invocation_id>` are the same data as JSON, same-origin only. It reads the run-event files `target/runs/` already keeps (the newest 20, removed by `stel clean`) and opens no warehouse; runs older than that, or recorded only in the warehouse run log, are for the opt-in warehouse pages (ALE-1012). A run is linked by the id in its file's name, never by text inside the file. `static/live.js` now refetches the page it is on. No artifact schema moves.

- One search can cover a personal store and its group's server (#1020, ALE-1150, theme ALE-1142). On a personal server whose target sets `mcp-upstream`, `search_context` takes `group_model`, a group model to ask the same question of, and returns one list: your hits and the group's alternating by rank, yours first, each with its `scope` and its `scope_rank` there. The two sides' scores are never compared, so a full list is half personal by construction. `scopes` says whether each side answered; a group that is down, slow, refuses you or refuses a filter costs its own half and never yours, and so does a pair of halves too large to return together. `search_context`, `get_document`, `get_context_lineage` and `get_entity_neighbors` also take `scope`: `group` asks the group's server alone. A search that names neither sends nothing, and neither does one your own server refuses. The tool input schemas change, additively: `scope` on those four tools and `group_model` on `search_context`, both refused as `capability_unavailable` without `mcp-upstream`. The new response fields are additive and defaulted within `mcp_context/v2`, so without the block they are null or empty and nothing else in a response changes. The MCP query log grows four nullable columns, `scope`, `group_model`, `group_result_count` and `group_error_code`, added to an existing log by its next write; its other columns describe your own half, so a group answer never counts as a zero-result question. Converted transcripts now record `personal` or `group` for ids from such a server. See "One server that reads the group too" in `docs/mcp.md`. No other artifact schema or backend fingerprint moves.

- The docs site can be hosted on Vercel, which builds it from the repository (#1031, ALE-1194, theme ALE-1124). `vercel.json` runs the docs workflow's staging step and strict build, and every branch gets a preview deployment. `scripts/docs_site.py --site-url` writes `mkdocs.site.yml`, a copy of the config with only `site_url` changed, because a site served from a domain's root cannot use GitHub Pages' `/constellations/` prefix. GitHub Pages keeps publishing until the links move.
- A few hundred bytes of document no longer stall or exhaust memory in a run (#1022, ALE-1065, theme ALE-1058). Markdown frontmatter was built with no limit on alias expansion: nine aliases a level, eight levels deep, is a 482-byte file whose row held about 398M characters, and with merge keys (`<<: [*a, *a]`) PyYAML copied the pairs as it built them, so loading alone took seconds per 60 bytes. The `markdown` backend now counts the frontmatter with every alias written out before building it, and drops one that comes to more than ten times its own length or 100,000 characters, whichever is larger, with the warning `Frontmatter YAML aliases expand past the size limit (10 times the frontmatter, or 100,000 characters) and are dropped`; the body is kept, as for invalid YAML. The `html` backend with `include_structure` flattens a nested table into every table around it, so 800 nested tables (about 30 KB) did not finish in 25 s; a document whose tables nest more than 16 deep, or whose table cells come to more than ten times its HTML or 1,000,000 characters, now fails on its own with `HtmlStructureLimitError`, naming the limit and nothing from the document. See "Frontmatter value types" and the `include_structure` notes in `docs/reference.md`. **Behaviour change:** a document past either limit, extracted before, is now dropped or failed; a frontmatter bomb under a key a `frontmatter_fields` projection leaves out is refused too. No artifact schema moves. The `markdown` and `html` backends' implementation digests move, but no row within the limits changes: run `stel plan` and `stel adopt --select <model>` for those models rather than reprocessing.

- The FastMCP Gateway entrypoint refuses a browser sign-in, as `stel mcp serve` does (#1023, ALE-1069, theme ALE-1058). `stel mcp serve` marked its process as one where nobody can complete an interactive sign-in, such as Snowflake `method: externalbrowser`, but `stel.mcp_server.gateway.create_server` did not, so a gateway-hosted server configured that way would have tried to open a browser on the host. Latent only because the Snowflake adapter opens no connection yet. The refusal now lives in the serving code both entrypoints go through, before the service is built, and the Snowflake error names both. No artifact schema or backend fingerprint moves.

- `stel ui`'s live run page reads only what a run appended since the last poll (#1021, ALE-1068, theme ALE-1058). Every two-second poll reread and refolded the whole event file: an 82 MB file took 13 s and 183 MB of memory a request. The server now keeps its place in the newest file and reads on from there, starting again when a newer file appears or the file is truncated or rewritten in place, and holds at most 1 MiB of one line: a longer line is dropped and counted unreadable. Two malformed inputs that escaped the error boundary now answer an error page: an event whose `duration_seconds` is an integer too large for a float (`10**400`), which raised `OverflowError` and closed the connection with no reply, is shown with no time; and a `manifest.json` with no `project` object, which raised `jinja2.UndefinedError`, is refused as malformed, by `stel docs generate` too. Any other exception a request raises answers a 500 whose reply and log name only its type. No artifact schema or backend fingerprint moves.

- A personal project can name its group's stel MCP server, and `list_context_models` lists both catalogs (#1016, ALE-1149, theme ALE-1142). A target's new `mcp-upstream` block (`url`, `token_env`, `timeout_seconds`) is validated when the profile loads. `stel mcp serve` over stdio then calls that server as an MCP client with your own token, lists your models first and the group's after them, labels each with `scope`, and reports in `scopes` whether each side answered; with the group unreachable you still get your own catalog and the reason the rest is missing. A network transport and the FastMCP Gateway entrypoint refuse such a target, and a `timeout_seconds` not below `--timeout-seconds` is refused at startup. The client follows no redirect, ignores proxy variables, makes one attempt, stops reading an oversized reply, and lets no token, reply body or native error text into a message or a log. Search over both sides is the entry above (#1020). `scope` and `scopes` are additive and defaulted within `mcp_context/v2`: without the block they are null and empty and nothing else in a response changes. See "One server that reads the group too" in `docs/mcp.md`. No other artifact schema or backend fingerprint moves.

- Converted agent transcripts record every stel call that returned context, and which scope each id came from (#1017, ALE-1168, theme ALE-1142). An exchange gains `context_reads`: its `get_document`, `get_context_lineage` and `get_entity_neighbors` calls, with the ids asked for (`get_document` only) and returned and the MCP error code, never the body. Each id in `context_calls` and `context_reads` has a scope, `personal`, `group` or `unknown`, taken from the response's own label (ADR-0082); an id from a server that sends no label is `unknown` rather than guessed. `ids_status` marks a call whose ids could not all be recorded: a refused id, a truncated or unreadable result, or no result at all. Candidate retrieval judgments and correction inputs read only `context_calls` and do not change. Both converters, Claude Code and Codex. The landing schema moves to `transcript/v1.2`, additively: `v1` and `v1.1` documents still validate, with the new fields null. **Re-land after upgrading:** run `stel transcripts sync` (or `convert` on each file) to record these for past sessions, then run the transcript models. Every landing document is rewritten, so those models reprocess every session once. A session whose source transcript has since been deleted keeps its older document. No backend fingerprint moves.

- The docs' last mixed pages are sorted (#1012, ALE-1180, theme ALE-1124). "Derive fields before warehouse publication" and "LLM credentials" leave the security model for pages of their own, under How-to guides and Reference → Profiles; the Roadmap page states the scope new work stays inside and where it is tracked, instead of pointing at a GitHub label nobody uses since the backlog moved to Linear; and the search-index and serving-readiness pages no longer skip a heading level, so their tables of contents list every subsection.
- A markdown file with a frontmatter key that is not a string (`2026: x`, `1.5: x`, `true: x`, `~: x`) no longer fails the whole run (#1006, ALE-1170, theme ALE-1058). With no `frontmatter_fields` projection the key reached row building, outside the per-document error boundary, and every model in the run failed with `AttributeError: 'int' object has no attribute 'casefold'`. The `markdown` backend now drops each top-level key that is not a string, with the warning `Frontmatter key is not a string (an unquoted number, boolean or null) and is dropped; quote it to keep it`, and keeps the document's other fields and body; quote the key to keep it as a column. It is dropped rather than turned into text so that `1` and `"1"` never share one column; see "Frontmatter value types" in `docs/reference.md`. A projected model is unaffected. No artifact schema moves. The `markdown` backend's implementation digest moves, but no row it published before changes: run `stel plan` and `stel adopt --select <model>` for markdown models rather than reprocessing.

- A bare word in a credential path field is a path (#1003, ALE-1070, theme ALE-1058). The Snowflake profile's `private_key_path` and `token_file_path`, and BigQuery's `keyfile`, read a value with no separator or extension, such as `private_key_path: rsa_key`, as the name of an environment variable: the run failed on a missing variable or, if one of that name was set, silently used its value. Such a value is now the file of that name, resolved against the project directory; an environment reference is only an exact `{{ env_var('NAME') }}`, as for every other profile credential. **Behaviour change:** a profile that relied on the bare-name reading must write `"{{ env_var('NAME') }}"`. No artifact schema or backend fingerprint moves.

- A MotherDuck connection that fails stops the command with a stel error, `code=motherduck_connect_failed`, in place of DuckDB's raw traceback (#1005, ALE-1171, theme ALE-1058). Both connect calls, with a profile `token` and without one, now go through one boundary that keeps only the native exception's class: DuckDB's message, which can carry the database name, account detail or authentication text, no longer reaches the terminal or the exception chain. The message says what to check (the token, the database in `path`, the network) and does not reuse the local-file wording. No artifact schema or backend fingerprint moves.

- `redact_pii` with its spaCy model missing raises `PIIError` naming `python -m spacy download <model>` instead of installing the model (#1004, ALE-1067, theme ALE-1058). Presidio's spaCy engine downloads an absent model itself, running `pip install` into the active environment in the middle of `stel run`: an unpinned, unreviewed install that also fails offline. stel now checks that the model is an installed package (or a model directory, as Presidio accepts) before it builds the engine. **Behaviour change:** a run that used to install `en_core_web_sm` on first use now stops; install the model once. No artifact schema or backend fingerprint moves.

- The grant cache TTL is refused at startup unless it is a number of seconds from 1 to 3600, by `stel mcp serve --grant-ttl-seconds` and the gateway's `STEL_MCP_GRANT_TTL_SECONDS` alike (#1002, ALE-1063, theme ALE-1058). The gateway read the variable with a bare `float()`: `inf` kept a revoked grant applying until the process restarted, `nan` meant no cached entry ever expired, so the cache grew without bound, and `0` silently became the 60-second default where the flag refused it. The flag let `inf` and `nan` through as well. Both now go through one rule and give the same message, naming the flag or the variable. **Behaviour change:** a TTL above 3600 seconds, accepted before, is now refused. No artifact schema or backend fingerprint moves.

- Extraction infers an undeclared column's type from every document in a batch, not the first 100 (#997, ALE-1156, theme ALE-1142). With more than 100 documents in one batch, a field empty in the first 100 and filled in later failed the run with a polars `ComputeError`, as did text after 100 numbers; a float after 100 integers was stored without its fraction, and a key that first appeared after document 100 was dropped when nothing was projected. This covers every extraction backend, and the rows an `llm:` model publishes, where a declared `float` could lose its fraction the same way and late text failed the window after its provider calls. **Output change:** such a column now appears or widens when its documents are next processed, so an incremental model under the default `on_schema_change: fail` names it and stops; run `--full-refresh`. No artifact schema or `code_version` moves, so rows already published with a lost fraction or key are corrected only by a reprocess.
- A markdown file with an unquoted date in its frontmatter (`published_at: 2026-12-01`) builds whatever the other files hold (#997, ALE-1156, theme ALE-1142). PyYAML reads it as a date, and a field that was a date in one document and text, a quoted date or a timestamp in another failed the run with a polars `ComputeError`; so did timestamps with and without an offset, and a date used as a mapping key. The `markdown` backend now writes frontmatter dates and timestamps as ISO 8601 text, at any depth, keeping an offset as written; see "Frontmatter value types" in `docs/reference.md`. **Output change:** an undeclared field that held only unquoted dates or timestamps was a `DATE` or `TIMESTAMP` column and is now text. On an incremental model the default `on_schema_change: fail` refuses the change before any write: run `--full-refresh`, or declare the field's `data_type` (`date` or `timestamp`) to keep the typed column. A field declared `string` or `json` that holds unquoted timestamps changes its text (`2026-12-01T10:00:00+02:00`, was `2026-12-01 08:00:00.000000+00:00`), and a field declared `date` now refuses an unquoted timestamp, as it did a quoted one, instead of dropping its time. No artifact schema moves. The `markdown` backend's implementation digest moves: for a model whose frontmatter has unquoted dates or timestamps, reprocess rather than adopt, whatever the #968 and #970 entries below say; for any other markdown model `stel adopt --select <model>` is safe.
- A DuckDB warehouse file that another process has open is refused with an error that says what to do, instead of a traceback carrying DuckDB's own message (#996, ALE-1155, theme ALE-1142). `stel run`, `stel build` and every other command that opens the warehouse exit 1 with `code=duckdb_warehouse_locked` and tell you to stop the process that has the file open, such as `stel mcp serve`; a file that cannot be opened for another reason is `code=duckdb_connect_failed`. The DuckDB retrieval store makes the same distinction, where it used to call every failed open a lock, and `stel search` reports a store it cannot open as an error rather than a traceback. `stel test`, `plan`, `eval` and `ls --orphans` now report any warehouse error this way rather than as a traceback. The reference said serving never blocks a run on DuckDB. That is true of a LanceDB store, which is a separate directory, and false of a DuckDB-native index in the warehouse file, which the server holds from its first search until it exits. The server's behavior does not change. No artifact schema or backend fingerprint moves.
- Agent transcript conversion drops shell, slash-command and task output, and compaction summaries (#972, ALE-1061, theme ALE-1058). The reduction contract drops tool result bodies, but Claude Code writes some output as an ordinary user turn, and that landed as a prompt: `!` shell commands and their output (`<bash-input>`, `<bash-stdout>`, `<bash-stderr>`), slash-command output (`<local-command-stdout>`, `<local-command-stderr>`), background task and subagent completions (`<task-notification>`), and records flagged `isCompactSummary`. Each is now dropped; words typed around a wrapper are kept. A `search_context` call's `context_id`s and `chunk_id`s are kept only when they are 32 lowercase hex characters, and an `error_code` outside stel's MCP codes lands as `unknown`; a call whose rows were all refused is no longer counted as a zero result. **Re-land after upgrading:** run `stel transcripts sync` (or `convert` on each file) so earlier landing documents are rewritten, then run the transcript models, which reprocess only the changed documents. A landing file whose source transcript Claude Code has since deleted is not rewritten: delete it by hand if it may hold such output. No artifact schema moves.

- A document that makes its parser fail no longer has its content copied into `run_results.json` or the CLI's output (#968, ALE-1062, theme ALE-1058). pypdf's errors quote the bytes they stop at, PyYAML's quote the frontmatter line (and an undefined alias or unknown tag by name), and both reached a model's errors or warnings verbatim; pypdf also logged what it repaired, such as a font encoding by the name the document gave it, and with no handler configured Python printed that on stderr. A PDF pypdf cannot read now fails with `UnreadablePdfError: pypdf could not parse the PDF (<pypdf exception type>)`, a page that fails warns `page N: extraction failed (<type>)`, invalid frontmatter warns `Invalid frontmatter YAML (<type>) at line L, column C` (counted in the file, fence included), and pypdf's log records are discarded. The native exception stays on `__cause__` for `--diagnostics-file`. **Library API:** `PdfBackend.extract` raises `UnreadablePdfError` (in `stel.backends.pdf_backend`) where it raised pypdf's own errors. No artifact schema moves. The `markdown` and `pdf` backends' implementation digests move, but the rows they extract do not: after upgrading, run `stel plan` and `stel adopt --select <model>` for those models rather than reprocessing.

- One malformed email or markdown file no longer fails the whole run (#970, ALE-1066, theme ALE-1058). Both faults got past the per-document error boundary and surfaced while the run built its rows, so every model in the run failed: an email header carrying a raw 8-bit byte came back from the stdlib as an `email.header.Header`, which polars refused (`ComputeError`), and frontmatter whose alias contains itself (`tags: &t [*t]`) built a cyclic list that `json.dumps` refused (`ValueError: Circular reference detected`). Email headers (`from`, `to`, `cc`, `subject`, `date`, `message_id` and the `headers` map) are now text, with an undecodable byte as U+FFFD; cyclic frontmatter is dropped with the warning `Frontmatter YAML is cyclic: an alias refers to a value that contains it`, as invalid YAML already was, and the body is kept. A value shared through several aliases without a cycle is unaffected. No artifact schema moves. The `email` and `markdown` backends' implementation digests move, but no row they published before changes: after upgrading, run `stel plan` and `stel adopt --select <model>` for those models rather than reprocessing.

- `stel transcripts convert` and `sync` refuse a transcript whose session id is not a plain identifier (#966, ALE-1060, theme ALE-1058). The id is read from inside the transcript and names the landing file, so `"sessionId": "x/../../victim"` wrote, and could overwrite, a `.json` outside `--out`. An id must now be letters, digits, `-` and `_`, at most 128 characters; both harnesses write UUIDs, so real sessions are unaffected. `convert` exits non-zero with an error naming the file, never the id; `sync` skips the file, lists it on stderr and converts the rest. The `transcript/v1` contract's `session_id` carries the same pattern. **Library API:** `sync_transcripts` returns a `SyncResult` (`written`, `rejected`) instead of a list of paths, and `convert_file` raises `InvalidSessionIdError`. No landing schema version moves.
- The docs have a second tutorial, [From documents to agent context](docs/tutorials/documents-to-agent-context.md) (#995, ALE-1158, theme ALE-1124). It starts from the first tutorial's project, splits the pages into chunks, projects them into `agent_context/v1` with the two `project_document_*_row` helpers, embeds them offline, publishes a governed LanceDB index, shows `stel search` refusing a governed index, and serves it to an agent with `stel mcp serve`. A test follows both tutorials, then starts the real stdio server from the client configuration the page shows and checks the hit it shows and the empty result for another tenant. The tutorials' shared step runner moved to `tests/support_tutorials.py`. It sits under Get started, and the README links it. No code, artifact schema or backend fingerprint moves.
- The docs have a tutorial, [Your first pipeline](docs/tutorials/first-pipeline.md) (#993, ALE-1157, theme ALE-1124): a folder of markdown files becomes a tested table, with frontmatter fields, a SQL model on top, a schema-change rebuild and an incremental re-run. A test runs every step it shows and pins what it says each step prints. The README Quickstart links to it, and the reference's "You have a folder of files" section, which it replaces, is now just Optional dependencies; its personal-context-store subsection is a section of its own, under Get started. Three reference sections that repeated a longer page are gone: Memory and corpus size (it still said `llm:` was unbounded, which #424 fixed) in favour of `architecture/bounded-memory.md`, Classic text and document ML in favour of `classic-ml.md`, and most of the SaaS context subsection in favour of `saas-context.md`. `docs/mcp.md` is the how-to for serving over MCP; its protocol, limits, result-shape and freshness sections moved to `docs/mcp-reference.md`.
- `stel init <name> --template personal` scaffolds a personal context store: a search index over your own notes, in one local DuckDB file, that you serve to your own agent (#988, ALE-1145, theme ALE-1142). It reads every markdown file under `notes/` (two samples ship with it; a note needs no frontmatter or headings), chunks by heading, and publishes a vector and full-text index, `notes_search`, into `target/personal.duckdb`. `stel run` then `stel search` works with no credentials: embeddings default to the offline `deterministic` provider, which sends nothing and costs nothing, so text search carries relevance until you switch providers, and the template's README says what a hosted provider is sent and how it bills. The profile has one local target and no shared warehouse. Rows are not public and belong to tenant `personal`, so `stel mcp serve` needs `STEL_MCP_TENANT_ID=personal`; the index has no per-row policy filter, so serve it over stdio only. No existing template, artifact schema or backend fingerprint moves.
- `docs/mcp.md` documents running a personal stel project beside a group's MCP server, as two servers on one client (#986, ALE-1144, theme ALE-1142). The recipe is a `--template demo` project on a local DuckDB file served over stdio, attached next to a group server on a network transport, with a one-machine trial. Its limits are stated: two result lists that nothing merges, the client chooses which server to ask, a question sent to the group server is recorded in its query log (principal and query fingerprint; the text only under `capture_query_text`), and a project that keeps its search index in the warehouse file cannot be rebuilt while its server has answered a search. A test runs every `stel` command and both client configurations in the section against real `stel mcp serve` processes. No code, artifact schema or backend fingerprint moves.
- The docs site gives twelve more reference topics a page of their own, filed by what a reader is doing (#984, ALE-1139, theme ALE-1124). Seven are how-to guides: guarding against source deletions, experimenting with variants, importing an ontology, streaming a large corpus, changing a published index, recovering a BigQuery writer claim, and upgrading a warehouse from before the rename. Five are reference pages: MotherDuck, BigQuery, Vertex AI embeddings, DuckDB-native search, and bounded warehouse snapshots. In `docs/reference.md` each is now a `## ` section; no heading text changed, so every existing link and anchor still works. The reference's opening and Roadmap no longer describe a "v0.2 preview" or link the old repository name. Staging now rewrites a link whose text wraps onto a second line.
- The docs site builds with Zensical, the successor to Material for MkDocs, in place of MkDocs 1.6 and Material, whose 1.x support ends in May 2027 (#980, ALE-1131, theme ALE-1124; ADR-0081). Zensical reads `mkdocs.yml` but runs no hooks, so `scripts/docs_site.py` is now a step before the build. It stages the README home page, the reference's pages and the rewritten links into a git-ignored `site-src/`. The `docs` dependency group pins `zensical==0.1.7` in place of `mkdocs` and `mkdocs-material`. The site's pages, nav, search and links are unchanged. No code, artifact schema or backend fingerprint moves.
- The docs site's menu is organized by what a reader is doing: Get started, How-to guides, Reference and Concepts, shown as tabs, then Decisions and Contributing (#978, ALE-1129, theme ALE-1124; ADR-0080 amendment). Each reference page is placed in the section it belongs to, and the docs build fails if a `## ` section of `docs/reference.md` has no menu entry. No page content moves. No code, artifact schema or backend fingerprint moves.
- The docs site serves the reference as one page per topic: each `## ` section of `docs/reference.md` is its own page under `reference/`, with its own search entries and title, and an overview at `reference/` lists them (#976, ALE-1126, theme ALE-1124; ADR-0080 amendment). The file stays one file; a build hook cuts it, and every link to `reference.md#anchor` reaches the page that holds the heading. A stray empty heading in the reference is removed. No code, artifact schema or backend fingerprint moves.
- stel has a docs site, https://c00ldudenoonan.github.io/constellations/ (#974, ALE-1125, theme ALE-1124; ADR-0080). `docs/` and the README are built with MkDocs Material, with search, a sitemap and dark mode. The Markdown is unchanged: a build hook serves the README as the home page and sends links that leave `docs/` to GitHub. A docs workflow builds every docs PR in strict mode, so a broken link fails review, and deploys from `master` to GitHub Pages. The PyPI page now carries project URLs (Homepage, Documentation, Source, Changelog, Issues), keywords and classifiers. The toolchain is a `docs` dependency group outside the base install and outside `uv sync --dev`. No code, artifact schema or backend fingerprint moves.

- `stel ui --sentences` turns on "Show me a sentence" for star maps (#958, ALE-1011, theme ALE-54; ADR-0079). Off by default, because it builds the governed `ContextService` (reads the warehouse or index, fails at startup on a credential error) and writes a query-log row per click; without the flag the endpoint does not exist. With it, a map's viewer asks `/star_map/<name>/_stel/source`, so a request names its map by the page it came from and each map is answered through its own bundle and context model. Every ADR-0031 check holds: loopback only, `Host`/`Origin`, `Sec-Fetch-Site: same-origin` on the lookup, no CORS, a concept id off the map is a 404. A map whose model the project does not serve shows no button. **Re-export needed:** maps written before this change ask the old root paths and show no button in `stel ui` (`concept-cloud --serve` is unaffected). `ui_server` and `serve_ui` take a required `sentences`. No artifact schema moves.

- `redact_pii` redacts the whole of every detected span when detections overlap (#964, ALE-1059, theme ALE-1058). It kept only the higher-scoring span of an overlapping pair and dropped the other, so characters only the dropped span covered stayed in the output: a URL with a person's name inside it came out as `https://example.com/profile/[PERSON]-home-address`. Overlapping spans now collapse to one marker covering their union, labelled with the highest-scoring member's type and score; spans that only touch stay separate. **Re-run** `redact_pii` models over data redacted before this release: their output may hold such fragments. The `entities_field` JSON can now report a wider `start`/`end` for a merged span. No artifact schema moves.

- A run that publishes a search index now says when its golden set has not been run (#960, ALE-1074, theme ALE-48). `stel run` and `stel build` activate the index they publish without consulting `retrieval_tests`; for a search model that declares one, a publish that inserted, updated or deleted rows now adds a warning under its row and in `run_results.json`: the index is serving, `stel eval --select <model>` scores it. An unchanged rerun and a model with no `retrieval_tests` stay silent; the line names the model only, never a test, golden set, prompt or credential, and changes no exit code. Advisory only: the activation gate (an opt-in way to keep the previous generation serving until the golden set passes) is deferred and would need an ADR first. No artifact schema moves; the warning is an additional key in the existing `warnings` map.

- `stel eval --against PATH [--tolerance FALL]` compares a run with a recorded `retrieval_eval.json` (#957, ALE-1072, theme ALE-48). Thresholds are absolute floors, so a chunk-size, embedding or index change that took recall@10 from 0.94 to 0.81 still passed. `--against` reports per test and metric@k the delta, the paired-bootstrap interval and the queries that moved (the `--compare` code, not a second implementation), and `--tolerance` makes the run exit 1 when a metric falls by more than that amount; without it the comparison only reports. It is refused, writing nothing, when the golden-set hash, the `query_id` sets, the granularity or the cutoffs differ. `retrieval_eval.json` is schema version 3: an `against` block appears only on a run made with the flag.

- Star map nodes render as smooth, side-lit balls rather than faceted blobs (ALE-1010, theme ALE-54): a 32-segment mesh and a key light from the upper left in place of the library's overhead light.
- The star map has a deeper sky (ALE-1010, theme ALE-54): richer nebula tints, a vignette, and a three-layer drifting starfield drawn in 2D. The vendored 3d-force-graph build does not expose THREE, so the existing 3D starfield, glow and fog never ran; the 3D path now also draws its stars unfogged and tinted.
- The star map's search box suggests matching concepts as you type (ALE-1010, theme ALE-54): a ranked list (prefix, then word start, then substring; busier concepts first) with arrow keys and Enter. Typing no longer flies the camera to the first hit on every keystroke; picking a row selects it. Maps exported before this change need `stel concept-cloud` re-run to get it.
- `stel ui` shows star maps without re-exporting them (#955, ALE-1010, theme ALE-54; ADR-0076). Inside a project, `stel concept-cloud` with no `-o` now writes to `target/star_map/`, with the bundle beside the HTML (`concept_cloud.html` and `.json`; `demo`/`placeholder` for the built-ins). `stel ui` lists those maps at `/star_map.html`, serves each as written, and serves its bundle at `/api/star_maps/<name>`, running no export and opening no warehouse. A map is refused when it or the directory is a link, or when its bundle does not validate against this build's `schema_version` (8); a map written elsewhere with `-o` gets no bundle and is not listed. The map page carries a `Content-Security-Policy` that blocks every other origin. `stel clean` removes the maps (identified by their bundle) and leaves other files there. **Behaviour change:** the default output moved from `./concept_cloud.html` to `target/star_map/`; pass `-o concept_cloud.html` to keep it, and re-run `concept-cloud` to see an existing map in the UI. Without a project the file still goes to the current directory. No artifact schema or backend fingerprint moves.
- `stel plan` reports `rebuild` for a model whose published state outlives its table (constellations#952, ALE-1039, theme ALE-854). A dropped table, or one moved with `relation_datasets` / `relation_schemas`, was planned as `unchanged` although the run rebuilds it, so the reprocess and cost guards never saw the spend. Those rows now count: an `embed:` or `llm:` model under `on_code_change: fail` refuses the run until `--accept-reprocess`, including an embed model under `--reprocess-all`, which has no vectors to read back. `plan.json` is schema version 5 (new status and `counts.rebuild`).

- `stel ui` has a live run page, `/live.html`, that follows a `stel run` or `stel build` started in another terminal (#951, ALE-1009, theme ALE-54; ADR-0076). It reads the newest `target/runs/` event file and refetches itself every two seconds: model status, elapsed time, progress, and for a run with no `run_finished` whether the writing process is alive or gone on this host (display only, ADR-0019), so a crashed run reads differently from a slow one. `/api/live` is the same data as JSON, same-origin only. The script is vendored; event text is type-checked and escaped, and a linked `runs/` or event file is not followed. It opens no warehouse, so it works while a DuckDB run holds the file. No artifact schema moves.

- The base install is pinned (#945, ALE-625; ADR-0077). `uv pip install stel` resolves 15 distributions on Python 3.12: `click`, `pydantic`, `pyyaml`, `duckdb`, `polars`, `pyarrow`, `jinja2` (and `tzdata` on Windows) with their transitive packages. A test now fails if a base dependency is added, or declared only as a floor for a package stel does not import, and ADR-0077 records that a first-party replacement is never used for a security-sensitive parser or verifier. **No upgrade action:** every earlier move (`anthropic`, `cryptography`) shipped with its own extra; install `stel[anthropic]` for the Claude backend. No code, artifact schema or backend fingerprint moves.

- `stel plan` and the DuckDB adapter no longer import polars and pyarrow at module level (#947, ALE-1034, theme ALE-789). Resolving the active DuckDB warehouse imported `adapters/duckdb.py`, which loaded polars, pyarrow and numpy for method bodies that only run when a frame is built; `plan.py` and `pending.py` did the same (the latter through the chunk and embed runners). Each now imports the library where it builds a frame, `adapters/pending.py` imports only the adapter in use (a BigQuery plan no longer loads the DuckDB adapter, or the reverse), and `stel.adapters.duckdb`, `stel.plan` and `stel.pending` are pinned frame-library-free in `tests/test_cli_import_budget.py`. A project whose own Python transforms or a LanceDB store import polars or pyarrow still pays for them, since `compile` and `plan` execute transforms to check their contract. `import lancedb` stays a recorded upstream constraint (lancedb/lancedb#5567, ALE-792). No artifact schema moves; the `llm` extraction backend's implementation digest may move because adapter source changed, but its output does not.

- A target can write a model, the run log or the MCP query log to a dataset or schema other than its own (#941, ALE-1038, theme ALE-50; ADR-0078): `warehouse.relation_datasets` (BigQuery) / `relation_schemas`, a map from relation name to dataset, on DuckDB, MotherDuck and BigQuery. `ref()`, incremental state, tests, logs and serving follow, as do staging, `--store-failures` and `<model>__<suffix>` tables; stel's state tables stay with the target. stel never creates a placed BigQuery dataset, and an unknown name, a search model or Snowflake is refused at profile resolution. Moving a model moves no data: it is rebuilt where it now belongs unless the table is copied first. `emit-dbt-sources` output gains a second source per placed schema. **Also fixed:** an incremental extraction model whose table had been dropped skipped every document and published nothing; it now rebuilds, as the other incremental kinds already did (#859). Not run against live BigQuery. No artifact schema moves. The `llm` extraction backend's implementation digest moves because `adapters/base.py` changed, but its output does not: after upgrading, run `stel plan` and `stel adopt --select <model>` for `llm` models rather than reprocessing.

- `stel ui` serves a read-only operator view of `target/` on loopback (#943, ALE-1008, theme ALE-54; ADR-0076). Pages for the project, models and lineage (the docs templates), the last run, the plan and the pending report, plus a JSON endpoint per artifact (same-origin only), through the hardened `stel.loopback` core. Pages poll `/api/status` and reload when an artifact changes; the script is vendored, no CDN, no new dependency or extra. It opens no warehouse connection, starts no run and has no run button. `docs.py`'s artifact readers are now public (`read_manifest`, `read_run_results`, `read_json`); no artifact schema moves.

## v0.34.0 - 2026-12-15

- `type: snowflake` is registered, and not yet usable (ALE-992, theme ALE-50; history #187; ADR-0075). First of the Snowflake adapter leaves: a strict `SnowflakeWarehouseConfig` (key pair, programmatic access token, OAuth token, and `externalbrowser` for an interactive terminal only; password and MFA are refused by name; secret fields take only an exact `{{ env_var('NAME') }}` reference and never reach a repr, dump, log or error), a lazy `snowflake-connector-python` import behind a new `stel[snowflake]` extra with the `cryptography` and `certifi` floors, connector construction whose failures carry the exception class name and no driver text, a `QUERY_TAG` of `stel:run=<id>`, and an empty capability set, so the compiler refuses every model that targets it and no connection is opened. `stel mcp serve` now marks the process as unable to complete a browser sign-in. The `snowflake` extra resolves `protobuf` to 6.33.6 in `uv.lock` (the connector requires it; was 7.35.1). `tests/test_profile.py` used `type: snowflake` as its unknown-type example and now uses `redshift`. No artifact schema moves. The `llm` extraction backend's implementation digest moves because `adapters/registry.py` gained a row, but its output does not: after upgrading, run `stel plan` and `stel adopt --select <model>` for `llm` models rather than reprocessing.

- `stel run`, `stel build` and each `run --watch` re-run write a versioned run-event file, `target/runs/<started_at>-<invocation_id>.jsonl`, while they go (constellations#936, ALE-1007, theme ALE-54; ADR-0076). A second `ProgressReporter` fanned out beside the terminal one writes `run_started` (with `pid` and `host`, for a display-only liveness check per ADR-0019), `source_discovered`, a new `model_started`, `model_progress` (at most one per model per second), `model_finished`, `model_skipped` and `run_finished`, at the default, `-v` and `--json` levels, `schema_version: 1`. It carries names, kinds, counts, durations and statuses only: never `detail()` text, publication messages, error message text, credentials or document content. The invocation id is now created at run start and shared by that file, the warehouse run log (previously minted when its rows were written) and `run_results.json`, which gains `metadata.invocation_id` (an additive key; `null` when a library caller supplies none). The newest 20 files are kept and `stel clean` removes them (and `runs/` when nothing else is in it). The default stderr ledger is unchanged. `run_project` and `build_project` take an optional `invocation_id`. The `llm` extraction backend's implementation digest moves because `progress.py` changed, but its output does not (`intended_changes` entry in the release identity baseline): after upgrading, run `stel plan` and `stel adopt --select <model>` for `llm` models rather than reprocessing.

- `stel docs serve` runs on the same hardened loopback core as `stel concept-cloud --serve` (#937, ALE-1006, theme ALE-54; ADR-0076, now accepted). It was a bare `SimpleHTTPRequestHandler`: a request with `Host: evil.example` got the site (DNS rebinding could read the warehouse path and the last run's errors), a subdirectory URL got a listing, and a link inside `target/docs` was followed. It now refuses a foreign `Host` or cross-origin `Origin` (403), answers 404 to a directory URL, a path that climbs out of `target/docs` and any file reached through a symlink or Windows junction, sends `no-store`, `nosniff` and no CORS header, and refuses to start when `target/docs` is a link or resolves outside the project. **Behaviour change:** directory listings are gone, and `/` serves `index.html`. The server core moved from `concept_cloud/serve.py` to `stel/loopback.py` (the concept-cloud server behaves as before); the bind address is `127.0.0.1` and still not configurable, and on Windows the socket no longer sets `SO_REUSEADDR`, which would let a second process share a port. No new dependency; no artifact schema or backend fingerprint moves.

## v0.33.0 - 2026-12-07

- BigQuery compares the column types of a DataFrame batch with the target's before it writes (#921, ALE-916, theme ALE-854). #845 refused a type change under `on_schema_change: fail` on the SQL incremental path only; `materialize_incremental` and `replace_children` compared names alone and left the type to the staging load and MERGE, which coerces an integer into a float column silently and fails the other pairs after the staging load, with BigQuery's own error. They now derive the batch's type from its polars dtype, compare it with `bigquery_types_compatible`, and refuse a drift before any load or query, and the incremental key (or child key) changing type is refused under every policy, as on DuckDB. A scalar batch column into a `STRING` column is refused on BigQuery (DuckDB stores it as text), nested and repeated columns, all-null columns and dtypes with no BigQuery type are not compared (`docs/reference.md`). A credential-gated live test (`STEL_BQ_TEST_PROJECT`) covers it and has not been run. No backend fingerprint or artifact schema moves.

- Search filters mean the same on DuckDB and LanceDB (constellations#922, ALE-872, theme ALE-854). LanceDB ordered floats by IEEE total order, so a stored `-0.0` (what `round(-0.001, 2)` yields) dropped out of `score ge 0` and into `score lt 0`; `-0.0` is now `0.0` on both the filter value and the stored column. An empty string and INT64_MIN were unmatchable on LanceDB; a NUL in a string failed on DuckDB; an integer past 64 bits failed on LanceDB: the search layer and `RetrievalPredicate` now match the first two and refuse the last two with one message on every store. A 400-digit integer for a `float` attribute raised `OverflowError` (MCP answered `internal`); it is now the invalid-value refusal. The LanceDB compiler quotes field names, so an attribute named `null`, `true`, `exists` or `current_date` filters its own column. A LanceDB float filter now compiles to `(field + 0.0)`, which cannot use a scalar index on that column. No backend fingerprint or artifact schema moves. ADR-0073.

- On Windows, a directory junction is now treated as a link at the remaining `is_symlink()` guards (#924, ALE-918, theme ALE-854). #852 fixed source discovery, fetch and the watcher; the audit of the rest found the sites that walk or write through a directory exposed: `stel clean` (a junctioned target-path component, or a junctioned `manifests/` directory, whose manifest-named files were unlinked through it, and `docs/`/`artifacts/`, which failed with a raw `OSError` from `shutil.rmtree`), prompt directories (`prompts/<name>` was listed and hashed, and a prompt path through one passed the component check when its target stayed in the project), graph export and `graph-load` shard trees and fan-out directories, the golden-set and `stel promote` output paths, ML artifact publication and removal, and the dbt `models/` tree `stel suggest` edits. All use `paths.is_link`, so the rule stays the name-surrogate reparse bit and OneDrive placeholders stay readable. Single-file guards (cache files, profile, the loader's file check, manifest and contract reads) are unchanged: a junction is a directory and already fails their regular-file test. `config/loader.py` is unchanged too, since it cannot import `paths` (a cycle) and its `resolve()` containment check already refuses a junction that escapes the root. No backend fingerprint or artifact schema moves.

- DuckDB publication is all-or-nothing in three more places (constellations#923, ALE-866, theme ALE-854; audit PUB-05, PUB-06, PUB-07). An extraction publish committed rows and state in two transactions, so a crash between them left rows that source-deletion reconciliation, which reads state only, could never delete; on an adapter that declares transactions it now commits both in one (`materialize_incremental_with_state`), and a warehouse error advancing or deleting extraction state fails the model instead of aborting `stel build`. A SQL incremental model's `append_new_columns` `ALTER TABLE` now runs inside the publish transaction, so a failed merge no longer leaves the new column behind. `SerializedAdapter` now holds its lock to open and close a `state_page_reader` and for an explicit `snapshot.validate_unchanged()`, which opened cursors on the shared connection without it. No artifact schema moves; the llm backend's source fingerprint (`extraction.backend_implementation`) moves because it covers `adapters/base.py`, with an `intended_changes` entry in the release identity baseline, so after upgrading run `stel plan` and `stel adopt --select <model>` for llm models rather than reprocessing.

- MotherDuck is documented as single-writer, and `stel writer-claim` says so on an `md:` target (constellations#920, ALE-949, theme ALE-854). `writer_claim()` is a no-op on the DuckDB adapter, which a file-backed database covers with its file lock but an `md:` database does not, so nothing keeps two overlapping `stel run`, `stel build` or `stel adopt` apart there (provider calls paid twice, run-level logic that assumes one writer unprotected). No claim is built (ADR-0074): `docs/reference.md` now states that concurrent writers are unsupported, `writer-claim` on an `md:` target names MotherDuck instead of only BigQuery, and the base docstring matches what each adapter does. **Known gap:** the outcome of two overlapping runs on live MotherDuck has not been recorded; #920 stays open for it. No artifact schema moves. The `llm` extraction backend's implementation digest moves because adapter base changed (a docstring), but its output does not: after upgrading, run `stel plan` and `stel adopt --select <model>` for `llm` models rather than reprocessing.

- A publish whose activation landed is no longer reported failed when another publisher claims straight after it (#919, ALE-870, theme ALE-854; audit COORD-05). `mark_ready` activates and releases the claim in one UPDATE and then reads the row back; a second claim between the two moved the fencing token, the read-back raised "reassigned before completion", and the run's failure path cleared the serving state of the generation that was live, so the next unchanged run rewrote the whole index. The activation now also records the fencing token of the claim that wrote it, in a new nullable ledger column `activated_by_token` (added to an existing ledger by the same `ALTER TABLE ADD COLUMN` path as earlier columns; NULL reads as "not mine"), and the read-back returns normally when the row names its own token (a timestamp cannot tell, since recovery carries the previous stamp forward and two activations can share a second). The failure path clears swapped state only while it still holds the claim. Only reachable on a warehouse with concurrent sessions (not across processes on a DuckDB file). No backend fingerprint or artifact schema moves.

- The MCP server runs on FastMCP, and deploys to the FastMCP Gateway (#916, ALE-960, theme ALE-57). `stel mcp serve` builds a `fastmcp.FastMCP` (`fastmcp-slim[server]` 4.x, added to the `mcp` extra; same `mcp>=2.3,<3` SDK underneath) instead of the SDK's own `MCPServer`, with the wire contract unchanged: the same tools, schemas (with their `$defs`), handshake (no `listChanged`), discovery metadata and refusals, pinned by `test_mcp_wire_compat.py`. A tool crash still reaches the client as the tool's name only. New: `stel.mcp_server.gateway:create_server`, a factory the gateway imports (`server.py:create_server` in a deploy repository), configured from `STEL_MCP_*` variables that mirror the flags and refusing to build without exactly one per-request identity source: stel's own JWT or introspection verification, or, opt-in with a grants relation required, the gateway's `horizon-user-email` (the weakest source; whether the gateway strips a client-sent copy is unverified). See `docs/mcp.md`, "Deploying to the FastMCP Gateway". A wide bind's `Host` check now also admits the literal address bound and answers `421 Misdirected Request`. No artifact schema moves.

## v0.32.0 - 2026-12-05

- A column that is all-null in the batch that creates a table is created as text, not INTEGER (#907, ALE-917). DuckDB typed it INTEGER, so the first batch with a real text value failed to convert and needed `--full-refresh` or `on_schema_change: ignore`; DuckDB and BigQuery now create it `VARCHAR`/`STRING` on a first incremental load, a full refresh, an append-only child table and a chunked full refresh. Only creation changes, and a later number, boolean, date or timestamp batch column loads into that text column as text on DuckDB (a non-key column; the key is still refused). On BigQuery a schema-update load types only the columns it creates. An all-null batch into an existing column of any type still loads. **Upgrade:** an existing table keeps the column type it was created with; run `--full-refresh` once to retype an all-null column. No backend fingerprint or artifact schema moves.

- `stel run --watch` re-runs for a file saved during its first run (#908, ALE-888). The watcher took its baseline snapshot after the first run returned, so an edit made while it was in flight was already in the baseline and never triggered a re-run, leaving the warehouse on the pre-edit text; the baseline is now taken before the first run starts. A rewrite that keeps both size and mtime (an mtime-preserving copy, or two same-length writes inside one clock tick) is still not detected, and `docs/reference.md` now says so. No backend fingerprint or artifact schema moves.

- Variant selection no longer picks a dominated variant when two feasible variants cost the same (#910, ALE-877). `compare_development` broke an equal-cost tie by name, so `chunked_extraction` (precision 0.81, 3,600 s) was selected over an equally cheap `whole_document` (precision 1.0, 60 s) and `selected` was not in the reported `frontier`; `recommend` could then return `adopt` for the worse variant. Equal cost now goes to higher precision, then higher recall, then shorter cold elapsed time, then the name (ADR-0068, `docs/reference.md`). No artifact schema moves.

- A code change in a `materialization: full` model is no longer lost when its descendants run in a later, separate selection (constellations#901, ALE-915, theme ALE-854). #846 compared a full model's code with the identity record it wrote on its last run, so running the changed full model alone moved the record, and a later `stel run --select` of only its embed or llm descendants found no ancestor selected and nothing stale in their own rows: the paid reprocess was not refused. Each model now records, after every clean run that is not `--new-only` (which skips published keys and so consumes nothing), the version each `materialization: full` ancestor last ran under as its parents last consumed it (a model further down a chain does not take the ancestor's latest version while a parent between them has not run), and `stel plan` and the guard compare it with the ancestor's latest record whatever the selection, reporting `cascade` with `caused_by` naming the ancestor until the descendant runs again (or `accept_reprocess` lets it). The record lives in `stel_code_identity` under a `consumed:<ancestor>` scope; no new table or artifact schema. **Known gap:** a descendant last run before this release has no record, so the first edit to a full ancestor after upgrading is not detected for it; both have to run once after upgrading (run the project once) before the comparison engages. The `llm` backend's implementation digest moves because adapter base changed, but its output does not: after upgrading, run `stel plan` and `stel adopt --select <model>` for llm models rather than reprocessing.

- A chunk model checks the `document_id` contract before it writes anything (#909, ALE-867). `make_chunk_id` needs 32 lowercase hex characters and raised a bare `ValueError` per row inside the publishing loop, so a non-hex id (a SQL model rewriting one to `doc-b`, say) escaped `run_project` after the earlier windows and their state were already published, with no model name. The pre-pass that rejects NULL, empty and duplicate ids now rejects these too, as a `RunError` naming the model.

- The run ledger and the `stel eval --compare` table no longer fuse columns (#900, ALE-891). A model that ran 1h 0m 10s or longer printed its duration straight after `rows` (`1,234 rows1h 0m 10s`); the duration now follows a separating space. `retrieval_tests: [{at: [1000]}]` made the compare label `precision@1000` fill its fixed 14-character column, so the row read `precision@10000.500`; the label column is now sized from the labels printed. A duration of 59.95 to 59.99 seconds printed `60.0s` and now prints `1m 0s`. Output text only, and no artifact schema moves. The `llm` extraction backend's implementation digest moves because its import closure includes `progress.py`, but its output does not: after upgrading, run `stel plan` and `stel adopt --select <model>` for `llm` models rather than reprocessing.

- BigQuery: a legacy domain-scoped project id (`example.com:proj`) reaches the Storage Read path intact (#899, ALE-892). The adapter split the `project.dataset.table` id on its first two dots, so the read session for an unfiltered projected read or a segmented snapshot named project `example`, dataset `com:proj` and a table that does not exist, and the read failed. The id is now split from the right, since a dataset or table name cannot hold a dot. No backend fingerprint moves.

- `find_duplicates` groups no longer depend on the order rows arrive in (#902, ALE-865). `near_duplicates` took each unseen row as a pivot and clustered its LSH neighbours, but candidacy is not transitive, so for a chain A near B, B near C, A not near C the rows `(A, B, C)` gave `[A, B]`, `(B, A, C)` gave `[A, B, C]` and `(C, A, B)` gave `[B, C]`; reordering or appending upstream rows changed `duplicate_group` for rows that had not changed. Clusters are now the connected components of the candidate pairs, a function of the set of rows, so a chain is one group. Cluster ids still count up in order of each cluster's first row. **Upgrade:** a `duplicate_group` over chained near-duplicates can merge groups that were split before. No backend fingerprint or artifact schema moves.

## v0.31.0 - 2026-12-04

- MCP robustness: the JWKS fetch bound holds with a cold or expired cache, a fractional `exp` no longer raises out of a verifier, an undecodable cursor is `invalid_request`, and a log row `submit` accepted is no longer lost at shutdown (#892, ALE-881). PyJWT fetches whenever its own key-set cache is empty or older than five minutes, and the verifier asked it for the cached keys before taking the bounded path, so with the issuer down 50 requests with invented key ids made 50 outbound fetches; the cache is now read without fetching and every fetch goes through the once-per-minute bound, a failing issuer included. RFC 7519 allows a fractional `exp`, which raised a Pydantic `ValidationError` out of both verifiers (and out of the introspection cache for up to a minute); `exp` is now floored to whole seconds, and an introspection answer whose `exp` is not a finite number is refused (a conservative call, flag for override: the alternative is to serve it with no expiry). A 4,000-character cursor of nested `[` raised `RecursionError` and was answered `internal`, `retryable: true`; any failure to decode a cursor is now `invalid_request`. `BufferedQueryLog.submit` enqueued after releasing the lock `close` takes, so a row could land behind the shutdown sentinel, neither written nor counted in `dropped_rows`; it now enqueues under the lock. No backend fingerprint moves.

- `stel run` skips the descendants of a model that stopped with errors, as `stel build` does (#893, ALE-863). A model that ends `budget_exceeded`, `cancelled` or with per-document extraction errors returns without raising, having published part of its corpus, and `run_project` ran every selected descendant anyway: with a run-scope `max_api_calls: 1` the descendant ran `ok` and published 1 of 3 rows, replacing its whole table under `materialization: full`; the docs and `execution/llm.py` already said descendants are skipped. Both the sequential and `--threads` paths now skip them, report `SKIPPED (upstream failed)`, leave them out of `run_results.json` and write a `skipped` run-log row. **Upgrade:** a `stel run` after a partially failed model no longer refreshes that model's descendants; fix or rerun the parent (raise the cap) and run again. No backend fingerprint or artifact schema moves.

- Data tests: a quantile stays inside the data's range, and `accepted_range` fails a NaN whichever bound is declared (#890, ALE-876). The quantile helper interpolated as `a*(1-f) + b*f`, which can land one ulp above a constant column (the p95 of fifteen 0.9s was 0.9000000000000001, so `column_stat` with `max: 0.9` failed); it now interpolates as `a + (b - a) * f`, which returns the constant exactly, in `column_stat`, the outlier rate and drift bin edges. `accepted_range` passed a NaN against a `min`-only range and failed it against any range with a `max` on DuckDB, and BigQuery compares NaN differently; a NaN is now a violation in every case, on both adapters (NULL is still skipped; use `not_null`). Upgrade: an `accepted_range` over a float column holding NaN that used to pass now fails; fix the NaN or filter it upstream. No backend fingerprint moves.

- Ontology import: a cyclic `owl:unionOf` list is a `ConfigError` naming the file, and a class expression with two `owl:unionOf` lists is refused (#891, ALE-890). rdflib raises a bare `ValueError` for a looping `rdf:rest` chain, which escaped `load_project` as a traceback (`stel graph` exited 1) instead of the `Ontology 'x.ttl': ...` error and exit 2 the rest of the import gives. A domain or range node carrying two `owl:unionOf` lists (valid RDF, ill-formed OWL) was read with `graph.value`, which returned whichever list the store yielded first, so the imported class changed with statement order and the other list was dropped silently; it is now refused. **Upgrade:** an ontology file with two `owl:unionOf` lists on one node now fails to load; merge them into one list. No backend fingerprint moves.

- A segmented search group in vector or text mode shows a member's second document (#883, ALE-873). ADR-0037 says a group fuses member rankings at document grain, but each member was queried with the caller's own `limit` and a vector or text ranking is chunk grain, so a member whose best chunks all sat in document A returned only A and its document B never reached the fusion: `limit: 3` gave `['A', 'C', 'A']` where the fused document rankings give `['A', 'C', 'B']`. A vector or text member is now asked again, four times wider, until it holds `limit` distinct documents or returns fewer rows than asked, as the retrieval evaluator does; hybrid already returns a document-interleaved list and is queried once. A group query over clustered chunks costs extra member queries. No backend fingerprint moves.

- MCP grants: an interval bound must be an ISO 8601 date or timestamp, and the recheck compares a row value in the attribute's declared type (#885, ALE-880). `5/10` was refused with "Swap them" and the swapped `10/5` was accepted, over-granting 11 to 20 and 100 by string order; non-ISO bounds are now refused with no swap advice, and an interval on an integer, float, boolean or array attribute is a configuration error. A `date`, `timestamp`, `integer`, `float` or `boolean` row value no longer fails the recheck for being a non-string, so a `date` interval or equality grant serves in-range rows. Upgrade: a stored interval grant with non-ISO bounds now fails when served; revoke and re-grant it with ISO bounds.

- The DuckDB content fingerprint sees swapped and even-count edits to a parent table (#882, ALE-858). `table_content_fingerprint` was `bit_xor(hash(t))`, and DuckDB's row hash mixes the last column in by plain XOR, so swapping last-column values between two rows, or moving an even number of rows between two shared values, left the fingerprint unchanged and the unchanged-parent skip (ADR-0015) wrongly skipped the child; `RENAME COLUMN` and `INTEGER -> BIGINT` were also invisible. Each row is now hashed as its rendered text, with a digest of column names and types folded in, so every column is bound together before rows are combined. ADR-0015 states what it does and does not detect. **Upgrade:** the fingerprint value changes, so the first run after upgrading finds every recorded sync watermark stale and does one real scan of each child's parent (not a reprocess of outputs; documents whose input is unchanged stay skipped through incremental state), after which the skip resumes. No backend fingerprint or artifact schema moves.

- `stel serving recover` keeps the mirror record and can no longer un-serve an index when interrupted (#884, ALE-875). It deleted the scope's ledger rows and inserted a rebuilt one as separate statements, and the rebuilt row carried only the activation pointers, so `mirror_generation`, `mirror_target` and `mirrored_epoch` landed NULL and `stel serving restore` then refused with "no record of this mirror holding the index" although the mirror holds the retained generation. A recovery stopped between the two statements left the scope with no row; the next one found no pointers, left the index `failed` and put the fence back at 1. Recovery now rewrites the surviving (highest-fence) row in one UPDATE, leaving the mirror columns alone, and only then drops duplicate rows, so every interruption point leaves a row that carries the pointers and a fence no lower than before, and running recovery again is safe. A scope with no row at all still gets a first row at fence 1. A recovery that finds the row changed under it raises `ServingBusyError` instead of overwriting. Not addressed: whether recovery is safe against a concurrent new publisher's first row (audit COORD-12, unverified). No backend fingerprint or ledger schema moves.

- Retrieval eval refuses a negative or non-finite grade, and `precision@k` divides by k (#876, ALE-874). `graded_relevance` was `float(v)` with no check, so `{"d_good": 1, "d_bad": -1}` gave NDCG@3 of 2.71 and let a 0.9 threshold pass beside a query that scored 0.0, a `NaN` grade wrote `NaN` into `retrieval_eval.json` (not valid JSON), and all-zero grades beside `relevant_ids` raised a bare `ValueError`. Each is now a `RetrievalEvalError` naming the golden set, row and field. `precision@k` divided by the number of results returned, so one relevant result out of one returned scored 1.0 at `precision@10`; it now divides by k (ADR-0072), so a variant that returns less no longer scores higher. **Upgrade:** a `precision_at_k` threshold, and `--compare` precision deltas, will read lower wherever fewer than k results come back, and a query with n relevant ids cannot exceed n/k; revisit such thresholds or gate on recall, hit rate or NDCG. No backend fingerprint or artifact schema moves.

- `stel graph-load` reads back every export `stel graph-export --format graphiti` writes (#875, ALE-889). The writer leaves U+0085, U+2028 and U+2029 raw inside JSON strings, and the reader split the shard on `str.splitlines()`, which breaks on all three, so an alias `canonical_id` (or any string field) containing one exported fine and then failed the load with `JSONDecodeError`, after earlier documents were already saved. The reader now splits on the newline only, so the bytes of an export and its fingerprints do not change and exports already written load. A record that cannot be read now fails with a `GraphLoadError` naming the document and how many were saved (loading is idempotent, rerun it), and `load_into_neo4j` no longer reports it as a connection problem. No backend fingerprint moves.

- Malformed configuration is a `ConfigError` or `ProfileError` naming the file, parses in bounded time, and names reject a trailing newline (#877, ALE-887). `version: 0x_`, `2024-02-30`, a Latin-1 byte, a UTF-16 file with a BOM (what PowerShell 5.1's `>` writes) and 2,000 nested flow sequences escaped `stel_project.yml`, source/model YAML and `profiles.yml` as a raw `ValueError`, `UnicodeDecodeError` or `RecursionError` traceback; each is now an error naming the file. The duplicate-key and position walks visited an aliased node once per path, so a 487-byte file of nested aliases took about a second and each extra line multiplied it by ten; they now visit each node once (a validation error under a second alias of the same node reports no line). Node names, prompt names/versions and `for_each` axis names are matched with `fullmatch`, so `"raw_docs\n"` is rejected. **Upgrade:** a name that ended in a newline now fails validation; a UTF-16 config must be re-saved as UTF-8. The `llm` extraction backend's implementation digest moves because its import closure includes these modules, but its output does not: after upgrading, run `stel plan` and `stel adopt --select <model>` for `llm` models rather than reprocessing.

- MCP: a scan-limit refusal no longer reveals that a hidden entity or document exists, and a `get_entity_neighbors` `term` is no longer logged verbatim with `capture_query_text` off (#874, ALE-879). `max_scan_rows` counted rows before they were authorized, so `get_entity_neighbors` for another tenant's hub entity (by `entity_id` or `term`) and `get_context_lineage` for another tenant's document returned `response_limit` once the hidden rows outnumbered the limit, against an empty answer or `not_found_or_denied` for ids that do not exist. The limit now counts only rows the caller may read (new `ContextRepository.read_admitted_rows`), so a hidden hub or document answers as unknown at any size; a readable one still reports `response_limit`. `get_entity_neighbors(term=...)` wrote the free text to the query log's `target_id`; `target_id` is now null for a term and the term is recorded as `query_fingerprint` (its text in `query_text` only under `capture_query_text`), as a search query is. **Upgrade:** a custom `ContextRepository` must implement `read_admitted_rows`; log readers that grouped neighbors calls by `target_id` for a term should use `query_fingerprint`.

## v0.30.0 - 2026-12-04

- SQL models are checked at preflight, so extra statements and unrenderable templates no longer surface mid-run (#866, ALE-884). The single-statement guard stripped comments with two regexes that ignored string literals, so `select 1 as a/*--*/;drop table t`, or a `'/*'` literal ahead of extra statements, passed it and DuckDB ran every statement; it also rejected a valid `select 1 as a, ';'` and raised `IndexError` on a file holding only `;`. Each SQL model is now rendered against placeholder relations when the project is validated and the adapter decides whether the result is exactly one SELECT: DuckDB through its own parser, BigQuery and any other adapter through a lexer that tokenises quotes and comments. A template that cannot render (`{{ target.nmae }}`, `{{ this }}` in a `full` model, `{{ run_started_at }}`) is now a `ConfigError` naming the model before any model runs, instead of a raw `jinja2.exceptions.UndefinedError` after upstream tables were written. `validate_single_select` now takes `rules=` and no `model_name=`. The `llm` extraction backend's implementation digest moves because its import closure includes `adapters/base.py`, but its output does not: after upgrading, run `stel plan` and `stel adopt --select <model>` for `llm` models rather than reprocessing.
- The DuckDB retrieval store selects the right window for a timestamp filter with a UTC offset, and refuses a collection name too long for its derived index names (#867, ALE-871). `ge 2024-01-01T02:00:00+02:00` was compiled as `TIMESTAMP '2024-01-01 02:00:00+02:00'`, which DuckDB reads as the wall clock 02:00 and drops the offset, so the store returned rows from 02:00Z where LanceDB returned rows from 00:00Z (all of `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `in`; no error). Aware values are now converted to UTC first, and the connection pins its session time zone to UTC so that a zoned Arrow timestamp is stored as its UTC wall clock rather than the host's. A collection name now has to leave room for `fts_main_<name>` and `<name>__hnsw`: 119 characters including the `__g<generation>` suffix, and configuration is checked with room reserved for the longest generation suffix, so an over-long name fails before anything is published instead of publishing and then failing every text query. **Upgrade:** a collection that was written from a zoned timestamp column by a host whose time zone was not UTC holds host-local wall clock in that column; rebuild it with `stel run --full-refresh` (or let the next generation rebuild). UTC hosts and naive timestamp columns are unaffected. No backend fingerprint moves.
- `stel concept-cloud --serve` no longer runs a governed lookup for a cross-site request that carries no `Origin` (#868, ALE-886). A browser sends no `Origin` on a no-cors GET (`<img src>`) or a navigation, so another page open in the operator's browser could trigger a store read, a query embedding and a query-log row as the operator. The sentence endpoint now answers only a request labelled `Sec-Fetch-Site: same-origin` and refuses everything else, including a missing header, with 403 before any lookup runs; the artifact page and health probe are unchanged. A browser too old to send `Sec-Fetch-Site` can no longer use the viewer's "Show me a sentence" button. No backend fingerprint moves.
- `stel docs generate` no longer trusts `target/manifest.json` (#865, ALE-885). It wrote one page per model to `model_<name>.html` with the name read straight from the file, so a manifest naming a model `x/../../../ESCAPED` (a repository can ship one) created an `.html` file outside `target/docs`. Every model name is now validated as a model name, and the resolved page path must sit directly inside the docs directory, before any page is written. A malformed manifest or `run_results.json` (wrong shape, entry without `model_name`, unreadable JSON) is a `DocsError` rather than a `KeyError` or traceback. No backend fingerprint moves.

## v0.29.0 - 2026-12-03

- A model whose own table is gone is rebuilt instead of reported as green (#859). `DROP TABLE` on a chunk, embed or `llm:` model's table then `stel run` used to report `unchanged` (the unchanged-parent skip never looked at the model's own table), and a chunk model that did scan did not recreate the table, so the next model down raised a raw `CatalogException`. The skip now engages only while the model's table exists, and a chunk model treats a missing target as a rebuild, as embed and `llm:` already did. An incremental Python transform that had nothing to publish (zero source documents, or documents that emit no children) recorded state but never created its table; it now creates an empty, typed one, and a transform whose table was dropped is rebuilt from its parents. No fingerprints move and no reprocessing is needed.
- Publication state can no longer describe a generation other than the one the ledger
  serves (#856, ALE-869). A publisher killed after swapping a rebuild's state into the serving
  scope and before activating the new generation left state for the new collection under a
  pointer that still named the old one; `stel serving recover` restored the pointer and left the
  state, so the next incremental run skipped every row the served collection never received and
  reported `ready` over superseded text. The ledger now records the swap
  (`state_swap_epoch`, a nullable column added in place like the earlier ones), `stel serving
  recover` clears the serving scope's state when it finds that marker on an unfinished claim,
  and a run that finds the ledger serving a populated index with no publication state at all
  rebuilds a private generation instead of publishing incrementally. The other path in the
  issue, restoring an older mirror under newer state after a failed in-place publish, is
  already refused since #850 (the retained generation moves, so the mirror reads as older);
  a test now pins it. No backend fingerprint moves.
- `chunk: {strategy: tokens}` no longer writes U+FFFD into chunks (#858). Windows
  were cut at fixed token counts and each was decoded alone, so a character the
  tokenizer spells as several tokens (emoji, CJK, accented text) lost both
  halves to U+FFFD when it straddled a window edge, and the character vanished
  from the text that is hashed, embedded and served. Window edges now snap to
  character boundaries: a window can be a few tokens under `chunk_size`, and a
  single character wider than the window is kept whole. ASCII text chunks
  exactly as before. **This moves `chunk_id` for the affected documents** (any
  chunk that contained U+FFFD or whose window shifted). After upgrading, re-chunk
  `strategy: tokens` models over non-ASCII text with `stel run --full-refresh
  --select <model>` and re-embed what keys on them. No backend source
  fingerprint moves, so no `stel adopt` is needed.
- With `--grants-relation`, a row's `tenant_id` and `access_groups` now bind even
  when the context model does not declare them as policy attributes (#857). The
  grants provider rechecked only declared attributes, so a model declaring
  `access_groups` alone served tenant B's rows to a subject granted the group,
  which the claims provider refused. An undeclared column is now held to the
  subject's grant of the same name, and no such grant is a refusal. Operators
  whose rows carry those columns without declaring them need matching grants.
  See ADR-0071.
- A provider response that fails a field's declared `data_type` no longer leaks
  its values or poisons the response cache (#849). The cast error
  from an `llm:` or `extraction:` model used to quote the offending values,
  which are whatever the model wrote and can be lifted from a source document,
  into `stel run`/`stel build` output and `target/run_results.json`; it now
  names the model, the field, its declared type and a count of failing rows
  (`field 'signed_on' (data_type date) in 1 of 1 row(s)`). The response was also
  cached before it was type-checked, so with `llm.cache_path` set the next run
  replayed the rejected response for free and failed identically until the cache
  file was deleted. A response is now cached only after it passes the model's
  shape and type check, on the interactive and native-batch paths; a cache entry
  an earlier release stored that fails the check is evicted and re-requested.
  A rejected `backend: llm` extraction document is a per-document error (it was
  a model-level failure), and is retried on the next run. `BaseBackend` gains an
  optional `validate` keyword on `extract_with_budget` and
  `extract_batch_with_metrics`. Built-in backends' source fingerprints move for
  that signature only and no output changes, so after upgrading run `stel plan`
  and `stel adopt --select <model>` rather than reprocessing.
- A failed in-place search publish that had already landed writes no longer leaves the
  scope reported as serving while every query is refused. The ledger pinned the store's
  generation identity from the last activation (LanceDB: table version and rows; DuckDB: rows
  and columns), a landed insert, delete or batch moved it, and the reader refused the mismatch
  with "does not match its ready generation" -- and `stel serving recover` exited 0 without
  fixing it. A clean failure now re-pins the ledger to the collection as the publish left it
  (stale but row-consistent, which ADR-0016 already treats as sound), `stel serving recover`
  does the same after a killed publisher, and an unreadable or reconfigured collection leaves
  the scope `failed` rather than `degraded`. `stel serving status` now says readers get the
  collection as the failed publish left it for an in-place publish (issue #850, ALE-868, theme
  ALE-854).
- An extraction model with one `relationships` test to another model no longer
  skips its source scan as `unchanged`. The unchanged-parent skip counted the test
  target among the model's data parents, so while that target was unchanged new,
  edited and deleted source documents were never picked up (and a guarded
  deletion never surfaced). The skip now reads only declared inputs (`source:`,
  `depends_on:`) and never applies to an extraction model or one reading a raw
  source; test-only edges (relationship, drift, golden, canary) are ignored
  (issue #848, ALE-856, theme ALE-854). A model affected by this should re-run;
  the next run re-scans its source.
- On Windows, a directory junction is now treated as a link. The local source walk and the fetch fallback
  guarded with `is_symlink()` and `S_ISLNK`, which are both False for a junction, so a junction inside a
  source (`data/link` to a folder outside the project) was descended: files outside the source root were
  discovered, hashed, copied and sent to providers without `external: true`, where the same layout with a
  symlink is a configuration error. `stel run --watch` followed one too, recording outside files and, for a
  junction to its own ancestor, walking 32 levels deep in one poll. A junction (any reparse point whose tag
  redirects; OneDrive-style placeholders are unaffected) is now refused or skipped exactly like a symlink
  (`paths.is_link_stat`, issue #851, ALE-883, theme ALE-854).
- `llm:` and field configuration is rejected at load when the executor could not
  run it, instead of failing or corrupting data later: `row_id_field` equal to
  `ordinal_field` (or `id_field`), which collapsed a fan-out's child key and let
  `replace_children` delete other parents' rows; output fields or generated
  columns that differ only in case (`claim` and `Claim`, published as `Claim_1`);
  an empty or NUL-containing field name, `embed` column name or eval label, and
  an unpaired surrogate in a name, description, enum value or prompt; and
  `temperature` above 1.0, `max_tokens` above 65,536, `max_concurrent` above 100
  or `max_retries` above 20, which the config model admitted and the runtime
  refused at the first row. The config check now reads the runtime's own bounds
  (`backends/options.py`), so there is one definition. A project that set a value above the
  runtime limit never ran, so none can regress (issue #843, ALE-860, theme
  ALE-854).
- An incremental publish now compares column types against its target, not just names. Under
  `on_schema_change: fail` a batch whose column type differs (a float `2.5` into a `BIGINT`
  column, a timestamp into a date, an integer into a boolean, text into a column an all-null
  first batch made `INTEGER`) is refused before any write, naming the column and both types;
  `ignore` and `append_new_columns` keep the target's type and coerce, as before. A changed type
  on the incremental key is refused under every policy, which closes duplicate keys and a
  one-row batch deleting a row it did not name when a SQL incremental model's key type is
  edited without `--full-refresh`. Aliases and lossless widenings (`VARCHAR`/`TEXT`, timestamp
  precisions, integer into float) are not drift. The reference now says a declared field
  without `data_type` keeps its inferred type rather than defaulting to string (issue #842,
  ALE-859, theme ALE-854). Existing incremental targets whose type already differs from their
  batches need `--full-refresh` or `on_schema_change: ignore`. The adapter base module is in
  the `llm` backend's source fingerprint, so `llm` extraction models see a `code_version`
  change: review with `stel plan`, and `stel adopt` where the output is unchanged.
- A code change in a `materialization: full` model now roots the reprocess
  cascade. It used to plan as `full` whatever its code, so editing the SQL of a
  full model above an embed or llm model under `on_code_change: fail` re-sent
  every row to the provider with no refusal and the cost guard projected no
  spend. `stel plan`, the reprocess guard and the cost guard now carry the
  change to its descendants as `cascade`; the version it last ran under comes
  from the identity record, which full models now write too. A first run, with
  no record, is not a change. Adding `latest_code_identity` to the adapter base
  moves the `llm` backend's implementation fingerprint without changing its
  output: after upgrading, run `stel plan` and `stel adopt --select <model>` for
  llm models rather than reprocessing (constellations#840, ALE-862, theme
  ALE-854).
- `--reprocess-all` no longer leaves superseded children behind in chunk
  models and incremental Python transforms. Both stages found the parents whose
  old children to delete by looking in the skip view, which the flag empties,
  so a changed document or shrunk parent kept its stale rows (and the state
  advanced past them). They now read the full prior state, so the table equals
  a fresh build (issue #841).

## v0.28.0 - 2026-12-02

- The reprocess guard now catches a re-key that an earlier job made. An embed
  model under `on_code_change: fail` run on its own after its chunk model was
  re-keyed in a separate job used to classify as `unchanged` and re-embed the
  whole corpus unguarded; it now compares its published ids with its upstream's
  before any provider call and refuses (or takes `--accept-reprocess`) when ids
  were replaced. Single-selection runs with no re-key are unchanged (issue #833,
  ALE-843, ADR 0070, theme ALE-60).

- A BigQuery writer interrupted by SIGINT or SIGTERM mid-job cancels its jobs,
  waits up to 10 s for them to finish and releases the claim; the interrupt still
  propagates. When a job cannot be confirmed finished the claim is retained and the
  error now says cancellation was requested but not confirmed (constellations#834,
  ALE-845, theme ALE-60).
- `code_version` no longer depends on line endings: the Python transform, `post_extract`
  hook and SQL model files that feed it are hashed with CRLF and lone CR folded to LF,
  so a CRLF checkout matches the LF copy. Source documents stay byte-exact. One-time
  effect: the first run after upgrading sees a `code_version` change for models whose
  files are stored with CRLF; `stel adopt` restamps without reprocessing
  (constellations#832, ALE-844).
- `stel graph-load` refuses a manifest whose `documents` entry is malformed or names a
  shard that is not a 32-character hex stem, as `stel graph-export` already did. A
  traversal or absolute `shard` value no longer bypasses the symlink checks and reads
  outside the export directory, and a missing or mistyped field is a
  `GraphLoadError` rather than a raw `KeyError` or `TypeError` (constellations#831,
  thanks to @JonathanLStoff).

## v0.27.0 - 2026-11-27

- The MCP server gains a fifth tool, `get_entity_neighbors`: it walks the cited,
  typed relations a project publishes as `context_entity_edges` outward from one
  entity (by `entity_id` or a declared vocabulary `term`), up to three hops,
  with `relation_types`, `limit` (capped by `max_neighbor_edges`) and `as_of`
  validity filters. Authorization is per edge, by the same test `search_context`
  applies to a hit. The demo project ships a `context_entity_edges` model
  (issue #796, ALE-424, ADR-0069, theme ALE-418).
- Experimental offline library for choosing pipeline variants by measured
  quality, cost and latency (`stel.variant_selection`): the observed Pareto
  frontier, quality-floor feasibility on bootstrap lower bounds, the cheapest
  feasible variant, a frozen-selection holdout check, and an adopt/defer
  recommendation with a reviewable config diff. No CLI or model type change; the
  recorded decision defers adopting any live result until a reviewed benchmark
  exists (ADR 0068; issue #795, ALE-286). One behavior change: a provider call
  that fails after being billed now settles its budget reservation, so a failed
  attempt counts against a spend cap.
- `stel mcp serve` serves segmented search groups: the catalog lists a group
  once, `search_context` routes validated partition filters to the matching
  members, pins them before reading and fuses their results by document rank,
  and an unfiltered query searches every member. A query selecting more members
  than `--max-group-fanout` (default 16) fails rather than omitting any. Results
  name the member and generation that served them (ADR-0037, constellations#793).
- The `cryptography>=50.0.0` floor moved from the base install to the extras
  that pull it in (`bigquery`, `gcs`, `gdrive`, `vertex`, `mcp`), so a base
  install no longer depends on it (constellations#788).
- Experimental offline library for source-linked summary pages
  (`stel.summary_pages`, `stel.summary_pages_eval`): one extractive page per
  document version, built only inside one authorization scope, every claim a
  verbatim quote of a cited chunk, identity-keyed invalidation, and a
  passages-versus-pages comparison under one token budget. No model type, CLI
  or serving change; the recorded decision is to defer (ADR 0067; issue #826,
  ALE-285, theme ALE-48).
- `stel orphans` (`stel ls --orphans`), `stel plan --pending` and the
  `run --watch` re-run lines no longer fuse columns when a name reaches the
  fixed width (32 characters for the first two). They size the name column from
  the names printed, like the run ledger, and never truncate. Ordinary names
  print exactly as before (issue #822, ALE-802, theme ALE-54).
- Loading and validating a project no longer imports polars, pyarrow, numpy or
  the inactive warehouse adapter. `stel ls` and `stel compile` resolve the
  warehouse adapter and the retrieval store by type on first use, so a DuckDB
  project never imports `stel.adapters.bigquery` and a BigQuery project never
  imports `stel.adapters.duckdb`; the `AgentContextGrain` enum, the
  `link_entities` options and the relation options moved to modules that import
  no dataframe library or resolver, so `import stel.config` and `import
  stel.compiler` load none of polars, pyarrow or numpy, and the compiler no
  longer loads `stel.text` or `stel.retrieval.lancedb`. Behavior and error
  messages are unchanged. Import paths changed: `AgentContextGrain` is
  `stel.agent_context_grain.AgentContextGrain`, the entity-link options are in
  `stel.entity_link_options`, the relation options in `stel.relation_options`,
  and `stel.adapters` and `stel.retrieval` no longer import the DuckDB, BigQuery
  or LanceDB implementation modules (use `stel.retrieval.duckdb` and
  `stel.retrieval.lancedb`). The import-budget contract test gained rows for
  `ls`, `compile` against a DuckDB and a BigQuery project, and the `stel.config`
  and `stel.compiler` imports. On the Windows dev machine (best of five fresh
  processes) `stel ls` drops from about 3.8 s to 2.1 s and `stel compile` from
  about 4.1 s to 3.6 s, the active adapter's own imports being unchanged
  (issue #823, ALE-791, ADR-0066, theme ALE-789).
- The run ledger and the summary tables no longer fuse columns when a model
  name reaches the fixed width. The live ledger, the `run` and `build`
  summaries, the test and eval tables, `stel ls` and source freshness size their
  name columns from the names being printed and keep a space between every pair
  of columns; a longer name is never truncated. Ordinary names print exactly as
  before (issue #819, ALE-795).
- `stel --version`, `stel --help` and every command's `--help` no longer load
  the runner, compiler, warehouse adapters or a dataframe library: `cli.py`
  imports each command's dependencies inside the command body, and a Click
  option that needs a constant carries it as a literal pinned by a test.
  `stel --version` drops from about 4.4 s to about 0.45 s on the Windows dev
  machine. Behavior and messages are unchanged; an import error in one
  command's dependencies now surfaces when that command runs, not at startup.
  A contract test (`tests/test_cli_import_budget.py`) asserts module sets in a
  subprocess, never timings (issue #818, ALE-790, theme ALE-789).
- `stel graph-export --format graphiti` writes the records graphiti-core's own
  models take (an episode per document, entity nodes, `mentions` edges, and one
  fact per edge with its validity interval), and the new `stel graph-load`
  saves them into a Neo4j-backed Graphiti store with no hand transformation.
  Behind a new `graphiti` extra (`pip install 'stel[graphiti]'`): without it both
  commands exit 2 naming the install before reading anything. The file carries
  valid time only; the loader stamps `created_at`, `expired_at` and a missing
  episode time, so shards stay byte-identical. Credentials come from
  `NEO4J_USER` and `NEO4J_PASSWORD`. A credential-free test loads the demo
  export into an embedded Kuzu file; a Neo4j test is gated on
  `STEL_NEO4J_TEST_*` (issue #815, ALE-603, ADR-0065).
- `nlp_tokens` and `nlp_entities` run through an NLP provider registry and can
  route documents by language. `language_routing:` maps language codes to
  `provider` + `model` routes, takes the language from an upstream
  `language_field` or detects it, and handles an undeterminable language
  (`on_undetected`) and a language with no route (`on_unrouted`) with `fail`,
  `skip` or one `fallback` route. Routed output adds `nlp_route`,
  `nlp_input_language` and `nlp_language_source`; unrouted output is unchanged.
  Providers declare capabilities and languages, and `stel compile` rejects an
  unknown provider, a missing capability or an unsupported language before any
  model loads. A separately packaged provider registers through the
  `stel.nlp_providers.v1` entry-point group; spaCy is the only provider that
  ships (issue #222, ALE-309, ADR-0064).
- `stel graph-export --format jsonld|turtle` writes the same graph as RDF, one
  standalone file per shard (`.jsonld`, `.ttl`), behind the existing `rdf`
  extra; `jsonl` stays the default. Entities are `urn:stel:entity:<entity_id>`,
  relations and documents have URNs too, and an edge is a resource carrying its
  document, extractor and validity interval. Without the extra the command
  exits 2 naming `pip install 'stel[rdf]'` before reading anything. The
  manifest records `format`, and a directory keeps one format (issue #811,
  ALE-602, ADR-0063).
- MCP `search_context` results are lean by default: `interval`, `freshness`
  and `lineage` are `null` unless the request passes `detail: "full"`, because
  the lineage block repeated the same upstream resources on every chunk. The
  response gains a `detail` field, and the contract is `mcp_context/v2`
  (`schema_version` in requests and responses); transcript capture still
  recognizes v1 records. `get_context_lineage` is unchanged and is the way to
  trace one chunk (issue #812, ALE-108).
- `stel mcp serve` runs on the MCP Python SDK v2 (`MCPServer`); the `mcp`
  extra now requires `mcp>=2.3,<3` and `mcp<2` is no longer supported (issue
  #808, ALE-752). The four tools and their `mcp_context/v1` responses are
  unchanged and the server also answers the 2026-07-28 protocol revision. Two
  operator-visible changes: the protected-resource metadata publishes a
  path-less issuer exactly as configured (no added trailing slash), and
  `streamable-http` bodies over 4 MiB are refused (`413`). The
  `Host` check on every bind is kept as it was, see [Protocol and SDK compatibility](docs/mcp-reference.md#protocol-and-sdk-compatibility).
  The SDK no longer reads `MCP_*` environment variables or `.env` files.

- `stel graph-export` is incremental by document, and its output layout
  changed: `nodes.jsonl` and `edges.jsonl` are replaced by a shard per
  document under `nodes/` and `edges/`, and the manifest is
  `stel.graph_export/v3` with a fingerprint per document. A re-export rewrites
  only the documents that changed, removes the shards of documents that left
  the source, and reads both tables in bounded batches instead of whole. An
  entity linked in several documents is a node row in each. A v1/v2 export in
  the directory is replaced once the new one commits; point a loader at
  `nodes/` and `edges/` (issue #807, ALE-601, ADR-0061).
- Synthetic invoice PDFs (`stel seed --type invoice_pdfs`) come from a
  first-party text-only writer instead of `fpdf2`, so the `pdf` extra is
  `pypdf` alone and no longer installs `fpdf2`, `fonttools` or `pillow`
  (issue #801, ALE-629). The files are not byte-identical to earlier releases;
  they extract the same text, and `stel seed` no longer needs the `pdf` extra.
- Near-duplicate detection (`find_duplicates`, `near_duplicates`) uses a
  first-party MinHash and LSH instead of `datasketch`, so the `text` extra no
  longer installs numpy or scipy (issue #797, ALE-630). `minhash_signature`
  now returns a tuple of ints. The hash family differs, so rows whose Jaccard
  similarity sits near `threshold` can change cluster. Stored `duplicate_group`
  values are untouched until the model reruns; cluster ids were always
  positional within a run, so rerun the model rather than comparing across
  versions.
- `stel run --watch` polls source paths once a second instead of using
  `watchfiles`, which is no longer a dependency (issue #798, ALE-628). A change
  is noticed within about a second, symlinks inside a watched path are not
  followed, and the `anyio` floor moved from the base install to the
  `anthropic` and `mcp` extras that pull it.

- Anthropic inference now requires `pip install 'stel[anthropic]'`; a base
  install no longer includes the SDK (issue #786, ALE-631).

- Synthetic seeds now use built-in word lists instead of Faker. The same seed
  produces different example documents than earlier releases; dates are fixed
  for repeatable output (issue #787, ALE-627).

- BigQuery `stel run`, `build` and `adopt` handle SIGTERM and retain the writer
  claim when outstanding work cannot be confirmed terminal.
  `stel writer-claim status` shows the holder, and `stel writer-claim release` checks BigQuery job
  state after the operator confirms that the holder has stopped and all API
  requests are accounted for (issue #759, ALE-620). [Recovery procedure](docs/reference.md#bigquery-writer-claim-recovery)
- Upgrading moves `extraction.backend_implementation` for the `llm` backend
  because its source fingerprint includes the BigQuery adapter. Use `stel plan`
  to identify affected models. After verifying their output would be unchanged,
  `stel adopt --select MODEL` can restamp their published state.

- Each target has its own serving manifest under `target/manifests/` (issue #760,
  ALE-621). MCP and concept-cloud serving use the manifest for their resolved
  warehouse target, including the profile default. A dev run leaves prod's
  manifest available to the server and its healthcheck. The shared
  `target/manifest.json` reflects the latest compile, run, or build across all
  targets. When upgrading, run `stel compile --target <target>` once for each
  served target to create its copy.

- Scoped embedding runs limit warehouse vector reuse to the filtered slice
  and the window's layout bounds (issue #761). Use `stel run --new-only`
  to catch up incremental embed keys that have no state row, and
  `stel plan --pending --read-filter FIELD OP VALUE` to measure the slice
  before running it.

## v0.26.0 - 2026-11-09

- A project can declare a segmented search group (ADR-0037, issue #771). `search_groups:`
  in `stel_project.yml` names `search:` models that each publish one partition of a shared
  upstream, and a member declares its rows in `search.partition` (`field`, `type`, a
  half-open `lower`/`upper` range, or `nulls: true`). A member reads only its own rows and
  reconciles stale keys against the same predicate, so a re-dated row moves between members.
  Compilation rejects gaps, overlaps, a missing null member, mixed store or embedding
  identity, and incompatible schemas, modes or policy filters before any source discovery
  or remote call. The partition is part of the member's identity, so a moved bound is a
  membership migration (refused under `on_index_change: fail`, rebuilt under `rebuild`)
  and never reused silently; a search model with no partition keeps every existing
  fingerprint. The serving manifest is now v6 and carries `search_groups`, each member's
  bounds and the fingerprint it must publish under, and `search_groups.group_availability`
  keeps a group unavailable until every member has published under them. The query side
  (routing, all-or-nothing pins, rank fusion) is not shipped; each member is queried as an
  ordinary index.
  Upgrading: the MCP server refuses a v5 (or older) manifest, so run `stel compile` (or
  `stel run`) once before starting it. Nothing re-keys.

- A declared relation can say what it means: `inverse_of`, `symmetric` and `transitive`
  are properties of the relation name, checked at compile time (each pairing needs its
  mirror, one inverse per relation, no functional inverse). `extract_relations` stores
  an inverse assertion as its first-declared partner with subject and object swapped,
  and a symmetric one with the earlier mention as subject and `directed: false`, so
  `owns` and `owned_by` for one fact are one row. A project that declares an inverse or
  symmetric relation gets an `asserted_type` column and has the orientation folded into
  its `extract_relations` models' `code_version`, so adding or changing one reprocesses
  them; `transitive` is metadata only. A project that declares none is unchanged: no
  new column and no identity move (issue #775).

- `stel init` no longer copies Python bytecode (`__pycache__/`, `*.pyc`, `*.pyo`) from
  a template into the new project. Importing a template's transform module, as a test
  did, caches bytecode beside it in the installed package, and every later `init`
  copied it (issue #774).

- On DuckDB, an incremental child-table model (`extract_relations`, `nlp_entities`, any
  transform with an incremental contract) with `on_schema_change: append_new_columns` no
  longer fails with "Attempting to modify table ... but another transaction has altered
  this table" when a run both reprocesses existing documents and adds a column. The
  adapter deleted the reprocessed documents' rows before the `ALTER TABLE`, and DuckDB
  refuses to commit a table altered after it was modified; the schema is now reconciled
  first. A run of only new documents was never affected. BigQuery adds columns before
  its transaction and was not affected. This is the remedy the "Schema change on
  incremental table" error already named (issue #769).
  The adapter edit moves the same `backend:llm` identity field announced in the entry
  above, so the same `stel plan`, then `stel adopt`, applies; nothing else re-keys.
- An `ontologies:` block in `stel_project.yml` imports classes, relation types and
  vocabulary terms from a SKOS/OWL file (Turtle or RDF/XML) instead of retyping them.
  An `include:` allow-list of IRIs is required and is the whole import: `owl:Class`
  becomes a class (an allow-listed `rdfs:subClassOf` its `subclass_of`),
  `owl:ObjectProperty` a relation pairing per allow-listed `rdfs:domain` x `rdfs:range`
  (`functional: true` when it is an `owl:FunctionalProperty`),
  and `skos:Concept` or `owl:NamedIndividual` a term in the entry's `vocabulary:`, with
  label, aliases, definition, broader term and class from SKOS/RDFS. Every imported term,
  class and relation pairing keeps its source IRI in a new optional `iri:` field, which a
  hand-written one may also declare. The file resolves at load, before discovery: an
  allow-listed IRI the file lacks, an ambiguous type, label or parent, or an unparseable
  file fails naming the IRI or line. Term order follows the allow-list, so re-serializing
  the file changes no identity; a label change re-keys models whose enum fields use the
  vocabulary and shows in `stel plan`. Parsing needs the new `rdf` extra
  (`pip install 'stel[rdf]'`, rdflib) (issue #767, ADR-0057).
  Upgrading: declared terms and classes may carry an optional `iri`, which took the
  serving manifest to v5; the segmented-search-group entry above takes it to v6 in the
  same release, so recompile serving manifests on upgrade. A declaration with no IRIs
  dumps exactly as before.
- MCP `BusinessFilter` accepts `gte` and `lte` as spellings of the range operators `ge`
  and `le`. They are normalized on input, so `list_context_models`, the query log and
  every store still see only `ge` and `le`. The range operators themselves (`lt`, `le`,
  `gt`, `ge`) were already accepted and are now documented in `docs/mcp.md` with a date
  window example (issue #770).
- A search publish that owns one partition of its upstream now reconciles stale keys
  against that partition. `StateAbsenceProbe` and `BoundedReconciler.iter_stale_pages`
  take the same typed predicates as the snapshot read, on DuckDB and BigQuery, so a row
  re-dated into another partition is stale for the member it left and is removed on
  publish, while a row still inside it is not. On BigQuery the probe is judged at the
  instant the read pinned, and a partitioned publish whose read pinned none (a predicate
  with no safe literal keeps the unpinned query path, #754) is refused before any row is
  written; BigQuery gains a `point_in_time_state_absence` capability to say so. DuckDB
  has no time travel: it judges absence inside the probe's own read transaction and
  refuses a pinned instant. `StateAbsenceProbe.predicates` is required (`()` for the
  whole relation), so a probe cannot silently widen. A predicate on a column the
  upstream lacks fails the publish rather than calling every published row stale. No
  project can declare a partition yet (ADR-0037), so a `search:` model's behavior is
  unchanged; this is the reconciliation half of a segmented search group's publisher
  (issue #764).
  Upgrading: the change moves `backend:llm` `extraction.backend_implementation`
  although no `llm` extraction output changes (its identity hashes the adapter modules
  through its import closure, #750). Run `stel plan`, then `stel adopt --select <model>`
  for models that use the `llm` extraction backend.

- Relation rows carry the interval a fact holds over. `extract_relations` can write
  `valid_from`, `valid_to` and `observed_at` columns, read per document from the mentions
  columns named by the new `effective_date_field` and `observed_at_field` options (never
  the clock, so rows and `relation_id` do not change). A model that names neither writes
  no new column; naming one on an existing incremental model is a schema change, rebuilt
  with `--full-refresh`. A relation declared `functional: true` under `relations:` holds
  one current object per subject, and the new `stel.text.transforms.supersede_relations`
  model closes each such fact at the first later fact that names a different object,
  recording `superseded_by` and never deleting a row. Subject identity comes from
  `link_entities`, so it needs the link table; the step is `materialization: full`, so a
  forced reprocess gives the same intervals. `stel.relation_validity.relations_as_of`
  reads a relation table at an instant over half-open intervals. `stel graph-export`
  edges carry the four fields and the manifest is now `stel.graph_export/v2`. Existing
  models are unaffected: no `code_version` moves and no column appears until a model
  opts in (issue #766, ADR-0056).

- `stel graph-export --linking-model M --relation-model M --entity-name NAME [-o DIR]`
  writes a project's linked entities and relations as a graph a downstream store can
  load: `nodes.jsonl` (one row per resolved entity, keyed by the agent-context
  `entity_id` so it joins to governed metrics, with its class and ancestors),
  `edges.jsonl` (one row per asserted fact whose two mentions resolve to two matched
  entities, naming its document, extractor version and the resolvers of each end) and
  `graph_manifest.json` (written last, with per-file SHA-256 and counts of what was left
  out and why). `--entity-name` is required because the links table does not record
  it. Output is deterministic and carries no timestamp (issue #762, ADR-0055).

## v0.25.0 - 2026-11-07

- `stel adopt --select <model>` records that a `code_version` change left a model's
  output unchanged: it restamps the model's published rows in `stel_state` to the
  current version without reading a source, calling a provider, or touching the model
  table, and logs who, when, and the old and new versions to `stel_adoption_log`
  (`--dry-run` reports only). `stel plan` now names the identity fields that moved
  (`extraction.backend_implementation (a1b2... to c3d4...)`, `plan.json` schema 4)
  instead of "code_version differs"; it can do so for rows published by this release
  onward, and says "not recorded" for older ones. A new release gate compares each
  built-in backend's and transform's identity with the previous release and fails on an
  unannounced move (issue #750, ADR-0053).

- A BigQuery snapshot read that carries predicates is now cut into key segments and
  resumes from its last completed segment, like an unfiltered keyed read. Before, it
  went through a query job with no resume points, so a failure late in a large
  partition read restarted it. The key-domain check and the segment boundaries run over
  the predicated rows at the pinned snapshot instant, and every read session carries
  the predicates as a row restriction beside its key range. A resume point records the
  identity of the filter it was cut under and is refused under any other. A predicate
  with no safe literal (wrong type for the column, a control character) keeps the query
  path, as does a read with no key (issue #754).

- `stel plan --pending` reports, per embed, chunk and incremental transform model, the
  upstream rows waiting for a run: new rows (an upstream key with no state row), their
  partition span, the oldest value and the first-cluster distinct count, and rows
  deleted upstream. It reads key and layout columns and `stel_state` only, exits 3 when
  anything is pending and 0 when not, and `--dry-run` prices its statements on BigQuery.
  `--include-changed` also counts rows whose input fingerprint moved; it streams every
  upstream column, so it is opt-in, and a transform reports it as null because its
  fingerprint covers reference tables (issue #751).

- Embed reads its upstream in the target's partition-then-cluster order, so each
  window is narrow in the columns the layout-pruned MERGE and the reuse read-back
  prune on. Against a 3.67M-row BigQuery embeddings table those windows spanned
  nearly every month and dozens of symbols and pruned almost nothing. DuckDB and
  BigQuery gain an `ordered_tabular_reads` capability; the id ends the order, so a
  resumed run cuts the windows the failed run had left. If the warehouse refuses
  the sort, embed warns and reads unordered rather than failing the run. The prune
  guard is unchanged (issue #749, ADR-0052).

- Experimental `stel.context_assembly` and `stel.context_assembly_eval` Python
  APIs compare relevance/document order, exact-offset overlap removal, and bounded
  neighbor expansion on frozen governed evidence under one rendered-input token
  budget. Authorization runs before packing, reports hold identities and counts
  only, and generation needs an explicit driver and live opt-in. A human review
  whose answer no longer matches the generated text is marked stale rather than
  failing the comparison (issue #744, ADR-0049).

- A backend's incremental identity now covers only the option definitions it reaches,
  not all of `backends/options.py`. An edit to one backend's options, such as the LLM
  `temperature` default in 0.24.0, no longer re-keys the JSON, HTML, PDF, Markdown or
  email backends (issue #572, ADR-0050). The first run after upgrading re-keys every
  `extraction:` model once, because the identity algorithm changed. That re-key moves
  no output: run `stel plan`, then `stel adopt --select <model>` to restamp the rows
  instead of rewriting the corpus. `stel plan` reports the moved fields as "not
  recorded" for rows published before this release. If 0.24.0 already made your rows
  stale, adopt them the same way.
- The `llm` backend's `extraction.backend_implementation` also moves in this release,
  because the embed row fingerprint now lives in `execution/embed.py` as
  `embed_input_fingerprint()` (issue #751). The fingerprint itself is unchanged, so
  `llm:` models re-key once with no change to what they publish: run `stel plan` and
  `stel adopt --select <model>` rather than reprocessing.

## v0.24.1 - 2026-11-03

- Incremental extraction can opt into `on_source_deletion: guard`, requiring
  snapshot-bound approval with `--approve-source-deletions` before removing
  documents missing from source discovery (issue #741).
- BigQuery runs and builds now hold a non-expiring dataset writer claim from
  source discovery through publication. Competing stel writers refuse; uncertain
  job completion retains the claim for manual recovery. Upgrade all writers
  together and stop older versions before relying on source deletion approval.

## v0.24.0 - 2026-11-01

### Entity classes, vocabularies, and relation evaluation

- Declared classes can name a `subclass_of` parent (issue #738). Relation
  checks accept descendants; MCP class scopes and concept-cloud displays use
  the same ancestry. Recompile serving manifests and regenerate concept-cloud
  bundles on upgrade (manifest v4, concept-cloud v8).
- Vocabulary terms can come from a UTF-8 CSV seed or warehouse relation,
  with bounded reads and optional appended terms (issue #718). Resolved labels
  reach enum schemas, model identity, incremental plans, and the compiled
  serving declaration. Warehouse-backed compilation requires warehouse access.
- `eval.kind: relations` scores canonical relation triples with precision,
  recall, and F1 overall and per type, with optional document scope and
  unresolved-endpoint diagnostics (issue #731). An offline economic NLP example
  demonstrates the evaluation and its quality gates.

### Warehouse input and long-running operations

- Warehouse sources can use `backend: json_memory` to project the discovered
  row snapshot without staging document payload files (issue #734). Document
  IDs and row fingerprints remain stable; changing backends reprocesses the
  model. Path-based post-extraction hooks are unavailable on this backend.
- `embed.overlap_publication` optionally computes the next provider window
  while publishing the preceding one; serial execution remains the default
  (PR #720). The reference documents its memory and speculative-spend costs.
- Vertex aggregate token-limit rejections report a safe diagnostic and tuning
  guidance without replaying native response content (issue #728).
- Serving sessions reuse durable query pins where the adapter supports them,
  reducing warm-query lease writes while preserving reader and publisher
  coordination (issue #541). The serving ledger adds a drain deadline column.

### Retrieval, providers, and dependencies

- Variant comparisons include seeded paired-bootstrap confidence intervals;
  comparison artifacts move to version 2 (issue #724).
- Filterable `array[string]` attributes publish without unsupported scalar
  BTree indexes, and array sorting is rejected during validation (issue #722).
- Fix MCP array membership filters (issue #723): `list_context_models`
  advertises `array_contains_any` for `array[string]` user attributes, and
  `search_context` accepts a nonempty JSON array of values for that operator.
  Scalar operators and server-controlled policy filters keep their existing behavior.
- Anthropic single and batch inference use native structured JSON on current
  SDKs, omit temperature by default, and preserve refusals and billed usage
  safely (issue #714). The provider implementation identity changes, so
  existing Anthropic caches and incremental plans may require reprocessing.
- DuckDB reads support both 1.x and 2.x, including parameterized and Arrow
  reads, while preserving publication and state guarantees (issue #715).
- Dependency updates address the fpdf2 and msgpack advisories and update
  filelock, pypdf, and pyasn1 (PRs #712, #721, and #735).
- Contributor changes document the Linear-first backlog workflow, test
  incremental/retry equivalence, and record segmented-search and BigQuery
  retrieval design decisions (PRs #706, #708, #709, and #711).

### Hybrid search fuses documents, not chunks (issue #701)

- **Hybrid no longer ranks below text alone.** Fusing the vector and text legs
  chunk by chunk let a chunk ranked middling in both legs outrank a filing
  that both legs ranked first, through a different chunk in each. On a
  41-question SEC golden set, recall@5 / MRR@5 / nDCG@5 at document grain
  go from 0.558 / 0.639 / 0.567 to 0.615 / 0.678 / 0.606. Text alone scored
  0.623 / 0.627 / 0.585.
- **How it ranks now.** Each leg collapses to documents at the rank of its
  best chunk, and RRF (still k=60, equal weights) fuses the documents. Chunks
  come back interleaved: every document's best chunk, then every document's
  second. So the first results span more documents. A chunk's `score` is its
  document's fused score; order by `rank`.
- **Upgrading:** hybrid results on any index with a `document_id_field` (the
  default) change order, with no republish. A `stel eval` baseline on a
  hybrid model will move. `document_id_field: null` keeps chunk fusion.
  ADR-0036 records the alternatives measured.

### Vector search ranks by the metric the model declares (issue #700)

- **`search.vector.metric` now reaches every query.** Under `search: exact`,
  the default, it never did. **LanceDB ranked by L2** for every metric,
  because the query named no distance and only an index carries one.
  **DuckDB ranked by cosine** for every metric, because it read the metric
  from a descriptor key the stored descriptor never had. The reported
  `_distance` was computed under the same wrong metric. On DuckDB under
  `approximate`, a `euclidean` or `dot` HNSW index also could not serve a
  query that asked for cosine.
- **Upgrading:** rankings change only where they were wrong, for vectors
  that are not unit-norm or a declared `dot`/`euclidean`. On unit-norm
  vectors cosine and L2 rank identically, so a cosine model over a
  normalizing embedder (Vertex, OpenAI) is unaffected. No republish is
  needed; the fix is in the query, not the collection.
- `RetrievalStore.vector_search` takes a required `metric`. A third-party
  store must rank by it.

### A misnamed grants relation is a configuration error, not "no grants" (issue #698)

- **A schema-qualified `--grants-relation` is refused at startup.** The
  relation is read from the schema the active profile's warehouse names, so a
  name like `ops.context_grants` (the example `docs/mcp.md` used to show)
  matched no table there. Every subject then read as having no grants, and
  every governed model was denied with nothing logged. `mcp serve` now exits 2
  and says to name the table alone; `stel grants` gives the same message.
- **A grants relation that does not exist fails as a configuration error**
  naming the relation, where it used to read as a subject with no grants. A
  subject with no rows in an existing relation is still denied. Public models
  do not read grants and are unaffected, except under
  `--enforce-warehouse-identity`, which looks every caller's identity up in
  the relation and now refuses rather than falling back to the operator's
  connection.

### A run over its cost threshold asks first (issue #586)

- **`confirm_cost_above_usd` on a profile target.** Before the first model
  runs, `stel run` and `stel build` price the selection from the run log,
  the way `stel plan` does. If the total is over the threshold, a run at a
  terminal asks `Proceed? [y/N]` and any other run refuses, before any
  provider call. `--accept-cost` is yes in advance. The threshold needs
  `run_log` enabled, and a profile that sets one without it is rejected.
- **It is not released by `--full-refresh` or `--accept-reprocess`**,
  which accept a reprocess, not its price. A full refresh is priced at every
  published row of each paid model.
- **It covers reprocessing only.** New input and first builds are not in the
  projection, and a model with no priced history is named in a warning
  rather than counted. `max_cost_usd` remains the cap.
- **`stel plan --reprocess-all` prices an embed model at what it pays**:
  only rows whose `code_version` moved, or every row when an upstream model's
  code changed. It used to price every row at full rate, though the flag
  reads unchanged vectors back for free (#655). `plan.json` records the
  rows each estimate was priced at as `priced_rows`.
- `stel plan` says when a run would ask. The plan artifact moves to schema
  version 3 with `metadata.confirm_cost_above_usd`.
- ADR-0034 records the design.

## v0.23.0 - 2026-10-15

### The `mcp` extra requires `mcp>=1.30.0` (CVE-2026-59951)

- `mcp` 1.28.1, the version the lock carried, has a known vulnerability fixed
  in 1.30.0. The `mcp` extra and the dev group now require `>=1.30.0,<2`, so
  an install that resolves the extra can no longer land on an affected
  version.

### The star map gets built-in lenses, and its caption counts what it left out (issue #345)

- **Four lenses on every export**: `mentions`, `documents`, `link status`
  and `link score`, after the declared dimensions in the color-by picker.
  They come from fields every concept already carries, so they need no flag
  and add no warehouse read. What they show is where they disagree: a concept
  named in a thousand documents and never linked confidently.
- **Fixed bands, never per-corpus quantiles**, so a color means the same
  count on every corpus and every export. Ordered lenses share one blue
  ramp that gets lighter as the value rises.
- **A lens the corpus cannot fill is unavailable, with the reason**, rather
  than drawn as one band: `link score` on an alias-table corpus, `documents`
  when the linking rows have no `document_id`.
- **The caption counts truncation**: "200 of 4,318 concepts" under a
  `--top-n` cap, and how many unmatched mentions have no node.
- Bundle schema v7: `derived` dimension source, `ordinal` on a dimension,
  `unavailable_dimensions`, and `coverage`. Any earlier bundle is refused;
  v0.22.0 wrote v5, and v6 (#678, below) never shipped on its own. The lens
  names are reserved: `--dimension mentions=...` is refused before anything
  is read.
- **Fix: a legend value is text, not markup.** The legend put each
  dimension value into its HTML unescaped, and a `--dimension` value is
  warehouse text, so a value like `<img onerror=...>` ran in every copy of a
  shared artifact.

### A publish says how far its vector index has been extended past its training (issue #683)

- **Drift exposure is recorded, not guessed.** Since #651 an incremental
  publish extends a LanceDB index instead of retraining it, so the centroids
  were trained once, on whatever the corpus was at the last full build. The
  store now stamps the rows each vector index was trained on, and adds every
  vector an extension places without retraining (updated rows included).
  Run results carry both as `vector_index_trained_rows` and
  `vector_index_extended_rows` on the search model's `serving_resource`.
- **Past 30%, the run says so.** Once extension has placed more than 30% of
  the training sample, the publish reports a warning in the run summary and
  `run_results.json` naming `stel run --select <model> --full-refresh` as the
  retrain. 30% is the largest extension measured on 3.67M SEC vectors, where
  recall@20 stayed inside the spread between two fresh builds; past it there
  is no data, not evidence of a problem. stel never retrains on its own.
- An index trained before this release has no record; its count starts at
  its next extension, from what the index held then, so it reads low rather
  than not at all.

### An embed pays once per text, and `stel plan` says what a reprocess costs (issue #665)

- **Three ways a corpus still paid twice for the same text.** #671 made
  reuse follow text rather than row ids, but it can only find vectors the
  target still holds. A vector embedded after the last flush of a run that
  then crashed, text that repeats in a later window of the same run, and a
  target rebuilt by `--full-refresh` were all paid for again. astrolabe's SEC
  backfill was relaunched through repeated ~1.3h failures that way.
- **`embedding.cache_path`** in profiles.yml is the embed-side twin of
  `llm.cache_path`: every vector is written to a local, owner-only DuckDB
  file as soon as its provider batch returns, keyed on
  `embedding_input_hash` plus `embedding_config_hash`, and each window looks
  there before the target. It holds hashes and vectors, no text, and stays
  outside `code_version`. With it set, `--full-refresh` reuses cached
  vectors; delete the file to force a re-embed.
- **Identical text within a flush window is embedded once** whether or not a
  cache is configured. Run metrics add `response_cache_hits` and
  `duplicate_text_hits` (both within `cache_hits`) and `input_characters`.
- **`embedding.pricing`** (`input_usd_per_mchar`, `input_usd_per_mtok`)
  gives embeds an `estimated_cost_usd` in run results and the run log, and
  lets a run budget's `max_cost_usd` stop an embed. Before this, embeddings
  had no price and the cost cap could not see them.
- **`stel plan` has an `est_cost` column.** With `run-log:` enabled, each
  reprocessing model is priced at its recent cost per provider row (its last
  five priced runs) times the rows to reprocess. The figure is an
  estimate, not a cap, written `~$N`; a refusal under
  `on_code_change: fail` names it. Without a run log the footer says the cost
  is not estimated instead of leaving it blank. `plan.json` moves to schema
  version 2: `estimated_cost_usd` per model, `metadata.cost_source`.
- ADR-0033 records why the cache is a local file written per batch, and why
  a plan is priced from history rather than from the upstream text.

### A demo you can run from PyPI: `stel init --template demo` (issue #688)

- **Every demo lived in the repository**, and each showed one primitive, so
  someone who installed stel had nothing to run that showed the product
  working end to end. `stel init <name> --template demo` scaffolds a complete
  project with its own documents (a made-up company's postmortems, runbooks,
  release notes, and support tickets). `stel build` runs 13 models and their
  tests with no credentials (the first build downloads DuckDB's `vss` and
  `fts` extensions) into one DuckDB file that holds the
  tables, the incremental state, and a DuckDB-native vector and full-text
  index.
- The project's `README.md` walks through querying the results, `stel
  search`, an incremental rebuild that reprocesses only the changed document,
  `stel docs`, the concept-cloud star map with "Show me a sentence", and
  serving the index over MCP with `entity_scope`. A test runs every `stel`
  command in it.
- Entity linking needs no spaCy model: a project transform finds mentions of
  the terms in a `vocabularies:` block, and `link_entities` resolves them with
  `aliases: vocab.systems`. A `system_names` model gives the star map each
  term's name, description, and class.
- `stel init` now substitutes the project name into every text file a
  template ships, not only its project and profile files, so a transform can
  record `model.<project>.<name>` provenance.

### An approximate search can probe more of its index (issue #684)

- **Every `approximate` query searched 20 IVF partitions of about 1,900.**
  The partition count LanceDB chooses grows with the corpus and the probe
  count it defaults to does not, so at 3.67M rows a query looked at about 1%
  of the index. A document's own vector sits deep in one partition, which is
  why chunk-as-query probes and a fixed eval suite recalled 0.98-0.99 at
  that default; the queries agents actually send embed between partitions,
  and 111 of them from the MCP query log recalled **0.76** at top-20 against
  an exact search, with a p10 of 0.35. `refine_factor` could not help: a
  neighbour in a partition the query never visited is not a candidate.
- `search.vector.nprobes` sets how many partitions a query visits. It is the
  floor and the ceiling — LanceDB's filtered-query widening is pinned to the
  same value, so a prefiltered query searches exactly this many — and it has
  no cap, since a value above the partition count is exact search at index
  cost. Stamped exactly like `refine_factor`: a query-time knob outside the
  collection descriptor and `code_version`, omitted from every dump when
  unset, refused under `search: exact`. Measured on the same index and
  queries, `nprobes: 100` with `refine_factor: 100` recalled 0.917 at about
  3x the query time; the reference carries the table.
- **`refine_factor`'s cap moves from 100 to 1000.** Probes alone plateau at
  0.87; reaching 0.945 took `refine_factor: 300`, which the old cap refused.
  The read it bounds is `limit * refine_factor` vectors, about 18 MB at a
  limit of 20 and 300, and the reference now states the formula beside the
  knob.
- Both knobs are pinned as forwarded from the model's declaration to the
  store, on the vector half of a hybrid query included, and as applied to
  the query LanceDB executes.
- **`nprobes` is refused on a store with no partitions.** A new
  `partition_probes` capability is declared by `lancedb` and not by
  `duckdb`, whose approximate index is HNSW. A model that sets `nprobes`
  against such a store fails at compile time instead of compiling to a
  setting that does nothing.
- **The manifest's `serving_resource` moves to `schema_version: 3`.** Its
  `vector` block may now carry `nprobes`, and `refine_factor`, which #520
  added under version 2 without a bump. A model that sets `nprobes` also
  lists `partition_probes` under `capabilities.required`. This is the same
  bump that carries #682's `stale_after_seconds` (below): one move from 2 to
  3 covers both.
- **A collection stamped before descriptors existed (pre-#344) is not refused
  for a knob.** Its legacy proof hashed the whole search config, so turning
  on either knob failed the proof and demanded `--full-refresh`. Both are
  now dropped from that hash, as from the descriptor. No legacy stamp can
  contain them, since both postdate descriptors.

### A served index says how current it is (issue #682)

- **A live index reported `unknown`.** `list_context_models` hard-coded
  `freshness: "unknown"`, and `last_successful_materialization` came from the
  latest `run_results.json` -- which goes back to null after any run whose
  selection leaves the search index out, and after a container start that
  rehydrates the store from object storage without a run at all. Against
  astrolabe prod on 2026-10-12 the index was active and answering, and
  reported both.
- **The age is now the activation it serves.** The serving ledger gains
  `activated_epoch`, written only by `mark_ready`, and
  `list_context_models` reads it per listing. A date describes a generation,
  so a failure that drops the active generation drops the date with it, and
  the catalog reports no age while nothing is active. Because a failed publish that
  keeps serving its predecessor leaves the stamp alone, an index whose
  publishes have been failing for days stops looking fresh -- the #617 shape
  that previously looked identical to a fresh index. Recovery carries the
  stamp forward with the pointers it retains.
- **`freshness` can be judged against a declared policy.** `search:` takes an
  optional `freshness: stale_after: {count, period}`; past it the model
  reports `pipeline_stale`. With no policy declared a published index reports
  `fresh` and carries its activation time, and `unknown` now means only that
  there is no activation on record. The threshold is reporting policy, so it
  sits outside `code_version`: tightening it never republishes a row.
- **The catalog no longer reads `run_results.json`.** How current an index is
  is live warehouse state. Serving-descriptor `schema_version` is 3, carrying
  the declared policy as `stale_after_seconds` (the same version 3 that #684
  uses for its query knobs, above); a ledger written before the column reads as "no
  activation on record" rather than failing a listing. Recorded in
  [ADR-0032](docs/adr/0032-a-served-indexs-age-is-the-activation-it-serves.md).
- **`freshness` no longer fails a pre-#344 collection's upgrade proof.** A
  collection stamped before descriptors existed is recognized by a digest
  over the whole search config, and an unset `freshness` still dumps as
  `None`. That moved the digest for every such collection, with no policy
  declared, and the next publish demanded `--full-refresh`. The legacy digest
  now leaves out fields added after descriptors, `freshness` first: no
  legacy stamp can contain one.

### The star map reaches the source (issue #555 item 7, #678)

- **The map could not say "says who?".** It carried concept frequencies,
  per-period history and document breakdowns, and no way to see one sentence
  behind any of it -- while the project already served exactly that sentence
  through `search_context`. `stel concept-cloud --context-model <model>
  --serve` now writes the artifact and serves it on `127.0.0.1`, and the
  detail card grows a **Show me a sentence** button.
- **The sentence is fetched on click, never baked in.** The bundle (schema
  v6 when this landed, v7 as released with #345's lenses above) carries `source_access: {model}` -- a name, and nothing else from the
  serving side. An artifact shared with someone holds the aggregates it
  always did, and the viewer gates its button on a same-origin probe, so a
  file opened from disk shows no affordance rather than a dead one.
- **It is the governed service answering.** The lookup goes through
  `ContextService`, the same object `stel mcp serve` wraps, so a sentence has
  passed the same authorization and policy filter an agent's would, against
  the same pinned generation, and leaves a query-log row naming
  `stel concept-cloud` as the client. A degraded index is reported on the
  card rather than silently served as current.
- **The card says how it found the sentence.** A concept whose `canonical_id`
  is a declared `vocabularies:` term is fetched scoped to that term, so the
  chunk is one entity linking actually linked to it; a concept no vocabulary
  declares is matched as text, and that weaker claim is labelled as one.
- **Loopback, single-operator, and enforced as such.** The process is the
  principal exactly as over stdio, so the bind address is not configurable; a
  foreign `Host` (DNS rebinding) or a cross-origin `Origin` is refused, no
  CORS header is emitted, and the endpoint answers only for concept ids the
  served bundle contains -- so it cannot be driven as a search proxy by
  anything else that reaches loopback. ADR-0031 records why this shape rather
  than a token in the artifact.

### A LanceDB store keeps a mirror, and a fresh host restores from it (issue #666)

- **A local store had no copy anywhere else.** v0.22.0 let a store declare an
  `identity:` so its bytes could move off a `gs://` URI onto local disk and stop
  paying egress on every read. That left the copy -- the thing a fresh host is
  rebuilt from -- to a `gcloud storage rsync` stel knew nothing about. A LanceDB
  store now takes `mirror:` (a `gs://` or `s3://` URI, or a local path), and
  every successful publish and `stel serving activate` ends by syncing the
  served generation to it. Builds and queries never read the mirror.
- **The copy is files, not rows.** A Lance table is immutable files plus the
  manifests that name them, so the mirror holds the same versions and the same
  indices; nothing is rebuilt there, and nothing is rebuilt on restore. Files
  land before the manifests that name them and the version hint lands last, so
  the mirror is a readable table wherever a copy stops, and a rerun copies only
  what the mirror lacks. Files the primary prunes leave the mirror too, and a
  rebuild's superseded generation is retired from it once the new one is
  recorded.
- **A sync is a reader.** It holds a query lease for the length of the copy,
  which keeps an in-place publish and generation retirement off the collection
  it is copying, and it mirrors a collection only when that collection is the
  generation the serving ledger activated.
- **The ledger records what the mirror holds.** Three nullable columns on the
  serving ledger (`mirror_generation`, `mirror_target`, `mirrored_epoch`), added
  in place to an existing ledger. `stel serving status` now prints a `mirror:`
  line saying whether the mirror holds the served generation, and an
  `identity:` line naming the store's declared identity -- once a store can
  move, its location no longer says which store a command resolved to.
- **`stel serving sync <index>`** retries a sync that failed, or gives an index
  published before the mirror existed its first copy. A sync that fails at the
  end of a publish fails the model and names this command; the publication
  itself stands, still ready and serving.
- **`stel serving restore <index> --target T`** copies the served generation
  from the mirror onto a primary that lacks it -- a fresh host, a lost disk.
  The publication state was in the warehouse all along, so the next run
  reconciles nothing and embeds nothing. It restores only when the mirror holds
  exactly the generation the ledger serves, never overwrites a file the
  primary already has, and checks the generation it produced before reporting
  success.
- `mirror:` requires a local primary `path`, and reaches its bucket with the
  environment's default credentials (Application Default Credentials for
  `gs://`, the AWS default chain for `s3://`). ADR-0030 records why the mirror
  is a byte copy, why a failed sync fails the model, and why the sync holds a
  query lease rather than the publish claim.

## v0.22.0 - 2026-10-09

### A store can be named independently of where it sits (issue #666)

- **A cloud store could not move, so it kept charging for being read.** A
  store's publication state, serving-ledger row and publisher lock are keyed on
  a fingerprint of its *location*, so copying a `gs://` store onto local disk
  produced a store that had never published anything: `stel mcp serve` refused
  it, and the next run re-embedded the corpus. Reading the bucket instead cost
  1.43 TB of egress over two months on one real deployment — about $150, some
  $70 of it per index rebuild — because every process reading it ran outside
  GCP. A store config now takes `identity:`, a stable label that *is* the
  store's identity: the location and its routing leave the fingerprint, so one
  store resolves to one scope whether it is read from the bucket, a local
  primary, or a copy restored onto a fresh host.
- **Declaring nothing changes nothing.** Without `identity:` the fingerprint is
  byte-identical to the one that shipped, down to omitting empty routing.
  `tests/test_store_identity.py` pins the three digests as literals read off an
  unmodified tree, because getting this wrong strands every published index.
- **A label is not a location.** `identity:` takes 1 to 128 characters of
  `[A-Za-z0-9._:-]` starting with a letter or digit, so a pasted URI is refused
  at the profile boundary instead of quietly becoming a third identity. It is
  keyed apart from derived locations, so no label can collide with the
  fingerprint another store derives from a path that spells the same text.
- **An index published before the move brings its rows with it.** `stel serving
  migrate-scope --from-path gs://bucket/lancedb` re-derives the scope the store
  had at its old location — routing included, since the old fingerprint folded
  it in — and moves the ledger row and publication state onto the scope the
  profile resolves now. Still idempotent, and a `--from-path` naming the
  store's current location moves nothing rather than reporting the whole corpus
  as migrated.
- ADR-0029 records why the decoupling lands before the `mirror:` URI #666 asks
  for: a mirror at a second URI is a different store until identity stops being
  the path, so `mirror:` would have had to smuggle this in as a side effect of
  a sync feature.

### The concept cloud says who names a concept (issue #555 item 5)

- **`concept-cloud --breakdown name=model.column`** (repeatable) counts each
  concept's documents by a document-level field from a `document_id`-keyed
  model. The detail card now says how many documents name the concept and
  shows the split: "FERC: named in 300 filings, 71% Utilities, 18% Energy, no
  sector 11%". Counts are distinct documents, the same unit as the new "named
  in N documents" line, so documents with no value are shown as such, never
  folded into a value.
- A document given two different values is refused, as is a field with more
  than 50 distinct values. A breakdown is a categorical document field, not an
  identifier.
- **The bundle is schema version 5.** Version 4 bundles are refused. Re-export
  to upgrade; a bundle without `--breakdown` carries an empty `breakdowns`.
- `--demo` now includes a `section` breakdown.

### The serving catalog reads the declaration the artifact was compiled with (issue #669)

- **The MCP server read `vocabularies:` from the live project file** while the
  entity links it interpreted were published under an earlier one. Editing a
  term's `class:` or `broader`, or renaming it, and restarting the server
  without recompiling and republishing changed which chunks an `entity_scope`
  returned, silently (the known limitation #668 recorded).
- `stel compile`, `run` and `build` now write the project's `classes:` and
  `vocabularies:` into the serving manifest as a `declarations` block, and the
  catalog builds `entity_types` and every scope from that copy. The manifest
  version moves to **3**; a v2 artifact is refused with "run `stel compile`"
  rather than read as declaring nothing. A server started beside a project
  file whose declaration differs from its manifest logs a warning naming the
  remedy.
  [ADR-0028](docs/adr/0028-the-serving-catalog-reads-the-declaration-the-artifact-was-compiled-with.md)
  records why the declaration is persisted rather than fingerprinted, and why
  it is not yet tied to the serving generation.
- **Upgrade note:** recompile once. The downstream Dagster launcher reads only
  `depends_on` from the manifest and is unaffected.

### Embedding reuse is keyed by the text, not by the row (issue #665)

- **An id-space change re-paid for every vector.** Reuse looked the existing
  target up by row id and checked the text hash afterwards, so a corpus whose
  *ids* moved got no hits even though the text — and its
  `embedding_input_hash` — was unchanged. astrolabe's SEC corpus did exactly
  that: an agent_context wrapper hop re-keyed 3.67M chunks onto `context_id`,
  every vector was discarded, and the corpus was embedded about 1.9 times
  (7.78B input characters against a single pass's ~4.1B; ~$195 against ~$100).
  Reuse is now keyed on `embedding_input_hash`, so a re-keyed or re-chunked
  row whose text did not change reuses its vector. The row id is how the row
  is fetched, not how it is found.
- **New text costs no vector read.** The id/hash index is consulted in memory
  before any lookup, so a window of text the target does not hold issues no
  warehouse read at all. The projection those reads pull is almost entirely
  the vector column — 21.3 GiB per lookup job on that corpus (issue #664).
- **Only vectors from this run's configuration are reusable, and that is
  decided when the index is built.** Keying by hash makes the old
  `embedding_input_hash == text_hash` comparison true by construction, so
  `embedding_config_hash` is what stands between matching text and a vector
  built under a different provider, model, dimensions, or implementation.
  The index therefore records a representative row per text hash only among
  rows carrying the current config hash. Without that filter, a target
  holding the same text under two configurations — duplicate text, plus a
  config change, plus a publish interrupted partway — kept whichever row the
  unordered scan saw last, and an old-config row winning that race meant
  paying to re-embed text the target already held a current vector for.
  Filtering at index time also means such a row is never fetched.
- A resumed run's key scan now projects three columns (the id,
  `embedding_input_hash` and `embedding_config_hash`) instead of one. The
  config hash shrinks the index rather than growing it, since stale-config
  rows are excluded. ADR-0026 records what that residency buys, why the
  lookup resolves hashes to ids in memory rather than predicating on the
  hash column, and why retaining a candidate list per hash was declined.
- Fixed while here: `test_a_decimal_id_degrades_to_no_reuse_instead_of_failing`
  passed a record id to a lookup that now takes a text hash, so it asserted
  "no reuse" for a reason unrelated to the DECIMAL keys it exists to cover. It
  takes the row's hash now, and fails again when the guard is removed.
- Also caught by mutation checking rather than by review: the first version of
  the stale-config test listed its rows so that an unfiltered index kept the
  *usable* one by insertion order, and passed with the fix removed. The row
  order is load-bearing and the test says so.

### An incremental MERGE and the embed reuse read are pruned to the batch's layout (issue #664)

- **A MERGE joined only on the key reads most of a wide table.** astrolabe's
  3.67M-row embeddings table (28.5 GiB, partitioned by filing month, clustered
  by `symbol, form_type`, keyed on a hash) billed 4.45 GiB per flush and 4 TiB
  over one backfill; the embed resume's keyed read-back of the same table
  billed 21 GiB per lookup, almost all of it the vector column.
- On BigQuery, when a model declares `partition_by` with a `field` or
  `cluster_by`, the incremental publish now carries the batch's own values on
  those columns in the join — the partition column as a `MIN`..`MAX` range,
  each clustering column as its distinct values — which is the form BigQuery
  prunes on. **A guard proves it safe first:** one narrow join asks whether any
  matched target row lies outside the batch's values (a re-dated filing), and
  the unpruned MERGE runs when one does, so a key never ends with two rows.
  Guard and MERGE are one script, one job.
  [ADR-0027](docs/adr/0027-a-pruned-merge-proves-no-matched-row-lies-outside-the-batch.md)
  records why dbt's unguarded `incremental_predicates` was not copied.
- The embed reuse lookup carries the same predicates per window, built from
  the layout values of the rows it fetches, which the key pass now reads
  beside the id and text hash. Reuse is content-addressed (#665), so a hit is
  often another row under other layout values -- re-keyed, or the same
  boilerplate under another symbol -- and predicates built from the asking
  window's values would have pruned away exactly the rows reuse exists to
  find. Built from the fetched rows, they cannot exclude one.
- A BigQuery read predicate on a `DATETIME` column now binds as `DATETIME`.
  Every Python `datetime` bound as `TIMESTAMP`, which GoogleSQL does not
  coerce to `DATETIME`, so a reuse lookup on a `data_type: datetime`
  partition failed at snapshot open.
- A `transform:` SQL model's pruned MERGE reports its row count from the
  script's own `@@row_count`; the script's parent job carries none, so a
  successful model reported `rows_written=0`. Under `on_schema_change:
  ignore`, a newly selected layout column the target lacks is no longer
  predicated on.
- The key is never repeated as a predicate; a column the batch lacks, has NULL
  in, or (clustering) holds more than 1,000 distinct values of is left out for
  that batch. `transform:` SQL models' MERGE takes the same path. The new
  adapter seam is `layout_pruning_columns`; DuckDB declares none and is
  unchanged.
- **Docs:** a column test (`not_null`, `unique`, …) scans its whole column per
  invocation; on a vector or long-text column that was 20.9 GiB a day.

### An agent can search by declared class and walk the hierarchy (issue #628)

- **"Every central bank" was not an askable question.** `search_context`
  could filter on a model's declared attributes, but an agent wanting the
  documents about a kind of entity had to name each entity string a project
  happened to write. `entity_scope` takes `{"class": "institution"}` for
  every term of a declared class, or `{"term": "Central bank", "expand":
  "narrower"}` for one term and the terms beneath it in the declared
  `broader` hierarchy.
- **Expansion is opt-in and never silent.** `expand` defaults to `none`.
  Every scoped response carries `entity_scope_applied` — the requested class
  or term, the accepted terms, which of them came from expansion, and how
  many readable hits the scope excluded — and every result carries
  `matched_terms`, naming the term it matched and whether that was the
  requested term, a member of the requested class, or one reached through the
  hierarchy. A hit that arrived by expansion is always distinguishable from
  one that matched directly.
- **A scope filters after retrieval**, against the entity links a hit already
  carries, so it adds no warehouse read — and `limit` counts scoped results
  rather than retrieval hits. A scoped request retrieves a *pool* to filter,
  since retrieval truncates its ranking to the limit it is given:
  `candidate_limit` when set, otherwise the default the search would have
  used. The remaining consequence is reported rather than hidden — a narrow
  scope over a broad query can still return fewer than `limit`, and
  `results_excluded` is the signal to deepen the pool. Qualification is
  judged on every link row, not the `max_entities_per_context`-bounded list
  a result carries, so a chunk whose matching term fell past that cap is not
  excluded nondeterministically. ADR-0025 records why this is not a store
  prefilter and what it would cost to make it one.
- **An invalid scope is refused before retrieval runs**, so a request naming
  an undeclared class cannot spend an embedding call and a warehouse read
  first, and its refusal is deterministic rather than whichever error
  retrieval happened to raise.
- While #628 was in development the serving catalog read the *live*
  declaration rather than the one that published the links, so editing
  `vocabularies:` without recompiling could change what a scope returned.
  That was #669, and it was fixed before this release shipped -- see the
  entry above. No released version carries the live-declaration behavior.
- **A scope naming something undeclared is refused**, listing what is
  declared, rather than returning nothing: an undeclared class and an empty
  corpus are different answers. A project with no `vocabularies:` refuses an
  `entity_scope` outright.
- Matching is `(entity_namespace, entity_key)` against `(vocabulary name,
  term label)`, so a link row from a fuzzy or hand-maintained resolver never
  satisfies a scope naming a declared class. `agent_context/v1`'s
  "not an entity-resolution system" scope note is reaffirmed with that
  boundary stated, as the issue asks.
- Additive to `mcp_context/v1` under ADR-0008's precedent: an unscoped caller
  sees exactly the response it saw before.

### A context model's entity types come from the declaration (issue #628)

- **`entity_types` was discovered by scanning, and could fail outright.** The
  governed MCP server read every entity-link row for a model, then every chunk
  those rows named, filtered by what the caller could read -- and refused past
  `max_scan_rows`, so on a large corpus `list_context_models` failed instead of
  answering. A project that declares `vocabularies:` now gets the declared
  labels in constant time, with no scan; one that declares none keeps the
  scanned behaviour unchanged.
- **The field changes meaning where a declaration exists**, deliberately: it
  becomes what the project declares it is about (operator-authored schema, like
  `schema_fields`) rather than what is in the rows a given caller may read. An
  agent can no longer probe corpus contents through it, and a caller
  authorized for nothing still sees the vocabulary.
- **#628 needed no manifest or contract change of its own.**
  `ArtifactCatalog.load` already read the project to find `target_path` and
  discarded the rest; it kept the declaration without a schema change. The
  manifest does move to v3 in this release, for #669 above, which persists the
  declaration into the artifact rather than re-reading the project.
  `context_entity_links` is untouched either way, so `agent_context/v1` does
  not move.
- **A declared hierarchy can now be walked.** `broader` was authored and
  validated (cycles rejected) but nothing could read it. `broader_chain()`
  walks up, `narrower_labels()` inverts it transitively, and
  `labels_in_class()` lists a class's terms -- the groundwork for class
  filtering and hierarchy expansion in `search_context`, which #628 tracks
  separately.
- One rule for reading a link row's declaration, shared by the concept cloud
  and the MCP server (`declared_terms()`), rather than a second copy that
  could drift from the first (issue #661).

### The star map can focus on one concept's constellation (issue #555)

- **"Focus on its constellation"** on a selected concept's card hides every
  concept it is not named with, instead of dimming them, and re-frames the
  camera — dimming shows where a star is; only hiding shows what it names on
  a dense map. The constellation follows the period slider and the min edge
  strength filter. Clicking a neighbour walks the focus to it; clicking empty
  space brings the whole map back.
- **`stel concept-cloud -o` works.** Every example in the reference wrote
  `-o cloud.html`, but the option had only its long form `--output`, so the
  first command a reader copied failed with `No such option '-o'`.

### The concept-cloud page heading is operator-settable (issue #555)

- **`stel concept-cloud` gains `--title` / `--subtitle`.** The page heading and
  browser-tab title were hardcoded to "stel star map", and the subtitle after
  it was always the computed "· `<project>` · N concepts" — that pair names
  the tool, not the map being viewed. Both default to the prior behavior when
  omitted.

### A concept's type comes from its alias table's namespace, not spaCy's label (issue #555)

- **spaCy tagged the same company three different ways.** On the SEC star
  map, AbbVie was PRODUCT, Autodesk was PERSON and Europe was LOC — a free-text
  NER tag, not a declared type. A concept linked through an `alias_table`
  resolver sourced from a declared vocabulary (`aliases: vocab.<name>`) now
  takes its "type" from that vocabulary's name instead, the most frequent
  namespace across its mentions. A concept no vocabulary named falls back to
  the mention's own label, then the entity table's spaCy label, exactly as
  before.

### A segmented search publish into a new collection no longer fails on its first page (issue #658)

- **Every first build and every private generation failed in 0.21.0** when the
  snapshot was a segmented BigQuery read (#614, shipped in #656). The read
  reports its progress at the first page. The publish recorded that progress
  on the collection straight away, but the collection is only created by the
  first write, a few lines later, so the store was asked to restamp a
  collection it had never created. On LanceDB that failed with
  `Table '...' was not found`. An in-place publish over a collection that
  already existed was unaffected.
- The progress now travels in the collection spec until the collection
  exists, and `create_collection` stamps it, so a run that dies after its
  first write still leaves the point a retry resumes from.
- LanceDB's `restamp_collection` opened its table outside the sanitizer, so
  the native "not found" text reached the CLI unwrapped. It now opens inside
  it, like every other store operation, and fails as a `RetrievalError`.
- The bundled DuckDB adapter reports no read progress, which is why the suite
  never exercised this path. `tests/test_segmented_publish.py` gives its
  snapshot a progress report shaped like BigQuery's.
### Reprocess every row without re-paying for it: `--reprocess-all` (issue #655)

- **`--full-refresh` was the only way to force a reprocess, and it drops
  vector reuse.** Recovering from a bad embed publish therefore cost the whole
  corpus again at provider prices -- about 28k Vertex requests on a 3.6M-row
  corpus -- which is why the only affordable fix for the dropped column in
  #653 was editing `stel_state` by hand. `--reprocess-all` on `run` and
  `build` puts every published row back through the stage and keeps what the
  target already holds: an embed model re-reads its own vectors by input hash
  and calls no provider when its inputs have not changed.
- **It ignores incremental state rather than clearing it**, which is what
  keeps the rest working: removals still reconcile (both the warehouse
  anti-join and the Python fallback read the published state), a transform
  stays incremental instead of silently becoming a full replace, and an
  interrupted run leaves the baseline for the next ordinary one. No watermark
  is cleared or forged either -- the unchanged-parent skip simply declines
  itself under the flag.
- **It clears the publish-side filter too, not just the record-side skip.**
  `update_when_changed` normally spares a matched row from being rewritten
  when none of its listed columns moved. A column corrupted by a bad publish
  is outside that fingerprint by construction, so under a forced reprocess the
  filter would discard exactly the row being repaired, and the corruption
  would outlive a run reporting it processed.
- **A `search:` model is unaffected, and `stel plan` says so.** Its publish
  chooses between rebuilding an index and extending it rather than skipping
  per record, so there is nothing for the flag to decline; `--full-refresh`
  remains how an index is rebuilt.
- **The reprocess guard releases an embed model and still refuses an llm
  one.** Reusing a vector costs nothing, so there is nothing left for the
  guard to protect; llm output has no warehouse-side reuse at all, so
  `--accept-reprocess` is still required there.
- **`stel plan --reprocess-all`** prices it first, reporting `changed` with
  every published row instead of the `unchanged`/0 an ordinary plan reports
  for a model whose `code_version` has not moved.
- Refused with `--full-refresh` (nothing to reuse, so the flag would silently
  cost a full corpus) and with `--watch` (every saved file would reprocess
  everything). A SQL transform is unaffected, since it keeps no per-record
  state.

## v0.21.0 - 2026-10-06

### A resumed search publish no longer pays index maintenance on every page (issue #616)

- **Only resumes decayed, and the reason was an order nobody chose.** A fresh
  private generation builds its indices once after the page loop, so its pages
  merge into an unindexed table. A resumed generation arrived carrying the
  indices its earlier attempt had built, and nothing dropped them — so every
  page then maintained them, for the rest of the run. #616 measured per-page
  cost roughly doubling by page 73 of 146 in prod, with memory flat.
- A probe separated the three candidate causes. Over 29 pages, per-page merge
  cost grew **3.60–4.14x with indices present** and **1.09–1.17x without**,
  with table version count rising identically in both — which rules out
  fragment accumulation as the driver. Removing the acknowledgement scan moved
  the ratio 4.14x to 3.60x, so it is a term and not the cause.
- A resume now drops its indices before the page loop and lets
  `ensure_indexes` rebuild them after the last page. Measured 37% faster over
  29 pages, widening with page count: maintenance is per page, the rebuild is
  once.
- **A complete resume does not drop.** With rows already complete and only the
  index build left (#508), dropping first would turn a metadata check into a
  full rebuild — making the cheapest resume the most expensive one.
- `RetrievalStore.drop_indexes` is the new seam, implemented by both in-tree
  stores and abstract rather than defaulted: a store that silently skipped it
  would show the decay with nothing in the code to point at.
  [ADR-0018](docs/adr/0018-a-resume-drops-its-indices-and-rebuilds-once.md)
  records why compaction every N pages was not the answer.

**Worth knowing:** a resumed generation is briefly unindexed, between the drop
and the rebuild. It is always private and never the active one, so nothing
serves reads from it; a run that dies in that window leaves an unindexed
generation that the next resume adopts, drops as a no-op, and rebuilds.
Publication state advances per page and is unaffected.

### Declared domain vocabularies, relation checks and alias tables (issues #625, #626, #627)

- **A label set is declared once.** A `vocabularies:` block names a closed,
  ordered set of terms, each with an optional definition, alternative labels,
  a broader term and a class. A `type: enum` field points at one with
  `values_from: vocab.<name>` instead of repeating `values:`, and the schema,
  the `accepted_values` test and the prompt all read the same list.
- **Relations are checked against a declared pairing.** `classes:` and
  `relations:` declare the entity classes and the (subject, object) classes each
  relation type may hold. A `RelationRule` or `model_assertion` relation type
  that is not declared, or pairs classes it does not allow, fails at compile
  time. A project that declares neither is unaffected.
- **An alias table can be generated from a vocabulary.** An `alias_table` entity
  link takes `aliases: vocab.<name>` and matches each term's label and its
  alternative labels, instead of a hand-maintained table.

### A link option that fails to parse cannot pass compile (issue #649)

- **A malformed `link_entities` option was skipped by the compile-time check.**
  The check caught any parse error and moved on, so a second failure passed
  validation. It now raises. A project-local module at the built-in path is
  also no longer held to the built-in options shape, the same for relations.

### A publish claim from a host without `/proc` is accepted by BigQuery (found by the v0.21.0 live smoke test)

- **Claiming a publish failed on BigQuery from Windows and macOS.** A host
  without `/proc` cannot report its process start time, so the claim bound a
  null where an integer belongs, and BigQuery refused the STRING-typed null.
  The claim now casts the value, so a null stores as a null.

### A BigQuery snapshot read failure's native cause reaches the diagnostics file (issue #634)

- The CLI keeps its generic message for a failed table-snapshot read. The
  native cause now goes to `--diagnostics-file`, so an operator can see what
  failed without the raw warehouse text reaching run results.

### A schema probe is never answered from a cache (issue #653)

- **An embed model published without a column its upstream had gained, and
  recorded itself caught up.** The output schema is read once from a zero-row
  probe, and BigQuery served that probe from its query cache from before the
  column existed -- 51 columns against `get_table()`'s 52 at the same moment,
  seven minutes after the change. `pl.DataFrame(rows, schema=...)` drops keys
  the schema does not name, so every row lost the column in silence while
  state advanced for all of them. The search model downstream then failed on
  the missing column on every rerun, because both skip tiers matched.
- **A freshness-critical probe is now its own adapter operation**,
  `read_table_schema`, and BigQuery answers it with the cache off. The five
  contract probes in chunk, embed and llm use it. Payload reads are untouched:
  the cache is right for a query about the same rows, and disabling it
  wholesale would have made every re-read billable.
- Two probes **inside** the BigQuery adapter had the same bug with a worse
  outcome: the Iceberg paths probe a deterministically named staging table and
  feed the answer to an explicit `CREATE TABLE`, so a cached answer from a
  previous run built the target with the wrong schema.
- **An embed run now refuses to drop a column rather than publishing without
  it**, naming it, at snapshot open -- before the first provider call -- for
  the case where the upstream changes between the probe and the read. A late
  column whose name collides with a generated field (the vector field or an
  `embedding_*` / `embedded_at` column) is refused as a collision rather than
  as a drop, because a re-run cannot fix that one: the generated field is
  written over the upstream value, so the upstream column has to be renamed.
  The collision check the run already made against the probe is made again
  against the columns actually read.
- Not fixed, and tracked separately: there is still no cheap way out of a state
  poisoned by the old behaviour. `--full-refresh` also turns off vector reuse,
  so restoring one string column costs a whole corpus of provider calls.
  Reasoning in `docs/adr/0022`, including why the schema is not widened
  mid-run and why the unchanged-parent skip's content fingerprint is left
  cached.
### A search publish over a large BigQuery table resumes instead of re-reading it (issue #614)

- **A publish longer than six hours could never finish.** The whole read ran in
  one BigQuery Storage session, which BigQuery ends at six hours, so a 3.64M-row
  publish died about halfway every time and each retry re-read from the start.
  A keyed, unfiltered BigQuery read is now cut into segments of 250,000 rows by
  key. Each segment is its own session, and every session reads as of the same
  instant, so the segments are one relation however long the publish runs.
- **A retry continues from the last published segment.** Once a segment's rows
  are all written, the collection records how far the read got, along with the
  instant it pinned. A later run continues from there, reading only the
  remaining segments, if that instant is within 48 hours. Past that the read
  starts over, since time travel may no longer reach it. Predicated reads and
  keyless reads keep the single-session path.

### An incremental publish extends its indices instead of retraining them (issue #619)

- **An index merely behind on rows was rebuilt over the whole collection.**
  LanceDB's `create_index` replaces, so a monthly increment of tens of
  thousands of rows into a 3.64M-row corpus retrained over the 3.64M -- and
  that retrain is the operation that exhausts Lance's memory pool (#636).
  `ensure_indexes` now asks Lance to add the new rows to the indices that
  already exist: measured 8-14x cheaper for a 10,000-row increment onto bases
  of 50,000 to 200,000 rows, with nothing left unindexed either way.
- An index that has to change **shape** still builds from scratch -- a newly
  declared `index:` type, or `search: exact`, which is the absence of an ANN
  index (#461). Nothing is extended where nothing is behind, so an unchanged
  rerun stays the metadata check it was. An extension that fails falls back to
  the rebuild; one that exhausts the memory pool is refused, because the
  rebuild sorts strictly more rows through the same pool.
- **stel prunes table versions for the first time.** The same call collects
  versions older than Lance's default window: a publish never cleaned up after
  itself, and one generation was found holding 395 of them.
- **The in-place build advisory is gone**, because the build it predicted no
  longer happens. The two cases that do build from scratch -- a private
  generation, and a first publish -- still warn before the run spends its time.
- Trade-off, in `docs/adr/0021`: an approximate index that is only ever
  extended drifts from the sample its centroids were trained on, and
  `--full-refresh` is the only retrain. Lance deprecated the `retrain` flag.

**What #619 also asked for, and did not get.** Compacting during the page loop
was declined on measurement: it bounded the table (21 fragments and versions
became 2) but per-page merge cost was identical across a four-fold difference
in fragment count -- 0.04s rising to 0.06s either way -- while adding 2.3x to
the local page wall. #616's per-page decay was already isolated to index
maintenance on a resumed generation (ADR-0018), which explains that curve
better. Serving the unindexed tail was declined as already true: no code gates
serving on `num_unindexed_rows`, readiness is the serving ledger, and the
whole-corpus cost is the read (#614).
### A Lance panic's stderr output is documented as outside the sanitizer (issue #648)

- **Documentation only.** A Rust panic inside LanceDB's native extension
  prints to the process's stderr through Rust's default panic hook before
  any Python handler runs, so that one write sits outside the "native text
  never reaches logs or artifacts" invariant; the exception Python then
  receives is sanitized as before. Reproduced by corrupting a Lance data
  file: the observed text carries the thread name, the crate's source
  location and the panic message, not the store path. Recorded in AGENTS.md,
  the `--diagnostics-file` reference and ADR-0020 (which amends ADR-0012) so
  the gap is known rather than rediscovered; a pin asserts the store still
  sanitizes a panic-born error.

### A refused `search_context` call logs who was turned away (issue #622)

- **Every refusal in `stel_mcp_query_log` had `principal_id` NULL**, while a
  served call from the same client seconds earlier carried its principal: all
  61 `capability_unavailable` rows from the `sec_chunk_search` outage said
  "someone". Identity is not authorization: the row now records the subject
  identity resolved to, for every tool's refusal rows, and claims nothing
  about what they may read -- `tenant_id` stays null, because it comes from
  the policy filters a refusal never compiled. A request refused *because*
  identity did not resolve is `missing_principal`, which was never logged, so
  a null principal on a logged refusal now means the resolver had no answer.

### Concept-cloud nodes say what a declared vocabulary states they are (issue #629)

- **A concept's node can now carry its declared class, definition and broader
  term.** A vocabulary term may declare `class:`, validated against the
  project's `classes:`; a concept whose canonical id is that term gets the
  class, the term's `description:` as its definition, and its `broader` term.
  Nothing undeclared is inferred, and a concept two vocabularies describe
  differently carries none of the three.
- **The bundle is schema version 4.** Version 3 bundles are refused rather than
  read as current. The new keys are absent from undeclared concepts, not null.

### An index build that cannot allocate is not retried, and the pool is sizable (issue #636)

- **A BTree build over 3.64M keys failed deterministically and stel retried it
  three times.** Lance sorts the whole key column through a DataFusion memory
  pool, which is neither of the caches `lancedb.Session` exposes. Exhausting
  it raises `Resources exhausted` -- as a plain `RuntimeError`, like every
  other Lance failure -- so three fast retries with backoff looked reasonable
  from outside while being unable to succeed. It cost a publish on 2026-09-13
  and a `serving activate` on 2026-10-02.
- `Resources exhausted` from that pool is now classified and surfaced on the
  **first** attempt, with a message naming the pool, `LANCE_MEM_POOL_SIZE` and
  the new store setting. Anything that is not a pool refusal keeps the #491
  retry budget.
- `memory_pool_size_mb` on the `lancedb` store sets `LANCE_MEM_POOL_SIZE` for
  the process, which is the only lever the library offers. An operator's own
  value is never overwritten, and leaving it unset changes nothing.
- The native text is read to classify and still never copied into the failure
  or a log, which is the `_operation_failed` contract (#490).

**Two corrections to #592's comments, now that the pool is understood.** It is
not "fixed at 100 MB": 100 MB is what the *merge* path reported, while an index
build on the same container and library version reported ~33 MB, so the figure
is per-operation. And it is not "unreachable from configuration" -- the
environment variable above reaches it. `MERGE_PAYLOAD_LIMIT_BYTES` stays at
64 MB, which #592 measured directly against the merge path (a 91.8 MB payload
succeeded there), so that ceiling is unaffected.

**Also worth revisiting:** #598 reads the 2026-09-13 failure as a generation
left physically unsound by a build that died mid-index. On this evidence the
build never allocated at all, so it committed nothing -- the adoption check
#598 asks for may still be worth having, but this was the incident behind it.

### The serving ledger says who holds a publish claim, and how long since they were heard from (issue #621)

- **`publisher: active` was all `stel serving status` could say about a
  process dead for forty minutes.** After a host crash killed a publish, the
  claim recorded only when it was acquired, so deciding whether `recover
  --owner-terminated` was safe took a five-step hunt entirely outside stel.
  The claim now records the publisher's host, PID, process start time and an
  operator-supplied label (`STEL_PUBLISHER_LABEL`, for an orchestrator run
  id), and the page loop touches a heartbeat once per page. `serving status`
  prints them as the `publisher:` line with the heartbeat's age, and
  `recover`'s refusal names them.
- **`recover` may proceed without `--owner-terminated` in exactly one case:**
  the row names a publisher in this PID namespace on this kernel boot whose
  PID and start time match no running process, which is provable from
  `/proc`. A matching hostname is not enough: two containers can share one. Everywhere else the
  confirmation stays required and the refusal is informed. Heartbeat age is
  shown and never acted on: the index build after the last page has no page
  to beat on and is not dead. ADR-0019 records the alternatives.
- Six nullable columns join the serving ledger, added to an older ledger the
  way `active_collection` was. One DML per page on the publish path; it
  doubles as the fence check.

### A degraded search index tells its readers, not just its operator (issue #617)

A failed republish keeps serving the last good generation rather than going
dark (#624, issue #617 asks 1 and 2), but nothing told a *reader* it was
getting a stale answer instead of a fresh one — `search_context`'s response
and `stel search`'s output looked identical either way, and a degraded index
with zero matching hits could not be told apart from a healthy one with none,
since the signal lives on the query lease, not on the hits.

`search()`'s return gained a `SearchOutcome` wrapper (`results`, `degraded`,
`safe_error_code`) in place of a bare list. `search_context` carries the same
two fields at the top level of its `mcp_context/v1` response — additive, per
the precedent [ADR-0008](docs/adr/0008-mcp-hits-carry-declared-attributes.md)
set for the `attributes` field, not a v2 — and `mcp_query_log` gained
`served_degraded`/`served_safe_error_code` columns alongside the existing
`served_generation`. `stel search` prints the same warning `stel serving
status` already does, to stderr so `--output json` stays a plain array on
stdout.

Ask 3 of #617, the one PR #624 deliberately left open. The CLI's own
`--output json` array shape is unchanged; only the MCP response and the
query log gained fields.

### A long publication phase reports progress another process can read (issue #635)

- **`serving activate`'s re-stamp phase ran for ~2.3 hours with nothing to
  watch.** `serving status` showed the *previous* publish's `rows:` counts and
  `status: publishing` for all of it, so the only way to tell the command was
  alive, or how far along, was `region-us.INFORMATION_SCHEMA.JOBS`.
- The ledger gains a nullable `progress_note`, written per batch by the
  re-stamp phase and rendered by `stel serving status` as
  `progress: re-stamped N of M records`. The ledger rather than a log line
  because the question was being asked from a second terminal.
- A per-batch log line comes with it, through the same `Heartbeat` the chunk
  and SQL paths use (#469, #573), for whoever launched the command.
- **The note cannot outlive its publication.** The one shared completion write
  clears it, so a note on a `ready` scope is impossible rather than merely
  unlikely, and `serving status` prints the line only when one is present.
- Writing it is best-effort and fenced: a publisher whose authority was
  reassigned cannot narrate over the one that replaced it, and a warehouse
  that rejects the note logs a warning rather than failing the publication it
  describes. Losing the fence is still discovered by the next
  `verify_publish`, which is the call allowed to stop the work.

**Upgrading:** the `progress_note` column is added to an existing ledger by
the same `ALTER TABLE` path that added `active_collection` for #355. Nullable,
so nothing already recorded changes meaning.

### An absence probe that names a scope, for the activate re-stamp (issue #635)

- **This does not reduce the phase's BigQuery bytes.** It was first described
  as removing ~75% of them; that was wrong, and the description is corrected
  here rather than left standing. Deciding which of the serving scope's
  records the generation lacked used a per-batch
  `record_key IN UNNEST(...)` over the generation slice (~514 MB) beside the
  walk's own page query over the serving slice (~453 MB). The anti-join is now
  inside the page query -- which is submitted *per page* -- so both slices are
  still scanned per batch, and `LIMIT` does not reduce bytes processed. What
  it removes is one query *job* per batch, which is round-trip overhead.
- `StateScopeAbsenceProbe` lets `state_page_reader` restrict an ordered walk
  to keys absent from **another scope** of the state table, with the warehouse
  evaluating the anti-join. The existing relation form (`StateAbsenceProbe`,
  #428) is unchanged: probing the state table through it would have asked
  "absent from the whole table", so a key held under any other model or target
  would wrongly have counted as known.
- **Absence is still resolved in the warehouse, not in memory.** Holding one
  scope's keys and comparing locally is what #428 moved *out* of Python, and
  `docs/architecture/bounded-memory.md` prices a 3.6M-row key domain at
  370-740 MB against the bounded-residency invariant (#153).
- The probe reads the same immutable snapshot as the walk, so records
  activation writes into the generation as it goes cannot make later pages
  skip rows earlier pages just recorded.
- **A correctness fix that was never about cost:** the fill phase may only
  take keys the generation never recorded. A row the interrupted build
  rewrote carries its own newer fingerprint, and the serving scope's older
  record would have made the next incremental run republish a row that was
  already current. Nothing pinned that before.

**Still open on #635:** why a trailing-column range predicate does not prune
when `record_key` is already the last clustering column -- which is what both
a materialising fix and the keyset walk's own cost depend on.

### A failed model's run-log row says what it did (issue #623)

- **A six-hour, 1.8-million-row search publish that failed was logged as
  `kind=unknown`, zero rows, zero seconds, with the invocation's
  timestamps.** The run log is where an operator looks after an incident,
  and for failures it said the model had not run. The runner now builds the
  failure row from the configured kind, the model's own `started_at`/
  `completed_at` and `duration_seconds`, and the counters the stage reached
  before it raised, carried across the error boundary as
  `RunError.progress` the way `RunError.metrics` already carried timings.
  The search publish reports pages written and rows inserted/updated.
- **`run_results.json` rows gain `started_at` and `completed_at`**, the
  model's own span, and the run log's `started_at`/`completed_at` columns
  now carry it too; a `skipped` row, which the runner never started, keeps
  the invocation's.
- **`manifest.json` named every search model `kind: unknown`**: the
  manifest derived kind from a hand-kept if-chain with no `search` branch.
  It now uses the same `kind_label()` run results and `stel ls` do.

## v0.20.0 - 2026-10-02

### `stel serving activate` serves a complete generation without re-reading the corpus (issue #615)

- **A generation holding every row sat unserved for three weeks, with no
  command able to activate it.** A 3,644,778-row private generation was in
  the store, an index refresh away from serving; the ledger named nothing;
  and the only path to activation was a publish that re-read all 146 pages
  from BigQuery, which could not finish inside the six-hour read session
  (#614). ADR-0005 had declined an activate command in favour of automatic
  resume, on the grounds that resume activates only what validates. Resume
  is right whenever it can finish; this is the case where it cannot.
- `stel serving activate <model> --generation <collection> --rows-verified`
  activates a physically complete generation from the publication state stel
  recorded for its rows. It reads only the upstream's schema and row count.
  Before claiming anything it refuses a collection that is missing, carries
  another configuration's fingerprint, or holds more rows than the upstream.
  Under its claim it assembles the generation's state (its own scope's
  records, filled from the serving scope for keys it never recorded),
  re-stamps every record at the current `code_version`, and refuses if that
  state names more rows than the collection holds or a 1,000-key sample of it
  is absent from the collection. Then it builds missing indices, swaps the
  state into the serving scope and activates. A late refusal is recorded as a
  failed publish and leaves whatever was serving still served.
- **A shortfall is reported, not refused.** A collection behind the upstream
  (new filings embedded since its last complete write), or holding rows its
  state does not describe (a page whose slices committed before its state
  advanced), is activated and the gap printed on a `pending:` line; the next
  incremental run publishes the one and re-checks the other. Refusing would
  have sent the operator back to a corpus-reading resume to add a few hundred
  rows, and a growing corpus would have refused every activation attempted
  hours after the generation was written. State naming rows the collection
  does not hold is still refused outright.
- **Rows the state does not describe are marked, not left unknown.** Stale
  discovery enumerates state keys absent upstream, so a collection row with
  no state whose upstream key was later deleted would never be found again
  (review finding on #630). Activation walks the collection's ids and records
  each such row under the marker fingerprint `unverified-by-activation`; the
  next run re-upserts the row if its key still exists upstream and deletes it
  as stale if not. The walk runs on every activation and doubles as the
  exhaustive membership check: a state key the collection does not hold is
  now refused however the counts happen to balance, where the 1,000-key
  sample alone could miss it. The `pending:` line's upstream figure is worded
  as the net row-count difference it is, since deletions and insertions
  cancel in it.
- `--rows-verified` is the one assertion the command cannot check: that the
  collection's rows are what the current code would publish, so re-stamping
  their state as current is correct. True after a hash-only `code_version`
  change such as #607's; the next incremental run reconciles against the
  upstream regardless, so a wrong assertion costs one cycle of stale rows.
- New store methods `count_present(collection, record_ids, id_field)`, the
  membership probe the sample check uses, and
  `iter_record_ids(collection, id_field, page_size)`, the bounded id stream
  the marker pass walks. LanceDB and DuckDB implement both; the conformance
  suite pins that every id is streamed exactly once.
- ADR-0017 records the decision and amends ADR-0005.

### A failed in-place publish keeps serving the generation it was updating (issue #617)

- **One failed incremental publish took a ready index offline for three
  weeks.** `sec_chunk_search` answered every query with
  `capability_unavailable` from 2026-09-27 while the generation that had
  served it sat intact in the store. Each weekly incremental publish writes
  in place into the live generation, and ADR-0001 made that path fail closed:
  the claim cleared `active_generation` and a failure left it cleared, on the
  reasoning that an in-place failure "may have corrupted what was live". For
  LanceDB that was never possible -- each `merge_insert` slice, delete and
  index build is one Lance transaction over an immutable prior version, and
  stel never discards prior versions while publishing -- so the index was
  refused on a precaution against damage that cannot occur, until a publish
  succeeded, and none could.
- A store now declares `INTERRUPTION_SAFE_MUTATION` when an interrupted
  in-place write leaves its collection readable with every row either wholly
  old or wholly new. LanceDB and DuckDB declare it. On such a store an
  in-place publish keeps the activation pointer through its claim, a clean
  failure retains it and the scope goes `degraded` rather than `failed`, and
  `stel serving recover` after a crash serves on from it. A failed republish
  is a staleness event: the publication state already says which rows the
  next run republishes. A store without the declaration keeps ADR-0001's
  fail-closed behaviour unchanged.
- **New ledger status `publishing_in_place`.** An in-place publish still
  excludes readers for its duration (ADR-0003), and with the pointer kept the
  status is what records that: readers see the same retryable "reconciling"
  refusal as before. `publishing` now means only a private-generation build,
  which readers run alongside. Anything that pattern-matches ledger statuses
  has a new value to handle.
- **`stel serving status` and `stel serving recover` say what is served.** A
  new `serving:` line names the generation and collection a reader gets, says
  when it is degraded and by what, and says "nothing" in words -- with why --
  where the fields alone showed two dashes.

### A BigQuery table-snapshot read failure's native cause now reaches `--diagnostics-file` (issue #614)

A BigQuery Storage Read API session has a 6-hour maximum lifetime; a search
publish's page-reading loop held one open for its entire run and failed once
a corpus pushed past that wall. The failure was already reported safely --
sanitized to `BigQuery table snapshot batch read failed`, retried from the
same resumable generation -- but nothing told an operator *why* it failed, so
every retry restarted the page loop for no better reason than the last one.
The native exception now reaches `--diagnostics-file`/`STEL_DIAGNOSTICS_FILE`
(ADR-0012), the same channel LanceDB operation failures already use, letting
an operator tell a read-session expiry from any other mid-read failure
without any native text reaching `run_results.json` or the CLI. The deeper
fix -- not re-reading pages a resume already covered, or reopening the
session per page against a pinned snapshot -- needs its own design pass and
is not part of this change.

### `concept-cloud` shows what changed between two periods (issue #555)

A single frozen view of a multi-year map answers "what is always here", not
"what is new" — and for a risk-factor map built from 10-Ks, the arrival and
departure of concepts across filing years is usually the actual finding
(Ukraine and inflation entering in 2022, COVID-19 fading by 2024). A
**"Compare periods"** control, shown whenever a bundle carries two or more
periods, picks any two and ranks what moved between them: concepts that
entered, concepts that left, and the biggest movers by mention count.
Clicking a row opens that concept's card and moves the camera to it, reusing
the same selection path the search box already uses (now shared between the
two rather than duplicated).

Viewer-only: the ranking reads `by_period` counts the bundle has carried
since the time axis shipped (#553), so there is no export or schema change.
Independent of the existing period slider, which still picks one moment to
look at rather than two to compare.

### A no-op incremental run skips the parent scan it already knows is pointless (issue #573)

A nightly run whose source had not changed still cost 5m40s across 6 models,
137s of it a search index publishing nothing: every model already knew its
input was unchanged, but each still opened and scanned its full parent to
rediscover that. An earlier attempt at a same-invocation signal ("my parent
wrote 0 rows this run") was built and reverted after this repo's own test
suite proved it unsound -- an upstream table edited directly, or a publish
failure rolled back after its parent had already committed, both left a
child's state stale in ways a same-run signal cannot see.

A model now skips the scan only when a **sync watermark**, persisted across
runs, proves it is caught up by two independent signals, both re-derived
fresh every time rather than trusted blindly:

- **`state_generation`** -- cheap, one aggregate query over `stel_state`: a
  row count and the most recent `last_run_at`. Catches a real code or cascade
  change, and a real deletion (row count drops even though no surviving row's
  own timestamp moved -- the gap a timestamp-only signal would have missed,
  caught by this change's own regression suite).
- **`table_content_fingerprint`** -- the authoritative confirmation: a
  warehouse-side aggregate hash over the parent's actual current rows. This
  is what closes the gap the first attempt could not: a direct
  `UPDATE`/`DELETE`/`ALTER TABLE` against a stel-managed table, which
  `stel_state` never observes. The cost is real -- a full scan of the
  parent, computed server-side rather than pulled into Python, not free --
  paid once per eligible model per run: to confirm a skip, or, whenever real
  work happens for any reason, to record a fresh watermark afterward, since
  a model that never records one could never engage the skip at all.

Both signals must match what the model recorded as of its own last
**successful** publish; losing a watermark write costs one missed
optimization next run, never a wrong one. A state-table migration (the v1 to
v2 shape change) invalidates every watermark in the warehouse in the same
pass, since a migrated row's fingerprint was keyed on a different grain than
the model that now owns it might need, and no model may trust a watermark
recorded before its own state could have changed shape.

`search:` models are excluded: a search publish also sweeps stale retrieval
generations inline, a side effect this must not suppress. `ml:` and `eval:`
are excluded as not fitting the same state-scoped-by-model-name contract the
checks read. The skip records a `run_log` row like any other, `status:
unchanged`, with `documents_skipped` reporting the real published count.

## v0.19.0 - 2026-09-21

### A fitted model's identity no longer depends on the machine's thread count (issue #600)

- **`test_kmeans_is_deterministic` was not flaky; what it measured was.** It
  failed under a full suite and passed alone. The clustering never changed --
  labels, centroids and silhouette were identical run to run. `inertia` did,
  by one ULP: it is a reduction over the matrix, and the order of that
  reduction follows how many threads the BLAS/OpenMP runtime used. Measured
  on the test's own fit, `0x1.da28f795400edp-3` under one thread, `...eep-3`
  under two and `...efp-3` under four. `artifact_version` hashes the
  metadata, so one ULP gave the same fitted model three identities.
- Reproduced in one process by setting the thread limit with `threadpoolctl`
  between two fits, which is how the regression test pins it rather than by
  re-running until it fails.
- Fitted float metrics are now kept to 12 significant digits as they enter
  the artifact and the run result -- the same treatment the centroids have
  always had (`round(float(v), 6)`); metrics were the gap. float64 carries
  ~15.95 significant digits, so this removes the noise and no digit anyone
  reads.
- **No existing artifact is affected.** The rounding happens when an artifact
  is written, never when one is verified, so a model fitted before this change
  keeps its identity and loads without a refit. That placement is pinned by
  its own test, because rounding inside the hash instead would look tidier
  and would declare every fitted model on disk stale.

### Tuning a search model's publish page no longer rewrites the corpus (issue #587)

- **`batch_size`, `on_index_change` and `index_options` were in a `search:`
  model's `code_version`.** The docs said they were not, and the descriptor
  already excluded them, but the hash took the whole block. Lowering
  `batch_size`, the fix for a publish that could not allocate its page
  (#592), reclassified all 3,644,778 published rows of a production model as
  changed: a five-to-six-hour full republish for a change that cannot alter
  one stored row, charged at the exact moment the publish was already broken.
  `refine_factor`, the field the issue was filed against, was already
  excluded; pinned now rather than assumed.
- A `search:` model's `code_version` is now built from the descriptor's own
  semantic projection plus `store` and `collection`, through one function, so
  the two cannot drift. Routing stays in deliberately: state that said
  "published" against a collection the rows were never written to would
  leave the new one empty. A contract test lists the fields the hash reads,
  so adding one to `SearchConfig` is a decision with a named cost rather than
  a surprise republish on upgrade.
- **Upgrade note.** Every `search:` model's `code_version` changes once with
  this release, so `stel plan` will report every published row as changed
  and the next publish rewrites the collection. There is no way to change
  what the hash reads without this. If you are lowering `batch_size` for
  #592 anyway, do both in the same publish and pay once.

### `STEL_DEBUG_PROVIDER_ERRORS` now emits something (issue #599)

- **The switch was inert under every combination of flags.** Its nine call
  sites are guarded by `provider_error_debug_enabled() and
  log.isEnabledFor(logging.DEBUG)`. The operator controls the first; the
  second is false whenever the CLI configures logging, because `-v` is capped
  at INFO by design and the documented hatch -- attach your own handler -- is
  reachable only from in-process Python, while every orchestrated run is a
  `stel build` subprocess. Setting the variable produced silence, with nothing
  to indicate it had not taken effect.
- **`--diagnostics-file` did not quietly cover it either**, which is the part
  worth knowing: that file's filter takes records carrying an `exc_info`, and
  these carry none *because* `redacted_exception_text` exists so native text
  never rides along. With both switches set the branch fired and the record
  was then dropped.
- The variable is now sufficient on its own. It raises the `stel` logger to
  DEBUG itself and installs a stderr channel scoped to these records; with a
  diagnostics file configured they go there instead, so diagnostics stay one
  artifact. What it discloses is unchanged -- exception types, stel frame
  locations, an external frame count, never native text, and nothing at all
  unless you set it. ADR-0014 records the four options and why this one;
  ADR-0012 is amended where it said this channel was out of scope.

### CI runs the suite across every core and keeps per-test results (issue #603)

- **CI spent 186 of its 200 seconds in a single-process pytest on a four-core
  runner.** #518's tiers made the local loop fast; CI never picked up the same
  lever. Measured serially on four cores: the fast tier 66s, the e2e tier
  183s, the whole suite 248s. Under four workers with files kept together the
  whole suite ran in 90s with the same result set, so nothing depends on
  cross-file ordering.
- CI now runs `pytest -n auto --dist loadfile` and uploads the run's JUnit
  XML as an artifact, so an order-dependent or flaky test becomes a history
  rather than an anecdote. `pytest-xdist` joins the dev group; AGENTS.md names
  `-n auto` as the local option beside the fast tier and refreshes the tier
  numbers. Nothing about which tests run changes: a per-PR selector was
  considered and ruled out for a single-package project whose runner imports
  nearly everything, and docs-only path filters are unsafe because tests read
  docs as fixtures.

### `classic_ml` naive-Bayes fitting no longer holds the whole corpus in memory (issue #585)

Same shape as #584 (the text vectorizer in `text.py`), found while
investigating it: `_fit_naive_bayes` built a `list[list[str]]` of every
document's tokens up front. Unlike `_fit_vectorizer`, this one genuinely needs
the corpus twice — `vocab_set` must be known before the second pass can filter
class-token counts to it — but each pass still only needs one document's tokens
at a time. It now re-analyzes per row in each pass instead of reusing a stored
`doc_tokens` list, doubling analyzer calls (already true of the vectorizer's
`fit`/`transform` split) but never the resident tokens.

### A merge page is bounded by bytes, so a large `batch_size` cannot exhaust LanceDB's pool (issue #592)

- **A row count governed a byte limit, and killed two weekly publishes.**
  `merge_insert` reserves its whole payload for the join build side, out of a
  pool fixed at 100 MB in lancedb 0.34.0 and not reachable from configuration.
  `batch_size` counts rows, and row size varies with text length. Measured
  against the live 3.6M-row collection, 20,000 rows fit at 91.8 MB and 25,000
  asked for 111.7 MB — one run died after writing for 4h55m, the next on its
  first page.
- `LanceDBStore.upsert` now splits the Arrow payload into slices of at most
  64 MB and issues one `merge_insert` per slice. The slice size is **measured
  rather than averaged**: a count derived from the mean row size can still
  overshoot, which is the assumption that caused the failure.
- **`batch_size` keeps counting rows, and keeps its meaning.** It is passed to
  four places — the upstream snapshot, the reconciler, generation activation
  and the store write — and three of those are BigQuery state paging where
  rows are the right unit. Redefining it would change all four to fix one, and
  would put a LanceDB-specific constant in user-facing config.
  [ADR-0013](docs/adr/0013-a-merge-page-is-bounded-by-bytes-in-the-store.md)
  records that, and why bisect-on-failure was not made the primary mechanism.
- No new configuration. The failure was a knob calibrated in a unit the
  operator could not observe; the fix is not another one.

- **The capability model now matches what the store actually proves.** A split
  page is several Lance transactions, so LanceDB no longer claims
  `ATOMIC_BATCH_MUTATION`; it claims the new `EXACT_MUTATION_RECEIPTS`
  instead, which it earns by confirming every id it was handed is durably
  present before returning a receipt. `docs/architecture/semantic-retrieval.md`
  has always specified those as two acceptable proofs — "exact per-ID durable
  outcomes *or* ... an all-success atomic receipt" — but the enum carried only
  one and preflight demanded it outright. Preflight now accepts either, and a
  store proving neither is still refused. DuckDB is unchanged and still claims
  atomicity, because its batch really is one transaction.

**Worth knowing:** a page is no longer a single Lance transaction. That is
safe under the contract the publish loop already relied on — state advances
only after the write lands, so a slice that fails leaves the page unadvanced
and the next run republishes it whole, which `merge_insert` on the id absorbs.
Page count is unchanged, so the BigQuery round trips `batch_size` was tuned
against are unaffected. A custom retrieval store that advertised only
`ATOMIC_BATCH_MUTATION` keeps working; one that advertised neither proof was
already being refused.

### Dependencies

- `anyio` 4.13.0 → 4.14.2 (CVE-2026-63374, CVE-2026-64847) and `soupsieve`
  2.8.4 → 2.9.0 (CVE-2026-85999, CVE-2026-86000), both transitive, both at
  the fixed release and nothing else moved. `pip-audit` gates CI, so the
  advisories publishing turned every branch red; carried in #595 because it
  was the branch open when they landed.

### `stel[all]` carries the `mcp` extra's token-verifier floors (issue #597)

- **The everything-install was the one that trusted someone else's dependency
  graph.** The `mcp` extra declares `pyjwt[crypto]>=2.10` and `httpx>=0.27`
  beside `mcp` itself — the JWT/JWKS verifier (#392) and the RFC 7662
  introspection verifier (#464) — precisely because a feature that
  authenticates callers should not depend on what `mcp` happens to require.
  `all` carried `mcp` and neither floor, so `stel[all]` got its verifiers
  transitively. Latent, not live: `mcp` 1.28.1 requires both above stel's
  floors today. It breaks the day `mcp` drops, loosens or lowers either one,
  and the failure lands on the path whose failure mode is a caller who should
  have been refused.
- `all` is hand-maintained, so it drifts silently — this gap was the proof.
  `test_the_all_extra_is_a_superset_of_every_other_extra` now fails when any
  extra declares a requirement `all` does not, naming the extra and the
  missing lines. `docs/reference.md` already described `all` as "every
  optional feature above"; the metadata now says so too.

### `classic_ml` text vectorizing no longer holds the whole corpus in memory (issue #584)

`_fit_vectorizer` and the feature-extraction transform path in
`classic_ml/text.py` each built a `list[list[str]]` of every document's
tokens before doing anything with them — on a 4.55 GiB / 19,827-document
corpus, a measured 51.4 GiB peak, which OOM-killed a 26 GiB container. Both
call sites only ever need one document's tokens at a time (`_fit_vectorizer`
folds each into a running `Counter`; `_feature_rows`/`_hashed_feature_rows`
already processed one row at a time), so both now analyze and discard a
document's tokens per iteration instead of materializing the corpus first.
`max_features`/`min_df`/`max_df` do not bound this — pruning happens after
the corpus would already be resident — so this was not a tunable, only a fix.
This is the fifth incident in the #414 series, and the first in the `ml`
model kind, which that series' audit did not reach.

### A sanitized failure's native detail can reach the operator who asked for it (issue #590)

- **The cause of a store failure was written where nothing could read it.**
  `_operation_failed` keeps the operation, the step and the native exception's
  type and drops the text, correctly: LanceDB quotes object-store URIs and
  response bodies verbatim and the message reaches `run_results.json`. The
  full exception went to a DEBUG record, and `-v` is capped at INFO by design.
  The documented hatch, "attach your own handler", exists only for an
  in-process caller; every orchestrated run is a `stel build` subprocess, so
  two production failures of one model stopped at
  `[RuntimeError] (code=lancedb_index_failed)` with no way to learn more.
- `--diagnostics-file PATH` on `run`, `build`, `plan`, `eval`, `search` and
  `concept-cloud`, or `STEL_DIAGNOSTICS_FILE=PATH` for an orchestrated run,
  appends every record carrying an exception, and every warning, to that file
  with its native message and traceback. Nothing else changes: the CLI,
  `run_results.json`, the `-v` stream and any log capture stay as sanitized
  as before, and while the file is configured the `stel` logger stops
  propagating so a parent handler cannot receive what only the file was meant
  to. The file is created on first write, readable by its owner only, and a
  `run` or `build` failure that wrote to it names it in the error message.
- Covers what stel logs natively before sanitizing: store operations and
  index-build retries, document fetch and extraction, transform code.
  Provider errors are sanitized before any logger sees them and keep their
  own allowlisted hatch, `STEL_DEBUG_PROVIDER_ERRORS`. ADR-0012 records why
  this and not a DEBUG level, a cause classifier, or the cause chain.

### A grant can permit a range, not only a literal (issue #582)

- **Date-range entitlements had no representation.** A tier was meant to select
  "which context models, which signal families, which date ranges"; grants
  compiled only `EQUAL`, `IN` and `ARRAY_CONTAINS_ANY`, so the third was not
  expressible — even though `SearchFilterOperator` already defines `lt`/`le`/
  `gt`/`ge` and both retrieval stores compile them.
- An ordered policy attribute can now be granted as a closed interval:
  `stel grants grant <subject> filing_date --interval 2024-01-01/2025-12-31`.
  `..` marks an open end. Both bounds are inclusive, and an unbounded side
  contributes no filter rather than a sentinel.
- **A subject holds at most one interval per attribute, and no one-sided
  bounds exist.** Both are deliberate. Search filters are combined with `AND`,
  so two intervals would narrow to their overlap rather than permit either;
  and two one-sided rows meant as a window would OR into *everything* — a
  total over-grant that reads like a narrowing. The closed interval is the
  only range primitive because it cannot be written that way.
  [ADR-0011](docs/adr/0011-an-entitlement-interval-is-one-row-and-one-attribute.md)
  records the alternatives and what would have to change to support a union.
- Intervals are validated when granted, not when queried. A typo that parsed
  at write time and failed on the serving path would surface as a refused
  caller with no obvious cause, hours later.
- `can_read` applies the interval too. It is the second look that catches a
  store ignoring a filter, so a recheck that only understood equality would
  admit exactly the rows a range filter was meant to exclude.

**Upgrading:** the grants relation gains a nullable `operator` column. A
relation written by an earlier stel keeps working untouched — null means `eq`,
which is what every existing row already meant — and any `stel grants` command
widens it with an `ALTER TABLE`. Numeric intervals are not supported yet:
bounds compare as strings, which is correct for ISO dates and timestamps but
not for numbers.

### The grants relation keeps a history of who changed access, and when (issue #580)

- **A hard delete leaves only the present tense.** #577 made revocation a row
  removal, which keeps the request-path grant read a plain equality scan — but
  it also meant nothing could answer who was entitled to what last month.
  `stel grants history` answers it, from an append-only log written beside the
  grants relation and named off it (`stel_grants` → `stel_grants_audit`).
- Every change that changed something is recorded: the action, subject,
  attribute, value, rows affected, target and an actor. Changes that changed
  nothing are not — re-granting what a subject already holds, revoking what
  matched no rows, clearing an identity that was not set. `identity set` is
  always recorded, because it rewrites the row every time.
- **This log is not best-effort, and that is a deliberate break from the other
  two.** The run log and the MCP query log may never fail the thing they
  describe, because a log is observability. An audit trail is not: one that
  silently drops rows has holes exactly where the warehouse was struggling,
  and still reads as complete. `write_audit_rows` raises where `write_rows`
  warns. It is written *after* the statement, so the error says the change was
  applied and the two are now out of step — the operator needs both facts.
- **No flag turns it off**, for the same reason: a switch that disables the
  record is a switch that makes the record untrustworthy. The relation is
  created on first write, so there is nothing to set up.
- `STEL_GRANTS_ACTOR` names the actor; otherwise the OS user is recorded. It
  is **advisory** and labelled as such wherever it is shown — anyone who can
  run `stel grants` can set it, exactly as they can write the relation. It
  distinguishes actors, it does not authenticate them.
- `stel grants grant` now reports when a subject already held what was
  granted, rather than reporting an idempotent no-op as a change.

### `stel grants` writes the relation the governed server authorizes from (issue #577)

- **The grants relation had a reader and no writer.** `WarehouseGrantStore`
  has resolved a caller's policy from an operator-owned
  `(subject_id, attribute, value)` relation since #396, and #576 made it
  possible to turn warehouse-identity enforcement on — but nothing created
  that relation, wrote a row, or removed one. Production access control was
  administered by hand-written SQL, and stel, the enforcement point, could not
  report on its own policy.
- `stel grants list` / `show` / `grant` / `revoke`, plus
  `stel grants identity set` / `clear`. The relation is created on first use.
- **`grant` is idempotent** and `revoke` reports how many rows matched. Zero
  matched rows usually means a typo in the subject, which otherwise looks
  exactly like a successful revocation.
- **The reserved `warehouse_identity` attribute gets its own commands and is
  refused by the generic path.** It names the principal a read connects as
  rather than a value to filter rows by (ADR-0010); reaching it through
  `grant`/`revoke` would give one row two meanings, so an operator removing
  what looked like a filter value would silently change a connection identity.
  `identity set` replaces rather than appends, because a subject holding two
  identities is a configuration error the server refuses outright.
- **Every mutating command requires an explicit `--target`**, as
  `stel serving recover` does (#511). Writing an authorization row into the
  wrong warehouse grants access somewhere nobody is looking. Reads do not
  require one, and every command prints the target, warehouse and relation it
  resolved — so a `--relation` that disagrees with the server's
  `--grants-relation` is visible rather than silent.

**Worth knowing:** revocation is a hard delete, which keeps the request-path
grant read a plain equality scan rather than a validity-window resolution on
every query. There is no built-in history of who was entitled to what; an
append-only audit log is a separate change. Revocation is also not immediate —
a running server keeps applying a removed grant for up to
`--grant-ttl-seconds`.

### `stel build` writes the run log too (issue #575)

`write_rows(run_log)` was only called from `run_project`, so a project driven
by `stel build` — what an orchestrator uses, since it runs tests too — had the
log enabled in its profile and never got a row. `build_project` now writes it
with the same contract (after the models it describes, inside the adapter
context, best-effort), and folds in each model's test outcome via four new
`run_log` columns: `tests_passed`, `tests_failed`, `tests_warned` and
`tests_skipped` (tests switched off on purpose, like a disabled
`embedding_canary`). They are null on a `stel run` row, which has no notion of
tests. A model a build skipped because an upstream model failed gets a row
too, with `status: skipped` and null counts, so it is distinguishable from a
model that was not selected. Existing run logs are widened in place.

### A chunk model no longer goes silent while it scans its parent (issue #573)

`sec_document_chunks` logged `starting` and then nothing for 619 seconds before
`finished`. The `chunk` kind had no counterpart to the progress lines
`transform` models got in #469, and the terminal progress bar is TTY-only, so
the `--json --verbose` log an orchestrator captures never saw a pulse.

- **A heartbeat covers the whole parent scan**, including while a batch read
  blocks. It is the same watchdog `transform` uses, now shared rather than
  copied, and it fires from elapsed time alone.
- **Both kinds name their first phase before counting.** `classifying parent
  rows: 0 processed` printed 21 times over 5.5 minutes before the first
  non-zero count; the counter was right and the first batch was slow, but 21
  identical lines read as a hang. A single line now says what the read is
  doing while it opens.

Skipping a downstream scan when its upstream wrote nothing, the other half of
#573, is a state-contract change and is not in this release.

### A governed read can execute as a warehouse principal narrower than the operator (issue #395)

Grants (#392/#396) moved authorization to an operator-owned relation, so a
forged header buys a caller nothing. They do not make the warehouse *refuse* a
query stel should not have issued: one process holds one set of credentials for
every caller, so a policy filter that is dropped or mis-compiled is answered
anyway, and the blast radius of one bug in the filter path is every caller's
data.

This lands the seam that closes it — the contract, not yet an implementation.

- **A warehouse identity is a reserved `warehouse_identity` grant**, keyed by
  `subject_id` like every other grant, naming the principal a subject's
  governed reads execute as. It names who to connect as, never how to
  authenticate, so it carries no secret.
- **Split by purpose, not by request.** Only governed context reads take an
  identity; the serving ledger and query lease, the grants relation, and the
  query log always connect as the operator. Reading grants is what resolves an
  identity, so it necessarily precedes one — `read_rows` now requires an
  explicit `identity`, with no default, so every call site states which
  connection it wants.
- **Three refusals, no fallbacks.** No grant denies any *governed* model; two
  grants is a configuration error, not a denial; and a warehouse that cannot
  execute reads as a named principal refuses at startup rather than serving
  every caller on the operator's credentials. A **public** model is the
  exception: it has no tenancy boundary to enforce, so it stays readable
  without a grant — and still uses one when the caller has it.
- **`supports_identity_scoped_connection()` is False on every shipped
  adapter**, so `enforce_warehouse_identity` cannot yet be turned on. BigQuery
  (service-account impersonation, which needs no new secret — #568) and
  MotherDuck (per-caller tokens, which do — #569) are tracked separately.

`docs/adr/0010-warehouse-identity-is-a-granted-attribute.md` records why the
identity is a granted attribute rather than a tenant: the grants store is keyed
on subject, a subject may hold several `tenant_id` values, and the service
already declines to name one where no single value is honest.

### A concept's history, and lines that carry strength (issue #555)

Two viewer changes on data the bundle already carried. No export or schema
change.

- **The detail card draws a concept's whole history.** One bar per period, the
  selected one lit, with `first` and `peak` beneath. A period a concept was not
  named in draws no bar rather than a minimum stub, so "named once" and "not
  named yet" do not look alike.
- **Lines carry strength.** `ConceptEdge.weight` was populated but dropped by
  the viewer, so a pair named in 900 sentences drew the same hairline as a pair
  named once. Line width is now log-scaled, and a minimum-strength filter hides
  the faint ones. With a period selected, strength means strength in that
  period. The filter appears only when the edges actually differ in weight.

### `concept-cloud` gets a time axis (issue #553)

A map of fifteen years answered "what is always here" when the question was
usually "what is new". Building one bundle per year meant a concept jumped
position between years, because each ran its own layout.

- **`--time-field <column>`** names the column on the linking model that dates
  each mention, and **`--time-grain year|quarter|month`** sizes the period.
  Concepts and edges gain `by_period`, the bundle gains a `periods` axis, and
  the viewer gains a slider with an "all" stop.
- **Layout is computed once, over the union of periods**, and the period only
  decides visibility, so positions do not move as the slider does.
- **`--top-n-per-period N`** keeps the N biggest concepts within each period on
  top of whatever `--top-n` kept, since ranking on totals trims exactly the
  concept that dominated one period. Off by default because it grows the
  bundle; refused without `--time-field`, before the project loads.
- A period a concept has no mentions in is omitted from `by_period`, not
  written as zero. An unreadable date counts toward the total and no period,
  and an edge is periodized only when both mentions agree.

`schema_version` moves **2 to 3**.

### Concepts can carry a name and a description (issue #554)

A concept's node text was the first mention text the linking frame happened to
yield, so a real SEC risk-factor map showed `US`, `U.K.`, `Aon`, `AES` and
`American Water Works Company, Inc.` side by side — a ticker, an acronym, a
short name and a legal name, chosen by row order. Nothing on the map said what
any of them were.

Two changes:

- **The fallback is now deterministic.** A concept takes its **most frequent**
  mention text, ties broken lexically — the rule `column_dimension` already
  applies to dimension values. Entity-table enrichment is resolved per row
  before counting, so a row's own text still wins over enrichment.
- **`concept-cloud --names-model <model>`** reads a concept-keyed relation of
  `canonical_id`, `display_name` and an optional `description`. The name
  replaces the mention-derived one; the description shows in the click panel
  and the hover tooltip. Unnamed concepts and blank cells fall back rather
  than blanking a node, and two rows for one `canonical_id` is refused —
  a warehouse read promises no row order, so resolving it silently would let
  a map's labels change between two exports of unchanged data.

`Concept.description` is additive within `schema_version` 2.

The viewer now escapes concept text where it enters markup. The JSON island
was already breakout-proof (`<` is escaped to `<`), but the detail panel
and the library's tooltip interpolate into HTML, and a description is longer
and freer text than anything that reached them before.

### `concept-cloud --dbt-manifest` finds the linking model in a real manifest (issue #552)

It rebuilt the source id as `source.<source_name>.<table>`, but dbt writes
`source.<dbt_project>.<source_name>.<table>`, so the lookup never matched a
real consumer manifest. The error then made it worse: its hint printed the
second segment of the id, which is the dbt project name, so an operator was
told to pass `--source-name dbt_project` while the name they had passed was
already correct.

Ids are now resolved from the manifest's own `source_name` and `name` fields,
with a positional fallback for a hand-written manifest that omits them, and the
hint lists source names. The fixtures had used three-segment ids that dbt never
produces, which is how the suite stayed green; they are dbt-shaped now.

## v0.18.0 - 2026-09-08

### Dependencies

- `pypdf` floor raised from 6.16.1 to 6.18.0 (the `pdf` extra), picking up
  the two security fixes since: a limit on Roman-numeral values (6.17.0) and
  on indirect-object token length (6.18.0), both crafted-document hardening.
  The three Dependabot alerts that prompted the look (a possible infinite
  loop in `TreeObject.insert_child`, long runtimes retrieving outlines and
  extracting XForm objects) were fixed in 6.16.0 and 6.16.1, which the lock
  has carried since #446; the alerts name `stel/uv.lock` and
  `dbt-ml/uv.lock`, manifest paths that ended with #320 and that Dependabot
  never re-scanned. The `pip` alert on the same stale paths has no fixed
  release; the root lock already holds the newest pip, a dev-only transitive
  of pip-audit.

### DuckDB advances state in one statement per window, not one per row (issue #549)

The DuckDB adapter wrote incremental state with `executemany`, which DuckDB
runs as one execution per record — the shape a columnar engine handles worst.
At the default `flush_every: 2000`, advancing state for a single window cost
**42 seconds**, and it degraded per row as the window grew, so the default
flush size was the worst case rather than the best. Every flushing stage paid
it: extraction, chunk, embed and llm all publish through `FlushPublisher`,
which advances state after each window.

The window is now bound as a frame and inserted in one statement, following
the same `register`/`unregister` pattern the adapter already uses to
materialize. A 2000-record window goes from 42.25s to 0.02s, and a 100-record
one from 1.24s to 0.008s. On a 400-document chunk-and-embed project, state
advancement fell from 29.3s to 0.25s and the whole run from 48.9s to 6.8s;
this repository's own test suite went from 10:28 to 6:39.

**DuckDB and MotherDuck only.** BigQuery already writes state as a single
MERGE, tuned in #431 and #256 — the lesson was learned on the newer adapter
and never carried back to the default one.

One behavioural difference makes the change safe rather than merely faster: a
single statement cannot update the same row twice, where one execution per
record could. `validate_state_records` already refuses duplicate `record_key`
values before either path is reached, so the case cannot arise, and that
refusal is now pinned by a test because the set-based write depends on it.

### The MCP query log records who asked, what it cost, and every tool call (issue #528)

- **The query log has existed since #329, but it cost too much to turn on and
  saw one tool.** `log_query` opened its own warehouse connection and appended
  one row inline before `search_context` returned, which on BigQuery is a
  connect plus a load job per query: seconds, charged to the query that
  produced the row. And three of the four tools an agent uses left no record
  at all.
- Rows are now batched off the request path. A served call hands its row to a
  bounded in-process buffer and returns; a background thread writes whole
  batches, flushing after `flush_max_rows` (default 100) or
  `flush_interval_seconds` (default 5.0), whichever comes first, and again at
  shutdown. Lossy under pressure by design: a full buffer drops rows with a
  warning rather than blocking a caller, and a failed batch is discarded
  rather than retried into a backlog. Batches write through their own adapter,
  so a failed log write cannot damage the connection serving holds.
- New columns. `request_id`, `client_name`, `client_version` and `transport`
  come from the MCP `initialize` handshake, the only place a server can learn
  whether a desktop chat client or a coding agent is querying an index; they
  are read from the SDK's request context rather than a tool parameter, so the
  public tool schema is unchanged. `phase_ms` is the #519 breakdown per
  request. `filters` records the request's user filters, never the policy
  filters, and a filter's value only under `capture_query_text`.
  `candidate_limit`, `served_generation` and `error_code` (null on a served
  answer) complete the set. `missing_principal` and `not_found_or_denied` still
  log nothing, so the log cannot be used to probe which models exist; a
  response refused for size keeps its row, stamped with the code.
- All four tools log. `tool` names which one served the call and `target_id`
  is what it asked for when that is one thing, a document id or a lineage
  reference. Every row carries the whole column set, and the columns a tool has
  no answer for are null rather than zero, so a listing does not claim a
  measurement it never made.
- `SearchProvenance.generation` names the index build that answered, and
  `stel search --output json` reports it directly. BigQuery appends allow field
  addition, so a log written by an earlier stel widens on the first new write
  rather than breaking.
- Not added: `response_truncated`. The server refuses an oversized response
  rather than truncating one, so the column would always be false;
  `error_code` covers it.

### The MCP server holds its warehouse connection across requests (issue #523)

- **A served query opened the warehouse three or more times.** Once for its
  lease, once to re-read each hit's row, once per entity relation, once more
  for the query log, and on BigQuery each open is a credential resolution of
  about two seconds. The store was already held across requests (#534); the
  warehouse connection was the last increment of #523.
- The session itself arrived with #534. `SearchSession` holds the compiled
  project, the resolved profile and an open retrieval store per alias for the
  life of the server; `search()` takes an optional `session=` and builds a
  private one when omitted, so a CLI query still owns and closes its store.
  Holding the store is the whole payoff: the store's connection carries the
  index cache budget (#479), which a store closed after each query allocated,
  filled and discarded, the "warm is no faster than cold" observation in #461
  and #519. Against a 3.6M-row collection over object storage, the second and
  later queries on one session ran their text and vector searches about seven
  times faster (0.96s and 0.62s against 4.68s and 5.47s), 24.2s a query
  against 38.8s. A store whose connection raises a retrieval error is
  discarded so the next query rebuilds it, and a session for a different
  project than the one queried is refused.
- The serving session now holds one warehouse connection when the adapter
  says it may outlive a request, and the MCP repository's reads and log
  writes go through the same session, so every warehouse touch of a served
  query shares one connection. Statements are serialized per call across
  concurrent tool threads, not per query. A held connection that raises an
  adapter error is retired and the next request reconnects; it closes once
  every request still using it has finished, and closing the server waits
  for those, so a query lease is never released on a closed connection.
- `WarehouseAdapter.supports_held_connection()` is the adapter's say: true
  for BigQuery and MotherDuck, false for a file-backed DuckDB warehouse,
  whose open handle is an exclusive lock that would block `stel run` in
  another process for as long as the server ran. That target keeps its
  per-request connection.
- The serialized adapter wrapper the runner uses under `--threads` moved to
  `stel.adapters.serialized.SerializedAdapter`, since the serving session
  needs the same guard.

### `mcp serve` stops pointing at the weakest auth option, and stops warning on start (issue #526)

Two things an operator hits while wiring the server into a desktop MCP client.
Neither was a behavior defect; both cost time when something *else* goes wrong.

**The `--trust-proxy-principal-headers` help text was stale.** It ended with
"Required for a network transport until token verification lands" — which
landed: `--jwt-*` in #392 and opaque-token introspection in #464, both
documented in the same `--help` output. Read literally it told an operator to
adopt the least safe of three options, undercutting the careful hazard warning
around it. It now names itself as the weakest and points at the two that verify
the caller instead of trusting a hop in front of it. `docs/mcp.md` says the same
where it introduces the network transport, since its first example uses proxy
headers because they are simplest to stand up, not because they are the right
default.

**The server no longer emits a pydantic warning on every start.** The SDK
annotates `Settings.lifespan` with a forward reference to `FastMCP`, which that
module defines after `Settings`, so the annotation never resolves and
pydantic-settings 2.15+ warns while building the model. Harmless for stel — no
lifespan is passed, none is read from a settings source, and the field resolves
to `None` — but on stdio, stderr *is* the client's log, and this was the only
line a healthy server wrote there. In Claude Desktop's log it sat directly above
the connection lines, reading like their cause. It is now suppressed around that
one construction, by that one message, so anything else the SDK has to say still
reaches the operator; the suppression can go once the SDK resolves the
annotation.

### `stel eval --compare` says which variant is better (issue #532)

- **Two variants existed side by side, and nothing said which one won.**
  `stel eval` scored each against its golden set and wrote one artifact per
  model; comparing chunk size 800 to 1200, or prompt v3 to v4, was two evals
  and a diff of JSON by eye.
- `stel eval --compare EXPR [--baseline MODEL]` runs the ordinary per-model
  evaluation for every selected variant and reports them against one
  baseline: a column per model, a row per metric at each cutoff with each
  variant's delta, and per variant the queries whose score moved with the
  ranking on both sides. Compared models must carry the same tests on the
  same golden set at the same cutoffs and granularity, or the comparison is
  refused naming both before a query runs. `target/retrieval_compare.json`
  (version 1) carries metrics, each side's `code_version`, and query ids, and
  never chunk text; `--json` prints it. Exit 1 when any side fails.
- `retrieval_tests[].granularity: record | document` (default `record`).
  Chunk ids are content-hashed, so two chunk sizes of one corpus share no
  record ids and a record-level golden set cannot judge a chunking change;
  under `document`, hits collapse to their `document_id_field` at the rank of
  their best record, fetched wider until the deepest cutoff is filled, and
  the golden set's ids are document ids. The compiler requires the search
  model to declare that field. `retrieval_eval.json` is version 2: each
  result carries its `granularity`.
- Two golden-set contract gaps now fail early instead of scoring wrong: a
  repeated `query_id` is refused before any query runs, and an `at` cutoff
  above 1000 (the most records one search request returns) is a config
  error rather than a silently truncated ranking.

### Experiments have a convention, and what they leave behind has a listing (issue #531)

- **Trying a variant of one step had no documented shape, and finishing one
  left tables and state nobody could see.** Editing the serving model in place
  re-keys its state; `for_each` was documented as a matrix, not as the way to
  run an A/B beside production; and a renamed model, a dropped variant, or a
  deleted model file orphaned its table and its `stel_state` scope with nothing
  listing them.
- The reference now documents the pattern under `for_each`: one axis on the
  step under test, the same axis on the models below it referencing their own
  variant, `tag:<base>+` to run the branches side by side, `stel plan` to
  confirm the serving variant is untouched, and `stel eval` on the same golden
  set. Plus the target-per-experiment shape for a change that must re-key the
  serving model, and what to do when the experiment ends.
- `stel ls --orphans` lists every table in the target schema and every
  `stel_state` scope no model in the project claims, with row counts and each
  scope's stage, distinct code versions, and last activity. Read-only. Deleting
  stays an explicit act outside stel, per the cleanup invariant. `--output json`
  is the machine form.
- `WarehouseAdapter.list_state_scopes()` is the read behind it, one aggregate
  query implemented once in the base adapter over the portable state SQL.

### `search_context` takes a `candidate_limit`, like the CLI always has (issue #525)

`stel search` exposes `--candidate-limit` — how many candidates each retrieval
mode fetches before fusion — and the MCP tool did not, so the two paths asked
the same index for different amounts of work and only one of them could be
tuned. An agent had no way to give hybrid fusion more to work with; raising
`limit` asks for more results, which is a different thing.

`search_context` now accepts it, with the CLI's bounds. It must be at least
`limit`, and a request below that is a named bad argument rather than an
internal error. Operators bound it with a new `max_candidates` setting
(default 1000, the portable maximum), because more candidates means more store
work per request — the same reason `max_results` bounds the response. Omitted,
nothing about a query changes.

**Correcting the reason this was filed.** #525 argued from the premise that
filters behave as a postfilter and can therefore starve a filtered result
page. They do not: filters are compiled as *prefilters* inside the store and
resolved through the attribute's scalar index, so the candidates a mode
returns already satisfy them and none are discarded afterwards (#520, pinned
by `tests/test_approximate_search_quality.py`). A selective filter returns a
full page. The knob is worth having for CLI/MCP parity and for tuning fusion
depth, not as a workaround for starvation that does not occur — and the
issue's companion suggestion, scaling the candidate set automatically when
filters are present, is deliberately not implemented, since under prefiltering
it would buy nothing.

### A served query makes four fewer warehouse round trips (issue #535)

- **Ten statements per query, not the eight the issue counted, and the cost is
  per round trip.** Instrumenting the BigQuery adapter during a real query
  showed 13.6s of SQL inside an 18.9s query: a `CREATE TABLE IF NOT EXISTS`
  for each of the serving ledger and lease tables on every query, landing
  between `warehouse_connect` and `lease` where no #519 phase counted them,
  and each `validate_query` reading the ledger row and the lease as two
  statements. A SELECT costs about a second whatever it carries, so folding
  statements together is free and removing them is the only lever.
- The serving schema is ensured once per session rather than once per query.
  `ensure_schema` is a required parameter on the coordinator, because whether a
  caller is first to touch a schema is something only the caller knows, and a
  default would quietly pick one answer for all five call sites. Each
  `validate_query` now reads both facts in one statement, the held-check a
  correlated subquery under the full identity the pin was issued with, so a
  lease released, fenced out or re-issued under another generation still reads
  as not held.
- Six statements instead of ten; the same query went from 19.0s to 13.7s on a
  warm session. Deliberately untouched: the re-validation `acquire_query` ends
  with, which closes a window between two DML statements that have no
  cross-statement snapshot isolation, and the lease INSERT and DELETE
  themselves, which are a question of where the pin lives rather than a
  round-trip count.

### Vertex embeddings want a regional location, not `global` (issue #536)

- Both documented Vertex embedding examples showed `location: global`, one
  with a comment that read as the neutral default. It is not: on a connection
  that is not already warm, `global` costs about 10.2s per request where
  `us-central1` costs 0.27s, constant whatever the idle gap. Retry backoff,
  DNS, TLS, token refresh and HTTP keepalive were each ruled out by
  measurement. Through `search()` against a 3.6M-row index, that is a warm
  hybrid query at 24.2s against 15.4s.
- Docs only: stel's own default was already `us-central1`. `location` is an
  execution option, not a semantic one, so changing it enters no embedding
  identity and implies no republish. `global` remains correct when a model or
  quota is only available there, and a bulk `embed:` backfill barely notices
  because back-to-back requests keep the connection warm; the sparse,
  interactive query pattern is what pays.

### Embed and llm models refuse to reprocess published rows unannounced (issue #530)

- **The kinds that spend money had no gate.** A search index refuses a
  rebuild-required change by default; an embed or llm model whose identity
  changed — or whose chunk model above it re-keyed every id — silently
  reprocessed the corpus at provider prices with only the run budget in the
  way, a tripwire sized for runaway loops, not for "you changed the embedding
  model".
- `embed.on_code_change` and `llm.on_code_change` (`fail` by default, or
  `reprocess`) with `reprocess_limit` (rows, default 0). Before the first model
  runs, `stel run` and `stel build` plan the selection exactly as `stel plan`
  does and stop on any guarded model that would reprocess more than its limit,
  naming every refused model, the rows and estimated requests, and every way
  forward. `--accept-reprocess` proceeds; `--full-refresh` was always explicit
  and never trips it; `new` and `full` models never do either.
- The guard reads the plan rather than inspecting state inside each execution
  path, which is what lets it see the cascade: an embed model whose own config
  is unchanged still stops when the chunk model above it changed. A selection
  with no guarded model skips the planning queries.
- The policy fields are excluded from `code_version`, like `on_index_change`:
  relaxing a guard must never itself be a reprocess. `stel plan`'s footer names
  the models a run would refuse. ADR-0008 records why the default is `fail`
  rather than a warning, and what is deliberately not guarded yet
  (`backend: llm` extraction, `uses_llm` transforms).
- **Upgrade note.** An existing project that changes an embed or llm model's
  identity, or anything above it, now needs `--accept-reprocess` once (or
  `on_code_change: reprocess` on the model) where it used to reprocess
  silently. A first build and an unchanged corpus are unaffected.

### `stel plan` says what a change would reprocess before the run spends anything (issue #529)

- **Nothing said what a configuration change costs until the run was already
  paying for it.** `state:modified` names which models diverged from a
  manifest, never how many published rows that reclassifies or how many
  provider requests follow — and the cascade was invisible: a `chunk_size`
  change re-keys every chunk id, re-embeds every chunk downstream, and
  rebuilds the index. The astrolabe project works that out by hand in a YAML
  comment.
- `stel plan [--select] [--exclude] [--json]` classifies every selected model
  against the rows its published state records: `unchanged`, `changed` (with
  the exact stale-row count), `cascade` (downstream of a change, with every
  published row as the ceiling), `new`, or `full`. Paid kinds report the
  provider requests those rows imply — embed against the provider's own batch
  split, one per row for `llm:`, one per document for `backend: llm`.
- Reads only stel's own state table: one aggregate query per model, no source
  discovery, no provider call, no model table. Written to `target/plan.json`
  (`schema_version: 1`), which `--json` prints and `stel clean` removes.
- `WarehouseAdapter.state_code_version_counts(scope)` is the read behind it,
  implemented once in the base adapter over the portable state SQL both
  warehouses already run, and `ProjectDAG.ancestors()` joins `descendants()`.
- Cadence-only settings stay invisible here for the same reason they never
  invalidate state; the plan is the number the reprocess guard (issue #530)
  will read, not the guard itself.

### MCP search hits carry the attributes the model declares returnable (issue #524)

- **A hit carried no business attributes at all.** A model declaring `symbol`,
  `form_type`, `filing_date` and `section` with `filter_role: user` and
  `returned: true` could be filtered on all four through the MCP and returned
  none of them, so an agent could scope a search to one ticker and still be
  unable to say which ticker any hit belonged to. Labelling a citation meant
  scraping the snippet text or spending a second `get_document` round trip per
  hit, at the per-query cost #519 measured.
- The values were never missing: `search()` already resolves the declared
  `returned: true` set onto `SearchResult.metadata` and `stel search` already
  returns it. `SearchContextResult` simply had nowhere to put it. It now
  carries an `attributes` object beside `citation` and `lineage`.
- **Additive within `mcp_context/v1`, not a v2.** The field is optional and
  defaults to empty, so a model declaring no returnable attributes produces
  the response it produced before. Bumping the version would break every
  client to deliver a field the catalog already advertises under
  `retrieval.filter_fields`. Recorded in
  [ADR-0008](docs/adr/0008-mcp-hits-carry-declared-attributes.md), which also
  says what a version bump is still reserved for.
- Sourced from the hit, never from the warehouse row behind it. The row
  carries columns the model never declared, policy columns among them, and
  sourcing from it would make exposure a property of the table's shape rather
  than of the model's declaration.
- `search.json_value` is now public, because `mcp_context/v1` admits no `date`
  and both surfaces need the same coercion. Two implementations of that rule
  would drift into one surface rendering a value the other rejects.

**Worth checking before upgrading:** `returned: true` now means the same thing
on both surfaces. An attribute declared returnable for `stel search` will now
also appear over MCP, including a `filter_role: policy` attribute if one was
declared that way. Set `returned: false` on anything that should not leave the
governed boundary.

### A query reports where its wall clock went (issue #519)

- **Nothing in the query path was timed.** Moving `sec_chunk_search` to
  `approximate` with `index: ivf_pq` cut latency from ~275s to ~40s, but the
  residual 40s could not be attributed — and text-only mode cost 22s while
  doing no vector work at all, which points away from the ANN index without
  saying where the time actually goes. The publish path grew exactly this
  telemetry in 0.17.0 (#432) and it was decisive there.
- `stel search -v` now reports the query's wall clock by phase on stderr:
  `compile`, `warehouse_connect`, `lease`, `embed`, `store_open`, `inspect`,
  `vector_search`, `text_search` and `fuse`. Phases are recorded only for the
  work a mode actually does, so a text query records no vector phase.
- Deliberately not all "search": a query pays to compile the project, connect
  the warehouse, take a query lease, open the store and inspect the collection
  before any index is touched. Those are the phases the 22s figure made
  interesting.
- Safe at INFO, which is where `-v` reads and where an orchestrator captures:
  phase names and durations only, never the query text or row values. It
  composes with `--output json`, which keeps stdout a single parseable payload.
- `search()` takes an optional `timings=PhaseTimings()` so a caller can collect
  the same phases programmatically. Omitted, nothing about a query changes.

**Answering the issue's second question:** the MCP server pays these costs per
query too. `stel mcp serve` calls the same `search()` and holds nothing between
requests — the project is compiled, the warehouse connected and the store
opened every time. Only Python's ~1s process startup is amortized, so the CLI
figures are representative of a long-lived server's steady state rather than an
artifact of per-invocation startup. Amortizing them is a separate change.

### Approximate search can return true distances, not quantized ones (issue #520)

#520 reported that an attribute filter, worth a ~60x speedup under `search:
exact`, bought nothing once the collection moved to `approximate`, and asked
whether stel filters before or after the search. It filters before: queries
carry `prefilter=True` and LanceDB resolves them through the attribute's BTree
scalar index, which its query plan confirms. The filter is not why the query
is slow — under `approximate` the brute-force scan a filter used to prune is
already gone, so there is no scan left for it to cut. A regression test now
pins the prefilter, because a postfilter is invisible in a timing and obvious
in the results: it takes the k nearest rows overall and discards the ones that
do not match, so a selective filter comes back with an empty page.

What the investigation did turn up is that `ivf_pq` answers from compressed
codes, so both the order and the `score` are approximations. Measured on a
100k-row collection, a filtered query returned recall@10 of 0.49 against exact
ground truth with its reported score off by 0.40 in cosine units. The new
`search.vector.refine_factor` re-ranks the index's candidates against the
stored vectors: at 10, the same measurement returned recall 1.00 and an exact
score. It is unset by default, refused under `search: exact`, and — because it
changes how a query is answered rather than what was published — absent from
the collection descriptor and from `code_version`, so turning it on rebuilds
nothing and reprocesses nothing.

### Google Drive as a document source, Docs and Slides included (issue #514)

`path: gdrive://<folderId>` reads a Drive folder the way `gs://` reads a
bucket: the walk lists, identity comes from the listing, and a fetch happens
only for a document the run decided to process. Docs export as markdown and
Slides render to markdown one heading per slide (title, nested bullets,
tables, speaker notes), so `headings:` on the chunk model attributes every
chunk to its section or its slide. Uploaded PDFs and other binaries keep
their names and their listed md5, verified on download. Sheets and other
native types are skipped and counted.

Native files have no content hash in any listing, so theirs is a change token
and is called one: `mtime:<modifiedTime>`, which every content edit moves and
a no-op save also moves. A fetch re-reads the listing fields first and refuses
a file that moved after discovery. Auth is Application Default Credentials
with the Drive read scope, the same posture as GCS; `google-auth` and
`requests` ship as the `gdrive` extra, and the four REST endpoints need no
discovery client. Errors carry a status and an operation, never a body.

`examples/google_drive_context` walks from `gcloud auth application-default
login` through `stel run` into DuckDB to a question answered by `stel mcp
serve`, with citations naming the document, the section or slide, and the
`gdrive://<fileId>#v<version>` it came from. Its tests run the whole path
against an in-memory Drive, so the default suite needs no credentials; a
credential-gated test covers the live API. This is the one first-party SaaS
source ADR-0006 allows, because Drive is file-grained.

### SaaS context: land, then render (issue #352)

"Can stel read my Notion?" now has one answer, written down. stel ships no
first-party SaaS connectors: your EL tool lands Notion, Confluence, Linear as
tables, and stel reads them with `warehouse://`. What those tools land is one
row per block with a parent pointer, which is the raw material for a document
and not a document, so the new `stel.text.transforms.render_blocks`
transform turns block rows back into one ordered markdown document per page,
with real heading levels, nested lists, code fences, and links to child pages.
It reads a vendor-neutral block contract; the connector's own tables map onto
it with one SQL staging model in the project, so nothing vendor-shaped enters
the core.

The renderer accounts for what a real landing has instead of guessing: a
block whose parent was never landed renders at the end of its page and is
counted in `orphan_block_count`, and a block type outside the vocabulary
renders as text and is counted in `unknown_block_count`. Pages are the
incremental parents and blocks a reference keyed to their page, so editing
one block re-renders one page and re-chunks one page. `chunk:` with
`headings:` then attributes every chunk to its section.

`examples/notion_landed_pages` is the worked proof; its tests run the same
models over local files and over `warehouse://` tables and assert identical
documents. `docs/saas-context.md` states the position, and ADR-0006 records
the alternatives ruled out: in-tree connectors, stel as an MCP client, and a
generic `http://` source.

### `serving status` and `recover` name the target they acted on (issue #511)

- **Neither command said which target, warehouse or store it resolved.** In a
  production incident that produced two confidently wrong answers and a
  recovery that did nothing: `status` reported a clean `unpublished` for an
  index that was actively publishing, and `recover` reported success, both
  having silently defaulted to a dev target whose retrieval store is a local
  directory rather than the GCS store the index lives in. The prod scope stayed
  stranded. `Recovered serving scope for 'x'` is equally true of dev and prod,
  so nothing in the output could have caught it. Both commands now print the
  resolved `target`, `warehouse` and `store` (alias, type and location) before
  the ledger.
- **`stel serving recover` now requires an explicit `--target`.** It advances
  the fencing token and marks the scope failed; it already demands
  `--owner-terminated` as a confirmation, and inferring *which store* to apply
  that to undid the care. Without it the command refuses and names the target
  it would have used, so confirming is one edit. The refusal happens before
  anything moves, since the resolution it needs is a read.
- **`status` distinguishes "unpublished" from "no row here".** A scope the
  warehouse has never seen used to render as a settled `unpublished`, which
  reads as a fact about the index rather than as an empty result for the wrong
  target. It now says so on a `note:` line.
- `RetrievalStoreConfig.storage_location()` is new, mirroring
  `WarehouseConfig.storage_location()`. Diagnostics only, never identity:
  `safe_descriptor()` still owns identity and reports a fingerprint, which is
  right for an artifact and useless to an operator asking which store a command
  just recovered.

### `env_var` defaults apply to an empty variable, not only a missing one (issue #511)

`env_var('NAME', 'default')` applied its default only when the variable was
absent. `docker compose` forwards an unset variable as `${NAME:-}`, so a
container sees `""`, the default never applied, and a prod profile rendered
`gs:///lancedb` — failing store validation with nothing pointing at the empty
variable. Present-but-empty now counts as absent when a default was written.

This diverges from dbt, which returns the empty string, and the divergence is
deliberate: a default exists precisely to say what to use when the variable
gives nothing. `env_var('NAME')` with no default still returns an empty value
verbatim, so a deliberately-empty variable keeps working and only a genuinely
unset one is an error.

### A complete resume no longer re-reads the corpus to publish nothing (issue #508)

#492's resume did what it said — a retry republished nothing — but it still
paged the entire corpus out of the warehouse to discover that: ~3.8h of
BigQuery reads on 3.6M rows, against ~4.25h for the publish it was retrying, an
11% saving because the read sets the pace, not the write. The generation was
complete with every index built; what was missing was any record that its
rows were complete *for this upstream*, so completeness was re-established by
re-reading.

A private build now stamps its generation, once every page is reconciled and
before the index build, with the upstream generation it was built from and the
rows it saw. A resume that finds the upstream generation unchanged and the row
count intact skips the page loop and stale discovery and goes straight to the
index build — the step #492's incident died in. On BigQuery the upstream
generation comes from table metadata (etag, modification time, row count), one
API call, available before any read; the publish's snapshot is a direct
Storage Read session, so nothing is billed for streams never opened. DuckDB has
no such metadata and knows its generation only after a read, so it always
reads — correct, only slow, and stated.

Two things came with it. A resumed generation now reconciles upstream
deletions: a plain rebuild skips that because it writes every row from
upstream, but a resumed one keeps rows the retry's stream never mentions, so a
document removed between the failed build and the retry survived. And a stamp
naming an older upstream is cleared before a resume rewrites the generation,
so a run that dies mid-loop cannot leave a stamp a later resume would act on.

### BigQuery read sessions can compress the wire (issue #454)

- **Storage Read sessions transferred uncompressed, always.** On the corpus
  that motivated #441 and #452 — a 768-float vector plus full chunk text at
  roughly 6KB a row — that is about 21GB over the wire per full read of
  3.6M rows, with two compression mechanisms available and neither used.
- New **`storage_read_compression`** on the BigQuery warehouse block: `none`
  (the default), `lz4`, or `zstd`. It sets Arrow buffer compression on the
  read session.
- **The default is unchanged behavior, deliberately.** Compression trades wire
  bytes for client CPU, so a read already dominated by decode gets slower
  under it, and the right answer depends on the network and the client's CPU
  headroom — neither of which stel can know. #486's `seconds_read_transfer`
  against `seconds_read_decode` is the measurement that decides it, and this
  is the knob that makes acting on it possible. An unconfigured session sends
  no read options at all, so its request is byte-identical to the pre-#454
  one rather than carrying an empty options message.
- Arrow buffer compression rather than the API's `response_compression_codec`:
  only the Arrow mechanism offers ZSTD (Google's own recommendation), and
  exposing both would let a profile ask for the combination the service
  rejects. Worth correcting the issue's premise on the way past — the
  response-level codec is **LZ4-only**, so ZSTD was never available there.

### The BigQuery pre-release gate now exercises state seeding (issue #505)

#495 added a state-access sequence the release gate did not cover: seeding a
private generation's publication state from the serving scope, paged out of
`stel_state` and upserted page by page — deliberately not through
`replace_state_scope`, whose fence checks a ledger entry a generation scope
does not have. On the corpus #495 exists for that is 3.6M state rows through
paged MERGEs, exactly the operation #431 showed full-scans an unclustered
`stel_state`, and the v0.17.0 gate exercised it only incidentally.

The state half of seeding is now its own function, with no store in its
signature, so `tests/test_serving_ledger_live.py` runs exactly that sequence
against a real warehouse: on DuckDB always, on BigQuery when
`STEL_BQ_TEST_PROJECT` is set. It seeds a scope large enough to span three
pages, asserts the seeded rows match the source exactly with the code version
restamped and the source untouched, and asserts residency — every page the
seed hands to `upsert_state` is at most the page size and there are exactly as
many as the scope needs, so a regression to loading the whole scope at once
fails the gate.

Stated so nobody expects more of it: the gate cannot detect an unclustered
full scan by cost. BigQuery bills a 10MB minimum per table per job, so at a
scratch size a clustered and an unclustered MERGE bill identically. #431's
clustering is pinned where it is applied, in the state-table DDL.

### Every step is idempotent and re-enterable, and a gate now says so (issue #493)

#492 stated the problem: a 4.2-hour search publish wrote every row correctly,
failed six seconds into its index step, and the next run re-read the corpus
because the step that failed was not separable from the steps that had not.
#490, #491, #492, #495 and #502 fixed that incident piece by piece. This states
the invariant they add up to, audits every step against it, and gates it.

**The contract**, for every step: re-running it converges and never corrupts
what is there; a step that failed resumes from where it stopped, and a step
that succeeded is not redone because a later one failed. The unit of re-entry
is the checkpoint each step already keeps — the flush window, the page, the
generation — not a new phase ledger; ADR-0005 records why, and why
`stel serving activate` was not added.

**The audit** found both parts hold for every step, which is the outcome the
issue said it might: it shrank to writing the contract down and gating it.
Three kinds — SQL transforms, ML, eval — hold re-entry at whole-step
granularity and are recorded as exceptions with the reason (the warehouse
replaces the table atomically; there is no partial work to lose). The one cell
nobody had tested, an ordinary in-place search publish killed between two
pages, now has a test: the retry pays for the lost page and nothing else.

**The gate**, `tests/test_reentry_contract.py`, holds the table as data. Every
`run_*_model` entry point and every `timings.phase(...)` literal is scanned
from the source and must have a row, every cited test must exist, and the list
of steps that break the contract is pinned empty. `docs/architecture/idempotent-reentry.md`
is the prose.

## v0.17.0 - 2026-09-04

### A failed private-generation build no longer leaks its state scope (issue #502)

A private search generation accumulates its publication state in a scope
keyed on the generation. That scope was cleared when the build activated and
never otherwise, so every failed rebuild left one dead scope behind for good:
#492's incident left roughly 2.1M rows of it in `stel_state`, scanned past by
every later MERGE (#431).

Since #492 a failed generation's scope is kept *on purpose*, so a retry can
resume the build instead of redoing it. What leaked was the state of
generations nothing would ever resume: a losing candidate when several
matched, or one built under a configuration a later run had moved past. The
sweep that retires such a generation now clears its scope with it. Both halves
are tested for the first time: activation leaves no generation scope behind,
and neither does a sweep.

### Building an ANN index no longer rewrites the corpus (issue #495)

Adding an ANN index over vectors that were already published and unchanged
re-read the whole corpus from the warehouse into a fresh generation:
3,613,979 rows, ~4.2 hours and a full BigQuery read, to change one descriptor
field. The embed model alongside it reported every row skipped while the
search index rewrote all of them.

The private generation stays. It is what keeps readers on a complete index
until activation (#473), and that is worth keeping. What changes is where its
rows come from. A change confined to `vector.search` or `vector.index` is
classified as reaching no row, and a store advertising `collection_seeding`
fills the new generation by copying the collection it replaces: DuckDB with
one streamed `INSERT ... SELECT`, LanceDB in bounded batches so the ~11GB
corpus never lands in the process. The warehouse is still read once, to
reconcile rows that changed or disappeared while the switch was made, but
nothing is rewritten. `rows_written` for that publish is 0.

Three things had to move with the rows, or the copy bought nothing:

- **Rows keep the digest they were written under.** A row's fingerprint mixes
  in the config digest, so advancing it declares every row changed. The
  collection now stamps a `row_fingerprint` that advances only when a change
  reaches a row. A stamp without one falls back to `config_fingerprint`, which
  is what those rows were written with, so no existing collection is forced
  to republish.
- **Seeded state is restamped to the current code version.** Reconciliation
  compares it alongside the fingerprint, and the index config feeds it. The
  restamp is the claim being made: the change reaches no row, so a carried
  row is current.
- **A seeded rebuild reconciles deletions.** A plain rebuild skips that
  because it rewrites every row from upstream. A seeded one copies the rows it
  replaces, deleted ones included; without this a document removed upstream
  came back on the next index change.

Seeding happens only from a collection the ledger vouches for, one with an
active, validated generation. A scope left `failed` by a stranded in-place
publisher rebuilds from the warehouse as before, retaining nothing.
`--full-refresh` and `materialization: full` also still read everything: they
mean it.

### LanceDB failures name the operation, the step, and the native error type (issue #490)

- **A native LanceDB error was discarded at every store boundary.** A
  `sec_chunk_search` publish wrote 3.6 million rows over four hours and then
  died at the index step with `LanceDB operation 'index creation' failed`
  and nothing else: no exception type, no reason, and no record of which of
  the seven indexes it was building. The cause was unrecoverable after the
  fact. Every wrapper now reports the native exception's type, and index
  creation names the index it was on:
  `LanceDB operation 'index creation' failed on BTree index for 'category'
  [ObjectStoreError] (code=lancedb_index_failed)`. That is the difference
  between "retry" and "stop and fix the configuration".
- **The native message still never reaches the CLI or `run_results.json`.**
  LanceDB quotes object-store URIs and response bodies verbatim, so the
  message carries the type alone and the cause chain holds a traceback-free
  `Native retrieval error type: …`, mirroring the warehouse adapters. The
  full exception goes to the `stel.retrieval.lancedb` DEBUG log, which
  `--verbose` never enables; attach a DEBUG handler to capture it.

### Index builds retry transient failures instead of discarding the publish (issue #491)

- **The index step was single-shot at the end of a resilient pipeline.** The
  same publish that wrote 3.6 million rows over 4.2 hours with no failures
  then spent its last six seconds with no protection: one transient
  object-store error in `create_index` discarded the run, and the retry cost
  a full corpus re-read. Each index build (BTree, FTS, vector) now retries
  native failures with doubling backoff, three attempts five seconds apart by
  default, and reports `... failed on BTree index for 'category' after 3
  attempts [...]` when every attempt fails.
- Retrying is safe: `create_index(replace=True)` is idempotent and a partial
  build is re-entered by the existing `num_unindexed_rows` check. Every retry
  passes `replace=True`, because a first attempt that failed after LanceDB had
  committed the index would otherwise be refused as a duplicate. A
  `RetrievalError` raised inside the build is a deliberate refusal and is
  never retried; neither is anything outside the build itself.
- New `index_build_attempts` (1–10) and `index_build_retry_seconds` (0–600)
  on the LanceDB store block tune the policy. They are execution settings,
  not identity: neither reaches the store descriptor, so changing one cannot
  reclassify a published collection or strand its state.

### `kind:` selects a class of steps without naming or pre-tagging each (issue #494)

Selection was by name, ancestry, tag, or state — never by what kind of step a
model is. "Re-run only the search publishes" or "re-run every embed after a
provider change" meant naming each model, or having tagged them back when they
were written, which is the tag's weakness: it has to be applied before anyone
knows it will be wanted. On a project with one search model that is nothing; at
fifteen it is the difference between a command and a list.

`kind:` matches on the config block a model declares — `extraction`,
`transform`, `ml`, `chunk`, `embed`, `llm`, `search`, `eval` — and composes
with the graph operators the way `tag:` does:

```bash
stel run --select kind:search --full-refresh
stel run --select '+kind:embed'
stel ls --select kind:embed
```

An unrecognized kind is refused, naming the valid set. A selector that silently
matched nothing would look exactly like a project with no models of that kind,
which is the case a typo has to be distinguishable from; a *recognized* kind
matching nothing stays a valid empty selection.

The labels come from one place now. `ModelKind` in `config/model.py` is the
single definition, and the exclusivity validator, `kind_block_count`, `stel
ls`'s kind column, the run-result label and the new selector all derive from
it — the label function in `cli.py` had been a verbatim copy of the one in
`runner.py`, so the selector would have been a third thing able to disagree
about what a model is.

So had the messages that tell you which blocks exist, and two of them were
already wrong: `Model 'x' is missing a ...` listed seven of the eight kinds
and `Models missing a ... block` listed six, both omitting `eval`, so a user
who forgot a kind block was told about kinds that had been shipped for
releases and not about one that had. They derive from `ModelKind` too now.

### A failed publish no longer discards the rows it already wrote (issue #492)

A private generation build that wrote its rows and then failed before
activating left a collection that was complete, correct, and unreachable: the
ledger never learned its name, the next run minted a fresh random token, and
the retirement sweep deleted it. In production that meant a 3,613,979-row
publish — 145 pages, 4.2 hours, every row correct — discarded to recover from a
six-second failure in the index step, and the retry paying a full BigQuery
re-read to do it all again.

A rebuild now adopts such a generation instead of starting over, when its
stored configuration fingerprint matches the one being published. The
`indexes`-failure case writes **no rows at all** on retry: it builds the index
the first attempt failed on and activates.

- The retirement sweep is told which generation the run is building into, so it
  cannot delete what the same run just adopted. `retire_superseded_generations`
  takes `spare` as a required argument rather than a default, because a sweep
  that does not know what its caller is building is the bug.
- A resumed generation is written with **upsert, not append**: state advances
  only after a write lands, so a row can be present with its state unrecorded,
  and appending it again would duplicate it.
- Safety is unchanged, not merely asserted. What is skipped is only what the
  generation's own publication state and the store agree on, and the
  post-publication row count compares against the rows the run *read*, so a
  resume that duplicated or dropped a row fails validation instead of
  activating.
- Adoption runs before the publish claim, so a concurrent publisher can sweep
  the candidate in between; the publish detects the collection is gone, clears
  the stale state, and rebuilds in full.

### Token verification could not start a server, and now publishes its discovery metadata (issue #464)

**Fixes a startup crash.** The MCP SDK refuses a `token_verifier` that arrives
without `AuthSettings` — `Cannot specify auth_server_provider or
token_verifier without auth settings`. stel passed one without, so every
release carrying token verification failed at boot the moment `--jwt-*` was
used, and v0.16.0's `--introspection-*` flags inherited it. Nothing caught it
because the only test that built a server built the unauthenticated one, and
the verifier tests exercised the verifier classes alone.

Those same settings are what a resource server declares, so the fix delivers
item 2 of the issue with it:

- **`--public-url`** — this deployment's externally reachable URL. Required
  with either verifier, and not derivable from `--host`/`--port`, which are
  what the process binds behind a proxy rather than what a caller reaches.
  Refused without a verifier, where there is no challenge to issue.
- **OAuth 2.0 protected resource metadata (RFC 9728)** at
  `/.well-known/oauth-protected-resource/mcp`, naming the resource and its
  authorization server, plus the `resource_metadata` parameter on the
  `WWW-Authenticate` challenge. A spec-compliant client handed only this
  server's URL can now discover who issues tokens for it, instead of being
  configured with the issuer out of band.
- stel remains a **resource server**: it validates tokens somebody else issued
  and does not issue, refresh, or revoke any. `auth_server_provider` — the
  seam the issue named — would have made it an authorization server, and the
  SDK refuses it alongside a verifier regardless.

### Opaque bearer tokens verify by introspection (issue #464)

`JwksTokenVerifier` needs a JWT it can read, which ruled out every
authorization server that issues opaque tokens. `stel mcp serve` now takes
`--introspection-endpoint`, `--introspection-issuer`,
`--introspection-audience`, `--introspection-client-id` and
`--introspection-client-secret-env` instead, and asks the issuer about each
token (RFC 7662). Same seam, same invariant: a token establishes identity only,
and authorization stays with operator-owned grants.

- **The audience check is the one this scheme cannot skip.** RFC 7662's
  `active: true` means the token is live at that server, not that it was minted
  for this deployment — so a server that omits `aud` from its response cannot
  be used, because a token a caller legitimately holds for another service
  would otherwise be valid here. `iss` is checked when present but not
  demanded: unlike a self-contained JWT, the answer came over TLS from the one
  endpoint the operator named, authenticated as a registered client.
- **The secret is passed by environment-variable name**, never as a flag value
  that the process list and shell history would carry — and only the name is
  held. The value is read where each request is built, so no long-lived object
  carries it into an `asdict()`, a `__dict__`, a debugger, or a crash dump.
  The server refuses to start if the variable is unset.
- **The call is bounded, because it sits on the unauthenticated path.** Tokens
  are verified before any tool runs, so the server's rate limits are downstream
  of it: introspections share one pooled client with a connection ceiling, at
  most sixteen run at once, and a caller that cannot get a slot is refused
  rather than queued.
- **A cache hit is a revocation delay.** A verified token is reused for up to a
  minute, capped by its own `exp`, which is also how long a revoked token keeps
  working. Failures are never cached, and entries are keyed by digest rather
  than by the token.
- Mutually exclusive with the `--jwt-*` flags and with
  `--trust-proxy-principal-headers`; refused on `--transport stdio`, where they
  would verify nothing. `httpx` joins the `mcp` extra, declared rather than
  relied on transitively.

### The index build and the resume reads report their wall clock (issue #432)

Two phases of a run were doing real work outside every timing phase, so
`seconds_*` could sum to a fraction of `duration_seconds` with nothing saying
where the rest went. Both are on the path a retried production run takes.

- **`seconds_index_reconcile`** on `search:` models — bringing the collection's
  indexes in line with the config. That is the ANN build when one is needed,
  the largest term in a large publish and the operation v0.16.0 just changed
  the shape of; it is a metadata check when not, since every `create_index` in
  both stores is conditional. The duration says which, and the memory log
  samples peak RSS at the same point.
- **`seconds_reuse`** on `embed:` models — reading the existing target to
  reclaim vectors on a resume: one pass over the id column, then a keyed
  lookup per window, each a query job and a read session on BigQuery. Reported
  only when a run actually resumes, since a `0.0` would read as "the lookups
  were free" rather than "there were none". Kept out of `read`, which answers
  what share of the *upstream* pull is transfer versus decode (#454).

This measures; nothing is faster for it. Items 2 and 3 of #432 shipped in
0.14.x, and item 4 (overlapping publication with computation) stays open —
deliberately, until a production run says which term dominates.

## v0.16.0 - 2026-09-03

### The ANN index type is declared, and `ivf_pq` fits where `HnswFlat` did not (issue #476)

`search: approximate` always built LanceDB's `HnswFlat`, which keeps raw vectors
in the graph. Measured locally, that build peaks at ~3.2x the vectors' raw
bytes — on the 3.6M x 768 corpus from #473 (~11 GB of vectors), roughly 35 GB
against a 20 GiB container. The publish #474 made safe would have survived its
appends and then died at the index build, with nothing having said so at minute
zero.

- New `vector: {index: ivf_hnsw_flat | ivf_hnsw_sq | ivf_pq}`. `ivf_hnsw_sq`
  builds at ~1.6x; `ivf_pq` — LanceDB's own general-purpose default — at a
  ratio that *falls* with corpus size (2.1x → 1.2x → 0.45x at 100k / 300k /
  1M rows, build time flat), because its cost is training rather than rows.
  That is the type that fits a memory-limited publisher at millions of rows.
- **Nothing existing changes.** The default stays `ivf_hnsw_flat` and the
  config's own serializer omits it, so every published collection's
  descriptor, fingerprint, and code version are byte-identical before and
  after this release — no dump of the config carries the default.
  A change of `index` classifies as compatible — the same class as `exact` <->
  `approximate` — and lands in a private generation under
  `on_index_change: online`. LanceDB rebuilds when the type on disk differs
  from the declared one, so a stale structure never answers under a new
  declaration.
- `index` under `search: exact` is refused at config time (it would do
  nothing), and any type but `ivf_hnsw_flat` is refused at compile time against
  the DuckDB store, whose vss extension builds one HNSW.
- The manifest's `serving_resource` descriptor moves to `schema_version: 2`:
  its `vector` block carries `index` when a non-default ANN structure is
  declared, and nothing else changes — a descriptor written under 1 reads
  identically, since the default is never written.
- `ivf_pq` needs 256 rows to train (LanceDB's 8-bit codebook); below that stel
  refuses with `lancedb_pq_corpus_too_small` and names the alternative, instead
  of surfacing a sanitized `lancedb_index_failed` after the whole publish.
- **The build is estimated before the rows are paid for.** Inside a container,
  a LanceDB publish compares `rows x dims x 4 x ratio(index)` against 75% of
  the cgroup ceiling and warns only where a build is certain — on a change
  landing in a private generation before the run starts (from the live
  collection's count, which also restores the exact-scan advisory's
  minute-zero warning that #474 had quietly lost for configuration changes),
  on a first publish as the streamed count crosses the line, and on an
  in-place incremental at its first write; a no-op rerun says nothing —
  naming the type, the estimate, the
  ceiling, and the remedy. The #473 predecessor to this appended for hours and
  would have died at exactly that step with nothing having mentioned the cost.
  The container reader moved from the DuckDB adapter to `stel.memory` (it now
  has three callers), and the per-batch `publication memory` line carries
  `limit_bytes` beside `rss_bytes`.

Measured ratios are documented as scaling guidance, not a contract; `ivf_pq` is
lossy, so pair a switch with `stel eval`.
### LanceDB's caches are bounded by what the process is doing (issue #479)

`lancedb.connect()` was called with no `Session`, so the index and metadata
caches took LanceDB's own defaults — documented as equivalent to 6 GB and
1 GB. A container ceiling is invisible to those numbers, which made this
#412's shape one store over: ~7 GB of budget a memory-limited publisher never
asked for and could not bound.

The store now knows its role, because publishing and serving want opposite
things and both reach it through `create_store`:

- **publishing** takes a bounded 256 MB / 64 MB — it is writing, competing
  with the merge and the ANN index build for one ceiling, and caching an index
  it is replacing buys it nothing. (Measured publish-side session occupancy was
  5 MB on a 600k-row collection in #475, so this is already generous.)
- **serving** keeps LanceDB's defaults, deliberately: ANN query latency depends
  on the index staying resident, and this is not the change that trades that
  away.
- **inspecting** — compile, manifest, `stel serving` — takes 32 MB / 16 MB and
  never touches an index.

The role is **required** of every caller rather than defaulted: the right value
depends on what the caller is about to do, so a default would hand a publisher
or a query process the wrong budget silently, with nothing saying why.

New `index_cache_size_mb` / `metadata_cache_size_mb` on the LanceDB store block
override the role default, and win in every role — including serving, which is
how an operator bounds a query process sharing a container. Setting one alone
leaves the other at its default rather than at zero.

Under a container memory limit, a *default* is scaled to fit half the detected
ceiling, reusing the `stel.memory` cgroup reader #476 shared out of the DuckDB
adapter. This mostly binds serving — LanceDB's ~7 GB is most of a 2 GiB
container, while a 20 GiB one allows 10 GiB and nothing is clamped. An explicit
setting is never scaled: the operator may know something the cgroup does not,
the same way #412's DuckDB detection is advisory.

These are execution settings, not identity: they stay out of `routing_options`
and the safe descriptor, so tuning a cache cannot present as a different
physical store, reclassify a published collection, or strand its incremental
state.

### The search merge key is indexed, so an incremental publish stops scanning the table (issue #475)

`_search_collection_spec` built `scalar_index_fields` from attributes with a
filter role or `sortable`, and the search model's `id_field` was not among
them — so the column `upsert` merges on had no index. Per LanceDB's own
guidance, `merge_insert` without a scalar index on the join key "evaluates the
join key predicate on every row through a full column scan", and the
acknowledging `count_rows` scanned the same column again: two O(table) passes
per page, 145 pages per publish on the 3,613,979-row collection from
#461/#473 — on a *daily* incremental, not just a reindex.

`id_field` now leads `scalar_index_fields`, so `ensure_indexes` builds a BTree
on it and both the merge planning and the ack use the index. An id field that
is also a filterable attribute is indexed once, not twice.

This does not invalidate anything already published: the collection
fingerprint is computed from the search descriptor, not from which columns
carry an index, so an existing collection picks the BTree up on its next
publish rather than rebuilding.

The hazard this had to clear first is [lancedb#3177](https://github.com/lancedb/lancedb/issues/3177):
on lancedb 0.30 / lance 3.0, a BTree on the merge key plus an index rebuild
made later `when_matched_update_all` calls silently stop updating rows — and
`ensure_indexes` rebuilds on every publish that added rows, which is every
incremental publish. It is correct on the pinned 0.34, verified by driving the
exact sequence (index the id, merge-update, append, rebuild, merge-update,
verify), and that sequence is now a regression test so a LanceDB bump cannot
reintroduce it silently.

### Online index updates no longer take the live index down (issue #473, PR #474)

An `on_index_change: online` publish used to widen and merge into the *live*
collection, with the serving pointer cleared for the duration. A 3.6M-row
`exact -> approximate` switch ran for 2h47m, was OOM-killed at 58%, and left
the collection unreachable — and, it turned out, with its pre-existing scalar
and full-text indexes stale for every row the run had touched, since the
reconciliation that would have swept them back in never ran.

- **Compatible changes build into a fresh private generation**, the same
  machinery `rebuild` uses. The live collection is never written to, so a
  publish killed mid-run leaves it — and its indexes — exactly as they were;
  the scope is `degraded` (still serving the old generation), not `failed`.
  Rows are appended into the new generation rather than merged against a
  populated one. No provider calls: vectors come from the warehouse.
- **Readers keep their pinned generation across a cutover.** Query admission
  is conditioned on the observed active generation, so once the pointer has
  moved no new pin can land on the superseded one; retirement of a
  superseded generation defers while any pin remains. `publishing` is now a
  reader-servable status for a private build (an in-place claim still clears
  the pointer and excludes readers).
- A stale publication plan is refused at claim time (`fencing_token`
  guard); a subset (`--source-filter`/`--read-filter`) run cannot replace the
  complete generation; `on_index_change: rebuild` also accepts compatible
  changes. `online` now requires the store to advertise
  `private_generation_build` (both bundled stores do).
- Per-batch memory samples (`publication memory ... rss_bytes=...
  arrow_bytes=...`) and a `memory_exhausted` safe error code when a Python
  `MemoryError` is caught. A kernel OOM kill still cannot be caught; the
  samples are what survive it.
- The dead in-place path is gone: `evolve_collection` and the
  `online_schema_evolution` capability had no caller and no requirer after
  this change and are removed.

**Upgrading.** Publishers and serving processes (`stel search`, the MCP
server) read one ledger and must move to this release **together**, after
draining query leases. Older serving code assumes a publisher excludes all
readers; older publishers do not honor the reader-pin protocol. Do not run the
two mixed. A collection left `failed` with no active generation by a killed
in-place publish recovers with a plain `stel run` under `online` on this
release; the stranded unsuffixed collection is never auto-swept and is dropped
by hand.

The reasoning and the alternatives that lost are in
[ADR-0003](docs/adr/0003-reader-safe-online-publication.md), which amends
ADR-0001 and ADR-0002 rather than replacing them.

### Long-running transform models report progress, not silence (issue #469)

A transform over a large corpus used to log `starting <model> (transform)`
and then nothing until it published — 20+ minutes of silence on a real run,
indistinguishable from a hang. Extraction already reported steadily; transform
now matches it:

- An incremental transform logs each batch as it commits: `published N rows
  (i/total parents) for <model>`, the same shape extraction already reports
  per flush, and gets a live progress bar under `-v` on a TTY.
- The classification scan that precedes it — a streamed read of the whole
  parent table — logs a heartbeat every 5,000 rows or 15 seconds, whichever
  comes first, checked per row rather than at batch boundaries so a single
  large batch can't outlast it. A background watchdog covers the rest: a
  slow warehouse query or a stalled batch fetch blocks the reading thread
  before any row is available to check against, so the heartbeat also fires
  from elapsed time alone, independent of that thread.
- A full-refresh baseline — `--full-refresh`, or a target that already exists
  with no per-parent state (a model switched from `materialization: full`, or
  an interrupted first run) — stays one atomic step, since batching it would
  expose a partially built table, but now names its phases as it moves
  through them: fetching, transforming, publishing. A plain first run with no
  pre-existing target is unaffected: every parent is new, so it's classified
  and batched like any other incremental run.

All of this is `-v` / `STEL_VERBOSE=1` output, same as extraction's existing
progress lines.

### The network MCP transport verifies bearer tokens itself (issue #392, PR #465)

#394 gave `stel mcp serve --transport streamable-http|sse` a per-request
principal, but only through headers an authenticating proxy in front was
trusted to set — sound behind such a proxy, and nothing at all without one.
This is the other option, and the last item on #392: verify the caller's own
JWT against the issuer's published keys, so a deployment with no proxy in front
is not reduced to auth theater.

```bash
stel mcp serve --transport streamable-http   --jwt-issuer https://issuer.example   --jwt-audience https://stel.example/mcp   --jwt-jwks-uri https://issuer.example/.well-known/jwks.json
```

- **Identity only.** #396 made operator-owned grants the authorization source
  — groups and tenants are looked up by subject, never carried — so a verified
  token establishes exactly one thing: who is calling. A token that claims a
  tenant or a group gains nothing by claiming it.
- **Every check is a refusal.** Signature against the JWKS; asymmetric
  algorithms only (an HMAC family alongside RSA is the classic JWKS forgery);
  issuer and audience, exactly — audience is the confused-deputy defense the
  MCP authorization spec calls out, and it is required; expiry and not-before;
  a subject. All three flags are required with no defaults, because each is a
  security boundary. The JWKS URL must be `https`.
- **One identity source at a time.** `--trust-proxy-principal-headers` and the
  JWT flags together are refused: the headers would decide, and the token
  checking would be decoration. A token resolver with no verifier, or a
  verifier with a header resolver, is refused at startup for the same reason.
- **Key fetches are bounded.** An unknown key id refetches the JWKS at most
  once a minute, concurrent misses share that fetch, each fetch times out in
  five seconds, and verification runs off the event loop — because the refetch
  is the one network call an unauthenticated caller can provoke before any
  rate limit applies. The JWT flags are refused on `--transport stdio`, where
  they would be accepted and verify nothing.
- `pyjwt[crypto]` joins the `mcp` extra. It was already present transitively;
  a feature that authenticates callers must not depend on someone else's
  dependency graph.

Still open from #392: per-tenant warehouse credentials (#395). Per-principal
rate limiting shipped in v0.15.5 as #463.

### The per-principal rate limiter is hardened (issue #463, PRs #467, #470)

#463's per-principal rate limiting (v0.15.5) was implemented twice
concurrently in two sessions; #466 landed first. Codex reviewed both,
after #466 had already merged, and five gaps in it are closed here:

- **Idle principal keys sweep on a time cadence, not past a table-size
  threshold.** The old `_SWEEP_KEYS = 1024` charged an O(n) sweep to every
  request once more than 1024 principals were tracked concurrently, so the
  cost scaled with legitimate load rather than with the churn the sweep
  existed to clean up. One sweep pass per window bounds residency by elapsed
  time instead.
- **The anonymous bucket is keyed by a private sentinel, not the string
  `"<anonymous>"`.** A subject legitimately named that no longer shares the
  unauthenticated flood's bucket.
- **The three refusal messages read differently on purpose.** All three are
  the same `BUSY` code, but a loud tenant, an unauthenticated flood, and an
  undersized deployment have three different fixes, and only the wording told
  them apart.
- **`principal_key` is now required on `_OperationLimiter.run`.** A caller
  that omitted it silently rate-limited a real principal against the
  anonymous bucket — it had already happened at one call site.
- **A per-principal cap set above the global one now fails as the usual
  exit-2 configuration error**, not a bare pydantic traceback — settings
  construction moved inside the existing configuration-error handling.

### The grants cache no longer grows without bound (security audit)

`WarehouseGrantStore` (issue #392) caches each verified subject's grants for
`ttl_seconds`, but past expiry an entry was never reclaimed — only ignored and
overwritten on that subject's next request. A network deployment serving many
distinct subjects over its lifetime (every subject a token issuer or a
trusted proxy ever named) grew this table forever, the same unbounded-growth
shape the per-principal rate-limit table was fixed for in v0.15.5 (issue
#466), left unfixed here.

The cache is now swept on the same cadence as its own TTL: an expired entry
is reclaimed on the next write rather than merely superseded. Revocation
timing is unchanged — an entry still applies until its TTL lapses either way.

## v0.15.5 - 2026-09-02

### Per-principal rate limiting on the MCP server (issue #463)

`--max-requests-per-minute` was sized for one local stdio client. On a network
transport it is one global cap every caller draws from, so a single principal
can exhaust it and starve the rest, and nothing distinguishes a noisy tenant
from an attack.

- New `--max-requests-per-minute-per-principal`: each subject gets its own
  sliding window under the global cap, which stays as the ceiling above them
  all. A caller at its own limit is refused as *that caller's* limit while
  others are still served. Must not exceed the global cap — a larger share is
  unreachable and would only mislead.
- Requests with no resolvable principal share one anonymous bucket of the same
  size, so an unauthenticated flood counts against something rather than
  nothing. Each such request is still refused as `missing_principal`; the
  bucket is about what the flood costs everyone else.
- A request the global ceiling turns away is not also charged to the caller's
  own share: both windows are decided before either is appended to.
- The three refusals read differently on purpose. `This caller is at its
  request rate limit`, `Unauthenticated callers are at their shared request
  rate limit` and `The context server is at its request rate limit` are the
  same `BUSY` code, but one loud tenant, an unauthenticated flood, and an
  undersized deployment have three different fixes.
- Unset, behavior is byte-identical to before: no per-key state is kept and the
  caller is never resolved ahead of the operation.
- A per-principal cap set above the global one now reports as the usual exit-2
  configuration error, rather than a bare traceback (Codex review).

### `search: exact` no longer publishes an index nothing can query (issue #461)

`search: exact` builds no vector index, so every query reads the whole vector
column. A production collection — 3,613,979 rows at 768 dimensions — published
cleanly, passed post-publication validation, reported `ready`, and then
answered no governed query at all: one scan is ~11 GB and took ~275s, warm and
cold alike, against a context server whose `timeout_seconds` defaults to 30s
and caps at 600s. Nothing in the build path had mentioned the cost at any
scale, and the index was fine at 1.04M rows, so there was no signal in between.

Three changes, because the warning is only worth having if the fix is cheap.

**The publish now says what a query will cost.** Once the estimated scan
exceeds the default serving timeout, the run warns with the row count, the
bytes, and the estimate — escalating for a governed index, which is reachable
only through a context server, and again past that server's ceiling, where no
permitted setting can answer the query at all. It warns rather than refuses:
`exact` returns the same rows at any size, and the estimate is anchored to one
measurement on object storage, not a contract.

**Switching `exact` <-> `approximate` is now a compatible change.** It was
classified as whole-index invalidation, which meant a new collection name, a
full re-embed, and a consumer cutover — 4h35m for that corpus — to change what
is physically an index-build flag over vectors that were already published and
unchanged. Under `on_index_change: online` it is now applied in place: the rows
are republished from the warehouse and the ANN index is built, with no provider
calls. `exact` is implemented by the *absence* of an index, so switching back
now drops it; a store that left a stale one behind would keep answering
approximately under a config promising exact results.

**A timeout at the ceiling says a larger deadline is not available.** It stays
`retryable: true` — the serving layer sees a deadline elapse and nothing else,
and the same expiry covers congestion a retry would clear — but the message no
longer sends the caller to raise a setting that is already at its maximum. The
structural claim is made at publish time, where the row count and search mode
are known. `stel mcp serve --timeout-seconds` is bounded at the ceiling now
too, so the limit is visible where an operator would try to raise it.

**A store that will not build the declared index refuses at compile time.**
DuckDB will not build a persistent HNSW index without
`hnsw_experimental_persistence`, and that used to surface only from
`ensure_indexes`. Harmless while the change forced a rebuild into a private
generation; not harmless once it is applied in place, where the refusal would
arrive after every row had been republished and the serving pointer cleared.

The reasoning, and the two alternatives that lost, are in
[ADR-0002](docs/adr/0002-vector-search-mode-is-an-index-build.md).

### Runs report where their wall clock went (issue #432)

Both open performance issues on the streaming stages begin by asking for the
same measurement, and neither could be answered from a run. #432 wants
wall-clock attribution for a production embed — provider wait, warehouse
write, read — and says plainly that everything it proposes after that "is a
guess about which term dominates, and the answer decides the order". #454
wants to know what share of a snapshot read is transfer rather than decode,
because compressing a client that is already CPU-bound makes it slower.

`embed:` and `search:` models now carry `seconds_<phase>` in their
`run_results.json` metrics: for embed `provider`, `publish` and `read`; for
search `read`, `store_write` and `state` — the last being the per-page ledger
reads and state MERGE that dominated the publish in #452 without anything in
the run saying so. Totals are summed across threads, so they can exceed the
model's `duration_seconds` once provider batches overlap; that ratio is the
concurrency actually achieved, and both numbers are reported for exactly that
reason.

On BigQuery the read is broken down further, because only the adapter can:
`read_transfer`, `read_decode` and `read_coalesce`. That split is what #454
actually turns on — compression trades wire bytes for client CPU, so a read
already dominated by decode gets slower under it, and a single conflated
"read" number would argue for the wrong change half the time.

A model that fails still reports what it measured, and search timings cover
the deletion and activation paths as well as the upsert, so a run whose work
was deletion is attributed rather than reporting almost nothing.

This measures rather than optimizes. Nothing is faster for it — the point is
that the next decision rests on a number instead of a guess, and that a fixed
regression cannot go quiet again the way the `batch_size` collapse did.

### Candidate classification labels from the transcript corpus (issue #456)

The `eval:` half of #329 phase 3, and the last piece of it. The retrieval half
shipped across #387, #388 and #451; this derives the other kind of ground
truth — a label a human corrected — from the same corpus, in three models that
add no new model kind (#329 rule 3):

- `correction_inputs`, a built-in transform emitting one row per *pair* of
  consecutive exchanges — the claim, the human turn that may correct it, and
  the context ids retrieved while making the claim. A correction lands in the
  next prompt, and the records behind a wrong answer were retrieved by the
  earlier exchange, so all three travel together;
- an ordinary `llm:` model judging whether the human corrected a stated value;
- a SQL transform shaping the result into what `eval.expected` reads.

**The ids are the constraint, and they shape what this can derive.** `eval:`
joins expected labels to predictions on a key, so a correction is only ground
truth if it attaches to a record — and the ids an exchange retrieved are the
only record identity a transcript names. An exchange that retrieved nothing
produces no candidate however clearly it corrects something. Failed context
calls contribute nothing either: they returned nothing to be wrong about.

Sensitivity is unchanged (#329 rule 1): exchange prose exists here only where
a harness captured it, and a fingerprint-only corpus produces no candidates
rather than degraded ones. So is rule 2 — nothing is read by `eval:` and
nothing promotes itself at any confidence, asserted by a test rather than left
to the naming.

The example ships offline on the `deterministic` provider, which returns a
stub for every row. It proves the chain and the contract; judging what is
actually a correction is prompt-shaped and needs a real provider.

### Removal detection is a warehouse anti-join (issue #428)

Chunk and embed reconciled deletions by set difference in Python, so each held
every upstream id at once — measured at ~108 bytes per id, ~370MB over a
3.6M-row corpus, and twice that on a resuming embed, which holds the upstream
and target key sets at the same time. It was the last O(corpus) term in the
bounded-memory contract, and it was paid in full on every run regardless of how
little had changed.

The warehouse evaluates the anti-join now — "which state keys have no matching
upstream row" — through the same paged, snapshot-consistent state reader search
publication has used since #153. What reaches Python is only the keys to
delete, which is small by construction: an unchanged corpus surfaces nothing.

Two consequences worth naming:

- The id-validation pass no longer accumulates ids. NULL and empty ids are
  still counted while streaming (two integers), and duplicate detection moves
  to the warehouse via the snapshot's `key_column`, which both adapters
  already evaluate as one aggregate over the key alone. Validation stays eager,
  ahead of any provider spend.
- The state absence probe now compares on an explicit cast to string. State
  keys are always the stringified id, the probed column need not be — a numeric
  id is a supported contract for embed — and BigQuery refuses `STRING = INT64`
  rather than coercing, so removal detection against a typed key would have
  failed there.
- Only string and integer id columns take the warehouse path. A cast is not a
  general substitute for Python's `str()`: a boolean id is written to state as
  `True` and cast by both engines to `true`, so the anti-join would call every
  unchanged row absent and delete it. Types whose cast cannot be proven
  identical reconcile in Python, which costs the id domain but cannot silently
  delete a corpus.
- Removals are deleted a page at a time rather than collected first, so
  emptying an upstream entirely does not rebuild the term this change removes.

## v0.15.4 - 2026-09-02

### Snapshot reads honor `batch_size` again (issue #452)

#441 moved BigQuery snapshots onto the Storage Read API, which sizes its own
Arrow batches — and on a wide table it sizes them small. The batch generator
only sub-sliced what the server handed it, never accumulated, so `batch_size`
became an upper bound rather than a target. The old query path had honored it
through `job.result(page_size=...)`; the direct path had no equivalent.

Measured on a production corpus: ~262 rows per page against a configured
25,000. The publish loop does fixed work per page — two ledger reads and a
MERGE, ~3.7s — so 145 pages became 13,794, turning ~9 minutes of round-trip
into ~14 hours, and throughput fell below what the same corpus managed before
#441.

- Server batches are now coalesced up to `batch_size` before being emitted, and
  the remainder of an oversized page is carried rather than emitted short, so a
  stream of large batches does not alternate full and stub pages.
- Residency is still bounded by `batch_size`. A drain briefly holds the page
  twice, since combining copies the accumulated chunks into contiguous buffers.
- The reporter's GCS throttling on the same run is very likely downstream of
  this: 13,794 tiny upserts produce far more Lance data files, and far more
  GETs to merge them, than 145 large ones. Worth re-checking before treating it
  as its own bug.

### `stel promote` drafts a golden set from candidate judgments (issue #380)

The drafting aid #380 left open, and the last piece of #329 phase 3 besides
`classification_label_candidates`. Writing a promoted golden set by hand
against a relation of candidate rows is tedious enough to discourage
promotion, which is the one step the whole feedback loop depends on a human
performing.

It drafts; it does not promote. The output is a file to read, edit and merge,
carrying a header that says so, and `--write` is required before anything is
written at all. An existing file is never overwritten without `--force`,
because re-drafting over a reviewed file discards the review that is the point
of the artifact.

Only ids an answer actually cited become `relevant_ids`. An id that was
returned and not cited is left out rather than recorded as a negative: an
agent may use a chunk without naming it, so that is absence of evidence, not
evidence of irrelevance. A query with no citation at all — a zero result, or
one whose returned ids were never named — is skipped *and reported*, since
only a human can say what should have matched it.

Query text is filled in from the corpus where it was captured and shown for
confirmation, a transcribed query being more faithful than a remembered one.
Where the corpus is fingerprint-only, which is the sensitivity default, the
drafted row carries a placeholder that `load_golden_set` now refuses by name,
so an unreviewed draft fails loudly instead of running as a test that asks the
wrong question.

### A failed search publish no longer takes a healthy index offline (issue #449)

A publication that failed cleared the ledger's `active_generation`
unconditionally, and queries admit only on a named generation — so any failed
publish, and any `stel serving recover` after a crashed one, took a
previously-healthy index out of service until the next successful publish. On
a large corpus that is hours of avoidable downtime, and it lands exactly when
a publish is most likely to be interrupted: a long one.

The generation pointer now carries the same asymmetry `active_collection`
already had (#355). A private generation build writes where nothing is
reading, so its failure leaves the previously-active generation untouched and
still correct; both pointers survive and the scope is left `degraded`, still
serving queries from that generation. An in-place publish writes into the
collection the pointer names, so a failure there may have corrupted what was
live: both pointers are cleared and the scope becomes `failed`, refusing
queries as before. `stel serving recover` follows the same rule.

`degraded` always retains its `safe_error_code`, so a broken pipeline stays
visible in `stel serving status` rather than hiding behind a working endpoint,
and it heals on the next successful publish with no operator action.

A publisher that is killed leaves no record of what it was doing, so the
publication claim now records it up front: an in-place claim clears the
activation pointer when it is taken. `stel serving recover` therefore fails
closed on a crashed in-place publish — which may have half-rewritten the live
collection — while still serving through a crashed generation build.

A retained generation also keeps the configuration fingerprint it was
published under, rather than the one the failed publish was building for. A
rebuild forced by a configuration change consequently leaves the old
generation serving only queries it can still answer correctly; a query under
the new configuration is refused rather than answered from an index that was
never built for it.

## v0.15.3 - 2026-09-01

### pypdf floor raised to 6.16.1 for three CVEs

CVE-2026-84309 (fixed in 6.16.0), CVE-2026-84310 and CVE-2026-84311 (both
fixed in 6.16.1) were published against pypdf 6.15.0, which was this
project's floor. Anyone installing the `pdf` or `all` extra resolved to an
affected version. The floor is now `>=6.16.1`.

### An unfiltered BigQuery snapshot no longer runs a query at all (issue #441)

Two releases in a row (v0.15.1, v0.15.2) still failed on the reported table,
each having changed only how a snapshot read its query's result. The actual
failure is in query *execution*, upstream of both: BigQuery has to
materialize an anonymous destination table for a query's result, and a
projection this wide (a 768-dimensional vector beside full chunk text, over
3.6M rows) exceeds that limit outright — `responseTooLarge`, before either
result-reading path is ever reached. Its own advice, unearthed once the
error's reason code stopped being swallowed by the v0.15.2 fix: "Consider
specifying a destination table in your job configuration."

An unfiltered, explicitly projected snapshot — the shape a search publish
reading its own embeddings table back actually is — now reads straight
through the Storage Read API's own column selection, with no query job and
so no destination table for BigQuery to materialize at all. A predicated read
still runs a query, since translating predicates into the Storage API's own
row-restriction syntax was out of scope here, and streams that query's
destination table exactly as v0.15.2 already did. Either way, the typed
schema and the projection's column positions both come from the read session
itself and never from the request, preserving the ordering guarantee v0.15.2
established. The generation fence, key-domain validation, execution-project
billing, and configured timeout are unchanged on both paths.

## v0.15.2 - 2026-09-01

### BigQuery snapshots leave the REST result endpoint entirely (issue #441)

v0.15.1 moved the snapshot's schema probe from one returned row to zero on the
premise that requesting no rows would keep a wide payload out of the REST
response. That premise was wrong: `jobs.getQueryResults` rejects on the size of
the *underlying* result, not on the number of rows requested, so a relation
projecting a 768-dimensional vector beside full chunk text failed identically
at either value and `search:` models over such a relation still could not
publish.

Both remaining REST result paths are gone. The uncached query is awaited
through the jobs API without fetching a result page, and its finished
destination table is streamed through one BigQuery Storage Read session with
one stream and one queued page. Bypassing the result iterator also bypassed the
exception it raised for a failed query, so a job's terminal error is now
re-raised directly, carrying its BigQuery reason code only — never the native
message, which can quote the SQL and its row values.

The typed Arrow schema and the projection's column positions are both taken
from the read session itself. The Storage Read API does not return the
requested projection's column order, so pairing a schema obtained anywhere else
with these batches would make the positional projection select the wrong
columns. Projection, predicate binding, key-domain validation, generation
checks, typed empty results, and early cancellation are unchanged.

The read session is opened under the query execution project, matching where
the query client runs and bills and where the reference already tells
operators to grant `bigquery.readsessions`; a split-project profile would
otherwise need that role on the data project instead. `job_execution_timeout_seconds`
reaches both the session creation and the row read, and additionally bounds
the whole download — a per-call deadline alone would never trip on a stream
that keeps delivering pages slowly.

## v0.15.1 - 2026-09-01

### BigQuery snapshots keep wide payloads off the REST result path (issue #441)

BigQuery's bounded table snapshot opened its query with a one-row Arrow schema
probe over jobs.getQueryResults. On a multi-million-row relation projecting a
768-dimensional vector and full chunk text, BigQuery rejected that REST result
as too large before search publication could read its first batch. The payload
iterator also passed no Storage Read client, so it retained a second REST
fallback after the probe.

Schema discovery now requests zero rows while retaining the typed Arrow schema.
The payload is streamed through one explicitly owned BigQuery Storage Read
client with one download stream and one queued page, and the client is closed
with the adapter. Snapshot generation checks, projection, predicate binding,
typed empty results, and early cancellation remain unchanged. Generic snapshot
open failures now add only the sanitized native exception type to their public
message; native warehouse text, SQL, and row values remain hidden.

## v0.15.0 - 2026-08-31

### BigQuery user ADC keeps the scopes it was granted

The direct ADC-file path added for Windows MCP startup passed the profile's
dbt-compatible BigQuery, Cloud Platform, and Drive scopes into Google Auth's
file loader. For ordinary gcloud user ADC, that replaced the scopes granted by
`gcloud auth application-default login`; the next token refresh failed with
`invalid_scope`, so the documented default login could not open BigQuery.

ADC files now load without replacing their grant, then receive configured
scopes only when their credential type requires scoping. User ADC keeps its
original grant, service-account and external-account ADC still receive the
profile scopes, and the no-subprocess guarantee from issue #365 remains intact.
The live BigQuery pre-release gate found and now covers this path.

### BigQuery state writes cluster on their MERGE keys (issue #431)

`stel_state` is now clustered by `model_name`, `state_scope`,
`target_identity`, and `record_key`, in the same order used by its MERGE join.
This lets BigQuery prune state writes instead of scanning the full state table
for every flush. Existing v2 state tables receive an in-place metadata patch;
BigQuery reclusters their rows in the background without a copy/swap window or
lost concurrent writes. The schema-changing v1 migration keeps its verified
replacement path.

### Native llm models stream inputs and resume ids (issue #424)

Native `llm:` models no longer load their entire upstream relation, build a
corpus-sized work list, or read generated target columns into memory on resume.
A zero-row probe supplies the schema; projected id/input snapshots first
validate and classify the corpus, then fill one `flush_every` work window at a
time. Existing targets are projected to the typed id column and streamed in
fixed-size batches for deletion reconciliation.

The eager classification pass preserves two cost-safety contracts: invalid ids
still fail before the first provider call, and `max_documents` still rejects
an over-cap run before any partial publication. Streamed and whole-frame input
fingerprints are pinned as equivalent so upgrading cannot silently regenerate
an existing corpus at provider cost. When `id_field` and `input_field` name the
same upstream column, projected reads retain it once, preserving configurations
that were valid before streaming.

### Concurrent provider work no longer multiplies execution-budget caps (issue #435)

Native `llm:` workers used a check-then-act sequence: check the shared ledger,
call the provider, then charge usage. With `max_concurrent: 8`, every worker
could pass the same pre-call check and a `max_api_calls: 1` policy could submit
eight calls.

Budget admission now happens at the real provider-call boundary, after cache
lookup. An uncached call is reserved before submission and its reported API
count is settled without double-charging; cache hits still consume zero calls.
Input-token, output-token, and spend caps cannot reserve an unknown response,
so admission on a response-capped ledger is serialized until the preceding
response is charged, preserving the documented one-response overrun. Admission
ownership now belongs to each ledger: separate model guards coordinate through
their shared run ledger across LLM extraction, native batches, embeddings,
LLM checks, and model-assertion relations. Guards acquire model and run ledgers
in a stable order, avoiding deadlocks without serializing ledgers that have only
statically knowable call caps.

### BigQuery embed resumes no longer collide with their own flushes (issue #436)

An incremental `embed:` run reads reuse candidates from its own target between
flushes. BigQuery's query result is immutable, but the table metadata used by
the generation fence can advance while that result is consumed after the
previous synchronous `MERGE` has already returned. The same race occurs when a
new run overlaps a server-side write left behind by a killed predecessor.

Snapshot generation changes now have a typed adapter error. The mutable-target
reuse reader catches only that error, discards every row from the attempted
lookup, and retries the complete projected read up to three times. Continuous
changes still fail after the bound, and ordinary upstream snapshots continue
to fail immediately rather than accepting a different generation.

### Concurrency: `--threads` stops serializing streaming stages, and embed overlaps its batches (issue #432)

Two independent throttles, both invisible until measured.

- **`_SerializedAdapter` held the shared lock for a snapshot's whole context.**
  A streaming stage keeps that context open for its entire run — provider calls
  and publishes included — so under `--threads N` the first model to open a
  snapshot blocked every other one until it finished. Serialized execution, not
  serialized I/O. It arrived with the bounded-memory work: before #411 and
  #423, embed and chunk read through `read_table`, which takes the generic
  per-call lock and releases it. The lock now guards the open and the close;
  the stream runs unlocked, which is safe for the same reason
  `state_page_reader` always did it — both open a dedicated cursor — and the
  generation fence, not the lock, is what rejects a table that changed
  underneath.
- **`embed:` had no executor-level concurrency.** Provider batches went out one
  at a time and blocked, so the only overlap was whatever a provider arranged
  inside a single call: none at all for one that does not split. New
  `embed.max_concurrent` (default 8) mirrors `llm.max_concurrent` and is
  excluded from `code_version`, so tuning throughput never re-embeds a corpus.

Budget enforcement had to become atomic to allow this. `ensure_headroom` then
charge-on-return is a check-then-act: sequentially fine, but concurrent workers
all pass admission against the same pre-charge total, so a `max_api_calls: 1`
cap would buy one call per worker. `BudgetGuard.reserve_calls()` now charges a
call when it is *admitted* and settles the difference once the provider reports
what it billed. `llm:` has the same pre-existing race and is tracked as #435.

If you are on Vertex, `batch_size` and `max_concurrent` compose with
`provider_options.max_concurrent_requests`: a batch too small to split leaves
the provider's own pool with nothing to overlap.

## v0.14.0 - 2026-08-28

### Upgrading

- **A full refresh of a chunk model is no longer one atomic swap (issue
  #423).** The first window replaces the target and later windows merge into
  it, so an interrupted rebuild leaves a partially rebuilt table that the next
  run completes from state. Exactly the trade v0.13.0 made for embed and llm
  (#401), for the same reason: the previous behavior could not rebuild a large
  corpus at all.
- **A keyed BigQuery table snapshot is now two query jobs (issue #418).** The
  added statement aggregates a single column, so it is cheap next to the
  payload it stopped the warehouse from buffering, but it is billed and it
  shows up in query counts.
- **DuckDB is now bounded by a detected container ceiling (issue #412).**
  Inside a cgroup, stel hands DuckDB 75% of the limit instead of letting it
  size from host RAM. Set `memory_limit:` on the warehouse profile to choose
  the number yourself, or `memory_limit: none` to restore DuckDB's own
  default. Workstation runs are unaffected.
- No incremental state is invalidated by this release. `chunk.flush_every` is
  excluded from `code_version` like every other flush cadence, and the streamed
  reads added for chunk and embed produce byte-identical input fingerprints —
  both pinned by tests, because a silent re-chunk would cascade into a full
  re-embed at provider cost.

### The BigQuery pre-release gate now sees keyed snapshots

`docs/release.md` trusts `test_every_bigquery_operation_is_live_tested_or_listed_as_debt`
to catch BigQuery code shipping without a live test. `table_snapshot` was
invisible to it: the method lives on `WarehouseAdapter` and BigQuery overrides
only the private `_open_table_snapshot`, so neither the class introspection nor
the underscore filter reached it — the same blind spot that let `append_rows`
and `read_relation` ship uncovered in v0.10.0.

That path is what every search publication reads through, and #418 rewrote it.
It is now named in the gate and has a live integration test.

### Partitioned runs: `subset_run` past extraction, and `--read-filter` (issue #417)

`runner.py` computed `subset_run` per invocation and passed it to every
dispatch, but only extraction's signature accepted it — chunk, python
transforms, embed, and search_index all reconciled deletions ungated, so a
partitioned invocation would have had each partition silently deleting every
other partition's rows.

- All four kinds now gate their reconciliation, and search's stale-page pass
  skips the same way `rebuild` already does. Deferred, never lost: the next
  unfiltered run still reconciles.
- New `--read-filter FIELD OP VALUE` pushes a predicate into the read, so a
  partitioned job moves only its slice.
- A read-filtered transform over a multi-row parent aborted, because
  classification saw the filtered rows while the scoped reread did not: the
  read filter now rides along with the key predicate. The watch path applies
  filters too, and `--read-filter` with a `state:` selector no longer claims
  `--state` is missing.

### Embedding drift canary (issue #305)

A hosted embedding alias can re-resolve to a new snapshot with your code,
config, and input text byte-identical. Config hashes are computed from *your*
inputs and structurally cannot observe that, and the existing structural checks
pass on any well-formed vectors, so retrieval degrades silently.

The opt-in `embedding_canary` test re-embeds a handful of frozen sentences and
compares them against a committed baseline model, failing below a
`min_similarity` floor you measure for your provider.

### `stel suggest`: the analysis half (issue #361)

#381 shipped the patching half — rendering candidate rows as a reviewable diff
— but nothing produced a candidate row, so the loop never closed. A new example
project fills the contract relation: the transcript corpus in through a
`warehouse://` source, documentation gaps found by SQL, prose drafted by an
`llm:` model, and the candidate contract assembled for `stel suggest dbt
--from`. No new primitive.

### Incremental transform residency is pinned (issue #383)

The transform incident's binding constraint — `_parent_groups` materializing
every parent's rows as Python dicts — was fixed by #384 and #385, but the last
measurement on #383 predates #385 by four hours, so the shape was never
re-checked. It is now asserted rather than inferred: with *every* parent
changed (the re-key case that caused the OOM), rows arrive one `commit_every`
batch at a time and no whole-table frame is materialized. A full refresh still
reads every parent in one frame, which is the recorded exception — the python
transform contract hands the user one DataFrame — and is now pinned as such so
the bounded case is not mistaken for a general guarantee.

### Chunk models hold the bounded-memory contract (issue #423)

Found by #414's audit. Chunk was unbounded on **both** sides: it read the whole
upstream registry into one frame, and accumulated every chunk row for a single
end-of-run publish. The worst-placed of the remaining gaps — chunk feeds embed,
so a corpus could be OOM-killed here before any of embed's bounded-memory work
was reached — and chunking *amplifies*, so the accumulated output was larger
than the input it came from.

- The upstream schema comes from a zero-row probe, `document_id` is validated
  in one projected streamed pass before anything is written, and documents
  stream in batches.
- Chunks publish every `chunk.flush_every` documents (new, default 5000)
  through the same `FlushPublisher` embed and llm use, so an interrupted run
  keeps its published windows and resumes from state.
- `chunk.flush_every` is excluded from `code_version` like every other flush
  cadence: it changes execution, never chunk content, so no existing corpus
  re-chunks.
- No incremental state is invalidated: `chunk_input_hash` values are unchanged
  across the new read path, pinned by a test rather than assumed.

### The bounded-memory contract, stated and enforced (issue #414)

One root cause reached production five times through five stages (#385, #402,
#407, #411, #420). Each fix was local and correct; the sequence says the
missing piece was an invariant, not another patch.

- **Stated**: for every model kind, peak memory is O(flush window) +
  O(per-parent unit) + O(distinct keys), never O(corpus bytes). The key term is
  quantified rather than waved at — ~108 bytes per id, so ~370MB for a
  3.6M-row corpus, and a resuming embed holds two such sets. See
  `docs/architecture/bounded-memory.md`.
- **Enforced on shape**: every `adapter.read_table()` call site in `src/stel`
  is classified — bounded, an exception with its reason, or a gap with its
  tracking issue — and an AST scan fails when a new one appears unclassified.
- **Enforced on property**: stages run with the adapter instrumented to record
  how many rows they materialize at once, so a regression to a whole-table read
  fails with the call site named.
- **Two gaps found by the audit and filed**: `chunk:` (#423) and `llm:` (#424)
  still read their whole upstream. The audit corrected #414's premise that
  #410 had wired the last unbounded path.

### BigQuery search publish no longer dies on a large table (issue #418)

A keyed table snapshot computed its key-domain validation as two unpartitioned
`OVER()` analytic columns attached to the payload. Without a `PARTITION BY`,
BigQuery buffers the whole result in a single worker to produce two scalars —
including a 768-float embedding column — so publishing a search index over
920k rows failed with `Resources exceeded ... analytic OVER() clauses: 99%`,
while a 23k-row index published fine. Scale-dependent, so it shipped unnoticed;
`search` models always pass a key column, so no large corpus could be indexed
on BigQuery at all.

- The key domain is now validated by one aggregate over the key column alone,
  before the payload query starts. The payload carries no analytic frame.
  This is what the DuckDB adapter has always done; BigQuery was the outlier.
- An invalid key domain no longer costs a scan of the payload: the read is
  never started, rather than started and cancelled.
- Validation applies the read's own predicates, so a filtered read is checked
  against the rows it will actually return, and bypasses the query cache like
  the payload query it guards — a cached aggregate would describe a different
  table state than the read, and the generation fence compares table etags
  rather than query results.
- A keyed BigQuery snapshot is now two query jobs rather than one. The
  aggregate scans a single column, so it is cheap next to the payload it
  replaced buffering for, but it is billed. `docs/reference.md` and
  `docs/architecture/adapter-capabilities.md` describe the new shape.

### DuckDB respects a container ceiling (issue #412)

DuckDB sizes its buffer pool from *host* RAM, so inside a container it grows
past the limit the kernel kills at — a read bounded on stel's side still gets
OOM-killed. Found while measuring #410: streaming a table with DuckDB's default
limit grew 594MB → 1756MB across a 100k → 400k row corpus; with a limit set it
stayed flat at 450MB → 505MB.

- stel now detects a cgroup ceiling and hands DuckDB 75% of it, leaving the
  rest for the Python process. Advisory only: it never raises a limit, does
  nothing outside a container, and an explicit setting always wins.
- New DuckDB warehouse profile fields: `memory_limit` (a DuckDB size string, or
  `none` to opt out of both the setting and detection) and `temp_directory`
  (where a bounded DuckDB spills). A malformed size is rejected at profile
  validation rather than from inside the driver mid-run.
- Workstation runs are unaffected — with no container ceiling to detect,
  DuckDB keeps exactly the sizing it had before.

### A pre-0.13 search index now says how to recover (issue #413)

0.13's serving re-key (#355) left indexes published under 0.11/0.12 with their
ledger row under the old key, where nothing looks for it — and the query path
could not tell that apart from never having been published, so it said
`run 'stel run'`. That sends an operator to re-embed a corpus when a one-time
`stel serving migrate-scope` was all it needed. Reported after a live LanceDB
index went dark on upgrade and was recovered by republishing every collection.

- A query against a scope whose state is still under the pre-0.13 key now names
  `stel serving migrate-scope <model>` and says the rows and embeddings are
  intact. The extra ledger read happens only on the already-failing path.
- The v0.13.0 upgrade notes below now mention the re-key and the command; their
  omission is why this surfaced as a live outage rather than a release-note
  chore.
- The re-key is still not automatic on read: it mutates the ledger, which is
  the publisher's job and needs the publish lease a query does not hold. See
  #413 for the discussion.

### Embed input reads are bounded (issue #410)

The input half of the #401 memory work. #401 streamed the output and #407
bounded the resume lookup, but a fresh embed run still read its whole upstream
into one frame before anything else happened, so peak memory stayed O(corpus)
on precisely the run that matters. A 7.3GB chunk table climbed ~1.2GiB/min for
six minutes with zero flushes committed and zero provider calls made; a 10GiB
container would have been OOM-killed at read time.

- An embed run now takes the upstream schema from a zero-row probe, streams
  the id column once to validate it and count the corpus, and streams the rows
  themselves in batches to fill each flush window. Peak residency is a flush
  window plus a read batch, end to end.
- Upstream id validation (NULL, empty, duplicate) still runs ahead of the
  embedding loop, so a contract violation fails before any provider spend
  rather than after the corpus is paid for.
- `streaming_tabular_reads` is now required of an adapter for embed models and
  checked at preflight, not mid-run.
- No incremental state is invalidated: `input_fingerprint` values are
  unchanged across the new read path, so existing corpora do not re-embed.

## v0.13.0 - 2026-08-27

### Upgrading

- **A search index published before 0.13 needs a one-time re-key (issue #355).**
  The serving scope moved from the physical collection to the logical one, so an
  existing index keeps its publication state under a key nothing reads, and
  queries against it fail until it is moved. Run
  `stel serving migrate-scope <search-index>` once per affected index — it is
  idempotent, touches no rows, and does not republish or re-embed. *(Note added
  after release: its absence here caused a live read outage — issue #413.)*
- **Array-valued attribute filters changed shape (issue #397).** `eq`, `ne`,
  and `in` against an `array[string]` search attribute were previously
  accepted and compiled to SQL the engine could not evaluate as intended;
  they now raise, and the new `array_contains_any` operator (JSON-array
  value) is the one accepted for array fields. Update any `--filter` calls or
  saved queries that touched array attributes.
- **A full refresh of an embed or llm model is no longer one atomic swap
  (issue #401).** The first flush replaces the target and later flushes merge
  into it, so an interrupted rebuild leaves a partially rebuilt table that
  the next run completes from state. The trade is deliberate: the previous
  behavior could not rebuild a large corpus at all.
- No incremental state is invalidated by this release. The new cadence
  options (`embed.flush_every`, `llm.flush_every`) are excluded from
  `code_version`, so existing corpora do not re-embed or re-generate.

### Long-running provider stages fail cheap and resume exactly (issue #401)

The incident behind this: a 3.6M-chunk embed run spent 28 hours of paid
Vertex calls and lost every one to a MemoryError at the final end-of-run
publish.

- **Embed models publish and advance state every `flush_every` rows**
  (default 5000). Peak memory is one flush rather than three corpus-sized
  structures; a failure keeps every published window, and the re-run pays
  only for what was actually lost.
- **llm map models flush the same way** (`flush_every`, default 1000) — one
  provider call per input made them the most expensive all-or-nothing stage.
  Fan-out models publish per window through parent-scoped child replacement.
- **The resume path is bounded.** Resuming used to load the whole existing
  target (vectors included, ~90GB at 3.6M chunks) before the first provider
  call; it now streams the id column once and looks up vector reuse one
  window at a time, keyed and projected.
- **The run budget finally sees embeds.** `max_api_calls`,
  `max_input_tokens`, and `max_documents` gate embed runs; reservations
  account for provider request fan-out (a 128-text gemini-embedding batch is
  128 billed requests, and is reserved as such). A budget stop behaves like a
  crash at the same point and reports `budget_exceeded`; raising the cap
  resumes for the remainder.
- **One checkpoint ordering for every flushing stage** (`FlushPublisher`): a
  rebuild clears state before its first write, state advances only after the
  write lands, and publication failures never carry warehouse error text into
  run artifacts.

### DuckDB-native search store (issue #371)

- `type: duckdb` retrieval stores serve vector (`vss`) and BM25 (`fts`)
  search from a DuckDB file — optionally the warehouse file itself, so a
  DuckDB-warehouse project stands up no second system. Needs no extra.
- Approximate (HNSW) indexing is an explicit opt-in
  (`hnsw_experimental_persistence: true`) because DuckDB's HNSW index is not
  WAL-covered; exact search is the default and returns the same rows.
- Hybrid is core-composed RRF over both legs; per-field BM25 scoring keeps
  multi-field text models correctly fused.
- A shared store conformance suite now runs every registered retrieval store
  (LanceDB and DuckDB) against the same contract, gated on declared
  capabilities.
- `examples/agent_transcripts` gains a `dev_duckdb` target that switches
  stores by configuration alone, with tests asserting identical results
  across both.

### Governed context over the network (issues #392, #397)

- **`stel mcp serve --transport streamable-http|sse --host --port`** serves
  many callers with a per-request principal; the stdio environment resolver
  is refused at startup for network transports. Caller identity comes from
  proxy-set headers behind an authenticating proxy
  (`--trust-proxy-principal-headers`).
- **Operator-owned grants (`--grants-relation`)** move authorization from
  caller-supplied claims to a warehouse relation keyed by subject: a forged
  tenant or access-group header buys nothing. Malformed grant rows surface as
  configuration errors, not denials, and the query log records the tenant the
  policy actually filtered to rather than the tenant the caller claimed.
- **Array-valued policy attributes work** (`access_groups: array[string]`,
  the documented agent-context shape): compiled by set overlap on both the
  prefilter and the row recheck, in both authorization providers.

### CLI

- `stel build` streams a running ledger by default instead of printing one
  final table, and the verbose log channel stays alive alongside the TTY
  progress bar.

### Fixes

- DuckDB table snapshots close their Arrow reader on close, so an
  unexhausted snapshot no longer pins the database file (#408).

## v0.12.0 - 2026-08-26

### Upgrading: one reprocess, paid once (issues #363, #385)

Two changes in this release re-key incremental state, and they are shipped
together deliberately so the cost is paid once rather than twice:

- **`extraction:` models re-extract once.** Backend identity dropped the stel
  release (#363), which changes the identity payload itself. After this run,
  a release that leaves backend-reachable code alone no longer re-extracts
  anything — which is the whole point.
- **`transform: materialization: incremental` models reproject once.** The
  parent fingerprint moved to per-row digests so classification can stream
  (#385).

Cached provider responses survive both: they key on the provider contract
identity, not on backend or transform identity. Plan the first run after
upgrading accordingly, and prefer to take it at a quiet time.

### Atomic generation activation for search indexes (issue #355)

- **A rebuild builds into a private generation and activates by pointer.**
  `materialization: full`, `--full-refresh`, and an incompatible change under
  `on_index_change: rebuild` no longer refuse: the new index is built into a
  collection nothing is querying, validated, and only then does the ledger
  pointer move. The previous generation serves every read until that switch,
  so there is no window where the index is empty, half-built, or mixing two
  configurations.
- **The serving scope keys on the logical collection**, so the ledger stays
  readable while the physical collection behind a name is replaced;
  `active_generation` became a pointer to follow rather than a value to
  compare.
- **Superseded generations are retired.** The collection a rebuild replaced,
  and a half-built one left by a publisher that died before activating, are
  both reclaimed — under the publish lease, where "is anything reading this?"
  is already answered by the existing lease protocol, so no timer or
  generations table was needed.

### `stel suggest dbt` (issue #361)

The feedback loop ended at measurement; this is the half that changes a file.
`stel suggest dbt --from <relation> --dbt-project <dir>` reads candidate
suggestions and renders them as a unified diff against the dbt project.
Nothing is written without `--write`, and nothing is ever committed —
promotion of a suggestion stays a human act, reviewed as a diff where the
context actually lives.

### Incremental transform memory follows the change set (issue #385)

- **The parent table is no longer read whole.** Classification streams it and
  keeps one digest per row (~32 bytes) instead of the row, then rows come back
  only for the parents that actually changed, pushed down as an `IN`
  predicate. Peak residency stops scaling with the corpus and starts scaling
  with what changed — the remaining term after #384.
- **The parent fingerprint now hashes per-row digests** rather than the rows
  themselves (`version=2`). Coverage is deliberately unchanged: every column
  still participates, order still does not matter, and repeated rows still
  count — sorting digests preserves multiplicity where an XOR or sum
  accumulator would have silently absorbed it.
- **One-time cost:** the encoding change re-keys every parent, so the first
  run after adoption reprocesses each incremental transform once, then runs
  incrementally as before. Same shape as #363, and pinned in
  `test_frozen_names.py` so it can never happen unremarked.
- Incremental transforms now require the adapter to advertise
  `STREAMING_TABULAR_READS`; both shipped adapters do, and the alternative is
  the whole-corpus read this change exists to remove.

### Promoting candidates into golden sets (issue #380)

- **`golden_sets/<name>.yml`** is the promotion artifact: a reviewed file in
  the project, not a warehouse write, because a promotion is a human
  judgement that wants git review, blame, and revert.
  `stel.promotion.golden_set` materializes it into the relation
  `retrieval_tests.golden_set` already refs — **the evals need no changes at
  all**, closing #329 phase 3's loop.
- **Every promoted query names its sessions**, and `query_text` is required
  and human-owned: the corpus records only a fingerprint unless text capture
  was opted into, and `retrieval_tests` replays each query through `search()`,
  so the reviewer supplying the text is what makes a row re-runnable.
- **The file's `id_space` is checked against the target index's `id_field`.**
  A set promoted in the wrong id space matches nothing and reports zero
  recall — indistinguishable from broken retrieval — so the mismatch is a hard
  error naming both spaces.

### Candidate retrieval judgments from the transcript corpus (issue #380)

- **`stel.transcripts.transforms.retrieval_judgments`** derives #329 phase 3's
  raw material: one candidate row per id a `search_context` call returned,
  judged `cited`, `returned_not_cited`, or `zero_result`. Failed calls
  contribute nothing — a denied or timed-out search returned nothing because
  it failed, not because the corpus lacked a match.
- **Candidates, never goldens.** Nothing in the relation is read by
  `retrieval_tests:` or `eval:`, and nothing promotes itself at any
  confidence (#329 rule 2). `returned_not_cited` is recorded so a reviewer can
  see what else came back, and is explicitly not evidence of irrelevance.
- Every row carries the provenance a reviewer asks for first — session,
  harness, exchange and call ordinal, timestamp — plus `id_space`, so
  promotion reconciles the candidate against the target index's `id_field`
  instead of assuming which id space it is in.
- `examples/agent_transcripts/` gains the model, and its fixtures now include
  a cited retrieval and a zero-result query.

### Transcripts capture stel's own MCP calls (issue #380)

- **`transcript/v1.1`** adds `context_calls` to each exchange: for a
  `search_context` call against stel's own MCP server, the converter now keeps
  the context model, `query_fingerprint`, returned `context_id`s/`chunk_id`s,
  the zero-result flag, and which returned ids the assistant named in the
  prose that followed. A failed call records its MCP `error_code` instead and
  is never counted as a zero result. This is a deliberate, narrow exception to the #360
  reduction — the result body is still dropped — because that reduction
  otherwise discards exactly the retrieval judgment #329 phase 3 consumes.
- The fingerprint uses the same function and domain as the MCP query log, so a
  transcript row joins to a served-side log row without a second convention.
  Recognition keys on the response's own `mcp_context/v1` marker, not on the
  MCP server name (which the operator chooses), so a similarly named tool from
  another server is not mistaken for stel's.
- Query **text** stays out unless `stel transcripts convert|sync
  --capture-context-queries` is passed, mirroring the query log's separate
  `capture_query_text` opt-in. The field is additive: `transcript/v1`
  documents remain valid and read back with no context calls.

### Agent transcript pipeline: stel can read its own exhaust (issue #360)

- **`stel transcripts convert` / `sync`** turn Claude Code and Codex session
  transcripts into `transcript/v1` landing documents — one reduced JSON per
  session, consumed downstream as an ordinary local `json` source. The
  exchange is the unit: each `## [<ordinal>] <prompt>` heading lets the
  existing chunker attribute every chunk to the request that produced it.
  Reduction is the contract: prompts (truncated beyond 4,000 chars) and
  assistant prose land; thinking blocks, tool result bodies, tool argument
  values, sidechain and meta records never do — each tool call reduces to
  name, argument fingerprint, outcome, and dropped-output byte count, and
  file-bearing arguments become per-exchange `files_touched`. `sync` skips
  live sessions (`--min-idle-seconds`, default 300) and writes atomically per
  session id, so a grown session re-lands exactly one document.
- **`examples/agent_transcripts/`** composes the full pipeline with shipped
  primitives only: landing files → json extraction → heading-attributed
  chunks → `agent_context/v1` wrappers (incremental, registry as a keyed
  reference dep) → deterministic embeddings → a governed search index with
  `harness`, `exchange_heading`, `tools_used`, and `files_touched` attributes.

### Example wrappers construct frames from the contract schema (issue #366)

- The `agent_context_from_builtin_pipeline` transforms build their output with
  an explicit schema from `empty_agent_context_frame(grain).schema` instead of
  polars inference, and `docs/mcp.md` documents the pattern: a batch that is
  all-null in an optional column (e.g. `citation_section_path`) otherwise
  infers a Null-typed column that fails — or quietly drifts the schema — on
  the first mixed batch.

### Keyed reference deps: incremental transforms stop reprojecting the corpus (issue #364)

- **`ReferenceDep(name, join_key=...)`** in `IncrementalContract.reference_deps`
  scopes a reference dependency's invalidation to each parent's joined rows:
  the join-key column holds parent identities, and a changed reference row now
  reprojects only the parents it belongs to instead of flipping every parent
  stale. Plain-string entries keep the table-scoped semantics byte-for-byte,
  so existing contracts see no state re-key. Declaring a join key asserts the
  transform derives a parent's children from that reference only through its
  joined rows; null or empty join-key values are rejected at run time.
- The `agent_context_from_builtin_pipeline` example's chunks wrapper is now
  `materialization: incremental` with the registry as a keyed reference — the
  prescribed wrapper pattern no longer pays a corpus-wide reprojection on
  every registry change. Switching an existing transform to a keyed reference
  changes its module source, so the first run after the switch reprocesses
  every parent once and runs incrementally from then on.

### Extraction state now survives releases (issue #363)

- **Backend identity no longer embeds the stel release.**
  `implementation_identity()` hashes source digests only — the backend class,
  its module, `BaseBackend`, and every stel module the backend module
  transitively imports — so upgrading stel re-keys `extraction:` state only
  when a release actually changes backend-reachable code. Third-party parser
  upgrades still invalidate, via the new `parser_identity()` (beautifulsoup4
  for `html`, pypdf for `pdf`); the release-tagged `version()` string remains
  on extracted rows as provenance but no longer enters `code_version`.
- **One-time migration cost:** adopting this release changes the identity
  payload itself, so the first run re-extracts every corpus once (cached
  provider responses survive — they key on the provider contract identity).
  After that, extraction state is stable across releases that leave backend
  code untouched.

### The concept cloud becomes the star map (issue #345)

- **Concepts are positioned by meaning.** `--embed-model` places each concept
  at the centroid of its mention vectors — which the pipeline already
  computed — projected to 3D at export time. No provider calls, and only
  coordinates enter the bundle: never vectors, never text. In the viewer,
  positioned concepts are pinned; a force simulation would erase the
  projection's semantics in seconds, which is a recorded deviation from the
  design comment's "seed then relax".
- **Categorical dimensions are a feedback loop, not a hardcode.**
  `--with-query-log` joins the MCP query log's `returned_chunk_ids` through
  the linking rows to concepts and buckets the counts into a `retrieval`
  dimension — hot, warm, cold, and `never`, the most actionable value on the
  map. Aggregate-only by construction. `--dimension name=model.column` turns
  any concept-keyed categorical column into a dimension; enum fields (#304)
  fit directly.
- **The artifact grew a color-by picker** over entity type plus every declared
  dimension, with per-value legend toggles; retrieval heat renders as
  temperature rather than arbitrary category colors. The dbt DAG plane became
  **lineage mode**, off by default — the star map is the primary view, and the
  toggle drops the plane in beneath with the beams. The page opens focused on
  the hottest retrieved concept instead of the whole graph.
- **Bundle contract v2** (`schema_version: "2"`): `position` and `dimensions`
  on concepts, `DimensionDef` declarations on the bundle, values validated
  against their declared sets at construction. v1 bundles are rejected by the
  version gate as before.
- **It looks like a star map now.** Concepts render as glowing star sprites
  (tinted live by the active dimension), a faint two-layer starfield drifts
  slowly behind a nebula-tinted sky, depth fog fades distant stars, the
  fourteen brightest concepts carry sky-chart labels, and concept edges read
  as constellation lines — faint silver until a star is selected, when its own
  constellation brightens and the rest recede. Rendering degrades to the
  library's defaults when the THREE namespace is unavailable, and the page
  stays fully self-contained.

### GCS listing pushdown composes across filters (issue #378)

`_static_filter_prefix` narrowed the listing only when every `--source-filter`
glob shared one static leading segment, and returned "list everything" the
moment they disagreed — so one filter got the #348 win and two gave it back
entirely, which is exactly what a batched backfill passes. It now lists the
narrowest covering set of prefixes separately and unions the results, with the
scan ceiling applied to the total.

### Incremental transforms commit in batches (issue #379)

Extraction checkpoints as it goes; incremental transforms did not — they
invoked the module over every changed parent, then published and advanced
state in a single call at the end, so a failure at parent 90-of-100 re-paid
all 100. Changed parents are now processed and committed in batches, each
advancing its own parents' state, so a relaunch reclassifies only what did not
finish.

### Parent groups stream rather than materializing the corpus (issue #383)

`_parent_groups` held every row of the parent table as Python dicts, grouped
by parent, purely to fingerprint them — an overhead larger than the Arrow data
it came from. Groups are now produced one at a time, gathered by recorded row
indices rather than by materializing every partition up front.

### Fixed

- **`stel mcp serve` no longer hangs on Windows with gcloud user credentials**
  (issue #365). `google.auth.default()` resolves gcloud-SDK credentials by
  shelling out to `gcloud config config-helper`; under stdio serving that
  child inherits the MCP protocol pipes and never exits, so every warehouse
  call reported a retryable "timeout" that no retry could clear. The ADC file
  is now loaded directly, with no subprocess. The server also opens the
  warehouse once at startup, so a broken credential setup fails loudly at boot
  instead of mid-session.
- **All text I/O specifies `utf-8`** (issue #369). `read_text()`,
  `write_text()`, and text-mode `open()` otherwise fall back to the platform
  locale, which is not UTF-8 on Windows — so a non-ASCII character in project
  YAML, a source document, or a manifest became a decode failure that
  reproduced on one machine and nowhere else. Three of the affected call sites
  were config and source-document reads. The Python standards this follows are
  now recorded in `AGENTS.md`.

### Documentation

- MotherDuck is documented as the shipped managed deployment of the DuckDB
  adapter rather than a planned one (issue #186), and every `stel init`
  template now carries a commented-out MotherDuck target so the local-dev
  graduation path is visible at init.

## v0.11.0 - 2026-08-23

### Rename follow-up: the residual `dbt_ml` spellings each have a recorded decision (issue #321)

- **Scratch directories are renamed to `stel_fetch_*`** — the one residual
  spelling that is safe to move, because nothing persists across runs, no hash
  consumes it, and no consumer reads it. The startup sweep still recognizes
  the pre-rename prefix: it only ever sees directories a dead process left
  behind, so dropping the old name would not fail anything, it would silently
  leak every such directory forever.
- **The owner-PID marker is deliberately *not* renamed with it.** A missing
  marker reads as "not live", so a newer stel would sweep a staging directory
  an older one is still using. No benefit, real risk — now recorded next to
  the name rather than left to be rediscovered.
- **The migration machinery stays, with a written deletion criterion.**
  `stel migrate`, the `LEGACY_*` name constants, and the
  `LegacyWarehouseNamesError` guards are one removable unit, and the criterion
  is verification rather than a date: no warehouse stel connects to still
  carrying pre-rename names. Local DuckDB files under old `target/`
  directories are warehouses too, and each one still holding `dbt_ml_state` is
  a corpus that gets silently reprocessed at provider cost the moment the
  guard stops looking for it.
- The remaining spellings — the backend identity payload key, the run-results
  version key, the emitted dbt source prefix and meta namespace, and the
  classic-ML artifact runtime key — were already pinned in
  `test_frozen_names.py`, each with the reason it cannot move. They are keys
  inside hashes or inside files already on disk, so renaming them invalidates
  incremental state, artifacts, or a consumer's committed dbt models. "Keep
  permanently" is the decision, and it is now stated rather than implied.

### GCS discovery: the cap counts documents, and `--source-filter` narrows the listing (issue #348)

- **`max_objects` counted the raw listing, before `file_pattern`.** A
  production backfill of 511 per-ticker partitions died at run 25 and every
  run after it: a sibling pipeline had written 9,690 `.json`/`.md` sidecars
  under the same prefix, pushing the raw count past 30,000 while the `.htm`
  count the source actually reads stayed at 19,854. The runs failed at
  discovery, over objects the pattern would have discarded. The cap now counts
  matching documents.
- **A too-broad prefix still fails loudly.** Counting matches would otherwise
  remove the protection the raw count was really providing, so a listing that
  keeps scanning far past the cap without finishing is refused — a typo'd
  prefix crawls loudly rather than quietly.
- **`--source-filter` is pushed into the listing prefix.** A run with
  `--source-filter 'AMAT/*'` listed 30,000 objects and kept about 40. When
  every glob shares a static leading segment, that segment narrows the listing
  itself, which is what makes per-partition runs cheap rather than merely
  possible.
- **Only whole segments qualify.** `AMAT*` does not narrow, because it would
  exclude `AMATX/…` which the glob matches; a glob starting with a wildcard
  narrows nothing; and globs with no shared static segment fall back to the
  old listing. Document identity is unchanged — the source-relative path still
  carries the segment the listing prefix absorbed, so no `document_id` moves.
- The filter reaches backends as a **listing hint**. The authoritative filter
  is still applied by the runner over the returned refs, so a backend that
  narrows incorrectly cannot silently drop documents from a run — it can only
  fail to make the listing cheaper.

### Vertex embedding: pack requests to a token budget and issue them concurrently (issue #350)

- **Every embed batch was chopped into 5-text requests issued one at a time.**
  On a production-shaped run that was 3,796 calls for 18,688 chunks — 4.92
  texts per call, and essentially the entire 56-minute wall time. At full
  corpus scale it projects to ~800k sequential calls, roughly eight days of
  waiting for about $69 of tokens. The per-call latency was never the problem;
  the call *count* was.
- **Requests now pack to a token budget** rather than a hardcoded count.
  Measured on the same corpus shape, that is **8x fewer calls** (3,738 → 467,
  averaging 40 texts per request).
- **Splits are issued concurrently**, bounded by `max_concurrent_requests`
  (default 8). Combined with the packing that turns 3,738 sequential round
  trips into ~58 — the difference between a multi-day backfill and an
  afternoon.
- **Responses are still parsed in request order**, so usage accumulation, the
  billed-request count on a failure, and the positional match between vectors
  and `input_ids` are exactly what the serial loop produced. A concurrent
  failure surfaces the lowest-indexed error, which is the one the serial loop
  would have raised first.
- **The new knobs are execution options, not semantic ones**
  (`max_texts_per_request`, `max_tokens_per_request`,
  `max_concurrent_requests`). Tuning throughput must not change the embedding
  identity — that would invalidate every stored vector to make the pipeline
  faster.
- The token estimate is deliberately pessimistic (3.0 chars/token against a
  ~3.9 English average; ~5.7 measured on real filing prose), because
  overshooting the per-request ceiling fails the call while undershooting only
  costs throughput. Raise `max_tokens_per_request` toward the ~20k ceiling if
  you have measured your own corpus.
- `gemini-embedding-*` models still take one text per request: that is a model
  limit, not a tuning choice, and the budget does not override it.

### `on_index_change: online` widens a live search index in place (issue #344)

- **Adding a filterable attribute no longer costs a rebuild.** With
  `on_index_change: online`, a change classification calls compatible — a new
  attribute, or a wider `display_fields`/`return_text_fields` — is applied to
  the published collection instead of refused. The columns are added in place
  and the rows republished from the warehouse to fill them.
- **No embeddings are recomputed.** Vectors come from the upstream table, so
  the cost is an index rewrite rather than provider spend. On a 20k-document
  corpus that is the difference between adding one filter column and paying to
  embed the whole thing again.
- **Only for compatible changes, and only where the store can do it.** A
  changed vector dimension, metric, id mapping, analyzer, or an existing
  attribute's type or filter role is still refused under `online` — the rows
  already written are genuinely invalid, and a capability flag cannot change
  that. Stores advertise `online_schema_evolution`; the policy is rejected at
  compile time against one that cannot widen a live collection.
- **`on_index_change: rebuild` is still rejected at compile time**, now with an
  error that says why: atomic full replacement needs a store that can prove
  atomic generation activation, and none does yet. The previous message
  implied both remaining modes were merely unimplemented.

### The BigQuery pre-release gate now covers what it claims to (issue #347)

- **`docs/release.md` names `tests/test_bigquery_adapter.py` as the gate for
  warehouse-adapter changes, and it did not test the adapter operations
  v0.10.0 added.** `append_rows`, `read_relation`, and `relation_row_count`
  appeared nowhere in that file — not live, not even against the fake client —
  so the documented gate passed while none of them had ever run against
  BigQuery. A gate that reports success on code it does not execute is worse
  than no gate, because it is trusted. Neither method is abstract on
  `WarehouseAdapter`, so implementing the ABC never forced coverage.
- **Live tests for the three**, including the case with real blast radius: an
  append carrying a new column must widen the table rather than fail, since
  log writes are best-effort and a failure there degrades to a warning that
  could go unnoticed indefinitely.
- **A live test for `rename_table`**, the operation `stel migrate` is built
  on. BigQuery has no `ALTER TABLE ... RENAME`, so the adapter copies under
  the new name and drops the old one only once the copy exists — dialect
  specific, moving real data, and previously proven only against a fake.
- **A ratchet so this cannot recur.** A new BigQuery-specific operation
  without a live test now fails the ordinary suite, and the operations that
  still lack one are listed explicitly instead of being invisible. The list
  may only shrink. Of 27 BigQuery operations, 5 had live coverage before this
  change and 10 do now; the remaining 17 are recorded as debt, including
  `materialize_full_chunks`, `materialize_sql_full`/`_incremental`, and
  `replace_children`.
### Search index configuration changes are classified, not just detected (issue #344)

- **Tuning `batch_size` no longer forces a full re-embed.** A published
  collection's fingerprint hashed the *whole* `search:` block, so fields that
  only change execution cadence invalidated the index: changing `batch_size`
  — how many rows a publish sends per call, never what a row contains —
  demanded a blue/green rebuild of the collection at full embedding cost.
  `index_options` did the same and is not read by any code at all.
- **`on_index_change` was inside the fingerprint that decides how to react to
  a fingerprint change.** Adopting a non-default policy therefore tripped the
  very `fail` gate it was adopted to escape. Latent rather than reported,
  because the compiler still rejects the other modes — it would have surfaced
  the moment `rebuild` shipped.
- **A change is now named.** Collections record a semantic descriptor rather
  than only its digest, and a difference is classified per the change table in
  `docs/architecture/semantic-retrieval.md`: an added attribute or a wider
  projection is *compatible*; a changed vector dimension, metric, id mapping,
  analyzer, or an existing attribute's type or filter role is
  *rebuild-required*. The failure says which field forced it instead of
  "configuration changed".
- `on_index_change: fail` remains the default and the only supported policy —
  `rebuild` and `online` are still rejected at compile time — so a classified
  change still stops the run. What changed is that the operator is told what
  moved, and whether the existing collection could have served it.
- **Existing collections are re-stamped in place, never rebuilt.** A collection
  published before descriptors existed carries only the older stamp; the first
  publish after upgrading recomputes that stamp to prove the configuration is
  unchanged and rewrites it. Rows are untouched and there is nothing to run by
  hand. Had the descriptor simply been narrowed, every live index would have
  failed its next publish and demanded exactly the rebuild this change exists
  to remove.

## v0.10.0 - 2026-08-21

### `chunk:` attributes each chunk to its heading (issue #332)

- **`chunk.headings.pattern`** detects section headings while splitting and
  emits a `section` column: the last heading at or before each chunk's start.
  The column rides the embed step's passthrough onto the search index, turning
  "risk factors mentioning tariffs" into `section = 'Item 1A'` plus similarity
  rather than similarity alone.
- **Attribution is exact, not heuristic.** The splitter sees the full document
  and every boundary offset; a downstream transform sees only chunk texts and
  has to re-derive membership from fragments — missing the cases offsets
  settle outright, such as a chunk carrying the next heading in its tail.
- A capture group in the pattern names the section, so the author decides
  whether trailing punctuation belongs to it rather than stel guessing.
- Text before the first heading has no section. `headings:` requires
  `strategy: recursive` (attribution needs source offsets the token splitter
  does not produce); naming a column the upstream already has, or one the
  chunk model generates itself (`chunk_id`, `chunk_index`, …), fails at config
  load rather than overwriting it.
- The section column is created with an explicit string type, so a first batch
  whose pattern matches no headings cannot fix it as an integer column and
  strand every later batch that does find one.
- Complements in-text metadata (#308) rather than overlapping it: that puts
  document context into the embedded text; this is a structured, filterable
  attribute.

### Fixed: DuckDB sessions are pinned to UTC (issue #339)

- **A genuinely-UTC timestamp read back bearing the developer's local
  offset.** DuckDB defaults `TimeZone` to the host's zone and converts
  `TIMESTAMP WITH TIME ZONE` values into it on read, so the publish-time
  "search timestamp attributes must be UTC" check rejected valid data — making
  `timestamp` search attributes unusable for anyone not sitting in UTC, and
  invisible in CI, whose runners are UTC.
- Every session stel opens is now pinned to UTC, **including cursors**:
  `connection.cursor()` starts a fresh session rather than inheriting the
  parent's, so the Arrow snapshot path stayed host-local until it was pinned
  too. Cursors are created through one helper so the next one cannot
  reintroduce it.
- **Content fingerprints were never affected**, verified before changing
  anything: `hashing.canonical_json` normalizes aware datetimes with
  `astimezone(UTC)` before serializing, so incremental state and content
  hashes are identical either way. A hash that differed by developer timezone
  would have been a far worse bug than the one reported.
- The per-`data_type` filter round-trip test now covers `timestamp` too, which
  it could not while publication rejected the value.

### `chunk_overlap` now snaps to a separator boundary (issue #331)

- **Overlap stepped back an exact number of characters**, landing wherever the
  count fell — mid-word for most chunks, which defeated the recursive
  splitter's separator hierarchy for every chunk after the first. Measured
  downstream on a real 835k-char 10-K: **81.5%** of chunks started mid-word
  with `overlap: 100`, against 4.2% with overlap disabled. Work upstream to
  emit real paragraph structure showed almost no boundary improvement because
  the overlap was reintroducing arbitrary offsets on its own.
- The splitter now steps back *approximately* `chunk_overlap` and snaps to the
  nearest break in the hierarchy it already walks, preferring the strongest
  available. On a structured document of comparable shape this takes broken
  words from **79.9% to 0%**, with 84% of chunks starting at a sentence or
  paragraph boundary.
- Snapping is bounded to between half and twice the requested overlap, and
  falls back to an exact slice when no boundary exists in that band. Like
  `chunk_size`, `chunk_overlap` is a target rather than an exact count.
- **Upgrade note.** This changes chunk text for any model using
  `chunk_overlap > 0`, so `chunk_id` changes and those chunks re-embed once.
  Projects that set `chunk_overlap: 0` to work around the old behavior are
  unaffected until they re-enable it — which is now worth doing.

### Vertex reuses its API client instead of rebuilding it per request (#335)

- **The Vertex provider constructed a fresh `genai.Client` on every embed
  batch and every inference call.** Each construction re-runs
  `google.auth.default()`, which under end-user ADC includes a token refresh
  round trip — measured at a 1:1 construction-to-request ratio, 4,252
  redundant credential resolutions in a single production inference run. Cost
  was unaffected; wall time was the blocker, enough to put a 3.93M-chunk
  backfill at days rather than hours.
- Clients are now cached and reused, keyed on their resolved options so a
  request with a different timeout or retry count still gets its own client
  rather than silently inheriting the first one's.
- The cache is **process-wide, not per provider instance** — which is what
  makes it work at all: `get_embedding_provider`/`get_inference_provider`
  build a fresh provider on every call, and `embed_texts` calls one per batch,
  so a per-instance cache would never see a second hit.
- A shared client is no longer closed after each request; doing so would leave
  the cached entry unusable for every later call.
- Audited the other providers, as the issue suggested: Anthropic keeps
  constructing per request deliberately (no auth round trip to amortize, and
  caching would hold a resolved credential in a long-lived object), and vLLM
  issues stateless `urllib` requests with nothing to cache.

### Fixed: date and timestamp search filters (issue #337)

- **A `data_type: date` or `timestamp` search attribute accepted filters that
  always failed at query time.** The predicate compiler rendered temporal
  values as quoted strings, which the query engine reads as text and refuses
  to compare against a `date32`/timestamp column — so config validation and
  index build both passed and the failure landed on the querying agent as an
  opaque `lancedb_vector_search_failed`. Temporal values are now typed
  literals (`DATE '…'`, `TIMESTAMP '…'`).
- Date scoping ("filings since 2020") is the most natural filter for any dated
  corpus, and the only previous workaround was declaring the column as a
  string and relying on ISO-8601 lexical ordering.
- A regression test now round-trips one filtered query per declared
  `data_type` against a real LanceDB store, plus a compiler-level test that
  executes temporal predicates against real `date32`/timestamp columns —
  asserting on the generated SQL text alone would not have caught this.

### Versioned prompts (issue #303)

- **`prompt: { name, version }`** on an `llm:` model resolves
  `prompts/<name>/<version>.md`. Inline `prompt: "..."` keeps working — this is
  an additional form, not a replacement.
- **Resolution is explicit and compile-time.** No `latest` pointer (a moving
  reference reintroduces the mutable-prompt problem), and a missing or
  misspelled version fails `compile` — before source discovery, credentials, or
  any provider call — listing the versions that do exist.
- **`prompt_name` and `prompt_version` are stamped on every output row**,
  alongside the existing `llm_*` provenance columns, and on the run log. That
  is what makes "which prompt produced this row" and "did v4 cost more per row
  than v3" queries rather than investigations; `llm_config_hash` could only say
  that *something* changed.
- **Prompt text never enters an artifact.** `manifest.json` records the
  resolved name and version. This also fixes a pre-existing leak: a native
  `llm:` model's inline prompt was being written into `manifest.json`
  verbatim, contradicting the documented rule.
- Name and version are charset-validated at config load (they become path
  segments), and no component of the path may be a symlink — a symlinked
  `prompts/` or `prompts/<name>/` would otherwise let a versioned prompt read
  operator-local data and send it to a provider.
- **Upgrade note for existing `materialization: incremental` `llm:` models.**
  The two new output columns change the target's schema the next time the
  model publishes rows. With the default `on_schema_change: fail`, that
  publication is rejected. Set `on_schema_change: append_new_columns`, or run
  once with `--full-refresh`, before it next reprocesses. The upgrade itself
  reprocesses nothing: an inline prompt's config hash is unchanged.
- Append-only logs widen rather than break when a later stel adds a column, so
  a `stel_run_log` created before this release gains `prompt_name`/
  `prompt_version` on the next write instead of failing every write silently.
- **`stel prompts lock` / `stel prompts check`** enforce immutability.
  `prompts/lock.json` records what each released version contained and is
  committed, so its diff surfaces a changed prompt in review; `check` is the CI
  gate and exits non-zero when a released version changed, when a version is
  unlocked, or when a locked version's file is gone.
- **`lock` refuses to re-lock a changed release or launder a deletion** without
  `--force`. Otherwise it would be a one-command bypass that teaches the
  workflow the gate exists to prevent — the fix is a new version, not a new
  hash. The content hash covers the stripped text, so a trailing newline is not
  an edit. A lock whose format version is unrecognized fails closed rather than
  reporting success on a schema it does not understand.

### Append-only logs: run history and MCP query history (issues #306, #329)

- **`run_log:`** on a profile target records one row per model per invocation —
  resolved provider identity, rows processed/skipped/written, token and call
  counts, `estimated_cost_usd`, status, duration. Cross-run questions ("what
  has this project spent over 90 days", "did the prompt change move cost per
  row") become queries instead of a directory of `run_results.json` files. A
  `budget_exceeded` row makes a tripped budget visible after the fact.
- **`mcp_query_log:`** records one row per served `search_context` call —
  principal, model, mode, query fingerprint, result count, `zero_results`,
  returned chunk ids, top score, elapsed. Written after authorization and
  policy filtering, so a row reflects only what the caller could see and a
  denied request logs nothing.
- **`capture_query_text` is a second opt-in**, off even when the log is on.
  The fingerprint answers "which questions repeat, and which return nothing"
  without storing what anyone typed.
- **Both are off by default, append-only, and create their relation on first
  write** — turning one on is the whole setup. Both share one primitive, the
  new `WarehouseAdapter.append_rows`.
- **A log never fails the thing it logs.** Writes are best-effort; a failure is
  one warning naming the exception class, and the run or MCP response is
  unaffected. The query-log write happens outside the MCP request deadline, so
  a stalled warehouse cannot turn a served answer into a timeout.
- Both relations are created with explicit column types rather than types
  inferred from the first batch, so a first run with nulls in optional columns
  cannot fix them as the wrong type and strand every later append.

### Warehouse-table sources: start a pipeline from a table (issue #322)

- **`path: warehouse://<relation>`** on a source treats each row of a
  warehouse relation as a document, so text loaded by Fivetran/Airbyte/dlt or
  built by dbt enters `extraction:` pipelines without an export-to-object-store
  hop. Read through the active adapter — dialect stays behind `adapters/`, and
  per-target `source_paths` overrides point each target at its own copy.
- **`key_column` is the row's identity**: its value ends the document path,
  `document_id` derives from that path exactly as for files, and the content
  hash fingerprints the whole row — so the incremental machinery works
  unchanged (changed row re-extracts, unchanged skips, deleted prunes through
  to chunks). Null or duplicate keys are hard errors, not guesses.
- **`path_columns` compose with `--source-filter`**: the declared columns
  prefix the document path, so `--source-filter 'economics/*'` scopes rows the
  way it scopes object prefixes — the existing orchestrator partition seam,
  no new concept.
- Rows are served to backends as plain JSON (ISO timestamps, decimals as
  strings at declared scale, binary as base64); `backend: json` with declared
  `fields:` is the natural pairing. Discovery snapshots the relation once and
  extraction consumes the snapshot. `max_objects` refuses rather than
  truncates.
- Adapters grew `relation_ref`/`read_relation`/`relation_row_count` for
  validated, quoted cross-schema reads; relation names from project YAML are
  validated per part at config load and again at the adapter.

### Classification eval models (issue #309)

- **A new `eval:` model kind** scores a classifier against labelled ground
  truth and publishes metric rows: accuracy, macro-F1, and per-label
  precision/recall/F1/support. It reads two already-materialized relations, so
  it costs no inference and can run on every change.
- **Long format** — one row per metric, so adding a metric never changes the
  schema and `WHERE metric = 'recall'` works.
- **`min_metric`** thresholds one metric, optionally for one label, so a
  regression on a single label gates a build. `accepted_range` cannot express
  this: it bounds every row of a column, and a long-format eval relation mixes
  rates with counts. An absent metric row fails rather than passing — a label
  that stopped being reported is the regression, not a clean sheet.
- **The label universe comes from the predicted field's `enum`** (issue #304),
  so a label the model stopped predicting reports `recall: 0.0` instead of
  vanishing from the report. `labels:` overrides when there is no enum.
- **`unmatched_rows` is published**, counting expected rows with no prediction
  to join to. An inner join alone would report a model that stopped emitting
  rows as a smaller but equally good one.
- Rows carry `predictions_version`, so an incremental eval keyed on `metric_id`
  replaces a re-run of the same predictions and appends a new version — a
  quality time series rather than a single snapshot.
- The scored relations become ordinary `depends_on` edges — derived when the
  model is validated, so every DAG consumer (`stel ls`, the manifest,
  run_results) sees them, not just the runner.
- **Malformed ground truth is loud.** Duplicate `key` values in either relation
  are a hard error (which duplicate wins would depend on warehouse row order);
  expected rows with a null key or label are counted in a
  `unusable_expected_rows` metric rather than silently dropped.
- **`min_metric` gates on the latest evaluation only**, so a historical dip
  cannot fail the test forever and a stale row cannot vouch for a label the
  current version stopped reporting. An incremental re-run of the same
  predictions version fully replaces that version's metric set — a removed
  label's rows are deleted, not left behind with an old `code_version`.

### Enum fields: declare the label set once (issue #304)

- **`type: enum` with `values:`** on a model field declares a closed set in one
  place. A classification task used to write its labels into the prompt, an
  `accepted_values` test, and the provider schema separately, with nothing to
  catch the three drifting apart.
- **The provider output schema** now carries a real `enum`, constraining the
  field at the API boundary rather than asking the model politely.
- **An `accepted_values` check is derived** from the declaration, so an enum
  field is checked without a `tests:` entry and with no hand-typed list to
  drift. An explicit `accepted_values` on the same column is honoured instead
  of duplicated; when the two lists disagree, compile time says so.
- **Prompt injection is the portability fallback.** Where a provider's
  structured output cannot carry an enum, the constraint is stripped from the
  schema and the labels are rendered into the system prompt, so the taxonomy is
  enforced as far as the provider allows and communicated regardless. Every
  shipped provider carries enums natively; a provider declares this with
  `supports_schema_enum`.
- The column materializes as a string, and `emit-dbt-sources` exports it as
  `string` — `enum` is stel's declaration, not a warehouse column type.
- A no-op for existing models: fields without `values:` derive nothing, and
  no cache keys move.

### `chunk:` can put document context where the embedder can see it (issue #308)

- **`in_text_metadata:` on a `chunk:` model** renders upstream columns into the
  chunk text as a small block ahead of it, so a chunk from the middle of a
  document no longer embeds with no idea which document it came from. Fields
  render in declared order; nulls are skipped; naming a column the upstream
  does not have fails before any document is processed.
- **Additive, never a mode switch.** The columns are still carried onto every
  chunk row. SQL reads columns and the model reads only text, and a rendering
  aimed at one reader must never remove the copy the other depends on.
- **The block counts against `chunk_size`**, in the unit the strategy splits
  by, so it does not push chunks past the size the embedder was configured
  for.
  Adding it on top would have pushed chunks past provider input limits, which
  a provider configured without truncation rejects outright. A block that
  leaves no room for text — or that pushes `chunk_overlap` to or past the
  remaining budget — fails with the numbers named.
- **`chunk_id` tracks the rendered text**, like any other text change. Turning
  the option on or editing its field list re-keys that document's chunks and
  invalidates anything downstream keyed on them. That keeps it consistent with
  the `agent_context` `document_chunks` contract, which recomputes the id from
  the stored text and rejects a mismatch. Worth landing before a corpus is
  embedded at scale rather than after.
- `embed:` needs no change: it reads the chunk model's text field, so the block
  reaches the embedding provider on its own.

### The upgrade path explains itself at the first step (issue #324)

- **A missing `stel_project.yml` now looks for a `dbt_ml_project.yml` beside
  it** and, when it finds one, names it and gives the `git mv` — rather than
  reporting only that a file is absent. This is the first thing a pre-rename
  project hits on upgrade, before any of the warehouse-name guards can run, so
  it was the one #313 hazard whose error explained nothing.
- **The "no profiles.yml was found" error names `~/.dbt_ml/profiles.yml`** when
  that is where the global profile still sits. Moving it to `~/.stel/` is a
  manual upgrade step, so the error now points at it.
- Both are **detection only**. Nothing loads a `dbt_ml_project.yml` or reads a
  profile from `~/.dbt_ml/`: two spellings that both work is how the old one
  never dies, and these need to stay one-time, visible steps.

### Flattened the repository layout

- The Python project moved from `stel/` to the repository root, so `uv sync`,
  `pytest`, `ruff`, `ty`, and `uv build` all run from where you already are.
  The nesting was an artifact of the pre-#313 repo holding a differently named
  package; with the repo and the package finally agreeing, a subdirectory only
  bought an extra `cd`.
- The two READMEs no longer collide, which is what deferred this. The root
  `README.md` stays the landing page; the 2,400-line reference that lived at
  `stel/README.md` is now `docs/reference.md`.
- `.gitignore` is a single file again, and CI drops its `working-directory`.
- Nothing in the package moved: `src/stel/` is still `src/stel/`, so imports,
  the wheel contents, and the frozen `stel/<version>` backend identity string
  are untouched.

### A redirect on the old `dbt-ml` PyPI project

- `compat/dbt-ml/` builds a standalone `dbt-ml` 0.8.1 that depends on `stel` and
  warns on import, so an old pin or a stale link resolves to something that says
  where the project went rather than a version frozen at 0.8.0 with no
  explanation. The old `dbt-ml` console script is kept only to print the same
  message and exit non-zero, so a job still shelling out to it fails visibly
  instead of appearing to succeed at nothing.
- It carries no functionality deliberately. Aliasing stel's submodules so
  `import dbt_ml.adapters` kept working would hide the rename behind a facade
  that then has to be maintained and removed.
- `dbt-ml` 0.8.0 is **not** yanked. It still works, and yanking would break
  exactly the pinned user this redirect exists for. Publishing is a one-time
  manual step documented in `docs/release.md`; it is not part of the `stel`
  release workflow and needs a separately scoped PyPI token.

### `concept-cloud --source-name`, and a loud failure when it does not resolve

- `concept-cloud --dbt-manifest` reconstructed the emitted dbt source name as
  `dbt_ml_<project>` and ignored `--source-name` entirely, so any project that
  had overridden the name got a linking node id matching nothing in the
  manifest. The concept-to-DAG edges are the only reason to pass a manifest, and
  they were built only for a node that resolved — so the export reported success
  and rendered a cloud quietly missing them. `--source-name` now plumbs through,
  and a linking node absent from the manifest raises, naming what it looked for
  and which sources the manifest actually declares.
- The default source name now has one owner, `dbt_export.default_dbt_source_name`.
  It was spelled inline at three call sites; a pin on the value would not have
  caught the drift, because all three copies agreed on the string and disagreed
  only about honoring the override. `test_frozen_names.py` pins the prefix and
  scans `src/` for any module rebuilding it by hand.

### `stel --version`

- The CLI had no version flag at all. It reports the installed distribution
  version through the same `_distribution` lookup used everywhere else.

### Tests

- **Budgets are now observed tripping end to end (issue #310).** Accounting had
  unit coverage; enforcement did not, and those are different claims — "the
  ledger raises past the cap" versus "`stel run` exits non-zero, stops before
  the next provider call, and keeps what it already committed". Eight tests
  drive the real CLI over a real project on the offline `deterministic`
  provider, covering the exit code, no overshoot past the api-call cap, token
  and cost caps, resume-after-stop with published rows and state intact, and
  per-model versus run-wide ledger scoping. Mutation-checked, so a guardrail
  that stopped guarding would fail rather than pass quietly.

### Docs

- `docs/release.md` said to put `PYPI_API_TOKEN` in repository secrets, with the
  `pypi` environment as an optional extra. The publish job declares
  `environment: name: pypi`, so an environment secret is the only place it
  resolves from — a repository-level token is invisible to it, and the failure
  lands after the full build and test matrix has run.

## v0.9.0 - 2026-08-20

### Vertex `thinking_budget`, off by default for structured output (issue #307)

- Gemini 2.5 models run dynamic thinking by default and bill reasoning tokens at
  the output rate. For the one-shot structured extraction stel sends over a
  relation that budget buys little, and it was charged on every row with no
  visibility in the YAML. `provider_options.thinking_budget` now exposes it: `0`
  disables thinking, a positive integer sets a budget, and an explicit value is
  always forwarded as configured.
- Omitted, it defaults to `0` only when the request declares an output schema
  (`fields:`) *and* the model accepts a disabled budget — a declared schema is
  the signal that this is extraction or classification, not open-ended
  reasoning. Every other case sends no `thinking_config` at all and leaves the
  model's own default alone: schema-less requests, Gemini 2.5 Pro (which
  enforces a minimum), pre-2.5 models (which reject `thinking_config`), and
  Gemini 3 (which configures reasoning through `thinking_level`). The capability
  check fails safe — an unrecognized model loses the cost optimization rather
  than gaining a failure.
- `thinking_budget` is a semantic provider option, so it rides the existing
  `profile_options_fingerprint` already folded into both the native `llm:`
  config hash and the `backend: llm` extraction cache key.
- `ProviderUsage` gained `thinking_tokens`, appended after `reported_cost_usd`
  so the positional constructor signature separately installed provider plugins
  rely on keeps working. It is reported only when non-zero, so non-thinking
  providers and cache hits keep byte-identical run-results metrics. Thinking
  tokens stay folded into `output_tokens`, so budget enforcement still sees full
  billable spend.

### `agent_context:` projection helpers and a built-in-pipeline example (issue #300)

- `agent_context.project_document_registry_row` and `project_document_chunk_row`
  build contract-shaped rows from an `extraction:`/`chunk:` pipeline. Wrapping
  those primitives in a `transform:` already worked, but it meant
  hand-assembling ~30 contract fields per row across 75-90 lines of Python with
  no reusable helper. Both compute every id and fingerprint through
  `agent_context`'s own `make_*`/`content_hash` functions rather than
  reimplementing them, and the chunk helper copies the parent registry row's
  bitemporal, policy, and freshness fields verbatim — so the cross-relation
  equality `validate_agent_context_relations` requires holds by construction
  instead of by caller discipline. Policy fields are deny-by-default.
- `examples/agent_context_from_builtin_pipeline/` runs the whole path with no
  credentials: `extraction:` → `chunk:` (the real recursive splitter, 4
  documents into 25 chunks) → two short `transform:` wrappers → `embed:`
  (deterministic) → `search:`. The previous worked example treated each document
  as exactly one chunk, so the multi-chunk shape most real pipelines have was
  never exercised.
- **`agent_context:` stays transform-only, and that is intentional** — now
  documented at the point a reader hits it, in
  `docs/architecture/agent-context-v1.md`, `docs/mcp.md`, and the validation
  error itself. Letting `extraction:`/`chunk:` declare it directly is blocked on
  a real conflict, not an oversight: the contract's `document_id` must equal
  `agent_context.make_document_id(source_system, source_key)`, while
  extraction's `document_id` is a different reserved pipeline-generated field
  used as the incremental-state key throughout. Reconciling them would change
  the id algorithm for every extraction model and invalidate existing
  incremental state on upgrade.

### `dbt_ref()` transforms can also declare `depends_on:` (issue #177)

- A transform reading `dbt_ref('...')` was rejected if it also declared
  `depends_on:`. The restriction lived only in `compiler.py`'s validation —
  `execution/transform.py`, `dag.py`, and `dbt_embed/codegen.py` already
  resolved both into one upstream set with no exclusivity assumption. Such a
  model now falls through to the same existence, duplicate, and kind checks any
  other transform's `depends_on` gets, and `declared_dependencies` unions the
  `dbt_ref` target with `depends_on` so the transform contract check matches
  what `run_transform_model` actually puts in the `deps` dict.
- `examples/dbt_ref_roundtrip` + `examples/dbt_ref_roundtrip_dbt` are a
  self-contained pair proving the full round trip in one `dbt build`: stel
  extraction → dbt SQL → stel transform via `dbt_ref` → dbt SQL. Both READMEs
  document the constraint that made a self-contained pair necessary — every
  generated shim resolves its stel project through one shared
  `STEL_PROJECT_DIR`, so a single `dbt build` embeds models from one stel
  project at a time.

### Renamed the project to Constellations, installed as `stel` (issue #313)

- The package, import name, and CLI are now `stel`; the brand is Constellations.
  `dbt-ml` borrowed another project's mark, read as an official dbt integration
  when it is not one, and described the tool by what it sits next to rather than
  what it does. Everything a user types changes: `pip install stel`, `stel run`,
  `stel_project.yml`, `~/.stel/profiles.yml`, `STEL_*` environment variables,
  and the `stel[...]` extras. There is no compatibility shim — a single known
  user, per `docs/compatibility.md`, so a deprecation window would cost more to
  maintain than it could repay.
- **The package rename moved nothing in a warehouse.** The visible internal
  names moved separately, under `stel migrate` — see the next section. What
  stays put permanently: every fingerprint domain, LanceDB collection metadata,
  the validated classic-ML artifact runtime key, the run_results version key
  that Dagster reads, and the emitted dbt source name (`dbt_ml_<project>`, still
  overridable with `--source-name`). Those are invisible to anyone browsing a
  warehouse, and renaming them would cost a full reprocess to buy nothing.
- Provider implementation identity is pinned across the rename. It deliberately
  excludes the release version so cached provider responses survive an upgrade,
  and it was the one identity that tracked our own module layout — letting the
  rename move it would have re-keyed every cached response and every
  `llm:`/`embed:` model's state at once.
- Extraction `code_version` does change, because backend implementation identity
  mixes in both the release version and the backend module path. Extraction,
  `chunk:`, and `embed:` models therefore recompute once on upgrade, while
  `llm:` and `search:` models skip. Verified against a control: a plain 0.8.0 →
  0.8.1 bump with no other change reprocesses exactly the same models, so the
  rename's effect on incremental state is indistinguishable from any patch
  release. **No provider calls result** — embedding and LLM responses come from
  their caches, which is precisely what pinning provider identity preserves.
- To upgrade: install `stel`, rename `dbt_ml_project.yml` to `stel_project.yml`,
  move `~/.dbt_ml/profiles.yml` to `~/.stel/profiles.yml` if you use the global
  location, rename any `DBT_ML_*` environment variables to `STEL_*`, and re-run
  `stel codegen` for embedded-dbt projects — the generated shims now import
  `stel.dbt_embed` and read `STEL_PROJECT_DIR`, so commit the regenerated files
  before the next `dbt build`. Leave `--source-name` values alone, and see the
  next section for `schema:` and `path:`.

### Migrated the visible warehouse names, behind loud failures (issue #313)

- **`stel migrate`** renames stel's persisted internal tables in place:
  `dbt_ml_state` → `stel_state`, `dbt_ml_serving_ledger` →
  `stel_serving_ledger`, `dbt_ml_serving_leases` → `stel_serving_leases`, and
  any `dbt_ml_test_failures__*` inspection tables. Rows are preserved — DuckDB
  uses a transactional `ALTER TABLE ... RENAME TO`, BigQuery a `CREATE TABLE ...
  COPY` that only drops the original once the copy exists. `--dry-run` prints
  the plan. It touches only tables stel owns, only inside the schema the target
  already points at, and refuses rather than guessing if it finds both spellings
  of the same object.
- **Nothing runs against an unmigrated warehouse.** Connecting to a schema that
  holds the old tables raises and names `stel migrate`, exiting 2 as a setup
  error. Without that guard the run would create empty replacements beside the
  old tables, find no prior state, report every document as new, and reprocess
  the corpus at provider cost — green the whole way, because that is exactly
  what a genuine first run looks like.
- **The default schema is now `stel`** (was `dbt_ml`), and the zero-config
  DuckDB file is `target/stel.duckdb` (was `target/dbt_ml.duckdb`). Neither is
  adopted automatically: a project that never wrote `schema:` and connects to an
  empty `stel` schema while a populated `dbt_ml` one exists is refused, with the
  exact `schema: dbt_ml` line to add. The zero-config path is refused at config
  load for the same reason. A project that names its schema or path explicitly —
  every shipped example does — is unaffected and never second-guessed. Moving a
  whole schema stays the operator's decision, not the migration's.
- **`stel_` is now a reserved model-name prefix, added alongside `dbt_ml_`.**
  The old prefix stays reserved even though no internal table uses it any more:
  dropping it would newly *allow* model names existing projects have always been
  told are stel's.
- `list_tables()` now hides the serving ledger and lease tables. They were never
  filtered, so they appeared in `stel ls` and `stel show` as if a user had
  modeled them. It also still hides the pre-rename `dbt_ml_*` internals, so
  debris a crashed pre-upgrade run left behind does not surface as a model.
- To upgrade an existing target: run `stel migrate` once. If your profile never
  named a schema, add `schema: dbt_ml` first (or move the objects yourself and
  keep the new default).

## v0.8.0 - 2026-08-11

### Coalesce small incremental flushes into one publication (issue #293)

- Extraction models gain `extraction.publish_every` (default `1`), a flush
  multiple that coalesces that many `flush_every`-sized flushes into a single
  incremental upsert. On BigQuery this lets a run of many small flushes share one
  `MERGE` — the combined batch scans the target once instead of once per flush,
  cutting bytes billed roughly in proportion — while `flush_every` keeps its
  memory-bounding role. It is generic: the executor buffers the contracted flush
  frames and issues one combined `materialize_incremental`, so every adapter
  benefits and the default (`1`, one frame per publish) is byte-for-byte the prior
  per-flush path.
- State advances only after a publication succeeds, so the invariant holds at the
  coarser cadence: a crash or budget exhaustion with a partial buffer leaves those
  flushes unpublished and retryable, and already-published batches survive. Only
  same-schema flushes coalesce — a schema-on-read model whose columns drift mid-run
  publishes at the boundary, so `on_schema_change` applies exactly as it did per
  flush and a later flush's new column is never folded into (and dropped by) an
  earlier publication's policy. The tradeoffs — peak memory grows to about
  `publish_every × flush_every`, and crash recovery is coarser — are documented
  alongside the setting. `publish_every` is excluded from `code_version` like
  `flush_every`: it changes execution cadence, never output content.

### Document clustering the BigQuery incremental key (issue #294)

- Documented that clustering the target on the incremental/merge key can let
  BigQuery prune the `MERGE` scan (the read side; `update_when_changed` bounds
  the write side) — a likely optimizer optimization to measure, not a guarantee,
  since dbt-ml emits a column-to-column join rather than a static key predicate.
  Also pins the contract: a `cluster_by` change — like any `warehouse_options`
  layout — is inert on an existing table until `--full-refresh` rebuilds it; a
  layout change is not a storage-format change (so it never trips the #289
  fail-fast); `flush_every` governs MERGE count for extraction models only; and
  serializing external runs remains a project responsibility. Regression tests
  lock in the incremental-path contract.

### Safe BigQuery incremental-publication telemetry (issue #292)

- Each BigQuery incremental publication (DataFrame `MERGE`/`insert_overwrite`
  and SQL-model `MERGE`) now logs safe, structured telemetry at INFO: the output
  relation, the BigQuery job id, bytes processed, and DML-affected row count.
  The job id lets an operator match dbt-ml's own jobs against BigQuery job
  history / `INFORMATION_SCHEMA.JOBS`, so many tiny dbt-ml flushes can be told
  apart from an overlapping external orchestrator run. Only job-level statistics
  and the table name are logged — never SQL text or row values. Surfaced under
  `-v` / `DBT_ML_VERBOSE` like the rest of dbt-ml's progress output.

### `table_format: iceberg` for SQL models (issue #290)

- SQL (`transform.type: sql`) models can now materialize a managed Iceberg
  table, so a project can adopt Iceberg as a uniform storage policy without
  carving out its SQL models with `warehouse_options: {inherit: false}`. Full
  SQL materialization stages the query once, builds an explicit Iceberg
  `CREATE TABLE` from its schema, and `INSERT…SELECT`s the rows across — the same
  non-atomic drop → create → insert shape as the DataFrame Iceberg path, gated by
  `iceberg_table_format`. The former compile-time rejection is removed; SQL
  Iceberg models are now gated on the capability like any other Iceberg model.
- The storage-format fail-fast from #289 now also covers SQL incremental models:
  declaring Iceberg over an existing standard SQL-incremental target (or the
  reverse) raises before staging or merging, naming `--full-refresh`.

### Security

- Bump `pypdf` floor to `>=6.15.0` to clear CVE-2026-71852 and CVE-2026-71870
  (fixed in 6.15.0).

### Fail fast on a BigQuery incremental storage-format mismatch (issue #289)

- An `incremental` model that declares `table_format: iceberg` against a target
  that already exists as a standard BigQuery table (or the reverse) no longer
  writes silently through the standard MERGE path while leaving the stored
  format unchanged. `materialize_incremental` now compares the declared format
  against the target's actual `biglakeConfiguration` and raises before any
  MERGE/load, naming the fix: re-run with `--full-refresh` to rebuild the table
  in the declared format. Matching formats and fresh tables are unaffected.

## v0.7.0 - 2026-08-07

### Incremental change detection: `update_when_changed` (issue #281)

- Incremental models can declare `update_when_changed: [col, ...]`, a
  change-detection fingerprint. A matched row is rewritten only when at least
  one listed column differs (NULL-safe) between the batch and the target, so
  re-publishing an unchanged row no longer rewrites its large payload columns —
  on BigQuery that is far fewer bytes billed for the `MERGE` (BigQuery adds an
  `IS DISTINCT FROM` guard to `WHEN MATCHED`; DuckDB deletes only changed keys
  and inserts new-or-changed rows). New rows still insert and changed rows still
  update.
- The listed columns must exist in both the batch and the target (validated
  before any warehouse mutation); `content_hash` and `code_version` are the
  natural fingerprint for extraction models. The option is only valid with
  `materialization: incremental` and is excluded from `code_version`, so
  enabling it is backward-compatible and never reprocesses documents. Leaving it
  unset preserves the always-overwrite behavior.

### Target-aware BigQuery warehouse defaults (issue #284)

- BigQuery profile targets can declare `warehouse_defaults` once inside their
  `warehouse:` block. Model-level top-level `warehouse_options` override those
  defaults, while `inherit: false` opts a model out for a plain or separately
  configured table.
- Iceberg defaults use `external_volume` to derive a unique
  `{target}/{dataset}/{model}` Cloud Storage prefix. A literal default
  `storage_uri` is rejected so separate models or environments cannot silently
  share one physical location.
- Effective defaults and overrides are adapter-validated before source
  discovery, credential construction, or warehouse mutation, and target-level
  defaults also participate in capability and filtered-run safety checks.

### Extraction-time field derivation (issue #282)

- Extraction models can declare a project-local `post_extract` hook that
  replaces each backend result's fields before staging or warehouse
  publication. This lets envelope sources derive text or structured fields in
  memory and omit large raw payloads instead of materializing a raw table for a
  second transform pass.
- Hook modules and options are validated during compilation, apply to ordinary
  and native-batch extraction while verified snapshots still exist, participate
  in incremental `code_version`, preserve backend warnings/metrics, and sanitize
  failures that might otherwise reveal raw document content.
- Generated manifests omit `post_extract.options`, and compiler diagnostics for
  module/option validation failures use a stable message with the unsafe
  exception chain severed.

### Tooling (issue #283)

- Added dbt-ml project skills that package repository workflows for agent-driven
  development. No runtime or public config/behavior contract change.

## v0.6.0 - 2026-08-07

### Cloud object-store retrieval stores (issue #271)

- The `lancedb` retrieval store's `path` now accepts a cloud object-store URI
  (`s3://`, `gs://`, `az://`, plus `s3a`/`gcs`/`abfs`/`abfss` aliases) as well as
  a local path, so a `search:` index can be shared between the machine that runs
  `dbt-ml build` and the machines that serve it (MCP server, search API) instead
  of being pinned to one local disk. A cloud path bypasses project-relative
  resolution and the local `mkdir`, and flows straight to `lancedb.connect()`.
- Cloud credentials follow the repository's reference contract. `storage_options`
  carries non-secret routing only (region, endpoint, …) and is part of the
  store's physical identity, so a changed endpoint yields a distinct safe target
  and state scope; secret-looking keys are rejected. Secrets are supplied through
  `storage_options_env`, a map of option key to environment-variable *name* that
  is redacted from every dump and resolved to its value only at
  `lancedb.connect()`, never stored or fingerprinted.
- Equivalent URI spellings (`s3://`≡`s3a://`, `gs://`≡`gcs://`, trailing slashes)
  canonicalize to one physical target for both the store identity and the
  publisher lock. Local-store identities are unchanged (byte-identical
  fingerprint), so existing state scopes keep resolving.
- The single-host publisher lock, which has no local disk to live on for a cloud
  store, defaults to a fixed per-machine directory (not a `TMPDIR`-derived path,
  which varies per process/container). Deployments whose publishers run in
  separate mount namespaces set `publisher_lock_dir` to a shared volume. The
  single-host boundary is unchanged: cross-host publication still requires the
  reserved provider-enforced fencing capability.

### Progress output for long-running builds (issue #268)

- `dbt-ml run` and `dbt-ml build` accept `-v` (also `DBT_ML_VERBOSE=1` for
  orchestrated runs) to emit per-source discovery counts, per-model start/finish
  lines, and a live per-model progress bar on a TTY. Non-TTY stderr (e.g. a
  Dagster capture) gets the same events as plain INFO log lines. Default output
  is unchanged, and all progress goes to stderr so `--json` on stdout stays a
  single parseable payload.
- Exactly one verbose channel is active at a time (bar *or* log lines), so the
  bar is never corrupted by overlapping log records and events are not
  double-printed. `run --threads N` uses the log-line channel even on a TTY,
  since parallel per-model bars on one terminal would interleave. With
  `--source-filter`, the reported per-source count is the post-filter selected
  count, so it reflects what is actually processed.
- Verbose is deliberately capped at INFO; DEBUG-level log sites carry
  unsanitized exception text and are not exposed through the flag.

### Runtime partitioned extraction: `--source-filter` (issue #266)

- `dbt-ml run`/`build` accept a repeatable `--source-filter GLOB` to process only
  source documents whose relative path matches a glob (e.g. `--source-filter
  'AAPL/*'`), for partitioned or backfill runs over a large corpus. A filtered
  run is additive/upsert-only: it never deletes and cannot be combined with
  `--full-refresh`.

### Provider retry classification (issues #258, #263)

- Inference provider errors now preserve the underlying HTTP status so the
  runner can distinguish retryable (429/5xx) from permanent (4xx) failures
  instead of treating every provider error alike.
- Anthropic native-batch failures now carry the same retry-vs-permanent
  classification rather than surfacing unclassified.

### BigQuery incremental state at scale (issues #256, #260)

- The BigQuery adapter's state and child-row methods no longer pass the full
  key/record set as unbounded array query parameters, which failed at scale (a
  ~75k-record corpus). `_merge_state`, `replace_children`,
  `delete_rows_and_state`, `delete_rows`, `delete_state`, and
  `_fetch_state_subset` now either batch by a bounded request size or stage the
  keys/records into a temp table referenced inside the single transaction, so
  the atomic multi-statement guarantees (#229) are preserved.

### 3D concept cloud (issue #255)

- Added an end-to-end proof-of-concept that renders a 3D concept cloud over the
  dbt DAG (milestones 1–3).

### Reliability and safety fixes

- Harden GCS source error handling and resource cleanup, mapping SDK errors to
  concise, response-body-free messages that surface the HTTP status (#265).
- Keep raw warehouse text out of SQL-model error messages (#262).
- Preserve the sanitized exception cause on generic snapshot/credential adapter
  failures instead of dropping the chain (#261).
- Bound and self-heal fetch-staging disk usage during extraction so a large or
  interrupted run cannot leave unbounded scratch behind (#273).

## v0.5.0 - 2026-08-04

### Complete the data-quality checks: chi-squared, golden sets, LLM-judge (issue #10)

- `drift` gains a `chi_squared` metric (Pearson goodness-of-fit statistic of the
  current counts against the baseline-expected counts). Unlike the bounded
  PSI/KS/JS metrics it scales with sample size, so its `max` is calibrated per
  corpus.
- Added the `golden` test type: compare a model's rows to a checked-in golden
  model referenced by `to: ref(...)`, joined on `key`, with optional per-column
  numeric `tolerance` and an `exhaustive` flag (fail on unexpected extra rows).
  Missing golden keys and column mismatches fail; `--store-failures` persists the
  offending keys and which columns diverged. The golden model is an ordinary
  model built first as a DAG dependency (same path as `relationships`).
- Added the optional `llm_judge` test type: samples up to `sample_size` rows
  (deterministically by `seed` — a stable sort precedes sampling so warehouse row
  order cannot change the sample), asks the profile's `llm:` provider whether each
  `column` value meets `criterion` (structured boolean verdict via the shared
  inference path), and fails when the pass rate falls below `min_pass_rate`. It is
  a sampled escape hatch for subjective quality, not a deterministic gate. The
  test runner threads the resolved profile and run budget through `build` and
  `test`, so judge calls honor `llm.provider_options` and the run-wide
  `llm.budget` caps just like `llm:` models, and a project declaring `llm_judge`
  without an `llm:` profile fails preflight before any model is built.
- `golden` numeric `tolerance` now also covers `DECIMAL`/`NUMERIC` columns, and
  duplicate keys are surfaced (a golden-side duplicate errors; model-side
  duplicates fail the check) rather than silently collapsing.
- With these, #10's deterministic distribution/embedding/golden checks are
  complete; only provider-specific extensions remain.

### LLM `model_assertion` relation extractor (issue #240)

- Added the `model_assertion` extractor to `extract_relations`, the first
  built-in transform to call an LLM. Per document it asks a governed inference
  provider which of the schema-controlled `relation_types` hold between the
  in-scope candidate mention pairs, with a `confidence`; assertions at/above
  `threshold` are `asserted`, below are `no_relation`, and a pair mapped to
  conflicting types is `ambiguous`. Out-of-allow-list types and hallucinated
  mention pairs are dropped, so the model can only assert governed relations.
- It runs through the same shared structured-inference core as the native `llm:`
  kind (`extract_fields_with_usage`, `output_cardinality: many`), so caching,
  retries, and credential resolution are shared, and the run-wide `llm.budget`
  caps (`max_api_calls`, token, and cost limits) are charged and enforced per
  call. Provider, model, and credentials resolve from the profile's `llm:` block
  only; a model using it must set `transform.uses_llm: true`, enforced at compile
  via a new transform `requires_llm(options)` hook, and the resolved provider
  identity folds into the model's code version so a provider/model change
  reprocesses the table. A malformed provider response fails the run rather than
  silently deleting a document's relations, and confidences outside `[0, 1]` (or
  non-finite) are dropped.
- Evidence text and raw provider responses never enter logs or artifacts — only
  the shaped relation grain (`relation_type`, `directed`, `status`, `confidence`,
  mention IDs/offsets, extractor identity) is published. Unit tests inject a
  deterministic fake; a driver test exercises the full path offline through the
  `deterministic` provider.

### Run-over-run drift checks (issue #10)

- Added a `drift` test type: compares a column's distribution against the same
  field in a baseline model referenced by `to: ref('baseline')`, failing when
  the divergence exceeds `max`.
- Metrics: `psi` (Population Stability Index, default), `ks` (Kolmogorov-Smirnov,
  numeric only), and `jensen_shannon`. Numeric columns are compared over
  baseline-quantile bins (`bins`, default 10); categoricals over their value
  proportions. `field` maps to a differently-named baseline column.
- The baseline is an ordinary model you snapshot and reference — an explicit,
  git-reviewable comparison rather than an implicit last-run store — and it
  becomes a DAG dependency of the tested model (same path as `relationships`),
  so it is built first. Deterministic and offline; a non-numeric/numeric
  mismatch and `ks` on a categorical column fail with actionable messages.
  Chi-squared and the optional LLM-judge tier remain tracked in #10.

### Distribution data checks (issue #10)

- Added three deterministic single-column distribution test types:
  - `column_stat` — a numeric column's `mean`/`min`/`max`/`sum`/`stddev`/
    `median`/`quantile` must fall within `[min, max]`.
  - `cardinality` — distinct-value count (`min`/`max`) and/or distinct ratio
    (`min_ratio`/`max_ratio`).
  - `outlier_rate` — fraction of numeric outliers (`method: iqr` with `k`·IQR,
    or `method: zscore`) must be `<= max_rate` (default 0); honors
    `--store-failures`.
- All compute in process, validate options at compile time, skip nulls/non-finite
  values, and fail actionably on a non-numeric column. The `arxiv_papers` example
  gains `column_stat`, `outlier_rate`, and `cardinality` checks. Run-over-run
  baselines and drift metrics (PSI/KS/chi-squared) remain tracked in #10.

### Embedding-quality data checks (issue #10)

- Added four deterministic, offline test types that operate on the vector column
  of an `embed` model, extending the quality-check framework:
  - `embedding_valid` — per-vector dimensionality, finiteness, L2-norm bounds
    (`min_norm`/`max_norm`), and zero-vector rate (`max_zero_rate`, default 0).
  - `embedding_variance` — collapse guard: mean per-dimension variance must be
    `>= min_variance`.
  - `embedding_duplicates` — exact-duplicate-vector rate `<= max_rate`
    (default 0), detected by hashing.
  - `embedding_outliers` — fraction of vectors beyond `z` (default 3) standard
    deviations of the centroid distance must be `<= max_rate` (default 0).
- Each check reads only the vector column (memory proportional to the embedding
  data, not the whole relation) and computes in process — no provider call. A
  zero/NaN embedding and representation collapse are common silent provider
  failures that `not_null` cannot see. Options are validated at compile time,
  and the `economic_entity_links_embeddings` example gains `embedding_valid` +
  `embedding_variance` checks.

### Removed mypy; ty is the sole static type checker, now project-wide (issue #49)

- Completed the mypy → ty migration: `ty` has been the required, blocking type
  checker since v0.3.0 and ran clean alongside mypy for two release cycles. With
  parity confirmed, mypy is removed — the `mypy` dev dependency, the
  `[tool.mypy]` configuration, the CI and release-workflow mypy steps, and the
  mypy contributor/release guidance are all gone.
- Extended ty coverage from `src/dbt_ml` to the whole project — `tests`,
  `examples`, and `scripts` are now type-checked too (previously neither checker
  looked at them). Resolved ~160 findings this surfaced with real annotations,
  narrowing, and `cast(Any, …)` at test-double boundaries rather than broad
  suppressions. Annotation-*presence* (Ruff `ANN`/`PYI`) stays enforced on
  package source only; `[tool.ty]` rules are unchanged.

### Vertex AI Gemini inference provider (issue #17)

- Added `VertexInferenceProvider` as a core built-in, so `provider: vertex` now
  covers **both** structured generation and embeddings (the Vertex embedding
  provider shipped earlier). The inference and embedding registries stay
  separate but share the `vertex` name.

### `dbt_ref` source: consume dbt-built tables (issue #177)

- A dbt-ml transform can now read a dbt-built table by declaring
  `source: dbt_ref('<dbt_model>')`, closing the bidirectional gap in the
  embedded dbt-duckdb integration (Architecture A). These models run in embedded
  mode via `dbt-ml codegen` + `dbt build` — the standalone runner rejects a
  `dbt_ref(...)` source with an actionable error, since only dbt can resolve it.

### Fixed

- BigQuery `search:` model builds no longer fail during state reconciliation
  with `BigQuery state page read failed` (issue #249). BigQuery requires the
  table alias *before* `FOR SYSTEM_TIME AS OF …`; the state-page reader and its
  absence-probe subquery emitted it after, a syntax error.

### Dependencies

- Raised `cryptography` to `>=50.0.0` (CVE-2026-69247, flagged by `pip-audit`)
  and re-locked.

## v0.4.0 - 2026-07-31

### Typed relation extraction over entity mentions (issues #220, #240)

- Added the `dbt_ml.text.transforms.extract_relations` transform, which emits a
  child table of relations between the entity mentions of a document (one row
  per related pair), anchored on the stable mention IDs from the NLP entity
  table.
- The output grain distinguishes three relationship kinds via a `method` column
  — `co_occurrence` (proximity), `rule` (deterministic typed rules), and
  `model_assertion` (learned/LLM) — so a consumer never mistakes co-occurrence
  for a semantic assertion. Rows also carry `relation_type`, `directed`,
  `status` (`asserted`/`ambiguous`/`no_relation`), `confidence`, subject/object
  mention IDs and offsets, participating labels, and extractor identity/version.
- Two deterministic, offline extractors ship:
  - `co_occurrence` — two mentions co-occur when they share a sentence
    (`scope: sentence`) or fall within `max_char_gap` characters
    (`scope: window`). Symmetric, so each unordered pair yields one
    `directed: false` row with a stable orientation and `relation_id`.
  - `rule` — directed, typed relations from operator-declared label rules
    (`subject_label`, `object_label`, `relation_type`); the distinct rule
    relation types are the schema-controlled set the model can emit, and the
    subject/object orientation follows the rule rather than text position.
  Both support an optional `labels` allow-list and a `max_pairs_per_document`
  guard that fails closed on a pathological document; evidence text is withheld
  unless `include_mention_text: true`.
- Learned/LLM extractors slot into the same extractor registry without touching
  transform execution (the seam pattern from entity-linking resolvers); the
  generic structured-LLM path (#144) remains the way to run one. A deterministic
  fake extractor in the test suite exercises typed/directed/scored/multi-status
  rows through the driver.
- Relations materialize `full` or `incremental`; the incremental path re-derives
  exactly a changed document's relation rows (issue #218). Added
  `document_relations` (co-occurrence) and `document_typed_relations` (rule)
  models to the `economic_nlp` example.

### Entity linking: fuzzy resolver, incremental materialization, governed-context composition (issue #217)

- Added a third entity-linking resolver, `resolver: fuzzy`, that matches mention
  text against alias text by deterministic offline string similarity. `metric`
  selects `trigram_dice` (character-trigram Dice, default) or `jaccard_token`
  (whitespace-token Jaccard); both score in `[0, 1]`. A required `threshold`,
  `ambiguity_margin`, and the `matched`/`ambiguous`/`unmatched` statuses behave
  as for `vector_similarity`, and the similarity is written to `match_score`.
  Matching is case- and width-insensitive by default (`normalize: false` scores
  raw surface forms). No optional extra, network access, or credentials.
- `link_entities` now supports `materialization: incremental` for every resolver
  (issue #218): documents in the `mentions` model are the parents and the
  `aliases` model is a whole-table reference input, so an unchanged corpus
  re-links nothing while any alias edit re-links every document. Both
  `economic_entity_links` and `economic_entity_links_embeddings` example projects
  now materialize incrementally.
- Added `dbt_ml.agent_context.project_entity_link` and `entity_link_method` to
  project a matched link into the agent-context `context_entity_links` grain
  (issue #145). The link's `canonical_id` becomes the row's `entity_key`, so a
  governed metric keyed on the same namespace/name/canonical value resolves to
  the identical `entity_id` — the cross-plane join key for combining documentary
  evidence with structured metrics (issues #132/#147). Unresolved mentions
  cannot be projected.

### Declarative `for_each` matrix model expansion (issue #57)

- Added a `for_each` key to `ModelConfig`. Declaring it on a model turns it
  into a template: dbt-ml expands it into one concrete `ModelConfig` per
  cartesian-product combination of the declared axes and removes the template
  from the model list.
- Variant names follow the pattern `<base>__<axis>_<slug>__…` using
  identifier-safe slugs (letters and digits only; dots, spaces, and other
  punctuation replaced with `_`; long values truncated with an 8-character
  SHA-256 suffix). Every variant automatically receives the base model name as
  a tag so it can be selected with `--select tag:<base_name>`.
- Placeholder syntax: write `${matrix.<axis>}` anywhere in a string value in
  the model config. An exact-match placeholder (`"${matrix.min_df}"`) is
  substituted type-preservingly — an integer axis value yields an integer, a
  list yields a list, and so on. A placeholder embedded in a longer string
  (`"prefix_${matrix.label}_suffix"`) is interpolated as a string. Typed
  fields such as `chunk_size` and `dimensions` accept placeholder strings in
  the template because expansion runs on raw YAML dicts before Pydantic
  validation.
- Expansion is a deterministic pass in `config/loader.py` before dependency
  resolution, so `transform.path` values that contain placeholders are resolved
  to real paths before SQL ref discovery runs, and everything downstream — the
  DAG, selectors, runner, incremental state, manifest, and docs — sees ordinary
  concrete models.
- Up to 256 variants per template; the config validator catches empty axes and
  non-identifier axis names at YAML parse time; slug collisions and the
  expansion limit produce `ConfigError` at load time.

### BigQuery Iceberg/BigLake managed tables (issue #163)

- Added `table_format: iceberg` to BigQuery `warehouse_options`, storing a model
  as a BigLake managed Apache Iceberg table in Cloud Storage. It pairs with a
  required `connection` (a Cloud Resource connection, or `DEFAULT`) and
  `storage_uri` (a `gs://` location).
- Iceberg targets are created with explicit column DDL derived from the model's
  output schema via a new polars→BigQuery type mapping (`List`/embedding-vector
  columns become `ARRAY<T>`, structs become `STRUCT<…>`); BigQuery's unsupported
  Iceberg column types (`JSON`, `GEOGRAPHY`, `BIGNUMERIC`, `INTERVAL`) are
  rejected before any warehouse call.
- Because BigQuery Iceberg tables support neither `CREATE OR REPLACE` nor a
  truncating load, `full` models are replaced by drop → create → append — not
  atomic, gated by a new `iceberg_table_format` capability rather than
  `atomic_full_replace`. `incremental` models `MERGE`/`insert_overwrite` in
  place, and `on_schema_change: append_new_columns` evolves the schema with
  `ALTER TABLE … ADD COLUMN`.
- Interaction matrix: time partitioning only (no `int64` range), and
  `kms_key_name` is rejected with Iceberg (customer-managed encryption on managed
  Iceberg is not yet supported). The live round-trip test is gated on
  `DBT_ML_BQ_TEST_PROJECT`, `DBT_ML_BQ_TEST_CONNECTION`, and
  `DBT_ML_BQ_TEST_STORAGE_URI`.

### Deterministic keyphrase extraction (issue #219)

- Added the `dbt_ml.text.transforms.extract_keyphrases` transform, which
  extracts a ranked keyphrase child table from the NLP token child table. No
  IDF, no learned model, no optional extra — the same token table and the same
  options always produce the same output.
- Candidates are contiguous lemma n-grams (configurable `min_phrase_length` and
  `max_phrase_length`, default 1–3) formed within sentence boundaries. Boundary
  tokens must not be stop words and must not carry a POS tag in the configurable
  `stop_pos` set; interior tokens are unrestricted, so phrases like "rate of
  return" are valid 3-grams. Score is normalized term frequency (occurrence count
  / total candidate n-gram count in the document); tie-breaking is alphabetic on
  `phrase_lemma` for deterministic rank assignment.
- Output is a child table with one row per `(document_id, phrase_lemma)`:
  `phrase_id` (stable hash), `rank`, `score`, `phrase_lemma`, `phrase_length`,
  `token_start`, `token_end`, `sentence_index`, plus the five NLP identity
  columns and `extractor`/`extractor_version`. Phrase text is opt-in
  (`include_phrase_text: true`) because it is a verbatim excerpt of the source
  document.
- Supports `declared_incremental_contract` with `parent_key="document_id"` and
  `child_key="phrase_id"` — re-extracting a changed document replaces exactly
  its keyphrase rows, consistent with `nlp_tokens` and `nlp_entities`.
- Added a `document_keyphrases` model to the `examples/economic_nlp` pipeline.

### Deterministic document tone/sentiment (issue #216)

- Added the `dbt_ml.text.transforms.document_tone` transform, which scores
  per-document tone by matching the token child table against an operator-owned
  tone lexicon (`term`, `category`, optional `weight`). It is deterministic and
  reads tables, not text, so it needs no optional extra and no LLM — a general
  sentiment score is never presented as an economic fact.
- Signals are lexicon categories selected by an explicit `emit:` list, so general
  polarity (`positive`/`negative`) and domain signals (`uncertainty`,
  `hawkish`/`dovish`, …) stay separate and the output schema is fixed at compile
  time. Each emitted category produces a normalized `<category>_score` and a
  `<category>_hits` count, plus `token_count`, `matched_token_count`, `coverage`,
  and a `status`.
- Scores and coverage divide by `token_count` and are `null` — never a misleading
  `0` — when a document falls below `min_tokens` (`status: insufficient_text`).
  Optional negation flips a matched term preceded by a negator within a bounded
  same-sentence window; negators are configurable for non-English lexicons.
- The lexicon's content is fingerprinted as `lexicon_version` so an edit is
  visible to downstream invalidation without retaining the lexicon; `scorer` and
  `scorer_version` identify the deterministic path so a future learned scorer is
  additive. Tokens whose `nlp_language` disagrees with the configured `language`
  fail the run. No document text or matched phrases reach the output;
  `include_fields` carries publisher/release-date metadata onto the tone row.
- Added a `document_tone` model and committed tone lexicon to the
  `examples/economic_nlp` pipeline.

### Incremental Python transforms with child-row deletion (issue #218)

- One-to-many Python transforms may now declare
  `declared_incremental_contract(options)` and run with
  `materialization: incremental`. The runner skips parents whose input and code
  version are unchanged, invokes the transform only on changed and new parents,
  and replaces a changed parent's children by deleting on the parent key and
  upserting on the child key — so an unchanged corpus performs no provider work,
  a shrunk parent leaves no orphan child rows, and a removed parent's rows and
  state are deleted.
- The `IncrementalContract` names the output `parent_key` and `child_key`, the
  `parent_source` dependency (and its key column) that defines the parents, and
  whole-table `reference_deps`. A change to any reference dependency (such as the
  `link_entities` alias table) invalidates every parent. The contract is
  required for incremental Python transforms and validated against `depends_on`
  at compile time, so a grain mismatch is a compile error rather than a
  wrong-key delete at build time.
- `nlp_tokens`, `nlp_entities`, and `link_entities` declare the contract and can
  now materialize incrementally. State advances only after a successful
  publication; a failed publication reprocesses the affected parents on retry
  and never advances their state past the failure. The active warehouse adapter
  owns the delete, upsert, and state operations, and incremental materialization
  fails preflight on an adapter lacking the required capabilities.

### Entity-linking resolver registry + vector-similarity resolver (issue #217)

- Introduced a resolver seam behind the `link_entities` `resolver:` option so
  additional resolvers slot in without changing the output schema. The default
  remains `alias_table`; validation is a discriminated union, so an unknown
  resolver is rejected during `dbt-ml compile` with the valid names listed.
- Added the `vector_similarity` resolver, which links a mention's precomputed
  embedding to alias embeddings by `cosine`, `dot`, or `euclidean` similarity at
  or above a required `threshold`, populating the reserved `match_score` column.
  Candidates within `ambiguity_margin` of a namespace's top score are preserved
  as `ambiguous` rows rather than silently resolved to the arg-max; the
  `matched`/`ambiguous`/`unmatched` statuses, privacy defaults, and output
  schema match the alias-table resolver exactly.
- The resolver consumes vectors produced upstream by the `embed` model kind, so
  credentials, provider batching, and versioned embedding identity stay in that
  executor and the linker remains a deterministic, offline transform. It refuses
  to compare vectors from different embedding spaces: when both sides carry an
  `embedding_config_hash`, a mismatch fails the run rather than emitting
  meaningless links. The `alias_set_version` fingerprint now covers the alias
  vector set so alias embedding changes invalidate downstream.
- Added a runnable, credential-free `examples/economic_entity_links_embeddings/`
  pipeline using the built-in `deterministic` embedding provider.

### Atomic parent-scoped child replacement (issue #229)

- The three-step incremental publication sequence (delete old children, insert
  new children, advance state) is now a single atomic warehouse transaction for
  changed parents, eliminating the window where a crash left children and state
  inconsistent. A new `replace_children` adapter method wraps the three steps; a
  new `ATOMIC_PARENT_CHILD_REPLACE` capability advertises support. Both DuckDB
  and BigQuery implement it: DuckDB uses its `_transaction()` context manager;
  BigQuery stages new rows outside the transaction then runs a single
  `BEGIN TRANSACTION … COMMIT TRANSACTION` multi-statement script containing the
  DELETE, MERGE, and state MERGE.
- Removed parents still go through the existing `delete_rows_and_state` path;
  only the changed-parent child replacement is now atomic.
- `chunk`, `llm` (many-cardinality), and incremental Python transform executors
  are migrated to `replace_children`.
- `_require_incremental_capabilities` now checks for
  `ATOMIC_PARENT_CHILD_REPLACE` instead of `ATOMIC_KEYED_UPSERT`.

### Fixed

- BigQuery `embed:` → `search:` pipelines no longer fail with "Search vector
  field must use a numeric list warehouse type" (issue #226). The BigQuery
  adapter now enables Parquet list inference on every load, so `List`-typed
  columns (including embedding vectors) materialize as native `ARRAY<T>` rather
  than a nested `RECORD`, and read back as a numeric Arrow list. Tables that
  were already materialized with the old `RECORD` layout need a
  `--full-refresh` to be rewritten.

## v0.3.0 - 2026-07-28

### Deterministic alias-table entity linking (issue #217)

- Added the `dbt_ml.text.transforms.link_entities` transform, which resolves
  entity mentions to canonical economic identifiers — CIK, ticker, agency,
  ISO 3166, or project-defined keys — through an operator-owned alias table.
  Matching is deterministic and offline: `exact` compares mention text as-is,
  `normalized` applies NFKC + casefold + whitespace collapse, and configured
  methods run in order so the first method producing candidates for a namespace
  wins that namespace.
- Every mention yields an explicit outcome. A namespace resolving to one
  canonical ID is `matched`; several candidates are preserved as one
  `ambiguous` row each rather than silently guessed; nothing found is
  `unmatched`. `on_ambiguity: error` fails the run instead.
- Link rows carry a stable `entity_link_id`, resolver identity and version, and
  an `alias_set_version` fingerprint of the effective alias set, so alias-table
  edits are visible downstream without retaining alias contents. `match_score`
  is reserved (always null) so a future score-producing resolver will not change
  the published schema.
- Matched mention text is withheld unless `include_mention_text: true` is
  explicit and is never folded into `entity_link_id`; `include_fields` keeps the
  allow-list rules used by the NLP transforms.

### Document-level NLP aggregate features (issue #215)

- Added the `dbt_ml.text.transforms.nlp_document_features` transform, rolling the
  token, entity, and entity-link child tables up to one typed row per document so
  downstream dbt models and classic ML no longer each reimplement the same
  aggregation. It requires no optional extra — it reads tables, not text.
- `tokens:` is the required aggregation spine; `entities:`, `links:`, and
  `documents:` are optional. With a `documents:` dependency the parent table
  defines which documents get a row, so a document with no tokens still appears
  with zero counts instead of vanishing.
- Base features (`token_count`, `sentence_count`, `entity_count`,
  `unique_lemma_count`, `lexical_diversity`, `stop_ratio`, `alpha_ratio`) default
  to whatever the configured dependencies support. Every other rollup —
  `pos_counts`, `pos_ratios`, `entity_label_counts`, `link_namespace_counts`,
  `link_status_counts` — is an explicit list, so the output schema is fixed at
  compile time and never depends on warehouse contents.
- Ratios divide by `token_count` and are `null` at a zero denominator, never `0`
  or `NaN`; `sentence_count` is `null` when a pipeline ran without a parser; a
  configured POS or label a document never uses is `0`. Aggregation is vectorized
  polars group-bys rather than per-document Python.
- Identity columns pass through per document, and a document whose child rows
  disagree on model identity — or whose token and entity tables disagree with each
  other — fails rather than claiming one reproducible identity. No document,
  token, or entity text reaches the output.

### Compile-time reconciliation of transform dependencies

- Python transforms may now expose `declared_dependencies(options)` returning
  the complete set of model names their options require. Implementing it asserts
  that options fully determine the transform's inputs, so the compiler enforces
  that `depends_on` matches exactly. A misspelled or stale dependency reference
  in `link_entities` previously passed `compile` and failed partway through
  `build`, after upstream models had already been materialized; it is now
  rejected during preflight with a file, line, and column diagnostic.

### Classic NLP enrichment (issue #43)

- Added the `dbt_ml.text.transforms.nlp_tokens` and
  `dbt_ml.text.transforms.nlp_entities` transforms, which normalize text into
  token and named-entity child tables — stable child IDs, document ID,
  token/sentence index, offsets, lemma, POS/tag, and lexical flags for tokens;
  label, offsets, and nullable confidence for entities — without project-local
  Python.
- spaCy ships behind a new `nlp` extra, imported lazily. Language models are
  never downloaded automatically: a missing model reports the exact
  `python -m spacy download ...` command, and a missing extra reports the
  `dbt-ml[nlp]` install command. Provider, model, version, and language identity
  are published on every output row as `nlp_provider`, `nlp_model`,
  `nlp_model_version`, and `nlp_language`. The `model` option is published
  verbatim, so prefer a package name (`en_core_web_sm`) over a filesystem path
  to a locally trained pipeline if that path is sensitive.
- Transform options are validated during `compile`, before source discovery,
  model loading, credentials, or warehouse mutation.
- Upstream columns are dropped unless named in an explicit `include_fields`
  allow-list. Matched entity text is excluded by default, requires
  `include_text: true`, and is never folded into the stable entity fingerprint.
- Added the runnable `examples/economic_nlp` pipeline.

### MotherDuck deployment mode (issue #186)

- The DuckDB adapter now accepts `path: md:<database>` (or bare `md:` for the
  account default), running MotherDuck as a deployment mode of the existing
  adapter rather than a second adapter. Every materialization, state, snapshot,
  and SQL-model path is shared with local DuckDB unchanged, and local-file
  behavior is byte-identical.
- The `token` field is a credential reference, mirroring BigQuery's handling: it
  must be an exact `{{ env_var('NAME') }}` reference, is valid only on an `md:`
  path,
  and never reaches `manifest.json`, `run_results.json`, logs, or generated dbt
  sources. Omit it and DuckDB reads its own `motherduck_token` environment
  variable.
- Every advertised DuckDB capability was audited against the live service —
  atomic full replace, incremental merge, state upsert/fetch, row+state
  deletion, bounded snapshots, and SQL dry-run all pass with no fork.

### ty as the primary type checker (issue #49)

- ty is now the required primary static type checker for package source, run in
  pull-request and release CI. mypy runs alongside it as a temporary
  migration-parity gate for the bounded observation period in issue #49.
- Ruff `ANN`/`PYI` rules preserve source annotation discipline, and focused
  Pydantic static-compatibility fixtures pin checker behavior.

### Execution, adapter, and CLI boundaries (issue #190)

- Split `runner.py` into per-kind executors (chunk, SQL and Python transforms,
  extraction, embed, llm, search, ML) behind shared execution contracts, split
  `classic_ml` into a package by responsibility, and centralized the
  adapter-neutral schema-change invariant so each adapter no longer restates it.
- Moved the logic behind the CLI into an importable `cli_services/` package —
  shared project/profile bootstrap, the exit-code error contract, watch, and
  serving — keeping Click command declarations, options, help text, and
  user-facing formatting at the edge. Command names, options, exit codes, and
  safe output are unchanged.
- Retired approved compatibility debt (issue #210). **Removed:** the
  `DOCBT_PROFILES_DIR` environment alias (use `DBT_ML_PROFILES_DIR`), legacy
  LLM cache-row pruning, and legacy classic-ML artifact metadata reads — all
  dead paths for current inputs. **Reclassified:** running without a `profile:`
  is now a documented, supported zero-config local DuckDB target rather than
  deprecated, so its `DeprecationWarning` is gone. Declare a `profile:` plus
  `profiles.yml` for warehouse targets, credentials, retrieval, or LLM
  configuration.

### Golden-set retrieval evaluation (issue #137)

- Added `dbt-ml eval` and a `retrieval_tests:` block on `search:` models,
  scoring `recall`, `precision`, `hit_rate`, `mrr`, and `ndcg` at declared `at`
  cutoffs. Threshold keys (`<metric>_at_<k>`) are validated at compile time
  against those cutoffs, and `retrieval_tests` is rejected on non-search models.
- `golden_set` is an ordinary `ref()` to any dbt-ml model — no new "seed"
  concept. The ref adds a real DAG edge so a `build`/`run` materializes the
  golden set ahead of the search index; `dbt-ml eval` itself reads the existing
  golden table rather than building it, so build the project (or at least the
  golden-set model) before evaluating.
- A query with no relevant labels is diagnosed `no_relevant_labels` and excluded
  from aggregate means rather than scored as zero, which would understate
  quality and hide a labeling gap; empty results are a legitimate zero and are
  scored. `required_ids`/`excluded_ids` are hard policy failures independent of
  ranking-metric averaging, so a leaked excluded ID fails even at perfect
  recall.
- Results land in `target-path/retrieval_eval.json` with store and embedding
  identity, golden-set content hash, per-query metrics, aggregates, threshold
  outcomes, and policy violations — no secrets and no raw vectors. `dbt-ml eval`
  exits 1 on any failing test, matching `dbt-ml test`.
- `examples/rag_chunks_pipeline` gains a passing evaluation and a deliberately
  mislabeled one that always fails, so the mechanism is shown catching a real
  mismatch.

### Metric-plus-evidence agent example (issue #147)

- Added `examples/metric_evidence_agent`, combining a deterministic dbt Semantic
  Layer metric fixture with a complete dbt-ml agent-context pipeline: dbt MCP
  metrics orchestrated with all four governed dbt-ml MCP context tools, proving
  entity/time joins, citations, lineage, freshness, and reduced authorization
  results. Includes reviewed answer/tool snapshots, an offline regression test,
  and an opt-in live dbt MCP path.
- dbt MCP `query_metrics` group-by objects now carry the required `type`
  discriminator, matching the live request schema.

### Warehouse-native SQL transform models (issues #141, #143, #142)

- Added `transform.type: sql`, authored as an external `.sql` file and
  materialized **inside the warehouse** via an adapter-owned CTAS — upstream
  rows never enter the dbt-ml process. The accepted design is recorded in
  `docs/architecture/sql-models.md`.
- Templates compile in a sandboxed Jinja environment exposing only
  `ref('literal')`, `is_incremental()`, `this`, and a frozen string-only
  `target`. Ref discovery is AST-based, so dynamic or non-literal refs are
  rejected without executing the template, and a dialect-agnostic guard enforces
  a single `SELECT`.
- SQL transforms derive `depends_on` from their refs before edge validation, so
  lineage, selectors, and `state:` selection work unchanged; missing refs and
  cycles fail before any warehouse access.
- `materialization: incremental` requires `unique_key` (and forbids it
  elsewhere). The runner — not the query text — decides once per run whether
  `is_incremental()` is true, so it can never diverge from what actually
  executed; first runs and `--full-refresh` fall back to the query's own
  non-incremental branch.
- New `SQL_MODEL_MATERIALIZATION` and `SQL_INCREMENTAL_MATERIALIZATION`
  capabilities with typed `materialize_sql_full`, `materialize_sql_incremental`,
  `dry_run_sql`, and `relation_exists`. DuckDB stages into a session-scoped temp
  table then deletes matching keys and inserts transactionally; BigQuery uses an
  atomic `CREATE OR REPLACE TABLE ... AS SELECT` and a single `MERGE`. Core
  never assembles dialect CTAS. Both validate the unique key and apply
  `on_schema_change` before mutating anything.
- `code_version` folds the raw `.sql` content hash, template contract version,
  refs, `unique_key`, and `on_schema_change`, and excludes `warehouse_options`
  and target-compiled SQL so state does not churn across dialects.
- Added `examples/sql_governed_chunks`.

### Google Vertex AI embedding provider (issue #174)

- Added a built-in `vertex` embedding provider using the optional `google-genai`
  SDK behind the `vertex` extra: Vertex `v1`, ADC authentication, requested
  output dimensionality, normalized usage accounting, and sanitized billed
  failures.
- Runner batches split at Vertex model limits — one input for Gemini embedding
  models, at most five for other text embedding models — preserving input IDs
  and reporting logical batches separately from actual provider calls.
- Added operator-owned `embedding:` profile configuration with semantic
  provider-option identity, separate document and query task types for inherited
  retrieval, and preflight rejection of unsupported `api_key_env`.
- `examples/rag_chunks_pipeline` now uses native `embed:` with
  `embedding: inherit` instead of a fixture transform.

### Embedded execution in a dbt-duckdb DAG (issue #177)

- dbt-ml extraction and transform models can now run in-process as native dbt
  nodes, so a single `dbt build` executes them, tests them with native dbt
  tests, and feeds them into downstream dbt SQL models — one DAG, one lineage
  graph, no orchestrator.
- `dbt_ml.dbt_embed.materialize(model, *, project_dir, session, upstreams=...)`
  reuses the standalone runner's single-model path with a capture adapter that
  returns the output frame instead of writing a dbt-ml-owned target, and serves
  injected upstream frames so transform models resolve their inputs without a
  dbt-ml warehouse.
- `dbt-ml codegen` generates one dbt Python-model shim plus a shared
  `schema.yml` (fields and tests, reusing the `emit-dbt-sources` translation)
  for every extraction/transform model whose full dependency closure is
  embeddable. A model that depends — directly or transitively — on a
  non-embeddable chunk, embed, `llm:`, ML, or search model is skipped and
  recorded in `_SKIPPED.txt` so the generated project never references a missing
  dbt node. dbt-ml YAML stays the source of truth; the emitted files are real
  dbt nodes, so `ref()` resolves across dbt and dbt-ml and `dbt docs` shows one
  graph.
- dbt-duckdb only — warehouse-side Python runtimes sandbox network egress and
  are out of scope for embedded extraction. dbt-ml is **not** a dbt package:
  `packages.yml`/`dbt deps` cannot install a Python dependency, so the
  pip-installed `dbt-ml` package and the codegen-generated dbt resources are two
  distinct surfaces. The standalone CLI plus `emit-dbt-sources` remains the path
  for other warehouses.
- Added `examples/dbt_embed_duckdb`, proving a three-level DAG in one
  `dbt build`. The bidirectional `dbt_ref` source remains open work on #177.

### Native llm: transformation models (issue #144)

- Added a first-class `llm:` model kind that maps a prompt over an upstream
  warehouse relation, turning unstructured text into typed rows. The output
  schema is the model's own `fields:` and the prompt is inline, so no new
  file-path surface is introduced and versioning flows through `code_version`.
- `output_cardinality: one` produces one row per input keyed by `id_field`;
  `many` fans out to one row per object keyed by a deterministic `llm_row_id`,
  retaining the parent `id_field` for parent-scoped deletion.
- Every row carries `llm_provider`, `llm_model`, `llm_provider_implementation`,
  `llm_input_hash`, `llm_config_hash`, and `generated_at`. Credentials stay
  operator-owned in `profiles.yml`/environment and never enter the block,
  manifest, or logs.
- Incremental runs key on a content-plus-config fingerprint: unchanged inputs
  skip, content or prompt/schema/provider-identity changes regenerate, and
  removed inputs delete their rows. `code_version` folds the resolved provider
  identity.
- The `llm:` node and `backend: llm` extraction share one execution core, so
  provider resolution, caching, retries, and usage accounting are not
  duplicated. Added a `deterministic` inference provider so examples and tests
  run credential-free.

### Dependencies

- Raised the pypdf floor to 6.14.0 (locked 6.14.2) to clear two new public
  advisories, and bumped transitive pyasn1 to 0.6.4, restoring the
  dependency-audit gate.

## v0.2.10 - 2026-07-21

### Atomic full replacement on BigQuery (issue #171)

- Fixes a v0.2.9 regression: the BigQuery adapter now declares the
  `atomic_full_replace` capability, so full-materialization models (transforms,
  classic ML, extraction) pass the capability preflight instead of being
  rejected as non-atomic. Under the v0.2.9 capability contract (#130), every
  full-materialization model on BigQuery failed to compile.
- `materialize_full` and `materialize_full_chunks` now swap replacements in with
  a single `CREATE OR REPLACE TABLE ... AS SELECT`, which BigQuery executes
  atomically and leaves the target untouched on failure. A staged
  drop-and-rename is used only when the declared layout changes an existing
  table's partitioning spec — the one case BigQuery cannot replace atomically —
  so a bad layout still never destroys the last good table.

## v0.2.9 - 2026-07-20

### Incremental LanceDB search indexes (issue #134)

- Added a distinct `search:` DAG resource and independent `RetrievalStore`
  contract with strict capability preflight, typed predicates, safe target
  descriptors, exact mutation receipts, and manifest v2 serving-resource
  artifacts. Search indexes never masquerade as warehouse relations or appear
  as dbt source tables.
- Added an optional local LanceDB store with owned typed collections, exact or
  approximate vector indexes, full-text and scalar indexes, bounded incremental
  keyed publication, stale-row deletion, and state updates only after durable
  store acknowledgements plus successful index, count, schema, and source-
  generation validation. Physical target identity is alias-independent, so two
  aliases cannot evade collection-collision or state-scope checks.
- Public indexes require operator opt-in in `profiles.yml`. Governed access,
  portable query CLI/API, online replacement, full refresh, and concurrent
  publish/read coordination fail closed or remain follow-up work in #135 and
  #152. The RAG chunks example now provides an offline end-to-end PoC.

### Bounded warehouse snapshot reads (issue #140)

- DuckDB and BigQuery now expose an immutable `table_snapshot()` context with
  projected Arrow batches, validated batch sizes, typed predicate pushdown,
  same-snapshot NULL/uniqueness checks, safe generation fingerprints, and
  deterministic cleanup on completion, failure, or early close.
- DuckDB pins an MVCC transaction and compares a bounded second-scan content
  digest, while BigQuery pages one uncached query result and checks table
  metadata. Both reject generation changes before readiness. Predicate and row
  payloads stay out of errors; BigQuery profile cost and timeout controls still
  apply.
- `streaming_tabular_reads` and `tabular_predicate_pushdown` are explicit
  adapter capabilities with a reusable preflight helper. Eager `read_table()`
  remains for small interactive and existing model-runner paths; this change
  does not claim that every transform now streams.

### Protected credential references (issue #154)

- BigQuery service-account JSON, OAuth tokens, refresh tokens, client secrets,
  and environment-backed keyfile/token endpoints now remain opaque references
  until native Google credential construction. Inline secrets, defaults, mixed
  interpolation, cross-method credential fields, and URL user-info fail safely.
- Protected references and values share one provider/warehouse/future-retrieval
  contract. Their values and environment-variable names are excluded from
  reprs, Pydantic dumps, equality, hashing, artifacts, diagnostics, and debug
  logs; native credential-construction errors are sanitized.
- Existing exact `{{ env_var('NAME') }}` BigQuery references remain valid.
  Literal service-account JSON and OAuth secrets must move to environment
  variables; noncredential profile interpolation remains unchanged.
- The Python provider contract is now v2. `ProviderCredential(env_var, value)`
  becomes the opaque `ProviderCredential(value)` (an alias of
  `ProtectedCredential`), and `.env_var` is removed. `resolve_llm_credential()`
  now returns that protected value or `None`, not an `(env_name, value)` tuple;
  provider implementations reveal it only while constructing the native SDK.

### Metadata-aware incremental state (issue #139)

- Chunk invalidation now fingerprints the effective text and every carried
  upstream value with canonical typed serialization. Metadata-only title,
  source URI, tenant, ACL/filter, date, nested, decimal, timestamp, and binary
  changes can no longer leave stale chunk rows; stable text and positions keep
  their existing `chunk_id` values.
- Incremental state now uses a generic record key scoped by model, stage, and
  a safe serving-target fingerprint. This supports independent `chunk_id`
  publication state without collapsing multiple chunks under one document or
  reusing state after target configuration changes.
- DuckDB and BigQuery automatically migrate the legacy document-specific
  state schema without dropping rows. Unknown schemas fail closed; BigQuery
  also rejects duplicate legacy keys before migration. Legacy chunk models
  perform one metadata-fingerprint rewrite after upgrading; stable chunks keep
  their existing IDs.
- Target-row deletions and state invalidation share one adapter operation, and
  full snapshots replace scoped state atomically. Failed publication cannot
  mark a record current; retries safely replay uncommitted records.

### Clustering and topic modeling (issue #42)

- Two new executable Classic ML tasks over a document-feature matrix:
  `cluster` (providers `builtin.kmeans`, `builtin.dbscan`, `builtin.hdbscan`)
  and `topic_model` (providers `builtin.nmf`, `builtin.lda`). Backed by
  scikit-learn through a new `ml` optional extra
  (`pip install 'dbt-ml[ml]'`).
- The matrix is assembled from an upstream `features` model (long-format
  term/value rows pivoted to documents × terms) or from a dense `embedding`
  column; optional L2 row normalization (`normalize: l2`) makes Euclidean
  distance track cosine similarity for TF-IDF and embeddings.
- Each model emits its primary per-document table (cluster assignments or
  document-topic weights) plus companion tables: `<model>__topics`
  (c-TF-IDF top terms per cluster, or top terms per topic),
  `<model>__representative_docs`, and `<model>__neighbors` when
  `nearest_neighbors > 0`.
- Metrics: `inertia`/`silhouette`/`n_clusters`/`noise_points` (cluster) and
  `reconstruction_error`/`perplexity`/`topic_coherence`/`n_topics`
  (topic_model). Fitting is deterministic under `random_state` and invariant
  to warehouse row order; fitted parameters persist as JSON through the
  existing atomic artifact-publication path.
- `fit_transform` and `fit` for all providers; `predict`/`load_pretrained`
  (assigning new documents to a persisted model) for `builtin.kmeans` and
  `builtin.nmf`. Density-based clustering and `builtin.lda` are fit-only.

### Provider abstraction, plugin discovery, and billed failures (issue #71)

- Added typed, separately registered `InferenceProvider` and `EmbeddingProvider`
  contracts and moved Anthropic synchronous and native-batch execution behind
  the provider boundary. Profile resolution, compilation, caching, state
  identity, manifests, run results, usage, and cost accounting are
  provider-neutral, and semantic identity includes an explicit provider
  `implementation_version` so integration changes invalidate caches and state.
- Added entry-point provider plugin discovery that scans installed
  distributions directly (so same-named entry points cannot shadow each
  other), provider-owned `llm.provider_options:` with per-field secret/identity
  classification, and a `dbt-ml providers list` inspection command.
- Failed provider outcomes are first-class: billed failures carry typed
  `InferenceFailure` provenance and cost accounting instead of being retried
  into silent spend.

### Native warehouse embedding models (issue #138)

- Added executable `embed:` models that materialize canonical,
  provider-identified vectors in the warehouse, with embedding identity
  (provider, model, dimensions, implementation, config hash) recorded per row
  and folded into incremental state so identity changes re-embed.
- A deterministic offline embedding provider supports credential-free local
  development and testing.

### Portable search API and CLI (issue #135)

- Added the provider-neutral `dbt_ml.search()` Python API and `dbt-ml search`
  CLI with portable request/result/filter types, typed scalar predicates,
  score normalization, and core reciprocal-rank-fusion hybrid queries.
- Requests preflight declared store capabilities and fail with explicit
  capability errors instead of silently degrading.

### Bounded, resumable native batches and run budgets (issue #149)

- Native LLM batch execution is bounded and resumable: interrupted batches
  resume across runs by provider job identifier instead of resubmitting paid
  work.
- Enforceable run budgets stop execution before overspend, with ledger-backed
  usage and cost accounting.

### vLLM OpenAI-compatible provider (issue #24)

- Added a vLLM inference provider speaking the OpenAI-compatible API for
  self-hosted open-weight models, registered through the standard provider
  contract.

### Generation-fenced retrieval publication and query readiness (issue #152)

- The warehouse that owns publication state now also owns a per-scope serving
  ledger and shared-lease table: publication acquires an exclusive fenced
  claim, queries pin the active ready generation, and every transition
  re-verifies the fence so a stale publisher cannot advance state or
  readiness after administrative recovery.
- Added `dbt-ml serving status` and `dbt-ml serving recover`; recovery is
  explicit (no timeout-based lease stealing) and requires operator
  confirmation that the previous owner was terminated.
- LanceDB publication adds an OS-level publisher lock, and governed
  (non-public) indexes are now accepted end to end.

### agent_context/v1 contract (issue #145)

- Added the versioned `agent_context/v1` warehouse contract for document
  registries, chunks, and dbt entity links: stable identity, bitemporal
  validity, policy attributes, freshness, provenance, and exact citation
  locators, with cross-relation validation helpers.
- Contract metadata flows through manifests, generated docs, and
  `emit-dbt-sources`; contract-bearing transform output is validated before
  materialization and the declaration participates in model code identity.

### Paged publication-state reconciliation (issue #153)

- Search publication now reconciles its state scope in bounded memory:
  per-batch classification through bounded state key lookups, state
  advancement per batch strictly after exact durable store receipts, and
  complete, deterministic stale discovery streamed in record-key order from
  snapshot-consistent state pages (DuckDB MVCC read transaction; BigQuery
  `FOR SYSTEM_TIME AS OF`).
- Added the `paged_state_reconciliation` and `atomic_state_scope_replace`
  warehouse capabilities, including fence-checked atomic replacement of a
  scope's complete state snapshot against the serving ledger. Compile
  preflight rejects search resources on adapters without paged
  reconciliation; eager `fetch_state()` remains for materialization-scale
  callers.

### Read-only governed context MCP server (issue #146)

- Added `dbt-ml mcp serve` (optional `mcp` extra): a framework-neutral MCP
  stdio server exposing exactly four read-only tools —
  `list_context_models`, `search_context`, `get_document`, and
  `get_context_lineage` — over the `agent_context/v1` contract and portable
  search API.
- Authorization derives from an injectable principal/authorization interface,
  never from tool arguments; policy filters compile server-side, rows are
  independently rechecked on every fetch, and unauthorized or nonexistent
  resources return one indistinguishable `not_found_or_denied` error.
- Responses carry stable IDs, entity links, intervals, freshness, citations,
  and compact lineage, under configurable size, pagination, timeout,
  concurrency, and request-rate limits with structured retryable error codes.

## v0.2.8 - 2026-07-13

### Optional feature dependencies (issue #56)

- PDF, HTML, text-processing, and Presidio dependencies now ship through
  `pdf`, `html`, `text`, and `pii` extras instead of the core install.
- Optional imports are lazy and report the exact `dbt-ml[...]` installation
  command when a requested feature is unavailable; `all` installs every
  optional integration for development and comprehensive deployments.

### Ergonomics and hash hardening (issue #78)

- `--project-dir`, `--profiles-dir`, and `--target` can be placed either before
  or after project-aware subcommands, matching common dbt CLI usage.
- An unmatched `tag:` selector now produces an empty selection instead of a
  configuration error; CLI commands report `No models selected.` and succeed.
- Content, identity, code-version, artifact, and LLM-cache hashes now use
  16-byte BLAKE2b digests. Existing incremental state and LLM cache entries
  miss once after upgrading, and fitted Classic ML artifacts must be rebuilt.

### Classic ML determinism (issue #122)
- Training input is now read in a canonical order (by `document_id`/`id`
  when present, else by row content), so training hashes, vocabularies,
  model payloads, and prediction mappings no longer depend on warehouse
  row-return order.
- Proportional `min_df`/`max_df` now follow vectorizer conventions:
  `min_df: 0.5` keeps terms in at least half the documents
  (`df >= ceil`), `max_df: 0.5` keeps terms in at most half
  (`df <= floor`). An empty corpus selects no terms.
- `builtin.hashing` derives its `alternate_sign` bit from a digest byte
  independent of bucket selection; previously an even `n_features` tied
  sign to bucket parity.
- **Artifact schema bumped to v2**: features and hashes from v1 artifacts
  are not comparable, so `predict`/`load_pretrained` reject them with a
  refit hint instead of silently reusing them. Re-run `fit`/`fit_transform`
  once after upgrading.

### BigQuery model-level parity (issue #91)

- New model-level `warehouse_options:` block, opaque to core and validated by
  the active adapter — BigQuery rejects unknown/malformed keys at run time;
  adapters with no layout knobs (DuckDB) ignore the block, so one project can
  target DuckDB in dev and BigQuery in prod.
- BigQuery honors `partition_by` (time, ingestion-time, and integer-range,
  mirroring dbt-bigquery's config shape) and `cluster_by` (up to 4 columns).
  Layout applies when a table is created or fully rebuilt; changing layout on
  an existing incremental table requires `--full-refresh`. Rebuilds stage and
  validate the replacement before swapping, so a bad layout declaration never
  destroys the last good table.
- Table options: `require_partition_filter`, `partition_expiration_days`,
  `hours_to_expiration` (table TTL), `labels` (applied to the table and as
  job labels on the model's load/query jobs), and `kms_key_name` (set at
  create time via the load job's encryption configuration or CREATE DDL).
- `incremental_strategy: insert_overwrite` — dbt-bigquery's dynamic
  partition-replacement for incremental models (time partitioning with a
  field only). Requires that documents sharing a partition re-extract
  together and that a run's changed documents fit one `flush_every` batch;
  `merge` stays the default and is always correct.
- `warehouse_options` is excluded from `code_version`: declaring or tuning
  layout never reprocesses documents.
- Deferred from #91: `table_format: iceberg` (BigLake) — creating Iceberg
  tables needs explicit column DDL, which lands with #86's table contracts.

### Security

- Local `source.file_pattern` values must be relative and cannot contain `..`.
  Discovery never follows matched file or directory symlinks, hashes through
  verified file descriptors where supported, and gives parsers a hash-checked
  scratch snapshot to close discovery/fetch races. Project, source, and model
  YAML and project Python modules are likewise confined and cannot escape via
  symlinks.
- `llm.api_key_env` is now honored by synchronous extraction, Message Batches,
  and reusable helpers. The profile-owned variable wins deterministically,
  secrets never enter options/artifacts/errors, model YAML cannot select an
  arbitrary environment variable, and secret-value interpolation in
  `api_key_env` is rejected.
- `redact_pii` omits matched substrings from entity evidence by default,
  automatically drops a separately named input text column, and adds explicit
  `keep_fields` / `drop_fields`, `include_raw_text`, and `retain_input_text`
  controls. The customer-facing support-ticket example now uses an allow-list
  projection.
- `clean` no longer invokes adapter database/schema/dataset deletion. It
  removes only named local artifacts, preserves warehouses/caches/unknown
  files, rejects project-root or config-root overlap, and refuses every
  symlink component. The old `--force` option was removed.

### Reliability and correctness

- Incremental inputs now reject missing, NULL, or duplicate keys before
  mutation. DuckDB performs delete+insert and full-table publication in
  transactions; BigQuery stages each write under a unique name and uses one
  atomic `MERGE`. Cleanup errors no longer mask the primary warehouse error.
- Full extraction models publish only after every document succeeds; any
  parser/backend error preserves the prior target and state. Backend and
  zero-match warnings are retained in CLI output and `run_results.json`.
- Extraction `fields[].data_type` defines a typed output contract and enables
  successful zero-document runs to create real zero-row relations on DuckDB
  and BigQuery. Supported logical types are string, integer, float, boolean,
  date, timestamp, and JSON; contract changes invalidate incremental state.
- Selection now limits source discovery and watch paths to the selected graph,
  so unrelated GCS branches do not construct clients or consume credentials.
  Run artifacts record `sources_considered`.

### Compiler and blocker fixes

- All public configuration models reject unknown keys, source/model YAML is
  fixed at schema version 2, configured and dynamic extraction fields cannot
  overwrite lineage columns, and LLM numeric settings are bounded before any
  file, cloud, or API access.
- A shared preflight for compile/run/build/test/watch validates backend names,
  edge kinds, dependency counts, materializations, transform/custom-test
  modules and call signatures, built-in test specifications, and relationship
  targets. Relationship targets are DAG predecessors, so `build` orders them
  before the referencing test.
- All six extraction backends now publish strict typed option contracts and
  capability metadata. Compile and runtime share the same validation, so
  unknown options, wrong types, invalid field schemas, and unsafe bounds fail
  before document reads or API calls.
- Classic-ML preflight now validates executable task/provider pairs,
  provider-specific options, required fields, metrics, and artifact paths.
  Prediction artifacts are validated before the warehouse is queried.
- Project, source, model, profile, and adapter-specific warehouse validation
  errors now report the YAML file, one-based line and column, and full config
  path without including rejected input values.
- Duplicate YAML mapping keys are rejected at the second declaration while
  standard merge defaults with explicit overrides remain supported.
- Incremental and `state:modified` fingerprints now include the effective
  backend implementation and profile-merged LLM model/system settings, so
  operator-level semantic changes reprocess affected documents.
- Classic-ML artifact directories must have one compatible writer contract;
  readers preserve their data relation as `depends_on[0]` and add the writer
  as an ordering dependency. Persisted provider options and payload shapes are
  validated before warehouse reads, and metric selection/include settings now
  control emitted and persisted metrics.
- GCS sources accept an explicit `project:` and missing ADC/project inference
  now exits 2 with actionable guidance instead of a raw traceback (#105).
- Tests against a genuinely missing model relation return a structured
  `relation_exists` failure rather than leaking an adapter-specific 404 (#106).
- `show` safely replaces unsupported characters on narrow Windows console
  encodings such as cp1252 (#107).
- Custom `llm.api_key_env` resolution is consistent at compile and runtime
  (#116), and redacted outputs no longer silently persist raw evidence (#115).

### Upgrade notes

- Unknown configuration keys that were previously ignored now fail. Correct
  misspellings and keep source/model file `version: 2`.
- Extraction backend options no longer coerce quoted booleans or accept
  undocumented/ignored keys. Classic-ML roadmap tasks fail compile until they
  have an executable provider; prediction modes must use the options persisted
  in their artifact rather than declaring `ml.options` again.
- Projects that intentionally share a Classic-ML artifact path must declare a
  single fit writer and list that writer after the reader's first data
  dependency. Generic third-party pretrained files are not yet accepted.
- LLM extraction models require the configured credential variable even when
  their response cache is warm. Put `api_key_env` under profile `llm:`, not
  model options.
- Use `include_raw_text: true` or `retain_input_text: true` only when the
  resulting relation is intentionally sensitive. Use `keep_fields` for
  customer-facing redacted tables.
- `dbt-ml clean` preserves the local DuckDB warehouse; use an explicitly
  scoped administrative workflow when warehouse relations must be dropped.

### Extraction (issue #108)

- html backend: two opt-in heading detectors for corpora that style headings
  instead of using `<h1>`–`<h6>` (SEC inline-XBRL filings):
  `styled_headings: true` heuristically treats short, fully-bold leaf blocks
  as headings with levels ranked by font size, and `heading_selectors:`
  accepts explicit CSS selectors with selector order setting the level.
- `sections` entries now carry a `source` field: `"tag"`, `"selector"`, or
  `"style"`. Both detectors are off by default; existing extractions are
  unaffected.

### Observability

- Backend extraction warnings (missing json fields, empty pdf pages, html
  selectors matching nothing) are no longer dropped: the runner aggregates
  them per model as distinct message → document count, `dbt-ml run`/`build`
  print a WARNING section under each model (capped at 5 distinct messages),
  and `run_results.json` carries the full counts per model plus a run-level
  `counts.warnings` total. Warnings never change the exit code.

## v0.2.7 - 2026-07-10

### Security (issue #65)
- Project-YAML paths are now confined to the project directory: source
  `path:`, `ml.artifact.path`, the layout paths (`source-paths`,
  `model-paths`, `transform-paths`, `target-path`), and model-level llm
  `cache_path` error (exit 2) when they resolve outside it — including via
  `..` and symlinks. Sources and artifact blocks opt out explicitly with
  `external: true`; external llm caches belong in profiles.yml.
- profiles.yml paths stay trusted (operator-local config), but `dbt-ml clean`
  now requires `--force` to delete a warehouse file outside the project
  directory.
- New Trust model & filesystem boundaries section in the README.
- **Upgrade note:** projects whose sources point outside the repo must add
  `external: true` to those sources. `artifact.external` and the boundary
  checks never change `code_version` — incremental state is unaffected.

### Scale (issue #77)
- Extraction models stream rows to the warehouse every `flush_every` documents
  (default 5000) instead of accumulating the whole corpus in memory.
  Incremental models upsert rows and state per flush, so a killed run keeps
  completed chunks and the re-run processes only the remainder; full models
  stream through a `dbt_ml_staging__*` table swapped in atomically at the end.
- New `WarehouseAdapter.materialize_full_chunks` (DuckDB + BigQuery
  implementations); staging tables are hidden from `list_tables`.
- `flush_every` is excluded from `code_version`, so tuning it never
  invalidates incremental state. Empty-corpus full models now drop the target
  table on both adapters (previously DuckDB errored).

### Observability (issue #75, part 2)
- Opt-in `batch: true` on `llm` extraction options routes uncached documents
  through the Anthropic Message Batches API (50% token cost, minutes-latency;
  sync stays the default). Per-document errors stay isolated, responses land
  in the LLM cache, and `estimated_cost_usd` applies the batch discount.
- New `BaseBackend.extract_batch` hook (default: sequential loop with
  per-document error capture).

### Observability (issue #75, part 1)
- LLM extraction records token usage per model: API calls, response-cache hits,
  input/output tokens, and prompt-cache read/write tokens. Totals land on
  `ModelRunResult.metrics`, in `run_results.json`, and as a summary line after
  `dbt-ml run`.
- Optional `pricing:` block in the profile `llm:` config (USD per million
  tokens, user-supplied — no prices ship with dbt-ml) adds `estimated_cost_usd`
  to those metrics.
- New `extract_fields_with_usage` alongside `extract_fields_from_text` for
  transforms that want token accounting; the original keeps its signature.

### Orchestration (issue #87)
- `run`/`build` exit codes now distinguish success (`0`), run failure (`1`), and
  configuration/usage error (`2`) so an orchestrator can branch on the cause.
  Malformed YAML is now reported as a config error instead of an uncaught trace.
- `run`/`build` gain `--json`, printing the `run_results.json` payload to stdout
  (identical to the on-disk artifact) for machine consumption.
- `run_results.json` carries run-level metadata (warehouse target, counts,
  status, elapsed) and per-model `status` + fully-qualified output `relation`;
  `build` records skipped downstream models as `status: "skipped"`.
- `emit-dbt-sources --dagster-meta` stamps `meta.dagster.asset_key` on each
  emitted source table so dbt-ml tables map cleanly onto `dagster-dbt` assets
  (pure dbt ignores the meta).
- New `docs/orchestration-dagster.md`: native `dagster-dbt` wiring — dbt-ml
  materializes the dbt source assets a `@dbt_assets` graph depends on, via
  `get_asset_keys_by_output_name_for_source` and `dbt-ml run --json`.

## v0.1.0 (unreleased)

Initial public preview.

### Backends
- `json` — project keys from JSON objects (deterministic, no API)
- `markdown` — frontmatter + body + word count
- `pdf` — text extraction via pypdf, with empty-text warnings for scanned PDFs
- `html` — body text, CSS selectors, OpenGraph, meta tags via BeautifulSoup
- `llm` — Claude-backed structured extraction with response caching

### Pipeline mechanics
- Declarative YAML: project, sources, extraction models, transform models
- DAG via `graphlib`, `ref()` syntax, cycle detection
- Incremental materialization keyed on content + code version
- `full` / `incremental` materialization
- `target/manifest.json` and `target/run_results.json` artifacts on every run

### CLI
- `init` (with `--template {json,pdf,markdown,html}`)
- `seed`, `compile`, `graph`, `run` (with `--full-refresh`), `test`, `show`, `clean`
- `source freshness` — mtime-vs-threshold check
- `emit-dbt-sources` — write dbt-compatible `sources.yml`

### Selection + filtering
- `--select` / `--exclude` with dbt-shaped syntax: name, `name+`, `+name`, `+name+`
- `tag:` prefix for tag-based selection
- `tags:` on models and sources

### Testing
- Built-in: `not_null`, `unique`, `min_rows`, `not_empty`
- Severity: `severity: warn` downgrades fail → warn (exit 0)
- Custom Python tests: drop `tests/<module>.py` with `run(con, table_ref) -> str | None`

### Profiles
- dbt-shaped `profiles.yml` with per-target warehouse + llm config
- Lookup: `--profiles-dir` → `$DBT_ML_PROFILES_DIR` → `<project>/profiles.yml` → `~/.dbt_ml/profiles.yml`
- `--target` flag selects within active profile
- LLM cache and model id come from profile, with per-model overrides

### Composition
- `dbt-ml emit-dbt-sources` writes dbt-compatible `sources.yml` so a
  `dbt-duckdb` project can `{{ source(...) }}` dbt-ml-materialized tables in the same DuckDB file
- Worked example in `examples/dbt_consumer/` (verified end-to-end with `dbt build`)
