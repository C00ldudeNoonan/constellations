# ADR-0100: A missing source is an error, and a model can cap how much one run deletes

- **Status:** accepted
- **Date:** 2026-12-26
- **Prompted by:** #1105 (ALE-1266, theme ALE-1142); extends
  [ADR-0047](0047-source-deletion-approval-binds-the-discovered-snapshot.md), and
  closes a gap named in
  [ADR-0096](0096-stel-reports-what-happened-and-the-orchestrator-decides-when.md)

## Context

An unfiltered run deletes the published documents its source no longer lists.
A folder that did not exist listed nothing. So a drive that was not mounted
deleted every row, chunk, embedding and index entry built from it, and the build
exited 0 with one warning.

`on_source_deletion: guard` prevents that, by asking about every deletion. There
was nothing between that and no limit at all, so a production orchestrator
counted deletions itself. ADR-0096 puts that policy in stel.

## Decision

**A source says whether its root is there, apart from what it lists.**
`discover` raises `SourceRootError` for a root that is missing, not a folder, or
unreadable. An empty list means the root is there and nothing in it matches. The
run stops before its first model and exits 1, always: on a first run, for a
`full` model, under `--full-refresh`, and for a filtered run.

**The way through on purpose is an empty folder.** No flag allows a missing one.

**A GCS prefix with no object at all is missing.** GCS cannot tell the two apart,
so stel picks the answer that does not delete. A folder object says "empty". A
bucket read at its top answers for itself, so an empty one is empty.

**A Google Drive folder is looked up before it is listed**, because Drive lists a
folder in the trash as empty.

**`source_deletion_limit` caps deletions per model and per run**, with
`max_documents`, `max_share`, or both. At the limit is allowed. It is checked for
every selected model before the first one runs, `--full-refresh` included.

**Over the limit, the approval is ADR-0047's, unchanged**: the same fingerprint,
option and transactional delete. One function decides for the pre-run check, the
model's own run and `stel plan`, so the three cannot disagree. An approval that
does not match is refused even when the deletion is back under the limit, because
the listing is not the one that was reviewed.

**The limit is off by default.** A default would change what existing projects
do for a reason other than a missing source. That is the owner's call.

**`stel plan` checks roots, with at most one request for each source**, and lists
a source only when a model that reads it limits or guards deletions.

## Alternatives considered

### Refuse only when something is already published

A new project would keep passing without its folder. The error would then depend
on the warehouse: a wrong path passes in a fresh target and fails in an old one.
A build that read nothing and exited 0 is the confusion this started from.

### Refuse an empty folder too

It would also catch the empty folder an unmounted drive leaves on Linux. It would
break a source that empties normally, and leave no way to say "remove it all"
without a new flag. The limit covers it for projects that opt in.

### A flag or setting that allows a missing root

`allow_missing: true` is easy to add. Set once to get past a first run, it
restores the data loss for good.

### Keep an empty GCS prefix as empty, with a warning

No existing project changes. A renamed prefix, the same mistake as a renamed
folder, would go on deleting everything.

### One limit for the whole run, or in the profile

One number across models hides the loss of a small source behind a large one. The
model already holds `on_source_deletion`, and is where a reader looks.

### Move the guard's own refusal to the same pre-run check

More uniform. Today, `build` finishes the models that do not depend on a guarded
one, and reports the refusal as that model's result. Moving it would stop those
builds too, which this issue did not ask for.

### Approve by count, or with a yes flag

ADR-0047 rejected both: they authorize a different deletion than the one reviewed.

## Consequences

- Builds that exited 0 with a missing folder, or with a GCS prefix that holds
  nothing, now exit 1. An inbox prefix that is drained between runs needs a
  folder object.
- A subfolder that goes missing, a changed `file_pattern` and an empty mount point
  still read as deletions. Only a limit or the guard stops them.
- The limit does not add up over runs.
- A model with a limit makes `stel plan` list its source, and costs a second read
  of the model's state per run.
- `stel plan` needs access to a remote source to answer for it. Without it, the
  plan reports that instead of the refusal and is otherwise complete.
- `source freshness` still reports a missing local folder as `no_data`, exit 0.
- On Snowflake, or any adapter without the transactional delete, a deletion over
  the limit cannot be approved. Raise the limit instead.

## Amendments

- **#1139 (ALE-1427), 2026-12-30: `source freshness` and `plan --json` say it too.**
  The consequence above about `source freshness` no longer holds.

  - **Freshness has a status `missing`, and exits 1.** It is raised where a run
    raises it, `SourceRootError`, and freshness turns it into a row so that the
    other sources are still reported. The status takes a meaning away from
    `no_data`, so the payload's `schema_version` goes to 2. A field beside
    `no_data` would have kept version 1, and every reader that did not know the
    field would have gone on reading a missing source as an empty one.
  - **`plan` still succeeds.** Its outcome says whether a plan was made (ADR-0096).
    The plan is still wanted when a run of it would be refused, and an exit code
    of 1 would say that the plan failed. A new `refusals` list holds what a run
    would refuse, each described as the run's own result would describe it, the
    reprocess and cost guards included. A list with only the source refusals would
    be empty for a run that does not start.
  - **A missing `warehouse://` relation is a missing root** on DuckDB, MotherDuck and
    BigQuery, with the code `source_root_missing` instead of `command_refused`. As
    for a folder, a run that only has the source as an ancestor now warns.
    Snowflake does not tell "not there" from "not authorized", so it is unchanged.

## Evidence

Read at d647d27e. The loss was reproduced first, as
`test_a_missing_folder_changes_no_table_and_no_search_index`: `run` and `build`
exited 0 and emptied the registry, chunks, embeddings and index of
`examples/rag_chunks_pipeline`. Local folders and `warehouse://` on DuckDB were
tested for real. GCS and Drive were tested against the in-memory clients in the
suite; no live call was made. That Drive lists a trashed folder's children as
none follows from the listing's `trashed = false` filter and was not checked live.
