# ADR-0103: A revoke leaves a tombstone, and is finished only when nothing is found

- **Status:** accepted
- **Date:** 2026-12-29
- **Prompted by:** #1127 (ALE-1165, theme ALE-1142); the gap that
  [ADR-0083](0083-a-share-needs-the-persons-consent-and-the-orgs-permission-checked-on-each-side.md)
  and
  [ADR-0087](0087-a-share-lands-through-a-group-side-command-not-an-mcp-write-tool.md)
  left to it

## Context

A person can take back a note or an agent session. `stel intake` removed the
landed row, and the next complete build dropped what was built from it. Three
things were missing:

- Nothing remembered it. The old file could be accepted again.
- Nothing checked it. A build with `--select`, or a model that keeps old rows,
  left a copy, and no command said so.
- Nothing told the person what was deleted, or what stel cannot delete.

Unlike a build that can be run again, a deletion that wrongly says it is done is
found by the person whose text is still readable.

## Decision

**A withdrawal writes a tombstone before it deletes anything.** It is a row in
`stel_share_revocations`, keyed on `share_id`, written under the writer claim. It
holds ids, hashes, row counts, times and the operator's name, and no title or
text. A command stopped between the two leaves a request that is still due. The
reverse order would leave a deletion that nothing remembers.

**A tombstone blocks the share for good**: by `share_id`, whatever the text now
says, and by either content hash, whoever sends it. A session is blocked in both
forms, so a transcript still on its way cannot land after the findings were taken
back. No command removes a tombstone.

**One command finishes it, and decides what is due.** `stel revoke --target T`
takes no list and no age. It works through every tombstone that has no completion
time, as ADR-0096 asks, and with none due it exits 0 and builds nothing.

**The project's own build does the deleting.** `stel revoke` builds every model
that is built from `stel_shares`, with its tests. It writes no `DELETE` of its own
downstream. A summary of several shares cannot be corrected by deleting a row, and
a build makes it again without the one that left.

**It is finished only when a search finds nothing.** Before anything is deleted,
stel records the ids the project gave to what it built from the share. After the
build it looks for them, and for the content hashes, in every table of those
models, in stored test failures and staging tables, and in every collection of
their search indexes. The tombstone is completed only if the build passed, nothing
was found, and the notice was written. Anything else exits 1 and stays due.

**Ownership is checked again.** `share_id` is a hash of owner, kind and origin. If
the three in a row do not give its key, nothing of that share is touched, and the
command fails.

**What rests on the share is listed, not undone**: another share that cites it, the
same content from another sender, a promoted golden query, and each declared
`downstream:`. stel keeps no record of a merged pull request or a filed proposal,
and says so.

**The notice is a file.** `.stel/revocations/<share_id>.txt` says what was
deleted, what a person must look at, and what stel cannot reach. stel sends it to
nobody. The operator hands it over the way the withdrawal arrived.

There is no MCP tool. The issue asked for revoke "through the MCP server", and
ADR-0087 rules out a write tool there.

## Alternatives considered

### Delete the traced rows directly, with no build

Quicker, and it needs no embedding provider. It loses because stel would have to
know how each model derives its rows. A summary, a count or a Python transform
would keep the text, and the next incremental run would not notice.

### Trust the build, and complete the tombstone when it passes

An incremental model that keeps old rows passes. So does a build that left out one
model. The check costs one read of each table.

### Hide the share from search as soon as the withdrawal is accepted

Better for the person, and not done here. It needs a filter in the search path, on
every store, for a list that changes between builds. Until then the text can be
found between `stel intake --accept` and the end of `stel revoke`, and both say so.
[ADR-0106](0106-a-withdrawn-share-is-left-out-of-every-read-until-the-revoke-ends.md)
proposes that filter.

### Block by `share_id` only

The same file could then land under another sender's name. Blocking by hash has a
cost: two people who wrote the same text cannot both share it after one of them
takes it back.

### Let the operator lift a tombstone

A person who shares a note again after taking it back would like it. It would also
turn "this is final" into "this is final unless the operator decides otherwise".
Write a new note.

## Consequences

- A project's own model that copies an id into a list and never rebuilds keeps the
  revoke due until someone fixes it. That is intended.
- A model that copies the text and no id cannot be found. The docs say to keep an
  id column.
- `stel revoke` runs the build, so it can cost what an incremental build costs, and
  a data test that fails holds up completion. The rows are deleted all the same.
- Warehouse time travel, backups, old index versions, caches and answers that were
  already read are out of reach. The notice lists them.
- `stel orphans` no longer lists `stel_shares`, and never lists the tombstones.
