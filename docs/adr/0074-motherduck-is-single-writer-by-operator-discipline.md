# ADR-0074: MotherDuck is single-writer by operator discipline, not by a claim

- **Status:** accepted
- **Date:** 2026-12-05
- **Prompted by:** #920 (ALE-949)

## Context

`WarehouseAdapter.writer_claim()` holds cooperating writers out from discovery
through publication. The base implementation does nothing and said that was safe
because file-backed adapters exclude other processes through the file lock.
MotherDuck is the DuckDB adapter with an `md:` path: there is no file, so
nothing excludes a second `stel run`, `stel build` or `stel adopt`. BigQuery has
a claim table (`stel_writer_claim`) with `stel writer-claim status` and
`release`.

Each publish is transactional, so tables are not half-written. What a second
writer breaks is the run-level logic that assumes one: removal reconciliation
against the state read at the start of the run, `--full-refresh` racing an
incremental run, and the sync watermark behind the unchanged-parent skip. Both
runs also process the same documents, so provider calls are paid twice. No run
was made against live MotherDuck, so which interleavings write wrong rows is not
established.

## Decision

MotherDuck gets no writer claim. One writer per `md:` database is the operator's
discipline, and the documentation says so (`docs/reference.md`, MotherDuck).
`stel writer-claim` on an `md:` target refuses and says why, instead of naming
BigQuery only. The base `writer_claim()` docstring states what each adapter does.

## Alternatives

### A claim table in the MotherDuck database

Ruled out for now, not for ever. The BigQuery claim is not a table row: most of
it is job accounting (labelled job IDs, a terminal-status check across locations
before `release`) because a BigQuery job outlives its client. A MotherDuck
statement does not outlive its connection, so the part that would remain is a
lease row, and a lease row on a database with no lock has the failure modes the
BigQuery work spent ALE-620 and ALE-845 on: a SIGKILL or lost connection strands
it, and the only release is an operator command. A row also cannot be proven
atomic from here: whether two concurrent `INSERT`s of a primary key reliably
conflict on MotherDuck, and what a connection drop does to the holder, are
properties of the live service that this repository cannot test (the default
suite never reaches it). A lock that is wrong in the one case it exists for is
worse than a documented absence, because it reports safety it does not provide.
Revisit it with a live two-writer experiment (#920 asks for one) that shows the
engine does not refuse overlapping writers itself and that the claim can be made
atomic.

### Refuse a second writer by detecting it through MotherDuck metadata

Ruled out: MotherDuck exposes no stable, documented view of other sessions'
in-flight writes to a database that stel could check before discovery.

## Consequences

- Two overlapping runs against one `md:` database remain possible and remain
  unprotected. The operator serializes them (a CI concurrency group per database
  is enough).
- The live outcome of an overlap (wrong rows, double spend only, or an engine
  refusal) was unrecorded when this was decided. The next section records it.

## Evidence from MotherDuck, 2026-12-30

Two `stel run` processes were stopped at chosen writes and released in a chosen
order, on duckdb 1.5.3 (`tests/test_motherduck_overlap.py`):

- **Wrong rows that later runs do not repair.** Run A read the parent, run B
  published a newer parent and child, A published its older child, and B then
  recorded the child as caught up with the newer parent. Two later runs skipped
  the child as unchanged. The window is short: between B's publish of a model and
  its record of the sync.
- **Wrong rows that the next run repairs:** an older run that publishes last, and
  a full refresh that drops a row the other run added.
- **Refused by the engine:** two publishes of the same rows at the same moment
  (one of two runs failed, in both rounds that got that far), and two first runs
  that create the schema together.

A claim row can be atomic there: with four processes inserting one primary key
in 25 rounds, exactly one insert committed each time. What a dropped connection
or a killed process does to the holder was not tried.

So both conditions named above for revisiting a claim table are met. This
decision stands until a new one replaces it.
