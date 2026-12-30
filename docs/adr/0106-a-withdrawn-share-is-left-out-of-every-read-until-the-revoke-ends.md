# ADR-0106: A withdrawn share is left out of every read until the revoke ends

- **Status:** accepted
- **Date:** 2026-12-30
- **Prompted by:** #1127 (ALE-1165, theme ALE-1142); the alternative that
  [ADR-0103](0103-a-revoke-leaves-a-tombstone-and-is-finished-only-when-nothing-is-found.md)
  left open

## Context

`stel intake --accept` takes a share back and `stel revoke` deletes what was built
from it, by building the project. Between the two, which can be minutes or days,
search still returned the text. The person who took it back had been told it was
accepted.

Three things make hiding it harder than one more filter:

- The text is in more than the search index. The MCP server also reads documents,
  lineage and entity edges from warehouse tables.
- A summary of five notes is not a row of any one of them, and it may quote the
  one that was taken back.
- The list changes between builds, under a server that is already running.

## Decision

**One list, checked in two places.** `SearchSession.withdrawn` gives the ids of
every share whose tombstone is not completed. A row that holds one is dropped:

- index rows in `search._execute_query`, the only place that reads a search index
  for a reader. This covers `stel search`, each mode, search groups, `stel eval`
  and the MCP server's search.
- table rows in `WarehouseContextRepository._read`, the only place the MCP server
  reads governed rows. This covers documents, lineage, neighbors and entity types,
  and the rows each MCP search hit is joined to.

One place would be better and does not exist: the two read different systems. A
search that merges a group's results asks the group's own server, which runs the
same code.

**A hidden hit leaves no gap.** It is dropped before ranking, and from a table
before the row limit is counted, so no rank, count or limit error shows that it was
there. If a full page held one, the store is asked again without the documents and
records just seen. A document that was taken back is answered in the words used for
one that never existed.

**What to hide is found when the withdrawal is accepted.** ADR-0103 already traces
a share through the project's tables at that moment. The trace now also keeps, in a
new column `mixed_ids`, the ids of rows that name the share only inside a list, and
of whatever was built from those. **Such a summary is hidden whole.** Nothing at
query time can tell which of its sentences came from which note. A share that only
cites the withdrawn one in `source_context_ids` is somebody else's work and stays.

**A build before the revoke updates the list.** A partial build can make a summary
again from tables that still hold the share, under an id no tombstone has. `stel
run` and `stel build` trace each table they write, before an index can publish it.
If they cannot, the model fails and nothing is built from it.

**The list is at most 5 seconds old.** Its age counts from before it was read. A
search that starts 5 seconds or more after `stel intake --accept` ended never
returns the text. A command that starts after it never does. A request that was
already being answered may.

**It fails closed.** If the tombstones cannot be read, every search and MCP read of
that project is refused, with an error that names the table and what to check, and
nothing else. The list is read as the server's own warehouse identity, because a
caller who cannot see the table must not be told that nothing was withdrawn.

**A project that takes no shares never asks.** The question is decided from the
configuration: whether any model is built from `stel_shares`.

A completed tombstone hides nothing. `stel revoke` completes one only when it found
none of its ids anywhere.

## Alternatives considered

### Push the ids to the store as a predicate on every query

One round trip, and no second request. It loses on what it can see. A store
predicate compares a column with values, and does not look inside a list or JSON
text. The list can hold thousands of ids, sent with every query of every reader. The
exclusion is pushed only when a hidden row was seen, and names only that row.

### Ask for more rows than needed, and drop the hidden ones

Simpler than asking again. A share can have more chunks than any fixed margin, and
LanceDB returns 1,000 rows at most, so the answer could still be cut short.

### Delete the rows when the withdrawal is accepted

ADR-0103 rejected this for the deletion itself: a derived row cannot be corrected by
a delete, and the next incremental run would not notice. The same holds here.

### Hide only rows that belong to the share alone

Summaries would stay available. They can quote the text, and no one would be told.

### Serve without the filter when the list cannot be read

A search that works is worth something. Here it would return the text the person was
told is gone, and nobody would know that it happened.

### Read the list on every request

No delay at all. Each request reads tables several times, and on BigQuery each read
of the list is a table lookup and a query. Five seconds is short beside the time it
takes an operator to process a withdrawal file.

## Consequences

- Between the accept and the end of `stel revoke`, summaries that used the share are
  missing from every answer, also after a build has made them again without it. If
  `stel revoke` keeps failing, they stay missing.
- `stel eval` searches as a reader does, so recall can fall until the revoke ends.
- The warehouse identity a group's server runs as must be able to read
  `stel_share_revocations`.
- A `stel_share_revocations` table made by an unreleased version has no `mixed_ids`.
  Every read is refused until the column is there. No release wrote such a table.
- These still show the text until the revoke ends: `stel show`, SQL on the
  warehouse, `stel ui`, `stel concept-cloud`, `stel graph-export`, and whatever
  reads the tables outside stel. They are for the people who run the project, who
  hold the warehouse itself.
- Not recognised, as in ADR-0103: a model that copies the text and no id, and an id
  shorter than 16 characters. A dbt project that runs stel models inside its own
  build does not update the list; run `stel revoke` soon there.
- A server whose search index is in the DuckDB warehouse file holds that file, so
  `stel intake` is refused until the server stops (ADR-0084). With the index in
  LanceDB, the two run side by side.

## Evidence

Measured on 2026-12-30 with the group template on DuckDB, on a Windows laptop.

- **Cost.** Median MCP search over 28 requests: 314 ms without the filter, 305 ms
  with it, 290 ms with a list of 22,001 ids. The differences are noise. Reading that
  list takes 42 ms. Reading the list again for every read made a search 441 ms.
- **A running server.** With the index in LanceDB and the server in another process,
  the last request that still found the text started 2.3 s after the accept ended.
- **BigQuery.** One read of a list with 221 ids took 2.4 s (median of five, from the
  same laptop). A server reads it at most once in 5 seconds, so with steady traffic
  about one search in every 5 seconds waits that much longer, and any search that
  arrives during the read waits with it. The same test as on DuckDB passed there: a
  running server, a partial build, the revoke, and tombstones that cannot be read.
- `tests/test_hidden_withdrawn.py` asks through every path above, before any revoke.
