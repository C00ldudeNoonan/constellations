# ADR-0084: A served DuckDB index blocks `stel run`, and the run is refused rather than the server releasing the file

- **Status:** accepted
- **Date:** 2026-12-23
- **Prompted by:** #1013 (ALE-1172, theme ALE-1142), found while fixing #996;
  amends [ADR-0009](0009-serving-holds-the-warehouse-when-the-adapter-allows.md)

## Context

ADR-0009 kept a file-backed DuckDB warehouse on a connection per call, so that
a server would not hold the file's exclusive lock. From that it concluded that
"`stel run` keeps working beside a running local server".

The conclusion does not follow. `SearchSession` holds two things across
requests: the warehouse connection, which ADR-0009 is about, and the retrieval
store, which PR #534 already held. A `duckdb` store is a DuckDB file with the
same lock. Once the server has answered one search it holds that file until it
exits, and the run needs it: as the warehouse when the two are one file, and to
publish the index when they are not.

| Index | `stel run` beside a server that has answered a search |
|---|---|
| LanceDB directory | Works. |
| `duckdb` store in the warehouse file | Refused at the start, `code=duckdb_warehouse_locked`. Nothing is built. |
| `duckdb` store in a file of its own | Refused at the search model, `code=duckdb_database_locked`. The models before it are built, and the next run publishes the index. |

A server that has not been searched yet holds nothing, and the run works in all
three.

This matters more than it did in September. `stel init --template personal`
puts the index in the warehouse file, and a personal server is attached to a
desktop client all day.

## Decision

Keep holding the retrieval store across requests, whatever its type, and refuse
the run with an error that says what to stop (#996). ADR-0009's decision stands.
Its consequence is replaced by the table above: `stel run` keeps working beside
a running local server only when the index is not a `duckdb` store. A project
that has to be rebuilt while it is served uses another store, such as LanceDB.

## Alternatives considered

### Close a DuckDB store between queries

The direct fix, and the one to try first if this is reopened. Nothing measured
rules it out: reopening added about 0.15 to 0.2 seconds to a query (see
Evidence). It was not taken with #996 because it moves the conflict rather than
removing it. A run would then hold the file for as long as it runs, and every
served search in that time would fail, where today the server keeps answering
and the run waits for the user. Choosing between those, and deciding whether a
search should wait or retry, is a design of its own and needs its own issue.

### Open the DuckDB store read-only for serving

Several processes may read one DuckDB file, but a reader still excludes a
writer, so the run would be refused all the same. For an index in the warehouse
file it also fails on ADR-0009's grounds: the serving path writes its query
lease and query log there.

### Move the DuckDB index to a file of its own

It looks like the LanceDB case and is not. The warehouse is free, but the run
still has to write the index, and is refused at that model instead of at the
start.

### Default the personal template to LanceDB

It would make the template rebuildable while served. It lost, for now, on what
the template is for: one local file that any DuckDB client opens. The template's
README says to stop the server first.

## Consequences

- Holding a store is a file lock when the store is a local database file. A new
  store of that kind blocks runs in the same way. `supports_held_connection()`
  describes the warehouse connection only and will not show it.
- A DuckDB-indexed project is rebuilt with its server stopped. Someone editing
  notes with a client open has to close the client, run, and reopen it.
- With the index in its own file, a refused run is a partial one: tables are
  ahead of the index until the next run.
- The refusal is matched on DuckDB's wording on Linux and macOS
  (`src/stel/duckdb_lock.py`). If that changes, the run is still refused, with
  the general `code=duckdb_connect_failed`.

## Evidence

Taken on 2026-12-23, Windows 10, duckdb 1.5.3, on `a8ec36f`.

- **The table.** One project from `--template personal` per layout, served by a
  real `stel mcp serve` over stdio, with `stel run` from another process before
  and after one `search_context` call. After the search, both `duckdb` layouts
  exited 1 and the server did not find a newly added note. The LanceDB one
  exited 0 and the server found it. Both `duckdb` layouts ran again once the
  server stopped.
- **The reopen cost.** A 62 MB file of 50,000 rows with 384-dimension vectors,
  median of 15, in duckdb directly and not through stel. Full-text query: 54 ms
  held, 196 ms reopened. Exact vector scan: 969 ms held, 1,180 ms reopened. A
  file with a persisted HNSW index was not measured and may cost more to open.
