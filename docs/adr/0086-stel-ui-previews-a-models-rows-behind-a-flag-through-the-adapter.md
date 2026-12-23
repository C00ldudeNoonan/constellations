# ADR-0086: `stel ui` previews a model's rows only behind `--previews`, through the adapter, projected

- **Status:** accepted; amends 0076
- **Date:** 2026-12-23
- **Prompted by:** #1036 (ALE-1057, theme ALE-54)

## Context

`stel ui` shows a model's configuration, lineage and last run, never what it
produced. ADR-0076 made the UI read only `target/` by default, for two reasons
that still hold: on DuckDB nothing else can open the file while a run holds
it, and a page the operator merely loads should not spend anything. A model's
rows are also the most sensitive thing the UI could show: they are untrusted
text, and they may carry the raw input a `redact_pii` model exists to hide.

## Decision

1. **Opt-in, off by default.** `stel ui --previews` turns it on, like
   `--sentences` (ADR-0079). Without it the model page says how to enable it,
   and the UI imports no adapter, resolves no profile and opens no connection.
   With it, the profile is resolved at startup, so a bad target fails there.
2. **Through the active adapter, no SQL in the UI.** A preview is the
   adapter's `relation_exists`, its zero-row `read_table_schema`, and a new
   `read_table_sample(table, columns=..., limit=...)`: one SELECT, projected
   and bounded in the query. SQL adapters inherit it from the base class, under
   the `tabular_reads` capability; an adapter without that capability
   (Snowflake today, ADR-0075) gets a page that says previews are not supported
   on it, and nothing connects. The connection is `preflight_reads()`: opened
   for the read, closed after it, with no schema or state created.
3. **Withheld columns are not selected.** A `redact_pii` model's `keep_fields`
   is an allow-list; its `text_field` beside a redacted copy (whether or not
   `retain_input_text` keeps it), an `entities_field` under `include_raw_text`,
   and `drop_fields` are never read. Their names are listed on the page.
   Names are compared case-folded, which can only withhold more. The rule is
   read from the project configuration loaded at startup, not from
   `manifest.json`.
4. **Capped and escaped.** At most 20 rows, 50 columns and 200 characters a
   cell, bounded in the query and again in Python. Cells reach the page only
   through Jinja autoescape; no script reads them. No row value is logged or
   written to an artifact. A native error is reported by its type, an
   adapter's own (sanitized) message verbatim.
5. **A page load reads only when it came from the operator.** The read runs for
   `Sec-Fetch-Site: same-origin` or `none` (typed into the address bar).
   Another site can still load the page, which carries nothing it can read
   (no CORS), but cannot make it query the warehouse, which on BigQuery bills
   the projected columns' bytes.
6. **Read once per artifact change.** A preview is cached per model until the
   `/api/status` token moves, so the poll's reloads during a run do not
   re-query.

## Alternatives considered

### Always on, since the UI is loopback-only

The simplest switch. It loses ADR-0076's guarantee that `stel ui` works while
a DuckDB run holds the file, and makes every model page a warehouse read the
operator did not ask for. Kept as an opt-in for the same reasons the sentence
endpoint is one.

### `SELECT *` and drop the withheld columns in Python

One query instead of a schema probe and a query, and no adapter method. It
loses because the raw values would leave the warehouse and sit in the server's
memory and cache, which is exactly what the declaration exists to prevent; on
BigQuery it would also bill every column. The schema probe is zero-row (and
bills no bytes on BigQuery).

### A dialect `SELECT * EXCLUDE (...)`

DuckDB has `EXCLUDE`, BigQuery `EXCEPT`. Both fail on a name the table does
not have, which `drop_fields` names by definition, and would need a per-adapter
override for no gain over an explicit projection.

### BigQuery's free `tabledata.list`

`list_rows` reads a table without a query job and bills nothing, so it is the
cheapest BigQuery preview. Not taken now: it needs its own Arrow-to-polars path
and fakes, and the shared SQL path is already bounded and covered by
`maximum_bytes_billed`. A BigQuery override of `read_table_sample` can adopt it
later without changing the UI.

### Load the rows by a script after the page

A `fetch` to a same-origin JSON endpoint would make the read explicit per click.
It adds a script that writes warehouse text into the page, which is the
surface the escaping rule exists to avoid; the server-rendered table needs
none.

## Consequences

- `WarehouseAdapter` gains `read_table_sample`. An adapter that later declares
  `tabular_reads` gets previews with it, and an adapter whose dialect differs
  overrides the method.
- A DuckDB preview opens the file read-write for the read: it fails with the
  adapter's "held by another process" message while a run holds the file, and
  a `stel run` started in the same instant can fail the same way. A preview
  against a DuckDB path that does not exist yet creates the empty file, as any
  adapter connection there does, and reports that the table is not built.
- Only `redact_pii` declares withheld columns. A Python transform that carries
  a sensitive column through, or a model downstream of a redacted one that
  re-selects a raw column, is shown as written; project or drop it in the model
  (AGENTS.md: redaction is not enough while the raw column remains).
