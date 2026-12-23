# Bounded memory: peak follows the flush window, not the corpus

## The contract

> For every model kind, peak memory is O(flush window) + O(per-parent unit) +
> O(distinct keys) — never O(corpus **bytes**).

Corpus size should be bounded by warehouse capacity, not by process memory. A
run whose input does not fit in RAM should still finish.

### The key term is real, and deliberate

The third term is not a rounding error and should not be read as one, though
it is smaller than it was. Measured, a Python string set costs ~108 bytes per
id:

| corpus | one key set | two (a resuming run) |
|---|---|---|
| 200k rows | 21 MB | 42 MB |
| 3.6M rows | ~370 MB | ~740 MB |

**Removal detection no longer pays it.** Chunk and embed reconciled deletions
by set difference in Python, holding both key domains however little had
changed. Issue #428 moved that into the warehouse as a paged anti-join: the
engine evaluates absence and yields only the keys to delete, one bounded page
at a time, so an unchanged corpus surfaces nothing and emptying an upstream
entirely still costs a page rather than the corpus.

Two exceptions survive, and an operator sizing a container needs both:

- **An id column the engine cannot cast identically to Python's `str()`** —
  booleans, floats, temporals — reconciles in Python and does hold the id
  domain. State keys are written as `str(value)`; DuckDB and BigQuery both
  cast a boolean to `true` where Python writes `True`, and an anti-join on
  that mismatch would report every unchanged row as absent and delete it. A
  string or integer id stays on the bounded path.
- **The fingerprint comparison** — the incremental state a stage compares
  against, and on a resuming embed the map from state key to the target's
  typed id. Both scale with row count rather than row width, which is what
  makes a large corpus finish at all, but neither is constant.

What that width-independence buys is real: for the 3.6M-chunk corpus, ~370MB
of ids rather than ~7GB of text and vectors — the difference between a run
that finishes in a 4GB container and one that cannot finish at all.

On DuckDB, size the engine as well as the process: DuckDB sizes its own
buffer pool apart from stel's memory. See
[Bounding DuckDB's memory](../reference.md#bounding-duckdbs-memory).

**The residency tests do not cover this term.** They measure the largest single
frame or batch an adapter hands a stage, which is exactly the O(corpus bytes)
failure the incidents were; a cumulative container is invisible to them. That
limitation is why the term is written down here — and why #428 shipped its own
measurement instead: two tests count the keys the anti-join actually surfaces
to Python, which is a cumulative quantity the residency harness cannot see.

This is stated as an invariant rather than left as a property of each stage
because the same root cause kept reaching different stages, and each fix was
correct and local:

| incident | stage | what was corpus-sized |
|---|---|---|
| #383 → #385 | transform | whole-table dependency reads, per-row dict fingerprints |
| #401 → #402 | embed output | every vector accumulated for one end-of-run publish |
| #407 | embed resume | the whole existing target, vectors included |
| #410 → #411 | embed input | `read_table(upstream)` before the first provider call |
| #418 → #420 | BigQuery snapshot | an unpartitioned `OVER()` made the warehouse buffer the projection |
| #423 → #425 | chunk | whole upstream registry in, every chunk row accumulated out |
| #424 | llm input/resume | whole upstream and target reads, plus every changed input accumulated as work |
| #584 | ml text vectorizer | the tokenized corpus, held twice on `fit_transform` — not a read, the layer after one |
| #585 | ml naive-Bayes classifier | the tokenized corpus, held once for both fitting passes — #584's shape, in the classifier |

The sequence is the argument. Local fixes did not converge on a bounded system,
because nothing said what bounded meant.

## What the invariant costs a stage

A stage holds the contract when all of these are true:

- **Schema comes from a zero-row read.** `read_table(t, limit=0)` returns
  column names and dtypes without the rows.
- **Rows arrive in batches.** `table_snapshot()` streams; `read_table()` does
  not. `STREAMING_TABULAR_READS` has been required of adapters since #385.
- **Whole-column checks are projected.** Validating a key domain means reading
  that column, not the payload beside it — on both sides of the wire (#418).
- **Output publishes per window.** `FlushPublisher` writes and advances state
  every `flush_every` rows, so a failure re-pays one window rather than the run.
- **Mutable-target reuse retries whole reads.** An embed resume reads its own
  target between publications. If BigQuery metadata advances across that
  immutable query result, the reader discards the attempted lookup and retries
  a bounded number of complete projected snapshots; upstream reads remain
  fail-closed on their first generation change.
- **Validation that can fail the run happens first.** A NULL or duplicate key
  should fail before the first provider call, not after the corpus is paid for.

## What enforces it

**`tests/test_bounded_memory.py`.** Two mechanisms, deliberately different:

*The shape.* Every `adapter.read_table()` call site in `src/stel` is classified
in a table — `bounded`, `exception` with a reason, or `gap` with a tracking
issue — and an AST scan fails when a new one appears unclassified. `read_table`
is `SELECT *` into one frame, so an unreviewed call on a corpus-scale relation
is an O(corpus) peak. This makes a whole-table read an argued decision rather
than the default that repeated incidents made it.

*The property.* A stage is run against a real warehouse with the adapter
instrumented to record how many rows it ever materializes at once. A regression
to `read_table(upstream)` fails with the offending call site named.

**Why residency and not memory.** The obvious gate — run a stage under a memory
ceiling — measures peak working set, which is an allocator high-water mark
rather than what is held. Measured on the DuckDB read path, a streaming loop
grows +203MB across a 4× corpus purely from allocating and freeing per-batch
frames, against +528MB for a whole-table read. Real separation, but a factor of
1.7 on a number that also moves with the platform allocator — not a margin to
fail a build on. Counting rows is exact and cross-platform.

**The limits of both.** The scan sees only what the source says: #418 was
corpus-sized buffering *inside BigQuery*, from SQL that streamed correctly on
stel's side, and no call-site audit would have found it. The property test
needs a warehouse and a fixture, so it covers a stage at a time rather than
everything. Neither replaces measuring a real corpus.

## Known gaps

The audit currently records no unbounded pipeline-stage gaps.
`test_the_unbounded_list_only_shrinks` fails if one is added silently.

Stages that read whole tables *by contract* are recorded as exceptions with
their reasons in the same table — classic ML training fits one matrix, a
transform full refresh needs every parent, the concept-cloud export has no
flush window to be bounded by. Those are decisions, not debt.

## Changing a fingerprint while bounding a read

Every one of these fixes had the same hazard, and it is worth stating once.
Incremental state compares an `input_fingerprint` computed from the upstream
record. If reading in batches produces even subtly different Python values than
reading whole — a widened dtype, a shifted datetime unit — every existing
corpus silently reprocesses at full provider cost, and nothing raises.

The end-to-end tests cannot catch it: they exercise one read path, and both
sides of the comparison move together. Pin the equivalence directly, the way
`test_streaming_the_input_preserves_input_fingerprints` does.
