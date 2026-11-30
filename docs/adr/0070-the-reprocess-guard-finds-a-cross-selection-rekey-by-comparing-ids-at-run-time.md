# ADR-0070: The reprocess guard finds a cross-selection re-key by comparing published ids with the upstream at run time

- **Status:** accepted
- **Date:** 2026-11-30
- **Prompted by:** #833 (ALE-843, theme ALE-60)

## Context

The guard (issue #530) reads the plan, and the plan finds a cascade
from the selection: a parent whose `code_version` moved, with an embed child in
the same run. Prod runs the chunk transforms and `sec_chunk_embeddings` as two
jobs. Job 1 re-keys the chunks with no embed model selected; job 2 selects only
the embed model, sees its own `code_version` unchanged and its parent
unselected, classifies it `unchanged` with 0 rows, and re-embeds the corpus
unguarded. The only durable record of "what the embed model last saw" is the
state it published.

## Decision

When `stel run` / `stel build` plan an embed model under `on_code_change: fail`
that classifies `unchanged`, probe its upstream's id column against its
published state keys (`count_identity_turnover`). State keys absent from the
upstream, and upstream keys absent from state, are each counted; the smaller is
the rows an upstream change replaced. When that is a majority of the published
rows the model is reported as `cascade` with that exact count, and the existing limit / `--accept-reprocess`
rules apply. `stel plan` does not run the probe: it still reads no upstream.

## Alternatives considered

### An upstream fingerprint recorded in adapter state when the embed last ran

Cheapest at check time (compare one value) but the upstream's current
fingerprint must itself be computed by reading the whole upstream, including
text columns, so the plan-time read is larger, not smaller. It also needs a new
state column or table on every adapter and a backfill for states published
before it, and a text edit with stable ids would trip it though only the
changed rows are re-embedded (ids replaced is the signal that re-pays).

### A new-id row-count delta threshold

Only counts upstream ids the state never saw. That is also what appending new
documents looks like, so ordinary ingestion over `reprocess_limit` would refuse
a run that reprocesses nothing already published.

## Consequences

The majority rule is a heuristic, and the sharp edge: editing a document gives
its chunks new content-derived ids, so a swap of a minority of rows is ordinary
churn that must not refuse at the default `reprocess_limit: 0`, while a re-key
that happens to keep half the ids (short chunks whose text did not move) is not
caught. Cost bounded below half the corpus is the accepted miss.

Plan time now reads one projected id column and runs bounded state lookups for
an `unchanged` guarded embed model; the run reads that column anyway. Id columns
whose warehouse cast differs from `str(value)` are not probed, so the guard
does not cover them. llm models are not probed; their state shape differs and
they are a separate follow-up.
