# ADR-0110: Text and vector searches take turns between documents by default, and a hit says what its document held back

- **Status:** accepted
- **Date:** 2026-12-31
- **Prompted by:** #1156 (ALE-1520, theme ALE-48); extends
  [ADR-0036](0036-hybrid-search-fuses-documents-not-chunks.md) to searches with
  one ranking

## Context

Hybrid search returns every document's best chunk before any document's second
(ADR-0036). Text-only and vector-only searches returned the store's rows as
ranked, so ten results could be ten chunks of one long document. In the
retrieval test behind #1156, one question was lost this way: nine of its ten
rows came from two documents, and neither document that answers it was shown.

A text-only index has no vectors, so "use hybrid" is not an answer for it.

## Decision

1. **When the index declares a `document_id_field`, a text or vector search
   takes turns between documents**, in the order of their best chunk. It is the
   same step hybrid ends with, in one function (`document_order.py`). Each chunk
   keeps the `score`, `raw_score` and `contributing_ranks` the store's ranking
   gave it, so `score` no longer falls steadily with `rank`.
2. **The candidates are the ones already fetched.** Every search asks each
   ranking for `candidate_limit` rows (by default four times `limit`, at least
   50) and used to drop those past `limit`. No extra row is asked of the store.
3. **`max_chunks_per_document`** caps one document's results in every mode. A
   page can then be shorter than `limit`.
4. **`group_by: chunk`** gives back the store's order. It is refused for hybrid
   and for a search group, which rank documents and have no such order.
5. **`more_chunks_matched`** on a hit is how many more chunks of its document
   were among the candidates. It is a floor. The MCP server reads and authorizes
   each of those chunks as it does a hit before it counts it, within
   `max_candidates` and `max_scan_rows`.
6. **A scoped search is ordered and capped after the scope**, because the scope
   can leave out a document's best chunk. Hybrid keeps its order there too.
7. **The two arguments go to a group server only when the caller set them.** A
   group server from before them refuses the call; the group half is then
   `missing`, with a message that names the arguments.

An index with `document_id_field: null` behaves as before, and refuses
`max_chunks_per_document`.

## Alternatives considered

- **Keep the old order and make the new one opt-in.** Nobody's results or eval
  baselines would move. Ruled out because the caller is usually an agent that
  cannot know a page was crowded out: it sees ten good-looking hits. The other
  order stays one argument away.
- **Search again, deeper, until a capped page is full.** Ruled out because it
  makes the cost of a query depend on its corpus. A caller who wants more
  documents raises `candidate_limit`, which has a ceiling.
- **Count from the index alone.** Cheaper: no chunk that is not returned would
  be read. Ruled out because the index's filters are not the last word on what a
  caller may read (the warehouse row is), and a count can reveal that hidden
  chunks exist.
- **Drop the arguments for an older group server and search anyway.** Ruled out
  because the caller would get an uncapped list that looks like the capped one
  they asked for.
- **Diversify by content (MMR).** Needs vectors, which a text-only index lacks,
  and separates by wording where a reader means another source.

## Consequences

- **Text and vector results change order on upgrade, with no republish.** A
  `stel eval` baseline at `granularity: record` in those modes can move, so
  record a new one. At `granularity: document` it does not: documents keep the
  order of their best chunk. Hybrid and search groups do not change.
- An MCP search reads more warehouse rows than it returns, up to the size of the
  candidate pool, in the same two reads as before.
- In a group, a document that two members hold can have a lower count than the
  members have candidates for. The count is still a floor.
