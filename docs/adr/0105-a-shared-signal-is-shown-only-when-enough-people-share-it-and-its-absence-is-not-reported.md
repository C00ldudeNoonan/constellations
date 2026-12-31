# ADR-0105: A group's zero-result question is shown only when enough people share it, and the report never says that one was left out

- **Status:** accepted
- **Date:** 2026-12-29
- **Prompted by:** #1129 (ALE-1164, theme ALE-1142); follows
  [ADR-0098](0098-a-context-change-is-decided-in-a-sealed-record-and-reviewed-against-exposure.md)

## Context

The MCP query log records searches that found nothing. ALE-1164 wants them
turned into proposals: a source to add, or processing to fix. The log also says
who searched, and optionally what they typed. A report is a file, which travels
further than the log it came from.

## Decision

`stel suggest opportunities` reads a window of the log and drafts one ranked
`opportunity_report/v1` file. It calls no model, changes nothing and files
nothing.

- **A group report shows a question only when at least 3 different people had it
  come back empty.** `--min-people` raises that and cannot lower it.
- **The report is the same whether or not something was left out.** It gives no
  count of withheld questions, no total of empty searches and no count of
  searches with an unclear result. When fewer than 3 people searched at all, it
  gives no totals either.
- **One person's signals appear only in a report marked personal.** That needs
  `personal: true` (ADR-0085) or `--personal`, and a whole log that names at most
  one person. Otherwise the group rules apply and the report says why.
- **Query text needs a third opt-in**, after `enabled` and
  `capture_query_text`: `--include-query-text`, which works only with
  `--output`. Text is never printed, because a scheduled job's output is a log.
  Nobody's identity is ever in the file.
- **An unclear search is not evidence.** A refusal, a degraded index or a row
  that contradicts itself counts neither as an empty answer nor as a search that
  could have been one.
- **Order is fixed:** most people, then days, then searches, then the latest.
  Days come first because an agent that retries is one need.

ADR-0098 (proposed) says the loop adds no command. This one drafts proposals and
does not write, check or seal a `context_decision/v1` record, so that
comparison is still open. ADR-0098 leaves ranking to ALE-1164.

## Alternatives

### Say how many questions were withheld

It would tell an operator to look closer. In a small group it also says that a
colleague asked something nobody else did, and the operator can already query
the log.

### A trend per model: "12 searches of this index found nothing, from 5 people"

It clears the floor by itself, and would show something where people word their
questions differently. But it is made of the questions that were left out, so it
says that they exist. Left out until the owner wants that trade.

### Group similar questions

The clustering tried for ALE-47 was unstable as the corpus grew. Only spelling
in case and spacing is folded, as the log's own fingerprint does.

### Treat a log that names one person as personal

A shared project that one person has used so far looks the same. The operator
says which it is.

### An ordinary SQL model over the log

It needs no code in stel, and each project would write the floor again. The
floor is the part that must not be got wrong.

## Consequences

- **A group report will often be empty,** since three people must ask the same
  words. That is the safe direction.
- **People are counted by `principal_id`.** A shared service identity counts as
  one person and hides signals. One person with two different identities counts
  as two, and the floor is weaker by that much.
- **Two reports over nearby windows can be compared.** A question that appears
  in the second says that a third person asked it in between.
- **A question missing from a later group report is not known to be fixed.** The
  review in each proposal says to count in the log.
- The log holds no session id, so sessions are not counted.
