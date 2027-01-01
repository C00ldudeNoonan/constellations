# ADR-0109: A search is shortened by the server that was asked, and a group is not told

- **Status:** accepted
- **Date:** 2026-12-31
- **Prompted by:** #1154 (ALE-1519)

## Context

`search_context` gained `detail: titles`, `snippet_chars`, `max_entities` and
`response_budget_chars`, so that a caller can pay for less of each row. A
personal server also passes searches to a group's server
([ADR-0082](0082-a-personal-server-reads-the-groups-context-as-an-mcp-client-and-interleaves-by-rank.md)),
which may run an older stel. The older contract forbids arguments and `detail`
values it does not know, so it would refuse the whole search.

## Decision

The server that receives the call shortens every row it returns, its own and the
group's, with one function. It never sends the new arguments to a group, and asks
for `lean` where the caller asked for `titles`. A lean row has everything a titles
row needs, because `title` comes from `attributes`.

Within `mcp_context/v2`, the keys this adds (`title`, `truncated`,
`rows_dropped`) are present only in a response to a caller who asked, and a
`titles` row leaves out the keys it has nothing for.

## Alternatives considered

### Send the arguments, and ask again without them after a refusal

A new group server would then send fewer bytes. It costs a second request to every
older one, and ADR-0082 allows one attempt per call because the group's half has
only the time that the personal half left. The refusal also arrives as a generic
tool error, which cannot be told from a real failure.

### Send them, and read the group's tool list first

This is reliable, and costs a request on every search, or a cache that is wrong
after the group upgrades. What the caller pays for is the tokens it reads, and
those are the same either way.

### Null and empty values in a `titles` row, as `lean` has for `lineage`

One row shape for every level. Rejected on cost: without its snippet and entities
a lean row is still 848 characters on the demo, against 372 with the unused keys
left out. The keys are missing only for a caller who asked for `titles`, so no
existing reader meets one.

### Take the title from the row behind the hit when the model declares none

Fewer null titles. Rejected for the reason in
[ADR-0008](0008-mcp-hits-carry-declared-attributes.md): `returned` is the
operator's only control over what leaves, and a title it withholds must stay so.

### Serve a value above the server's cap as the cap

Rejected because `limit`, `candidate_limit` and `get_entity_neighbors`'s `limit`
refuse one, and a caller should not have to compare the answer with the question.

## Consequences

- What travels between the two servers is not smaller. A group reply over the
  personal server's response limit is refused before it could be shortened.
- The group's query log shows an ordinary `lean` search.
- A new argument that only shortens belongs in `upstream.NEVER_SENT` and in
  `shortening.py`. One that changes which rows are found does not: the group has to
  be told.
- `SearchContextResult`'s `snippet`, `entities` and two other fields have defaults,
  so a group reply that lacks them is no longer refused as malformed.

## Evidence

Characters of compact JSON per row, 48 rows from six text searches of the demo
template, 2026-12-31. `tests/test_demo_template.py` keeps the figures in the tool
description to these.
