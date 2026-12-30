# ADR-0108: A group's session map is two models, served through `get_entity_neighbors`

- **Status:** proposed
- **Date:** 2026-12-30
- **Prompted by:** #1146 (ALE-1238, theme ALE-1142); builds on
  [ADR-0069](0069-entity-neighborhoods-are-served-from-a-declared-edge-grain-authorized-per-context.md),
  [ADR-0093](0093-a-session-is-shared-as-one-findings-file-and-its-sources-are-the-whole-sessions.md)
  and
  [ADR-0106](0106-a-withdrawn-share-is-left-out-of-every-read-until-the-revoke-ends.md)

## Context

`stel ui --sessions` maps one person's sessions. A group may want to see how the
sessions its members shared connect. `stel ui` listens on loopback and does not
know who is asking (ADR-0076, ADR-0092), so it cannot answer for a group.

**What a share carries decides what can be drawn.** A shared session lands as one
row: its owner, its id, a findings text or a transcript, the access groups, the
times it was prepared and accepted, and `source_context_ids`, every group record
the session used. It carries no file, repository, model, session time or list of
subagents. The personal map joins sessions by files and by records. A group can
have only the second.

**The map must not say more than its reader may know.** A reader may hold one
group and not another, a policy can be tightened, and a share can be taken back
between two builds. A count, or an id with nothing behind it, tells as much as a
row does.

## Decision

**The group template gains two models, and the MCP server that is already there
serves them.** Both use grains of `agent_context/v1` that exist:

- `session_map` (`context_entity_edges`): a session `used` a record. One edge for
  each pair, asserted by the first passage of the share.
- `session_links` (`context_entity_links`): each passage of a shared session names
  the session, so a search hit carries the `entity_id` to start from.

A reader walks it with `get_entity_neighbors`: from a session to the records it
used, from there to the other sessions that used them. A person whose own server
is attached to the group's asks with `scope: "group"`. There is no new server,
tool, page or credential.

**The rows come from what is published.** A landed share counts only if
`document_registry` has it, which is where `permitted_shares` applies today's
policy. A source counts only if `document_chunks` has it now.

**Both ends of an edge are authorized, on each request.** ADR-0069 checks the
context that asserts an edge. An edge of this map also names a record, which may
have been restricted or taken back since. An endpoint that is itself a context is
now marked as one (`stel`/`context_record`, with `context_record_key`), and the
edge is served, and walked through, only if the caller may read that context too.
This holds for any project's edges that use the marker. It also covers a
withdrawal: the withdrawn record cannot be read, so its edges are not served.

**The key of a record is `context:<context_id>`, not the bare id.** `stel revoke`
follows a share's ids through every table. With the bare id in an edge, taking a
note back also hid the findings of every session that had used it, which ADR-0106
rules out: they are somebody else's work. A test of this change caught it.

**A record that only one session used is on the map too.** The personal map leaves
those out. Here the test "more than one" would count sessions the reader may not
know of, and a record that appeared would say that there is another.

**A session is named by a hash of its owner and its id.** The id in a share is the
sender's claim. With the owner in the key, nobody can attach a share to another
person's session by naming it. The findings and the transcript of one session have
one key. The owner is not on the map, as it is not in the index.

## Alternatives considered

### Let `stel ui` serve the group

It has the page. It has no login, and it would need one, with grants behind it: a
second place that decides who may read what. ADR-0076 made it an operator's tool,
and it stays one.

### An authenticated page in the MCP server

It would be a picture, which this is not. The server verifies bearer tokens from
MCP clients and has no browser sign-in, session or page. That is a new surface to
secure for a view of data that the tools can already return. It can be built later
over the same two models, and would ask the same service.

### A static export for each reader, like the star map

No server is needed. But a file is a copy: it still shows a session after it was
taken back, stel cannot reach it, and someone must build one for each combination
of groups. `stel graph-export` and `stel concept-cloud` accept that because they
are for the operator.

### Only edges between sessions, without the records

It would name nothing but sessions. A session-to-session edge needs both shares
and the record to be readable, and an edge is asserted by one context. It would
also not say why two sessions are joined.

### Check the record's audience in the build only

No change to the server. A build is a moment: a record that is taken back later
would stay named until the next one, and so would one that is restricted in
another model.

### Send files, repositories or times with a share

The map would be richer, and could join sessions by file. It would widen what
every sender gives away in order to fill a picture. ADR-0093 chose what a session
share holds, and this does not reopen it.

### Build nothing yet

`source_context_ids` already tells the operator, in SQL. No reader can ask, and the
change is two small models and one check.

## Consequences

- It is a map as data. An agent can walk it and draw it; stel draws nothing for a
  group. A walk starts from one session and goes 3 hops, so no single call returns
  the whole map.
- Two sessions that touched the same file and no common record are not joined.
- Two sessions that used different passages of one document are not joined.
- A record's id changes when its text is edited. The sessions that used the old text
  then lose that edge.
- Edges have no `valid_from`, because a share does not say when a session used a
  record. A call with `as_of` returns none of them.
- A project scaffolded before this must copy the two models and their transforms,
  and add `source_context_ids` to `raw_shares`.
- Without declared `vocabularies:`, `list_context_models` reads every link to list
  the entity types, up to `max_scan_rows` (10,000 by default). A group with more
  passages from sessions than that must raise it.
- `stel ui`, `stel graph-export` and SQL show the tables as they are until the next
  build, as ADR-0106 says of every table.

## Evidence

- `sharing/landing.py`, `LandingRow`: the fields listed above, and no others.
- `tests/test_group_session_map.py` runs the two templates end to end on DuckDB. The
  whole answer to a reader is the same with and without an unshared session, one
  shared with another group and one the policy refuses.
- The same map was built and walked on BigQuery on 2026-12-30: two sessions joined by a
  note, one session that used nothing, and a session and the note withdrawn between builds.
- Not run: MotherDuck, and a group large enough to meet a scan limit.
