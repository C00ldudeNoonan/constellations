# MCP server reference

The facts about stel's MCP server: which protocol revisions and SDK versions it
answers, the limits it enforces and the errors it returns, and the shape of
what its tools give back. To prepare a project, serve it and deploy it, see
[Serve context over MCP](mcp.md).

## Protocol and SDK compatibility

The server is a [FastMCP](https://gofastmcp.com) server (`fastmcp` 4.x, as
`fastmcp-slim[server]`) on the official MCP Python SDK, version 2: `stel[mcp]`
requires `mcp>=2.3,<3`, and SDK 1.x is no longer supported by this extra. It
answers every protocol revision the SDK serves, from `2024-11-05` through
`2026-07-28`, on stdio, `streamable-http` and `sse`. The newest revision has no
`initialize` handshake: the client states who it is in each request, and a
client that states nothing is logged with no client name or version rather than
a placeholder. The six tools and their `mcp_context/v2` responses are the same
on every revision, and the move to FastMCP left them as they were on the wire:
input schemas keep their `$defs`, and the handshake still advertises no
`listChanged` notification, because stel's tools never change while it runs.

Operator-visible differences from the SDK 1.x server:

- **Every bind checks the `Host` header, as before.** A request whose `Host` is
  not `127.0.0.1`, `localhost` or `[::1]` (or the literal address bound, when it
  is not a wildcard) is refused with `421 Misdirected Request`, and one whose
  `Origin`, when sent, does not match is refused with `403`, on `--host 0.0.0.0`
  and LAN binds too. SDK 1.x did this by accident of its default host; SDK 2 and
  FastMCP would apply it only to a loopback bind, which would let a browser
  reach a wider bind through a name that resolves to loopback (DNS rebinding),
  so stel turns it on explicitly. A reverse proxy in front must forward one of
  those as `Host`, or terminate DNS rebinding itself and be the only route in.
  The [FastMCP Gateway entrypoint](mcp.md#deploying-to-the-fastmcp-gateway) is served
  by the gateway's own runner instead.
- **Request bodies over 4 MiB are refused** on `streamable-http` with HTTP 413.
  Tool arguments are far smaller than that.
- **The discovery metadata names the issuer exactly as configured.** A
  path-less `--jwt-issuer https://issuer.example` is published as
  `https://issuer.example`, where 1.x published `https://issuer.example/`. RFC
  8414 compares issuers as exact strings, so this is the form that matches a
  token's `iss`.
- **Token audience is checked by stel's verifiers.** Both verifiers refuse a
  token whose audience is not the configured `--*-audience`; the token's
  `resource` is not compared with `--public-url`, so that the audience, which is
  configured separately, is the single rule.

## Limits and errors

`stel mcp serve --help` lists controls for operation timeout, requests per
minute, concurrency, response bytes, and warehouse scan rows. Tool requests
also have bounded result and page sizes. Document cursors are tied to the
model, document ID, and exact document-version ID, so they cannot be replayed
against another document.

**Widening the candidate set.** `search_context` accepts `candidate_limit`,
matching the `--candidate-limit` flag on `stel search`: how many candidates
each retrieval mode fetches *before* fusion, which is not how many results
come back — that stays `limit`. Unset, it scales with `limit`, which is the
right default for most queries; raising it gives hybrid fusion more to work
with when a query's two arms disagree, at the cost of more store work per
request. It must be at least `limit`, and the operator bounds it with
`max_candidates` (default 1000, the portable maximum) the same way
`max_results` bounds the response.

**A query with no words.** `search_context` returns `text_no_match_reason:
no_searchable_terms` when the index keeps no word of the query, as with `(*)` or
`the`, so an agent can tell a query to rewrite from an index with no answer. In
`text` mode there are no results; in `hybrid` mode they come from the vector
search alone. It is null otherwise, and always in `vector` mode. See
[Text queries are literal](reference.md#text-queries-are-literal).

**One result per document, or several.** Results show every document's best
chunk before any document's second, in every mode, so a long document cannot
fill the page. Three things control and report this:

- `max_chunks_per_document` is the most results one document may take, 1 to 100;
  `1` is one result per document. Unset, there is no cap. A capped page can be
  shorter than `limit`; raise `candidate_limit` to reach more documents.
- `more_chunks_matched` on a hit is how many more chunks of its document were
  among the candidates and are not in the results. There are **at least** that
  many: only the candidates are counted, and within `max_candidates` and
  `--max-scan-rows`. A chunk you may not read, that was taken back, or that your
  `entity_scope` leaves out is never counted. To see the others, call
  `get_document`. It is null when the index has `document_id_field: null`, or
  when an older group server answered.
- `group_by: "chunk"` keeps the index's own order for a `text` or `vector`
  search, which is what those modes returned before
  [ADR-0110](adr/0110-text-and-vector-searches-take-turns-between-documents-by-default.md).
  It is refused as `invalid_request` with `hybrid`, the default mode, and on a
  search group.

```json
{"model": "context_search", "query": "retry budget", "mode": "text", "max_chunks_per_document": 1}
```

Order by `rank`, not `score`: a document's second chunk can score above the next
document's first. An index with `document_id_field: null` keeps its own order
and refuses `max_chunks_per_document`.

Note that a `filters` argument does **not** need a wider candidate set to
avoid starving the result page. stel applies declared attribute filters as
*prefilters* inside the store, so the candidates a mode returns already
satisfy them and none are discarded after retrieval; a selective filter
returns a full page rather than a short one.

Use the operators advertised for each field under `retrieval.filter_fields`
by `list_context_models`. An `array[string]` user attribute accepts only
`array_contains_any`, with a nonempty JSON array as its value. A row matches
when its list contains at least one of those values:

```json
{
  "model": "context_search",
  "query": "growth",
  "filters": [
    {"field": "topics", "operator": "array_contains_any", "value": ["labor", "housing"]}
  ]
}
```

Scalar fields do not accept `array_contains_any`. Policy attributes remain
server-controlled and cannot be supplied as business filters.

A scalar field other than a boolean also accepts the range operators `lt`, `le`,
`gt` and `ge`, with one value parsed against the field's declared type, so a date
window is two filters on a `date` field:

```json
{
  "model": "context_search",
  "query": "guidance",
  "filters": [
    {"field": "filing_date_dt", "operator": "ge", "value": "2025-01-01"},
    {"field": "filing_date_dt", "operator": "lt", "value": "2026-01-01"}
  ]
}
```

`gte` and `lte` are accepted as spellings of `ge` and `le`. They are normalized
before anything else sees the request, so `list_context_models` advertises, and
the query log records, only `ge` and `le`.

A search hit carries the attributes the model declares `returned: true`, in
an `attributes` object beside `citation`:

```json
{
  "rank": 1,
  "chunk_id": "0dc0526f…",
  "snippet": "…",
  "attributes": {
    "symbol": "AAPL",
    "form_type": "10-Q",
    "filing_date_dt": "2018-02-01",
    "section": "Risk Factors"
  },
  "citation": {"…": "…"}
}
```

These are exactly the attributes `list_context_models` advertises under
`retrieval.filter_fields`, so an agent can label and group the hits it
filtered on without a second `get_document` round trip per result. Values
arrive JSON-shaped: a `date` or `timestamp` attribute is an ISO string.

`returned: false` withholds an attribute from both this response and
`stel search`. It is the only control over what leaves the governed boundary,
so an attribute declared for filtering alone should say so.

## A share that was taken back

In a project built from [shares](reference.md#publish-accepted-shares), every tool
leaves out what a person has taken back, from the moment the operator accepts the
withdrawal and before [`stel revoke`](reference.md#delete-what-was-taken-back) has
deleted it. That includes any summary built from it.

- **A server that is already running needs no restart.** It reads the record of
  withdrawals again when its copy is 5 seconds old. A request that starts 5 seconds
  or more after `stel intake` ended does not return the share.
- **Nothing says that something was left out.** A search is filled up with the next
  results, and the document is answered like one that does not exist.
- **If the record cannot be read, every tool that reads rows answers
  `capability_unavailable`**, retryable, and returns nothing. The server's own
  warehouse identity needs read access to `stel_share_revocations`.

A project that takes no shares never reads that table.

## Reading a group upstream

A personal server whose target sets
[`mcp-upstream`](mcp.md#one-server-that-reads-the-group-too) can also ask its
group's stel server. Everything here is additive within `mcp_context/v2`.
Without `mcp-upstream`, every `scope` and `scope_rank` is null, every `scopes`
is empty, and `scope: "group"` and `group_model` are refused as
`capability_unavailable`.

### The catalog

`list_context_models` covers both sides:

- Each entry's `scope` is `personal` or `group`. Names are never prefixed or
  merged, so the two sides may each have a model of the same name.
- Your models come first, in name order, then the group's, in the group's. The
  cursor crosses from one side to the other; pass it back unchanged, as with any
  other. The group is asked only once your own models are exhausted.
- `scopes` has one entry per side the page asked: `scope`, `status` (`answered`
  or `missing`), `result_count` and `error`. `model`, `degraded` and
  `entity_scope_applied` are for a search and keep their defaults here.

A group that does not answer is never an error response. The page holds your
models, `next_cursor` is null, and the `group` entry in `scopes` is `missing`
with [the reason](#when-the-group-does-not-answer).

### A merged search

`search_context` with `group_model` searches `model` here, then asks the group
for the same `limit` of `group_model`, with the same `query`, `mode`,
`candidate_limit`, `filters`, `entity_scope` and `detail`, and with
`max_chunks_per_document` and `group_by` if you set them:

```json
{
  "results": [
    {"rank": 1, "scope": "personal", "scope_rank": 1, "score": 0.41, "…": "…"},
    {"rank": 2, "scope": "group", "scope_rank": 1, "score": 12.7, "…": "…"},
    {"rank": 3, "scope": "personal", "scope_rank": 2, "score": 0.38, "…": "…"}
  ],
  "scopes": [
    {"scope": "personal", "model": "notes_search", "status": "answered", "result_count": 2, "…": "…"},
    {"scope": "group", "model": "runbook_search", "status": "answered", "result_count": 1, "…": "…"}
  ]
}
```

- **Order.** Personal 1, group 1, personal 2, group 2, and so on, cut to
  `limit`; at equal rank the personal hit is first, and when one side runs out
  the other fills the rest. So a full list is half personal however strong
  either side's hits are.
- **`score` compares only within a scope.** Each hit keeps the score its own
  index gave it, and no score affects the order.
- **`rank`** is the position in the merged list. `scope_rank` is the hit's
  position among its own scope's hits, counted from 1; it is null on a search
  that merged nothing.
- **`scopes`** has one entry per side asked: `scope`, `model`, `status`,
  `result_count`, `degraded`, `entity_scope_applied`, `text_no_match_reason` and
  `error`.
  `result_count` is how many hits that side answered with, which can be more
  than the merged list kept. The top-level `degraded`, `entity_scope_applied`,
  `text_no_match_reason` and `safe_error_code` describe the personal half.
- **Nothing is deduplicated.** A document both sides hold can appear twice,
  once per scope. `max_chunks_per_document` applies to each side by itself, and
  `more_chunks_matched` includes the hits this merge cut.
- **A group server older than `max_chunks_per_document` and `group_by` refuses a
  search that sets either.** You get your own hits, and the `group` entry is
  `missing` with a reason that names them. Ask again without them.
- **Your server decides first.** `model`, `limit`, `mode`, `entity_scope` and
  every filter must be valid for your own model; if not, that is the response's
  error and nothing is sent. Search the group alone for a filter only it
  declares.

A group half that fails is never an error response either: you get your own
hits, and the `group` entry is `missing` with the reason. Your own server's
limits count as reasons too. The group is given what is left of
`--timeout-seconds` after your half, at most `mcp-upstream`'s own
`timeout_seconds`, and is reported as `timeout` when nothing is left. When the
two halves together would exceed `--max-response-bytes`, the group's is left
out whole and reported as `response_limit`: ask for a smaller `limit`, or set
[`response_budget_chars`](#asking-for-shorter-results). A
personal half with no room left even for that report is refused with
`response_limit`, before the group is asked.

### Calls to the group alone

`search_context`, `get_document`, `get_context_lineage` and
`get_entity_neighbors` take `scope`. `personal`, the default, is this server.
`group` says that `model` names a group model and forwards the call, under the
group's limits and grants; this server's own rate limit still counts it. Names
are never rewritten. `group_model` with `scope: "group"` is an
`invalid_request`.

Hits, documents, lineage records and neighbors responses each carry `scope`.
Whatever the group's server returns is labelled `group`, whatever it called
itself. A document's `next_cursor` is the group's own: pass it back with the
same `scope`. There is nothing else to return when the group fails, so the
reason is the response's `error`.

### When the group does not answer

| What happened | `error.code` | Retryable |
| --- | --- | --- |
| No connection, a TLS failure, a redirect, an HTTP error, or a reply that is not `mcp_context/v2` | `capability_unavailable` | yes |
| No reply within `mcp-upstream`'s `timeout_seconds` | `timeout` | yes |
| The token was refused (HTTP 401 or 403), or its variable is unset | `missing_principal` | no |
| The group's rate limit at the HTTP layer (429) | `busy` | yes |
| A reply larger than this server's `--max-response-bytes` | `response_limit` | no |
| The group's own tool error | the group's code and message | as the group said |

Each call makes one attempt. The group's own message is cut at 500 characters;
every other message is stel's fixed text.

## Entity neighborhoods

`search_context` finds the passages that mention an entity. `get_entity_neighbors`
answers the next question, *what is this entity related to, and where does it
say so?*, without a graph store: it walks the facts a project publishes as
`context_entity_edges` outward from one entity and returns each as a typed,
cited edge.

```json
{"model": "knowledge_search", "term": "Payments API", "hops": 2}
```

Name the start with exactly one of `entity_id` (the id `search_context` returns
in a result's `entities`) or `term` (a label the project declares under
`vocabularies:`; one declared in two vocabularies is refused, never guessed).
`hops` is 1 to 3. `relation_types` keeps only those relation types, and a
relation type filtered out cannot be walked through. `limit` (default 25, at
most `max_neighbor_edges`, default 100) caps the edges across all hops.

Each edge carries its `relation_type`; `source`, the entity the walk reached it
from, and `target`, where it leads; `direction`, which says whether the fact
points `outgoing` from `source`, `incoming` to it, or is `undirected`; its
validity `interval`; and the document, version, context and `citation` of the
passage that asserts it. Edges are ordered by hop, relation type and entity
ids, so two calls over the same data agree.

`as_of` (a timezone-aware instant) keeps only the edges whose interval holds
then, `valid_from <= as_of < valid_to` with a null end open: the same half-open
rule `relations_as_of` applies, so at the instant a newer fact begins only the
newer fact holds. An edge with unknown validity (no `valid_from`) holds at no
instant, so `as_of` leaves it out; without `as_of` it is returned and its
`interval.validity_known` is `false`. `observed_at` is not belief time: the
tool answers "what held", not "what did we believe".

**Authorization is per edge.** An edge is returned, and walked through, only if
the caller may read the registry row and the chunk of the context that asserts
it, the same test `search_context` applies to a hit. An edge whose context is
missing, ambiguous, mismatched or denied is never returned and never extends
the walk, so a hidden first-hop edge cannot reveal a visible second-hop one. If an
end of the edge is itself a context (namespace `stel`, name `context_record`), the
caller must be able to read that one too. A
caller with no access to the model gets the denial `search_context` gives, and
a denied request logs nothing. `entity_scope` is not offered on this tool:
declared scope would have to decide which intermediate entities the walk may
cross, and filtering only the answer would let an excluded entity shape it
invisibly. Pass `relation_types` and `term` to narrow a walk instead.

**Bounded output.** `limit` caps the edges returned and `truncated` is `true`
whenever authorized edges were withheld to honor it, so a short list is never
mistaken for the whole neighborhood; the walk stops at the hop where the cap
bites. Every read carries `max_scan_rows`, so a hub whose *readable* edges
outnumber the scan budget fails with a `response_limit` error rather than a
quietly partial graph. The budget counts only edges the caller may read, never
the ones it may not: a hidden hub, however large, answers exactly as an unknown
entity does, so `response_limit` cannot be used to confirm that an entity or a
document exists. A start entity with no authorized edges returns an empty
answer, which a caller cannot tell from an entity with none. The same rule
holds for `get_context_lineage`: a document or reference whose rows the caller
cannot read answers `not_found_or_denied` however many rows there are.

### Publishing edges

Declare a Python transform model with
`agent_context: {contract: agent_context/v1, grain: context_entity_edges}` that
descends from `document_chunks`. `stel.agent_context.project_context_entity_edge`
builds each row. Its `context_id` is a required argument: an extractor's
`document_id` is the same identifier only when the project configures it that
way (the demo does, with `document_id_field: context_id`), and attaching a fact
to the wrong context would let the wrong grants decide who reads it. Each
endpoint is encoded exactly as `project_entity_link` encodes a link, so it
carries the `entity_id` that context's links carry. See
[Agent context contract v1](architecture/agent-context-v1.md#context_entity_edges)
for the columns, and `validate_context_entity_edges` for the check that every
edge names a context that exists. A project that declares no edges model is
unchanged: the tool answers `capability_unavailable` for it.

## The sharing policy

`get_sharing_policy` returns the org's [`sharing.yml`](reference.md#sharing-policy)
as the server read it when it started, for
[`stel share`](reference.md#where-the-groups-policy-comes-from) to check a note
against. It takes no arguments, changes nothing, and nothing can be shared
through this server.

| Field | Meaning |
| --- | --- |
| `policy` | The `sharing_policy/v1` document, with its rules in `id` order |
| `policy_version` | The hash of what it says |
| `problem` | Why both are null: `missing`, `invalid` or `unreadable` |

An unusable `sharing.yml` does not stop the server. The caller gets only the
`problem`; the server's log says what is wrong. A `personal: true` project
always answers `missing`, because its `sharing.yml` is that person's own rules.

**What it reveals.** The whole policy: every rule's `id`, its action, the access
groups and entity types it names, and any session ids, repositories and workflows
it matches on. Comments
are not included. It goes to every caller who may read at least one context model
on this server, so on a server with a public model, to every caller it
authenticates. Anyone else gets `not_found_or_denied`, or `missing_principal`
with no identity, as from the other tools. Keep anything more private than that
out of rule ids. The query log records who asked, when it is on.

The tool is additive in `mcp_context/v2`. A client that finds it missing treats
the group as having no policy, and shares nothing.

## Titles, lean and full results

`search_context` takes `detail`: `titles`, `lean` (the default) or `full`. A lean result
carries the passage and what an agent needs to cite and label it: `rank`,
`score`, the document, version, context and chunk ids, `snippet`,
`source_version`, `entities`, `citation`, `attributes`, `matched_terms` and
`more_chunks_matched`.
`interval`, `freshness` and `lineage` are `null`, and the response's own
`detail` field says so, so a `null` there means "not requested", never
"unknown".

`detail: "full"` adds those three blocks to every result. `lineage.resources`
is the same list of upstream resources on every chunk of a response, which is
why it is opt-in; to trace one chunk, pass its `chunk_id` to
`get_context_lineage` instead of paying for the block on all of them.

```json
{"model": "sec_chunk_search", "query": "capital expenditure guidance", "detail": "full"}
```

Making `lean` the default removed fields a caller used to receive, which
[ADR-0008](adr/0008-mcp-hits-carry-declared-attributes.md) reserves a version
bump for, so the schema is now `mcp_context/v2` (issue #812). A caller that
read `interval`, `freshness` or `lineage` off search results passes
`"detail": "full"` and sees the v1 content under the v2 marker.

`detail: "titles"` is less than lean, for choosing which document to open. A row
has only these keys, and a key with nothing in it is left out:

```json
{
  "rank": 1,
  "score": 1.0,
  "document_id": "61cd5ca4…",
  "document_version_id": "cb6d2495…",
  "context_id": "41a767ba…",
  "chunk_id": "ac1ef7d5…",
  "title": "T-1110: Search results slow, then fine after refresh",
  "citation": {"source_uri": "data/tickets/t-1110.json", "chunk_index": 0},
  "more_chunks_matched": 0
}
```

`document_id` and `document_version_id` are what `get_document` takes, with the
`model` you searched; on a server that reads a group, pass the row's `scope` too.

`title` is the attribute named `title` that the search model declares with
`returned: true`, as the demo, personal and group templates do. When the model
declares none, declares it `returned: false`, or the value is not text or is
blank, `title` is `null`: the key is always there, and `citation.source_uri` is
what is left to go by. stel does not make a title up from the text.

### Asking for shorter results

Three more arguments make one call cheaper. Each only shortens: leave all of them
out and the response is what it always was.

| Argument | What it does | The most it accepts |
| --- | --- | --- |
| `snippet_chars` | Cuts each `snippet` to this many characters. `0` sends an empty one. `snippet_truncated` is `true` when anything was cut | `max_snippet_bytes`, 2,000 by default |
| `max_entities` | Keeps at most this many `entities` per result. `0` sends none | `max_entities_per_context`, 50 by default |
| `response_budget_chars` | Drops results from the end until the response fits | `--max-response-bytes`, 256,000 by default |

A value above the last column is an `invalid_request`, as a `limit` above the
server's is. The snippet's byte limit still applies, so text that is not ASCII can
be cut before `snippet_chars` is reached; no character is ever split. A `titles`
row has no snippet and no entities, so the first two change nothing there.

`response_budget_chars` counts the whole response as compact JSON. With it set, the
response has two more fields: `truncated`, and `rows_dropped`, how many results you
would otherwise have received. It never counts anything you may not see. A
response over `--max-response-bytes` also loses results instead of being refused.
What surrounds the results is not cut, so a budget too small for even one result
returns none, and may still be exceeded by a few hundred characters.

All of this happens last. Which results there are is already decided by what you
may read, what was taken back, `entity_scope` and `limit`, and a result can match
an `entity_scope` through an entity that `max_entities` then leaves out;
`matched_terms` still names it.

**What a result costs**, in characters of compact JSON, measured over 48 results
from the demo template's knowledge base:

| Call | Mean per result |
| --- | --- |
| `detail: "titles"` | 372 |
| `snippet_chars: 0, max_entities: 0` | 848 |
| `snippet_chars: 160, max_entities: 0` | 1,011 |
| `snippet_chars: 300` | 1,495 |
| The default | 1,622 |
| `detail: "full"` | 2,539 |

Those passages are short, about 420 characters. Longer ones raise the default and
`full`, whose snippets go up to 2,000 bytes; the first three rows stay as they are.

**With a group.** Your own server does the shortening, on the group's results too,
and does not tell the group: its server may be older and refuse an argument it does
not know. So the short rows arrive whatever version the group runs, and what
travels between the two servers is not smaller. A group reply that is over your
`--max-response-bytes` before it is shortened is still
[reported as too large](#when-the-group-does-not-answer). In a merged search the
rows are dropped from the end of the merged list, and each side's `result_count` in
`scopes` stays what that side answered with. With `scope: "group"`, the group's
server has already applied its own limits, so yours do not cap the first two.

## How current an index is

`list_context_models` reports two fields an agent can use to decide whether to
trust what it is about to read:

| Field | Meaning |
| --- | --- |
| `last_successful_materialization` | When the generation now being served was activated. |
| `freshness` | `fresh`, `pipeline_stale`, or `unknown`. |

Both come from the serving ledger, which is warehouse state, so they survive
anything that happens to the local artifacts. That is the point: the timestamp
used to come from `run_results.json`, where it went back to null after any run
whose selection left the index out, and after a container start that rehydrated
the store from object storage without running anything at all.

The ledger records the activation, not the attempt. A publish that fails and
keeps serving its predecessor has refreshed nothing, so it leaves the stamp
alone and the index's reported age keeps growing. An index whose publishes have
been failing for days therefore stops looking fresh, which is the one thing a
caller otherwise has no way to notice: queries are still answered, from rows
that are getting older.

`freshness` is `unknown` only when there is genuinely no activation to
report — a scope that has never published, one last published by a release
older than the stamp, or one with no active generation at all, because a date
describes the generation being served and a scope serving nothing has no age.
An index that has published but declares no policy reports `fresh`, with the
activation time alongside it so a caller can judge the age itself.

To have stel judge it instead, declare how long the contents stay current:

```yaml
models:
  - name: sec_chunk_search
    search:
      freshness:
        stale_after: {count: 2, period: day}
```

Past `stale_after` the model reports `pipeline_stale` — stel's own publication
is late, as distinct from the row-level `source_stale`, which says the upstream
document is. The threshold is reporting policy only: changing it never re-keys
or republishes a row, so it can be tightened on a large corpus for free.

`stel serving status` remains the operator's view, and says more: who holds the
publish claim, which generation is active, and why a degraded scope is
degraded.

Every response uses the `mcp_context/v2` schema and returns a structured error
with a stable code. Unauthorized and nonexistent models or records both return
`not_found_or_denied`; the server does not reveal which condition occurred.
Timeout, request-rate, and concurrency errors are retryable. Response and scan
limit errors require a smaller request or an operator limit change.
