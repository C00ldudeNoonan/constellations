# ADR-0082: A personal stel server reads the group's context as an MCP client, and interleaves the two result lists by rank

- **Status:** accepted
- **Date:** 2026-12-22
- **Prompted by:** #987 (ALE-1143; theme ALE-1142); builds on ADR-0008,
  ADR-0010, ADR-0030, ADR-0051, ADR-0071 and ADR-0074

## Context

stel serves one scope per project. A person has context that should not be in
the group's index (notes, drafts, private research) and wants it searched next
to the group's governed context, without publishing it and without write access
to the shared platform. Today that means attaching two MCP servers and reading
two unmerged lists.

The shape the theme settled on: each person runs a personal stel project on a
local DuckDB file, and the group's context stays where it is, served by
`stel mcp serve` over a network transport with per-caller identity and grants.
What was missing is the seam between them. Without a recorded one, the two
obvious shortcuts get tried: read the group's warehouse from the personal
project, or copy the group's store to the laptop. Both skip the grants.

This record decides the seam. It ships no code. Five things in the code as
built shaped it, and three of them changed what the issue first proposed:

**Grants are enforced in the serving process, not in the warehouse.**
`_authorize_resource` compiles the caller's policy filters, and every returned
row is rechecked by `_can_read_pair` (`service.py`). ADR-0071 binds a row's
`tenant_id` and `access_groups` in that recheck. ADR-0010 narrows the warehouse
principal for one adapter (BigQuery), as a second layer under the first. A
reader that reaches the rows any other way meets neither.

**A search names one model.** `SearchContextRequest.model` is required
(`contracts.py`), and filters, modes and entity scopes are all declared per
model. There is no "search everything", so "one search over both scopes" has
to say which model on each side. The issue did not.

**A network transport refuses a process-wide identity.**
`_reject_process_wide_identity` (`server.py`, issue #392) exists because a
server that answers many callers as one principal returns correct-looking
answers from the wrong tenant. A token held in a profile is exactly a
process-wide identity.

**The group verifies tokens that expire.** `JwksTokenVerifier` requires `exp`
(`tokens.py`), and stel is a resource server, not an authorization server
(`_auth_provider`): it issues nothing. Under `stel mcp serve` a browser sign-in
is refused, because nobody is watching the process (`interactive_auth.py`).

**The contract is strict, and grows additively.** Every `mcp_context/v2` model
is `extra="forbid"`, and ADR-0008 lets the contract gain defaulted fields
without a new version. A client that validated a newer server's response with
those models would refuse it.

## Decision

### The seam

A personal server may hold one **upstream**: a group stel MCP server, which it
calls as an MCP client over streamable HTTP, through the same five tools and
the same `mcp_context/v2` contract every other client uses. It sends only
arguments that contract already has, so any v2 server can be an upstream. This
is the only route from a personal project to the group's context.

The upstream is declared on the profile's target, because it names a
credential:

```yaml
mcp-upstream:
  url: https://context.example.com/mcp
  token_env: STEL_GROUP_TOKEN   # a CredentialReference
  timeout_seconds: 10           # default 10; greater than 0, at most 60
```

Validated when the profile loads, before any remote call: `url` is `https`, or
`http` only for `localhost`, `127.0.0.1` or `::1`, and carries no user
information, query or fragment. The client follows no redirects, since a
redirect would carry the token to a host the profile did not name.
`timeout_seconds` must be less than the server's own request timeout
(`--timeout-seconds`, default 30); that is a serve flag, so it is checked when
the server starts, before the transport does.

### Identity

The upstream call carries `Authorization: Bearer <token>`, the person's own
token, resolved from `token_env` where the HTTP client is built and nowhere
else. The token and the variable's name stay out of logs, artifacts, config
dumps and hashing, like every other credential reference. The group's grants,
keyed by that token's subject, decide what comes back. The personal server
holds no credential of the group's: no warehouse access, no store access, no
operator token.

Two limits follow from the code:

- **stdio only.** A target with `mcp-upstream` is refused on `streamable-http`
  and `sse`, in `network_service`, so the gateway entry point refuses it too.
  One token would otherwise answer every caller as its owner.
- **The token's lifetime is the issuer's.** stel does not refresh it. When it
  expires the group refuses the call and the group scope is reported missing,
  as below, until the server is restarted with a new token.

### Addressing: scope and model, never a rewritten name

A model is addressed by a scope and a name. Names are never prefixed or
rewritten, and a personal and a group model may share one.

- `search_context`, `get_document`, `get_context_lineage` and
  `get_entity_neighbors` take `scope`: `personal` (the default) or `group`. It
  says which side `model` names. `group` forwards the call upstream unchanged.
- `search_context` also takes `group_model`. Given with `scope: personal`, it
  names a group model to ask the same question of, and the two lists are
  merged. Given with `scope: group` it is an invalid request.
- `list_context_models` takes no new argument and lists both sides.

So a search that names no group model sends nothing upstream. That is the
personal-only query: the default, and not a mode a caller has to remember.

Without `mcp-upstream`, `scope: group` and `group_model` are refused as
`capability_unavailable`, and every response is what it is today, with the
new fields null or empty.

### Merge

For a merged search the personal half runs first through validation exactly as
it does today (authorization, limits, mode, entity scope, filters), and an
error there is the response's error. Nothing is sent upstream for a request the
personal server refuses. Then each side is asked for `limit` results, with the
caller's `query`, `mode`, `candidate_limit`, `filters`, `entity_scope` and
`detail` passed to the group as given.

The two lists are interleaved by rank: personal 1, group 1, personal 2,
group 2, and so on, cut to `limit`. When one side runs out the other fills the
rest. At equal rank the personal hit comes first.

This is what reciprocal rank fusion computes here. A hit at rank *r* in its own
list scores 1/(60 + *r*), the constant `_rrf` already uses (`search.py`), and
no hit is in both lists, because the two sides share no ids. Nothing ever sums,
so the order is rank, then the tie rule. The tie rule is therefore half of the
ordering, and it is stated as the rule it is.

Each merged hit keeps its own side's `score` and gains `scope_rank`, its rank
in its own list; `rank` is renumbered over the merged list. Scores from the two
sides are never compared, and the documentation says a `score` means something
only against hits of the same scope.

### Labels

Additive and defaulted within `mcp_context/v2`, per ADR-0008:

- `scope` (`personal`, `group`, or null) on every catalog entry, search hit,
  document, lineage record and neighbors response. Null only from a server
  with no upstream. Whatever the upstream returns is labelled `group` by the
  personal server, whatever the upstream called it.
- `scopes` on the search and catalog responses: one entry per scope the call
  asked, with `scope`, `model`, `status` (`answered` or `missing`),
  `result_count`, `degraded`, `entity_scope_applied` and `error`. The top-level
  `degraded`, `entity_scope_applied` and `safe_error_code` keep describing the
  personal half.

The catalog pages personal models first, in name order, then the group's; the
cursor records which side it is on and wraps the upstream's own cursor.

### Failure

A merged search whose group half fails returns the personal hits, with the
group's `scopes` entry `missing` and its reason. It is never an error response
and never an unmarked partial. The same holds for the catalog. A call with
`scope: group` has nothing else to return, so the reason is its `error`.

| What happened upstream | `error.code` | Retryable |
|---|---|---|
| No connection, TLS failure, a redirect, a reply that is not the contract or not `mcp_context/v2` | `capability_unavailable` | yes |
| No reply within `timeout_seconds` | `timeout` | yes |
| HTTP 401 or 403 | `missing_principal` | no |
| HTTP 429 | `busy` | yes |
| A reply larger than the personal server's `max_response_bytes` | `response_limit` | no |
| The group's own tool error (a refused filter, an unknown or denied model, its rate limit) | the group's code and message | as the group said |

One attempt, no retry inside a call. For a transport failure the message is
stel's own fixed text; native exception text and response bodies do not reach
the caller, a log or an artifact. A group tool error's message is passed to the
caller, bounded in length, because it is the reason the caller needs (which
filter was refused); it is not logged.

The server does not contact the upstream at startup: a personal server has to
start with no network.

Upstream replies are read leniently: unknown fields are ignored, so a group
server one additive field ahead still answers.

### What leaves the machine

Sent to the group, and loggable there: the query text, filter fields and
values, the entity scope, the model name, mode and limits; for a forwarded
`get_document`, lineage or neighbors call, the ids asked for; the token; and
that the person's server made the call (it identifies itself as `stel` in the
handshake, which the group's query log records as the client). The group's log
keeps a query fingerprint whenever it is on, and the text and filter values
when its operator opted in (`capture_query_text`).

Never sent: personal documents, personal hits, the personal query log, or
anything about a search that named no group model.

The personal query log gains nullable columns `scope`, `group_model`,
`group_result_count` and `group_error_code`. Its existing columns describe the
personal half. Nothing else from an upstream reply is logged.

### Where it lives

- `src/stel/config/profile.py`: `McpUpstreamConfig`, as
  `TargetConfig.mcp_upstream`.
- `src/stel/mcp_server/upstream.py`: a `GroupContext` protocol (one
  synchronous method per tool, taking and returning the contract models) and
  its one implementation over the `mcp` SDK's streamable HTTP client, imported
  lazily. The `mcp` extra already carries the client; no dependency is added.
  Tests use a double that implements the protocol.
- `src/stel/mcp_server/federation.py`: the interleave, as a pure function.
- `ContextService` takes an optional `GroupContext`. `runner.py`, `search.py`,
  the adapters and the retrieval stores do not learn that an upstream exists,
  and `stel search` on the command line stays local.

## Alternatives considered

### Read the group's warehouse from the personal project

A second target, or a DuckDB `ATTACH`, pointed at the group's tables. It is one
line of profile and it works offline against a local copy. Ruled out because
grants live in the serving process (Context, first point): a person with
warehouse credentials reads every tenant's rows and no check runs. ADR-0010's
narrower principal exists for one adapter and is a second layer, not the
policy.

### Attach the group's MotherDuck database

The same read, with a write path added. ADR-0074 records that an `md:` database
has no writer claim and is single-writer by operator discipline only. A
personal project attached to it is one mistyped target away from being a second
writer.

### Mirror the group's store to the laptop

ADR-0030's mirror already copies a store and restores it elsewhere. It is a
byte copy of each Lance table, so it carries every tenant's rows, and a local
search over it applies no grant. A granted offline slice is a different
artifact and is left to its own decision.

### Query the group's embeddings table directly

ADR-0051 allows a warehouse-native vector read and says in terms that it does
not pass through stel's grants. It answers a different consumer.

### Leave it to the agent: two servers, two lists

The status quo. It needs nothing built. It loses because the agent then merges
by reading scores that are not comparable, or does not merge, and because
nothing labels which answer came from governed context.

### Merge by score, or rerank locally

Scores from two indexes built with different embedding models, or one hybrid
and one text, do not share a scale. Reranking the group's hits with a local
model would fix that and would also mean the personal project must run a
reranker and pay for it on every search. Rank needs neither.

### A weighted fusion, or a different tie rule

Group first, or a weight per scope. Ruled out for want of evidence: no eval set
spans both scopes yet. Personal first is deterministic and favours the scope a
caller cannot find anywhere else. The cost is real and stated under
Consequences.

### `scope: both` with one model name

What the issue proposed. It cannot be built: a search names one model, and the
two sides' model names are unrelated. The variants each lose for their own
reason. Prefixing group names (`group:filings`) rewrites a name every other
tool then has to parse. A pairing declared in the profile cannot be checked at
load without calling the group, and picks one group model for every question.
Asking every group model spends one request per model against the caller's
rate limit on the group's server and sends the question further than the
caller chose.

### Federate by default

Make a merged search what a bare `search_context` does. Ruled out with the
option above: with no group model named there is nothing to ask. The effect is
that a question leaves the machine only when the call names where it is going.

### Refresh the token, or run the OAuth flow, inside the server

The SDK client can drive an OAuth flow. Under `stel mcp serve` nobody can
complete a browser sign-in, and holding a refresh token makes the personal
server a longer-lived credential store than a bearer in the environment.
Deferred until the expiry is shown to hurt in use; ALE-1150's owed live run is
where that shows.

### Serve a federated project over the network by forwarding the caller's token

It would lift the stdio limit. The token a network caller presents was issued
for the personal server's audience, and the group's verifier requires its own
audience exactly, so a forwarded token is refused, as it should be. Token
exchange is an authorization-server feature stel does not have.

### Fail the search when the group is unreachable

Simpler, and never partial. It makes a laptop's own notes unsearchable whenever
the network is down, which is the opposite of what a personal store is for.

### Check the upstream at startup

`warm_up` fails loudly at boot for a broken warehouse (issue #365), and the
same argument applies. It loses to offline use. The first call reports the
failure instead, in a field built for it.

## Consequences

- **A merged search is half personal by construction.** With enough hits on
  both sides, `limit: 10` returns five of each, and the personal store's best
  hit is first even when it is weak. The merge cannot tell a strong hit from a
  weak one across scopes, and says so through `scope` and `scope_rank` instead
  of pretending to. A caller that wants only the group's ranking asks with
  `scope: group`.
- **Filters in a merged search must be valid for the personal model.** A field
  only the group declares is refused before anything is sent. Search the group
  alone for those.
- **A token that expires hourly makes the group scope go missing hourly.** The
  reason is reported on every call, and the fix is a restart.
- **The personal server is single-user.** Federation over a network transport
  is refused, not degraded.
- **Each merged search costs the caller one request on the group's server**,
  against the group's per-principal rate limit.
- **The same document can appear twice**, once per scope, if it exists in both.
  Nothing deduplicates across scopes; that belongs with promotion.
- **A group limit lower than the personal one fails the group half.** A
  `limit` the group's `max_results` refuses comes back as the group's own
  `invalid_request`, and the personal hits are still returned.
- **The query log schema grows by four nullable columns**, added in place as
  earlier ones were.
- **The tool input schemas change**, additively. `test_mcp_wire_compat.py`
  pins them and has to be updated with the change, deliberately.

## Evidence

Read against `master` at d62fd20 on 2026-12-22, with `mcp` 2.3.0 and
`fastmcp-slim` 4.2.7 installed from the lockfile:

- `contracts.py`: `_STRICT_CONFIG = ConfigDict(extra="forbid", frozen=True)`;
  `SearchContextRequest.model` is a required string; no request takes a scope.
- `service.py`: `_search_context` authorizes one resource, validates limits,
  mode, entity scope and filters before `self._search.execute`, and builds
  results only from rows `_can_read_pair` accepts. `_OperationLimiter.run`
  bounds the whole operation by `timeout_seconds`.
- `server.py`: `_reject_process_wide_identity` and
  `_reject_unverified_token_identity`, both called from `network_service`.
- `tokens.py`: the decode requires `exp`, `iss`, `aud` and `sub`, and checks
  the audience exactly.
- `search.py`: `_rrf` and `_fuse_group_results` use a rank constant of 60 and
  break ties on record or document id. Neither tie rule applies across two
  projects' ids.
- `mcp.client.streamable_http.streamable_http_client(url, *, http_client=...)`
  takes the HTTP client, which is where the header, the timeout and the
  redirect policy are set. `import fastmcp.client` also succeeds; the SDK's
  client is the one named here because the server's own dependency floor
  already pins it.
- `adapters/duckdb.py`: an append log gains columns in place (`ALTER TABLE ...
  ADD COLUMN`) when its schema has grown.
- `adapters/bigquery.py` is the only adapter whose
  `supports_identity_scoped_connection()` returns true.

Not run: any of this against a deployed group server. That check is owed by
ALE-1150.
