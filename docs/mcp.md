# Governed context over MCP

stel exposes a read-only MCP stdio server for document context governed by
`agent_context/v1`. It complements the dbt MCP server rather than proxying it:

- use stel MCP for document discovery, retrieval, citations, and provenance;
- use dbt MCP for governed metrics, Semantic Layer queries, and dbt metadata.

The server exposes exactly five tools:

| Tool | Purpose |
| --- | --- |
| `list_context_models` | Discover only context models available to the caller. |
| `search_context` | Query the portable stel search API and return governed context. |
| `get_document` | Fetch one authorized document version as bounded, paginated chunks. |
| `get_context_lineage` | Trace an authorized document, context, chunk, or search result. |
| `get_entity_neighbors` | Walk the cited, typed relations around one entity, up to three hops. |

There are no build, mutation, metric-query, answer-generation, path-read, or
source-URL-read tools.

## Prepare a project

Install the MCP extra plus the retrieval or warehouse extras used by the
project:

```bash
uv add 'stel[mcp,lancedb]'
```

The server loads the manifest under `target/manifests/` for the same target it
uses for warehouse reads. Set `--target` to choose a profile output or omit it
to use the profile default. Each target has its own manifest, so a
`stel run --target dev` leaves prod's serving manifest in place. After upgrading
from a release that only wrote the shared manifest, run
`stel compile --target <target>` once for each served target. For a project
with inline DuckDB configuration, run `stel compile`.

Manifest healthchecks should call
`ArtifactCatalog.load(project_dir, expected_target="prod")` with the target
the server uses. The shared `target/manifest.json` reflects the most recent
compile, run, or build across all targets. The serving ledger tracks
[how current an index is](#how-current-an-index-is).

Run the project before starting the server so the manifest and the relations
agree:

```bash
uv run stel run
```

If the search index is a `duckdb` store in the warehouse file, stop the server
before you run the project again: from its first search until it exits, the
server holds that file open and `stel run` is refused. A LanceDB store is a
separate directory and has no such limit. See
[DuckDB-native search](reference.md#duckdb-native-search).

An exposed search index must descend from `agent_context/v1`
`document_registry` and `document_chunks` relations. Its `id_field` must be
`context_id` or `chunk_id`. Optional `context_entity_links` descendants add dbt
entity types and links to responses, and optional `context_entity_edges`
descendants of `document_chunks` publish the relations
[`get_entity_neighbors`](#entity-neighborhoods) walks.

Those `document_registry`/`document_chunks` relations must come from
`transform: {type: python}` models that declare `agent_context:` — the
built-in `extraction:`/`chunk:` primitives cannot claim the contract, so a
search index built directly on them will not surface here even once fully
populated. `stel.agent_context.project_document_registry_row`/
`project_document_chunk_row` turn an existing `extraction:`/`chunk:` pipeline
into a contract-emitting transform in roughly 15-20 lines each. Construct the
output frame with an explicit schema from
`empty_agent_context_frame(grain).schema` (plus any extra columns) rather than
letting polars infer one — a batch that is all-null in an optional column such
as `citation_section_path` otherwise infers a Null-typed column and fails, or
drifts the schema, on a later mixed batch. See
`examples/agent_context_from_builtin_pipeline/` for a complete project
(`extraction:` → `chunk:` → two thin `transform:` wrappers → `embed:` →
`search:`) that compiles, runs, and is discoverable through
`list_context_models`, and `examples/google_drive_context/` for the same
shape over a Google Drive folder, from `gcloud` sign-in to a served answer. See [Agent context contract
v1](architecture/agent-context-v1.md#runtime-and-artifact-integration) for why
and how to wrap an existing extraction/chunk pipeline in a contract-emitting
transform.

## Local principal

The stdio MVP resolves one deterministic principal from operator-owned
environment variables:

| Variable | Meaning |
| --- | --- |
| `STEL_MCP_PRINCIPAL_ID` | Required opaque local subject identity. |
| `STEL_MCP_TENANT_ID` | Trusted tenant claim. |
| `STEL_MCP_ACCESS_GROUPS` | Optional comma-separated access groups. |
| `STEL_MCP_POLICY_CLAIMS` | Optional JSON object of additional trusted policy claims. |

Every call fails closed without `STEL_MCP_PRINCIPAL_ID`, including calls to
public context models. Authorization values are never accepted as tool
arguments. Governed search predicates are compiled from the principal, and
warehouse rows are independently rechecked after search and on every document
or lineage lookup.

This environment resolver is for deterministic local stdio use, where the
operator running the process *is* the principal. It is refused on a network
transport — see below.

## Serving over a network

```bash
stel mcp serve --transport streamable-http --host 0.0.0.0 --port 8000   --trust-proxy-principal-headers
```

A network transport serves many callers, so identity has to come per request
rather than from the process. The stdio environment resolver is **rejected at
startup** for these transports: it would serve every caller as whichever
identity the server started with, applying that identity's tenant filters to
everyone's queries. Nothing about the responses would look wrong, which is why
this is a refusal rather than a warning.

There are three ways to supply that identity, and the one above is the
weakest. Prefer [verifying tokens](#verifying-tokens-instead-of-trusting-a-proxy)
— `--jwt-*` for JWTs, `--introspection-*` for opaque ones — which check the
caller itself rather than trusting whatever sits in front of it. Proxy headers
are documented first because they are the simplest thing to stand up, not
because they are the right default.

`--trust-proxy-principal-headers` reads each caller's identity from:

| header | meaning |
|---|---|
| `X-Stel-Principal-Id` | subject id; absent means no principal, and the call is refused |
| `X-Stel-Tenant-Id` | tenant, when the deployment is multi-tenant |
| `X-Stel-Access-Groups` | comma-separated groups |
| `X-Stel-Policy-Claims` | JSON object of trusted claims |

**This trusts its input completely.** It is sound only when something in front
of the server authenticates the caller and *overwrites* every one of these
headers on each request — an authenticating reverse proxy, an identity-aware
proxy, a service mesh. Exposed directly, it is not authentication: any caller
can claim any tenant by setting a header. Terminate auth in front of it, and
confirm the proxy overwrites rather than appends.

Note what the proxy is actually being trusted *for*. By default it
authenticates the caller **and** supplies their policy — the tenant and groups
in those headers decide what gets read. [Operator-owned
grants](#operator-owned-grants) narrow that to authentication alone: with
`--grants-relation` set, only `X-Stel-Principal-Id` is consulted and the rest
are ignored, so a mistake in the proxy's header handling stops being a
tenant-isolation failure. If you are exposing this over a network, use both.

Two limits worth knowing before a shared deployment:

- **Warehouse credentials are per process, not per caller.** A hosted server
  holds one set for everyone, so row-level governance is the only boundary
  between tenants. Per-tenant credentials are tracked in issue #395.
- **Rate limits are per process unless you say otherwise.**
  `--max-requests-per-minute` was sized for one local client; shared, it is a
  global cap one caller can exhaust. Set
  `--max-requests-per-minute-per-principal` to give each subject its own share
  under that ceiling. Requests with no resolvable principal share one anonymous
  bucket of the same size, so an unauthenticated flood counts against something
  rather than nothing. Unset, nothing changes. The refusals are worded apart so
  logs stay readable: `This caller is at its request rate limit` is one loud
  tenant, `Unauthenticated callers are at their shared request rate limit` is a
  flood with no identity, and `The context server is at its request rate
  limit` means the deployment is undersized. All three are `BUSY` and all
  three are retryable.

### Verifying tokens instead of trusting a proxy

When nothing authenticating sits in front of the server, have it verify each
caller's bearer token itself:

```bash
stel mcp serve --transport streamable-http --host 0.0.0.0 --port 8000   --jwt-issuer https://issuer.example   --jwt-audience https://stel.example/mcp   --jwt-jwks-uri https://issuer.example/.well-known/jwks.json
```

All three flags are required and none has a default — each is a security
boundary, and a default would be stel quietly choosing one. The JWKS URL must
be `https`: keys fetched in plaintext can be replaced in transit, which makes
verifying against them meaningless.

Every accepted token has passed all of these, and a token failing any of them
is refused with the same unauthenticated response — distinguishing "bad
signature" from "wrong audience" would be a probing oracle:

| check | why it is not optional |
|---|---|
| signature against the issuer's JWKS | the token is what it says it is |
| asymmetric algorithm (`RS*`, `ES*`, `PS*`) | accepting HMAC alongside RSA is the classic JWKS forgery: sign with the public key as the shared secret |
| `iss` matches `--jwt-issuer` exactly | a token from another issuer is another system's |
| `aud` matches `--jwt-audience` exactly | the confused-deputy case the MCP authorization spec calls out: without it, a token a caller legitimately holds for *another* service is valid here |
| `exp` and `nbf`, with 30s leeway | expiry is the only revocation this scheme has |
| a non-empty `sub` | grants are keyed by subject; a subjectless token could never be authorized |

**Key fetches are bounded.** A token naming a key id the cached JWKS lacks
triggers a refetch — that is how a key rotation works without a restart, and it
is also the one network call an unauthenticated caller can provoke before any
rate limit applies. So every JWKS fetch happens at most once a minute, whether it was provoked by an
unknown key id or by an empty or expired key cache, and a failing issuer counts
too: concurrent misses share it, each fetch times out after five seconds, and verification runs
off the event loop. A token signed with a key rotated in *during* that minute,
after someone's probe, is refused until the minute lapses — never accepted
wrongly. The JWT flags are refused on `--transport stdio`, where they would be
accepted and verify nothing.

**A token establishes identity, never authorization.** Only the subject is
taken from it. With [operator-owned grants](#operator-owned-grants), groups and
tenants are looked up by that subject — so a token that *claims* a tenant or a
group gains nothing by claiming it, and a legitimately issued token cannot be
turned into a privilege escalation by whoever minted it. Use `--grants-relation`
with token verification; without it, a verified caller has an identity and no
policy, and every governed read is refused.

`--trust-proxy-principal-headers` and the JWT flags are mutually exclusive.
Enabled together, the headers would decide and the token checking would be
decoration, so the server refuses to start rather than pick.

### Opaque tokens: introspection instead

A JWT verifier needs a token it can read. When the authorization server issues
**opaque** tokens, ask it about each one instead (RFC 7662):

```bash
export STEL_MCP_INTROSPECTION_SECRET=…
stel mcp serve --transport streamable-http --host 0.0.0.0 --port 8000 \
  --introspection-endpoint https://issuer.example/oauth2/introspect \
  --introspection-issuer https://issuer.example \
  --introspection-audience https://stel.example/mcp \
  --introspection-client-id stel-mcp \
  --introspection-client-secret-env STEL_MCP_INTROSPECTION_SECRET
```

All five are required, for the same reason the JWT flags are. The secret is
passed by **environment variable name**, never as a flag value: a secret on the
command line is visible in the process list and the shell history. Only the
name is held — the value is read at the moment each request is built, so no
long-lived object carries it into a dump, a debugger, or a crash report, and a
rotated secret takes effect without a restart. The server refuses to start if
the variable is unset. The endpoint must be `https` — the caller's token is
sent to it in the request body, so plaintext hands the credential itself to
anyone on the path.

| check | why it is not optional |
|---|---|
| `active` is JSON `true` | a truthy string is not a live session |
| `aud` matches `--introspection-audience` | **the one this scheme cannot skip.** `active` means the token is live *at the issuer*, not that it was minted for you; without this, a token a caller legitimately holds for another service is valid here |
| `iss` matches, when the response carries one | checked but not demanded — unlike a self-contained JWT, this answer came over TLS from the one endpoint you named, authenticated as a client that server registered |
| `exp` in the future, when present | `active` should have covered it; a server saying both is not one to read generously |
| a non-empty `sub` | grants are keyed by subject |

An authorization server that omits `aud` from its introspection response
**cannot be used**, because the confused-deputy check above becomes impossible.
Anything that is not a clean `200` — bad client credentials, a down issuer — is
"cannot vouch for this caller", never "let them in".

**The introspection call is bounded, because it sits on the unauthenticated
path.** Tokens are verified before any tool runs, so the per-principal and
global rate limits above are downstream of this: a caller who has proven
nothing decides how many outbound requests this server makes to your
authorization server. All introspections share one pooled client with a
connection ceiling, at most sixteen are in flight at once, and a caller that
cannot get a slot within two seconds is refused rather than queued — an
unbounded queue would itself be the resource worth attacking. "Too busy to
ask" is the same answer as every other failure here.

**A cache hit is a revocation delay, and that is the trade.** Every request
would otherwise cost a round trip on a path that already has a timeout budget,
so a verified token is reused for up to a minute, capped by its own `exp`. That
is also how long a token revoked at the issuer keeps working here. Failures are
never cached: it would blunt one repeated bad token while doing nothing about
distinct invented ones, and every cache keyed by attacker-supplied input is
memory an unauthenticated caller can grow. Entries are keyed by digest, so the
cache never holds a live credential in plaintext.

The introspection flags are mutually exclusive with both the JWT flags — which
one refused a caller would otherwise be ambiguous — and with
`--trust-proxy-principal-headers`, and are refused on `--transport stdio` for
the same reason the JWT flags are.

### Discovery: letting clients find the authorization server

Either verifier also needs `--public-url`, this deployment's externally
reachable URL:

```bash
stel mcp serve --transport streamable-http \
  --public-url https://stel.example/mcp \
  --jwt-issuer https://issuer.example …
```

It cannot be derived from `--host`/`--port`, which are what the process binds
behind a proxy rather than what a caller reaches. With it, the server publishes
**OAuth 2.0 protected resource metadata** (RFC 9728) at
`/.well-known/oauth-protected-resource/mcp`:

```json
{
  "resource": "https://stel.example/mcp",
  "authorization_servers": ["https://issuer.example"],
  "bearer_methods_supported": ["header"]
}
```

and names that document in the `WWW-Authenticate` challenge it returns to an
unauthenticated caller. A spec-compliant client handed nothing but this
server's URL can then find out who issues tokens for it, instead of every
connecting team being told the issuer out of band.

stel is a **resource server**, not an authorization server: it validates tokens
somebody else issued and does not issue, refresh, or revoke any. The metadata
says exactly that and no more.

## Deploying to the FastMCP Gateway

The [FastMCP Gateway](https://gofastmcp.com/deployment/fastmcp-cloud)
(Prefect's managed MCP hosting, formerly Horizon) deploys a GitHub repository
by importing a server object from it and serving it over streamable HTTP at
`https://<name>.fastmcp.app/mcp`. It does not run `stel mcp serve`, so stel
ships the server as a factory as well, configured from environment variables.

In the repository the gateway deploys, put the stel project and a `server.py`
of one line:

```python
from stel.mcp_server.gateway import create_server
```

Set the gateway's entrypoint to `server.py:create_server`, and list `stel[mcp]`
in the repository's `requirements.txt` or `pyproject.toml`. The gateway
installs it, calls `create_server()` and serves what it returns. To try the
same load locally:

```bash
fastmcp run server.py:create_server --transport http
```

### Settings

Each `stel mcp serve` flag that applies has an environment variable of the same
name: `--jwt-issuer` is `STEL_MCP_JWT_ISSUER`, `--grants-relation` is
`STEL_MCP_GRANTS_RELATION`, and so on. A refusal names the flag; the variable
is its name in capitals with `STEL_MCP_` in front.

| variable | flag | notes |
|---|---|---|
| `STEL_PROJECT_DIR` | `--project-dir` | default: the working directory, which is the deployed repository |
| `STEL_TARGET` | `--target` | |
| `STEL_PROFILES_DIR` | `--profiles-dir` | |
| `STEL_MCP_JWT_ISSUER`, `STEL_MCP_JWT_AUDIENCE`, `STEL_MCP_JWT_JWKS_URI` | `--jwt-*` | |
| `STEL_MCP_INTROSPECTION_ENDPOINT`, `_ISSUER`, `_AUDIENCE`, `_CLIENT_ID`, `_CLIENT_SECRET_ENV` | `--introspection-*` | `_CLIENT_SECRET_ENV` names the variable holding the secret, as the flag does |
| `STEL_MCP_PUBLIC_URL` | `--public-url` | `https://<name>.fastmcp.app/mcp` |
| `STEL_MCP_TRUST_GATEWAY_IDENTITY` | none | see [Identity](#identity) |
| `STEL_MCP_GRANTS_RELATION`, `STEL_MCP_GRANT_TTL_SECONDS` | `--grants-relation`, `--grant-ttl-seconds` | |
| `STEL_MCP_ENFORCE_WAREHOUSE_IDENTITY` | `--enforce-warehouse-identity` | |
| `STEL_MCP_TIMEOUT_SECONDS`, `STEL_MCP_MAX_CONCURRENCY`, `STEL_MCP_MAX_REQUESTS_PER_MINUTE`, `STEL_MCP_MAX_REQUESTS_PER_MINUTE_PER_PRINCIPAL`, `STEL_MCP_MAX_RESPONSE_BYTES`, `STEL_MCP_MAX_SCAN_ROWS`, `STEL_MCP_MAX_GROUP_FANOUT` | the limit flags | unset keeps the flag's default, with the same bounds |

An empty variable counts as unset. A switch takes `true`/`false`, `yes`/`no`,
`on`/`off` or `1`/`0`, and anything else is refused rather than read as off,
because the switches turn enforcement on. Keep the warehouse credential your
profile references in the gateway's environment, never in the repository.

### Identity

The rule is the network rule above: exactly one per-request identity source,
or `create_server()` raises and the gateway reports a failed deploy. The
gateway has two.

**stel's own token verification** (`STEL_MCP_JWT_*` or
`STEL_MCP_INTROSPECTION_*`, with `STEL_MCP_PUBLIC_URL`). stel verifies each
caller's bearer token exactly as `--jwt-*` and `--introspection-*` do, and
publishes the discovery metadata. Turn the gateway's own **Authentication**
off: with it on, the bearer token a client sends is the gateway's, not one
your issuer signed. Not yet confirmed on a live deploy: the gateway probes a
deployed server with unauthenticated `initialize` calls, and in this mode
those are challenged with `401` like any other unauthenticated request.

**The gateway's identity** (`STEL_MCP_TRUST_GATEWAY_IDENTITY=true`, with
`STEL_MCP_GRANTS_RELATION` required). Leave the gateway's Authentication on: it
admits members of your organization and sets `horizon-user-email` on what it
forwards, and stel takes that as the subject. [Grants](#operator-owned-grants)
are keyed by that email address, so nothing the request carries decides what it
reads. This is the **weakest** source, in the same class as
`--trust-proxy-principal-headers`: the header is the gateway's assertion, not
something stel verified, and whether the gateway strips a copy a caller sends
itself has not been verified. A request with no `horizon-user-email`, a blank
one, two of them, or a `horizon-actor-email` naming someone else, is refused as
unauthenticated. The handshake and tool discovery need no identity, so the
gateway's probes pass; every tool call does.

`--trust-proxy-principal-headers` has no gateway counterpart: the gateway
neither sets nor overwrites `X-Stel-*`, so trusting them there would let any
caller name any principal.

The service is warmed when the server starts and closed when it stops, so a
credential or warehouse problem fails the deploy at boot rather than the first
call. The gateway runs servers statelessly, which stel needs nothing for: no
tool keeps per-session state.

## Operator-owned grants

By default a principal's policy values *are* its claims: the tenant and access
groups the caller arrives with decide what the caller may read. Over stdio that
is correct, because the operator sets the environment and is the principal.
Over any transport where the claims come from the caller, it means a forged
`STEL_MCP_ACCESS_GROUPS` — or the header a proxy maps it from — is a policy
change, and a correctly configured proxy is the only thing separating one
tenant from another.

`--grants-relation` moves that decision to a relation you own:

```bash
stel mcp serve --grants-relation stel_grants
```

The relation is a table in the schema the active profile's warehouse names —
the same schema `stel grants` creates and writes it in — so it is named alone,
without a schema. A schema-qualified name such as `ops.context_grants` is
refused at startup: it matches no table in that schema, and would otherwise
deny every governed model.

The relation supplies four string columns:

| Column | Meaning |
| --- | --- |
| `subject_id` | The authenticated subject the grant belongs to. |
| `attribute` | A policy attribute name, such as `tenant_id` or `access_group`. |
| `value` | One value the subject is permitted for that attribute, or an interval. |
| `operator` | `eq` (the default; null means this too) or `between`. |

One row per permitted value; several rows for the same attribute compile to an
`IN` filter.

A returned row's own `tenant_id` and `access_groups` columns bind the same way
they do under header claims, even when the context model does not declare them as
policy attributes: a row with a `tenant_id` is refused unless the subject holds a
`tenant_id` grant for it, and a row with `access_groups` is refused unless the
subject holds an `access_groups` grant sharing a group. The search prefilter
still uses only the declared attributes, so such rows are filtered after
retrieval (ADR-0071).

### Ranges

An ordered policy attribute — a `date`, `timestamp`, or a `string` holding
ISO dates — can be granted as a closed interval instead of a literal, written
`<lower>/<upper>` with `..` for an open end:

```bash
stel grants grant analyst@example.com filing_date --interval 2024-01-01/2025-12-31 --target prod
stel grants grant analyst@example.com filing_date --interval 2024-01-01/.. --target prod
```

Both bounds are inclusive. An unbounded side contributes no filter at all,
rather than a sentinel.

**A subject holds at most one interval per attribute**, and an interval cannot
sit beside a literal on the same attribute. Both are configuration errors
rather than denials. The reason is that search filters are combined with
`AND`: two intervals would narrow to their overlap rather than permit either,
which is the opposite of how two grant rows read. Different attributes are
unaffected.

There is deliberately no one-sided `gte` grant. Two one-sided rows meant as a
window would OR into *everything* — a total over-grant that reads like a
narrowing — so the only range primitive is the closed interval, which cannot
be written that way. [ADR-0011](adr/0011-an-entitlement-interval-is-one-row-and-one-attribute.md)
records that, and what would have to change to support a union.

Bounds are compared as strings, which is correct for ISO dates and timestamps,
so each bound must be an ISO 8601 date (`2024-01-01`) or timestamp
(`2024-01-01T00:00:00Z`); anything else is refused when granted and when served.
A numeric interval would compare lexicographically and is not supported, and an
interval on an `integer`, `float`, `boolean` or `array[string]` attribute is a
configuration error — declare such an entitlement as a discretized attribute
(a `filing_year` column granted with `IN`) instead. With this set, `STEL_MCP_TENANT_ID`, `STEL_MCP_ACCESS_GROUPS`, and
`STEL_MCP_POLICY_CLAIMS` are **not consulted** — only `STEL_MCP_PRINCIPAL_ID`
is, as the subject to look up. That is the point: the caller proves who they
are, and you decide what that subject may read.

A subject with no grant for a required attribute is refused rather than given
an unfiltered read, and rows returned by search are rechecked against the same
grants, so a retrieval store that ignored a filter still cannot leak a row.

A grants relation that is malformed — a null, blank, or missing column — fails
as a configuration error rather than as a denial, so schema drift does not
present as "this subject has no grants". So does a relation that does not
exist at all, such as a typo in `--grants-relation` or a server started before
anything was granted: the error names the relation and how to create it.
Public models do not read grants, so they stay available — unless
`--enforce-warehouse-identity` is set, where every read looks up the caller's
identity in the relation, and a missing relation refuses public reads too.

Policy attributes declared as `array[string]` — including the `access_groups`
shape in the agent-context contract — are filtered by set overlap: the row's
groups must share at least one element with the caller's grants. One grant row
per group, exactly as for scalar attributes.

Grants are cached per subject for `--grant-ttl-seconds` (default 60). That TTL
is the ceiling on how long a revoked grant keeps working — restart the server
if a revocation must take effect immediately.

### Administering the relation

`stel grants` creates the relation on first use and writes it, so production
access control is not administered by hand-written SQL:

```bash
stel grants list --target prod
stel grants show analyst@example.com --target prod
stel grants grant analyst@example.com tenant_id acme --target prod
stel grants revoke analyst@example.com tenant_id acme --target prod
```

`grant` is idempotent — re-granting what a subject already holds writes
nothing rather than adding a duplicate row. `revoke` with no value removes
every value of that attribute, and reports how many rows matched: zero usually
means a typo in the subject, which otherwise looks exactly like success.

The reserved `warehouse_identity` attribute has its own commands, because it
names the principal a read *connects as* rather than a value to filter rows
by. `set` replaces rather than appends, since a subject holding two identities
is a configuration error the server refuses:

```bash
stel grants identity set analyst@example.com reader@project.iam.gserviceaccount.com --target prod
stel grants identity clear analyst@example.com --target prod
```

Clearing an identity **denies** that subject's governed reads under
`--enforce-warehouse-identity`. It does not fall back to the operator's
credentials.

Every mutating command requires an explicit `--target`. Writing an
authorization row into the wrong warehouse grants access in a place nobody is
looking, so it is refused rather than defaulted — the same rule
`stel serving recover` follows. Reads do not require one. Every command prints
the target, warehouse and relation it resolved, so a `--relation` that does
not match the server's `--grants-relation` is visible rather than silent.

Revocation is a hard delete: the row is gone, which keeps the request-path
read a plain equality scan.

### The audit log

Because revoke is a hard delete, the grants relation holds only the present
tense. Every change that actually changed something is recorded in an
append-only log beside it, named off the grants relation — `stel_grants`
becomes `stel_grants_audit`:

```bash
stel grants history --target prod
stel grants history --subject analyst@example.com --limit 20 --target prod
```

Each entry carries the action, subject, attribute, value, how many rows it
affected, the target, and an actor.

There is no flag to turn this off, and unlike the run log and the MCP query
log it is **not** best-effort. A switch that turns the record off is a switch
that makes the record untrustworthy, and an audit trail that silently drops
rows has holes exactly where the warehouse was struggling while still reading
as complete. So a change that cannot be recorded raises — and because the log
is written after the statement, the error says the change *was* applied and
the two are now out of step. Reconcile them before trusting the history.

Changes that changed nothing are not recorded: re-granting what a subject
already holds, revoking something that matched no rows, clearing an identity
that was not set. `identity set` is always recorded, because it rewrites the
row every time.

The actor is `STEL_GRANTS_ACTOR` when set, otherwise the OS user. It is
**advisory** — anyone who can run `stel grants` can set that variable, exactly
as they can write the relation. It exists so a provisioning job can name
itself rather than logging its runner's OS user. It distinguishes actors; it
does not authenticate them.

Two limits worth stating plainly. stel is still the enforcement point: grants
make policy central and auditable, but they do not make the warehouse refuse a
query stel should not have issued — that is what a warehouse identity is for,
below, and it composes with this rather than replacing it. And the grants
relation is as trustworthy as its write path; treat it as production access
control, not as a model that anything downstream may edit.

### Warehouse identity

Grants protect against a *malicious caller*. They do not protect against a
*bug in stel*: one process holds one set of warehouse credentials for every
caller, so a policy filter that is dropped, mis-compiled, or skipped by a code
path that forgot to apply one is answered by the warehouse anyway. The blast
radius of a single bug in the filter path is every caller's data.

A **warehouse identity** closes that. It is a reserved grant naming the
warehouse principal a subject's governed reads execute as:

| `subject_id` | `attribute` | `value` |
| --- | --- | --- |
| `alice@example.com` | `tenant_id` | `acme` |
| `alice@example.com` | `warehouse_identity` | `stel-acme@project.iam.gserviceaccount.com` |

The value names *who to connect as*, never how to authenticate, so it carries
no secret and is safe in logs and diagnostics. It cannot also be used as a
policy attribute — a context model declaring one by that name is refused,
because one grant with two meanings is how an operator revokes a row filter
while believing they revoked a connection identity.

Turn it on with `--enforce-warehouse-identity`, which requires
`--grants-relation` because the identity *is* a grant:

```bash
stel mcp serve --transport streamable-http --trust-proxy-principal-headers   --grants-relation stel_grants --enforce-warehouse-identity
```

The flag is off by default. Left off, the grants above still govern what each
caller may read; every read simply executes on the operator's connection.

Only context reads take an identity. stel's own tables — the serving ledger
and query lease, the grants relation itself, the MCP query log — always connect
as the operator. That ordering is not a preference: reading grants is what
*resolves* a caller's identity, so it necessarily happens first.

A **public** context model is the one place an identity is not required. It
declares no policy attributes and no tenancy boundary, so there is nothing for
a narrower principal to enforce, and a caller with no `warehouse_identity`
grant reads it on the operator's connection exactly as before. A caller who
*has* one still uses it there, so a model marked public in error does not also
lose the warehouse-side limit.

Three refusals, none of which fall back to the operator's credentials:

- **A subject with no `warehouse_identity` grant is denied** any *governed*
  model, indistinguishably from having no grants at all. A missing row must
  never read as "unprotected". Public models stay listed and readable, so a
  missing grant narrows the catalog rather than emptying it.
- **A subject with two is a configuration error**, not a denial. A subject may
  legitimately hold several `tenant_id` grants; it cannot legitimately execute
  as two principals, and reporting that as "denied" would leave you with an
  empty catalog and no reason for it.
- **A warehouse that cannot execute reads as a named principal refuses at
  startup.** Not at the first request, and never by quietly serving on the
  operator's credentials.

**BigQuery implements the capability with no new secret (#568).** A caller
identity becomes the `impersonate_service_account` the profile could already
set — `warehouse_identity`'s value is a service-account email, wrapped onto
the operator's own credentials exactly as a profile-configured impersonation
target is. Nothing new is stored, resolved, or revealed. A profile that
already sets `impersonate_service_account` cannot also serve caller identities:
the two would compose into an implicit delegation chain the operator never
stated, so that combination refuses at startup rather than chaining silently.

MotherDuck cannot yet: its token is a `CredentialReference` — an
environment-variable name — and N callers is not N environment variables.
That is the open design question in #569. Local (file-backed) DuckDB is out of
scope entirely; it never holds a connection across requests to begin with.
`docs/adr/0010-warehouse-identity-is-a-granted-attribute.md` records why the
identity is a granted attribute rather than a tenant, and why adapters differ
in kind rather than degree here.

Queries are logged with the tenant the policy actually filtered to, not the
tenant the caller claimed, so the audit trail stays meaningful when those
differ.

## Generic client configuration

Most stdio MCP clients accept a configuration shaped like this. Replace the
project path and add the extras required by its active profile:

```json
{
  "mcpServers": {
    "stel-context": {
      "command": "uv",
      "args": [
        "run",
        "--with",
        "stel[mcp,lancedb]",
        "stel",
        "--project-dir",
        "C:/path/to/document-project",
        "mcp",
        "serve"
      ],
      "env": {
        "STEL_MCP_PRINCIPAL_ID": "local-analyst",
        "STEL_MCP_TENANT_ID": "economic-research",
        "STEL_MCP_ACCESS_GROUPS": "analysts,reviewers",
        "STEL_MCP_POLICY_CLAIMS": "{\"classification\":[\"internal\"]}"
      }
    },
    "dbt": {
      "command": "uvx",
      "args": ["dbt-mcp"]
    }
  }
}
```

Configure dbt MCP credentials and toolsets separately using the
[dbt Labs setup guide](https://docs.getdbt.com/docs/dbt-ai/about-mcp). A client
can then combine dbt metrics with stel citations without either server
assuming ownership of the other's domain.

For a source checkout, replace the `--with stel[...]` portion with
`--project C:/path/to/<checkout>/stel`.

### BigQuery with gcloud user credentials

With `method: oauth` (gcloud Application Default Credentials), stel loads the
ADC file directly and never shells out to `gcloud`, because a `gcloud` child
process would inherit the MCP stdio pipes and can hang the server on Windows.
Run `gcloud auth application-default login` once so the ADC file exists. stel
keeps the scopes granted to gcloud user ADC rather than replacing them with
the profile's dbt-compatible default list; credential types that require
scoping still receive the configured `scopes`. If your environment resolves
credentials another way, setting
`GOOGLE_APPLICATION_CREDENTIALS` to the ADC file path in the server's `env`
block forces the no-subprocess path explicitly:

```json
"env": {
  "GOOGLE_APPLICATION_CREDENTIALS": "C:/Users/<user>/AppData/Roaming/gcloud/application_default_credentials.json"
}
```

The server also opens the warehouse once at startup, so a broken credential
setup fails at boot with a real error instead of surfacing as per-call
`timeout` errors mid-session.

## A personal project beside a group server

Working notes, drafts and half-formed analysis do not belong in a group's
governed index, and you may still want an agent to search them next to it.
That works today with no new feature: run a second stel project of your own on
a local DuckDB file, serve it over stdio, and attach it to the same MCP client
as the group's server. The client then holds two stel servers. Nothing merges
them; [the limits](#what-this-does-not-do) below say what that costs.

**1. Build a personal project.** Any project with a search index over
`agent_context/v1` relations will do (see [Prepare a
project](#prepare-a-project)). The demo template is the shortest way to one
that needs no credentials:

```bash
stel init notes --template demo
```

Put your notes in `notes/data/docs/`, replacing the demo's documents or beside
them. That source reads markdown, and each file needs the frontmatter the
template's `raw_docs` model declares, with `kind` one of `postmortem`,
`runbook` or `release_note` until you edit its `accepted_values` test:

```markdown
---
title: "Draft: pool sizing idea"
kind: runbook
team: me
published_at: "2026-12-01"
---

Half-formed: the connection pool exhausted alerts might be a retry storm
from the zebra batch job. Not ready to share.
```

Quote `published_at`. An unquoted date is read as a date rather than a string,
and the run fails on it. Then build:

```bash
stel --project-dir notes build
```

Everything lands in `notes/target/warehouse.duckdb`, on your disk.

**2. Attach both servers to your client.** Yours runs as a child process of
the client, over stdio, as you. The group's is a URL its operator gives you,
served as [Serving over a network](#serving-over-a-network) describes:

```json
{
  "mcpServers": {
    "notes": {
      "command": "stel",
      "args": ["--project-dir", "/path/to/notes", "mcp", "serve"],
      "env": {"STEL_MCP_PRINCIPAL_ID": "me"}
    },
    "group": {
      "type": "http",
      "url": "https://stel.example/mcp"
    }
  }
}
```

How your client signs in to the group server is between it and that server:
with [token verification](#verifying-tokens-instead-of-trusting-a-proxy) and
[discovery](#discovery-letting-clients-find-the-authorization-server) a
spec-compliant client finds the authorization server from the URL alone. You
hold no warehouse credential for the group, and need none.

**3. Ask.** Both servers offer the same five tools, which the client keeps
apart by the names you gave them. `list_context_models` on each says what it
holds; `search_context` on each returns that server's hits.

### Trying it on one machine

A second demo project can stand in for the group:

```bash
stel init group --template demo
stel --project-dir group build
stel --project-dir group mcp serve --transport streamable-http --host 127.0.0.1 --port 8000 --trust-proxy-principal-headers
```

Nothing authenticating sits in front of this stand-in, so the client states
its own identity in the header a proxy would set. That is acceptable on
loopback for a trial and is not authentication anywhere else:

```json
{
  "mcpServers": {
    "group": {
      "type": "http",
      "url": "http://127.0.0.1:8000/mcp",
      "headers": {"X-Stel-Principal-Id": "me@example.com"}
    }
  }
}
```

Ask both for `connection pool exhausted`. The `notes` server ranks the draft
above first; the `group` server has never seen it. A test runs every `stel`
command in this section and both configurations.

### What this does not do

- **Two result lists, never one.** Each server ranks its own documents. Nothing
  interleaves the lists, removes a document both hold, or makes a score from
  one comparable with a score from the other. Reading them together is the
  agent's work.
- **The client chooses the server.** stel routes nothing. An agent that asks
  only the group server has not searched your notes, and its answer will not
  say so. Name the servers plainly and tell the agent what each one holds.
- **A question sent to the group server is recorded there** when its operator
  has turned on the [query log](reference.md#append-only-logs): one row per
  call with your principal, your client's name, the tool, a fingerprint of the
  query, and the ids of the chunks returned. The fingerprint is the same for
  the same question, so repeats are visible. The query text is stored only if
  the operator also set `capture_query_text`. Your own project writes no query
  log unless you turn one on.
- **Your documents stay local; what the agent writes does not.** The stdio
  server opens no network listener and sends nothing to the group server. The
  client, though, holds both, and an agent that pastes a passage from your
  notes into a query for the group server has sent that passage to the group.
- **Close the client before you rebuild, with this template.** The demo keeps
  its search index inside the warehouse file. Once the stdio server has
  answered a search it holds that file, and a `stel run` or `stel build` in
  another terminal is refused (`code=duckdb_warehouse_locked`) until the client
  disconnects. A project whose index is a LanceDB store, such as
  `examples/agent_context_from_builtin_pipeline/`, can be rebuilt while it is
  being served.

One search over both, with each hit labelled personal or group, is not built.
It is tracked under the personal-context theme (ALE-1142); this recipe is its
first step (issue #986, ALE-1144). `stel init --template personal` scaffolds a
project made for a notes folder; see [Or start a personal context
store](reference.md#or-start-a-personal-context-store).

## Protocol and SDK compatibility

The server is a [FastMCP](https://gofastmcp.com) server (`fastmcp` 4.x, as
`fastmcp-slim[server]`) on the official MCP Python SDK, version 2: `stel[mcp]`
requires `mcp>=2.3,<3`, and SDK 1.x is no longer supported by this extra. It
answers every protocol revision the SDK serves, from `2024-11-05` through
`2026-07-28`, on stdio, `streamable-http` and `sse`. The newest revision has no
`initialize` handshake: the client states who it is in each request, and a
client that states nothing is logged with no client name or version rather than
a placeholder. The five tools and their `mcp_context/v2` responses are the same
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
  The [FastMCP Gateway entrypoint](#deploying-to-the-fastmcp-gateway) is served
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
the walk, so a hidden first-hop edge cannot reveal a visible second-hop one. A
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

## Lean and full results

`search_context` takes `detail`, `lean` (the default) or `full`. A lean result
carries the passage and what an agent needs to cite and label it: `rank`,
`score`, the document, version, context and chunk ids, `snippet`,
`source_version`, `entities`, `citation`, `attributes` and `matched_terms`.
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
