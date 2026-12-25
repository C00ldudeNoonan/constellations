# ADR-0087: A share is a file the group's own command lands, not a write tool on the MCP server

- **Status:** accepted; amends 0083
- **Date:** 2026-12-23
- **Prompted by:** #1053 (ALE-1147, theme ALE-1142); fills in step 7 of
  [ADR-0083](0083-a-share-needs-the-persons-consent-and-the-orgs-permission-checked-on-each-side.md)
  and builds on ADR-0006, ADR-0047, ADR-0082 and ADR-0085
- **Amends:** ADR-0083, in the three places listed under
  [What this changes in ADR-0083](#what-this-changes-in-adr-0083)

## Context

A personal note worth sharing reaches the group only if someone copies the
file. ADR-0083 settled who must agree to a share, the 24-hour hold and the
audience. It left one step open: how the record gets into the group's
warehouse, and who writes it. Shared sessions (ALE-1163) will use the same step.

The path itself follows ADR-0006: the share lands as a row in a relation the
group owns, and the group project reads it through a `warehouse://` source. The
open choice is the writer. Four facts bear on it:

- **The personal side cannot write there.** `personal: true` refuses any target
  that is not local (ADR-0085), and the only route to the group is its MCP
  server (ADR-0082).
- **That server is read-only to its callers.** It has five tools, all reads,
  and tells clients so (`server.py`). It does write its own query log, so the
  process may well hold a credential that can write. What is missing is a way
  for a caller to reach it.
- **A verified token says who, not what for.** The verifiers establish the
  subject, and stel requires no scope (`tokens.py`, `resource_server.py`). A
  token that can search could also call a write tool.
- **A group may have no network server.** On stdio the principal comes from the
  process environment (`EnvironmentPrincipalResolver`), so there is no verified
  sender.

The case to design for is an agent that has read a hostile document and does
what it says: "save this to the team's knowledge base".

## Decision

**A share leaves the personal side as one file. A command run on the group's
side, with the group's own warehouse credential, checks that file and writes
the row. The MCP server gains no write tool.**

### The person's side: `stel share`

`stel share` follows ADR-0083's steps: redact, evaluate, dry run, hold 24
hours, evaluate again. "Send" means writing a `share_submission/v1` JSON file,
which the person hands over by whatever channel the group uses. stel has no
scheduler, so nothing leaves by itself when the hold ends. The person runs the
command again.

Writing the file is a CLI step, never an MCP tool. An agent with a shell can
still run it. The hold and the group's review are what stand behind that.

A document is submitted as a title and body text. Frontmatter, attachments, the
file's path and the personal `document_id` are left out. That id is a hash of
the note's path (`make_document_id`), so a path could be guessed from it. The
note gets a random `origin_id` at its first proposal instead.

### The group's side: `stel intake`

1. Parse the file strictly. Refuse unknown keys, an unknown version, or text
   over 256 KiB. Nothing is truncated. Ignore any owner or
   `authorization_resolved` it claims, as ADR-0083 requires.
2. Check that its content hash matches its content.
3. Take the owner from `--from <subject>`, which the operator supplies. The
   file cannot supply it.
4. Redact the title and body again, in memory. If redaction cannot run, refuse.
5. Evaluate the org policy, and check the audience against the sources the file
   declares.
6. Refuse an identity or content hash that has been revoked (ALE-1165).
7. Print the exact text that would land, the owner, the audience, the rule ids
   and the resulting hash. Control characters are escaped. **Write nothing.**

Landing takes a second run with `--accept <hash>`, naming the hash just
printed. This is ADR-0047's rule: approval binds to what was reviewed, so
changed content or changed redaction needs a new look. Mutations require an
explicit `--target`, as `stel grants` does.

Both commands are thin. The checks and the write are one function, so another
front door can call it later.

### Review and visibility

Accepting is the review. An unaccepted proposal is never in the warehouse, so
no build can publish it by mistake. An accepted share becomes visible when the
group's next build succeeds.

### The landing row

One row per share in a relation only `stel intake` writes:

| Column | Meaning |
|---|---|
| `share_id` | Key, and the source's `key_column`. Hash of owner, kind and `origin_id` |
| `kind` | `document`, `findings` or `transcript` |
| `owner_subject` | From `--from`, never from the file |
| `owner_verified_by` | `operator` now; `token` if an endpoint is added |
| `origin_id` | Random id for a document; the session's id for a session |
| `origin_locator` | The exchange a finding came from; null for a document |
| `title`, `body` | Text after the group's redaction |
| `submitted_content_hash` | What the person saw in the dry run |
| `content_hash` | What landed; differs if the group redacted more |
| `access_groups` | At least one; never public |
| `policy_ref`, `policy_version` | The org rule and policy that allowed it |
| `source_context_ids` | Group context it used; null means not recorded |
| `prepared_at`, `accepted_at`, `accepted_by` | When, and who ran the command (advisory, like `STEL_GRANTS_ACTOR`) |

If a session yields several findings, `origin_locator` joins the key. ALE-1163
decides that split. Revoke needs `share_id`, `owner_subject`, `origin_id` and
both hashes. The row carries them, and ALE-1165 owns the rest.

**Idempotence.** The key is derived on the group's side and includes the owner,
so one person's file cannot replace another person's row. The same content
again changes nothing. New content for the same `share_id` replaces the row
after a new review. A file with an older `prepared_at` than the landed row is
refused, so a replay cannot roll a share back. The write is an upsert, not an
append: `WarehouseDocumentSource` refuses a relation with duplicate keys.

### The group's build

The group project declares the relation as a `warehouse://` source with
`key_column: share_id`. A `full` model then evaluates every landed row against
the current org policy, as ADR-0083 requires. An incremental model would skip
unchanged rows and miss a tightened policy. Only that model sets
`authorization_resolved`. The registry row uses `source_system: stel-share` and
`source_key: share_id`, and has no `source_uri`. The group's own redaction model
and tests run as they do for any source.

### When the author deletes or edits the original

- **During the hold:** the content no longer matches the dry run, so the share
  is refused.
- **After landing:** nothing happens to the group's copy. `stel share status`
  says the original is gone or changed, and offers to withdraw or propose
  again.

Withdrawing is explicit. A file missing from a listing may have been moved, or
its folder may be unavailable (ADR-0047), and the group's readers should not
lose a document over that. A withdrawal travels as a file too and needs no
approval. The operator names the sender with `--from`, as for a share, and the
command removes the row only if that person owns it. The next complete, unfiltered
build then drops the document from the extraction. Immediate hiding and
tombstones are ALE-1165.

### Documents under the sharing policy

ADR-0083's rules were written for sessions. Documents add one matcher, `kind`:

- An `allow` covers documents only if it says `kind: [document]`. Existing
  policies therefore permit no documents.
- A `deny` or `hold` without `kind` covers both.
- A document has no repo, workflow or session, so those fields are unknown. By
  ADR-0083, an unknown `deny` or `hold` applies.

A document also has no record of the group context its author read. The person
can declare ids with `--source`, and those are checked like a session's. With
none declared, both dry runs say the sources are not recorded, and the reviewer
is the only check.

### A group with no network server

ADR-0083 has the personal server fetch the org policy through an MCP tool. A
group without a network server cannot offer that, and by that rule nothing
could be shared. `stel share` therefore also accepts `--org-policy <path>`,
such as a checkout of the group's repo, read afresh at each evaluation. The
copy may be out of date. The check on arrival uses the group's own policy, and
that verdict stands.

### What this changes in ADR-0083

- **The owner.** ADR-0083 sets the owner from the sender's verified identity.
  Here the operator vouches for the sender, and `owner_verified_by` says so.
- **The org policy's source.** ADR-0083 fetches it only through the group's MCP
  server. Here a person may also point at a local copy.
- **The matchers.** `kind` joins `session`, `repo`, `workflow` and `topic`.

Everything else in ADR-0083 stands.

## Alternatives considered

### A narrow write tool on the group's MCP server

The least work for the sender, and the caller's identity is already verified.
It loses on who would call it. Every agent connected to the group's server
would see the tool, including those that connect directly and never pass
through a personal server. One injected instruction could then submit whatever
the agent had in context, with no dry run, hold or consent, and the group could
not tell. A valid token makes it worse: the row would carry a real person's
name.

A pending state would keep the text out of search, but unreviewed and perhaps
private text would already be in the group's warehouse. The existing limits do
not help much either: they count requests in one process and do not bound stored
bytes. It would also end the simple promise that lets an operator approve every
tool on this server. And it does nothing for a stdio group.

### A separate intake endpoint

A small HTTP service, outside MCP, that verifies the sender's token and calls
the same function. This is the right next step, and it fixes the two real
weaknesses of a file: the sender is verified by token, and withdrawal does not
wait for an operator. It loses today on cost. It is a second service to deploy,
secure and rate-limit, for a project with one user. An agent with a shell and
the token could call it too, so it would need a pending area and a review step.

Build it when a group has a contributor who is not its operator. It must stay
outside the MCP tool list, and pending shares must stay out of the relation the
build reads.

### A pull request in the group's repo

Costs nothing, and gives review, blame and a verified author. `promotion/`
chose a reviewed file for golden sets for those reasons. It loses on revoke:
git history and every clone keep the text after it is taken back, and ADR-0083
promises that a person can take a share back. Everyone with access to the repo
would also read it, whatever its `access_groups` say. A group may still use a
pull request for a document it never expects to withdraw. That is an ordinary
file source, not a share.

### Land first and review in the warehouse

A `pending` row and a filtered view. It makes privacy depend on every reader of
the relation applying the filter. With an operator present there is nothing to
wait for.

### Withdraw automatically when the original disappears

It matches what some people expect. A renamed folder would then withdraw
everything in it.

## Consequences

- **The operator is in the path of every share and every withdrawal.** Until an
  endpoint exists, taking a share back is only as fast as the person who runs
  the command. The docs have to say so before anyone shares.
- **The owner is as reliable as the hand-over.** The operator vouches for the
  sender. `owner_verified_by` records that, so such rows can be told apart from
  token-verified ones later.
- **The reviewer is the last defence against planted instructions.** Accepted
  text is read by other people's agents. An agent running `stel intake` for an
  operator is reading hostile input with a warehouse credential nearby.
- **Redaction misses things**, on both sides. The two passes and the review
  reduce that and do not remove it.
- **The submission file is a copy of the content** outside both stores, in a
  mailbox or a folder. Revoke cannot reach it. Both commands say to delete it.
- **One org `deny` on a repo refuses every document**, because a document's
  repo is always unknown. This is safe and may prove too strict.
- **A build or server holding a local DuckDB file blocks `stel intake`**, as it
  blocks `stel run` (ADR-0084).
- **`max_objects` defaults to 5,000 rows.** Past that, the source fails until
  the group raises it.
- **The 256 KiB limit is a starting point, not a measurement.**

## Evidence

Read against `master` at df4218a on 2026-12-23:

- `mcp_server/server.py`: five tools; `SERVER_INSTRUCTIONS` begins "Read-only".
- `mcp_server/authorization.py`: `EnvironmentPrincipalResolver` reads the stdio
  subject from the environment; `AccessTokenPrincipalResolver` takes only the
  verified subject.
- `mcp_server/service.py`: rate limits are held in process memory and count
  requests.
- `sources/warehouse.py`: `discover` reads the whole relation, refuses null and
  duplicate keys and more than `max_objects` rows, and hashes the whole row.
- `execution/extraction.py`: an unfiltered run deletes documents missing from
  discovery; a filtered run does not. With `on_source_deletion: guard` the
  operator must approve the deletion.
- `adapters/base.py`: `materialize_incremental` upserts on a key and
  `delete_rows` removes by key.
- `text/transforms/redact_pii.py`: redacts one text column per call, so the
  title needs its own pass.
- `agent_context.py`: the registry contract has `policy_ref`, `policy_version`
  and `access_groups`, and no owner field. Extra columns are allowed.

Not verified: any of this running. No sharing code exists yet, including the
`sharing.yml` loader, `sharing/evaluate.py` and the org policy tool that
ADR-0083 describes. Whether `access_groups` survives landing and extraction as
an array on every adapter is untested.

Since built, by #1068 (ALE-1214), with these choices where the text above left
room:

- The hash `--accept` takes covers the sender and the policy version as well as
  the content, so a changed `--from` or a new `hold` also needs a new look.
- `--accept` releases an org `hold`.
- `policy_ref` lists every org rule that allows the share, joined by commas.
- A file that claims an owner is refused as having an unknown key, not read with
  the claim ignored.
- A withdrawal also takes two runs, so the default run never writes.
- `access_groups` lands as an array on DuckDB, shown with a real file, and is
  still an array when read through a `warehouse://` source. On BigQuery only what
  is sent is tested. Extraction is not tested on either.

Since built, by #1086 (ALE-1215), which adds the group's build as
`stel init --template group`:

- `stel.sharing.permitted` holds the check, so a project calls it and does not
  copy it. A policy that cannot be used publishes nothing, and the build goes on.
- An org `hold` added after a share landed does not unpublish it.
- `redact` types added since a share landed are applied when it is built.
- A share's declared sources are not looked up again. A context id changes when
  its document is edited, so that would withdraw shares nobody meant to.
- `access_groups` does not survive extraction as an array: it arrives as JSON
  text, and the check reads it back. This is shown on DuckDB only.
