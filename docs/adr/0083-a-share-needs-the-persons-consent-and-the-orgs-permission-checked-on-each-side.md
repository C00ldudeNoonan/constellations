# ADR-0083: A share needs the person's consent and the org's permission, each checked on its own side

- **Status:** accepted; amended by [ADR-0087](0087-a-share-lands-through-a-group-side-command-not-an-mcp-write-tool.md)
- **Date:** 2026-12-22
- **Prompted by:** ALE-1159 (theme ALE-1142); builds on ADR-0006, ADR-0010,
  ADR-0071 and ADR-0082

## Context

ADR-0082 lets a personal stel server read the group's context. Nothing decides
what may go the other way: which of a person's agent sessions reach the group,
who agreed to it, and what happens when they change their mind.

The owner decided the following on 2026-12-22, and this record does not reopen
it. There are two policy layers, the person's and the org's, and both apply in
both directions. Rules act on sessions, topics and workflows, with sessions
first. A share sends distilled findings unless the person separately chooses
the full transcript. A person can revoke any share, including one the org
required, and the person and the admin are both told. An org may require
sharing, as a reluctant exception.

Five facts about the code as built shape the rest:

**The group cannot see what happens on a person's machine.** A personal server
is a client the person controls. Whatever it says about its own policy checks
is a claim, not evidence.

**Reads are already governed by grants.** The group looks up a caller's groups
and tenants by subject and never accepts them from the request (`grants.py`).
A caller's repo or workflow would be exactly such a claim.

**A policy reference is not an access rule.** `is_publishable_context` accepts
a non-public row whose only policy attribute is `policy_ref`. The row recheck
in ADR-0071 binds `tenant_id` and `access_groups`, and has nothing to hold such
a row to.

**A transcript does not say which repo or workflow it came from.**
`transcript/v1.1` carries `project_path` (a local directory) and `git_branch`.
It has no repository identity and no workflow field.

**A transcript records some of the group context it used.** `context_calls`
keeps the ids that `search_context` returned. It does not record `get_document`
calls, and does not say which scope an id came from.

The last two were true when this was drafted and have since been fixed:
`transcript/v1.2` records `get_document` calls and the scope of each id
(ALE-1168), and `transcript/v1.3` records the repository and workflows
(ALE-1169). An older transcript has null there, meaning not recorded.

## Decision

### Two keys

A share leaves a personal store only when both hold:

1. **The person consents**, by sharing that session or by a rule of their own.
2. **The org permits it**, by an org rule that allows it.

Neither side has an implicit allow. With no org policy the group accepts
nothing. With no personal rule and no explicit share, nothing is offered.

Each side enforces its own key. The personal server evaluates both policies
before anything is sent, so a refused share never leaves the machine. The group
evaluates the org policy again on arrival, against the submission itself, and
does not trust the personal server's verdict. The person's rules are enforced
only on the person's machine, and the documentation says so.

### Direction

- **Out (session to group):** the rules in this record.
- **In (group to session), org side:** grants, unchanged. An org limits what a
  person's sessions can read by what it grants that person. There is no second
  read policy, and no org read rule by repo or workflow.
- **In, person side:** the personal server applies the person's own `in` rules
  to the group's hits before returning them. This is a preference, not a
  security boundary. A search with a withheld hit says how many were withheld.

### Rules

One strict, versioned YAML document per layer, `sharing_policy/v1`:

```yaml
version: sharing_policy/v1
rules:
  - id: release-notes
    direction: out                  # out | in
    match:
      repo: [github.com/acme/platform]
      workflow: [release]
    action: allow                   # allow | hold | deny | require
    content: findings               # findings (default) | transcript
    access_groups: [platform]       # org layer: widest audience allowed
    redact: [EMAIL_ADDRESS, PERSON]
    notify: [person, admin]
```

- `match` takes `session`, `repo`, `workflow` and `topic`. Fields combine with
  AND, values within a field with OR. A rule with no `match` applies to every
  session, except that `require` must name a repo or workflow.
- Unknown keys are errors. So is a matcher the installed version does not
  implement: it is refused at load, never ignored, because an ignored `deny`
  is a leak.
- A session missing the field a rule matches on is **unknown**, not a
  non-match. An unknown `deny` or `hold` applies; an unknown `allow` or
  `require` does not.
- `redact` adds entity types. It cannot remove the baseline redaction, which
  always runs.

Rules have no order. Every matching rule counts, and the strictest wins:
`deny`, then `hold`, then `allow`. That includes a person's own rules: sharing
a session by hand does not get past their own `deny`. Redactions and notices
from all matching rules are combined. The outcome does not depend on where a
rule sits in a file.

There is one exception. When an org `require` matches, the person's standing
`deny` rules are set aside before the ranking, and the `require` then counts as
an `allow` from both sides. So an org `deny` still refuses the share, and a
`hold` from either side still holds it.

### Required sharing

`require` is org-only and off unless an admin writes a rule for named repos or
workflows. It changes the default for a matching session from private to
shared. It does not compel anyone.

- The personal server shows the rule before that session is captured for
  sharing. If it was not shown, the rule does not apply to that session.
- It covers findings only, never a transcript.
- It stands in for the person's consent and sets aside their standing `deny`
  rules, the one exception to strictest-wins above. It does not override an org
  `deny`, any `hold`, or redaction.
- The person can still withdraw that session during the hold or revoke it
  later. The admin is told; no approval is needed.

The group can report that an expected share did not arrive. It cannot make one
arrive, and stel does not pretend otherwise.

### Hooks

A rule's effects come from the closed list above: hold, redact, notify. A
policy cannot name a command, script or URL to run.

### The path of a share

1. **Distil** the session on the personal side, if findings are being shared.
2. **Redact** the result.
3. **Evaluate** both policies over the redacted result.
4. **Dry run.** Show the exact content, its audience, and the rule ids that
   decided it. Nothing is sent. This is the default; sending is explicit.
5. **Hold.** Every share waits 24 hours, then sends. One matched by a `hold`
   rule waits until the person releases it. Withdrawing here means nothing was
   shared.
6. **Evaluate again** with the policies current at that moment, then send. The
   content hash must equal the one shown in the dry run, or the send is
   refused.
7. **Arrive.** The group checks the org policy, redacts again, and lands the
   record through the path ALE-1147 decides. The group's own build renders it
   (ADR-0006). A share never writes to the group's index.

### Audience

A landed share is never public and always carries at least one `access_groups`
value. `policy_ref` and `policy_version` record why it was accepted; they are
never its only policy attribute.

The group sets the owner from the sender's verified identity and sets
`authorization_resolved` itself. Both are ignored if a submission supplies
them. An audience wider than the org rule allows is refused, not trimmed.

A share must not widen access to context the session read. For each group
context id the session recorded, the share's `access_groups` must be a subset
of that record's, unless that record is public. A row matches a reader who
holds *any* of its groups, so this is what guarantees that every reader of the
share could also read the source. If no group satisfies every source, or an id
no longer resolves, the share is refused with that reason.

### Where policies live

- **Person:** `sharing.yml` in the personal project.
- **Org:** `sharing.yml` in the group's project, changed by review like any
  other file there. The admin is whoever can merge it.

The group server serves the org policy it was started with through a new
read-only MCP tool. It is additive; an older server without it is treated as
having no org policy. `policy_version` is the hash of the canonical document
and `policy_ref` is `<layer>:<rule id>`.

The personal server caches the last org policy for at most 24 hours. With no
fresh copy it still answers searches and dry runs, marks the org verdict
unknown, and sends nothing.

### When something is wrong

A missing, invalid, stale or unreadable policy on either side shares nothing
and names the reason. An evaluation error is a refusal.

### When policy changes

- **Loosening** never shares a past session. Someone has to share it.
- **Tightening the org policy** applies to what has already landed. Each group
  build evaluates landed shares against the current policy and leaves refused
  ones out of the serving index. The landed rows stay, and the build reports
  them, so an admin can purge them or restore the rule.
- **Tightening a personal policy** changes nothing already shared. The dry run
  lists shares the new rules would refuse and offers to revoke them.

Revoke itself (deletion, tombstones, notices) is ALE-1165.

### Where it lives

- `src/stel/config/sharing.py`: the schema and loader.
- `src/stel/sharing/evaluate.py`: one pure function from facts and two policies
  to a verdict with its rule ids. The dry run, the send and the group's arrival
  check all call it, so they cannot drift.
- `runner.py`, the adapters and the retrieval stores do not learn about
  sharing policy.

### What ships first

Session sharing, with `session` as the only matcher. The transcript now records
what `repo` and `workflow` match on (ALE-1169), but those matchers come with
ALE-1166. `topic` needs a classifier with a measured miss rate (ALE-1166). Until
each matcher exists, a policy that uses it is refused at load.

`require` is not in the first release. It must name a repo or workflow, so no
valid `require` rule can be written before those matchers exist.

Sharing also waited on two transcript fixes, both merged: `get_document` calls
and the scope of each id, which the audience rule needs (ALE-1168), and shell
output no longer surviving conversion (ALE-1061).

## Alternatives considered

### Enforce only on the group's side

One place to check and nothing to distribute. It loses because the content has
already left the machine when the answer is no, and because the person's own
rules would have to be handed to the org to be enforced.

### Enforce only on the person's side

Nothing private is ever sent in error. It loses because the client is under the
person's control and may be out of date, so the org would have no rule it could
rely on.

### Let the org's policy decide alone

What most admin consoles do. A person who cannot refuse by default will keep
useful work out of a tool that shares it, and the owner chose a personal layer.

### First matching rule wins

Familiar from firewalls, and shorter to explain. It makes order a security
property: moving a line can open a leak, and a two-file policy has no obvious
order. Strictest-wins gives one answer for any arrangement.

### Treat a missing field as a non-match

The usual reading of a matcher. A `deny` on a repo would then pass every
session whose repo was not recorded, which today is all of them.

### Let hooks run a command or call a URL

The most flexible hook, and the one people will ask for. An org policy is
fetched from a server and evaluated on a person's machine, so a command in it
is remote code execution by design, and a URL is a second route out for the
content. Anything custom belongs in the orchestrator, on the group's side,
after arrival.

### Org read rules by repo or workflow

"Release context only in release sessions" is a reasonable wish. The group
would have to believe the caller about where it is running, which is what
`grants.py` exists to avoid. Grant the subject less instead.

### Make `require` binding, with admin approval to revoke

Closer to the word. It cannot be enforced on a machine the person controls, and
the owner decided a person can always take a share back. A default with a
visible exit is what can actually be delivered.

### Send the transcript and distil it on the group's side

One model and one prompt, run centrally. It sends the whole session to produce
the small part meant to be shared, and the dry run could not show what would
land.

### Inherit the source's audience automatically

Compute the widest legal audience and use it. It never fails, and it picks
readers the person did not choose. The computed set is a limit to check
against, not a default.

### Delete landed shares when the org policy tightens

Cleaner than leaving rows behind. A mistaken edit to one rule would then
destroy other people's contributions. Hiding is reversible; purging is a
separate act.

### Store policy in a warehouse table, like grants

Immediate, and `stel grants` is a precedent. Grants are data about subjects and
change daily. This is a rule set that needs review, blame and revert, and it
has to be readable by personal servers that hold no warehouse credential.

## Consequences

- **An org must write a policy before anyone can share.** The first run of a
  new group refuses every share and says why.
- **Both 24-hour values are starting points, not measurements.** The default
  hold and the policy cache lifetime were picked to leave time to notice a
  mistake without stalling sharing. Revisit them once there is use to measure.
- **Policies move at the speed of the cache.** A tightened org rule can take 24
  hours to reach a personal server. The arrival check closes that gap for new
  shares.
- **Some shares are refused with no fix in the session.** Two sources with no
  group in common leave no legal audience. The person has to drop the finding
  or ask for a grant.
- **The audience rule covers only what the transcript records.** Text pasted
  from elsewhere, or read by a tool other than stel, has no id. The dry run is
  the only check on it.
  A subagent's stel reads are not recorded either, so ALE-1163 has to close that
  gap or treat such a session's sources as unknown.
- **Distilling costs a model call and sends the session to that model's
  provider.** That is a separate disclosure from sharing with the group, and
  the documentation has to say so. A local model avoids it.
- **`require` will be read as stronger than it is.** Its documentation leads
  with what it does not do.
- **Two evaluations can disagree** when the servers run different versions. The
  group's answer stands, and the refusal names its policy version.
- **The transcript contract grows** by repository, workflow, `get_document`
  calls and id scope, additively.

## Evidence

Read against `master` at 798f0ed on 2026-12-22:

- `agent_context.py`: `is_publishable_context` returns true for a resolved,
  non-public row carrying any one of `tenant_id`, `access_groups`,
  `classification` or `policy_ref`.
- `mcp_server/grants.py`: `_contract_columns_permit` rechecks `tenant_id` and
  `access_groups` only when they are non-empty, and accepts a row on any shared
  group.
- `mcp_server/server.py`: five tools, all reads. Sharing adds the first path
  into the group; ALE-1147 decides whether that is a tool.
- `transcripts/contract.py`: `TranscriptDocument` has `project_path` and
  `git_branch`, and no repository or workflow field.
- `transcripts/context_calls.py`: `SEARCH_TOOL = "search_context"`; its comment
  states that `get_document` is not captured. `TranscriptContextCall` has no
  scope field.

The transcript lines above describe that commit. See Context for what has
changed since.

Not verified: any of this running. No code exists for it yet.
