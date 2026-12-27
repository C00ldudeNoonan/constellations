# ADR-0093: A session is shared as one findings file the person owns, and its sources are the whole session's

- **Status:** proposed
- **Date:** 2026-12-24
- **Prompted by:** ALE-1163 (theme ALE-1142); builds on
  [ADR-0083](0083-a-share-needs-the-persons-consent-and-the-orgs-permission-checked-on-each-side.md)
  and
  [ADR-0087](0087-a-share-lands-through-a-group-side-command-not-an-mcp-write-tool.md);
  uses ADR-0094 and ADR-0095, and was read again against
  [ADR-0097](0097-tokens-and-edits-move-every-transcript-document-to-v1-7.md)
  on 2026-12-27

## Context

`stel share` proposes a note. ADR-0087 has sessions use the same file, hold and
landing row, and leaves three things to ALE-1163: where findings come from, how
one session's findings become rows, and how the audience check learns what the
session read.

Five facts about the code as built bear on them:

**The evaluator is ready and fails closed.** `evaluate_share` takes a session's
sources as a set, or as None for "not recorded", and refuses None
(`sources_not_recorded`). Nothing builds that set yet. A caller that passed the
ids it happened to find would turn a gap into a clean answer.

**A transcript says when its list of ids is incomplete.** Each `context_calls`
and `context_reads` entry has an `ids_status`, and only `complete` means that no
other id was involved. Documents older than `transcript/v1.2` have null there.

**A session does not say that it started subagents.** A Claude Code subagent
lands as its own document, tied to its session by `session_group_id`, but only
with `--include-subagents` (ADR-0094). Without it, nothing shows that reads are
missing, and the subagent's answer still reaches the main session. Codex
threads land separately and share a `session_group_id`, which does not say how
many threads there are. Every document is now written as `transcript/v1.7`
(ADR-0097), and v1.7 does not record either.

**A continued session repeats the first one's exchanges.** Claude Code can
continue a session under a new id, and the new transcript then opens with a
copy of the first one's records. Each lands under its own id, and the copied
exchanges stay in both documents (constellations#1100). The subagents are
copied too, but a copy is skipped: a subagent lands once, under the id of the
session it ran in (ADR-0094, decision 6).

**Credentials are already refused.** `screen_share` checks every share on both
sides (ADR-0095). Transcripts are where people paste credentials.

## Decision

### Findings are a file the person owns

Findings are shared from a Markdown file: one title, then one `##` section per
finding. Each section starts by naming the exchanges it rests on, by ordinal:

```markdown
# Why the nightly build stalled

## The lock is held for the whole run, not per model
Exchanges: 4, 7

What we saw, what fixed it, and what we ruled out.
```

`stel share` refuses a section that names no exchange, or one the landed
transcript does not have. It checks that the reference exists, not that the
claim is true.

**`stel share` makes no model call.** Drafting is separate: an ordinary `llm:`
model in the personal project can write a first draft from the landed
transcript, and the personal template ships one. The person edits the draft, or
writes the file by hand and uses no model. What the dry run shows is that file
after redaction, so nothing is generated between consent and sending.

### One session, one row

All of a session's findings travel in one submission and land as one row, with
`kind: findings`. `origin_id` is the session's id and `origin_locator` is null.
The exchange references stay in the text, where the group's heading-aware
chunking keeps each with its finding.

Sharing again replaces the row, by ADR-0087's rules. A finding the person has
removed is then gone from the next build.

A full transcript is the same path with `kind: transcript` and its own row.
Choosing findings is not consent to it. Withdrawing a session covers every kind
that was sent.

### Sources are the whole session's

Every finding carries every group source the session used. The set is the union,
over all exchanges, of the ids in `context_calls` and `context_reads`:

- An id labelled `personal` is left out.
- An id labelled `group` or `unknown` goes in. An unknown one that the group
  cannot resolve is refused there, as `source_unresolved`.

The set is None, and the share is refused, when any of these holds:

- An exchange has no recorded reads, because the transcript is too old.
- Any `ids_status` is not `complete`.
- The session started a subagent, or belongs to a Codex group, and the reads of
  every thread involved are not on record. Where they are, they join the union.

The session's own document has to record which subagents it started, before
sessions can be shared. That covers a subagent started in an exchange the
session copied from an earlier one. Such a subagent's document carries the first
session's id, so the record has to say which document to look for, and a count
is not enough. Guessing from `tools_used` would miss a tool the harness renamed.
A session whose subagents were not landed is refused; the message says to run
`stel transcripts sync --include-subagents`.

That record is a new field, so it needs a version after `transcript/v1.7`. A
document written before it cannot say whether it started a subagent. That is a
gap like any other, and the session is refused until `sync` has written its
document again.

**There is no override for a gap in the sources.** Someone who knows better can
write a note and share it as a document. That path tells the reviewer that
nothing checked its sources.

The set is computed again when the share is sent. It is part of the content
hash, so a session that has read more since the dry run needs a new one.

### Credentials

ADR-0095 applies unchanged: a share that looks like it holds a credential is
refused on both sides, and only a false positive can be cleared, by hash.

### The file and the command

A session share is a new version, `share_submission/v3`, with `kind` as
`findings` or `transcript`, the session's id and its `session_group_id`, so an
org `deny` on a session holds on arrival. It carries `not_a_credential`, as v2
does. Notes stay v1 or v2. A new version is ADR-0095's precedent: a released
`stel intake` then says it cannot read the file, and does not report a valid one
as malformed. The content hash of a session share covers its kind and both ids.
A document's hash does not change.

Sharing a session is a CLI step, never an MCP tool, as ADR-0087 decided.

## Alternatives considered

### One row per finding

ADR-0087 leaves room for it, with `origin_locator` in the key. Each finding
could then have its own audience and be withdrawn alone. It loses on identity: a
finding has no stable id. Reword, split or draft it again, and the old row stays
beside the new one with nothing to say it was replaced. Exchange ordinals do not
help, since several findings can rest on one exchange. If separate audiences
turn out to matter, a person can move a finding into a note.

### Have `stel share` generate the findings

One command and no file to manage. The text would differ on each run, so either
the dry run shows something that is not sent, or a cached generation becomes
something the person has to manage anyway. It would also put a paid call, and a
second disclosure to a model provider, inside a command about consent.

### Let the agent write and submit the findings

It knows the session best. It may well write the file. Submitting stays with the
person, for ADR-0087's reason: an agent that has read a hostile document should
not be able to publish.

### Only the sources of the exchanges a finding cites

Narrower, and fewer refusals. What an agent read in exchange 2 is still in its
context at exchange 9, and nothing records whether it was used. A finding could
rest on restricted text and cite only the exchange that repeated it.

### Refuse only when a gap is known to involve the group

A search that failed to parse was probably harmless. "Probably" is what
`ids_status` exists to rule out.

### An override for the person or the reviewer

Useful on the day it is needed. The person cannot know what a subagent read, and
the reviewer sees the finding and not the gap. The document path already exists
and is labelled honestly.

## Consequences

- **Some sessions will be refused at first.** An unlanded subagent, an
  unreadable result or a document written before the subagent record exists is
  enough. How many is not measured. Subagents are common: ADR-0094 counted 1,936
  on one machine.
- **No session landed today can be shared until it is converted again.** The
  next `sync` after the new version rewrites every session still on disk, as
  ADR-0097's did, and incremental models process those documents again. A
  session whose transcript is gone keeps its old document and is never
  shareable as a session.
- **A continued session carries the first one's sources.** The copied exchanges
  are in its document, so their reads are in its union. It can also be refused
  for a subagent the first session started, when that session's files are gone
  and only the copy is left, because a copy does not land.
- **Sharing sessions pushes people to land subagents**, which adds those
  documents to every corpus that reads the same directory. ADR-0094 describes
  how to keep them apart.
- **One restricted read narrows everything.** A session that touched one
  narrow-audience record can share its findings only with that audience.
- **The check can be laundered through the personal store.** A personal
  transcript may quote group text. A later session that finds it there reads a
  `personal` id, which is not a source. The dry run and the review are the only
  checks on that.
- **Findings are the person's words.** Editing can make them wrong, and the
  exchange references do not catch it.
- **A session id reaches the group.** It is a random id that names no file, and
  it lets shares of one session be linked.
- **The drafting model's provider sees the transcript.** The template says so
  beside the model. A local provider avoids it.
- **`stel intake` caps a share at 1,000 sources.** A long research session may
  exceed that, and is refused.
- **Transcripts can exceed 256 KiB**, and are refused, not cut.

## Evidence

Read against `master` at 2af342c on 2026-12-27:

- `sharing/evaluate.py`: `_source_refusals` returns `sources_not_recorded` for a
  session with None. `ShareFacts.sources` says an id of unknown scope belongs in
  the set.
- `sharing/submission.py`: `kind` is `Literal["document"]`, in v1 and v2, and the
  content hash covers `source_context_ids`.
- `transcripts/contract.py`: `IdsStatus`, and the comments on `context_reads`,
  `session_group_id` and `parent_session_id`. `TRANSCRIPT_SCHEMA_VERSION` is
  `transcript/v1.7`, and no field of a document or an exchange names a subagent
  or a thread that it started.
- ADR-0094's Consequences: "A session's own document still does not say that it
  started subagents, or how many. Session sharing needs that and has to add it."
  ADR-0097 superseded only its decision 5, and added nothing for this.
- constellations#1100 (merged 2026-12-25): a continued Claude Code session can
  open with a copy of the first one's records. It lands under its own file's id,
  and the copied exchanges stay in both documents.
- `transcripts/claude_code.py`: `is_copied_subagent`, and `sync` reports such a
  file as `copied` and does not land it.

Not verified: how many real sessions this refuses, and any of it running. No
session-sharing code exists yet.
