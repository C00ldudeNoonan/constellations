# ADR-0093: A session is shared as one findings file the person owns, and its sources are the whole session's

- **Status:** proposed
- **Date:** 2026-12-24
- **Prompted by:** ALE-1163 (theme ALE-1142); builds on
  [ADR-0083](0083-a-share-needs-the-persons-consent-and-the-orgs-permission-checked-on-each-side.md)
  and
  [ADR-0087](0087-a-share-lands-through-a-group-side-command-not-an-mcp-write-tool.md)

## Context

`stel share` proposes a note. ADR-0087 has sessions use the same file, hold and
landing row, and leaves three things to ALE-1163: where findings come from, how
one session's findings become rows, and how the audience check learns what the
session read.

Four facts about the code as built bear on them:

**The evaluator is ready and fails closed.** `evaluate_share` takes a session's
sources as a set, or as None for "not recorded", and refuses None
(`sources_not_recorded`). Nothing builds that set yet. A caller that passed the
ids it happened to find would turn a gap into a clean answer.

**A transcript says when its list of ids is incomplete.** Each `context_calls`
and `context_reads` entry has an `ids_status`, and only `complete` means that no
other id was involved. Documents older than `transcript/v1.2` have null there.

**Subagents are invisible.** `claude_code.py` drops sidechain records, so a
subagent's reads are not in the document. No field says that one ran.
`tools_used` may name the tool that started it, but that is the harness's own
name for it. The subagent's answer still reaches the main session. Codex threads land separately and
share a `session_group_id`, which does not say how many threads there are.

**Share redaction does not find credentials.** Every one of eight fake
credentials passed `redact_share`'s baseline (Evidence). Transcripts are where
people paste them.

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

The transcript has no field for whether a subagent ran. It has to record that,
with the ids of the subagents, before sessions can be shared. Guessing from
`tools_used` would miss a tool the harness renamed. Until ALE-1237
lands their reads, a Claude Code session that used one is refused.

**There is no override.** Someone who knows better can write a note and share it
as a document. That path tells the reviewer that nothing checked its sources.

The set is computed again when the share is sent. It is part of the content
hash, so a session that has read more since the dry run needs a new one.

### A credential refuses the share

Text containing a recognized credential is refused on the person's side, and
again by `stel intake`. The message gives its kind and line, never its value. It
is not redacted: a leaked key needs rotating, and the person needs to know.
ALE-1246 owns the detector, for notes too. Sessions are not shared before it.

### The file and the command

`share_submission/v1` gains the kinds `findings` and `transcript`, with the
session's id and its `session_group_id`, so an org `deny` on a session holds on
arrival. An older `stel intake` refuses a kind it does not know. The content
hash of a session share covers its kind and both ids. A document's hash does
not change.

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

### Redact credentials instead of refusing

It lets the share through and hides the problem from the one person who can
rotate the key. A detector that matches most of a key would also leave the rest.

## Consequences

- **Many sessions will be refused at first.** Any use of a subagent, any
  unreadable result and any transcript converted before v1.2 is enough. How
  many is not measured. If it is most of them, ALE-1237 comes first.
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

Read against `master` at fb4ecba on 2026-12-24, and `stel intake` in
constellations#1079, which was not yet merged:

- `sharing/evaluate.py`: `_source_refusals` returns `sources_not_recorded` for a
  session with None. `ShareFacts.sources` says an id of unknown scope belongs in
  the set.
- `sharing/submission.py`: `kind` is `Literal["document"]`, and the content hash
  covers `source_context_ids`.
- `transcripts/contract.py`: `IdsStatus`, and the comments on
  `context_reads` and `session_group_id`.
- `transcripts/claude_code.py`: sidechain records are dropped, and so is
  `<task-notification>`. The document has no field about subagents.
- `sharing/redaction.py`: "Passwords and API keys are not detected at all."

Run on 2026-12-24 with `en_core_web_sm` 3.8.0: `redact_share` over eight fake
credentials, each in a sentence (an Anthropic-style key, an AWS id and secret, a
GitHub token, a database URL with a password, a webhook URL, a private key and a
`password =` line). With the baseline, all eight came through whole. With every
supported entity type added, five did, and the other three were caught in part
as names, places or links. An email address in the same run was replaced.

Not verified: how many real sessions this refuses, and any of it running. No
session-sharing code exists yet.
