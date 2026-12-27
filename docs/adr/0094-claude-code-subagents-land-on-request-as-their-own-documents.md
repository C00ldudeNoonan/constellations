# ADR-0094: Claude Code subagents land on request, as their own documents

- **Status:** accepted; decision 5 superseded by
  [ADR-0097](0097-tokens-and-edits-move-every-transcript-document-to-v1-7.md)
- **Date:** 2026-12-24
- **Prompted by:** #1088 (ALE-1237, theme ALE-1142); closes a gap
  [ADR-0083](0083-a-share-needs-the-persons-consent-and-the-orgs-permission-checked-on-each-side.md)
  leaves for session sharing

## Context

A Claude Code subagent writes `<project>/<session>/subagents/agent-<id>.jsonl`.
stel read none of these, so a subagent's stel reads were on no record. A Codex
subagent already lands as its own document, tied to its session by
`session_group_id` (#1052).

A landing directory feeds whatever globs it: search, retrieval judgments,
correction inputs. There are far more subagents than sessions, so landing them
for everyone would change each of those corpora unasked.

What one machine's files show (1,936 subagent transcripts, keys and ids only):

- Every conversation record is flagged `isSidechain` and carries the `sessionId`
  of the session, also for a subagent started by a subagent. All of a session's
  files sit in one flat directory.
- `agent-<id>.meta.json` beside the transcript has `spawnDepth`, and
  `parentAgentId` when a subagent started it. Its `toolUseId` was found in the
  named parent's transcript every time: 1,881 started by the session, 45 by a
  subagent.
- The other 10 had no such file. Each was a copy of a transcript in another
  session's directory, still carrying the first session's id.
- Eight were forks. A fork's prompt shares a record with a tool result.

## Decision

1. **`--include-subagents`, off by default**, on `sync` and `convert`.
2. **They land flat**, in the same directory, as Codex threads do.
3. **The id is `<session id>-agent-<agent id>`.** The file name can be told from
   a session's by a glob, to filter or delete.
4. **`session_group_id` is the session; the new `parent_session_id` is what
   started the subagent.** The parent is read from `.meta.json`. If that does
   not say, it is null.
5. **Only these documents are `transcript/v1.6`.** All others stay v1.5 and do
   not have the new field.
6. **A copy under another session is skipped and counted.**
7. **A subagent's first prompt is read even beside a tool result.** Otherwise a
   fork has no prompt and lands nothing. Everywhere else such text is dropped,
   as in a session.

## Alternatives considered

### Land them always, with a field to filter on

Every existing model would have to add the filter to stay as it was.

### Land them in a subdirectory

`<landing-dir>/subagents/` looks separate, but a local source reads
subdirectories unless it sets `recursive: false`, so existing corpora would gain
the documents anyway. It would also be a second layout beside Codex's, and the
sessions map reads one flat directory. A second `--out` directory outside the
first gives a corpus that wants it the same separation.

### Move every document to v1.6

The contract's usual rule, and one version to explain. It rewrites every landed
session, so every corpus is chunked and embedded again for a field that is null
in all of them. The next version that adds something to a session's own document
can bring them together.

### Use `session_group_id` alone

It needs no contract change, and is all Codex records. It cannot say that one
subagent started another.

### Find the parent by looking for the tool call

The `toolUseId` is in the parent's transcript. Finding it means reading every
transcript of the session, and it is in the same `.meta.json` that names the
parent, so it helps only where that file is there and incomplete. None was.

### Land a copy as its own document

Its directory names a session that did not start it, and every count would see the
subagent twice.

## Consequences

- Dropping the flag deletes nothing. Landed subagents stay until their files are
  deleted; incremental models then drop their rows.
- If a session's directory is gone and only a copy is left, that subagent does not
  land.
- A session's own document still does not say that it started subagents, or how
  many. Session sharing needs that and has to add it.
- The sessions map reads the newest 500 documents, and subagents count toward
  them.
- `.meta.json` is as unversioned as the transcripts. If it changes, parents become
  unknown, not wrong.
