# ADR-0102: A transcript document names the threads it involved, or says it cannot

- **Status:** accepted
- **Date:** 2026-12-27
- **Prompted by:** #1115 (ALE-1163, theme ALE-1142); the prerequisite that
  [ADR-0093](0093-a-session-is-shared-as-one-findings-file-and-its-sources-are-the-whole-sessions.md) names
  and
  [ADR-0094](0094-claude-code-subagents-land-on-request-as-their-own-documents.md)
  left open

## Context

A check over everything a session read (ADR-0093) has to know which other
documents hold reads of the same session: a subagent's, another Codex thread's.
A subagent's document names its parent. Nothing named the other direction, so a
subagent that was never landed left no trace.

What one machine's files show (1,705 Claude Code sessions, 2,033 subagent
files, 683 Codex rollouts; key names and counts only):

- **Claude Code names a subagent in the result of the call that started it.**
  The record has `toolUseResult.agentId`. 1,982 of 1,987 `Agent` calls had one.
  The other five had failed, and one of those had a subagent file all the same.
- **That record's `sessionId` is the session the subagent ran in.** In ten it was
  another session's: the exchange was copied from the session this one continues.
- **A subagent's own file has no such result.** The `agent-<id>.meta.json` of each
  subagent it started names it, by `parentAgentId` and `toolUseId` (50 of 50).
- **Codex names a thread it started or messaged** in a `SubAgentActivity` item:
  20 of the 21 subagent threads whose parent's rollout was on disk. The last
  has the `spawn_agent` call and no item.
- **Codex's automatic approval reviewer runs each review in a thread of its
  own**, 547 of the 683 rollouts. Each names its parent. No parent names or
  counts its reviews: it shows only the setting, `approvals_reviewer`. No review
  had called an MCP server.

## Decision

1. **`involved_session_ids` on every document**: the `session_id` of each other
   document whose thread the transcript shows it started or exchanged messages
   with. It does not say whether those documents were landed.
2. **Null when a launch names no thread.** A Claude Code call to `Agent` or `Task`
   whose result names no subagent, an id that is not a plain identifier, or more
   Codex `spawn_agent` calls than started threads. One named launch beside it
   does not make the list whole.
3. **A launch is found by its result, and the tool's name only finds the ones
   that have none.** A renamed tool is still found, as ADR-0093 asks.
4. **A session's own document reads only its own transcript.** A subagent's also
   reads the `.meta.json` files beside it, which is where Claude Code records
   what a subagent started.
5. **`automatic_review` says whether Codex's reviewer was on**, and is true for
   any reviewer setting but `user`. The list cannot hold the review threads, so a
   reader has to be told they may exist. What to do about them is the reader's
   decision, not the landing document's.
6. **A Codex thread records its `parent_session_id`**, from
   `session_meta.parent_thread_id`. A landed review thread can then be found from
   its side.
7. **One bump, `transcript/v1.8`, for every document**, as ADR-0097 did. An older
   document cannot set either field.

## Alternatives considered

### Find launches by the tool's name

Simple, and what `tools_used` already shows. Claude Code has renamed the tool
once (`Task` to `Agent`). After the next rename every list would be empty and
look complete.

### List the files in the session's `subagents/` directory

It needs no transcript format at all. A directory that was deleted, or not yet
written, gives an empty list that looks complete, and a session's document would
change whenever a file beside it did. The transcript is what the session's
document already depends on.

### Put the review threads in the list as "unknown"

One field. It would make every Codex document with the reviewer on null, which
on this machine is 43 of 46 main threads, and a later decision that reviews do
not matter would need another version to undo. A separate field keeps the fact
and leaves the rule to the reader.

### Record the launches on each exchange

It would say which exchange a subagent belongs to. Nothing needs that: ADR-0093
takes a session's sources over the whole session.

### Leave Codex's parent out

`session_group_id` already ties threads together. On this machine 24 subagent
threads had a group id equal to their own id, so only the parent tied them to
the thread that started them.

## Consequences

- **The next `sync` rewrites every session still on disk**, the second time in a
  week, and incremental models process those documents again. The text does not
  change, so `embedding.cache_path` avoids paying to embed it again.
- **Some lists are null.** Here: 5 of 1,705 sessions, 8 of 2,023 subagents and 19
  of 621 Codex threads. A session share will refuse those.
- **A Codex session with the automatic reviewer on cannot show that all its
  threads are on record.** ADR-0093 as written refuses it. Whether reviews count
  as "threads involved" is for that ADR to settle.
- A launch through a tool that is neither known by name nor answered with a
  result that names the subagent is not seen. None was found.
- A subagent's list depends on files beside it. If a child's `.meta.json` is
  gone and the call is still in the transcript, the list is null.
- `.meta.json`, `toolUseResult` and `SubAgentActivity` are as unversioned as the
  transcripts. If one changes shape, lists become null, not wrong, as long as
  the launching tool keeps a name stel knows.
