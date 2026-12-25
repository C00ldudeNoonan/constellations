# ADR-0097: Tokens and edited files move every transcript document to v1.7, and what a transcript does not show is null

- **Status:** accepted; supersedes decision 5 of
  [ADR-0094](0094-claude-code-subagents-land-on-request-as-their-own-documents.md)
- **Date:** 2026-12-24
- **Prompted by:** #1094 (ALE-1235) and #1095 (ALE-1236), theme ALE-1142

## Context

The sessions map (ADR-0092) could not say what a session cost, or whether two
sessions were changing one file at once. Both need new fields in the landing
document. ADR-0094 had just kept sessions at v1.5, because v1.6 had nothing to
say about them and new bytes make every downstream model process them again.

What one machine's transcripts show (counts and key names only):

- **Claude Code** repeats a reply's usage on each record of the reply: 28,176
  replies in 58,863 records. The repeats were equal in all but one reply, whose
  earlier record had fewer output tokens. A session continued under a new id can
  carry copies of the first one's records, times included.
- **Codex** keeps a running total (`token_count`), and current versions also
  write one `token_usage_record` per reply. In 530 of 535 rollouts with both,
  they agree. In the rest one is short, not always the same one. Nine rollouts
  opened with a total that already held earlier tokens.
- **Codex edits** run inside a script given to its `exec` tool, so the call names
  no file. A `FileChange` item reports the files and the outcome. Of 43 rollouts
  with a patch, 14 have no such item; 13 are subagents'.

## Decision

1. **One bump, for every document.** Sessions, Codex threads and subagents are
   all written as `transcript/v1.7`, with the same fields.
2. **Null is "not recorded", for each field.** A total that missed a reply's
   count is null, not smaller. `files_edited` is null for an exchange with a
   Codex patch whose files the rollout does not name, and then for the document.
3. **A reply is counted once in a document.** By `message.id` for Claude Code. For
   Codex, once per `response_id` or by the increases of the running total,
   whichever found more.
4. **An edit needs evidence that it happened**: one of the harness's own editing
   tools, with a result that is not an error.
5. **Codex's changed files also join `files_touched`**, so that every edited file
   is a touched one.
6. **The map marks an overlap from exchange times**, never between threads of
   one session, and not between two exchanges that began at the same instant:
   that is one exchange, copied.

## Alternatives considered

### Write the new fields only where there is something to put in them

This is what ADR-0094 did. Nearly every session has tokens, so nearly every
document would change anyway, and two versions would be left to explain.

### Two releases, one for each issue

Each would make every corpus process its sessions again.

### Read a Codex patch's files from the script

It would cover the subagents without a `FileChange`. The script is JavaScript
that can build a path, or fail before the patch runs, so the result would be a
guess in the field meant to be certain.

### Add up what is known, and flag it as partial

A reader that ignores the flag gets a number that is too low and looks right.

### Drop replies copied from another session

About 1% of replies were in more than one session's file. Some copies carry the
new session's id and nothing else tells them apart in one file, so finding them
means comparing files. Codex forks already repeat history the same way.

## Consequences

- The next `sync` rewrites every session still on disk, and incremental models
  process those documents again. The text only changes for Codex documents that
  gain files. Sessions no longer on disk keep their older document.
- Adding up `usage` over documents counts a copied reply once per document. Adding
  a subagent's to its session's does not count anything twice.
- Edits through a shell command or an MCP server's tool are not seen.
- An overlap says that two exchanges ran at the same time, not that the edits
  collided.
