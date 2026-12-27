# ADR-0092: `stel ui` draws agent sessions from the landing directory the operator names, and sends an allow-list of fields

- **Status:** accepted; amends 0076
- **Date:** 2026-12-24
- **Prompted by:** #1071 (ALE-1234, theme ALE-1142)

## Context

Someone running many agent sessions cannot see which of them touched the same
file or relied on the same governed context. The `transcript/v1.x` documents
that `stel transcripts sync` lands record both, and nothing shows them.

ADR-0076 limits the UI to artifacts under `target/`. The landing directory is
not one: the operator chooses it with `--out`, it is a source rather than an
output, and it is usually outside the project. It is also more sensitive than
anything the UI reads by default. A document holds the session's whole reduced
conversation in `text`, the first line of every prompt in `heading`, and
absolute paths. The UI has no login, so any process on the machine can read
what it serves.

## Decision

1. **Opt-in, naming the directory.** `stel ui --sessions <landing-dir>` turns
   the page on, like `--sentences` (ADR-0079) and `--previews` (ADR-0086).
   Without it the page says how to turn it on, `/api/sessions` answers 404 and
   no landing directory is looked for. There is no project setting for it, so a
   cloned project cannot point the UI at one.
2. **Landing documents only.** No raw transcript, warehouse or profile, and no
   change to the contract. A document must validate as one of the `transcript/v1.x`
   versions this build knows.
3. **The reply is an allow-list, built field by field.** Sent: each session's
   harness, id, times, exchange count and normalized repository; the label of
   each shared file; and each shared context record's id, models and scopes.
   Never sent: `text`, `heading`, `query_text`, the absolute paths, the branch,
   and tool and workflow names. Sessions therefore have no title: the only one
   a document has is the first prompt. A file's label is its path inside the
   session's project, or only its folder and name outside it. A file or record
   only one session used is not sent. Context ids and model names, which the
   contract types as plain strings, must match stel's own shapes.
4. **The page is empty and its data endpoint is guarded.** `/sessions.html`
   carries no session data. Its script asks `/api/sessions`, which answers only
   `Sec-Fetch-Site: same-origin`, before anything is read. The script writes
   text nodes, never markup, under a `Content-Security-Policy` that allows only
   the vendored script.
5. **No link is followed.** A linked landing directory is refused, at startup and
   on each read. A linked document is skipped. A document that is too large,
   unreadable or invalid is skipped too, and the page says how many and why,
   without the file's name.
6. **"Shared" means more than one session.** A Codex session's threads carry one
   `session_group_id` and count as one session, because a fork's document
   repeats its parent's history. The threads are drawn and linked to their main
   thread; when that is not in the directory, the map says so.
7. **Bounded.** The newest 500 documents, 16 MiB each and 256 MiB together; at
   most 300 shared files and 300 shared records, and 3,000 lines to each. What is
   left out is counted on the page. A document is reread only when its size or
   modification time changes, and only its reduced form is kept in memory.

## Alternatives considered

### Write the map into `target/` with a command, and have the UI read that

It would keep ADR-0076 as written, as the star map does. It loses because it
puts a second copy of personal data in the project directory, to be cleaned up
and kept out of version control, and because the map would be as old as the last
time someone ran the command. The star map is exported because building it reads
the warehouse; this reads files that are already reduced.

### Read the sessions from the warehouse

A project that loads its transcripts has them as rows. That needs a model built
to a known shape, opens the DuckDB file a run may be holding, and shows nothing
to someone who only runs `sync`.

### Find the landing directory from the project's sources

A `sources:` entry may already name it. Reading it without being asked would
make a project file decide that personal conversations are read, which is the
operator's choice.

### Reuse the local source's discovery

`sources/local.py` walks without following links, but it fails the whole scan
on a linked match. That is right for a run, where a missing document would be
silent data loss, and wrong for a page that must show the rest. This reader
uses the same link checks (`paths.py`), lists one flat directory, and counts
what it skips.

### Show session titles, behind a second flag

Titles would make sessions easier to recognize. The only title is prompt text,
which this page promises not to show. The repository, start time and id are
shown instead, and the id is enough to reopen the session in its harness.

### Join files by repository instead of by path

The same file in two worktrees is two files here, because identity is the
absolute path. Joining on repository and relative path would unite them, but a
document records the session's working directory, not the repository's root, so
`a/README.md` and `b/README.md` would be drawn as one when sessions started in
`a/` and `b/`. A missed link is better than a false one. Recording the root would
be a contract change.

## Consequences

- With the flag, `stel ui` shows personal activity, though no conversation, to
  any process on the machine. The docs say so beside the other two flags.
- Repository names, model names and file names can be sensitive in themselves.
  They are shown because they are what the page is for.
- A field added to the transcript contract does not reach the page until someone
  adds it here, and a test fails until its free text is accounted for.
- Codex documents list few files: the converter records `file_path` and
  `notebook_path` arguments only, which Codex's patch tool does not use. (Fixed in
  `transcript/v1.7`; see [ADR-0097](0097-tokens-and-edits-move-every-transcript-document-to-v1-7.md).)
