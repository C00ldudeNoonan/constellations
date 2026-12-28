# __PROJECT_NAME__: a personal context store

A search index over your own notes, in one DuckDB file on this machine, that
you can query from the command line or hand to your own agent over MCP. It
needs no API key and no account. The first run downloads DuckDB's `vss` and
`fts` search extensions, once; after that it runs offline.

```bash
stel run
stel search --model notes_search --query "drafts" --mode text
```

`notes/` holds two sample notes so those commands return something. Put your
own markdown files there, in any subfolders, and run `stel run` again.

## What gets built

```
notes/*.md
  └─ raw_notes
       └─ document_registry
            └─ passages
                 └─ document_chunks
                      └─ chunk_embeddings ─ notes_search
```

| model | what it is |
|---|---|
| `raw_notes` | The body of every markdown file under `notes/`, frontmatter stripped. |
| `document_registry` | One row per note, with the provenance an agent needs to cite it. |
| `passages` | The built-in chunker. Each passage records the `##` or `###` section it starts in. |
| `document_chunks` | Citable passages: a passage plus its note's version, date, and path. |
| `chunk_embeddings` | One vector per passage. |
| `notes_search` | A vector and full-text index, stored inside the warehouse file. |
| `raw_transcripts` | One row per agent session in `transcripts/`, which starts empty. Not part of the notes index. |
| `findings_draft_inputs` | The sessions you chose for a findings draft. None, until you list one. |

A note needs no frontmatter and no headings. Its title is its first `# `
heading, or its file name when it has none.

To index a folder you already keep somewhere else, point `path:` in
`sources/notes.yml` at it and add `external: true`.

## Search it

```bash
stel search --model notes_search --query "what happens after a note is shared" --mode text
stel search --model notes_search --query "frontmatter" --mode text --output json
```

Every hit carries the note's title and the section the passage starts in
(none for a passage that opens a note, before its first `##`).
`--mode text` is BM25 full-text search, and it is what ranks results in this
project as scaffolded: see "What the embedding step sends and costs" below
before you use `--mode vector` or `--mode hybrid`.

It is all one file, so any DuckDB client can read it:

```bash
duckdb target/personal.duckdb "select title from __PROJECT_NAME__.document_registry"
```

## Keeping it current

```bash
stel plan
stel run
stel test
```

`stel run` reads only the notes whose content changed since the last run, and
re-embeds and republishes only their passages. Edit one note in a folder of a
thousand and one note is processed. A deleted note's passages leave the index
on the next run. If the whole folder is missing, because its drive is not
mounted or it was renamed, `stel run` stops with an error and deletes nothing.
To cap how many notes one run may remove, set `source_deletion_limit` on
`raw_notes`. `stel plan` says what a run would reprocess before it does
anything, and `stel test` runs the checks each model declares.

Stop the MCP server before you run. Once the server below has answered a
search it keeps `target/personal.duckdb` open, and DuckDB lets only one
process hold a file it writes to, so `stel run` from another terminal is
refused (`code=duckdb_warehouse_locked`) until the server exits. `stel search`,
`stel plan` and `stel test` read the same file and are refused too. Close the
agent session that started the server (or remove the server from the client),
run, and start it again.

## Serve it to your agent

stel serves the index over MCP, read-only, with a citation on every result.
Install the extra (`uv tool install 'stel[mcp]'`, or `uv add 'stel[mcp]'` in a
project), then register the server with your client. For Claude Code, from
this directory:

```bash
claude mcp add __PROJECT_NAME__ -e STEL_MCP_PRINCIPAL_ID=me -e STEL_MCP_TENANT_ID=personal -- stel --project-dir "$PWD" mcp serve
```

Both variables are needed. `STEL_MCP_PRINCIPAL_ID` is any name for you; every
call is refused without it. `STEL_MCP_TENANT_ID=personal` is what lets that
caller read your notes: every row in this store is marked not public and
owned by the tenant `personal` (`transforms/document_registry.py`), so a
server started without it returns nothing.

The command above runs the server over stdio, as a child process of your
agent, which is the only way this template is meant to be served. The index
has no per-row policy filter (`access: public` in `models/notes_search.yml`),
so do not put it on a network transport as it is.

## What stays on this machine

- **The notes and everything built from them.** `target/personal.duckdb`
  holds the text of your notes, the passages, the vectors, and the index.
  `profiles.yml` has one target, that file, and names no shared warehouse.
  `personal: true` in `stel_project.yml` keeps it that way: a target
  pointed at MotherDuck, BigQuery, Snowflake or an object-store search
  index is refused before stel reads a note or opens a connection.
- **Searches.** `stel search` and the MCP server read that file. A query is
  not sent anywhere while the embedding provider is `deterministic`. If you
  later add `mcp-upstream` to `profiles.yml`, a search that names a
  `group_model` or `scope: group` is also sent to that group server; every
  other search still stays here.

Treat `target/` like the notes themselves: keep it out of version control
and out of synced or shared folders unless the notes are there too. stel
creates its cache files readable by their owner only on macOS and Linux, but
the warehouse file is created with your account's default permissions. On a
machine other people log in to, run `chmod 700 target` once.

## Draft findings with a model

To share what an agent session found, you write a findings note and
`stel share` checks it against the session: see "Share an agent session" in
the stel reference. `stel share` never calls a model. A model can write the
first draft of that note for you. **It is off as scaffolded**: this project
names no language model, and a build calls none and needs no key.

To turn it on:

1. Land the session: `stel transcripts sync --out ./transcripts/ --include-subagents`,
   or `stel transcripts convert` for one transcript.
2. In `sql/findings_draft_inputs.sql`, put the session's id in the list. Only
   the sessions listed there are drafted.
3. Uncomment the `findings_draft` model in `models/findings_draft.yml`, and one
   `llm:` block in `profiles.yml`.
4. `stel run`, then
   `stel share draft --session transcripts/claude-code-<id>.json --output notes/<name>.md`.

The last command calls no model. It copies the draft out of the warehouse into
a new note and will not replace a file that is already there. From then on the
note is yours. Read it against the session and correct it: a model can state
something the session did not establish, and the exchange numbers it cites
only show that those exchanges exist. `stel share propose` then shows you
exactly what would leave.

- **What is sent on `stel run`:** the whole reduced transcript of each listed
  session, to the provider in `profiles.yml`. That is your prompts and the
  agent's replies, with anything they quote. Tool output and command output
  were dropped when the transcript was landed. A session that stays in the
  list is not sent again on the next run.
- **Who sees it:** a hosted provider does, under your account with them. A
  model served on this machine (the `vllm` block, with a local `base_url`)
  keeps it here.
- **What is kept:** the draft, in `target/personal.duckdb`, and the provider's
  answer in `target/llm_cache.duckdb`. Neither the transcript nor the draft is
  written to a log or to `target/manifest.json`.
- **What it costs:** the provider bills for the transcript sent and the draft
  returned. A long session is a large request, and the provider may refuse
  one that is past the model's limit.

## What the embedding step sends and costs

As scaffolded, nothing and nothing. `models/chunk_embeddings.yml` uses the
built-in `deterministic` provider, which computes a hash on this machine. It
makes no network call and needs no key.

The price of that is quality. A hash does not capture meaning, so
`--mode vector` runs but does not rank by meaning, and `--mode hybrid` is no
better than `--mode text`. Full-text search is what works here until you
change the provider.

To rank by meaning, switch to a hosted embedding model. The steps are in the
comments of `models/chunk_embeddings.yml` and `profiles.yml`; the stel
reference covers the `vertex` provider under "Vertex AI embeddings". Once you
do:

- **What is sent on `stel run`:** the text of every new or changed passage,
  to the provider, under your own cloud account. Titles and file paths are
  not part of the embedded text. Unchanged passages are not sent again.
- **What is sent on a search:** the query text, for `--mode vector` and
  `--mode hybrid`, whether you run `stel search` or an agent asks over MCP.
  `--mode text` sends nothing.
- **What it costs:** the provider bills for the text sent, by the character
  or by the token. Check its current price. As a worked example with a
  made-up price of $0.025 per million characters, 1,000 notes of 3,000
  characters each is 3 million characters, or about $0.08 for the first
  run; after that you pay for the passages you change. Set
  `embedding.pricing` in `profiles.yml` to your provider's real price and
  stel's cost estimates use it.
- **What it needs:** the provider's extra and credentials, for example
  `uv tool install 'stel[vertex]'` and `gcloud auth application-default login`.

Changing the provider changes every vector, so every passage is embedded
again and the index is rebuilt. A plain `stel run` after the switch refuses
to start and says how many passages would be sent. To go ahead:

```bash
stel run --full-refresh
```
