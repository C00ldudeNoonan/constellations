# Watch a project in stel ui

`stel ui` is a local web page for one project: the run in progress, past runs,
the models and how they connect. By default it only reads the files your commands
leave under `target/`. It never starts a run, so you can keep it open while you work.

## Start it next to a run

In one terminal, from the project directory:

```bash
stel compile
stel ui
```

`stel compile` is only needed the first time: the UI will not start until
`target/` exists. Open <http://127.0.0.1:8765/>, or pick another port with
`stel ui --port 8080`. Stop it with Ctrl-C.

In a second terminal, run the project as usual:

```bash
stel run
```

Open **live run** in the UI. It follows the newest `stel run` or `stel build`
and updates every two seconds. By default the UI never opens the warehouse, so
the two work side by side even on DuckDB, which lets only one process open a
file while something is writing to it.

## What each page shows

| Page | What it shows | Written by |
|---|---|---|
| **overview** (`/`) | The project, its sources and models, and the order the models run in | `stel compile`, `stel run` |
| **lineage** (`/lineage.html`) | Every source and model, and the edges between them as Mermaid text | `stel compile`, `stel run` |
| A model (`/model_<name>.html`) | Its configuration, fields, tests and last result. Click a model's name to open it | `stel compile`, `stel run` |
| **live run** (`/live.html`) | The newest run: each model's status, progress, time and rows | `stel run`, `stel build` |
| **last run** (`/run.html`) | The last run that finished: rows processed, skipped and written, and any errors | `stel run`, `stel build` |
| **history** (`/history.html`) | The newest 20 runs. Click one to see its models | `stel run`, `stel build` |
| **plan** (`/plan.html`) | What the next run would reprocess, and why | `stel plan` |
| **pending** (`/pending.html`) | New and deleted rows waiting for each model that tracks them | `stel plan --pending` |
| **star map** (`/star_map.html`) | The [star maps](reference.md#star-map-visualization) you have exported, each a link to the map | `stel concept-cloud` |
| **sessions** (`/sessions.html`) | Your agent sessions and what they share, [when you turn it on](#see-how-your-agent-sessions-relate-sessions) | `stel transcripts sync --out landing` |

A page whose file does not exist yet names the command that writes it. Pages
reload by themselves when a file changes. History does not reload when a run
starts, so watch **live run** for that.

If a run crashes or you kill it, **live run** says **stopped without
finishing** and shows which model it had reached. A run that is alive but has
been silent for a minute says so.

## See a model's rows: `--previews`

```bash
stel ui --previews
```

Each model page gains a **Sample rows** section: column names and types, and
up to 20 rows. Use it to check what a model produced without writing a query.

What it costs:

- **A warehouse read for each model page you open.** The result is kept until
  a file under `target/` changes. On BigQuery the query bills the columns it
  shows, whatever the row limit.
- **On DuckDB, no preview during a run.** The section says the file is open in
  another process, and works again when the run ends. After a run that crashed,
  the message can stay until the next command writes to `target/`; restart the
  UI to clear it. The UI lets go of the file after each read, so a run can
  start while it is open. Only one started at the same moment as a read can be
  refused.
- **Your data on the page.** Only the columns a `redact_pii` model withholds
  are left out. Any other model shows its columns as they are.

## Read the text behind a star: `--sentences`

This needs a search index, and a map exported with `--context-model` naming
it. Put your own model names in place of these:

```bash
stel concept-cloud --linking-model entity_links --context-model knowledge_search
STEL_MCP_PRINCIPAL_ID=me stel ui --sentences
```

Open the map, select a star and click **Show me a sentence**.
`STEL_MCP_PRINCIPAL_ID` is who the search runs as; without it every click is
refused, as it is for [an MCP client](mcp.md).

What it costs:

- **A warehouse connection at startup, and a search for each click.** On
  DuckDB the UI will not start with this flag while a run holds the file.
- **A query-log row for each click**, if the target turns on
  [`mcp-query-log`](reference.md#append-only-logs). It is off by default.
- **On DuckDB, it can block your next run.** If the search index is in a
  `duckdb` store, the UI keeps that file open from the first click until you
  stop it, and `stel run` is refused. Stop the UI, run, and start it again.

Leave the flag off while you are watching runs, and turn it on to explore a
map.

## See how your agent sessions relate: `--sessions`

Land your Claude Code and Codex transcripts, then name the same directory:

```bash
stel transcripts sync --out landing
stel ui --sessions landing
```

Open **sessions**. The map draws each session, the files more than one session
touched, and the context more than one session retrieved from a stel MCP server.
A solid purple line means the session cited the context in a reply; a dotted one
means it was only returned. A larger circle wrote more tokens. A red triangle is
a file two sessions were editing at the same time. Select a shape to see its details. To pick up new
sessions, run `sync` again and reload the page.

What it shows, and what it leaves out:

- **No conversation.** Prompts, replies, search text and session titles are
  never sent to the page. Sessions are labelled by repository and start time.
- **Names you may consider private.** Repository names, file names and context
  ids are on the page. A file outside the session's project shows only its
  folder and name.
- **Subagents, if you landed them.** Codex threads always land; Claude Code
  subagents need `--include-subagents` on the `sync` above. Each is linked to
  its session and counts toward the 500 below.
- **The newest 500 sessions and threads.** The page says how many it left out,
  and how many documents it could not read.
- **The same file in two worktrees counts as two files.**
- **"At the same time" is approximate.** It means the two exchanges overlapped,
  from prompt to last step, not that the edits collided. An edit made by a shell
  command is not seen.
- **"Not recorded" is not zero.** Sessions landed by an older stel have no token
  counts or edits until you run `sync` again, and one whose transcript is gone
  stays that way.

## Who can see it

The UI listens on `127.0.0.1` only, and there is no option to change that. It
refuses requests that come from other websites. It has no login, so any
program or other user on the same machine can read what it shows, including
sample rows, sentences and sessions when those flags are on. Run it on a machine only you
use. [Local servers assume a single-user machine](reference.md#local-servers-assume-a-single-user-machine)
has the details.

## Related

- [Artifacts](reference.md#artifacts): every page and JSON endpoint, and the
  exact rules for previews, sentences and sessions.
- [Planning a change](reference.md#planning-a-change-stel-plan): reading the
  plan and the pending report.
- `stel docs generate` writes a static copy of the project pages that you can
  share.
