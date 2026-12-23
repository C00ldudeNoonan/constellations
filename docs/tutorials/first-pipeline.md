# Your first pipeline

In this tutorial you turn a folder of markdown files into a warehouse table,
pull fields out of each file's frontmatter, build a summary table on top with
SQL, test both, and change a file to see stel reprocess only what changed. It
takes about ten minutes, needs no API keys, and everything lands in one local
DuckDB file.

By the end, the project has a source, two models and their tests:

```mermaid
flowchart LR
    files[("data/docs/*.md<br/><i>source</i>")]:::source
    raw["raw_documents<br/><i>markdown extraction · incremental</i>"]:::extraction
    owner["docs_by_owner<br/><i>SQL · full</i>"]:::transform
    tests{{"tests"}}
    files --> raw --> owner
    raw -.- tests
    owner -.- tests
    classDef source fill:#d9770622,stroke:#d97706,stroke-width:2px
    classDef extraction fill:#10b98122,stroke:#10b981,stroke-width:2px
    classDef transform fill:#8b5cf622,stroke:#8b5cf6,stroke-width:2px
    classDef serve fill:#3b82f622,stroke:#3b82f6,stroke-width:2px
```

Want to see a finished project before you build one? The
[Quickstart](../../README.md#quickstart) scaffolds a complete demo in three
commands. This tutorial is the slower path: you build each piece yourself.

## Install stel

```bash
uv tool install stel
```

That puts the `stel` command on your path. The core install reads markdown,
JSON and email; formats such as PDF and HTML need an
[optional dependency](../reference.md#optional-dependencies).

## Scaffold a project

```bash
stel init handbook --template markdown
cd handbook
```

The `markdown` template gives you four files:

- `stel_project.yml` names the project and says where its parts live.
- `profiles.yml` says where the output goes: a DuckDB file at
  `target/stel.duckdb`.
- `sources/documents.yml` declares the source: every `*.md` file under
  `data/docs/`.
- `models/raw_documents.yml` declares a model that extracts each of those files
  into one row.

## Add some documents

The source reads `data/docs/`, so create that folder and put two documents in
it. Use your own markdown files if you have some; these two are enough to
follow along.

Create `data/docs/onboarding.md`:

```markdown title="data/docs/onboarding.md"
---
title: Onboarding
owner: people-team
---

# Onboarding

Your first week: laptop, accounts, and a buddy.
```

Create `data/docs/on-call.md`:

```markdown title="data/docs/on-call.md"
---
title: On-call
owner: platform
---

# On-call

Pages go to the primary first. Escalate after fifteen minutes.
```

## Run it

```bash
stel run
```

stel finds both files, extracts them, and writes one row per document to the
`raw_documents` table. The summary at the end says it processed 2 documents.
Look at what landed:

```bash
stel show raw_documents
```

Each row carries the document's `body` and `word_count` (the fields the model
declares) and the columns stel adds to every extracted row: a stable
`document_id`, the `source_path` it came from, and when and how it was
extracted.

## Pull fields out of the frontmatter

Both documents say who owns them, in their frontmatter. The markdown backend
turns frontmatter keys into fields, so declaring them on the model is all it
takes. Replace `models/raw_documents.yml` with:

```yaml title="models/raw_documents.yml"
version: 2

models:
  - name: raw_documents
    description: "Parse frontmatter + body from each markdown file"
    source: ref('documents')

    extraction:
      backend: markdown
      options:
        include_body: true
        compute_word_count: true

    materialization: incremental

    fields:
      - name: title
        data_type: string
      - name: owner
        data_type: string
      - name: body
        data_type: string
      - name: word_count
        data_type: integer

    tags: [raw, markdown]

    tests:
      - not_null: [body]
      - unique: source_path
```

## Build a table on top with SQL

A model doesn't have to read files. This one reads `raw_documents` and counts
what each team has written. Create the query, `sql/docs_by_owner.sql`:

```sql title="sql/docs_by_owner.sql"
select
    owner,
    count(*) as documents,
    cast(sum(word_count) as integer) as words
from {{ ref('raw_documents') }}
group by owner
```

`ref('raw_documents')` is how a model names another one: stel runs
`raw_documents` first and substitutes its table. Now declare the model,
`models/docs_by_owner.yml`:

```yaml title="models/docs_by_owner.yml"
version: 2

models:
  - name: docs_by_owner
    description: "How much each team has written"
    transform:
      type: sql
      path: sql/docs_by_owner.sql
    materialization: full
    fields:
      - {name: owner, data_type: string}
      - {name: documents, data_type: integer}
      - {name: words, data_type: integer}
    tests:
      - unique: owner
      - not_null: [owner]
```

## Rebuild after a schema change

Run again:

```bash
stel run
```

stel stops before writing anything:

```text
Error: Schema change on incremental table 'raw_documents': new columns ['title', 'owner']. Run with --full-refresh to rebuild it, ...
```

`raw_documents` is incremental: it keeps the rows it already has and
processes only new or changed documents. Its existing rows have no `title` or
`owner`, so stel won't silently mix old rows without them and new rows with
them. Rebuild it from scratch:

```bash
stel run --full-refresh
stel show docs_by_owner
```

Both models run, and `docs_by_owner` has one row per team.

## Test it

```bash
stel test
```

That runs the tests the two models declare: every document has a body, no
file appears twice, and every team appears once. All four pass.

## Change a document

Edit `data/docs/on-call.md` and add a line:

```markdown title="data/docs/on-call.md"
---
title: On-call
owner: platform
---

# On-call

Pages go to the primary first. Escalate after fifteen minutes.

Rotations change on Mondays.
```

Run again:

```bash
stel run
```

This time the summary for `raw_documents` reads processed 1, skipped 1. stel
fingerprints each document, so the unchanged onboarding page was skipped:

```mermaid
flowchart LR
    doc["each document<br/>in the source"] --> fp{"fingerprint<br/>changed?"}
    fp -- "yes, or new" --> ex["extract it again,<br/>replace its rows"]
    fp -- no --> skip["skip it"]
    gone["a document no longer<br/>in the source"] --> del["delete its rows"]
```
 On
two files that saves nothing. On ten thousand PDFs sent to an LLM, it is the
difference between paying for one document and paying for all of them.
`docs_by_owner` is a `full` model, so it is rebuilt every run, and the
platform team's word count goes up.

## What you built

- A **source** that discovers files, and an **extraction model** that turns
  each into a row, incrementally.
- **Fields** declared on the model, filled from each file's frontmatter.
- A **SQL model** on top, wired to the first with `ref()`.
- **Tests** that run against what landed.

## Where to go next

- Split documents into chunks for retrieval: [Chunking](../reference.md#chunking-rag).
- Extract structured fields with an LLM: [LLM transformation models](../reference.md#llm-transformation-models).
- Send the output to MotherDuck or BigQuery instead of a local file:
  [Profiles](../reference.md#profiles).
- Run only part of the graph: [Selectors](../reference.md#selectors).
- Hand the tables to dbt: [Composing with dbt](../reference.md#composing-with-dbt).
