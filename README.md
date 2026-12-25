# Constellations

**Context for AI agents, built from your own documents, tested, and served
only to the people allowed to read it.** Constellations, installed and run as
`stel`, turns folders of documents into search indexes an agent reads over
MCP. The inputs can be PDFs, markdown, HTML, email, Google Drive, warehouse
tables, or the agents' own session transcripts. Every stage is declared in
YAML, rebuilt incrementally, and covered by tests. Each answer cites the
passage it came from, and every row is checked against who is asking before
an agent sees it.

```mermaid
flowchart LR
    docs[("your documents<br/><i>files · Drive · GCS · tables</i>")]:::source
    tables["tested tables<br/><i>extract · chunk · link</i>"]:::extraction
    index["search index<br/><i>vector + full text</i>"]:::serve
    mcp["MCP server<br/><i>checks who is asking</i>"]:::serve
    agent(["your agent"])
    transcripts[("agent transcripts")]:::source
    docs --> tables --> index --> mcp --> agent
    agent -. sessions .-> transcripts -. what was missing .-> tables
    classDef source fill:#d9770622,stroke:#d97706,stroke-width:2px
    classDef extraction fill:#10b98122,stroke:#10b981,stroke-width:2px
    classDef transform fill:#8b5cf622,stroke:#8b5cf6,stroke-width:2px
    classDef serve fill:#3b82f622,stroke:#3b82f6,stroke-width:2px
```

The loop at the bottom is where stel is heading. It reads the agents' own
sessions back as a corpus, so you can see what they searched for, what they
read, and what they never found, and then propose the documentation fix.

> **Status: active pure-Python preview.** stel runs on DuckDB, MotherDuck or
> BigQuery, reads local files, GCS and Google Drive, and serves over stdio or
> HTTP. See the [reference](docs/reference.md) for everything it ships.

## Three ways to use it

- **A personal context store.** `stel init mine --template personal` indexes
  a folder of your own notes into one local file and serves it to your own
  agent. It needs no credentials and no network, and a project declared
  personal refuses any target that isn't local. See
  [Start a personal context store](docs/reference.md#start-a-personal-context-store).
- **A group's governed context.** One project publishes a team's documents
  behind an MCP server that filters every row by tenant and grant. It can run
  locally, behind your own proxy or token verifier, or on the FastMCP Gateway.
  A personal project can name that server and search both in one call. See
  [Serve context over MCP](docs/mcp.md). People can also share single notes
  with it: `stel init ours --template group` starts a project that
  [publishes them](docs/reference.md#publish-accepted-shares).
- **Learning from use.** `stel transcripts sync` turns Claude Code and Codex
  sessions into searchable documents that record the context each session
  read. From that corpus, `stel suggest dbt` proposes a `description:` for
  each dbt model the agents keep having to open and read. See
  [Mine agent transcripts](docs/reference.md#agent-transcripts) and
  [Suggest context improvements](docs/reference.md#suggesting-context-improvements).

## What a project looks like

A project is a folder of YAML. Each file declares one model, and models
depend on each other by name, so stel knows the order to build them in and
what a change makes stale:

```mermaid
flowchart LR
    src[("handbook/*.md")]:::source
    raw["raw_documents<br/><i>markdown backend</i>"]:::extraction
    chunks["handbook_chunks<br/><i>recursive chunks</i>"]:::transform
    reg["document_registry<br/><i>agent_context/v1</i>"]:::transform
    ctx["document_chunks<br/><i>agent_context/v1</i>"]:::transform
    emb["chunk_embeddings"]:::transform
    search["handbook_search<br/><i>governed index</i>"]:::serve
    src --> raw --> chunks --> ctx --> emb --> search
    raw --> reg --> ctx
    classDef source fill:#d9770622,stroke:#d97706,stroke-width:2px
    classDef extraction fill:#10b98122,stroke:#10b981,stroke-width:2px
    classDef transform fill:#8b5cf622,stroke:#8b5cf6,stroke-width:2px
    classDef serve fill:#3b82f622,stroke:#3b82f6,stroke-width:2px
```

One model, splitting each page into chunks:

```yaml
# models/handbook_chunks.yml
version: 2
models:
  - name: handbook_chunks
    depends_on: [ref('raw_documents')]
    chunk:
      strategy: recursive
      text_field: body
      chunk_size: 800
    materialization: incremental   # a rebuild re-chunks only changed pages
```

`stel run` builds the models, `stel test` checks them, `stel plan` says what
the next run would reprocess before it costs anything, and `stel mcp serve`
hands the index to an agent. The tutorials build this project step by step.

## Why stel

| | Hand-written RAG code | Managed RAG service | **stel** |
|---|---|---|---|
| Every stage declared and reviewable | ✗ | partial | ✓ |
| Tests on what was extracted | ✗ | ✗ | ✓ |
| Incremental, with cached model calls | DIY | ✓ | ✓ |
| Inspect and swap each stage | ✓ | ✗ | ✓ |
| Per-row authorization at serve time | DIY | partial | ✓ |
| Citations back to the source passage | DIY | partial | ✓ |
| Runs offline on one machine | ✓ | ✗ | ✓ |
| Learns from the agents that use it | ✗ | ✗ | ✓ |

stel won't win on time to first demo, where a managed service does, or on raw
flexibility, where hand-written code does. It wins when the context has to be
**reproducible, tested, and governed**, and has to keep improving.

## What's in the box

- **Sources:** local folders (no symlinks followed), generation-pinned GCS
  objects, Google Drive Docs and Slides, and tables already in the warehouse.
  For SaaS data, an EL tool lands the tables and stel
  [renders them back into documents](docs/saas-context.md).
- **Extraction:** `json`, `markdown`, `pdf`, `html`, `email` and `llm`
  backends. The `llm` backend calls Claude with tool use and caches every
  response.
- **Text and NLP:** chunking, token counts, language detection, encoding
  repair, near-duplicate detection, spaCy entities, entity linking to a
  declared vocabulary or an imported SKOS/OWL ontology, and PII redaction.
- **Embeddings and search:** an offline deterministic provider or Vertex AI.
  Indexes are stored in DuckDB or LanceDB, with vector, full-text and hybrid
  queries, generation-fenced publication, and golden-set evaluations that
  catch a regression.
- **Serving:** an MCP server with a governed `agent_context/v1` contract.
  Grants live in a warehouse relation and are audited, the caller's identity
  can be verified from tokens, and an optional query log records every read.
- **Seeing it:** `stel ui` is a read-only local view of models, lineage, the
  last run, run history, the plan, and a 3D star map of what the corpus is
  about.
- **Classic ML:** count, TF-IDF and hashing features, naive Bayes text
  classification, and offline classification and relation-extraction evals.
- **Checked before anything runs:** strict configuration contracts fail at
  compile time, before source discovery, credentials or any warehouse
  access, with file, line and column in the error.
- **Works with dbt:** `emit-dbt-sources` hands stel's tables to a dbt project,
  and dbt-duckdb can run stel models as Python models. See
  [Compose with dbt](docs/reference.md#composing-with-dbt).

## Install

```bash
uv tool install stel
# Optional extras, as you need them:
uv tool install --reinstall 'stel[mcp,lancedb]'      # serve an index to agents
uv tool install --reinstall 'stel[anthropic]'        # the llm backend
uv tool install --reinstall 'stel[bigquery,gcs,gdrive]'
```

## Quickstart

See the whole thing work first. The `demo` template scaffolds a complete
project with its own documents: a made-up company's postmortems, runbooks,
release notes and support tickets. It needs no API keys and builds into one
DuckDB file. The first build downloads DuckDB's `vss` and `fts` extensions,
and after that it runs offline:

```bash
uvx stel init acme --template demo
cd acme
uvx stel build
```

That extracts the documents, chunks them by section, and links every mention
of a system to the vocabulary declared in `stel_project.yml`. It also
answers a question in plain SQL, publishes a vector and full-text index
inside the warehouse file, and tests all of it. The project's own `README.md`
then walks through search, an incremental rebuild that reprocesses only the
document you changed, the lineage site, the star map, and serving the index
to an agent over MCP.

To build your own, one piece at a time, follow
[Your first pipeline](docs/tutorials/first-pipeline.md), which takes your
files to a tested table in about ten minutes. Then
[From documents to agent context](docs/tutorials/documents-to-agent-context.md)
turns that table into a governed search index an agent queries over MCP.

Seventeen more projects live in [`examples/`](examples/). They cover
invoices, support tickets, RAG chunks, governed SQL chunks, classic text ML,
clustering, a metric-plus-evidence agent, Notion pages landed by an EL tool,
and a Google Drive folder served as governed context.

## Security model

Only run projects you trust: Python transforms and custom tests execute in the
stel process. Project-controlled paths are confined to the project unless an
explicit `external: true` boundary is supported; local source patterns cannot
traverse parents or symlinks. Profiles select destinations and opaque credential
references and must be reviewed as trusted configuration; credential values and
reference names stay out of artifacts and diagnostics. The LLM backend sends
document text to Anthropic using the configured environment variable, and the PII
transform retains non-target input columns unless you explicitly project or
drop them.
`stel clean` removes known local artifacts without resetting a warehouse. See
the [full security notes](docs/reference.md#security-notes) before running
third-party projects or sensitive documents.

## Documentation

The docs are published at **https://stel-docs.vercel.app/**, with search.

- **[Your first pipeline](docs/tutorials/first-pipeline.md)**: from a folder
  of files to a tested, incrementally rebuilt table.
- **[From documents to agent context](docs/tutorials/documents-to-agent-context.md)**:
  chunk, embed and index those files, then serve them to an agent over MCP,
  filtered by who is asking.
- **[Serve context over MCP](docs/mcp.md)**: locally, behind a proxy, or on
  the FastMCP Gateway, with grants and a personal project beside a group
  server.
- **[Reference](docs/reference.md)**: every backend, command and config block.
- **[Agent context contract](docs/architecture/agent-context-v1.md)** and
  **[semantic retrieval architecture](docs/architecture/semantic-retrieval.md)**:
  the contracts serving is built on.
- **[Decision records](docs/adr/README.md)**: numbered records of decisions
  that had a real alternative, and the reason it lost.
- **[Contributing](CONTRIBUTING.md)** and the **[changelog](CHANGELOG.md)**.

## License

[MIT](LICENSE)
