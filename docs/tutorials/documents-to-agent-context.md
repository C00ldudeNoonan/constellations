# From documents to agent context

In this tutorial you take the handbook from
[Your first pipeline](first-pipeline.md), split its pages into chunks, give
each chunk a vector, publish a search index, and serve that index to an AI
agent over MCP. Before the agent sees a chunk, the server checks who is
asking. It takes about fifteen minutes. It needs no API keys and no network:
the embeddings are deterministic stand-ins, and the index is a local LanceDB
directory.

Start in the `handbook` project as the first tutorial left it. By the end it
has five more models:

```mermaid
flowchart LR
    raw["raw_documents"]:::extraction
    chunks["handbook_chunks<br/><i>chunk</i>"]:::transform
    reg["document_registry<br/><i>agent_context/v1</i>"]:::transform
    ctx["document_chunks<br/><i>agent_context/v1</i>"]:::transform
    emb["chunk_embeddings<br/><i>embed</i>"]:::transform
    search["handbook_search<br/><i>governed index</i>"]:::serve
    agent(["an agent, over MCP"])
    raw --> chunks --> ctx
    raw --> reg --> ctx
    ctx --> emb --> search -.-> agent
    classDef source fill:#d9770622,stroke:#d97706,stroke-width:2px
    classDef extraction fill:#10b98122,stroke:#10b981,stroke-width:2px
    classDef transform fill:#8b5cf622,stroke:#8b5cf6,stroke-width:2px
    classDef serve fill:#3b82f622,stroke:#3b82f6,stroke-width:2px
```

## Install the extras

Search indexes need LanceDB, and the server needs the MCP SDK. Reinstall stel
with both:

```bash
uv tool install --reinstall 'stel[mcp,lancedb]'
```

## Split the pages into chunks

An agent asks for passages, not whole files, so the first step is to cut
each page into pieces. Create `models/handbook_chunks.yml`:

```yaml title="models/handbook_chunks.yml"
version: 2

models:
  - name: handbook_chunks
    description: "Each page split into pieces of at most 60 characters"
    depends_on: [ref('raw_documents')]
    chunk:
      strategy: recursive
      text_field: body
      chunk_size: 60
      chunk_overlap: 0
    materialization: full
```

`recursive` splits on paragraphs first, then lines, then words, so a piece
breaks at a boundary where it can. Sixty characters is far too small for real
use. Here it means the on-call page splits into more than one chunk, so you can
see search find the right one. Start real documents at around 800, as in
[Chunking](../reference.md#chunking-rag).

## Describe the chunks for an agent

An agent needs more than text. It needs a stable id to cite, a link back to
the source, the version it read, and who may read it. stel's
`agent_context/v1` contract defines those columns, and the MCP server serves
only search indexes built on models that declare it. The built-in `chunk:`
model can't declare it: its ids are keyed for incremental state, not for
citation. Instead, two short Python transforms project what you have into the
contract. stel's helpers compute every id and fingerprint.

The first writes one row per page. Create `transforms/document_registry.py`:

```python title="transforms/document_registry.py"
from datetime import datetime

import polars as pl

from stel.agent_context import empty_agent_context_frame, project_document_registry_row


def run(deps: dict[str, pl.DataFrame]) -> pl.DataFrame:
    rows = []
    for doc in deps["raw_documents"].iter_rows(named=True):
        extracted_at = datetime.fromisoformat(doc["extracted_at"])
        row = project_document_registry_row(
            text=doc["body"],
            source_system="handbook",
            source_key=doc["source_path"],
            source_version=doc["content_hash"],
            source_uri=doc["source_uri"],
            upstream_unique_id="model.handbook.raw_documents",
            invocation_id="handbook",
            recorded_from=extracted_at,
            ingested_at=extracted_at,
            materialized_at=extracted_at,
            tenant_id="handbook",
            authorization_resolved=True,
        )
        row["title"] = doc["title"]
        row["source_path"] = doc["source_path"]
        rows.append(row)
    schema = {
        **empty_agent_context_frame("document_registry").schema,
        "title": pl.String(),
        "source_path": pl.String(),
    }
    return pl.DataFrame(rows, schema=schema)
```

`tenant_id` and `authorization_resolved` are the access policy. Every page
belongs to the `handbook` tenant, and that policy is final: nothing later
needs to look it up. A caller from another tenant gets nothing.

The second writes one row per chunk and copies its page's policy onto it.
Create `transforms/document_chunks.py`:

```python title="transforms/document_chunks.py"
import polars as pl

from stel.agent_context import empty_agent_context_frame, project_document_chunk_row


def run(deps: dict[str, pl.DataFrame]) -> pl.DataFrame:
    documents = {
        doc["source_path"]: doc for doc in deps["document_registry"].iter_rows(named=True)
    }
    rows = []
    for chunk in deps["handbook_chunks"].iter_rows(named=True):
        document = documents[chunk["source_path"]]
        row = project_document_chunk_row(
            document,
            chunk_index=chunk["chunk_index"],
            text=chunk["text"],
            upstream_unique_id="model.handbook.handbook_chunks",
            invocation_id="handbook",
            chunker_identity="recursive:60:0",
        )
        row["title"] = document["title"]
        rows.append(row)
    schema = {**empty_agent_context_frame("document_chunks").schema, "title": pl.String()}
    return pl.DataFrame(rows, schema=schema)
```

Chunks find their page through `source_path`, which both upstream models
carry. Each frame is built from the contract's schema rather than inferred
from the rows. That way a column that happens to be empty in every row still
has the right type.

Now declare the two models. Create `models/document_registry.yml`:

```yaml title="models/document_registry.yml"
version: 2

models:
  - name: document_registry
    description: "One agent_context/v1 row per handbook page"
    depends_on: [ref('raw_documents')]
    transform:
      type: python
      module: transforms.document_registry
    agent_context:
      contract: agent_context/v1
      grain: document_registry
    fields:
      - {name: title, data_type: string}
      - {name: source_path, data_type: string}
    materialization: full
```

And `models/document_chunks.yml`:

```yaml title="models/document_chunks.yml"
version: 2

models:
  - name: document_chunks
    description: "One agent_context/v1 row per chunk"
    depends_on: [ref('document_registry'), ref('handbook_chunks')]
    transform:
      type: python
      module: transforms.document_chunks
    agent_context:
      contract: agent_context/v1
      grain: document_chunks
    fields:
      - {name: title, data_type: string}
    materialization: full
    tests:
      - unique: context_id
```

`agent_context:` is the claim. stel checks every row these transforms return
against the contract, and fails the run if one doesn't fit.

## Give each chunk a vector

Create `models/chunk_embeddings.yml`:

```yaml title="models/chunk_embeddings.yml"
version: 2

models:
  - name: chunk_embeddings
    description: "A vector for every chunk"
    depends_on: [ref('document_chunks')]
    embed:
      provider: deterministic
      model: deterministic-v1
      text_field: text
      id_field: context_id
      vector_field: embedding
      dimensions: 8
    materialization: full
```

The `deterministic` provider derives each vector from a hash of the text. It
runs offline and gives the same answer every time, but it knows nothing about
meaning. So in this tutorial you search by keyword. Swap in a real provider,
such as Vertex AI (see [Embedding models](../reference.md#embedding-models)),
and the same index answers questions by meaning too.

## Publish a search index

Search indexes live in a retrieval store, which the profile names. Replace
`profiles.yml` with:

```yaml title="profiles.yml"
handbook:
  target: dev
  outputs:
    dev:
      warehouse:
        type: duckdb
        path: ./target/stel.duckdb
        schema: handbook
      retrieval:
        default: local
        stores:
          local:
            type: lancedb
            path: ./target/lancedb
```

Then declare the index, `models/handbook_search.yml`:

```yaml title="models/handbook_search.yml"
version: 2

models:
  - name: handbook_search
    description: "Search over the handbook, for people and agents"
    depends_on: [ref('chunk_embeddings')]
    materialization: incremental
    search:
      access: governed
      store: local
      collection: handbook
      id_field: context_id
      document_id_field: document_id
      chunk_id_field: chunk_id
      text_fields: [text]
      return_text_fields: [text]
      vector:
        field: embedding
        dimensions: 8
        metric: cosine
        embedding: inherit
      full_text:
        fields: [text]
      attributes:
        - {name: tenant_id, data_type: string, filter_role: policy}
        - {name: title, data_type: string, returned: true}
      display_fields: [title]
      query:
        modes: [vector, text, hybrid]
```

`access: governed` is what makes this agent context rather than a plain
index. `tenant_id` is marked as a `policy` attribute: every query is filtered
on it, and the caller never sets the filter. The value comes from the caller's
trusted identity. `title` is returned with each hit, so the agent can say which
page it read.

## Build it

```bash
stel run
stel test
```

The run builds the five new models. `raw_documents` skips both pages, since
neither has changed since the first tutorial. `handbook_chunks` ends with 5
rows: on-call splits into three pieces and onboarding into two, at the
paragraph breaks.
`handbook_search` indexes all five. All five tests pass: the first tutorial's
four, and `document_chunks`' unique `context_id`.

## Try to search it yourself

```bash
stel search --model handbook_search --query escalate --mode text
```

stel refuses:

```text
Error: Governed search indexes fail closed without trusted policy filters; the calling service must supply the authorization context
```

That's the point of a governed index. A query has to come with an identity,
or stel won't run it. The CLI has none to offer. The MCP server does.

## Serve it to an agent

The MCP server runs over stdio: the client starts it as a child process and
talks to it over stdin and stdout. Because the person running the process is
the caller, the identity comes from the environment the client starts it
with. Add this to your MCP client's configuration (Claude Desktop, Claude Code
and most other clients accept this shape). Replace `/path/to/handbook` with the
project's absolute path:

```json
{
  "mcpServers": {
    "handbook": {
      "command": "stel",
      "args": ["--project-dir", "/path/to/handbook", "mcp", "serve"],
      "env": {
        "STEL_MCP_PRINCIPAL_ID": "me",
        "STEL_MCP_TENANT_ID": "handbook"
      }
    }
  }
}
```

Restart the client. The server offers the agent five read-only tools. The
agent calls `list_context_models` and finds `handbook_search`. Ask the agent
when a page should be escalated, and it calls `search_context` with
`{"model": "handbook_search", "query": "escalate", "mode": "text"}`. The top
hit, abridged, is:

```json
{
  "rank": 1,
  "snippet": "Escalate after fifteen minutes.",
  "citation": {"source_uri": "file:///path/to/handbook/data/docs/on-call.md", "chunk_index": 1},
  "attributes": {"title": "On-call"}
}
```

That is one chunk of the on-call page, with the file it came from and its
position in that file. The hit carries ids as well: `context_id` and
`document_version_id`. With those, the agent can call `get_document` to read
the whole page, or `get_context_lineage` to see which models produced the
chunk.

This is what happened on the way:

```mermaid
sequenceDiagram
    participant A as Agent
    participant S as stel mcp serve
    participant I as handbook_search
    Note over S: the caller is STEL_MCP_PRINCIPAL_ID<br/>in tenant STEL_MCP_TENANT_ID
    A->>S: search_context("escalate")
    S->>I: search, filtered on the caller's tenant
    I-->>S: matching chunks
    S->>S: check each row's policy again
    S-->>A: hits, each with a citation and ids
```

Change `STEL_MCP_TENANT_ID` to `elsewhere` and restart: the same search
returns no results. The index holds the same rows, but none of them belong to
that tenant. The server filters the search on the caller's tenant, then checks
each row again before returning it.

## What you built

- A **chunk model** that cuts each page into retrievable pieces.
- Two **contract transforms** that give every page and chunk a stable id, a
  source, a version and an access policy.
- An **embedding model** and a **governed search index** over the chunks.
- An **MCP server** that serves that index to an agent, filtered by who is
  asking.

## Where to go next

- The same shape over your own notes, ready-made:
  [A personal context store](../reference.md#start-a-personal-context-store).
- Serve many callers over HTTP, with verified tokens:
  [Serving over a network](../mcp.md#serving-over-a-network).
- Why the contract exists and what each column means:
  [Agent context contract](../architecture/agent-context-v1.md).
- Tune the index: approximate search, filters, freshness:
  [Search indexes](../reference.md#search-indexes-local-proof-of-concept).
