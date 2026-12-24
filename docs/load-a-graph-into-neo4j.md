# Load a graph into Neo4j

Export the entities and relations a project extracted, then load them into
Neo4j as nodes and relationships. The file formats, the columns and what counts
as an edge are in the [graph export reference](reference.md#graph-export).

You need a Neo4j database with the
[APOC plugin](https://neo4j.com/docs/apoc/current/installation/), and
`apoc.import.file.enabled=true` in its `apoc.conf` so APOC may read local files.

## Build the models the graph reads

The export needs two models that have run: an entity-linking model
([`link_entities`](reference.md#entity-linking-to-canonical-identifiers)) for
the nodes and a relation model
([`extract_relations`](reference.md#relation-extraction)) for the edges.

In your own project, run them and use their names below. To follow along
without one, scaffold the demo, which has both:

```bash
stel init acme --template demo
cd acme
stel run --select "+entity_links +entity_relations"
```

That selection needs no API key, no embedding provider and no download.

## Export the graph

```bash
stel graph-export --linking-model entity_links --relation-model entity_relations \
  --entity-name system -o target/graph
```

```text
Wrote graph (29 documents, 47 node rows, 6 edges, 3 relations skipped) to target/graph: 29 shards written, 0 unchanged, 0 removed
```

`--entity-name` says what kind of thing the entities are, and it is part of
every node's id. Use the name your governed metrics and context models use, or
the ids [will not join to them](reference.md#node-ids-join-to-governed-metrics).
The skipped relations are the ones that
[do not become an edge](reference.md#what-becomes-an-edge): here, two mentions
of the same system.

## Join the shards

The export writes one pair of small files per document, under
`target/graph/nodes/` and `target/graph/edges/`. Each is JSON Lines, so they
join end to end into two files, which saves loading them one at a time:

```bash
mkdir -p target/neo4j
find target/graph/nodes -name '*.jsonl' -exec cat {} + > target/neo4j/nodes.jsonl
find target/graph/edges -name '*.jsonl' -exec cat {} + > target/neo4j/edges.jsonl
```

Copy both files into a `graph` folder under Neo4j's import directory, which is
`import/` in a default installation and the
[`server.directories.import`](https://neo4j.com/docs/operations-manual/current/configuration/file-locations/)
setting elsewhere.

## Load the nodes, then the edges

Run these statements in Neo4j Browser or `cypher-shell`, in this order: an edge
whose nodes are not there yet is silently dropped. stel's tests check that the
statements read columns the export writes, but they run no database, so treat
the statements as a starting point:

```cypher
CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.entity_id IS UNIQUE;

CALL apoc.load.json('file:///graph/nodes.jsonl') YIELD value
MERGE (n:Entity {entity_id: value.entity_id})
SET n.canonical_id = value.canonical_id, n.entity_namespace = value.entity_namespace,
    n.class = value.class, n.class_ancestors = value.class_ancestors;

CALL apoc.load.json('file:///graph/edges.jsonl') YIELD value
MATCH (s:Entity {entity_id: value.subject_entity_id}),
      (o:Entity {entity_id: value.object_entity_id})
CALL apoc.merge.relationship(s, toUpper(value.relation_type),
  {relation_id: value.relation_id},
  {document_id: value.document_id, extractor: value.extractor,
   extractor_version: value.extractor_version, method: value.method,
   confidence: value.confidence, directed: value.directed}, o) YIELD rel
RETURN count(rel);
```

An entity linked in several documents has a row for each. The merge on
`entity_id` makes them one node, so the demo's 47 node rows become 8 nodes.

## Check what loaded

```cypher
MATCH (a:Entity)-[r]-(b:Entity)
WHERE a.canonical_id < b.canonical_id
RETURN a.canonical_id, type(r), b.canonical_id, r.document_id;
```

The demo has six relationships, all `CO_OCCURS_WITH`, and each names the
document it came from. The pattern has no arrow because co-occurrence has no
direction: such a relation is stored once, whichever way round.

## Load again after a change

Run the export, join and load steps again. The export rewrites only the
documents that changed. The load merges, so repeating it adds no duplicates, but
it also removes nothing: a relationship whose document left the project stays in
Neo4j. For an exact copy, load into an empty database.

## Other stores

- For a [Graphiti](reference.md#graphiti-records) store on Neo4j, export with
  `--format graphiti` and let `stel graph-load` do the loading. No APOC, joining
  or Cypher is needed.
- For a triple store, export [JSON-LD or Turtle](reference.md#json-ld-and-turtle).
- To look at the same entities without a database, see
  [Export a star map](export-a-star-map.md).
