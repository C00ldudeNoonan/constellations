# Export a star map

Turn the entities a project has linked into a 3D map you open in a browser:
one star per concept, sized by how often it is named, joined to the concepts it
is named with. Every option is in the
[star map reference](reference.md#star-map-visualization).

## Build the models the map reads

The map needs one model: an entity-linking model
([`link_entities`](reference.md#entity-linking-to-canonical-identifiers)) that
has run. A relation model
([`extract_relations`](reference.md#relation-extraction)) adds the lines between
stars. Set `include_mention_text: true` on the linking model, or the stars are
labelled with ids until you [name them](#name-and-color-the-stars).

In your own project, run those two models and use their names below. To follow
along without one, scaffold the demo, which has both:

```bash
stel init acme --template demo
cd acme
stel run --select "+entity_relations +system_names"
```

That selection needs no API key, no embedding provider and no download. It
leaves out the demo's search index, whose first build downloads two DuckDB
extensions.

## Export the map

```bash
stel concept-cloud --linking-model entity_links --relation-model entity_relations
```

The last line names the file it wrote:

```text
Wrote concept-cloud artifact (8 concepts) to .../acme/target/star_map/concept_cloud.html
```

## Open it

Open `target/star_map/concept_cloud.html` in a browser. It is one
self-contained file, so it works offline and you can send it to someone. Use a
real browser: the preview panels in some tools do not run WebGL and show
nothing.

Drag to orbit, scroll to zoom, and click a star to see its details. The panel on
the left picks what the colors mean and hides rare concepts or faint lines.

## Name and color the stars

By default a star is named by its most frequent mention, whatever the documents
happen to call it. Point `--names-model` at a model with `canonical_id` and
`display_name` columns to choose the names, and `--dimension` at any column
keyed by `canonical_id` to add a color. The demo's `system_names` model has
both:

```bash
stel concept-cloud --linking-model entity_links --relation-model entity_relations \
  --names-model system_names --dimension class=system_names.class \
  --title "Acme Cloud systems"
```

This replaces the first map. Reload the page and choose `class` under **Color
by** to separate services from datastores. To keep several maps, give each its
own file with `-o target/star_map/<name>.html`.

## Next steps

- Put dates on the map, place stars by meaning, or show who names a concept: see
  [Time axis](reference.md#time-axis),
  [Semantic positions](reference.md#semantic-positions) and
  [Who names a concept](reference.md#who-names-a-concept).
- Read a sentence behind a star:
  [Reach the source](reference.md#reach-the-source).
- Send the same entities and relations to a graph database:
  [Load a graph into Neo4j](load-a-graph-into-neo4j.md).
