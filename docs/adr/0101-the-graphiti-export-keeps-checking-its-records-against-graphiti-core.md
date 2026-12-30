# ADR-0101: The Graphiti export keeps checking its records against graphiti-core

- **Status:** accepted; confirms 0065
- **Date:** 2026-12-26
- **Prompted by:** #1106 (ALE-1245)

## Context

`stel graph-export --format graphiti` builds its records as plain dicts, then
passes each one through `to_model`, the loader's own conversion, before it
writes anything (ADR-0065). That check is the only reason the export needs the
`graphiti` extra.

#1106 proposed dropping it: the export would write without graphiti-core, a CI
test would check every record kind through `to_model`, and `stel graph-load`
would stay as it is. That is safe if the loader refuses a drifted model before
it writes to the store. We tested that.

Measured on 2026-12-26 with the locked graphiti-core, on the two-document
export in `tests/test_graph_graphiti.py` and a driver that records queries:

- **The loader does not refuse first.** It converts and saves one record at a
  time. We gave one model at a time a new required field, as a graphiti-core
  release could, and counted the records already sent when the load failed:

  | Model that drifted | Export today | Records sent before the load refused |
  |---|---|---|
  | `EntityNode` | refused, no files | 0 |
  | `EpisodicNode` | refused, no files | 2 |
  | `EpisodicEdge` | refused, no files | 3 |
  | `EntityEdge` | refused, no files | 5 |

  The load's error says the store holds part of the document, and nothing in
  stel removes it. The test export is small: a model that rejects only some
  values could fail after many complete documents.
- **The check does not change the shards.** With `to_model` replaced by a
  no-op, every file was byte-identical.
- **The check is cheap to run and dear to install.** It takes about 6
  microseconds a record. Importing graphiti-core's models adds about 2.3
  seconds and loads `openai`, `numpy` and `neo4j`. The extra adds 23 packages,
  about 74 MB installed on Windows beside a 309 MB base.

## Decision

**The export keeps validating through `to_model`, and keeps needing the
`graphiti` extra.** No code changes.

When the export and the load run from the same install, which is the documented
path, a drifted model fails the export with no file written and the store
untouched. A CI test cannot replace that: CI checks the locked graphiti-core,
the extra has no upper bound, and a user's version can be newer.

## Alternatives rejected

- **Write without graphiti-core, check in CI, leave the loader alone.** The
  proposal as filed. Drift that CI has not seen would first show up as a partly
  written store.
- **Validate only when graphiti-core happens to be installed.** The same command
  would give a different guarantee depending on an unrelated install, with
  nothing in the output to say which.

## Consequences

- An environment that only exports still installs the extra.
- The guarantee covers one install. An export loaded by a different
  graphiti-core version can still fail part way; a load is idempotent, so it can
  be rerun once the versions agree.
- The check misses one kind of drift. graphiti-core's models ignore unknown
  fields, so an optional field it renames or removes is dropped without an
  error, at export and at load alike. **Closed by #1148:** both commands now
  compare the fields stel writes with the installed models' fields first, and
  refuse. #1148 also gave the extra an upper bound, `<1`: graphiti-core 1.0
  removed the models' `save`, so `stel graph-load` cannot use it and refuses it
  before reading the export. The export still accepts it, as it never saves.
- **Revisit if the loader checks first.** If `stel graph-load` validated every
  record of an export before its first write, the reason above would be gone and
  the export could drop the extra. #1106 kept the loader out of scope, so that
  is a separate decision. Its cost is a second read of every shard.
