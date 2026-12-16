# ADR-0078: A relation is placed in another dataset by the target, not by the model

- **Status:** accepted
- **Date:** 2026-12-15
- **Prompted by:** #941 (ALE-1038); the consumer is astrolabe ALE-925

## Context

Everything a target wrote went to its one `dataset` / `schema`. A consumer
needs some models and the MCP query log to carry their own grants: agent
session text and the queries people typed, apart from a dataset a metrics
reader must be able to read. The grants are per dataset, per environment, and
managed outside stel.

## Decision

The target's `warehouse` block maps a relation name to a schema:
`relation_schemas`, also spelled `relation_datasets` on BigQuery. The names are
models, and the target's `run_log` and `mcp_query_log` relations. One adapter
lookup (`schema_for`) resolves every table reference, so `ref()`, reads, tests,
logs and serving follow without a change at any call site.

- **Everything holding the relation's rows goes with it:** staging tables,
  `--store-failures` tables and `<model>__<suffix>` side tables.
- **stel's own tables stay in the target's schema:** state, code identity,
  watermarks, the serving ledger and leases, the writer claim. They hold keys
  and hashes, not rows.
- **stel never creates a placed BigQuery dataset.** A new dataset inherits the
  project's grants, which is the thing the placement is there to prevent. A
  missing one, or one in another location, fails when the adapter opens, before
  anything is written. DuckDB and MotherDuck have no per-schema grants to
  change, so the schema is created there.
- **A placement that would move nothing is an error** at profile resolution: an
  unknown name, a search model (it publishes to a retrieval store), an adapter
  without `relation_placement` (Snowflake today), or a model whose name would
  make it follow a placed one.
- **Moving a relation moves no data.** A placed relation is listed only in its
  placed schema, so a model whose table is not there is rebuilt, the rule of
  issue #859. Extraction did not apply that rule and does now.

No identity moves: placement is not part of `code_version`, state scopes, the
warehouse target identity or a search publication. Manifest relation names and
`stel emit-dbt-sources` use the placed schema; dbt sources hold one schema each, so a
placed schema becomes a second source, `<name>__<schema>`.

## Alternatives considered

### A `schema:` key on the model (dbt's shape)

The obvious one, and what a dbt user would try. The dataset differs between
dev, staging and prod and model YAML is target-independent, so it would need
templating or dbt's `<target_schema>_<custom>` concatenation, which cannot name
the consumer's existing `economics_sessions`. It also cannot place a log. A
logical alias in the model, resolved by the profile, adds a level of
indirection for no user who has asked for it.

### A `dataset:` key on each log block

It would give two spellings of one decision, and a placed log needs exactly
the resolution a placed model does.

### Creating the dataset when it is missing

stel already creates the target dataset. For a placed one, creating it would
publish sensitive rows under inherited grants and report success.

### Moving stel's state with the relation

State would follow its rows, but it would need writer claims and migrations in
every placed dataset, and it holds nothing the grants are there to protect.

## Consequences

- **A downstream model is not placed because its parent is.** A model that
  copies a placed model's text into the target's schema does what it was
  declared to do; place it too.
- **The writer claim covers the target's dataset only.** Two targets with
  different datasets that place a relation in the same dataset write one table
  with two states and no mutual exclusion. Give each target its own.
- **Old copies stay.** After a move, drop the tables left in the old schema,
  including any test-failure and side tables. stel no longer lists them.
- `stel plan` reads state, so it reports a moved model as `unchanged` although
  the run will rebuild it. Copy the table to the new schema first, or expect
  the rebuild.
- Retrieval stores, caches and `target/` artifacts are not warehouse relations
  and are not placed.

## Evidence

`tests/test_relation_placement.py` on DuckDB. BigQuery behaviour is covered
with a double; it has not been run against live BigQuery, and the claim that a
new dataset inherits project-level IAM is BigQuery's documented access model,
not something measured here.
