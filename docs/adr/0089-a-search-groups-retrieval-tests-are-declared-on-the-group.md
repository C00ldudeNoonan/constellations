# ADR-0089: A search group's retrieval tests are declared on the group

- **Status:** accepted
- **Date:** 2026-12-24
- **Prompted by:** #1069

## Context

[ADR-0037](0037-a-segmented-search-group-declares-its-partitions.md) requires a
group's recall and latency to be compared with the monolithic index on held-out
questions before the group replaces it. Nothing could run that comparison:
`retrieval_tests:` is a field of a `search:` model, a group is an entry in
`stel_project.yml`, and `stel eval` walked models only. It could score one
member, never the fused group.

## Decision

**A group's `retrieval_tests:` are declared on its `search_groups:` entry**, in
the grammar a search model uses. The compiler checks them with the rest of the
group: the golden set is a known model that is not an index, each member has a
`document_id_field`, the mode is one the members declare, and
`granularity: document` is written out. A group fuses documents, so `record` is
refused, and so is leaving the field to its `record` default: one block then
means the same thing on a group and on the monolith beside it.

**Eval calls the function the MCP server calls**, `_search_group`, with the
members taken from the project it has just compiled, not from
`target/manifest.json`. The function refuses a manifest that differs from the
project, and admission refuses a member published under other settings, so the
two sources cannot rank differently.

**Both sides are asked the same request.** The document-grain loop that asks for
four times the deepest cutoff is used unchanged for a group. Each golden set is
read once per command, so both sides answer the same rows even if its model is
rebuilt meanwhile.

**Latency is what a running server would show.** Each test runs on one
`SearchSession`, and a query's latency is the wall clock of its requests less
compilation, opening the store and connecting to the warehouse. A second session
for the second side keeps it from inheriting the first side's open store.

**What reaches the artifacts.** `retrieval_eval.json` version 4 gives each query
its `latency_ms`, `requests` and `members_searched`, and a group result a
`group` block: group version, `max_fanout`, the fewest and most members a query
searched, and each member's bounds and the generations that answered. More than
one generation means the member was republished during the test.
`retrieval_compare.json` version 3 carries the same block and latency per side;
a group has no code of its own, so its `code_version` is null and each member
has one. `--max-group-fanout` is a flag with the server's default of 16, and a
query past it fails the evaluation.

**A group is selected by its name only.** It is not a DAG node, so a tag, a
`kind:` or a `+` never reaches it.

## Alternatives considered

### Declare the tests on one member

No new grammar. Ruled out because `retrieval_tests` on a member already means
"score this member", which holds one slice of the corpus. The same block would
change meaning with group membership, and which member carries it is arbitrary.

### Let a group borrow the monolith's tests

A `compare_with: <model>` key would keep one copy of the block and could not
drift. Ruled out because the group has to be scored after the monolith is
deleted, which is the point of replacing it. A drifted copy is caught instead:
`--compare` refuses sides whose tests, golden set, cutoffs or grain differ.

### Make the group a model

A `ModelConfig` with `search_group:` would inherit selectors, tests and the DAG.
Ruled out because ADR-0037 placed the group in the project file, and a model
that builds nothing would need an exception in every command that runs models.

### Read members from the compiled manifest

It is what the MCP server reads. Ruled out because `stel eval` needs no manifest
for a search model, and it would add a "recompile first" failure without
changing any answer.

### Ask a group for only the deepest cutoff

Its result is already interleaved by document, so four times the depth is not
needed to fill the ranking. Ruled out because the request size sets how many
candidates each index considers: the monolith would search deeper than the
group's members, and the delta would measure that.

## Consequences

- The comparison ADR-0037 asks for is
  `stel eval --compare '<monolith> <group>'`. Nobody has run it on a live index
  yet; that needs credentials and is a separate piece of work.
- The golden set is not an upstream of a group, so `stel run --select` on the
  members does not build it. Select it by name.
- Publishing a member does not print the "golden set has not been run" line for
  its group's tests; that line covers a model's own.
- Search-model scores are unchanged. Their evaluation now compiles the project
  once per test rather than once per query.
- Tests are not part of the serving manifest or the group version, so adding one
  never asks for a republish.
