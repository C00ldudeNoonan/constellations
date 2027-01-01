# Architecture decision records

Numbered, append-only records of decisions that had a real alternative.
`docs/architecture/` holds the larger accepted designs; these hold the
narrower "why not the other thing" calls that otherwise live only in commit
history (issue #311).

## Index

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-degraded-serving-and-fail-closed-recovery.md) | A failed publish keeps serving its live generation; recovery fails closed | accepted; amended by 0003, 0016 |
| [0002](0002-vector-search-mode-is-an-index-build.md) | Switching `exact` <-> `approximate` is an index build, not a whole-index invalidation | accepted; amended by 0003 |
| [0003](0003-reader-safe-online-publication.md) | Online changes use private generations, append writes, and reader-aware retirement | accepted; amended by 0004, 0016 |
| [0004](0004-seed-private-generation-from-store.md) | An index-only change fills its private generation from the store, not the warehouse | accepted |
| [0005](0005-re-entry-unit-is-the-existing-checkpoint.md) | Re-entry resumes from each step's existing checkpoint; no phase ledger, no activate command | accepted; amended by 0017 |
| [0006](0006-saas-context-is-landed-then-rendered.md) | SaaS context is landed by an EL tool and rendered by stel; no first-party connectors | accepted |
| [0007](0007-native-drive-files-carry-a-change-token.md) | Native Drive files carry a change token named as such, never a fake content hash | accepted |
| [0008](0008-reprocess-guard-defaults-to-fail.md) | Paid models refuse an unannounced reprocess by default; the guard reads the plan, not per-stage state | accepted |
| [0008](0008-mcp-hits-carry-declared-attributes.md) | A returnable attribute is additive within `mcp_context/v1`, not a v2 | accepted |
| [0009](0009-serving-holds-the-warehouse-when-the-adapter-allows.md) | The serving session holds its warehouse connection only when the adapter says one may outlive a request | accepted; amended by [0084](0084-a-served-duckdb-index-blocks-a-run-and-the-run-is-refused.md) |
| [0010](0010-warehouse-identity-is-a-granted-attribute.md) | The warehouse identity a governed read runs as is a granted attribute, resolved per subject; missing or ambiguous is a refusal | accepted |
| [0011](0011-an-entitlement-interval-is-one-row-and-one-attribute.md) | An entitlement interval is one row, one attribute, and never a one-sided bound | accepted |
| [0012](0012-native-failure-detail-goes-to-an-operator-named-file.md) | The native detail behind a sanitized failure goes to a file the operator named, never to a log level | accepted; amended by [0014](0014-a-debug-switch-owns-its-destination.md), [0020](0020-a-native-panics-stderr-write-is-documented-not-intercepted.md) |
| [0013](0013-a-merge-page-is-bounded-by-bytes-in-the-store.md) | A merge page is bounded by bytes, in the store, before it is sent — `batch_size` keeps counting rows | accepted |
| [0014](0014-a-debug-switch-owns-its-destination.md) | A debug switch owns its own destination, and marks the records it is for | accepted |
| [0015](0015-a-sync-watermark-needs-two-independent-signals.md) | A sync watermark needs two independent signals — cheap state, and an authoritative content fingerprint — not one | accepted |
| [0016](0016-an-interrupted-in-place-write-keeps-its-generation-when-the-store-says-so.md) | A failed in-place publish keeps its generation when the store promises interrupted writes leave it sound; readers stay excluded by status | accepted |
| [0017](0017-an-operator-may-activate-a-complete-generation-from-its-state.md) | An operator may activate a physically complete generation from its recorded state, re-stamped, without re-reading the corpus | accepted |
| [0018](0018-a-resume-drops-its-indices-and-rebuilds-once.md) | A resumed generation drops its indices and rebuilds them once, as a fresh build already does | accepted |
| [0019](0019-recovery-skips-confirmation-only-for-a-provably-dead-local-owner.md) | The publish claim records its holder and a heartbeat; recovery skips the confirmation only for a provably dead owner on this host, and never acts on heartbeat age | accepted |
| [0020](0020-a-native-panics-stderr-write-is-documented-not-intercepted.md) | A native panic's stderr write is outside the sanitizer and is documented, not intercepted; the store still sanitizes what Python sees | accepted; amends 0012 |
| [0021](0021-an-index-behind-on-rows-is-extended-not-retrained.md) | An index behind on rows is extended over the new rows; a rebuild is for an index that has to change shape | accepted |
| [0022](0022-a-schema-probe-is-never-cached-and-a-missed-column-fails-the-run.md) | A schema probe is never answered from a cache, and a column it missed fails the run instead of being dropped | accepted |
| [0023](0023-a-keyed-warehouse-read-is-segmented-and-pinned-to-one-instant.md) | A keyed warehouse read is segmented and pinned to one instant, and resumes from its last completed segment | accepted |
| [0024](0024-a-forced-reprocess-ignores-incremental-state-rather-than-clearing-it.md) | A forced reprocess reads incremental state and declines to skip on it, rather than clearing it | accepted; amends 0022 |
| [0025](0025-a-declared-entity-scope-filters-after-retrieval-and-reports-what-it-excluded.md) | A declared entity scope filters after retrieval and reports what it excluded | accepted |
| [0026](0026-embedding-reuse-is-keyed-by-content-and-fetched-by-id.md) | Embedding reuse is keyed by content and fetched by id | accepted |
| [0027](0027-a-pruned-merge-proves-no-matched-row-lies-outside-the-batch.md) | A pruned incremental MERGE first proves no matched row lies outside the batch's layout values; the reuse read is scoped to the rows it fetches | accepted |
| [0028](0028-the-serving-catalog-reads-the-declaration-the-artifact-was-compiled-with.md) | The serving catalog reads the declaration the artifact was compiled with, not the live project file; the manifest carries it and moves to v3 | accepted; resolves 0025's known limitation |
| [0029](0029-a-store-identity-is-declared-not-derived-from-its-location.md) | A retrieval store's identity may be declared, so a store can move without reading as one that never published | accepted |
| [0030](0030-a-store-mirror-is-a-byte-copy-synced-by-a-reader.md) | A store mirror is a byte copy of each Lance table, synced after activation by a query-lease reader; a failed sync fails the model, not the publication | accepted |
| [0031](0031-a-concept-cloud-reaches-the-source-through-a-loopback-server.md) | A concept cloud reaches the source through a loopback server serving the artifact same-origin, not a token baked into it | accepted |
| [0032](0032-a-served-indexs-age-is-the-activation-it-serves.md) | A served index is dated by the activation of the generation it serves, read from the ledger per request, not by the latest run artifact | accepted |
| [0033](0033-an-embedding-is-cached-locally-by-text-and-a-plan-is-priced-from-history.md) | Every embedding a provider returns is cached locally by text and configuration before its window publishes; `stel plan` prices rows from the run log's cost per provider row | accepted |
| [0034](0034-a-run-over-its-cost-threshold-asks-and-refuses-without-a-terminal.md) | A run whose projected provider cost is over the target's `confirm_cost_above_usd` asks at a terminal and refuses without one; `--full-refresh` and `--accept-reprocess` do not release it | accepted |
| [0035](0035-session-query-pins-drain-without-expiring-readers.md) | Remote serving sessions share durable query pins and drain cooperatively; a clock never revokes a running reader | accepted |
| [0036](0036-hybrid-search-fuses-documents-not-chunks.md) | Hybrid search fuses documents, at the rank of their best chunk, and interleaves their chunks back out; RRF's constant and equal weights stay | accepted |
| [0037](0037-a-segmented-search-group-declares-its-partitions.md) | A segmented search group declares partition bounds and pins every selected member | accepted for the publish half; query half proposed |
| [0038](0038-embedding-publication-overlap-is-opt-in.md) | Embedding can overlap the next provider window with publication when explicitly enabled; chunk stays serial until measured | accepted |
| [0039](0039-array-filters-publish-without-a-scalar-index.md) | Array filters publish without a scalar index; array sorting and deterministic index argument failures are refused early | accepted |
| [0040](0040-mcp-array-filters-use-explicit-overlap.md) | MCP array filters expose the search core's explicit overlap operator rather than translating scalar `in` | accepted |
| [0041](0041-a-token-packing-rejection-reports-tuning-rather-than-retrying.md) | A recognized Vertex aggregate token-limit rejection reports safe tuning guidance without issuing unreserved split retries | accepted |
| [0042](0042-anthropic-structured-output-is-native-json.md) | Anthropic single and batch requests use native JSON output and opt into a service-selected sampling default | accepted |
| [0043](0043-relation-evaluation-scores-distinct-facts-and-retains-unresolved-predictions.md) | Relation evaluation scores distinct canonical facts and keeps unresolved predictions in precision | accepted |
| [0044](0044-vocabulary-sources-resolve-before-execution.md) | Vocabulary sources resolve to bounded snapshots before code identity or execution; warehouse-backed compile requires access | accepted |
| [0045](0045-warehouse-rows-can-stay-in-memory.md) | Warehouse rows can be extracted in memory with an explicit backend | accepted |
| [0046](0046-class-ancestry-is-a-compiled-declaration.md) | Class ancestry is a compiled declaration shared by relation checks, MCP and concept clouds | accepted |
| [0047](0047-source-deletion-approval-binds-the-discovered-snapshot.md) | Approval for source deletion binds the discovered snapshot and prior state | accepted; amended by 0048 |
| [0048](0048-bigquery-writers-hold-a-non-expiring-claim.md) | BigQuery writers hold a non-expiring claim across discovery and publication | accepted; amends 0047 |
| [0049](0049-context-assembly-is-an-offline-experiment-before-serving-policy.md) | Context assembly is evaluated on frozen governed evidence before changing serving policy | accepted |
| [0050](0050-a-backend-identity-covers-the-options-it-reaches.md) | A backend's identity covers the options definitions it reaches, not the whole options module | accepted |
| [0051](0051-warehouse-native-vector-search-is-a-query-time-read-not-a-retrieval-store.md) | Warehouse-native vector search is a query-time read over the embeddings table, not a `RetrievalStore`; a `bigquery` store is deferred | accepted |
| [0052](0052-embed-reads-its-upstream-in-the-targets-layout-order.md) | Embed reads its upstream in the target's partition-then-cluster order, through an `ordered_tabular_reads` adapter capability, so the pruned MERGE and reuse read-back prune | accepted |
| [0053](0053-a-restamp-records-that-a-version-change-left-the-output-unchanged.md) | `stel adopt` restamps state when a version change left output unchanged; plan names the moved identity field; releases are gated on identity | accepted |
| [0054](0054-ml-scores-locally-a-remote-scorer-is-not-yet-an-ml-provider.md) | `ml:` scores locally; a remote scorer (a Vertex custom prediction endpoint) is not yet an `ml:` provider, and not an `InferenceProvider` either | accepted |
| [0055](0055-graph-export-is-a-cli-over-per-fact-edges.md) | Graph export is a `stel graph-export` CLI writing JSON Lines, one edge per extracted fact, with nodes keyed by the agent-context `entity_id` and `entity_name` required | accepted |
| [0056](0056-supersession-is-a-full-step-over-the-relation-table.md) | Supersession is a `full` step over the relation table and entity links, not part of the incremental extractor; `functional: true` is declared on the relation type; graph export carries validity as schema v2 | accepted |
| [0057](0057-an-ontology-import-is-an-allow-list-resolved-at-load.md) | An ontology import is a required, ordered allow-list resolved into `vocabularies:`, `classes:` and `relations:` at load; links outside it are not followed, and ambiguity fails rather than picks | accepted |
| [0058](0058-bigquery-writer-recovery-requires-quiescence.md) | A stopped BigQuery writer claim can be recovered after accounting for outstanding API requests and verifying terminal jobs | accepted, amends 0048 |
| [0059](0059-scoped-embeddings-bound-warehouse-vector-reuse.md) | Scoped embedding runs bound warehouse vector reads by the filter and input window | accepted |
| [0060](0060-language-detection-stays-on-langdetect.md) | Language detection stays on langdetect behind the `text` extra; py3langid, lingua and fasttext were weighed and lost on footprint | accepted |
| [0061](0061-graph-export-is-incremental-by-document-shards.md) | Graph export is incremental by per-document shards with a manifest fingerprint; both reads stream ordered by document, and a vanished document is swept after a successful read, the way a stale key is | accepted, amends 0055 |
| [0062](0062-search-results-are-lean-by-default-and-that-is-a-v2.md) | Lean search results are the default, and that is `mcp_context/v2` | accepted |
| [0063](0063-graph-export-rdf-is-a-shard-format-behind-the-rdf-extra.md) | Graph export RDF (JSON-LD, Turtle) is a shard format behind the `rdf` extra with `urn:` identifiers, one format per directory, rdflib imported only when serializing | accepted, amends 0055 and 0061 |
| [0064](0064-nlp-providers-register-declared-capabilities-and-languages-route-explicitly.md) | NLP providers register declared capabilities and languages through a registry (built-in and entry point), and language routing is an explicit project mapping with fail/skip/fallback policies, not environment-chosen models or vendor branches | accepted |
| [0065](0065-graph-export-graphiti-is-a-record-format-with-a-loader-behind-the-graphiti-extra.md) | Graph export for Graphiti is a record format with a loader (`graph-load`) behind the `graphiti` extra; valid time in the file, transaction time stamped at load | accepted, amends 0055, 0061 and 0063; confirmed by 0101 |
| [0066](0066-built-in-adapters-and-stores-resolve-by-type-on-first-use.md) | Built-in warehouse adapters and retrieval stores resolve by type on first use, and what validation checks lives in modules that import no implementation, so reading a project imports no dataframe library and only the active adapter | accepted |
| [0067](0067-summary-pages-are-an-offline-experiment-and-adoption-is-deferred.md) | Summary pages are evaluated offline on frozen governed evidence; a `page:` model type is deferred until a reviewed held-out run | accepted |
| [0068](0068-variant-selection-is-an-offline-library-and-adoption-is-deferred-to-a-live-run.md) | Variant selection by quality, cost and latency is an offline library over supplied evidence with a frozen-selection holdout and a reviewable diff; adoption of any live result is deferred until a reviewed benchmark exists | accepted |
| [0069](0069-entity-neighborhoods-are-served-from-a-declared-edge-grain-authorized-per-context.md) | Entity neighborhoods are served from a declared `context_entity_edges` grain whose every edge names the context that asserts it, and an edge is returned and walked only when the caller may read that context | accepted |
| [0070](0070-the-reprocess-guard-finds-a-cross-selection-rekey-by-comparing-ids-at-run-time.md) | The reprocess guard finds a cross-selection re-key by comparing an embed model's published ids with its upstream's at run time, not by a recorded fingerprint or a new-id threshold | accepted |
| [0071](0071-grants-bind-a-rows-tenant-and-groups-whether-or-not-the-index-declares-them.md) | Under grants, a row's `tenant_id` and `access_groups` bind whether or not the index declares them | accepted |
| [0072](0072-precision-at-k-divides-by-k-not-by-the-results-returned.md) | `precision@k` divides by k, not by the number of results returned | accepted |
| [0073](0073-search-filters-are-normalised-once-before-either-store-sees-them.md) | Search filters are normalised once, before either store sees them | accepted |
| [0074](0074-motherduck-is-single-writer-by-operator-discipline.md) | MotherDuck gets no writer claim; one writer per database is the operator's discipline | accepted |
| [0075](0075-the-snowflake-adapter-declares-only-what-a-live-account-has-shown.md) | The Snowflake adapter declares only what a live account has shown; a scoping record | proposed |
| [0076](0076-the-operator-web-ui-is-a-read-only-loopback-server-over-artifacts-and-a-run-event-file.md) | The operator web UI is a read-only stdlib loopback server over `target/` artifacts and a versioned run-event file; it never starts a run or reads the warehouse by default; a scoping record | accepted; amended by [0086](0086-stel-ui-previews-a-models-rows-behind-a-flag-through-the-adapter.md) and [0092](0092-stel-ui-draws-agent-sessions-from-the-landing-directory-behind-a-flag.md) |
| [0077](0077-the-base-install-is-the-core-engines-and-a-first-party-replacement-never-touches-a-security-sensitive-parser.md) | The base install is the core engines only, and a first-party replacement never stands in for a security-sensitive parser or verifier | accepted |
| [0078](0078-a-relation-is-placed-in-another-dataset-by-the-target-not-the-model.md) | A model or log is placed in another dataset by the target's `relation_datasets`, not by model YAML; state stays with the target and stel never creates a placed BigQuery dataset | accepted |
| [0079](0079-stel-ui-names-a-star-maps-sentence-endpoint-by-the-pages-own-path.md) | `stel ui` names a star map's sentence endpoint by the page's own path, behind `--sentences` | accepted |
| [0080](0080-the-docs-site-is-mkdocs-material-over-the-github-markdown.md) | The docs site is MkDocs Material built from the GitHub Markdown in place; a build hook rewrites its links, and nothing is copied into a site-only tree | accepted; generator superseded by 0081 |
| [0081](0081-the-docs-site-builds-with-zensical-from-a-staged-copy.md) | The docs site builds with Zensical from a copy staged before each build, because Zensical reads `mkdocs.yml` but runs no hooks | accepted |
| [0082](0082-a-personal-server-reads-the-groups-context-as-an-mcp-client-and-interleaves-by-rank.md) | A personal stel server reaches the group's context only as an MCP client of the group's server, with the person's own token, on stdio; a merged search names a model on each side and interleaves the two lists by rank, and a missing group scope is reported, never silent | accepted |
| [0083](0083-a-share-needs-the-persons-consent-and-the-orgs-permission-checked-on-each-side.md) | A share needs the person's consent and the org's permission, each checked on its own side; the strictest rule wins, required sharing is a default the person can leave, and a share never widens access to what its session read | accepted; amended by [0087](0087-a-share-lands-through-a-group-side-command-not-an-mcp-write-tool.md) |
| [0084](0084-a-served-duckdb-index-blocks-a-run-and-the-run-is-refused.md) | A server that has answered a search holds a DuckDB index's file, so `stel run` beside it is refused rather than the server releasing the file; only a non-DuckDB index can be rebuilt while served | accepted; amends 0009 |
| [0085](0085-personal-is-a-project-declaration-checked-against-every-target.md) | `personal: true` is a project declaration, not a profile key or implied by `mcp-upstream`; profile resolution refuses any target whose warehouse is not a local DuckDB file or whose stores are not all local, before discovery, credentials or any write | accepted |
| [0086](0086-stel-ui-previews-a-models-rows-behind-a-flag-through-the-adapter.md) | `stel ui` shows a model's sample rows only behind `--previews`, through the adapter's projected, bounded `read_table_sample`; columns a `redact_pii` model withholds are never selected, and a cross-site page load reads nothing | accepted; amends 0076 |
| [0087](0087-a-share-lands-through-a-group-side-command-not-an-mcp-write-tool.md) | A share leaves the personal side as a file, and a command on the group's side checks, redacts and lands it as a `warehouse://` row after review; the MCP server gains no write tool, and an intake endpoint waits for a contributor who is not the operator | accepted; amends 0083 |
| [0088](0088-gateway-identity-stays-a-warned-opt-in-and-token-verification-is-preferred.md) | The FastMCP Gateway's `horizon-user-email` stays an opt-in identity source that needs operator-owned grants and logs a warning at every start, because stel cannot see whether the gateway's Authentication is on; token verification is the recommended source | accepted |
| [0089](0089-a-search-groups-retrieval-tests-are-declared-on-the-group.md) | A search group's `retrieval_tests` are declared on its `search_groups:` entry and scored through the MCP server's group search at document grain; both sides of a comparison get the same request and one reading of the golden set | accepted |
| [0092](0092-stel-ui-draws-agent-sessions-from-the-landing-directory-behind-a-flag.md) | `stel ui` draws agent sessions only behind `--sessions <landing-dir>`, from the landed documents and nothing else; the reply is an allow-list with no conversation text or title, links are never followed, and a Codex session's threads count as one session | accepted; amends 0076 |
| [0093](0093-a-session-is-shared-as-one-findings-file-and-its-sources-are-the-whole-sessions.md) | A session is shared as one findings file the person owns, landing as one row; its sources are everything the whole session read, and a gap in that record, such as a subagent that was not landed, refuses the share with no override | accepted |
| [0094](0094-claude-code-subagents-land-on-request-as-their-own-documents.md) | A Claude Code subagent lands only with `--include-subagents`, flat beside the sessions, as a `transcript/v1.6` document naming its session and its parent; every other document stays v1.5, unchanged | accepted; the versions superseded by [0097](0097-tokens-and-edits-move-every-transcript-document-to-v1-7.md) |
| [0095](0095-a-share-that-holds-a-credential-is-refused-and-an-override-travels-as-a-claim.md) | A share that looks like it holds a credential is refused on both sides, never redacted, and its text is not shown; `--not-a-credential HASH` clears one exact text, is asked for at every step, and reaches the group as a claim in `share_submission/v2` that clears nothing there | accepted |
| [0096](0096-stel-reports-what-happened-and-the-orchestrator-decides-when.md) | stel reports what happened and the orchestrator decides when: Dagster and Prefect are separate, thin packages over one subprocess contract built on `stel build --json`; stel says what may be retried and which declared downstreams are ready, approvals are passed through and never made, and Dagster is built first; both clients pass one conformance suite | accepted |
| [0097](0097-tokens-and-edits-move-every-transcript-document-to-v1-7.md) | Token usage, models and edited files move every transcript document to `transcript/v1.7`; each is null when the transcript does not show it, never a partial sum or a guess, and the sessions map marks edits by two sessions whose exchanges overlap | accepted; amends 0094 |
| [0098](0098-a-context-change-is-decided-in-a-sealed-record-and-reviewed-against-exposure.md) | A change to context is decided in one sealed `context_decision/v1` file with a review date, and judged at review by how often the signal could have appeared; the loop adds no command, and a validator waits for a registered comparison against plain reading | proposed |
| [0100](0100-a-missing-source-is-an-error-and-deletions-can-be-capped.md) | A source whose folder, prefix or relation is missing stops the run instead of reading as empty, and `source_deletion_limit` caps what one run of a model may delete, checked for every model before the first runs; over it, ADR-0047's approval applies | accepted; extends 0047 |
| [0101](0101-the-graphiti-export-keeps-checking-its-records-against-graphiti-core.md) | The Graphiti export keeps checking its records against graphiti-core, and so keeps the `graphiti` extra: the loader saves record by record, so without the check a drifted model leaves a partly written store | accepted; confirms 0065 |
| [0102](0102-a-transcript-document-names-the-threads-it-involved-or-says-it-cannot.md) | Every transcript document lists the other threads its transcript involved, as `transcript/v1.8`; a launch that names no thread makes the list null, and Codex's automatic reviews are flagged, not listed | accepted |
| [0103](0103-a-revoke-leaves-a-tombstone-and-is-finished-only-when-nothing-is-found.md) | Taking a share back writes a tombstone before anything is deleted, which blocks it for good; `stel revoke` finishes what is due by building every model downstream, and only when a search for the share's ids then finds nothing | accepted |
| [0105](0105-a-shared-signal-is-shown-only-when-enough-people-share-it-and-its-absence-is-not-reported.md) | `stel suggest opportunities` shows a group's zero-result question only when 3 or more people had it, reads the same whether or not something was left out, and writes query text only to a file on request; one person's signals appear only in a report marked personal | accepted |
| [0106](0106-a-withdrawn-share-is-left-out-of-every-read-until-the-revoke-ends.md) | From the moment a withdrawal is accepted, every search and MCP read leaves out the share and any summary built from it, from a list at most 5 seconds old; if the list cannot be read, the project's reads are refused | accepted |
| [0107](0107-a-rule-matches-a-sessions-recorded-facts-and-the-sender-states-only-what-is-asked.md) | A sharing rule matches the repositories and workflows of the whole session, an `allow` only when it names all of them; the sender's file states only the facts the group's rules ask for, and the group cannot check them | accepted |
| [0108](0108-a-groups-session-map-is-two-models-served-through-get-entity-neighbors.md) | A group's session map is two models in its project, walked with the MCP server's `get_entity_neighbors`; it joins sessions only by the records they used, and an edge needs the reader's grants on the share and on the record | accepted |
| [0109](0109-a-search-is-shortened-by-the-server-that-was-asked-and-a-group-is-not-told.md) | `search_context` rows are shortened by the server that receives the call, a group's rows too, and the group is never sent the new arguments; the keys this adds appear only for a caller who asked, and a `titles` row leaves out what it has nothing for | accepted |
| [0110](0110-text-and-vector-searches-take-turns-between-documents-by-default.md) | A text or vector search shows every document's best chunk before any document's second, as hybrid does; `max_chunks_per_document` caps one document, `group_by: chunk` gives the old order back, and `more_chunks_matched` counts only chunks the caller may read | accepted; extends 0036 |
| [0112](0112-a-held-back-mention-is-ambiguous-with-no-canonical-id.md) | A mention the ordinary-word guard holds back is `ambiguous` with a null `canonical_id`, a reason, and the entity in `held_canonical_id`; the text around it comes from a declared `documents` model | accepted |

## When to write one

The test: **would a competent contributor plausibly try the alternative we
rejected?** If yes, the reasoning needs to outlive the pull request that
established it. If the choice was obvious, or had no live alternative, it does
not need an ADR.

An ADR should take fifteen minutes. It is not a design document and not a
substitute for one.

## Conventions

- **Numbered and immutable.** Superseding an ADR means writing the next one
  and marking the old one superseded — never editing a decision in place. How
  the thinking changed is the record's whole value.
- **Record negative results, with evidence.** "We measured X and it ruled out
  Y" is the highest-value content and the first thing lost. Cite the
  measurement, the dependency source read, or the live reproduction, and say
  when — so nobody re-derives it, and nobody assumes it still holds after the
  underlying thing moves.
- **Link from the issue that prompted it.** Issues stay the work tracker; the
  ADR is the durable record. Add the ADR path to the issue or PR that made the
  call.
- **Update the index above** when adding one.

Start from [`0000-template.md`](0000-template.md).

## What does not belong here

- Decisions with no rejected alternative — those are just the code.
- Large accepted designs, which stay in `docs/architecture/`.
- A running backfill of everything already shipped. #311 scoped that out
  deliberately: write them going forward, and backfill only when a decision
  resurfaces and its reasoning turns out to be unwritten.
