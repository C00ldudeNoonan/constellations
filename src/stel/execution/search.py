"""Search publication executor (issue #190).

Owns the search-only lifecycle: retrieval-store selection, collection spec and
arrow-schema contract, publication lease/fence and serving coordination,
bounded reconciliation with per-batch state advancement, durable-receipt
verification, and the serving_resource descriptor. runner.py keeps selection,
DAG scheduling, and result aggregation, and re-exports run_search_model.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pyarrow as pa

from ..adapters import (
    AdapterError,
    StateRecord,
    StateScope,
    StateScopeFence,
    WarehouseAdapter,
    WarehouseCapability,
)
from ..adapters.base import (
    RETRIEVAL_PUBLISH_STAGE,
    ReadPredicate,
    SnapshotResumePoint,
    TableReadSnapshot,
)
from ..config.model import ModelConfig, SearchConfig
from ..config.project import ProjectConfig
from ..dag import parse_ref
from ..embedding import effective_search_config, resolve_search_embedding_options
from ..hashing import canonical_fingerprint
from ..memory import container_memory_limit_bytes
from ..profile import ResolvedProfile
from ..retrieval import (
    ChangeKind,
    CollectionMetadata,
    CollectionSpec,
    IndexedRow,
    PublishLease,
    RetrievalError,
    RetrievalFeature,
    RetrievalStore,
    ServingCoordinationError,
    ServingCoordinator,
    ServingLedgerEntry,
    StoreRole,
    advances_row_fingerprint,
    classify_descriptor_changes,
    collection_config_fingerprint,
    collection_descriptor,
    create_store,
    descriptor_json,
    legacy_collection_config_fingerprint,
    rebuild_required,
)
from ..retrieval.base import GENERATION_MARKER
from ..retrieval.publication_memory import log_publication_memory
from ..retrieval.retention import (
    resumable_generation,
    retire_superseded_generations,
)
from ..retrieval.servability import (
    exact_advisory_row_threshold,
    exact_search_advisory,
    golden_set_advisory,
    index_build_advisory,
    index_build_advisory_row_threshold,
    index_build_is_estimated,
    index_extension_advisory,
)
from ..state_reconciliation import BoundedReconciler, UpstreamRecord
from ..timing import PhaseTimings
from ..versioning import compute_model_code_version
from .contracts import ModelRunResult, RunError
from .data_version import before_output_change
from .mirror import sync_mirror_after_publish

log = logging.getLogger(__name__)


def run_search_model(
    *,
    model: ModelConfig,
    models_by_name: Mapping[str, ModelConfig],
    project: ProjectConfig,
    project_dir: Path,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
    partition: tuple[ReadPredicate, ...],
    full_refresh: bool = False,
    subset_run: bool = False,
) -> ModelRunResult:
    """Publish the model, keeping its timings even if it fails.

    A publish that dies hours in is exactly the one whose attribution matters,
    and the runner builds a fresh result on `RunError` (PR #460 review).
    """
    timings = PhaseTimings()
    try:
        return _run_search_model(
            model=model,
            models_by_name=models_by_name,
            project=project,
            project_dir=project_dir,
            adapter=adapter,
            resolved=resolved,
            partition=partition,
            full_refresh=full_refresh,
            subset_run=subset_run,
            timings=timings,
        )
    except RunError as error:
        if not error.metrics:
            error.metrics = timings.as_metrics()
        raise


def _run_search_model(
    *,
    model: ModelConfig,
    models_by_name: Mapping[str, ModelConfig],
    project: ProjectConfig,
    project_dir: Path,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
    partition: tuple[ReadPredicate, ...],
    full_refresh: bool = False,
    subset_run: bool = False,
    timings: PhaseTimings,
) -> ModelRunResult:
    search = model.search
    assert search is not None
    if resolved.retrieval is None:
        raise RunError("Search publication requires a configured retrieval target")
    alias = search.store or resolved.retrieval.default
    store_config = resolved.retrieval.stores.get(alias)
    if store_config is None:
        raise RunError("Search publication selected an unknown retrieval target")
    upstream = parse_ref((model.depends_on or [""])[0])
    logical_collection = search.collection or model.name
    code_version = compute_model_code_version(
        model,
        project,
        project_dir,
        resolved=resolved,
    )
    store = create_store(
        store_config,
        project_name=project.name,
        target_name=resolved.target_name,
        alias=alias,
        # Writing: bounded, so the merge and the index build keep the ceiling.
        role=StoreRole.PUBLISH,
    )
    projected = search.projected_fields()
    inserted = 0
    updated = 0
    skipped = 0
    deleted = 0
    rows_written = 0
    rows_seen = 0
    spec: CollectionSpec | None = None
    state_scope: StateScope | None = None
    coordinator = ServingCoordinator(adapter, ensure_schema=True)
    publish_lease: PublishLease | None = None
    active_generation: str | None = None
    published: CollectionMetadata | None = None
    state_swapped = False
    superseded_collection: str | None = None

    try:
        # Publication-state residency is bounded (issue #153): reconciliation
        # never loads the full scope, so the adapter must provide ordered
        # paged state access before any store I/O begins.
        adapter.require_capability(
            WarehouseCapability.PAGED_STATE_RECONCILIATION,
            operation="bounded publication-state reconciliation",
        )
        with adapter.table_snapshot(
            upstream,
            columns=projected,
            batch_size=search.batch_size,
            key_column=search.id_field,
            # The rows this publisher owns. The stale probe below takes the
            # same predicates, so what is read and what is judged present are
            # one set (issue #764).
            predicate=partition,
        ) as snapshot:
            # The serving scope is keyed on the logical collection, so it
            # resolves without knowing which generation is live (issue #355).
            state_scope = StateScope.for_target_descriptor(
                model.name,
                stage=RETRIEVAL_PUBLISH_STAGE,
                descriptor=store.state_descriptor(logical_collection).descriptor(),
            )
            # A null activation pointer means the unsuffixed default, which is
            # what every index published before generations existed uses.
            serving_entry = coordinator.status(state_scope)
            if serving_entry.publication_id is not None:
                raise RunError(
                    "Another publisher owns this serving scope; retry after it completes, "
                    "or recover only after terminating the old owners"
                )
            active_collection = serving_entry.active_collection
            # The generation serving queries before this publish, and the
            # configuration it was published under. A publish that fails hands
            # both back so the index keeps answering from it (issue #449)
            # whenever that generation is still sound: always for a rebuild,
            # which wrote elsewhere, and for an in-place publish when the
            # store promises an interrupted write leaves every row whole and
            # the collection readable (issue #617). On any other store an
            # in-place publish must not, having written into what it names.
            # The fingerprint travels with the generation; a preserving claim
            # retains this pair until activation replaces both together.
            previous_generation = serving_entry.active_generation
            previous_fingerprint = serving_entry.config_fingerprint
            interruption_safe = (
                RetrievalFeature.INTERRUPTION_SAFE_MUTATION
                in store.capabilities().features
            )
            default_collection = store.physical_collection(logical_collection)
            requested = _rebuild_requested(model, full_refresh=full_refresh)
            plan = _config_change_forces_rebuild(
                store,
                model=model,
                models_by_name=models_by_name,
                collection=active_collection or default_collection,
                upstream_schema=snapshot.schema,
                store_type=store_config.type,
                resolved=resolved,
            )
            # Publication state that vouches for nothing while the ledger
            # serves a populated collection cannot drive an incremental
            # publish: it would insert every row but never delete one the
            # collection holds and the warehouse dropped (issue #856).
            orphaned = _state_orphaned(
                adapter,
                store,
                state_scope=state_scope,
                serving_entry=serving_entry,
                collection=active_collection or default_collection,
            )
            if orphaned:
                log.warning(
                    "%s: the publication state is empty but the serving ledger "
                    "names a populated index; rebuilding a private generation "
                    "instead of publishing incrementally",
                    model.name,
                )
            rebuild = requested or plan.rebuild or orphaned
            resumed = False
            # A generation whose rows are already correct can be filled from
            # the store instead of the warehouse (issue #495). Never when the
            # operator asked for the rebuild outright — `--full-refresh` and
            # `materialization: full` mean "read it all again", and quietly
            # copying instead would make them unable to say so.
            seed_from = (
                # The same collection the change was classified against. After
                # an in-place publish the ledger names no generation, but the
                # rows are in the default collection all the same, and that is
                # exactly the first switch a project makes.
                #
                # Only from a collection the ledger vouches for, and the
                # voucher is `active_generation`: it names a generation that
                # was validated whole at its own activation, whether the
                # collection is a private one (`ready`, or `degraded` after a
                # later private build failed and this one was retained) or the
                # default in-place one (which sets a generation but no
                # `active_collection`). A scope left `failed` by a stranded
                # in-place publisher on a store that could not promise a sound
                # collection has no active generation and may sit on a
                # half-rewritten one; copying that forward would launder the
                # damage into a generation that then activates as sound. That
                # state rebuilds from the warehouse, retaining nothing (#473).
                # On an interruption-safe store the same crash leaves the
                # pointer in place and the scope `degraded`, and the collection
                # it names is sound by the store's promise (#617).
                (active_collection or default_collection)
                if plan.rows_unchanged
                and not requested
                and serving_entry.status in {"ready", "degraded"}
                and serving_entry.active_generation is not None
                and RetrievalFeature.COLLECTION_SEEDING
                in store.capabilities().features
                else None
            )
            if rebuild:
                _require_private_generation_build(store, model, subset_run=subset_run)
                # The fingerprint identifies the configuration, not the
                # collection, so it can be read from a spec built against the
                # default name before this run has chosen one (issue #492).
                # Its own `with store:`, because discovery has to read the
                # store and the publisher's own block is entered below with a
                # collection name this has not chosen yet. `__enter__`
                # reconnects, so opening twice in sequence is not nesting.
                with store:
                    adoptable = resumable_generation(
                        store,
                        logical_collection=logical_collection,
                        active_collection=active_collection or default_collection,
                        config_fingerprint=_search_collection_spec(
                            model=model,
                            models_by_name=models_by_name,
                            physical_collection=default_collection,
                            upstream_schema=snapshot.schema,
                            store_type=store_config.type,
                            resolved=resolved,
                        ).config_fingerprint,
                    )
                if adoptable is not None:
                    physical = adoptable
                    resumed = True
                    log.info(
                        "%s: resuming the private search generation left by an "
                        "earlier attempt; rows it already published are not "
                        "republished",
                        model.name,
                    )
                else:
                    generation_token = uuid4().hex[:12]
                    physical = store.physical_collection(
                        logical_collection, generation=generation_token
                    )
                    log.info(
                        "%s: building a private search generation; activation "
                        "follows row and index validation",
                        model.name,
                    )
            else:
                physical = active_collection or default_collection
            spec = _search_collection_spec(
                model=model,
                models_by_name=models_by_name,
                physical_collection=physical,
                upstream_schema=snapshot.schema,
                store_type=store_config.type,
                resolved=resolved,
            )
            # A rebuild accumulates publication state in its own scope, keyed
            # on the generation it is building. Writing into the serving scope
            # would corrupt the state of the generation still serving reads,
            # and the whole point is that the old one keeps serving until
            # activation. Activation then moves the scope atomically.
            publish_scope = (
                _generation_state_scope(model.name, physical)
                if rebuild
                else state_scope
            )
            reconciler = BoundedReconciler(
                adapter,
                publish_scope,
                code_version=code_version,
                page_size=search.batch_size,
            )

            publish_lease = coordinator.acquire_publish(
                state_scope,
                expected_code_version=code_version,
                config_fingerprint=spec.config_fingerprint,
                expected_fencing_token=serving_entry.fencing_token,
                # A rebuild writes to a private generation, so the live one
                # stays servable if this publisher dies. An in-place publish
                # mutates what is live: on a store whose interrupted writes
                # leave the collection sound the pointer survives too, so a
                # crash recovers to `degraded` and keeps serving (issue #617);
                # on any other store the claim clears it, so a crash recovers
                # to `failed` rather than serving a half-rewritten collection
                # (issue #449). Either way an in-place publish excludes
                # readers for its duration (ADR-0003).
                preserves_active_generation=rebuild or interruption_safe,
                excludes_readers=not rebuild,
            )
            with store.publisher_fence(physical), store:
                if rebuild:
                    # Reclaim generations left by publishers that died before
                    # activating. Under the publish claim, and before this
                    # build's collection exists, so the sweep cannot list it
                    # as a candidate. Sparing the live generation is what
                    # `active_collection` does here.
                    retired = retire_superseded_generations(
                        store,
                        logical_collection=logical_collection,
                        active_collection=active_collection or default_collection,
                        coordinator=coordinator,
                        lease=publish_lease,
                        # Without this the sweep deletes the generation this
                        # run just adopted, which is the loop #492 describes.
                        spare=physical,
                    )
                    # A swept generation takes its publication state with it
                    # (issue #502). That scope is cleared on activation and,
                    # since #492, deliberately kept on failure so a retry can
                    # resume the build. So a generation nothing will ever
                    # resume — a losing candidate, or one built under a
                    # configuration a later run has moved past — held its
                    # state forever: one dead scope per failed rebuild, ~2.1M
                    # rows of it after #492's incident, scanned past by every
                    # later MERGE (#431). The sweep is the one place that knows
                    # a generation is finished with.
                    for name in retired:
                        adapter.clear_state(_generation_state_scope(model.name, name))
                warned_exact = False
                exact_scan_warn_after = (
                    exact_advisory_row_threshold(dimensions=spec.vector_dimensions)
                    if spec.vector_search == "exact"
                    and spec.vector_dimensions is not None
                    else None
                )
                # The other scale-dependent cost, and the one that killed the
                # #473 retest's predecessor at its last step: the ANN build's
                # peak against the container ceiling (issue #476). Read once;
                # None outside a container, where there is nothing to compare.
                build_limit = container_memory_limit_bytes()
                warned_build = False
                build_warn_after = (
                    index_build_advisory_row_threshold(
                        dimensions=spec.vector_dimensions,
                        vector_index=spec.vector_index,
                        limit_bytes=build_limit,
                    )
                    if spec.vector_search == "approximate"
                    and spec.vector_dimensions is not None
                    and spec.vector_index is not None
                    and build_limit is not None
                    and index_build_is_estimated(store_config.type)
                    else None
                )
                existing = store.inspect_collection(physical)
                if resumed and existing is None:
                    # Discovery runs before this run holds the publish claim,
                    # so another publisher could have swept the adopted
                    # generation in between. Its publication state would then
                    # vouch for rows no collection holds any more, and the
                    # reconciler would skip every one of them. Clearing it
                    # turns this back into an ordinary first build under a name
                    # that happens to be taken from the sweep (issue #492).
                    log.warning(
                        "%s: the resumable search generation disappeared before "
                        "this publish claimed it; rebuilding it in full",
                        model.name,
                    )
                    adapter.clear_state(publish_scope)
                    resumed = False
                if seed_from is not None and not resumed:
                    # The digest has to be resolved against the collection the
                    # rows are coming *from*. `existing` is this build's own
                    # empty target, which knows nothing about what those rows
                    # were fingerprinted under.
                    spec = _resolve_row_fingerprint(
                        spec, store.inspect_collection(seed_from)
                    )
                    seeded = _seed_generation(
                        store,
                        adapter,
                        coordinator,
                        spec=spec,
                        source=seed_from,
                        serving_scope=state_scope,
                        publish_scope=publish_scope,
                        lease=publish_lease,
                        page_size=search.batch_size,
                        code_version=code_version,
                        model_name=model.name,
                    )
                    existing = store.inspect_collection(physical)
                    log.info(
                        "%s: seeded %d row(s) from %s; the index build follows "
                        "without re-reading the warehouse",
                        model.name,
                        seeded,
                        seed_from,
                    )
                else:
                    spec = _resolve_row_fingerprint(spec, existing)
                # A resumed generation an unfinished segmented read left behind
                # carries where that read got to (issue #614). The snapshot is
                # re-planned onto that point, which only works before any row is
                # read, and discovery has read none. A point that cannot be
                # followed is dropped before any row is written, since the stamp
                # would otherwise name a snapshot this read is not following.
                if (
                    resumed
                    and existing is not None
                    and existing.source_progress is not None
                ):
                    stored = SnapshotResumePoint.from_stamp(existing.source_progress)
                    if stored is not None and snapshot.resume_from(stored):
                        # The completed segments are in the collection but this read
                        # does not revisit them, so the count starts from them. The
                        # validation after the publish compares against the whole
                        # relation, not just the rows this run reads.
                        rows_seen = stored.rows
                        log.info(
                            "%s: continuing the segmented read after %d of %d "
                            "segment(s) an earlier attempt published, from the "
                            "snapshot it pinned",
                            model.name,
                            stored.completed,
                            len(stored.boundaries) + 1,
                        )
                    else:
                        spec = replace(spec, source_progress=None)
                        store.restamp_collection(spec)
                # Whether this run reconciles stale keys at all. Stated once and
                # used both by the guard below and at the probe, so they cannot
                # disagree about when a probe happens (issue #764).
                probes_stale = (
                    not rebuild or seed_from is not None or resumed
                ) and not subset_run
                if probes_stale:
                    _require_pinned_absence(
                        adapter, snapshot, partition=partition, model_name=model.name
                    )
                # A resumed generation whose rows were complete for the very
                # upstream generation this run sees has nothing to read: no
                # row can have changed or gone, so the page loop and stale
                # discovery are both skipped and the run goes straight to the
                # index build — the step #492's incident died in, and the one a
                # retry was supposed to make cheap (issue #508). Every other
                # case reads, which is always correct: the stamp is absent
                # because the row loop never finished, the upstream moved, the
                # adapter cannot know its generation before a read (DuckDB), or
                # a subset run never saw the whole corpus.
                complete_resume = (
                    resumed
                    and existing is not None
                    and not subset_run
                    and existing.source_generation is not None
                    and existing.source_generation == snapshot.generation_fingerprint
                    and existing.source_rows == existing.row_count
                )
                if complete_resume:
                    assert existing is not None
                    log.info(
                        "%s: the resumed generation is complete for the current "
                        "upstream (%d rows); skipping the read and going to the "
                        "index build",
                        model.name,
                        existing.row_count,
                    )
                    rows_seen = existing.row_count
                    skipped = existing.row_count
                elif resumed and existing is not None and existing.source_generation:
                    # About to rewrite parts of a generation stamped complete
                    # for an older upstream. Cleared first: if this run dies
                    # mid-loop the rows are a mix of two generations, and a
                    # stamp naming either would be a lie a later resume could
                    # act on.
                    spec = replace(spec, source_generation=None, source_rows=None)
                    store.restamp_collection(spec)
                force_publish = existing is None
                collection_exists = existing is not None
                # A private build inspects its own, still-empty target, so
                # `existing` is None on exactly the runs the advisories matter
                # most for: a configuration change over a large live
                # collection. #474 moved those off the in-place path and, with
                # them, the pre-run advisories' view of the row count -- the
                # exact-scan warning lost its minute-zero shot without anyone
                # noticing. The live collection is what the rows will be
                # republished from, so its count is the one to warn against
                # before any of them are read (issue #476).
                live = (
                    store.inspect_collection(active_collection or default_collection)
                    if rebuild and existing is None
                    else None
                )
                known_rows = (
                    existing.row_count
                    if existing is not None
                    else live.row_count
                    if live is not None
                    else None
                )
                if known_rows is not None:
                    # Before the run spends its time, not after: on every run
                    # but the first, a collection already knows how many rows
                    # an exact query has to scan (issue #461).
                    warned_exact = _warn_on_exact_vector_scan(model, spec, known_rows)
                if known_rows is not None and rebuild:
                    # The build advisory only where a build is certain. A
                    # private generation always builds its index; an in-place
                    # run builds only if it writes -- `ensure_indexes` skips a
                    # collection with nothing unindexed -- so warning here on
                    # every rerun of a large indexed collection would report a
                    # false failure risk daily (Codex review, #480). In-place
                    # runs warn at their first write instead, below.
                    warned_build = _warn_on_index_build_memory(
                        model,
                        spec,
                        known_rows,
                        limit_bytes=build_limit,
                        store_type=store_config.type,
                    )
                if existing is not None:
                    _verify_collection_config(
                        store, existing, spec, policy=search.on_index_change
                    )
                    _validate_collection_schema(existing.schema, spec)

                # A resumed generation arrives carrying whatever indices its
                # earlier attempt built, and then every page pays to maintain
                # them. A fresh generation never does: `ensure_indexes` runs
                # after this loop, so its pages merge into an unindexed table.
                # Dropping here is how a resume gets that shape back --
                # measured at 3.6-4.1x per-page growth with indices present
                # against a flat 1.1x without, and 37% slower overall than
                # dropping and rebuilding once (issue #616, ADR-0018).
                #
                # Deferred to the first actual write rather than done eagerly
                # here: an adapter that cannot report its generation before a
                # read (DuckDB) can never set `complete_resume`, so every
                # resume would reach this point whether or not the upstream
                # actually changed. Dropping on sight would turn the
                # zero-write resume this same issue's #611 made cheap back
                # into a full index rebuild for nothing (Codex review, #633).
                # `ensure_indexes` is a metadata check when nothing was ever
                # dropped, so a resume that turns out to have nothing to
                # write never pays either cost.
                indices_dropped = False

                def _drop_indices_before_first_write() -> None:
                    nonlocal indices_dropped
                    if indices_dropped or not resumed or complete_resume:
                        return
                    indices_dropped = True
                    with timings.phase("index_reconcile"):
                        dropped = store.drop_indexes(physical)
                    if dropped:
                        log.info(
                            "%s: dropped %d index(es) from the resumed "
                            "generation; they are rebuilt once after the "
                            "last page rather than maintained by every one",
                            model.name,
                            dropped,
                        )

                batches: Iterator[pa.RecordBatch] = (
                    iter([]) if complete_resume else iter(snapshot)
                )
                ordinal = -1
                # The last segment count persisted, so each completed segment is
                # recorded once (issue #614).
                persisted_segments = -1
                while True:
                    # Only the pull is credited to `read`: the row shaping
                    # below is stel's own CPU. Publishing this corpus was
                    # dominated by per-page round trips (#452), so which of
                    # these three terms is large is the whole question.
                    with timings.phase("read"):
                        batch = next(batches, None)
                    if batch is None:
                        # Only the adapter can attribute inside a read, so its
                        # transfer/decode/copy split is folded in once the
                        # stream is drained (issue #454).
                        timings.merge(snapshot.timings)
                        break
                    ordinal += 1
                    # A segment is complete once every row of it has been yielded,
                    # and the caller has written each page before asking for the
                    # next one. So at this pull, every segment the snapshot now
                    # reports is fully written, and recording it is safe (issue
                    # #614). A resume reads from exactly this point.
                    segment_progress = snapshot.resume_point
                    if (
                        segment_progress is not None
                        and segment_progress.completed != persisted_segments
                    ):
                        persisted_segments = segment_progress.completed
                        spec = replace(spec, source_progress=segment_progress.to_stamp())
                        # A first build or a private generation has no collection
                        # until its first write below, and a store cannot restamp
                        # what it has not created (issue #658). That write creates
                        # it from this `spec`, so the progress is stamped then.
                        if collection_exists:
                            coordinator.verify_publish(publish_lease)
                            store.restamp_collection(spec)
                    indexed = _indexed_rows(
                        batch,
                        model,
                        spec.row_fingerprint,
                        max_id_bytes=store.capabilities().max_id_bytes,
                    )
                    rows_seen += len(indexed)
                    if (
                        not warned_exact
                        and exact_scan_warn_after is not None
                        and rows_seen >= exact_scan_warn_after
                    ):
                        # A first publish has no prior row count, so without
                        # this the only advisory arrives after every batch has
                        # been read, upserted and indexed — and not at all if
                        # the index build fails (Codex review, #461).
                        warned_exact = _warn_on_exact_vector_scan(
                            model, spec, rows_seen, in_progress=True
                        )
                    if (
                        not warned_build
                        and build_warn_after is not None
                        and rows_seen >= build_warn_after
                        # Certain to build: a private generation, or a first
                        # publish into a collection that does not exist yet.
                        # An in-place run's streamed count says nothing about
                        # whether it will write (Codex review, #480).
                        and (rebuild or existing is None)
                    ):
                        warned_build = _warn_on_index_build_memory(
                            model,
                            spec,
                            rows_seen,
                            limit_bytes=build_limit,
                            store_type=store_config.type,
                            in_progress=True,
                        )
                    # A line rather than a bar: the snapshot is a one-shot
                    # bounded stream with no row count, so there is no total to
                    # render a determinate bar against.
                    log.info(
                        "%s: indexing batch %d (%d row(s) so far)",
                        model.name,
                        ordinal + 1,
                        rows_seen,
                    )
                    log_publication_memory(log, model.name, phase="batch", batch=ordinal + 1)
                    # Once a page, write side or not: a read-only resume page
                    # is still a minute and a half of this publisher being
                    # alive, and the ledger is where an operator looks for
                    # that (issue #621).
                    coordinator.heartbeat(publish_lease)
                    upstream_records = [
                        UpstreamRecord(row.record_id, row.input_fingerprint)
                        for row in indexed
                    ]
                    with timings.phase("state"):
                        prior_state = (
                            reconciler.prior_state_for(upstream_records)
                            if upstream_records
                            else {}
                        )
                    outcome = reconciler.classify(
                        upstream_records,
                        prior=prior_state,
                        force_publish=force_publish,
                    )
                    skipped += len(outcome.unchanged)
                    pending_keys = {
                        record.record_key
                        for record in (*outcome.new, *outcome.changed)
                    }
                    pending: list[IndexedRow] = [
                        row for row in indexed if row.record_id in pending_keys
                    ]
                    pending_inserted = len(outcome.new)
                    pending_updated = len(outcome.changed)
                    if not pending:
                        continue
                    _drop_indices_before_first_write()
                    before_output_change(adapter)
                    coordinator.verify_publish(publish_lease)
                    if not collection_exists:
                        store.create_collection(spec)
                        collection_exists = True
                    if search.access == "governed":
                        # Revoke-before-upsert: a changed governed record is
                        # removed first, so a failed publish leaves the old,
                        # possibly more permissive row absent, not queryable.
                        changed_ids = [
                            row.record_id
                            for row in pending
                            if row.record_id in prior_state
                        ]
                        if changed_ids:
                            revoke_digest = canonical_fingerprint(
                                {
                                    "snapshot": snapshot.fingerprint,
                                    "config": spec.config_fingerprint,
                                    "ordinal": ordinal,
                                    "revoked": changed_ids,
                                },
                                domain="dbt-ml-search-governed-revoke-batch",
                            )
                            with timings.phase("store_write"):
                                receipt = store.delete(
                                    physical,
                                    changed_ids,
                                    id_field=search.id_field,
                                    mutation_digest=revoke_digest,
                                )
                            if not receipt.acknowledged or len(receipt.outcomes) != len(
                                changed_ids
                            ):
                                raise RunError(
                                    "Retrieval store did not return an exact durable "
                                    "governed-revoke receipt"
                                )
                    digest = canonical_fingerprint(
                        {
                            "snapshot": snapshot.fingerprint,
                            "config": spec.config_fingerprint,
                            "ordinal": ordinal,
                            "rows": [row.input_fingerprint for row in pending],
                        },
                        domain="dbt-ml-search-upsert-batch",
                    )
                    with timings.phase("store_write"):
                        # Append is the fast path for a generation this run
                        # created, which is empty by construction. Two kinds of
                        # generation are not. A *resumed* one may hold rows whose
                        # state never landed, so appending them again would
                        # duplicate them (issue #492). A *seeded* one already
                        # holds every id it was copied with, so a row that
                        # changed upstream during the switch has to merge or it
                        # lands twice (issue #495). Upsert is idempotent on the
                        # id, which is what both need.
                        write = (
                            store.append
                            if rebuild and not resumed and seed_from is None
                            else store.upsert
                        )
                        receipt = write(
                            physical,
                            pending,
                            id_field=search.id_field,
                            mutation_digest=digest,
                        )
                    if not receipt.acknowledged or len(receipt.outcomes) != len(pending):
                        raise RunError(
                            "Retrieval store did not return an exact durable upsert receipt"
                        )
                    # Advance state per batch, only for receipt-acknowledged
                    # rows: a later failure leaves those rows durably
                    # published and correctly recorded, while readiness stays
                    # gated by the serving ledger.
                    with timings.phase("state"):
                        coordinator.verify_publish(publish_lease)
                        adapter.upsert_state(
                            publish_scope,
                            [
                                StateRecord(
                                    row.record_id, row.input_fingerprint, code_version
                                )
                                for row in pending
                            ],
                        )
                    inserted += pending_inserted
                    updated += pending_updated
                    rows_written += len(pending)
                    # No build advisory here any more. It used to fire on
                    # the first in-place write, because leaving rows unindexed
                    # meant `ensure_indexes` would retrain the index over the
                    # whole collection. It extends the existing index over the
                    # new rows instead (issue #619), so the build this warned
                    # about does not happen, and warning anyway would be the
                    # false alarm #480's review already objected to. An
                    # in-place collection always has its declared indices --
                    # activation gates on `ensure_indexes` succeeding -- and a
                    # shape change is a private generation, which is warned
                    # before the run spends its time.

                # Stale discovery streams state pages whose keys no longer
                # exist upstream, in ascending key order — complete even for
                # an empty upstream, with residency bounded by one page.
                # A subset invocation upstream means an id absent from this
                # run's view is not stale; reconciliation belongs to the next
                # unfiltered run, exactly as rebuild already skips it
                # (issue #417).
                #
                # A rebuild skips it because it writes every row from upstream,
                # so a deleted one is absent by never being written. A *seeded*
                # rebuild does not: it copies the rows it is replacing, deleted
                # ones included, and without this a document removed upstream
                # would come back to life on the next index change (issue #495).
                # Neither does a *resumed* one, for the same reason: the failed
                # build wrote rows the retry's stream never mentions, so a
                # document removed in between survived — found while making the
                # resume cheap (issue #508). A resume that skipped the read is
                # the one exception: the upstream is provably unchanged, so
                # there is nothing to be stale.
                stale_pages = (
                    reconciler.iter_stale_pages(
                        upstream_table=upstream,
                        key_column=search.id_field,
                        # A row that moved out of this partition still exists
                        # upstream, so absence from the whole relation would
                        # keep it here forever (issue #764). The same
                        # predicates as the snapshot read, so a published row
                        # is stale exactly when the read no longer returns it.
                        predicates=partition,
                        # A segmented read is judged against the instant it pinned,
                        # so a row the snapshot holds is never called stale because
                        # the live table has since dropped it (issue #614).
                        as_of=_pinned_instant(snapshot),
                    )
                    if probes_stale and not complete_resume
                    else _no_stale_pages()
                )
                try:
                    for ordinal, stale_page in enumerate(stale_pages):
                        record_ids = [record.record_key for record in stale_page]
                        if not record_ids:
                            continue
                        _drop_indices_before_first_write()
                        before_output_change(adapter)
                        coordinator.verify_publish(publish_lease)
                        digest = canonical_fingerprint(
                            {
                                "snapshot": snapshot.fingerprint,
                                "config": spec.config_fingerprint,
                                "ordinal": ordinal,
                                "state": [
                                    record.input_fingerprint
                                    for record in stale_page
                                ],
                            },
                            domain="dbt-ml-search-delete-batch",
                        )
                        with timings.phase("store_write"):
                            receipt = store.delete(
                                physical,
                                record_ids,
                                id_field=search.id_field,
                                mutation_digest=digest,
                            )
                        if not receipt.acknowledged or len(receipt.outcomes) != len(
                            record_ids
                        ):
                            raise RunError(
                                "Retrieval store did not return an exact durable "
                                "delete receipt"
                            )
                        with timings.phase("state"):
                            adapter.delete_state(publish_scope, record_ids)
                        deleted += len(record_ids)
                finally:
                    stale_pages.close()

                if not collection_exists:
                    before_output_change(adapter)
                    coordinator.verify_publish(publish_lease)
                    store.create_collection(spec)
                if (
                    rebuild
                    and not subset_run
                    and not complete_resume
                    and snapshot.generation_fingerprint is not None
                ):
                    # Every page reconciled, every deletion applied: the rows
                    # are complete for this upstream generation. Recorded now,
                    # before the index build, so a failure there — or in
                    # activation — leaves a generation the next run can finish
                    # without reading the corpus again (issue #508). On an
                    # adapter whose generation is a content digest known only
                    # after the read, this is written but never matched before
                    # one; harmless, and honest about what is known.
                    spec = replace(
                        spec,
                        source_generation=snapshot.generation_fingerprint,
                        source_rows=rows_seen,
                        # Every segment is published, so the progress has
                        # nothing left to say and must not outlive the stamp.
                        source_progress=None,
                    )
                    coordinator.verify_publish(publish_lease)
                    store.restamp_collection(spec)
                log_publication_memory(log, model.name, phase="index_build", batch=ordinal + 1)
                # The largest term in a large publish, and the last one of that
                # size still unattributed: a reader could see `read`,
                # `store_write` and `state` sum to a fraction of
                # `duration_seconds` with nothing saying where the rest went.
                #
                # Named for what the block spans, not for the build inside it.
                # Every `create_index` in both stores is conditional -- an
                # unchanged rerun lists indexes, counts rows and builds nothing
                # -- so `index_build` would claim a build on a publish that only
                # reconciled (PR #486 review). The duration draws that line by
                # itself, and more finely than a flag would: milliseconds is a
                # metadata check, minutes is an ANN build.
                with timings.phase("index_reconcile"):
                    metadata = store.ensure_indexes(spec)
                if not warned_exact:
                    _warn_on_exact_vector_scan(model, spec, metadata.row_count)
                published = metadata
                if metadata.config_fingerprint != spec.config_fingerprint:
                    raise RunError(
                        "Retrieval collection failed post-publication configuration validation"
                    )
                # A subset run retains records its narrowed view did not
                # cover, so the collection legitimately holds MORE rows than
                # this run saw; fewer still means the store lost rows
                # (issue #417).
                if (
                    metadata.row_count < rows_seen
                    if subset_run
                    else metadata.row_count != rows_seen
                ):
                    raise RunError(
                        "Retrieval collection failed post-publication row-count validation"
                    )
                active_generation = metadata.physical_generation

        assert state_scope is not None
        coordinator.verify_publish(publish_lease)
        assert active_generation is not None
        assert spec is not None
        if rebuild:
            # The state snapshot is replaced first, fenced on this claim, and
            # only then does the ledger pointer move. The order is forced:
            # `mark_ready` releases the publication claim, so a fenced
            # replacement after it would be refused.
            #
            # That leaves one window. If the swap lands and activation does
            # not, the serving scope describes the new generation while the
            # pointer still names the old collection, and a later incremental
            # publish would skip rows the old collection never received.
            # `state_swapped` lets the failure path clear that state, so the
            # next run reconciles against nothing and republishes in full.
            # A resumed generation can reach here having written no row, and what
            # readers see changes all the same.
            before_output_change(adapter)
            with timings.phase("state"):
                coordinator.begin_state_swap(publish_lease)
                _activate_generation(
                    adapter,
                    serving_scope=state_scope,
                    publish_scope=publish_scope,
                    lease=publish_lease,
                    page_size=search.batch_size,
                )
            state_swapped = True
        coordinator.mark_ready(
            publish_lease,
            active_generation=active_generation,
            config_fingerprint=spec.config_fingerprint,
            counts=(inserted, updated, skipped, deleted),
            active_collection=physical if rebuild else active_collection,
        )
        # Activation succeeded: the swapped state now describes the live
        # generation. Clearing it from here on would leave the ledger ready
        # with empty state and re-embed the whole index on the next run.
        state_swapped = False
        superseded_collection = (
            active_collection
            if rebuild and active_collection and GENERATION_MARKER in active_collection
            else None
        )
        if (
            rebuild and superseded_collection is not None
            and coordinator.status(state_scope).query_leases == 0
        ):
            # The collection this activation replaced. Dropped by name rather
            # than by sweeping: `mark_ready` has released the publish claim,
            # and a listing sweep without it can delete a generation another
            # publisher is building. Reader pins must also have drained; a
            # late admission rechecks the active pointer before store I/O.
            with store:
                store.drop_collection(superseded_collection)
    except (AdapterError, RetrievalError, RunError, MemoryError) as error:
        if state_swapped and state_scope is not None and publish_lease is not None:
            # See the activation note above: this state no longer describes
            # the collection the pointer names. Fenced on the claim (issue
            # #919): once the claim is gone another publisher may have swapped
            # in state of its own, and `recover` clears a dead claim's swap
            # itself, so only the holder clears here.
            with suppress(AdapterError, ServingCoordinationError):
                if coordinator.holds_publish(publish_lease):
                    adapter.clear_state(state_scope)
        if publish_lease is not None:
            # A claim exists, so the pre-publish read of the serving entry ran
            # and both of these are bound.
            retain_previous = bool(
                (rebuild or interruption_safe)
                and previous_generation
                and previous_fingerprint
            )
            retained_generation = previous_generation
            if retain_previous and not rebuild:
                # The in-place publish may have landed writes, and the
                # reader pins the store's generation identity, which a write
                # moves. The collection is sound by the store's promise, so
                # readers get it as it now stands; the old identity would
                # be refused and the scope reported as serving while every
                # query failed (issue #850).
                retained_generation = _generation_served_after_in_place_failure(
                    store,
                    collection=physical,
                    config_fingerprint=previous_fingerprint,
                )
                retain_previous = retained_generation is not None
            _mark_search_publication_failed(
                coordinator,
                publish_lease,
                error,
                counts=(inserted, updated, skipped, deleted),
                # A rebuild builds where nothing is reading, so a failure
                # leaves the previous generation intact and still correct --
                # both pointers survive, and the scope stays servable from
                # that generation (issues #355, #449). So does an in-place
                # publish on a store whose interrupted writes leave every row
                # whole: what it wrote into is sound, only partly updated, and
                # the publication state says which rows (issue #617). On any
                # other store an in-place publish may have corrupted what it
                # wrote into, so neither pointer may be trusted and the scope
                # goes unavailable.
                # Retained only when the previous generation's own
                # configuration is known: a generation advertised under the
                # configuration this run was building for would be handed to
                # readers as answering for a configuration it never had.
                active_collection=active_collection if retain_previous else None,
                active_generation=retained_generation if retain_previous else None,
                config_fingerprint=previous_fingerprint if retain_previous else None,
            )
        # What the publish managed before it failed, for the run-results row
        # the runner builds in its place (issue #623). The ledger row written
        # above already has these counts; the run log is where an operator
        # looks, and it said zero rows in zero seconds for a 1.8M-row failure.
        progress = {
            "documents_processed": inserted + updated,
            "documents_skipped": skipped,
            "documents_deleted": deleted,
            "rows_written": inserted + updated,
            "rows_inserted": inserted,
            "rows_updated": updated,
        }
        if isinstance(error, RunError):
            error.progress = {**progress, **error.progress}
            raise
        if isinstance(error, MemoryError):
            raise RunError(
                "Search publication exhausted process memory; inspect the last "
                "publication memory sample and reduce batch_size or increase memory",
                metrics=timings.as_metrics(),
                progress=progress,
            ) from None
        raise RunError(str(error), metrics=timings.as_metrics(), progress=progress) from None

    if store_config.mirror_location() is not None:
        # After activation and outside the publish's own failure handling:
        # the generation is live whatever the copy does, so a failed sync
        # must not mark the publication failed (issue #666).
        assert state_scope is not None
        sync_mirror_after_publish(
            store=store,
            coordinator=coordinator,
            scope=state_scope,
            logical_collection=logical_collection,
            model_name=model.name,
            timings=timings,
            progress={
                "documents_processed": inserted + updated,
                "documents_skipped": skipped,
                "documents_deleted": deleted,
                "rows_written": rows_written,
                "rows_inserted": inserted,
                "rows_updated": updated,
            },
        )
    assert spec is not None
    assert published is not None
    safe_target = store.safe_descriptor()
    trained = published.vector_index_trained_rows
    extended = published.vector_index_extended_rows
    advisory = index_extension_advisory(
        model=model.name,
        collection=spec.logical_name,
        trained_rows=trained,
        extended_rows=extended,
    )
    golden_advisory = golden_set_advisory(
        model=model.name,
        test_count=len(model.retrieval_tests),
        rows_changed=inserted + updated + deleted,
    )
    return ModelRunResult(
        model_name=model.name,
        materialization=model.materialization,
        kind="search",
        backend=store_config.type,
        documents_processed=inserted + updated,
        documents_skipped=skipped,
        documents_deleted=deleted,
        rows_written=rows_written,
        rows_inserted=inserted,
        rows_updated=updated,
        # Where the wall clock went, so a slow publish can be attributed
        # rather than guessed at (#432, #454).
        metrics=timings.as_metrics(),
        # A warning rather than a log line so it reaches the run summary and
        # run_results.json, where an operator looks after a monthly publish
        # (issue #683). Never a retrain: that is the whole-corpus cost #619
        # removed, and the operator's call.
        warnings={
            message: 1 for message in (advisory, golden_advisory) if message is not None
        },
        serving_resource={
            "type": "retrieval_index",
            "store_type": store_config.type,
            "safe_target_identity": safe_target.safe_target_identity,
            "logical_collection": logical_collection,
            "physical_collection": store.physical_collection(logical_collection),
            "config_fingerprint": spec.config_fingerprint,
            "status": "ready",
            "active_generation": active_generation,
            "fencing_token": publish_lease.fencing_token if publish_lease else None,
            # What the vector index was trained on and how far extension has
            # taken it since, so drift exposure is visible without a probe
            # (issue #683). Null where the store trains nothing or has not
            # recorded it.
            "vector_index_trained_rows": trained,
            "vector_index_extended_rows": extended,
        },
    )


def _no_stale_pages() -> Generator[Sequence[Any], None, None]:
    """A rebuild has no stale rows: nothing was ever published into it.

    A generator rather than an empty iterator so it carries the `.close()` the
    caller's `finally` block calls on the real page stream.
    """
    return
    yield  # pragma: no cover - unreachable, makes this a generator


def _seed_generation(
    store: Any,
    adapter: WarehouseAdapter,
    coordinator: ServingCoordinator,
    *,
    spec: CollectionSpec,
    source: str,
    serving_scope: StateScope,
    publish_scope: StateScope,
    lease: PublishLease,
    page_size: int,
    code_version: str,
    model_name: str,
) -> int:
    """Fill a fresh generation from the collection it is replacing (issue #495).

    Both halves have to move, or the seeding buys nothing. The rows come from
    the store, which is what removes the warehouse round trip. The publication
    *state* comes from the serving scope, because reconciliation is what
    decides a row can be skipped — against an empty scope every row is new, and
    the build would rewrite the corpus it had just copied.

    Streamed on both sides: `seed_collection` copies in bounded batches, and
    the state moves page by page, the same way activation moves it back.
    """
    log.info("%s: seeding a private generation from %s", model_name, source)
    store.create_collection(spec)
    seeded = store.seed_collection(spec, source=source)
    _seed_publication_state(
        adapter,
        coordinator,
        serving_scope=serving_scope,
        publish_scope=publish_scope,
        lease=lease,
        page_size=page_size,
        code_version=code_version,
    )
    return seeded


def _seed_publication_state(
    adapter: WarehouseAdapter,
    coordinator: ServingCoordinator,
    *,
    serving_scope: StateScope,
    publish_scope: StateScope,
    lease: PublishLease,
    page_size: int,
    code_version: str,
) -> int:
    """Copy the serving scope's publication state into a generation's, by page.

    Returns the number of records copied. Its own function, with no store in
    the signature, so the BigQuery pre-release gate can run exactly this
    sequence against a real warehouse (issue #505): on the corpus #495 exists
    for it is 3.6M state rows through paged MERGEs, which #431 showed full-scan
    an unclustered `stel_state`.

    Copied page by page rather than through `replace_state_scope`, whose fence
    is checked against the serving ledger: a generation scope has no ledger
    entry of its own, so that check reports the publisher's authority as
    reassigned. The claim is still verified per page, which is the same
    protection the publish loop applies to its own state writes.

    Restamped to this run's code version, which is the whole claim being made:
    the change was classified as reaching no row, so a row carried over is
    current under the new configuration. Leaving the old version would mark
    every row changed — reconciliation compares it alongside the fingerprint —
    and the build would rewrite the corpus it had just copied.
    """
    copied = 0
    with adapter.state_page_reader(serving_scope, page_size=page_size) as reader:
        for batch in _state_batches(reader):
            coordinator.verify_publish(lease)
            adapter.upsert_state(
                publish_scope,
                [
                    StateRecord(record.record_key, record.input_fingerprint, code_version)
                    for record in batch
                ],
            )
            copied += len(batch)
    return copied


def _activate_generation(
    adapter: WarehouseAdapter,
    *,
    serving_scope: StateScope,
    publish_scope: StateScope,
    lease: PublishLease,
    page_size: int,
) -> None:
    """Move a generation's publication state into the serving scope.

    Fenced on this publication's claim, so a publisher that lost authority
    mid-build cannot overwrite the state of whatever replaced it. Streams the
    generation's state in pages rather than materializing it: a full index can
    be millions of rows, and bounded residency is the rule the whole
    publication path is written to.
    """
    fence = StateScopeFence(
        publication_id=lease.publication_id, fencing_token=lease.fencing_token
    )
    with adapter.state_page_reader(publish_scope, page_size=page_size) as reader:
        adapter.replace_state_scope(
            serving_scope, _state_batches(reader), fence=fence
        )
    # The generation scope has served its purpose; leaving it would accumulate
    # one dead scope per rebuild.
    adapter.clear_state(publish_scope)


def _state_batches(reader: Any) -> Iterator[Sequence[StateRecord]]:
    cursor = None
    while True:
        page = reader.fetch_page(cursor)
        if not page.records:
            return
        yield [
            StateRecord(record.record_key, record.input_fingerprint, record.code_version)
            for record in page.records
        ]
        if page.next_cursor is None:
            return
        cursor = page.next_cursor


def _pinned_instant(snapshot: TableReadSnapshot) -> datetime | None:
    """The instant a segmented read pinned, or None for a read that is not
    pinned (issue #614)."""
    point = snapshot.resume_point
    return None if point is None else datetime.fromisoformat(point.snapshot_time)


def _require_pinned_absence(
    adapter: WarehouseAdapter,
    snapshot: TableReadSnapshot,
    *,
    partition: tuple[ReadPredicate, ...],
    model_name: str,
) -> None:
    """Refuse a partitioned publish whose read pinned no instant on an adapter
    that could have judged its stale-key probe at one (issue #764).

    A partition's read and its probe must see the relation at the same instant,
    or a row re-dated between the two is judged against a different relation
    than the one it was read from. The read pins an instant only on the
    segmented path; a predicate with no safe literal keeps the query path
    (issue #754) and pins none, which would otherwise leave the probe at its
    own later instant without a word. Refused before any row is written. An
    adapter that cannot time-travel judges absence inside its own read
    transaction and is not asked."""
    if not partition:
        return
    if not adapter.supports(WarehouseCapability.POINT_IN_TIME_STATE_ABSENCE):
        return
    if _pinned_instant(snapshot) is not None:
        return
    raise RunError(
        f"{model_name}: this partition's read did not pin a snapshot instant, so "
        "its stale-key check cannot be judged at the instant the rows were read. "
        "A predicate that cannot be written as a typed row restriction takes the "
        "unpinned read path; express the partition with column types the "
        "warehouse can restrict on (dates, integers, strings without control "
        "characters)."
    )


def _state_orphaned(
    adapter: WarehouseAdapter,
    store: RetrievalStore,
    *,
    state_scope: StateScope,
    serving_entry: ServingLedgerEntry,
    collection: str,
) -> bool:
    """Whether the serving scope's state is gone while its index is not.

    A serving ledger that names an active generation says rows were published;
    state with no rows then describes none of them. That is what a recovery
    leaves after clearing a swap whose activation never happened (issue #856).
    """
    if serving_entry.active_generation is None:
        return False
    if adapter.state_code_version_counts(state_scope):
        return False
    with store:
        existing = store.inspect_collection(collection)
    return existing is not None and existing.row_count > 0


def _rebuild_requested(model: ModelConfig, *, full_refresh: bool) -> bool:
    """Whether the operator asked for a full replacement.

    `materialization: full` states it in the project; `--full-refresh` states
    it for one run. Neither is inferred — an unannounced full re-embed is the
    behavior issue #344 rejected.
    """
    return full_refresh or model.materialization == "full"


def _require_private_generation_build(
    store: Any, model: ModelConfig, *, subset_run: bool
) -> None:
    if subset_run:
        raise RunError(
            "Search index replacement requires an unfiltered run; "
            "a subset cannot replace the complete serving generation"
        )
    if (
        RetrievalFeature.PRIVATE_GENERATION_BUILD
        not in store.capabilities().features
    ):
        raise RunError(
            f"Search index '{model.name}' needs a full replacement, but "
            f"retrieval store '{store.store_type()}' cannot build a private "
            "generation, so the running index cannot be replaced atomically"
        )


def _generation_state_scope(model_name: str, physical_collection: str) -> StateScope:
    """The publication scope a rebuild accumulates state in.

    Keyed on the physical generation, which is what makes it an independent
    publication: it is invisible to readers and to the serving ledger until
    activation moves it into the serving scope.
    """
    return StateScope.for_target_descriptor(
        model_name,
        stage="retrieval_generation_publish",
        descriptor={"physical_collection": physical_collection},
    )


@dataclass(frozen=True, slots=True)
class _ConfigChangePlan:
    """What a descriptor change requires, and whether it reaches any row."""

    rebuild: bool
    # True when every classified change is index-only, so the rows already
    # published satisfy the new configuration byte for byte. The rebuild still
    # happens — it is what keeps readers on a complete index until activation
    # (#473) — but its rows can come from the store instead of the warehouse
    # (issue #495).
    rows_unchanged: bool


def _config_change_forces_rebuild(
    store: Any,
    *,
    model: ModelConfig,
    models_by_name: Mapping[str, ModelConfig],
    collection: str,
    upstream_schema: pa.Schema,
    store_type: str,
    resolved: ResolvedProfile,
) -> _ConfigChangePlan:
    """Plan configuration changes before claiming or mutating a live target."""
    search = model.search
    assert search is not None
    # Validate the warehouse projection before opening the store. Even an
    # inspect context can create local storage or resolve cloud credentials.
    spec = _search_collection_spec(
        model=model,
        models_by_name=models_by_name,
        physical_collection=collection,
        upstream_schema=upstream_schema,
        store_type=store_type,
        resolved=resolved,
    )
    settled = _ConfigChangePlan(rebuild=False, rows_unchanged=False)
    with store:
        existing = store.inspect_collection(collection)
    if existing is None:
        return settled
    if existing.descriptor is None:
        if existing.config_fingerprint != spec.legacy_config_fingerprint:
            raise RunError(
                "Search index configuration changed without a stored descriptor; "
                "publish a private replacement with --full-refresh"
            )
        return settled
    if existing.descriptor == spec.descriptor:
        return settled
    changes = classify_descriptor_changes(
        json.loads(existing.descriptor), json.loads(spec.descriptor)
    )
    blocking = rebuild_required(changes)
    if search.on_index_change == "fail":
        _verify_collection_config(store, existing, spec)
    if blocking and search.on_index_change == "online":
        detail = "; ".join(change.describe() for change in blocking)
        raise RunError(
            f"Search index configuration changed and requires a rebuild: {detail}. "
            "Use on_index_change: rebuild for a private replacement."
        )
    # Both policies build away from readers. Online still accepts only
    # compatible changes; rebuild is an explicit opt-in for any change.
    return _ConfigChangePlan(
        rebuild=bool(changes),
        rows_unchanged=bool(changes) and not advances_row_fingerprint(changes),
    )


def _resolve_row_fingerprint(
    spec: CollectionSpec, existing: CollectionMetadata | None
) -> CollectionSpec:
    """Keep the rows on the digest they were written under, where they can be.

    A row's `input_fingerprint` mixes in the config digest, so advancing that
    digest declares every row changed. For a change confined to index-only
    fields nothing about a stored row differs, and advancing it would spend a
    full corpus rewrite building an index over vectors nothing touched — 4.2h
    for the corpus in issue #495, to change one descriptor field.

    A collection stamped before `row_fingerprint` existed reports None, and its
    rows were necessarily written under `config_fingerprint`; carrying that
    forward is what makes this change cost no existing collection a republish.
    """
    if existing is None or existing.descriptor is None:
        return spec
    stored = existing.row_fingerprint or existing.config_fingerprint
    if stored is None:
        return spec
    changes = classify_descriptor_changes(
        json.loads(existing.descriptor), json.loads(spec.descriptor)
    )
    if advances_row_fingerprint(changes):
        return spec
    # Nothing changed, or nothing that reaches a row. Either way the stored
    # digest is still the one those rows carry, and pinning it is what lets
    # the next run skip them rather than rewrite them.
    return replace(spec, row_fingerprint=stored)


def _warn_on_exact_vector_scan(
    model: ModelConfig,
    spec: CollectionSpec,
    row_count: int,
    *,
    in_progress: bool = False,
) -> bool:
    """Report an `exact` collection that has grown past what a scan can serve.

    Returns whether anything was said, so the same run does not say it twice.
    A warning rather than a refusal: `exact` stays a legitimate choice, and the
    threshold is an estimate anchored to one measurement, not a contract. What
    was missing was any signal at all — the collection in issue #461 published,
    validated, and reported ready while being structurally unqueryable.
    """
    search = model.search
    assert search is not None
    if spec.vector_search != "exact" or spec.vector_dimensions is None:
        return False
    advisory = exact_search_advisory(
        collection=spec.logical_name,
        rows=row_count,
        dimensions=spec.vector_dimensions,
        access=search.access,
        in_progress=in_progress,
    )
    if advisory is None:
        return False
    log.warning("Search resource '%s': %s", model.name, advisory)
    return True


def _warn_on_index_build_memory(
    model: ModelConfig,
    spec: CollectionSpec,
    row_count: int,
    *,
    limit_bytes: int | None,
    store_type: str,
    in_progress: bool = False,
) -> bool:
    """Report an ANN build that will not fit the container it runs in.

    Returns whether anything was said, so the same run does not say it twice.
    A warning, not a refusal, for the same reasons as the exact-scan advisory:
    the ratios are measurements, not a contract, and the operator may know
    better. The #473 predecessor to this appended for hours and died at the
    build with nothing having mentioned the cost (issue #476).
    """
    if (
        spec.vector_search != "approximate"
        or spec.vector_dimensions is None
        or spec.vector_index is None
    ):
        return False
    advisory = index_build_advisory(
        collection=spec.logical_name,
        rows=row_count,
        dimensions=spec.vector_dimensions,
        vector_index=spec.vector_index,
        limit_bytes=limit_bytes,
        store_type=store_type,
        in_progress=in_progress,
    )
    if advisory is None:
        return False
    log.warning("Search resource '%s': %s", model.name, advisory)
    return True


def _generation_served_after_in_place_failure(
    store: RetrievalStore, *, collection: str, config_fingerprint: str
) -> str | None:
    """The generation identity of an in-place collection a failure left behind.

    None when the collection cannot be vouched for -- unreadable, gone, or
    stamped for another configuration -- so the scope fails closed rather than
    advertising a generation a reader would then refuse. The store's own error
    text is dropped here: the failure being recorded already carries the code.
    """
    try:
        with store:
            metadata = store.inspect_collection(collection)
    except RetrievalError:
        return None
    if metadata is None or metadata.config_fingerprint != config_fingerprint:
        return None
    return metadata.physical_generation


def _mark_search_publication_failed(
    coordinator: ServingCoordinator,
    lease: PublishLease,
    error: Exception,
    *,
    counts: tuple[int, int, int, int],
    active_collection: str | None = None,
    active_generation: str | None = None,
    config_fingerprint: str | None = None,
) -> None:
    """Record the failure under a safe code; a stale fence has nothing to record."""
    if isinstance(error, MemoryError):
        code = "memory_exhausted"
    elif isinstance(error, ServingCoordinationError):
        code = "coordination_error"
    elif isinstance(error, RetrievalError):
        code = "store_error"
    elif isinstance(error, AdapterError):
        code = "warehouse_error"
    else:
        code = "publication_failed"
    with suppress(ServingCoordinationError):
        coordinator.mark_failed(
            lease,
            safe_error_code=code,
            counts=counts,
            active_collection=active_collection,
            active_generation=active_generation,
            config_fingerprint=config_fingerprint,
        )


def _scalar_index_fields(search: SearchConfig) -> tuple[str, ...]:
    """Scalar columns worth a BTree, the merge key first (issue #475).

    `id_field` is the join key `upsert` hands to `merge_insert` on every
    incremental publish, and the column its acknowledging `count_rows` filters
    on. Unindexed, LanceDB evaluates that predicate with a full column scan and
    the ack scans the same column again — two O(table) passes per page, on a
    *daily* incremental rather than only on a reindex. It is indexed here
    rather than at the store because the store is handed a spec, and which
    columns deserve an index is a property of the search model.

    Ordered with the merge key first and de-duplicated: an id field that is
    also a filterable attribute must not ask for the same index twice.
    Array membership predicates work without an index; list columns cannot
    carry a BTree (issue #722).
    """
    fields = [search.id_field]
    fields.extend(
        attribute.name
        for attribute in search.attributes
        if attribute.data_type != "array[string]"
        and (attribute.filter_role != "none" or attribute.sortable)
    )
    return tuple(dict.fromkeys(fields))


def _search_collection_spec(
    *,
    model: ModelConfig,
    models_by_name: Mapping[str, ModelConfig],
    physical_collection: str,
    upstream_schema: pa.Schema,
    store_type: str,
    resolved: ResolvedProfile,
) -> CollectionSpec:
    search = model.search
    assert search is not None
    projected = search.projected_fields()
    missing = [field for field in projected if field not in upstream_schema.names]
    if missing:
        raise RunError(
            f"Search resource '{model.name}' upstream schema is missing declared fields: "
            f"{', '.join(missing)}"
        )
    fields: list[pa.Field] = []
    for name in projected:
        upstream = upstream_schema.field(name)
        if search.vector is not None and name == search.vector.field:
            if not _is_numeric_list_type(upstream.type):
                raise RunError("Search vector field must use a numeric list warehouse type")
            if (
                pa.types.is_fixed_size_list(upstream.type)
                and upstream.type.list_size != search.vector.dimensions
            ):
                raise RunError(
                    "Search vector warehouse type does not match configured dimensions"
                )
            fields.append(pa.field(name, pa.list_(pa.float32(), search.vector.dimensions)))
        else:
            fields.append(pa.field(name, upstream.type, nullable=upstream.nullable))
    schema = pa.schema(fields)
    _validate_search_schema(model, schema=schema)
    embedding_runtime = resolve_search_embedding_options(
        model,
        models_by_name,
        resolved,
    )
    search_payload = effective_search_config(
        model,
        models_by_name,
        profile_options=embedding_runtime.provider_options
        if embedding_runtime is not None
        else None,
    )
    config_fingerprint = collection_config_fingerprint(
        search_payload, store_type=store_type
    )
    descriptor = descriptor_json(
        collection_descriptor(search_payload, store_type=store_type)
    )
    legacy_fingerprint = legacy_collection_config_fingerprint(
        search_payload, store_type=store_type
    )
    return CollectionSpec(
        logical_name=search.collection or model.name,
        physical_name=physical_collection,
        id_field=search.id_field,
        text_fields=search.text_fields,
        full_text_fields=search.full_text.fields if search.full_text else (),
        attribute_fields=tuple(attribute.name for attribute in search.attributes),
        scalar_index_fields=_scalar_index_fields(search),
        display_fields=search.display_fields,
        vector_field=search.vector.field if search.vector else None,
        vector_dimensions=search.vector.dimensions if search.vector else None,
        distance_metric=search.vector.metric if search.vector else None,
        vector_search=search.vector.search if search.vector else None,
        vector_index=search.vector.index if search.vector else None,
        config_fingerprint=config_fingerprint,
        descriptor=descriptor,
        legacy_config_fingerprint=legacy_fingerprint,
        # The starting point, and correct for a collection that does not exist
        # yet. `_resolve_row_fingerprint` swaps in the stored digest once the
        # change is known to leave every published row untouched (issue #495).
        row_fingerprint=config_fingerprint,
        arrow_schema=schema,
    )


def _schema_matches_by_name(existing: pa.Schema, declared: pa.Schema) -> bool:
    """Compare two schemas by column name and type, ignoring order.

    This is the contract stel actually relies on: every read, write, and
    predicate addresses columns by name, so ordering carries no meaning, and a
    store column's nullability is not a guarantee stel makes — rows are
    validated on the way in. Types are still compared exactly.

    An ordered comparison was over-strict, and once collections could be
    widened it was wrong. `add_columns` can only append, while the declared
    schema orders columns by projection, so a newly added attribute lands ahead
    of the display fields in one and behind them in the other; added columns
    are also nullable until the republish fills them. Comparing strictly
    rejected a collection that had just been widened correctly, on every run
    after the widening (Codex review, #344).
    """
    return {field.name: field.type for field in existing} == {
        field.name: field.type for field in declared
    }


def _validate_collection_schema(existing: pa.Schema, spec: CollectionSpec) -> None:
    """Refuse a collection whose physical shape is not the declared one.

    One comparison for every path. A collection that was widened in place is
    reached again on the next run, when nothing has changed and no evolution
    happens, so a stricter check here than the one applied during the widening
    would reject the collection it had just accepted.
    """
    if not _schema_matches_by_name(existing, spec.arrow_schema):
        raise RunError(
            "Search index schema does not match the declared collection contract"
        )


def _verify_collection_config(
    store: Any,
    existing: CollectionMetadata,
    spec: CollectionSpec,
    *,
    policy: str = "fail",
) -> bool:
    """Refuse a publish whose configuration no longer describes the collection.

    Only legacy, semantically unchanged stamps can be rewritten here. Changed
    configurations must have been routed to a private target by the planner;
    never evolve a live collection as a fallback (issue #473).
    """
    if existing.descriptor is None:
        # Published before the descriptor existed: it carries only the legacy
        # digest. Recomputing that digest is the one way to prove the
        # configuration is unchanged, in which case the stamp is merely stale
        # in format and is rewritten in place — no rebuild, no re-embed.
        if existing.config_fingerprint == spec.legacy_config_fingerprint:
            store.restamp_collection(spec)
            return False
        raise RunError(
            "Search index configuration changed. This collection predates "
            "configuration classification, so the changed fields cannot be "
            "named; publish under a new collection name, validate it, and cut "
            "consumers over."
        )

    if existing.descriptor == spec.descriptor:
        return False

    changes = classify_descriptor_changes(
        json.loads(existing.descriptor), json.loads(spec.descriptor)
    )
    blocking = [c for c in changes if c.kind is ChangeKind.REBUILD_REQUIRED]
    detail = "; ".join(change.describe() for change in changes) or "store contract"
    if blocking:
        raise RunError(
            f"Search index configuration changed and requires a rebuild: {detail}. "
            "Rows already written were indexed under the previous definition, so "
            "publish under a new collection name, validate it, and cut consumers "
            "over."
        )
    if policy == "online":
        raise RunError(
            "Online configuration changes require a private generation; "
            "refusing to mutate the live collection"
        )

    raise RunError(
        f"Search index configuration changed: {detail}. The existing collection "
        "can serve the change — set `on_index_change: online` to build a private "
        "replacement, or publish under a new collection name."
    )


def _indexed_rows(
    batch: pa.RecordBatch,
    model: ModelConfig,
    config_fingerprint: str,
    *,
    max_id_bytes: int | None,
) -> list[IndexedRow]:
    search = model.search
    assert search is not None
    rows: list[IndexedRow] = []
    for raw in batch.to_pylist():
        record_id = raw.get(search.id_field)
        if (
            not isinstance(record_id, str)
            or not record_id
            or "\x00" in record_id
            or (max_id_bytes is not None and len(record_id.encode()) > max_id_bytes)
        ):
            raise RunError(
                "Search input IDs must be non-empty, NUL-free strings within the "
                "retrieval store byte limit"
            )
        values = dict(raw)
        for optional_id_field in (search.document_id_field, search.chunk_id_field):
            if optional_id_field is None:
                continue
            optional_id = values.get(optional_id_field)
            if optional_id is not None and (
                not isinstance(optional_id, str)
                or not optional_id
                or "\x00" in optional_id
                or (max_id_bytes is not None and len(optional_id.encode()) > max_id_bytes)
            ):
                raise RunError("Search document and chunk IDs must be valid strings")
        for text_field in search.text_fields:
            if not isinstance(values.get(text_field), str):
                raise RunError("Search text fields must contain non-null strings")
        if not any(values[text_field] for text_field in search.text_fields):
            raise RunError("Search input must contain at least one non-empty text field")
        if search.vector is not None:
            vector = values.get(search.vector.field)
            if not isinstance(vector, Sequence) or isinstance(vector, str | bytes):
                raise RunError("Search vectors must be finite numeric sequences")
            if any(isinstance(item, bool) for item in vector):
                raise RunError("Search vectors must be finite numeric sequences")
            try:
                normalized = [float(item) for item in vector]
            except (TypeError, ValueError):
                raise RunError("Search vectors must be finite numeric sequences") from None
            if len(normalized) != search.vector.dimensions or any(
                not isfinite(item) for item in normalized
            ):
                raise RunError(
                    "Search vectors must match the configured dimensions and be finite"
                )
            values[search.vector.field] = normalized
        for attribute in search.attributes:
            _validate_search_attribute(values.get(attribute.name), attribute)
        for display_field in search.display_fields:
            if not _is_json_safe(values.get(display_field)):
                raise RunError("Search display fields must contain JSON-safe values")
        input_fingerprint = canonical_fingerprint(
            {"config": config_fingerprint, "row": values},
            domain="dbt-ml-search-indexed-row",
        )
        rows.append(IndexedRow(record_id, values, input_fingerprint))
    return rows


def _validate_search_attribute(value: Any, attribute: Any) -> None:
    if value is None:
        if attribute.nullable:
            return
        raise RunError("Search attributes declared non-nullable must not contain NULL")
    expected: dict[str, type[Any] | tuple[type[Any], ...]] = {
        "string": str,
        "integer": int,
        "float": (int, float),
        "boolean": bool,
        "date": (date, str),
        "timestamp": (datetime, str),
    }
    if attribute.data_type == "array[string]":
        if not isinstance(value, list | tuple) or any(
            not isinstance(item, str) for item in value
        ):
            raise RunError("Search array attributes must contain only strings")
        return
    required = expected[attribute.data_type]
    if attribute.data_type == "integer" and isinstance(value, bool):
        raise RunError("Search attribute type does not match its declaration")
    if attribute.data_type == "float" and isinstance(value, bool):
        raise RunError("Search attribute type does not match its declaration")
    if not isinstance(value, required):
        raise RunError("Search attribute type does not match its declaration")
    if attribute.data_type == "integer" and not -(2**63) <= value < 2**63:
        raise RunError("Search integer attributes must fit signed 64-bit values")
    if attribute.data_type == "float" and not isfinite(float(value)):
        raise RunError("Search float attributes must be finite")
    if attribute.data_type == "date" and isinstance(value, str):
        try:
            date.fromisoformat(value)
        except ValueError:
            raise RunError("Search date attributes must be ISO-8601 dates") from None
    if attribute.data_type == "timestamp":
        parsed = value
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                raise RunError(
                    "Search timestamp attributes must be ISO-8601 timestamps"
                ) from None
        if parsed.utcoffset() != timedelta(0):
            raise RunError("Search timestamp attributes must be UTC")


def _validate_search_schema(model: ModelConfig, *, schema: pa.Schema) -> None:
    search = model.search
    assert search is not None
    for field_name in (search.id_field, search.document_id_field, search.chunk_id_field):
        if field_name is not None and not _is_string_type(schema.field(field_name).type):
            raise RunError("Search ID fields must use a string warehouse type")
    for field_name in search.text_fields:
        if not _is_string_type(schema.field(field_name).type):
            raise RunError("Search text fields must use a string warehouse type")
    for attribute in search.attributes:
        if not _attribute_type_matches(
            attribute.data_type, schema.field(attribute.name).type
        ):
            raise RunError("Search attribute warehouse type does not match its declaration")


def _is_string_type(value: pa.DataType) -> bool:
    return cast(bool, pa.types.is_string(value) or pa.types.is_large_string(value))


def _is_numeric_list_type(value: pa.DataType) -> bool:
    if not (
        pa.types.is_list(value)
        or pa.types.is_large_list(value)
        or pa.types.is_fixed_size_list(value)
    ):
        return False
    return cast(
        bool,
        pa.types.is_integer(value.value_type) or pa.types.is_floating(value.value_type),
    )


def _attribute_type_matches(data_type: str, value: pa.DataType) -> bool:
    if data_type == "string":
        return _is_string_type(value)
    if data_type == "integer":
        return cast(bool, pa.types.is_integer(value))
    if data_type == "float":
        return cast(bool, pa.types.is_floating(value))
    if data_type == "boolean":
        return cast(bool, pa.types.is_boolean(value))
    if data_type == "date":
        return cast(bool, pa.types.is_date(value))
    if data_type == "timestamp":
        return cast(bool, pa.types.is_timestamp(value))
    if not (
        pa.types.is_list(value)
        or pa.types.is_large_list(value)
        or pa.types.is_fixed_size_list(value)
    ):
        return False
    return _is_string_type(value.value_type)


def _is_json_safe(value: Any) -> bool:
    if value is None or isinstance(value, str | bool | int):
        return True
    if isinstance(value, float):
        return isfinite(value)
    if isinstance(value, list | tuple):
        return all(_is_json_safe(item) for item in value)
    if isinstance(value, Mapping):
        return all(isinstance(key, str) and _is_json_safe(item) for key, item in value.items())
    return False
