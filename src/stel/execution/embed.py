"""Embed model executor (issue #190).

Owns the embed-only lifecycle: upstream validation, embedding identity and
incremental state, vector reuse from the existing target, provider batching,
row shaping, and materialization. runner.py keeps selection, DAG scheduling,
threading, and result aggregation, and re-exports the public names below for
compatibility.
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import partial
from math import isfinite
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from ..adapters import (
    AdapterError,
    LayoutPruningColumns,
    ReadPredicate,
    ReadPredicateOperator,
    StateAbsenceProbe,
    StateRecord,
    StateScope,
    StateValue,
    TableReadSnapshot,
    TableSnapshotGenerationChangedError,
    WarehouseAdapter,
    WarehouseCapability,
    layout_pruning_predicates,
)
from ..budget import BudgetExceededError, BudgetGuard, BudgetLedger
from ..config.model import EMBED_METADATA_FIELDS, ModelConfig
from ..config.project import ProjectConfig
from ..dag import parse_ref
from ..embedding import EmbeddingIdentity, embed_texts, estimate_embed_requests
from ..hashing import canonical_fingerprint
from ..profile import ResolvedProfile, resolve_embedding_options
from ..progress import get_reporter
from ..state_reconciliation import iter_validated_state_pages
from ..timing import PhaseTimings
from ..versioning import compute_model_code_version
from .checkpoint import FlushPublisher
from .contracts import (
    ModelRunResult,
    RunError,
    state_for_skipping,
    update_filter_for_publish,
)
from .cost import estimate_embedding_cost
from .embed_cache import EmbeddingResponseCache
from .errors import artifact_error_text
from .usage import add_provider_usage
from .values import scalarize, warehouse_key_cast_matches_python
from .warehouse import warehouse_options

log = logging.getLogger(__name__)


# Read batch sizes for the two input passes (issue #410). Deliberately not
# derived from `flush_every`: that is a publication cadence with no upper bound,
# while these bound *residency*. The id pass is projected to one narrow column
# so it can afford a wide batch; the row pass carries the full record, text
# included, so it stays an order of magnitude smaller.
_ID_BATCH_ROWS = 100_000
# Removals page through the warehouse anti-join; bounded like any other
# state read, and small by construction (issue #428).
_REMOVAL_PAGE_ROWS = 10_000
_INPUT_BATCH_ROWS = 10_000


@dataclass
class _EmbedWork:
    record_id: str
    record: dict[str, Any]
    input_fingerprint: str
    text_hash: str
    text: str
    vector: tuple[float, ...] | None = None
    embedded_at: str | None = None


def run_embed_model(
    *,
    model: ModelConfig,
    project: ProjectConfig,
    project_dir: Path,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
    full_refresh: bool,
    reprocess_all: bool,
    run_budget: BudgetLedger | None = None,
    subset_run: bool = False,
    read_predicates: Sequence[ReadPredicate] = (),
    new_only: bool = False,
) -> ModelRunResult:
    """Run the model, keeping its timings even if it fails.

    A slow failure is the one worth diagnosing, and `PhaseTimings.phase()`
    deliberately credits work that raised -- but the runner builds a fresh
    result on `RunError`, so without carrying them across the boundary that
    attribution never reaches the operator (PR #460 review).
    """
    timings = PhaseTimings()
    try:
        return _run_embed_model(
            model=model,
            project=project,
            project_dir=project_dir,
            adapter=adapter,
            resolved=resolved,
            full_refresh=full_refresh,
            reprocess_all=reprocess_all,
            run_budget=run_budget,
            subset_run=subset_run,
            read_predicates=read_predicates,
            new_only=new_only,
            timings=timings,
        )
    except RunError as error:
        if not error.metrics:
            error.metrics = timings.as_metrics()
        raise


def _run_embed_model(
    *,
    model: ModelConfig,
    project: ProjectConfig,
    project_dir: Path,
    adapter: WarehouseAdapter,
    resolved: ResolvedProfile,
    full_refresh: bool,
    reprocess_all: bool,
    run_budget: BudgetLedger | None = None,
    subset_run: bool = False,
    read_predicates: Sequence[ReadPredicate] = (),
    new_only: bool,
    timings: PhaseTimings,
) -> ModelRunResult:
    assert model.embed is not None
    config = model.embed
    if not model.depends_on or len(model.depends_on) != 1:
        raise RunError(
            f"Embed model '{model.name}' must declare exactly one upstream in "
            "`depends_on:`"
        )
    upstream = parse_ref(model.depends_on[0])
    # A zero-row read for the contract, not the corpus (issue #410). The
    # previous `read_table(upstream)` pulled the whole upstream into one frame
    # before anything else happened, so a fresh run's peak was O(corpus) no
    # matter what #401 did downstream of it: a 7.3GB chunk table climbed for
    # six minutes with no flush committed and no provider call made. Column
    # names and dtypes are all this needs, and both survive a limit-0 read.
    # `read_table_schema` rather than a bare limit-0 read because this frame's
    # schema becomes the output schema below, so an answer describing the
    # upstream as it used to be silently drops a column (issue #653).
    schema_probe = adapter.read_table_schema(upstream)
    missing = sorted({config.id_field, config.text_field} - set(schema_probe.columns))
    if missing:
        raise RunError(
            f"Embed model '{model.name}': upstream '{upstream}' is missing "
            f"required column(s): {', '.join(missing)}. Available: "
            f"{sorted(schema_probe.columns)}"
        )
    filter_missing = sorted(
        {predicate.column for predicate in read_predicates}
        - set(schema_probe.columns)
    )
    if filter_missing:
        raise RunError(
            f"Embed model '{model.name}': --read-filter column(s) "
            f"{', '.join(filter_missing)} are not in upstream '{upstream}'. "
            f"Available: {sorted(schema_probe.columns)}"
        )
    generated = set(EMBED_METADATA_FIELDS) | {config.vector_field}
    _refuse_generated_column_collisions(
        schema_probe.columns,
        generated=generated,
        model_name=model.name,
        upstream=upstream,
    )

    # One projected pass over the id column, before any spend. Kept ahead of
    # the embedding loop rather than folded into it so a NULL, empty, or
    # duplicate id still fails the run before the first provider call instead
    # of after the corpus has been paid for.
    upstream_rows = _validate_upstream_ids(
        adapter, upstream, config.id_field, model.name, predicates=read_predicates
    )
    embedding_options = resolve_embedding_options(config.provider, resolved)
    identity = EmbeddingIdentity.from_config(
        config,
        profile_options=embedding_options.provider_options,
    )
    code_version = compute_model_code_version(
        model,
        project,
        project_dir,
        resolved=resolved,
    )
    warehouse_opts = warehouse_options(adapter, model)
    state_scope = StateScope(model.name)
    existing_tables = set(adapter.list_tables())
    is_incremental = model.materialization == "incremental" and not full_refresh
    rebuild_target = is_incremental and model.name not in existing_tables
    processed_state = (
        adapter.fetch_state(state_scope)
        if is_incremental and (not rebuild_target or new_only)
        else {}
    )
    if new_only and rebuild_target and processed_state:
        raise RunError(
            f"Embed model '{model.name}': --new-only requires the existing target "
            "when state rows exist. Restore the target or run a full rebuild."
        )
    # The target is never loaded whole. The previous shape read every row --
    # vectors included -- into Python dicts before any embedding began, which
    # is ~25KB per 768-dim row: at 3.6M chunks that is ~90GB spent before the
    # first provider call, and only on the *resume* path, where the run being
    # resumed has already proven the corpus is large (issue #401 follow-up).
    skip_state = state_for_skipping(processed_state, reprocess_all=reprocess_all)
    layout_pruning = adapter.layout_pruning_columns(warehouse_opts)
    reuse_reader = (
        _EmbeddingReuseReader(
            adapter,
            model.name,
            config=config,
            config_hash=identity.config_hash,
            pruning=layout_pruning,
            timings=timings,
            read_predicates=read_predicates,
        )
        if is_incremental and not rebuild_target
        else None
    )
    # Windows are cut from the upstream stream, so their layout locality is the
    # stream's. Every run benefits, a rebuild included: only its first window
    # replaces the target, and each later one is a pruned MERGE.
    read_order = _layout_read_order(
        adapter,
        layout_pruning,
        upstream_columns=schema_probe.columns,
        id_field=config.id_field,
    )
    # `resolve_embedding_options` above has already refused a profile block
    # naming another provider, so a block that exists is this model's.
    profile_embedding = resolved.embedding
    pricing = profile_embedding.pricing if profile_embedding is not None else None
    response_cache = _open_response_cache(
        profile_embedding.cache_path if profile_embedding is not None else None,
        model_name=model.name,
        identity=identity,
    )
    # Embeds were the only provider-spending stage the run budget could not
    # see: --max-cost and friends gated extraction and llm calls while a
    # Vertex embed run spent freely. max_api_calls, max_input_tokens, and
    # max_documents are always enforceable; max_cost_usd is once the profile
    # prices embeddings (issue #665). With per-flush publication a budget stop
    # is graceful: published windows stay, state is advanced for exactly
    # them, and the run reports budget_exceeded instead of pretending to fail.
    budget_guard = (
        BudgetGuard(
            None,
            run_budget,
            cost_estimator=(
                partial(estimate_embedding_cost, pricing=pricing)
                if pricing is not None
                else None
            ),
        )
        if run_budget is not None
        else None
    )

    # A subset run reads a deliberate slice of the upstream, so every id
    # outside the slice would look removed; reconciliation belongs to the
    # next unfiltered run (issue #417). Deferred to the delete site below and
    # consumed one page at a time, so a run that removes the whole corpus
    # holds a page rather than the corpus (PR #457 review).
    reconcile_removals = (
        not (subset_run or new_only) and is_incremental and not rebuild_target
    )
    removals_in_warehouse = warehouse_key_cast_matches_python(
        schema_probe.schema[config.id_field]
    )
    flush_every = config.flush_every
    skipped = 0
    cache_hits = 0
    # Subsets of `cache_hits`, by where the vector came from (issue #665).
    # Target reuse is the remainder: the hits the warehouse answered.
    response_cache_hits = 0
    duplicate_text_hits = 0
    prior_window_hits = 0
    embedded_count = 0
    processed = 0
    usage_totals: dict[str, int | float] = {}
    # Guards the counters and the budget ledger once provider
    # batches run concurrently (issue #432).
    usage_lock = threading.Lock()
    provider_batches = 0
    provider_calls = 0
    use_full = model.materialization == "full" or full_refresh or rebuild_target
    now = datetime.now(UTC).isoformat()
    output_schema = _embedding_output_schema(
        schema_probe, vector_field=config.vector_field
    )
    publisher = FlushPublisher(
        adapter,
        model_name=model.name,
        state_scope=state_scope,
        use_full=use_full,
    )

    def _window(record_id: str, record: dict[str, Any]) -> _EmbedWork | None:
        """Decide this record's fate without holding anything corpus-sized."""
        nonlocal skipped, cache_hits
        if new_only and record_id in processed_state:
            skipped += 1
            return None
        text_value = record[config.text_field]
        text = "" if text_value is None else str(text_value)
        input_fingerprint = embed_input_fingerprint(record)
        if skip_state.get(record_id) == StateValue(
            input_fingerprint,
            code_version,
        ):
            skipped += 1
            return None
        text_hash = canonical_fingerprint(
            {"text": text},
            domain="embedding-input-text",
            version=1,
        )
        item = _EmbedWork(
            record_id=record_id,
            record=record,
            input_fingerprint=input_fingerprint,
            text_hash=text_hash,
            text=text,
        )
        return item

    def _apply_reuse(window: list[_EmbedWork]) -> None:
        """Reclaim vectors the target already holds, one window at a time.

        One keyed, projected read per window rather than one whole-target
        load per run: residency is bounded by `flush_every` rows of reuse
        columns, and a corpus that never changes text pays warehouse reads,
        not provider calls.

        Looked up by text hash, not by row id (issue #665). The row that
        holds a usable vector is any row whose input text was the same; it
        need not be *this* row, which is what lets a corpus whose ids moved
        keep every vector it has already paid for.

        The config check below is deliberately redundant with the reader's
        index, which only indexes rows recorded under this run's
        configuration. It is kept because that index is a snapshot of a
        table the run itself keeps writing to, so it is a staleness guard
        rather than the primary rule, and because reusing a vector built
        under another configuration would be a wrong answer rather than a
        slow one. Being redundant, no test pins it alone; the index filter
        is what the configuration tests exercise.
        """
        nonlocal cache_hits
        if reuse_reader is None:
            return
        wanting = [item for item in window if item.vector is None]
        if not wanting:
            return
        window_reuse = reuse_reader.rows_for(
            [item.text_hash for item in wanting],
            upstream_rows=[item.record for item in wanting] if read_predicates else (),
        )
        for item in wanting:
            existing = window_reuse.get(item.text_hash)
            if (
                existing is not None
                and existing.get("embedding_config_hash") == identity.config_hash
            ):
                vector = _coerce_embedding_vector(
                    existing.get(config.vector_field),
                    dimensions=config.dimensions,
                )
                if vector is not None:
                    item.vector = vector
                    embedded_at = existing.get("embedded_at")
                    item.embedded_at = (
                        str(embedded_at) if embedded_at is not None else None
                    )
                    cache_hits += 1

    def _apply_response_cache(window: list[_EmbedWork]) -> None:
        """Reclaim vectors the response cache holds, before the target is asked.

        First because it is local: a window the cache answers whole issues no
        warehouse read at all, where target reuse is a query job per window
        on BigQuery. The cache also holds what the target cannot -- a vector
        paid for after the last flush of a run that then crashed.
        """
        nonlocal cache_hits, response_cache_hits
        if response_cache is None:
            return
        cached = response_cache.get_many([item.text_hash for item in window])
        for item in window:
            hit = cached.get(item.text_hash)
            if hit is None:
                continue
            item.vector = hit.vector
            item.embedded_at = hit.embedded_at
            cache_hits += 1
            response_cache_hits += 1

    def _apply_prior_window_reuse(
        window: list[_EmbedWork], prior: list[_EmbedWork]
    ) -> None:
        """Reuse vectors from a computed window whose publish has not landed."""
        nonlocal cache_hits, prior_window_hits
        vectors = {item.text_hash: item for item in prior if item.vector is not None}
        for item in window:
            if item.vector is not None or item.text_hash not in vectors:
                continue
            existing = vectors[item.text_hash]
            item.vector = existing.vector
            item.embedded_at = existing.embedded_at or now
            cache_hits += 1
            prior_window_hits += 1

    def _iter_windows() -> Generator[list[_EmbedWork], None, None]:
        """Yield at most `flush_every` items at a time.

        The whole point of the rewrite (issue #401): the previous shape built
        one list of every row, embedded every vector into it, built a second
        list of output rows, then a DataFrame over that -- three corpus-sized
        structures alive at once, with 768 floats per row held as Python
        objects. A 3.6M-chunk corpus could not finish inside 115GB of virtual
        memory, and because nothing published until the end, 28 hours of paid
        provider calls were lost with it.
        """
        window: list[_EmbedWork] = []
        # Streamed, not zipped against a pre-read frame (issue #410). The id
        # comes off each record rather than from a parallel list, so this needs
        # no correspondence with the id pass above -- which matters, because
        # `table_snapshot` does not promise an ordering and the two passes are
        # separate snapshots.
        with _open_upstream_snapshot(
            adapter,
            upstream,
            model_name=model.name,
            batch_size=_INPUT_BATCH_ROWS,
            predicates=list(read_predicates),
            read_order=read_order,
        ) as snapshot:
            _refuse_unpublishable_upstream_columns(
                snapshot.schema.names,
                probed=schema_probe.columns,
                generated=generated,
                model_name=model.name,
                upstream=upstream,
            )
            batches = iter(snapshot)
            while True:
                # Only the pull is credited to `read`. The row shaping below
                # is stel's own CPU, and folding it in here would stop this
                # answering the question #454 actually asks -- how much of a
                # snapshot read is waiting on the warehouse.
                with timings.phase("read"):
                    batch = next(batches, None)
                if batch is None:
                    break
                frame = pl.from_arrow(batch)
                assert isinstance(frame, pl.DataFrame)
                for record in frame.iter_rows(named=True):
                    item = _window(str(record[config.id_field]), record)
                    if item is None:
                        continue
                    window.append(item)
                    if len(window) >= flush_every:
                        yield window
                        window = []
            # The adapter splits its own read into transfer, decode and
            # client-side copy where it can; `read` above is the total time
            # blocked pulling, and only the adapter can attribute inside it
            # (issue #454).
            timings.merge(snapshot.timings)
        if window:
            yield window

    def _embed_batch(batch: list[_EmbedWork]) -> None:
        """Embed one provider batch. Runs on a worker thread."""
        nonlocal provider_batches, provider_calls
        texts = [item.text for item in batch]
        # Counted by stel because a character-billed provider (Vertex text
        # embeddings) reports tokens, not the unit it bills in.
        characters = sum(len(text) for text in texts)
        reserved = estimate_embed_requests(
            texts,
            identity,
            profile_options=embedding_options.provider_options,
        )
        admission = (
            budget_guard.provider_calls(reserved)
            if budget_guard is not None
            else nullcontext(None)
        )
        with admission as reservation, timings.phase("provider"):
            embedded = embed_texts(
                texts,
                identity,
                input_ids=[item.record_id for item in batch],
                credential_env=embedding_options.api_key_env,
                profile_options=embedding_options.provider_options,
                max_retries=config.max_retries,
                timeout_seconds=embedding_options.timeout_seconds,
            )
            usage = {**embedded.usage.to_metrics(), "input_characters": characters}
            if reservation is not None:
                reservation.settle(usage, actual_calls=embedded.provider_requests)
        with usage_lock:
            provider_batches += 1
            provider_calls += embedded.provider_requests
            add_provider_usage(usage_totals, usage)
        # Each item is written by exactly one batch, so the vectors need no
        # lock; only the shared counters above do.
        for item, vector in zip(batch, embedded.vectors, strict=True):
            item.vector = vector
        # Written per provider batch, not per window: a crash between this
        # batch and its window's publish is precisely the spend the cache
        # exists to keep (issue #665).
        if response_cache is not None:
            response_cache.put_many(
                [
                    (item.text_hash, vector)
                    for item, vector in zip(batch, embedded.vectors, strict=True)
                ],
                embedded_at=now,
            )

    def _embed_window(window: list[_EmbedWork]) -> None:
        nonlocal embedded_count, cache_hits, duplicate_text_hits
        # One provider text per distinct text (issue #665). A window holding
        # the same boilerplate twice used to pay for it twice; the first
        # occurrence is embedded now and the rest take its vector. Across
        # windows the response cache does the same job, when one is set.
        representatives: dict[str, _EmbedWork] = {}
        duplicates: list[_EmbedWork] = []
        for item in window:
            if item.vector is not None:
                continue
            if item.text_hash in representatives:
                duplicates.append(item)
            else:
                representatives[item.text_hash] = item
        pending = list(representatives.values())
        embedded_count += len(pending)
        if pending and budget_guard is not None:
            budget_guard.charge_documents(len(pending))
        _embed_batches(
            [
                pending[offset : offset + config.batch_size]
                for offset in range(0, len(pending), config.batch_size)
            ]
        )
        for item in duplicates:
            item.vector = representatives[item.text_hash].vector
        cache_hits += len(duplicates)
        duplicate_text_hits += len(duplicates)

    def _embed_batches(batches: list[list[_EmbedWork]]) -> None:
        if not batches:
            return
        # Issue the window's batches concurrently (issue #432). Embed was the
        # only provider stage with no executor-level concurrency: batches went
        # out one at a time and blocked, so the sole overlap was whatever a
        # provider arranged *inside* one call -- none at all for a provider
        # that does not split, and none across batches even for one that does.
        #
        # `pool.map` preserves input order and re-raises the first failure
        # deterministically, which is what the budget and error paths below
        # already assume.
        workers = max(1, min(config.max_concurrent, len(batches)))
        if workers == 1:
            for batch in batches:
                _embed_batch(batch)
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(_embed_batch, batches):
                pass

    def _publish(window: list[_EmbedWork]) -> None:
        """Publish one flush, then advance state for exactly its rows.

        Ordering is `FlushPublisher`'s, not this module's: a full rebuild
        clears state before its first write, state advances only after a write
        lands, and a warehouse failure is reported without the warehouse's own
        text. Those rules are identical for every flushing stage, and the one
        time each stage implemented them separately they diverged.
        """
        frame = pl.DataFrame(
            [
                _embedding_row(
                    item,
                    identity=identity,
                    vector_field=config.vector_field,
                    embedded_at=item.embedded_at or now,
                    schema=output_schema,
                )
                for item in window
            ],
            schema=output_schema,
        )
        with timings.phase("publish"):
            publisher.publish(
                write_full=lambda: adapter.materialize_full(
                    model.name,
                    frame,
                    options=warehouse_opts,
                ),
                write_incremental=lambda: adapter.materialize_incremental(
                    model.name,
                    frame,
                    key_col=config.id_field,
                    on_schema_change=(
                        model.on_schema_change
                        if publisher.first_publication
                        else "append_new_columns"
                    ),
                    options=warehouse_opts,
                    update_when_changed=update_filter_for_publish(
                        model.update_when_changed, reprocess_all=reprocess_all
                    ),
                ),
                state_records=[
                    StateRecord(item.record_id, item.input_fingerprint, code_version)
                    for item in window
                ],
            )

    run_status: str | None = None
    errors: list[str] = []

    def _embed_or_stop(window: list[_EmbedWork]) -> bool:
        nonlocal run_status
        try:
            _embed_window(window)
        except BudgetExceededError as error:
            run_status = "budget_exceeded"
            errors.append(f"BudgetExceededError: {error}")
            return False
        except Exception as error:
            # Provider and warehouse exceptions have different safe boundaries.
            raise RunError(
                f"Embed model '{model.name}' provider execution failed: "
                f"{artifact_error_text(error)}"
            ) from error
        return True

    def _next_prepared_window(
        windows: Iterator[list[_EmbedWork]], prior: list[_EmbedWork] | None
    ) -> list[_EmbedWork] | None:
        window = next(windows, None)
        if window is None:
            return None
        _apply_response_cache(window)
        if prior is not None:
            _apply_prior_window_reuse(window, prior)
        _apply_reuse(window)
        return window

    # Counted in source rows and advanced per flushed window: the operator
    # cares how much of the corpus is through, not how many provider requests
    # it took. The id pass already counted the upstream, so the total is known
    # even though both the windows and the read itself stream (issues #401, #410).
    with get_reporter().model_task(model.name, "embed", upstream_rows) as task:
        advanced = 0

        def _advance_published(window: list[_EmbedWork]) -> None:
            nonlocal processed, advanced
            processed += len(window)
            # Skipped source rows never enter a work window.
            consumed = processed + skipped
            task.advance(consumed - advanced)
            advanced = consumed
            window.clear()

        def _publish_and_advance(window: list[_EmbedWork] | None) -> None:
            if window is None:
                return
            _publish(window)
            _advance_published(window)

        def _await_prior(
            publishing: concurrent.futures.Future[None] | None,
            prior: list[_EmbedWork] | None,
        ) -> None:
            if publishing is None:
                return
            assert prior is not None
            publishing.result()
            _advance_published(prior)

        def _run_serial_windows() -> None:
            with closing(_iter_windows()) as windows:
                for window in windows:
                    _apply_response_cache(window)
                    _apply_reuse(window)
                    if not _embed_or_stop(window):
                        break
                    _publish(window)
                    _advance_published(window)

        def _run_overlapped_windows() -> None:
            # Prepare reads before submitting a write so the adapter is never
            # used from two threads at once. A failed preparation still owes
            # publication of the already-computed prior window.
            with (
                closing(_iter_windows()) as windows,
                concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool,
            ):
                prior: list[_EmbedWork] | None = None
                while True:
                    try:
                        window = _next_prepared_window(windows, prior)
                    except Exception:
                        _publish_and_advance(prior)
                        raise
                    if window is None:
                        break
                    publishing = (
                        pool.submit(_publish, prior) if prior is not None else None
                    )
                    try:
                        ready = _embed_or_stop(window)
                    except Exception:
                        _await_prior(publishing, prior)
                        raise
                    _await_prior(publishing, prior)
                    if not ready:
                        break
                    prior = window
                if run_status is None:
                    _publish_and_advance(prior)

        if not config.overlap_publication:
            _run_serial_windows()
        else:
            _run_overlapped_windows()
        if run_status is None:
            # Skipped rows after the final flush still count as consumed.
            task.advance(upstream_rows - advanced)

    deleted_count = 0
    try:
        if run_status is not None:
            pass  # a budget stop mutates nothing further
        elif not publisher.published_any and use_full:
            # Nothing to write, but a rebuild still owes the target its table.
            adapter.replace_state(state_scope, [])
            publisher.rows_written += adapter.materialize_full(
                model.name,
                _empty_embedding_frame(
                    schema_probe, vector_field=config.vector_field
                ),
                options=warehouse_opts,
            )
        if reconcile_removals and not use_full and run_status is None:
            for removed_page in _iter_removed_state_keys(
                adapter,
                state_scope,
                upstream=upstream,
                id_field=config.id_field,
                in_warehouse=removals_in_warehouse,
                processed_state=processed_state,
                predicates=read_predicates,
            ):
                page_target_keys: list[Any] = (
                    [
                        key
                        for record_id in removed_page
                        if (key := reuse_reader.target_key(record_id)) is not None
                    ]
                    if reuse_reader is not None
                    else []
                )
                adapter.delete_rows_and_state(
                    model.name,
                    key_col=config.id_field,
                    keys=page_target_keys,
                    state_scope=state_scope,
                    state_record_keys=removed_page,
                )
                deleted_count += len(removed_page)
    except AdapterError as e:
        raise RunError(str(e)) from e

    if usage_totals and pricing is not None:
        usage_totals["estimated_cost_usd"] = estimate_embedding_cost(
            usage_totals, pricing
        )
    metrics: dict[str, Any] = {
        "provider_calls": provider_calls,
        "batches": provider_batches,
        "cache_hits": cache_hits,
        "cache_misses": embedded_count,
        "rows_embedded": embedded_count,
        "metadata_updates": cache_hits,
        "response_cache_hits": response_cache_hits,
        "duplicate_text_hits": duplicate_text_hits,
        "prior_window_hits": prior_window_hits,
        **usage_totals,
        # Where the wall clock went (#432). Summed across threads, so these
        # can exceed `duration_seconds` once provider batches overlap -- that
        # ratio is the concurrency actually achieved, and is the point.
        **timings.as_metrics(),
    }
    return ModelRunResult(
        model_name=model.name,
        materialization=model.materialization,
        kind="embed",
        status=run_status,
        errors=errors,
        provider=identity.provider,
        provider_model=identity.model,
        provider_implementation=identity.implementation,
        documents_processed=processed,
        documents_skipped=skipped,
        # What was executed, not what was planned: a budget stop skips the
        # deletion pass, and a manifest claiming mutations that did not occur
        # is the kind of lie an operator acts on (issue #407 review).
        documents_deleted=deleted_count,
        rows_written=publisher.rows_written,
        metrics=metrics,
        artifact_metadata={"embedding": identity.to_dict()},
    )


def _open_response_cache(
    path: Path | None,
    *,
    model_name: str,
    identity: EmbeddingIdentity,
) -> EmbeddingResponseCache | None:
    """Open the profile's embedding cache before anything is spent.

    A path that cannot hold the cache fails the run here, where failing is
    free, rather than at the first write, where it would be paid for.
    """
    if path is None:
        return None
    try:
        return EmbeddingResponseCache(
            path, config_hash=identity.config_hash, dimensions=identity.dimensions
        )
    except ValueError as error:
        # The refusal is ours ("... must be a regular, non-symlink file").
        raise RunError(f"Embed model '{model_name}': {error}") from None
    except (OSError, duckdb.Error) as error:
        # Theirs can quote the path and the statement; the class name is
        # enough to locate it.
        raise RunError(
            f"Embed model '{model_name}': embedding.cache_path could not be "
            f"opened [{type(error).__name__}]"
        ) from None


def embed_input_fingerprint(record: dict[str, Any]) -> str:
    """The fingerprint state records for one upstream row. `stel plan --pending`
    compares against it too (issue #751), so it is defined once."""
    return canonical_fingerprint(record, domain="embedding-input-row", version=1)


def _layout_read_order(
    adapter: WarehouseAdapter,
    pruning: LayoutPruningColumns,
    *,
    upstream_columns: Sequence[str],
    id_field: str,
) -> tuple[str, ...]:
    """The column order to read the upstream in, so that each window of rows is
    narrow in the target's partition and cluster columns (issue #749).

    The pruned MERGE and the reuse read-back build their predicates from the
    batch's own min/max and distinct values, so they prune exactly as far as
    the batch is local. Rows in whatever order the warehouse returns them span
    the whole corpus -- a 128-row window covered nearly every month and dozens
    of symbols on a 3.67M-row table, and pruned almost nothing. Sorted by the
    partition column, then the cluster columns, a window is a few symbols in a
    few months.

    The id comes last: it makes the order total, so a resumed run cuts the same
    windows from the rows still to do. Layout columns the upstream does not
    carry are left out -- the batch cannot be local in a column it lacks -- and
    an adapter that cannot order a read, or a target with no layout, reads
    unordered as before.
    """
    if not adapter.supports(WarehouseCapability.ORDERED_TABULAR_READS):
        return ()
    available = set(upstream_columns)
    layout = tuple(
        column
        for column in pruning.columns
        if column in available and column != id_field
    )
    if not layout:
        return ()
    return (*layout, id_field)


@contextmanager
def _open_upstream_snapshot(
    adapter: WarehouseAdapter,
    upstream: str,
    *,
    model_name: str,
    batch_size: int,
    predicates: list[ReadPredicate],
    read_order: tuple[str, ...],
) -> Iterator[TableReadSnapshot]:
    """Open the upstream read, in `read_order` when there is one.

    The ordering is a cost optimization, never a correctness requirement: a
    window is correct however its rows were chosen, and only its pruning
    depends on locality. So an ordered open that fails -- a warehouse can
    refuse to sort a result this wide and this large (BigQuery's
    "resources exceeded") -- falls back to the unordered read instead of
    ending a run that has paid for nothing yet. The cost of the fallback is
    the pre-#749 publish bill, so it is said out loud, not absorbed.

    Only a failure to *open* is caught: the `yield` is outside the `try`, so an
    error while streaming rows still ends the run. A changed table is not
    retried either, because the unordered read would meet the same change.
    The unordered read is the original call, with no `order_by` keyword, so an
    adapter that predates the parameter is never handed it.
    """
    with ExitStack() as stack:
        snapshot: TableReadSnapshot | None = None
        if read_order:
            try:
                snapshot = stack.enter_context(
                    adapter.table_snapshot(
                        upstream,
                        batch_size=batch_size,
                        predicate=predicates,
                        order_by=read_order,
                    )
                )
            except TableSnapshotGenerationChangedError:
                raise
            except AdapterError as error:
                log.warning(
                    "Embed model '%s': reading '%s' in layout order failed (%s); "
                    "reading it unordered. Publishing will prune less, so expect "
                    "a larger warehouse bill for this run.",
                    model_name,
                    upstream,
                    error,
                )
        if snapshot is None:
            snapshot = stack.enter_context(
                adapter.table_snapshot(
                    upstream, batch_size=batch_size, predicate=predicates
                )
            )
        yield snapshot


def _validate_upstream_ids(
    adapter: WarehouseAdapter,
    table: str,
    id_field: str,
    model_name: str,
    predicates: Sequence[ReadPredicate] = (),
) -> int:
    """Validate the upstream id column and return its row count.

    One projected, streamed pass (issue #410) that keeps **no** id (issue
    #428). It used to accumulate a `set[str]` of every distinct id, purely so
    the caller could subtract it from the state keys to find removals; that
    set was the last O(corpus) term in the bounded-memory contract, measured
    at ~370MB over 3.6M rows and ~740MB on a resume, spent before any work
    began. Removal detection is a warehouse anti-join now
    (`_removed_state_keys`), so nothing here has to remember what it saw.

    NULL and empty ids are still counted while streaming, which costs two
    integers. Duplicates cannot be found that way without holding the domain,
    so `key_column` hands that check to the warehouse: both adapters evaluate
    it as one aggregate over the key alone at snapshot open.

    Still deliberately eager: these are contract violations the run should die
    on before it has paid a provider for a single call, and snapshot open --
    where the key-domain aggregate runs -- is before the first batch, let
    alone the first embedding.
    """
    total = 0
    null_count = 0
    empty_count = 0
    try:
        with adapter.table_snapshot(
            table,
            columns=[id_field],
            batch_size=_ID_BATCH_ROWS,
            predicate=list(predicates),
            key_column=id_field,
        ) as snapshot:
            for batch in snapshot:
                frame = pl.from_arrow(batch)
                assert isinstance(frame, pl.DataFrame)
                for value in frame[id_field].to_list():
                    total += 1
                    if value is None:
                        null_count += 1
                    elif not str(value):
                        empty_count += 1
    except AdapterError as error:
        raise RunError(
            f"Embed model '{model_name}': upstream `{id_field}` is not a valid "
            f"key domain ({error})"
        ) from None
    if null_count:
        raise RunError(
            f"Embed model '{model_name}': upstream `{id_field}` contains "
            f"{null_count} NULL value(s)"
        )
    if empty_count:
        raise RunError(
            f"Embed model '{model_name}': upstream `{id_field}` contains "
            f"{empty_count} empty value(s)"
        )
    return total


def _iter_removed_state_keys(
    adapter: WarehouseAdapter,
    scope: StateScope,
    *,
    upstream: str,
    id_field: str,
    in_warehouse: bool,
    processed_state: Mapping[str, StateValue],
    predicates: Sequence[ReadPredicate] = (),
) -> Iterator[list[str]]:
    """Yield bounded pages of state keys with no matching upstream row.

    The anti-join #428 asks for: the engine evaluates absence and yields only
    the keys to delete, where the set difference it replaces cost the whole
    key domain on both sides however little had changed. Pages arrive in
    ascending key order under one snapshot, so a concurrent write cannot make
    the scan skip or repeat a key.

    A **generator of pages**, not a list, so residency stays bounded even when
    the removal set is not -- an upstream emptied to zero rows removes the
    whole corpus, and materializing that would put the term back that this
    change exists to remove (PR #457 review).

    `in_warehouse` is false for id columns whose warehouse cast does not
    reproduce `str(value)` (see `warehouse_key_cast_matches_python`). Those
    reconcile in Python, where both sides go through the same `str()` that
    wrote the key: it costs the id domain again, but a wrong answer here
    deletes data.
    """
    if in_warehouse:
        probe = StateAbsenceProbe(
            table=upstream, key_column=id_field, predicates=()
        )
        with adapter.state_page_reader(
            scope, page_size=_REMOVAL_PAGE_ROWS, absent_from=probe
        ) as reader:
            for page in iter_validated_state_pages(reader):
                keys = [record.record_key for record in page]
                if keys:
                    yield keys
        return
    current: set[str] = set()
    with adapter.table_snapshot(
        upstream,
        columns=[id_field],
        batch_size=_ID_BATCH_ROWS,
        predicate=list(predicates),
    ) as snapshot:
        for batch in snapshot:
            frame = pl.from_arrow(batch)
            assert isinstance(frame, pl.DataFrame)
            current.update(
                str(value) for value in frame[id_field].to_list() if value is not None
            )
    missing = sorted(set(processed_state) - current)
    for offset in range(0, len(missing), _REMOVAL_PAGE_ROWS):
        yield missing[offset : offset + _REMOVAL_PAGE_ROWS]


def _matches_window_layout(
    layout: tuple[Any, ...], checks: Sequence[tuple[int, ReadPredicate]]
) -> bool:
    for index, predicate in checks:
        value = layout[index]
        bound = predicate.value
        if predicate.operator is ReadPredicateOperator.IN:
            assert isinstance(bound, tuple)
            if value not in bound:
                return False
            continue
        # A target can still carry an older layout type. Comparing unlike
        # bounds or mixing naive and aware datetimes cannot prove a match.
        if bound is None or type(value) is not type(bound):
            return False
        if isinstance(value, datetime) and isinstance(bound, datetime):
            if (value.utcoffset() is None) != (bound.utcoffset() is None):
                return False
        if predicate.operator is ReadPredicateOperator.GREATER_THAN_OR_EQUAL:
            if not value >= bound:
                return False
        else:
            assert predicate.operator is ReadPredicateOperator.LESS_THAN_OR_EQUAL
            if not value <= bound:
                return False
    return True


class _EmbeddingReuseReader:
    """Bounded, content-addressed reads of the existing embed target.

    Two issues shaped this. #401 made the reads bounded: the resume path used
    to load the whole target into Python dicts, vectors included -- ~25KB per
    768-dim row, ~90GB at 3.6M chunks -- and it is reachable only on resume,
    when the corpus has already proven itself too large for exactly that.
    #665 made them content-addressed, which is a correctness-of-cost change:

    - **The reuse key is the text, not the row.** Lookups were keyed by row
      id with the text hash checked afterwards, so a corpus whose *ids*
      changed got no hits and re-paid the provider for text it had already
      embedded. astrolabe's SEC corpus did exactly that -- an agent_context
      wrapper hop re-keyed 3.67M chunks onto `context_id`, every vector was
      discarded, and the corpus was embedded about 1.9 times. Keyed on
      `embedding_input_hash`, a re-keyed or re-chunked row whose text did not
      change reuses its vector.
    - **The vector column is read only for rows that can hit.** The id/hash
      index is consulted first, in memory, so a row whose text is new costs
      no vector read at all. On BigQuery that column is most of the table
      (21.3 GiB per lookup job on that corpus, issue #664).

    What the run holds, and why each part:

    - **The id, text-hash and config-hash columns, once.** State keys are
      stringified ids, but the target column may be typed (a numeric id is a
      tested contract), so deleting removed rows and pushing keyed predicates
      both need the *typed* value. One streamed, projected pass builds both
      maps: no vectors, residency proportional to key count rather than row
      width. The config hash is read to *exclude* rows this run cannot use,
      so it shrinks the index rather than growing it.
    - **Reuse columns, one window at a time.** A keyed IN predicate over the
      typed ids of rows whose text the window actually wants, projected to
      the hash/vector columns, so residency is bounded by `flush_every`
      whatever the corpus size.
    - **Scoped to those rows' own layout values** (issue #664). A keyed read
      of a column that is neither the partition nor a clustering key scans
      the whole column -- 21 GiB per lookup on a 3.67M-row table, nearly all
      of it the vector column -- so each lookup also carries a range over the
      target's partition column and value lists over its clustering columns,
      which is what lets BigQuery skip the storage outside them. The values
      are the *found rows'*, read in the key pass, not the window's: a
      content-addressed hit is usually another row (re-keyed, or the same
      boilerplate under another symbol), so predicates built from the
      window's values would prune away exactly the rows reuse exists to
      find. Built from the rows being fetched, the predicates cannot exclude
      one in an unfiltered run. A filtered run deliberately limits reuse to
      the same slice and to the layout bounds available from the input window.

    The target is mutable by design: every successful window publishes before
    the next lookup. A BigQuery query result is immutable, but eventually
    consistent table metadata can advance while that result is being consumed.
    Generation-change retries therefore live here, at the only caller that can
    discard an advisory target read safely; upstream snapshots remain strict.
    """

    _SNAPSHOT_ATTEMPTS = 3

    def __init__(
        self,
        adapter: WarehouseAdapter,
        table: str,
        *,
        config: Any,
        config_hash: str,
        pruning: LayoutPruningColumns,
        timings: PhaseTimings,
        read_predicates: Sequence[ReadPredicate] = (),
    ) -> None:
        self._adapter = adapter
        self._table = table
        self._timings = timings
        self._id_field = config.id_field
        self._config_hash = config_hash
        self._columns = (
            config.id_field,
            "embedding_input_hash",
            "embedding_config_hash",
            config.vector_field,
            "embedded_at",
        )
        self._pruning = pruning
        self._read_predicates = tuple(read_predicates)
        self._usable = False
        self._target_keys: dict[str, Any] = {}
        # One primary representative per distinct text hash, indexed only
        # for rows recorded under this run's embedding configuration.
        #
        # An unfiltered run can use any row carrying the hash under that
        # config, since each holds a vector for the same text. Filtering by config is
        # what stops a stale row shadowing a usable one: a target can hold
        # the same text twice under two configs (duplicate text plus a config
        # change plus a partial publish), and indexing without the filter
        # kept whichever row the unordered scan saw last -- which, when that
        # was the old-config row, meant fetching it, rejecting it, and paying
        # to re-embed text the target already held a current vector for
        # (Codex review on #671).
        self._keys_by_text_hash: dict[str, Any] = {}
        # That representative's values on the target's layout columns, in
        # `self._pruning.columns` order, so a lookup can be scoped to where
        # the rows it fetches actually live (issue #664). Empty when the
        # target has no layout -- the common case pays nothing for it. The
        # tuples are interned: a layout column is low-cardinality by design
        # (a month, a symbol), so 3.67M rows share a few thousand tuples and
        # the cost per hash is one dict slot.
        self._layout_by_text_hash: dict[str, tuple[Any, ...]] = {}
        # Scoped runs also retain one key per other layout for duplicate
        # hashes. A unique hash or duplicates at one layout need no entry.
        self._scoped_alternatives: dict[str, dict[tuple[Any, ...], Any]] = {}
        self._load_keys()

    def _load_keys(self) -> None:
        # Schema probe via a zero-row read, not a snapshot: the DuckDB
        # snapshot's close() rolls back its transaction but does not close an
        # unexhausted Arrow reader, and that reader pins the database file.
        # Every other snapshot consumer iterates to exhaustion, which is why
        # the leak stayed invisible until a probe that never iterates.
        names = set(self._adapter.read_table_schema(self._table).columns)
        if not set(self._columns).issubset(names):
            # A pre-embed table (or an older contract) has nothing to reuse;
            # the old whole-table loader answered {} here too.
            return
        if any(predicate.column not in names for predicate in self._read_predicates):
            # An older target without a filter column cannot provide scoped
            # reuse. The provider or response cache can still supply vectors.
            return
        # The layout is declared on the model and the predicates run against
        # the target, so a layout column the target does not have (declared
        # after the table was built, say) is dropped here rather than failing
        # every lookup at snapshot open. The id column is never a layout
        # predicate: the lookup already filters on it.
        self._pruning = LayoutPruningColumns(
            (
                self._pruning.range_column
                if self._pruning.range_column in names
                and self._pruning.range_column != self._id_field
                else None
            ),
            tuple(
                column
                for column in self._pruning.membership_columns
                if column in names and column != self._id_field
            ),
        )
        self._retry_snapshot_read(self._read_target_keys_once)
        self._usable = True

    def _read_target_keys_once(self) -> None:
        # Rebuilt from empty on every attempt: a generation-change retry
        # discards a partial read, and merging one into the previous
        # attempt's map would leave rows from two generations.
        target_keys: dict[str, Any] = {}
        keys_by_text_hash: dict[str, Any] = {}
        layout_by_text_hash: dict[str, tuple[Any, ...]] = {}
        scoped_alternatives: dict[str, dict[tuple[Any, ...], Any]] = {}
        interned: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        with self._timings.phase("reuse"):
            with self._adapter.table_snapshot(
                self._table,
                columns=[
                    self._id_field,
                    "embedding_input_hash",
                    "embedding_config_hash",
                    *self._pruning.columns,
                ],
                batch_size=100_000,
                predicate=self._read_predicates or None,
            ) as snapshot:
                for batch in snapshot:
                    self._index_batch(
                        batch,
                        target_keys,
                        keys_by_text_hash,
                        layout_by_text_hash,
                        scoped_alternatives,
                        interned,
                    )
        self._target_keys = target_keys
        self._keys_by_text_hash = keys_by_text_hash
        self._layout_by_text_hash = layout_by_text_hash
        self._scoped_alternatives = scoped_alternatives

    def _index_batch(
        self,
        batch: Any,
        target_keys: dict[str, Any],
        keys_by_text_hash: dict[str, Any],
        layout_by_text_hash: dict[str, tuple[Any, ...]],
        scoped_alternatives: dict[str, dict[tuple[Any, ...], Any]],
        interned: dict[tuple[Any, ...], tuple[Any, ...]],
    ) -> None:
        frame = pl.from_arrow(batch)
        assert isinstance(frame, pl.DataFrame)
        layout_columns = self._pruning.columns
        layouts = (
            zip(*(frame[column].to_list() for column in layout_columns), strict=True)
            if layout_columns
            else None
        )
        for value, text_hash, config_hash in zip(
            frame[self._id_field].to_list(),
            frame["embedding_input_hash"].to_list(),
            frame["embedding_config_hash"].to_list(),
            strict=True,
        ):
            layout = next(layouts) if layouts is not None else ()
            if value is None:
                continue
            target_keys[str(value)] = value
            # A row with no hash cannot be found by content, and a row from
            # another embedding configuration holds a vector this run cannot
            # use. Both still answer `target_key` for removals, which is why
            # these skip the index rather than the row.
            if not isinstance(text_hash, str) or not text_hash or config_hash != self._config_hash:
                continue
            if layouts is not None:
                layout = interned.setdefault(layout, layout)
                if self._read_predicates and text_hash in layout_by_text_hash:
                    if layout != layout_by_text_hash[text_hash]:
                        scoped_alternatives.setdefault(text_hash, {})[layout] = value
                    continue
                layout_by_text_hash[text_hash] = layout
            keys_by_text_hash[text_hash] = value

    def _retry_snapshot_read[T](self, operation: Callable[[], T]) -> T:
        for attempt in range(1, self._SNAPSHOT_ATTEMPTS + 1):
            try:
                return operation()
            except TableSnapshotGenerationChangedError:
                if attempt == self._SNAPSHOT_ATTEMPTS:
                    raise
                log.debug(
                    "embed reuse target '%s' changed during snapshot; "
                    "discarding the attempt and retrying (%d/%d)",
                    self._table,
                    attempt,
                    self._SNAPSHOT_ATTEMPTS,
                )
        raise AssertionError("unreachable")

    def target_key(self, record_id: str) -> Any | None:
        """The typed id column value for a stringified record id, if present."""
        return self._target_keys.get(record_id)

    # Bounded independently of flush_every: the window size is a publication
    # cadence with no upper limit, while TableReadRequest caps batch_size at
    # 100,000 and an IN list is SQL parameters -- copying the window length
    # into either turns a legal `flush_every: 200000` into a resume that
    # fails before embedding begins.
    _LOOKUP_KEYS_PER_READ = 10_000

    def rows_for(
        self,
        text_hashes: Sequence[str],
        *,
        upstream_rows: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, dict[str, Any]]:
        """Reuse rows for the window's text hashes, keyed by text hash.

        Keyed by content on both ends: the caller asks by text hash and is
        answered by text hash, so a row whose id moved still answers for its
        text (issue #665). A hash the target does not hold is dropped here,
        before any read -- which is what keeps the vector column out of a
        lookup that cannot hit.
        """
        if not self._usable:
            return {}
        window_predicates = (
            layout_pruning_predicates(self._pruning, upstream_rows, exclude=self._id_field)
            if upstream_rows
            else ()
        )
        layout_columns = self._pruning.columns
        window_checks = [
            (layout_columns.index(predicate.column), predicate) for predicate in window_predicates
        ]
        typed: list[tuple[Any, tuple[Any, ...]]] = []
        unknown = 0
        untyped = 0
        for text_hash in dict.fromkeys(text_hashes):
            key = self._keys_by_text_hash.get(text_hash)
            if key is None:
                unknown += 1
                continue
            layout = self._layout_by_text_hash.get(text_hash, ())
            if window_checks and not _matches_window_layout(layout, window_checks):
                alternate = next(
                    (
                        (candidate_key, candidate_layout)
                        for candidate_layout, candidate_key
                        in self._scoped_alternatives.get(text_hash, {}).items()
                        if _matches_window_layout(candidate_layout, window_checks)
                    ),
                    None,
                )
                if alternate is None:
                    continue
                key, layout = alternate
            # A key the predicate contract cannot carry (DuckDB DECIMAL,
            # BigQuery NUMERIC) skips reuse rather than failing the resume:
            # the row re-embeds -- correct output, paid call -- which is the
            # same price the row would pay if its text had changed.
            if not isinstance(key, str | int | float | bool | date | datetime):
                untyped += 1
                continue
            typed.append((key, layout))
        if untyped:
            log.debug(
                "embed reuse lookup skipped %d text hash(es) whose target row "
                "has a non-scalar key type",
                untyped,
            )
        if unknown:
            log.debug(
                "embed reuse lookup skipped %d text hash(es) the target does "
                "not hold, without reading the vector column",
                unknown,
            )
        found: dict[str, dict[str, Any]] = {}
        for offset in range(0, len(typed), self._LOOKUP_KEYS_PER_READ):
            chunk = typed[offset : offset + self._LOOKUP_KEYS_PER_READ]
            found.update(
                self._retry_snapshot_read(
                    partial(self._read_rows_for_chunk, chunk, window_predicates)
                )
            )
        return found

    def _read_rows_for_chunk(
        self,
        chunk: Sequence[tuple[Any, tuple[Any, ...]]],
        window_predicates: Sequence[ReadPredicate],
    ) -> dict[str, dict[str, Any]]:
        # Still predicated on the id column, not on `embedding_input_hash`:
        # the id is what the index resolved to, and keeping the predicate on
        # it means no adapter learns a second keyed-read shape. The hash is
        # the *lookup* key; the id is how the row is fetched.
        layout_columns = self._pruning.columns
        target_predicates = layout_pruning_predicates(
            self._pruning,
            [dict(zip(layout_columns, layout, strict=True)) for _, layout in chunk],
            exclude=self._id_field,
        )
        window_columns = {predicate.column for predicate in window_predicates}
        predicates = [
            ReadPredicate(
                self._id_field,
                ReadPredicateOperator.IN,
                tuple(key for key, _ in chunk),
            ),
            *(
                predicate
                for predicate in target_predicates
                if predicate.column not in window_columns
            ),
            *window_predicates,
            *self._read_predicates,
        ]
        found: dict[str, dict[str, Any]] = {}
        # Credited whole -- open, pull, and the dict build -- where the
        # upstream `read` phase credits only the pull. The difference is not
        # inconsistency: upstream opens one snapshot per *run*, so its open is
        # a rounding error and its shaping is the corpus. This opens one per
        # *window* (a query job and a read session each time on BigQuery), so
        # the open is the cost this path is most likely to pay, and the
        # shaping it over-counts is a dict build over at most
        # `_LOOKUP_KEYS_PER_READ` rows against a warehouse round trip.
        #
        # `snapshot.timings` is deliberately *not* merged. The adapter reports
        # transfer/decode under fixed names, and folding a per-window lookup
        # into the same keys would destroy the one signal #454 needs: what
        # share of the *upstream* read is transfer rather than decode.
        with self._timings.phase("reuse"):
            with self._adapter.table_snapshot(
                self._table,
                columns=list(self._columns),
                predicate=predicates,
                batch_size=len(chunk),
            ) as snapshot:
                for batch in snapshot:
                    found.update(self._rows_from_batch(batch))
        return found

    def _rows_from_batch(self, batch: Any) -> dict[str, dict[str, Any]]:
        frame = pl.from_arrow(batch)
        assert isinstance(frame, pl.DataFrame)
        # Keyed by the row's own `embedding_input_hash`, which is what makes
        # the caller's `existing["embedding_input_hash"] == item.text_hash`
        # check unnecessary rather than merely redundant: a row can only be
        # found under the hash it actually carries.
        return {
            text_hash: row
            for row in frame.iter_rows(named=True)
            if isinstance(text_hash := row.get("embedding_input_hash"), str)
            and text_hash
        }

def _coerce_embedding_vector(
    value: Any,
    *,
    dimensions: int,
) -> tuple[float, ...] | None:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        return None
    if len(value) != dimensions:
        return None
    if any(
        isinstance(item, bool)
        or not isinstance(item, int | float)
        or not isfinite(item)
        for item in value
    ):
        return None
    return tuple(float(item) for item in value)


def _embedding_row(
    item: _EmbedWork,
    *,
    identity: EmbeddingIdentity,
    vector_field: str,
    embedded_at: str,
    schema: Mapping[str, Any],
) -> dict[str, Any]:
    assert item.vector is not None
    # A list column keeps its list: as JSON text it does not fit the column, and
    # polars writes null without a word. `access_groups` is one (issue #1086).
    row = {
        key: value if key in schema and schema[key].is_nested() else scalarize(value)
        for key, value in item.record.items()
    }
    row[vector_field] = list(item.vector)
    row.update(
        {
            "embedding_provider": identity.provider,
            "embedding_model": identity.model,
            "embedding_dimensions": identity.dimensions,
            "embedding_provider_implementation": identity.implementation,
            "embedding_input_hash": item.text_hash,
            "embedding_config_hash": identity.config_hash,
            "embedded_at": embedded_at,
        }
    )
    return row


def _refuse_generated_column_collisions(
    columns: Sequence[str],
    *,
    generated: set[str],
    model_name: str,
    upstream: str,
) -> None:
    """Refuse an upstream that already holds a column stel generates.

    Case-insensitive because the collision is stel's to lose either way: the
    output row is built from the upstream record and then has every generated
    field written over it, so an upstream `Embedding_Model` is discarded just
    as surely as an `embedding_model` would be.

    Called twice (issue #653, PR #654 review). Once against the zero-row
    probe, before the run spends anything, and once against the columns the
    read actually returned -- a collision that arrives between the two is
    invisible to the first call, and `_refuse_unpublishable_upstream_columns`
    cannot see it either, because the name is in the output schema as the
    field stel generates.
    """
    generated_names = {name.casefold() for name in generated}
    collisions = sorted(
        column for column in columns if column.casefold() in generated_names
    )
    if collisions:
        raise RunError(
            f"Embed model '{model_name}': upstream '{upstream}' already contains "
            f"generated embedding column(s): {', '.join(collisions)}"
        )


def _refuse_unpublishable_upstream_columns(
    read_columns: Sequence[str],
    *,
    probed: Sequence[str],
    generated: set[str],
    model_name: str,
    upstream: str,
) -> None:
    """Refuse a publish that would lose a column rather than write it (#653).

    The output schema is fixed from a zero-row probe taken before this read,
    and every flush frame is built with it -- `pl.DataFrame(rows, schema=...)`
    keeps the keys the schema names and discards the rest without a word. An
    upstream column the probe did not see is therefore published as though it
    did not exist, while state advances for every row and the sync watermark
    records the model as caught up. The failure is silent, it does not
    recover, and it surfaces only downstream: a search model reading the
    table fails on the missing column on every subsequent run, and the
    documented way out (`--full-refresh`) also turns off vector reuse, so one
    string column costs a whole corpus of provider calls to restore.

    Compared against the **probed** columns rather than against the output
    schema, and preceded by the collision check. The output schema is the
    probed columns plus the generated fields, so subtracting it would hide a
    late column that happens to carry a generated field's name: present in
    the schema, overwritten in the row, published and state-advanced (PR #654
    review). Those two are different faults with different fixes -- rename
    the upstream column, or re-run -- so they keep their own messages.

    Checked at snapshot open rather than at the publish that would lose the
    column, because snapshot open is before the first provider call -- a run
    that cannot write what it is reading should not be paid for first.
    """
    _refuse_generated_column_collisions(
        read_columns, generated=generated, model_name=model_name, upstream=upstream
    )
    dropped = sorted(set(read_columns) - set(probed))
    if not dropped:
        return
    raise RunError(
        f"Embed model '{model_name}': upstream '{upstream}' has column(s) "
        f"{', '.join(dropped)} that this run's output schema does not "
        "describe, so publishing would drop them and still record the model "
        "as caught up. The schema is probed once before the read, and the "
        "upstream gained the column(s) after that; re-run to pick them up."
    )


def _embedding_output_schema(
    source: pl.DataFrame,
    *,
    vector_field: str,
) -> dict[str, Any]:
    """The output schema, fixed for the whole run.

    Every flush frame is built with this rather than inferred from its own
    rows (issue #401 review). A passthrough column that happens to be all-NULL
    in the first flush would otherwise infer as Null, the target column would
    be created from that, and a later flush carrying real values would fail on
    conversion -- after its provider calls had been paid for.
    """
    schema: dict[str, Any] = dict(source.schema)
    schema.update(
        {
            vector_field: pl.List(pl.Float64),
            "embedding_provider": pl.String,
            "embedding_model": pl.String,
            "embedding_dimensions": pl.Int64,
            "embedding_provider_implementation": pl.String,
            "embedding_input_hash": pl.String,
            "embedding_config_hash": pl.String,
            "embedded_at": pl.String,
        }
    )
    return schema


def _empty_embedding_frame(
    source: pl.DataFrame,
    *,
    vector_field: str,
) -> pl.DataFrame:
    return pl.DataFrame(
        schema=_embedding_output_schema(source, vector_field=vector_field)
    )
