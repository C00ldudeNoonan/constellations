"""Append-only warehouse logs (issues #306, #329, #580).

Three histories share one mechanism: the per-run inference usage log, the MCP
query log, and the grants audit log. All add rows and never rewrite them, and
all create their relation on first write — so the module that writes them is
one place, not three.

They do **not** share one contract, and the difference is the whole reason the
third one is called out separately below.

Three rules hold for everything written here, and they are why this is a
narrow module rather than a convenience wrapper around `append_rows`:

**Never fail the thing being logged — except the audit log.** A log is
observability, not the work. A warehouse that rejects the write, a permission
the operator forgot, a relation someone renamed — none of that may turn a
successful run into a failed one, or a served MCP answer into an error. Writes
are best-effort and failures are logged at warning level, once, with the
exception class rather than its text.

The grants audit log inverts this, because it is not observability. It records
who changed access to governed data, and a best-effort audit trail is worse
than none: it has holes exactly where the warehouse was struggling, and it
reads as complete. So `write_audit_rows` raises where `write_rows` warns, and
the caller is expected to surface that rather than continue. See #580.

**Resolved identity and aggregates only.** No prompt text, no document text,
no credential values, and no credential *environment-variable names* — the
same rule artifacts follow. The one exception is the MCP query log's
`query_text`, which is user-authored, off by default, and gated behind its own
`capture_query_text` opt-in separate from `enabled`.

**Fingerprints answer most questions.** A query fingerprint tells you which
questions repeat and which return nothing without storing what anyone typed,
so it is always written and the raw text never has to be.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import polars as pl

from .config.profile import AppendLogConfig
from .hashing import canonical_fingerprint

log = logging.getLogger(__name__)

# Fingerprint domain for an MCP query string. Pinned in
# tests/test_frozen_names.py: this value is written into a persisted log, and
# a drift silently splits one question's history into two.
QUERY_FINGERPRINT_DOMAIN = "mcp-query"


# Explicit column types for each log, because the first batch must not decide
# the persisted schema (Codex review, #333). A first invocation with no LLM
# model leaves `provider` null, and polars infers `Null` — which DuckDB
# materializes as an integer column that every later row containing an actual
# provider name then fails to convert into. Combined with the best-effort
# catch, that failure is silent and the history sticks at its first row
# forever. Declaring the types up front is the fix; changing one is a schema
# change to an existing table, so treat these tuples as a contract.
RUN_LOG_SCHEMA: dict[str, Any] = {
    "invocation_id": pl.String,
    "profile_target": pl.String,
    "model_name": pl.String,
    "kind": pl.String,
    "status": pl.String,
    "provider": pl.String,
    "provider_model": pl.String,
    "provider_implementation": pl.String,
    "backend": pl.String,
    # Which prompt this model ran under (issue #303). #306 specified these
    # columns; they stayed null until versioned prompts existed to fill them,
    # which is what makes "did v4 cost more per row than v3" a query.
    "prompt_name": pl.String,
    "prompt_version": pl.String,
    "rows_processed": pl.Int64,
    "rows_skipped": pl.Int64,
    "rows_written": pl.Int64,
    "api_calls": pl.Int64,
    "cache_hits": pl.Int64,
    "input_tokens": pl.Int64,
    "output_tokens": pl.Int64,
    "estimated_cost_usd": pl.Float64,
    "duration_seconds": pl.Float64,
    "started_at": pl.String,
    "completed_at": pl.String,
    # Null for `stel run`, which has no notion of tests, and for a model a
    # build skipped. `stel build` fills these from its own per-model test
    # results (issue #575) -- counts only, same "identity and aggregates" rule
    # as everything else in this row.
    "tests_passed": pl.Int64,
    "tests_failed": pl.Int64,
    "tests_warned": pl.Int64,
    "tests_skipped": pl.Int64,
}

QUERY_LOG_SCHEMA: dict[str, Any] = {
    "logged_at": pl.String,
    # Which tool served the call (issue #528). The log began as one row per
    # `search_context`, so every other column is search-shaped; the columns a
    # tool has no answer for are null rather than zero, and `tool` is what
    # tells a reader which of those nulls mean "not applicable".
    "tool": pl.String,
    # Request and client identity (issue #528). Nullable throughout: a direct
    # service call has no MCP client, and an older client may send no
    # `clientInfo`. BigQuery appends allow field addition, so a log written by
    # an earlier stel widens rather than breaking on the first new write.
    "request_id": pl.String,
    "client_name": pl.String,
    "client_version": pl.String,
    "transport": pl.String,
    "principal_id": pl.String,
    "tenant_id": pl.String,
    "model_name": pl.String,
    # What the call asked for, when that is one thing: a document id, or a
    # lineage reference. Null for a search, whose subject is the query.
    "target_id": pl.String,
    "mode": pl.String,
    "query_fingerprint": pl.String,
    "query_text": pl.String,
    "requested_limit": pl.Int64,
    "result_count": pl.Int64,
    "zero_results": pl.Boolean,
    "returned_chunk_ids": pl.List(pl.String),
    "top_score": pl.Float64,
    "elapsed_ms": pl.Float64,
    # The request as made, and where its time went (issue #528). `filters`
    # and `phase_ms` are JSON strings rather than nested types: both are
    # open-ended shapes, and a log that outlives the release which wrote it
    # should not need a schema migration to record one more phase.
    "candidate_limit": pl.Int64,
    "filters": pl.String,
    # How short an answer a search asked for, and how many of its rows the
    # budget then cost (issue #1154). Numbers and a level name, no content.
    # `result_count` and `returned_chunk_ids` are what the search found, before
    # those rows were dropped.
    "detail": pl.String,
    "snippet_chars": pl.Int64,
    "max_entities": pl.Int64,
    "response_budget_chars": pl.Int64,
    "rows_dropped": pl.Int64,
    "phase_ms": pl.String,
    "served_generation": pl.String,
    "served_generations": pl.String,
    # Whether the pinned generation was the ready one or the last good one
    # kept alive after a failed republish, and why, when it was the latter
    # (issue #617, ask 3). Null for a refused call: there is no lease to ask.
    "served_degraded": pl.Boolean,
    "served_safe_error_code": pl.String,
    # Null on a served answer; the contract code on a refused one. A refused
    # request used to log nothing at all, which made the log silent about
    # exactly the traffic an operator most wants to see.
    "error_code": pl.String,
    # A personal server that reads a group's (ADR-0082). `scope` is which side
    # the call addressed, null on a server with no `mcp-upstream`. Every column
    # above describes this server's own retrieval, so on a `group` row the ones
    # about a model or an outcome are null. The group's answer is a count or an
    # error code from the contract's enum: no id, text or message of its own.
    "scope": pl.String,
    "group_model": pl.String,
    "group_result_count": pl.Int64,
    "group_error_code": pl.String,
}


# The grants audit log (issue #580). `stel grants revoke` is a hard delete, so
# the relation holds only the present tense; this is what answers "who was
# entitled to what, and since when".
#
# Explicit types for the same reason the other two logs declare them: the first
# batch must not decide the persisted schema. `value` is null on a revoke that
# removed every value of an attribute, so a first write of exactly that shape
# would otherwise infer `Null` and reject every later row.
GRANT_AUDIT_SCHEMA: dict[str, Any] = {
    "logged_at": pl.String,
    # grant | revoke | identity_set | identity_clear
    "action": pl.String,
    "subject_id": pl.String,
    "attribute": pl.String,
    # Null when a revoke named no value and removed every one of them.
    "value": pl.String,
    "rows_affected": pl.Int64,
    # Advisory only, and labelled as such wherever it is read: whoever can run
    # `stel grants` can set STEL_GRANTS_ACTOR, exactly as they can write the
    # relation. It answers "which job did this" on a shared host, not "prove
    # who did this".
    "actor": pl.String,
    "profile_target": pl.String,
}

# Named off the grants relation rather than configured separately: two flags
# that must agree is a way for them to disagree, and an audit log written
# somewhere nobody looks is the failure this exists to prevent.
AUDIT_RELATION_SUFFIX = "_audit"


def audit_relation_for(grants_relation: str) -> str:
    """The audit relation paired with a grants relation."""
    return f"{grants_relation}{AUDIT_RELATION_SUFFIX}"


class SupportsAppend(Protocol):
    """The one adapter capability a log writer needs.

    Narrower than `WarehouseAdapter` on purpose: this module appends rows and
    does nothing else with a warehouse, and the narrow type is what lets a
    test substitute a two-line double for the whole adapter.
    """

    def append_rows(self, table: str, df: pl.DataFrame) -> int: ...


def query_fingerprint(query: str) -> str:
    """Stable identity for a query string, without storing the string.

    Normalized on whitespace and case so the same question asked twice reads
    as one — the point is grouping repeats and spotting zero-result questions,
    not distinguishing typography.
    """
    normalized = " ".join(query.split()).casefold()
    return canonical_fingerprint({"query": normalized}, domain=QUERY_FINGERPRINT_DOMAIN)


def write_rows(
    adapter: SupportsAppend,
    config: AppendLogConfig | None,
    rows: list[dict[str, Any]],
    *,
    schema: dict[str, Any],
    what: str,
) -> int:
    """Append `rows` to the configured log relation. Best-effort by contract.

    Returns the number of rows written, or 0 when the log is disabled, there
    is nothing to write, or the write failed. `what` names the log in the
    warning so an operator can tell which one is misconfigured.
    """
    if config is None or not config.enabled or not rows:
        return 0
    try:
        return adapter.append_rows(
            config.relation, pl.DataFrame(rows, schema=schema)
        )
    except Exception as error:
        # Deliberately broad, and deliberately not re-raised: see the module
        # docstring. The class name locates the failure without echoing
        # warehouse text into logs.
        log.warning(
            "Could not write %s to '%s' [%s]; the run is unaffected",
            what,
            config.relation,
            type(error).__name__,
        )
        return 0


class AuditLogError(Exception):
    """An audit row could not be written (issue #580).

    Deliberately not silent, and deliberately not an `AdapterError`: the
    caller has to be able to tell "the warehouse refused the audit write" from
    "the warehouse refused the change", because those need opposite things
    said to the operator. The change has already been applied by the time this
    is raised, and the message must say so.
    """


def write_audit_rows(
    adapter: SupportsAppend,
    relation: str,
    rows: list[dict[str, Any]],
) -> int:
    """Append audit rows, raising if they cannot be written.

    The inverse of `write_rows`' contract, for the reason in the module
    docstring: an audit trail that silently drops rows under exactly the
    conditions that make writes fail is not an audit trail. There is no
    `enabled` flag either — a switch that turns the record off is a switch
    that makes the record untrustworthy, and the relation is created on first
    write, so there is nothing for an operator to set up.
    """
    if not rows:
        return 0
    try:
        return adapter.append_rows(relation, pl.DataFrame(rows, schema=GRANT_AUDIT_SCHEMA))
    except Exception as error:
        # The class name, not the warehouse's text: the same rule the rest of
        # this module follows about what reaches a log or a console.
        raise AuditLogError(
            f"The change was applied, but could not be recorded in the audit "
            f"log '{relation}' [{type(error).__name__}]. The grants relation "
            "and the audit log are now out of step; reconcile them before "
            "relying on the audit history."
        ) from None


# ─── run log (issue #306) ───────────────────────────────────────────────────

# Usage keys the backends already meter. Read rather than re-measured: this is
# a durable sink for numbers stel computes anyway, not a second meter.
_USAGE_KEYS = ("api_calls", "cache_hits", "input_tokens", "output_tokens")


def _usage(metrics: Mapping[str, Any], key: str) -> int:
    value = metrics.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0
    return max(int(value), 0)


_TEST_COUNT_KEYS = ("tests_passed", "tests_failed", "tests_warned", "tests_skipped")


def _test_counts(
    test_results: Sequence[Any] | None, result: Any
) -> dict[str, int | None]:
    """Per-model test outcome counts, or null when no tests could have run:
    the caller has no notion of tests at all (`stel run`), or the model was
    skipped because an upstream failed. Null is not zero -- zero means the
    build ran the model's tests and there were none to report."""
    if test_results is None or result.status == "skipped":
        return dict.fromkeys(_TEST_COUNT_KEYS)
    model_tests = [t for t in test_results if t.model_name == result.model_name]
    return {
        "tests_passed": sum(1 for t in model_tests if t.status == "pass"),
        "tests_failed": sum(1 for t in model_tests if t.status == "fail"),
        "tests_warned": sum(1 for t in model_tests if t.status == "warn"),
        "tests_skipped": sum(1 for t in model_tests if t.status == "skipped"),
    }


def run_log_rows(
    results: Sequence[Any],
    *,
    invocation_id: str,
    started_at: str,
    completed_at: str,
    profile_target: str,
    test_results: Sequence[Any] | None,
) -> list[dict[str, Any]]:
    """One row per model per invocation (issue #306).

    Identity and aggregates only: which model ran, under which resolved
    provider, how much it processed and what that cost. No prompt text, no
    document text, no credential names — the artifact rules, applied to a
    table that outlives the run. `test_results` (issue #575) folds in a
    build's per-model test outcome, which a plain run has no notion of.
    """
    rows: list[dict[str, Any]] = []
    for result in results:
        metrics = result.metrics or {}
        # `estimated_cost_usd` is what extraction publishes once the profile
        # sets `pricing:` — it already folds in provider-reported spend where
        # the provider gives it. `reported_cost_usd` is the per-call provider
        # figure and only stands in when no estimate was computed. Reading
        # only the latter left the column null on the normal path, which is
        # precisely the cross-run spend query this log exists for (Codex
        # review, #333).
        cost = metrics.get("estimated_cost_usd")
        if cost is None:
            cost = metrics.get("reported_cost_usd")
        rows.append(
            {
                "invocation_id": invocation_id,
                "profile_target": profile_target,
                "model_name": result.model_name,
                "kind": result.kind,
                "status": result.status
                or ("error" if result.errors else "success"),
                "provider": result.provider,
                "provider_model": result.provider_model,
                "provider_implementation": result.provider_implementation,
                "backend": result.backend,
                "prompt_name": result.prompt_name,
                "prompt_version": result.prompt_version,
                "rows_processed": result.documents_processed,
                "rows_skipped": result.documents_skipped,
                "rows_written": result.rows_written,
                **{key: _usage(metrics, key) for key in _USAGE_KEYS},
                "estimated_cost_usd": (
                    float(cost)
                    if isinstance(cost, int | float) and not isinstance(cost, bool)
                    else None
                ),
                "duration_seconds": result.duration_seconds,
                # The model's own span where the runner recorded one; the
                # invocation's for a row the runner never started (a skipped
                # model). Every row used to carry the invocation's, so a model
                # that failed six hours in read as having started with the
                # first model of the build (issue #623).
                "started_at": result.started_at or started_at,
                "completed_at": result.completed_at or completed_at,
                **_test_counts(test_results, result),
            }
        )
    return rows
