"""What `test`, `source freshness` and `transcripts sync` print under ``--json``
(ADR-0096, ALE-1267).

Each payload has the `metadata` every contract command shares, which
`command_result.with_envelope` adds, and its own rows. Each has its own
`schema_version`: adding a field keeps it, removing or redefining one raises it.

**What is left out.** An orchestrator stores a result for a long time. A test's
message is the one written for an artifact, without sample values. A freshness
row has no document's name, and a sync result has counts only: no path, session id,
title or text. The terminal and stderr still show what they showed.

Imported lazily by the commands that use it, like the rest of `cli_services`.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from ..command_result import SOURCE_ROOT_ACTION, SUCCESS, Outcome, ResultError, Verdict
from ..sources import SourceRootProblem
from .run_record import test_entry

if TYPE_CHECKING:
    from ..checks import TestResult
    from ..freshness import FreshnessResult
    from ..transcripts.convert import SyncResult

TEST_RESULTS_SCHEMA_VERSION = 1
# 2: `no_data` no longer covers a source that is not there; `missing` does
# (issue #1139).
FRESHNESS_SCHEMA_VERSION = 2
TRANSCRIPT_SYNC_SCHEMA_VERSION = 1

_MAX_NAMES = 10


def _metadata(schema_version: int, invocation: str, counts: dict[str, int]) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "invocation": invocation,
        "generated_at": datetime.now(UTC).isoformat(),
        "counts": counts,
    }


def _names(names: Sequence[str]) -> str:
    unique = list(dict.fromkeys(names))
    shown = ", ".join(unique[:_MAX_NAMES])
    hidden = len(unique) - _MAX_NAMES
    return f"{shown} and {hidden} more" if hidden > 0 else shown


# --- stel test ---------------------------------------------------------------

_TEST_STATUSES = ("pass", "warn", "fail", "skipped")


def tests_payload(results: Sequence[TestResult]) -> dict[str, Any]:
    counts = dict.fromkeys(_TEST_STATUSES, 0)
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    return {
        "metadata": _metadata(
            TEST_RESULTS_SCHEMA_VERSION, "test", {**counts, "total": len(results)}
        ),
        "results": [
            {
                "model_name": result.model_name,
                **test_entry(result),
                "failures_table": result.failures_table,
                "failure_count": result.failure_count,
            }
            for result in results
        ],
    }


def tests_verdict(results: Sequence[TestResult]) -> Verdict:
    failed = [result.model_name for result in results if result.is_hard_failure]
    if not failed:
        return SUCCESS
    return Verdict(
        Outcome.FAILED,
        ResultError(
            "test_failed",
            f"{len(failed)} test(s) failed on: {_names(failed)}.",
            False,
            "Read `results` of this result for each test with status `fail`.",
        ),
    )


# --- stel source freshness ---------------------------------------------------

_FRESHNESS_STATUSES = ("pass", "warn", "fail", "no_data", "missing")


def freshness_payload(results: Sequence[FreshnessResult]) -> dict[str, Any]:
    counts = dict.fromkeys(_FRESHNESS_STATUSES, 0)
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    return {
        "metadata": _metadata(
            FRESHNESS_SCHEMA_VERSION, "source freshness", {**counts, "total": len(results)}
        ),
        "sources": [
            {
                "source_name": result.source_name,
                "status": result.status,
                "newest_age_seconds": result.newest_age_seconds,
                "file_count": result.file_count,
                "message": result.message,
            }
            for result in results
        ],
    }


def freshness_verdict(results: Sequence[FreshnessResult]) -> Verdict:
    missing = [result.source_name for result in results if result.status == "missing"]
    stale = [result.source_name for result in results if result.status == "fail"]
    late = f"{len(stale)} source(s) are older than `error_after`: {_names(stale)}."
    if missing:
        # Named first: a late source can still be built from, and a run that
        # extracts from a missing one refuses to start.
        message = f"{len(missing)} source(s) are missing: {_names(missing)}."
        return Verdict(
            Outcome.FAILED,
            ResultError(
                SourceRootProblem.MISSING.value,
                f"{message} {late}" if stale else message,
                False,
                SOURCE_ROOT_ACTION,
            ),
        )
    if not stale:
        return SUCCESS
    return Verdict(
        Outcome.FAILED,
        ResultError(
            "source_stale",
            late,
            # Running the check again does not make a source newer.
            False,
            "Land newer documents in each source, or change its `freshness` thresholds.",
        ),
    )


# --- stel transcripts sync ---------------------------------------------------


def sync_payload(result: SyncResult | None) -> dict[str, Any]:
    """`result` is None for a sync that ended before it read a transcript."""
    unchanged = 0 if result is None else len(result.unchanged)
    unreadable = 0 if result is None else len(result.unreadable)
    invalid = 0 if result is None else len(result.rejected)
    needs_zstd = 0 if result is None else len(result.needs_zstd)
    return {
        "metadata": _metadata(
            TRANSCRIPT_SYNC_SCHEMA_VERSION,
            "transcripts sync",
            {
                "landed": 0 if result is None else len(result.written) - unchanged,
                "unchanged": unchanged,
                "failed": unreadable + invalid + needs_zstd,
            },
        ),
        "failures": {
            "unreadable": unreadable,
            "invalid_session_id": invalid,
            "needs_zstd": needs_zstd,
        },
        "skipped": {"copied_subagents": 0 if result is None else len(result.copied)},
    }


def sync_verdict(result: SyncResult) -> Verdict:
    failed = len(result.unreadable) + len(result.rejected) + len(result.needs_zstd)
    if not failed:
        return SUCCESS
    action = "Read this command's stderr, which names each file and why."
    if result.needs_zstd:
        action += " For compressed Codex rollouts, install the extra: pip install 'stel[zstd]'."
    return Verdict(
        Outcome.FAILED,
        ResultError(
            "transcript_not_landed",
            f"{failed} transcript(s) could not be landed. The others were.",
            # The same files fail the same way until one is fixed or removed.
            False,
            action,
        ),
    )


def missing_dirs_verdict(options: Sequence[str]) -> Verdict:
    """The verdict of a sync that found no folder to read. `options` names the
    options whose folder is missing; empty when no default folder exists."""
    message = (
        f"The folder given to {' and '.join(options)} does not exist."
        if options
        else "Neither the Claude Code projects folder nor the Codex sessions folder exists."
    )
    return Verdict(
        Outcome.FAILED,
        ResultError(
            "transcripts_dir_missing",
            f"{message} Nothing was read or written.",
            # stel cannot tell a drive that will come back from a wrong path.
            False,
            "Make the folder available, or correct --claude-dir or --codex-dir.",
        ),
    )
