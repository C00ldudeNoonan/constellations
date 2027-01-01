"""stel's side of the command contract (ADR-0096): the command line an
integration may run, and how to read the one JSON document stel prints.

Nothing here imports an orchestrator or stel. The rules for when to retry are stel's:
this module reads `outcome` and `error.retryable` and matches no text.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# `run_results` payloads this release understands. Adding a field keeps the
# version; a version that is not listed here may have removed or redefined one.
SUPPORTED_SCHEMA_VERSIONS = frozenset({2})
# The same, for what `stel revoke --json` prints. Each payload has its own number.
SUPPORTED_REVOKE_VERSIONS = frozenset({1})

_OUTCOMES = frozenset(
    {"success", "failed", "busy", "needs_approval", "interrupted", "config_error"}
)
_PASSED = frozenset({"success", "unchanged"})

# The fields of a row that may leave stel's result for the orchestrator's
# store. Not `errors`: it carries the text of an exception a project's own
# transform raised (docs/reference.md, "What a result can contain").
_ROW_NUMBERS = (
    "rows_written",
    "rows_inserted",
    "rows_updated",
    "rows_failed",
    "documents_processed",
    "documents_skipped",
    "documents_deleted",
    "duration_seconds",
)
_ROW_TEXT = ("status", "materialization", "kind", "data_version")
_REVOKE_COUNTS = ("due", "finished", "unfinished", "unverified")
_METRIC_NUMBERS = ("input_tokens", "output_tokens", "estimated_cost_usd")


class NoResultError(Exception):
    """stel ended without one whole JSON document: it was killed."""


class UnsupportedResultError(Exception):
    """The document is not one this release can read safely."""


@dataclass(frozen=True)
class Approvals:
    """What a person typed into one manual run. Never set by a schedule, a
    sensor or a retry: the integration passes these through and adds none."""

    source_deletions: tuple[str, ...]
    accept_reprocess: bool
    accept_cost: bool

    def options(self) -> list[str]:
        options: list[str] = []
        for approval in self.source_deletions:
            options += ["--approve-source-deletions", approval]
        if self.accept_reprocess:
            options.append("--accept-reprocess")
        if self.accept_cost:
            options.append("--accept-cost")
        return options


NO_APPROVALS = Approvals(source_deletions=(), accept_reprocess=False, accept_cost=False)


@dataclass(frozen=True)
class Launch:
    """Where stel is and which project it runs."""

    command: tuple[str, ...]
    project_dir: str
    profiles_dir: str | None
    target: str | None

    def arguments(self, subcommand: str, *options: str) -> list[str]:
        where = ["--project-dir", self.project_dir]
        if self.profiles_dir is not None:
            where += ["--profiles-dir", self.profiles_dir]
        if self.target is not None:
            where += ["--target", self.target]
        return [*self.command, subcommand, *options, *where]


def build_command(
    launch: Launch,
    *,
    models: Sequence[str],
    approvals: Approvals,
    source_filters: Sequence[str],
    read_filters: Sequence[Sequence[str]],
) -> list[str]:
    """`stel build --json` for these models, by name: an unknown name exits 2,
    where a tag that matches nothing exits 0 with no rows."""
    options = ["--json", "--select", " ".join(models)]
    for pattern in source_filters:
        options += ["--source-filter", pattern]
    for read_filter in read_filters:
        options += ["--read-filter", *read_filter]
    return launch.arguments("build", *options, *approvals.options())


def revoke_command(launch: Launch) -> list[str]:
    """`stel revoke --json`. It names no session and no age: stel knows what people
    took back and what is still due."""
    return launch.arguments("revoke", "--json")


@dataclass(frozen=True)
class ResultError:
    code: str
    message: str
    retryable: bool
    action: str


@dataclass(frozen=True)
class TestOutcome:
    name: str
    column: str | None
    status: str
    severity: str
    message: str

    @property
    def failed(self) -> bool:
        return self.status == "fail" and self.severity == "error"


@dataclass(frozen=True)
class Row:
    model: str
    status: str
    data_version: str | None
    tests: tuple[TestOutcome, ...] | None
    """None when the model's tests did not run."""
    details: Mapping[str, str | int | float]
    """The allow-listed fields, ready to store."""

    @property
    def passed(self) -> bool:
        tests_passed = self.tests is None or not any(test.failed for test in self.tests)
        return self.status in _PASSED and tests_passed


@dataclass(frozen=True)
class DownstreamReport:
    name: str
    ready: bool
    inputs: Mapping[str, str | None]

    @property
    def digest(self) -> str:
        """One short value for `inputs`, to compare with what was last delivered."""
        text = json.dumps(self.inputs, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True)
class CommandResult:
    """What every command that publishes says about how it ended."""

    outcome: str
    invocation_id: str
    error: ResultError | None
    downstream: tuple[DownstreamReport, ...]

    @property
    def wants_retry(self) -> bool:
        """Only what stel says waiting helps. `needs_approval`, `interrupted`
        and `config_error` are never retried, whatever else the result holds."""
        if self.outcome == "busy":
            return True
        return self.outcome == "failed" and self.error is not None and self.error.retryable


@dataclass(frozen=True)
class BuildResult(CommandResult):
    rows: Mapping[str, Row]
    warnings: int


@dataclass(frozen=True)
class RevokeResult(CommandResult):
    counts: Mapping[str, int | float]
    """How many shares were due, and how many are finished, unfinished or
    unverified. Counts only: the ids of what people took back stay in stel."""


def parse_result(stdout: str) -> BuildResult:
    """Read the document `stel build --json` printed.

    Raises `NoResultError` when there is no whole document, and
    `UnsupportedResultError` for a `schema_version` or `outcome` this release
    does not know. Both are raised before anything is read from the rows.
    """
    payload = _document(stdout, SUPPORTED_SCHEMA_VERSIONS)
    metadata = payload["metadata"]
    rows = [_row(row) for row in payload.get("results") or []]
    counts = metadata.get("counts") or {}
    return BuildResult(
        **_ending(payload),
        rows={row.model: row for row in rows},
        warnings=int(_number(counts.get("warnings")) or 0),
    )


def parse_revoke_result(stdout: str) -> RevokeResult:
    """Read the document `stel revoke --json` printed. Raises as `parse_result` does."""
    payload = _document(stdout, SUPPORTED_REVOKE_VERSIONS)
    counts = payload["metadata"].get("counts") or {}
    return RevokeResult(
        **_ending(payload),
        counts={name: _number(counts.get(name)) or 0 for name in _REVOKE_COUNTS},
    )


def _document(stdout: str, supported_versions: frozenset[int]) -> dict[str, Any]:
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        payload = None
    if not isinstance(payload, dict) or not isinstance(payload.get("metadata"), dict):
        raise NoResultError
    metadata = payload["metadata"]
    version = metadata.get("schema_version")
    if version not in supported_versions:
        supported = ", ".join(str(known) for known in sorted(supported_versions))
        raise UnsupportedResultError(
            f"stel printed a result with schema_version {version!r}; this release of the "
            f"integration reads {supported}. Upgrade the integration, or pin stel."
        )
    outcome = metadata.get("outcome")
    if outcome not in _OUTCOMES:
        raise UnsupportedResultError(f"stel printed a result with unknown outcome {outcome!r}.")
    return payload


def _ending(payload: dict[str, Any]) -> dict[str, Any]:
    """The fields of `CommandResult`."""
    metadata = payload["metadata"]
    return {
        "outcome": metadata["outcome"],
        "invocation_id": str(metadata.get("invocation_id", "")),
        "error": _error(metadata.get("error")),
        "downstream": tuple(_downstream(entry) for entry in payload.get("downstream") or []),
    }


def _error(error: Any) -> ResultError | None:
    if not isinstance(error, dict):
        return None
    return ResultError(
        code=str(error.get("code", "")),
        message=str(error.get("message", "")),
        # stel says false when it does not know, and so does a missing field.
        retryable=error.get("retryable") is True,
        action=str(error.get("action", "")),
    )


def _row(row: dict[str, Any]) -> Row:
    tests = row.get("tests")
    version = row.get("data_version")
    return Row(
        model=str(row["model_name"]),
        status=str(row.get("status", "")),
        data_version=version if isinstance(version, str) else None,
        tests=None if tests is None else tuple(_test(test) for test in tests),
        details=_details(row),
    )


def _test(test: dict[str, Any]) -> TestOutcome:
    column = test.get("column")
    return TestOutcome(
        name=str(test.get("name", "")),
        column=column if isinstance(column, str) else None,
        status=str(test.get("status", "")),
        severity=str(test.get("severity", "error")),
        message=str(test.get("message", "")),
    )


def _details(row: dict[str, Any]) -> dict[str, str | int | float]:
    details: dict[str, str | int | float] = {}
    for name in _ROW_TEXT:
        if isinstance(row.get(name), str):
            details[name] = row[name]
    for name in _ROW_NUMBERS:
        number = _number(row.get(name))
        if number is not None:
            details[name] = number
    relation = row.get("relation")
    if isinstance(relation, dict) and isinstance(relation.get("fully_qualified"), str):
        details["relation"] = relation["fully_qualified"]
    metrics = row.get("metrics")
    for name in _METRIC_NUMBERS:
        number = _number(metrics.get(name)) if isinstance(metrics, dict) else None
        if number is not None:
            details[name] = number
    # The count, not the text: see `_ROW_NUMBERS`.
    details["failed_documents"] = len(row.get("errors") or [])
    warnings = row.get("warnings")
    counts = warnings.values() if isinstance(warnings, dict) else ()
    details["warnings"] = int(sum(_number(count) or 0 for count in counts))
    return details


def _downstream(entry: dict[str, Any]) -> DownstreamReport:
    inputs = entry.get("inputs") or {}
    return DownstreamReport(
        name=str(entry["name"]),
        ready=entry.get("ready") is True,
        inputs={
            str(model): version if isinstance(version, str) else None
            for model, version in inputs.items()
        },
    )


def _number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return value
