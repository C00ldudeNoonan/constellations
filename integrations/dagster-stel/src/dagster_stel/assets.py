"""One Dagster step that runs `stel build` and reports what stel said.

The step decides nothing stel already decided. It reports a materialization for
a passing model whose `data_version` is new, an observation for one that is the
same, a check result from the model's tests, and then fails unless the outcome
is `success`. It asks for a retry only when stel says `busy` or `retryable`
(ADR-0096, "Dagster first").
"""

# No `from __future__ import annotations` here: Dagster reads the config class
# from the step function's annotation, and cannot resolve it from a string.
from collections.abc import Iterator, Mapping
from typing import Any, NoReturn

import dagster as dg
from pydantic import Field

from . import process
from .manifest import Graph
from .project import StelProject
from .result import (
    Approvals,
    BuildResult,
    CommandResult,
    NoResultError,
    Row,
    UnsupportedResultError,
    build_command,
    parse_result,
)

CHECK_NAME = "stel_tests"
BUILD_TAG = "stel/build"
DOWNSTREAM_TAG_PREFIX = "stel/downstream/"
_DATA_VERSION_TAG = "dagster/data_version"
# A run nobody typed. An approval is a person's decision about one run, so a
# run that carries one of these tags may not carry an approval.
_UNATTENDED_TAGS = (
    "dagster/schedule_name",
    "dagster/sensor_name",
    "dagster/auto_materialize",
    "dagster/from_automation_condition",
)

_Event = dg.MaterializeResult | dg.AssetObservation | dg.AssetCheckResult


class StelBuildConfig(dg.Config):
    """Options for one run. The approvals are for a person to type into a manual
    run after reading what stel refused; nothing sets them by default."""

    approve_source_deletions: list[str] = Field(
        default_factory=list,
        description="`MODEL=TOKEN` values from the `action` of a refused source deletion.",
    )
    accept_reprocess: bool = Field(
        default=False, description="Pass `--accept-reprocess` to this one build."
    )
    accept_cost: bool = Field(default=False, description="Pass `--accept-cost` to this one build.")
    source_filter: list[str] = Field(
        default_factory=list, description="`--source-filter` globs, for a partition."
    )
    read_filter: list[list[str]] = Field(
        default_factory=list, description="`--read-filter` triples: field, operator, value."
    )

    def approvals(self) -> Approvals:
        return Approvals(
            source_deletions=tuple(self.approve_source_deletions),
            accept_reprocess=self.accept_reprocess,
            accept_cost=self.accept_cost,
        )


def build_stel_assets(
    project: StelProject,
    *,
    name: str | None = None,
    group_name: str | None = None,
    pool: str | None = None,
) -> dg.AssetsDefinition:
    """The project's models as assets, built by one step.

    The assets and their dependencies come from the manifest, keyed
    `[source, table]`. `pool` defaults to `stel_<project>` (with `_<target>`
    when one is set): give that pool a limit of 1, so that one build runs at a
    time for each target.
    """
    graph = project.load_graph()
    keys = {model.name: project.asset_key(graph, model.name) for model in graph.models}
    specs = [
        dg.AssetSpec(
            key=keys[model.name],
            deps=[keys[parent] for parent in model.upstream],
            description=model.description,
            group_name=group_name,
            kinds={"stel"},
            metadata={"stel/model": model.name, "stel/kind": model.kind},
            # A model whose data did not change is observed, not materialized.
            skippable=True,
        )
        for model in graph.models
    ]
    check_specs = [
        dg.AssetCheckSpec(
            CHECK_NAME,
            asset=keys[model.name],
            description="The tests stel ran on this model in its last build.",
        )
        for model in graph.models
        if model.has_tests
    ]

    @dg.multi_asset(
        name=name or f"stel_build_{graph.project}",
        specs=specs,
        check_specs=check_specs,
        can_subset=True,
        pool=pool or project.pool(graph),
    )
    def _stel_build(context: dg.AssetExecutionContext, config: StelBuildConfig) -> Iterator[_Event]:
        yield from _build(context, config, project, graph, keys)

    return _stel_build


def _build(
    context: dg.AssetExecutionContext,
    config: StelBuildConfig,
    project: StelProject,
    graph: Graph,
    keys: Mapping[str, dg.AssetKey],
) -> Iterator[_Event]:
    approvals = config.approvals()
    _refuse_an_unattended_approval(context, approvals)
    selected = [m.name for m in graph.models if keys[m.name] in context.selected_asset_keys]
    command = build_command(
        project.launch(),
        models=selected,
        approvals=approvals,
        source_filters=config.source_filter,
        read_filters=config.read_filter,
    )
    context.log.info("Starting stel: %s", " ".join(command))
    completed = process.run(
        command,
        on_stderr_line=context.log.info,
        stop_grace_seconds=project.stop_grace_seconds,
    )
    try:
        result = parse_result(completed.stdout)
    except NoResultError:
        raise dg.Failure(
            description=(
                f"stel ended with no result (exit code {completed.exit_code}), so it was "
                "killed before it could report. Nothing is reported for this build; the "
                "next build reports whatever it published."
            ),
            allow_retries=False,
        ) from None
    except UnsupportedResultError as error:
        raise dg.Failure(description=str(error), allow_retries=False) from None

    context.instance.add_run_tags(context.run.run_id, run_tags(project.scope(graph), result))
    if result.warnings:
        context.log.warning(
            "stel reported %d warning(s). Read them in the lines above: a build can "
            "pass while a source it read was empty.",
            result.warnings,
        )
    checked = {key.asset_key for key in context.selected_asset_check_keys}
    for model in selected:
        if model in result.rows:
            yield from _report(context, keys[model], result.rows[model], keys[model] in checked)
    _finish(context, project, result, missing=[m for m in selected if m not in result.rows])


def _refuse_an_unattended_approval(context: dg.AssetExecutionContext, approvals: Approvals) -> None:
    if not approvals.options():
        return
    unattended = [tag for tag in _UNATTENDED_TAGS if tag in context.run.tags]
    if unattended:
        raise dg.Failure(
            description=(
                "This run was started by a schedule, a sensor or automation "
                f"({', '.join(unattended)}) and carries an approval. An approval is a "
                "person's decision about one run: launch that run by hand."
            ),
            allow_retries=False,
        )


def run_tags(scope: str, result: CommandResult) -> dict[str, str]:
    """What the downstream sensor reads: which downstreams this command says are
    ready, and a digest of the versions each one would be refreshed from."""
    tags = {BUILD_TAG: scope}
    for report in result.downstream:
        state = "ready" if report.ready else "waiting"
        tags[DOWNSTREAM_TAG_PREFIX + report.name] = f"{state}:{report.digest}"
    return tags


def _report(
    context: dg.AssetExecutionContext, key: dg.AssetKey, row: Row, checked: bool
) -> Iterator[_Event]:
    if checked and row.tests is not None:
        yield _check_result(key, row)
    if not row.passed:
        # Part of a failed model may be published, and its version may be new.
        # It is reported once it passes, and it still differs then.
        return
    metadata: dict[str, Any] = {f"stel/{name}": value for name, value in row.details.items()}
    if row.data_version is not None and row.data_version == _last_reported(context, key):
        yield dg.AssetObservation(
            asset_key=key, metadata=metadata, tags={_DATA_VERSION_TAG: row.data_version}
        )
        return
    # No version means stel does not know, which is treated as a change.
    version = None if row.data_version is None else dg.DataVersion(row.data_version)
    yield dg.MaterializeResult(asset_key=key, metadata=metadata, data_version=version)


def _last_reported(context: dg.AssetExecutionContext, key: dg.AssetKey) -> str | None:
    event = context.instance.get_latest_materialization_event(key)
    if event is None or event.asset_materialization is None:
        return None
    return event.asset_materialization.tags.get(_DATA_VERSION_TAG)


def _check_result(key: dg.AssetKey, row: Row) -> dg.AssetCheckResult:
    tests = row.tests or ()
    failures = [test for test in tests if test.failed]
    warned = [test for test in tests if test.status in ("fail", "warn") and not test.failed]
    lines = [
        {"test": test.name, "column": test.column, "status": test.status, "severity": test.severity}
        for test in tests
    ]
    metadata: dict[str, Any] = {"stel/tests": dg.MetadataValue.json(lines)}
    # stel's own messages only: a custom Python test returns project text.
    messages = [
        f"{test.name}({test.column or ''}): {test.message}"
        for test in [*failures, *warned]
        if test.name != "python" and test.message
    ]
    if messages:
        metadata["stel/messages"] = "\n".join(messages)
    return dg.AssetCheckResult(
        asset_key=key,
        check_name=CHECK_NAME,
        passed=not failures and not warned,
        severity=dg.AssetCheckSeverity.ERROR if failures else dg.AssetCheckSeverity.WARN,
        metadata=metadata,
    )


def _finish(
    context: dg.AssetExecutionContext,
    project: StelProject,
    result: BuildResult,
    *,
    missing: list[str],
) -> None:
    if result.outcome == "success":
        if missing:
            raise dg.Failure(
                description=(
                    "stel reported success and no row for: "
                    f"{', '.join(missing)}. Every model that was asked for must come back."
                ),
                metadata=_failure_metadata(result),
                allow_retries=False,
            )
        return
    fail(context, project, result, command="build")


def fail(
    context: dg.OpExecutionContext | dg.AssetExecutionContext,
    project: StelProject,
    result: CommandResult,
    *,
    command: str,
) -> NoReturn:
    """Raise what an outcome other than `success` calls for: a retry when stel says
    one helps and there is one left, otherwise a failure in stel's words."""
    error = result.error
    code = "" if error is None else error.code
    said = "" if error is None else f"{error.message}\n{error.action}"
    description = f"stel {command} ended as {result.outcome} ({code}): {said}"
    if not result.wants_retry:
        raise dg.Failure(
            description=description, metadata=_failure_metadata(result), allow_retries=False
        )
    if context.retry_number < project.max_retries:
        # The same command again: stel resumes from its own state.
        raise dg.RetryRequested(
            max_retries=project.max_retries, seconds_to_wait=project.retry_delay_seconds
        )
    attempts = project.max_retries + 1
    advice = ""
    if result.outcome == "busy":
        # A claim nobody holds any more looks the same as a live one.
        advice = (
            " If no other stel is running on this project and target, run "
            "`stel writer-claim status` for them to see who holds the warehouse."
        )
    raise dg.Failure(
        description=f"{description}\nStill {result.outcome} after {attempts} attempts.{advice}",
        metadata=_failure_metadata(result),
        allow_retries=False,
    )


def _failure_metadata(result: CommandResult) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "stel/outcome": result.outcome,
        "stel/invocation_id": result.invocation_id,
    }
    if result.error is not None:
        metadata["stel/error_code"] = result.error.code
        metadata["stel/retryable"] = result.error.retryable
    return metadata
