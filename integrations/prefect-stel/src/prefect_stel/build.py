"""One Prefect task that runs `stel build`, and the tasks that report what it said.

The flow decides nothing stel already decided. A Prefect task gives all its
assets one state, so the build is one task and each passing model whose
`data_version` is new is reported by a small task of its own. The flow then
refreshes what stel says is due, and fails unless the outcome is `success`. A
retry is asked for only when stel says `busy` or `retryable` (ADR-0096).
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from prefect import get_run_logger, task
from prefect.assets import Asset, AssetProperties, add_asset_metadata, materialize
from prefect.cache_policies import NO_CACHE
from prefect.client.orchestration import get_client
from prefect.concurrency.sync import concurrency
from prefect.context import FlowRunContext
from pydantic import BaseModel, ConfigDict, Field

from . import memory, process
from .downstream import Refresh, StelRefreshError, check_refreshes, refresh_due
from .manifest import Graph, Model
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

if TYPE_CHECKING:
    from prefect.client.schemas.objects import FlowRun

# Prefect refuses a longer one.
_MAX_DESCRIPTION = 2500


class StelBuildConfig(BaseModel):
    """Options for one run. The approvals are for a person to type into a manual
    run after reading what stel refused; nothing sets them by default."""

    model_config = ConfigDict(extra="forbid")

    models: list[str] = Field(
        default_factory=list, description="Models to build, by name. Empty builds them all."
    )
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


class StelCommandError(Exception):
    """A stel command that did not succeed, in stel's words."""


class StelBuildError(StelCommandError):
    """A build that did not succeed."""

    def __init__(self, message: str, result: BuildResult | None = None) -> None:
        super().__init__(message)
        self.result = result
        """What stel printed, or None when it printed nothing this release can read."""


def build_stel(
    project: StelProject,
    *,
    refresh: Mapping[str, Refresh],
    config: StelBuildConfig | None = None,
) -> BuildResult:
    """Build a stel project from inside a flow, and refresh what is due.

    `refresh` gives each name declared under `downstream:` what refreshes it:
    the name of a deployment (`"flow/deployment"`), which is run and waited for,
    or a function or flow to call. A name the project does not declare is
    refused. A declared name left out is not refreshed.

    Raises `StelBuildError` when the build did not succeed, after reporting the
    models that did and refreshing what reads only those, and
    `StelRefreshError` when a refresh failed.
    """
    run = flow_run()
    config = config or StelBuildConfig()
    approvals = config.approvals()
    _refuse_an_unattended_approval(run, approvals)
    graph = project.load_graph()
    check_refreshes(graph, refresh)
    models = _selected(graph, config.models)
    command = build_command(
        project.launch(),
        models=[model.name for model in models],
        approvals=approvals,
        source_filters=config.source_filter,
        read_filters=config.read_filter,
    )
    scope = project.scope(graph)
    with contextlib.ExitStack() as stack:
        take_the_slot(stack, project, graph, StelBuildError)
        failure: StelBuildError | None = None
        try:
            result = _run_build.with_options(
                retries=project.max_retries, retry_delay_seconds=project.retry_delay_seconds
            )(command, [model.name for model in models], project.stop_grace_seconds)
        except StelBuildError as error:
            if error.result is None:
                raise
            failure, result = error, error.result
        for model in models:
            if model.name in result.rows:
                _report(project, graph, scope, model, result.rows[model.name])
        # The slot is still held: a build that started now would find these
        # refreshes not yet recorded, and start each of them again.
        not_refreshed = refresh_due(result, scope, refresh)
    if failure is not None:
        raise failure
    if not_refreshed:
        raise StelRefreshError(
            f"stel built the project, and the refresh of {', '.join(not_refreshed)} failed. "
            "It is tried again after the next build."
        )
    return result


def flow_run() -> FlowRun:
    context = FlowRunContext.get()
    if context is None or context.flow_run is None or context.flow is None:
        raise RuntimeError("Call this from inside a Prefect flow.")
    if context.flow.isasync:
        raise RuntimeError(
            "Call this from a synchronous flow: it runs one command and waits for it."
        )
    if threading.current_thread() is not threading.main_thread():
        # Prefect raises a cancellation in the main thread, and only there.
        get_run_logger().warning(
            "This flow is not running in its process's main thread, so cancelling it "
            "cannot stop stel. Give it a process of its own, as a deployment does."
        )
    return context.flow_run


def _refuse_an_unattended_approval(run: FlowRun, approvals: Approvals) -> None:
    """An approval a schedule carries is given to every deletion, for ever."""
    if not approvals.options():
        return
    if run.run_count > 1:
        raise StelBuildError(
            "This flow run is being tried again and carries an approval. An approval is a "
            "person's decision about one attempt: start a new run by hand."
        )
    with get_client(sync_client=True) as client:
        while not _started_by_no_one(run):
            if run.parent_task_run_id is None:
                return
            parent = client.read_task_run(run.parent_task_run_id)
            if parent.flow_run_id is None:
                return
            run = client.read_flow_run(parent.flow_run_id)
    raise StelBuildError(
        "This run was started by a schedule or an automation and carries an approval. An "
        "approval is a person's decision about one run: start that run by hand."
    )


def _started_by_no_one(run: FlowRun) -> bool:
    created_by = run.created_by
    return run.auto_scheduled or (created_by is not None and created_by.type == "AUTOMATION")


def _selected(graph: Graph, names: Sequence[str]) -> list[Model]:
    """In the order stel builds them. By name only: a tag that matches nothing
    would exit 0 with no rows, so a selector is not passed on."""
    known = {model.name for model in graph.models}
    unknown = [name for name in names if name not in known]
    if unknown:
        raise ValueError(
            f"{', '.join(unknown)} is not a model of the stel project '{graph.project}'. "
            "Models are chosen by name."
        )
    return [model for model in graph.models if not names or model.name in names]


def take_the_slot(
    stack: contextlib.ExitStack,
    project: StelProject,
    graph: Graph,
    error: type[StelCommandError],
) -> None:
    """Wait for the project's concurrency limit, where one has been created."""
    limit = project.concurrency_limit(graph)
    try:
        stack.enter_context(concurrency(limit, timeout_seconds=project.slot_timeout_seconds))
    except TimeoutError:
        raise error(
            f"No slot of the concurrency limit {limit!r} came free in "
            f"{project.slot_timeout_seconds:g} seconds, so stel was not started. If no other "
            f"run is using it, a crashed run may still hold it: `prefect gcl inspect {limit}`."
        ) from None


def _stel_wants_retry(_task: Any, _run: Any, state: Any) -> bool:
    error = state.data
    return (
        isinstance(error, StelBuildError)
        and error.result is not None
        and error.result.wants_retry
    )


# Not cached and not stored: Prefect would otherwise answer a retried flow run
# with the result of the build it already did.
@task(
    name="stel build",
    retry_condition_fn=_stel_wants_retry,
    cache_policy=NO_CACHE,
    persist_result=False,
)
def _run_build(
    command: list[str], models: list[str], stop_grace_seconds: float
) -> BuildResult:
    logger = get_run_logger()
    logger.info("Starting stel: %s", " ".join(command))
    # In this thread: a cancelled run is an exception raised in it, and
    # `process.run` stops everything stel started before letting it continue.
    completed = process.run(
        command, on_stderr_line=logger.info, stop_grace_seconds=stop_grace_seconds
    )
    try:
        result = parse_result(completed.stdout)
    except NoResultError:
        raise StelBuildError(
            f"stel ended with no result (exit code {completed.exit_code}), so it was killed "
            "before it could report. Nothing is reported for this build; the next build "
            "reports whatever it published."
        ) from None
    except UnsupportedResultError as error:
        raise StelBuildError(str(error)) from None
    if result.warnings:
        logger.warning(
            "stel reported %d warning(s). Read them in the lines above: a build can "
            "pass while a source it read was empty.",
            result.warnings,
        )
    for model in models:
        if model in result.rows:
            _log_tests(logger, result.rows[model])
    _raise_unless_built(result, missing=[model for model in models if model not in result.rows])
    return result


def _log_tests(logger: Any, row: Row) -> None:
    for test in row.tests or ():
        if test.status not in ("fail", "warn"):
            continue
        # stel's own messages only: a custom Python test returns project text.
        said = "" if test.name == "python" else f": {test.message}"
        logger.log(
            logging.ERROR if test.failed else logging.WARNING,
            "Test %s(%s) on %s: %s%s",
            test.name,
            test.column or "",
            row.model,
            "failed" if test.failed else "warned",
            said,
        )


def _raise_unless_built(result: BuildResult, *, missing: list[str]) -> None:
    if result.outcome == "success":
        if missing:
            raise StelBuildError(
                f"stel reported success and no row for: {', '.join(missing)}. Every model "
                "that was asked for must come back.",
                result,
            )
        return
    raise StelBuildError(ending(result, command="build"), result)


def ending(result: CommandResult, *, command: str) -> str:
    """How a command that did not succeed ended, in stel's words."""
    error = result.error
    code = "" if error is None else error.code
    said = "" if error is None else f"{error.message}\n{error.action}"
    message = f"stel {command} ended as {result.outcome} ({code}): {said}"
    if result.outcome == "busy":
        # A claim nobody holds any more looks the same as a live one.
        message += (
            "\nIf no other stel is running on this project and target, run "
            "`stel writer-claim status` for them to see who holds the warehouse."
        )
    return message


def _report(project: StelProject, graph: Graph, scope: str, model: Model, row: Row) -> None:
    """Report one model as an asset, if it passed and its version is new."""
    if not row.passed:
        # Part of a failed model may be published, and its version may be new.
        # It is reported once it passes, and it still differs then.
        return
    # No version means stel does not know, which is treated as a change.
    version = row.data_version
    if version is not None and version == memory.recall("reported", scope, model.name):
        return
    properties = {"name": model.name}
    if model.description:
        # Left out rather than null: an older Prefect drops an event that has one.
        properties["description"] = model.description[:_MAX_DESCRIPTION]
    asset = Asset(
        key=project.asset_key(graph, model.name),
        properties=AssetProperties.model_validate(properties),
    )
    metadata: dict[str, Any] = {f"stel/{name}": value for name, value in row.details.items()}
    metadata["stel/tests"] = [
        {"test": test.name, "column": test.column, "status": test.status, "severity": test.severity}
        for test in row.tests or ()
    ]

    @materialize(
        asset,
        by="stel",
        name="report stel model",
        task_run_name=f"report {model.name}",
        asset_deps=[project.asset_key(graph, parent) for parent in model.upstream],
        cache_policy=NO_CACHE,
        persist_result=False,
    )
    def report() -> None:
        add_asset_metadata(asset, metadata)

    report()
    if version is not None:
        memory.remember("reported", scope, model.name, version)
