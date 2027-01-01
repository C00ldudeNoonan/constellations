"""Refresh the assets a stel project declares under `downstream:`.

stel says, in each build's result, whether a downstream is ready and which
versions of its inputs it would be refreshed from. A downstream is refreshed
when it is ready and those versions differ from the ones it was last refreshed
from, and that is recorded only once the refresh has succeeded (ADR-0096,
decision 2). A refresh that failed is therefore tried again after the next
build, and a retry of a build never refreshes anything twice.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, cast

from prefect import task
from prefect.cache_policies import NO_CACHE
from prefect.deployments import run_deployment

from . import memory
from .manifest import Graph
from .result import CommandResult

if TYPE_CHECKING:
    from prefect.client.schemas.objects import FlowRun

Refresh = str | Callable[[], Any]


class StelRefreshError(Exception):
    """A downstream was due and its refresh did not succeed."""


def check_refreshes(graph: Graph, refresh: Mapping[str, Refresh]) -> None:
    """Refuse a mapping that could never work, before stel is started."""
    declared = sorted(downstream.name for downstream in graph.downstream)
    unknown = sorted(set(refresh) - set(declared))
    if unknown:
        raise ValueError(
            f"{', '.join(unknown)} is not declared under `downstream:` in the stel project "
            f"'{graph.project}'. Declared: {', '.join(declared) or 'none'}."
        )
    for name, how in refresh.items():
        if isinstance(how, str):
            continue
        if getattr(how, "isasync", False) or inspect.iscoroutinefunction(how):
            raise ValueError(
                f"The refresh of {name} is asynchronous, so calling it would not run it. "
                "Give a synchronous function or flow, or the name of a deployment."
            )


def refresh_due(
    result: CommandResult, scope: str, refresh: Mapping[str, Refresh]
) -> list[str]:
    """Refresh what this command says is due, one after another. Returns the names
    of those whose refresh failed: one that fails does not stop the others."""
    failed = []
    for report in result.downstream:
        if report.name not in refresh or not report.ready:
            continue
        if memory.recall("delivered", scope, report.name) == report.digest:
            continue
        try:
            _refresh(report.name, refresh[report.name])
        except Exception:  # an error boundary: Prefect has logged it on the task run
            failed.append(report.name)
            continue
        memory.remember("delivered", scope, report.name, report.digest)
    return failed


# Not cached and not stored: a task that Prefect skipped because an earlier run
# of the same flow had done it would be recorded as a refresh that happened.
@task(
    name="refresh stel downstream",
    task_run_name="refresh {name}",
    cache_policy=NO_CACHE,
    persist_result=False,
)
def _refresh(name: str, how: Refresh) -> None:
    if not isinstance(how, str):
        how()
        return
    # A coroutine only from an asynchronous task, which this is not.
    run = cast("FlowRun", run_deployment(how))
    if run.state is None or not run.state.is_completed():
        ended = "unknown" if run.state is None else run.state.name
        raise StelRefreshError(
            f"The run of deployment {how!r} that refreshes {name} ended as {ended}."
        )
