"""Delete what people took back, on a schedule or by hand.

One task that runs `stel revoke`. There is no config: stel knows which shares were
taken back and which are still due, so there is no list, no age and no approval to
give it (ADR-0096, ADR-0103).
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from typing import Any

from prefect import get_run_logger, task
from prefect.cache_policies import NO_CACHE

from . import process
from .build import StelCommandError, ending, flow_run, take_the_slot
from .downstream import Refresh, StelRefreshError, check_refreshes, refresh_due
from .project import StelProject
from .result import (
    NoResultError,
    RevokeResult,
    UnsupportedResultError,
    parse_revoke_result,
    revoke_command,
)


class StelRevokeError(StelCommandError):
    """A revoke that did not finish. What was taken back stays due."""

    def __init__(self, message: str, result: RevokeResult | None = None) -> None:
        super().__init__(message)
        self.result = result
        """What stel printed, or None when it printed nothing this release can read."""


def revoke_stel(project: StelProject, *, refresh: Mapping[str, Refresh]) -> RevokeResult:
    """Finish every withdrawal `stel intake` has accepted, from inside a flow.

    With nothing due it succeeds, changes nothing and refreshes nothing, so it can
    be scheduled. It holds the same concurrency limit as `build_stel`, and `refresh`
    is what that takes. The models it built again are reported by the next build.

    Raises `StelRevokeError` when it did not finish, after refreshing what is ready,
    and `StelRefreshError` when a refresh failed.
    """
    flow_run()
    if project.target is None:
        raise ValueError(
            "`stel revoke` deletes data and has to be told which target. Set `target` on the "
            "StelProject, and build with that same project: a build of another scope does not "
            "share its concurrency limit, or what is remembered of its refreshes."
        )
    graph = project.load_graph()
    check_refreshes(graph, refresh)
    with contextlib.ExitStack() as stack:
        take_the_slot(stack, project, graph, StelRevokeError)
        failure: StelRevokeError | None = None
        try:
            result = _run_revoke.with_options(
                retries=project.max_retries, retry_delay_seconds=project.retry_delay_seconds
            )(revoke_command(project.launch()), project.stop_grace_seconds)
        except StelRevokeError as error:
            if error.result is None:
                raise
            failure, result = error, error.result
        # The slot is still held, as it is for a build.
        not_refreshed = refresh_due(result, project.scope(graph), refresh)
    if failure is not None:
        raise failure
    if not_refreshed:
        raise StelRefreshError(
            f"stel deleted what was taken back, and the refresh of {', '.join(not_refreshed)} "
            "failed. It is tried again after the next build."
        )
    return result


def _stel_wants_retry(_task: Any, _run: Any, state: Any) -> bool:
    error = state.data
    return (
        isinstance(error, StelRevokeError)
        and error.result is not None
        and error.result.wants_retry
    )


# Not cached and not stored, for the reason `_run_build` gives.
@task(
    name="stel revoke",
    retry_condition_fn=_stel_wants_retry,
    cache_policy=NO_CACHE,
    persist_result=False,
)
def _run_revoke(command: list[str], stop_grace_seconds: float) -> RevokeResult:
    logger = get_run_logger()
    logger.info("Starting stel: %s", " ".join(command))
    completed = process.run(
        command, on_stderr_line=logger.info, stop_grace_seconds=stop_grace_seconds
    )
    try:
        result = parse_revoke_result(completed.stdout)
    except NoResultError:
        raise StelRevokeError(
            f"stel ended with no result (exit code {completed.exit_code}), so it was killed "
            "before it could report. What was taken back stays due: run this again."
        ) from None
    except UnsupportedResultError as error:
        raise StelRevokeError(str(error)) from None
    logger.info(
        "Shares taken back: %s",
        ", ".join(f"{count} {name}" for name, count in result.counts.items()),
    )
    if result.outcome != "success":
        raise StelRevokeError(ending(result, command="revoke"), result)
    return result
