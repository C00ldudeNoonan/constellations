"""Delete what people took back, on a schedule or by hand.

One op that runs `stel revoke` for the project and target. It has no config: stel
knows which shares were taken back and which are still due, so there is no list,
no age and no approval to give it (ADR-0096, ADR-0103).
"""

# No `from __future__ import annotations` here, as in `assets.py`: Dagster reads
# the op's annotations.
import dagster as dg

from . import process
from .assets import fail, run_tags
from .manifest import Graph
from .project import StelProject
from .result import NoResultError, UnsupportedResultError, parse_revoke_result, revoke_command


def build_stel_revoke_job(
    project: StelProject, *, name: str | None = None, pool: str | None = None
) -> dg.JobDefinition:
    """A job that finishes every withdrawal `stel intake` has accepted.

    With nothing due it succeeds and changes nothing, so it can be scheduled. It
    shares the build's pool: if you gave `build_stel_assets` a `pool`, give this the
    same one. The models it built again are reported by the next build, and what
    reads them is refreshed by `build_stel_downstream_sensor`.
    """
    if project.target is None:
        raise dg.DagsterInvalidDefinitionError(
            "`stel revoke` deletes data and has to be told which target. Set `target` on the "
            "StelProject, and use that same project for the assets and the sensor: a build of "
            "another scope does not share its pool or its refreshes."
        )
    graph = project.load_graph()
    job_name = name or f"stel_revoke_{graph.project}"

    @dg.op(
        name=f"{job_name}_op",
        description="Delete everything built from shares that people took back.",
        pool=pool or project.pool(graph),
        out=dg.Out(dg.Nothing),
        tags={"kind": "stel"},
    )
    def _stel_revoke(context: dg.OpExecutionContext) -> None:
        _revoke(context, project, graph)

    @dg.job(name=job_name)
    def _job() -> None:
        _stel_revoke()

    return _job


def _revoke(context: dg.OpExecutionContext, project: StelProject, graph: Graph) -> None:
    command = revoke_command(project.launch())
    context.log.info("Starting stel: %s", " ".join(command))
    completed = process.run(
        command,
        on_stderr_line=context.log.info,
        stop_grace_seconds=project.stop_grace_seconds,
    )
    try:
        result = parse_revoke_result(completed.stdout)
    except NoResultError:
        raise dg.Failure(
            description=(
                f"stel ended with no result (exit code {completed.exit_code}), so it was "
                "killed before it could report. What was taken back stays due: run this job "
                "again."
            ),
            allow_retries=False,
        ) from None
    except UnsupportedResultError as error:
        raise dg.Failure(description=str(error), allow_retries=False) from None

    context.instance.add_run_tags(context.run.run_id, run_tags(project.scope(graph), result))
    context.add_output_metadata({f"stel/{name}": count for name, count in result.counts.items()})
    if result.outcome != "success":
        fail(context, project, result, command="revoke")
