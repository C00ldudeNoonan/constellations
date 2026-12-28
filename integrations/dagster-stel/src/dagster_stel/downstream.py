"""Refresh the assets a stel project declares under `downstream:`.

stel says, in each build's result, whether a downstream is ready and which
versions of its inputs it would be refreshed from. A downstream is refreshed
when it is ready and those versions differ from the ones it was last refreshed
from, and that is recorded only once the refresh has succeeded (ADR-0096,
decision 2).

Nothing is kept in a cursor. The build step writes what stel said onto its own
run as tags, a refresh run carries the versions it was started for, and "last
delivered" is the newest refresh run that succeeded. A refresh that failed is
therefore tried again after the next build, and a retry of a build never
refreshes anything twice.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

import dagster as dg

from .assets import BUILD_TAG, DOWNSTREAM_TAG_PREFIX
from .project import StelProject

REFRESH_TAG = "stel/refresh"
REFRESH_INPUTS_TAG = "stel/refresh_inputs"

_FINISHED = [
    dg.DagsterRunStatus.SUCCESS,
    dg.DagsterRunStatus.FAILURE,
    dg.DagsterRunStatus.CANCELED,
]
_UNDERWAY = [
    dg.DagsterRunStatus.QUEUED,
    dg.DagsterRunStatus.NOT_STARTED,
    dg.DagsterRunStatus.STARTING,
    dg.DagsterRunStatus.STARTED,
    dg.DagsterRunStatus.CANCELING,
]


def build_stel_downstream_sensor(
    project: StelProject,
    *,
    assets: Mapping[str, Sequence[dg.AssetKey]],
    name: str | None = None,
    minimum_interval_seconds: int = 30,
    default_status: dg.DefaultSensorStatus = dg.DefaultSensorStatus.STOPPED,
    lookback_runs: int = 50,
) -> dg.SensorDefinition:
    """A sensor that starts a run of a downstream's assets when stel says it is due.

    `assets` gives each name declared under `downstream:` the assets that are
    refreshed for it: for a dbt project, the dbt assets that read stel's tables.
    A name that the project does not declare is refused here. A declared name
    left out is not refreshed by this sensor.
    """
    graph = project.load_graph()
    declared = {downstream.name for downstream in graph.downstream}
    unknown = sorted(set(assets) - declared)
    if unknown:
        raise dg.DagsterInvalidDefinitionError(
            f"{', '.join(unknown)} is not declared under `downstream:` in the stel project "
            f"'{graph.project}'. Declared: {', '.join(sorted(declared)) or 'none'}."
        )
    scope = project.scope(graph)
    every_key = [key for keys in assets.values() for key in keys]
    if not every_key:
        raise dg.DagsterInvalidDefinitionError(
            "`assets` names no asset to refresh. Give each downstream the stel project "
            f"declares ({', '.join(sorted(declared)) or 'none'}) the assets that read it."
        )

    @dg.sensor(
        name=name or f"stel_downstream_{graph.project}",
        asset_selection=dg.AssetSelection.assets(*every_key),
        minimum_interval_seconds=minimum_interval_seconds,
        default_status=default_status,
    )
    def _stel_downstream(context: dg.SensorEvaluationContext) -> Iterator[dg.RunRequest]:
        builds = context.instance.get_runs(
            filters=dg.RunsFilter(tags={BUILD_TAG: scope}, statuses=_FINISHED),
            limit=lookback_runs,
        )
        for downstream, keys in assets.items():
            request = _due(context.instance, scope, downstream, keys, builds)
            if request is not None:
                yield request

    return _stel_downstream


def _due(
    instance: dg.DagsterInstance,
    scope: str,
    downstream: str,
    keys: Sequence[dg.AssetKey],
    builds: Sequence[dg.DagsterRun],
) -> dg.RunRequest | None:
    tag = DOWNSTREAM_TAG_PREFIX + downstream
    # Newest first: the last build that read one of its inputs speaks for it.
    build = next((run for run in builds if tag in run.tags), None)
    if build is None:
        return None
    state, _, digest = build.tags[tag].partition(":")
    if state != "ready":
        return None
    refresh = {REFRESH_TAG: f"{scope}/{downstream}"}
    delivered = instance.get_runs(
        filters=dg.RunsFilter(tags=refresh, statuses=[dg.DagsterRunStatus.SUCCESS]), limit=1
    )
    if delivered and delivered[0].tags.get(REFRESH_INPUTS_TAG) == digest:
        return None
    wanted = {**refresh, REFRESH_INPUTS_TAG: digest}
    if instance.get_runs(filters=dg.RunsFilter(tags=wanted, statuses=_UNDERWAY), limit=1):
        return None
    return dg.RunRequest(
        # One request for each build that found it due: a refresh that failed
        # is asked for again by the next build, not on every tick.
        run_key=f"{scope}/{downstream}/{digest}/{build.run_id}",
        asset_selection=list(keys),
        tags=wanted,
    )
